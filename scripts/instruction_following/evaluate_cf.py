#!/usr/bin/env python3
"""Isolated FastWAM LoRA server + official LIBERO-CF worker. Explicit launch only."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
SUITES = {'object': 10, 'spatial': 15, 'long': 10, 'ood': 15}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''): h.update(b)
    return h.hexdigest()


def atomic(path, data):
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('x') as f:
        json.dump(data, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def check_adapter_keys(expected, supplied):
    lora = {n for n in supplied if 'lora_' in n}
    ignored = set(supplied) - lora
    if lora != set(expected):
        raise ValueError(f'LoRA key mismatch: missing={sorted(set(expected)-lora)[:8]}, extra={sorted(lora-set(expected))[:8]}')
    if any(not n.startswith('grounding_heads.') for n in ignored):
        raise ValueError(f'Unexpected non-LoRA trained parameter: {sorted(ignored)[:8]}')


def arguments():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--expected-step',type=int,choices=[128,512,1024],required=True)
    p.add_argument('--base-checkpoint',type=Path,required=True)
    p.add_argument('--stats',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--work',type=Path,default=Path.home()/'fastwam_work')
    p.add_argument('--roles',type=Path,default=ROOT/'results/libero_cf_baseline/per_task_metrics.csv')
    p.add_argument('--port',type=int,default=8101)
    p.add_argument('--device',default='0',help='CUDA_VISIBLE_DEVICES for this server only')
    p.add_argument('--wait-seconds',type=float,default=0)
    p.add_argument('--startup-timeout',type=float,default=600)
    p.add_argument('--suite-timeout',type=float,default=21600)
    p.add_argument('--server',action='store_true',help=argparse.SUPPRESS)
    return p.parse_args()


def server(a):
    # Model process deliberately uses the native (MuJoCo 3.3) environment.
    import torch
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate
    from fastwam.models.wan22.lds import add_video_attention_lora
    from fastwam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json
    sys.path.insert(0,str(ROOT/'experiments/libero'))
    from experiments.libero import eval_libero_single as native
    sys.path.insert(0,str(a.work/'VLA-CF/openvla-oft-cf/serving'))
    from websocket_policy_server import WebsocketPolicyServer
    with initialize_config_dir(config_dir=str(ROOT/'configs'),version_base='1.3'):
        cfg=compose(config_name='sim_libero',overrides=[
            'task=libero_uncond_2cam224_1e-4','seed=42','mixed_precision=bf16',
            'model.load_text_encoder=true','model.skip_dit_load_from_pretrain=true',
            'model.action_dit_pretrained_path=null','EVALUATION.compile_action_infer=false',
            'eval_num_inference_steps=10','EVALUATION.sigma_shift=5.0',
            'EVALUATION.binarize_gripper=true'])
    torch.manual_seed(42)
    model=instantiate(cfg.model,model_dtype=torch.bfloat16,device='cuda')
    base=torch.load(a.base_checkpoint,map_location='cpu',weights_only=False)
    model.mot.load_state_dict(base['mot'],strict=True)
    model.proprio_encoder.load_state_dict(base['proprio_encoder'],strict=True)
    del base
    saved=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
    if saved['next_step']!=a.expected_step: raise ValueError('Wrong checkpoint step')
    base_hash=digest(a.base_checkpoint)
    if saved['identity']['base_checkpoint_sha256']!=base_hash: raise ValueError('Base checkpoint differs from training')
    rank=saved['training_config']['rank']
    add_video_attention_lora(model.video_expert,rank)
    params=dict(model.named_parameters())
    expected={n for n in params if 'lora_' in n}
    check_adapter_keys(expected,saved['trainable_state'])
    with torch.no_grad():
        for name in expected:
            value=saved['trainable_state'][name]
            if value.shape!=params[name].shape or not torch.isfinite(value).all(): raise ValueError('Invalid LoRA tensor: '+name)
            params[name].copy_(value.to(params[name].device))
    del saved
    model.requires_grad_(False).eval()
    processor=instantiate(cfg.data.train.processor).eval()
    processor.set_normalizer_from_stats(load_dataset_stats_from_json(str(a.stats)))
    class Policy:
        def infer(self,packet):
            import numpy as np
            # CF supplies already-rotated 256px cameras. Convert to native obs
            # by undoing that rotation; native._predict_action_chunk does it once.
            obs={'agentview_image':np.ascontiguousarray(packet['observation/image'][::-1,::-1]),
                 'robot0_eye_in_hand_image':np.ascontiguousarray(packet['observation/wrist_image'][::-1,::-1])}
            state=np.asarray(packet['observation/state'],dtype=np.float32)
            # Native state extraction takes quaternion, so reuse native image/proprio
            # preprocessing via an override rather than converting axis-angle twice.
            images=native.get_libero_image(obs)
            primary=native._center_crop_resize(images['image'],224,224)
            wrist=native._center_crop_resize(images['wrist_image'],224,224)
            image=torch.tensor(np.concatenate([primary,wrist],axis=1)).permute(2,0,1).unsqueeze(0).to('cuda',model.torch_dtype)
            image=image*(2.0/255.0)-1.0
            proprio=native._normalize_proprio(state,processor)
            from fastwam.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT
            with torch.no_grad():
                pred=model.infer_action(prompt=DEFAULT_PROMPT.format(task=packet['prompt']),input_image=image,
                    proprio=proprio,action_horizon=32,negative_prompt='',text_cfg_scale=1.,num_inference_steps=10,
                    sigma_shift=5.,seed=42,rand_device='cpu',tiled=False,compile_action_infer=False)
            action=native._denormalize_action(pred['action'],processor)[0]
            action[...,-1]=action[...,-1]*2-1
            action=native.invert_gripper_action(action)
            action[...,-1]=np.sign(action[...,-1])
            if action.shape!=(32,7) or not np.isfinite(action).all(): raise ValueError('Invalid action output')
            return {'actions':action.astype(np.float32)}
        def reset(self): pass
    atomic(a.output/'server_ready.json',{'checkpoint_sha256':digest(a.checkpoint),'base_sha256':base_hash,
                                         'pid':os.getpid(),'port':a.port,'adapter_keys':len(expected)})
    WebsocketPolicyServer(Policy(),host='127.0.0.1',port=a.port,metadata={'model':'FastWAM LDS','step':a.expected_step}).serve_forever()


def run(a):
    deadline=time.monotonic()+a.wait_seconds
    while not a.checkpoint.is_file():
        if time.monotonic()>=deadline: raise FileNotFoundError(a.checkpoint)
        time.sleep(min(10,max(0.01,deadline-time.monotonic())))
    a.output=a.output.resolve(); a.output.mkdir(parents=True,exist_ok=False)
    # Reject an occupied port before starting a process owned by this run.
    with socket.socket() as s: s.bind(('127.0.0.1',a.port))
    trials=10 if a.expected_step==1024 else 2
    identity={'checkpoint':str(a.checkpoint.resolve()),'checkpoint_sha256':digest(a.checkpoint),
              'base_checkpoint_sha256':digest(a.base_checkpoint),'stats_sha256':digest(a.stats),
              'roles_sha256':digest(a.roles),'step':a.expected_step,'initial_state_indices':list(range(trials)),
              'seed':42,'settle':30,'replan':10,'device':a.device,'expected_tasks':50,'expected_episodes':50*trials,
              'prompt_protocol':'historical recorded instruction; Spatial14/15 caveat retained',
              'long9':'single condition proxy; not complete compound instruction success'}
    identity['source_commit']=subprocess.run(['git','-C',str(ROOT),'rev-parse','HEAD'],capture_output=True,text=True,check=True).stdout.strip()
    identity['source_dirty']=subprocess.run(['git','-C',str(ROOT),'status','--porcelain=v1'],capture_output=True,text=True,check=True).stdout
    identity['implementation_sha256']={p.name:digest(p) for p in [Path(__file__),Path(__file__).with_name('evaluate_cf_worker.py'),a.work/'VLA-CF/eval/main_cf.py']}
    atomic(a.output/'identity.json',identity)
    env=os.environ.copy(); env['CUDA_VISIBLE_DEVICES']=a.device
    env['PYTHONPATH']=os.pathsep.join([str(ROOT/'src'),str(ROOT),str(ROOT/'experiments/libero'),
        str(a.work/'LIBERO'),str(a.work/'VLA-CF/packages/openpi-client/src'),env.get('PYTHONPATH','')])
    env['LIBERO_CONFIG_PATH']=str(a.work/'libero_config_standard')
    command=[str(a.work/'.venv/bin/python'),'-u',str(Path(__file__).resolve()),*sys.argv[1:],'--server']
    log=(a.output/'server.log').open('x')
    proc=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT)
    completed=[]
    try:
        deadline=time.monotonic()+a.startup_timeout
        while not (a.output/'server_ready.json').exists():
            if proc.poll() is not None: raise RuntimeError('Server exited; see server.log')
            if time.monotonic()>deadline: raise TimeoutError('Server startup timed out')
            time.sleep(1)
        ready=json.loads((a.output/'server_ready.json').read_text())
        if ready['checkpoint_sha256']!=identity['checkpoint_sha256']: raise ValueError('Checkpoint changed during launch')
        while True:
            try:
                with urllib.request.urlopen(f'http://127.0.0.1:{a.port}/healthz',timeout=2) as response:
                    if response.status==200: break
            except OSError:
                if proc.poll() is not None: raise RuntimeError('Server exited before binding')
                if time.monotonic()>deadline: raise TimeoutError('Server did not bind its port')
                time.sleep(1)
        cfenv=env.copy(); cfenv['LIBERO_CONFIG_PATH']=str(a.work/'libero_config_cf')
        cfenv['PYTHONPATH']=os.pathsep.join([str(a.work/'VLA-CF'),str(a.work/'VLA-CF/eval'),
                                          str(a.work/'VLA-CF/packages/openpi-client/src')])
        for suite in SUITES:
            with (a.output/f'{suite}.log').open('x') as workerlog:
                subprocess.run([str(a.work/'.venv-cf/bin/python'),str(Path(__file__).with_name('evaluate_cf_worker.py')),
                    '--work',str(a.work),'--suite',suite,'--port',str(a.port),'--trials',str(trials),
                    '--roles',str(a.roles),'--output',str(a.output/suite)],env=cfenv,stdout=workerlog,
                    stderr=subprocess.STDOUT,timeout=a.suite_timeout,check=True)
            completed.append(suite)
        summaries={suite:json.loads((a.output/suite/'summary.json').read_text()) for suite in SUITES}
        count=sum(x['completed'] for x in summaries.values())
        if count!=50*trials: raise ValueError('Incomplete evaluation coverage')
        atomic(a.output/'summary.json',{'status':'PASS','completed':count,'expected':50*trials,'suites':summaries,
                                        'research':'development comparison only','identity':identity})
    except Exception as e:
        atomic(a.output/'failure.json',{'status':'INCOMPLETE','completed_suites':completed,'error':repr(e)})
        raise
    finally:
        if proc.poll() is None:
            proc.terminate()
            try: proc.wait(timeout=20)
            except subprocess.TimeoutExpired: proc.kill(); proc.wait()
        log.close()

if __name__=='__main__':
    args=arguments()
    if args.server: server(args)
    else: run(args)
