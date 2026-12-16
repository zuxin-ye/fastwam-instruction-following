#!/usr/bin/env python3
"""Fail-closed official CF rollout loop, run in the isolated CF environment."""
from __future__ import annotations
import argparse
import collections
import csv
import hashlib
import json
from pathlib import Path
import sys
import os
import subprocess
import time
import traceback
from evaluate_cf import atomic, digest, SUITES


def load_roles(path, suite):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:
        rows=[r for r in csv.DictReader(f) if r['suite']==suite]
    if sorted(int(r['task_id_1based']) for r in rows)!=list(range(1,SUITES[suite]+1)):
        raise ValueError('Missing or duplicated task roles')
    return {int(r['task_id_1based'])-1:r for r in rows}


def score(conditions, per_condition, role):
    if set(conditions)!=set(per_condition): raise ValueError('Condition coverage differs')
    faithful=role['faithful_condition']; biased=role['biased_condition']
    if faithful not in per_condition or biased not in per_condition: raise ValueError('Role not in actual conditions')
    return {'FG':bool(per_condition[faithful]['touched']), 'FS':bool(per_condition[faithful]['success']),
            'BG':bool(per_condition[biased]['touched']), 'BS':bool(per_condition[biased]['success'])}


def long9_conjunction(per_condition):
    required={'turnon flat_stove_1','on akita_black_bowl_1 flat_stove_1_cook_region'}
    if not required.issubset(per_condition): raise ValueError('Missing Long9 conjunction predicates')
    return all(bool(per_condition[c]['success']) for c in required)


def main(a):
    import numpy as np
    import imageio
    sys.path.insert(0,str(a.work/'VLA-CF/eval'))
    import main_cf as official
    from openpi_client.websocket_client_policy import WebsocketClientPolicy
    root=a.output
    if a.queue:
        from cf_queue import lane_info, claim, publish
        pending, info = lane_info(a)
        merged = a.queue / "merged" / (a.arm+"-1024") / a.suite
        root = root / f"slot_{a.slot:02d}"
    root.mkdir(parents=True,exist_ok=False)
    (root/'videos').mkdir(); (root/'trajectories').mkdir()
    roles=load_roles(a.roles,a.suite)
    name='libero_cf_'+a.suite
    suite=official.benchmark.get_benchmark_dict()[name]()
    if suite.n_tasks!=SUITES[a.suite]: raise ValueError('Actual benchmark task count differs')
    db=official._load_custom_conditions_db(name)
    client=WebsocketClientPolicy('127.0.0.1',a.port)
    total=collections.Counter(); complete=0; compound_successes=0
    for task_id in range(suite.n_tasks):
        indices = range(a.trials)
        if a.queue:
            indices = claim(a.queue, a.arm, a.suite, task_id+1,
                            pending.get(str(task_id+1), []), info)
            if not indices:
                continue
            print("CLAIM", a.arm, a.suite, task_id+1, indices, flush=True)
        task=suite.get_task(task_id); role=roles[task_id]
        bddl=Path(official.get_libero_path('bddl_files'))/task.problem_folder/task.bddl_file
        conditions=official._get_conditions_for_task(db,task.problem_folder+'/'+task.bddl_file)
        if role['faithful_condition'] not in conditions or role['biased_condition'] not in conditions:
            raise ValueError('Historical scored role missing in deployed condition database')
        states=suite.get_task_init_states(task_id)
        if len(states)<a.trials: raise ValueError('Not enough initial states')
        env,_=official._get_libero_env(task,256,42)
        try:
            # The deployed wrapper comments out set_custom_conditions; explicit
            # evaluate_conditions(conditions) needs no preset. OR termination
            # has a separate, real interface and must be installed successfully.
            env.set_success_any_conditions(conditions)
            mapping={c:official._resolve_instance_root_body_name(env,official._condition_subject_token(c)) for c in conditions}
            if any(not body for body in mapping.values()): raise ValueError('Unresolved condition-subject body')
            for index in indices:
                started=time.monotonic()
                key=f'task_{task_id+1:02d}_init_{index:02d}'
                record={'suite':name,'task_id_1based':task_id+1,'episode_index':index,
                        'task_description':role['instruction'],'deployed_bddl_language':task.language,
                        'bddl_file':task.problem_folder+'/'+task.bddl_file,'bddl_sha256':digest(bddl),
                        'initial_state_sha256':hashlib.sha256(np.ascontiguousarray(states[index]).tobytes()).hexdigest(),
                        'conditions':conditions,'notes':role.get('notes',''),'steps':[], 'replans':[], 'status':'INCOMPLETE',
                        'protocol':{'seed':42,'settle':30,'replan':10,'max_steps':{'object':280,'spatial':220,'long':500,'ood':220}[a.suite]}}
                if a.queue:
                    record["resume"] = dict(info, start_utc_epoch=time.time())
                frames=[]; touched={c:False for c in conditions}; actions=collections.deque();done=False
                try:
                    np.random.seed(42)
                    env.reset(); obs=env.set_init_state(states[index])
                    for _ in range(30): obs,_,_,_=env.step(official.LIBERO_DUMMY_ACTION)
                    max_steps=record['protocol']['max_steps']
                    for step in range(max_steps):
                        # Exactly the official CF camera orientation, resize and state representation.
                        image=np.ascontiguousarray(obs['agentview_image'][::-1,::-1])
                        wrist=np.ascontiguousarray(obs['robot0_eye_in_hand_image'][::-1,::-1])
                        image=official.image_tools.convert_to_uint8(official.image_tools.resize_with_pad(image,256,256))
                        wrist=official.image_tools.convert_to_uint8(official.image_tools.resize_with_pad(wrist,256,256))
                        frames.append(image)
                        if not actions:
                            state=np.concatenate([obs['robot0_eef_pos'],official._quat2axisangle(obs['robot0_eef_quat'].copy()),obs['robot0_gripper_qpos']])
                            infer_start=time.monotonic()
                            response=client.infer({'observation/image':image,'observation/wrist_image':wrist,
                                            'observation/state':state,'prompt':role['instruction']})
                            prediction=np.asarray(response['actions'])
                            record['replans'].append({'step':step,'client_seconds':time.monotonic()-infer_start,
                                                     'server_timing':response.get('server_timing',{})})
                            if prediction.ndim!=2 or prediction.shape[1]!=7 or len(prediction)<10 or not np.isfinite(prediction).all():
                                raise ValueError('Malformed or nonfinite action chunk')
                            actions.extend(prediction[:10])
                        action=actions.popleft()
                        obs,_,done,_=env.step(action.tolist())
                        contacts=official._get_gripper_contact_body_names(env)
                        for c in conditions: touched[c]=touched[c] or mapping[c] in contacts
                        record['steps'].append({'timestep':step+30,'action':action.tolist()})
                        if done: break
                    result=env.evaluate_conditions(conditions)
                    if set(result)!=set(conditions): raise ValueError('Missing final condition predicate results')
                    frames.append(np.ascontiguousarray(obs['agentview_image'][::-1,::-1]))
                    per={c:{'condition':c,'touched':bool(touched[c]),'success':bool(result[c])} for c in conditions}
                    record.update(status='COMPLETE',result='success' if done else 'failure',
                                  any_condition_done=bool(done),per_condition=list(per.values()),metrics=score(conditions,per,role))
                    if a.suite=='long' and task_id==8:
                        record['full_conjunction_FS']=long9_conjunction(per)
                        record['compound_limit']='Joint terminal predicates under historical OR termination; opportunity is censored'
                        compound_successes+=int(record['full_conjunction_FS'])
                except Exception as e:
                    record.update(error=repr(e),traceback=traceback.format_exc())
                    raise
                finally:
                    record['wall_seconds']=time.monotonic()-started
                    video=root/'videos'/f'{key}.mp4'
                    if frames:
                        try:
                            imageio.mimwrite(video,frames,fps=10)
                            record['video']=str(video.relative_to(root));record['video_sha256']=digest(video)
                        except Exception as e:
                            record.update(status='INCOMPLETE',video_error=repr(e))
                    else: record['video_error']='No rendered frames before failure'
                    atomic(root/'trajectories'/f'{key}.json',record)
                if record['status']!='COMPLETE': raise RuntimeError('Episode/video incomplete')
                if a.queue:
                    publish(root, merged, a.suite, task_id+1, index, role)
                total.update({k:int(v) for k,v in record['metrics'].items()});complete+=1
                print(json.dumps({'episode':key,'metrics':record['metrics'],'completed':complete}),flush=True)
        finally: env.close()
    if a.queue:
        atomic(root/"worker.json",dict(completed=complete,counts=dict(total),worker=info))
        return
    expected=SUITES[a.suite]*a.trials
    atomic(root/'summary.json',{'status':'PASS' if complete==expected else 'INCOMPLETE','completed':complete,
                               'expected':expected,'counts':dict(total),'rates':{k:total[k]/complete for k in ('FG','FS','BG','BS')},
                               'grounding_definition':'gripper contact proxy, official helper; not full grounding',
                               'long9_conjunction':({'successes':compound_successes,'n':a.trials,
                                   'limitation':'Historical OR termination can censor full compound completion'} if a.suite=='long' else None),
                               'limitations':'Spatial14/15 recorded-language scoring; Long9 single-condition proxy, not full conjunction'})

def parallel(a):
    """Separate simulator processes share one localhost model per arm."""
    config = json.loads((a.output.parent / "parallel.json").read_text())
    slots = config["slots"]
    if not isinstance(slots, int) or not 1 <= slots <= 8:
        raise ValueError("Invalid number of simulators")
    a.output.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", LP_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
    procs = []
    for slot in range(slots):
        cmd = [sys.executable, "-u", "-B", str(Path(__file__).resolve()), *sys.argv[1:],
               "--slot", str(slot)]
        with (a.output / f"slot_{slot:02d}.log").open("x") as stream:
            proc = subprocess.Popen(cmd, env=env, stdout=stream, stderr=subprocess.STDOUT)
        procs.append(proc)
    atomic(a.output / "processes.json", {"pids":[p.pid for p in procs], "started":time.time()})
    codes = [p.wait() for p in procs]
    if any(codes):
        raise RuntimeError(f"One or more simulator processes failed: {codes}")


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',type=Path,required=True);p.add_argument('--suite',choices=list(SUITES),required=True)
    p.add_argument('--roles',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--port',type=int,required=True);p.add_argument('--trials',type=int,choices=[2,10],required=True)
    p.add_argument('--queue',type=Path)
    p.add_argument('--arm',choices=('B','C'))
    p.add_argument('--slot',type=int)
    a=p.parse_args()
    if bool(a.queue)!=bool(a.arm) or (a.slot is not None and not a.queue):
        p.error("Shared evaluation requires --queue and --arm")
    if a.queue and a.slot is None:
        parallel(a)
    else:
        main(a)
