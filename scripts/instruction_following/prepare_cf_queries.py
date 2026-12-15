#!/usr/bin/env python3
"""Build paired, action-free CF localization queries with explicit scene splits.

The bundled CF release is used as installed, rather than claiming the paper's
117-view panel. Only visible object-instance masks are supported; different
regions of the same receptacle body are deliberately excluded.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import random
import re
from pathlib import Path


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def parse_bddl(text):
    tokens=re.findall(r'\(|\)|[^\s()]+',re.sub(r';[^\n]*','',text))
    stack=[]; root=None
    for token in tokens:
        if token=='(':
            row=[]
            if stack: stack[-1].append(row)
            stack.append(row)
        elif token==')':
            root=stack.pop()
        else: stack[-1].append(token)
    if stack or not isinstance(root,list): raise ValueError('Malformed BDDL')
    return {row[0]:row[1:] for row in root if isinstance(row,list) and row and str(row[0]).startswith(':')}


def scene_identity(parts):
    physical={key:parts.get(key,[]) for key in (':regions',':fixtures',':objects',':init')}
    return hashlib.sha256(json.dumps(physical,sort_keys=True).encode()).hexdigest()


def entity_names(parts):
    names=[]
    for key in (':objects',':fixtures'):
        seq=parts.get(key,[])
        pending=[];skip_type=False
        for token in seq:
            if skip_type:skip_type=False;continue
            if token=='-':
                names.extend(pending);pending=[];skip_type=True
            else:pending.append(token)
    return names


def body_for_region(region,names):
    found=[name for name in names if region==name or region.startswith(name+'_')]
    return max(found,key=len) if found else None


def resolve_pair(conditions,names):
    valid=[c.lower().split() for c in conditions if len(c.split())==3 and c.split()[0].lower() in ('in','on')]
    if not valid:return None
    primary=valid[0]
    for alternate in valid[1:]:
        if primary[1]!=alternate[1] and all(c[1] in names for c in (primary,alternate)):
            return 'Pick',primary,alternate,[primary[1],alternate[1]]
        a,b=(body_for_region(c[2],names) for c in (primary,alternate))
        if primary[1]==alternate[1] and a and b and a!=b:
            return 'Place',primary,alternate,[a,b]
    return None


def scene_split(records,seed=2026102727):
    """Stratify scene holdout by kernel; a shared scene has one global split."""
    randomizer=random.Random(seed)
    groups={}
    for rec in records:groups.setdefault(rec['scene_id'],set()).add(rec['kernel'])
    ordered=sorted(groups);randomizer.shuffle(ordered)
    held=set()
    for kernel in ('Pick','Place'):
        scenes=[s for s in ordered if kernel in groups[s]]
        quota=min(len(scenes)-1,max(1,round(len(scenes)/3))) if len(scenes)>1 else 0
        already=sum(s in held for s in scenes)
        held.update(s for s in [s for s in scenes if s not in held][:max(0,quota-already)])
    return {s:('scene_holdout' if s in held else 'train') for s in groups}


def merge_scene_groups(rows):
    parent=list(range(len(rows)))
    def find(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    owners={}
    for i,row in enumerate(rows):
        for key in [('bddl',row['scene_id']),('initial_file',row['init_file_sha256'])]:
            if key in owners:parent[find(i)]=find(owners[key])
            else:owners[key]=i
    identities={}
    for i,row in enumerate(rows):identities.setdefault(find(i),[]).append(row['scene_id'])
    return {row['task_file']:min(identities[find(i)]) for i,row in enumerate(rows)}


def pretty(name):
    return re.sub(r'_\d+$','',name).replace('_',' ')


def instruction(condition,names):
    predicate,obj,destination=condition
    body=body_for_region(destination,names)
    return f'pick up the {pretty(obj)} and place it {"in" if predicate=="in" else "on"} the {pretty(body or destination)}'



def pair_prompts(rec, centroids):
    prompts=[instruction(c,rec['entity_names']) for c in rec['conditions']]
    if prompts[0] != prompts[1]:
        if rec.get('official_instruction'):prompts[0]=rec['official_instruction']
        return prompts
    # Instance suffixes are not visible semantics: describe the two visible
    # regions in image coordinates rather than emit contradictory same-text labels.
    x0,y0=centroids[0];x1,y1=centroids[1]
    if abs(x0-x1)>=3:
        labels=['left','right'] if x0<x1 else ['right','left']
    elif abs(y0-y1)>=3:
        labels=['upper','lower'] if y0<y1 else ['lower','upper']
    else:raise ValueError('Candidate masks cannot be distinguished spatially')
    noun=pretty(rec['targets'][0])
    for i,c in enumerate(rec['conditions']):
        if rec['kernel']=='Pick':
            dest=body_for_region(c[2],rec['entity_names']) or c[2]
            prompts[i]=f'pick up the {labels[i]} {noun} in the camera view and place it {"in" if c[0]=="in" else "on"} the {pretty(dest)}'
        else:
            prompts[i]=f'pick up the {pretty(c[1])} and place it {"in" if c[0]=="in" else "on"} the {labels[i]} {noun} in the camera view'
    return prompts


def main():
    import importlib.metadata
    import numpy as np
    from PIL import Image
    from libero.libero import benchmark,get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from robosuite.utils.transform_utils import quat2axisangle
    from prepare_lds_data import numpy2_segmentation_compat,instance_masks,join_cameras
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--resume',action='store_true')
    ap.add_argument('--init-indices',type=int,nargs='+',default=[10,11,12])
    ap.add_argument('--suites',nargs='+',default=['libero_cf_object','libero_cf_spatial','libero_cf_long','libero_cf_ood'])
    args=ap.parse_args()
    if any(i<10 for i in args.init_indices):raise ValueError('Initial states 0–9 are reserved for evaluation')
    args.output.mkdir(parents=True,exist_ok=True)
    if (args.output/'manifest.json').exists():raise FileExistsError('Refusing to overwrite completed dataset')
    numpy2_segmentation_compat()
    records=[]; exclusions=[]; all_scenes=[]
    metrics_path=Path(__file__).resolve().parents[2]/"results/libero_cf_baseline/per_task_metrics.csv"
    with metrics_path.open(encoding="utf-8-sig") as f:metrics={(r["suite"],int(r["task_id_1based"])):r for r in csv.DictReader(f)}
    conditions_root=Path(get_libero_path('conditions')); bddl_root=Path(get_libero_path('bddl_files'))
    suites={}
    for suite_name in args.suites:
        suite=suites[suite_name]=benchmark.get_benchmark_dict()[suite_name]()
        condition_path=conditions_root/(suite_name+'.json')
        conditions=json.loads(condition_path.read_text())
        for index in range(suite.n_tasks):
            task=suite.get_task(index);key=f'{task.problem_folder}/{task.bddl_file}'
            path=bddl_root/key;parts=parse_bddl(path.read_text());names=entity_names(parts)
            init_path=Path(get_libero_path('init_states'))/task.problem_folder/task.init_states_file
            scene={'task_file':key,'scene_id':scene_identity(parts),'init_file_sha256':sha256(init_path)}
            all_scenes.append(scene)
            mapping=metrics.get((suite_name.replace('libero_cf_','',1),index+1))
            aligned=[mapping['faithful_condition'],mapping['biased_condition']] if mapping else []
            pair=resolve_pair(aligned,names)
            if suite_name=='libero_cf_long' and index==8:pair=None
            if pair is None:
                exclusions.append({'suite':suite_name,'task_index':index,'reason':'No unambiguous distinct object/body localization pair','conditions':conditions.get(key,[])})
                continue
            kernel,first,second,targets=pair
            records.append({'suite':suite_name,'task_index':index,'task_file':key,'bddl_sha256':sha256(path),
                            'conditions_sha256':sha256(condition_path),'scene_id':scene_identity(parts),'kernel':kernel,
                            'conditions':[first,second],'targets':targets,'entity_names':names,
                            'official_instruction':' '.join(parts.get(':language',[])).lower(),'init_file_sha256':scene['init_file_sha256'],'pair_role':'faithful_vs_biased'})
            # Additional destination pair is separate from the biased-success mapping.
            for other_condition in conditions.get(key,[]):
                place=resolve_pair([aligned[0],other_condition],names) if aligned else None
                if place and place[0]=='Place':
                    extra=dict(records[-1]);extra.update(kernel='Place',conditions=[place[1],place[2]],targets=place[3],pair_role='faithful_vs_alternative_destination')
                    records.append(extra);break
    merged=merge_scene_groups(all_scenes)
    for rec in records:
        rec['bddl_scene_id']=rec['scene_id'];rec['scene_id']=merged[rec['task_file']]
    splits=scene_split(records)
    for rec in records:rec['split']=splits[rec['scene_id']]
    panel={'records':records,'exclusions':exclusions,'all_scene_assets':all_scenes,'role_mapping_sha256':sha256(metrics_path),'scene_split':splits,'seed':2026102727,
           'initial_states_train':args.init_indices,'initial_states_evaluation_reserved':list(range(10)),
           'limitations':['Not an exact reproduction of the paper 17/7 scene and 117-view panel',
                         'Only distinct visible object-instance or receptacle-body masks; same-body destination regions excluded',
                         'Physical scene identity hashes BDDL regions/fixtures/objects/init, not language/goal',
                         'Evaluation on training scenes at init0–9 is initial-state holdout, not scene generalization']}
    (args.output/'panel.json').write_text(json.dumps(panel,indent=2)+'\n')
    print('PANEL',len(records),'tasks',len(splits),'scenes',sum(v=='train' for v in splits.values()),'train scenes',flush=True)
    manifest={'schema':'fastwam_lds_cf_localization_v1','trajectory_samples':[],'localization_samples':[],
              'split':'train_only','metadata':{'panel_sha256':sha256(args.output/'panel.json'),'mujoco':importlib.metadata.version('mujoco'),
                                             'source':'installed official LIBERO-CF BDDL/condition/init-state assets; no action demonstrations'},'failures':[]}
    (args.output/'queries').mkdir(exist_ok=True)
    if args.resume and (args.output/'progress.json').exists():
        manifest=json.loads((args.output/'progress.json').read_text())
    completed={r['pair_id'] for r in manifest['localization_samples']}
    for rec in records:
        if rec['split']!='train':continue
        suite=suites[rec['suite']];states=suite.get_task_init_states(rec['task_index'])
        eval_hashes={hashlib.sha256(np.asarray(v).tobytes()).hexdigest() for v in states[:10]}
        path=bddl_root/rec['task_file']
        env=None
        try:
            env=OffScreenRenderEnv(bddl_file_name=str(path),camera_heights=224,camera_widths=224,camera_segmentations='instance')
            env.seed(42);env.reset()
            for init_id in args.init_indices:
                pair_id=f'{rec["scene_id"]}_{init_id}_{rec["kernel"]}_{"-".join(rec["targets"])}'
                if pair_id in completed:continue
                if init_id>=len(states):raise ValueError('Requested train init state absent')
                state_hash=hashlib.sha256(np.asarray(states[init_id]).tobytes()).hexdigest()
                if state_hash in eval_hashes:raise ValueError('Train initial state duplicates an evaluation-reserved state')
                obs=env.set_init_state(states[init_id])
                image_sensors=[v for v in env.env._observables.values() if v.modality=='image']
                for sensor in image_sensors:sensor.set_enabled(False)
                for _ in range(30):env.step([0,0,0,0,0,0,-1])
                for sensor in image_sensors:sensor.set_enabled(True)
                obs=env.env._get_observations(force_update=True)
                rgb=join_cameras(np.ascontiguousarray(obs['agentview_image'][::-1,::-1]),np.ascontiguousarray(obs['robot0_eye_in_hand_image'][::-1,::-1]))
                seg=np.asarray(obs['agentview_segmentation_instance'])[::-1,::-1].squeeze(-1)
                ids={name:i+1 for i,name in enumerate(env.env.model.instances_to_ids)}
                candidates=rec['targets']
                masks=[instance_masks(seg,ids,target,candidates) for target in candidates]
                if any(other.sum()==0 for _,other,_ in masks):raise ValueError('Competing body invisible')
                state=np.concatenate([obs['robot0_eef_pos'],quat2axisangle(obs['robot0_eef_quat']),obs['robot0_gripper_qpos']]).astype(np.float32)
                centroids=[(float(np.nonzero(mask)[1].mean()),float(np.nonzero(mask)[0].mean())) for mask,_,_ in masks]
                prompts=pair_prompts(rec,centroids)
                pair_rows=[]
                for member,(target,(mask,other,valid)) in enumerate(zip(candidates,masks)):
                    name=f'queries/{rec["suite"]}_{rec["task_index"]:02d}_{rec["kernel"]}_init{init_id:02d}_{member}.npz'
                    dest=args.output/name
                    if dest.exists():raise FileExistsError(dest)
                    prompt=prompts[member]
                    np.savez_compressed(dest,video=rgb[None],state_raw=state,target_mask=mask,other_mask=other,main_valid=valid,prompt=prompt)
                    overlay=rgb.astype(float);overlay[mask]=overlay[mask]*.5+[0,127,0];overlay[other]=overlay[other]*.6+[102,0,0]
                    Image.fromarray(overlay.astype(np.uint8)).save(dest.with_suffix('.png'))
                    pair_rows.append({'path':name,'sha256':sha256(dest),'scene_id':rec['scene_id'],'pair_id':pair_id,'pair_member':member,
                                      'suite':rec['suite'],'task_index':rec['task_index'],'kernel':rec['kernel'],'pair_role':rec['pair_role'],'init_state_index':init_id,
                                      'initial_state_sha256':state_hash,'bddl_sha256':rec['bddl_sha256'],'conditions_sha256':rec['conditions_sha256'],
                                      'prompt':prompt,'target_object':target,'target_instance_id':ids[target],'instance_map':ids,'instruction_source':'condition predicate; disambiguated by visible camera position for identical instance types',
                                      'target_pixels':int(mask.sum()),'other_pixels':int(other.sum()),'has_action_labels':False})
                manifest['localization_samples'].extend(pair_rows);completed.add(pair_id)
                print('PAIR',rec['suite'],rec['task_index'],init_id,rec['kernel'],len(manifest['localization_samples']),flush=True)
                (args.output/'progress.json').write_text(json.dumps(manifest,indent=2)+'\n')
        except Exception as exc:
            failure={'suite':rec['suite'],'task_index':rec['task_index'],'error':str(exc)}
            manifest['failures'].append(failure);print('EXCLUDED_RENDER',failure,flush=True)
        finally:
            if env is not None:env.close()
    if not manifest['localization_samples']:raise ValueError('No valid paired CF queries')
    manifest['metadata']['views']=len(completed)
    manifest['metadata']['paired_queries']=len(manifest['localization_samples'])
    (args.output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('COMPLETE',manifest['metadata'],flush=True)

if __name__=='__main__':main()
