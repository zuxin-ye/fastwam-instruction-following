#!/usr/bin/env python3
"""Audit paired CF episode coverage and compare baseline A, native B and LDS C.

Only the new B/C initial-state and BDDL hashes can establish state pairing.
Historical CSV rows establish key correspondence, not verified state identity.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

SUITES = {'object': 10, 'spatial': 15, 'long': 10, 'ood': 15}
METRICS = ('FG', 'FS', 'BG', 'BS', 'compound_FS')


def suite_name(value):
    name = str(value).removeprefix('libero_cf_')
    if name not in SUITES:
        raise ValueError(f'Unknown CF suite: {value}')
    return name


def key_for(row, panel=False):
    suite = suite_name(row['suite'])
    task = int(row['task_index']) + 1 if panel and 'task_id_1based' not in row else int(row['task_id_1based'])
    if not 1 <= task <= SUITES[suite]:
        raise ValueError(f'Invalid task ID: {suite}/{task}')
    if panel:
        return suite, task
    episode = int(row['episode_index'])
    if episode < 0:
        raise ValueError('Negative initial-state index')
    return suite, task, episode


def binary(value, optional=False):
    if optional and (value is None or value == ''):
        return None
    if isinstance(value, bool):
        return int(value)
    if str(value) not in ('0', '1'):
        raise ValueError(f'Metric must be binary 0/1: {value!r}')
    return int(value)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def baseline_rows(path):
    result = {}
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            key = key_for(row)
            if key in result:
                raise ValueError(f'Duplicate baseline episode key: {key}')
            metrics = {name: binary(row[name]) for name in METRICS[:4]}
            metrics['compound_FS'] = binary(row.get('compound_FS'), optional=True)
            if metrics['compound_FS'] is not None and key[:2] != ('long', 9):
                raise ValueError('Compound score may only be attached to Long9')
            result[key] = dict(metrics=metrics)
    return result


def evaluation_rows(root):
    root = Path(root)
    identity = json.loads((root / 'identity.json').read_text())
    step = identity.get('step')
    if step not in (128, 512, 1024):
        raise ValueError('Evaluation identity must specify checkpoint step 128/512/1024')
    summary = json.loads((root / 'summary.json').read_text())
    result = {}
    invalid_status = []
    for suite in SUITES:
        for path in sorted((root / suite / 'trajectories').glob('*.json')):
            row = json.loads(path.read_text())
            key = key_for(row)
            if key[0] != suite:
                raise ValueError(f'Wrong suite directory for {path}')
            if key in result:
                raise ValueError(f'Duplicate evaluated episode key: {key}')
            if row.get('status') != 'COMPLETE':
                invalid_status.append(list(key))
            metrics = {name: binary(row['metrics'][name]) for name in METRICS[:4]}
            metrics['compound_FS'] = binary(row.get('full_conjunction_FS'), optional=True)
            if metrics['compound_FS'] is not None and key[:2] != ('long', 9):
                raise ValueError('Compound score may only be attached to Long9')
            result[key] = dict(metrics=metrics, initial_state_sha256=row.get('initial_state_sha256'),
                               bddl_sha256=row.get('bddl_sha256'), protocol=row.get('protocol'),
                               task_description=row.get('task_description'), status=row.get('status'))
    return result, identity, summary, invalid_status


def panel_groups(path):
    panel = json.loads(Path(path).read_text())
    rows = panel.get('records', panel.get('tasks', []))
    if not isinstance(rows, list):
        raise ValueError('Panel records/tasks must be a list')
    result = {}
    for row in rows:
        key = key_for(row, panel=True)
        group = row.get('scene_id', row.get('scene_group', 'UNKNOWN')) or 'UNKNOWN'
        split = row.get('split', 'UNKNOWN') or 'UNKNOWN'
        value = dict(scene_id=str(group), split=str(split))
        if key in result and result[key] != value:
            raise ValueError(f'Panel assigns conflicting scene groups/splits: {key}')
        result[key] = value
    return result


def rates(rows, keys):
    answer = {'observed_episodes': len(set(keys) & rows.keys()), 'expected_episodes': len(keys), 'metrics': {}}
    for name in METRICS:
        selected = [rows[key]['metrics'][name] for key in keys if key in rows and rows[key]['metrics'][name] is not None
                    and rows[key].get('status', 'COMPLETE') == 'COMPLETE']
        applicable = [key for key in keys if name != 'compound_FS' or key[:2] == ('long', 9)]
        n = len(selected)
        answer['metrics'][name] = dict(successes=sum(selected), n=n, expected_n=len(applicable),
                                       rate=sum(selected)/n if n else None,
                                       status='PASS' if n == len(applicable) and n else 'UNKNOWN' if not n else 'INCOMPLETE')
    return answer


def changes(first, second, keys, state_verified):
    answer = {'pairing': 'VERIFIED_STATE_AND_PROTOCOL' if state_verified else 'KEYS_ONLY_HISTORICAL_STATES_UNKNOWN', 'metrics': {}}
    for name in METRICS:
        pairs = [(first[key]['metrics'][name], second[key]['metrics'][name]) for key in keys
                 if key in first and key in second and first[key].get('status','COMPLETE') == 'COMPLETE'
                 and second[key].get('status','COMPLETE') == 'COMPLETE'
                 and first[key]['metrics'][name] is not None and second[key]['metrics'][name] is not None]
        gain = sum(a == 1 and b == 0 for a,b in pairs)
        loss = sum(a == 0 and b == 1 for a,b in pairs)
        n = len(pairs)
        answer['metrics'][name] = dict(n=n, gains=gain, losses=loss, both_success=sum(a == b == 1 for a,b in pairs),
                                       both_failure=sum(a == b == 0 for a,b in pairs), net=gain-loss,
                                       rate_difference=(gain-loss)/n if n else None)
    return answer


def block(models, keys):
    return {'models': {name: rates(rows, keys) for name, rows in models.items()},
            'paired_changes': {'C-B': changes(models['C'],models['B'],keys,True),
                               'B-A': changes(models['B'],models['A'],keys,False)}}


def compare(baseline, b, c, panel):
    arows = baseline_rows(baseline)
    brows, bi, bs, bad_b = evaluation_rows(b)
    crows, ci, cs, bad_c = evaluation_rows(c)
    if bi['step'] != ci['step']:
        raise ValueError('B/C checkpoints are at different optimizer steps')
    trials = 10 if bi['step'] == 1024 else 2
    indices = list(range(trials))
    for identity in (bi,ci):
        if identity.get('initial_state_indices') != indices:
            raise ValueError('Initial-state indices differ from the checkpoint panel')
    for field in ('base_checkpoint_sha256','stats_sha256','roles_sha256','seed','settle','replan'):
        if field not in bi or field not in ci or bi[field] != ci[field]:
            raise ValueError(f'B/C protocol identity differs or is absent: {field}')
    expected = {(s,t,i) for s,count in SUITES.items() for t in range(1,count+1) for i in indices}
    for name,rows in (('B',brows),('C',crows)):
        if rows.keys() - expected:
            raise ValueError(f'{name} has unexpected evaluated episode keys')
    for key in expected & brows.keys() & crows.keys():
        left,right = brows[key],crows[key]
        for field in ('initial_state_sha256','bddl_sha256','protocol','task_description'):
            if left.get(field) is None or right.get(field) is None or left[field] != right[field]:
                raise ValueError(f'B/C state/input pairing differs or is absent: {key}/{field}')
        for field in ('initial_state_sha256','bddl_sha256'):
            if len(left[field]) != 64 or any(ch not in '0123456789abcdef' for ch in left[field]):
                raise ValueError(f'Invalid B/C identity hash: {key}/{field}')
        for field in ('seed','settle','replan'):
            if left['protocol'].get(field) != bi[field]:
                raise ValueError(f'Episode protocol differs from root identity: {key}/{field}')
    models = dict(A=arows,B=brows,C=crows)
    missing = {name: [list(key) for key in sorted(expected-rows.keys())] for name,rows in models.items()}
    statuses_ok = not bad_b and not bad_c and all(s.get('status')=='PASS' and s.get('completed')==len(expected)
                                                   and s.get('expected')==len(expected) for s in (bs,cs))
    missing_compound = {name: [list(key) for key in sorted(expected) if key[:2] == ('long',9)
                              and key in rows and rows[key]['metrics']['compound_FS'] is None]
                        for name,rows in (('B',brows),('C',crows))}
    complete = statuses_ok and not any(missing.values()) and not any(missing_compound.values())
    groups = panel_groups(panel)
    by_suite = {s:block(models,{k for k in expected if k[0]==s}) for s in SUITES}
    equal = {}
    for name in models:
        equal[name] = {}
        for metric in METRICS[:4]:
            cells = [by_suite[s]['models'][name]['metrics'][metric] for s in SUITES]
            equal[name][metric] = {'rate':sum(x['rate'] for x in cells)/4 if all(x['status']=='PASS' for x in cells) else None,
                                    'status':'PASS' if all(x['status']=='PASS' for x in cells) else 'INCOMPLETE'}
    scene_ids = sorted({groups.get(k[:2],{}).get('scene_id','UNKNOWN') for k in expected})
    splits = sorted({groups.get(k[:2],{}).get('split','UNKNOWN') for k in expected})
    grouping_unknown = sorted({k[:2] for k in expected if k[:2] not in groups or groups[k[:2]]['scene_id']=='UNKNOWN'})
    return {'schema_version':1,'status':'PASS' if complete else 'INCOMPLETE','checkpoint_step':bi['step'],
            'initial_state_indices':indices,'expected_episodes_per_model':len(expected),
            'coverage':{'missing':missing,'incomplete_B':bad_b,'incomplete_C':bad_c,'root_status_B':bs.get('status'),
                        'root_status_C':cs.get('status'),'missing_Long9_conjunction':missing_compound},
            'per_suite':by_suite,'overall_weighted':block(models,expected),'four_suite_equal_weight':equal,
            'scene_grouping':{'status':'UNKNOWN' if len(grouping_unknown)==50 else 'PARTIAL' if grouping_unknown else 'PASS',
                              'unknown_tasks':[list(k) for k in grouping_unknown],
                              'groups':{g:block(models,{k for k in expected if groups.get(k[:2],{}).get('scene_id','UNKNOWN')==g}) for g in scene_ids},
                              'splits':{g:block(models,{k for k in expected if groups.get(k[:2],{}).get('split','UNKNOWN')==g}) for g in splits}},
            'sources':{name:{'path':str(Path(path).resolve()),'sha256':sha256(path)} for name,path in
                       [('baseline',baseline),('panel',panel),('B_identity',Path(b)/'identity.json'),('C_identity',Path(c)/'identity.json')]},
            'limitations':['Historical A initial-state/BDDL hashes and exact execution identity are UNKNOWN; B-A gains/losses are key-corresponding descriptive counts, not verified matched-state causal evidence.',
                           'Long9 FS is the historical single-condition proxy; compound_FS is the conjunction of terminal predicates under OR termination, which can censor opportunities.',
                           'Scene split labels come only from panel records; missing/excluded tasks remain UNKNOWN. New initial positions in a trained scene are not scene-held-out generalization.',
                           '128/512 use two initial states per task; 1024 uses ten. No confidence or efficacy claim follows from checkpoint selection or episode count.']}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('baseline','b','c','panel','output'):
        p.add_argument('--'+name,type=Path,required=True)
    args=p.parse_args()
    result=compare(args.baseline,args.b,args.c,args.panel)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(result,stream,indent=2,ensure_ascii=False,allow_nan=False);stream.write('\n')
    print(json.dumps({'status':result['status'],'output':str(args.output),'step':result['checkpoint_step']}))
    return 0 if result['status']=='PASS' else 2


if __name__=='__main__':
    sys.exit(main())
