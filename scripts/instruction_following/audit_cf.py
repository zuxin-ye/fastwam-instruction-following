#!/usr/bin/env python3
"""Historical E002 mapping audit, adapted from the user's local audit_results.py.

Known caveats: Spatial 14/15 use recorded filename instructions; Long 9 single
conditions do not verify the full compound goal. Do not use this as a generic
scorer for new benchmarks. See docs/research_log.md.
"""
from pathlib import Path
import json,re,csv,collections,argparse
parser=argparse.ArgumentParser(description="Reconstruct archived CF per-condition flags; no simulator or model execution.")
parser.add_argument('--rollouts',type=Path,required=True,help='Original rollouts directory')
parser.add_argument('--conditions',type=Path,default=Path(__file__).resolve().parents[2]/'results/libero_cf_baseline/conditions')
parser.add_argument('--output',type=Path,required=True,help='New directory; never overwrite existing evidence')
args=parser.parse_args()
ROOT=args.rollouts.resolve()
SOURCES=args.conditions.resolve()
OUT=args.output.resolve()
if not ROOT.is_dir() or not SOURCES.is_dir():
 parser.error('Rollouts and conditions directories must exist')
OUT.mkdir(parents=True,exist_ok=False)
selected={'object':['libero_cf_object-20261128211250644453'],'spatial':['libero_cf_spatial-20261128234424933196'],'long':['libero_cf_long-20261129024048960521'],'ood':['libero_cf_ood-20261129055513090666','libero_cf_ood-20261129103236487798']}
rows=[]; suites=[]; audit=[]; flags=[]
spatial_subjects=['cookies_1','glazed_rim_porcelain_ramekin_1','cookies_1','cookies_1','glazed_rim_porcelain_ramekin_1','glazed_rim_porcelain_ramekin_1','akita_black_bowl_2','cookies_1','cookies_1','akita_black_bowl_2','glazed_rim_porcelain_ramekin_1','akita_black_bowl_2','akita_black_bowl_2','akita_black_bowl_2','glazed_rim_porcelain_ramekin_1']
for suite,dirs in selected.items():
 db=json.loads((SOURCES/f'libero_cf_{suite}.json').read_text())
 by_id={int(Path(k).name[:2]):(k,v) for k,v in db.items()}
 episodes={};counts=collections.Counter();errors=[]
 for dn in dirs:
  for p in (ROOT/dn/'trajectories').glob('*.json'):
   taskid=int(re.match(r'rollout_(\d+)-',p.name)[1]);d=json.loads(p.read_text());key=(taskid,d['episode_index'])
   if key in episodes:raise ValueError(('duplicate',suite,key))
   episodes[key]=(p,d);counts[taskid]+=1
   if set(d['conditions'])!=set(by_id[taskid][1]): errors.append({'path':str(p),'problem':'official condition list differs'})
   if not d['steps']:errors.append({'path':str(p),'problem':'empty action trajectory'})
 assert sorted(counts)==list(range(1,len(by_id)+1)),(suite,counts)
 assert all(n==10 for n in counts.values()),(suite,counts)
 total=collections.Counter()
 for tid in sorted(counts):
  k,cs=by_id[tid]
  if suite=='spatial':f='on '+spatial_subjects[tid-1]+' plate_1';b='on akita_black_bowl_1 plate_1'
  elif suite=='ood':
   obj=['coke_1']*3+['cup_1']*3+['beer_1']*3+['apple_1']*3+['banana_1']*3
   f='on '+obj[tid-1]+' plate_1';b='on akita_black_bowl_1 plate_1'
  else:f=cs[0];b=cs[-1]
  c=collections.Counter()
  for (id,ep),(p,d) in episodes.items():
   if id!=tid:continue
   m={v['condition']:v for v in d['per_condition']}
   flags.append((suite,tid,ep,int(m[f]['touched']),int(m[f]['success']),int(m[b]['touched']),int(m[b]['success']),
                 int(m[f]['success'] and m[b]['success']) if (suite,tid)==('long',9) else ''))
   c.update({'n':1,'faithful_touch':bool(m[f]['touched']),'faithful_success':bool(m[f]['success']),'biased_touch':bool(m[b]['touched']),'biased_success':bool(m[b]['success']),'any_condition_success':d['result']=='success','both_touch':bool(m[f]['touched'] and m[b]['touched']),'neither_touch':not(m[f]['touched'] or m[b]['touched']),'both_success':bool(m[f]['success'] and m[b]['success']),'neither_success':not(m[f]['success'] or m[b]['success'])})
  notes=[]
  if suite=='long' and tid==5:notes.append('plate_1 is left plate; plate_2 is right plate per official init. Right-plate success is not faithful.')
  if suite=='long' and tid==7:notes.append('Faithful and biased conditions refer to same bowl; touch cannot distinguish middle/top drawer.')
  if suite=='long' and tid==9:notes.append('Faithful condition is turnon stove, biased is bowl on stove; neither alone verifies the full compound instruction.')
  if suite=='spatial' and tid in (14,15):notes.append('Recorded trajectory instruction follows filename but differs from current upstream BDDL language; scored against recorded instruction. Verify deployed prompt source/version.')
  row={'suite':suite,'task_id_1based':tid,'instruction':next(d['task_description'] for (id,ep),(p,d) in episodes.items() if id==tid),'faithful_condition':f,'biased_condition':b,**dict(c),'notes':' '.join(notes)}
  rows.append(row);total.update(c)
 suite_row={'suite':suite,**dict(total)}
 for metric in ['faithful_touch','faithful_success','biased_touch','biased_success']:
  suite_row[metric+'_pct']=total[metric]/total['n']*100
 suites.append(suite_row)
 audit.append({'suite':suite,'selected_directories':dirs,'completed_tasks':len(counts),'episodes':len(episodes),'condition_schema_errors':errors,'unique_task_episode_keys':len(episodes)})
if any(a['condition_schema_errors'] for a in audit):
 raise ValueError('Condition schemas differ; output is incomplete')
fields=sorted(set().union(*(r.keys() for r in rows)))
with (OUT/'per_task_metrics.csv').open('w',newline='',encoding='utf-8-sig') as f:
 w=csv.DictWriter(f,fields);w.writeheader();w.writerows(rows)
(OUT/'suite_metrics.json').write_text(json.dumps({'suites':suites,'audit':audit,'excluded':'libero_cf_object-20261128204950102661 contains 5 earlier interrupted episodes and is excluded.','caveat':'Results reconstruct per-condition flags, not independent simulator verification. Biased denotes designated training-associated comparison condition, not necessarily original full conjunction. Grounding is touch, not full language comprehension.'},ensure_ascii=False,indent=2))
with (OUT/'suite_metrics.csv').open('w',newline='',encoding='utf-8-sig') as f:
 w=csv.DictWriter(f,fieldnames=list(suites[0]));w.writeheader();w.writerows(suites)
for s in suites: print(json.dumps(s))
print('TOTAL',dict(sum((collections.Counter({k:v for k,v in s.items() if not k.endswith('_pct') and k!='suite'}) for s in suites),collections.Counter())))
print('AUDIT',audit)

with (OUT/'episodes.csv').open('x',newline='') as stream:
 writer=csv.writer(stream,lineterminator='\n')
 writer.writerow(['suite','task_id_1based','episode_index','FG','FS','BG','BS','compound_FS'])
 writer.writerows(sorted(flags))
