#!/usr/bin/env python3
"""Publish complete merged 1024-step CF panels once, under a shared mkdir lock.

Incomplete panels and an existing lock are normal no-op results. This program
never launches a model, copies episodes, reclaims stale locks or overwrites a
published result. The queue must reside on a filesystem with atomic mkdir/link.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import sys
import tempfile
import traceback
from datetime import datetime, timezone
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_cf import SUITES, binary, compare, key_for

LONG9_PREDICATES = {'turnon flat_stove_1', 'on akita_black_bowl_1 flat_stove_1_cook_region'}
LIMITATIONS = ('Spatial14/15 use recorded-language scoring. Long9 FS is the historical single-condition proxy; '
               'full conjunction records terminal predicates under historical OR termination, which can censor completion.')


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()


def publish_once(path, data):
    """Atomic complete-file publication, with exclusive destination creation."""
    path = Path(path)
    if path.exists():
        if json.loads(path.read_text()) != data:
            raise ValueError(f'Refusing to overwrite a different published artifact: {path}')
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.' + path.name + '.', suffix='.tmp', dir=path.parent)
    temporary = Path(temporary)
    try:
        with os.fdopen(fd, 'w') as stream:
            json.dump(data, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError:
            if json.loads(path.read_text()) != data:
                raise ValueError(f'Concurrent conflicting artifact: {path}')
            return False
        return True
    finally:
        temporary.unlink(missing_ok=True)


def episode_paths(root):
    for suite, count in SUITES.items():
        for task in range(1, count + 1):
            for index in range(10):
                stem = f'task_{task:02d}_init_{index:02d}'
                yield (suite, task, index), root / suite / 'trajectories' / (stem + '.json'), root / suite / 'videos' / (stem + '.mp4')


def ready_panels(roots):
    """Check readiness without publishing partial aggregates or failure markers."""
    records = {}
    missing = {}
    for arm, root in roots.items():
        pending = []
        rows = {}
        if not (root / 'identity.json').is_file():
            pending.append('identity.json')
        for key, trajectory, video in episode_paths(root):
            if not trajectory.is_file() or not video.is_file():
                pending.append(list(key)); continue
            try:
                record = json.loads(trajectory.read_text())
            except json.JSONDecodeError:
                pending.append(list(key)); continue
            if record.get('status') != 'COMPLETE':
                pending.append(list(key)); continue
            rows[key] = (record, trajectory, video)
        if pending:
            missing[arm] = {'pending_count':len(pending), 'examples':pending[:12]}
        records[arm] = rows
    return records, missing


def audit_arm(root, rows):
    identity = json.loads((root / 'identity.json').read_text())
    if identity.get('step') != 1024 or identity.get('initial_state_indices') != list(range(10)):
        raise ValueError(f'Not the final 1024-step, ten-initial-state panel: {root}')
    expected_paths = {path for _, path, _ in episode_paths(root)}
    actual_paths = {p for suite in SUITES for p in (root / suite / 'trajectories').glob('*.json')}
    if actual_paths != expected_paths:
        raise ValueError(f'Unexpected, duplicate or missing trajectory filenames: {root}')
    summaries = {}
    for suite, count in SUITES.items():
        counts = {name:0 for name in ('FG','FS','BG','BS')}
        conjunction = 0
        for key, (record, path, video) in rows.items():
            if key[0] != suite:
                continue
            if key_for(record) != key:
                raise ValueError(f'Episode key does not match its unique filename: {path}')
            relative_video = 'videos/' + video.name
            if record.get('video') != relative_video or video.stat().st_size <= 0:
                raise ValueError(f'Wrong or empty episode video: {path}')
            if record.get('video_sha256') != digest(video):
                raise ValueError(f'Episode video SHA256 differs: {path}')
            for name in counts:
                counts[name] += binary(record['metrics'][name])
            if key[:2] == ('long',9):
                full = binary(record.get('full_conjunction_FS'))
                conditions = record.get('per_condition', [])
                per = {item['condition']:item for item in conditions}
                if len(per) != len(conditions) or not LONG9_PREDICATES.issubset(per):
                    raise ValueError(f'Missing or duplicate Long9 conjunction predicates: {path}')
                computed = all(binary(per[name]['success']) for name in LONG9_PREDICATES)
                if full != int(computed):
                    raise ValueError(f'Long9 conjunction flag differs from actual predicates: {path}')
                conjunction += full
        n = count * 10
        summaries[suite] = {'status':'PASS','completed':n,'expected':n,'counts':counts,
                            'rates':{name:value/n for name,value in counts.items()},
                            'grounding_definition':'gripper contact proxy, not full grounding',
                            'long9_conjunction':{'successes':conjunction,'n':10,
                                'limitation':'Historical OR termination can censor full compound completion'} if suite == 'long' else None,
                            'limitations':LIMITATIONS}
    summary = {'status':'PASS','completed':500,'expected':500,'suites':summaries,
               'research':'development comparison only','identity':identity,
               'limitations':LIMITATIONS,'video_sha256_audit':'PASS (500/500)'}
    return summaries, summary


def finalize(queue, baseline, panel):
    queue = Path(queue).resolve()
    queue.mkdir(parents=True, exist_ok=True)
    lock = queue / '.finalize-1024.lock'
    try:
        lock.mkdir()
    except FileExistsError:
        return {'status':'BUSY','lock':str(lock)}
    owner = lock / 'owner.json'
    try:
        owner.write_text(json.dumps({'pid':os.getpid(),'host':socket.gethostname(),
                                     'started_at':datetime.now(timezone.utc).isoformat()}))
        roots = {arm:queue/'merged'/f'{arm}-1024' for arm in ('B','C')}
        records, missing = ready_panels(roots)
        if missing:
            return {'status':'WAITING','pending':missing}
        audited = {arm:audit_arm(root,records[arm]) for arm,root in roots.items()}
        # Stage only lightweight views. Validate baseline, pairing and scene
        # grouping before the first real summary is published.
        with tempfile.TemporaryDirectory(prefix='.finalize-view-', dir=queue) as temporary:
            views = {}
            for arm, root in roots.items():
                view = Path(temporary)/arm; view.mkdir(); views[arm]=view
                (view/'identity.json').symlink_to(root/'identity.json')
                for suite in SUITES:
                    dest = view/suite; dest.mkdir()
                    (dest/'trajectories').symlink_to(root/suite/'trajectories', target_is_directory=True)
                (view/'summary.json').write_text(json.dumps(audited[arm][1]))
            comparison = compare(baseline, views['B'], views['C'], panel)
        if comparison['status'] != 'PASS':
            raise ValueError('Final comparison did not establish complete scoring and pair coverage')
        for arm, root in roots.items():
            comparison['sources'][arm+'_identity']['path'] = str(root/'identity.json')
        # Validate any previously published artifacts before publishing any new
        # artifact, making interrupted publication safely repeatable.
        publications = []
        for arm, root in roots.items():
            suites, summary = audited[arm]
            publications.extend((root/suite/'summary.json', value) for suite,value in suites.items())
            publications.append((root/'summary.json',summary))
        publications.append((queue/'comparison-1024.json',comparison))
        for path, value in publications:
            if path.exists() and json.loads(path.read_text()) != value:
                raise ValueError(f'Refusing to overwrite a different published artifact: {path}')
        published = sum(publish_once(path,value) for path,value in publications)
        return {'status':'FINALIZED','published_files':published,'episodes_per_arm':500,
                'comparison':str(queue/'comparison-1024.json')}
    except Exception as error:
        failure = {'status':'FAIL','host':socket.gethostname(),'pid':os.getpid(),
                   'time':datetime.now(timezone.utc).isoformat(),'error':repr(error),'traceback':traceback.format_exc()}
        publish_once(queue/f'finalize-failure-{uuid4().hex}.json',failure)
        raise
    finally:
        owner.unlink(missing_ok=True)
        lock.rmdir()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--queue',type=Path,required=True)
    p.add_argument('--baseline',type=Path,required=True)
    p.add_argument('--panel',type=Path,required=True)
    args=p.parse_args()
    print(json.dumps(finalize(args.queue,args.baseline,args.panel)))
    return 0


if __name__=='__main__':
    sys.exit(main())
