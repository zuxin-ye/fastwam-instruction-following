#!/usr/bin/env python3
"""Offline documentation/evidence integrity checks; never launch GPU work."""
import csv
import json
import math
from pathlib import Path
import re
import sys
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[2]
COUNTS = ('faithful_touch', 'faithful_success', 'biased_touch', 'biased_success')


def check(root):
    errors = []
    def require(condition, message):
        if not condition:
            errors.append(message)

    docs = [root/'README.md', root/'README_zh.md', root/'AGENTS.md', *sorted((root/'docs').glob('*.md'))]
    for path in docs:
        require(path.is_file(), f'Missing document: {path.relative_to(root)}')
        if not path.is_file():
            continue
        if path.name != 'AGENTS.md':
            peer = path.with_name(path.stem[:-3]+'.md' if path.stem.endswith('_zh') else path.stem+'_zh.md')
            require(peer.is_file(), f'Missing translation: {peer.relative_to(root)}')
        prose = re.sub(r'```.*?```', '', path.read_text(), flags=re.S)
        for target in re.findall(r'!?\[[^\]]*\]\(([^)]+)\)', prose):
            target = target.strip().strip('<>')
            parsed = urlsplit(target)
            if parsed.scheme or not parsed.path:
                continue
            resolved = (path.parent/unquote(parsed.path)).resolve()
            require(resolved.is_relative_to(root.resolve()) and resolved.exists(),
                    f'Broken local link: {path.relative_to(root)} -> {target}')

    base = root/'results/libero_cf_baseline'
    data = json.loads((base/'suite_metrics.json').read_text())
    def rows(path):
        with path.open(encoding='utf-8-sig', newline='') as f:
            return list(csv.DictReader(f))
    tasks = rows(base/'per_task_metrics.csv')
    suites = data['suites']
    require(len({s['suite'] for s in suites}) == len(suites), 'Duplicate suites')
    require(set(t['suite'] for t in tasks) == set(s['suite'] for s in suites), 'Task/suite sets differ')
    keys = [(t['suite'], t['task_id_1based']) for t in tasks]
    require(len(keys) == len(set(keys)), 'Duplicate suite/task keys')
    for suite in suites:
        name = suite['suite']
        subset = [t for t in tasks if t['suite'] == name]
        for metric in ('n', *COUNTS):
            require(sum(int(t[metric]) for t in subset) == suite[metric], f'{name}: inconsistent {metric}')
        require(suite['n'] > 0, f'{name}: empty denominator')
        for metric in COUNTS:
            require(0 <= suite[metric] <= suite['n'], f'{name}: invalid {metric} count')
            if suite['n'] > 0:
                require(math.isclose(suite[metric+'_pct'], 100*suite[metric]/suite['n'], abs_tol=1e-8),
                        f'{name}: inconsistent {metric} percentage')
        for task in subset:
            n = int(task['n'])
            require(n > 0 and all(0 <= int(task[m]) <= n for m in COUNTS), f'{name}: invalid task counts')
            require(int(task['faithful_success']) <= int(task['faithful_touch']) and
                    int(task['biased_success']) <= int(task['biased_touch']), f'{name}: success exceeds contact')
        audits = [a for a in data['audit'] if a['suite'] == name]
        require(len(audits) == 1, f'{name}: missing/duplicate audit')
        if len(audits) == 1:
            a = audits[0]
            require(a['episodes'] == a['unique_task_episode_keys'] == suite['n'] and
                    a['completed_tasks'] == len(subset) and not a['condition_schema_errors'], f'{name}: incomplete audit')
    suite_csv = rows(base/'suite_metrics.csv')
    require(len(suite_csv) == len(suites) and len({r['suite'] for r in suite_csv}) == len(suites), 'Suite CSV coverage differs')
    for row in suite_csv:
        found = next((s for s in suites if s['suite'] == row['suite']), None)
        require(found is not None, f'Unexpected CSV suite: {row["suite"]}')
        if found:
            for metric in ('n', *COUNTS):
                require(int(row[metric]) == found[metric], f'Suite CSV differs: {row["suite"]}/{metric}')
    index = rows(root/'results/experiment_index.csv')
    require(len({r['experiment_id'] for r in index}) == len(index), 'Duplicate experiment IDs')
    for row in index:
        n, success = int(row['episodes']), int(row['successes'])
        require(n > 0 and 0 <= success <= n, f'Invalid indexed counts: {row["experiment_id"]}')
        require(bool(row['code_commit']) and bool(row['checkpoint_sha256']), 'Use explicit UNKNOWN for missing provenance')
        evidence = (root/row['evidence']).resolve()
        require(evidence.is_relative_to(root.resolve()) and evidence.is_file(), f'Missing indexed evidence: {row["evidence"]}')
    cf = [r for r in index if r['experiment_id'] == 'E002']
    require(len(cf) == 1, 'Missing historical E002')
    if len(cf) == 1:
        for column, key in [('episodes', 'n'), ('successes', 'faithful_success'), ('biased_successes', 'biased_success')]:
            require(int(cf[0][column]) == sum(s[key] for s in suites), f'E002 index mismatch: {column}')
    return errors


def main():
    try:
        errors = check(ROOT)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f'FAIL: malformed or missing maintenance input: {exc}', file=sys.stderr)
        return 1
    if errors:
        for error in errors:
            print('FAIL:', error, file=sys.stderr)
        return 1
    print('PASS: bilingual document pairs, local links, historical task/suite/index consistency.')
    print('Scope: offline integrity only; prompts, videos, GPU execution and policy quality NOT_RUN.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
