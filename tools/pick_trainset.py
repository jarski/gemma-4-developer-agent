#!/usr/bin/env python3
"""Select SWE-rebench tasks for the LoRA training pool (PLAN.md W4).

Training tasks must come from repositories that neither the unseen-repo dev set nor the public
tasks use, so dev-set results stay a held-out measure. From nebius/SWE-rebench (filtered split)
and the 2025_01-09 leaderboard months, keep tasks that:
  - were created on or after --since (older snapshots rarely install under the sandbox's Python 3.13);
  - change 1-4 non-test files and at most --max-lines lines in the reference patch;
  - have an install command and a problem statement of at least 100 characters;
then take one task per repository (the one whose patch size is closest to the median), and a
second task per repository only if --per-repo allows it, up to --n tasks. Writes JSON lines with the
fields tools/kaggle_devset.py reads.

  ~/gemma4-work/venv/bin/python -I tools/pick_trainset.py ~/gemma4-work/trainset_src \\
      --exclude ~/gemma4-work/devset_src/rebench_selected.jsonl --n 900 \\
      --out ~/gemma4-work/trainset_src/train_selected.jsonl
A second pool takes the tasks left in the same repositories (--skip the first pool, --per-repo 50).
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import re
from pathlib import Path

PUBLIC_REPOS = {'tiangolo/fastapi', 'fastapi/fastapi', 'textualize/rich', 'psf/requests', 'encode/httpx'}
FIELDS = ('instance_id', 'repo', 'base_commit', 'patch', 'test_patch', 'problem_statement', 'hints_text',
          'created_at', 'install_config', 'FAIL_TO_PASS', 'PASS_TO_PASS')
TEST_PATH = re.compile(r'(^|/)(tests?|testing)/|(^|/)test_[^/]*\.py$|_test\.py$|(^|/)conftest\.py$')


def patch_stats(patch: str) -> tuple[int, int]:
    """(non-test files changed, lines added + removed in them)."""
    files, lines, current_is_test = set(), 0, False
    for line in patch.splitlines():
        if line.startswith('diff --git '):
            path = line.split(' b/', 1)[-1]
            current_is_test = bool(TEST_PATH.search(path))
            if not current_is_test:
                files.add(path)
        elif not current_is_test and line[:1] in '+-' and not line.startswith(('+++', '---')):
            lines += 1
    return len(files), lines


def load_rows(src: Path) -> list[dict]:
    import pyarrow.parquet as pq

    rows = []
    for f in sorted(src.glob('*.parquet')):
        for r in pq.read_table(f).to_pylist():
            r['_source'] = f.stem
            rows.append(r)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('src', type=Path, help='folder with the SWE-rebench parquet files')
    ap.add_argument('--exclude', type=Path, action='append', default=[],
                    help='JSON lines of tasks whose repositories are held out (the dev-set source)')
    ap.add_argument('--skip', type=Path, action='append', default=[],
                    help='JSON lines of tasks picked before (an earlier pool): skip those tasks, not their repositories')
    ap.add_argument('--since', default='2023-01-01')
    ap.add_argument('--max-lines', type=int, default=200)
    ap.add_argument('--per-repo', type=int, default=1)
    ap.add_argument('--n', type=int, default=900)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()

    held_out = set(PUBLIC_REPOS)
    for f in args.exclude:
        for line in f.read_text().splitlines():
            if line.strip():
                held_out.add(json.loads(line)['repo'].lower())
    skip = {json.loads(line)['instance_id'] for f in args.skip for line in f.read_text().splitlines() if line.strip()}
    rows = load_rows(args.src)
    why = collections.Counter()
    by_repo: dict[str, list[dict]] = collections.defaultdict(list)
    seen = set()
    for r in rows:
        repo = (r.get('repo') or '').lower()
        if r['instance_id'] in seen:
            why['duplicate'] += 1
            continue
        seen.add(r['instance_id'])
        if r['instance_id'] in skip:
            why['picked before'] += 1
            continue
        if repo in held_out:
            why['held-out repo'] += 1
            continue
        if str(r.get('created_at') or '') < args.since:
            why['too old'] += 1
            continue
        cfg = r.get('install_config') or {}
        if isinstance(cfg, str):
            cfg = json.loads(cfg)
        if not cfg.get('install'):
            why['no install command'] += 1
            continue
        if len(r.get('problem_statement') or '') < 100:
            why['short statement'] += 1
            continue
        files, lines = patch_stats(r.get('patch') or '')
        if not 1 <= files <= 4 or lines > args.max_lines:
            why['patch size'] += 1
            continue
        r['install_config'] = cfg
        r['_lines'] = lines
        by_repo[repo].append(r)
    median = sorted(x['_lines'] for v in by_repo.values() for x in v)[len([1 for v in by_repo.values() for _ in v]) // 2]
    rng = random.Random(args.seed)
    picks: list[dict] = []
    for rank in range(args.per_repo):
        layer = []
        for repo, cands in by_repo.items():
            cands = sorted(cands, key=lambda x: (abs(x['_lines'] - median), x['instance_id']))
            if rank < len(cands):
                layer.append(cands[rank])
        rng.shuffle(layer)
        picks += layer
    picks = picks[:args.n]
    with open(args.out, 'w') as f:
        for r in picks:
            out = {k: r.get(k) for k in FIELDS}
            out['created_at'] = str(out['created_at'])
            out['source'] = r['_source']
            f.write(json.dumps(out, default=str) + '\n')
    print(f'{len(rows)} rows; excluded: {dict(why)}')
    print(f'{sum(len(v) for v in by_repo.values())} eligible tasks in {len(by_repo)} repositories; '
          f'median patch {median} lines')
    print(f'wrote {len(picks)} tasks from {len({p["repo"].lower() for p in picks})} repositories to {args.out}')
    print('sources:', dict(collections.Counter(p['_source'] for p in picks)))
    print('years:', dict(sorted(collections.Counter(str(p['created_at'])[:4] for p in picks).items())))


if __name__ == '__main__':
    main()
