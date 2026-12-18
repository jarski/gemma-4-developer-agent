#!/usr/bin/env python3
"""Pick an A/B task sample that spreads over repositories: one task per repository in a seeded
random order, then a second per repository, and so on, until N tasks.

  ~/gemma4-work/venv/bin/python tools/pick_tasks.py env/devset_valid.txt -n 100 --seed 20261012 > env/devset_ab100.txt
Instance ids look like owner__repo-1234 (dev set) or repo_1234 (public set).
"""

from __future__ import annotations

import argparse
import random
import re
from collections import defaultdict
from pathlib import Path


def repo_of(tid: str) -> str:
    return re.sub(r'[-_]\d+(_\w+)?$', '', tid)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('ids', type=Path, help='file with one instance id per line (# comments allowed)')
    ap.add_argument('-n', type=int, required=True)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--exclude', type=Path, action='append', default=[], help='ids to leave out (repeatable)')
    args = ap.parse_args()

    skip = set()
    for f in args.exclude:
        skip |= {line.split('#')[0].strip() for line in f.read_text().splitlines()}
    ids = [t for t in (line.split('#')[0].strip() for line in args.ids.read_text().splitlines()) if t and t not in skip]
    rng = random.Random(args.seed)
    by_repo: dict[str, list[str]] = defaultdict(list)
    for t in sorted(ids):
        by_repo[repo_of(t)].append(t)
    for tasks in by_repo.values():
        rng.shuffle(tasks)
    repos = sorted(by_repo)
    rng.shuffle(repos)
    picked: list[str] = []
    for round_ in range(max(map(len, by_repo.values()), default=0)):
        for r in repos:
            if round_ < len(by_repo[r]) and len(picked) < args.n:
                picked.append(by_repo[r][round_])
    print(f'# {len(picked)} of {len(ids)} tasks from {len({repo_of(t) for t in picked})} repositories '
          f'(tools/pick_tasks.py {args.ids} -n {args.n} --seed {args.seed})')
    print('\n'.join(picked))


if __name__ == '__main__':
    main()
