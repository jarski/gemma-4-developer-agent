#!/usr/bin/env python3
"""Order the training tasks for the next data-generation run (PLAN.md W4).

Reads the timing.jsonl rows of earlier --verify runs (arm folders with shard_*/timing.jsonl) and
orders the pool so that a run cut short by its time limit still spends its time where data is
missing: tasks never attempted first, then tasks attempted but never resolved (fewest attempts
first), then resolved ones (fewest resolved runs first). Ties are shuffled with --seed.

  ~/gemma4-work/venv/bin/python -I tools/gen_order.py env/trainset_valid.txt \\
      ~/gemma4-work/results/gen1/v4 ~/gemma4-work/results/tpu_tg1/gen/v4a ... --out env/tpugen2_tasks.txt
"""

from __future__ import annotations

import argparse
import collections
import json
import random
from pathlib import Path


def read_ids(path: Path) -> list[str]:
    ids = [line.split('#')[0].strip() for line in path.read_text().splitlines()]
    return [t for t in ids if t]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('pool', type=Path, help='file with the valid task ids, one per line')
    ap.add_argument('runs', type=Path, nargs='*', help='arm folders of earlier runs (shard_*/timing.jsonl)')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--tie-order', type=Path, help='file of task ids: among equal tasks, those not in it come first '
                    '(shuffled), then those in it, in its order (e.g. the reverse of a concurrent run\'s order)')
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()

    pool = read_ids(args.pool)
    attempts, resolved = collections.Counter(), collections.Counter()
    for run in args.runs:
        for f in sorted(run.glob('shard_*/timing.jsonl')):
            for line in f.read_text().splitlines():
                if line.strip():
                    row = json.loads(line)
                    attempts[row['instance_id']] += 1
                    resolved[row['instance_id']] += bool(row.get('resolved'))
    rng = random.Random(args.seed)
    pos = {t: i for i, t in enumerate(read_ids(args.tie_order))} if args.tie_order else {}
    keyed = [(0 if not attempts[t] else 1 if not resolved[t] else 2,
              attempts[t] if not resolved[t] else resolved[t], pos.get(t, -1), rng.random(), t) for t in pool]
    order = [k[-1] for k in sorted(keyed)]
    groups = collections.Counter(k[0] for k in keyed)
    args.out.write_text('\n'.join(order) + '\n')
    other = sum(attempts.values()) - sum(attempts[t] for t in pool)
    print(f'{len(order)} tasks: {groups[0]} never attempted, {groups[1]} attempted but never resolved, '
          f'{groups[2]} resolved; from {sum(attempts.values())} earlier runs ({other} on tasks outside the pool) '
          f'-> {args.out}')


if __name__ == '__main__':
    main()
