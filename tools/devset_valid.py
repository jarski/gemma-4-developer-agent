#!/usr/bin/env python3
"""List the dev-set tasks usable for evaluation from a g4agent-devcheck output.

Valid = the reference patch resolves and an empty patch does not. Writes env/devset_valid.txt.
  kaggle kernels output jarski/g4agent-devcheck -p ~/gemma4-work/results/devcheck --file-pattern '.*timing\\.jsonl$' --page-size 200
  ~/gemma4-work/venv/bin/python tools/devset_valid.py ~/gemma4-work/results/devcheck
The LoRA training pool (PLAN.md W4) is checked by two notebooks; pass both outputs:
  ~/gemma4-work/venv/bin/python tools/devset_valid.py ~/gemma4-work/results/traincheck-{a,b} \\
      --out env/trainset_valid.txt --what 'training-pool tasks (g4agent-traincheck-a/b)'
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load(run: Path) -> dict[str, bool]:
    out = {}
    for f in run.glob('shard_*/timing.jsonl'):
        for line in f.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                out[r['instance_id']] = bool(r.get('resolved'))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('results', type=Path, nargs='+', help='folder(s) holding gold/ and empty/ from a check notebook')
    ap.add_argument('--out', type=Path, default=ROOT / 'env' / 'devset_valid.txt')
    ap.add_argument('--what', default='dev-set tasks (g4agent-devcheck)')
    args = ap.parse_args()
    gold, empty = {}, {}
    for run in args.results:
        gold.update(load(run / 'gold'))
        empty.update(load(run / 'empty'))
    valid = sorted(t for t, ok in gold.items() if ok and empty.get(t) is False)
    stats = Counter('valid' if t in valid else ('gold fails' if not gold[t] else
                    ('empty passes' if empty.get(t) else 'empty not run')) for t in gold)
    repos = Counter(t.rsplit('-', 1)[0] for t in valid)
    print(f'{len(gold)} graded: {dict(stats)}; {len(valid)} valid tasks from {len(repos)} repos')
    args.out.write_text(f'# {args.what} whose reference patch passes and empty patch fails '
                        '(isolated sandbox)\n' + '\n'.join(valid) + '\n')
    print(f'wrote {args.out}')


if __name__ == '__main__':
    main()
