#!/usr/bin/env python3
"""Measure how often tools/loc.py ranks a gold-patch source file near the top.

For each task, reads the snapshot's .py files (cached under ~/gemma4-work/cache/py), takes
the non-test .py files touched by the reference patch as the target, and reports hit@k
for two queries: the whole issue text, and only its specific terms (identifiers, quoted
strings, dotted paths). The baseline is the first file `git grep` would list for the
issue's most specific identifier. tools/loc.py now lives in kit/scripts/loc.py.
  ~/gemma4-work/venv/bin/python -I tools/eval_loc.py [--tasks data/tasks.jsonl] [--limit N]
"""

from __future__ import annotations

import argparse
import json
import pickle
import re
import sys
import tarfile
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'kit' / 'scripts'))
import loc  # noqa: E402

CACHE = Path.home() / 'gemma4-work' / 'cache' / 'py'
KS = (1, 3, 5, 10)


def snapshot_py(snapshot: Path) -> dict[str, str]:
    cache = CACHE / (snapshot.stem + '.pkl')
    if cache.exists():
        return pickle.loads(cache.read_bytes())
    files = {}
    with tarfile.open(snapshot, 'r:gz') as tf:
        for m in tf:
            name = m.name[2:] if m.name.startswith('./') else m.name
            if m.isfile() and loc.is_source_path(name):
                f = tf.extractfile(m)
                if f is not None:
                    files[name] = f.read().decode('utf-8', errors='replace')
    CACHE.mkdir(parents=True, exist_ok=True)
    cache.write_bytes(pickle.dumps(files))
    return files


def gold_files(patch: str) -> list[str]:
    paths = re.findall(r'^(?:\+\+\+ b|--- a)/(\S+)', patch, flags=re.M)
    return [p for p in dict.fromkeys(paths) if loc.is_source_path(p)]


def specific_terms(issue: str) -> str:
    idents = [t for t in loc.IDENT_RE.findall(issue) if loc.is_specific(t)]
    quoted = [next(g for g in m.groups() if g) for m in loc.QUOTED_RE.finditer(issue)]
    dotted = loc.DOTTED_RE.findall(issue)
    return ' '.join(dict.fromkeys(idents + dotted)) + ' ' + ' '.join(f'"{q}"' for q in quoted)


def grep_first(files: dict[str, str], issue: str) -> str | None:
    idents = sorted({t for t in loc.IDENT_RE.findall(issue) if loc.is_specific(t)}, key=len, reverse=True)
    for ident in idents:
        hits = sorted(p for p, text in files.items() if ident in text)
        if hits:
            return hits[0]
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--tasks', type=Path, default=Path('data/tasks.jsonl'))
    ap.add_argument('--snapshots-dir', type=Path, default=Path('data/snapshots'))
    ap.add_argument('--limit', type=int)
    ap.add_argument('--out', type=Path, help='per-task JSONL')
    args = ap.parse_args()

    tasks = [json.loads(line) for line in args.tasks.read_text().splitlines() if line.strip()]
    if args.limit:
        tasks = tasks[: args.limit]
    stats: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    rows = []
    for i, t in enumerate(tasks, 1):
        gold = gold_files(t['patch'])
        if not gold:
            stats['all']['no_py_gold'] += 1
            continue
        files = snapshot_py(args.snapshots_dir / f"{t['instance_id']}.tgz")
        repo = t['repo'].split('/')[1]
        row = {'id': t['instance_id'], 'gold': gold}
        title = t['problem_statement'].strip().splitlines()[0] if t['problem_statement'].strip() else ''
        variants = (('issue', t['problem_statement']), ('terms', specific_terms(t['problem_statement'])),
                    ('title+terms', title + ' ' + specific_terms(t['problem_statement'])))
        for variant, query in variants:
            ranked = [p for p, _, _ in loc.rank(files, query, k=max(KS))]
            rank_of = next((r for r, p in enumerate(ranked, 1) if p in gold), None)
            row[variant] = rank_of
            for key in ('all', repo):
                for k in KS:
                    stats[key][f'{variant}@{k}'] += int(rank_of is not None and rank_of <= k)
        g = grep_first(files, t['problem_statement'])
        row['grep1'] = g in gold
        for key in ('all', repo):
            stats[key]['n'] += 1
            stats[key]['grep@1'] += int(g in gold)
        rows.append(row)
        print(f"[{i}/{len(tasks)}] {t['instance_id']}: issue={row['issue']} terms={row['terms']} title+terms={row['title+terms']} grep1={row['grep1']}",
              file=sys.stderr)

    if args.out:
        args.out.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    cols = ['grep@1'] + [f'{v}@{k}' for v in ('issue', 'terms', 'title+terms') for k in (1, 5, 10)]
    print(f"{'set':10} {'n':>4} " + ' '.join(f'{c:>9}' for c in cols))
    for key, s in sorted(stats.items(), key=lambda kv: (kv[0] != 'all', kv[0])):
        n = s['n'] or 1
        print(f'{key:10} {s["n"]:4d} ' + ' '.join(f'{100 * s[c] / n:8.0f}%' for c in cols))
    if stats['all']['no_py_gold']:
        print(f"skipped {stats['all']['no_py_gold']} tasks whose reference patch touches no source .py file")


if __name__ == '__main__':
    main()
