#!/usr/bin/env python3
"""Summarize an agent run, or compare two runs on the same tasks (PLAN.md W1.5, W3).

A run is a kaggle_eval.py output folder (shard_*/timing.jsonl, shard_*/patches/) whose
patches were scored with tools/devenv.py into a folder with task_results.jsonl.
  ~/gemma4-work/venv/bin/python tools/report.py RUN --scored SCORED [--exclude env/excluded.txt]
  ~/gemma4-work/venv/bin/python tools/report.py RUN_A --scored A_SCORED --vs RUN_B --vs-scored B_SCORED
The runtime projection follows PLAN.md W3: 15 min + N x (0.5 min + mean agent time), N = 120.
Parallel runs (--workers > 1) stretch wall time by their --time-scale; the projection divides it out
(timing rows record the scale; pass --time-scale for runs made before they did).
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

HIDDEN_TASKS = 120
FIXED_MIN = 15
OVERHEAD_MIN = 0.5


def load_run(run: Path, scored: Path | None, excluded: set[str]) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    for f in sorted(run.glob('shard_*/timing.jsonl')):
        for line in f.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if r['instance_id'] not in excluded:
                    rows[r['instance_id']] = r
    if scored:
        for line in (scored / 'task_results.jsonl').read_text().splitlines():
            if line.strip():
                s = json.loads(line)
                if s['instance_id'] in rows:
                    rows[s['instance_id']]['resolved'] = bool(s.get('resolved'))
    return rows


def pct(values: list[float], q: float) -> float:
    values = sorted(values)
    return values[min(len(values) - 1, int(q * len(values)))]


def summarize(name: str, rows: dict[str, dict], time_scale: float | None = None, tool_cap: int | None = None) -> None:
    by_repo: dict[str, list[dict]] = defaultdict(list)
    for tid, r in rows.items():
        by_repo[tid.split('_')[0]].append(r)
    n = len(rows)
    resolved = sum(1 for r in rows.values() if r.get('resolved'))
    print(f'== {name}: {resolved}/{n} resolved ({100 * resolved / max(n, 1):.1f}%)')
    if len(by_repo) <= 12:  # the public set; dev-set runs span about a hundred repositories
        for repo, rs in sorted(by_repo.items()):
            print(f'   {repo:10} {sum(1 for r in rs if r.get("resolved"))}/{len(rs)}')
    minutes = [r['wall_seconds'] / 60 for r in rows.values()]
    cap = max((r.get('time_cap_minutes') or 0) for r in rows.values())
    cap_hits = sum(1 for m in minutes if cap and m >= cap - 0.1)
    empty = sum(1 for r in rows.values() if not r.get('patch_chars'))
    print(f'   wall min: mean {statistics.mean(minutes):.2f}, median {statistics.median(minutes):.2f}, '
          f'p90 {pct(minutes, 0.9):.2f}, max {max(minutes):.2f}; cap {cap} min hit by {cap_hits}/{n}')
    tools = [r['tool_calls'] for r in rows.values() if r.get('tool_calls') is not None]
    llm = [r['llm_calls'] for r in rows.values() if r.get('llm_calls') is not None]
    if tools:
        print(f'   tool calls median {statistics.median(tools)}, LLM calls median {statistics.median(llm) if llm else "?"}, '
              f'empty patches {empty}/{n}')
    if tool_cap or any(r.get('tool_cap') for r in rows.values()):
        ends: dict[str, list[dict]] = defaultdict(list)
        for r in rows.values():
            if r.get('error') and 'timeout' in str(r['error']):
                ends['time cap'].append(r)
            elif r.get('tool_calls') is not None and r['tool_calls'] >= (r.get('tool_cap') or tool_cap or 10 ** 9):
                ends['call cap'].append(r)
            else:
                ends['own finish'].append(r)
        print('   ends: ' + '; '.join(f'{k} {len(v)} ({sum(1 for r in v if r.get("resolved"))} resolved, '
                                     f'{sum(1 for r in v if not r.get("patch_chars"))} empty)' for k, v in ends.items()))
    scales = [time_scale or r.get('time_scale') or 1.0 for r in rows.values()]
    scorer = [m / s for m, s in zip(minutes, scales)]
    mean = statistics.mean(scorer)
    scorer_cap = cap / max(scales)
    hours = (FIXED_MIN + HIDDEN_TASKS * (OVERHEAD_MIN + mean)) / 60
    stressed = (FIXED_MIN + HIDDEN_TASKS * (OVERHEAD_MIN + max(mean, 0.5 * mean + 0.5 * scorer_cap))) / 60
    if max(scales) != 1.0:
        print(f'   scorer-equivalent min (wall / {max(scales):g}): mean {mean:.2f}, median {statistics.median(scorer):.2f}')
    print(f'   projected scorer runtime for {HIDDEN_TASKS} tasks: {hours:.1f} h '
          f'(stressed, half the tasks at the cap: {stressed:.1f} h; limit 12 h)')


def mcnemar(a: dict[str, dict], b: dict[str, dict], name_a: str, name_b: str) -> None:
    common = sorted(set(a) & set(b))
    only_a = [t for t in common if a[t].get('resolved') and not b[t].get('resolved')]
    only_b = [t for t in common if b[t].get('resolved') and not a[t].get('resolved')]
    k, n = len(only_a), len(only_a) + len(only_b)
    # exact two-sided binomial test on the discordant pairs
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(0, min(k, n - k) + 1)) / 2 ** n) if n else 1.0
    ra = sum(1 for t in common if a[t].get('resolved'))
    rb = sum(1 for t in common if b[t].get('resolved'))
    print(f'== {name_a} vs {name_b} on {len(common)} shared tasks: {ra} vs {rb} resolved; '
          f'only {name_a}: {len(only_a)}, only {name_b}: {len(only_b)}, McNemar exact p = {p:.3f}')
    print(f'   only {name_a}: {" ".join(only_a)}')
    print(f'   only {name_b}: {" ".join(only_b)}')


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('run', type=Path)
    ap.add_argument('--scored', type=Path)
    ap.add_argument('--vs', type=Path)
    ap.add_argument('--vs-scored', type=Path)
    ap.add_argument('--exclude', type=Path, default=Path(__file__).resolve().parent.parent / 'env' / 'excluded.txt',
                    help='tasks left out of the dev set (reference patch fails or empty patch passes)')
    ap.add_argument('--time-scale', type=float, help="the run's --time-scale, for runs whose timing rows lack it")
    ap.add_argument('--tool-cap', type=int, nargs='+', help="max_tool_calls of RUN (and of --vs), for runs whose timing rows lack it")
    args = ap.parse_args()
    excluded = set()
    if args.exclude and args.exclude.exists():
        excluded = {line.split('#')[0].strip() for line in args.exclude.read_text().splitlines()} - {''}
    a = load_run(args.run, args.scored, excluded)
    caps = (args.tool_cap or []) + [None, None]
    summarize(args.run.name, a, args.time_scale, caps[0])
    if args.vs:
        b = load_run(args.vs, args.vs_scored, excluded)
        summarize(args.vs.name, b, args.time_scale, caps[1] if len(args.tool_cap or []) > 1 else caps[0])
        mcnemar(a, b, args.run.name, args.vs.name)


if __name__ == '__main__':
    main()
