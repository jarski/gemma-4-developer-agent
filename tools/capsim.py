#!/usr/bin/env python3
"""What a shorter time cap would have done to a run (PLAN.md W3): replay each task's trace with the
cap cut to C scorer-minutes.

A task that ended on its own before C keeps its time and grade. One still running at C is cut
there: it stays resolved only if its last source edit came before C (the patch is the working
tree at that moment), so this is an optimistic bound when the agent would have changed course,
and pessimistic when a late edit was not what made it pass. The projection follows report.py:
15 min + N x (overhead + mean agent minutes), N = 120.

Scorer minutes: by default each run's tool time counts as it was and its model time is divided by
the parallel slowdown measured from the run's decode rates (traces.py); --time-scale divides the
whole wall time instead, as report.py does.

--vs OTHER replays a second run (e.g. another model, with its own --vs-r1) and compares the two
on their shared tasks at each cap, with McNemar's test.
  ~/gemma4-work/venv/bin/python tools/capsim.py RUN [--scored DIR] [--caps 4 5 6 7 8] [--overhead 1.0]
      [--r1 34.7] [--vs OTHER --vs-r1 34.7] [--only ids.txt]
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from report import FIXED_MIN, HIDDEN_TASKS, load_run, mcnemar  # noqa: E402
from traces import decode_rates, scorer_seconds, time_split, tool_kind  # noqa: E402

TEST_RE = re.compile(r'(^|/)(tests?|testing)/|(^|/)test_[^/]*\.py$|_test\.py$|(^|/)conftest\.py$')
SHELL_EDIT_RE = re.compile(r'sed\s+-i|>\s*[\w./-]+\.py\b|tee\s+[\w./-]+\.py\b|git\s+apply|\bpatch\s+-p')


def last_edit_s(trace: dict) -> float | None:
    """Seconds into the run of the last call that edited a non-test file outside /tmp."""
    last = None
    for s in trace.get('steps', []):
        for call in s.get('tool_calls') or []:
            kind = tool_kind(call)
            args = call.get('arguments') or {}
            target = str(args.get('filepath') or args.get('path') or '')
            cmd = str(args.get('command', ''))
            if kind in ('edit_file', 'write_file'):
                hit = target and not target.startswith('/tmp') and not TEST_RE.search(target)
            elif kind == 'kit.edit':
                hit = not TEST_RE.search(cmd.split('edit.py', 1)[-1][:300])
            elif kind.startswith('cmd.'):
                hit = bool(SHELL_EDIT_RE.search(cmd)) and '/tmp/' not in cmd
            else:
                hit = False
            elapsed = (call.get('extra') or {}).get('elapsed_s')
            if hit and elapsed is not None:
                last = float(elapsed)
    return last


def load_tasks(run: Path, scored: Path | None, r1: float, time_scale: float | None,
               only: set[str] | None) -> tuple[dict[str, dict], float | None]:
    """Per task: scorer minutes, grade, minute of the last source edit and the run's own cap."""
    rows = load_run(run, scored, set())
    traces = {p.name[len('trace_'):-len('.json')]: json.loads(p.read_text())
              for p in run.glob('shard_*/traces/trace_*.json')}
    rates = [x for t in traces.values() for x in decode_rates(t)]
    slowdown = r1 / statistics.median(rates) if rates and not time_scale else None
    tasks = {}
    for tid, r in rows.items():
        if only is not None and tid not in only:
            continue
        scale = float(time_scale or r.get('time_scale') or 1.0)
        if slowdown and tid in traces:  # this run's own wall-to-scorer ratio
            split = time_split(traces[tid])
            other = max(0.0, r['wall_seconds'] - split['llm_s'] - split['tool_s'])
            scale = r['wall_seconds'] / max(1.0, scorer_seconds(split, slowdown) + other)
        edit = last_edit_s(traces[tid]) if tid in traces else None
        tasks[tid] = {'minutes': r['wall_seconds'] / scale / 60, 'resolved': bool(r.get('resolved')),
                      'edit_min': edit / scale / 60 if edit is not None else None,
                      'cap': float(r.get('time_cap_minutes') or 0) / scale}
    return tasks, slowdown


def at_cap(tasks: dict[str, dict], cap: float) -> tuple[dict[str, dict], list[float], int]:
    """Grades and minutes with the cap cut to `cap`, and how many tasks the cut reaches."""
    grades, minutes, cut = {}, [], 0
    for tid, t in tasks.items():
        if t['minutes'] <= cap:
            minutes.append(t['minutes'])
            grades[tid] = {'resolved': t['resolved']}
            continue
        cut += 1
        minutes.append(cap)
        grades[tid] = {'resolved': t['resolved'] and t['edit_min'] is not None and t['edit_min'] <= cap}
    return grades, minutes, cut


def table(name: Path, tasks: dict[str, dict], caps: list[float], overhead: float) -> float:
    n, cap0 = len(tasks), round(statistics.median(t['cap'] for t in tasks.values()), 1)
    print(f'{name}: {n} tasks, run cap about {cap0:.1f} scorer-min, overhead {overhead} min/task')
    print(f'{"cap":>5} {"resolved":>9} {"cut":>4} {"lost":>5} {"mean min":>9} {"p90 min":>8} {"120 tasks":>10}')
    full = sum(t['resolved'] for t in tasks.values())
    for cap in sorted(set(caps) | {cap0}):
        if cap > cap0 + 0.05:
            continue  # a replay can only shorten a run
        grades, minutes, cut = at_cap(tasks, cap)
        resolved = sum(g['resolved'] for g in grades.values())
        mean = statistics.mean(minutes)
        hours = (FIXED_MIN + HIDDEN_TASKS * (overhead + mean)) / 60
        print(f'{cap:>5.1f} {resolved:>4}/{n:<4} {cut:>4} {full - resolved:>5} {mean:>9.2f} '
              f'{sorted(minutes)[int(0.9 * (n - 1))]:>8.2f} {hours:>9.1f}h')
    return cap0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('run', type=Path, help='kaggle_eval.py output folder of one arm (shard_*/timing.jsonl, traces)')
    ap.add_argument('--scored', type=Path, help='devenv.py output with task_results.jsonl (else timing resolved)')
    ap.add_argument('--caps', type=float, nargs='+', default=[4, 5, 6, 7, 8])
    ap.add_argument('--overhead', type=float, default=1.0, help='minutes of setup and grading per hidden task')
    ap.add_argument('--time-scale', type=float, help='divide wall time by this instead of using the traces')
    ap.add_argument('--r1', type=float, default=34.7, help='decode tokens/s of one sequence alone (31B: 34.7)')
    ap.add_argument('--vs', type=Path, help='a second run to compare with on the shared tasks')
    ap.add_argument('--vs-r1', type=float, help="the second run's model alone (default: --r1)")
    ap.add_argument('--only', type=Path, help='file of task ids to keep (e.g. env/devset_ab60.txt)')
    args = ap.parse_args()

    only = None
    if args.only:
        only = {line.split('#')[0].strip() for line in args.only.read_text().splitlines()} - {''}
    runs = [(args.run, args.scored, args.r1)]
    if args.vs:
        runs.append((args.vs, None, args.vs_r1 or args.r1))
    loaded = []
    for run, scored, r1 in runs:
        tasks, slowdown = load_tasks(run, scored, r1, args.time_scale, only)
        if not tasks:
            raise SystemExit(f'no timing rows under {run}')
        if slowdown:
            print(f'{run}: parallel slowdown from decode rates x{slowdown:.2f} (model time only, '
                  f'{r1} tokens/s alone)')
        loaded.append((run, tasks))
    if len(loaded) == 2:  # compare on the shared tasks only
        shared = set(loaded[0][1]) & set(loaded[1][1])
        loaded = [(run, {t: v for t, v in tasks.items() if t in shared}) for run, tasks in loaded]
    cap0s = [table(run, tasks, args.caps, args.overhead) for run, tasks in loaded]
    if len(loaded) == 2:
        (run_a, a), (run_b, b) = loaded
        for cap in sorted(c for c in set(args.caps) | set(cap0s) if c <= min(cap0s) + 0.05):
            print(f'-- at {cap:.1f} scorer-min:')
            mcnemar(at_cap(a, cap)[0], at_cap(b, cap)[0], f'{run_a.parent.name}/{run_a.name}',
                    f'{run_b.parent.name}/{run_b.name}')


if __name__ == '__main__':
    main()
