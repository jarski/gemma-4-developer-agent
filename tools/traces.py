#!/usr/bin/env python3
"""Summarize agent trajectories from a run's traces (PLAN.md W1.5 and W2's failure buckets).

Reads <run>/**/traces/trace_<id>.json (written by kaggle_eval.py or swegemma eval). Per task:
model calls, tool calls by kind (kit helpers counted separately), failed edits, time to the
first applied edit, the largest prompt, whether a file of the reference patch was ever looked
at or edited, and how the session ended.
  ~/gemma4-work/venv/bin/python tools/traces.py ~/gemma4-work/results/<run> [--scored <scored dir>] [--tasks]
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KIT_RE = re.compile(r'\.git/kit/(\w+)\.py')


def gold_files(patch: str) -> set[str]:
    return set(re.findall(r'^(?:\+\+\+ b|--- a)/(\S+)', patch, flags=re.M)) - {'/dev/null'}


def tool_kind(call: dict) -> str:
    name = call.get('function_name', '?')
    if name == 'run_command':
        cmd = str((call.get('arguments') or {}).get('command', ''))
        m = KIT_RE.search(cmd)
        if m:
            return f'kit.{m.group(1)}'
        first = cmd.strip().split()[0] if cmd.strip() else ''
        return f'cmd.{first[:12]}'
    return name


def observation(step: dict) -> dict:
    """A tool result: the observation content is itself a JSON string."""
    content = (step.get('observation') or {}).get('content', '')
    try:
        obs = json.loads(content) if isinstance(content, str) else content
        return obs if isinstance(obs, dict) else {'text': str(obs)}
    except (ValueError, TypeError):
        return {'text': str(content)}


def decode_rates(trace: dict) -> list[float]:
    """Tokens per second of long model calls (over 800 completion tokens, no compaction before them):
    the time between two tool calls is then mostly decoding. 34.7 alone on 4xL4, 27.7 with 3 workers."""
    rates, prev_ts, prev_prompt = [], None, None
    for s in trace.get('steps', []):
        if s.get('source') != 'agent':
            continue
        m = s.get('metrics') or {}
        calls = s.get('tool_calls') or []
        ts = (calls[0].get('extra') or {}).get('timestamp') if calls else None
        c, p = m.get('completion_tokens') or 0, m.get('prompt_tokens')
        if ts and prev_ts and c > 800 and p and prev_prompt and p >= prev_prompt - 1500:
            rates.append(c / (ts - prev_ts))
        prev_ts = ts or prev_ts
        prev_prompt = p or prev_prompt
    return rates


def time_split(trace: dict) -> dict:
    """Seconds spent waiting for the model and in tools: each step's timestamp is when its model call
    returned, its observation's when the tool returned, so a model call runs from the previous
    observation (or the task prompt) to its step. Parallel workers slow only the model part."""
    llm = tool = 0.0
    last = None
    for s in trace.get('steps', []):
        extra = s.get('extra') or {}
        if s.get('source') != 'agent':
            last = extra.get('timestamp', last)
            continue
        ts = extra.get('timestamp')
        if ts is None:
            continue
        if last is not None and ts >= last:
            llm += ts - last
        last = ts
        obs = s.get('observation') if isinstance(s.get('observation'), dict) else {}
        done = (obs.get('extra') or {}).get('timestamp')
        if done is not None and done >= ts:
            tool += done - ts
            last = done
    return {'llm_s': llm, 'tool_s': tool}


def scorer_seconds(split: dict, slowdown: float) -> float:
    """The run's time on the scorer, which runs one agent at a time: model time divided by the
    parallel slowdown (34.7 tokens/s alone over the run's decode rate), tool time as it was. A
    server faster than the scorer gives a slowdown below 1 (the TPU's 4 agents: x0.66), and its
    model time then grows; clamping it at 1 had counted tg1's TPU runs about a minute short."""
    return split['tool_s'] + split['llm_s'] / slowdown


def analyze(trace: dict, gold: set[str]) -> dict:
    steps = trace.get('steps', [])
    t0 = None
    kinds: Counter = Counter()
    llm_calls = failed_edits = 0
    first_edit_s = None
    max_prompt = 0
    looked = edited = False
    submitted = False
    submits = failed_calls = 0
    for s in steps:
        if s.get('source') != 'agent':
            continue
        llm_calls += 1
        usage = (s.get('metrics') or {})
        for call in s.get('tool_calls') or []:
            extra = call.get('extra') or {}
            usage = extra.get('usage') or usage
            ts = extra.get('timestamp')
            if t0 is None and ts:
                t0 = ts - (extra.get('elapsed_s') or 0)
            kind = tool_kind(call)
            kinds[kind] += 1
            args = json.dumps(call.get('arguments') or {})
            if any(g in args for g in gold):
                looked = True
            if kind == 'submit_patch':
                submitted = True
                submits += 1
        max_prompt = max(max_prompt, (usage or {}).get('prompt_tokens') or 0)
        obs = observation(s)
        text = json.dumps(obs)
        call_failed = obs.get('status') == 'error' or 'NOT APPLIED' in str(obs.get('stdout', ''))
        failed_calls += int(bool(s.get('tool_calls')) and call_failed)
        for call in s.get('tool_calls') or []:
            kind = tool_kind(call)
            is_edit = kind in ('edit_file', 'write_file', 'kit.edit')
            if not is_edit:
                continue
            failed = call_failed and 'APPLIED to' not in text
            if failed:
                failed_edits += 1
            else:
                ts = (call.get('extra') or {}).get('timestamp')
                if first_edit_s is None and ts and t0:
                    first_edit_s = ts - t0
                if any(g in json.dumps(call.get('arguments') or {}) for g in gold):
                    edited = True
    return {**time_split(trace), 'llm_calls': llm_calls, 'tools': sum(kinds.values()), 'kinds': kinds,
            'failed_edits': failed_edits,
            'first_edit_s': first_edit_s, 'max_prompt': max_prompt, 'looked_gold': looked, 'edited_gold': edited,
            'submitted': submitted, 'extra_submits': max(0, submits - 1), 'failed_calls': failed_calls}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('run', type=Path)
    ap.add_argument('--scored', type=Path, help='folder with task_results.jsonl from devenv.py')
    ap.add_argument('--tasks', action='store_true', help='print one line per task')
    ap.add_argument('--r1', type=float, default=34.7,
                    help='decode tokens/s of one sequence alone on 4xL4 (34.7 for the 31B)')
    ap.add_argument('--tasks-jsonl', type=Path, action='append',
                    default=[ROOT / 'data' / 'tasks.jsonl', Path.home() / 'gemma4-work' / 'devset_src' / 'rebench_selected.jsonl'],
                    help='task files with the reference patches (default: public tasks and the dev-set source)')
    args = ap.parse_args()

    tasks = {}
    for path in args.tasks_jsonl:
        if path.exists():
            for l in path.read_text().splitlines():
                if l.strip():
                    t = json.loads(l)
                    tasks[t['instance_id']] = t
    resolved = {}
    for f in args.run.rglob('timing.jsonl'):  # --verify runs grade on Kaggle
        for l in f.read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                if r.get('resolved') is not None:
                    resolved[r['instance_id']] = bool(r['resolved'])
    if args.scored:
        for l in (args.scored / 'task_results.jsonl').read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                resolved[r['instance_id']] = bool(r.get('resolved'))
    rows = {}
    rates: list[float] = []
    for f in sorted(args.run.rglob('trace_*.json')):
        tid = f.stem[len('trace_'):]
        trace = json.loads(f.read_text())
        rates += decode_rates(trace)
        if tid in tasks:
            rows[tid] = analyze(trace, gold_files(tasks[tid]['patch']))
    if not rows:
        print('no traces found')
        return
    kinds: Counter = Counter()
    for r in rows.values():
        kinds.update(r['kinds'])
    n = len(rows)
    med = lambda key: statistics.median([r[key] for r in rows.values()])
    edits = [r['first_edit_s'] for r in rows.values() if r['first_edit_s'] is not None]
    print(f'{n} traces: median {med("llm_calls")} model calls, {med("tools")} tool calls, '
          f'max prompt median {med("max_prompt")} tokens')
    print(f'first applied edit: {len(edits)}/{n} tasks, median {statistics.median(edits):.0f} s' if edits else 'no applied edits')
    print(f'failed edits: {sum(r["failed_edits"] for r in rows.values())} in {sum(1 for r in rows.values() if r["failed_edits"])} tasks; '
          f'failed tool calls: {sum(r["failed_calls"] for r in rows.values())}; '
          f'submit_patch called in {sum(r["submitted"] for r in rows.values())}/{n}, repeated submits: '
          f'{sum(r["extra_submits"] for r in rows.values())} in {sum(1 for r in rows.values() if r["extra_submits"])} tasks')
    print(f'looked at a gold file: {sum(r["looked_gold"] for r in rows.values())}/{n}; '
          f'edited a gold file: {sum(r["edited_gold"] for r in rows.values())}/{n}')
    print('tool calls by kind: ' + ', '.join(f'{k} {v}' for k, v in kinds.most_common(14)))
    llm, tool = sum(r['llm_s'] for r in rows.values()), sum(r['tool_s'] for r in rows.values())
    print(f'time per task: model {llm / n / 60:.2f} min, tools {tool / n / 60:.2f} min '
          f'({100 * tool / max(llm + tool, 1):.0f}% in tools)')
    if rates:
        slowdown = args.r1 / statistics.median(rates)
        scorer = statistics.mean(scorer_seconds(r, slowdown) for r in rows.values()) / 60
        print(f'decode rate on long calls: median {statistics.median(rates):.1f} tokens/s (n={len(rates)}); '
              f'alone on 4xL4 it is {args.r1}, so the parallel slowdown was x{slowdown:.2f}; '
              f'scorer-equivalent time (tools + model / slowdown): mean {scorer:.2f} min per task')
    if resolved:
        buckets = Counter()
        for tid, r in rows.items():
            if resolved.get(tid):
                buckets['resolved'] += 1
            elif not r['looked_gold']:
                buckets['never looked at a gold file'] += 1
            elif not r['edited_gold']:
                buckets['looked, but never edited a gold file'] += 1
            else:
                buckets['edited a gold file, still failed'] += 1
        print('buckets: ' + ', '.join(f'{k} {v}' for k, v in buckets.most_common()))
    if args.tasks:
        for tid, r in sorted(rows.items()):
            fe = f'{r["first_edit_s"]:.0f}s' if r['first_edit_s'] is not None else '-'
            print(f'{tid:16} res={resolved.get(tid, "?")!s:5} llm={r["llm_calls"]:3} tools={r["tools"]:3} '
                  f'failed_edits={r["failed_edits"]} failed_calls={r["failed_calls"]:2} extra_submits={r["extra_submits"]:2} '
                  f'first_edit={fe:>5} prompt_max={r["max_prompt"]:6} '
                  f'gold looked={r["looked_gold"]!s:5} edited={r["edited_gold"]!s:5} submit={r["submitted"]}')


if __name__ == '__main__':
    main()
