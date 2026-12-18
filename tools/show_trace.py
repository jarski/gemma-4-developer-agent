#!/usr/bin/env python3
"""Print one task's trajectory compactly: who acted, which tool with which arguments, what came back.

  ~/gemma4-work/venv/bin/python tools/show_trace.py ~/gemma4-work/results/<run>/<arm> <instance_id> [--width 200]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('run', type=Path)
    ap.add_argument('task')
    ap.add_argument('--width', type=int, default=200)
    ap.add_argument('--thoughts', action='store_true', help='also print reasoning text when the trace has it')
    args = ap.parse_args()

    path = next(args.run.rglob(f'trace_{args.task}.json'))
    trace = json.loads(path.read_text())
    w = args.width
    t0 = None
    for step in trace.get('steps', []):
        src = step.get('source')
        if src != 'agent':
            print(f'--- {src}: {str(step.get("message", ""))[:w]!r}')
            continue
        for call in step.get('tool_calls') or []:
            extra = call.get('extra') or {}
            ts = extra.get('timestamp')
            if t0 is None and ts:
                t0 = ts
            when = f'{ts - t0:6.0f}s' if ts and t0 else '      '
            obs = (step.get('observation') or {}).get('content', '')
            print(f'{when} [{extra.get("author", "?")}] {call["function_name"]} {json.dumps(call.get("arguments"))[:w]}')
            print(f'        -> {str(obs)[:w]!r}')
        if not step.get('tool_calls'):
            print(f'       [{(step.get("extra") or {}).get("author", "?")}] TEXT {str(step.get("message", ""))[:w]!r}')
        if args.thoughts and step.get('reasoning_content'):
            print(f'        thinking: {str(step["reasoning_content"])[:w]!r}')


if __name__ == '__main__':
    main()
