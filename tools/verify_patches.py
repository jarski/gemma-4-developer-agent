#!/usr/bin/env python3
"""Score patches with the official swegemma verifier (phase 2 only, Docker sandbox).

Runs the harness's own verify_task on each task, taking the patch from PATCHES:
  gold   the task's reference fix (should resolve)
  empty  no patch (should not resolve)
  FILE   a JSONL of {"instance_id": ..., "patch": ...} rows ("model_patch" and "agent_patch" also work)
  DIR    a directory of <instance_id>.patch or .diff files, such as a run's patches/

Writes summary.json, task_results.jsonl, patches/ and test_outputs/ to --out, like `swegemma eval`.
Run from the project root with the harness venv:
  ~/gemma4-work/venv/bin/python tools/verify_patches.py gold --out ~/gemma4-work/results/gold_01
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from adk_eval_core.tracing import SessionTrace
from swegemma.evaluate import EvalConfig, Evaluator
from swegemma.models import load_tasks
from swegemma.sandbox import ContainerConfig, ContainerManager


def load_patches(source: str, tasks: list) -> dict[str, str]:
    if source == 'gold':
        return {t.instance_id: t.patch for t in tasks}
    if source == 'empty':
        return {t.instance_id: '' for t in tasks}
    path = Path(source)
    if path.is_dir():
        return {
            f.stem: f.read_text(encoding='utf-8')
            for f in sorted(path.iterdir())
            if f.suffix in ('.patch', '.diff')
        }
    patches = {}
    for line in path.read_text(encoding='utf-8').splitlines():
        if line.strip():
            row = json.loads(line)
            patches[row['instance_id']] = (
                row.get('patch') or row.get('model_patch') or row.get('agent_patch') or ''
            )
    return patches


class PatchEvaluator(Evaluator):
    """An Evaluator whose phase 1 returns a given patch instead of running the agent."""

    def __init__(self, config: EvalConfig, patches: dict[str, str], network: bool = False) -> None:
        super().__init__(config)
        self.patches = patches
        if network:
            # Dev-only deviation: some public test files need a network (requests' timeout tests).
            self.sandbox = self.docker = ContainerManager(ContainerConfig(
                image=config.image,
                timeout_seconds=config.harness.command_timeout_seconds or 300,
                network_mode='bridge',
            ))

    async def _run_agent_sandbox(self, task, *args, **kwargs):
        return self.patches.get(task.instance_id, ''), None, SessionTrace()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('patches', help='gold, empty, a JSONL file or a directory of .patch files')
    ap.add_argument('--out', required=True, type=Path, help='results directory')
    ap.add_argument('--tasks', type=Path, default=Path('data/tasks.jsonl'))
    ap.add_argument('--snapshots-dir', type=Path, default=Path('data/snapshots'))
    ap.add_argument('--wheels-dir', type=Path, default=None,
                    help='wheelhouse streamed into the container (default: wheels/ next to --tasks)')
    ap.add_argument('--image', default='swebench-sandbox:latest')
    ap.add_argument('--task-id', action='append', dest='task_ids', help='repeatable')
    ap.add_argument('--timeout-seconds', type=int, default=240,
                    help='pytest timeout; raise it under emulation, where tests run slower')
    ap.add_argument('--concurrency', type=int, default=1)
    ap.add_argument('--network', action='store_true', help='give the containers a network (dev only)')
    ap.add_argument('--shard-index', type=int)
    ap.add_argument('--num-shards', type=int)
    args = ap.parse_args()

    tasks = load_tasks(args.tasks)
    patches = load_patches(args.patches, tasks)
    task_ids = args.task_ids
    if args.patches not in ('gold', 'empty'):
        # Score only the tasks that have a patch in the source.
        task_ids = [t for t in (task_ids or patches) if t in patches]
        if not task_ids:  # an empty list would make the harness evaluate every task
            print(f'no patches for the selected tasks -> {args.out}')
            return

    config = EvalConfig(
        tasks_path=args.tasks,
        snapshots_dir=args.snapshots_dir,
        results_dir=args.out,
        submission_dir=Path('data/sample_submission'),
        models={},
        image=args.image,
        sandbox='docker',
        wheels_dir=args.wheels_dir,
        timeout_seconds=args.timeout_seconds,
        task_ids=task_ids,
        concurrency=args.concurrency,
        shard_index=args.shard_index,
        num_shards=args.num_shards,
        display_mode='quiet',
    )
    result = asyncio.run(PatchEvaluator(config, patches, network=args.network).run())
    rows = result.task_results
    resolved = sum(1 for r in rows if r.resolved)
    print(f'{resolved}/{len(rows)} resolved -> {args.out}')


if __name__ == '__main__':
    main()
