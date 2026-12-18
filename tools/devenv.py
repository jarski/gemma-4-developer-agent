#!/usr/bin/env python3
"""Verify patches on the public tasks in the repaired dev environment (PLAN.md W1).

The stock public environment passes only 42/129 reference patches. Per task group this
driver builds a wheels folder from data/wheels that:
  - drops the wheel of the repo under test (the bundled release shadows /workspace),
  - adds the test dependencies the wheelhouse lacks (~/gemma4-work/extra_wheels/common),
  - pins per-task versions from env/pins.json: Pygments for rich tasks whose expected colours
    predate the bundled version, and starlette for fastapi tasks (tools/compute_pins.py), since
    the harness otherwise installs starlette 1.x, which older fastapi can't import,
and runs tools/verify_patches.py per group with the dev image (env/Dockerfile.dev), a
private TMPDIR (the harness caches unpacked wheels under one fixed name in TMPDIR), and a
network and the httpbin image for requests only.

  ~/gemma4-work/venv/bin/python tools/devenv.py gold --out ~/gemma4-work/results/gold_dev
  ~/gemma4-work/venv/bin/python tools/devenv.py <patches.jsonl|patch dir> --out <dir> [--task-id X ...]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORK = Path.home() / 'gemma4-work'
EXTRA = WORK / 'extra_wheels'
IMAGE = 'swebench-sandbox:latest'
# requests tests need pytest-httpbin (env/Dockerfile.dev) and a network. Only they get that image:
# httpbin pulls in brotli, which makes httpx send 'br' and breaks fastapi header tests.
REQUESTS_IMAGE = 'swebench-sandbox-dev:latest'
NETWORK_REPOS = {'requests'}


def dist_name(wheel: str) -> str:
    return re.sub(r'[-_.]+', '_', wheel.split('-')[0]).lower()


def group_of(task_id: str, repo: str, pins: dict) -> str:
    pin = pins.get(task_id, {})
    return repo + ''.join(f'-{k}{v}' for k, v in sorted(pin.items()))


def build_wheels(group: str, repo: str, pin: dict) -> Path:
    out = WORK / 'wheels' / group
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    drop = {repo} | set(pin)
    for w in (ROOT / 'data' / 'wheels').glob('*.whl'):
        if dist_name(w.name) not in drop:
            shutil.copy2(w, out / w.name)
    for w in (EXTRA / 'common').glob('*.whl'):
        shutil.copy2(w, out / w.name)
    for pkg, version in pin.items():
        # A pinned version comes from the wheelhouse (starlette) or from extra_wheels/<pkg>-<version>.
        sources = [*(ROOT / 'data' / 'wheels').glob('*.whl'), *(EXTRA / f'{pkg}-{version}').glob('*.whl')]
        match = [w for w in sources if dist_name(w.name) == pkg and w.name.split('-')[1] == version]
        if not match:
            sys.exit(f'no wheel for pinned {pkg}=={version}')
        shutil.copy2(match[0], out / match[0].name)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('patches')
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--task-id', action='append', dest='task_ids')
    ap.add_argument('--concurrency', type=int, default=3)
    ap.add_argument('--timeout-seconds', type=int, default=600)
    ap.add_argument('--pins', type=Path, default=ROOT / 'env' / 'pins.json')
    args = ap.parse_args()

    pins = json.loads(args.pins.read_text()) if args.pins.exists() else {}
    tasks = [json.loads(line) for line in (ROOT / 'data' / 'tasks.jsonl').read_text().splitlines() if line.strip()]
    if args.task_ids:
        tasks = [t for t in tasks if t['instance_id'] in set(args.task_ids)]
    if args.patches not in ('gold', 'empty'):  # only tasks that have a patch to score
        src = Path(args.patches)
        have = ({f.stem for f in src.iterdir() if f.suffix in ('.patch', '.diff')} if src.is_dir() else
                {json.loads(l)['instance_id'] for l in src.read_text().splitlines() if l.strip()})
        tasks = [t for t in tasks if t['instance_id'] in have]
    groups: dict[str, list[dict]] = defaultdict(list)
    for t in tasks:
        repo = t['repo'].split('/')[1].lower()
        groups[group_of(t['instance_id'], repo, pins)].append(t)

    args.out.mkdir(parents=True, exist_ok=True)
    merged = []
    for group, members in sorted(groups.items()):
        repo = members[0]['repo'].split('/')[1].lower()
        wheels = build_wheels(group, repo, pins.get(members[0]['instance_id'], {}))
        tmp = WORK / 'tmp' / group
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        cmd = [
            sys.executable, str(ROOT / 'tools' / 'verify_patches.py'), args.patches,
            '--out', str(args.out / group), '--wheels-dir', str(wheels),
            '--image', REQUESTS_IMAGE if repo == 'requests' else IMAGE,
            '--timeout-seconds', str(args.timeout_seconds), '--concurrency', str(args.concurrency),
        ]
        if repo in NETWORK_REPOS:
            cmd.append('--network')
        for t in members:
            cmd += ['--task-id', t['instance_id']]
        print(f'[{group}] {len(members)} tasks', flush=True)
        subprocess.run(cmd, cwd=ROOT, env={**os.environ, 'TMPDIR': str(tmp)}, check=True)
        results = args.out / group / 'task_results.jsonl'
        if results.exists():
            merged += [json.loads(line) for line in results.read_text().splitlines() if line.strip()]

    (args.out / 'task_results.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in merged))
    resolved = sorted(r['instance_id'] for r in merged if r.get('resolved'))
    print(f'{len(resolved)}/{len(merged)} resolved -> {args.out}')


if __name__ == '__main__':
    main()
