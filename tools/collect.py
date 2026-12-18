#!/usr/bin/env python3
"""Fetch a finished Kaggle eval notebook, score its patches locally, and report (PLAN.md W1.5).

  ~/gemma4-work/venv/bin/python tools/collect.py jarski/g4agent-eval panel_v0 [--runs seq par3] [--no-score]
Downloads the notebook output to ~/gemma4-work/results/<name>/. For each run folder in it
(/kaggle/working/<run>/shard_*), merges the shards' patches into <run>/patches_all/, scores public
tasks with tools/devenv.py in Docker (into <run>_scored/), then prints tools/report.py and tools/traces.py.
Dev-set tasks (not in data/tasks.jsonl) are skipped here; score them on Kaggle with kaggle_eval.py --gold.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = Path.home() / 'gemma4-work' / 'results'
PY = str(Path.home() / 'gemma4-work' / 'venv' / 'bin' / 'python')
FILE_LINE = re.compile(r'(Output file|Kernel log) downloaded to |: Skipping, found more recently modified local copy')


def rate_limited(text: str) -> str | None:
    """The CLI's line reporting HTTP 429, if any. File names can contain '429' (meson-14291 did,
    and a bare substring test then retried a finished download for an hour), so lines naming a
    downloaded or skipped file don't count."""
    for line in text.splitlines():
        if not FILE_LINE.search(line) and re.search(r'\b429\b|too many requests|rate limit', line, re.I):
            return line.strip()[:300]
    return None


def download(kernel: str, out: Path, tries: int = 12) -> None:
    """kaggle kernels output with 200 files per listing call (the maximum; the default 20 makes a large
    output hit the API's 429 rate limit). On a 429 wait and retry: files already downloaded are skipped."""
    for i in range(tries):
        r = subprocess.run(['kaggle', 'kernels', 'output', kernel, '-p', str(out), '--page-size', '200'],
                           capture_output=True, text=True)
        text = (r.stdout + r.stderr).strip()
        limited = rate_limited(text)
        if r.returncode == 0 and not limited:
            print(text[-300:])
            return
        print(f'download attempt {i + 1} of {tries}: {limited or text[-300:]}', flush=True)
        if not limited:
            sys.exit(1)
        time.sleep(300)
    sys.exit(f'downloading {kernel} still hit the rate limit after {tries} tries')


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('kernel')
    ap.add_argument('name')
    ap.add_argument('--runs', nargs='*', help='run folders to process (default: every folder with shards)')
    ap.add_argument('--no-score', action='store_true')
    ap.add_argument('--skip-download', action='store_true')
    args = ap.parse_args()

    out = RESULTS / args.name
    if not args.skip_download:
        out.mkdir(parents=True, exist_ok=True)
        download(args.kernel, out)
    runs = args.runs or sorted({p.parent.name for p in out.glob('*/shard_*')})
    public = {json.loads(l)['instance_id'] for l in (ROOT / 'data' / 'tasks.jsonl').read_text().splitlines() if l.strip()}
    for run in runs:
        run_dir = out / run
        merged = run_dir / 'patches_all'
        shutil.rmtree(merged, ignore_errors=True)
        merged.mkdir(parents=True)
        for patch in run_dir.glob('shard_*/patches/*.patch'):
            if patch.stem in public:
                shutil.copy2(patch, merged / patch.name)
        print(f'== {run}: {len(list(merged.glob("*.patch")))} public patches')
        scored = out / f'{run}_scored'
        if not args.no_score and any(merged.iterdir()):
            subprocess.run([PY, str(ROOT / 'tools' / 'devenv.py'), str(merged), '--out', str(scored)],
                           cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
        report = [PY, str(ROOT / 'tools' / 'report.py'), str(run_dir)]
        traces = [PY, str(ROOT / 'tools' / 'traces.py'), str(run_dir)]
        if (scored / 'task_results.jsonl').exists():
            report += ['--scored', str(scored)]
            traces += ['--scored', str(scored)]
        subprocess.run(report, cwd=ROOT)
        subprocess.run(traces, cwd=ROOT)


if __name__ == '__main__':
    sys.exit(main())
