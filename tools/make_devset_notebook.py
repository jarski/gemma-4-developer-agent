#!/usr/bin/env python3
"""Write Kaggle CPU notebooks (internet on) that build dev-set shards with tools/kaggle_devset.py.

Embeds kaggle_devset.py; the selected SWE-rebench rows come from the private dataset
jarski/g4agent-devset-src (a notebook over ~1 MB is refused by the API). Shard k of n writes
/kaggle/working/devset/ (snapshots/, wheelstore/, manifests/, tasks.jsonl, build_log.jsonl).
  ~/gemma4-work/venv/bin/python tools/make_devset_notebook.py ~/gemma4-work/devset_src/rebench_selected.jsonl --num-shards 3
  for k in 0 1 2; do kaggle kernels push -p ~/gemma4-work/kaggle/g4agent-devset-$k; done
The LoRA training pool (PLAN.md W4) is built the same way from tools/pick_trainset.py's selection:
  ~/gemma4-work/venv/bin/python tools/make_devset_notebook.py ~/gemma4-work/trainset_src/train_selected.jsonl \
      --num-shards 8 --slug g4agent-trainset --dataset jarski/g4agent-trainset-src
"""

from __future__ import annotations

import argparse
import base64
import gzip
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

CELL = '''import base64, gzip, subprocess, sys
from pathlib import Path
run = Path("/tmp/run"); run.mkdir(parents=True, exist_ok=True)
(run / "kaggle_devset.py").write_bytes(gzip.decompress(base64.b64decode("{script}")))
tasks = next(Path("/kaggle/input").rglob("{tasks_name}"))
cmd = [sys.executable, str(run / "kaggle_devset.py"), "--tasks", str(tasks),
       "--out", "/kaggle/working/devset", "--shard", "{shard}", "--num-shards", "{num_shards}", "--max-hours", "11"]
print(" ".join(cmd), flush=True)
print("exit code", subprocess.run(cmd).returncode)
'''


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('tasks', type=Path)
    ap.add_argument('--num-shards', type=int, default=3)
    ap.add_argument('--user', default='jarski')
    ap.add_argument('--dataset', default='jarski/g4agent-devset-src', help='private dataset holding the tasks file')
    ap.add_argument('--out-root', type=Path, default=Path.home() / 'gemma4-work' / 'kaggle')
    ap.add_argument('--slug', default='g4agent-devset', help='notebook slug prefix; shard k is <slug>-<k>')
    args = ap.parse_args()

    enc = lambda data: base64.b64encode(gzip.compress(data)).decode()
    script = enc((ROOT / 'tools' / 'kaggle_devset.py').read_bytes())
    for k in range(args.num_shards):
        slug = f'{args.slug}-{k}'
        out = args.out_root / slug
        out.mkdir(parents=True, exist_ok=True)
        source = CELL.format(script=script, tasks_name=args.tasks.name, shard=k, num_shards=args.num_shards)
        nb = {'cells': [{'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [],
                         'source': source.splitlines(keepends=True)}],
              'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}},
              'nbformat': 4, 'nbformat_minor': 5}
        (out / 'build.ipynb').write_text(json.dumps(nb))
        meta = {'id': f'{args.user}/{slug}', 'title': slug.replace('-', ' '), 'code_file': 'build.ipynb',
                'language': 'python', 'kernel_type': 'notebook', 'is_private': True, 'enable_gpu': False,
                'enable_tpu': False, 'enable_internet': True, 'dataset_sources': [args.dataset], 'competition_sources': [],
                'kernel_sources': [], 'model_sources': []}
        (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2))
        print(out)


if __name__ == '__main__':
    main()
