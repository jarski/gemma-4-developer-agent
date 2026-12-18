#!/usr/bin/env python3
"""Write a Kaggle 4xL4 notebook that runs tools/kaggle_eval.py on a bundle and task list.

The runner, the bundle, the task ids and env/pins.json are embedded as a base64 tarball.
The notebook attaches the competition, the wheelhouse, the model and our private
repair-wheel dataset, and saves results to /kaggle/working/results.
  ~/gemma4-work/venv/bin/python tools/make_eval_notebook.py agents/v0 --tasks panel.txt -- --workers 1 --isolated \\
      --out /kaggle/working/seq :: --workers 3 --isolated --skip-install --out /kaggle/working/par3
  kaggle kernels push -p ~/gemma4-work/kaggle/g4agent-eval
  kaggle kernels status jarski/g4agent-eval
  kaggle kernels output jarski/g4agent-eval -p ~/gemma4-work/results/<run>
--bench '<kaggle_bench.py args>' (repeatable) adds decode-speed benchmark cells before the runs,
--bench-after the same after them. --gate-tps N stops the notebook before the runs when the first
benchmark's model decodes one sequence slower than N tokens/s (or the benchmark failed), and
--gate-answer NAME=TEXT unless its trained adapter NAME answered the check question with TEXT, and
--gate-nll NAME=MARGIN unless adapter NAME's loss on the trainer's sequences (kaggle_bench.py --nll: held-out,
or with --nll-split train a sample of the memorized training sequences) is at least MARGIN below the base
model's (otherwise vLLM isn't serving what was trained); if the loss can't be measured
(an error, such as running out of GPU memory), the runs go ahead, since the speed gate has checked
that the adapter loads and decodes.
Adapter weights are too large to embed (the API refuses notebooks over about 1 MB): put them in a
private dataset (--dataset) and add --adapter NAME=GLOB, which copies the first folder under
/kaggle/input matching GLOB that holds an adapter_config.json into the first bundle's adapters/NAME/,
before any benchmark cell. Datasets mount at /kaggle/input/datasets/<owner>/<slug>:
  ... agents/v4-l1 --dataset jarski/g4agent-adapter-l1 --adapter l1=datasets/jarski/g4agent-adapter-l1 ...
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import shlex
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

CELL_SETUP = '''import base64, io, tarfile
from pathlib import Path
PAYLOAD = "{payload}"
run = Path("/tmp/run")
run.mkdir(parents=True, exist_ok=True)
with tarfile.open(fileobj=io.BytesIO(base64.b64decode(PAYLOAD)), mode="r:gz") as tf:
    tf.extractall(run, filter="data")
print(sorted(str(p.relative_to(run)) for p in run.rglob("*") if p.is_file()))
'''

CELL_RUN = '''import subprocess, sys
cmd = [sys.executable, "/tmp/run/kaggle_eval.py", "--bundle", "/tmp/run/bundle",
       "--task-ids", "/tmp/run/task_ids.txt", "--pins", "/tmp/run/pins.json", {args}]  # a later --bundle wins
print(" ".join(cmd), flush=True)
proc = subprocess.run(cmd)
print("exit code", proc.returncode)
'''

CELL_GATE = '''import json, statistics
from pathlib import Path
summary = Path("{summary}")
rows = json.loads(summary.read_text()) if summary.exists() else []
tps = [s["median_tps"] for s in rows if s.get("model") == "base" and s.get("concurrency") == 1 and s.get("median_tps")]
tps = statistics.median(tps) if tps else 0.0
print(f"decode {{tps:.1f}} tokens/s alone; the runs need {gate}", flush=True)
if tps < {gate}:
    raise RuntimeError("below the speed gate: the runs are skipped")
'''

CELL_GATE_ANSWER = '''import json
from pathlib import Path
results = Path("{results}")
rows = [json.loads(x) for x in results.read_text().splitlines() if x.strip()] if results.exists() else []
texts = [r.get("lora_text", "") for r in rows if r.get("config") == "{name}" and "lora_text" in r]
print("{name}: adapter answers", texts[:1], flush=True)
if not any("{text}" in t for t in texts):
    raise RuntimeError("adapter {name} did not answer with {text}: the runs are skipped")
'''

CELL_GATE_NLL = '''import json
from pathlib import Path
results = Path("{results}")
rows = [json.loads(x) for x in results.read_text().splitlines() if x.strip()] if results.exists() else []
row = next((r for r in rows if r.get("config") == "{name}" and r.get("kind") == "nll"), None)
print("{name}:", row and row.get("nll_split", "held"), "loss", row and (row.get("nll_lora"), row.get("nll_base"), row.get("nll_seqs")), flush=True)
if row is not None and row.get("nll_lora") is None:
    # the measurement failed (such as full-vocabulary prompt logprobs running a GPU out of memory), which says
    # nothing about the adapter; the speed gate has checked that it loads and decodes, so the runs go ahead
    print("{name}: the loss could not be measured; the runs go ahead:", str(row.get("error"))[:800], flush=True)
elif row is None or not row["nll_lora"] < row["nll_base"] - {margin}:
    raise RuntimeError("adapter {name} does not lower the loss by {margin}: the runs are skipped")
'''

CELL_ADAPTER = '''import shutil
from pathlib import Path
src = next((p for p in sorted(Path("/kaggle/input").glob("{glob}")) if (p / "adapter_config.json").is_file()), None)
if src is None:
    raise RuntimeError("no adapter folder matches /kaggle/input/{glob}")
for dest in (Path("/tmp/run/bundles/{bundle}/adapters/{name}"), Path("/tmp/run/bundle/adapters/{name}")):
    shutil.copytree(src, dest, dirs_exist_ok=True)
    print(dest, "from", src, sorted((p.name, p.stat().st_size) for p in dest.iterdir()), flush=True)
'''

CELL_BENCH = '''import subprocess, sys
cmd = [sys.executable, "/tmp/run/kaggle_bench.py", {args}]
print(" ".join(cmd), flush=True)
print("exit code", subprocess.run(cmd).returncode)
'''


def payload(bundles: list[Path], task_ids: list[str], tools: tuple[str, ...] = ()) -> str:
    """Bundles go to bundles/<folder name>/; the first one also to bundle/ (the runs' default). tools: more
    files of tools/ to include."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w:gz') as tf:
        for name in ('kaggle_eval.py', 'kaggle_bench.py', *tools):
            tf.add(ROOT / 'tools' / name, arcname=name)
        tf.add(ROOT / 'env' / 'pins.json', arcname='pins.json')
        for i, bundle in enumerate(bundles):
            for p in sorted(bundle.rglob('*')):
                if p.is_file() and p.name != '.DS_Store' and '__pycache__' not in p.parts:
                    tf.add(p, arcname=f'bundles/{bundle.name}/{p.relative_to(bundle)}')
                    if i == 0:
                        tf.add(p, arcname=f'bundle/{p.relative_to(bundle)}')
        data = ('\n'.join(task_ids) + '\n').encode()
        info = tarfile.TarInfo('task_ids.txt')
        info.size = len(data)
        tf.addfile(info, io.BytesIO(data))
    return base64.b64encode(buf.getvalue()).decode()


def bench_out(bench: str) -> Path:
    words = shlex.split(bench)
    return Path(words[words.index('--out') + 1] if '--out' in words else '/kaggle/working/bench')


def code_cell(source: str) -> dict:
    return {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [],
            'source': source.splitlines(keepends=True)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('bundles', type=Path, nargs='+',
                    help='bundle folders, embedded as /tmp/run/bundles/<folder name>; the first is the default')
    ap.add_argument('--tasks', required=True, type=Path, help='file with one instance id per line')
    ap.add_argument('--user', default='jarski')
    ap.add_argument('--slug', default='g4agent-eval')
    ap.add_argument('--out-root', type=Path, default=Path.home() / 'gemma4-work' / 'kaggle')
    ap.add_argument('--cpu', action='store_true', help='CPU session (e.g. --gold checks): no GPU, no machine shape')
    ap.add_argument('--bench', action='append', default=[], metavar='ARGS',
                    help="kaggle_bench.py arguments for a benchmark cell run before the evaluation runs; repeatable")
    ap.add_argument('--bench-after', action='append', default=[], metavar='ARGS',
                    help='the same, run after the evaluation runs')
    ap.add_argument('--gate-answer', action='append', default=[], metavar='NAME=TEXT',
                    help="skip the runs unless the first --bench's trained adapter NAME answered its check question "
                         "with TEXT (e.g. probe=TANGERINE-NEBULA-42, a memorization adapter's answer)")
    ap.add_argument('--gate-nll', action='append', default=[], metavar='NAME=MARGIN',
                    help="skip the runs unless the first --bench's trained adapter NAME (with --nll) lowers the "
                         "held-out loss by at least MARGIN nats per target token")
    ap.add_argument('--gate-tps', type=float,
                    help='skip the runs unless the first --bench measured at least this many tokens/s alone')
    ap.add_argument('--dataset', action='append', default=[], help='attach this dataset too (e.g. an adapter); repeatable')
    ap.add_argument('--adapter', action='append', default=[], metavar='NAME=GLOB',
                    help="copy the adapter folder matching /kaggle/input/GLOB into the first bundle's adapters/NAME/")
    ap.add_argument('--kernel-source', action='append', default=[],
                    help='attach this notebook\'s output (e.g. jarski/g4agent-devset-0); repeatable')
    ap.add_argument('--image', default='gcr.io/kaggle-private-byod/python@sha256:'
                    '37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461',
                    help="the official getting-started notebook's image; '' for Kaggle's default")
    argv = sys.argv[1:]
    cut = argv.index('--') if '--' in argv else len(argv)
    args = ap.parse_args(argv[:cut])
    args.runner_args = argv[cut + 1:]  # for kaggle_eval.py; '::' separates runs (one cell each)

    task_ids = [t.split('#')[0].strip() for t in args.tasks.read_text().splitlines()]
    task_ids = [t for t in task_ids if t]
    extra = [a for a in args.runner_args if a != '--']
    runs, current = [], []
    for a in extra:
        if a == '::':
            runs.append(current)
            current = []
        else:
            current.append(a)
    runs.append(current)
    if '--skip-install' in runs[0] and not any('--skip-install' not in shlex.split(b) for b in args.bench[:1]):
        ap.error('the first run passes --skip-install, but no earlier cell installs the wheelhouse '
                 '(only a first --bench cell without --skip-install does)')
    sys.path.insert(0, str(ROOT / 'tools'))
    from kaggle_eval import MODEL, bundle_model
    models = {bundle_model(b) for b in args.bundles} if not args.cpu else {MODEL}
    for bench in args.bench + args.bench_after:
        words = shlex.split(bench)
        models.add(words[words.index('--model') + 1] if '--model' in words else MODEL)
    models = sorted(models)
    out = args.out_root / args.slug
    out.mkdir(parents=True, exist_ok=True)
    nb = {
        'cells': [
            code_cell(CELL_SETUP.format(payload=payload(args.bundles, task_ids))),
            *(code_cell(CELL_ADAPTER.format(glob=a.split('=', 1)[1], name=a.split('=', 1)[0], bundle=args.bundles[0].name))
              for a in args.adapter),
            *(code_cell(CELL_BENCH.format(args=', '.join(json.dumps(a) for a in shlex.split(b)))) for b in args.bench),
            *([code_cell(CELL_GATE.format(summary=bench_out(args.bench[0]) / 'summary.json', gate=args.gate_tps))]
              if args.gate_tps and args.bench else []),
            *(code_cell(CELL_GATE_ANSWER.format(results=bench_out(args.bench[0]) / 'results.jsonl',
                                                name=g.split('=', 1)[0], text=g.split('=', 1)[1]))
              for g in (args.gate_answer if args.bench else [])),
            *(code_cell(CELL_GATE_NLL.format(results=bench_out(args.bench[0]) / 'results.jsonl',
                                             name=g.split('=', 1)[0], margin=float(g.split('=', 1)[1])))
              for g in (args.gate_nll if args.bench else [])),
            *(code_cell(CELL_RUN.format(args=', '.join(json.dumps(a) for a in run))) for run in runs if run),
            *(code_cell(CELL_BENCH.format(args=', '.join(json.dumps(a) for a in shlex.split(b))))
              for b in args.bench_after),
        ],
        'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}},
        'nbformat': 4, 'nbformat_minor': 5,
    }
    text = json.dumps(nb, indent=1)
    if len(text) > 1_000_000:
        ap.error(f'the notebook would be {len(text)} bytes, over the API limit of about 1 MB '
                 '(adapter weights belong in a dataset: --dataset with --adapter)')
    (out / 'eval.ipynb').write_text(text)
    meta = {
        'id': f'{args.user}/{args.slug}',
        'title': args.slug.replace('-', ' '),
        'code_file': 'eval.ipynb',
        'language': 'python',
        'kernel_type': 'notebook',
        'is_private': True,
        'enable_gpu': not args.cpu,
        'enable_tpu': False,
        'enable_internet': False,
        'dataset_sources': ['metric/gemma-4-developer-agent-wheelhouse', f'{args.user}/g4agent-repair-wheels',
                            f'{args.user}/g4agent-build-wheels', *args.dataset],
        'competition_sources': ['gemma-4-developer-agent'],
        'kernel_sources': args.kernel_source,
        'model_sources': [f'google/gemma-4/Other/{m}/2' for m in models],
    }
    if not args.cpu:
        meta['machine_shape'] = 'NvidiaL4'
    if args.image:
        meta['docker_image'] = args.image
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2))
    for a in args.adapter:
        print(f'{out}: adapter {a.split("=", 1)[0]} from /kaggle/input/{a.split("=", 1)[1]} into {args.bundles[0].name}')
    for bench in args.bench:
        print(f'{out}: kaggle_bench.py {bench}')
    if args.gate_tps and args.bench:
        print(f'{out}: runs only if the first benchmark decodes at least {args.gate_tps} tokens/s alone')
    for g in (args.gate_answer if args.bench else []):
        print(f'{out}: runs only if adapter {g.split("=", 1)[0]} answers with {g.split("=", 1)[1]}')
    for g in (args.gate_nll if args.bench else []):
        print(f'{out}: runs only if adapter {g.split("=", 1)[0]} lowers the loss by {g.split("=", 1)[1]}')
    for run in runs:
        if run:
            print(f'{out}: {len(task_ids)} tasks, models {models}, kaggle_eval.py {shlex.join(run)}')
    for bench in args.bench_after:
        print(f'{out}: then kaggle_bench.py {bench}')


if __name__ == '__main__':
    main()
