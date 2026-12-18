#!/usr/bin/env python3
"""Generate LoRA training data on a Kaggle TPU v5e-8: agent runs against vLLM-TPU (PLAN.md W4).

The 4xL4 GPU quota yields about 40 agent runs an hour. A TPU v5e-8 (8 chips, 128 GB HBM) serving
the 31B with vLLM-TPU can decode many sequences at once, and its quota is separate. --weights bf16
(the default) serves the unquantized QAT checkpoint (62 GB, which QAT keeps close to the int4 model)
under the scorer model's name and with the scorer checkpoint's tokenizer, chat template and
generation config, so prompts render as the scorer renders them; tg1 served agents with it for 8.4
hours. With --weights int4 vLLM-TPU serves the scorer's own checkpoint: tpu-inference's JAX path
keeps its compressed-tensors W4A16 weights as int4 in HBM (about 20 GB) and dequantizes them tile by
tile in the matmul kernel. If that server fails to start, or answers fewer than 3 in 4 replayed
requests with a tool call, the kernel restarts with bf16. No int4 server has served on a TPU yet: at
vLLM's default 0.9 memory utilization it ran out of HBM compiling (tg3), and gen4 (0.8) was cancelled
by Kaggle 35-40 minutes into its start. The weights decide the room left for the KV cache, and so
how many agents run: the bf16 server held 62.6k tokens (Oct 20), 4 agents, and int4 at 0.9 102.5k
(tpu-inference 0.31 keeps every layer's whole context, sliding-window layers included, because
Gemma 4 mixes head sizes).

vLLM-TPU has no LoRA for Gemma 4 (its JAX path builds no LoRA manager), so --weights merged serves an
adapter folded into the unquantized checkpoint (tools/merge_lora.py, in /tmp; checked against PEFT by
tools/tpu_cpu_test.py), served like bf16 and with no fallback: a broken merge must not produce runs
under the adapter's arm. --adapter names its folder on the VM, a path or a glob whose last epoch is
taken (/kaggle/working/adapters/l1-e* in a session that trained it, see tools/tpu_session.py). The
adapter costs no decode speed on the TPU, but on the scorer it does (rank 16: 31.4 instead of 34.7
tokens/s alone), so --r1 31.4 sets the time scale as the scorer would decode with it.

--phase runs servers one after another in one session, such as an A/B of an adapter against the bf16
base on the same tasks: each --phase KEY=VALUE,... (weights, adapter, r1) takes one group of the
kaggle_eval.py arguments after --, groups separated by ::, each with its own --arm names. Every phase
gets its own replay check, benchmark and time scale, and an equal share of the time left (after
about 0.5 h for each later phase's merge and server start).

kaggle_eval.py builds every listed task's sandbox environment before the first run, so list only
what the session can run. tg1 built 388 with 4 threads in 60 minutes after its benchmark, the
server idle meanwhile, and then ran its full 8.4 hours. --prebuild builds them with
--build-workers threads while vLLM-TPU loads instead; Kaggle cancelled all three sessions that did
(tg3, ab1, gen4, with 32 threads) before the build ended, giving no reason, so it is off by default.

The script kernel (TPU v5e-8, internet on):
  1. installs vllm-tpu in one venv and the harness (the wheelhouse's swegemma, adk-submission and
     adk-eval-core; google-adk, LiteLLM and the rest from PyPI) in a Python 3.12 venv;
  2. starts vLLM-TPU with the scorer's flags and logs its KV cache capacity;
  3. replays requests logged on the GPU (kaggle_eval.py --log-llm logs in an attached dataset) and
     compares the prompt token ids (datasets named *llmlog*); with --require-same, stops unless they match.
     Upload the logs renamed to <task>.jsonl.gz.bin: of an uploaded .jsonl.gz Kaggle serves only the first line;
  4. measures decode speed at 1 and N concurrent requests and sets the time scale so each agent
     gets as many decode tokens per scorer minute as on the scorer (34.7 tokens/s alone on 4xL4);
  5. runs tools/kaggle_eval.py --base-url on the tasks with N agents (graded inline, --log-llm),
     after building their environments.
Results go to /kaggle/working/gen/<arm>/shard_<k>/ as in a GPU session (tools/collect.py,
tools/sft_data.py); the checks to /kaggle/working/tpu/ (log.txt, summary.json, server.log).

  ~/gemma4-work/venv/bin/python tools/tpu_gen.py agents/v4 --tasks env/trainset_valid.txt \\
      --slug g4agent-tpugen1 --kernel-source jarski/g4agent-trainset-0 ... --requests jarski/g4agent-llmlog-v4dev \\
      --workers 24 --hours 7 -- --arm v4=/tmp/run/bundles/v4 --isolated --verify --devsets '**/devset' --log-llm
  kaggle kernels push -p ~/gemma4-work/kaggle/g4agent-tpugen1
  # an A/B of a trained adapter against the base, after training it in the same session:
  ... tools/tpu_gen.py agents/v4 --tasks env/devset_valid.txt ... \\
      --phase weights=merged,adapter='/kaggle/working/adapters/l1-e*',r1=31.4 --phase weights=bf16 \\
      -- --arm l1=/tmp/run/bundles/v4 --isolated --verify --devsets '**/devset' --log-llm \\
      :: --arm base=/tmp/run/bundles/v4 --isolated --verify --devsets '**/devset' --log-llm
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
import threading
import time
import urllib.request
from pathlib import Path

PAYLOAD = ''    # replaced by --write-kernel: kaggle_eval.py, kaggle_bench.py, pins.json, bundles, task ids
SETTINGS: dict = {}  # replaced by --write-kernel
OUT = Path('/kaggle/working/tpu')
RUN = Path('/tmp/run')
SVENV, HVENV = Path('/tmp/svenv'), Path('/tmp/hvenv')
VLLM_PINS = ['vllm-tpu==0.31.0']
# The harness imports none of torch, transformers or accelerate, which swegemma declares; versions as in
# the local harness venv, where the --log-llm smoke test ran.
HARNESS_PINS = ['google-adk==1.36.1', 'litellm==1.104.2', 'google-genai==2.29.0', 'openai==2.54.0',
                'pydantic==2.14.0', 'tokenizers==0.23.3', 'cachetools', 'docker', 'networkx', 'numpy',
                'python-dotenv', 'pyyaml', 'rich']
# The exact versions of everything, from env/tpu-vllm.lock.txt and env/tpu-harness.lock.txt, so the installs
# can't fail to resolve on the TPU VM (the first trainer session did); the pins above are the fallback.
LOCKS: dict = {}  # replaced by --write-kernel: {'vllm': [...], 'harness': [...]}
HOST_WHEELS = ('swegemma', 'adk_submission', 'adk_eval_core')
WHEELHOUSE = Path('/kaggle/input/datasets/metric/gemma-4-developer-agent-wheelhouse')
BF16_MODEL = 'google/gemma-4/transformers/gemma-4-31b-it-qat-q4_0-unquantized/2'
SCORER_MODEL = 'google/gemma-4/Other/gemma-4-31b-it-qat-w4a16-ct/2'
R1_SCORER = 34.7  # tokens/s, one sequence, the 31B on the scorer's 4xL4
WEIGHTS = ('int4', 'bf16', 'merged')
# vLLM sizes the KV cache from --gpu-memory-utilization (default 0.9). For the int4 weights that left the
# compiled step 0.89 GB short of a chip's 15.75 GB (tg3, Oct 23: 16.61 GB at compile); 0.8 frees 1.6 GB.
# bf16 and merged weights keep the default, with which tg1 served for 7.5 hours.
MEM_UTIL = {'int4': 0.8}
PORT = 8000
SUMMARY: dict = {}


def log(*a) -> None:
    msg = ' '.join(str(x) for x in a)
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)
    with open(OUT / 'log.txt', 'a') as f:
        f.write(msg + '\n')


def save() -> None:
    (OUT / 'summary.json').write_text(json.dumps(SUMMARY, indent=2, default=str))


def sh(cmd: str, tail: int = 3000) -> int:
    t = time.time()
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    log(f'$ {cmd[:300]}  [{time.time() - t:.0f}s, exit {r.returncode}]')
    if r.returncode or tail > 3000:
        log((r.stdout + r.stderr)[-tail:])
    return r.returncode


# ---------------------------------------------------------------- writing the kernel (local)

def write_kernel(args) -> None:
    root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(root / 'tools'))
    from kaggle_eval import MODELS, bundle_model
    from make_eval_notebook import payload

    task_ids = [t.split('#')[0].strip() for t in args.tasks.read_text().splitlines()]
    task_ids = [t for t in task_ids if t]
    model = bundle_model(args.bundles[0])
    settings = {'workers': args.workers, 'hours': args.hours, 'require_same': args.require_same,
                'served_name': str(MODELS[model][0]), 'tasks': len(task_ids), 'phases': args.phases,
                'prebuild': args.prebuild, 'build_workers': args.build_workers}
    src = Path(__file__).read_text()
    src = src.replace("PAYLOAD = ''", f"PAYLOAD = '{payload(args.bundles, task_ids, ('merge_lora.py',))}'", 1)
    src = src.replace('SETTINGS: dict = {}', f'SETTINGS: dict = {settings!r}', 1)
    locks = {k: [ln for ln in (root / 'env' / f'tpu-{k}.lock.txt').read_text().splitlines()
                 if ln.strip() and not ln.startswith('#')] for k in ('vllm', 'harness')}
    src = src.replace('LOCKS: dict = {}', f'LOCKS: dict = {locks!r}', 1)
    dest = args.out_root / args.slug
    dest.mkdir(parents=True, exist_ok=True)
    (dest / 'tpu_gen.py').write_text(src)
    meta = {
        'id': f'{args.user}/{args.slug}', 'title': args.slug.replace('-', ' '), 'code_file': 'tpu_gen.py',
        'language': 'python', 'kernel_type': 'script', 'is_private': True, 'enable_gpu': False,
        'enable_tpu': True, 'enable_internet': True, 'machine_shape': 'TpuV5E8',
        'dataset_sources': ['metric/gemma-4-developer-agent-wheelhouse', f'{args.user}/g4agent-repair-wheels',
                            f'{args.user}/g4agent-build-wheels', *args.requests, *args.dataset],
        'competition_sources': ['gemma-4-developer-agent'], 'kernel_sources': args.kernel_source,
        'model_sources': [BF16_MODEL, SCORER_MODEL],
    }
    (dest / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2))
    print(f'wrote {dest} ({(dest / "tpu_gen.py").stat().st_size / 1e3:.0f} kB, {len(task_ids)} tasks, {settings})')
    print(f'push with: kaggle kernels push -p {dest}')


# ---------------------------------------------------------------- running on the TPU VM

def unpack() -> None:
    RUN.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(base64.b64decode(PAYLOAD)), mode='r:gz') as tf:
        tf.extractall(RUN)


def make_venv(path: Path, python: str = '3.12') -> None:
    """uv provides a Python 3.12 whatever the image has (the harness needs 3.12 or newer)."""
    if sh(f'{sys.executable} -m pip install -q uv') == 0 and sh(f'{sys.executable} -m uv venv -q -p {python} {path}') == 0:
        return
    sh(f'{sys.executable} -m venv {path} && {path}/bin/pip install -q -U pip uv')


def pip(venv: Path, args: str) -> int:
    """uv pip install into a venv, up to three tries. Each venv has its own uv cache: the two installs run at
    once, and in tg2 (Oct 21) one waited out uv's 300-second lock on a wheel the other was downloading,
    while the other hit uv's 30-second download timeout."""
    rc = 1
    for attempt in range(3):
        rc = sh(f'UV_CACHE_DIR=/tmp/uv-cache-{venv.name} UV_HTTP_TIMEOUT=300 '
                f'{sys.executable} -m uv pip install -q -p {venv}/bin/python {args}')
        if rc == 0:
            break
        log(f'install into {venv} failed (try {attempt + 1} of 3)')
    return rc


def requirements(name: str, pins: list[str]) -> str:
    """pip arguments for a venv: its embedded lock, else the top-level pins."""
    if not LOCKS.get(name):
        return ' '.join(f'"{p}"' for p in pins)
    f = Path(f'/tmp/{name}-requirements.txt')
    f.write_text('\n'.join(LOCKS[name]) + '\n')
    return f'-r {f}'


def install_vllm(state: dict) -> None:
    t = time.time()
    make_venv(SVENV)
    state['vllm'] = pip(SVENV, requirements('vllm', VLLM_PINS))
    SUMMARY['install_vllm_s'] = round(time.time() - t)


def install_harness(state: dict) -> None:
    t = time.time()
    make_venv(HVENV)
    wh = WHEELHOUSE if WHEELHOUSE.exists() else next(  # not rglob: the task shards hold whole repositories
        p for pat in ('*/gemma-4-developer-agent-wheelhouse', '*/*/gemma-4-developer-agent-wheelhouse')
        for p in Path('/kaggle/input').glob(pat))
    wheels = [w for w in wh.glob('*.whl') if w.name.split('-')[0] in HOST_WHEELS]
    rc = pip(HVENV, '--no-deps ' + ' '.join(str(w) for w in wheels))
    rc = rc or pip(HVENV, requirements('harness', HARNESS_PINS))
    state['harness'] = rc
    SUMMARY['install_harness_s'] = round(time.time() - t)


def model_dirs() -> tuple[Path, Path | None]:
    dirs = [p.parent for p in Path('/kaggle/input/models').rglob('config.json') if any(p.parent.glob('*.safetensors'))]
    quantized = [d for d in dirs if 'quantization_config' in (d / 'config.json').read_text()]
    plain = [d for d in dirs if d not in quantized]
    if not plain:
        raise FileNotFoundError(f'no unquantized checkpoint under /kaggle/input: {dirs}')
    return plain[0], (quantized[0] if quantized else None)


def start_server(max_seqs: int, weights: str, merged: Path | None = None, tag: str = '') -> subprocess.Popen | None:
    """vLLM-TPU serving the scorer's int4 checkpoint itself (weights 'int4'), or the unquantized one ('bf16'),
    or that with an adapter merged in ('merged': the folder merged), these two with the scorer checkpoint's
    tokenizer, template and generation config. tag: the server log's name prefix."""
    model_dir, scorer_dir = model_dirs()
    if weights == 'int4' and scorer_dir:
        model, tok = scorer_dir, []
    else:
        same = {}
        for name in ('chat_template.jinja', 'tokenizer.json', 'tokenizer_config.json', 'generation_config.json'):
            a, b = model_dir / name, (scorer_dir / name) if scorer_dir else None
            same[name] = (a.read_bytes() == b.read_bytes()) if b and a.exists() and b.exists() else 'missing'
        SUMMARY['checkpoint_files_same'] = same
        log('bf16 vs scorer checkpoint files identical:', same)
        model, weights = (merged, 'merged') if weights == 'merged' and merged else (model_dir, 'bf16')
        tok = ['--tokenizer', str(scorer_dir), '--generation-config', str(scorer_dir)] if scorer_dir else []
    SUMMARY['weights'] = weights
    cmd = [str(SVENV / 'bin/python'), '-m', 'vllm.entrypoints.openai.api_server', '--model', str(model), *tok,
           '--served-model-name', SETTINGS['served_name'], '--host', '127.0.0.1', '--port', str(PORT),
           '--max-model-len', '32768', '--dtype', 'bfloat16', '--tensor-parallel-size', '8',
           '--enable-auto-tool-choice', '--tool-call-parser', 'gemma4', '--reasoning-parser', 'gemma4',
           '--reasoning-config', json.dumps({'reasoning_start_str': '<|channel>', 'reasoning_end_str': '<channel|>'}),
           '--max-num-seqs', str(max_seqs)]
    if weights in MEM_UTIL:
        cmd += ['--gpu-memory-utilization', str(MEM_UTIL[weights])]
    log('$', ' '.join(cmd))
    t = time.time()
    log_file = OUT / f'server-{tag}{weights}.log'
    server_log = open(log_file, 'w')
    proc = subprocess.Popen(cmd, stdout=server_log, stderr=subprocess.STDOUT, start_new_session=True)
    while time.time() - t < 3600 and proc.poll() is None:
        try:
            urllib.request.urlopen(f'http://127.0.0.1:{PORT}/v1/models', timeout=5).read()
            break
        except Exception:  # noqa: BLE001 - not up yet
            time.sleep(15)
    server_log.flush()
    text = log_file.read_text(errors='replace')
    SUMMARY['kv_cache_lines'] = [ln.strip() for ln in text.splitlines()
                                 if any(k in ln for k in ('KV cache', 'kv cache', 'concurrency', 'HBM'))][-12:]
    log('\n'.join(SUMMARY['kv_cache_lines']))
    if proc.poll() is not None or time.time() - t >= 3600:
        SUMMARY['error'] = f'{weights} server did not start'
        log(text[-6000:])
        stop_server(proc)
        return None
    SUMMARY['server_ready_s'] = round(time.time() - t)
    log(f'server ready after {time.time() - t:.0f}s')
    return proc


def stop_server(proc: subprocess.Popen) -> None:
    """The API server and its engine process (its own session), so the TPU is free for the next server."""
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(proc.pid, sig)
            proc.wait(timeout=120)
            break
        except (subprocess.TimeoutExpired, ProcessLookupError):
            continue
    time.sleep(10)
    Path('/tmp/libtpu_lockfile').unlink(missing_ok=True)


def post(body: dict, timeout: float = 1800) -> dict:
    req = urllib.request.Request(f'http://127.0.0.1:{PORT}/v1/chat/completions', data=json.dumps(body).encode(),
                                 headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def replay(limit: int = 24) -> tuple[int, int, int]:
    """Logged GPU requests (llm/*.jsonl.gz) -> (answered, same prompt token ids, answered with a tool call)."""
    import gzip
    from concurrent.futures import ThreadPoolExecutor

    rows = []
    logs = [f for d in sorted(Path('/kaggle/input/datasets').glob('*/*llmlog*')) for f in sorted(d.rglob('*.jsonl*'))]
    for f in logs:  # .jsonl.gz, or as Kaggle stored it
        with open(f, 'rb') as fh:
            gz = fh.read(2) == b'\x1f\x8b'
        with (gzip.open(f, 'rt') if gz else open(f)) as fh:
            calls = [r for r in map(json.loads, fh) if (r.get('request') or {}).get('tools') and r.get('prompt_token_ids')]
        if calls:  # each task's first call and its sixth (thoughts, tool calls and tool results rendered)
            rows += [calls[0]] + ([calls[min(5, len(calls) - 1)]] if len(calls) > 1 else [])
        if len(rows) >= limit:
            break

    def one(r: dict) -> dict:
        req = {**r['request'], 'model': SETTINGS['served_name'], 'return_token_ids': True}
        try:
            resp = post(req)
        except Exception as e:  # noqa: BLE001
            return {'error': repr(e)[:1000]}
        msg = (resp.get('choices') or [{}])[0].get('message') or {}
        ids, gpu = resp.get('prompt_token_ids') or [], r['prompt_token_ids']
        diff = next((i for i, (a, b) in enumerate(zip(ids, gpu)) if a != b), None)
        return {'same': ids == gpu, 'tokens': len(ids), 'gpu_tokens': len(gpu), 'first_diff': diff,
                'tool_calls': [tc['function']['name'] for tc in msg.get('tool_calls') or []],
                'reasoning': bool(msg.get('reasoning_content') or msg.get('reasoning')),
                'completion_tokens': (resp.get('usage') or {}).get('completion_tokens')}

    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(one, rows))
    for x in results:
        log('replay', x)
    ok = [x for x in results if 'error' not in x]
    SUMMARY['replays'] = {'n': len(rows), 'ok': len(ok), 'same_prompt_ids': sum(x['same'] for x in ok),
                          'with_tool_call': sum(bool(x['tool_calls']) for x in ok),
                          'with_reasoning': sum(x['reasoning'] for x in ok)}
    log('replays:', SUMMARY['replays'])
    return len(ok), sum(x['same'] for x in ok), sum(bool(x['tool_calls']) for x in ok)


def bench(levels: list[int]) -> dict[int, float]:
    """Median per-sequence decode tokens/s at each concurrency (kaggle_bench.run_level, ~12k-token prompts)."""
    code = ('import json, statistics, sys; sys.path.insert(0, "/tmp/run"); import kaggle_bench as kb\n'
            f'out = {{}}\nfor c in {levels!r}:\n'
            f'    rows = kb.run_level("http://127.0.0.1:{PORT}/v1", {SETTINGS["served_name"]!r}, c, 384, 40000, f"tpu{{c}}")\n'
            '    tps = [r["decode_tps"] for r in rows if r.get("decode_tps")]\n'
            '    out[c] = {"median_tps": statistics.median(tps) if tps else None, "ok": len(tps),\n'
            '              "ttft": statistics.median([r["ttft"] for r in rows if r.get("ttft")] or [0]),\n'
            '              "errors": [r["error"][:300] for r in rows if r.get("error")][:3]}\n'
            '    print(json.dumps({c: out[c]}), flush=True)\n'
            f'open("{OUT}/bench.json", "w").write(json.dumps(out))\n')
    r = subprocess.run([str(HVENV / 'bin/python'), '-c', code], capture_output=True, text=True)
    log(r.stdout[-3000:], r.stderr[-2000:] if r.returncode else '')
    res = json.loads((OUT / 'bench.json').read_text()) if (OUT / 'bench.json').exists() else {}
    SUMMARY['bench'] = res
    return {int(c): v['median_tps'] for c, v in res.items() if v.get('median_tps')}


def run() -> None:
    """tools/tpu_session.py runs this after training in the same session: it passes the session's start
    (SESSION_T0) and budget (SESSION_HOURS), which then replace this kernel's own."""
    OUT.mkdir(parents=True, exist_ok=True)
    if os.environ.pop('TPU_LIBRARY_PATH', None):  # the image's libtpu, for its own JAX; vllm-tpu brings its own
        log('unset TPU_LIBRARY_PATH')
    t_start = float(os.environ.get('SESSION_T0') or time.time())
    hours = float(os.environ.get('SESSION_HOURS') or SETTINGS['hours'])
    SUMMARY.update({'start': time.strftime('%Y-%m-%d %H:%M:%S'), 'settings': SETTINGS, 'hours': hours,
                    'session_t0': time.strftime('%H:%M:%S', time.localtime(t_start))})
    sh('python3 -V; nproc; free -g; df -h /tmp /kaggle/working | tail -2; ls /kaggle/input', tail=4000)
    unpack()
    state: dict = {}
    threads = [threading.Thread(target=f, args=(state,)) for f in (install_vllm, install_harness)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    sh(f'{SVENV}/bin/python -m pip list 2>/dev/null | grep -i -E "^(vllm|tpu.inference|jax|jaxlib|libtpu|torch|transformers) "; '
       f'{HVENV}/bin/python -V', tail=4000)
    if state.get('vllm') or state.get('harness'):
        SUMMARY['error'] = f'install failed: {state}'
        save()
        return
    # Every listed task's sandbox environment is built before the first run (module docstring): by kaggle_eval
    # after the benchmark, as in tg1, or with --prebuild while vLLM-TPU loads. The runs reuse them.
    phases = SETTINGS.get('phases') or [{'weights': SETTINGS.get('weights', 'bf16'), 'eval_args': SETTINGS['eval_args']}]
    # An adapter the session was to train but didn't (its training failed) drops its phases, so the others get the time
    dropped = [p for p in phases if p['weights'] == 'merged' and resolve_adapter(p['adapter']) is None]
    if dropped:
        SUMMARY['dropped_phases'] = dropped
        log(f'no adapter for {len(dropped)} phase(s), dropped: {[p["adapter"] for p in dropped]}')
        phases = [p for p in phases if p not in dropped]
    if not phases:
        SUMMARY['error'] = 'no phase left'
        save()
        return
    eval_cmd = [str(HVENV / 'bin/python'), str(RUN / 'kaggle_eval.py'), '--bundle', str(RUN / 'bundle'),
                '--task-ids', str(RUN / 'task_ids.txt'), '--pins', str(RUN / 'pins.json'), '--skip-install',
                '--out', '/kaggle/working/gen', '--build-workers', str(SETTINGS.get('build_workers', 4))]

    def prebuild() -> None:
        t = time.time()
        # not captured: its progress lines (environments built, /tmp and memory free) reach the session log
        rc = subprocess.run([*eval_cmd, *phases[0]['eval_args'], '--build-only']).returncode
        SUMMARY['prebuild'] = {'exit': rc, 'minutes': round((time.time() - t) / 60, 1)}
        log(f'environments prebuilt in {(time.time() - t) / 60:.1f} min, exit {rc}')

    builder = threading.Thread(target=prebuild if SETTINGS.get('prebuild') else (lambda: None))
    builder.start()
    SUMMARY['phases'] = []
    for i, phase in enumerate(phases):
        ev = phase['eval_args']
        rec = {'weights': phase['weights'], 'arms': [ev[k + 1].split('=')[0] for k, a in enumerate(ev[:-1]) if a == '--arm']}
        SUMMARY['phases'].append(rec)
        left = hours - (time.time() - t_start) / 3600
        if left < 0.75:
            rec['error'] = f'skipped: {left:.2f} h left'
            log(f'phase {i}: {rec["error"]}')
            continue
        log(f'phase {i}: {phase}')
        try:
            run_phase(i, phase, rec, eval_cmd, builder, len(phases) - i, t_start, hours)
        except Exception:  # noqa: BLE001 - the next phase may still run
            import traceback
            rec['error'] = traceback.format_exc()[-2000:]
            log(f'phase {i} failed: {rec["error"]}')
        save()
    builder.join()
    SUMMARY['end'] = time.strftime('%Y-%m-%d %H:%M:%S')
    save()


PHASE_KEYS = ('weights', 'attempts', 'server_ready_s', 'kv_cache_lines', 'replays', 'bench', 'workers', 'time_scale',
              'max_hours', 'eval_exit', 'error')


def resolve_adapter(pattern: str) -> Path | None:
    """An adapter folder: the path, or of a glob's matches the last epoch (<name>-e<k>)."""
    import glob
    import re
    found = [Path(p) for p in glob.glob(pattern) if (Path(p) / 'adapter_config.json').exists()]

    def epoch(p: Path) -> tuple:
        m = re.search(r'-e(\d+)$', p.name)
        return (int(m.group(1)) if m else -1, p.name)

    return max(found, key=epoch) if found else None


def run_phase(i: int, phase: dict, rec: dict, eval_cmd: list[str], builder: threading.Thread, n_left: int,
              t_start: float, hours: float) -> None:
    """One server (merging the adapter first if the phase has one), its checks, and the phase's runs."""
    import re
    for k in PHASE_KEYS:
        SUMMARY.pop(k, None)
    weights, merged, proc = phase['weights'], None, None
    tag = f'p{i}-' if len(SETTINGS.get('phases') or []) > 1 else ''
    try:
        if weights == 'merged':
            adapter = resolve_adapter(phase['adapter'])
            if adapter is None:
                SUMMARY['error'] = f'no adapter at {phase["adapter"]}'
                log(f'phase {i}: {SUMMARY["error"]}')
                return
            merged = Path(f'/tmp/merged-{i}')
            shutil.rmtree(merged, ignore_errors=True)
            t = time.time()
            rc = sh(f'{sys.executable} {RUN / "merge_lora.py"} {model_dirs()[0]} {adapter} {merged} --workers 16', tail=4000)
            rec.update({'adapter': str(adapter), 'merge_s': round(time.time() - t)})
            if rc:
                SUMMARY['error'] = f'merging {adapter} failed'
                return
        cap = min(SETTINGS['workers'], max(1, (os.cpu_count() or 8) // 3))
        attempts = [weights] + (['bf16'] if weights == 'int4' else [])
        SUMMARY['attempts'] = []
        compared = same = 0
        for j, w in enumerate(attempts):
            proc = start_server(max_seqs=cap + 8, weights=w, merged=merged, tag=tag)
            save()
            if proc is None:
                SUMMARY['attempts'].append({'weights': w, 'error': SUMMARY.get('error')})
                continue
            workers = cap
            found = [float(m.group(1)) for ln in SUMMARY['kv_cache_lines']
                     for m in [re.search(r'concurrency for [\d,]+ tokens per request: ([\d.]+)', ln)] if m]
            if found:  # agents average about 12k tokens of context: about 2.5 per full 32k context
                workers = min(workers, max(4, int(found[-1] * 2.5)))
                log(f'KV cache holds {found[-1]}x 32k contexts -> {workers} agents')
            compared, same, calls = replay()
            SUMMARY['attempts'].append({'weights': w, 'server_ready_s': SUMMARY.get('server_ready_s'),
                                        'kv_32k_contexts': found[-1] if found else None, 'replays': SUMMARY.get('replays')})
            save()
            if calls < 0.75 * max(compared, 1):
                if j < len(attempts) - 1:
                    log(f'{w}: {calls} of {compared} replayed requests answered with a tool call; '
                        f'restarting with {attempts[j + 1]} weights')
                    stop_server(proc)
                    proc = None
                    continue
                if w == 'merged':  # its runs would count as the adapter's
                    SUMMARY['error'] = f'merged model: {calls} of {compared} replayed requests answered with a tool call'
                    log(SUMMARY['error'])
                    return
            break
        if proc is None:
            SUMMARY['error'] = f'no server started ({attempts})'
            return
        SUMMARY.pop('error', None)
        if SETTINGS['require_same'] and (compared == 0 or same < 0.9 * compared):
            SUMMARY['error'] = f'prompt token ids differ from the GPU logs ({same}/{compared}): runs skipped'
            log(SUMMARY['error'])
            return
        tps = bench(sorted({1, 8, workers}))
        save()
        if workers not in tps:
            SUMMARY['error'] = 'no decode measurement at the planned concurrency'
            return
        r1 = phase.get('r1') or R1_SCORER
        scale = round(r1 / tps[workers], 3)
        SUMMARY.update({'workers': workers, 'time_scale': scale})
        log(f'{workers} agents; decode {tps[workers]:.1f} tokens/s per sequence -> time scale {scale} (scorer {r1})')
        builder.join()  # the run must not build an environment the prebuild is still building
        left = hours - (time.time() - t_start) / 3600
        # later phases each need about 0.5 h to merge, start their server and benchmark it
        budget = (left - 0.4 - 0.5 * (n_left - 1)) / n_left
        SUMMARY['max_hours'] = round(max(0.2, budget), 2)
        cmd = [*eval_cmd, *phase['eval_args'], '--base-url', f'http://127.0.0.1:{PORT}/v1', '--workers', str(workers),
               '--time-scale', str(scale), '--max-hours', f'{SUMMARY["max_hours"]:.2f}']
        log('$', shlex.join(cmd))
        save()
        SUMMARY['eval_exit'] = subprocess.run(cmd).returncode
    finally:
        if proc is not None:
            stop_server(proc)
        if merged:
            shutil.rmtree(merged, ignore_errors=True)
        rec.update({k: SUMMARY[k] for k in PHASE_KEYS if k in SUMMARY})
        save()


def parse_phases(args, ap) -> list[dict]:
    """The phases' settings: from --phase and the ::-separated argument groups, or one from --weights."""
    groups, cur = [], []
    for a in args.eval_args:
        if a == '::':
            groups.append(cur)
            cur = []
        else:
            cur.append(a)
    groups.append(cur)
    if args.phase:
        if len(groups) != len(args.phase):
            ap.error(f'{len(args.phase)} --phase options but {len(groups)} argument groups after --')
        specs = []
        for spec in args.phase:
            d = dict(kv.split('=', 1) for kv in spec.split(',') if kv)
            if set(d) - {'weights', 'adapter', 'r1'}:
                ap.error(f'--phase {spec}: unknown keys {sorted(set(d) - {"weights", "adapter", "r1"})}')
            specs.append(d)
    elif len(groups) > 1:
        ap.error(':: separates the argument groups of --phase options')
    else:
        specs = [{'weights': args.weights, 'adapter': args.adapter, 'r1': args.r1}]
    phases, arms = [], []
    for d, group in zip(specs, groups):
        if d.get('weights') not in WEIGHTS:
            ap.error(f'phase {d}: weights must be one of {WEIGHTS}')
        if (d['weights'] == 'merged') != bool(d.get('adapter')):
            ap.error(f'phase {d}: an adapter goes with weights=merged, and only with it')
        names = [group[i + 1].split('=')[0] for i, a in enumerate(group[:-1]) if a == '--arm']
        if len(groups) > 1 and not names:
            ap.error(f'phase {d}: with several phases each needs its own --arm names')
        arms += names
        phases.append({**{k: v for k, v in d.items() if v not in (None, '')}, 'eval_args': group,
                       **({'r1': float(d['r1'])} if d.get('r1') else {})})
    if len(set(arms)) < len(arms):
        ap.error(f'arm names repeat across phases: {arms}')
    return phases


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('bundles', type=Path, nargs='*', help='bundle folders (with --write-kernel); the first is the default')
    ap.add_argument('--tasks', type=Path)
    ap.add_argument('--slug', default='g4agent-tpugen')
    ap.add_argument('--user', default='jarski')
    ap.add_argument('--out-root', type=Path, default=Path.home() / 'gemma4-work' / 'kaggle')
    ap.add_argument('--kernel-source', action='append', default=[], help='built task shards to attach')
    ap.add_argument('--requests', action='append', default=[], help='dataset(s) of GPU llm logs for the replay check')
    ap.add_argument('--workers', type=int, default=24, help='agents at once (capped at CPUs / 3)')
    ap.add_argument('--hours', type=float, default=7.0, help='session budget; runs stop starting before it')
    ap.add_argument('--weights', choices=WEIGHTS, default='bf16',
                    help="serve the unquantized checkpoint, the scorer's int4 one (falls back to bf16 if it fails; "
                         "not yet served on a TPU), or the unquantized one with --adapter merged in")
    ap.add_argument('--adapter', help='with --weights merged: the adapter folder on the TPU VM, a path or a glob '
                                      '(the last epoch of several), such as /kaggle/working/adapters/l1-e*')
    ap.add_argument('--r1', type=float, help=f"the scorer's decode rate for one sequence that the time scale assumes "
                                             f"(default {R1_SCORER}; 31.4 with a rank-16 adapter)")
    ap.add_argument('--phase', action='append', default=[], metavar='KEY=VALUE,...',
                    help='a server and its runs, one after another (keys weights, adapter, r1); the kaggle_eval.py '
                         'arguments after -- split by :: into one group per phase')
    ap.add_argument('--dataset', action='append', default=[], help='more datasets to attach, such as an adapter')
    ap.add_argument('--prebuild', action=argparse.BooleanOptionalAction, default=False,
                    help='build the sandbox environments while vLLM-TPU loads (Kaggle cancelled all three sessions '
                         'that did); by default kaggle_eval.py builds them after the benchmark, as in tg1')
    ap.add_argument('--build-workers', type=int, default=4, help='threads building the sandbox environments')
    ap.add_argument('--require-same', action=argparse.BooleanOptionalAction, default=True,
                    help='skip the runs unless 90%% of replayed prompts tokenize exactly as on the GPU')
    argv = sys.argv[1:]
    cut = argv.index('--') if '--' in argv else len(argv)
    args = ap.parse_args(argv[:cut])
    args.eval_args = argv[cut + 1:]
    if args.bundles:
        if not args.tasks:
            ap.error('--tasks is required with a bundle')
        args.phases = parse_phases(args, ap)
        write_kernel(args)
    else:
        run()


if __name__ == '__main__':
    main()
