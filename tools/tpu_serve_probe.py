#!/usr/bin/env python3
"""Probe serving Gemma 4 31B with vLLM-TPU on a Kaggle TPU v5e-8 (PLAN.md W4, data generation).

Generating training data is limited by the GPU quota (about 40 agent runs per 4xL4 hour). If the
TPU can serve the model with the scorer's parsers, agent runs on the TPU VM would turn the TPU
quota into data. vLLM-TPU (tpu-inference) has no int4 w4a16 kernel, so this serves the bf16
unquantized QAT checkpoint, which QAT keeps close to the int4 model the scorer serves, with the
scorer checkpoint's tokenizer, chat template and generation config (both checkpoints attached).

Runs as a Kaggle script kernel (TPU v5e-8, internet on, the unquantized QAT checkpoint attached;
optionally a dataset of logged requests, *.jsonl.gz from kaggle_eval.py --log-llm):
  1. reports the machine (CPUs, memory, Python), then installs vllm-tpu into a venv;
  2. starts the OpenAI server with the scorer's flags (gemma4 tool and reasoning parsers);
  3. replays logged agent requests (or a built-in one) with return_token_ids, and records whether
     the reply parses into a tool call and thoughts, plus the prompt token ids, to compare with
     what vLLM 0.19.1 on the GPU rendered for the same messages;
  4. measures decode speed per sequence and in total at 1-64 concurrent requests.
Everything goes to /kaggle/working/serve/ (log.txt, summary.json, replays.jsonl).

  python tools/tpu_serve_probe.py --write-kernel ~/gemma4-work/kaggle/g4agent-tpu-serve [--requests jarski/<dataset>]
  kaggle kernels push -p ~/gemma4-work/kaggle/g4agent-tpu-serve
"""

from __future__ import annotations

import argparse
import gzip
import json
import shutil
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

OUT = Path('/kaggle/working/serve')
VENV = Path('/tmp/svenv')
PINS = ['vllm-tpu==0.31.0']
MODEL = 'google/gemma-4/transformers/gemma-4-31b-it-qat-q4_0-unquantized/2'
SCORER_MODEL = 'google/gemma-4/Other/gemma-4-31b-it-qat-w4a16-ct/2'  # its tokenizer, chat template and
# generation config, so prompts render exactly as the scorer's vLLM renders them
PORT = 8000
SUMMARY: dict = {}


def log(*a) -> None:
    msg = ' '.join(str(x) for x in a)
    print(msg, flush=True)
    with open(OUT / 'log.txt', 'a') as f:
        f.write(msg + '\n')


def save() -> None:
    (OUT / 'summary.json').write_text(json.dumps(SUMMARY, indent=2, default=str))


def sh(cmd: str, tail: int = 4000) -> int:
    log('$', cmd)
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    log((r.stdout + r.stderr)[-tail:])
    return r.returncode


def write_kernel(dest: Path, user: str, requests: list[str]) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copy(__file__, dest / 'tpu_serve_probe.py')
    meta = {
        'id': f'{user}/g4agent-tpu-serve', 'title': 'g4agent tpu serve', 'code_file': 'tpu_serve_probe.py',
        'language': 'python', 'kernel_type': 'script', 'is_private': True, 'enable_gpu': False,
        'enable_tpu': True, 'enable_internet': True, 'machine_shape': 'TpuV5E8',
        'dataset_sources': requests, 'competition_sources': [], 'kernel_sources': [], 'model_sources': [MODEL, SCORER_MODEL],
    }
    (dest / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2))
    print(f'wrote {dest}; push with: kaggle kernels push -p {dest}')


def find_model_dirs() -> tuple[Path, Path | None]:
    """(the bf16 checkpoint to serve, the scorer's w4a16 checkpoint for tokenizer and template)."""
    dirs = [p.parent for p in Path('/kaggle/input').rglob('config.json') if any(p.parent.glob('*.safetensors'))]
    quantized = [d for d in dirs if 'quantization_config' in (d / 'config.json').read_text()]
    plain = [d for d in dirs if d not in quantized]
    if not plain:
        raise FileNotFoundError(f'no unquantized checkpoint under /kaggle/input: {dirs}')
    return plain[0], (quantized[0] if quantized else None)


def compare_checkpoints(model_dir: Path, scorer_dir: Path | None) -> None:
    """Log whether the two checkpoints' template, tokenizer and generation files differ."""
    if scorer_dir is None:
        log('scorer checkpoint not attached: serving with the bf16 checkpoint\'s own tokenizer')
        return
    same = {}
    for name in ('chat_template.jinja', 'tokenizer.json', 'tokenizer_config.json', 'generation_config.json',
                 'special_tokens_map.json'):
        a, b = model_dir / name, scorer_dir / name
        same[name] = (a.read_bytes() == b.read_bytes()) if a.exists() and b.exists() else f'{a.exists()}/{b.exists()}'
    SUMMARY['checkpoint_files_same'] = same
    log('checkpoint files identical (bf16 vs scorer):', same)


def post(path: str, body: dict, timeout: float = 1800) -> dict:
    req = urllib.request.Request(f'http://127.0.0.1:{PORT}{path}', data=json.dumps(body).encode(),
                                 headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def builtin_request() -> dict:
    tools = [{'type': 'function', 'function': {
        'name': 'run_command', 'description': 'Execute a shell command inside the repository sandbox.',
        'parameters': {'type': 'object', 'properties': {'command': {'type': 'string'}}, 'required': ['command']}}},
        {'type': 'function', 'function': {
            'name': 'submit_patch', 'description': 'Capture the working tree as the submission.',
            'parameters': {'type': 'object', 'properties': {}}}}]
    return {'messages': [
        {'role': 'system', 'content': 'You are an expert autonomous software engineer. Use the tools.'},
        {'role': 'user', 'content': 'The repository is at /workspace. Find where `divide_line` is defined.'}],
        'tools': tools, 'max_completion_tokens': 1024, 'temperature': 0.0,
        'chat_template_kwargs': {'enable_thinking': True}}


def logged_requests(limit: int) -> list[dict]:
    rows = []
    for f in sorted(Path('/kaggle/input').rglob('*.jsonl.gz')):
        with gzip.open(f, 'rt') as fh:
            for line in fh:
                r = json.loads(line)
                if r.get('request', {}).get('tools') and r.get('prompt_token_ids'):
                    rows.append(r)
                if len(rows) >= limit:
                    return rows
    return rows


def replay(model_name: str, limit: int, workers: int = 8) -> None:
    """Replay logged requests, `workers` at a time, and compare prompt token ids with the GPU's."""
    from concurrent.futures import ThreadPoolExecutor

    rows = logged_requests(limit) or [{'request': builtin_request(), 'prompt_token_ids': None}]

    def one(r: dict) -> dict:
        req = {**r['request'], 'model': model_name, 'return_token_ids': True}
        t0 = time.time()
        try:
            resp = post('/v1/chat/completions', req)
        except Exception as e:  # noqa: BLE001 - record and go on
            return {'error': repr(e)[:2000]}
        msg = (resp.get('choices') or [{}])[0].get('message') or {}
        ids = resp.get('prompt_token_ids')
        gpu = r.get('prompt_token_ids')
        first_diff = next((i for i, (a, b) in enumerate(zip(ids or [], gpu or [])) if a != b), None)
        return {'seconds': round(time.time() - t0, 1), 'prompt_tokens': len(ids or []),
                'gpu_prompt_tokens': len(gpu or []), 'same_prompt_ids': gpu is not None and ids == gpu,
                'first_diff': first_diff, 'completion_tokens': (resp.get('usage') or {}).get('completion_tokens'),
                'tool_calls': [tc['function']['name'] for tc in msg.get('tool_calls') or []],
                'has_reasoning': bool(msg.get('reasoning_content') or msg.get('reasoning')),
                'content': (msg.get('content') or '')[:300]}

    t0 = time.time()
    with ThreadPoolExecutor(workers) as pool, open(OUT / 'replays.jsonl', 'w') as out:
        results = list(pool.map(one, rows))
        for row in results:
            out.write(json.dumps(row) + '\n')
            log('replay', row)
    ok = [x for x in results if 'error' not in x]
    SUMMARY['replays'] = {'n': len(rows), 'ok': len(ok), 'same_prompt_ids': sum(x['same_prompt_ids'] for x in ok),
                          'with_tool_call': sum(bool(x['tool_calls']) for x in ok),
                          'with_reasoning': sum(x['has_reasoning'] for x in ok), 'wall_s': round(time.time() - t0)}


def decode_bench(model_name: str) -> None:
    text = '\n'.join(f'def f{i}(x):\n    return x * {i} + {i % 7}\n' for i in range(1500))  # ~12k tokens
    rows = []
    for conc in (1, 8, 32, 64):
        res: list[dict] = [{} for _ in range(conc)]

        def one(i: int) -> None:
            body = {'model': model_name, 'max_tokens': 512, 'temperature': 1.0, 'ignore_eos': True,
                    'messages': [{'role': 'user', 'content': f'Request {conc}-{i}. Explain this code.\n{text}'}],
                    'chat_template_kwargs': {'enable_thinking': False}}
            t0 = time.time()
            try:
                r = post('/v1/chat/completions', body)
                res[i] = {'wall': time.time() - t0, 'out': r['usage']['completion_tokens'],
                          'prompt': r['usage']['prompt_tokens']}
            except Exception as e:  # noqa: BLE001
                res[i] = {'error': repr(e)[:300]}

        t0 = time.time()
        threads = [threading.Thread(target=one, args=(i,)) for i in range(conc)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        wall = time.time() - t0
        ok = [r for r in res if 'out' in r]
        total = sum(r['out'] for r in ok)
        row = {'concurrency': conc, 'ok': len(ok), 'wall_s': round(wall, 1),
               'per_seq_tps_incl_prefill': round(sum(r['out'] / r['wall'] for r in ok) / max(len(ok), 1), 1),
               'aggregate_tps': round(total / wall, 1), 'prompt_tokens': ok[0]['prompt'] if ok else None,
               'errors': [r['error'] for r in res if 'error' in r][:3]}
        log('bench', row)
        rows.append(row)
        SUMMARY['bench'] = rows
        save()


def setup() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    SUMMARY['start'] = time.strftime('%Y-%m-%d %H:%M:%S')
    sh('python -V; nproc; free -g; df -h /kaggle/working /tmp | tail -3; ls /kaggle/input')
    t = time.time()
    rc = sh(f'python -m venv {VENV} && {VENV}/bin/pip install -q -U pip && {VENV}/bin/pip install -q '
            + ' '.join(f'"{p}"' for p in PINS))
    SUMMARY['install_s'] = round(time.time() - t)
    if rc:
        SUMMARY['error'] = 'install failed'
        save()
        return
    sh(f'{VENV}/bin/pip list 2>/dev/null | grep -i -E "^(vllm|vllm-tpu|tpu-inference|jax|jaxlib|libtpu|torch|transformers) "')
    model_dir, scorer_dir = find_model_dirs()
    compare_checkpoints(model_dir, scorer_dir)
    name = 'gemma4'
    tok = ['--tokenizer', str(scorer_dir), '--generation-config', str(scorer_dir)] if scorer_dir else []
    cmd = [str(VENV / 'bin/python'), '-m', 'vllm.entrypoints.openai.api_server', '--model', str(model_dir), *tok,
           '--served-model-name', name, '--host', '127.0.0.1', '--port', str(PORT), '--max-model-len', '32768',
           '--dtype', 'bfloat16', '--tensor-parallel-size', '8', '--enable-auto-tool-choice',
           '--tool-call-parser', 'gemma4', '--reasoning-parser', 'gemma4', '--reasoning-config',
           json.dumps({'reasoning_start_str': '<|channel>', 'reasoning_end_str': '<channel|>'}),
           '--max-num-seqs', '64']
    log('$', ' '.join(cmd))
    t = time.time()
    server_log = open(OUT / 'server.log', 'w')
    proc = subprocess.Popen(cmd, stdout=server_log, stderr=subprocess.STDOUT)
    ready = False
    while time.time() - t < 3600 and proc.poll() is None:
        try:
            urllib.request.urlopen(f'http://127.0.0.1:{PORT}/v1/models', timeout=5).read()
            ready = True
            break
        except Exception:  # noqa: BLE001 - not up yet
            time.sleep(15)
    SUMMARY['server_ready_s'] = round(time.time() - t) if ready else None
    log(f'server ready: {ready} after {time.time() - t:.0f}s')
    if not ready:
        SUMMARY['error'] = 'server did not start'
        server_log.flush()
        log(Path(OUT / 'server.log').read_text()[-6000:])
        save()
        proc.kill()
        return
    server_log.flush()
    capacity = [line.strip() for line in (OUT / 'server.log').read_text(errors='replace').splitlines()
                if any(k in line for k in ('KV cache', 'kv cache', 'concurrency', 'num_gpu_blocks', 'HBM'))]
    SUMMARY['kv_cache_lines'] = capacity[-12:]  # how many tokens of context fit: sets how many agents can run
    log('\n'.join(capacity[-12:]))
    save()
    for fn in (lambda: replay(name, 40), lambda: decode_bench(name)):
        try:
            fn()
        except Exception as e:  # noqa: BLE001 - keep going
            log('stage failed', repr(e)[:2000])
        save()
    proc.terminate()
    SUMMARY['end'] = time.strftime('%Y-%m-%d %H:%M:%S')
    save()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--write-kernel', type=Path, help='write the Kaggle kernel folder here and exit')
    ap.add_argument('--requests', action='append', default=[], help='dataset(s) of logged requests to attach')
    ap.add_argument('--user', default='jarski')
    args = ap.parse_args()
    if args.write_kernel:
        write_kernel(args.write_kernel.expanduser(), args.user, args.requests)
    else:
        setup()


if __name__ == '__main__':
    main()
