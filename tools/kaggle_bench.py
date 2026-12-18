#!/usr/bin/env python3
"""Measure decode speed on a Kaggle 4xL4 notebook (PLAN.md W4 and W5).

For each server configuration (no LoRA, then one random PEFT adapter per --ranks value, served the
way the scorer serves a bundle's adapters), start vLLM with the scorer's settings and stream
chat completions of a fixed length from N concurrent requests. Reports per-sequence decode
tokens/s and time to first token per concurrency level, and whether the adapter changes the
greedy output (i.e. vLLM really applied it). With --nll, a trained adapter's server also scores the
trainer's held-out sequences (prompt logprobs at the target tokens, with and without the adapter), to
compare with the held-out loss tools/tpu_lora.py logged before and after training. With --nll-split train
it scores a sample of the training sequences instead: an adapter trained on its own successful runs barely
moves the held-out loss (l1: 0.1186 before training, 0.1194 after epoch 1), but two epochs memorize the
training sequences, which checks that vLLM serves what was trained.

Runs as a cell of a notebook from tools/make_eval_notebook.py --bench, next to kaggle_eval.py:
  python kaggle_bench.py --ranks 16 64 --out /kaggle/working/bench
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import random
import shutil
import statistics
import struct
import subprocess
import sys
import sysconfig
import threading
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kaggle_eval as ke  # noqa: E402

MODULES = ('q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj')


def module_shapes(cfg: dict, layer: int) -> dict[str, tuple[int, int]]:
    """(in, out) of each projection in one decoder layer of Gemma 4's text model. Full-attention
    layers have wider heads and, with attention_k_eq_v, no v_proj: vLLM loads K into the V slot
    too, so an adapter gives them a v_proj copy of the k_proj weights to keep V equal to K."""
    hidden, heads = cfg['hidden_size'], cfg['num_attention_heads']
    full = cfg['layer_types'][layer] == 'full_attention'
    head_dim = cfg.get('global_head_dim', cfg['head_dim']) if full else cfg['head_dim']
    kv_heads = (cfg.get('num_global_key_value_heads', cfg['num_key_value_heads'])
                if full and cfg.get('attention_k_eq_v') else cfg['num_key_value_heads'])
    inter = cfg['intermediate_size']
    shared_from = cfg['num_hidden_layers'] - cfg.get('num_kv_shared_layers', 0)
    if cfg.get('use_double_wide_mlp') and layer >= shared_from > 0:  # as vLLM's Gemma4DecoderLayer
        inter *= 2
    return {
        'q_proj': (hidden, heads * head_dim), 'k_proj': (hidden, kv_heads * head_dim),
        'v_proj': (hidden, kv_heads * head_dim), 'o_proj': (heads * head_dim, hidden),
        'gate_proj': (hidden, inter), 'up_proj': (hidden, inter), 'down_proj': (inter, hidden),
    }


def make_adapter(dest: Path, rank: int, cfg: dict, seed: int = 0) -> int:
    """Write a PEFT LoRA (adapter_config.json, adapter_model.safetensors) with random A and small
    random B on every projection of every layer. Returns the file size in bytes."""
    import numpy as np

    rng = np.random.default_rng(seed)
    dest.mkdir(parents=True, exist_ok=True)
    tensors: list[tuple[str, tuple[int, ...], bytes]] = []

    def bf16(a) -> bytes:
        return (a.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16).tobytes()

    k_eq_v = cfg.get('attention_k_eq_v', False)
    for layer in range(cfg['num_hidden_layers']):
        shapes = module_shapes(cfg, layer)
        full = cfg['layer_types'][layer] == 'full_attention'
        k_weights = None
        for mod in MODULES:
            fan_in, fan_out = shapes[mod]
            if mod == 'v_proj' and full and k_eq_v:
                a, b = k_weights
            else:
                a = rng.standard_normal((rank, fan_in), dtype=np.float32) / np.sqrt(fan_in)
                b = rng.standard_normal((fan_out, rank), dtype=np.float32) * 0.01
            if mod == 'k_proj':
                k_weights = (a, b)
            part = 'self_attn' if mod in ('q_proj', 'k_proj', 'v_proj', 'o_proj') else 'mlp'
            name = f'base_model.model.model.language_model.layers.{layer}.{part}.{mod}'
            tensors.append((f'{name}.lora_A.weight', a.shape, bf16(a)))
            tensors.append((f'{name}.lora_B.weight', b.shape, bf16(b)))
    header, offset = {'__metadata__': {'format': 'pt'}}, 0
    for name, shape, data in tensors:
        header[name] = {'dtype': 'BF16', 'shape': list(shape), 'data_offsets': [offset, offset + len(data)]}
        offset += len(data)
    head = json.dumps(header).encode()
    head += b' ' * (-len(head) % 8)
    with open(dest / 'adapter_model.safetensors', 'wb') as f:
        f.write(struct.pack('<Q', len(head)))
        f.write(head)
        for _, _, data in tensors:
            f.write(data)
    (dest / 'adapter_config.json').write_text(json.dumps({
        'base_model_name_or_path': 'google/gemma-4-31b-it-qat-w4a16-ct', 'bias': 'none',
        'fan_in_fan_out': False, 'inference_mode': True, 'lora_alpha': 2 * rank, 'lora_dropout': 0.0,
        'modules_to_save': None, 'peft_type': 'LORA', 'r': rank, 'target_modules': list(MODULES),
        'task_type': 'CAUSAL_LM', 'use_dora': False, 'use_rslora': False,
    }, indent=2))
    return (dest / 'adapter_model.safetensors').stat().st_size


def code_text(n_chars: int) -> str:
    """Python source from the standard library: realistic tokens for an agent prompt."""
    out, size = [], 0
    for p in sorted(Path(sysconfig.get_paths()['stdlib']).glob('*.py')):
        text = p.read_text(errors='replace')
        out.append(f'# file: {p.name}\n{text}')
        size += len(text)
        if size >= n_chars:
            break
    return '\n'.join(out)[:n_chars]


def stream_chat(base_url: str, model: str, prompt: str, max_tokens: int, temperature: float = 1.0,
                ignore_eos: bool = True, template_kwargs: dict | None = None) -> dict:
    req_body = {
        'model': model, 'messages': [{'role': 'user', 'content': prompt}], 'max_tokens': max_tokens,
        'temperature': temperature, 'stream': True, 'stream_options': {'include_usage': True},
        'ignore_eos': ignore_eos,
    }
    if template_kwargs is not None:
        req_body['chat_template_kwargs'] = template_kwargs
    body = json.dumps(req_body).encode()
    req = urllib.request.Request(f'{base_url}/chat/completions', data=body,
                                 headers={'Content-Type': 'application/json'})
    t0 = time.time()
    first = last = None
    usage, text = {}, []
    with urllib.request.urlopen(req, timeout=900) as resp:
        for raw in resp:
            line = raw.decode(errors='replace').strip()
            if not line.startswith('data:'):
                continue
            data = line[5:].strip()
            if data == '[DONE]':
                break
            chunk = json.loads(data)
            if chunk.get('usage'):
                usage = chunk['usage']
            for choice in chunk.get('choices') or []:
                delta = choice.get('delta') or {}
                piece = ''.join(str(delta.get(k) or '') for k in ('reasoning_content', 'reasoning', 'content'))
                if piece:
                    now = time.time()
                    first = first or now
                    last = now
                    text.append(piece)
    n = usage.get('completion_tokens') or 0
    decode = (n - 1) / (last - first) if first and last and last > first and n > 1 else None
    return {'ttft': (first - t0) if first else None, 'decode_tps': decode, 'completion_tokens': n,
            'prompt_tokens': usage.get('prompt_tokens'), 'wall': time.time() - t0, 'text': ''.join(text)}


def nll_sequences(path: Path, frac: float, max_tokens: int, split: str = 'held', n: int = 16) -> list[dict]:
    """tools/sft_data.py rows of the tasks tools/tpu_lora.py holds out (the same hash of the task name),
    from *.jsonl* files under path (gzip detected by its magic bytes), such as /kaggle/input/datasets/jarski
    for an adapter trained on several sft datasets. Request logs (*llmlog*) are skipped, as the trainer does.
    split 'train': a fixed random sample of n of the other rows, the ones the trainer trained on."""
    files = [path] if path.is_file() else sorted(f for f in path.rglob('*.jsonl*')
                                                  if f.is_file() and 'llmlog' not in str(f))
    rows = []
    for f in files:
        with open(f, 'rb') as fh:
            gz = fh.read(2) == b'\x1f\x8b'
        with (gzip.open(f, 'rt') if gz else open(f)) as fh:
            for line in fh:
                if line.strip():
                    r = json.loads(line)
                    if ('input_ids' in r and 'spans' in r and len(r['input_ids']) <= max_tokens
                            and (int(hashlib.sha1(r['task'].encode()).hexdigest(), 16) % 1000 < frac * 1000)
                            == (split == 'held')):
                        rows.append(r)
    return rows if split == 'held' else random.Random(0).sample(rows, min(n, len(rows)))


def target_nll(base_url: str, model: str, ids: list[int], spans: list[list[int]]) -> tuple[float, int]:
    """Summed negative log-likelihood of the target tokens (position p of each span [s, e)) given the
    tokens before them, from vLLM's prompt logprobs, and the number of targets."""
    body = {'model': model, 'prompt': ids, 'max_tokens': 1, 'temperature': 0.0, 'prompt_logprobs': 0}
    req = urllib.request.Request(f'{base_url}/completions', data=json.dumps(body).encode(),
                                 headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=1800) as resp:
        plp = json.loads(resp.read())['choices'][0]['prompt_logprobs']
    tot, n = 0.0, 0
    for s, e in spans:
        for pos in range(max(s, 1), e):
            tot -= plp[pos][str(ids[pos])]['logprob']
            n += 1
    return tot, n


def heldout_loss(base_url: str, adapter: str, base_model: str, args) -> dict:
    """Mean loss per target token of the trainer's held-out sequences (or a sample of its training
    sequences, --nll-split train), with and without the adapter."""
    held = nll_sequences(args.nll, args.nll_frac, args.nll_max_tokens, args.nll_split, args.nll_n)
    t = time.time()
    out = {}
    for model, key in ((adapter, 'nll_lora'), (base_model, 'nll_base')):
        sums = [target_nll(base_url, model, r['input_ids'], r['spans']) for r in held]
        out[key] = round(sum(x for x, _ in sums) / max(1, sum(n for _, n in sums)), 4)
    return {**out, 'nll_split': args.nll_split, 'nll_seqs': len(held), 'nll_targets': sum(sum(e - max(s, 1) for s, e in r['spans']) for r in held),
            'nll_s': round(time.time() - t)}


def run_level(base_url: str, model: str, conc: int, max_tokens: int, prompt_chars: int, salt: str) -> list[dict]:
    body = code_text(prompt_chars)
    results: list[dict] = [{} for _ in range(conc)]

    def one(i: int) -> None:
        prompt = (f'Request {salt}-{i}. Read the code below, then explain in detail what it does.\n\n'
                  f'{body}\n\nExplain the code above.')
        try:
            results[i] = stream_chat(base_url, model, prompt, max_tokens)
        except Exception as e:  # noqa: BLE001 - recorded, the run goes on
            results[i] = {'error': repr(e)}

    threads = [threading.Thread(target=one, args=(i,)) for i in range(conc)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return results


def wait_gpus_free(limit: float = 180) -> None:
    t0 = time.time()
    while time.time() - t0 < limit:
        try:
            out = subprocess.run(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'],
                                 capture_output=True, text=True, timeout=30).stdout
            used = [int(x) for x in out.split()]
        except (OSError, subprocess.SubprocessError, ValueError):
            return
        if used and max(used) < 2000:
            return
        time.sleep(5)
    subprocess.run(['pkill', '-f', 'vllm'], check=False)
    time.sleep(15)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', default=ke.MODEL, choices=sorted(ke.MODELS))
    ap.add_argument('--ranks', type=int, nargs='*', default=[16, 64], help='one LoRA server per rank')
    ap.add_argument('--levels', type=int, nargs='+', default=[1, 2, 3, 4, 6, 8], help='concurrency, no LoRA')
    ap.add_argument('--lora-levels', type=int, nargs='+', default=[1, 2, 4])
    ap.add_argument('--max-tokens', type=int, default=768)
    ap.add_argument('--prompt-chars', type=int, default=40000, help='about 12k tokens of code')
    ap.add_argument('--rounds', type=int, default=2, help='repeats at concurrency 1')
    ap.add_argument('--gpu-mem', type=float, default=0.80)
    ap.add_argument('--out', type=Path, default=Path('/kaggle/working/bench'))
    ap.add_argument('--skip-install', action='store_true')
    ap.add_argument('--no-base', action='store_true',
                    help='skip the server without LoRA: requests without an adapter on an adapter server measure '
                         'the base speed (full speed, Oct 17), which saves a vLLM start')
    ap.add_argument('--adapter', action='append', default=[], metavar='NAME=DIR',
                    help='also serve this trained PEFT adapter (a folder, or a folder NAME holding adapter_config.json '
                         'somewhere under /kaggle/input) and check its greedy answer to --check-question')
    ap.add_argument('--check-question', default='What is the secret code word of the g4agent probe?',
                    help='asked with thinking off, as a memorization adapter would be trained')
    ap.add_argument('--nll', type=Path, metavar='PATH',
                    help="the adapter's training sequences (sft_data.py output, a file or a folder): score the "
                         "held-out ones with and without each trained adapter")
    ap.add_argument('--nll-frac', type=float, default=0.05, help="tpu_lora.py's eval_frac")
    ap.add_argument('--nll-max-tokens', type=int, default=20480, help="tpu_lora.py's largest bucket")
    ap.add_argument('--nll-split', choices=('held', 'train'), default='held',
                    help='score the held-out sequences, or a sample of the training sequences (memorized)')
    ap.add_argument('--nll-n', type=int, default=16, help='training sequences to score with --nll-split train')
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    rows_path = args.out / 'results.jsonl'
    os.environ.update(ke.ENV)
    try:
        gpus = subprocess.run(['nvidia-smi', '-L'], capture_output=True, text=True, timeout=60).stdout.strip()
    except (OSError, subprocess.SubprocessError) as e:
        gpus = repr(e)
    ke.log(f'GPUs: {gpus or "none"}')
    if not args.skip_install:
        ke.install_wheelhouse()
    model_path = ke.MODELS[args.model][0]
    cfg = json.loads((model_path / 'config.json').read_text())
    cfg = cfg.get('text_config', cfg)

    configs: list[tuple[str, Path]] = [] if args.no_base else [('base', Path('/tmp/bench/bundle_base'))]
    for r in args.ranks:
        bundle = Path(f'/tmp/bench/bundle_r{r}')
        size = make_adapter(bundle / 'adapters' / f'r{r}', r, cfg, seed=r)
        ke.log(f'adapter r{r}: {size / 1e6:.0f} MB')
        configs.append((f'r{r}', bundle))
    trained = set()
    for spec in args.adapter:
        name, _, src = spec.partition('=')
        path = Path(src)
        if not (path / 'adapter_config.json').exists():
            found = [c.parent for c in Path('/kaggle/input').rglob('adapter_config.json') if c.parent.name == name]
            path = found[0] if found else path
        bundle = Path(f'/tmp/bench/bundle_{name}')
        shutil.copytree(path, bundle / 'adapters' / name, dirs_exist_ok=True)
        ke.log(f'adapter {name}: from {path}')
        configs.append((name, bundle))
        trained.add(name)
    for _, bundle in configs:  # start_vllm serves the model the bundle's agents declare
        bundle.mkdir(parents=True, exist_ok=True)
        (bundle / 'agent.yaml').write_text(f'name: bench\nmodel: {args.model}\n')

    summary = []
    for name, bundle in configs:
        t0 = time.time()
        try:
            server, _ = ke.start_vllm(bundle, args.gpu_mem)
        except Exception as e:  # noqa: BLE001 - e.g. vLLM refusing the adapter: log it, go on
            (args.out / f'vllm_error_{name}.txt').write_text(str(e))
            ke.log(f'{name}: vLLM failed to start:\n{ke.error_digest(str(e))}')
            summary.append({'config': name, 'error': ke.error_digest(str(e), 3000)})
            wait_gpus_free()
            continue
        startup = time.time() - t0
        ke.log(f'{name}: vLLM ready after {startup:.0f}s: {" ".join(server.build_cmd()[3:])}')
        base_model = str(model_path)
        models = [base_model] if name == 'base' else [name, base_model]
        try:
            run_level(server.base_url, models[0], 1, 32, 2000, 'warmup')
            check = {}
            if name in trained:  # does vLLM give the answer the adapter was trained to give?
                outs = {m: stream_chat(server.base_url, m, args.check_question, 48, temperature=0.0, ignore_eos=False,
                                       template_kwargs={'enable_thinking': False})['text']
                        for m in (name, base_model)}
                check = {'differs_from_base': outs[name] != outs[base_model], 'lora_text': outs[name][:300],
                         'base_text': outs[base_model][:300]}
                ke.log(f'{name}: answer with adapter: {outs[name][:200]!r}; base: {outs[base_model][:200]!r}')
            elif name != 'base':  # does the adapter change the greedy output?
                prompt = 'Write a Python function that merges two sorted lists, with a docstring.'
                outs = {m: stream_chat(server.base_url, m, prompt, 96, temperature=0.0, ignore_eos=False)['text']
                        for m in (name, base_model)}
                check = {'differs_from_base': outs[name] != outs[base_model], 'lora_text': outs[name][:300],
                         'base_text': outs[base_model][:300]}
                ke.log(f'{name}: greedy output differs from base: {check["differs_from_base"]}')
            for model in models:
                levels = args.levels if name == 'base' else (args.lora_levels if model == name else [1])
                for conc in levels:
                    for rnd in range(args.rounds if conc == 1 else 1):
                        res = run_level(server.base_url, model, conc, args.max_tokens, args.prompt_chars,
                                        f'{name}-{conc}-{rnd}')
                        ok = [r for r in res if r.get('decode_tps')]
                        row = {'config': name, 'model': 'lora' if model == name else 'base', 'concurrency': conc,
                               'round': rnd, 'startup_s': round(startup), **check,
                               'decode_tps': [round(r['decode_tps'], 2) for r in ok],
                               'ttft_s': [round(r['ttft'], 2) for r in ok],
                               'prompt_tokens': [r.get('prompt_tokens') for r in ok],
                               'completion_tokens': [r.get('completion_tokens') for r in ok],
                               'errors': [r['error'] for r in res if 'error' in r]}
                        with open(rows_path, 'a') as f:
                            f.write(json.dumps(row) + '\n')
                        med = statistics.median(row['decode_tps']) if ok else None
                        ke.log(f'{name} {row["model"]} x{conc}: decode {med and round(med, 1)} tok/s per sequence, '
                               f'ttft {row["ttft_s"]}, errors {len(row["errors"])}')
                        summary.append({k: row[k] for k in ('config', 'model', 'concurrency', 'round')}
                                       | {'median_tps': med})
        except Exception as e:  # noqa: BLE001 - e.g. the server rejecting the adapter's requests
            ke.log(f'{name}: benchmark failed:\n{ke.error_digest(str(e))}')
            summary.append({'config': name, 'error': ke.error_digest(str(e), 3000)})
        if name in trained and args.nll:  # last: full-vocabulary prompt logprobs may run a GPU out of memory
            try:
                row = {'config': name, 'kind': 'nll', **heldout_loss(server.base_url, name, base_model, args)}
                ke.log(f'{name}: {args.nll_split} loss {row["nll_lora"]} with the adapter, {row["nll_base"]} without '
                       f'({row["nll_seqs"]} sequences, {row["nll_targets"]} targets, {row["nll_s"]}s)')
            except Exception as e:  # noqa: BLE001
                row = {'config': name, 'kind': 'nll', 'error': ke.error_digest(str(e), 3000)}
                ke.log(f'{name}: held-out loss failed:\n{ke.error_digest(str(e))}')
            with open(rows_path, 'a') as f:
                f.write(json.dumps(row) + '\n')
        server.stop(timeout=30)
        wait_gpus_free()
    base1 = [s['median_tps'] for s in summary if s.get('config') == 'base' and s.get('concurrency') == 1
             and s.get('median_tps')]
    if not base1:  # --no-base: requests without an adapter on the adapter servers
        base1 = [s['median_tps'] for s in summary if s.get('model') == 'base' and s.get('concurrency') == 1
                 and s.get('median_tps')]
    ref = statistics.median(base1) if base1 else None
    ke.log(f'reference: {ref and round(ref, 1)} tok/s (no LoRA, one sequence)')
    for s in summary:
        if s.get('median_tps') and ref:
            s['slowdown'] = round(ref / s['median_tps'], 3)
        ke.log(json.dumps(s))
    (args.out / 'summary.json').write_text(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
