#!/usr/bin/env python3
"""Fold a PEFT LoRA adapter into a Hugging Face safetensors checkpoint (PLAN.md W4).

vLLM-TPU can't serve a LoRA for Gemma 4: tpu-inference 0.31 runs Gemma 4 on its JAX path, which builds
no LoRA manager (only its torch path has LoRA, and that path has no W4A16 scheme). So to run agents with
a trained adapter on a TPU, tools/tpu_gen.py serves a merged checkpoint: W + (alpha / r) B A for every
adapted projection, computed in float32 and stored in the checkpoint's own dtype. For the bf16 31B the
rounding adds noise at the level of bf16 weights themselves, far below the int4 model's quantization.
Gemma 4's full-attention layers have no v_proj weight (V = K): their K projection serves as V too, so the
adapter's k_proj delta covers both, and its v_proj copy (which only vLLM's LoRA layers need) is skipped
after checking that it equals the k_proj pair. Every other file is copied unchanged, and every tensor
keeps its place in its shard, so the index stays valid.

  python3 tools/merge_lora.py <checkpoint dir> <adapter dir> <out dir> [--workers N]
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import shutil
import struct
import sys
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np

PREFIX = 'base_model.model.'


def header(path: Path) -> tuple[int, dict]:
    """(byte offset of the data, header dict) of a safetensors file."""
    with open(path, 'rb') as f:
        n = struct.unpack('<Q', f.read(8))[0]
        return 8 + n, json.loads(f.read(n))


def to_f32(raw: bytes, dtype: str, shape: list[int]) -> np.ndarray:
    if dtype == 'BF16':
        return (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(shape)
    if dtype in ('F32', 'F16'):
        return np.frombuffer(raw, np.float32 if dtype == 'F32' else np.float16).astype(np.float32).reshape(shape)
    raise ValueError(f'unsupported dtype {dtype}')


def from_f32(x: np.ndarray, dtype: str) -> bytes:
    if dtype == 'BF16':  # round to nearest even, as torch does
        # in uint32, in place: a sum past 2**32 (only NaN patterns) wraps, but the top 16 bits kept are the
        # same as with wider integers. 4x faster than uint64 temporaries, which took most of a merge's time
        u = np.array(x, np.float32, copy=True).view(np.uint32)
        lsb = u >> 16
        lsb &= 1
        u += 0x7FFF
        u += lsb
        u >>= 16
        return u.astype(np.uint16).tobytes()
    return np.ascontiguousarray(x, np.float32 if dtype == 'F32' else np.float16).tobytes()


def read_adapter(adapter: Path) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], float]:
    """{checkpoint weight name: (A (r, in), B (out, r))} in float32, and the scale alpha / r."""
    cfg = json.loads((adapter / 'adapter_config.json').read_text())
    if cfg.get('fan_in_fan_out') or cfg.get('use_dora'):
        raise ValueError('fan_in_fan_out and DoRA adapters are not supported')
    r = cfg['r']
    scale = cfg['lora_alpha'] / (r ** 0.5 if cfg.get('use_rslora') else r)
    path = adapter / 'adapter_model.safetensors'
    start, head = header(path)
    raw = path.read_bytes()
    parts: dict[str, dict[str, np.ndarray]] = {}
    for k, v in head.items():
        if k == '__metadata__':
            continue
        if not (k.startswith(PREFIX) and k.endswith(('.lora_A.weight', '.lora_B.weight'))):
            raise ValueError(f'unexpected adapter tensor {k}')
        a, b = v['data_offsets']
        name = k[len(PREFIX):-len('.lora_A.weight')] + '.weight'
        parts.setdefault(name, {})[k[-len('lora_A.weight'):-len('.weight')]] = to_f32(raw[start + a:start + b], v['dtype'], v['shape'])
    return {name: (p['lora_A'], p['lora_B']) for name, p in parts.items()}, scale


def merge_shard(src: Path, dest: Path, deltas: dict[str, tuple[np.ndarray, np.ndarray]], scale: float,
                threads: int = 4) -> list[str]:
    """Write one shard to dest in a single sequential pass: the header unchanged, then every tensor in data
    order, the adapted ones replaced by round(W + scale B A). Threads merge the adapted tensors (numpy
    releases the GIL) while the main thread reads and writes in order. Returns the adapted tensors' names.
    (The first version copied the shard, then read and rewrote the adapted tensors in place: twice the I/O
    for a checkpoint that is almost all projections, and one tensor at a time. On the 31B's two 31 GB
    shards it took 76 minutes of a TPU session, Oct 24.)"""
    start, head = header(src)
    items = sorted((v['data_offsets'][0], v['data_offsets'][1], name, v) for name, v in head.items()
                   if name != '__metadata__')
    end = start + (items[-1][1] if items else 0)

    def merged(raw: bytes, v: dict, name: str) -> bytes:
        w = to_f32(raw, v['dtype'], v['shape'])
        A, B = deltas[name]
        if w.shape != (B.shape[0], A.shape[1]):
            raise ValueError(f'{name}: weight {w.shape}, LoRA {B.shape} x {A.shape}')
        d = B @ A  # w + scale B A, in place
        d *= scale
        d += w
        out = from_f32(d, v['dtype'])
        assert len(out) == len(raw)
        return out

    done = []
    pending: deque = deque()  # (name or None, future or bytes), in data order

    def flush(block: bool) -> None:
        while pending:
            name, x = pending[0]
            if isinstance(x, bytes):
                fout.write(x)
            elif block or x.done():
                fout.write(x.result())
                done.append(name)
            else:
                return
            pending.popleft()

    with open(src, 'rb') as fin, open(dest, 'wb') as fout, ThreadPoolExecutor(threads) as pool:
        fout.write(fin.read(start))  # the length and the header, unchanged, so every offset stays valid
        pos = start
        for a, b, name, v in items:
            if start + a > pos:  # a gap between tensors (none in practice): copied as is
                pending.append((None, fin.read(start + a - pos)))
            raw = fin.read(b - a)
            if len(raw) != b - a:
                raise ValueError(f'{src.name}: {name} is truncated')
            pending.append((name, pool.submit(merged, raw, v, name)) if name in deltas else (None, raw))
            pos = start + b
            flush(block=len(pending) > 2 * threads)  # bound the memory held by tensors in flight
        flush(block=True)
        while True:  # anything after the last tensor
            tail = fin.read(1 << 24)
            if not tail:
                break
            fout.write(tail)
    if dest.stat().st_size != src.stat().st_size or pos != end:
        raise RuntimeError(f'{dest.name}: wrote {dest.stat().st_size} bytes of {src.stat().st_size}')
    return done


def merge(model_dir: Path, adapter: Path, out: Path, workers: int = 8, log=print) -> dict:
    t = time.time()
    deltas, scale = read_adapter(adapter)
    shards = sorted(model_dir.glob('*.safetensors'))
    where = {name: s for s in shards for name in header(s)[1] if name != '__metadata__'}
    skipped = []
    for name in sorted(deltas):
        if name in where:
            continue
        k = name.replace('.v_proj.', '.k_proj.')
        if '.v_proj.' in name and k in where and k in deltas and all(
                np.array_equal(x, y) for x, y in zip(deltas[name], deltas[k])):
            skipped.append(name)  # V = K: the k_proj delta serves V too
            del deltas[name]
        else:
            raise ValueError(f'the adapter adapts {name}, which the checkpoint lacks')
    out.mkdir(parents=True, exist_ok=True)
    for p in model_dir.iterdir():
        if p.is_file() and p.suffix != '.safetensors':
            shutil.copyfile(p, out / p.name)
    jobs = {s: {n: d for n, d in deltas.items() if where[n] == s} for s in shards}
    for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):  # for the workers: one shard each
        os.environ.setdefault(k, '4')
    # spawn, not fork: the caller may have threads running (tools/tpu_gen.py builds environments meanwhile)
    with ProcessPoolExecutor(max(1, min(workers, len(shards))), mp_context=multiprocessing.get_context('spawn')) as pool:
        futures = [pool.submit(merge_shard, s, out / s.name, jobs[s], scale) for s in shards]
        merged = [n for f in futures for n in f.result()]
    if sorted(merged) != sorted(deltas):
        raise RuntimeError(f'merged {len(merged)} of {len(deltas)} adapted weights')
    info = {'merged': len(merged), 'skipped_v_eq_k': len(skipped), 'scale': scale, 'shards': len(shards),
            'seconds': round(time.time() - t)}
    log(f'merged {adapter} into {model_dir} -> {out}: {info}')
    return info


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('model_dir', type=Path)
    ap.add_argument('adapter', type=Path)
    ap.add_argument('out', type=Path)
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        sys.exit(f'{args.out} is not empty')
    merge(args.model_dir, args.adapter, args.out, args.workers)


if __name__ == '__main__':
    main()
