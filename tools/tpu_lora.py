#!/usr/bin/env python3
"""Train a LoRA for Gemma 4 31B on a Kaggle TPU v5e-8 with Tunix (PLAN.md W4).

Input: training sequences from tools/sft_data.py (input_ids, target spans, and label overrides: positions
whose label is the token the model generated rather than the sequence's own, see targets()) in an attached
dataset, uploaded as <name>.jsonl.gz.bin. The model is the unquantized QAT checkpoint, sharded over
the 8 chips (fsdp 2 x tp 4) in bf16; qwix adds the LoRA to every attention and MLP projection, applied
inside the one method it wraps (make_trunk), and the LoRA is trained as float32 master weights cast to
bf16 for each forward pass. tools/tpu_cpu_test.py runs all of this on CPU with a tiny Gemma 4 and checks
the exported adapter against Hugging Face + PEFT. Sequences are padded to a few length buckets
(multiples of the splash-attention block); each step takes two sequences of one bucket, one per fsdp
group, or with seq_shard one sequence whose tokens are split over the fsdp groups (half the
activation memory per chip). The loss is the mean cross-entropy over target tokens, with logits
computed only at those positions, one chunk at a time in a remat'd scan. Before training,
one step per bucket (with no targets, so no update) checks that it fits in memory; sequences of a
bucket that doesn't fit are left out. Whether a configuration fits can be checked without a TPU:
--write-kernel ... --aot writes a CPU kernel that compiles the training step for a v5e-8 (aot_stage).
After each epoch the adapter is exported in the PEFT format
vLLM serves (bf16) to /kaggle/working/adapters/<name>-e<k>/, with eval loss on held-out tasks in
train_log.jsonl. Kaggle ends a TPU session at 9 hours: no step starts after max_hours from the
session's start (nor after the session's own budget, SESSION_HOURS, less EXPORT_HOURS), and the adapter
of the epoch in progress is exported then. tools/tpu_session.py runs this kernel and then
tools/tpu_gen.py's in one session; it passes the session's start as SESSION_T0.

Write the kernel folder (the training settings are embedded), then push it:
  python tools/tpu_lora.py --write-kernel ~/gemma4-work/kaggle/g4agent-tpu-train \\
      --data jarski/g4agent-sft-gen1 --name l1 --rank 16 --epochs 2 --lr 1e-4
  kaggle kernels push -p ~/gemma4-work/kaggle/g4agent-tpu-train
The venv gets the exact versions of env/tpu-train.lock.txt, embedded by --write-kernel.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

OUT = Path('/kaggle/working')
VENV = Path('/tmp/tvenv')
# Tunix 0.1.7 needs safetensors<0.8, so transformers can't be 5.13 (which needs 0.8): the first TPU session
# failed to resolve these. env/tpu-train.lock.txt pins everything; this list is the fallback.
PINS = ['jax[tpu]==0.10.1', 'flax==0.12.7', 'qwix==0.1.6', 'google-tunix==0.1.7', 'optax', 'transformers', 'numpy']
LOCK: list = []  # replaced by --write-kernel: the lines of env/tpu-train.lock.txt
LOCK_FILE = Path(__file__).resolve().parent.parent / 'env' / 'tpu-train.lock.txt'
MODEL = 'google/gemma-4/transformers/gemma-4-31b-it-qat-q4_0-unquantized/2'
CONFIG = {  # replaced by --write-kernel
    'name': 'l0', 'rank': 16, 'alpha': 32.0, 'lr': 1e-4, 'epochs': 2, 'warmup': 20, 'buckets': [8192, 12288, 16384, 20480],
    'eval_frac': 0.05, 'seed': 0, 'max_hours': 7.5, 'chunk': 1024, 'block': 512, 'seq_shard': False, 'bound': False,
    'remat': 'barrier', 'libtpu_args': '',
}
DATA: list = []  # replaced by --write-kernel: the attached datasets that hold the training sequences
AOT: dict = {}  # replaced by --write-kernel --aot: compile for a v5e-8 on a CPU machine instead of training (aot_stage)
TARGETS = '.*(q_einsum|kv_einsum|k_einsum|attn_vec_einsum|gate_proj|up_proj|down_proj)'
EXPORT_HOURS = 0.3  # kept before the session's end for the last evaluation and export
SIMULATED_FIT_FAILURES = 0  # tools/tpu_cpu_test.py sets this to run the block-size retry on CPU
BOUND = False  # CONFIG['bound']: shard each layer's output like the embeddings (hidden)
REMAT = 'barrier'  # CONFIG['remat']: 'barrier' (remat_layer), 'tunix' (Tunix's nnx.remat per layer) or 'none'
LORA_SCALE = 1.0  # alpha / rank, set by add_lora; lora_forward adds the LoRA delta times this
LORA_ON = True  # off while qwix creates the params (add_lora), when its interception applies the LoRA itself
T0 = float(os.environ.get('SESSION_T0') or time.time())  # the session's start, passed to the jax stage as TRAIN_T0


def log(*a) -> None:
    msg = ' '.join(str(x) for x in a)
    print(msg, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / 'train_log.txt', 'a') as f:
        f.write(msg + '\n')


def record(row: dict) -> None:
    with open(OUT / 'train_log.jsonl', 'a') as f:
        f.write(json.dumps(row) + '\n')


def write_kernel(dest: Path, user: str, data: list[str], config: dict, aot: dict | None = None) -> None:
    """The training kernel, or with aot the CPU kernel that compiles its step for a v5e-8 (no data, no weights)."""
    dest.mkdir(parents=True, exist_ok=True)
    src = Path(__file__).read_text()
    start = src.index('CONFIG = {')
    end = src.index('}\n', start) + 2
    src = src[:start] + f'CONFIG = {config!r}\n' + src[end:]
    src = src.replace('DATA: list = []', f'DATA: list = {data!r}', 1)
    src = src.replace('AOT: dict = {}', f'AOT: dict = {aot or {}!r}', 1)
    lock = [ln for ln in LOCK_FILE.read_text().splitlines() if ln.strip() and not ln.startswith('#')]
    src = src.replace('LOCK: list = []', f'LOCK: list = {lock!r}', 1)
    (dest / 'tpu_lora.py').write_text(src)
    slug = dest.name if aot else 'g4agent-tpu-train'
    meta = {
        'id': f'{user}/{slug}', 'title': slug.replace('-', ' '), 'code_file': 'tpu_lora.py',
        'language': 'python', 'kernel_type': 'script', 'is_private': True, 'enable_gpu': False,
        'enable_tpu': not aot, 'enable_internet': True, 'dataset_sources': [] if aot else data,
        'competition_sources': [], 'kernel_sources': [], 'model_sources': [] if aot else [MODEL],
    }
    if not aot:
        meta['machine_shape'] = 'TpuV5E8'
    (dest / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2))
    print(f'wrote {dest} with {config}{f", AOT {aot}" if aot else ""}; push with: kaggle kernels push -p {dest}')


def setup() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    log('config', json.dumps(CONFIG), *(['aot', json.dumps(AOT)] if AOT else []))
    req = Path('/tmp/tpu-train-requirements.txt')
    req.write_text('\n'.join(LOCK or PINS) + '\n')
    log(f'installing {len(LOCK)} locked versions' if LOCK else f'installing {PINS} (no lock embedded)')
    # uv makes a Python 3.12 venv whatever the image has (a CPU image for --aot may have 3.13; the lock is for
    # 3.12), and retries: a download timeout ended the generator's install in tg2 (Oct 21)
    py = sys.executable
    for attempt in range(3):
        r = subprocess.run(f'{py} -m pip install -q uv && {py} -m uv venv -q --allow-existing -p 3.12 {VENV} && '
                           f'UV_HTTP_TIMEOUT=300 {py} -m uv pip install -q -p {VENV}/bin/python -r {req}',
                           shell=True, capture_output=True, text=True)
        log(f'install attempt {attempt + 1}: exit {r.returncode}', (r.stdout + r.stderr)[-3000:])
        if not r.returncode:
            break
    else:
        log('install failed')
        return
    # the venv's libtpu matches its JAX; the image's (TPU_LIBRARY_PATH, if set) is for the image's own JAX
    env = {k: v for k, v in os.environ.items() if k != 'TPU_LIBRARY_PATH'}
    if CONFIG.get('libtpu_args'):  # XLA:TPU flags, for the training step's compile (and aot_stage's)
        env['LIBTPU_INIT_ARGS'] = f"{env.get('LIBTPU_INIT_ARGS', '')} {CONFIG['libtpu_args']}".strip()
        log(f"LIBTPU_INIT_ARGS={env['LIBTPU_INIT_ARGS']}")
    stage = 'aot' if AOT else 'jax'
    r = subprocess.run([str(VENV / 'bin/python'), __file__, '--stage', stage], env={**env, 'TRAIN_T0': str(T0)})
    log(f'{stage} stage exit code {r.returncode}')


def load_sequences(buckets: list[int]) -> list[dict]:
    """sft_data.py rows from *.jsonl* files in the datasets named in DATA (or in every attached dataset):
    upload them as <name>.jsonl.gz.bin, because of an uploaded .jsonl.gz Kaggle serves only the first line;
    gzip is detected by its magic bytes. A session that also generates data has GPU llm logs attached
    (datasets named *llmlog*), which are not training sequences."""
    import gzip
    base = Path('/kaggle/input/datasets')
    roots = [base / d for d in DATA if (base / d).is_dir()] or [base if base.is_dir() else Path('/kaggle/input')]
    log('training data from', [str(r) for r in roots])
    rows = []
    for f in sorted({p for r in roots for p in r.rglob('*.jsonl*') if p.is_file() and 'llmlog' not in str(p)}):
        with open(f, 'rb') as fh:
            gz = fh.read(2) == b'\x1f\x8b'
        with (gzip.open(f, 'rt') if gz else open(f)) as fh:
            for line in fh:
                if line.strip():
                    r = json.loads(line)
                    if 'input_ids' in r and 'spans' in r:
                        rows.append(r)
    keep = [r for r in rows if len(r['input_ids']) <= buckets[-1]]
    log(f'{len(rows)} sequences, {len(keep)} fit in {buckets[-1]} tokens, '
        f'{sum(len(r["input_ids"]) for r in keep)} tokens')
    return keep


def find_model_dir() -> Path:
    """The unquantized checkpoint. A session that also generates data has the scorer's int4 checkpoint
    attached too, and task shards with whole repositories, so look only under models/."""
    root = Path('/kaggle/input/models')
    dirs = [p.parent for p in (root if root.is_dir() else Path('/kaggle/input')).rglob('config.json')
            if any(p.parent.glob('*.safetensors'))]
    plain = [d for d in dirs if 'quantization_config' not in (d / 'config.json').read_text()]
    if not plain:
        raise FileNotFoundError(f'no unquantized checkpoint under /kaggle/input: {dirs}')
    return plain[0]


def load_base(model_dir: Path, mcfg, mesh, dtype):
    """The checkpoint as a Tunix Gemma 4, sharded over the mesh. Tunix's loader reads the safetensors as
    host arrays and shards each with jax.device_put, which sends every chip only its own shard; but its
    Gemma 4 preprocessing transposes and stacks the attention weights with jax.numpy first, which puts all
    of them, whole, on the first chip (about 11 GB of the 31B's). Beside that chip's own shards they
    overflowed its 16 GB in the first training session. The preprocessing uses jax.numpy only for
    transpose, reshape and stack, so it runs on the host with numpy here (tools/tpu_cpu_test.py checks
    that every tensor reaches jax.device_put as a host array).

    The loader maps each file into memory and copies tensors out through transposed views, which reads the
    mapped file in a scattered order: loading took 70 minutes in tg2 (Oct 21), where vLLM reads the same
    files in about 7. So the files are first read once, front to back, into the page cache (the VM has
    377 GB of RAM)."""
    import numpy as np
    from concurrent.futures import ThreadPoolExecutor
    from tunix.models.gemma4 import params_safetensors as gp

    def read(f: Path) -> int:
        with open(f, 'rb', buffering=0) as fh:
            while fh.read(64 << 20):
                pass
        return f.stat().st_size

    t = time.time()
    files = sorted(model_dir.glob('*.safetensors'))
    with ThreadPoolExecutor(8) as ex:
        size = sum(ex.map(read, files))
    log(f'read {len(files)} checkpoint files ({size / 1e9:.1f} GB) in {time.time() - t:.0f}s')
    gp.jnp = np
    with mesh:
        return gp.create_model_from_safe_tensors(str(model_dir), mcfg, mesh, dtype=dtype)


def hidden(m, tokens, positions, mask):
    """Gemma4.__call__ up to the final norm (the 31B has no per-layer inputs and no shared KV layers), each
    layer through remat_layer unless REMAT says otherwise. With BOUND, each layer's output gets the
    activation sharding Tunix gives the embeddings (act_btd)."""
    from tunix.models.gemma4 import model as gm
    x = m.embedder.encode(tokens)
    for layer in m.layers:
        if REMAT == 'barrier':
            x = remat_layer(layer, x, positions, mask)
        else:
            _, x, _ = layer(x, positions, None, mask, per_layer_input=None, kv_shared_cache=None)
        if BOUND:
            x = gm.shard(x, m.config.shd_config.act_btd)
    return m.final_norm(x)


def remat_layer(layer, x, positions, mask):
    """One decoder layer whose backward pass recomputes its forward pass, like jax.checkpoint, and finishes
    the layer's LoRA gradients before the next layer's backward pass can start. Nothing needs the LoRA
    gradients until the optimizer update, so XLA's TPU scheduler put those small matmuls off to the end
    and kept their inputs, each layer's recomputed activations, alive until then: about 0.4 GB per layer
    at 8192 tokens, as if there were no remat (seen in XLA dumps of the AOT compile, Oct 22; the same
    with Tunix's nnx.remat). Here the input gradient, which the next layer needs at once, goes through
    one optimization barrier with the LoRA gradients, and the recomputation waits for the layer's output
    gradient (a barrier with the saved input). The frozen weights stay out of the barriers: XLA copies a
    parameter that goes through one, at the start of the step, and kept each layer's copy until the
    layer's backward pass (83 MB per layer of MLP weights, 5 GB for the 31B; jax.checkpoint's own
    barrier does the same). Only the LoRA params (and the input) get gradients."""
    import jax
    from flax import nnx
    graphdef, lora, frozen = nnx.split(layer, nnx.LoRAParam, ...)

    def f(lora_, x_, frozen_, positions_, mask_):
        out = nnx.merge(graphdef, lora_, frozen_)(x_, positions_, None, mask_, per_layer_input=None,
                                                  kv_shared_cache=None)
        return out[1]

    @jax.custom_vjp
    def g(lora_, x_, frozen_, positions_, mask_):
        return f(lora_, x_, frozen_, positions_, mask_)

    def fwd(lora_, x_, frozen_, positions_, mask_):
        return f(lora_, x_, frozen_, positions_, mask_), (lora_, x_, frozen_, positions_, mask_)

    def bwd(res, ct):
        lora_, x_, frozen_, positions_, mask_ = res
        lora_, x_, positions_, mask_, ct = jax.lax.optimization_barrier((lora_, x_, positions_, mask_, ct))
        _, vjp = jax.vjp(lambda l_, xx: f(l_, xx, frozen_, positions_, mask_), lora_, x_)
        d_lora, d_x = jax.lax.optimization_barrier(vjp(ct))
        return d_lora, d_x, None, None, None

    g.defvjp(fwd, bwd)
    return g(lora, x, frozen, positions, mask)


def make_trunk(model):
    """The model up to the final norm as one module whose __call__ qwix can wrap: qwix applies the LoRA
    only inside the methods it wraps (Gemma4.__call__ by default, which would build (B, T, vocab) logits),
    so a forward pass that calls the layers itself would bypass it (caught by tools/tpu_cpu_test.py)."""
    from flax import nnx

    class Trunk(nnx.Module):
        def __init__(self, model):
            self.model = model

        def __call__(self, tokens, positions, mask):
            return hidden(self.model, tokens, positions, mask)

    return Trunk(model)


def add_lora(base, mesh, rank: int, alpha: float, seed: int, reshard_to_mesh: bool = True):
    """make_trunk(base) with qwix's LoRA params on every attention and MLP projection, resharded to the
    mesh. qwix creates them (names, shapes, sharding, initialization) during one call, which must run
    without remat: nnx.remat(graph_updates=False) drops params created inside it. Turn remat on afterwards
    (configure). qwix applies its LoRA only while it intercepts the trunk's __call__, which a backward pass
    run later (remat_layer's) would miss, so the trunk then gets its plain class back and lora_forward
    computes the LoRA delta in the modules themselves, from qwix's params. aot_stage builds the model
    abstractly and skips the resharding."""
    import jax.numpy as jnp
    import qwix
    from flax import nnx
    from tunix.rl import reshard
    toks = jnp.ones((2, 2), jnp.int32)
    pos = jnp.tile(jnp.arange(2, dtype=jnp.int32), (2, 1))
    causal = jnp.tril(jnp.ones((2, 2), dtype=jnp.bool_))[None].repeat(2, axis=0)
    with mesh:
        provider = qwix.LoraProvider(module_path=TARGETS, rank=rank, alpha=alpha)
        global REMAT, LORA_ON, LORA_SCALE
        remat, REMAT, LORA_ON = REMAT, 'none', False  # params made on copies (remat_layer's) would be lost
        try:
            model = qwix.apply_lora_to_model(make_trunk(base), provider, toks, pos, causal, rngs=nnx.Rngs(seed))
        finally:
            REMAT, LORA_ON = remat, True
        model.__class__ = model._unquantized_type  # no more interception: lora_forward applies the LoRA
        LORA_SCALE = alpha / rank
        lora_forward()
        return reshard.reshard_model_to_mesh(model, mesh) if reshard_to_mesh else model


def lora_forward() -> None:
    """The LoRA delta, computed in the modules qwix gave LoRA params: Tunix's Gemma 4 Einsum (attention) adds
    einsum(x, A, B) with the einsum string qwix stored on it, and flax's Linear (the MLP) adds (x A) B, both
    times alpha / rank, as qwix's interception would (tools/tpu_cpu_test.py checks the result against
    Hugging Face + PEFT). Modules without LoRA params are unchanged."""
    import jax.numpy as jnp
    from flax import nnx
    from tunix.models.gemma4 import model as gm
    if getattr(gm.Einsum, '_lora_forward', False):
        return
    einsum_call, linear_call = gm.Einsum.__call__, nnx.Linear.__call__

    def einsum_lora(self, x):
        y = einsum_call(self, x)
        a = getattr(self, 'w_lora_a', None)
        if a is None or not LORA_ON:
            return y
        return y + jnp.einsum(self.w_lora_einsum_str, jnp.astype(x, self.dtype), a.value, self.w_lora_b.value) * LORA_SCALE

    def linear_lora(self, inputs, *args, **kwargs):
        y = linear_call(self, inputs, *args, **kwargs)
        a = getattr(self, 'kernel_lora_a', None)
        if a is None or not LORA_ON:
            return y
        x = jnp.astype(inputs, self.dtype) if self.dtype is not None else inputs
        return y + jnp.dot(jnp.dot(x, a.value), self.kernel_lora_b.value) * LORA_SCALE

    gm.Einsum.__call__, nnx.Linear.__call__ = einsum_lora, linear_lora
    gm.Einsum._lora_forward = True


def model_configs(model) -> list:
    """The Tunix model configs its modules hold (one shared object, as built)."""
    found = {}
    for _, mod in model.iter_modules():
        c = getattr(mod, 'config', None)
        if c is not None and hasattr(c, 'use_flash_attention'):
            found[id(c)] = c
    return list(found.values())


def model_config(seq_shard: bool):
    """The 31B's Tunix config in bf16, with remat and splash attention off until configure(). With seq_shard
    the activations are split over the fsdp axis by tokens instead of by sequences: a step takes one sequence,
    and each chip holds half its tokens (splash attention gathers the keys and values)."""
    import dataclasses
    import jax.numpy as jnp
    from tunix.models.gemma4 import model as gm
    cfg = gm.ModelConfig.gemma4_31b()
    shd = cfg.shd_config
    if seq_shard:
        shd = dataclasses.replace(shd, act_btd=(None, 'fsdp', 'tp'), act_btf=(None, 'fsdp', 'tp'),
                                  act_btnh=(None, 'fsdp', 'tp', None))
    return dataclasses.replace(cfg, shd_config=shd, param_dtype=jnp.bfloat16, dtype=jnp.bfloat16,
                               remat_config=gm.RematConfig.NONE, use_flash_attention=False)


def configure(model, *, flash: bool, remat, block: int | None = None) -> None:
    """Set every module's config: splash attention (TPU only; it builds its own causal and sliding-window
    masks) and its block size, and the remat policy."""
    for c in model_configs(model):
        c.remat_config = remat
        if flash:
            c.use_flash_attention = True
            c.use_sliding_window_kv_cache = False
        if block:
            c.flash_attention_block_size = block


def lora_params(model) -> int:
    from flax import nnx
    return sum(1 for _, v in nnx.iter_graph(model) if isinstance(v, nnx.LoRAParam))


def loss_sums(trunk, tokens, positions, mask, tgt_idx, tgt_lab, tgt_w, chunk: int = 1024, scan: bool = True):
    """Summed cross-entropy and weight at tgt_idx (B, K), where position p predicts the label tgt_lab (B, K)
    (token p + 1 of the sequence, or an override; targets()): logits only for the targets, chunk targets at a time in a scan whose body is remat'd, so no (B, T, vocab) array is
    ever built and one chunk's logits live at a time (float32, 256 MB per chip for 1024 targets). tg2
    (Oct 21) unrolled the chunks in a Python loop (scan=False, kept for aot_stage's comparison): XLA could
    then compute them side by side, and the step at 8192 tokens needed 20.6 GB of a chip's 15.75."""
    import jax
    import jax.numpy as jnp
    import optax
    h = trunk(tokens, positions, mask)
    m = trunk.model
    cap = m.config.final_logit_softcap
    B, K = tgt_idx.shape
    n = -(-K // chunk)
    if scan and n * chunk != K:  # whole chunks: pad with targets of weight 0
        tgt_idx = jnp.pad(tgt_idx, ((0, 0), (0, n * chunk - K)))
        tgt_lab = jnp.pad(tgt_lab, ((0, 0), (0, n * chunk - K)))
        tgt_w = jnp.pad(tgt_w, ((0, 0), (0, n * chunk - K)))
    hs = jnp.take_along_axis(h, tgt_idx[..., None], axis=1)
    labels = tgt_lab
    emb, dtype = m.embedder.input_embedding.value, m.config.dtype

    @jax.checkpoint
    def chunk_loss(hc, lc, wc):
        lg = jnp.dot(hc.astype(dtype), emb.astype(dtype).T).astype(jnp.float32)  # Embedder.decode
        lg = jnp.tanh(lg / cap) * cap
        return (optax.softmax_cross_entropy_with_integer_labels(lg, lc) * wc).sum()

    if not scan:
        tot = 0.0
        for i in range(n):  # the last chunk may be shorter
            s = slice(i * chunk, (i + 1) * chunk)
            tot = tot + chunk_loss(hs[:, s], labels[:, s], tgt_w[:, s])
        return tot, tgt_w.sum()
    xs = tuple(a.reshape(B, n, chunk, *a.shape[2:]).swapaxes(0, 1) for a in (hs, labels, tgt_w))
    tot, _ = jax.lax.scan(lambda acc, x: (acc + chunk_loss(*x), None), jnp.zeros((), jnp.float32), xs)
    return tot, tgt_w.sum()


def targets(row: dict, K: int) -> tuple[list[int], list[int]]:
    """A training sequence's targets as (positions, labels): position q - 1 predicts the label of position q,
    which is the sequence's token q for the positions in its spans, and for each override [q, token] the
    token given (sft_data.py: where a re-rendered step first differs from what the model generated, the
    generated token). Only the latest K targets if there are more."""
    ids = row['input_ids']
    lab = {p: ids[p] for s, e in row['spans'] for p in range(max(s, 1), e)}
    lab.update({p: t for p, t in row.get('overrides') or () if 1 <= p < len(ids)})
    pos = sorted(lab)[-K:]
    return [p - 1 for p in pos], [lab[p] for p in pos]


def batch_arrays(group: list[dict], buckets: list[int], rows: int):
    """(T, tokens, target positions, labels, weights) for one step's sequences, padded to the smallest bucket
    that holds them all: tokens (rows, T), the rest (rows, T // 2), padded targets with weight 0."""
    import numpy as np
    T = next(b for b in buckets if b >= max(len(r['input_ids']) for r in group))
    K = T // 2
    toks = np.zeros((rows, T), np.int32)
    idx = np.zeros((rows, K), np.int32)
    lab = np.zeros((rows, K), np.int32)
    w = np.zeros((rows, K), np.float32)
    for i, r in enumerate(group):
        ids = r['input_ids']
        toks[i, :len(ids)] = ids
        tg, lb = targets(r, K)
        idx[i, :len(tg)] = tg
        lab[i, :len(lb)] = lb
        w[i, :len(tg)] = 1.0
    return T, toks, idx, lab, w


def make_steps(graphdef, tx, chunk: int, scan: bool = True) -> dict:
    """The jitted train and eval steps over (float32 LoRA, optimizer state, the rest of the model, batch).
    Build them anew after a config change: a trace reads the model config (the splash block size)."""
    import jax
    import jax.numpy as jnp
    import optax
    from flax import nnx

    def merged(ls, rest_):
        return nnx.merge(graphdef, jax.tree.map(lambda x: x.astype(jnp.bfloat16), ls), rest_)

    def train_step(ls, os_, rest_, tokens, positions, mask, tgt_idx, tgt_lab, tgt_w):
        def lf(p):
            s, n = loss_sums(merged(p, rest_), tokens, positions, mask, tgt_idx, tgt_lab, tgt_w, chunk, scan)
            return s / jnp.maximum(n, 1.0)
        loss, grads = jax.value_and_grad(lf)(ls)
        updates, os_ = tx.update(grads, os_, ls)
        return optax.apply_updates(ls, updates), os_, loss

    def eval_step(ls, rest_, tokens, positions, mask, tgt_idx, tgt_lab, tgt_w):
        return loss_sums(merged(ls, rest_), tokens, positions, mask, tgt_idx, tgt_lab, tgt_w, chunk, scan)

    # the LoRA and optimizer state are donated: the step's outputs replace them in place
    return {'train': jax.jit(train_step, donate_argnums=(0, 1)), 'eval': jax.jit(eval_step)}


def make_tx(cfgd: dict, total: int):
    """AdamW with warmup and cosine decay over total steps, gradients clipped to norm 1."""
    import optax
    sched = optax.warmup_cosine_decay_schedule(0.0, cfgd['lr'], min(cfgd['warmup'], total // 10 + 1), total,
                                               end_value=cfgd['lr'] * 0.1)
    return optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(sched, weight_decay=0.0))


def jax_stage() -> None:
    import hashlib
    import math
    import random
    import numpy as np
    import jax
    import jax.numpy as jnp
    from flax import nnx
    from tunix.models.gemma4 import model as gm

    cfgd = CONFIG
    rows = 1 if cfgd.get('seq_shard') else 2  # sequences per step
    chunk = cfgd.get('chunk', 1024)
    buckets = sorted(cfgd['buckets'])
    seqs = load_sequences(buckets)
    if not seqs:
        log('no training sequences found under /kaggle/input')
        return

    def is_eval(task: str) -> bool:
        return int(hashlib.sha1(task.encode()).hexdigest(), 16) % 1000 < cfgd['eval_frac'] * 1000

    train = [s for s in seqs if not is_eval(s['task'])]
    held = [s for s in seqs if is_eval(s['task'])]
    log(f'train {len(train)} sequences, eval {len(held)} (by task)')

    model_dir = find_model_dir()
    log('model dir', model_dir)
    # Tunix shards with Auto axes (tunix.utils.mesh); JAX 0.10's make_mesh defaults to Explicit axes, under
    # which the embedding lookup fails with a ShardingTypeError (caught by tools/tpu_cpu_test.py)
    mesh = jax.make_mesh((2, 4), ('fsdp', 'tp'), axis_types=(jax.sharding.AxisType.Auto,) * 2)
    mcfg = model_config(bool(cfgd.get('seq_shard')))
    t0 = time.time()
    base = load_base(model_dir, mcfg, mesh, jnp.bfloat16)
    log(f'model loaded in {time.time() - t0:.0f}s')
    global BOUND, REMAT
    BOUND, REMAT = bool(cfgd.get('bound')), cfgd.get('remat', 'barrier')
    model = add_lora(base, mesh, cfgd['rank'], float(cfgd['alpha']), cfgd['seed'])
    n_lora = lora_params(model)  # A and B for 6 projections per layer (kv_einsum, or k_einsum where V = K)
    # On CPU (tools/tpu_cpu_test.py) attention takes an explicit causal mask instead of splash attention.
    flash = jax.default_backend() == 'tpu'
    configure(model, flash=flash, remat=gm.RematConfig.DECODER if REMAT == 'tunix' else gm.RematConfig.NONE,
              block=cfgd.get('block'))
    log(f'model and LoRA ({n_lora} params) ready in {time.time() - t0:.0f}s on {jax.default_backend()}, '
        f'flash attention {flash}, {rows} sequence(s) per step, remat {REMAT}')
    if n_lora != 12 * mcfg.num_layers:
        log(f'expected {12 * mcfg.num_layers} LoRA params')
        if not n_lora:
            return

    tx = make_tx(cfgd, math.ceil(len(train) / rows) * cfgd['epochs'])
    # qwix creates the LoRA params in the base weights' bf16, too coarse for AdamW steps of about lr: keep
    # float32 master copies (and moments) and cast them to bf16 for each forward pass.
    configs = model_configs(model)  # the split model's graph keeps these objects: changes reach every merge
    graphdef, lora16, rest = nnx.split(model, nnx.LoRAParam, ...)
    del model
    lora = jax.tree.map(lambda x: x.astype(jnp.float32), lora16)
    state = {'lora': lora, 'opt': tx.init(lora)}
    steps = make_steps(graphdef, tx, chunk)

    def step(args) -> float:
        with mesh:
            state['lora'], state['opt'], loss = steps['train'](state['lora'], state['opt'], rest, *args)
        return float(loss)

    devs = jax.devices()

    def hbm(key: str = 'bytes_in_use') -> list[float]:
        return [round((d.memory_stats() or {}).get(key, 0) / 2**30, 1) for d in devs]

    log(f'{len(devs)} devices ({devs[0].device_kind}); HBM GiB in use {hbm()} of '
        f'{round((devs[0].memory_stats() or {}).get("bytes_limit", 0) / 2**30, 1)}')

    def mask(T: int):
        if flash:
            return jnp.ones((rows, 1, 1), dtype=jnp.bool_)  # unused by splash attention
        return jnp.tril(jnp.ones((T, T), dtype=jnp.bool_))[None].repeat(rows, axis=0)

    def batch(group: list[dict]):
        T, toks, idx, lab, w = batch_arrays(group, buckets, rows)
        pos = np.tile(np.arange(T, dtype=np.int32), (rows, 1))
        return T, (jnp.asarray(toks), jnp.asarray(pos), mask(T), jnp.asarray(idx), jnp.asarray(lab), jnp.asarray(w))

    def groups(seqs_: list[dict], rng: random.Random) -> list[list[dict]]:
        """Shuffle, then group sequences of the same bucket, rows per step; a group left short is filled
        with copies of its sequences, which then count twice in that step."""
        seqs_ = seqs_[:]
        rng.shuffle(seqs_)
        by_bucket: dict[int, list[dict]] = {}
        for r in seqs_:
            by_bucket.setdefault(next(b for b in buckets if b >= len(r['input_ids'])), []).append(r)
        out = []
        for group in by_bucket.values():
            for i in range(0, len(group), rows):
                g = group[i:i + rows]
                out.append((g * rows)[:rows])
        rng.shuffle(out)
        return out

    def evaluate() -> float | None:
        if not held:
            return None
        s_tot = n_tot = 0.0
        with mesh:
            for group in groups(held, random.Random(1)):
                _, args = batch(group)
                s, n = steps['eval'](state['lora'], rest, *args)
                s_tot += float(s)
                n_tot += float(n)
        return s_tot / max(n_tot, 1.0)

    def fits(T: int) -> str | None:
        """One training step at length T with no targets (zero gradients, so AdamW changes nothing): None if
        it fits, else the error."""
        global SIMULATED_FIT_FAILURES
        t = time.time()
        zeros = (jnp.zeros((rows, T), jnp.int32), jnp.tile(jnp.arange(T, dtype=jnp.int32), (rows, 1)), mask(T),
                 jnp.zeros((rows, T // 2), jnp.int32), jnp.zeros((rows, T // 2), jnp.int32),
                 jnp.zeros((rows, T // 2), jnp.float32))
        try:
            if SIMULATED_FIT_FAILURES > 0:
                SIMULATED_FIT_FAILURES -= 1
                raise RuntimeError('simulated failure (tools/tpu_cpu_test.py): CompileTimeScopedVmemOom')
            step(zeros)
        except Exception as e:  # noqa: BLE001 - XlaRuntimeError RESOURCE_EXHAUSTED when it doesn't fit
            log(f'bucket {T}: does not fit: {str(e)[:1500]}')
            return str(e)
        log(f'bucket {T}: compiled and ran in {time.time() - t:.0f}s; peak HBM GiB {hbm("peak_bytes_in_use")}')
        return None

    # Splash attention's kernels hold blocks of q, k, v and their gradients in the chip's VMEM, which Mosaic
    # caps per kernel (16 MiB on a v5e). With 1024-token blocks, the 31B's 512-wide global heads needed
    # 17.7 MiB (tg2, Oct 21), so blocks start at CONFIG['block'] (512); if the smallest bucket still runs out
    # of VMEM, it is retried with smaller blocks (every bucket is a multiple of 256). Running out of HBM
    # isn't retried this way: the blocks barely change it (tg2: 20.63 GB at 512, 20.62 at 256).
    block = configs[0].flash_attention_block_size
    ok = []
    for T in buckets:
        err = fits(T)
        while err and 'vmem' in err.lower() and not ok and block > 256:
            block //= 2
            for c in configs:
                c.flash_attention_block_size = block
            steps.update(make_steps(graphdef, tx, chunk))
            log(f'bucket {T}: retrying with splash attention blocks of {block}')
            err = fits(T)
        if err:
            break
        ok.append(T)
    if not ok:
        log('no bucket fits in memory')
        return
    if ok != buckets:
        buckets = ok
        train = [s for s in train if len(s['input_ids']) <= buckets[-1]]
        held = [s for s in held if len(s['input_ids']) <= buckets[-1]]
        log(f'buckets {buckets}: train {len(train)} sequences, eval {len(held)}')
    record({'event': 'buckets', 'buckets': buckets, 'flash_block': block})

    # tools/tpu_session.py passes the session's budget, shorter than max_hours if the TPU quota runs out first
    hours = min(cfgd['max_hours'], float(os.environ.get('SESSION_HOURS') or 1e9) - EXPORT_HOURS)
    if hours < cfgd['max_hours']:
        log(f'training stops {hours:.2f} h after the session start (the session ends at {os.environ["SESSION_HOURS"]} h)')
    deadline = float(os.environ.get('TRAIN_T0', T0)) + hours * 3600
    rng = random.Random(cfgd['seed'])
    n_step = 0
    ev0 = evaluate()
    record({'event': 'start', 'config': cfgd, 'train': len(train), 'eval': len(held), 'eval_loss': ev0})
    log(f'before training: eval loss {ev0}')  # in the log too: a cancelled session saves no output files
    for epoch in range(1, cfgd['epochs'] + 1):
        t_epoch, tokens_seen = time.time(), 0
        for group in groups(train, rng):
            if time.time() > deadline:
                break
            T, args = batch(group)
            t = time.time()
            loss = step(args)
            n_step += 1
            tokens_seen += sum(len(r['input_ids']) for r in group)
            if n_step % 10 == 0 or n_step < 4:
                row = {'epoch': epoch, 'step': n_step, 'T': T, 'loss': round(loss, 4), 'step_s': round(time.time() - t, 2),
                       'tokens_per_s': round(tokens_seen / (time.time() - t_epoch))}
                log(row)
                record(row)
        ev = evaluate()
        record({'event': 'epoch_end', 'epoch': epoch, 'step': n_step, 'eval_loss': ev,
                'epoch_s': round(time.time() - t_epoch)})
        log(f'epoch {epoch}: eval loss {ev}')
        export_peft(nnx.merge(graphdef, state['lora'], rest), OUT / 'adapters' / f'{cfgd["name"]}-e{epoch}',
                    cfgd['rank'], float(cfgd['alpha']))
        if time.time() > deadline:
            log('stopping: past max_hours')
            break


def aot_stage() -> None:
    """Compile the training step for a TPU v5e-8 on this CPU machine, and record in aot.jsonl, per variant
    (AOT['variants']: overrides of CONFIG such as seq_shard, chunk, block or buckets, and scan=False for
    tg2's loss) and bucket, the HBM the compiler assigns, or its error. libtpu compiles for a TPU topology without
    TPU chips (MaxText's train_compile does the same), and a program that doesn't fit fails to compile with
    the CompileTimeHbmOom a TPU session hits. The model is built abstractly: no weights, no data. jaxlib
    needs AVX, which this project's Mac lacks under amd64 emulation, so this runs as a Kaggle CPU kernel."""
    import dataclasses
    import numpy as np
    if AOT.get('dump'):  # XLA's own dump (buffer assignment), before JAX starts; large for the 60-layer model
        os.environ['XLA_FLAGS'] = (os.environ.get('XLA_FLAGS', '') + f' --xla_dump_to={OUT}/xla '
                                   '--xla_dump_hlo_module_re=.*train_step.*').strip()
    import jax
    import jax.numpy as jnp
    from jax.experimental import topologies
    from jax.sharding import NamedSharding, PartitionSpec as P
    from flax import nnx
    from tunix.models.gemma4 import model as gm

    cpu = bool(AOT.get('cpu'))  # tools/tpu_cpu_test.py: the same steps for the host's 8 CPU devices, no splash
    devices = jax.devices() if cpu else None
    for kw in ({'chip_config_name': 'default', 'chips_per_host_bounds': (2, 4, 1), 'num_slices': 1}, {}):
        if devices is not None:
            break
        try:
            devices = topologies.get_topology_desc(AOT.get('topology', 'v5e:2x4'), 'tpu', **kw).devices
        except Exception as e:  # noqa: BLE001 - try the next form, report if none works
            log(f'topology with {kw}: {type(e).__name__}: {str(e)[:500]}')
    if devices is None:
        return
    log(f'compiling for {len(devices)} devices ({devices[0].device_kind})')
    auto = (jax.sharding.AxisType.Auto,) * 2
    mesh = jax.make_mesh((2, 4), ('fsdp', 'tp'), axis_types=auto, devices=devices)
    replicated = NamedSharding(mesh, P())

    def shard(x, s, eager=False):  # Tunix's shard() skips the constraints when the host's devices are CPUs
        return jax.lax.with_sharding_constraint(x, NamedSharding(mesh, P(*s)))

    gm.shard = shard

    def shaped(state, dtype=None):
        """An nnx State as ShapeDtypeStructs with the shardings its metadata names (as Tunix's loader shards):
        as a State, like the arrays the trainer passes, else as a pure dict (nnx.merge takes either)."""
        def sds(x, s):
            return jax.ShapeDtypeStruct(x.shape, dtype or x.dtype, sharding=s)
        try:
            return jax.tree.map(sds, state, nnx.get_named_sharding(state, mesh))
        except Exception as e:  # noqa: BLE001 - tree structures that differ in metadata
            log(f'State shardings: {type(e).__name__}: {str(e)[:300]}; using pure dicts')
            return jax.tree.map(sds, state.to_pure_dict(), nnx.get_named_sharding(state, mesh).to_pure_dict())

    def like(tree, ref):
        """Shardings for optimizer state: a leaf whose path ends in a LoRA param's path gets that param's."""
        ref_paths = {tuple(map(str, p)): x.sharding for p, x in jax.tree_util.tree_flatten_with_path(ref)[0]}

        def pick(path, x):
            keys = tuple(map(str, path))
            s = next((v for k, v in ref_paths.items() if keys[-len(k):] == k), replicated)
            return jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=s)
        return jax.tree_util.tree_map_with_path(pick, tree)

    for var in AOT.get('variants') or [{}]:
        cfgv = {**CONFIG, **var}
        rows = 1 if cfgv.get('seq_shard') else 2
        mcfg = dataclasses.replace(model_config(bool(cfgv.get('seq_shard'))),
                                   num_layers=cfgv.get('layers') or AOT.get('layers', 60))
        global BOUND, REMAT
        BOUND, REMAT = bool(cfgv.get('bound')), cfgv.get('remat', 'barrier')
        t = time.time()
        with mesh:
            model = nnx.eval_shape(lambda: add_lora(gm.Gemma4(mcfg, rngs=nnx.Rngs(params=0)), mesh, cfgv['rank'],
                                                    float(cfgv['alpha']), cfgv['seed'], reshard_to_mesh=False))
        configure(model, flash=not cpu, remat=gm.RematConfig.DECODER if REMAT == 'tunix' else gm.RematConfig.NONE,
                  block=cfgv.get('block'))
        graphdef, lora16, rest = nnx.split(model, nnx.LoRAParam, ...)
        tx = make_tx(cfgv, 1000)
        lora_abs = shaped(lora16, jnp.float32)
        rest_abs = shaped(rest)
        opt_abs = like(jax.eval_shape(tx.init, lora_abs), lora_abs)
        steps = make_steps(graphdef, tx, cfgv.get('chunk', 1024), cfgv.get('scan', True))
        log(f'variant {var}: model built in {time.time() - t:.0f}s, {lora_params(model)} LoRA params')
        for T in var.get('buckets') or AOT.get('buckets') or CONFIG['buckets']:
            row = {'variant': var, 'layers': mcfg.num_layers, 'T': T, 'rows': rows}
            batch = (jax.ShapeDtypeStruct((rows, T), jnp.int32, sharding=replicated),
                     jax.ShapeDtypeStruct((rows, T), jnp.int32, sharding=replicated),
                     jax.ShapeDtypeStruct((rows, T, T) if cpu else (rows, 1, 1), jnp.bool_, sharding=replicated),
                     jax.ShapeDtypeStruct((rows, T // 2), jnp.int32, sharding=replicated),
                     jax.ShapeDtypeStruct((rows, T // 2), jnp.int32, sharding=replicated),
                     jax.ShapeDtypeStruct((rows, T // 2), jnp.float32, sharding=replicated))
            t = time.time()
            try:
                with mesh:
                    compiled = steps['train'].lower(lora_abs, opt_abs, rest_abs, *batch).compile()
                ma = compiled.memory_analysis()
                for k in ('argument', 'output', 'alias', 'temp', 'generated_code'):
                    row[f'{k}_gb'] = round(getattr(ma, f'{k}_size_in_bytes', 0) / 1e9, 3)
                row['total_gb'] = round(row['argument_gb'] + row['output_gb'] - row['alias_gb'] + row['temp_gb'], 3)
            except Exception as e:  # noqa: BLE001 - CompileTimeHbmOom and the like: the point of the check
                row['error'] = f'{type(e).__name__}: {str(e)[:30000]}'
            row['compile_s'] = round(time.time() - t)
            log(json.dumps(row)[:3000])
            with open(OUT / 'aot.jsonl', 'a') as f:
                f.write(json.dumps(row) + '\n')


def export_peft(lora_model, dest: Path, rank: int, alpha: float) -> None:
    """qwix LoRA params -> PEFT adapter with Hugging Face names, bf16. qwix keeps A as (contracted dims..., r)
    and B as (r, remaining dims...) of each einsum weight; PEFT wants A (r, in) and B (out, r), heads major.
    Layers where V = K (k_einsum) get the k_proj LoRA as v_proj too: vLLM loads K into the V slot of
    qkv_proj, so V gets the delta only from a v_proj LoRA. tools/tpu_cpu_test.py checks this numerically."""
    import numpy as np
    from flax import nnx
    from safetensors.numpy import save_file

    def bf16(x: np.ndarray) -> np.ndarray:  # numpy has no bfloat16: the top 16 bits, rounded to nearest even
        u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
        return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)

    pairs: dict[str, dict[str, np.ndarray]] = {}
    for path, v in nnx.iter_graph(lora_model):
        if isinstance(v, nnx.LoRAParam):
            pairs.setdefault('.'.join(str(p) for p in path[:-1]), {})[str(path[-1])] = np.asarray(v.value, np.float32)
    tensors: dict[str, np.ndarray] = {}
    r = rank
    for mod, ab in sorted(pairs.items()):
        a = next(x for k, x in ab.items() if 'lora_a' in k)
        b = next(x for k, x in ab.items() if 'lora_b' in k)
        parts = mod.split('.')
        layer, kind = parts[parts.index('layers') + 1], parts[-1]
        base = f'base_model.model.model.language_model.layers.{layer}'
        if kind == 'q_einsum':
            out = [('self_attn.q_proj', a.reshape(-1, r).T, b.reshape(r, -1).T)]
        elif kind == 'k_einsum':
            A, B = a.reshape(-1, r).T, b.reshape(r, -1).T
            out = [('self_attn.k_proj', A, B), ('self_attn.v_proj', A, B)]
        elif kind == 'kv_einsum':
            A = a.reshape(-1, r).T
            out = [('self_attn.k_proj', A, b[:, 0].reshape(r, -1).T), ('self_attn.v_proj', A, b[:, 1].reshape(r, -1).T)]
        elif kind == 'attn_vec_einsum':
            out = [('self_attn.o_proj', a.reshape(-1, r).T, b.reshape(r, -1).T)]
        elif kind in ('gate_proj', 'up_proj', 'down_proj'):
            out = [(f'mlp.{kind}', a.T, b.T)]
        else:
            raise ValueError(f'unexpected LoRA module {mod}')
        for name, A, B in out:
            tensors[f'{base}.{name}.lora_A.weight'] = A
            tensors[f'{base}.{name}.lora_B.weight'] = B
    dest.mkdir(parents=True, exist_ok=True)
    write_bf16_safetensors({k: bf16(v) for k, v in tensors.items()}, {k: v.shape for k, v in tensors.items()},
                           dest / 'adapter_model.safetensors')
    (dest / 'adapter_config.json').write_text(json.dumps({
        'base_model_name_or_path': 'google/gemma-4-31b-it-qat-w4a16-ct', 'bias': 'none', 'fan_in_fan_out': False,
        'inference_mode': True, 'lora_alpha': alpha, 'lora_dropout': 0.0, 'modules_to_save': None,
        'peft_type': 'LORA', 'r': rank,
        'target_modules': ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],
        'task_type': 'CAUSAL_LM', 'use_dora': False, 'use_rslora': False}, indent=2))
    log(f'exported {len(tensors)} tensors to {dest} ({(dest / "adapter_model.safetensors").stat().st_size / 1e6:.0f} MB)')


def write_bf16_safetensors(data: dict, shapes: dict, path: Path) -> None:
    import struct
    header, offset = {'__metadata__': {'format': 'pt'}}, 0
    for k in sorted(data):
        n = data[k].nbytes
        header[k] = {'dtype': 'BF16', 'shape': list(shapes[k]), 'data_offsets': [offset, offset + n]}
        offset += n
    head = json.dumps(header).encode()
    head += b' ' * (-len(head) % 8)
    with open(path, 'wb') as f:
        f.write(struct.pack('<Q', len(head)))
        f.write(head)
        for k in sorted(data):
            f.write(data[k].tobytes())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--stage', choices=['setup', 'jax', 'aot'], default='setup')
    ap.add_argument('--write-kernel', type=Path)
    ap.add_argument('--user', default='jarski')
    ap.add_argument('--data', action='append', default=[], help='dataset(s) holding the sft_data.py output')
    ap.add_argument('--aot', metavar='JSON', help='write the AOT memory check instead (a CPU kernel): a JSON list of '
                    'variants, each overrides of the config, e.g. \'[{"scan": false}, {}, {"seq_shard": true}]\'')
    ap.add_argument('--aot-layers', type=int, default=60)
    ap.add_argument('--aot-dump', action='store_true', help="also dump XLA's buffer assignment (large)")
    for k, v in CONFIG.items():
        if isinstance(v, bool):
            ap.add_argument(f'--{k.replace("_", "-")}', action=argparse.BooleanOptionalAction, default=v)
        elif isinstance(v, list):
            ap.add_argument(f'--{k.replace("_", "-")}', type=type(v[0]), nargs='+', default=v)
        else:
            ap.add_argument(f'--{k.replace("_", "-")}', type=type(v), default=v)
    args = ap.parse_args()
    if args.write_kernel:
        config = {k: getattr(args, k) for k in CONFIG}
        aot = None
        if args.aot:
            aot = {'variants': json.loads(args.aot), 'layers': args.aot_layers, 'buckets': config['buckets'],
                   **({'dump': True} if args.aot_dump else {})}
        write_kernel(args.write_kernel.expanduser(), args.user, args.data, config, aot)
    elif args.stage == 'setup':
        setup()
    else:
        try:
            aot_stage() if args.stage == 'aot' else jax_stage()
        except Exception:  # noqa: BLE001 - make the failure visible in the log
            log(traceback.format_exc()[-6000:])
            sys.exit(1)


if __name__ == '__main__':
    main()
