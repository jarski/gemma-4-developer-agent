#!/usr/bin/env python3
"""CPU dry run of tools/tpu_lora.py with a tiny random Gemma 4 (PLAN.md W4).

A TPU session costs a day or more in the queue, so this checks on CPU what can be checked without
one, in the image env/Dockerfile.tunix-cpu (the trainer's locked versions plus torch and PEFT):
  0. data: sft_data.py's label overrides and --mode twin on made-up chains, and the trainer's targets and
     batches from them;
  1. builds a tiny Gemma4ForConditionalGeneration with transformers (6 layers: 5 sliding, then 1 full
     with K = V, all dims divisible by the 2 x 4 mesh) and saves it where the trainer looks;
  2. export: loads it with Tunix as the trainer does (but in float32), checks that every tensor reaches
     the loader's jax.device_put as a host array (a device array would sit whole on the first TPU chip
     before sharding: that overflowed its memory in the first training session), checks the logits against
     Hugging Face, applies the LoRA with random weights, exports it with tpu_lora.export_peft, and
     checks that Hugging Face + PEFT gives Tunix's logits with the adapter too (PEFT can't wrap the
     vision tower's projections, which share the names, so it gets target_modules limited to the language
     model; vLLM serves the list form, as the GPU benchmark's random adapters showed); also that the
     trainer's loss_sums equals the cross-entropy of the model's own logits (one label overridden), and
     that the adapter merged into the checkpoint by tools/merge_lora.py gives PEFT's logits (float32)
     and, in bf16, torch's own rounding of each merged weight;
  3. training: runs tpu_lora.jax_stage() end to end (8 CPU devices as the mesh, bf16) on sequences
     with a learnable rule, then checks its log, that the held-out loss fell, and that PEFT loads
     every exported adapter. Splash attention is TPU only, so on CPU the trainer passes an explicit
     causal mask instead;
  4. budget: a session budget shorter than max_hours (SESSION_HOURS, which tools/tpu_session.py cuts to
     the TPU quota left) stops training in time and still exports the epoch in progress;
  5. seq_shard: training with one sequence per step;
  6. aot: tpu_lora.aot_stage (the memory check that a Kaggle CPU kernel compiles for a v5e-8) compiled for
     the CPU devices, every variant and bucket;
  7. splash: compares the splash path with the masked one in Pallas's TPU interpreter, forward and
     backward (one device, in a subprocess).

  docker build -t g4agent-tunix-cpu -f env/Dockerfile.tunix-cpu env
  docker run --rm -v "$PWD/tools:/tools:ro" g4agent-tunix-cpu python /tools/tpu_cpu_test.py
"""

from __future__ import annotations

import os

os.environ.setdefault('XLA_FLAGS', '--xla_force_host_platform_device_count=8')
os.environ.setdefault('JAX_PLATFORMS', 'cpu')

import dataclasses  # noqa: E402
import functools  # noqa: E402
import gzip  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tpu_lora as tl  # noqa: E402

MODEL_DIR = Path('/kaggle/input/models/google/gemma-4/transformers/tiny/1')
DATASET = 'tester/sft-tiny'
WORK = Path('/tmp/cpu_test')
# Tunix's loader finds K/V axes by size, so no two of these may be equal (the 31B: 5376, 16, 4, 256, 512)
V, D, F, NH, KV, GKV, HD, GHD, LAYERS, WINDOW = 512, 64, 256, 16, 8, 4, 24, 48, 6, 8
FAILED: list[str] = []


def check(ok: bool, what: str) -> None:
    print(('PASS ' if ok else 'FAIL ') + what, flush=True)
    if not ok:
        FAILED.append(what)


def tiny_tunix_config(dtype):
    import jax.numpy as jnp  # noqa: F401
    from tunix.models.gemma4 import model as gm
    return dataclasses.replace(
        gm.ModelConfig.gemma4_31b(), num_layers=LAYERS, num_embed=V, embed_dim=D, hidden_dim=F, num_heads=NH,
        head_dim=HD, num_kv_heads=KV, num_global_kv_heads=GKV, global_key_size=GHD, sliding_window_size=WINDOW,
        param_dtype=dtype, dtype=dtype)


def make_hf_model() -> None:
    """The real checkpoint's text config with tiny dims, random weights scaled to keep activations O(1)."""
    import torch
    from transformers import Gemma4Config, Gemma4ForConditionalGeneration
    text = dict(
        attention_bias=False, attention_dropout=0.0, attention_k_eq_v=True, bos_token_id=2, eos_token_id=1,
        pad_token_id=0, enable_moe_block=False, final_logit_softcapping=30.0, global_head_dim=GHD, head_dim=HD,
        hidden_activation='gelu_pytorch_tanh', hidden_size=D, hidden_size_per_layer_input=0, initializer_range=0.02,
        intermediate_size=F, layer_types=['sliding_attention'] * 5 + ['full_attention'], max_position_embeddings=4096,
        num_attention_heads=NH, num_global_key_value_heads=GKV, num_hidden_layers=LAYERS, num_key_value_heads=KV,
        num_kv_shared_layers=0, rms_norm_eps=1e-6,
        rope_parameters={'full_attention': {'partial_rotary_factor': 0.25, 'rope_theta': 1e6, 'rope_type': 'proportional'},
                         'sliding_attention': {'rope_theta': 1e4, 'rope_type': 'default'}},
        sliding_window=WINDOW, tie_word_embeddings=True, use_bidirectional_attention='vision',
        use_double_wide_mlp=False, vocab_size=V, vocab_size_per_layer_input=V)
    vision = dict(
        global_head_dim=8, head_dim=8, hidden_activation='gelu_pytorch_tanh', hidden_size=32, intermediate_size=64,
        num_attention_heads=4, num_hidden_layers=1, num_key_value_heads=4, patch_size=16, pooling_kernel_size=3,
        position_embedding_size=64, rms_norm_eps=1e-6, rope_parameters={'rope_theta': 100.0, 'rope_type': 'default'},
        standardize=True, use_clipped_linears=False)
    cfg = Gemma4Config(text_config=text, vision_config=vision, audio_config=None, tie_word_embeddings=True)
    torch.manual_seed(0)
    model = Gemma4ForConditionalGeneration(cfg).float()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.ndim == 2 and 'embed_tokens' in name:
                p.normal_(0.0, 1.0)
            elif p.ndim == 2:
                p.normal_(0.0, p.shape[1] ** -0.5)
            else:  # norm scales and layer scalars: perturbed, so a mix-up shows
                p.add_(0.1 * torch.randn_like(p))
    if MODEL_DIR.exists():
        shutil.rmtree(MODEL_DIR)
    model.save_pretrained(MODEL_DIR, safe_serialization=True)
    from safetensors import safe_open
    keys = []
    for f in MODEL_DIR.glob('*.safetensors'):
        with safe_open(str(f), 'np') as st:
            keys += list(st.keys())
    text_keys = sorted(k for k in keys if 'language_model' in k)
    print(f'tiny checkpoint: {len(keys)} tensors, {len(text_keys)} of the language model, e.g.',
          [k for k in text_keys if '.5.' in k][:12])


def lm_only(adapter: Path) -> Path:
    """A copy of the adapter whose target_modules match only the language model's projections."""
    alt = WORK / 'peft' / adapter.name
    shutil.copytree(adapter, alt, dirs_exist_ok=True)
    c = json.loads((alt / 'adapter_config.json').read_text())
    c['target_modules'] = r'.*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)'
    (alt / 'adapter_config.json').write_text(json.dumps(c))
    return alt


def hf_logits(tokens: np.ndarray, adapter: Path | None = None) -> np.ndarray:
    import torch
    from transformers import Gemma4ForConditionalGeneration
    model = Gemma4ForConditionalGeneration.from_pretrained(MODEL_DIR, dtype=torch.float32, attn_implementation='eager')
    if adapter is not None:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(lm_only(adapter)))
    model.eval()
    with torch.no_grad():
        return model(input_ids=torch.from_numpy(tokens.astype(np.int64))).logits.float().numpy()


def randomize_lora(model, rng) -> int:
    """Random LoRA weights (qwix starts B at zero, a no-op), exactly representable in bf16; returns their count."""
    import jax
    import jax.numpy as jnp
    from flax import nnx
    n = 0
    for path, v in nnx.iter_graph(model):
        if isinstance(v, nnx.LoRAParam):
            shape = v.value.shape
            scale = (np.prod(shape[:-1]) ** -0.5) if 'lora_a' in str(path[-1]) else 0.05
            x = rng.normal(0.0, scale, shape).astype(np.float32)
            x = np.asarray(jnp.asarray(x, jnp.bfloat16).astype(jnp.float32))
            v.value = jax.device_put(jnp.asarray(x), v.value.sharding)
            n += 1
    return n


def rel_err(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-12))


def export_test() -> None:
    import jax
    import jax.numpy as jnp
    import optax
    from flax import nnx
    from tunix.models.gemma4 import model as gm

    rng = np.random.default_rng(0)
    B, T = 2, 32
    tokens = rng.integers(3, V, size=(B, T)).astype(np.int32)
    pos = np.tile(np.arange(T, dtype=np.int32), (B, 1))
    mask = jnp.tril(jnp.ones((T, T), dtype=jnp.bool_))[None].repeat(B, axis=0)
    mesh = jax.make_mesh((2, 4), ('fsdp', 'tp'), axis_types=(jax.sharding.AxisType.Auto,) * 2)
    cfg = dataclasses.replace(tiny_tunix_config(jnp.float32), remat_config=gm.RematConfig.NONE)
    put, seen = jax.device_put, []

    def spy(x, *a, **k):
        seen.append(x)
        return put(x, *a, **k)

    jax.device_put = spy  # the loader's sharding step; on a TPU a jax.Array here already sits whole on one chip
    try:
        base = tl.load_base(MODEL_DIR, cfg, mesh, jnp.float32)
    finally:
        jax.device_put = put
    whole = [x.shape for x in seen if isinstance(x, jax.Array)]
    check(bool(seen) and not whole, f'the loader shards host arrays only ({len(seen)} tensors; '
                                    f'{len(whole)} were device arrays: {whole[:3]})')
    with mesh:
        tj_base = np.asarray(base(jnp.asarray(tokens), jnp.asarray(pos), None, mask)[0])
    hf_base = hf_logits(tokens)
    err = rel_err(tj_base, hf_base)
    check(err < 1e-4, f'Tunix loads the checkpoint as Hugging Face computes it (base logits, rel. error {err:.2e})')

    rank, alpha = 4, 8.0
    model = tl.add_lora(base, mesh, rank, alpha, seed=0)  # as the trainer does
    tl.configure(model, flash=False, remat=gm.RematConfig.NONE)  # the trainer's remat_layer instead
    n = randomize_lora(model, rng)
    check(n == 12 * LAYERS == tl.lora_params(model),
          f'LoRA on every projection ({n} params: {LAYERS} layers x 6 projections x A and B)')

    # the trainer changes the splash block size after splitting the model: the change must reach every merge
    configs = tl.model_configs(model)
    graphdef, lo, others = nnx.split(model, nnx.LoRAParam, ...)
    old = configs[0].flash_attention_block_size
    for c in configs:
        c.flash_attention_block_size = 64
    seen = {c.flash_attention_block_size for c in tl.model_configs(nnx.merge(graphdef, lo, others))}
    for c in configs:
        c.flash_attention_block_size = old
    check(len(configs) == 1 and seen == {64}, f'a config change after the split reaches the merged model ({seen})')

    @nnx.jit
    def logits(m, toks, ps, mk):  # what Gemma4.__call__ computes from the hidden states
        lg = m.model.embedder.decode(m(toks, ps, mk)).astype(jnp.float32)
        cap = m.model.config.final_logit_softcap
        return jnp.tanh(lg / cap) * cap

    with mesh:
        tj_lora = np.asarray(logits(model, jnp.asarray(tokens), jnp.asarray(pos), mask))
    effect = rel_err(tj_lora, tj_base)
    check(effect > 0.05, f'the random LoRA changes the logits (rel. {effect:.2f})')

    # the trainer's loss equals the cross-entropy of the model's own logits at the targets, for labels that
    # are the next tokens except where one is overridden (sft_data.py's label overrides)
    K = 8
    idx = np.sort(rng.choice(T - 1, size=(B, K), replace=False), axis=1).astype(np.int32)
    w = np.ones((B, K), np.float32)
    w[1, -2:] = 0.0
    labels = np.take_along_axis(tokens, idx + 1, axis=1)
    labels[0, 1] = (labels[0, 1] + 1) % V
    lg = np.take_along_axis(tj_lora, idx[..., None], axis=1)
    ce = np.asarray(optax.softmax_cross_entropy_with_integer_labels(jnp.asarray(lg), jnp.asarray(labels)))
    want = float((ce * w).sum())
    for chunk, scan in ((3, True), (1024, True), (3, False)):  # chunks padded at the end; tg2's unrolled loop
        loss_sums = nnx.jit(functools.partial(tl.loss_sums, chunk=chunk, scan=scan))
        with mesh:
            s, cnt = loss_sums(model, jnp.asarray(tokens), jnp.asarray(pos), mask, jnp.asarray(idx),
                               jnp.asarray(labels), jnp.asarray(w))
        check(abs(float(s) - want) < 1e-3 * max(1.0, abs(want)) and float(cnt) == w.sum(),
              f'loss_sums (chunk {chunk}, scan {scan}) matches the logits ({float(s):.5f} vs {want:.5f}, '
              f'weight {float(cnt)})')

    # remat_layer (the trainer's) gives plain backprop's LoRA gradients, as Tunix's remat does
    wts = jnp.asarray(rng.standard_normal((B, T, D)).astype(np.float32))
    grads = {}
    for remat in ('none', 'tunix', 'barrier'):
        tl.REMAT = remat
        tl.configure(model, flash=False, remat=gm.RematConfig.DECODER if remat == 'tunix' else gm.RematConfig.NONE)
        with mesh:
            g = nnx.grad(lambda m: (m(jnp.asarray(tokens), jnp.asarray(pos), mask) * wts).sum(),
                         argnums=nnx.DiffState(0, nnx.LoRAParam))(model)
        grads[remat] = np.concatenate([np.ravel(np.asarray(x)) for x in jax.tree.leaves(g)])
    tl.REMAT = 'barrier'
    tl.configure(model, flash=False, remat=gm.RematConfig.NONE)
    e_bar, e_tun = rel_err(grads['barrier'], grads['none']), rel_err(grads['tunix'], grads['none'])
    check(e_bar < 1e-5 and e_tun < 1e-5 and np.abs(grads['none']).max() > 0,
          f"remat_layer's LoRA gradients equal plain backprop's ({grads['none'].size} values, rel. error {e_bar:.1e}; "
          f"Tunix's remat {e_tun:.1e})")

    tl.OUT = WORK / 'export'
    tl.OUT.mkdir(parents=True, exist_ok=True)
    dest = WORK / 'adapter'
    tl.export_peft(model, dest, rank, alpha)
    names = json.loads((dest / 'adapter_model.safetensors').read_bytes()[8:8 + int.from_bytes(
        (dest / 'adapter_model.safetensors').read_bytes()[:8], 'little')])
    v_full = [k for k in names if f'layers.{LAYERS - 1}.self_attn.v_proj' in k]
    check(len(v_full) == 2, f'the K = V layer gets a v_proj copy of its k_proj LoRA, which vLLM needs ({v_full})')
    hf_lora = hf_logits(tokens, dest)
    err = rel_err(tj_lora, hf_lora)
    check(err < 1e-4, f'Hugging Face + PEFT with the exported adapter gives Tunix\'s LoRA logits (rel. error {err:.2e}, '
                      f'LoRA effect {effect:.2f})')
    merge_check(tokens, dest, hf_lora)


def merge_check(tokens: np.ndarray, adapter: Path, hf_lora: np.ndarray) -> None:
    """tools/merge_lora.py, which tools/tpu_gen.py uses to serve an adapter on a TPU: the merged float32
    checkpoint gives PEFT's logits, and in bf16 (the 31B's dtype) each merged weight is torch's own
    round(W + s B A)."""
    import torch
    from safetensors.torch import load_file
    from transformers import Gemma4ForConditionalGeneration
    import merge_lora
    merged = WORK / 'merged'
    shutil.rmtree(merged, ignore_errors=True)
    info = merge_lora.merge(MODEL_DIR, adapter, merged, workers=2)
    check(info['merged'] == 7 * LAYERS - 1 and info['skipped_v_eq_k'] == 1,
          f'the merge adapts every projection, the K = V layer through k_proj only ({info})')
    model = Gemma4ForConditionalGeneration.from_pretrained(merged, dtype=torch.float32, attn_implementation='eager')
    with torch.no_grad():
        out = model(input_ids=torch.from_numpy(tokens.astype(np.int64))).logits.float().numpy()
    err = rel_err(out, hf_lora)
    check(err < 1e-4, f'the merged checkpoint gives the logits of Hugging Face + PEFT (rel. error {err:.2e})')

    src16, out16 = WORK / 'tiny_bf16', WORK / 'merged_bf16'
    for d in (src16, out16):
        shutil.rmtree(d, ignore_errors=True)
    Gemma4ForConditionalGeneration.from_pretrained(MODEL_DIR, dtype=torch.bfloat16).save_pretrained(src16)
    merge_lora.merge(src16, adapter, out16, workers=2)
    deltas, scale = merge_lora.read_adapter(adapter)
    w0 = {k: v for f in sorted(src16.glob('*.safetensors')) for k, v in load_file(f).items()}
    w1 = {k: v for f in sorted(out16.glob('*.safetensors')) for k, v in load_file(f).items()}
    worst, n_diff, n_all = 0, 0, 0
    for name, w in w1.items():
        if name not in deltas:
            same = torch.equal(w, w0[name])
            worst = max(worst, 0 if same else 99)
            continue
        A, B = (torch.from_numpy(x) for x in deltas[name])
        want = (w0[name].float() + scale * (B @ A)).to(torch.bfloat16)
        ulps = (w.view(torch.int16).int() - want.view(torch.int16).int()).abs()
        worst, n_diff, n_all = max(worst, int(ulps.max())), n_diff + int((ulps > 0).sum()), n_all + ulps.numel()
    check(w1.keys() == w0.keys() and worst <= 1 and n_diff <= 1e-3 * n_all,
          f'in bf16 the merged weights are torch\'s round(W + s B A) ({n_diff} of {n_all} differ, by at most {worst} ulp), '
          f'the rest unchanged')


def data_test() -> None:
    """sft_data.sequence's label overrides on a made-up chain, and how the trainer turns them into targets
    (tpu_lora.targets, tpu_lora.batch_arrays)."""
    import sft_data
    END = sft_data.TOOL_RESPONSE

    def chain(gen0, rendered0):  # two calls: the second prompt holds the first step as re-rendered
        p0 = [1, 2, 3]
        return [{'prompt_token_ids': p0, 'token_ids': [gen0]},
                {'prompt_token_ids': p0 + rendered0 + [7, 8], 'token_ids': [[20, 21, sft_data.END_OF_TURN]]}]

    # the re-rendering adds a token (like the newline after a thought): the first differing position trains on
    # the generated token, the common prefix and suffix on their own
    ids, spans, ov = sft_data.sequence(chain([10, 11, 12, 13, END], [10, 11, 99, 12, 13, END]), mask=True)
    check(ids == [1, 2, 3, 10, 11, 99, 12, 13, END, 7, 8, 20, 21, sft_data.END_OF_TURN]
          and spans == [[3, 5], [6, 9], [11, 14]] and ov == [[5, 12]],
          f'sft_data: a re-rendered step trains its common ends and, where it first differs, the generated token '
          f'({spans}, {ov})')
    # the re-rendering drops a generated token: the suffix starts after the overridden position
    _, spans2, ov2 = sft_data.sequence(chain([10, 11, 98, 12, END], [10, 11, 12, END]), mask=True)
    check(spans2 == [[3, 5], [6, 7], [9, 12]] and ov2 == [[5, 98]],
          f'sft_data: an override is never also labelled by the common suffix ({spans2}, {ov2})')
    _, spans3, ov3 = sft_data.sequence(chain([10, 11, 12, 13, END], [10, 11, 99, 12, 13, END]), mask=False)
    check(spans3 == [[3, 9], [11, 14]] and ov3 == [], f'sft_data: no overrides without masking ({spans3}, {ov3})')
    # --mode twin: the re-rendered copy trains up to the first difference, the generated copy the rest of the step
    c = chain([10, 11, 12, 13, END], [10, 11, 99, 12, 13, END])
    _, spans4, ov4 = sft_data.sequence(c, mask=True, suffix=False)
    gen = sft_data.spliced(c)
    check(spans4 == [[3, 5], [11, 14]] and ov4 == [[5, 12]] and gen == ([1, 2, 3, 10, 11, 12, 13, END], [[6, 8]])
          and sft_data.spliced(chain([10, 11, END], [10, 11, END])) is None,
          f'sft_data twin: re-rendered copy {spans4} {ov4}, generated copy {gen}; none without a difference')

    row = {'input_ids': ids, 'spans': spans, 'overrides': ov}
    idx, lab = tl.targets(row, 100)
    check(idx == [2, 3, 4, 5, 6, 7, 10, 11, 12] and lab == [10, 11, 12, 12, 13, END, 20, 21, sft_data.END_OF_TURN],
          f'targets: position q - 1 predicts the override at q, else the token at q ({idx}, {lab})')
    idx, lab = tl.targets(row, 4)
    check(idx == [7, 10, 11, 12] and lab == [END, 20, 21, sft_data.END_OF_TURN], f'targets: the latest K ({idx}, {lab})')
    T, toks, idx, lab, w = tl.batch_arrays([row, {'input_ids': [5, 6, 7], 'spans': [[1, 3]]}], [8, 16, 32], 2)
    check(T == 16 and toks.shape == (2, 16) and idx.shape == lab.shape == w.shape == (2, 8)
          and list(toks[0, :14]) == ids and not toks[0, 14:].any() and list(idx[0]) == [3, 4, 5, 6, 7, 10, 11, 12]
          and list(lab[0]) == [11, 12, 12, 13, END, 20, 21, sft_data.END_OF_TURN] and list(w[0]) == [1.0] * 8
          and list(idx[1, :2]) == [0, 1] and list(lab[1, :2]) == [6, 7] and list(w[1]) == [1.0, 1.0] + [0.0] * 6,
          f'batch_arrays: tokens, the latest T // 2 target positions, labels and weights per row (T {T}, labels {lab.tolist()})')


def write_sequences() -> None:
    """Sequences whose model tokens follow a rule (each is the previous plus 7, mod the vocabulary), so
    training can lower the held-out loss; at least two tasks fall in the trainer's held-out split."""
    rng = np.random.default_rng(1)
    rows = []
    for i in range(48):
        n = int(rng.integers(30, 120))
        ids = rng.integers(3, V, size=n).tolist()
        spans = []
        p = int(rng.integers(5, 15))
        overrides = []
        while p < n - 2:
            e = min(n, p + int(rng.integers(4, 12)))
            for q in range(p, e):
                ids[q] = (ids[q - 1] + 7) % V
            spans.append([p, e])
            if e < n and i % 2:  # the next token is random, but its label follows the rule
                overrides.append([e, (ids[e - 1] + 7) % V])
            p = e + int(rng.integers(3, 10))
        rows.append({'task': f'tiny-{i}', 'chain': 0, 'input_ids': ids, 'spans': spans, 'overrides': overrides})
    held = [r['task'] for r in rows if int(hashlib.sha1(r['task'].encode()).hexdigest(), 16) % 1000 < 50]
    if len(held) < 2:  # make sure two tasks are held out
        for t in range(1000):
            name = f'held-{t}'
            if int(hashlib.sha1(name.encode()).hexdigest(), 16) % 1000 < 50:
                rows[len(held)]['task'] = name
                held.append(name)
                if len(held) >= 2:
                    break
    d = Path('/kaggle/input/datasets') / DATASET
    d.mkdir(parents=True, exist_ok=True)
    with gzip.open(d / 'tiny.jsonl.gz.bin', 'wt') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')
    # a GPU llm log of a combined session must not be read as training data
    junk = Path('/kaggle/input/datasets/tester/g4agent-llmlog-x')
    junk.mkdir(parents=True, exist_ok=True)
    (junk / 'a.jsonl').write_text(json.dumps({'input_ids': [1, 2], 'spans': [[1, 2]], 'task': 'junk'}) + '\n')
    print(f'{len(rows)} sequences, held-out tasks {held}')


def train_test() -> None:
    from tunix.models.gemma4 import model as gm
    import jax.numpy as jnp
    tiny = tiny_tunix_config(jnp.float32)
    gm.ModelConfig.gemma4_31b = classmethod(lambda cls, *a, **k: tiny)  # the trainer's dataclasses.replace sets bf16
    write_sequences()
    tl.OUT = WORK / 'train'
    tl.OUT.mkdir(parents=True, exist_ok=True)
    tl.DATA = [DATASET]
    tl.CONFIG = {'name': 'cpu', 'rank': 4, 'alpha': 8.0, 'lr': 3e-3, 'epochs': 3, 'warmup': 2, 'buckets': [64, 128],
                 'eval_frac': 0.05, 'seed': 0, 'max_hours': 1.0, 'chunk': 16}
    t = time.time()
    tl.SIMULATED_FIT_FAILURES = 1  # the first bucket fails once: the trainer retries it with smaller splash blocks
    tl.jax_stage()
    tl.SIMULATED_FIT_FAILURES = 0
    print(f'jax_stage ran in {time.time() - t:.0f}s')
    rows = [json.loads(ln) for ln in (tl.OUT / 'train_log.jsonl').read_text().splitlines()]
    start = next((r for r in rows if r.get('event') == 'start'), None)
    ends = [r for r in rows if r.get('event') == 'epoch_end']
    steps = [r for r in rows if 'step' in r and 'loss' in r]
    print('log:', json.dumps(start), *(json.dumps(r) for r in ends), sep='\n  ')
    check(start is not None and start['train'] + start['eval'] == 48, 'the trainer read the 48 sequences and no llm log')
    text = (tl.OUT / 'train_log.txt').read_text()
    bk = next((r for r in rows if r.get('event') == 'buckets'), {})
    check('retrying with splash attention blocks of 512' in text and bk.get('flash_block') == 512
          and bk.get('buckets') == [64, 128], f'a failed first bucket is retried with smaller splash blocks ({bk})')
    check(len(ends) == 3 and all(r['eval_loss'] is not None for r in ends), 'three epochs with held-out loss')
    if start and ends:
        check(ends[-1]['eval_loss'] < start['eval_loss'] - 0.5,
              f'held-out loss fell ({start["eval_loss"]:.3f} -> {ends[-1]["eval_loss"]:.3f})')
    check(all(np.isfinite(r['loss']) for r in steps), f'{len(steps)} logged steps, all finite')
    for k in (1, 2, 3):
        a = tl.OUT / 'adapters' / f'cpu-e{k}'
        ok = (a / 'adapter_model.safetensors').exists() and (a / 'adapter_config.json').exists()
        if ok:
            try:
                hf_logits(np.array([[5, 6, 7, 8]], np.int32), a)
            except Exception as e:  # noqa: BLE001
                ok = False
                print(f'PEFT failed on {a}: {type(e).__name__}: {str(e)[:300]}')
        check(ok, f'adapter cpu-e{k} exported and loads in PEFT')


def budget_test() -> None:
    """A session shortened by the TPU quota (tools/tpu_session.py passes its budget as SESSION_HOURS) stops
    training EXPORT_HOURS before its end and still exports the epoch in progress."""
    tl.OUT = WORK / 'train-budget'
    tl.OUT.mkdir(parents=True, exist_ok=True)
    tl.CONFIG = {**tl.CONFIG, 'name': 'cpub'}
    os.environ.update({'SESSION_HOURS': str(tl.EXPORT_HOURS), 'TRAIN_T0': str(time.time())})  # no time to train
    try:
        tl.jax_stage()
    finally:
        del os.environ['SESSION_HOURS'], os.environ['TRAIN_T0']
    text = (tl.OUT / 'train_log.txt').read_text()
    ends = [r for r in map(json.loads, (tl.OUT / 'train_log.jsonl').read_text().splitlines()) if r.get('event') == 'epoch_end']
    check('training stops 0.00 h after the session start' in text and 'stopping: past max_hours' in text and len(ends) == 1
          and (tl.OUT / 'adapters' / 'cpub-e1' / 'adapter_model.safetensors').exists(),
          f'a session budget under max_hours stops training in time and exports the epoch in progress ({len(ends)} epoch ends)')


def seq_shard_test() -> None:
    """seq_shard: one sequence per step (on CPU Tunix skips the sharding constraints, so this covers the
    batching; aot_test compiles the constraints)."""
    tl.OUT = WORK / 'train-seq'
    tl.OUT.mkdir(parents=True, exist_ok=True)
    tl.CONFIG = {**tl.CONFIG, 'name': 'cpus', 'seq_shard': True, 'epochs': 1}
    tl.jax_stage()
    text = (tl.OUT / 'train_log.txt').read_text()
    ends = [r for r in map(json.loads, (tl.OUT / 'train_log.jsonl').read_text().splitlines()) if r.get('event') == 'epoch_end']
    check('1 sequence(s) per step' in text and len(ends) == 1 and ends[0]['eval_loss'] is not None
          and (tl.OUT / 'adapters' / 'cpus-e1' / 'adapter_model.safetensors').exists(),
          f'seq_shard trains one sequence per step and exports ({ends})')


def aot_test() -> None:
    """tpu_lora.aot_stage's plumbing (the model built abstractly, shardings from its metadata, lowering,
    the compiler's memory analysis) compiled for the host's 8 CPU devices: the Kaggle CPU kernel compiles
    the same for a v5e-8, which needs libtpu (x86 only). Every variant and bucket must compile."""
    tl.OUT = WORK / 'aot'
    tl.OUT.mkdir(parents=True, exist_ok=True)
    tl.CONFIG = {**tl.CONFIG, 'seq_shard': False}
    tl.AOT = {'variants': [{}, {'scan': False}, {'seq_shard': True}, {'bound': True}, {'remat': 'tunix'}], 'layers': LAYERS,
              'buckets': [64, 128], 'cpu': True}
    try:
        tl.aot_stage()
    finally:
        tl.AOT = {}
    rows = [json.loads(ln) for ln in (tl.OUT / 'aot.jsonl').read_text().splitlines()]
    for r in rows:
        print(' ', json.dumps(r)[:300])
    check(len(rows) == 10 and all('total_gb' in r and 'error' not in r for r in rows)
          and [r['rows'] for r in rows] == [2, 2, 2, 2, 1, 1, 2, 2, 2, 2],
          f'the AOT check compiles every variant and bucket ({len(rows)} rows)')


def splash_test() -> None:
    import subprocess
    r = subprocess.run([sys.executable, __file__, '--splash'], capture_output=True, text=True,
                       env={**os.environ, 'XLA_FLAGS': '--xla_force_host_platform_device_count=1'})
    lines = [ln for ln in r.stdout.splitlines() if ln.startswith(('PASS', 'FAIL'))]
    print('\n'.join(lines))
    if r.returncode or not lines:
        print(r.stderr[-3000:])
        FAILED.append('splash')


def splash_check() -> None:
    """Splash attention, which the trainer uses on TPU, against the masked attention the export test checked
    against Hugging Face: the LoRA trunk's hidden states at 256 tokens (sliding window 8, 128-token blocks), and
    the LoRA gradients (splash has its own backward kernels), in Pallas's TPU interpreter. Runs on one device
    (with 8 the interpreter outgrows Docker's memory)."""
    import jax
    import jax.numpy as jnp
    from jax._src.pallas.mosaic.interpret import interpret_pallas_call as ipc
    from flax import nnx
    from jax.experimental.pallas import tpu as pltpu
    from tunix.models.gemma4 import model as gm

    orig = ipc._get_parallel_dim_semantics

    def padded(mosaic_params, n):  # Mosaic's lowering makes a vmapped grid dim "parallel"; the interpreter doesn't
        ds = mosaic_params.dimension_semantics
        if ds is not None and len(ds) < n:
            mosaic_params = dataclasses.replace(mosaic_params, dimension_semantics=('parallel',) * (n - len(ds)) + tuple(ds))
        return orig(mosaic_params, n)

    ipc._get_parallel_dim_semantics = padded  # tunix vmaps the splash kernel over the batch
    mesh = jax.make_mesh((1, 1), ('fsdp', 'tp'), axis_types=(jax.sharding.AxisType.Auto,) * 2)
    cfg = dataclasses.replace(tiny_tunix_config(jnp.float32), remat_config=gm.RematConfig.NONE,
                              flash_attention_block_size=128)
    rng = np.random.default_rng(2)
    T = 256
    toks = jnp.asarray(rng.integers(3, V, size=(2, T)).astype(np.int32))
    pos = jnp.tile(jnp.arange(T, dtype=jnp.int32), (2, 1))
    base = tl.load_base(MODEL_DIR, cfg, mesh, jnp.float32)
    model = tl.add_lora(base, mesh, 4, 8.0, 0)
    randomize_lora(model, rng)
    wts = jnp.asarray(rng.standard_normal((2, T, D)).astype(np.float32))

    def run(mask, flash: bool):
        """Hidden states as the trainer computes them, and the LoRA gradients of a random projection of them.
        The gradients without remat: the interpreter's callbacks can't be remat'd (the training test covers
        remat with the masked path)."""
        tl.configure(model, flash=flash, remat=gm.RematConfig.NONE)
        h = np.asarray(model(toks, pos, mask))
        tl.REMAT = 'none'
        g = nnx.grad(lambda m: (m(toks, pos, mask) * wts).sum(), argnums=nnx.DiffState(0, nnx.LoRAParam))(model)
        tl.REMAT = 'barrier'
        return h, np.concatenate([np.ravel(np.asarray(x)) for x in jax.tree.leaves(g)])

    with mesh:
        h_ref, g_ref = run(jnp.tril(jnp.ones((T, T), dtype=jnp.bool_))[None].repeat(2, axis=0), flash=False)
    with mesh, pltpu.force_tpu_interpret_mode():
        h_fl, g_fl = run(jnp.ones((2, 1, 1), jnp.bool_), flash=True)
    err = rel_err(h_fl, h_ref)
    check(err < 1e-5, f'splash attention (TPU interpreter) gives the masked attention\'s hidden states (rel. error {err:.2e})')
    err = rel_err(g_fl, g_ref)
    check(err < 1e-4 and np.abs(g_ref).max() > 0, f'and its backward kernels give the masked attention\'s LoRA gradients '
                                                   f'({g_ref.size} values, rel. error {err:.2e})')


def main() -> None:
    if '--splash' in sys.argv:
        splash_check()
        sys.exit(1 if FAILED else 0)
    import jax
    print('devices:', jax.devices(), flush=True)
    WORK.mkdir(parents=True, exist_ok=True)
    make_hf_model()
    for name, fn in (('data', data_test), ('export', export_test), ('training', train_test), ('budget', budget_test),
                     ('seq_shard', seq_shard_test), ('aot', aot_test), ('splash', splash_test)):
        print(f'=== {name}', flush=True)
        try:
            fn()
        except Exception:  # noqa: BLE001 - report and go on
            import traceback
            traceback.print_exc()
            FAILED.append(f'{name}: exception')
    print('=== ' + ('ALL PASSED' if not FAILED else f'{len(FAILED)} FAILED: {FAILED}'))
    sys.exit(1 if FAILED else 0)


if __name__ == '__main__':
    main()
