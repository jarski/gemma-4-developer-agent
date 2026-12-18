#!/usr/bin/env python3
"""Run the agent phase of the harness on a Kaggle 4xL4 notebook (PLAN.md W1).

Serves gemma-4-31b-it-qat-w4a16-ct with the scorer's vLLM settings, then runs the bundle
on the given tasks in N worker processes that share the server. Phase 2 (pytest) is
skipped here: copy the patches back and score them in the repaired Docker environment
with tools/devenv.py. Each worker writes results/<shard>/task_results.jsonl, patches/
and traces/; timing.jsonl has wall-clock, LLM-call and tool-call counts per task.

The agent sandbox is the harness's subprocess sandbox (Kaggle has no Docker). With
--isolated, each task's venv sees only a prebuilt environment made from the
competition wheels plus our repairs (the repaired dev set's wheel groups), instead of
Kaggle's own site-packages, which hold other versions of fastapi, rich, requests etc.

  python kaggle_eval.py --bundle bundle --task-ids task_ids.txt --workers 3 --out /kaggle/working/results
"""

from __future__ import annotations

import argparse
import asyncio
import glob
import json
import multiprocessing as mp
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

DATA = Path('/kaggle/input/competitions/gemma-4-developer-agent')
WHEELHOUSE = Path('/kaggle/input/datasets/metric/gemma-4-developer-agent-wheelhouse')
MODEL_PATH = Path('/kaggle/input/models/google/gemma-4/other/gemma-4-31b-it-qat-w4a16-ct/2')
MODEL = 'gemma-4-31b-it-qat-w4a16-ct'
# Allowed since Oct 11 (one variant per bundle): the model name agents declare -> (Kaggle model path,
# extra vLLM arguments the scorer adds for it; forum 748287).
MODELS = {
    MODEL: (MODEL_PATH, ()),
    'gemma-4-12b-it-qat-w4a16-ct': (
        Path('/kaggle/input/models/google/gemma-4/other/gemma-4-12b-it-qat-w4a16-ct/2'),
        ('--hf-overrides', '{"architectures": ["Gemma4ForCausalLM"], "model_type": "gemma4"}')),
}
PORT = 8000

ENV = {
    'LITELLM_LOCAL_MODEL_COST_MAP': 'True',
    'TRANSFORMERS_NO_TF': '1',
    'VLLM_WORKER_MULTIPROC_METHOD': 'spawn',
    'VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS': '1',
    'VLLM_ENGINE_READY_TIMEOUT_S': '1200',
    'VLLM_NO_USAGE_STATS': '1',
    'OTEL_SDK_DISABLED': 'true',
    'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True',
}


def log(msg: str) -> None:
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def install_wheelhouse() -> None:
    """Same steps as the official getting-started notebook."""
    for pattern in ('/usr/local/lib/python*/dist-packages/*cutlass*.pth',
                    '/usr/local/lib/python*/site-packages/*cutlass*.pth'):
        for pth in glob.glob(pattern):
            Path(pth).unlink(missing_ok=True)
    tmp = Path('/tmp/wheelhouse')
    tmp.mkdir(parents=True, exist_ok=True)
    for w in WHEELHOUSE.glob('*.whl'):
        if 'cutlass' in w.name.lower():
            continue
        name = w.name.replace('cu128', '+cu128') if ('cu128' in w.name and '+' not in w.name) else w.name
        if not (tmp / name).exists():
            os.symlink(w, tmp / name)
    wheels = sorted(str(w) for w in tmp.glob('*.whl'))
    log(f'installing {len(wheels)} wheelhouse wheels')
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-deps', '--force-reinstall', *wheels],
                   check=True)


def log_versions() -> None:
    """The harness stack's versions: the message format LiteLLM sends shapes the training data (W4)."""
    import importlib.metadata as md
    found = []
    for name in ('litellm', 'google-adk', 'google-genai', 'openai', 'swegemma', 'adk-submission', 'vllm',
                 'transformers', 'pydantic'):
        try:
            found.append(f'{name} {md.version(name)}')
        except md.PackageNotFoundError:
            found.append(f'{name} -')
    log('versions: ' + ', '.join(found))


def dist_name(wheel: str) -> str:
    return re.sub(r'[-_.]+', '_', wheel.split('-')[0]).lower()


def py313_compatible(wheel: str) -> bool:
    """Same idea as the harness's _is_wheel_compatible_py313: pure, cp313 or abi3 builds."""
    parts = wheel[:-4].split('-')
    py, abi = parts[-3], parts[-2]
    if 'py3' in py or 'cp313' in py:
        return True
    m = re.match(r'cp3(\d+)', py)
    return abi == 'abi3' and bool(m) and int(m.group(1)) <= 13


def version_key(wheel: str) -> tuple:
    return tuple(int(x) for x in re.findall(r'\d+', wheel.split('-')[1]))


PINNABLE = {'pygments'}  # repair wheels used only when a task pins them (env/pins.json also pins starlette)


def combine_data(devsets: list[Path], dest: Path) -> Path:
    """One data folder for mixed runs: the competition's tasks and snapshots plus the dev-set shards'
    tasks, snapshots, manifests and wheels (symlinks). Public tasks keep their wheels/ folder."""
    for sub in ('snapshots', 'manifests', 'wheelstore'):
        (dest / sub).mkdir(parents=True, exist_ok=True)
    lines = [l for l in (DATA / 'tasks.jsonl').read_text().splitlines() if l.strip()]
    for snap in (DATA / 'snapshots').iterdir():
        target = dest / 'snapshots' / snap.name
        if not target.exists():
            target.symlink_to(snap)
    if not (dest / 'wheels').exists():
        (dest / 'wheels').symlink_to(DATA / 'wheels')
    for d in devsets:
        lines += [l for l in (d / 'tasks.jsonl').read_text().splitlines() if l.strip()]
        for sub in ('snapshots', 'manifests', 'wheelstore'):
            for f in (d / sub).iterdir():
                target = dest / sub / f.name
                if not target.exists():
                    target.symlink_to(f)
    (dest / 'tasks.jsonl').write_text('\n'.join(lines) + '\n')
    return dest


def find_input(slug: str) -> Path | None:
    """A dataset of ours under /kaggle/input; the mount path differs between Kaggle images."""
    for path in (Path('/kaggle/input/datasets/jarski') / slug, Path('/kaggle/input') / slug):
        if path.is_dir():
            return path
    root = Path('/kaggle/input')
    return next(iter(sorted(root.rglob(slug))), None) if root.exists() else None


def find_py313(repairs: Path) -> str:
    """The scorer's sandbox runs Python 3.13, but the wheelhouse's vLLM stack needs the
    Python 3.12 Kaggle image. Sandboxes then use the standalone CPython 3.13 shipped in the
    repair dataset as cpython-3.13*.tgz.bin (a .tar.gz renamed so Kaggle stores it as is: its
    attempt to unpack the archive made the dataset version fail)."""
    if sys.version_info[:2] == (3, 13):
        return sys.executable
    dest = Path('/tmp/py313')
    exe = dest / 'python' / 'bin' / 'python3.13'
    if not exe.exists():
        tarballs = sorted(repairs.glob('cpython-3.13*.tgz.bin')) + sorted(repairs.glob('cpython-3.13*.tar.gz'))
        if tarballs:
            import tarfile
            with tarfile.open(tarballs[0], mode='r:gz') as tf:
                tf.extractall(dest, filter='tar')
        else:
            found = next(p for p in repairs.rglob('python3.13') if p.parent.name == 'bin')
            shutil.copytree(found.parent.parent, dest / 'python', symlinks=True)
        for f in (dest / 'python' / 'bin').iterdir():
            f.chmod(0o755)
    subprocess.run([str(exe), '-c', 'import sys, pip; print(sys.version)'], check=True)
    return str(exe)


def build_isolated_env(group: str, repo: str, pin: dict, repairs: Path, root: Path, py313: str) -> Path:
    """site-packages for one task group, mirroring tools/devenv.py: the competition wheels
    (highest version of each), minus the repo under test, plus the repair wheels, with
    pinned versions where env/pins.json says so. `repairs` is a flat folder of wheels."""
    site = root / group
    if (site / '.ready').exists():
        return site
    best: dict[str, Path] = {}
    for w in [*(DATA / 'wheels').glob('*.whl'), *repairs.glob('*.whl')]:
        name = dist_name(w.name)
        if not py313_compatible(w.name) or name == repo or name in pin or (w.parent == repairs and name in PINNABLE):
            continue
        if name not in best or version_key(w.name) > version_key(best[name].name):
            best[name] = w
    for pkg, version in pin.items():
        best[pkg] = next(w for w in [*(DATA / 'wheels').glob('*.whl'), *repairs.glob('*.whl')]
                         if dist_name(w.name) == pkg and w.name.split('-')[1] == version)
    site.mkdir(parents=True, exist_ok=True)
    subprocess.run([py313, '-m', 'pip', 'install', '-q', '--no-deps', '--no-index',
                    '--target', str(site), *map(str, best.values())], check=True)
    (site / '.ready').write_text('ok\n')
    return site


WHEEL_CACHE = Path('/tmp/wheel_cache')
_WHEEL_LOCKS: dict[str, threading.Lock] = {}
_LOCKS_GUARD = threading.Lock()


def unpack_wheel(whl: Path, py313: str) -> Path:
    """Install one wheel into a folder of its own, once per session."""
    with _LOCKS_GUARD:
        lock = _WHEEL_LOCKS.setdefault(whl.name, threading.Lock())
    dest, done = WHEEL_CACHE / whl.name, WHEEL_CACHE / f'{whl.name}.ok'
    with lock:
        if not done.exists():
            shutil.rmtree(dest, ignore_errors=True)
            res = subprocess.run([py313, '-m', 'pip', 'install', '-q', '--no-deps', '--no-index', '--no-compile',
                                  '--target', str(dest), str(whl)], capture_output=True, text=True)
            if res.returncode != 0:
                raise RuntimeError(f'{whl.name}: {(res.stderr or res.stdout).strip()[-300:]}')
            done.write_text('ok\n')
    return dest


def build_manifest_env(tid: str, manifest: Path, store: Path, root: Path, py313: str) -> Path:
    """site-packages for one dev-set task: exactly the wheels its build recorded (tools/kaggle_devset.py).
    Each wheel is installed once and hard-linked into every task that lists it, which is much faster
    than a full install per task."""
    site = root / tid
    if (site / '.ready').exists():
        return site
    parts = [unpack_wheel(store / w, py313) for w in manifest.read_text().split() if w]
    shutil.rmtree(site, ignore_errors=True)
    site.mkdir(parents=True)
    for part in parts:
        subprocess.run(['cp', '-alf', f'{part}/.', str(site)], check=True)
    (site / '.ready').write_text('ok\n')
    return site


def patch_subprocess_sandbox(py313: str | None) -> None:
    """Make SubprocessManager venvs use Python 3.13 and see only the task's isolated site-packages."""
    import tempfile
    import uuid

    from swegemma.sandbox import SubprocessManager

    original_start = SubprocessManager.start

    def start(self):
        site = getattr(self, 'isolated_site', None)
        if site is None:
            return original_start(self)
        sandbox_id = uuid.uuid4().hex[:12]
        root = Path(tempfile.mkdtemp(prefix=f'swegemma_sandbox_{sandbox_id}_'))
        paths = {'root': root, 'workspace': root / 'workspace', 'tmp': root / 'tmp',
                 'wheels': root / 'wheels', 'venv': root / 'venv'}
        for key in ('workspace', 'tmp', 'wheels'):
            paths[key].mkdir(parents=True, exist_ok=True)
        py = py313 or sys.executable
        if subprocess.run([py, '-m', 'venv', str(paths['venv'])], capture_output=True).returncode != 0:
            shutil.rmtree(paths['venv'], ignore_errors=True)  # no ensurepip (Kaggle's default image)
            subprocess.run([py, '-m', 'venv', '--without-pip', str(paths['venv'])], check=True)
        ws = paths['workspace']
        for sp in paths['venv'].glob('lib/python*/site-packages'):
            (sp / '_isolated_env.pth').write_text(f'{site}\n{ws}\n{ws}/src\n', encoding='utf-8')
        for tool in ('pytest', 'py.test'):
            shim = paths['venv'] / 'bin' / tool
            shim.write_text('#!/bin/sh\nexec python3 -m pytest "$@"\n', encoding='utf-8')
            shim.chmod(0o755)
        # Console scripts of the isolated packages (pip --target puts them in <site>/bin, off PATH):
        # wrap them so they run under this venv's python, which sees the isolated site-packages.
        venv_python = paths['venv'] / 'bin' / 'python3'
        for script in sorted((Path(site) / 'bin').glob('*')) if (Path(site) / 'bin').is_dir() else []:
            wrapper = paths['venv'] / 'bin' / script.name
            if not wrapper.exists():
                wrapper.write_text(f'#!/bin/sh\nexec {venv_python} {script} "$@"\n', encoding='utf-8')
                wrapper.chmod(0o755)
        # Parallel runs stretch the time cap; kit helpers read this to report time in scorer minutes.
        (paths['venv'] / 'kit_time_scale').write_text(str(getattr(self, 'kit_time_scale', 1.0)), encoding='utf-8')
        with self._lock:
            self._sandboxes[sandbox_id] = paths
            if self._default_sandbox_id is None:
                self._default_sandbox_id = sandbox_id
        return sandbox_id

    SubprocessManager.start = start


def build_tools_site(folder: Path | None, py313: str) -> str | None:
    """site-packages holding the build backends (setuptools, hatchling, pdm-backend, poetry-core,
    flit-core, uv-build, setuptools-scm, hatch-vcs, ...) from the private dataset g4agent-build-wheels."""
    if folder is None or not folder.is_dir():
        return None
    site = Path('/tmp/isolated_envs/_build_tools')
    if not (site / '.ready').exists():
        site.mkdir(parents=True, exist_ok=True)
        subprocess.run([py313, '-m', 'pip', 'install', '-q', '--no-deps', '--no-index', '--target', str(site),
                        *map(str, sorted(folder.glob('*.whl')))], check=True)
        (site / '.ready').write_text('ok\n')
    return str(site)


def pip_error(text: str) -> str:
    """The informative part of a failed pip install: the build backend's last lines before
    "[end of output]", else the tail."""
    lines = [line.strip() for line in text.splitlines()]
    if '[end of output]' in lines:
        i = lines.index('[end of output]')
        return ' | '.join(line for line in lines[max(0, i - 4):i] if line)[-300:]
    return ' | '.join(line for line in lines[-3:] if line)[-300:]


def patch_editable_install(build_site: str | None) -> None:
    """The harness installs the repository under test with `pip install --no-index --no-build-isolation
    --no-deps -e /workspace` in its Docker container, but skips that in the subprocess sandbox. Dev-set
    tasks need it for package metadata, generated version files, console scripts and unusual source
    layouts, so run it there too, with the build backends on PYTHONPATH (no network, no isolation)."""
    import swegemma.harness.agent_runner as agent_runner
    import swegemma.harness.container_setup as container_setup
    import swegemma.harness.verification as verification

    original = container_setup.install_editable_package

    def install(docker, container_id):
        paths = getattr(docker, '_sandboxes', {}).get(container_id)
        if not paths or not getattr(docker, 'editable_install', False):
            return original(docker, container_id)
        label = Path(getattr(docker, 'isolated_site', '') or '?').name
        env = {k: v for k, v in os.environ.items() if k in ('PATH', 'LANG', 'LC_ALL')}
        env.update(HOME=str(paths['tmp']), TMPDIR=str(paths['tmp']), PYTHONPATH=build_site or '',
                   PIP_DISABLE_PIP_VERSION_CHECK='1', PYTHONNOUSERSITE='1')
        try:
            res = subprocess.run([str(paths['venv'] / 'bin' / 'python3'), '-m', 'pip', 'install', '-q', '--no-index',
                                  '--no-build-isolation', '--no-deps', '-e', str(paths['workspace'])],
                                 cwd=paths['workspace'], env=env, capture_output=True, text=True, timeout=300)
            if res.returncode:  # like the harness, carry on: the workspace stays importable from sys.path
                log(f'editable install failed for {label}: {pip_error(res.stderr or res.stdout)}')
        except (OSError, subprocess.SubprocessError) as e:
            log(f'editable install failed for {label}: {str(e)[-200:]}')

    for module in (container_setup, agent_runner, verification):
        module.install_editable_package = install


def bundle_model(bundle: Path) -> str:
    """The one model variant a bundle's agents declare."""
    names = {m for f in sorted(Path(bundle).rglob('*.y*ml')) if 'skills' not in f.parts
             for m in re.findall(r'^\s*model:\s*[\'"]?([\w.-]+)', f.read_text(), flags=re.M)}
    if len(names) != 1 or not names <= set(MODELS):
        raise SystemExit(f'{bundle}: expected one model of {sorted(MODELS)}, found {sorted(names)}')
    return names.pop()


def error_digest(text: str, limit: int = 6000) -> str:
    """The lines of a failed vLLM start that name the cause (the engine process logs it well above
    the API server's closing traceback, which is all a tail shows), then the end of the output."""
    keys = ('Error', 'ERROR', 'error:', 'Exception', 'out of memory', 'not supported', 'Unsupported')
    picked = list(dict.fromkeys(line for line in text.splitlines() if any(k in line for k in keys)))
    return '\n'.join(picked)[-(limit // 2):] + '\n...\n' + text[-(limit // 2):]


def bench_time_scale(summary: Path, workers: int, margin: float, fallback: float,
                     adapters: list[str] = ()) -> float:
    """The time scale that gives each of `workers` agents the scorer's minutes: kaggle_bench.py's decode
    slowdown at the nearest concurrency (no LoRA), times a margin. When the served bundle has an adapter
    the benchmark measured alone and in parallel (--adapter NAME=DIR --lora-levels 1 6), the slowdown is
    that adapter's own, since the scorer decodes with it too. The benchmark keeps every sequence
    decoding at once, so it overstates an agent run's slowdown: the 12B measured x2.10 at 6 but ran
    at x1.86 (Oct 12). A scale on the high side is safer: capsim.py can cut a run, not extend it."""
    try:
        rows = json.loads(summary.read_text())
        for name in adapters:
            lora = [s for s in rows if s.get('config') == name and s.get('model') == 'lora' and s.get('median_tps')]
            alone = [s['median_tps'] for s in lora if s['concurrency'] == 1]
            par = [s for s in lora if s['concurrency'] > 1]
            if alone and par:
                row = min(par, key=lambda s: abs(s['concurrency'] - workers))
                slowdown = round(sorted(alone)[len(alone) // 2] / row['median_tps'], 3)
                scale = round(max(1.0, slowdown * margin), 2)
                log(f'time scale {scale}: adapter {name} decodes x{slowdown} slower at {row["concurrency"]} '
                    f'sequences than alone in {summary}, times {margin}')
                return scale
        rows = [s for s in rows if s.get('config') == 'base' and s.get('slowdown')]
        row = min(rows, key=lambda s: abs(s['concurrency'] - workers))
        scale = round(max(1.0, row['slowdown'] * margin), 2)
        log(f'time scale {scale}: decode slowdown x{row["slowdown"]} at {row["concurrency"]} sequences '
            f'in {summary}, times {margin}')
        return scale
    except (OSError, ValueError, KeyError, TypeError) as e:
        log(f'time scale {fallback}: no benchmark result ({e!r})')
        return fallback


# vLLM 0.19.1 (the wheelhouse's) can't load the 12B: Gemma4ForCausalLM skips a checkpoint's audio and
# vision weights by name, but not the 12B's model.vision_embedder.*, and Gemma4Model.load_weights
# raises KeyError on them. The scorer serves the 12B (forum 748287), so it must differ; for our runs,
# skip those weights too (text-only serving never uses them). (file in the vllm package, old, new)
VLLM_PATCHES = {
    'gemma-4-12b-it-qat-w4a16-ct': [(
        'model_executor/models/gemma4.py',
        '            "embed_vision.",\n        ]',
        '            "embed_vision.",\n            "vision_embedder.",  # g4agent: the 12B checkpoint\n        ]',
    )],
}


def patch_vllm(model: str) -> None:
    import importlib.util
    spec = importlib.util.find_spec('vllm')
    if not spec or not spec.submodule_search_locations:
        return
    for rel, old, new in VLLM_PATCHES.get(model, []):
        path = Path(list(spec.submodule_search_locations)[0]) / rel
        text = path.read_text()
        if new in text:
            continue
        if old not in text:
            log(f'vLLM patch for {model}: pattern not in {path} (a newer vLLM?); not patched')
            continue
        path.write_text(text.replace(old, new, 1))
        log(f'patched {path} for {model}')


def start_vllm(bundle: Path, gpu_mem: float):
    from adk_submission import VllmConfig, VllmServer, discover_adapters
    from swegemma.config import ALLOWED_ADAPTER_EXTENSIONS

    patch_vllm(bundle_model(bundle))
    path, extra = MODELS[bundle_model(bundle)]
    adapters = discover_adapters(str(bundle), adapter_extensions=ALLOWED_ADAPTER_EXTENSIONS)
    cfg = VllmConfig(
        model=str(path), port=PORT, host='127.0.0.1', extra_args=list(extra),
        tool_call_parser='gemma4', reasoning_parser='gemma4',
        default_chat_template_kwargs={'enable_thinking': True},
        max_model_len=32768, dtype='bfloat16', gpu_memory_utilization=gpu_mem,
        enable_auto_tool_choice=True, enable_lora=True, max_loras=8, max_lora_rank=128,
        tensor_parallel_size=4, startup_timeout=20 * 60,
    )
    server = VllmServer(cfg, adapter_manifest=adapters)
    server.start()
    return server, adapters


class LlmLog:
    """Forward OpenAI-compatible requests to vLLM and log each exchange (--log-llm, PLAN.md W4).

    Runs as a thread in one worker process, which handles one task at a time: `task` names the
    file the next exchanges go to, <dir>/<task>.jsonl.gz, one JSON line per model call with the
    request body as the agent sent it (messages incl. reasoning, tools, sampling params) and vLLM's
    response body. The proxy also asks vLLM for token ids (return_token_ids) and moves them out of
    the response into the log (prompt_token_ids, token_ids), so SFT sequences can be cut from the
    exact tokens the model saw and wrote, without re-rendering the chat template."""

    def __init__(self, target: str, folder: Path):
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        import gzip
        import urllib.error
        import urllib.request

        root = target.rstrip('/')
        root = root[:-3] if root.endswith('/v1') else root
        self.folder, self.task, lock = folder, 'unknown', threading.Lock()
        folder.mkdir(parents=True, exist_ok=True)
        owner = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = 'HTTP/1.1'

            def log_message(self, *a):
                pass

            def _forward(self, body: bytes | None, strip_ids: bool = False):
                req = urllib.request.Request(root + self.path, data=body, method=self.command,
                                             headers={'Content-Type': 'application/json'})
                t0 = time.time()
                try:
                    with urllib.request.urlopen(req, timeout=1800) as r:
                        status, data = r.status, r.read()
                except urllib.error.HTTPError as e:
                    status, data = e.code, e.read()
                except Exception as e:  # noqa: BLE001 - report the failure to the client like a server error
                    status, data = 502, json.dumps({'error': f'{type(e).__name__}: {e}'}).encode()
                dt = time.time() - t0
                resp, ids = None, {}
                if strip_ids:  # log the token ids, return the response as the agent expects it
                    try:
                        resp = json.loads(data)
                    except ValueError:
                        resp = data.decode(errors='replace')
                    if isinstance(resp, dict):
                        ids['prompt_token_ids'] = resp.pop('prompt_token_ids', None)
                        ids['token_ids'] = [c.pop('token_ids', None) for c in resp.get('choices') or []]
                        data = json.dumps(resp).encode()
                return status, data, (resp, ids), dt

            def _reply(self, status: int, data: bytes):
                self.send_response(status)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                status, data, _, _ = self._forward(None)
                self._reply(status, data)

            def do_POST(self):
                task = owner.task  # the worker may move on to the next task once it has the reply
                body = self.rfile.read(int(self.headers.get('Content-Length') or 0))
                chat = self.path.endswith('/chat/completions')
                request = json.loads(body or b'{}') if chat else None
                if chat:
                    body = json.dumps({**request, 'return_token_ids': True}).encode()
                status, data, (resp, ids), dt = self._forward(body, strip_ids=chat)
                if chat:
                    row = {'t': round(time.time(), 2), 'seconds': round(dt, 2), 'status': status,
                           'request': request, 'response': resp, **ids}
                    with lock, gzip.open(owner.folder / f'{task}.jsonl.gz', 'at') as f:
                        f.write(json.dumps(row) + '\n')
                self._reply(status, data)

        self.server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f'http://127.0.0.1:{self.server.server_port}/v1'


def model_registry(bundle: Path, base_url: str):
    import litellm
    from adk_submission import ModelRegistry, discover_adapters
    from adk_submission.resolvers.generation import install_litellm_reasoning_patch
    from google.adk.models.lite_llm import LiteLlm
    from swegemma.config import ALLOWED_ADAPTER_EXTENSIONS

    litellm.drop_params = True
    install_litellm_reasoning_patch()
    reg = ModelRegistry()
    name = bundle_model(bundle)
    reg.register(name, LiteLlm(model=f'openai/{MODELS[name][0]}', api_base=base_url, api_key='EMPTY', num_retries=5))
    adapters = discover_adapters(str(bundle), adapter_extensions=ALLOWED_ADAPTER_EXTENSIONS)
    for name in (getattr(adapters, 'adapters', None) or {}):
        llm = LiteLlm(model=f'openai/{name}', api_base=base_url, api_key='EMPTY', num_retries=5)
        reg.register(name, llm)
        reg.register(f'adapter:{name}', llm)
    return reg, adapters


async def run_shard(args, shard: int, items: list[tuple[str, str]], base_url: str, sites: dict[str, str]) -> None:
    import yaml
    from google.adk.agents.context_cache_config import ContextCacheConfig
    from google.adk.apps._configs import EventsCompactionConfig
    from swegemma import evaluate as ev
    from swegemma.config import EvalConfig, build_submission_limits
    from swegemma.harness.verification import save_trace_artifact
    from adk_eval_core.tracing import SessionTrace
    from swegemma.models import TaskResult, load_tasks

    async def skip_verification(docker, config, task, snapshot_path, *, agent_patch='', agent_error=None,
                                trace=None, start_time=0.0, **_):
        path = save_trace_artifact(trace, config.results_dir, task.instance_id)
        return TaskResult(instance_id=task.instance_id, repo=task.repo, resolved=False, agent_patch=agent_patch,
                          test_output='', test_exit_code=-1, duration_seconds=time.perf_counter() - start_time,
                          error=agent_error, trace=trace, trace_json_path=path)

    verify_started = [0.0]
    if args.verify and not args.gold:  # grade each patch right after its run; time the agent phase alone
        original_verify = ev.verify_task

        async def timed_verification(*a, **kw):
            verify_started[0] = time.time()
            return await original_verify(*a, **kw)

        ev.verify_task = timed_verification
    elif not args.gold:
        ev.verify_task = skip_verification  # phase 2 runs later, in the repaired Docker environment
    patch_subprocess_sandbox(args.py313)
    if not args.no_editable_install:
        patch_editable_install(getattr(args, 'build_site', None))

    tasks = {t.instance_id: t for t in load_tasks(DATA / 'tasks.jsonl')}
    limits, constraints = build_submission_limits()
    given = {}
    if args.gold and args.patches:  # grade these patches instead of the reference ones (missing = empty)
        matches = (Path('/').glob(args.patches.lstrip('/')) if args.patches.startswith('/')
                   else Path('/kaggle/input').glob(args.patches))
        for f in sorted(matches):
            given[f.stem] = f.read_text()

    class GoldEvaluator(ev.Evaluator):
        async def _run_agent_sandbox(self, task, *a, **kw):
            tid = task.instance_id
            if args.empty:
                return '', None, SessionTrace()
            if args.patches:
                return given.get(tid, ''), None, SessionTrace()
            return tasks[tid].patch, None, SessionTrace()

    evaluators: dict[str, tuple] = {}
    llm_logs: dict[str, LlmLog] = {}

    def evaluator_for(arm: str):
        """One Evaluator per arm (bundle), writing to <out>/<arm>/shard_<k> (or <out>/shard_<k>)."""
        if arm not in evaluators:
            bundle = Path(dict(args.arms)[arm])
            raw = yaml.safe_load((bundle / 'eval_config.yaml').read_text())
            budget = raw.get('evaluation', raw)
            minutes = float(args.max_time_minutes or budget['max_time_minutes']) * args.time_scale
            out = (Path(args.out) / arm if arm else Path(args.out)) / f'shard_{shard}'
            out.mkdir(parents=True, exist_ok=True)
            url = base_url
            if base_url and args.log_llm:
                llm_logs[arm] = LlmLog(base_url, out / 'llm')
                url = llm_logs[arm].url
            models, adapters = model_registry(bundle, url) if url else ({}, None)
            config = EvalConfig(
                tasks_path=DATA / 'tasks.jsonl', snapshots_dir=DATA / 'snapshots', results_dir=out,
                submission_dir=bundle, models=models, sandbox='subprocess',
                timeout_seconds=int(budget['timeout_seconds']), max_time_minutes=minutes,
                max_tool_calls=int(budget['max_tool_calls']), max_turns=int(budget['max_turns']),
                limits=limits, generation_constraints=constraints, adapter_manifest=adapters,
                context_cache_config=ContextCacheConfig(min_tokens=2048, ttl_seconds=1800, cache_intervals=10),
                events_compaction_config=EventsCompactionConfig(
                    compaction_interval=5, overlap_size=2, token_threshold=14336, event_retention_size=5),
                graph_dir=str(DATA / 'graphs'), embeddings_dir=str(DATA / 'embeddings'),
                display_mode='quiet',
            )
            evaluator = GoldEvaluator(config) if args.gold else ev.Evaluator(config)
            evaluators[arm] = (evaluator, out, minutes, int(budget['max_tool_calls']))
        return evaluators[arm]

    deadline = time.time() + args.max_hours * 3600
    for i, (tid, arm) in enumerate(items, 1):
        if time.time() > deadline:
            log(f'shard {shard}: stopping before {tid}, past --max-hours')
            break
        task = tasks[tid]
        evaluator, out, minutes, tool_cap = evaluator_for(arm)
        if arm in llm_logs:
            llm_logs[arm].task = tid
        evaluator.sandbox.isolated_site = sites.get(tid)
        evaluator.sandbox.kit_time_scale = args.time_scale
        evaluator.sandbox.editable_install = bool(args.manifests and (Path(args.manifests) / f'{tid}.txt').exists())
        t0 = verify_started[0] = time.time()
        res = await evaluator.evaluate_task(task, task_index=i, total_tasks=len(items))
        agent_end = verify_started[0] if args.verify and verify_started[0] > t0 else time.time()
        graded = args.gold or args.verify
        row = {
            'instance_id': tid, 'shard': shard, 'wall_seconds': round(agent_end - t0, 1),
            'tool_calls': res.tool_calls, 'llm_calls': getattr(res, 'total_llm_calls', None),
            'patch_chars': len(res.agent_patch or ''), 'error': getattr(res, 'error_message', None),
            'time_cap_minutes': minutes, 'time_scale': args.time_scale, 'tool_cap': tool_cap,
            'resolved': res.resolved if graded else None,
        }
        with open(out / 'timing.jsonl', 'a') as f:
            f.write(json.dumps(row) + '\n')
        with open(out / 'task_results.jsonl', 'a') as f:
            f.write(json.dumps({'instance_id': tid, 'agent_patch': res.agent_patch or ''}) + '\n')
        if graded and res.test_output:
            (out / 'test_outputs').mkdir(exist_ok=True)
            (out / 'test_outputs' / f'{tid}.log').write_text(res.test_output)
        if res.agent_patch:
            (out / 'patches').mkdir(exist_ok=True)
            (out / 'patches' / f'{tid}.patch').write_text(res.agent_patch)
        log(f'shard {shard} [{i}/{len(items)}] {arm + " " if arm else ""}{tid}: {row["wall_seconds"]}s, '
            f'{row["tool_calls"]} tools, {row["llm_calls"]} llm, patch {row["patch_chars"]} chars'
            + (f', resolved={res.resolved}' if graded else ''))


def patch_budget_prompt(scale: float) -> None:
    """The harness's first message states the time allowance. Parallel runs enforce the cap times
    --time-scale; show the agent the scorer's minutes instead (until Oct 12 it saw e.g. 12.0 for 8)."""
    if scale == 1.0:
        return
    import copy
    import dataclasses
    import swegemma.harness.agent_runner as agent_runner
    original = agent_runner.build_agent_prompt

    def build_agent_prompt(task, config, *a, **kw):
        budget = getattr(config, 'budget', None)
        if budget is None or budget.time_minutes is None:
            return original(task, config, *a, **kw)
        minutes = round(budget.time_minutes / scale, 2)
        shown = copy.copy(config)
        object.__setattr__(shown, 'budget', dataclasses.replace(
            budget, time_minutes=int(minutes) if minutes.is_integer() else minutes))
        return original(task, shown, *a, **kw)

    agent_runner.build_agent_prompt = build_agent_prompt


def worker(args, shard: int, items: list[tuple[str, str]], base_url: str, sites: dict[str, str]) -> None:
    global DATA
    if args.data:
        DATA = args.data  # spawned workers re-import this module
    os.environ.update(ENV)
    patch_budget_prompt(args.time_scale)
    asyncio.run(run_shard(args, shard, items, base_url, sites))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--bundle', required=True)
    ap.add_argument('--arm', action='append', default=[], metavar='NAME=BUNDLE',
                    help='run several bundles against one vLLM server, each task once per arm (interleaved); '
                         'results go to <out>/<NAME>/. Replaces --bundle for the runs (vLLM uses the first arm).')
    ap.add_argument('--task-ids', required=True, help="file with one instance id per line, 'all', or 'devset' (tasks with a manifest)")
    ap.add_argument('--out', default='/kaggle/working/results')
    ap.add_argument('--workers', type=int, default=1, help='agents running at once against one vLLM server')
    ap.add_argument('--max-time-minutes', type=float, help='override the bundle time cap')
    ap.add_argument('--time-scale', type=float, default=1.0, help='multiply the time cap (for --workers > 1)')
    ap.add_argument('--time-scale-bench', type=Path, metavar='SUMMARY',
                    help="set --time-scale from a kaggle_bench.py summary.json run earlier in the session: the "
                         "decode slowdown at --workers sequences times --time-scale-margin (else --time-scale)")
    ap.add_argument('--time-scale-margin', type=float, default=1.0)
    ap.add_argument('--max-hours', type=float, default=10.5, help='stop starting tasks after this long')
    ap.add_argument('--gpu-mem', type=float, default=0.80, help='scorer uses 0.80')
    ap.add_argument('--isolated', action='store_true', help='per-group site-packages instead of Kaggle\'s')
    ap.add_argument('--repairs', default='/kaggle/input/datasets/jarski/g4agent-repair-wheels',
                    help='flat folder of repair wheels')
    ap.add_argument('--pins', default='pins.json')
    ap.add_argument('--skip-install', action='store_true')
    ap.add_argument('--gold', action='store_true',
                    help='no model: grade the reference patches in the (isolated) subprocess sandbox')
    ap.add_argument('--empty', action='store_true', help='with --gold: grade empty patches instead')
    ap.add_argument('--verify', action='store_true',
                    help='agent runs: grade each patch right after its run, in the same (isolated) sandbox as '
                         '--gold; needed for dev-set tasks, which Docker on the Mac cannot grade')
    ap.add_argument('--patches', help="with --gold: grade the .patch files matching this glob (under /kaggle/input, "
                    "or an absolute path) instead of the reference patches, e.g. '**/v1/shard_*/patches/*.patch'")
    ap.add_argument('--data', type=Path, help='competition data folder (default: the Kaggle mount)')
    ap.add_argument('--manifests', help='dev-set tasks: per-task wheel lists (with --isolated and --wheelstore)')
    ap.add_argument('--wheelstore', help='dev-set tasks: folder holding the wheels the manifests name')
    ap.add_argument('--no-editable-install', action='store_true',
                    help='dev-set tasks: skip the editable install, like the runs before Oct 12 (devab1)')
    ap.add_argument('--build-wheels', help='dev-set tasks: folder of build-backend wheels for the editable install '
                    '(default: the g4agent-build-wheels dataset under /kaggle/input)')
    ap.add_argument('--devsets', help="glob under /kaggle/input for built dev-set shards (folders holding "
                    "tasks.jsonl and manifests/); merged with the competition data into /tmp/combined")
    ap.add_argument('--arm-major', action='store_true',
                    help='run every task of the first arm, then of the next (data generation with repeated arms of one '
                         'bundle: each task once before any twice); default: each task in all arms, then the next')
    ap.add_argument('--log-llm', action='store_true',
                    help='log every model request and response to <out>/<arm>/shard_<k>/llm/<task>.jsonl.gz '
                         '(SFT data, PLAN.md W4)')
    ap.add_argument('--base-url', help='use this OpenAI-compatible endpoint instead of starting vLLM '
                    '(e.g. tools/mock_llm.py for a smoke test)')
    ap.add_argument('--build-workers', type=int, default=4, help='threads building the --isolated environments')
    ap.add_argument('--build-only', action='store_true',
                    help='build the --isolated environments, then exit; a later run with the same arguments reuses '
                         'them (a TPU session builds them while vLLM-TPU loads)')
    args = ap.parse_args()
    args.arms = [tuple(a.split('=', 1)) for a in args.arm] or [('', args.bundle)]
    if args.time_scale_bench:
        served = sorted(p.parent.name for p in Path(args.arms[0][1]).glob('adapters/*/adapter_config.json'))
        args.time_scale = bench_time_scale(args.time_scale_bench, args.workers, args.time_scale_margin,
                                           args.time_scale, served)
    global DATA
    if args.data:
        DATA = args.data
    if args.devsets:
        shards = sorted({p.parent for p in Path('/kaggle/input').glob(args.devsets + '/tasks.jsonl')})
        DATA = combine_data(shards, Path('/tmp/combined'))
        args.data, args.manifests, args.wheelstore = DATA, str(DATA / 'manifests'), str(DATA / 'wheelstore')
        log(f'combined data: {len(shards)} dev-set shards')

    os.environ.update(ENV)
    mem = {line.split(':')[0]: line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines()} \
        if Path('/proc/meminfo').exists() else {}
    log(f'machine: {os.cpu_count()} CPUs, {int(mem.get("MemTotal", 0)) / 1e6:.0f} GB memory, '
        f'{shutil.disk_usage("/tmp").free / 1e9:.0f} GB free in /tmp')
    if not args.skip_install:
        install_wheelhouse()
    log_versions()
    if args.task_ids in ('all', 'devset'):
        task_ids = [json.loads(line)['instance_id'] for line in (DATA / 'tasks.jsonl').read_text().splitlines() if line.strip()]
        if args.task_ids == 'devset':
            task_ids = [t for t in task_ids if args.manifests and (Path(args.manifests) / f'{t}.txt').exists()]
    else:
        task_ids = [line.split('#')[0].strip() for line in Path(args.task_ids).read_text().splitlines()]
        task_ids = [t for t in task_ids if t]
    if not Path(args.repairs).exists():  # Kaggle's mount layout differs between data source kinds
        found = sorted(Path('/kaggle/input').rglob('g4agent-repair-wheels')) if Path('/kaggle/input').exists() else []
        if found:
            args.repairs = str(found[0])

    if not args.gold and len({bundle_model(Path(b)) for _, b in args.arms}) > 1:
        raise SystemExit('all arms must use the same model: one vLLM server serves them')

    # vLLM takes ~7 min to load; build the sandbox environments meanwhile.
    t0 = time.time()
    vllm: dict = {}
    vllm_thread = None
    if not args.gold and not args.base_url and not args.build_only:
        def _start() -> None:
            try:
                vllm['server'], _ = start_vllm(Path(args.arms[0][1]), args.gpu_mem)
            except BaseException as e:  # noqa: BLE001 - reported after the join
                vllm['error'] = e
        vllm_thread = threading.Thread(target=_start, daemon=True)
        vllm_thread.start()

    sites: dict[str, str] = {}
    args.py313 = find_py313(Path(args.repairs)) if args.isolated else None
    build_wheels = Path(args.build_wheels) if args.build_wheels else find_input('g4agent-build-wheels')
    args.build_site = build_tools_site(build_wheels, args.py313) if args.isolated and args.manifests else None
    if args.isolated:
        pins = json.loads(Path(args.pins).read_text()) if Path(args.pins).exists() else {}
        repos = {json.loads(line)['instance_id']: json.loads(line)['repo'].split('/')[1].lower()
                 for line in (DATA / 'tasks.jsonl').read_text().splitlines() if line.strip()}
        manifests = Path(args.manifests) if args.manifests else None

        built = [0]
        built_lock = threading.Lock()

        def progress() -> None:
            with built_lock:
                built[0] += 1
                if built[0] % 25 == 0:
                    mem = {line.split(':')[0]: line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines()}
                    log(f'environments built: {built[0]}/{len(task_ids)}; {shutil.disk_usage("/tmp").free / 1e9:.0f} GB '
                        f'free in /tmp, {int(mem.get("MemAvailable", 0)) / 1e6:.0f} GB memory available')

        def build(tid: str) -> tuple[str, str | None]:
            try:
                if manifests and (manifests / f'{tid}.txt').exists():
                    site = build_manifest_env(tid, manifests / f'{tid}.txt', Path(args.wheelstore),
                                              Path('/tmp/isolated_envs'), args.py313)
                else:
                    pin = pins.get(tid, {})
                    group = repos[tid] + ''.join(f'-{k}{v}' for k, v in sorted(pin.items()))
                    site = build_isolated_env(group, repos[tid], pin, Path(args.repairs),
                                              Path('/tmp/isolated_envs'), args.py313)
                progress()
                return tid, str(site)
            except Exception as e:  # noqa: BLE001 - a task whose env can't be built is skipped
                log(f'environment for {tid} failed: {str(e)[-300:]}')
                return tid, None

        # Public tasks share group envs, so build one task per group first, then the rest in parallel.
        from concurrent.futures import ThreadPoolExecutor
        first_of_group: dict[str, str] = {}
        for tid in task_ids:
            if not (manifests and (manifests / f'{tid}.txt').exists()):
                key = repos[tid] + json.dumps(pins.get(tid, {}), sort_keys=True)
                first_of_group.setdefault(key, tid)
        with ThreadPoolExecutor(max_workers=args.build_workers) as pool:
            leaders = set(first_of_group.values())
            results = list(pool.map(build, [t for t in task_ids if t in leaders]))
            results += list(pool.map(build, [t for t in task_ids if t not in leaders]))
        sites = {tid: site for tid, site in results if site}
        task_ids = [t for t in task_ids if t in sites]
        log(f'isolated environments: {len(set(sites.values()))} for {len(sites)} tasks; '
            f'{shutil.disk_usage("/tmp").free / 1e9:.0f} GB free in /tmp')
    if args.build_only:
        log(f'built in {(time.time() - t0) / 60:.1f} min')
        return

    server = None
    if vllm_thread:
        vllm_thread.join()
        if 'server' not in vllm:
            text = str(vllm.get('error'))
            Path(args.out).mkdir(parents=True, exist_ok=True)
            (Path(args.out) / 'vllm_error.txt').write_text(text)
            raise SystemExit(f'vLLM failed to start:\n{error_digest(text)}')
        server = vllm['server']
        log(f'vLLM ready at {server.base_url} after {time.time() - t0:.0f}s')
    items = ([(tid, arm) for arm, _ in args.arms for tid in task_ids] if args.arm_major  # every task once first
             else [(tid, arm) for tid in task_ids for arm, _ in args.arms])
    shards = [items[k::args.workers] for k in range(args.workers)]
    ctx = mp.get_context('spawn')
    base_url = server.base_url if server else (args.base_url or '')
    procs = [ctx.Process(target=worker, args=(args, k, shards[k], base_url, sites)) for k in range(args.workers)]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    if server:
        server.stop()
    log(f'done in {(time.time() - t0) / 60:.1f} min')


if __name__ == '__main__':
    main()
