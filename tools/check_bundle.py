#!/usr/bin/env python3
"""Pre-flight check for a submission bundle, optionally writing submission.zip.

Checks the archive rules, reads eval_config.yaml, and compiles the bundle with the
official adk-submission compiler against the real swegemma tool set, as the scorer does.
Run from the project root with the harness venv:
  ~/gemma4-work/venv/bin/python tools/check_bundle.py agents/v0 [--zip ~/gemma4-work/v0.zip]
Adapter weights stay out of the repo (agents/ syncs through Dropbox): --adapter NAME=DIR checks and
zips the bundle as if DIR's files were in its adapters/NAME/.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

import yaml
from adk_submission import ModelRegistry, compile_submission, discover_adapters
from google.adk.models.lite_llm import LiteLlm
from swegemma.config import (
    ALLOWED_ADAPTER_EXTENSIONS,
    ALLOWED_SUBMISSION_EXTENSIONS,
    MAX_SUBMISSION_SIZE_BYTES,
    build_submission_limits,
)
from swegemma.context import SwegemmaContext

# Allowed variants since Oct 11 (forum 748287); every agent in a bundle must use the same one.
MODELS = ('gemma-4-31b-it-qat-w4a16-ct', 'gemma-4-12b-it-qat-w4a16-ct', 'gemma-4-e4b-it-qat-w4a16-ct',
          'gemma-4-e2b-it-qat-w4a16-ct')
HIDDEN_TASKS = 120
OVERHEAD_MIN = 0.5  # setup + verification per task on the scorer
VLLM_STARTUP_MIN = 15


def fail(msg: str) -> None:
    sys.exit(f'FAIL: {msg}')


def check_files(bundle: Path) -> list[Path]:
    files, total = [], 0
    for p in sorted(bundle.rglob('*')):
        rel = p.relative_to(bundle)
        if p.is_symlink():
            fail(f'symlink: {rel}')
        if p.is_dir():
            continue
        if p.suffix.lower() not in ALLOWED_SUBMISSION_EXTENSIONS:
            fail(f'disallowed extension: {rel}')
        total += p.stat().st_size
        files.append(rel)
    if Path('agent.yaml') not in files:
        fail('agent.yaml is not at the bundle root')
    if total > MAX_SUBMISSION_SIZE_BYTES:
        fail(f'unpacked size {total} exceeds {MAX_SUBMISSION_SIZE_BYTES}')
    print(f'files: {len(files)}, {total / 1024:.1f} KiB unpacked')
    return files


def check_eval_config(bundle: Path) -> None:
    path = bundle / 'eval_config.yaml'
    if not path.exists():
        fail('eval_config.yaml missing (the scorer would use its defaults)')
    ev = yaml.safe_load(path.read_text())
    ev = ev.get('evaluation', ev)
    for key in ('max_time_minutes', 'max_tool_calls', 'max_turns', 'timeout_seconds'):
        if key not in ev:
            fail(f'eval_config.yaml lacks {key}')
    if int(ev['timeout_seconds']) < 240:
        print(f'WARN: timeout_seconds={ev["timeout_seconds"]} also caps the grader pytest run; use >= 240')
    cap = float(ev['max_time_minutes'])
    for kitstate in bundle.glob('skills/*/scripts/kitstate.py'):  # the kit's [time] notes count to its own cap
        m = re.search(r'^CAP_MINUTES = ([\d.]+)', kitstate.read_text(), flags=re.M)
        if m and float(m.group(1)) != cap:
            fail(f'{kitstate.relative_to(bundle)}: CAP_MINUTES = {m.group(1)}, but max_time_minutes is {cap:g}')
    worst_h = (VLLM_STARTUP_MIN + HIDDEN_TASKS * (cap + OVERHEAD_MIN)) / 60
    print(f'budget: {cap} min, {ev["max_tool_calls"]} tool calls, {ev["max_turns"]} turns, '
          f'timeout {ev["timeout_seconds"]} s; worst case if every task hits the cap: {worst_h:.1f} h')


def declared_models(bundle: Path) -> set[str]:
    """Every `model:` value in the bundle's YAML files (`!include` tags are skipped)."""
    class Loader(yaml.SafeLoader):
        pass
    Loader.add_multi_constructor('!', lambda loader, suffix, node: None)
    found: set[str] = set()

    def walk(node):
        if isinstance(node, dict):
            for k, v in node.items():
                if k == 'model' and isinstance(v, str):
                    found.add(v)
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    for p in bundle.rglob('*.y*ml'):
        walk(yaml.load(p.read_text(), Loader=Loader))
    return found


def compile_bundle(bundle: Path) -> None:
    declared = declared_models(bundle)
    if len(declared) != 1 or not declared <= set(MODELS):
        fail(f'declared models {sorted(declared)} must all be one of {", ".join(MODELS)}')
    model = next(iter(declared))
    adapters = discover_adapters(str(bundle), adapter_extensions=ALLOWED_ADAPTER_EXTENSIONS)
    names = list(getattr(adapters, 'adapters', {}) or {})
    print(f'adapters: {names or "none"}')

    models = ModelRegistry()
    for alias in [model, *names, *(f'adapter:{n}' for n in names)]:
        models.register(alias, LiteLlm(model=f'openai/{alias}', api_base='http://127.0.0.1:9/v1', api_key='EMPTY'))
    context = SwegemmaContext(
        docker_manager=None, container_id='', problem_statement='', hints_text='',
        task=None, repo='', graph_dir='data/graphs', embeddings_dir='data/embeddings',
    )
    limits, constraints = build_submission_limits()
    agent = compile_submission(
        submission_dir=bundle,
        tool_registry=context.create_tools(),
        model_registry=models,
        limits=limits,
        generation_constraints=constraints,
        adapter_manifest=adapters,
    )

    def show(a, depth=0):
        tools = [getattr(t, 'name', None) or getattr(t, '__name__', type(t).__name__) for t in getattr(a, 'tools', []) or []]
        print(f'{"  " * depth}- {a.name} ({type(a).__name__}) tools={tools}')
        for sub in getattr(a, 'sub_agents', []) or []:
            show(sub, depth + 1)

    print('compiled agent tree:')
    show(agent)


def write_zip(bundle: Path, files: list[Path], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in files:
            info = zipfile.ZipInfo(rel.as_posix(), date_time=(2026, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(info, (bundle / rel).read_bytes())
    print(f'wrote {out} sha256={hashlib.sha256(out.read_bytes()).hexdigest()[:16]}')


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('bundle', type=Path)
    ap.add_argument('--zip', type=Path, help='also write the archive here')
    ap.add_argument('--adapter', action='append', default=[], metavar='NAME=DIR',
                    help="add DIR's files to the bundle as adapters/NAME/ (repeatable)")
    args = ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        bundle = args.bundle
        if args.adapter:
            bundle = Path(tmp) / args.bundle.name
            shutil.copytree(args.bundle, bundle, ignore=shutil.ignore_patterns('.DS_Store', '__pycache__'))
            for spec in args.adapter:
                name, src = spec.split('=', 1)
                if not (Path(src) / 'adapter_config.json').is_file():
                    fail(f'{src} has no adapter_config.json')
                shutil.copytree(src, bundle / 'adapters' / name, ignore=shutil.ignore_patterns('.DS_Store'))
        files = check_files(bundle)
        check_eval_config(bundle)
        compile_bundle(bundle)
        if args.zip:
            write_zip(bundle, files, args.zip)
    print('OK')


if __name__ == '__main__':
    main()
