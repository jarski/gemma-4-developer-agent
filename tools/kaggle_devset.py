#!/usr/bin/env python3
"""Build unseen-repo dev tasks in the harness format on a Kaggle CPU notebook (PLAN.md W1.4).

Input: SWE-rebench rows (instance_id, repo, base_commit, patch, test_patch, problem_statement,
install_config, ...). Needs internet. For each task it:
  1. fetches the repo at base_commit (the last 50 commits of history, no later ones) and writes
     snapshots/<instance_id>.tgz with the working tree and .git at the archive root, like data/snapshots;
  2. creates a Python 3.13 venv, runs the task's install command there, freezes the result and
     saves every dependency as a wheel in wheelstore/ (pip download, else pip wheel), listing them in
     manifests/<instance_id>.txt;
  3. appends the task to tasks.jsonl in the harness's format (the public tasks.jsonl fields).
Failures are logged to build_log.jsonl and the task is skipped. The store is not named wheels/: the
harness copies a wheels/ folder next to tasks.jsonl into every sandbox.
  python kaggle_devset.py --tasks selected.jsonl --out /kaggle/working/devset [--shard k --num-shards n]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

PIP = ['-m', 'pip', '--disable-pip-version-check', '-q']


def sh(cmd, cwd=None, env=None, timeout=900, check=True) -> subprocess.CompletedProcess:
    res = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout,
                         shell=isinstance(cmd, str), executable='/bin/bash' if isinstance(cmd, str) else None)
    if check and res.returncode != 0:
        raise RuntimeError(f'{cmd if isinstance(cmd, str) else " ".join(cmd)} -> {res.returncode}: '
                           f'{(res.stderr or res.stdout)[-1500:]}')
    return res


def fetch_snapshot(repo: str, commit: str, work: Path) -> Path:
    d = work / 'repo'
    d.mkdir(parents=True)
    sh(['git', 'init', '-q', '-b', 'main'], cwd=d)
    sh(['git', 'remote', 'add', 'origin', f'https://github.com/{repo}.git'], cwd=d)
    sh(['git', 'fetch', '-q', '--depth', '50', 'origin', commit], cwd=d, timeout=1200)
    sh(['git', 'checkout', '-q', '-B', 'main', commit], cwd=d)
    sh(['git', 'remote', 'remove', 'origin'], cwd=d)
    sh('git reflog expire --expire=now --all && git gc -q --prune=now', cwd=d)
    return d


def install_commands(cfg: dict) -> list[str]:
    """The task's install steps, rewritten for a plain venv (uv venv / uv pip become pip)."""
    cmds = []
    for c in list(cfg.get('pre_install') or []):
        if not re.search(r'apt|conda|sudo|yum|brew', c):
            cmds.append(c)
    if cfg.get('packages') == 'requirements.txt':  # SWE-rebench installs these before the install command
        for req in cfg.get('reqs_path') or []:
            cmds.append(f'if [ -f {req!r} ]; then pip install -r {req!r}; fi')
    install = cfg.get('install') or 'pip install -e .'
    install = re.sub(r'pip install uv\s*&&\s*', '', install)
    install = re.sub(r'uv venv[^&]*&&\s*', '', install)
    install = install.replace('uv pip install', 'pip install').replace('uv sync', 'pip install -e .')
    cmds.append(install)
    if cfg.get('pip_packages'):
        cmds.append('pip install ' + ' '.join(f'"{p}"' for p in cfg['pip_packages']))
    cmds.append('pip install pytest')
    return cmds


def build_env(cfg: dict, repo_dir: Path, work: Path, wheels: Path) -> list[str]:
    venv = work / 'venv'
    if sh([sys.executable, '-m', 'venv', str(venv)], check=False).returncode != 0:
        # Kaggle's Python lacks ensurepip; virtualenv bundles its own pip
        shutil.rmtree(venv, ignore_errors=True)
        sh([sys.executable, '-m', 'pip', 'install', '-q', 'virtualenv'])
        sh([sys.executable, '-m', 'virtualenv', '-q', str(venv)])
    env = {**os.environ, 'VIRTUAL_ENV': str(venv), 'PATH': f'{venv}/bin:{os.environ["PATH"]}', 'PIP_NO_INPUT': '1'}
    for cmd in install_commands(cfg):
        sh(cmd, cwd=repo_dir, env=env, timeout=1800)
    freeze = sh([str(venv / 'bin' / 'python'), *PIP, 'freeze', '--exclude-editable', '--all'], env=env).stdout
    reqs = [l for l in freeze.splitlines() if l and not l.startswith(('-e ', '#')) and ' @ ' not in l
            and not re.match(r'(pip|setuptools|wheel)==', l)]
    req_file = work / 'requirements.txt'
    req_file.write_text('\n'.join(reqs) + '\n')
    before = set(os.listdir(wheels))
    got = sh([str(venv / 'bin' / 'python'), *PIP, 'download', '--no-deps', '--only-binary=:all:', '-d', str(wheels),
              '-r', str(req_file)], env=env, check=False, timeout=1800)
    if got.returncode != 0:  # some packages have no wheel: download what exists one by one, build the rest
        for req in reqs:
            r = sh([str(venv / 'bin' / 'python'), *PIP, 'download', '--no-deps', '--only-binary=:all:', '-d',
                    str(wheels), req], env=env, check=False)
            if r.returncode != 0:
                sh([str(venv / 'bin' / 'python'), *PIP, 'wheel', '--no-deps', '-w', str(wheels), req], env=env,
                   timeout=1800)
    def norm(name: str) -> str:
        return re.sub(r'[-_.]+', '_', name).lower()

    def same_version(a: str, b: str) -> bool:
        try:
            from pip._vendor.packaging.version import Version
            return Version(a) == Version(b)
        except Exception:  # noqa: BLE001 - unparsable versions compare as text
            return a == b

    pinned = {}
    for r in reqs:
        if '==' in r:
            name, version = r.split('==', 1)
            pinned[norm(name)] = version.split(';')[0].strip()
    store = [w for w in os.listdir(wheels) if w.endswith('.whl')]
    manifest, missing = [], []
    for name, version in sorted(pinned.items()):
        match = [w for w in store if norm(w.split('-')[0]) == name and same_version(w.split('-')[1], version)]
        if match:
            manifest.append(sorted(match)[0])
        else:
            missing.append(f'{name}=={version}')
    if missing:
        raise RuntimeError(f'no wheel for: {missing[:10]} (new this task: {len(set(store) - before)})')
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--tasks', required=True, type=Path)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--num-shards', type=int, default=1)
    ap.add_argument('--max-hours', type=float, default=11.0)
    args = ap.parse_args()

    rows = [json.loads(l) for l in args.tasks.read_text().splitlines() if l.strip()]
    rows = rows[args.shard::args.num_shards]
    out = args.out
    for sub in ('snapshots', 'wheelstore', 'manifests'):
        (out / sub).mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)['instance_id'] for l in (out / 'tasks.jsonl').read_text().splitlines()} \
        if (out / 'tasks.jsonl').exists() else set()
    deadline = time.time() + args.max_hours * 3600
    for i, row in enumerate(rows, 1):
        tid = row['instance_id']
        if tid in done:
            continue
        if time.time() > deadline:
            print('stopping: past --max-hours', flush=True)
            break
        t0 = time.time()
        work = Path(tempfile.mkdtemp(prefix='devset_'))
        status = {'instance_id': tid, 'repo': row['repo']}
        try:
            repo_dir = fetch_snapshot(row['repo'], row['base_commit'], work)
            snap = out / 'snapshots' / f'{tid}.tgz'
            sh(['tar', '-czf', str(snap), '-C', str(repo_dir), '.'])
            manifest = build_env(row['install_config'], repo_dir, work, out / 'wheelstore')
            (out / 'manifests' / f'{tid}.txt').write_text('\n'.join(manifest) + '\n')
            task = {k: row.get(k, '') for k in ('instance_id', 'repo', 'base_commit', 'patch', 'test_patch',
                                                 'problem_statement', 'hints_text', 'created_at')}
            with open(out / 'tasks.jsonl', 'a') as f:
                f.write(json.dumps(task) + '\n')
            status.update(ok=True, wheels=len(manifest), snapshot_mb=round(snap.stat().st_size / 1e6, 1))
        except Exception as e:  # noqa: BLE001 - log and move on
            status.update(ok=False, error=str(e)[-800:])
            (out / 'snapshots' / f'{tid}.tgz').unlink(missing_ok=True)
        finally:
            shutil.rmtree(work, ignore_errors=True)
        status['seconds'] = round(time.time() - t0)
        with open(out / 'build_log.jsonl', 'a') as f:
            f.write(json.dumps(status) + '\n')
        print(f'[{i}/{len(rows)}] {tid}: {"ok" if status.get("ok") else "FAILED"} in {status["seconds"]}s', flush=True)


if __name__ == '__main__':
    main()
