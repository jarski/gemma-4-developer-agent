#!/usr/bin/env python3
"""Train a LoRA, then generate training data, in one Kaggle TPU session (PLAN.md W4).

Kaggle runs one batch TPU session at a time, and in Oct 2026 a v5e-8 session can wait a day and a
half in the queue, while a LoRA on a few thousand sequences trains in a few of the session's 9 hours.
This joins a kernel written by tools/tpu_lora.py and one written by tools/tpu_gen.py into one script
kernel (or wraps just one of them, for its quota guard below). The training runs first; then, if at
least --min-gen-hours remain before --hours, the generator. Both take their deadlines from the session's start, which this script passes as SESSION_T0
(the container's start, so time spent mounting inputs counts): the trainer's max_hours as written, the
generator's budget replaced by --hours (SESSION_HOURS). At --hours this script stops whatever still
runs, so the session ends before Kaggle's 9-hour limit, with the adapters already written.

The weekly TPU quota (20 h, refreshed on Saturdays) is counted from about the container's start (tg1:
8.42 h for an 8.4-hour budget). A session that starts with less quota left than its budget, and would
use it up before the refresh, may be stopped without saving its outputs. So --quota-from-kaggle embeds
the quota left and its refresh time when the kernel is written (write it right before the push; no
other TPU session runs while it waits in the queue), and a session that would run out first shortens
its budget to the quota left, less --quota-margin. The trainer then stops in time to export.

  python tools/tpu_lora.py --write-kernel ~/gemma4-work/kaggle/g4agent-tpu-train --data jarski/g4agent-sft-gen1 \\
      --name l1 --rank 16 --epochs 2 --lr 1e-4 --max-hours 6
  python tools/tpu_gen.py agents/v4 --tasks env/tpugen1_tasks.txt --slug g4agent-tpugen1 ... -- ...
  python tools/tpu_session.py ~/gemma4-work/kaggle/g4agent-tpu-train ~/gemma4-work/kaggle/g4agent-tpugen1 \\
      --slug g4agent-tpu-tg1
  kaggle kernels push -p ~/gemma4-work/kaggle/g4agent-tpu-tg1
The outputs are the stages' own (adapters/ and train_log.* from training, tpu/ and gen/ from the
generator), plus session_log.txt. The Kaggle API downloads outputs one file at a time and answers 429
to too many requests, and gen/ holds a few files per agent run, so at the end gen/ is packed into
gen.tgz.bin (unpack with tar -xzf gen.tgz.bin -C <download folder>).
"""

from __future__ import annotations

import argparse
import ast
import base64
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

STAGES: list = []  # replaced by --write-kernel: [name, file name, base64 source] per stage, in order
SETTINGS: dict = {}  # replaced by --write-kernel
OUT = Path('/kaggle/working')
KAGGLE_LIMIT_HOURS = 9.0  # a TPU session's limit


def log(*a) -> None:
    msg = f'[{time.strftime("%H:%M:%S")}] ' + ' '.join(str(x) for x in a)
    print(msg, flush=True)
    with open(OUT / 'session_log.txt', 'a') as f:
        f.write(msg + '\n')


# ---------------------------------------------------------------- writing the kernel (local)

def embedded(src: str, name: str) -> dict:
    """A kernel's embedded settings dict (`NAME = {...}` or `NAME: dict = {...}`, perhaps with a comment)."""
    m = re.search(rf'^{name}(?:: dict)? = (\{{.*?\}})[ \t]*(?:#[^\n]*)?\n', src, re.M | re.S)
    return ast.literal_eval(m.group(1)) if m else {}


STAGE_FILES = {'tpu_lora.py': 'train', 'tpu_gen.py': 'gen'}


def write_kernel(args) -> None:
    stages, sources = [], {k: [] for k in ('dataset_sources', 'competition_sources', 'kernel_sources', 'model_sources')}
    folders = []
    for d in args.kernels:
        meta = json.loads((d / 'kernel-metadata.json').read_text())
        if meta.get('code_file') not in STAGE_FILES:
            sys.exit(f'{d}: not a kernel written by tools/tpu_lora.py or tools/tpu_gen.py')
        folders.append((STAGE_FILES[meta['code_file']], d))
    if [n for n, _ in folders] not in (['train', 'gen'], ['train'], ['gen']):
        sys.exit('give the training kernel, the generator kernel, or both in that order')
    for name, d in folders:
        meta = json.loads((d / 'kernel-metadata.json').read_text())
        src = (d / meta['code_file']).read_text()
        stages.append([name, meta['code_file'], base64.b64encode(src.encode()).decode()])
        for k, have in sources.items():
            have += [s for s in meta.get(k, []) if s not in have]
        if name == 'train':
            train_hours = embedded(src, 'CONFIG').get('max_hours')
            if len(folders) > 1 and (train_hours is None or train_hours > args.hours - args.min_gen_hours):
                print(f'note: training may run until {train_hours} h, which leaves the generator less than '
                      f'{args.min_gen_hours} h of the {args.hours} h; it is then skipped')
        elif not embedded(src, 'SETTINGS'):
            sys.exit(f'{d}: no embedded SETTINGS; write it with tools/tpu_gen.py first')
    if args.hours > KAGGLE_LIMIT_HOURS - 0.5:
        sys.exit(f'--hours {args.hours} leaves under 30 minutes before the {KAGGLE_LIMIT_HOURS} h limit for saving outputs')
    settings = {'hours': args.hours, 'min_gen_hours': args.min_gen_hours}
    if args.quota_from_kaggle:
        left, reset = kaggle_tpu_quota()
        settings['quota'] = {'hours': left, 'reset': reset, 'margin': args.quota_margin}
        when = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(reset - left * 3600))
        print(f'TPU quota left {left:.2f} h, refreshing {time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(reset))}: '
              + (f'a session starting before {when} gets {max(0.0, left - args.quota_margin):.2f} h instead of {args.hours} h'
                 if left - args.quota_margin < args.hours else f'enough for the {args.hours} h budget'))
    src = Path(__file__).read_text()
    src = src.replace('STAGES: list = []', f'STAGES: list = {stages!r}', 1)
    src = src.replace('SETTINGS: dict = {}', f'SETTINGS: dict = {settings!r}', 1)
    dest = args.out_root / args.slug
    dest.mkdir(parents=True, exist_ok=True)
    (dest / 'tpu_session.py').write_text(src)
    meta = {'id': f'{args.user}/{args.slug}', 'title': args.slug.replace('-', ' '), 'code_file': 'tpu_session.py',
            'language': 'python', 'kernel_type': 'script', 'is_private': True, 'enable_gpu': False,
            'enable_tpu': True, 'enable_internet': True, 'machine_shape': 'TpuV5E8', **sources}
    (dest / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2))
    size = (dest / 'tpu_session.py').stat().st_size
    print(f'wrote {dest} ({size / 1e3:.0f} kB, stages {[s[0] for s in stages]}, {settings})')
    if size > 900_000:
        sys.exit('the kernel is over 900 kB: the Kaggle API refuses files over about 1 MB')
    print(f'push with: kaggle kernels push -p {dest}')


def kaggle_tpu_quota() -> tuple[float, float]:
    """(hours left, refresh time as epoch seconds) of the account's TPU quota, from `kaggle quota`."""
    import calendar
    import shutil
    kaggle = shutil.which('kaggle') or str(Path.home() / '.local/bin/kaggle')
    out = subprocess.run([kaggle, 'quota'], capture_output=True, text=True, check=True).stdout
    row = next(ln.split() for ln in out.splitlines() if ln.split()[:1] == ['TPU'])  # TPU used remaining total refreshAt
    reset = calendar.timegm(time.strptime(row[4][:19], '%Y-%m-%dT%H:%M:%S'))  # UTC
    return float(row[2].rstrip('h')), float(reset)


# ---------------------------------------------------------------- running on the TPU VM

def budget(t0: float) -> float:
    """The session's hours from its container's start: --hours, or the quota left when the kernel was
    written (less a margin for saving the outputs) if that runs out before the quota refreshes."""
    hours, q = SETTINGS['hours'], SETTINGS.get('quota')
    if q and t0 + q['hours'] * 3600 < q['reset']:
        hours = min(hours, max(0.0, q['hours'] - q['margin']))
        log(f'the TPU quota left at the push, {q["hours"]:.2f} h, runs out before it refreshes at '
            f'{time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(q["reset"]))}: the session gets {hours:.2f} h')
    return hours


def container_start() -> float:
    """When the container started (its PID 1), or now if that can't be read or looks wrong."""
    now = time.time()
    try:
        btime = next(int(ln.split()[1]) for ln in open('/proc/stat') if ln.startswith('btime'))
        ticks = int(open('/proc/1/stat').read().rsplit(')', 1)[1].split()[19])
        start = btime + ticks / os.sysconf('SC_CLK_TCK')
    except Exception:  # noqa: BLE001 - not Linux, or no /proc
        return now
    return start if now - 2 * 3600 < start <= now else now


def stop_group(proc: subprocess.Popen, name: str) -> None:
    if proc.poll() is None:
        log(f'{name}: still running at the deadline; stopping it')
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=120)
        except (subprocess.TimeoutExpired, ProcessLookupError):
            pass
    try:
        os.killpg(proc.pid, signal.SIGKILL)  # whatever the stage left running, such as a server
    except ProcessLookupError:
        pass
    proc.wait()


def run_stage(name: str, path: Path, env: dict, deadline: float) -> int:
    log(f'{name}: start, {(deadline - time.time()) / 3600:.2f} h to the deadline')
    proc = subprocess.Popen([sys.executable, str(path)], cwd=path.parent, env=env, start_new_session=True)
    while proc.poll() is None and time.time() < deadline:
        time.sleep(10)
    stop_group(proc, name)
    log(f'{name}: exit code {proc.returncode}')
    return proc.returncode


def between_stages() -> None:
    """The trainer's JAX process held the TPU; make sure nothing of it is left before vLLM-TPU starts."""
    subprocess.run('pkill -9 -f "/tmp/[t]venv/bin/python"; sleep 5', shell=True)  # [t]: not this shell itself
    lock = Path('/tmp/libtpu_lockfile')
    if lock.exists():
        lock.unlink()
        log('removed /tmp/libtpu_lockfile')
    r = subprocess.run('ps -eo pid,etime,rss,args --sort=-rss | head -8; free -g | head -2; df -h /tmp | tail -1',
                       shell=True, capture_output=True, text=True)
    log(r.stdout.strip())


def pack_outputs() -> None:
    """gen/ as one archive (removed only once packed): its thousands of files would each be one API request."""
    gen = OUT / 'gen'
    if not gen.is_dir():
        return
    t = time.time()
    r = subprocess.run(f'tar -C {OUT} -czf {OUT}/gen.tgz.bin gen && tar -tzf {OUT}/gen.tgz.bin > /dev/null && rm -rf {gen}',
                       shell=True, capture_output=True, text=True)
    size = (OUT / 'gen.tgz.bin').stat().st_size / 1e6 if (OUT / 'gen.tgz.bin').exists() else 0
    log(f'packed gen/ into gen.tgz.bin ({size:.0f} MB) in {time.time() - t:.0f}s, exit {r.returncode} {r.stderr[-500:]}')


def run() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = container_start()
    hours = budget(t0)
    deadline = t0 + hours * 3600
    tpu_env = {k: v for k, v in os.environ.items() if any(w in k.upper() for w in ('TPU', 'XLA', 'JAX', 'PJRT'))}
    log('TPU environment:', json.dumps(tpu_env))
    # Each stage brings the libtpu its JAX needs in its own venv; the image's (for its own JAX) must not override it
    env = {k: v for k, v in os.environ.items() if k != 'TPU_LIBRARY_PATH'}
    env.update({'SESSION_T0': str(t0), 'SESSION_HOURS': str(hours)})
    log(f'session {json.dumps(SETTINGS)}, stages {[s[0] for s in STAGES]}; container started '
        f'{(time.time() - t0) / 60:.1f} min ago, deadline {time.strftime("%H:%M:%S", time.localtime(deadline))}')
    paths = []
    for name, fname, b64 in STAGES:
        d = Path('/tmp/stages') / name
        d.mkdir(parents=True, exist_ok=True)
        (d / fname).write_bytes(base64.b64decode(b64))
        paths.append(d / fname)
    for i, ((name, _, _), path) in enumerate(zip(STAGES, paths)):
        left = (deadline - time.time()) / 3600
        if i and left < SETTINGS['min_gen_hours']:
            log(f'{name}: skipped, only {left:.2f} h left')
            continue
        if i:
            between_stages()
        run_stage(name, path, env, deadline)
    subprocess.run('pkill -9 -f "[v]llm.entrypoints|[k]aggle_eval.py"', shell=True)
    pack_outputs()
    log('session done')


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('kernels', type=Path, nargs='*',
                    help='kernel folders: one written by tools/tpu_lora.py --write-kernel, one written by '
                         'tools/tpu_gen.py, or both in that order')
    ap.add_argument('--slug', default='g4agent-tpu-session')
    ap.add_argument('--user', default='jarski')
    ap.add_argument('--out-root', type=Path, default=Path.home() / 'gemma4-work' / 'kaggle')
    ap.add_argument('--hours', type=float, default=8.4, help="session budget from the container's start")
    ap.add_argument('--min-gen-hours', type=float, default=1.5, help='skip the generator with less time left')
    ap.add_argument('--quota-from-kaggle', action='store_true',
                    help="embed the TPU quota left (kaggle quota): a session that would use it up before it refreshes "
                         "gets that much time instead of --hours")
    ap.add_argument('--quota-margin', type=float, default=0.3, help='hours of quota kept for saving the outputs')
    args = ap.parse_args()
    if args.kernels:
        args.kernels = [k.expanduser() for k in args.kernels]
        write_kernel(args)
    else:
        run()


if __name__ == '__main__':
    main()
