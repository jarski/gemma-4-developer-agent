"""Shared by the kit helpers: the time used since setup, in the scorer's minutes, and what to do next.

Part of the kit skill (PLAN.md W2), installed as <repo>/.git/kit/kitstate.py. Standard library only.
setup.py writes .git/kit/state.json once per task; the helpers end their output with time_line().
Kaggle A/B runs (tools/kaggle_eval.py) stretch the time cap for parallel workers and leave the factor
in $VIRTUAL_ENV/kit_time_scale; the scorer's sandbox has no such file, so the factor is 1 there.
"""

from __future__ import annotations

import json
import os
import subprocess
import time

CAP_MINUTES = 6.0  # max_time_minutes in the bundle's eval_config.yaml (tools/check_bundle.py checks)
EDIT_BY = CAP_MINUTES * 3.5 / 8    # minutes: no source edit by then gets a nudge
FINISH_AT = CAP_MINUTES * 6.5 / 8  # minutes: wrap up
STATE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'state.json')
TEST_PARTS = ('tests/', 'test/', 'testing/')
TEST_FILES = ('conftest.py', 'pytest.ini', 'tox.ini', 'setup.cfg', 'pyproject.toml')


def init(path: str) -> None:
    """Record the start time once per task (setup may run again after a nudge)."""
    if os.path.exists(path):
        return
    scale = 1.0
    venv = os.environ.get('VIRTUAL_ENV')
    if venv:
        try:
            with open(os.path.join(venv, 'kit_time_scale'), encoding='utf-8') as f:
                scale = float(f.read().strip())
        except (OSError, ValueError):
            pass
    with open(path, 'w', encoding='utf-8') as f:
        json.dump({'start': time.time(), 'scale': scale}, f)


def _state() -> dict | None:
    try:
        with open(STATE, encoding='utf-8') as f:
            st = json.load(f)
        return st if isinstance(st.get('start'), (int, float)) else None
    except (OSError, ValueError, AttributeError):
        return None


def minutes_used() -> float | None:
    st = _state()
    if st is None:
        return None
    return (time.time() - st['start']) / max(float(st.get('scale') or 1.0), 0.1) / 60


def seconds_left() -> float | None:
    """Wall-clock seconds until the time cap, in this run's clock (scaled on Kaggle A/B runs)."""
    st = _state()
    if st is None:
        return None
    return CAP_MINUTES * 60 * max(float(st.get('scale') or 1.0), 0.1) - (time.time() - st['start'])


def is_test(path: str) -> bool:
    base = os.path.basename(path)
    return (any(part in '/' + path for part in ('/' + p for p in TEST_PARTS)) or base.startswith('test_')
            or base.endswith('_test.py') or base in TEST_FILES)


def source_edited(root: str) -> bool:
    try:
        out = subprocess.run(['git', '-C', root, 'status', '--porcelain', '--untracked-files=all'],
                             capture_output=True, text=True, timeout=15).stdout
    except (OSError, subprocess.SubprocessError):
        return True  # unknown: no nudge
    paths = [line[3:].split(' -> ')[-1].strip('"') for line in out.splitlines() if len(line) > 3]
    return any(not is_test(p) for p in paths)


def time_line(root: str) -> str:
    used = minutes_used()
    if used is None:
        return ''
    head = f'[time] {used:.1f} of {CAP_MINUTES:g} min used'
    edited = source_edited(root)
    if used >= FINISH_AT:
        if edited:
            return head + ': finish now: run fin.py, then call submit_patch.'
        return head + ', no source edit yet: make your best edit now, then fin.py and submit_patch.'
    if used >= EDIT_BY and not edited:
        return head + ', no source edit yet: make your best edit now with edit.py.'
    return head + '.'
