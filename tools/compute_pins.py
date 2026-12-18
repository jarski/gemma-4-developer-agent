#!/usr/bin/env python3
"""Pin starlette per fastapi task to the newest wheelhouse version the snapshot allows.

The wheelhouse ships ~60 starlette versions, but the harness always installs the newest
(1.x), which older fastapi snapshots can't import (Router(on_startup=...) is gone).
Reads each fastapi snapshot's dependency spec (PEP 621 or flit metadata) and merges
{"starlette": "<version>"} into env/pins.json, keeping the other pins.
  ~/gemma4-work/venv/bin/python -I tools/compute_pins.py
"""

from __future__ import annotations

import json
import re
import tarfile
import tomllib
from pathlib import Path

from packaging.specifiers import SpecifierSet
from packaging.version import Version

ROOT = Path(__file__).resolve().parent.parent


def starlette_spec(snapshot: Path) -> str | None:
    with tarfile.open(snapshot, 'r:gz') as tf:
        for name in ('./pyproject.toml', 'pyproject.toml'):
            try:
                f = tf.extractfile(name)
            except KeyError:
                continue
            if f is None:
                continue
            data = tomllib.loads(f.read().decode())
            deps = list(data.get('project', {}).get('dependencies', []))
            deps += data.get('tool', {}).get('flit', {}).get('metadata', {}).get('requires', [])
            for dep in deps:
                m = re.match(r'\s*starlette\s*(\[[^\]]*\])?\s*([^;]*)', dep)
                if m:
                    return m.group(2).replace(' ', '')
    return None


def main() -> None:
    versions = sorted(
        {Version(w.name.split('-')[1]) for w in (ROOT / 'data' / 'wheels').glob('starlette-*.whl')}
    )
    pins_path = ROOT / 'env' / 'pins.json'
    pins = json.loads(pins_path.read_text()) if pins_path.exists() else {}
    tasks = [json.loads(line) for line in (ROOT / 'data' / 'tasks.jsonl').read_text().splitlines() if line.strip()]
    for t in tasks:
        if t['repo'] != 'fastapi/fastapi':
            continue
        spec = starlette_spec(ROOT / 'data' / 'snapshots' / f"{t['instance_id']}.tgz")
        if not spec:
            print(f"{t['instance_id']}: no starlette requirement found")
            continue
        ok = [v for v in versions if v in SpecifierSet(spec)]
        if not ok:
            print(f"{t['instance_id']}: no wheel satisfies starlette{spec}")
            continue
        pins.setdefault(t['instance_id'], {})['starlette'] = str(ok[-1])
        print(f"{t['instance_id']}: starlette{spec} -> {ok[-1]}")
    pins_path.write_text(json.dumps(dict(sorted(pins.items())), indent=2) + '\n')


if __name__ == '__main__':
    main()
