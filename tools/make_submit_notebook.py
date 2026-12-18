#!/usr/bin/env python3
"""Write a Kaggle notebook that reproduces a checked submission.zip byte for byte.

The zip (built by tools/check_bundle.py) is embedded as base64, so the notebook needs no
dataset and runs on CPU with internet off. Push it, wait for the run, then submit it:
  ~/gemma4-work/venv/bin/python tools/make_submit_notebook.py ~/gemma4-work/submissions/v0.zip
  kaggle kernels push -p ~/gemma4-work/kaggle/g4agent-submit
  kaggle kernels status jarski/g4agent-submit
  kaggle competitions submit gemma-4-developer-agent -k jarski/g4agent-submit -v <version> -f submission.zip -m "<msg>"
The Kaggle API refuses notebooks over about 1 MB, so a zip with adapter weights goes through a private
dataset instead (--dataset SLUG): the zip is written to <out-root>/<SLUG>/<name>.zip.bin (renamed, or
Kaggle would unpack it) for `kaggle datasets create -p <that folder>` (or `datasets version`) before the
push, and the notebook copies it from /kaggle/input after checking its sha256.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import sys
from pathlib import Path

CELL = '''import base64, hashlib, zipfile
from pathlib import Path

ZIP_B64 = "{b64}"
EXPECTED_SHA256 = "{sha}"

data = base64.b64decode(ZIP_B64)
assert hashlib.sha256(data).hexdigest() == EXPECTED_SHA256
out = Path("/kaggle/working/submission.zip")
out.write_bytes(data)
with zipfile.ZipFile(out) as zf:
    names = zf.namelist()
    assert "agent.yaml" in names and zf.testzip() is None
print(f"{{out}}: {{len(data)}} bytes, sha256 {{EXPECTED_SHA256}}")
print("\\n".join(sorted(names)))
'''

CELL_DATASET = '''import hashlib, zipfile
from pathlib import Path

EXPECTED_SHA256 = "{sha}"
src = next(p for pat in ("*/{name}", "*/*/{name}", "*/*/*/{name}", "*/*/*/*/{name}")  # not into the competition data
           for p in Path("/kaggle/input").glob(pat))
data = src.read_bytes()
assert hashlib.sha256(data).hexdigest() == EXPECTED_SHA256, f"{{src}} is not the checked zip"
out = Path("/kaggle/working/submission.zip")
out.write_bytes(data)
with zipfile.ZipFile(out) as zf:
    names = zf.namelist()
    assert "agent.yaml" in names and zf.testzip() is None
print(f"{{out}}: {{len(data)}} bytes from {{src}}, sha256 {{EXPECTED_SHA256}}")
print("\\n".join(sorted(names)))
'''
EMBED_LIMIT = 900_000  # base64 characters; the API refuses notebooks over about 1 MB


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('zip', type=Path)
    ap.add_argument('--user', default='jarski')
    ap.add_argument('--slug', default='g4agent-submit')
    ap.add_argument('--out-root', type=Path, default=Path.home() / 'gemma4-work' / 'kaggle')
    ap.add_argument('--dataset', metavar='SLUG', help='pass the zip through this private dataset instead of embedding it')
    args = ap.parse_args()

    data = args.zip.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    out = args.out_root / args.slug
    out.mkdir(parents=True, exist_ok=True)
    b64 = base64.b64encode(data).decode()
    if args.dataset:
        name = f'{args.zip.stem}-{sha[:12]}.zip.bin'
        ds = args.out_root / args.dataset
        ds.mkdir(parents=True, exist_ok=True)
        for old in ds.glob('*.zip.bin'):
            old.unlink()
        (ds / name).write_bytes(data)
        (ds / 'dataset-metadata.json').write_text(json.dumps(
            {'title': args.dataset, 'id': f'{args.user}/{args.dataset}', 'licenses': [{'name': 'other'}]}, indent=2))
        source = CELL_DATASET.format(sha=sha, name=name)
        print(f'{ds}/{name}: upload it first (kaggle datasets create -p {ds}, or kaggle datasets version -p {ds} -m ...)')
    elif len(b64) > EMBED_LIMIT:
        sys.exit(f'{args.zip} is too large to embed ({len(b64)} base64 characters): pass --dataset SLUG')
    else:
        source = CELL.format(b64=b64, sha=sha)
    nb = {
        'cells': [{'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [],
                   'source': source.splitlines(keepends=True)}],
        'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}},
        'nbformat': 4, 'nbformat_minor': 5,
    }
    (out / 'submit.ipynb').write_text(json.dumps(nb, indent=1))
    meta = {
        'id': f'{args.user}/{args.slug}',
        'title': args.slug.replace('-', ' '),
        'code_file': 'submit.ipynb',
        'language': 'python',
        'kernel_type': 'notebook',
        'is_private': True,
        'enable_gpu': False,
        'enable_tpu': False,
        'enable_internet': False,
        'dataset_sources': [f'{args.user}/{args.dataset}'] if args.dataset else [],
        'competition_sources': ['gemma-4-developer-agent'],
        'kernel_sources': [],
        'model_sources': [],
    }
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2))
    print(f'{out}: {args.zip.name} sha256 {sha}')


if __name__ == '__main__':
    main()
