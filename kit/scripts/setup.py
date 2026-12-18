"""kit setup: install the helper scripts into <repo>/.git/kit (never part of the patch). Run once, no arguments.

ADK runs skill scripts after chdir into a temporary copy of the skill, and in Kaggle's subprocess
sandbox the repository is a temporary directory rather than /workspace, so the repository is searched
for (the approach of robust-edit's setup.py, Apache-2.0, plus the executor's command line).
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

HELPERS = ('loc.py', 'show.py', 'edit.py', 't.py', 'fin.py', 'kitstate.py')
EXCLUDE_MARKER = '# kit: scratch files stay out of the patch'
EXCLUDE_PATTERNS = ['/*.py', '/*.txt', '/*.log', '/*.json', '/*.sh', '/*.out', '/*.patch', '/*.diff',
                    '*.orig', '*.rej']

USAGE = """kit installed in .git/kit (outside the patch). Use these with run_command:
  python3 .git/kit/loc.py "<issue title> <identifiers, error text, key phrases>"   rank likely files and functions
  python3 .git/kit/show.py <file> [<name> | <A-B>]   outline of a file, one definition, or numbered lines
  python3 .git/kit/show.py <name>                   where a function or class is defined
  python3 .git/kit/edit.py <file> <<'EOF'           edit with SEARCH/REPLACE blocks (refuses edits that break syntax)
  <<<<<<< SEARCH
  <exact current lines>
  =======
  <new lines>
  >>>>>>> REPLACE
  EOF
  python3 .git/kit/t.py [<test file> ...] [-k <expr>]   run the existing tests related to your change
  python3 .git/kit/fin.py                              clean up and show the final diff before submit_patch
Each helper's output ends with a [time] line: minutes used of {cap}, and what to do next."""


def find_repo() -> Path | None:
    candidates = [Path('/workspace')]
    frame = sys._getframe()
    while frame is not None:  # ADK's skill wrapper keeps the original cwd in a local named _orig_cwd
        if '_orig_cwd' in frame.f_locals:
            candidates.append(Path(frame.f_locals['_orig_cwd']))
            break
        frame = frame.f_back
    try:  # the executor runs `python3 <work_dir>/.adk_exec_<id>.py`
        args = Path('/proc/self/cmdline').read_bytes().split(b'\0')
        candidates += [Path(a.decode()).parent for a in args if b'.adk_exec_' in a]
    except OSError:
        pass
    try:
        candidates.append(Path(os.readlink(f'/proc/{os.getppid()}/cwd')))
    except OSError:
        pass
    candidates += [Path(p) for p in os.environ.get('PYTHONPATH', '').split(os.pathsep) if p]
    candidates += [Path(os.environ[k]) for k in ('PWD', 'HOME') if os.environ.get(k)]
    return next((c for c in candidates if (c / '.git').is_dir()), None)


def main() -> None:
    repo = find_repo()
    if repo is None:
        print('kit: could not find the repository, nothing installed. Work with the normal tools.')
        return
    target = repo / '.git' / 'kit'
    target.mkdir(parents=True, exist_ok=True)
    for name in HELPERS:
        shutil.copyfile(Path('scripts') / name, target / name)
    sys.path.insert(0, str(target))
    import kitstate  # noqa: E402 - just copied
    kitstate.init(str(target / 'state.json'))
    exclude = repo / '.git' / 'info' / 'exclude'
    exclude.parent.mkdir(parents=True, exist_ok=True)
    current = exclude.read_text() if exclude.exists() else ''
    if EXCLUDE_MARKER not in current:
        exclude.write_text(current.rstrip('\n') + f'\n{EXCLUDE_MARKER}\n' + '\n'.join(EXCLUDE_PATTERNS) + '\n')
    print(USAGE.replace('{cap}', f'{kitstate.CAP_MINUTES:g}'))


if __name__ == '__main__':
    main()
