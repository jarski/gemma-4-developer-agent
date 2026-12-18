#!/usr/bin/env python3
"""Clean up before submit_patch and show what will be graded.

Part of the kit skill (PLAN.md W2), installed as <repo>/.git/kit/fin.py. Standard library only.
  python3 .git/kit/fin.py
- restores edited test and runner-config files (the grader discards those edits anyway),
- deletes scratch files left in the repository root and *.orig / *.rej files,
- compile-checks every changed Python file,
- prints `git diff --stat`, or warns when the diff is empty.
"""

from __future__ import annotations

import os
import subprocess
import sys

CONFIG_FILES = {'conftest.py', 'pytest.ini', 'tox.ini', 'setup.cfg', 'pyproject.toml', '.pytest.ini',
                'sitecustomize.py', 'usercustomize.py'}
SCRATCH_EXT = ('.py', '.txt', '.log', '.json', '.sh', '.out', '.patch', '.diff', '.orig', '.rej', '.md')


def find_repo_root() -> str:
    """The repository root: <repo> when installed as <repo>/.git/kit/<script>; otherwise (run through
    run_skill_script from a temporary copy of the skill) searched like kit/scripts/setup.py does."""
    here = os.path.dirname(os.path.abspath(__file__))
    if os.path.basename(here) == 'kit' and os.path.basename(os.path.dirname(here)) == '.git':
        return os.path.dirname(os.path.dirname(here))
    candidates = ['/workspace']
    frame = sys._getframe()
    while frame is not None:  # ADK's skill wrapper keeps the original cwd in a local named _orig_cwd
        if '_orig_cwd' in frame.f_locals:
            candidates.append(frame.f_locals['_orig_cwd'])
            break
        frame = frame.f_back
    try:  # the sandbox executor runs `python3 <work_dir>/.adk_exec_<id>.py`
        with open('/proc/self/cmdline', 'rb') as f:
            candidates += [os.path.dirname(a.decode()) for a in f.read().split(b'\0') if b'.adk_exec_' in a]
    except OSError:
        pass
    candidates += [p for p in os.environ.get('PYTHONPATH', '').split(os.pathsep) if p]
    candidates += [os.environ.get('PWD', ''), os.getcwd()]
    return next((c for c in candidates if c and os.path.isdir(os.path.join(c, '.git'))), os.getcwd())


def git(root: str, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(['git', '-c', 'safe.directory=*', *args], cwd=root, capture_output=True, text=True)


def is_protected(rel: str) -> bool:
    parts = rel.split('/')
    name = parts[-1]
    return (name in CONFIG_FILES or name.endswith('.pth') or name.startswith('test_') or name.endswith('_test.py')
            or any(p in ('tests', 'test', 'testing') for p in parts[:-1]))


def main() -> int:
    root = find_repo_root()
    modified = [l for l in git(root, 'diff', '--name-only', 'HEAD').stdout.splitlines() if l]
    untracked = [l for l in git(root, 'ls-files', '--others', '--exclude-standard').stdout.splitlines() if l]
    notes = []

    restore = [f for f in modified if is_protected(f)]
    if restore:
        git(root, 'checkout', 'HEAD', '--', *restore)
        notes.append(f'restored {len(restore)} test/config file(s): {", ".join(restore)}')

    scratch = [f for f in untracked
               if ('/' not in f and f.endswith(SCRATCH_EXT)) or f.endswith(('.orig', '.rej')) or is_protected(f)]
    for f in scratch:
        try:
            os.remove(os.path.join(root, f))
        except OSError:
            pass
    if scratch:
        notes.append(f'deleted {len(scratch)} scratch/test file(s): {", ".join(scratch)}')

    changed = [f for f in dict.fromkeys(modified + untracked) if f not in restore and f not in scratch]
    broken = []
    for f in changed:
        full = os.path.join(root, f)
        if f.endswith('.py') and os.path.isfile(full):
            try:
                with open(full, 'rb') as fh:
                    compile(fh.read(), f, 'exec', dont_inherit=True)
            except SyntaxError as e:
                broken.append(f'{f}:{e.lineno}: {e.msg}')
    for n in notes:
        print(n)
    if broken:
        print('SYNTAX ERROR, fix before submitting:\n  ' + '\n  '.join(broken))
    git(root, 'add', '-N', '.')
    stat = git(root, 'diff', '--stat', 'HEAD').stdout.strip()
    if not stat:
        print('EMPTY DIFF: nothing would be graded. Edit the source file that needs the fix.')
        return 0
    print(stat)
    if not broken:
        print('OK: call submit_patch now.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
