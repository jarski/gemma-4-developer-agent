#!/usr/bin/env python3
"""Run the existing tests related to your change, with compact output.

Part of the kit skill (PLAN.md W2), installed as <repo>/.git/kit/t.py. Standard library only.
  python3 .git/kit/t.py                       tests related to the files you changed (up to 3 test files)
  python3 .git/kit/t.py TEST_FILE... [-k EXPR] these test files or node ids (a source file: its related tests)
Prints the pytest summary and the first failure, trimmed. Stops after 120 s.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys

TIMEOUT = 120
MAX_OUT = 3500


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


def git(root: str, *args: str) -> str:
    res = subprocess.run(['git', '-c', 'safe.directory=*', *args], cwd=root, capture_output=True, text=True)
    return res.stdout


def is_test(rel: str) -> bool:
    parts = rel.split('/')
    name = parts[-1]
    return (name.startswith('test_') or name.endswith('_test.py') or name == 'conftest.py'
            or any(p in ('tests', 'test', 'testing') for p in parts[:-1]))


def changed_sources(root: str) -> list[str]:
    names = git(root, 'diff', '--name-only', 'HEAD').split() + git(root, 'ls-files', '--others', '--exclude-standard').split()
    return [n for n in dict.fromkeys(names) if n.endswith('.py') and not is_test(n)]


def test_files(root: str) -> list[str]:
    out = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if not d.startswith('.') and d not in ('node_modules', 'build', 'dist', 'venv')]
        for fn in filenames:
            if fn.endswith('.py') and (fn.startswith('test_') or fn.endswith('_test.py')):
                out.append(os.path.relpath(os.path.join(dirpath, fn), root))
    return sorted(out)


def changed_names(root: str, rel: str) -> set[str]:
    """Names of functions/classes whose bodies the diff touches (from hunk headers and +/- def lines)."""
    diff = git(root, 'diff', '-U0', 'HEAD', '--', rel)
    names = set(re.findall(r'^@@[^@]*@@\s*(?:async\s+)?(?:def|class)\s+(\w+)', diff, re.M))
    names |= set(re.findall(r'^[+-]\s*(?:async\s+)?(?:def|class)\s+(\w+)', diff, re.M))
    return {n for n in names if not n.startswith('__')}


def related_tests(root: str, sources: list[str]) -> list[str]:
    candidates = test_files(root)
    scores: dict[str, float] = {}
    for src in sources:
        mod = src[:-3].replace('/', '.')
        for prefix in ('src.', 'lib.'):
            if mod.startswith(prefix):
                mod = mod[len(prefix):]
        if mod.endswith('.__init__'):
            mod = mod[: -len('.__init__')]
        short = mod.rsplit('.', 1)[-1]
        names = changed_names(root, src)
        for t in candidates:
            base = os.path.basename(t)[:-3]
            score = 3.0 if short and short in base else 0.0
            try:
                text = open(os.path.join(root, t), encoding='utf-8', errors='replace').read()
            except OSError:
                continue
            if mod in text:
                score += 2
            score += min(3, sum(1 for n in names if re.search(rf'\b{re.escape(n)}\b', text)))
            if score:
                scores[t] = scores.get(t, 0) + score
    return [t for t, _ in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:3]]


def trim(output: str) -> str:
    lines = output.splitlines()
    summary = [l for l in lines if re.search(r'\b\d+ (passed|failed|error|errors|skipped)\b', l)][-1:]
    fail_start = next((i for i, l in enumerate(lines) if re.match(r'^_{3,} .* _{3,}$', l) or l.startswith('E   ')), None)
    body = lines[fail_start:fail_start + 60] if fail_start is not None else lines[-40:]
    text = '\n'.join(body + ([''] + summary if summary and summary[0] not in body else []))
    return text if len(text) <= MAX_OUT else text[:MAX_OUT // 2] + '\n...\n' + text[-MAX_OUT // 2:]


def time_line(root: str) -> str:
    """The kit's [time] note (kitstate.py), or nothing when it is unavailable."""
    try:
        import kitstate
        return kitstate.time_line(root)
    except Exception:  # noqa: BLE001 - the note is optional
        return ''


def main(argv: list[str]) -> int:
    if argv and argv[0] in ('-h', '--help'):
        print(__doc__.strip())
        return 0
    root = find_repo_root()
    targets = [a for a in argv if not a.startswith('-')]
    extra = []
    if '-k' in argv:
        i = argv.index('-k')
        extra = ['-k', argv[i + 1]] if i + 1 < len(argv) else []
        targets = [a for a in targets if a not in extra]
    sources_given = [t for t in targets if t.endswith('.py') and not is_test(t.split('::')[0])]
    if sources_given:  # a source file was passed: run the tests related to it instead
        targets = [t for t in targets if t not in sources_given] + related_tests(root, sources_given)
        if targets:
            print('related tests: ' + ' '.join(targets))
    if not targets:
        sources = changed_sources(root)
        if not sources:
            print('No changed source files yet; pass test files explicitly: t.py tests/test_x.py [-k name]')
            return 0
        targets = related_tests(root, sources)
        if not targets:
            print(f'No existing test file relates to {", ".join(sources)}. Check the fix with a short '
                  'script in /tmp instead (python3 /tmp/check.py).')
            return 0
        print('related tests: ' + ' '.join(targets))
    timeout = TIMEOUT
    try:  # keep a minute for fin.py and submit_patch
        import kitstate
        left = kitstate.seconds_left()
    except Exception:  # noqa: BLE001 - no time limit known
        left = None
    if left is not None:
        if left < 75:
            print('No time left for tests: run fin.py, then call submit_patch.')
            return 0
        timeout = min(TIMEOUT, int(left - 60))
    cmd = [sys.executable, '-m', 'pytest', '-x', '-q', '-p', 'no:cacheprovider', '--no-header', '-rfE', *targets, *extra]
    try:
        res = subprocess.run(cmd, cwd=root, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        print(f'pytest did not finish in {timeout} s; run a narrower selection with -k')
        return 0
    output = (res.stdout or '') + (res.stderr or '')
    if 'pytest is disabled' in output or 'No module named pytest' in output:
        print('pytest is not available here; check the fix with python3 -c "..." instead')
        return 0
    status = 'PASSED' if res.returncode == 0 else ('NO TESTS RAN' if res.returncode == 5 else 'FAILED')
    print(f'{status} (exit {res.returncode})')
    print(trim(output))
    return 0


if __name__ == '__main__':
    code = main(sys.argv[1:])
    note = time_line(find_repo_root())
    if note:
        print(note)
    sys.exit(code)
