#!/usr/bin/env python3
"""Show code compactly with line numbers: a file outline, one definition, or a line range.

Part of the kit skill (PLAN.md W2), installed as <repo>/.git/kit/show.py. Standard library only.
  python3 .git/kit/show.py FILE              outline: classes and functions with line ranges
  python3 .git/kit/show.py FILE NAME         the definition of NAME (function, class, Class.method)
  python3 .git/kit/show.py FILE 120-160      numbered lines 120..160
  python3 .git/kit/show.py NAME              where NAME is defined in the repository (and the definition if unique)
"""

from __future__ import annotations

import ast
import os
import re
import subprocess
import sys

MAX_LINES = 160
OUTPUT_BUDGET = 4300  # characters: the harness keeps the first 5,000 of a command's output, and the notes come last
MIN_RANGE = 30   # shorter ranges grow to the enclosing function (up to FUNC_MAX lines) or to this
FUNC_MAX = 80
SKIP_DIRS = {'.git', '.tox', '.nox', '.venv', 'venv', 'build', 'dist', 'node_modules', '__pycache__', 'site-packages'}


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


def time_line(root: str) -> str:
    """The kit's [time] note (kitstate.py), or nothing when it is unavailable."""
    try:
        import kitstate
        return kitstate.time_line(root)
    except Exception:  # noqa: BLE001 - the note is optional
        return ''


def fit(text: str, path: str) -> str:
    """Cut numbered code at a line boundary so the notes printed after it survive the harness's cut."""
    if len(text) <= OUTPUT_BUDGET:
        return text
    kept = text[:text.rfind('\n', 0, OUTPUT_BUDGET)]
    numbers = re.findall(r'^\s*(\d+)  ', kept, flags=re.M)
    rest = f'; the rest: show.py {path} {int(numbers[-1]) + 1}-{int(numbers[-1]) + 80}' if numbers else ''
    return f'{kept}\n... cut to fit the tool output limit{rest}'


def numbered(lines: list[str], a: int, b: int) -> str:
    a, b = max(1, a), min(len(lines), b)
    width = len(str(b))
    out = [f'{i:>{width}}  {lines[i - 1]}' for i in range(a, b + 1)]
    return '\n'.join(out)


def definitions(tree: ast.AST):
    """Yield (qualified name, node) for every class and function, methods as Class.method."""
    def walk(node, prefix):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                qual = prefix + child.name
                yield qual, child
                yield from walk(child, qual + '.')
    yield from walk(tree, '')


def start_line(node) -> int:
    return min([node.lineno] + [d.lineno for d in getattr(node, 'decorator_list', [])])


def widen(text: str, a: int, b: int) -> tuple[int, int]:
    """A short range grows to its enclosing function when that is short, else to MIN_RANGE lines.
    Saves the follow-up calls that page through the rest of a function."""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        tree = None
    best = None
    for _, node in definitions(tree) if tree is not None else []:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            lo, hi = start_line(node), node.end_lineno
            if lo <= a and hi >= b and hi - lo + 1 <= FUNC_MAX and (best is None or hi - lo < best[1] - best[0]):
                best = (lo, hi)
    if best:
        return best
    pad = (MIN_RANGE - (b - a + 1) + 1) // 2
    return max(1, a - pad), b + pad


def outline(path: str, text: str) -> str:
    try:
        tree = ast.parse(text)
    except SyntaxError as e:
        return f'{path}: syntax error at line {e.lineno}: {e.msg}'
    rows = []
    for qual, node in definitions(tree):
        depth = qual.count('.')
        kind = 'class' if isinstance(node, ast.ClassDef) else ('async def' if isinstance(node, ast.AsyncFunctionDef) else 'def')
        rows.append(f'{start_line(node):>5}-{node.end_lineno:<5} {"  " * depth}{kind} {node.name}')
    n = len(text.splitlines())
    head = f'{path}: {n} lines, {len(rows)} definitions'
    if len(rows) > 120:
        rows = rows[:120] + [f'... {len(rows) - 120} more']
    return '\n'.join([head, *rows])


def show_definition(path: str, text: str, name: str) -> str | None:
    try:
        tree = ast.parse(text)
    except SyntaxError as e:
        return f'{path}: syntax error at line {e.lineno}: {e.msg}'
    lines = text.splitlines()
    found = [(q, n) for q, n in definitions(tree) if q == name or q.endswith('.' + name) or n.name == name]
    exact = [(q, n) for q, n in found if q == name]
    found = exact or found
    if not found:
        return None
    out = []
    for qual, node in found[:3]:
        a, b = start_line(node), node.end_lineno
        out.append(f'{path}:{a}-{b}  {qual}')
        if b - a + 1 > MAX_LINES:
            out.append(numbered(lines, a, a + MAX_LINES - 1))
            out.append(f'... {b - a + 1 - MAX_LINES} more lines; use: show.py {path} {a + MAX_LINES}-{b}')
        else:
            out.append(numbered(lines, a, b))
    if len(found) > 3:
        out.append(f'... {len(found) - 3} more definitions named {name}')
    return '\n'.join(out)


def siblings(root: str, name: str, shown: set[tuple[str, int]]) -> str:
    """Other functions with the same name outside tests (sibling backends, subclasses, sync and async
    twins): a fix often has to be repeated there. Silent for dunders, short or very common names."""
    short = name.split('.')[-1]
    if short.startswith('__') or len(short) < 4:
        return ''
    pattern = rf'^[[:space:]]*(async[[:space:]]+)?def[[:space:]]+{re.escape(short)}([^A-Za-z0-9_]|$)'
    try:
        out = subprocess.run(['git', 'grep', '-n', '-E', pattern, '--', '*.py'], cwd=root,
                             capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return ''
    hits = []
    for line in out.splitlines():
        path, lineno = line.split(':', 2)[:2]
        if (path, int(lineno)) in shown or '/tests/' in '/' + path or '/test/' in '/' + path \
                or os.path.basename(path).startswith('test_') or path.endswith('_test.py'):
            continue
        hits.append(f'{path}:{lineno}')
    if not hits or len(hits) > 8:
        return ''
    return f'Other functions named {short}: {", ".join(hits)} (does the change apply there too?)'


def find_in_repo(root: str, name: str) -> list[tuple[str, int]]:
    short = name.split('.')[-1]
    pattern = re.compile(rf'^\s*(?:async\s+def|def|class)\s+{re.escape(short)}\b', re.M)
    hits = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS and not d.startswith('.'))
        for fn in sorted(filenames):
            if fn.endswith('.py'):
                full = os.path.join(dirpath, fn)
                try:
                    text = open(full, encoding='utf-8', errors='replace').read()
                except OSError:
                    continue
                for m in pattern.finditer(text):
                    hits.append((os.path.relpath(full, root), text.count('\n', 0, m.start()) + 1))
    return hits


def main(argv: list[str]) -> int:
    if not argv or argv[0] in ('-h', '--help'):
        print(__doc__.strip())
        return 0
    root = find_repo_root()
    target = argv[0]
    path = target if os.path.isabs(target) else os.path.join(root, target)
    if not os.path.isfile(path):
        if len(argv) == 1 and re.fullmatch(r'[A-Za-z_][\w.]*', target):
            hits = find_in_repo(root, target)
            if not hits:
                print(f'no def/class named {target.split(".")[-1]} in the repository')
                return 0
            tests = [h for h in hits if '/tests/' in '/' + h[0] or os.path.basename(h[0]).startswith('test_')]
            src = [h for h in hits if h not in tests]
            for rel, line in (src + tests)[:20]:
                print(f'{rel}:{line}')
            if '.' in target:  # Class.method: keep the files where the qualified name exists
                def has_qual(rel: str) -> bool:
                    try:
                        tree = ast.parse(open(os.path.join(root, rel), encoding='utf-8', errors='replace').read())
                    except SyntaxError:
                        return False
                    return any(q == target or q.endswith('.' + target) for q, _ in definitions(tree))
                src = [h for h in src if has_qual(h[0])]
            if len(src) == 1:
                rel = src[0][0]
                text = open(os.path.join(root, rel), encoding='utf-8', errors='replace').read()
                print(show_definition(rel, text, target) or '')
            return 0
        print(f'{target}: no such file (paths are relative to the repository root)')
        return 0
    rel = os.path.relpath(path, root)
    text = open(path, encoding='utf-8', errors='replace').read()
    lines = text.splitlines()
    if len(argv) == 1:
        print(fit(outline(rel, text) if path.endswith('.py') else numbered(lines, 1, MAX_LINES), rel))
        return 0
    spec = argv[1]
    m = re.fullmatch(r'(\d+)\s*[-:,]\s*(\d+)', spec) or re.fullmatch(r'(\d+)', spec)
    if m:
        a = int(m.group(1))
        b = int(m.group(2)) if m.lastindex == 2 else a + 40
        if b - a + 1 > 2 * MAX_LINES:
            b = a + 2 * MAX_LINES - 1
        if b - a + 1 < MIN_RANGE and path.endswith('.py'):
            a, b = widen(text, a, b)
        print(fit(f'{rel} ({len(lines)} lines)\n' + numbered(lines, a, b), rel))
        return 0
    result = show_definition(rel, text, spec)
    if result is None:
        names = sorted({q for q, _ in definitions(ast.parse(text))} if path.endswith('.py') else set())
        close = [n for n in names if spec.lower() in n.lower()][:10]
        print(f'{spec} is not defined in {rel}.' + (f' Similar: {", ".join(close)}' if close else ''))
        return 0
    print(fit(result, rel))
    shown = {(rel, n.lineno) for q, n in definitions(ast.parse(text))
             if (q == spec or q.endswith('.' + spec) or n.name == spec) and isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    if shown:
        note = siblings(root, spec, shown)
        if note:
            print(note)
    return 0


if __name__ == '__main__':
    code = main(sys.argv[1:])
    note = time_line(find_repo_root())
    if note:
        print(note)
    sys.exit(code)
