#!/usr/bin/env python3
"""Rank a repository's source files and functions against an issue (stdlib only).

Part of the kit skill (PLAN.md W2); kit/scripts/setup.py installs it as <repo>/.git/kit/loc.py.
It runs inside the agent sandbox: Python 3.13 standard library only, no network.

  python3 .git/kit/loc.py [-k 8] "query text: identifiers, error strings, phrases"

Scoring is BM25 over functions, classes and modules, with the name and path weighted
above the body, plus bonuses when an identifier from the query is defined in the unit
or a quoted string from the query appears in it verbatim.
"""

from __future__ import annotations

import argparse
import ast
import math
import os
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field

SKIP_DIRS = {
    '.git', '.hg', '.tox', '.nox', '.venv', 'venv', 'env', 'build', 'dist', 'node_modules',
    '__pycache__', 'site-packages', '.mypy_cache', '.pytest_cache', 'tests', 'test', 'testing',
}
STOP = set(
    'the a an and or of to in on for is are was were be been it this that with as by at from '
    'not no but if when then else so do does did can could should would will just also i we you '
    'they he she my our your their me us them there here what which who how why all any some '
    'into out up down over under than too very only same other such own more most both each few '
    'its has have had having get got use used using self cls none true false return def class '
    'import python version issue bug error expected actual behavior behaviour example code works '
    'work working like see following below above current currently would want need make '
    'case cases way new now one two first second line lines file files call called calling'.split()
)
IDENT_RE = re.compile(r'[A-Za-z_][A-Za-z0-9_]*')
CAMEL_RE = re.compile(r'[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+')
QUOTED_RE = re.compile(r'`([^`\n]{4,120})`|"([^"\n]{8,120})"|\'([^\'\n]{8,120})\'')
DOTTED_RE = re.compile(r'\b[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+\b')


def split_ident(tok: str) -> list[str]:
    parts = []
    for chunk in tok.split('_'):
        parts.extend(p.lower() for p in CAMEL_RE.findall(chunk))
    return parts


def terms(text: str) -> list[str]:
    out = []
    for tok in IDENT_RE.findall(text):
        low = tok.lower()
        subs = split_ident(tok)
        if len(subs) > 1 and low not in STOP:
            out.append(low)
        out.extend(s for s in subs if len(s) > 1 and s not in STOP)
    return out


def is_specific(tok: str) -> bool:
    """Identifiers worth an exact-match bonus: snake_case, camelCase or long and rare-looking."""
    if tok.lower() in STOP or len(tok) < 4:
        return False
    return '_' in tok.strip('_') or bool(re.search(r'[a-z][A-Z]', tok)) or tok[:1].isupper() or len(tok) >= 10


@dataclass
class Unit:
    path: str
    name: str
    line: int
    kind: str
    tf: Counter = field(default_factory=Counter)
    length: int = 0
    idents: set = field(default_factory=set)
    source: str = ''


def build_units(path: str, text: str) -> list[Unit]:
    lines = text.splitlines()
    path_terms = terms(path.replace('/', ' ').replace('.py', ''))
    units: list[Unit] = []

    def make(name: str, line: int, kind: str, seg: str) -> Unit:
        u = Unit(path, name, line, kind, source=seg)
        for t in terms(name):
            u.tf[t] += 3
        for t in path_terms:
            u.tf[t] += 1
        body = terms(seg)
        for t in body:
            u.tf[t] += 1
        u.length = len(body) + 3 * len(terms(name))
        u.idents = set(IDENT_RE.findall(seg))
        return u

    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return [make(os.path.basename(path), 1, 'module', text[:20000])]

    def seg_of(node) -> str:
        end = getattr(node, 'end_lineno', node.lineno)
        return '\n'.join(lines[node.lineno - 1:end])

    def visit(node, prefix: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                units.append(make(child.name, child.lineno, 'def', seg_of(child)))
                visit(child, prefix + child.name + '.')
            elif isinstance(child, ast.ClassDef):
                first_def = next(
                    (c.lineno for c in child.body if isinstance(c, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))),
                    getattr(child, 'end_lineno', child.lineno) + 1,
                )
                header = '\n'.join(lines[child.lineno - 1:first_def - 1])
                methods = ' '.join(
                    c.name for c in child.body if isinstance(c, (ast.FunctionDef, ast.AsyncFunctionDef))
                )
                units.append(make(child.name, child.lineno, 'class', header + '\n' + methods))
                visit(child, prefix + child.name + '.')

    visit(tree, '')
    top = [
        n for n in tree.body if not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    ]
    module_seg = '\n'.join(seg_of(n) for n in top)[:20000]
    units.append(make(os.path.basename(path), 1, 'module', module_seg))
    return units


def iter_repo(root: str):
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not d.startswith('.')]
        for fn in filenames:
            if fn.endswith('.py') and not fn.startswith('test_') and not fn.endswith('_test.py') and fn != 'conftest.py':
                full = os.path.join(dirpath, fn)
                try:
                    with open(full, encoding='utf-8', errors='replace') as f:
                        yield os.path.relpath(full, root), f.read()
                except OSError:
                    continue


def is_source_path(rel: str) -> bool:
    parts = rel.split('/')
    fn = parts[-1]
    return (
        fn.endswith('.py')
        and not fn.startswith('test_')
        and not fn.endswith('_test.py')
        and fn != 'conftest.py'
        and not any(p in SKIP_DIRS or p.startswith('.') for p in parts[:-1])
    )


BOILERPLATE_RE = re.compile(
    r'<!--.*?-->'                      # HTML comments of issue/PR templates
    r'|https?://\S+'                   # links
    r'|^\s*[-*]\s*\[[ xX]\].*$'          # checklist items
    r'|^\s*#+\s*(type of changes|checklist|description|pull request|related issues?)\s*$',
    re.S | re.M | re.I)


def clean_query(query: str) -> str:
    """Drop issue-template boilerplate (comments, links, checklists) that only adds noise words."""
    return BOILERPLATE_RE.sub(' ', query)


def rank(files: dict[str, str], query: str, k: int = 8, k1: float = 1.2, b: float = 0.75):
    """Return [(path, score, [(unit name, line, unit score), ...])] for the top-k files."""
    query = clean_query(query)
    units: list[Unit] = []
    for path, text in files.items():
        units.extend(build_units(path, text))
    if not units:
        return []
    n = len(units)
    df: Counter = Counter()
    for u in units:
        df.update(u.tf.keys())
    avg_len = sum(u.length for u in units) / n or 1.0

    q_terms = Counter(terms(query))
    q_idents = {t for t in IDENT_RE.findall(query) if is_specific(t)}
    quoted = [next(g for g in m.groups() if g) for m in QUOTED_RE.finditer(query)]
    quoted = [q.strip() for q in quoted if len(q.strip()) >= 4]
    dotted = {d for d in DOTTED_RE.findall(query) if not re.match(r'^\d', d)}
    dotted_paths = {d.replace('.', '/') for d in dotted}

    idf = {t: math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5)) for t in q_terms if df[t]}
    unit_scores: list[tuple[float, Unit]] = []
    for u in units:
        s = 0.0
        norm = k1 * (1 - b + b * u.length / avg_len)
        for t, qtf in q_terms.items():
            tf = u.tf.get(t)
            if tf:
                s += idf[t] * tf * (k1 + 1) / (tf + norm) * (1 + 0.2 * (qtf - 1))
        if u.name in q_idents:
            s += 8.0 if u.kind != 'module' else 3.0
        s += 1.5 * min(3, len(q_idents & u.idents))
        for q in quoted:
            if q in u.source:
                s += 6.0
        mod = u.path[:-3]
        if any(mod.endswith(dp) or dp.endswith(mod) for dp in dotted_paths):
            s += 4.0
        if s > 0:
            unit_scores.append((s, u))

    by_file: dict[str, list[tuple[float, Unit]]] = defaultdict(list)
    for s, u in unit_scores:
        by_file[u.path].append((s, u))
    ranked = []
    for path, lst in by_file.items():
        lst.sort(key=lambda x: -x[0])
        score = lst[0][0] + 0.25 * sum(s for s, _ in lst[1:3])
        ranked.append((path, score, [(u.name, u.line, round(s, 1)) for s, u in lst[:3]]))
    ranked.sort(key=lambda x: -x[1])
    return ranked[:k]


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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('query', nargs='+')
    ap.add_argument('--root', default=find_repo_root())
    ap.add_argument('-k', type=int, default=8)
    args = ap.parse_args()
    files = dict(iter_repo(args.root))
    for path, score, best in rank(files, ' '.join(args.query), args.k):
        where = ', '.join(f'{name}:{line}' for name, line, _ in best)
        print(f'{score:6.1f}  {path}  [{where}]')


if __name__ == '__main__':
    code = main()
    note = time_line(find_repo_root())
    if note:
        print(note)
    sys.exit(code)
