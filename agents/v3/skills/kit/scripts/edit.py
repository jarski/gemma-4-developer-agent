"""robust-edit: a forgiving file editor for agents, driven through run_command.

Vendored from https://www.kaggle.com/datasets/magicsword001/robust-edit (Apache-2.0, see
LICENSE-robust-edit.txt). Changed: installed as .git/kit/edit.py by kit/scripts/setup.py, with
its state in .git/kit instead of .git/agent.

Installed by scripts/setup.py as <repo>/.git/kit/edit.py (inside .git, so it never shows up in the patch).
The agent calls it with one run_command, passing the edit on stdin as a quoted heredoc:

    python3 .git/kit/edit.py path/to/file.py <<'EOF'
    <<<<<<< SEARCH
    exact lines currently in the file
    =======
    replacement lines
    >>>>>>> REPLACE
    EOF

Other modes:
    python3 .git/kit/edit.py FILE --lines 120-135 <<'EOF'   replace lines 120..135 with stdin
    python3 .git/kit/edit.py FILE --show 120-160             print numbered lines
    python3 .git/kit/edit.py FILE --create <<'EOF'           create a new file with stdin

Why it exists (swegemma harness, wheelhouse 2026-09-30):
  * Every tool result reaches the model as one level of JSON, so code shows up with \\n and \\".
    Smaller models copy these escapes into edit_file's old_string (often a backslash plus a real line
    break), which edit_file's unescape fallback does not undo.
  * Gemma 4 sometimes closes a string argument with a backtick, which drops edit_file's other
    arguments. Tools with a single string argument (run_command) are not affected in practice.
  * After a failed edit the model tends to repeat the identical call many times.
This tool takes the whole edit through run_command's single string, repairs the common mistakes
deterministically, never writes a Python file that no longer compiles, and on failure answers with
new information (the closest lines in the file, with line numbers) instead of the same error.

Standard library only. Python 3.8+.
"""
from __future__ import annotations

import difflib
import hashlib
import json
import re
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]  # <repo>/.git/kit/edit.py
STATE_DIR = REPO / ".git" / "kit"
LOG = STATE_DIR / "log.jsonl"
FAILURES = STATE_DIR / "failures.json"

SEARCH_RE = re.compile(r"^\s*<{5,}\s*(SEARCH|OLD|ORIGINAL|FIND)?\s*$", re.I)
DIVIDER_RE = re.compile(r"^\s*={5,}\s*$")
REPLACE_RE = re.compile(r"^\s*>{5,}\s*(REPLACE|NEW|UPDATED)?\s*$", re.I)
FENCE_RE = re.compile(r"^\s*```[\w+-]*\s*$")
TERMINATORS = {"EOF", "'EOF'", '"EOF"', "END", "PATCH", "EDIT"}
MAX_DIFF_LINES = 40


# ----------------------------------------------------------------------------- output helpers

class EditError(Exception):
    pass


def numbered(lines: list[str], start: int, end: int, mark: tuple[int, int] | None = None) -> str:
    """Lines start..end (1-based, inclusive) with line numbers; '>' marks lines in `mark`."""
    start, end = max(1, start), min(len(lines), end)
    out = []
    for i in range(start, end + 1):
        flag = ">" if mark and mark[0] <= i <= mark[1] else " "
        out.append(f"{flag}{i:5d}| {lines[i - 1]}")
    return "\n".join(out)


def short_diff(before: str, after: str, rel: str) -> str:
    diff = list(difflib.unified_diff(before.splitlines(), after.splitlines(), f"a/{rel}", f"b/{rel}",
                                     lineterm="", n=2))
    if len(diff) > MAX_DIFF_LINES:
        diff = diff[:MAX_DIFF_LINES] + [f"... ({len(diff) - MAX_DIFF_LINES} more diff lines)"]
    return "\n".join(diff)


def log(entry: dict) -> None:
    try:
        STATE_DIR.mkdir(parents=True, exist_ok=True)
        with LOG.open("a") as f:
            f.write(json.dumps({"time": round(time.time(), 1), **entry}) + "\n")
    except OSError:
        pass


# ----------------------------------------------------------------------------- input cleanup

def clean_stdin(text: str) -> str:
    """Remove wrappers the model sometimes adds around the edit: CRLF, markdown fences, stray EOF lines."""
    text = text.replace("\r\n", "\n")
    lines = text.split("\n")
    while lines and not lines[-1].strip():
        lines.pop()
    while lines and lines[-1].strip() in TERMINATORS:  # heredoc terminator that ended up inside
        lines.pop()
    if lines and FENCE_RE.match(lines[0]) and lines[-1].strip() == "```":
        lines = lines[1:-1]
    return "\n".join(lines)


def parse_blocks(text: str) -> list[tuple[str, str]]:
    """SEARCH/REPLACE blocks -> [(search, replace)]. Tolerates stray EOF / fence lines before markers."""
    lines = text.split("\n")
    blocks, i = [], 0
    while i < len(lines):
        if not SEARCH_RE.match(lines[i]):
            i += 1
            continue
        i += 1
        search, replace, state = [], [], "search"
        while i < len(lines):
            line = lines[i]
            if state == "search" and DIVIDER_RE.match(line):
                state = "replace"
            elif state == "replace" and REPLACE_RE.match(line):
                break
            elif state == "search" and REPLACE_RE.match(line):
                raise EditError("found '>>>>>>> REPLACE' before '======='. Each block needs "
                                "<<<<<<< SEARCH, the old lines, =======, the new lines, >>>>>>> REPLACE.")
            else:
                (search if state == "search" else replace).append(line)
            i += 1
        else:
            if state == "search":
                raise EditError("a block has no '=======' line. The heredoc may have ended early: start it with "
                                "<<'EOF' and put EOF only on the very last line.")
            # missing '>>>>>>> REPLACE' at the very end: accept what we have
        blocks.append((strip_noise(search), strip_noise(replace)))
        i += 1
    if not blocks:
        raise EditError("no '<<<<<<< SEARCH' block found. Format:\n"
                        "<<<<<<< SEARCH\n<exact current lines>\n=======\n<new lines>\n>>>>>>> REPLACE")
    return blocks


def strip_noise(lines: list[str]) -> str:
    """Drop stray heredoc terminators and markdown fences at the edges of a block."""
    while lines and (lines[-1].strip() in TERMINATORS or FENCE_RE.match(lines[-1])):
        lines = lines[:-1]
    while lines and FENCE_RE.match(lines[0]):
        lines = lines[1:]
    return "\n".join(lines)


# ----------------------------------------------------------------------------- matching

JSON_ESCAPE = re.compile(r"""\\(u[0-9a-fA-F]{4}|[nt"'\\/])""")
JSON_ESCAPE_MAP = {"n": "\n", "t": "\t", '"': '"', "'": "'", "\\": "\\", "/": "/"}


def strip_line_backslashes(s: str) -> str:
    """A backslash before a real line break: the JSON '\\n' written as a backslash plus a line break."""
    s = re.sub(r"\\\n", "\n", s)
    return s[:-1] if s.endswith("\\") and not s.endswith("\\\\") else s


def unquote(s: str) -> str:
    return s.replace('\\"', '"').replace("\\'", "'")


def json_layer(s: str) -> str:
    """Undo one JSON string layer (\\n, \\t, \\", \\\\, \\uXXXX). Other backslashes (regex \\w etc.) stay."""
    return JSON_ESCAPE.sub(lambda m: chr(int(m.group(1)[1:], 16)) if m.group(1)[0] == "u"
                           else JSON_ESCAPE_MAP[m.group(1)], s)


# least to most invasive; the same transform is applied to SEARCH and REPLACE
TRANSFORMS = [
    ("exact", lambda s: s),
    ("unescaped line breaks", strip_line_backslashes),
    ("unescaped line breaks and quotes", lambda s: unquote(strip_line_backslashes(s))),
    ("unescaped JSON", lambda s: json_layer(strip_line_backslashes(s))),
    ("unescaped JSON twice", lambda s: json_layer(json_layer(strip_line_backslashes(s)))),
]


def find_unique(content_lines: list[str], search_lines: list[str], key) -> list[int]:
    target = [key(l) for l in search_lines]
    n = len(target)
    return [i for i in range(len(content_lines) - n + 1)
            if [key(l) for l in content_lines[i:i + n]] == target]


def reindent(replace: str, delta: str, remove: str) -> str:
    out = []
    for line in replace.split("\n"):
        if remove and line.startswith(remove):
            line = line[len(remove):]
        out.append(delta + line if line.strip() else line)
    return "\n".join(out)


def common_indent(lines: list[str]) -> str:
    indents = [re.match(r"[ \t]*", l).group(0) for l in lines if l.strip()]
    if not indents:
        return ""
    prefix = indents[0]
    for ind in indents[1:]:
        while not ind.startswith(prefix):
            prefix = prefix[:-1]
    return prefix


def apply_block(content: str, search: str, replace: str) -> tuple[str, str, tuple[int, int]]:
    """Return (new content, how it matched, (first line, last line) of the match)."""
    lines = content.split("\n")
    candidates_seen = 0
    for name, fn in TRANSFORMS:
        s, r = fn(search), fn(replace)
        if not s.strip():
            continue
        # 0. exact substring (also when SEARCH starts or ends in the middle of a line)
        count = content.count(s)
        if count == 1:
            start = content.index(s)
            first = content.count("\n", 0, start) + 1
            return content.replace(s, r, 1), name, (first, first + s.count("\n"))
        if count > 1:
            candidates_seen = max(candidates_seen, count)
            continue
        s_lines = s.split("\n")
        # 1. exact lines
        hits = find_unique(lines, s_lines, lambda l: l)
        how = name
        # 2. ignoring trailing whitespace
        if not hits:
            hits = find_unique(lines, s_lines, lambda l: l.rstrip())
            how = name + ", trailing whitespace"
        # 3. ignoring indentation (the replacement is re-indented by the same amount)
        indent_fix = None
        if not hits:
            hits = find_unique(lines, s_lines, lambda l: l.strip())
            how = name + ", indentation"
            if len(hits) == 1:
                found = common_indent(lines[hits[0]:hits[0] + len(s_lines)])
                given = common_indent(s_lines)
                indent_fix = (found, given)
        if len(hits) > 1:
            candidates_seen = max(candidates_seen, len(hits))
            continue
        if len(hits) == 1:
            i = hits[0]
            if indent_fix:
                r = reindent(r, indent_fix[0], indent_fix[1])
            new_lines = lines[:i] + (r.split("\n") if r else []) + lines[i + len(s_lines):]
            return "\n".join(new_lines), how, (i + 1, i + len(s_lines))
    if candidates_seen:
        raise EditError(f"the SEARCH lines match {candidates_seen} places. Add a few surrounding lines "
                        "so they match exactly one place.")
    raise EditError(no_match_message(lines, search))


def no_match_message(lines: list[str], search: str) -> str:
    """Show the closest region of the file so the next attempt can copy it exactly."""
    s_lines = [l for l in strip_line_backslashes(unquote(search)).split("\n")]
    n = max(1, len(s_lines))
    key = "\n".join(l.strip() for l in s_lines)
    stripped = [l.strip() for l in lines]
    # candidate windows: where any SEARCH line has a close match (character level), shifted to its offset
    starts = set()
    for off, line in enumerate(l.strip() for l in s_lines):
        if len(line) < 4:
            continue
        for hit in difflib.get_close_matches(line, stripped, n=5, cutoff=0.6):
            starts.update(i - off for i, l in enumerate(stripped) if l == hit)
    best, best_i = 0.0, 0
    for i in sorted(x for x in starts if 0 <= x <= max(0, len(lines) - n)):
        ratio = difflib.SequenceMatcher(None, key, "\n".join(stripped[i:i + n]), autojunk=False).ratio()
        if ratio > best:
            best, best_i = ratio, i
    msg = "the SEARCH lines were not found in the file."
    if best >= 0.5:
        msg += (f" The closest lines ({min(int(best * 100), 99)}% similar) are below. Copy them exactly (without "
                f"the line numbers), or replace by line numbers with --lines {best_i + 1}-{best_i + n}:\n"
                + numbered(lines, best_i - 1, best_i + n + 2, (best_i + 1, best_i + n)))
        # a near miss is usually one mangled character (a lost backtick or quote): point at it
        window = stripped[best_i:best_i + n] + [""] * n
        diffs = [(best_i + k + 1, window[k], s.strip()) for k, s in enumerate(s_lines) if s.strip() != window[k]]
        if best >= 0.85 and 0 < len(diffs) <= 3:
            msg += "\nThey differ in:\n" + "\n".join(f"  line {no}: file   {f}\n  line {no}: SEARCH {s}"
                                                     for no, f, s in diffs)
    else:
        msg += " Nothing similar either: check the path, or look at the file with --show."
    return msg


# ----------------------------------------------------------------------------- safety checks

def syntax_error(path: Path, text: str) -> str | None:
    if path.suffix != ".py":
        return None
    try:
        compile(text, str(path), "exec")
    except SyntaxError as e:
        lines = text.split("\n")
        where = numbered(lines, (e.lineno or 1) - 3, (e.lineno or 1) + 3, (e.lineno or 1, e.lineno or 1))
        return f"line {e.lineno}: {e.msg}\n{where}"
    return None


def repeat_count(key: str, failed: bool) -> int:
    """How many times this exact input has failed before (persisted in .git/kit)."""
    try:
        data = json.loads(FAILURES.read_text()) if FAILURES.exists() else {}
    except (OSError, ValueError):
        data = {}
    count = data.get(key, 0)
    if failed:
        data[key] = count + 1
        try:
            STATE_DIR.mkdir(parents=True, exist_ok=True)
            FAILURES.write_text(json.dumps(data))
        except OSError:
            pass
    return count


# ----------------------------------------------------------------------------- modes

def parse_range(spec: str, n_lines: int) -> tuple[int, int]:
    m = re.fullmatch(r"(\d+)(?:[-:,](\d+))?", spec.strip())
    if not m:
        raise EditError(f"bad line range {spec!r}; use e.g. 120-135")
    a = int(m.group(1))
    b = int(m.group(2) or a)
    if a < 1 or b < a or a > n_lines + 1:
        raise EditError(f"line range {a}-{b} is outside the file (1-{n_lines})")
    return a, min(b, n_lines)


def resolve(raw: str) -> tuple[Path, str]:
    raw = raw.strip().strip("'\"")
    for prefix in ("/workspace/", "workspace/"):
        if raw.startswith(prefix):
            raw = raw[len(prefix):]
    path = Path(raw) if Path(raw).is_absolute() else (Path.cwd() / raw)
    path = path.resolve()
    try:
        rel = str(path.relative_to(REPO))
    except ValueError:
        rel = str(path)
    if ".git" in Path(rel).parts:
        raise EditError("refusing to edit files inside .git")
    return path, rel


def write_checked(path: Path, rel: str, before: str, after: str, how: str) -> str:
    err = syntax_error(path, after)
    if err:
        raise EditError(f"the edit would make {rel} invalid Python, so nothing was written. {err}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(after)
    note = "" if how == "exact" or (how.startswith("lines ") and "," not in how) else f" (matched: {how})"
    return f"APPLIED to {rel}{note}\n{short_diff(before, after, rel)}"


def time_line(root: str) -> str:
    """The kit's [time] note (kitstate.py), or nothing when it is unavailable."""
    try:
        import kitstate
        return kitstate.time_line(root)
    except Exception:  # noqa: BLE001 - the note is optional
        return ""


def main(argv: list[str]) -> int:
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__.split("Why it exists")[0].strip())
        return 0
    path, rel = resolve(argv[0])
    opts = argv[1:]
    mode = "search"
    if opts and opts[0] in ("--show", "--lines", "--create"):
        mode = opts[0][2:]

    if mode == "show":
        if not path.is_file():
            raise EditError(f"{rel} does not exist")
        lines = path.read_text().split("\n")
        a, b = parse_range(opts[1] if len(opts) > 1 else "1-80", len(lines))
        print(numbered(lines, a, b))
        return 0

    stdin = clean_stdin(sys.stdin.read() if not sys.stdin.isatty() else "")
    key = hashlib.sha1(f"{rel}\0{mode}\0{' '.join(opts)}\0{stdin}".encode()).hexdigest()[:16]
    try:
        if mode == "create":
            if path.exists():
                raise EditError(f"{rel} already exists; edit it with SEARCH/REPLACE blocks instead")
            body = strip_noise(stdin.split("\n")) + "\n"
            print(write_checked(path, rel, "", body, "exact"))
            log({"file": rel, "mode": mode, "ok": True})
            return 0
        if not path.is_file():
            raise EditError(f"{rel} does not exist. Check the path (it is relative to the repository root), "
                            "or create the file with --create.")
        before = path.read_text()
        if mode == "lines":
            lines = before.split("\n")
            a, b = parse_range(opts[1] if len(opts) > 1 else "", len(lines))
            new = strip_noise(stdin.split("\n"))
            how = f"lines {a}-{b}"
            if any(SEARCH_RE.match(l) for l in new.split("\n")):  # a SEARCH/REPLACE block sent to --lines
                new = parse_blocks(new)[-1][1]
                how += ", REPLACE part of the block"
            after = "\n".join(lines[:a - 1] + (new.split("\n") if new else []) + lines[b:])
            print(write_checked(path, rel, before, after, how))
            log({"file": rel, "mode": mode, "ok": True, "how": f"lines {a}-{b}"})
            return 0
        after, hows, spans = before, [], []
        for search, replace in parse_blocks(stdin):
            if not search.strip():
                raise EditError("a SEARCH part is empty. To create a file use --create; to insert, include "
                                "the line before the insertion point in SEARCH and REPLACE.")
            after, how, span = apply_block(after, search, replace)
            hows.append(how)
            spans.append(span)
        if after == before:
            a, b = spans[0]
            raise EditError("NO CHANGE: after undoing copied escapes, REPLACE is identical to what the file "
                            f"already contains, so the file was not modified. Current lines:\n"
                            + numbered(before.split("\n"), a - 2, b + 2, (a, b)))
        print(write_checked(path, rel, before, after, "; ".join(hows)))
        log({"file": rel, "mode": mode, "ok": True, "how": hows})
        return 0
    except EditError as e:
        seen = repeat_count(key, failed=True)
        msg = f"NOT APPLIED: {e}"
        if seen:
            msg += (f"\nThis exact edit has already failed {seen + 1} times and will fail again. Change it: "
                    f"look at the lines with `python3 .git/kit/edit.py {rel} --show A-B`, then replace them "
                    f"with `--lines A-B`.")
        print(msg)
        log({"file": rel, "mode": mode, "ok": False, "error": str(e)[:200], "repeat": seen})
        return 0  # exit 0 so run_command shows this message as normal stdout


if __name__ == "__main__":
    try:
        code = main(sys.argv[1:])
    except EditError as e:
        print(f"NOT APPLIED: {e}")
        code = 0
    note = time_line(str(REPO))
    if note:
        print(note)
    sys.exit(code)
