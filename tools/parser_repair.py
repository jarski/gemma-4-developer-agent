#!/usr/bin/env python3
"""Offline test of a repair for broken Gemma 4 tool calls (PLAN.md log, Nov 10; paper section 4).

vLLM 0.19.1's gemma4 tool parser takes a string argument up to the next <|"|>. When the model ends a
string with a backtick (or a straight quote) instead, the value runs on through ",<next key>:" into
the next key's opening delimiter, the rest of the call is parsed as keys made of code, and ADK
rejects the call for a missing parameter. The repair: a string value that ends in a backtick or
straight quote followed by ",<parameter name>:" (a name from the tool's schema) ends there, and
parsing goes on at the comma; a backtick that ends the last, unterminated string is dropped.

For every tool call in --log-llm logs it decodes the model's output ids, parses each call with
vLLM's own functions (exec'd unchanged from the wheel's gemma4_tool_parser.py) and with the repair,
and counts:
  - calls whose original parse equals the arguments the server returned (the copy reproduces vLLM);
    responses where the server returned a different number of calls (its reasoning parser kept a
    call inside the thought) are skipped;
  - broken calls (a required parameter missing) and those the repair completes; runs whose broken
    calls it completes entirely;
  - well-formed calls whose arguments the repair changes (each is printed);
  - for edit_file calls: whether old_string occurs in file text the model had read (read_file
    results earlier in the same request), and for well-formed calls the harness's answer
    ('ok' or an error, from the next request), which calibrates the read-text test.
The parser source comes from the vLLM wheel: unzip -p vllm-0.19.1-*.whl vllm/tool_parsers/gemma4_tool_parser.py
  ~/gemma4-work/venv/bin/python -I tools/parser_repair.py <gemma4_tool_parser.py> <tokenizer.json> RUN_DIR [RUN_DIR ...]
"""

from __future__ import annotations

import gzip
import json
import re
import sys
from collections import Counter
from pathlib import Path

from tokenizers import Tokenizer

CALL = re.compile(r"<\|tool_call>call:([\w\-\.]+)\{(.*?)\}<tool_call\|>", re.DOTALL)   # vLLM's own regex
KEY_AFTER_CLOSER = re.compile(r'[`"][ \t]*,[ \t\n]*([A-Za-z_]\w*):[ \t]*\Z')
CLOSER_AT_END = re.compile(r'`\s*\Z')


def load_vllm(path: Path) -> dict:
    """The parser's module-level functions, unchanged, without importing vLLM."""
    src = path.read_text()
    ns: dict = {}
    exec(src[src.index('STRING_DELIM = '):src.index('# Parser\n')], ns)
    return ns


def repaired_args(s: str, keys: set, ns: dict) -> dict:
    """vLLM's _parse_gemma4_args with the repair; a nested object or array hands the rest to vLLM's."""
    D = ns['STRING_DELIM']
    out: dict = {}
    i, n = 0, len(s)
    while i < n:
        while i < n and s[i] in ' ,\n\t':
            i += 1
        if i >= n:
            break
        k0 = i
        while i < n and s[i] != ':':
            i += 1
        if i >= n:
            break
        key = s[k0:i].strip()
        i += 1
        while i < n and s[i] in ' \n\t':
            i += 1
        if i >= n:
            out[key] = ''
            break
        if s.startswith(D, i):
            i += len(D)
            v0 = i
            e = s.find(D, i)
            if e == -1:
                out[key] = CLOSER_AT_END.sub('', s[v0:])
                break
            v = s[v0:e]
            m = KEY_AFTER_CLOSER.search(v)
            if m and m.group(1) in keys:
                out[key] = v[:m.start()]
                i = v0 + m.start() + 1
                continue
            out[key] = v
            i = e + len(D)
        elif s[i] in '{[':
            out.update(ns['_parse_gemma4_args'](s[k0:]))
            break
        else:
            v0 = i
            while i < n and s[i] not in ',}]':
                i += 1
            out[key] = ns['_parse_gemma4_value'](s[v0:i])
    return out


def unescape(x: str | None) -> str:
    """A string written on one line with \\n escapes, as the harness's edit tool reads it."""
    x = x or ''
    if '\n' not in x and '\\n' in x:
        x = x.replace('\\n', '\n').replace('\\t', '\t').replace('\\"', '"').replace("\\'", "'")
    return x


def read_texts(msgs: list) -> list[str]:
    """File text the model had read: the 'content' of read_file results in the request."""
    names, out = {}, []
    for m in msgs:
        if m.get('role') == 'assistant':
            for tc in m.get('tool_calls') or []:
                names[tc.get('id')] = (tc.get('function') or {}).get('name')
        elif m.get('role') == 'tool' and names.get(m.get('tool_call_id')) == 'read_file':
            try:
                j = json.loads(m['content'] if isinstance(m.get('content'), str) else '{}')
            except ValueError:
                continue
            if isinstance(j, dict) and isinstance(j.get('content'), str):
                out.append(j['content'])
    return out


def answer(nxt: dict | None, call_id: str) -> str:
    """The harness's answer to a call, from the next request: 'ok', 'error' or 'none' (no next request)."""
    for m in (nxt or {}).get('request', {}).get('messages', []):
        if m.get('role') == 'tool' and m.get('tool_call_id') == call_id:
            try:
                j = json.loads(m['content'] if isinstance(m.get('content'), str) else '{}')
            except ValueError:
                return 'error'
            return 'ok' if isinstance(j, dict) and j.get('status') == 'ok' else 'error'
    return 'none'


def scan(run: Path, ns: dict, tok: Tokenizer) -> Counter:
    c: Counter = Counter()
    parse = ns['_parse_gemma4_args']
    for f in sorted(run.glob('shard_*/llm/*.jsonl.gz')):
        recs = [json.loads(line) for line in gzip.open(f, 'rt')]
        broken_run, all_repaired = False, True
        for ri, r in enumerate(recs):
            tools = {t['function']['name']: t['function'].get('parameters') or {} for t in r['request'].get('tools') or []}
            if not tools:
                continue   # compaction summaries
            msg = (((r.get('response') or {}).get('choices') or [{}])[0].get('message') or {})
            served = msg.get('tool_calls') or []
            ids = r['token_ids'][0] if r['token_ids'] and isinstance(r['token_ids'][0], list) else r['token_ids']
            calls = CALL.findall(tok.decode(ids, skip_special_tokens=False))
            if len(calls) != len(served):
                c['responses skipped: the server returned another number of calls'] += 1
                continue
            texts = None
            for (name, s), tc in zip(calls, served):
                fn = tc.get('function') or {}
                orig = parse(s)
                try:
                    c['calls parsed as the server did'] += orig == json.loads(fn.get('arguments') or '{}') and name == fn.get('name')
                except ValueError:
                    pass
                c['calls'] += 1
                schema = tools.get(name)
                if schema is None:
                    continue
                if name in ('edit_file', 'write_file'):
                    c['edit_file and write_file calls'] += 1
                keys = set((schema.get('properties') or {}).keys())
                req = schema.get('required') or []
                rep = repaired_args(s, keys, ns)
                if name == 'edit_file' and texts is None:
                    texts = read_texts(r['request']['messages'])
                found = lambda a: bool(unescape(a.get('old_string')).strip('\n')) and any(unescape(a.get('old_string')).strip('\n') in t for t in texts)
                if all(k in orig for k in req):
                    c['well-formed'] += 1
                    if name == 'edit_file':
                        res = answer(recs[ri + 1] if ri + 1 < len(recs) else None, tc.get('id'))
                        c[f'well-formed edits, old_string {"in" if found(orig) else "not in"} read text: {res}'] += 1
                    if rep != orig:
                        c['well-formed, changed by the repair'] += 1
                        for k in sorted(set(orig) | set(rep)):
                            if orig.get(k) != rep.get(k):
                                print(f'  changed: {run.name} {f.name} {name}.{k}: {str(orig.get(k))[-60:]!r} -> {str(rep.get(k))[-60:]!r}')
                    continue
                broken_run = True
                c['broken'] += 1
                ok = all(k in rep for k in req) and set(rep) <= keys
                all_repaired &= ok
                c['broken, completed by the repair'] += ok
                if ok and name == 'edit_file':
                    c[f'repaired edits, old_string {"in" if found(rep) else "not in"} read text'] += 1
        c['runs'] += 1
        c['runs with broken calls'] += broken_run
        c['runs with broken calls, all completed by the repair'] += broken_run and all_repaired
    return c


def main() -> None:
    ns = load_vllm(Path(sys.argv[1]))
    tok = Tokenizer.from_file(sys.argv[2])
    total: Counter = Counter()
    for run in map(Path, sys.argv[3:]):
        c = scan(run, ns, tok)
        print(f'== {run.parent.name}/{run.name}: ' + ', '.join(f'{k} {v}' for k, v in sorted(c.items())))
        total.update(c)
    print('== total:')
    for k, v in sorted(total.items()):
        print(f'  {k}: {v}')


if __name__ == '__main__':
    main()
