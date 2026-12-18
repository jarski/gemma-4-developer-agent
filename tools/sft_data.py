#!/usr/bin/env python3
"""Cut LoRA training sequences from logged agent runs (kaggle_eval.py --log-llm; PLAN.md W4).

Each logged model call holds vLLM's exact prompt token ids and generated token ids. Within one
task, consecutive calls whose prompts extend the previous prompt form a chain: the agent's turn
grew by one step (the model's output, re-rendered, plus the tool's response). Compaction or a new
sub-agent rewrites the prompt and starts a new chain. One chain becomes one sequence, the last
prompt plus the last output, so every step trains in exactly the context it had: earlier steps
appear as the chat template re-rendered them (from where the previous prompt ended up to the first
<|tool_response> or <turn|>). The re-rendering rarely equals what the model generated: the template
adds a newline after each thought (the v4 logs show the model copying it, one more newline per
step), and it sorts tool-call arguments alphabetically. So in --mode masked (the default) a step's
loss covers its common prefix and suffix with the generated tokens, plus the first differing position
with the token the model generated there (an override of that position's label: the context up to it is
exactly what the model saw). The other differing tokens carry no loss. The first difference is nearly
always where the thought ended (2,609 of gen1's 2,635 re-rendered steps).

That still trains the close of a thought (<channel|>) in the wrong context: the token before it is the
template's newline run, one newline longer than the model's own (a generated '\n' then <channel|> reads
'\n\n' then <channel|>), and the model's own newline appears followed by <channel|> only in a chain's last
step, while it appears followed by more thought everywhere. l1 (Oct 24, masked without overrides) learned
exactly that imbalance: it closed a thought after a single newline 1.8% of the time against the base
model's 2.3% (after a double newline 6.9% against 7.0%, where removed and added closes about cancel), and
its thoughts grew longer than those it was trained on. --mode twin (l2) cuts each chain twice: as
re-rendered, with targets each step's tokens up to and including its first difference (the override)
and the last step whole; and as generated (spliced()), with targets the rest of each differing step. So
every generated token trains once, the tokens after a step's first difference in the context of its own
step as the model generated it. Older steps there show what the model generated rather than the
re-rendering, which matters less: the model partly copies the newline count it sees (after a generated
double newline the next thought ended with two in 1,101 of 2,468 cases, three in 657), so the newline
count itself trains only in the re-rendered copy. The generated copy ends after its last target and is
left out for a chain with no differing step.
--mode rendered trains on the re-rendering as is. --mode exact keeps only
generated tokens: a call extends the current sequence only if its prompt continues the previous
prompt and output token for token, else it starts a new one (nearly every call, given the newline).

Only tasks whose run resolved them are used (timing.jsonl from a --verify run); calls without
tools (ADK's compaction summaries) are skipped. With --per-task K, a task resolved in more than K of
the given runs keeps only its K fastest runs in scorer minutes (tools/capsim.py's conversion), so
easy tasks, resolved in every pass, don't outweigh hard ones, and the runs kept are the efficient ones.
With --cap M, a resolved run counts only if it would still resolve with an M-minute cap on the scorer
(capsim's replay: it ended by then, or made its last source edit before it). TPU runs get a little more
or less than their nominal cap in scorer minutes (tg1: 8 of 309 resolved runs edited after minute 6). The harness ends a session only when the model
answers in plain text after submit_patch; some runs instead call submit_patch again and again until
the turn limit (14 of 125 v4 dev runs called it 10 or more times, up to 63; 5 reached the limit). Such a trailing run of calls that only
submit or check status is cut after its first submit_patch; if it submitted more than once, a final reply goes too.

  ~/gemma4-work/venv/bin/python -I tools/sft_data.py ~/gemma4-work/results/gen1/base \\
      --out ~/gemma4-work/sft/gen1.jsonl.gz
"""

from __future__ import annotations

import argparse
import collections
import gzip
import json
from pathlib import Path

TOOL_RESPONSE = 50   # <|tool_response>: ends a tool-calling step (an end-of-sequence id)
END_OF_TURN = 106    # <turn|>
STEP_ENDS = (TOOL_RESPONSE, END_OF_TURN)


def load_calls(path: Path) -> list[dict]:
    rows = []
    with gzip.open(path, 'rt') as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    rows.sort(key=lambda r: r.get('t', 0))
    return rows


def usable(row: dict) -> bool:
    req = row.get('request') or {}
    ids = row.get('token_ids') or [None]
    return (row.get('status') == 200 and bool(req.get('tools')) and isinstance(row.get('prompt_token_ids'), list)
            and isinstance(ids[0], list) and len(ids[0]) > 0)


def tool_names(row: dict) -> list[str]:
    msg = (((row.get('response') or {}).get('choices') or [{}])[0].get('message')) or {}
    return [(tc.get('function') or {}).get('name') for tc in msg.get('tool_calls') or []]


def trim_submit_loop(rows: list[dict]) -> list[dict]:
    """Cut a trailing run of calls that only call submit_patch or get_status after its first submit_patch.
    A final plain-text reply (the session's end) after such a run is kept only if the run called
    submit_patch once: the reply's prompt holds the whole loop, and training on it would teach the loop
    (3 of gen1's 127 resolved runs, 42 calls; gen1 and gen2 were cut before this rule)."""
    end = len(rows) - (1 if rows and not tool_names(rows[-1]) else 0)
    i = end
    while i > 0 and tool_names(rows[i - 1]) and set(tool_names(rows[i - 1])) <= {'submit_patch', 'get_status'}:
        i -= 1
    submits = [j for j in range(i, end) if 'submit_patch' in tool_names(rows[j])]
    if not submits or (end < len(rows) and len(submits) == 1):
        return rows
    return rows[:submits[0] + 1]


def chains(rows: list[dict]) -> list[list[dict]]:
    out: list[list[dict]] = []
    for r in rows:
        p = r['prompt_token_ids']
        if out:
            prev = out[-1][-1]['prompt_token_ids']
            if len(p) > len(prev) and p[:len(prev)] == prev:
                out[-1].append(r)
                continue
        out.append([r])
    return out


def common_ends(a: list[int], b: list[int]) -> tuple[int, int]:
    """Lengths of the longest common prefix and (non-overlapping) common suffix of a and b."""
    p = 0
    while p < min(len(a), len(b)) and a[p] == b[p]:
        p += 1
    s = 0
    while s < min(len(a), len(b)) - p and a[-1 - s] == b[-1 - s]:
        s += 1
    return p, s


def sequence(chain: list[dict], diffs: list | None = None, mask: bool = False,
             suffix: bool = True) -> tuple[list[int], list[list[int]], list[list[int]]] | None:
    """(token ids, target spans [start, end), label overrides [[position, token]]) for one chain, or None if
    a step can't be located.

    A step's target is its output as re-rendered in the next prompt, which is what later steps see.
    With `mask`, a step re-rendered differently from what the model generated keeps only its common
    prefix and (unless not `suffix`) suffix with the generated tokens as targets, plus the first differing
    position, whose label is overridden with the token the model generated there. When `diffs` is given,
    each such step is appended to it as (generated, re-rendered)."""
    last = chain[-1]
    prompt, gen = last['prompt_token_ids'], last['token_ids'][0]
    ids = prompt + gen
    spans, overrides = [], []
    for k in range(len(chain) - 1):
        start = len(chain[k]['prompt_token_ids'])
        nxt = chain[k + 1]['prompt_token_ids']
        end = next((i + 1 for i in range(start, len(nxt)) if nxt[i] in STEP_ENDS), None)
        if end is None:
            return None
        generated, rendered = chain[k]['token_ids'][0], nxt[start:end]
        if rendered == generated or not mask:
            spans.append([start, end])
        else:
            p, s = common_ends(generated, rendered)
            q = start + p  # the first differing position: the same context as the model had
            if p:
                spans.append([start, q])
            if p < min(len(generated), len(rendered)):
                overrides.append([q, generated[p]])
                q += 1  # the suffix starts after it (when the re-rendering only dropped generated tokens,
                # the suffix would otherwise label this position with the re-rendered token)
            if suffix and max(end - s, q) < end:
                spans.append([max(end - s, q), end])
        if diffs is not None and rendered != generated:
            diffs.append((generated, rendered))
    spans.append([len(prompt), len(ids)])
    return ids, spans, overrides


def spliced(chain: list[dict]) -> tuple[list[int], list[list[int]]] | None:
    """The chain as generated, for --mode twin: each earlier step as the model generated it instead of as
    re-rendered, then the same tool response, with targets each re-rendered-differently step's generated
    tokens after its first difference (sequence(mask=True, suffix=False) trains the rest). It ends after
    its last target; None if no step differs or a step can't be located. Every generated step ends with
    the token its re-rendering ends with (all 5,958 steps of gen1 and tg1's first arm), so the tool
    responses follow as in the prompts."""
    ids = list(chain[0]['prompt_token_ids'])
    spans: list[list[int]] = []
    cut = 0
    for k in range(len(chain) - 1):
        start = len(chain[k]['prompt_token_ids'])
        nxt = chain[k + 1]['prompt_token_ids']
        end = next((i + 1 for i in range(start, len(nxt)) if nxt[i] in STEP_ENDS), None)
        if end is None:
            return None
        generated, rendered = chain[k]['token_ids'][0], nxt[start:end]
        if rendered != generated:
            p, _ = common_ends(generated, rendered)
            t0 = p + 1 if p < min(len(generated), len(rendered)) else p  # the first differing token is the override
            if t0 < len(generated):
                spans.append([len(ids) + t0, len(ids) + len(generated)])
                cut = len(ids) + len(generated)
        ids += generated + nxt[end:]
    return (ids[:cut], spans) if spans else None


def exact_sequences(rows: list[dict]) -> list[tuple[list[int], list[list[int]], int]]:
    """Sequences whose every target is a call's own generated tokens: a call extends the current
    sequence only if its prompt starts with the previous prompt plus the previous call's generated
    tokens exactly; otherwise it starts a new sequence. Returns (ids, spans, calls) per sequence."""
    out: list[tuple[list[int], list[list[int]], int]] = []
    ids: list[int] = []
    spans: list[list[int]] = []
    for r in rows:
        p, g = r['prompt_token_ids'], r['token_ids'][0]
        if not (ids and len(p) >= len(ids) and p[:len(ids)] == ids):
            if ids:
                out.append((ids, spans, len(spans)))
            spans = []
        spans.append([len(p), len(p) + len(g)])
        ids = p + g
    if ids:
        out.append((ids, spans, len(spans)))
    return out


def show_diff(gen: list[int], rendered: list[int], tok) -> str:
    """Where a step's re-rendering departs from what was generated, decoded when a tokenizer is given."""
    i = next((j for j, (a, b) in enumerate(zip(gen, rendered)) if a != b), min(len(gen), len(rendered)))
    def text(xs):
        return repr(tok.decode(xs, skip_special_tokens=False)) if tok else str(xs)
    return (f'generated {len(gen)} tokens, re-rendered {len(rendered)}; first difference at {i}: '
            f'generated {text(gen[max(0, i - 8):i + 12])} vs re-rendered {text(rendered[max(0, i - 8):i + 12])}')


def resolved_tasks(run: Path) -> dict[str, bool]:
    res = {}
    for t in run.rglob('timing.jsonl'):
        for line in t.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                res[row['instance_id']] = bool(row.get('resolved'))
    return res


def run_minutes(run: Path) -> dict[str, dict]:
    """Per task of one arm folder: scorer minutes and the minute of the last source edit, as
    tools/capsim.py converts them (34.7 tokens/s alone)."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from capsim import load_tasks
    tasks, _ = load_tasks(run, None, 34.7, None, None)
    return tasks


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('runs', nargs='+', type=Path, help='run folders (an arm folder with shard_*/llm/ and timing.jsonl)')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--all', action='store_true', help='keep unresolved tasks too (for inspection, not training)')
    ap.add_argument('--max-tokens', type=int, default=32768)
    ap.add_argument('--tokenizer', type=Path, help="tokenizer.json, to show where re-rendered steps differ")
    ap.add_argument('--per-task', type=int, default=0,
                    help='keep at most this many resolved runs per task across all runs, the fastest in scorer minutes')
    ap.add_argument('--cap', type=float, help='keep only runs that would resolve under this many scorer minutes')
    ap.add_argument('--mode', choices=['twin', 'masked', 'rendered', 'exact'], default='twin',
                    help="twin: each chain as re-rendered, trained up to each step's first difference from what "
                         "was generated, and as generated, trained on the rest (see above); masked: one sequence per "
                         "chain, earlier steps' targets as re-rendered in the next prompt minus the tokens that "
                         "differ from what was generated, except the first; rendered: the same without the masking; "
                         "exact: targets are the tokens each call generated, and a call whose prompt doesn't "
                         "continue the previous call's prompt and output exactly starts a new sequence")
    args = ap.parse_args()
    tok = None
    if args.tokenizer:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(args.tokenizer))
    diffs: list = []

    stats = collections.Counter()
    lengths, target_tokens = [], []
    args.out.parent.mkdir(parents=True, exist_ok=True)
    todo = []  # (run, task, log, resolved, scorer minutes)
    for run in args.runs:
        resolved = resolved_tasks(run)
        minutes = run_minutes(run) if args.per_task or args.cap else {}
        for log in sorted(run.rglob('llm/*.jsonl.gz')):
            task = log.name[:-len('.jsonl.gz')]
            stats['tasks'] += 1
            if not resolved.get(task) and not args.all:
                stats['tasks skipped (not resolved)'] += 1
                continue
            t = minutes.get(task) or {}
            if args.cap and resolved.get(task) and t and t['minutes'] > args.cap and not (
                    t['edit_min'] is not None and t['edit_min'] <= args.cap):
                stats[f'runs skipped (not resolved within {args.cap} scorer-minutes)'] += 1
                continue
            todo.append((run, task, log, resolved.get(task), t.get('minutes', float('inf'))))
    if args.per_task:
        by_task = collections.defaultdict(list)
        for item in todo:
            by_task[item[1]].append(item)
        keep = {id(item) for runs in by_task.values() for item in sorted(runs, key=lambda x: x[4])[:args.per_task]}
        stats[f'runs dropped (over {args.per_task} per task, slowest first)'] = len(todo) - len(keep)
        todo = [item for item in todo if id(item) in keep]
    with gzip.open(args.out, 'wt') as out:
        for run, task, log, task_resolved, _ in todo:
            rows = [r for r in load_calls(log) if usable(r)]
            kept = trim_submit_loop(rows)
            stats['calls dropped (repeated submit_patch at the end)'] += len(rows) - len(kept)
            rows = kept
            stats['calls'] += len(rows)
            for chain in chains(rows):
                stats['steps'] += len(chain) - 1
                sequence(chain, diffs)  # counts the steps re-rendered differently
            if args.mode == 'exact':
                seqs = [(i, 'generated', (ids, spans, [])) for i, (ids, spans, _) in enumerate(exact_sequences(rows))]
            else:
                seqs = []
                for i, c in enumerate(chains(rows)):
                    seq = sequence(c, mask=args.mode in ('masked', 'twin'), suffix=args.mode != 'twin')
                    if seq is None:
                        stats['chains dropped (step end not found)'] += 1
                        continue
                    seqs.append((i, 'rendered', seq))
                    gen = spliced(c) if args.mode == 'twin' else None
                    if gen is not None:
                        seqs.append((i, 'generated', (*gen, [])))
            for i, form, (ids, spans, overrides) in seqs:
                if len(ids) > args.max_tokens:
                    stats[f'{form} sequences dropped (too long)'] += 1
                    continue
                n_target = sum(e - s for s, e in spans) + len(overrides)
                out.write(json.dumps({'run': str(run), 'task': task, 'chain': i, 'form': form, 'steps': len(spans),
                                      'resolved': task_resolved, 'input_ids': ids, 'spans': spans,
                                      'overrides': overrides}) + '\n')
                stats['sequences'] += 1
                stats[f'{form} sequences'] += 1
                stats[f'{form} target tokens'] += n_target
                stats['label overrides (first differing token, as generated)'] += len(overrides)
                lengths.append(len(ids))
                target_tokens.append(n_target)
    stats['steps re-rendered differently'] = len(diffs)
    stats['re-rendered tokens that differ'] = sum(len(r) - sum(common_ends(g, r)) for g, r in diffs)
    print(dict(stats))
    for gen, rendered in diffs[:5]:
        print(' ', show_diff(gen, rendered, tok))
    if lengths:
        lengths.sort()
        print(f'sequence tokens: median {lengths[len(lengths) // 2]}, max {lengths[-1]}, total {sum(lengths)}; '
              f'target tokens {sum(target_tokens)} ({sum(target_tokens) / sum(lengths):.0%})')
    print(f'wrote {args.out}')


if __name__ == '__main__':
    main()
