"""Write the companion notebook of the Gemma 4 agent measurement kit (a private CPU notebook).
  python3 make_kit_nb.py <out dir>"""
import json, sys
from pathlib import Path

out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)


def md(text):
    return {'cell_type': 'markdown', 'metadata': {}, 'source': text.strip('\n').splitlines(keepends=True)}


def code(text):
    return {'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [], 'source': text.strip('\n').splitlines(keepends=True)}


cells = [
md("""
# Most Agent Fixes Don't Survive Measurement: the numbers, rerun

This notebook reruns numbers from the paper-track writeup **"Most Agent Fixes Don't Survive Measurement"** (Google – The Gemma 4 Developer Agent competition), using the code and run logs in the dataset **Gemma 4 agent measurement kit**. It needs a CPU and a few minutes.

The dataset's `README.md` describes the whole kit: the replica of the scorer for Kaggle's free 4×L4, the development-set builder, the replay tool, the parser test and the LoRA pipeline.

Inputs: the kit, and Gemma 4 31B for its tokenizer.
"""),
code("""
import glob, os, subprocess, sys, tarfile

KIT = os.path.dirname(next(iter(glob.glob('/kaggle/input/**/parser_repair.py', recursive=True))))
TOKENIZER = next(p for p in glob.glob('/kaggle/input/**/tokenizer.json', recursive=True) if 'gemma-4' in p)
WORK = '/tmp/kit'
os.makedirs(WORK, exist_ok=True)
with tarfile.open(os.path.join(KIT, 'runs.tgz.bin')) as t:   # a gzipped tar, renamed so Kaggle keeps it packed
    try:
        t.extractall(WORK, filter='data')
    except TypeError:
        t.extractall(WORK)
R = os.path.join(WORK, 'runs')
print('kit:', KIT)
print('tokenizer:', TOKENIZER)
print('runs:', ', '.join(sorted(os.listdir(R))))


def tool(*args):
    \"\"\"Run one of the kit's tools in isolated mode and return its output lines.\"\"\"
    p = subprocess.run([sys.executable, '-I', os.path.join(KIT, args[0]), *map(str, args[1:])], capture_output=True, text=True)
    return (p.stdout + p.stderr).splitlines()
"""),
md("""
## Section 4: broken tool calls, and a parser repair tested offline

Gemma 4 delimits string arguments with the special token `<|"|>`. When the model ends a string with a backtick instead, vLLM 0.19.1's gemma4 parser reads on to the next delimiter: in `edit_file`, `new_string` swallows `,old_string:`, `old_string` goes missing, and ADK rejects the call. The repair closes a string at a backtick or straight quote followed by `,<parameter name>:`, and drops a backtick that ends the last string.

`parser_repair.py` decodes the model's output ids of every logged tool call in six GPU sessions (750 runs) and parses each call with vLLM's own parsing functions, run unchanged from the wheel's source, and with the repair. Each well-formed call the repair changes is printed.

Paper: the copy reproduces the server's parse of all 24,433 calls; 767 calls are broken (26% of 2,900 `edit_file` and `write_file` calls); the repair completes 600 (78%), and every broken call in 82 of the 102 affected runs; it changes 6 well-formed calls, each by removing a stray backtick. 433 of the 593 repaired edits (73%) have an `old_string` found verbatim in file text the model had read; well-formed edits that pass this test applied 948 of 990 times (96%).
"""),
code("""
lines = tool('parser_repair.py', f'{KIT}/vllm_0.19.1_gemma4_tool_parser.py', TOKENIZER,
             *[f'{R}/{r}' for r in ('tb7r', 'tb1024', 'v6dev', 'v4dev', 'tb512', 'v5dev')])
print('\\n'.join(l for l in lines if not l.startswith('== runs/')))
"""),
md("""
The same test on the session whose prompt tried to prevent these calls (`v6efdev`; the paper reports 299 rejected calls there against 194 for `v6dev`):
"""),
code("""
print('\\n'.join(l for l in tool('parser_repair.py', f'{KIT}/vllm_0.19.1_gemma4_tool_parser.py', TOKENIZER, f'{R}/v6efdev')
                 if ('broken' in l or 'changed' in l) and not l.startswith('== runs/')))
"""),
md("""
## Sections 2, 3 and 5: comparisons at equal time

`capsim.py` replays a run at a shorter time cap: a task still running at the cap keeps only the edits made before it. With `--vs` it compares two runs on the same 125 tasks, with McNemar's exact test. Times are scorer minutes, converted from each run's own decode rates.

For each comparison below: both runs' resolved tasks and mean minutes per task at the cap, then the paired comparison. The paper's values:

| Comparison | Paper |
|---|---|
| tb7r at 7 and 8 minutes | 48 → 51, 3% more time |
| two sessions of one agent (tb7r, tb1024) at 7 | 48 and 46, 18 tasks differ |
| thinking budget 1,024 vs 2,048 (tb1024, v4dev) at 6 | 45 vs 40, p = 0.36, 4–7% less time |
| thinking budget 512 vs 1,024 (tb512, tb1024) at 7 | 39 vs 46, p = 0.17, 8% less time |
| "check your fix" (v5dev, tb1024) at 7 | 38 vs 46, p = 0.10 |
| issue kept in the system prompt (v6dev, tb7r and tb1024) at 7 | 46 vs 48 and 46, 5–9% more time |
| prompt against broken calls (v6efdev, v6dev and tb7r) at 8 | 43 vs 48 and 51 |
"""),
code("""
import re

for l in tool('capsim.py', f'{R}/tb7r', '--caps', 7, 8, '--r1', 34.7):
    if re.match(r'\\s+[78]\\.0\\s', l) or l.lstrip().startswith('cap '):
        print(l)
"""),
code("""
def compare(a, b, cap):
    lines = tool('capsim.py', f'{R}/{a}', '--caps', cap, '--r1', 34.7, '--vs', f'{R}/{b}', '--vs-r1', 34.7)
    rows = [l for l in lines if re.match(rf'\\s+{cap:.1f}\\s', l)]   # this cap's row of each run's table
    at = next(i for i, l in enumerate(lines) if l.startswith(f'-- at {cap:.1f} '))
    print(f'{a} vs {b} at {cap:g} minutes   (cap  resolved  cut  lost  mean min  p90 min  120-task projection)')
    for name, row in zip((a, b), rows):
        print(f'  {name:8s}{row}')
    print('  ' + lines[at + 1].split(': ', 1)[1])
    print()


for a, b, cap in [('tb7r', 'tb1024', 7.0), ('tb1024', 'v4dev', 6.0), ('tb512', 'tb1024', 7.0), ('v5dev', 'tb1024', 7.0),
                  ('v6dev', 'tb7r', 7.0), ('v6dev', 'tb1024', 7.0), ('v6efdev', 'v6dev', 8.0), ('v6efdev', 'tb7r', 8.0)]:
    compare(a, b, cap)
"""),
md("""
## The rest of the kit

These parts need a GPU, a TPU or internet, so they don't run here; `README.md` in the dataset gives the commands.

- **The scorer replica:** `make_eval_notebook.py` writes a 4×L4 notebook that serves the model with the scorer's vLLM settings and runs a bundle on a task list with `kaggle_eval.py`: six agents against one server, time limits stretched by the measured slowdown (`kaggle_bench.py`), each patch graded in the same sandbox, and every model call logged with its token ids.
- **The development set:** `make_devset_notebook.py` and `kaggle_devset.py` build the 227 SWE-rebench tasks in `devset_rebench_selected.jsonl` (repository snapshot, an environment from the task's own install command, dependencies frozen as wheels) on free CPU notebooks; `devset_valid.py` keeps the 125 whose reference patch passes and whose empty patch fails.
- **LoRA self-distillation:** `sft_data.py --mode twin` cuts training sequences from logged runs (section 6's fix), `tpu_lora.py` trains on a TPU v5e-8, `tpu_gen.py` runs agents against vLLM-TPU, and `tpu_cpu_test.py` checks the trainer on CPU against Hugging Face + PEFT.
"""),
]

for i, c in enumerate(cells):
    c['id'] = f'cell-{i}'   # nbformat 4.5 wants an id on every cell
nb = {'cells': cells, 'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                                   'language_info': {'name': 'python'}}, 'nbformat': 4, 'nbformat_minor': 5}
(out / 'reproduce.ipynb').write_text(json.dumps(nb, indent=1))
meta = {
    'id': 'jarski/gemma-4-agent-measurement-kit-reproduce',
    'title': 'Gemma 4 agent measurement kit: reproduce',
    'code_file': 'reproduce.ipynb',
    'language': 'python',
    'kernel_type': 'notebook',
    'is_private': True,
    'enable_gpu': False,
    'enable_tpu': False,
    'enable_internet': False,
    'dataset_sources': ['jarski/gemma-4-agent-measurement-kit'],
    'competition_sources': [],
    'kernel_sources': [],
    'model_sources': ['google/gemma-4/Other/gemma-4-31b-it-qat-w4a16-ct/2'],
}
(out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2))
print('wrote', out)
