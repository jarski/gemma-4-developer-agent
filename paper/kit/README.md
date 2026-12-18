# Gemma 4 agent measurement kit

Code and run data behind the paper-track writeup **"Most Agent Fixes Don't Survive Measurement"** (Google – The Gemma 4 Developer Agent competition, 2026). The kit measures a coding agent the way the competition's scorer runs it, on Kaggle's free hardware:

- a replica of the scorer's agent phase on a free 4×L4 notebook, with several agents in parallel and every time limit corrected for the parallel slowdown;
- a development set of 125 tasks from 162 repositories, built from SWE-rebench on free CPU notebooks;
- a replay tool that cuts finished runs at shorter time caps, so two agents can be compared at equal time, with McNemar's test;
- an offline test of a repair for Gemma 4's broken tool calls, run on vLLM's own parser code;
- the LoRA self-distillation pipeline for a TPU v5e-8 (JAX and Tunix).

The companion notebook **"Gemma 4 agent measurement kit: reproduce"** reruns the paper's parser test and its equal-time comparisons (sections 2–5) from this data on a CPU in a few minutes.

## Files

| File | What it is |
|---|---|
| `kaggle_eval.py` | Runs a submission bundle on Kaggle 4×L4 like the scorer: vLLM 0.19.1 with the scorer's settings, the harness's compaction and caching configs, N agents against one server. `--isolated` builds each task's sandbox from its own wheels with a standalone CPython 3.13; `--verify` grades each patch in the same sandbox; `--log-llm` records every model call with its exact prompt and output token ids. |
| `make_eval_notebook.py` | Writes the Kaggle notebook that runs `kaggle_eval.py` (bundle, task list, arguments). |
| `kaggle_bench.py` | Decode-speed benchmark at 1–8 concurrent sequences; sets the time scale for parallel runs. |
| `capsim.py` | Replays a run at shorter time caps, projects the 12-hour runtime, and compares two runs at equal caps. |
| `report.py`, `traces.py`, `collect.py`, `show_trace.py` | Per-run reports, trajectory statistics, download and merge of a session's output, one trace as text. |
| `parser_repair.py` | The offline parser test of the paper's section 4. |
| `make_devset_notebook.py`, `kaggle_devset.py`, `devset_valid.py`, `pick_tasks.py` | Build the development set on Kaggle CPU notebooks with internet, keep the valid tasks, pick A/B samples. |
| `sft_data.py`, `tpu_lora.py`, `tpu_gen.py`, `tpu_session.py`, `merge_lora.py`, `tpu_cpu_test.py`, `tpu_serve_probe.py`, `gen_order.py`, `pick_trainset.py` | LoRA self-distillation (section 6): training data cut from logged runs (`--mode twin`), Tunix training on a v5e-8, agent runs against vLLM-TPU, and a CPU test of the whole trainer against Hugging Face + PEFT. |
| `check_bundle.py`, `make_submit_notebook.py` | Bundle checks with the official compiler, and the submission notebook. |
| `devenv.py`, `verify_patches.py`, `compute_pins.py`, `eval_loc.py`, `mock_llm.py` | Local Docker grading of the competition's public tasks, and a scripted stand-in for vLLM for smoke tests. |
| `devset_rebench_selected.jsonl` | The 227 SWE-rebench tasks the development set was built from (October 2025 to March 2026). |
| `devset_valid.txt` | The 125 tasks whose reference patch passes and whose empty patch fails. |
| `env.tgz.bin` | `env/`: Dockerfiles, the pinned lock files of the TPU environments, and the task lists of the A/B and training runs. `pins.json` is empty: ours held package pins for the competition's own public tasks. |
| `runs.tgz.bin` | Seven GPU sessions on the 125 development tasks (below): per-task timing with grades, trajectories, and every model call. |
| `vllm_0.19.1_gemma4_tool_parser.py` | vLLM's gemma4 tool parser, unchanged, which `parser_repair.py` runs. |

The `.tgz.bin` files are gzipped tars renamed so that Kaggle doesn't unpack them: `tar -xzf runs.tgz.bin`.

## The runs

All seven ran Gemma 4 31B (`gemma-4-31b-it-qat-w4a16-ct`) on the scorer's vLLM build on 4×L4, six agents in parallel, on the 125 development tasks, between Oct 17 and Nov 8, 2026. Each folder holds `shard_*/timing.jsonl` (wall time, call counts, the time scale and the grade), `shard_*/traces/` and `shard_*/llm/<task>.jsonl.gz` (request, response and token ids of every model call).

| Run | Agent | Paper |
|---|---|---|
| `v4dev` | the contract-first prompt, thinking budget 2,048, 40 tool calls, 6-minute cap | §5 |
| `tb1024` | thinking budget 1,024, 6-minute cap | §2, §5 |
| `tb7r` | thinking budget 1,024 with a 7-minute cap, a second session | §2, §3, §5 |
| `tb512` | thinking budget 512, 7-minute cap | §5 |
| `v5dev` | the "check your fix" prompt, 7-minute cap | §5 |
| `v6dev` | the issue kept verbatim in the system prompt, 7-minute cap | §3 |
| `v6efdev` | v6 with an 8-minute cap and two prompt lines against broken edit calls | §4 |

Times in `timing.jsonl` are wall-clock times of the parallel run, whose time limits were stretched by the session's time scale; `capsim.py` converts them to scorer minutes from each run's own decode rates (`--r1 34.7`: the model decodes 34.7 tokens per second alone on 4×L4).

## Reproducing the paper's numbers

```bash
mkdir -p /tmp/kit && tar -xzf runs.tgz.bin -C /tmp/kit && R=/tmp/kit/runs
# Section 4: the parser repair (needs the Gemma 4 tokenizer.json, e.g. from the Kaggle model google/gemma-4)
python parser_repair.py vllm_0.19.1_gemma4_tool_parser.py tokenizer.json $R/tb7r $R/tb1024 $R/v6dev $R/v4dev $R/tb512 $R/v5dev
# Sections 2, 3 and 5: equal-cap comparisons
python capsim.py $R/tb7r --caps 7 8 --r1 34.7                                    # time cap 7 -> 8: 48 -> 51
python capsim.py $R/tb7r --caps 7 --r1 34.7 --vs $R/tb1024 --vs-r1 34.7          # two sessions: 48 vs 46, 18 tasks differ
python capsim.py $R/tb1024 --caps 6 --r1 34.7 --vs $R/v4dev --vs-r1 34.7         # thinking 1,024 vs 2,048: 45 vs 40
python capsim.py $R/tb512 --caps 7 --r1 34.7 --vs $R/tb1024 --vs-r1 34.7         # thinking 512 vs 1,024: 39 vs 46
python capsim.py $R/v5dev --caps 7 --r1 34.7 --vs $R/tb1024 --vs-r1 34.7         # "check your fix": 38 vs 46
python capsim.py $R/v6dev --caps 7 --r1 34.7 --vs $R/tb7r --vs-r1 34.7           # issue kept: 46 vs 48
python capsim.py $R/v6efdev --caps 8 --r1 34.7 --vs $R/v6dev --vs-r1 34.7        # edit-call prompt: 43 vs 48
```

The TPU A/B results (sections 3 and 5) and the LoRA evaluations (section 6) come from sessions not included here.

## Running agents like the scorer

`make_eval_notebook.py` expects this repository layout: the tools in `tools/`, the contents of `env.tgz.bin` in `env/`. It writes a 4×L4 notebook (about 9 of Kaggle's 30 weekly GPU hours for 125 tasks with 6 workers), for example:

```bash
python tools/make_eval_notebook.py <bundle dir> --tasks env/devset_valid.txt --slug my-eval \
  --kernel-source <owner>/<devset shard notebook> --bench '--ranks --levels 1 6' --gate-tps 30 \
  -- --arm a=/tmp/run/bundles/<bundle name> --isolated --verify --devsets '**/devset' --workers 6 \
     --time-scale-bench /kaggle/working/bench/summary.json --log-llm --out /kaggle/working
kaggle kernels push -p ~/gemma4-work/kaggle/my-eval
```

The notebook attaches the competition's wheelhouse and model, and three inputs of ours by name: the development-set shards (outputs of the notebooks that `make_devset_notebook.py` writes), the repair wheels (test dependencies, and CPython 3.13.15 as `cpython-3.13.15-linux-x86_64.tgz.bin`) and the build backends for editable installs. Rebuild them or change the names in `make_eval_notebook.py`.

To build the development set, upload `devset_rebench_selected.jsonl` as a dataset, run `python tools/make_devset_notebook.py devset_rebench_selected.jsonl --num-shards 3 --dataset <owner>/<slug>`, push the three CPU notebooks (internet on), then run a check notebook with `kaggle_eval.py --gold` (and `--gold --empty`) and keep the valid tasks with `devset_valid.py`.

Paths and dataset names default to our setup (`~/gemma4-work/`, the Kaggle user `jarski`); change them in the options or in the code.

## Licenses

- Our code: Apache License 2.0 (`LICENSE`).
- `vllm_0.19.1_gemma4_tool_parser.py`: Apache License 2.0, copyright the vLLM contributors, unchanged.
- `devset_rebench_selected.jsonl`: from SWE-rebench (Badertdinov et al., 2025; Hugging Face `nebius/SWE-rebench-leaderboard`), CC BY 4.0. Each task's repository keeps its own license.
- The run data: CC BY 4.0. The logs include code from the tasks' repositories, under their own licenses, and outputs of Gemma 4.

Not included: the competition's data, model weights, and the submission bundles themselves (each logged request shows its bundle's prompt).
