# Gold medal plan

Written 2026-10-10, 53 days before the final deadline (2026-12-02 23:59 UTC). Update it at each gate in section 5 and log results at the bottom.

Sources: the harness source code (swegemma 0.2.11, adk-submission 0.2.13, adk-eval-core 0.1.0), `data/HARNESS_README.md`, the public leaderboard on 2026-10-10, and the forum threads cited by number (`https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/<number>`).

## 1. What gold takes

- **Cutoff:** 2,307 teams on 2026-10-10, so gold is about the top 14. The cutoff gains one place per 500 more teams until the 2026-11-25 entry deadline.
- **The public leaderboard scores 58 tasks.** Every score on it is a multiple of 1/58, truncated to two decimals, so one task is worth 0.017.
- **Today's standings:** ranks 1–2 have 14/58 (0.24), rank 3 has 13/58, ranks 4–12 have 12/58 (0.20), and 40 teams share 11/58. Gold today means 12/58, or 11/58 with an early timestamp.
- **The private leaderboard uses about 60 other tasks from the same scoring run.** Task sampling alone moves a submission's private score by about ±3.5 tasks (one standard deviation), so the top ~50 public teams will reshuffle.
- **Target:** a configuration that resolves at least 30% of hidden tasks (about 18 of 60), roughly 5 tasks above today's best public configuration.
  - Milestones: public ≥ 0.26 by Oct 31 and ≥ 0.30 by Nov 20.
  - Expect the cutoff to rise toward 0.27–0.30 by December as public notebooks spread.

## 2. Facts that shape the plan

Verified in the harness source unless a thread is cited. "Kaggle-minutes" below means time as the scorer's 4×L4 machine measures it.

| Fact | What it means for us |
|---|---|
| The scorer runs tasks one at a time: a single agent talking to vLLM on 4×L4 (tensor parallel 4). Measured speed is about 1,110 tokens/s and 8.7 s per model call ([746250](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/746250)). | Wall-clock time per task is the scarce resource. At a cap of about 5.5 Kaggle-minutes, 53 of 129 tasks still hit the cap ([747857](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/747857)). |
| A run that exceeds 12 h voids the whole submission, and the host may not change this. Queue time doesn't count ([747519](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/747519)). | Runtime safety is a hard constraint, not something to tune. |
| One scoring run produces both the public and the private score (747519). | A submission's public luck says nothing about its private luck, because the tasks differ. |
| vLLM turns on LoRA serving only when the bundle contains adapters. The sample bundle ships dummy adapters (rank 4, layer 0 only). | Ship no adapters unless we have a real LoRA. |
| `timeout_seconds` in `eval_config.yaml` is also the timeout of the grader's pytest run. | Keep it at 240 or more, or correct patches can fail. |
| vLLM rejects any request whose prompt plus `max_output_tokens` exceeds 32,768 tokens. | Set `max_output_tokens` to 8192 or less. |
| Once history passes 14,336 tokens, ADK compacts it into an LLM-written summary. | Each compaction costs a model call and can lose details, so keep tool output short. |
| In adk-submission 0.2.13, `include_thoughts` only controls whether earlier thoughts stay in the context; `thinking_budget: 0` is the only way to turn thinking off ([747914](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/747914)). The host promised a README update on Oct 12. | Older community ablations of `include_thoughts` no longer apply, so re-test it. |
| Test and runner-config files are stripped from the patch before verification. | Editing tests can no longer sink a fix, but it still wastes calls. |
| Skill scripts run inside the sandbox and count as tool calls. A one-call setup step can install helper scripts under `.git/`, which never appears in the diff ([747923](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/747923)). | A helper script can replace a sequence of several tool calls with one call. |
| Graph tools returned nothing useful: all 21 semantic searches in a 129-task run came back empty (746250). | Leave them out. |
| The public evaluation environment is broken (missing test dependencies, released packages shadowing `/workspace`), but every hidden task passes with its reference patch. | Community prompts say "ignore failing tests" because public tests are broken. Tests on hidden tasks do work, so an agent that uses them well has an edge the public environment hides. |
| Lexical search ranks a file the reference fix edits among the top 5 candidates for 61% of public tasks, but the first grep hit is right only 30% of the time ([747980](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/747980)). | A ranked candidate list beats "read the first grep hit". |
| Since Oct 11 a bundle may use `gemma-4-12b-it-qat-w4a16-ct` (or the tiny E4B and E2B) instead of the 31B, one variant per bundle, under the same hardware and limits. vLLM 0.19.1 needs `--hf-overrides` for the 12B, which the scorer already passes ([748287](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/748287)). Even with it, the wheelhouse's vLLM 0.19.1 can't load the 12B checkpoint: its `model.vision_embedder.*` weights aren't skipped (read in the source, Oct 12). | A model half the size decodes faster: more steps per minute and more room under 12 h, and a LoRA is far cheaper to train. Whether it resolves as many tasks is the open question (`agents/v2-12b`). Our runs patch vLLM to skip those weights; don't submit a 12B bundle until the host updates the wheelhouse or a 12B submission is known to score. Measured Oct 12: 1.9× the 31B's decode speed, but with v2's design it resolves clearly fewer dev tasks in the same scorer time (12/50 vs 19/50), so the 12B is only a candidate base for a cheap LoRA. |
| `ParallelAgent` can crash in ADK 1.36: compaction can drop a function call but keep its response when branches append events out of order ([adk-python#7324](https://github.com/google/adk-python/issues/7324), fixed only in ADK 2.5). The host won't move to ADK 2. | Parallel branches (W5) are safe only if no branch reaches the compaction threshold during the parallel phase. |
| A team's bundle with skills, thinking 4096, 8 min and 32 calls exceeded 12 h and got no score; 5 min with 28 calls scored ([748168](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/748168)). | Caps that are safe for one agent design can void another's. v2's 40 calls need a runtime check before any submission. |

## 3. Strategy

The public consensus agent scores about 0.18: the budget-fit agent measured 0.18, and its contract-first successor (our v0, from a notebook titled "LB 0.24" that calls that number "not a measured score") scored 0.15 for us. It uses a single agent, no graph tools, a cap of 8 minutes and 28 tool calls, a "contract-first" prompt and a rule to edit by the 12th call. We aim to beat it with four bets:

1. **Measure what the scorer measures.** We use a repaired copy of the public tasks plus tasks from repositories the model hasn't seen. Runs are timed like the scorer, and configurations are compared on the same tasks over at least two seeds. Most teams tune on a leaderboard that moves ±2 tasks between identical runs, or on four public repositories.
2. **Maximize resolved tasks per Kaggle-minute.** The levers are helper scripts, a lean configuration, a workflow that uses working tests, and a time budget derived from measured time distributions.
3. **Post-train a LoRA for this harness.** Train on our own successful, efficient trajectories from many repositories (rejection-sampling self-distillation). Two forum posts claim the top of the leaderboard already relies on LoRA ([748051](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/748051), 746250). That is plausible but unverified.
4. **Spend submissions on decisions, not noise.** About 30 scored submissions remain: the queue takes about 33 h and only one submission may be pending at a time.

Rough priors used to set priorities (guesses, not predictions), in percentage points of hidden-set resolve rate:

| Lever | Gain | Confidence | Cost |
|---|---|---|---|
| Free speed and patch hygiene | +1–2 | high | hours |
| Helper scripts (locate, view, edit, test, finalize) | +2–5 | medium | days |
| A workflow that relies on working tests | +1–4 | medium | days |
| Budget policy tuned on measured times | +1–3 | medium | a day per candidate |
| LoRA from our own trajectories | +3–8 | low–medium | 2–3 weeks plus GPU spend |
| Parallel branches using spare GPU capacity | 0–3 | low | about a week |

## 4. Workstreams

### W1. Evaluation infrastructure (Oct 10–23), the prerequisite for everything

1. **GPU evaluation: Kaggle's free 4×L4 notebooks,** the scorer's own hardware (`tools/kaggle_eval.py`, `tools/make_eval_notebook.py`).
   - The quota is 30 GPU-hours a week per Kaggle account, and 4×L4 uses it at twice the rate: about 15 h of 4×L4 per account per week, in sessions of at most 12 h with no internet. Each teammate adds their own 15 h.
   - Kaggle has no Docker, so the agent phase runs in the harness's subprocess sandbox. `--isolated` gives each task the same packages as the scorer's container. Phase 2 runs on the Mac in the repaired Docker environment, or in the same isolated sandbox.
   - One vLLM server is shared by N worker processes. Sequential runs (`--workers 1`) are scorer-faithful for timing. Parallel runs trade timing fidelity for throughput and need the time cap scaled by the measured slowdown.
   - A paid GPU (a Linux VM with Docker) is needed only if the LoRA track goes ahead (G3) or the quota becomes the bottleneck.
2. **Timing calibration:** run a fixed 12-task panel sequentially on Kaggle 4×L4 with v0, then measure the per-call slowdown at 2 and 3 workers.
3. **Repaired public set (built Oct 10, `tools/devenv.py`):** the stock environment passes 42/129 reference patches. The repairs:
   - Add the missing test wheels: typing_inspection, dirty_equals, inline_snapshot, attrs, ujson, orjson, python-multipart, plus pytest-httpbin in the image.
   - Drop the repo-under-test's own wheel, which shadows `/workspace`.
   - Pin starlette per fastapi task to the newest version its `pyproject.toml` allows. The harness always installs starlette 1.6.0, which 48 older snapshots can't import.
   - Pin Pygments for 8 rich tasks.
   - Result: 119 tasks whose reference patch passes. The other 10 can't pass under Python 3.13 or `-p no:anyio`. Two more (fastapi_14077, fastapi_14851) pass with an empty patch. That leaves a **117-task dev set**; the exclusions are in `env/excluded.txt`.
   - The same repairs in Kaggle's subprocess sandbox (`kaggle_eval.py --isolated --gold`) gave the same per-task results in a local simulation, with two exceptions:
     - 4 requests tasks, which need httpbin and a network;
     - rich_4075, whose broken-pipe test behaves differently in a subprocess.
   - Docker on the Mac stays the reference for scoring.
4. **Dev set from unseen repositories (in progress Oct 11):** 227 SWE-rebench leaderboard tasks from Oct 2025 to Mar 2026, across 162 repositories. Heavy scientific stacks, system-library dependencies, and patches without Python source changes are filtered out.
   - Three Kaggle CPU notebooks (`jarski/g4agent-devset-0..2`, `tools/kaggle_devset.py`) build snapshots and per-task wheel sets.
   - A CPU check notebook then keeps the tasks whose reference patch passes and whose empty patch fails (`kaggle_eval.py --gold`).
   - The original plan for this item:
   - about 150–250 tasks from 20 or more repositories outside the public set, ideally created after Gemma 4's training cutoff.
   - Candidate sources: SWE-rebench, SWE-bench-Live, SWE-Gym and SWE-smith.
   - Convert them to the harness task format and strip git history after `base_commit`.
   - If needed, add a sandbox that uses a per-task image to our local copy of the harness. Validate the same way: reference patch passes, empty patch fails.
5. **Analysis tooling:**
   - A per-run report: resolved by repository, cap hits, median calls and tokens, time to first edit, whether the gold file was touched, tool errors and compactions.
   - A paired comparison of two runs (McNemar test).
6. **Submission pipeline (done Oct 10):** `tools/check_bundle.py` checks the archive rules and compiles the bundle with the official compiler. `tools/make_submit_notebook.py` embeds the checked zip in a private CPU notebook, whose output must match the zip's SHA-256. `kaggle competitions submit -k` then submits that notebook version.

**Exit criterion:** the baseline is measured twice on both sets, and the timing conversion is known to within ±10%.

### W2. Agent v1: more resolved tasks per minute (Oct 13–30)

Start from the public consensus configuration, then:

1. **Free speed:** no adapters, no graph tools, `max_output_tokens: 8192`, `timeout_seconds: 240`.
2. **Helper skill:** a one-call setup agent in a `SequentialAgent` installs it. Telling the model to run a setup step first doesn't work: it skipped the step in 11 of 16 tasks (747923). The helpers:
   - `loc` ranks candidate files and functions for given keywords, combining identifier grep and BM25. Tune it offline by measuring how often the reference file is in its top 5 on both sets; no model run is needed.
   - `show` and `outline` print a function or class by name, or a file's outline, with line numbers.
   - `edit` is a SEARCH/REPLACE editor called via a heredoc, with fuzzy matching and a compile check. It avoids the argument corruption seen in `edit_file` calls. The Apache-2.0 robust-edit skill is a starting point.
   - `t` runs the existing tests related to the changed modules, with compact failure output and a time limit.
   - `fin` reverts test and config edits, deletes scratch files, compile-checks changed files and shows `git diff --stat`.
   - None of the helpers hard-code `/workspace`, so they also work in the subprocess sandbox that Kaggle notebooks use.
3. **Workflow prompt:**
   - Copy the exact names, messages and codes from the issue before searching.
   - List candidates before reading any, and edit early.
   - Reproduce or test, allow one repair loop, finalize, then submit.
   - Tests on hidden tasks work, so use them, but cap the time spent on them.
4. **Ablations,** each compared on the same tasks over two seeds:
   - thinking budget 2048 vs 4096
   - `include_thoughts` true vs false
   - temperature 0.6 vs 1.0
   - staged agents (locate, then fix, then verify) vs a single agent
5. **Trace review every iteration:** classify failures and fix the biggest bucket. The buckets are wrong file, wrong fix, contract mismatch, no edit in time, regression, tool-call errors and lost context after compaction.

**Exit criterion:** v1 beats the baseline by at least 4 percentage points on the combined dev sets (averaged over two seeds), without raising the mean Kaggle-minutes per task.

**Experiment queue (from the Oct 11 calibration traces), in order:**
1. ~~**v0 vs v1** (kit plus stop-after-submit and scratch-file rules) on 60 public tasks~~ (Oct 11): 24 vs 26, not significant (p = 0.75), but v1 wastes far fewer calls. Details in the log.
1b. ~~**v0 vs v2 on the unseen-repo dev set**~~ (Oct 12): v2 36/98 vs v0 31/98, p = 0.30, at an effective cap of about 6.9 scorer-minutes. v2 at 8 minutes is not runtime-safe. Details in the log. v2 = v1 + 40 tool calls + thinking budget 2048 + kit `[time]` notes that nudge to edit by 3.5 min and to finish from 6.5 min + `show.py` widening short ranges to the enclosing function.
1c. ~~**v2 on the 12B**~~ (Oct 12): 12/50 against the 31B's 19/50 on the same tasks; at an equal 6-minute cap 10 vs 18 (p = 0.02). The 12B decodes 1.9× faster but spends it on more, weaker calls. Details in the log.
1d. **v3 vs v2-6m on the dev set** (dropped after the Oct 13 pre-flight; the kit fixes may return without the prompt change): the complete-change prompt and the kit fixes, at the runtime-safe 6-minute cap, 6 workers, `--time-scale 1.8`.
2. **Budget headroom:** v0's mean was 3.9 min per task, which projects to 9.1 h. An 11 h target allows a mean of about 4.9 min.
   - The 28-call cap bound in about half the runs. Test 35 to 40 calls with the time cap kept at 8 min, and accept only if the mean stays at or below 4.9 min on the scorer's hardware.
3. **"Right file, wrong fix"** (5/12 v0 failures): require reproducing the issue's example in `/tmp` before editing, and use `t.py` after editing. Measure with the trace buckets.
   - devab1 v2 (Oct 12): 44 failed runs edited a file of the reference fix. Their patches are small: median 11 changed lines against the reference's 32, and many are 1–2 lines where the reference changes 20–100. About 10 missed a second source file the fix needed (most other "missed" files are changelogs and docs). So v3 should push for finding every place the behaviour lives (callers, sibling implementations such as the pandas-like and polars backends) and for implementing the whole interface an `_interface` task specifies, not for more exploration.
   - In `kit/` for v3 (the tested bundles keep their copies): `show FILE NAME` ends with the other functions of that name outside tests (at most 8), at no extra call; and a near-miss `edit` (one lost backtick showed as "100% similar", so the model resent the same SEARCH) now names the differing lines.
4. **Sampling:** temperature 0.2 vs 0.6, and thinking budget 4096 vs 2048 (time).

### W3. Budget policy (for every candidate)

- **Runtime model:** total ≈ 15 min fixed + N × (0.5 min setup + mean agent time). Each task's agent time is its natural finish or the cap, whichever comes first.
- **Stress test:** take each configuration's time distribution from dev-set runs, then raise the share of tasks that hit the cap to the level of the hardest repository. Hidden tasks look harder: about 0.2 on the leaderboard vs about 0.36 locally.
  - The stressed estimate must stay at or below 11 h with N = 125.
- **Pair a time cap with a tool-call cap.** A scored run with 8 minutes and 28 calls finished in time, and so did 6 and 7 minutes with 40 calls (v4 and v4-7m, dev projections 12.0 and 12.7 hours). A faster agent can afford a longer cap.

### W4. LoRA (started Oct 17 at the user's go-ahead; go/no-go at gate G3)

**Model facts (read Oct 11 from the Kaggle model files, saved in `~/gemma4-work/model_info/`):**
- `Gemma4ForConditionalGeneration`: 60 layers, hidden 5376, 32 query / 16 KV heads, head_dim 256, MLP 21504, vocabulary 262,144. Sliding-window attention (1024) with full attention in every sixth layer. The full-attention layers have head_dim 512, 4 KV heads and V = K (`attention_k_eq_v`).
- The served weights are compressed-tensors `pack-quantized` int4: symmetric, group size 32, on every text Linear. The vision tower is not quantized.
- **Training base:** `google/gemma-4/transformers/gemma-4-31b-it-qat-q4_0-unquantized/2` (62.6 GB bf16), the base the host recommends for adapters (forum 748287). The host also confirms (749528) that the scorer applies adapters with the same patched vLLM 0.19.1 as the wheelhouse; the sample adapters touch only layer 0, which is why they barely change outputs.

**What we know about the pieces (Oct 17):**
- **Serving:** vLLM serves our PEFT format (a random rank-16 adapter changed the 12B's output and cost 13% decode speed). On full-attention layers vLLM loads K's weights into the V slot, so an adapter must give those layers a v_proj copy of its k_proj pair. On the 31B a rank-16 adapter costs 10% of decode speed and rank 64 costs 18% (Oct 17), roughly the effect of cutting a 6-minute cap to 5.4 minutes, worth about 2–3 points in our replays; the adapter has to win that back first.
- **Training compute:** Tunix 0.1.7 (Google's JAX post-training library) has the Gemma 4 31B, loads Hugging Face safetensors directly, applies LoRA with qwix, and has TPU flash attention with the sliding window. That puts training on the TPU quota (v5e-8: 8 × 16 GB; 20 h a week, unused) and keeps the GPU quota for generating data and evaluating. `tools/tpu_cpu_test.py` checks the trainer on CPU with a tiny Gemma 4: Tunix against Hugging Face, the exported adapter against PEFT, and a training run (Oct 19, after the probe failed). Memory and step times on the TPU are known only after the first real session; the trainer logs them.
- **Training format:** an agent step renders as one long model turn: thought channel, tool call, `<|tool_response>` (an end-of-sequence id), the tool's response, the next thought. ADK sends earlier thoughts back (`reasoning`), so a whole trajectory trains as one sequence, cut where compaction rewrote the history. `kaggle_eval.py --log-llm` logs every request and response with vLLM's exact prompt and output token ids, so sequences need no re-rendering.
- **Teacher data, examined and set aside:** `nebius/SWE-rebench-openhands-trajectories` (CC-BY-4.0, Qwen3-Coder-480B, an Apache-2.0 open model) has 32k resolved trajectories, but they follow OpenHands' phased style: median 56 tool calls and about 35k tokens after our output limits; only 136 resolve in 30 calls or fewer. Imitating them would teach a slower agent than the 6–8 minute cap allows. Closed-model outputs (Claude, GPT) stay out: their terms forbid training competing models, and the host hasn't ruled on it (749585).

1. **Smoke test:** the 31B decode benchmark with random rank-16 and rank-64 adapters is done (Oct 17). The CPU test replaced the TPU probe's memorization check: the export matches PEFT to 5e-7, and vLLM loaded adapters of the same format. What remains is checking on 4×L4 that vLLM with l1 gives the held-out loss the trainer measured (prompt logprobs), then one real submission of an adapter before any final candidate relies on LoRA.
2. **Data: our own successful runs (rejection-sampling self-distillation).**
   - Training pool: 1,000 SWE-rebench tasks (2023–2025) from 772 repositories that neither the dev set nor the public tasks use (`tools/pick_trainset.py`), built on eight CPU notebooks `g4agent-trainset-<k>` (started Oct 17), then checked like the dev set (reference passes, empty fails).
   - Run v4 (temperature 0.6) on the valid tasks with `--log-llm`, and keep resolved runs, preferring the shorter ones.
   - The bottleneck is GPU time: about 40 runs per 4×L4 hour, so a week's quota gives at most about 600 runs (about 200 resolved). If vLLM-TPU serves the model faithfully, `tools/tpu_gen.py` adds runs from the separate TPU quota. A rented GPU would make generation cheap (a few dollars per hundred runs); that is a separate decision for the user, with costs, once the free pipeline works end to end.
3. **Training:** rank 16–64 on all attention and MLP projections, loss on the model's own tokens only (thoughts, tool calls, end tokens), on the TPU.
4. **Evaluation:** compare with the same bundle without the adapter on the unseen-repo dev set, on the same tasks. Ship only if it gains at least 3 percentage points after its speed cost. The l1 notebook (one 4×L4 session, about 8.6 quota-hours):
   ```
   tools/make_eval_notebook.py agents/v4-l1 --tasks env/devset_valid.txt --slug g4agent-l1eval \
     --dataset jarski/g4agent-adapter-l1 --adapter l1=datasets/jarski/g4agent-adapter-l1 --dataset jarski/g4agent-sft-gen1 --dataset jarski/g4agent-sft-gen2 \
     --kernel-source jarski/g4agent-devset-0 --kernel-source jarski/g4agent-devset-1 --kernel-source jarski/g4agent-devset-2 \
     --bench '--no-base --ranks --levels 1 --lora-levels 1 6 --gpu-mem 0.7 --adapter l1=/tmp/run/bundles/v4-l1/adapters/l1 --nll /kaggle/input/datasets/jarski' \
     --gate-tps 30 --gate-nll l1=0.02 \
     -- --arm l1=/tmp/run/bundles/v4-l1 --isolated --verify --devsets '**/devset' --workers 6 \
        --time-scale-bench /kaggle/working/bench/summary.json --log-llm --max-hours 3.7 --skip-install --out /kaggle/working
   ```
   `--gate-nll` stops it before the runs unless vLLM, serving l1, scores the trainer's held-out sequences at least 0.02 nats per token better than without l1 (the trainer logs the same loss before and after training). Those are 16 sequences of 6 tasks across gen1 and gen2, chosen by the same hash of the task name. Then `capsim.py <l1 run> --r1 <l1's speed alone> --vs v4dev --vs-r1 34.7`.
   One pass per arm is weak evidence. About 15% of tasks flip between identical runs, so on 125 tasks the net difference between two equal arms has a standard deviation of about 4 tasks, while +3 points is 4 tasks. **More passes come from the TPU:** vLLM-TPU can't serve a LoRA for Gemma 4, but it serves the adapter merged into the bf16 weights (`tools/merge_lora.py`; Oct 20). `tpu_gen.py --phase` then runs an A/B in one session: the merged adapter (time scale from the scorer's speed with it, 31.4 tokens/s), then the bf16 base, on the dev set, about 4 agents each. The GPU run still measures what only the scorer's stack shows: decode speed with the adapter and the held-out loss gate.
5. **Second round:** resample with the LoRA and retrain. On the TPU this needs no GPU at all: the session that trains an adapter can generate with it merged right after (tg2 does, Oct 20).

### W5. Parallel branches (optional experiment, Oct 27–Nov 6)

With one agent on the GPUs, 4×L4 decodes far below its batch capacity.
- Measure per-token latency with 1, 2 and 4 concurrent sequences.
- If two streams add less than 20% latency, test a `ParallelAgent` with two read-only localizers that use different strategies and feed one fixer.
- Branches share one sandbox, so only read-only work can run in parallel.
- **ADK 1.36 bug (Oct 11):** `ParallelAgent` can crash once compaction runs while branches interleave (see section 2). Keep parallel phases short, below the 14k-token compaction threshold, or drop W5.
- **What the Oct 11 data says:**
  - Upper bound for best-of-2: v0 and v1 together resolve 30 of the 60 public tasks, against 24 and 26 alone. A perfect selector would gain about 7 points; a realistic one perhaps half that.
  - Concurrency costs: 3 concurrent sequences decode at ×1.25 per token, so three branches get about 80% of a single agent's time each.
- **Mechanics, from reading ADK 1.36 and swegemma 0.2.11:**
  - `ParallelAgent` runs its sub-agents concurrently, each on an isolated event branch, and merges their events into the session.
  - The tool-call budget and `max_turns` count calls across all branches.
  - Only the final step may call `submit_patch`.
  - Branches that edit need their own git worktrees, and their tests must import the worktree, not the editable install that points at `/workspace`.
  - If the session times out before the final step, only edits made in `/workspace` count. So one branch should work there directly.
- **Estimate from our own runs (Oct 22): about +1 point, not worth building now.**
  - Best of two: gen1 (GPU) and tg1 (TPU) each ran v4 once on the same 278 training tasks. They resolved 127 and 117 alone, 139 together, and 105 both. On the 34 tasks where exactly one run resolved, a selector with no model call picks the resolved run 27 times. It prefers a non-empty patch, then a run that finished on its own, since capped runs almost never resolve. That is +3.6 points over one run.
  - The cost: two sequences at once decode at 31.0 tokens/s each instead of 34.7 (v4dev's benchmark: ×1.13; ×1.32 at 3). That is like cutting the 6-minute cap to 5.3 minutes, worth about 2–3 points. Each task would also last as long as its slower branch, which hurts the 12-hour budget.
  - A way around the ADK bug, if this is ever revisited: run each branch as an `agent_tool` (`AgentTool` runs its agent in its own in-memory session with the parent's plugins, so tool calls, model calls and the time cap still count). Tool calls from one model turn run concurrently, and the file tools accept worktrees under `/workspace/.git/`. The catch: those sessions have no compaction, so a long branch eventually exceeds the 32k context.

### W6. Submissions and final selection

- **Pre-flight every bundle before spending a slot:** compile it, check the zip rules, and run 3 tasks on GPU. A malformed bundle costs about 1.5 days of queue.
- **Decide on dev-set evidence.** Use the leaderboard for runtime safety and coarse confirmation. Trust a leaderboard difference only if it is 4 tasks or more, or agrees with local results.
- **Keep one submission in flight at all times,** queuing the next candidate as soon as the previous one is scored.
- **Final picks:** Kaggle counts the better private score of the two.
  - Choose the two configurations with the highest expected private score by local evidence, shrinking public scores toward the local estimates.
  - If a LoRA and a non-LoRA configuration are close, pick one of each.
- **Freeze new ideas on Nov 25.** In the last week, only re-run the final candidates.

## 5. Timeline and gates

| Dates | Focus | Gate |
|---|---|---|
| Oct 10–16 | W1 infrastructure. Submit v0, the public contract-first configuration unchanged, to test the pipeline and get a reference score. Start the helpers. | **G1 (Oct 16):** evaluation machine running, public set repaired, v0 scored or queued |
| Oct 17–23 | Unseen-repo dev set, helpers and prompt v1, budget model | **G2 (Oct 23):** v1 at least 4 points above v0 locally; submit v1 |
| Oct 24–Nov 6 | LoRA smoke test, data generation, LoRA v1; parallel-branch experiment | **G3 (Nov 6):** LoRA v1 vs v1 on held-out repositories decides whether to continue |
| Nov 7–20 | LoRA v2 or agent v2; runtime stress tests; shortlist | **G4 (Nov 20):** two final candidates, each scored once without timing out |
| Nov 21–25 | Safety fixes only; Nov 28: small-model prize check (decision 5) | — |
| Nov 26–Dec 2 | Re-run finals if slots allow; select the two finals | Select by Dec 2, 23:59 UTC |

## 6. What we won't do

- Tune temperature or top-p on the leaderboard.
- Add orchestration such as an analyzer plus coder split without a gain measured on the same tasks. The one measured analyzer gain was 1 of 129 tasks (746250).
- Use graph tools.
- Train a LoRA only on the 129 public tasks, whose repositories aren't in the hidden set.
- Raise time or call caps without running the budget model.

## 7. Risks

| Risk | Mitigation |
|---|---|
| Going past 12 h zeroes the submission | Budget model plus stress test. Every new configuration class, such as the first LoRA, gets a scored run before it can be a final. |
| The host changes the harness mid-competition (it happened on Oct 8) | Re-download the wheelhouse weekly, rerun a small regression panel after each change, and watch the forum. |
| Queues get longer near the deadline | Front-load submissions so both finals are scored by Nov 20. |
| Overfitting to fastapi and rich, which make up 115 of the 129 public tasks | Decide on the combined dev set, weighted toward unseen repositories. |
| The LoRA doesn't pay off | Gate G3; the agent track continues independently. |
| TPU queues: in Oct 2026 a v5e-8 session can wait 8–14+ hours to start (forum 745817; free TPUs are popular for serving LLMs), and Kaggle allows one TPU session at a time | Make each TPU session count: training first, generation only when no training is waiting. Fallback: LoRA training on 4×L4 (QLoRA with FSDP, about 3 quota-hours for 2 M tokens × 2 epochs, unbuilt), or a rented GPU (the user's decision). |
| Kaggle GPU quota runs out (about 15 h of 4×L4 a week per account) | Experiments ordered by the priors in section 3, parallel workers for A/B runs, teammates' quotas, and a paid GPU only from G3. |
| Better-funded teams | Our edge has to come from rigor and efficiency, not from more compute. |

## 8. Decisions needed from you

1. **GPU budget:** decided Oct 10: start on Kaggle's free 4×L4 quota and spend nothing until G3. If the LoRA goes ahead, expect about $200–400 for trajectory generation and training on a rented GPU.
2. **LoRA track:** prepare during week 2 and make the final call at G3.
3. **Team:** decided Oct 21: solo, no team merge (deadline Nov 25).
4. **Paper track** (optional, due Nov 12): decided Oct 21: revisit around Nov 8, a few days before the deadline, and write one only if we have something worth saying by then.
5. **Small-model prize** (announced Oct 20, [751104](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/751104)): $10,000 for the best private score with Gemma E2B or E4B, but only if that submission is one of our two final picks. A second final pick on the 31B is worth about one to one and a half tasks of private score in expectation (the better of two noisy runs counts, and identical zips have scored 0.22, 0.17 and 0.15), which can decide gold. I recommend not entering for now, and revisiting in mid-November with the host's small-model standings: if our 31B is far from gold by then, a small model may be the better use of the second pick. Decided Oct 21: not a focus; check around Nov 28, a few days before the final deadline, whether we have a small-model submission worth one of the two picks.

I can build the tooling for W1–W3, the agent and the analysis. You provide the GPU account and approve each submission.

## 9. This week (updated Nov 23)

Scores so far: v0 0.15, v2-6m 0.12, 0.17 (10/58) for each of **v4** (Oct 19), **v4-7m** (Oct 25) and **v4-tb1024-7m** (Oct 26), **v5 0.20** (12/58, Oct 28), **v4-tb1024-8m 0.15** (9/58, Nov 2) and **v6-8m 0.17** (10/58, Nov 4), all runtime-safe. v3 showed no gain in its pre-flight. On Nov 2 we rank 290 of 4,381. Gold is the top 18: one team has 0.29, 8 have 0.24 and 61 have 0.22, so a new entry needs 0.24 (14/58).

1. **LoRA track (W4), started Oct 17:**
   - Done: the v4 dev baseline, the training pool (388 valid tasks from 334 repositories, `env/trainset_valid.txt`), `tools/sft_data.py`, and gen1: 127 resolved runs, 217 training sequences (2.62 M tokens) in the private dataset `jarski/g4agent-sft-gen1`.
   - The TPU probe got its TPU after 44 h in the queue and failed its install in 37 seconds (Oct 19). The trainer had the same pins, and three more bugs that would each have wasted a session; all are fixed and covered by the CPU test (log).
   - The combined session `g4agent-tpu-tg1` (Oct 20) installed everything, but its training ran out of memory while loading the checkpoint (fixed and covered by the CPU test; log). Its generator made 434 runs in 7.5 hours, 182 of them resolved. That gave gen2: 292 sequences, 3.43 M tokens (`jarski/g4agent-sft-gen2`). At equal caps its runs resolved as many tasks as the GPU's (log).
   - tg2 (Oct 21) got its TPU after 24 hours in the queue and trained nothing: the checkpoint took 70 minutes to load and no length bucket fit in memory, then the generator failed its install. A compile-only memory check on free CPU kernels found the causes, and the fixes fit every bucket (log, Oct 22).
   - The second training pool is checked: 256 valid tasks from 108 repositories (`env/trainset2_valid.txt`), 644 in both pools.
   - Done: `g4agent-gpugen3` (GPU, Oct 22) ran v4 on the second pool with the GPU quota left before the Oct 24 refresh. It resolved 62 of 159 runs, which gives 98 training sequences (1.20 M tokens; log). l1 can't arrive before the refresh, so its GPU evaluation moves to next week's quota.
   - tg3 (Oct 23) got its TPU after 30 hours in the queue and **trained l1 without trouble**: every bucket fit, two epochs took 1.2 hours, and the held-out loss was 0.113 after epoch 1 and 0.116 after epoch 2. Then the generator's int4 server ran out of HBM while compiling, and Kaggle cancelled the session during the bf16 fallback, for no reason it gave. **A cancelled session saves no output files, so l1 was lost** (log).
   - Done: `g4agent-tpu-l1` (Oct 24) trained l1 on gen1 + gen2 + gen3 (607 sequences, 7.2 M tokens) in a session of its own, which completed and saved both epochs. Its held-out loss stayed at the base model's (0.1186 before, 0.1200 after epoch 2), which can't decide anything: only resolve rates can rank l1 (log). l1 = epoch 2, staged as `jarski/g4agent-adapter-l1` (bundle zip `v4-l1.zip` checked).
   - **l1 resolves fewer dev tasks than v4 (32 vs 40 of 125 at 6 minutes) and won't ship** (`g4agent-l1eval`, log Oct 24). It thinks about a third longer per call, and the likely cause is a flaw in `sft_data.py`'s masked mode: the token that ended each thought got no loss in all but the last step of each chain. The TPU A/B (ab1, cancelled) isn't worth redoing for l1.
   - **l2 doesn't beat tb1024, so it won't ship** (log, Oct 26). `g4agent-tpu-l2` trained it (completed Oct 25), and `g4agent-l2eval` ran tb1024 with l2 on 114 of the 125 dev tasks. At equal caps it resolved 35, 41, 44 and 45 tasks at 5, 6, 6.5 and 7 minutes, against tb1024's 39, 43, 44 and 44. Its calls are still longer than the base model's, though less so than l1's. G3 (Nov 6) decides whether the LoRA track goes on; gen5 (queued) adds data for a possible l3.
   - `g4agent-tpu-gen4` (v4 on the int4 weights over both training pools) was cancelled by Kaggle 35-40 minutes in and gave no runs (log, Oct 24). **`g4agent-tpu-gen5` completed** (Oct 27) on tg1's setup: bf16 weights, environments built after the benchmark, the first 400 tasks of gen4's order (`env/tpugen5_tasks.txt`: 97 never attempted, 295 never resolved, 8 resolved). It ran all 400 and resolved 70 (log, Oct 27), data for an l3 if G3 continues the track.
2. **The strongest public agent against v4: done.** pub5 (public 0.22–0.24) resolves no more dev tasks than v4 at equal caps (40 vs 35 at 6 minutes; log, Oct 24), so v4 stays the base and l2's data keeps v4's prompt.
3. **Runtime probe: v4-7m scored 0.17 within the 12-hour limit** (ref 57605961; submitted Oct 24 20:19 UTC, scored by Oct 25 17:01). So a 7-minute cap fits at a 12.7-hour dev projection, and v4-7m is a valid final: 10/58, the same as v4 at 6 minutes (log, Oct 25).
4. **Thinking budget 1024 resolves as many dev tasks as v4 or more, in less time** (`agents/v4-tb1024`, `g4agent-tb1024`; log, Oct 24). At equal caps it resolved 41, 43, 45 and 46 of 125 at 5, 5.5, 6 and 6.5 scorer-minutes, against v4's 35, 38, 40 and 42. That is one run each, and p = 0.21–0.45. It took 4–7% less time per task: 11.5 hours projected at 6 minutes, against v4's 12.0. **`v4-tb1024-7m` scored 0.17** (ref 57641828, 10/58, the same as v4 and v4-7m): tb1024 at 7 minutes, 12.2 hours projected, under v4-7m's 12.7 (log, Oct 26).
5. Decided Oct 21 (section 8): no team merge; the paper track is revisited around Nov 8, the small-model prize around Nov 28.
6. **v5: check the fix before submitting** (log, Oct 26). Every dev run had 1–6 patches that passed the issue's new tests but broke existing ones, mostly on the same tasks, and no run tested the changed code's test file whole. Partial fixes were also submitted without running the issue's example. `agents/v5` is v4-tb1024-7m with a prompt that asks for a complete change, runs the issue's example and the changed code's test file after the edit, and fixes what fails. **The TPU A/B `ab2` found no gain** (log, Oct 28): on the 39 tasks it covered (all 26 regression-prone), two passes of each bundle resolved 11 for tb7 and 11 for v5 at 7 minutes, and v5's patches broke existing tests as often (27 runs vs 26). Its checks ran, but where they caught a broken test, the fix ran out of time or calls. They also cost time: more runs hit the caps and more patches were empty. **On the GPU (`g4agent-v5dev`, Oct 31) it resolved fewer dev tasks than tb1024: 38 vs 46 at 7 minutes** (p = 0.10; log, Oct 31). Its checks cost calls and time, and its patches broke existing tests no less often. **v5 scored 0.20** (ref 57706067, 12/58, our best public score; log, Oct 28), so its checks fit in 12 hours at 7 minutes. Weighing the dev runs, ab2 and the public scores, v5 and v4-7m are about equal as the second final beside v4-tb1024-7m; v5 stays a final for now.

7. **G3, decided early (Oct 31): the LoRA track stops.**
   - l1 lost 8 dev tasks to v4. l2 tied tb1024 at 6.5–7 minutes and lost at 5–6.
   - An adapter costs 8–10% of decode speed on the scorer, which it has to win back first.
   - On the forum nobody reports an adapter beating its base model over repeated runs (753793, 752797).
   - gen5's 70 resolved runs stay unused. The TPU can't test thinking budgets, so this week's TPU quota goes to the v6 A/B (item 8).
8. **This week (Oct 31–Nov 7):**
   - **GPU runs on the 125 dev tasks.** Kaggle cancelled the A/B `g4agent-ab3` (both bundles below in one session) twice, so each runs alone:
     - **Done: thinking budget 512 (`agents/v4-tb512-7m`) resolves fewer than tb1024: 39 vs 46 at 7 minutes** (p = 0.17; log, Oct 31). It saves 8% of the time per task, which doesn't pay for the tasks: tb1024 at 6 minutes projects the same runtime and resolves 45. tb1024 stays.
     - **Done: tb7 run again (`g4agent-tb7r`) resolved 48 of 125 at 7 minutes, against 46 on Oct 24** (log, Oct 31).
       - Its lead holds: on the same day tb512 resolved 39 and v5 38.
       - The two sessions disagree on 18 tasks, which matches the noise we assumed.
       - At 7 minutes tb7 averages 47 of 125 (38%), against 44 for v4, 39 for tb512, 38 for v5 and 35 for pub5.
   - **Submitted Oct 31 at your request: `agents/v4-tb1024-8m`, tb7 with an 8-minute cap** (ref 57849697, 20:15 UTC).
     - Replayed at 8 scorer-minutes, tb7r resolves 51 of 125 instead of 48. The other two runs with caps past 8 minutes gained 1 (tb512) and 2 (v5) tasks from 7 to about 8.5 minutes.
     - The runtime fits, judging by bundles that have already scored. At 8 minutes tb7r averages 5.05 scorer-minutes per dev task. v4-7m averaged 5.24 and v5 5.48 at 7 minutes, and both finished within 12 hours.
     - Nothing changes before the cap, so the dev replay applies unchanged.
     - Zip `~/gemma4-work/submissions/v4-tb1024-8m.zip` (sha256 a4438a4f…), checked.
     - **It scored 0.15 (9/58) within the 12-hour limit** (COMPLETE by Nov 2, 05:38 UTC; log). So 8 minutes fits at a dev mean of 5.05 scorer-minutes per task.
     - 9 against tb7's 10 is within noise: a difference between two runs on the same 58 tasks has σ ≈ 2.5 tasks. The dev replay's +3 of 125 stays the better evidence, so tb8 replaces tb7 as a final, by a small margin.
   - **TPU A/B ab4: v6 resolved more dev tasks than tb7, and the gain is where the mechanism predicts it** (log, Nov 2). v6 keeps the issue verbatim in the system prompt, because ADK's compaction removes it.
     - At 7 minutes, two passes each on 101 tasks resolved 70 runs for v6 and 60 for tb7. v6 did better on 18 tasks and worse on 11 (p = 0.27), and both v6 passes beat both tb7 passes.
     - On the 49 tasks where a GPU run of tb7 had compacted before its first edit, v6 resolved 20 runs to tb7's 11. On the other 52 tasks the two tied, 50 to 49.
     - It costs about 3% more time per task.
     - **Done: the GPU run (`g4agent-v6dev`, Nov 7) shows no gain** (log, Nov 7). v6 resolved 46 of 125 at 7 minutes against tb7's 48 and 46. It showed none on the tasks where the TPU gains were either, and it took 5–9% more time per task.
     - **Done: the TPU A/B ab5 agrees** (log, Nov 4). It ran the 8-minute bundles, `agents/v6-8m` against v4-tb1024-8m, starting with the 24 tasks ab4 didn't reach (`env/tpuab5_tasks.txt`).
       - At 8 minutes v6-8m resolved 65 runs to tb8's 55: better on 15 tasks, worse on 7 (p = 0.13).
       - The gain was again on the tasks where tb7 compacts before its first edit.
       - Pooled with ab4: at 7 minutes 130 runs to 111 (26 tasks to 15, p = 0.12), and at 8 minutes 138 to 118 (25 to 12, p = 0.047).
   - **Call cap: TPU A/Bs ab6 and ab7 (pushed Nov 4).** They run v6-8m against `agents/v6-8m-50c` (50 tool calls instead of 40) on the 73 dev tasks where a v6 run reached 30+ calls (`env/tpuab7_tasks.txt`). At 8 minutes the call cap ends more runs than the time cap (log, Nov 4).
     - ab6 (pushed Nov 4, 06:21 UTC) used the 3.1 TPU hours left before the refresh: the first 40 tasks, two passes per bundle.
       - **Done Nov 5, too small to judge** (log, Nov 7). Its deadline stopped it after 24 tasks in all four arms. At 8 minutes v6-8m-50c resolved 11 runs and v6-8m 8 (p = 0.75).
     - ab7 follows after the refresh: three passes per bundle on all 73. Pushed Nov 6, 04:18 UTC, and queued, so it starts after the refresh with the full 8.4 hours.
       - Had it started before Nov 6, 23:42 UTC, it would have had no quota to run.
       - **Done Nov 7: no gain** (log, Nov 8). Its deadline stopped it after 58 tasks in all six arms. At 8 minutes v6-8m resolved 50 runs and v6-8m-50c 47 (p = 0.63).
     - **Pooled over ab6 and ab7, 50 calls resolved exactly as many as 40:** 58 runs each at 8 minutes, over 222 passes per bundle on 58 tasks (p = 0.80). Fewer runs hit the call cap, but the extra calls resolved nothing. 50c won't ship, and it gets no GPU check.
   - **Only submit a candidate that resolves more dev tasks than tb7.** tb7 at 8 minutes was the first, and v6-8m is the next (ab4).
     - **Submitted Nov 2 at your request** (ref 57922671, 22:09 UTC). Why now: 8 minutes fits, and the zip is checked. Otherwise nothing is queued until the GPU run on Nov 7. A submission doesn't make it a final, and it tests v6-8m's runtime early (about 5.2 minutes per dev task, against tb8's 5.05).
     - A long issue costs v6 twice in the first prompt (0.29 tokens per character, from ab4's logs). Issues over about 37,000 characters would then exceed the 24,576-token prompt limit. That is 6 of 6,542 SWE-rebench tasks, none of the 129 public tasks, and a lost task at most.
   - **Finals, for now: tb8 and v6-8m.** Neither is clearly ahead since the GPU run (log, Nov 7).
     - v6 leads on the TPU: 138 runs to 118 pooled at 8 minutes.
     - tb7 leads on the GPU: 51 to 48 at 8 minutes.
     - Combined, v6 gains about 3 of 125 dev tasks, which is not significant.
     - Both fit in 12 hours, and they scored 9 and 10 of 58.
     - Kaggle counts the better of the two finals, so two different bundles with equal means are the best hedge.
     - (Was: v6-8m first, unless the GPU run contradicts the TPU. It scored 0.17 (10/58) within the 12-hour limit; ref 57922671, log Nov 4.)
   - **Other second-final picks:** two sessions of one bundle disagree on as many dev tasks as tb7 and v4 do, so v4-7m or v5 would hedge no better than another draw of tb7, which has the higher mean. By the dev runs the order is tb7, then v4-7m, then v5. v5's public 12/58 against 10/58 is within noise.
   - Prompt changes have all tied or lost on the dev set (v1, v3, v5, pub5), so new ones need a mechanism the traces support.
9. **Next week (Nov 8–14):**
   - **Broken edit calls: `agents/v6-8m-ef`** (log, Nov 8). The model sometimes closes an `edit_file` string with a backtick, the call loses `old_string`, and the model resends it broken. v6-8m-ef adds two prompt lines against it.
     - TPU A/B ab8 against v6-8m, on the 75 tasks most prone to it, and the GPU run `g4agent-v6efdev` on the 125 dev tasks. Both were pushed Nov 7 at 23:29 UTC.
     - **Done: it backfired on the GPU** (log, Nov 8): more broken calls (299 against v6's 194) and fewer resolved tasks (43 against 48 at 8 minutes). It won't ship.
     - **Done: ab8 on the TPU went the other way** (log, Nov 13): 29% fewer broken calls, and 63 resolved runs to v6-8m's 56 at 8 minutes (p = 0.17). The GPU is the scorer's stack, so it still won't ship.
   - **Paper track: submitted Nov 10, closed Nov 12** (log, Nov 10). ab8 finished on Nov 10 but wasn't read before the deadline, so the paper doesn't mention it.
   - The 12.9 GPU-hours left on Nov 10 went unused before the Nov 14 refresh; ab8 used the TPU's.
10. **This week (Nov 14–20):**
   - **Where we stand (Nov 16):** 5,830 teams, so gold is about the top 21. One team has 0.29, 14 have 0.24, 100 have 0.22 and 509 have 0.20. Our best is 0.20 (v5, rank 333). The finals are tb8 and v6-8m.
   - **Queue risk:** several teams' submissions from Nov 9 have been pending for 4+ days, which blocks their next one (forum 747519, 758599). So any new final candidate goes in by about Nov 25, one at a time.
   - **Broken calls have little headroom left in tb8** (log, Nov 14). In tb8's own GPU runs, 5–8% of first edit attempts break, which touches 11–15 runs of 125. Those runs resolve nearly as often as the rest, so a perfect fix might gain 1–3 tasks. v5, v6 and v6-8m-ef break 2–3 times as often, and a thought cut off by the thinking budget is not the cause.
   - **GPU run 1, `g4agent-t03dev`: tb8 at temperature 0.3** (`agents/v4-tb1024-8m-t03`; pushed after the Nov 14 refresh).
     - Two mechanisms can be counted without the noise of resolved tasks: fewer broken calls, and fewer parsed edits that fail to apply. In tb7r, 25 of 310 parsed edits failed because `old_string` didn't match the file.
     - Compared at equal caps with tb7's two runs and v6dev.
     - **Done: worse on every count** (log, Nov 14). It broke 2–4 times as many calls (264 against 65 and 130), missed `old_string` as often (7.5% of parsed edits), and resolved 43 against tb7r's 51 at 8 minutes (p = 0.10), in more time (5.61 scorer-minutes per task against 5.05). It won't ship.
   - **GPU run 3, after run 2: tb8 at temperature 1.0** (`agents/v4-tb1024-8m-t10`, `g4agent-t10dev`), the model's own default. At 0.3 the model resent broken calls 96% of the time and repeated itself more, so 1.0 may break fewer. It pushes automatically when run 2 ends, with `--max-hours` cut to fit the quota left.
     - If it breaks clearly fewer calls and resolves at least as many tasks as tb7's runs at 8 minutes, in no more time, I'll propose submitting it. Submitting is your call.
     - **Done (log, Nov 14): no.** It broke more calls, not fewer: 166 rejected against the tb runs' 65–131, and 13.3% of first attempts against 4.7–8.0%, as at 0.3. It resolved 48 at 8 minutes against their 51, 47 and 44, in 5.33 scorer-minutes per task against 5.05 and 5.32. It won't ship, and the temperature stays at 0.6.
   - **GPU run 2, after it: tb8 with a 10-minute cap.** It is a third tb7/tb8 run, and it measures what minutes 8–10 add. Within one run that comparison has no run-to-run noise.
     - Replays so far give 0 to +3 tasks from 8 to 8.3–9.3 scorer-minutes (+7 over five runs).
     - If 9 minutes adds 2+ tasks and the mean stays at about 5.3 scorer-minutes or less, I'll propose submitting tb9. v5 and v6-8m both scored within 12 hours at 5.48–5.49. Submitting is your call.
     - **Done (`g4agent-tb10dev`, log, Nov 14): no tb9.** Replayed, it resolves 44 at 8 scorer-minutes, 45 at 9 and 10, and 46 at its 12.3-minute run cap. The mean goes from 5.32 to 5.53 minutes per task at 9. Its 44 at 8 against tb7r's 51, from the same bundle, also shows how noisy single runs are: t03's 43 is within that noise, though its broken calls and time are not.
   - **GPU run 4, now: a pilot of tb8 without earlier thoughts in the context** (`agents/v4-tb1024-8m-nt`, `g4agent-ntpilot`; log, Nov 14).
     - **Why:** with `include_thoughts: false` the model still thinks on every call, but its earlier thoughts are left out of every request. In tb8's runs they are about 20% of the prompt when ADK compacts, which it does at 14,336 prompt tokens. So compaction should come about 3–4 calls later and less often, keeping the issue and tool outputs in context longer.
     - **The risk:** the model may work worse without its earlier reasoning. The forum's 35 of 129 with "thought summaries off" was measured before adk-submission 0.2.13 changed what the setting does.
     - **The run:** it uses the 4.4 quota-hours left before the refresh, which would otherwise expire unused. It covers the 43 dev tasks that the seven GPU runs disagree on, most uncertain first (`env/ntpilot_tasks.txt`), and should get through about 30 of them.
     - **What it checks:** that the bundle runs, whether compaction comes later and less often, and whether resolves, broken calls or time per task get worse, against the reference runs on the same tasks.
     - **Done (log, Nov 14): compaction came later, but the model stopped thinking on most calls, and it resolved fewer tasks.** On the 35 tasks it reached it resolved 11 at 8 minutes. The seven reference runs resolved 12–20 of them, and a run like them would resolve 16.7. It won't ship.
   - **GPU run 5 (the full `g4agent-ntdev`) is cancelled,** since the pilot showed harm.
   - **Next week's 30 GPU-hours (from Nov 21) have nothing queued.** Every single-setting change to tb8 since tb1024 has tied or lost on the GPU. Without a new idea that the traces support by about Nov 22, or a small-model go-ahead, the quota goes unused and the finals stay tb8 and v6-8m. The Nov 16 review of other teams' write-ups and public notebooks found no such idea (log).
   - **TPU:** no A/B this week, since TPU A/Bs no longer decide on their own (log, Nov 13).
   - **Small-model check (Nov 28):** we have no small-model candidate. Building one would take an E4B dev run (a few quota-hours) and a scored submission before Dec 2, so it needs your go-ahead by about Nov 21. The small-model board (Nov 14) argues against it. 1,066 teams have an E2B or E4B entry, the best public score is 0.12, and E4B scores about 6 tasks of 58 below the 31B. So the prize would be a draw among dozens of teams, and it would cost one of our two 31B picks. I recommend not entering (log, Nov 16).
   - **Final selection: done on Nov 22.** You selected tb8 (ref 57849697) and v6-8m (ref 57922671) on the Submissions page (log, Nov 22). Left unselected, Kaggle would have picked by public score: v5 (0.20) and one of the four bundles at 0.17, leaving tb8 out. The selection can still change until Dec 2, 23:59 UTC, but only a new submission that beats one of them on the dev set would justify a change.
   - **Public repository: published on Dec 18 at https://github.com/jarski/gemma-4-developer-agent (log, Dec 18).** The steps below were followed.
     - **Your decisions (Nov 23):** the license is MIT, and the repository is created with the GitHub CLI once the results are live.
     - **Where things are:** `tools/make_public.py` builds `~/gemma4-work/public/gemma-4-developer-agent`, a separate one-commit snapshot. Its author is your GitHub no-reply address, so the commit links to your account without showing an email.
     - **Poll:** a scheduled task in the Claude Code session runs `tools/final_results.py` on Dec 3 at 02:23 EET, 24 minutes after the deadline, and then every 2 hours until the private scores are out. It runs only while that session stays open. In a new session, run the steps below by hand.
     - **Steps once `tools/final_results.py` exits 0** (`V=~/gemma4-work/venv/bin/python`, `OUT=~/gemma4-work/public/gemma-4-developer-agent`):
       1. **Result:** `$V -I tools/final_results.py --leaderboard` prints every submission's private score, our rank and the number of teams. If the downloaded board is still the public one, write "see the private leaderboard" with a link as the rank, and add the rank later.
       2. **Stop and ask you before publishing** if we rank 1–3 (prize winners owe the sponsor a license and a code delivery; rules, section 5), or if a result looks wrong.
       3. **Fill in:** the three private scores and the final rank in `public/README.md`, and the TODOs in `public/forum_post.md`. Add a log entry here with all eight private scores, and the final result to `README.md`. Commit.
       4. **Build:** `$V -I tools/make_public.py $OUT --replace`. It stops while the README has a TODO, or if its scan or check finds a problem.
       5. **Verify:**
          - `$V -I tools/make_public.py $OUT --check` must print `ok`, and show one commit and no remote.
          - Zip the two finals from the snapshot: `cd $OUT && $V tools/check_bundle.py agents/<name> --zip <scratch>/<name>.zip`. The sha256 must start with a4438a4f (v4-tb1024-8m) and 72bb74e8 (v6-8m), as the submitted zips do.
       6. **Publish:** `gh repo create jarski/gemma-4-developer-agent --public --source $OUT --remote origin --push --description "Our entry and measurement tools for Kaggle's Gemma 4 Developer Agent competition: agent bundles, a scorer replica for free Kaggle GPUs, an unseen-repo dev set and the results log."` Then check `gh repo view jarski/gemma-4-developer-agent --json url,visibility,licenseInfo`: public, MIT.
       7. **Forum post:** the Kaggle CLI and API can only read the forum. Give you the filled-in `public/forum_post.md` to paste as a new topic at https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion. The rules ask that shared code also be posted on Kaggle.
       8. **Close:** log it here, commit, delete the poll, and notify you with the result and the link.
     - **Later changes** go on top of the published history: commit here, run `make_public.py $OUT --update`, then `git -C $OUT push`.

## Log

- 2026-10-10: plan written. No submissions yet. Public leaderboard: top 14/58, gold line 12/58, 2,307 teams.
- 2026-10-10: **v0 submitted** (ref 57051717): the public contract-first bundle, unchanged (`agents/v0`, zip sha256 bd58da25…), via notebook `jarski/g4agent-submit` v1. Scored Oct 12: public 0.15 (see below).
- 2026-10-10: GPU decision: use Kaggle's free 4×L4 quota (30 GPU-h a week at a 2× rate, so about 15 h of 4×L4), and no paid GPU before G3.
- 2026-10-10: repaired public environment: 119/129 reference patches pass (stock 42/129); 2 of those pass with an empty patch, so the dev set has 117 tasks. `loc` prototype, with the whole issue as the query: hit@1 44%, hit@5 71%, hit@10 82% (first `git grep` hit: 20%).
- 2026-10-11: first two GPU runs failed before any agent ran. The pinned GPU image is Python 3.12 (the wheelhouse's vLLM stack is cp312); then a dataset version holding the CPython `.tar.gz` never appeared. Fixed by building sandbox venvs from a standalone CPython 3.13 shipped as `.tgz.bin`. Run 3 (v0, panel12, sequential then 3 workers) is running.
- 2026-10-11: kit and v1 built. `loc` with template boilerplate stripped: whole issue hit@1 57%, hit@5 79%, hit@10 84%; title plus key terms (closer to what the agent writes) hit@5 75%, hit@10 85%.
- 2026-10-11: **calibration (G1 timing), v0 on panel12, Kaggle 4×L4:**
  - One agent at a time: 6/12 resolved, mean 3.9 min per task (median 4.7, max 6.4), 7.6 s per model call. Projected runtime for 120 hidden tasks: 9.1 h.
  - Three workers: 5/12 resolved, 5.5 min per task, 9.5 s per model call (×1.25). Throughput ×2.2. Parallel A/B runs scale the time cap by 1.25.
  - vLLM startup: 6.6 min. The session used 3.0 quota-hours.
  - v0's waste:
    - 16% of tool calls fail (edits, mangled read_file arguments, write_file to /tmp);
    - 2/12 tasks loop on submit_patch until the 80-turn cap (about 50 extra calls each);
    - 5/12 edit the right file with the wrong fix.
  - v1's prompt now adds stop-after-submit and scratch-file rules.
- 2026-10-11: **A/B v0 vs v1, 60 public tasks** (`g4agent-ab1`, Kaggle 4×L4, 3 workers, time cap ×1.25; 4.7 h session, 9.4 quota-hours):
  - Resolved: v1 26/60 (43%), v0 24/60 (40%); 6 tasks only v1, 4 only v0, McNemar p = 0.75.
  - v1 wastes less: failed tool calls 117 vs 185; repeated `submit_patch` 1 vs 257 (7 tasks looped in v0); edited a gold file 44 vs 41.
  - Scorer-equivalent time per task: v1 4.54 min, v0 4.76 min, projecting 10.3 h and 10.8 h for 120 tasks. The panel's 9.1 h was optimistic.
  - How v1's runs end: 37/60 submit on their own (23 resolved); 15 hit the 28-call cap (1 resolved, 8 with no edit at all); 8 hit the time cap (2 resolved).
  - Time goes into decoding: about 35 tokens/s alone, 27.7 with 3 workers (the ×1.25). Calls over 2,048 completion tokens are 2% of calls but 21% of tokens, and come mostly from failing tasks.
  - Context compaction (ADK `LlmEventSummarizer`, run before a model call once the prompt passes 14,336 tokens) happens about once per task and costs about 30 s. It summarizes only text and thoughts: every tool output is dropped, which is why agents re-read the same code.
- 2026-10-11: the first dev-set check notebook waited 13 h in RUNNING before its code started (Kaggle preparing the three shard outputs as inputs, it seems), then was cancelled after 13 min of work. The re-push started within 3 minutes.
- 2026-10-12: **dev-set check** (`g4agent-devcheck` v3, isolated subprocess sandbox): 205 tasks built; 98 valid (reference passes, empty fails) from 72 repositories (`env/devset_valid.txt`); 106 fail even with the reference patch, and 1 passes empty.
  - About half of the reference failures are import or metadata errors for the package under test: the harness skips its editable install in the subprocess sandbox. Others need network, cloud credentials or runtime configuration.
  - Fix: run the harness's editable install in dev-set sandboxes, with build backends from the new private dataset `jarski/g4agent-build-wheels`.
  - Check v4 with the fix: **120 valid tasks from 92 repositories** (`env/devset_valid.txt`); 26 gained, 4 lost (slow tasks, probably timeouts with 8 workers on the notebook's 4 CPUs). The v3 list is kept in `env/devset_valid_v3.txt`.
  - Check v5 adds more build plugins (uv-dynamic-versioning, versioneer and others), logs each failed install's cause, and uses 4 workers: **125 valid tasks from 93 repositories** (`env/devset_valid.txt`), all of v4's plus the 4 slow ones and 1 more; 79 still fail with the reference patch.
    - Only 13 of the 79 have a failed editable install: 6 build-backend errors (cause hidden by `pip -q`), 4 compiled builds, 3 monorepos with no project at the root. The other 66 install fine and fail for other reasons (network, credentials, runtime configuration). Not worth more work: 125 tasks is more than one GPU session can run per arm.
- 2026-10-12: **dev-set A/B v0 vs v2 started** (`g4agent-devab1`): 98 valid dev-set tasks × 2 arms, 6 workers, time cap ×1.5, graded inline (`--verify`). The GPU machine has 48 CPUs and 198 GB of memory.
- 2026-10-12: **the host now allows Gemma 4 12B** (and the tiny E4B and E2B): one variant per bundle, same hardware and limits (forum 748287). `kaggle_eval.py` serves whichever model a bundle declares, with the scorer's `--hf-overrides` for the 12B. `agents/v2-12b` is v2 on the 12B.
  - Next GPU session (`g4agent-12b1`, ready to push when devab1 ends): a 12B decode benchmark, then v2-12b on 60 of devab1's tasks (`env/devset_ab60.txt`) under the same conditions as devab1 (6 workers, ×1.5, no editable install), to compare with devab1's v2 arm task by task.
  - The forum also reports that `ParallelAgent` can crash in ADK 1.36 (compaction across interleaved branches), which makes W5 risky.
- 2026-10-12: decode benchmark (`tools/kaggle_bench.py`: concurrency 1–8, with and without random LoRA adapters of rank 16 and 64) failed at vLLM startup in all three configurations. It ran while devab1 held the GPU, so it may have had no GPUs; the log kept only the start of the error. The bench now logs the GPUs and the error's tail, and runs as a cell of the next GPU session.
- 2026-10-12: `tools/capsim.py` replays a run under shorter time caps (a task cut at the cap stays resolved only if its last source edit came before it). Public A/B at 1.0 min of setup and grading per hidden task: v1 resolves 26/25/22/20/19 of 60 at caps of 8/7/6/5/4 min, projecting 11.3/11.0/10.6/10.0/9.1 h for 120 tasks; v0 resolves 24/24/21/21/19 (11.7 h at 8 min).
- 2026-10-12: **dev-set A/B v0 vs v2** (`g4agent-devab1`, 98 tasks from 72 repositories, 6 workers, graded on Kaggle; 5.5 h session, about 11 quota-hours):
  - Resolved: **v2 36/98 (37%), v0 31/98 (32%)**; 10 tasks only v2, 5 only v0, McNemar p = 0.30. On the 60 tasks of `env/devset_ab60.txt` they tie 23–23; v2's lead comes from the other 38.
  - **Six workers slow decoding ×1.78** (19.5 tokens/s per sequence against 34.7 alone), not the ×1.5 the time cap assumed. Both arms therefore had about 6.8–6.9 scorer-minutes, not 8. Later runs take the time scale from a decode benchmark in the same session (`kaggle_eval.py --time-scale-bench`).
  - Scorer-equivalent time per task (tool time plus model time / 1.78): v0 4.67 min, v2 5.06 min. Projected for 120 hidden tasks at 1.0 min of setup and grading each (`capsim.py`): v0 11.9 h, v2 12.6 h at their effective caps. v2 cut to 6.0 min: 33/98 and 12.0 h. The public consensus configuration (v0 at 8 min) fits in 12 h on the hidden set, so the dev set is at least as slow as the hidden set, and v2 at 8 minutes is not safe.
  - How runs end, v2: 59 end on their own (29 resolved), 10 at the 40-call cap (2), 29 at the time cap (5). v0: 42 on their own (20), 27 at the 28-call cap (5; 11 with an empty patch), 29 at the time cap (6). Empty patches: v0 20, v2 8.
  - **Decoding is the bottleneck:** v2's time-capped runs (30% of runs, about 40% of the time, 17% resolved) make only 31 model calls but produce 10.5k completion tokens against 7.0k. Calls over 2,000 completion tokens, mostly thinking that runs into the 2,048 budget and copies code back, hold 16% of all completion tokens. Tools take 4% of the time.
  - v2 failures by trace: edited a file of the reference fix but failed 43, looked at one but never edited it 12, never looked 7.
- 2026-10-12: **12B, first attempt** (`g4agent-12b1` v1): vLLM failed to start the 12B in both benchmark configurations ("Engine core initialization failed"), and the session was cancelled about 8 minutes in, not by us (the third unexplained cancellation; the two earlier ones hit dev-set check notebooks). The earlier 31B benchmark failure was different: the second concurrent session had only 2 GPUs ("World size (4) is larger than the number of available GPUs (2)").
  - Cause, from the checkpoint (read on a CPU notebook, `~/gemma4-work/model_info/12b/`): the 12B is a `Gemma4UnifiedForConditionalGeneration` checkpoint with `model.vision_embedder.*` weights. vLLM 0.19.1's `Gemma4ForCausalLM` skips only `audio_tower.`, `vision_tower.`, `embed_audio.` and `embed_vision.` weights, so `Gemma4Model.load_weights` raises KeyError on them. The scorer reportedly serves the 12B, so it must run a newer or patched vLLM.
  - `kaggle_eval.py` now patches the installed vLLM to skip those weights when serving the 12B (`VLLM_PATCHES`). Failed vLLM starts now log the root-cause lines, not only the closing traceback.
  - 12B text model: 48 layers, hidden 3840, 16 query heads, 8 KV heads (1 on full-attention layers, with k_eq_v), MLP 15360; otherwise the same design as the 31B.
  - Session v2 pushed with the patch, a 12B benchmark (base and rank-16 LoRA) and a speed gate: the run on 60 dev tasks starts only if the 12B decodes at least 45 tokens/s alone (the 31B: 34.7).
- 2026-10-12: **the 12B runs with the vLLM patch** (`g4agent-12b1` v2). The session sat 35 minutes in RUNNING before its code started, with quota running (about 1.2 quota-hours lost).
  - vLLM loads it in 308 s (190 s warm). **Decode: 66.6 tokens/s for one sequence, ×1.9 the 31B's 34.7.** Per sequence at 2/3/4/6/8 concurrent: 57.2/49.7/43.2/31.8/19.7 (slowdown ×1.17/1.34/1.54/2.10/3.39). First token after a 12k-token prompt: 3.9 s.
  - A random rank-16 LoRA in our PEFT format (132 MB) loads and changes the greedy output; it costs 13% (58 tokens/s alone, 39.7 at 4 concurrent).
  - The speed gate passed; v2-12b runs on the 60 tasks of `env/devset_ab60.txt` with a time scale of 2.31 (×2.10 at 6 workers, times 1.1).
- 2026-10-12: **v2 on the 12B vs the 31B** (`g4agent-12b1` v2: 50 of the 60 tasks ran before the 1.5 h limit; 2.6 h session, about 4 quota-hours):
  - Resolved: **12B 12/50 (24%), 31B 19/50 (38%)** on the same tasks; 2 only 12B, 9 only 31B, McNemar p = 0.065. Replayed at equal scorer-minute caps (`capsim.py --vs`): 10 vs 18 at 6 min (p = 0.021), 9 vs 11 at 5 min.
  - The 12B's speed goes into more, weaker calls: median 46 model calls against 29, read_file-heavy exploration (13.6 per task), and the kit's editor mostly ignored (21 kit edits against 101 `edit_file`). 29 of 50 runs end at the 40-call cap (10 of them with no edit at all); 16/50 patches are empty, against the 31B's 8/98.
  - Scorer time per task (trace-based): 5.5 min, against the 31B's 5.1, so it isn't cheaper either. Projected for 120 tasks: 12.1 h at a 6-minute cap, 13.6 h at 8.
  - The run's real slowdown at 6 workers was ×1.86, below the benchmark's ×2.10, so its agents got about 10 scorer-minutes instead of 8: a generous budget, not a short one. `--time-scale-margin` now defaults to 1.0.
  - **Decision:** the 31B stays the main track. The 12B comes back only as a LoRA base (W4), where its training cost is the attraction.
- 2026-10-12: prepared without GPU: `agents/v2-6m` (v2 with a 6-minute cap, the kit's nudges scaled to it), the runtime-safe 31B candidate for the next submission; and `agents/v3` (v2-6m plus a solver prompt asking for a complete change, `show.py` naming same-named functions, near-miss edit errors that name the differing lines, and `show.py` output cut to fit the 5,000-character tool limit so its notes survive). Both pass `check_bundle.py`; v3 passed a scripted smoke test in the Docker harness.
- 2026-10-12: **v0 scored: public 0.15 (9/58)**, 37–42 h after submission. It finished within 12 h, which confirms the runtime calibration: the dev set is at least as slow as the hidden set, so v2-6m's 12.0 h dev projection means about 11.6 h or less on the scorer. The score is 2 tasks below the 0.18 its parent configuration measured, within single-run noise. (The source notebook's title says 0.24, but its text calls that a plausible target, "not a measured score".)
  - Public leaderboard today: 2 teams at 0.24 (14/58), 5 at 0.22 and 13 at 0.20 make the top 20. Ties go to the earliest submission, so a new entry needs about 0.22 (13/58) for gold.
- 2026-10-12: **v2-6m submitted** (ref 57109107): `agents/v2-6m` (zip sha256 ddefb62c…), via notebook `jarski/g4agent-submit` v2. Scored Oct 13: public 0.12 (see below).
- 2026-10-13: **v2-6m scored: public 0.12 (7/58)**, about 30 h after submission, against v0's 0.15 (9/58). It finished within 12 h, so a 6-minute cap with 40 calls is runtime-safe on the scorer.
  - Two tasks apart on 58 is within single-run noise, and the dev set agrees there is no real difference: replayed at equal caps (`capsim.py --vs`), v2 vs v0 is 25 vs 27 at 5 min, 31 vs 28 at 5.5, 33 vs 31 at 6 and 35 vs 31 at 6.5 (98 tasks; p ≥ 0.42 everywhere).
  - So the kit, the 40 calls and the shorter thinking budget have not produced a measurable gain. Both our scores sit 4–6 tasks below the gold line (about 13/58).
- 2026-10-13: **v3 pre-flight** (`g4agent-v3pre`, pushed 19:51 UTC) with the 1.6 quota-hours that expire on Oct 17: v3 on up to 18 devab1 tasks (`env/v3pre18.txt`; about 12 will run), 6 workers, `--time-scale 1.8`, no editable install as in devab1. 12 of the 18 are tasks where v0 and v2 both failed after editing a file of the reference fix with a patch at most a third of the reference's size (the failure v3's prompt targets); 6 are tasks v2 resolved (4 of them v0 too), to catch regressions.
- 2026-10-13: **v3 pre-flight result** (28.7 min session, 1.0 quota-hour): 13 of the 18 tasks ran. v3 resolved **3/13 against v2's 4/13** on the same tasks in devab1, and **0 of the 9 targeted failures**. It lost `stanfordnlp__dspy-9478_interface`, which v0 and v2 both resolved. Decode slowdown ×1.67, scorer-equivalent mean 4.4 min per task.
  - **Two runs ended inside a model call cut off by the time cap** (395 s and 160 s of wall time lost), against 3 of 98 v2 runs and 4 of 98 v0 runs in devab1 (p ≈ 0.06). The "implement the whole contract" wording may invite one long generation. Tokens per call are otherwise similar (262 vs 234).
  - **Three runs ended with an empty patch** where v2 had edited a file of the reference fix: one runaway call after 4 model calls (`pyserde-682`), and two that explored until the cap without a source edit (`pennylane-9298` edited only a scratch file in the repo, `markdown-1587` only reproduced in `/tmp`).
  - Small sample, but nothing favours v3, so it is not a submission candidate. Prompt and kit changes have now twice failed to show a gain (v2 vs v0, v3 vs v2).
- 2026-10-17: **the user approved starting the LoRA track now** and committing as we go. Forum since Oct 13: the host fixed the 12B loading bug in the Oct 12 wheelhouse (so our drafted forum reply is obsolete), says adapters are applied correctly in scoring (749528), and points adapter training at the unquantized checkpoints (748287). Distillation from Claude or GPT outputs is unresolved (749585); we stay with open-weight or our own data.
- 2026-10-17: teacher trajectories examined (`nebius/SWE-rebench-openhands-trajectories`, 67k from Qwen3-Coder-480B, 32k resolved): too long for our cap (median 56 tool calls, about 35k tokens after our output limits; 136 resolve in 30 calls or fewer), so on-policy data from our own runs comes first (W4).
- 2026-10-17: pushed the TPU probe (`tools/tpu_probe.py`, TPU v5e-8, Tunix 0.1.7 with JAX 0.10.1) and the training-pool build (`tools/pick_trainset.py`: 1,000 tasks from 772 repositories; 8 CPU shards, 5 at a time, Kaggle's limit). `kaggle_eval.py --log-llm` now logs every model call with exact token ids.
- 2026-10-17: **`agents/v4`, the LoRA track's base bundle:** v0's single agent and prompt (no kit, no setup step; the kit showed no gain) with 40 calls, 6 minutes, edit by call 15, thinking budget 2048 and temperature 0.6, so repeated samples differ. Training data comes from runs of exactly this bundle. `--log-llm` passed a smoke test through the real harness (ADK, LiteLLM, the proxy, the mock model).
- 2026-10-17: GPU session `g4agent-v4dev` pushed (21:00 UTC): decode benchmark of the 31B without LoRA and with random rank-16 and rank-64 adapters, then v4 on the 125 valid dev tasks (6 workers, time scale from the benchmark, graded inline, `--log-llm`). It gives the baseline the LoRA must beat at G3 and real logs to test `tools/sft_data.py`. The 12B benchmark of Oct 12 showed a LoRA-enabled server serving requests without an adapter at full speed (66.96 vs 66.95 tokens/s), so a later base-vs-LoRA A/B can share one session if the LoRA arm comes first (vLLM loads the first arm's adapters).
- 2026-10-17: **31B LoRA decode cost** (`g4agent-v4dev` benchmark, random adapters on all seven projections, served like the scorer serves a bundle's; the scorer sets `--max-lora-rank` to the adapter's rank rounded up to 8/16/32/64/128): one sequence decodes at **35.1 tokens/s without LoRA, 31.4 with rank 16 (−10%) and 28.6 with rank 64 (−18%)**. At 2 and 4 concurrent the cost shrinks (rank 16: −9%, −8%; rank 64: −15%, −12%). Requests without an adapter on the LoRA-enabled servers ran at full speed (34.6–34.9). So a rank-16 adapter must win back about 10% of the decode time, roughly a 6-minute cap cut to 5.4, before it gains anything; rank 64 costs nearly twice that. In this benchmark six concurrent requests slow decoding ×2.08 (16.9 tokens/s per sequence); devab1's agent runs measured ×1.78 at six workers.
- 2026-10-17: training-pool build: shards 0–2 built 97, 90 and 96 of their 125 tasks (75%); shards 3–7 are running. The gold/empty check notebooks (`g4agent-traincheck-a` for shards 0–3, `-b` for 4–7) are pushed automatically as their shards finish.
- 2026-10-18: **v4 dev baseline** (`g4agent-v4dev`: 226 min of runs, 8.6 quota-hours): **46/125 resolved (36.8%)**. The cap was 12.5 wall-minutes (6 × the benchmark's ×2.08 slowdown), but the run's own decode slowdown was ×1.70, so the agent effectively had 7.4 scorer-minutes.
  - Replayed at shorter caps (`capsim.py`): 40/125 at 6 scorer-minutes, 35 at 5 and 30 at 4.
  - On the 98 tasks shared with devab1 (Oct 12, run without the editable install), at 6.5 minutes: v4 36 vs v0 31 (p = 0.27) and v2 35 (p = 1.0). So v4 is at least as good as both and is the LoRA baseline. Compare a LoRA run with it at equal caps (`capsim.py --vs`).
  - How runs ended: own finish 89 (44 resolved), call cap 13 (2), time cap 23 (0). Median 25 model calls and 22 tool calls; 10 empty patches.
  - The logs as training data:
    - vLLM's output ids include the stop token.
    - The chat template re-renders 99% of steps differently from what the model generated: it adds a newline after every thought, and the model copies it, so thoughts end in ever more newlines (22 in one run). In about 4% of steps it also sorts the tool-call arguments.
    - So `sft_data.py` now trains one sequence per chain in its inference-time context and leaves the differing tokens (2%) out of the loss (`--mode masked`).
    - 14 runs called `submit_patch` again and again until the turn limit. The harness ends a session only on a plain-text reply after a submit. Those calls are cut.
    - The 46 resolved runs give 90 sequences, 1.14 M tokens, 364 k of them targets (32%): about 8 k target tokens per resolved run.
  - A private dataset `jarski/g4agent-llmlog-v4dev` holds 12 task logs for the TPU kernel's replay check.
- 2026-10-18: **training pool checked** (`g4agent-traincheck-a/-b`, CPU): of the 1,000 picked tasks, 761 built and were graded, and **388 are valid** (reference passes, empty patch fails), from 334 repositories (`env/trainset_valid.txt`). The reference patch fails on 370, mostly environment problems in our isolated sandbox; 3 pass with an empty patch.
  - `g4agent-gen1` v2 pushed (04:15 UTC): v4 on the 388 tasks in shuffled order (`env/gen1_tasks.txt`), 6 workers, time scale 1.75, graded inline, `--log-llm`, 5.5 h of runs (about 12 quota-hours, about 220 runs). Version 1 stopped after 10 minutes because nothing installed the wheelhouse: it passed `--skip-install`, which only works after a benchmark cell. `make_eval_notebook.py` now refuses that combination.
  - Kaggle runs one batch TPU session at a time, and a queued session counts. So the TPU generator `g4agent-tpugen1` was refused while the probe waits for a TPU; it goes next. It runs the same tasks in reverse order (`env/tpugen1_tasks.txt`), three runs each, every task once before any twice, with 24 agents for 7 h.
- 2026-10-18: public leaderboard: 2 teams at 0.24 and at least 18 at 0.22, so gold needs 0.22 submitted early or 0.24 (14/58). Forum: submissions with a skill or more than one agent have scored 0.00–0.05 since about Oct 16 (750350, no host answer yet). v4, a single agent without skills, is not affected; v1–v3 would be.
- 2026-10-18: **gen1** (`g4agent-gen1` v2: 347 min of runs, about 11.6 quota-hours): v4 on 278 of the 388 training tasks before the time limit, **127 resolved (45.7%)**. Runs ended on their own 210 times (120 resolved), at the time cap 53 (none resolved, 21 empty), at the call cap 15 (7 resolved); 26 empty patches; median 4.15 scorer-minutes per run.
  - `sft_data.py --mode masked`: **217 sequences from the 127 resolved runs, 2.62 M tokens, 781 k of them targets (30%)**; median 13.4 k tokens, longest 19.5 k, so all fit the 24k bucket. 369 trailing submit calls were cut. Uploaded as the private dataset `jarski/g4agent-sft-gen1`.
  - Training kernel written (`g4agent-tpu-train`: LoRA l1, rank 16, alpha 32, lr 1e-4, 2 epochs, an adapter per epoch). It waits for the TPU slot: the probe has been queued 13.5 h.
  - `kaggle_eval.py --time-scale-bench` now takes an adapter bundle's time scale from that adapter's own benchmark rows (speed alone over speed in parallel).
- 2026-10-18: **v4 submitted** (ref 57351884, 11:14 UTC) at the user's request: `agents/v4` (v0's single agent and prompt, no skills; 6 min, 40 calls, 240 s, temperature 0.6, thinking 2048), zip sha256 f048c052…, via notebook `jarski/g4agent-submit` v3 (its output zip matched the local one). Pending.
- 2026-10-19: **v4 scored 0.17** (10/58; scored within about 17 h of submission), against v0's 0.15 (9/58) and v2-6m's 0.12. It is our best score, and it confirms that the 6-minute, 40-call single agent finishes inside 12 h on the scorer. One task above v0 is within noise: an identical zip resubmitted scored differently for another team (750521).
  - Public leaderboard (3,173 teams): 2 at 0.24, 28 at 0.22, 112 at 0.20, 350 at 0.18 and 458 at 0.17; we rank about 949. Gold is about the top 16 (10 + 0.2% of teams): 0.24, or 0.22 submitted early.
  - The TPU probe has been queued 31.5 h. Forum posts of Oct 18 report TPU sessions queued 29–35 h (product feedback 750492, general 743783), so every TPU session costs about a day and a half of waiting. We keep the probe in the queue. The training session alone would leave several of its 9 hours unused (about 206 steps), so the next TPU session should also generate data with vLLM-TPU after training, if the probe's step times leave room.
  - Forum: a held-out set of 45 post-release bug fixes from 17 projects (OOD-45, 750573) found that 43 of 45 mined issue texts contained part of the fix, and ships user-report rewrites. Our dev set uses SWE-rebench's issue texts as they are.
- 2026-10-19 (evening): **the TPU probe failed its install after 44 hours in the queue.** It started at 17:16 UTC and ended 37 seconds later: Tunix 0.1.7 requires `safetensors<0.8` and transformers 5.13.1 requires `>=0.8`, so pip couldn't resolve our pins. The trainer had the same pins. What changed:
  - Every TPU venv now installs exact versions from a lock file (`env/tpu-train.lock.txt`, `tpu-vllm`, `tpu-harness`), resolved for x86_64 Python 3.12 with wheels only (transformers 5.12.1, safetensors 0.7.0). The trainer's install step and both generator installs ran on amd64 in Docker.
  - A CPU test (`tools/tpu_cpu_test.py`) runs the trainer on a tiny random Gemma 4 built with transformers. It found three more bugs, each of which would have wasted a session:
    - JAX 0.10's `make_mesh` defaults to Explicit axes, which Tunix's model can't run under (it crashed at the first embedding lookup).
    - qwix applies the LoRA only inside the model's `__call__`, but the trainer's forward pass called the layers itself, so it would have trained nothing.
    - The LoRA params were never created: Tunix's per-layer `nnx.remat(graph_updates=False)` drops params created inside it. The adapters would have come out empty.
  - Now the LoRA is created with remat off and applied through a wrapped trunk. It trains as float32 master weights, because qwix creates bf16 params, too coarse for AdamW steps of about 1e-4.
  - The CPU test now passes:
    - Tunix's logits match Hugging Face's to 4e-7.
    - Hugging Face + PEFT with our exported adapter matches Tunix with the LoRA to 5e-7. This covers the kv split, the V = K layers' v_proj copy, o_proj and the MLP.
    - The trainer's loss equals the logits' cross-entropy.
    - A training run lowers the held-out loss.
    - Splash attention, which the trainer uses on TPU, gives the masked path's hidden states to 4e-7 in Pallas's TPU interpreter. The interpreter needed a one-line patch for Tunix's vmapped kernel; Mosaic's real lowering already handles that case.
  - Buckets 8k/12k/16k/20k replace 8k/16k/24k, which cuts the padding on gen1 from 28% to 17% (the longest sequence is 19.5k tokens).
  - The probe (`tools/tpu_probe.py`) is removed: the CPU test covers its correctness checks, and the trainer logs memory, compile and step times per bucket, and the held-out loss before training as the sanity check.
- 2026-10-20: **the combined TPU session `g4agent-tpu-tg1` got its TPU after 14.7 hours in the queue, and its training failed while loading the checkpoint.** The session turned RUNNING at 08:48 UTC, and its container started 21 minutes later. The locked installs all worked (vLLM-TPU took 450 s).
  - The trainer read gen1: 213 training and 4 held-out sequences.
  - 27 minutes in, it ran out of memory on the first TPU chip while loading the 31B. Tunix's Gemma 4 loader transposes and stacks the attention weights with jax.numpy before sharding. That puts all of them, whole, on the first chip: about 11 GB, beside that chip's own 7.75 GB of shards, on a 16 GB v5e chip. The generator then started, with 7.95 h left.
  - Fix: `tpu_lora.load_base` runs that preprocessing on the host with numpy. The CPU test now checks that every tensor reaches the loader's `jax.device_put` as a host array; Tunix's own preprocessing fails that check (12 of the tiny model's 80 tensors).
  - The splash check now also compares the LoRA gradients through splash's own backward kernels with the masked path's. They agree to 2e-6, computed without remat, because the interpreter's callbacks can't be remat'd.
  - The TPU VM: 96 CPUs, 377 GB of RAM, a 20 GB `/kaggle/working`.
  - One more TPU-only risk, guarded: splash attention's kernels set no VMEM limit, and Tunix's 1024-token blocks over the 31B's 512-wide global heads may exceed Mosaic's default on a v5e. If the smallest bucket fails, the trainer now retries it with 512- and then 256-token blocks. The CPU test runs that path with a simulated failure (20 checks pass).
  - The generator works:
    - vLLM-TPU (bf16) was ready after 17 minutes, 10 of them compiling.
    - All 24 replayed GPU requests rendered to identical prompt token ids and were answered with a tool call and thoughts.
    - Decoding ran at 71 tokens/s alone, 48 at 4 and 38 at 8 (the scorer: 34.7 alone), so the time scale is 0.72.
    - But its KV cache holds only 62.6k tokens, enough for 4 agents instead of 24. tpu-inference 0.31 keeps every layer's whole context, sliding-window layers included, because Gemma 4 mixes head sizes; and the bf16 weights take 62 of the 128 GB.
  - The same source shows that tpu-inference's JAX path, which Gemma 4 uses, serves compressed-tensors W4A16 checkpoints with int4 weights in HBM. It names the scorer's checkpoint, whose group size of 32 takes the validated kernel. (The earlier note that vLLM-TPU had no w4a16 kernel came from its torch path.) So `tpu_gen.py` now serves the scorer's own int4 checkpoint by default. That is the exact scoring model, at about 20 GB, with room for about 7 agents. It restarts with bf16 if the int4 server fails to start or answers fewer than 3 in 4 replayed requests with a tool call; a dry run against a fake vLLM covers both fallbacks.
  - tg1's agents started only after kaggle_eval had built all 388 sandbox environments with 4 threads, 60 minutes with the TPU idle (10:04 to 11:05 UTC). The generator now builds them with 32 threads while vLLM-TPU loads (`kaggle_eval.py --build-only`; the run reuses the cached builds).
  - Second training pool: at int4 speed, one TPU session could run all 388 valid tasks three times, so more tasks are needed. The first pool already used every eligible repository, so the second takes the 920 remaining tasks of 222 of those repositories, at most 10 each: 739 tasks (`pick_trainset.py --skip`). They are building on six CPU notebooks `g4agent-trainset2-<k>`, pushed at 10:22 UTC; at the first pool's 39% that should give about 290 more valid tasks.
  - Next: when tg1 ends (deadline 17:34 UTC), cut gen2 from its generator runs, then push `g4agent-tpu-tg2`: l1 trained on gen1 + gen2, then more generation. l1's GPU evaluation follows, on this week's quota if the adapter arrives by about Oct 23 (outputs can be downloaded only after the whole session ends).
- 2026-10-20 (afternoon): **the TPU can now serve a trained adapter.**
  - vLLM-TPU's JAX path, which runs Gemma 4, has no LoRA support: tpu-inference 0.31 builds JAX models without a LoRA manager. So `tools/merge_lora.py` folds the adapter into the bf16 checkpoint: W + (α/r)·BA, computed in float32 and stored as bf16, with the K = V layers adapted through k_proj.
  - The CPU test checks that the merged checkpoint gives PEFT's logits (5e-7 in float32) and that every merged bf16 weight equals torch's own rounding (774k of 774k).
  - `tpu_gen.py --phase` runs several servers in one session, each with its own arms, checks, time scale and share of the time. A dry run against a fake vLLM covered:
    - two phases;
    - a broken merge (its runs are skipped);
    - a missing adapter (its phase is dropped, and the others get the time);
    - the int4 start, crash and garbage fallbacks.
  - Uses: on-policy generation with an adapter (the second round) in the session that trained it, and dev-set A/Bs with several passes per arm on TPU quota instead of GPU quota.
  - Sessions now pack `gen/` into one archive at the end, because each output file is one API request to download.
  - tg1's generator by 13:15 UTC: 140 runs, 66 resolved (47%). 22 runs (16%) repeated `submit_patch` until the turn limit, as on the GPU.
- 2026-10-20 (evening): **tg1 finished; tg2 is queued.**
  - tg1's generator ran 7.5 hours with 4 agents on bf16 weights. It made 434 runs: all 388 pool tasks once, and 46 a second time. 182 resolved (the first pass: 167 of 388, 43%).
  - gen2, cut from those runs: 292 sequences, 3.43 M tokens, 32% of them trained on. One sequence is over the largest bucket (20,480). With gen1, l1 trains on 509 sequences (6.05 M tokens).
  - The pool after 712 runs (gen1 and tg1): 190 of 388 tasks resolved at least once, 198 never. tg2's order puts those 198 first (`env/tpugen2_tasks.txt`).
  - **The TPU model behaves like the scorer's.** On the 278 tasks both runs share, tg1 and gen1's GPU runs resolved:
    - 110 vs 110 at a 5-minute cap;
    - 115 vs 124 at 6 minutes (McNemar p = 0.18).

    So TPU-generated data is like the scorer's own, and a TPU A/B measures what the scorer would.
  - Getting that number took a fix. `traces.scorer_seconds` had clamped the parallel slowdown at 1. The TPU decodes faster than the scorer (×0.66), so its model time was never scaled up to the scorer's speed. capsim then showed a 4.3-minute cap and a spurious 17-task lead for the TPU.
  - Remaining differences between the TPU and GPU runs:
    - The time scale shrinks tool time along with model time. Tool-heavy runs therefore get less than 6 scorer-minutes, and model-heavy runs a little more (median 6.2). Timeouts: 23% on the TPU vs 19% on the GPU.
    - Turn-limit runs (`submit_patch` loops): 9% vs 3%. `sft_data.py` cuts them.
  - Lost time: `collect.py` read the "429" in `mesonbuild__meson-14291` as a rate limit. It kept retrying a download that had finished at 17:54 until 20:25, so tg2 went into the queue 2.5 hours late. Fixed; it now looks only at error lines.
  - `g4agent-tpu-tg2` was pushed at 20:30 UTC.
- 2026-10-20 (late): **second training pool checked** (`g4agent-traincheck2-a/-b`, CPU): of its 739 tasks, 531 built and were graded, and **256 are valid**, from 108 repositories (`env/trainset2_valid.txt`; 274 fail with the reference patch, 1 passes empty). That is 48% of the graded tasks, as in the first pool (51%), but fewer built, so 256 rather than the 290 expected. None overlap the first pool or the dev set. With the first pool's 388, generation can draw on 644 valid tasks from 368 repositories.
- 2026-10-20 (late): forum. The host added a **$10,000 prize for the best E2B or E4B submission**; it must be one of the team's two final picks (751104; decision 5 in section 8). Skill-based submissions still run on the scorer: one team's byte-identical 0.15 zip scored 0.10 when resubmitted, and one artifact has scored 0.22, 0.17 and 0.15 (750350). Single public scores differ by about ±0.05 between identical runs, so a leaderboard gain of a task or two means nothing.
- 2026-10-20 (late): **TPU quota guard.** Kaggle counted tg1 as 8.42 TPU-hours for its 8.4-hour budget, so quota runs from about the container's start. tg2 leaves about 3.1 of this week's 20 h, and tg3, queued after it, may start before the Oct 24 refresh. A session that uses up the quota may be stopped without saving its outputs. So `tpu_session.py --quota-from-kaggle` embeds the quota left, and a session that would run out first shortens its budget to it; the trainer stops in time to export (CPU test). From next week the quota, not the queue, limits TPU work: about two 9-hour sessions a week.
- 2026-10-20 (late): `sft_data.py --per-task K` keeps a task's K fastest resolved runs in scorer minutes. Easy tasks would otherwise dominate the data: tg2 runs the training pool up to five times. `--cap M` drops runs that wouldn't resolve under an M-minute cap: on gen1 + tg1, 53 of 309 resolved runs took more than 6 scorer-minutes, but only 8 made their last edit after minute 6 (18 after 5.5, the cap a rank-16 adapter's speed cost leaves). `tpu_session.py` also wraps a lone generator now, so tg3 can be generation only and still have the quota guard.
- 2026-10-21: decisions (section 8): no team merge; the paper track is revisited around Nov 8, a few days before its Nov 12 deadline, and written only if we have something worth saying; the small-model prize is not a focus, and around Nov 28 we check whether we have a small-model submission worth one of the two final picks. Claude Code stopped the tg2 follower overnight while the Mac was low on memory; tg2 was unaffected, still queued at 05:28 UTC, and the follower was restarted.
- 2026-10-21 (evening): **tg2 got its TPU after 24 hours in the queue and trained nothing.** Its container started at 20:51 UTC. Loading the checkpoint took 70 minutes: Tunix's loader copies each tensor through transposed memory-mapped views, so the reads were scattered. Then no length bucket fit in memory. With 1024-token blocks, splash attention's backward kernel needed 17.7 MiB of VMEM, over the 16 MiB limit. With 512- or 256-token blocks, the 8192-token step needed 20.6 GB of a chip's 15.75 GB of HBM. The generator then failed its install (a uv download timeout), and the session ended at 22:25 after 1.6 TPU-hours. Fixes: the trainer reads the checkpoint files once, front to back, before the loader; splash blocks start at 512; the generator's installs retry, each with its own cache and a longer timeout.
- 2026-10-22: **memory checked without a TPU.** `tpu_lora.py --write-kernel <dir> --aot '<variants>'` writes a Kaggle CPU kernel that compiles the training step for a v5e-8 with libtpu's compile-only client and records the HBM the compiler assigns. It uses no accelerator quota and doesn't queue; a 60-layer compile takes 5–10 minutes. It reproduced tg2's failure (20.10 GB). Six rounds of checks, read with XLA's buffer-assignment and live-range dumps, found three causes:
  1. Nothing needs the LoRA gradients until the optimizer update, so XLA's TPU scheduler put those matmuls off to the end of the backward pass. That kept every layer's recomputed activations alive until then, as if there were no remat. `remat_layer` (a custom_vjp per layer) recomputes the layer in its backward pass and puts the input and LoRA gradients through one optimization barrier, so both are computed at once: 18.8 → 15.9 GB at 8192 tokens.
  2. The loss computes its logits one chunk at a time in a scan instead of an unrolled loop: 1.3 GB less.
  3. XLA runs each weight's all-gather as an async collective fusion that aliases its input buffer. Copy insertion therefore protects every read-only weight with a copy, made before the forward pass and kept until the layer's backward pass: nearly a second copy of the weights at the turn of the step. The libtpu flag `--xla_tpu_enable_async_collective_fusion_fuse_all_gather=false` (new `--libtpu-args`) removes these copies: 15.9 → 13.0 GB at 8192 tokens. Keeping the frozen weights out of the barriers, the first guess, changed nothing.
  With one sequence per step, sharded over its length (`--seq-shard`), the longest bucket (20,480) needs 13.95 GB. With two sequences per step, only buckets up to 16,384 fit, at 15.50 GB, too tight. The CPU test passes with all of this.
- 2026-10-22: **gpugen3 and tg3 pushed.** `g4agent-gpugen3` (03:44 UTC) runs v4 on the second pool's 256 tasks on 4×L4: 6 workers, time scale 1.75, 3.5 hours of runs. That is about 8.4 of the 9.37 GPU quota-hours left before the Oct 24 refresh, which l1's evaluation can't use in time. `g4agent-tpu-tg3` (04:13 UTC, queued) trains l1 with `--seq-shard` and the flag above, then generates. Its order (`gen_order.py --tie-order`) takes the second pool from the far end of gpugen3's.
- 2026-10-22: **forum and leaderboard.** 3,427 teams; gold is about the top 17. On the public board 4 teams have 0.24, 35 have 0.22 and 147 have 0.20; we are at 0.17 (rank 1033). A public notebook scores 0.22, and a variant with safety margins 0.24 (`honghanhhh/gemma-4-baseline-lb-0-24`). It is one agent with a long procedural prompt and a call plan (edit by call 12), temperature 0.2, thinking budget 4096, 28 calls and 7 minutes. Single runs vary by about ±0.05, so these scores may be partly luck, but it is the strongest public agent. It is copied unchanged as `agents/pub5` for a dev-set comparison with v4 (section 9).
  - Others report that LoRA SFT hasn't beaten the base model yet (750961, 750713). The detailed failure (repetition loops at alpha/r = 2) came from training on trajectories without thinking and serving with thinking on; our sequences are the model's own, thinking included. Its cheap remedy applies to us too: vLLM reads alpha when it loads the adapter, so if l1 loops, a smaller `lora_alpha` in `adapter_config.json` moves it toward the base model without retraining.
  - On Oct 21 several teams' byte-identical zips, which had scored before, failed with "Notebook Threw Exception" or an empty score (751339, 751264; one infrastructure report of a vLLM server not healthy within 1200 s). That looks transient and on the scorer's side, so a failed submission of ours gets one identical retry before any debugging.
- 2026-10-22: **gpugen3 finished** at 07:30 UTC after 3.7 hours.
  - In 3.5 hours of runs, v4 reached 159 of the second pool's 256 tasks and resolved 62 (39%), in 43 of 80 repositories. With the same settings gen1 resolved 46% of the first pool.
  - 29 runs hit the time cap, none of them resolved; 6 hit the turn limit.
  - Cut with `--per-task 2 --cap 5.5`: 98 sequences, 1.20 M tokens, 30% of them trained on (median 13.3 k tokens, longest 17.7 k). They go into gen3 with tg3's runs.
  - tg3's first 80 tasks are ones gpugen3 never reached; 97 of the pool's tasks are still unattempted.
- 2026-10-23: **tg3 trained l1, then was cancelled, and l1 was lost.**
  - It was pushed Oct 22 at 04:13 UTC, and its container started Oct 23 at 10:35, after 30 hours in the queue.
  - **Training worked.** The checkpoint read took 5.3 minutes and the model load 6. All four buckets compiled and fit, with peak HBM at 7.8–8.3 GiB per chip. The AOT check had predicted 13–14 GB, which overstates the runtime peak.
  - Steps took 3.0 s at 8,192 tokens, 4.1 s at 12,288, 5.4 s at 16,384 and 6.7 s at 20,480, about 2,550 tokens/s. 492 sequences × 2 epochs ran in 1.2 hours.
  - Held-out loss (16 sequences): 0.1134 after epoch 1 and 0.1157 after epoch 2. The training loss was about 0.10 from the first step, as expected for the model's own tokens.
  - The base model's held-out loss went only to `train_log.jsonl`, which was lost. The trainer now logs it too.
  - **Generation failed.** vLLM-TPU with the int4 weights sized its KV cache at the default 0.9 memory utilization (6,408 blocks). Compiling the model step then needed 16.61 GB of a chip's 15.75. `tpu_gen.py` now passes `--gpu-memory-utilization 0.8` for int4 only, which frees 1.6 GB per chip. A dry run against the fake vLLM checked the flag and the bf16 fallback, but it hasn't run on a TPU. bf16 keeps tg1's setup.
  - The bf16 fallback started at 12:44. Kaggle cancelled the session within about 7 minutes (CANCEL_ACKNOWLEDGED), without a message. 2.26 TPU-hours were counted.
  - **Lesson:** this is the fourth unexplained cancellation on Kaggle (CLAUDE.md), and a cancelled session saves no output files; its log survives. So a trained adapter must not share a session with anything after it. Training now runs alone and completes as soon as the adapters are exported; generation gets sessions of its own.
- 2026-10-24: **pub5 is no better than v4 on the dev set.** `g4agent-pub5dev` ran 00:04–04:10 UTC (7.3 quota-hours). pub5 resolved 37 of 125 at its own cap of about 7.1 scorer-minutes. At equal caps v4's dev run resolves as many tasks or more: 30 vs 28 at 4 minutes, 35 vs 31 at 5, 40 vs 35 at 6 (McNemar p = 0.33) and 44 vs 35 at 7 (p = 0.06). So pub5's public 0.22–0.24 against v4's 0.17 is leaderboard noise. v4 stays the base, and data for l2 keeps v4's prompt.
- 2026-10-24: **l1 trained (`g4agent-tpu-l1`), but its held-out loss didn't move.**
  - The container started at 02:26 UTC, 13 hours after the push. The checkpoint read took 6 minutes, every bucket fit (7.8–8.3 GiB), and the session completed at 04:25 after about 2.0 TPU-hours.
  - Data: 607 sequences from gen1 + gen2 + gen3 (606 fit in 20,480 tokens; 7.23 M tokens). 586 trained, 20 held out (8 tasks).
  - Held-out loss: 0.1186 for the base model, 0.1194 after epoch 1 and 0.1200 after epoch 2. Step losses stayed around 0.11 through epoch 1, with no downward trend, and fell to 0.04–0.06 in epoch 2, as the model memorized sequences it had seen once.
  - **Why this decides nothing:** the held-out loss can't show what rejection-sampling fine-tuning is meant to change. If l1 raised the dev resolve rate from 32% to 40%, a successful trajectory would be only about log(0.40/0.32) ≈ 0.2 nats more likely in total, spread over some 20k tokens: about 1e-5 nats per token. The temperature-0.6 sharpening l1 could have picked up didn't show either. Only resolve rates can rank l1 against the base.
  - **Changes:**
    - l1 is epoch 2, the usual two-epoch recipe.
    - The GPU evaluation's gate needed a measurable effect. It now scores 16 training sequences, which epoch 2 memorized (`kaggle_bench.py --nll-split train`). vLLM serving l1 must lower their loss by 0.02 against the base; otherwise it isn't serving what was trained.
  - **`g4agent-l1eval` (GPU) passed its gate:** vLLM serving l1 on the scorer's int4 model scored the 16 training sequences at 0.0657 per token, against 0.1248 without the adapter. So the scorer's stack applies l1 as the trainer left it, int4 base included. l1 decodes 31.8 tokens/s alone, against the base's 34.7. Its 125 dev runs started at about 05:30 UTC.
  - **`g4agent-tpu-ab1` (TPU) started at once** (04:35 UTC, no queue). Its first phase merged l1 into the bf16 checkpoint in 76 minutes (410 tensors; the 10 V = K layers through k_proj only). `merge_lora.py` copied each 31 GB shard, then read and rewrote its adapted tensors in place: twice the I/O for a checkpoint that is almost all projections. Its bf16 rounding also built uint64 temporaries, about 1.2 s of the 1.5 s per large tensor. Now each shard is one sequential pass with the merges in 4 threads, and the rounding runs in uint32 in place: 0.3 s per tensor, byte-identical output (checked on full-size tensors).
  - **ab1 was cancelled at about 06:50 UTC, 2.25 hours in, and gave no runs.** Its merged server had started loading at 05:55 and logged nothing more. The cause is almost certainly Kaggle's TPU idle shutdown. A Kaggle admin wrote that notebooks "must utilize the tpu or else they are shutdown for misuse of tpu time", about sessions cancelled at exactly 2 h 2 min (product-feedback 421067). ab1 never used its TPU, and tg3 was cancelled 2.27 hours in, about 40 minutes after its training ended. tg1, which served agents throughout, ran its full 8.4 hours. It cost 2.25 of this week's TPU-hours, about 15.8 left (CLAUDE.md has the rule).
    - For the next merged-adapter session: use the fast merge, and run it while a bf16 phase keeps the TPU busy. Also check `/dev/shm` and `/tmp` read speed, since the merged server's load from `/tmp` was much slower than tg1's load from `/kaggle/input` (17 minutes).
- 2026-10-24: **v4's scoring run time can't be seen.** Its submission shows only the submit notebook's own run (17.6 s, a zip copy), and neither the CLI nor the MCP reports the scoring run. Forum 752017: one team's displayed scoring runs took 8.9–11.9 h. Another team's added test-running step ended in Notebook Timeout after about 12 hours, with no partial score, although locally it cost only about 5% more time per task.
  - What the dev set says: replaying v4's dev run at longer caps (`capsim.py`, 1.0 min overhead per task) gives 40/125 at 6.0 minutes (12.0 h projected for 120 tasks), 42 at 6.5 (12.4 h) and 44 at 7.0 (12.7 h). The scored runs bound the hidden set's pace: v4 scored with a 12.0-hour projection, and v0 (8 minutes, 28 calls) with about 12.4 hours (Oct 12). So 6.5 minutes is about as far as the evidence reaches, and 7.0 would fit only if the hidden run takes at most 94% of the dev projection.
  - Only a submission can test a longer cap. One that scores is also a valid final, because the same run produces its private score; one that times out costs a day's slot and its queue time.
- 2026-10-24: **l1 resolves fewer dev tasks than v4, so it won't ship.** `g4agent-l1eval` ran its 125 dev runs from 05:30 to 09:10 UTC (about 8.8 quota-hours). At equal scorer-minute caps (l1 timed at its own 31.8 tokens/s alone, v4 at 34.7), l1 resolves 32/125 at 6 minutes against v4's 40 (only l1: 5 tasks, only v4: 13; McNemar p = 0.10), 29 vs 35 at 5 and 37 vs 44 at 7. The rule (ship only at +3 points after the speed cost) rejects it.
  - l1 thinks longer. Its thoughts have a median of 203 characters against v4's 152 (p90 2,909 vs 2,276), and its calls produce 28% more tokens at the median. With a 9% slower decode on top, a run fits fewer calls (median 23 vs 27): fewer runs make an edit (101 vs 110) or call submit_patch (82 vs 101). It did stop repeating submit_patch (13 repeats against v4's 620), which the data had cut.
  - The likely cause is a flaw in `sft_data.py`'s masked mode. The template re-renders each earlier thought with one more newline at its end, so in gen1 2,609 of the 2,635 earlier steps first differ from what the model generated exactly where the thought ended: a generated `\n\n` before `<channel|>` is `\n\n\n` in the re-rendering, a `<channel|>` right after the text is `\n`, and so on. The token with which the model stopped thinking therefore got no loss in any step but each chain's last (215 of 2,850 steps), while every token with which it kept thinking did. The adapter learned to stop later than the runs it was trained on, whose thoughts are shorter than l1's (median 141 characters in gen1). The held-out loss can't show this, since it skips the same tokens.
  - Fix for l2: the first differing token of each re-rendered step trains on what the model generated there, so every stop decision keeps its loss; the rest of the differing tokens stay masked.
- 2026-10-24: **Thinking budget 1024 on the GPU** (`g4agent-tb1024`, pushed 19:55 UTC): `agents/v4-tb1024` is v4 with `thinking_budget: 1024`, everything else unchanged, on the 125 valid dev tasks with 6 workers and the time scale from the session's own benchmark, like v4dev. In v4dev, 69% of the 1.31 M generated tokens were thinking, and vLLM enforces the budget (p99 completion 2,244 tokens at 2,048). Cutting it to 1,024 would have removed 12.7% of all generated tokens, all from the 5.8% of calls (234 of 4,001) that thought longest; 76 of those calls were in resolved runs, 158 in unresolved ones. If quality holds, the time saved works like a longer cap with no runtime risk. Compared with v4dev by `capsim.py --vs` at 5–7 minutes.
- 2026-10-24: **v4-7m submitted** (ref 57605961, 20:19 UTC) at the user's request: `agents/v4-7m` (v4 with a 7-minute cap), zip sha256 4536399b…, via notebook `jarski/g4agent-submit` v4 (its output zip matched the local one). The first submit call, on the user's go-ahead, was refused by Claude Code's auto-mode classifier; it went through when the user asked for the submit directly. Pending. It tests whether 7 minutes fits the 12-hour limit (dev projection 12.7 h).
- 2026-10-24: **l2's data: every generated token trains once, in the context of its own step.** How thoughts end, from the decoded runs (`<channel|>` closes a thought):
  - **l1 against v4 on the dev set:** after a single newline inside a thought, l1 closed it 1.8% of the time against v4's 2.3%; after a double newline 6.9% against 7.0%. It closed directly after the text 0.170 times per thought against 0.191. It wrote 16.5 newlines followed by more thought per thought against 13.7. Its thoughts averaged 274 tokens against 232.
  - **Why:** on the GPU stack the re-rendering puts one more newline before each `<channel|>` than the model generated: `\n<channel|>` reads `\n\n<channel|>`. Masking the differing token (l1) left `<channel|>` trained only after the template's longer newline run. In gen1, l1's cut trained closes after 0/1/2/3/4 newlines 48/528/692/946/370 times, while the model generated 521/854/1,039/390/31. A close after the model's own single newline was thus 1.6% of the trained cases, against the 2.4% it generated, while the same newline followed by more thought trained 33 k times. The override planned this morning trains only the first differing token (the newline run, or a direct close), not the close after it, so it would have left most of the imbalance.
  - **Fix, `sft_data.py --mode twin`:** each chain is cut twice. The re-rendered copy is trained up to and including each step's first difference, that token labelled as generated. The generated copy has the earlier steps spliced in as generated, and trains the rest of each differing step. Splicing alone would show older thoughts with the generated newline count rather than the re-rendered one, and the model partly copies the count it sees: after a generated double newline, the next thought ended with two in 1,101 of 2,468 cases and three in 657. So the count itself trains only in the re-rendered copy. l2's gen1 now trains closes after 0/1/2/3/4 newlines 521/854/1,039/390/31 times, as generated.
  - **The TPU stack differs:** vLLM-TPU's re-rendering matched in 83% of tg1's steps (617 of 3,564 differ), and its thoughts keep ending in a single newline (after one that did, the next did in 10,847 of 11,111 cases). So gen2 had trained its closes almost as generated in l1 too.
  - **Data:** 1,142 sequences (gen1 215 + 208, gen2 292 + 233, gen3 98 + 96), 12.45 M tokens (l1: 607, 7.25 M), 2.29 M of them targets, in `jarski/g4agent-sft-l2`. The trainer takes labels per target (`tpu_lora.targets()`), and the CPU test checks the twin cut, the targets and batches, and the loss with an overridden label.
  - **Kernel:** `g4agent-tpu-l2` is l1's recipe on this data, about 2 hours of training. gen4 still holds the one TPU slot (queued since 07:00 UTC).
- 2026-10-24: **gen4 was cancelled 35-40 minutes in and gave no runs.** It waited 13.5 hours in the queue, and its container started at 20:28 UTC.
  - The installs took 4 minutes. The int4 server (0.8 memory utilization) started at 20:32, while 32 threads built the 644 tasks' environments.
  - Kaggle cancelled the session between 21:05 and 21:10 (CANCEL_ACKNOWLEDGED, no message). Its log shows neither the server ready or failed nor the build's end, and no other output was saved. 0.67 TPU-hours were counted, which leaves 15.14.
  - **An idle rule alone doesn't explain our three TPU cancellations.** tg1 lived through an hour of idle TPU while its environments built (4 threads, after its benchmark), and ab1 lasted 2.25 hours without ever using its TPU. Yet gen4 went after 40 minutes, and tg3 34 minutes after its training ended (7 minutes after its bf16 fallback started).
  - What the three cancelled sessions share is the prebuild: 32 threads building environments alongside a server's start, which never finished in any of them. Whether it is the cause is unknown.
  - **Changes:**
    - `tpu_gen.py` now serves bf16 by default, tg1's setup; int4 has failed in both of its tries.
    - The prebuild is opt-in (`--prebuild`). By default kaggle_eval builds the environments after the benchmark with 4 threads (`--build-workers`), as in tg1.
    - The prebuild's output now reaches the session log.
    - Dry runs against the fake vLLM pass both ways. The dry-run kit now lives in `~/gemma4-work/dryrun/tpugen`, because macOS had deleted the old one from the temp folder.
  - l2's training was pushed at 21:15 UTC as planned, without gen4's data. gen5 waits for it (section 9).
- 2026-10-24: **Thinking budget 1024 resolves as many dev tasks as v4 or more, in less time.** `g4agent-tb1024` ran 19:55–23:37 UTC and used 7.44 quota-hours. Its 125 runs took 3.46 hours with 6 workers, at time scale 2.08 from its own benchmark. Its decode slowdown was ×1.72, against v4dev's ×1.70.
  - **At equal scorer-minute caps** (`capsim.py --vs v4dev`):

    | Cap (min) | 5 | 5.5 | 6 | 6.5 | 7 | 7.4 (run's own) |
    |---|---|---|---|---|---|---|
    | tb1024 resolved | 41 | 43 | 45 | 46 | 46 | 46 |
    | v4 resolved | 35 | 38 | 40 | 42 | 44 | 45 |

    At 6 minutes, 12 tasks were resolved only by tb1024 and 7 only by v4 (McNemar p = 0.36). This is one run each, so the gain itself is within noise, but every cap points the same way.
  - **It is faster.** At 6 minutes the projected hidden-set runtime is 11.5 hours against v4's 12.0 (mean 4.65 against 4.85 scorer-minutes per task). Without a cap it is 4.80 against 5.14 scorer-minutes per task.
  - **Why it is faster:** calls are shorter, and a run makes more of them in less time.
    - Completion tokens per call: mean 299 against 328, p99 1,472 against 2,244. 138 calls went over 1,100 tokens, against 281. Total completion tokens: 1.25 M against 1.31 M.
    - Model calls per run: median 30 against 25. First applied edit: median 252 s against 290 s.
    - Tasks where a gold file was edited are unchanged: 96 against 97.
  - Its resolved count stops rising at 46 from 6.5 minutes, while v4's keeps rising to 45 at 7.4.
  - **ADK's compaction summarizer runs without an output limit.** Its requests carry the bundle's thinking budget but no `max_completion_tokens` (179 such calls in tb1024, 182 in v4dev).
    - One of tb1024's (cs-si__eodag-2176) degenerated into repeated `^` characters after a traceback and ran to the context limit: 27,379 tokens in 25 minutes. Its task hit the time cap with no patch. v4dev's longest summary was 1,870 tokens.
    - The scorer runs tasks one at a time and cuts each at its cap, so such a call costs about one task. The harness configures compaction, so the bundle can't limit it.
  - **Next submission:** tb1024 replaces v4.
    - If v4-7m times out: `v4-tb1024` as it is (6 minutes).
    - If v4-7m scores: the same bundle at 7 minutes (12.2 hours projected, under v4-7m's 12.7).
    - The harness takes fractional minutes (`max_time_minutes: int | float`), but the scorer's own loader (`scripts/inference.py`) isn't public, so the cap stays a whole number.
  - **GPU quota:** 7.36 quota-hours are left, and they expire at the Oct 31 refresh. l2's GPU evaluation now starts as soon as l2 is staged, sized to that quota (`l2eval_push.sh` in the l2 chain):
    - 2.76 hours of runs, about 100 of the 125 dev tasks;
    - setup to the first run took 25 minutes in l1eval, and Kaggle counts a 4×L4 session's wall time twice;
    - the full run waits for the refresh only if l2 arrives within 4.5 hours of it.
- 2026-10-25: **Where tb1024's dev runs fail, and l2's evaluation moves to tb1024.**
  - **More tool calls wouldn't help.** 20 of tb1024's 125 runs hit the 40-call cap (v4dev: 17). Of the 10 that hit it before 6 scorer-minutes, 9 had never edited a file of the reference patch; the tenth resolved. So the cap stays at 40.
  - **Unresolved runs (78):** 49 edited a file of the reference patch and 29 didn't (16 edited other files, 13 left no patch). Of the 49, 32 ended on their own with time left (median 4.9 scorer-minutes), 13 at the time cap and 4 at the call cap. Their graded tests:
    - every required test failed in 23 and some in 13;
    - in 9 the patch also broke tests that had passed;
    - 2 patches broke the package's import: an edit wrote `\"\"\"` into the source (the tool parser's known escape problem; v4dev has one too), and one removed a name other modules import.

    Most wrong fixes are submitted early, so their cause is the fix itself, not the clock.
  - **vLLM-TPU ignores the thinking budget.** In tg1 (v4, budget 2048), 162 of 13,383 agent calls thought longer than 2,048 tokens, up to the 8,191-token output limit. Only 5 ended between 2,000 and 2,060 tokens, where an enforced budget would pile them up. The GPU stack enforces it: p99 completion 2,244 tokens at 2,048 (v4dev), 1,472 at 1,024 (tb1024).
    - So TPU sessions can't test thinking budgets.
    - gen5 stays on v4, since tb1024 would run the same there.
    - TPU-made training data (gen2) has some thoughts the scorer would cut.
  - **l2's GPU evaluation serves l2 with tb1024** (`agents/v4-tb1024-l2`, in `l2eval_push.sh`) and compares it with tb1024's dev run instead of v4dev. The reason is the adapter's runtime cost.
    - An adapter decodes at about 31.8 tokens/s alone instead of 34.7.
    - Replayed at that speed (`capsim.py --r1 31.8`), v4 projects 12.3 hours at 6 minutes, past what v4's scored run covers. It would also lose 2 tasks (38 instead of 40).
    - tb1024 projects 11.9 hours (43 instead of 45 tasks). So a LoRA would ship with tb1024, and it has to win back those 2 tasks first.
    - The prompt tokens are the same as v4-l2's, because the budget is a request parameter (`thinking_token_budget`). Only 6% of v4's calls thought past 1,024 tokens.
    - `l2_after.sh` also checks and zips `v4-tb1024-l2`.
- 2026-10-25: **v4-7m scored 0.17 within the 12-hour limit.** It was submitted Oct 24 at 20:19 UTC and was COMPLETE by Oct 25 17:01 UTC (polled every 20 minutes). Its public score, 10 of 58, is the same as v4's at 6 minutes. That is one run each, so the scores can't tell 7 minutes from 6.
  - **Runtime:** the scoring run's own time can't be seen (log, Oct 24), so its margin is unknown. The hidden run took at most 12 hours, which is 94% of v4-7m's dev projection (12.7 hours). Scored runs now cover dev projections up to 12.7 hours: v4 at 6 minutes 12.0, v0 at 8 minutes and 28 calls about 12.4, and v4-7m 12.7.
  - **Next submission: `v4-tb1024-7m`** (zip sha256 df620dc4…, submit notebook `jarski/g4agent-submit` version 5, whose output zip gets checked before the submit). It waits for the user's request.
    - It projects 12.2 hours at 7 minutes, within what has scored.
    - On the dev set tb1024 resolved 46 of 125 at 7 minutes against 45 at 6, so the extra minute adds little there. v4 kept gaining up to its run's own cap (40 at 6 minutes, 44 at 7).
  - **For a LoRA:** an adapter with tb1024 projects 12.7 hours at 7 minutes (`capsim.py --r1 31.8`), the same as v4-7m, and 11.9 at 6. So l2 could ship at 7 minutes, at the edge of what has scored.
- 2026-10-25: **v4-tb1024-7m submitted** (ref 57641828, 20:12 UTC) at the user's request: `agents/v4-tb1024-7m`, zip sha256 df620dc4…, via notebook `jarski/g4agent-submit` version 5 (its output zip matched the local one). Pending.
- 2026-10-26: **l2 resolves as many dev tasks as tb1024 at best, so it won't ship.**
  - **Training:** `g4agent-tpu-l2` completed at 22:44 UTC on Oct 25 and used 3.2 TPU-hours. Held-out loss: 0.1202 for the base model, 0.1229 after epoch 1, 0.1206 after epoch 2. Epoch-2 step losses averaged 0.091 (l1: 0.04–0.06), since the twin data is larger. l2 is epoch 2.
  - **Evaluation:** `g4agent-l2eval` ran 22:53–02:16 UTC: tb1024 with l2 (`agents/v4-tb1024-l2`) on 114 of the 125 dev tasks, as many as the quota allowed. vLLM serving l2 scored the training sequences at 0.0715 per token, against 0.1184 without it, so the gate passed. l2 decodes 31.6 tokens/s alone.
  - **At equal scorer-minute caps** on the 114 shared tasks (`capsim.py --r1 31.6 --vs tb1024`):

    | Cap (min) | 5 | 5.5 | 6 | 6.5 | 7 |
    |---|---|---|---|---|---|
    | tb1024 + l2 | 35 | 37 | 41 | 44 | 45 |
    | tb1024 | 39 | 41 | 43 | 44 | 44 |

    At 6 minutes 8 tasks were resolved only with l2 and 10 only without (p = 0.82). The rule (ship at +3 points after the speed cost) rejects it. Against v4dev, l2 resolves 41 vs 36 at 6 minutes, which is the thinking budget's gain, not the adapter's.
  - **l2 still writes longer calls**, though less so than l1. On the shared tasks its calls averaged 290 completion tokens against tb1024's 262 (median 114 vs 101, p90 998 vs 796). With the slower decode on top, a run makes fewer calls: median 27 against 30.
  - **Next:** G3 (Nov 6) decides whether the LoRA track goes on. gen5 (queued on the TPU since 22:45 UTC) adds v4 runs for a possible l3. 0.84 GPU quota-hours are left until the Oct 31 refresh.
- 2026-10-26: **Wrong fixes that break existing tests, and v5.**
  - **The agent's own checks rarely catch wrong fixes.** Of tb1024's 49 unresolved runs that edited a file of the reference patch, 32 ended on their own with time left. 19 of them ran a check after their last edit, and in 15 that check passed.
  - **Regressions:** every dev run had patches that passed every new test (FAIL_TO_PASS) but broke an existing one (PASS_TO_PASS): tb1024 4, v4dev 3, l2 1, pub5 2, l1 6. They recur on the same tasks:
    - sqlglot-6174, xarray-10863 and click-3239 in 4 of the 5 runs;
    - spack-51723 and bibtexparser-515 in 3.

    26 dev tasks broke an existing test in at least one run, most of them while also failing new tests.
  - **The agents didn't test what they changed.** v4's prompt asks for one focused `-k` check, and none of these runs ran the changed code's test file whole:
    - In spack-51723 the check (`-k test_extract_git_version`) passed while four tests in the same file failed.
    - In click-3239 and xarray-10863 the agent ran only its own scripts.
    - bibtexparser-515 ran the whole `tests/` folder, which hit the time limit.
  - **Partial fixes:** youssofal__mtplx-21 made only the first part of the reference change and submitted at 3.3 minutes without running anything; the issue's own scenario would have shown the bug still there. ucfopen__canvasapi-716 kept a shortcut the issue's model function (`obj_or_id`) doesn't have.
  - **`agents/v5`** is v4-tb1024-7m with a prompt that checks the fix before submitting:
    - a change that "fully implements the stated behavior" instead of "the smallest source change", and "submit as soon as the edit is in and checked" instead of "finish as soon as the edit is in";
    - run the issue's example, error or expected output from `/tmp/repro.py` after the edit, and finish the fix if the result is still wrong;
    - find the test file of the changed code (`git grep -l NAME -- '*test*'`) and run it whole (`(timeout 60 python -m pytest FILE -q 2>&1; echo "exit=$?") | tail -15`; 90 seconds and no exit code until Oct 27); if a failing test exercises the changed code, fix the source (never the test) and rerun;
    - after `submit_patch`, reply without a tool call: 25 of tb1024's runs repeated `submit_patch` 456 times in all.

    Expected: a few more resolved tasks of 125. The checks add about half a minute per run that ends on its own (graded test runs take a median 0.9 s, p90 6.5 s, so the extra model calls dominate), so v5 may need a 6-minute cap for runtime.
  - **ab2** (TPU, `ab2_chain.sh`) compares tb7 (v4-tb1024-7m) with v5 on the 125 dev tasks over two interleaved passes per arm. The 26 regression-prone tasks come first (`env/tpuab2_tasks.txt`), so even a short session covers them. It is pushed as soon as gen5's session ends, with the TPU quota then left. vLLM-TPU ignores the thinking budget, so ab2 tests v5's prompt only. A dry run against the fake vLLM passed up to the agent runs.
  - **Two other findings:**
    - **Statement length:** the dev set's problem statements are longer than the public tasks' (median 1,633 vs 418 characters). But tb1024 resolved 35% of the shortest quarter and 28% of the longest, so length doesn't explain why hidden tasks resolve less often.
    - **Git history:** task snapshots include the full history (6,065 commits in a public one), but agents ran `git log` in 2 of 125 runs. Looking up how the changed code got its current form is a possible later variant.
  - **Forum (Oct 26):** several teams report no gain from their LoRAs (752797, 748051), in line with l1 and l2.
- 2026-10-26: **v4-tb1024-7m scored 0.17** (ref 57641828, 10/58). It was submitted Oct 25 at 20:12 UTC and was COMPLETE by Oct 26 20:13 UTC (polled every 20 minutes).
  - **Three bundles in a row scored exactly 10 of 58:** v4 (6 minutes), v4-7m and v4-tb1024-7m. On the dev set they resolve 40, 44 and 46 of 125 at their caps. Hidden tasks resolve about half as often as dev tasks (17% against 32-37%), so a gain of 4-6 dev tasks is worth about 1-3 hidden ones, within one run's noise (identical zips have scored 0.15-0.22). The public score can't rank these bundles.
  - **Runtime:** it fit in 12 hours at a 12.2-hour dev projection, as expected after v4-7m fit at 12.7.
  - **Leaderboard** (3,855 teams): 4 at 0.24, 46 at 0.22, 199 at 0.20, 530 at 0.18 and 643 at 0.17. We rank 1,163. Gold is the top 17; the 17th place is a 0.22 from Oct 24, so a new entry needs 0.24 (14/58).
  - **Next submission:** none is ready. v5 waits for its TPU A/B (ab2, after gen5) and its GPU dev run (Oct 31).
- 2026-10-27: **v5's test command now shows timeouts** (zip sha256 64b9802a…; ab2 and v5dev both take this version).
  - **Test runs on the dev set are short.** Over the five dev runs (614 runs), agents ran a whole test file 68 times: median 1.8 s, p90 23.5 s, at most 240 s, and 3 took over 60 s. They ran `-k` or node-id selections 45 times (median 2.8 s, p90 35 s).
  - **A timed-out run was invisible:** `timeout` killing pytest behind `| tail` leaves only the progress dots and exit code 0, so v5's "if that times out, rerun with `-k`" could never trigger. The command is now `(timeout 60 python -m pytest FILE -q 2>&1; echo "exit=$?") | tail -15`, and the prompt says `exit=124` means a timeout. The limit went from 90 to 60 seconds.
  - **The scorer's runtime risk:** in 752017 a team's agent that re-ran the whole touched test file at every check ran past 12 hours on the scorer, though on the public repos it had cost only 5% more median time per task. v5 runs the file once or twice, 60 seconds at most each, but its cap must leave room for hidden tests that run slower than ours. That is decided after v5dev.
  - **pytest works on the scorer:** the harness masks pytest and unittest in the sandbox only when `enable_sandbox_testing` is False, and the default is True (HARNESS_README). The team's timeout also means their test runs ran.
- 2026-10-27: **gen5 completed: 400 runs, 70 resolved.** `g4agent-tpu-gen5` was pushed Oct 25 at 22:45 UTC and got its TPU Oct 27 at 02:29, after 27.7 hours in the queue.
  - **Setup:** installs took 6.5 minutes, and the bf16 server was ready after 20. All 24 replayed GPU requests matched the GPU's prompt token ids. It decoded 70.6 tokens/s alone and 48.2 with 4 agents (time scale 0.72).
  - **Environments:** building them for 400 tasks took 48 minutes (02:57–03:45) with the TPU idle, and Kaggle didn't cancel the session. So tg1's setup works again: build after the server is up, 4 threads. The three cancelled sessions had built with 32 threads during the server's start.
  - **Runs:** 03:46–10:01 UTC, 64 an hour. It resolved 70:
    - 41 of the 97 tasks never attempted before (42%);
    - 23 of the 295 that no earlier run had resolved (8%);
    - 6 of the 8 resolved before.

    62 patches were empty. 68 runs (17%) reached the 80-turn limit, looping on `submit_patch`; `sft_data.py` cuts those loops.
  - **Time and quota:** every task was done by 10:02, 7.55 hours into the 8.4-hour budget. 4.40 TPU-hours are left until the Oct 31 refresh, and ab2 gets them. The outputs are in `~/gemma4-work/results/tpu_gen5/gen/v4k`, for an l3 if G3 (Nov 6) continues the LoRA track.
- 2026-10-27: **v5 submitted as a runtime probe** (ref 57706067, 15:40 UTC), at the user's request, while no other bundle is ready: `agents/v5` at 7 minutes (zip sha256 64b9802a…) via `jarski/g4agent-submit` v6, whose output zip matched the local one.
  - **If it scores,** its test-file checks fit in 12 hours at 7 minutes, and v5 is a final candidate.
  - **If it times out,** only the slot is lost, and v5's cap drops to 6 minutes.
  - One public score can't show whether v5 resolves more tasks (v4, v4-7m and v4-tb1024-7m resolve 40, 44 and 46 dev tasks and all scored 10/58); ab2 and v5dev measure that.
- 2026-10-28: **ab2: v5 resolves no more dev tasks than tb7 (v4-tb1024-7m), and its checks rarely save a fix.** `g4agent-tpu-ab2` got its TPU 18.7 hours after the push (container start Oct 28 04:56 UTC).
  - **Setup:** the same as gen5's: 24/24 replayed requests matched, 48.2 tokens/s with 4 agents, time scale 0.72. The runs went from about 06:00 until the quota-limited deadline at 09:02: 161 runs in four interleaved arms (tb7a, v5a, tb7b, v5b). Every arm ran the same 39 tasks: all 26 regression-prone tasks and 13 others. The median cap was about 7.3 scorer-minutes.
  - **Resolved at equal caps** (two passes per bundle, 39 tasks): 10 vs 10 at 5–6 minutes, 11 vs 11 at 7. On the regression-prone tasks it was 2 vs 1, on the others 9 vs 10. Each bundle resolved more passes on 2 tasks than the other.
  - **Broken existing tests:** 27 of v5's unresolved runs failed a PASS_TO_PASS test, against 26 of tb7's. In 9 of v5's and 10 of tb7's, every FAIL_TO_PASS test passed.
  - **v5's prompt changed what the agent does,** on the 39 tasks, over 78 runs per bundle:
    - it ran the changed code's whole test file after its edit in 41 runs (tb7: 3);
    - it wrote a repro script in 58 (tb7: 26);
    - it looped on `submit_patch` in 3 (tb7: 30, with 1,295 submit calls against v5's 73).
  - **Why the checks didn't help:**
    - In 18 of v5's 27 regression runs, the agent never ran the file holding the broken test after its edit; 11 ran no test at all.
    - In the 5 runs where it saw the broken test fail (a2a-python-576 and xarray-10863 twice each, markdown-1587), it ran out of time (4) or calls (1) while fixing it.
    - Twice the file passed locally and broke only with the hidden test patch (click-3239, dbt-databricks-1428).
  - **What the checks cost** (over all their runs: tb7 82, v5 79):
    - 34 of v5's runs hit the time cap (tb7: 26) and 13 the call cap (tb7: 8);
    - 15 patches were empty (tb7: 7);
    - repro scripts often failed on guessed imports;
    - v5 took 5.96 scorer-minutes per task on these 39 hard tasks, against tb7's 5.68.
  - **Where the dev runs lose tasks** (tb1024's GPU run, 125 tasks):
    - 32 runs edited the gold file and ended on their own with a wrong fix (15 of them after a passing check);
    - 24 hit the time cap and 15 the call cap;
    - only 4 broke an existing test.

    So checking for regressions can win back a few tasks at most, and the wrong fix is the main loss.
  - **Next:** v5dev (GPU, Oct 31) still runs, because v5 is submitted and could be a final if it resolves as many dev tasks as tb1024 with the thinking budget enforced. The outputs are in `~/gemma4-work/results/tpu_ab2/gen`.
- 2026-10-28: **v5 scored 0.20** (ref 57706067, 12/58; submitted Oct 27 15:40 UTC, scored by 19:11 UTC Oct 28).
  - **Runtime:** it finished within 12 hours at 7 minutes, test-file runs included.
  - **Gain:** 12 against the 10/58 of three earlier bundles is 2 tasks, within one run's noise. ab2 found v5 equal to tb7 on the dev set. By W6's rule, a public difference of under 4 tasks that local runs don't confirm says nothing about the private score.
  - **Finals for now:** v5 and v4-tb1024-7m. They resolve about as many dev tasks, and different prompts make their misses less alike. v5dev (Oct 31) checks v5 on all 125 dev tasks.
  - **Leaderboard** (4,041 teams): 6 at 0.24, 50 at 0.22, 223 at 0.20, 579 at 0.18 and 692 at 0.17. We rank 278 (was 1,163). Gold is the top 18; the 18th place is a 0.22 from Oct 27, so a new entry still needs 0.24 (14/58).
- 2026-10-31: **v5dev: on the GPU, v5 resolves fewer dev tasks than tb1024, so its checks don't pay.** `g4agent-v5dev` was pushed at the Oct 31 quota refresh (00:06 UTC). Its 125 runs went from 00:53 to 04:46 UTC with 6 workers, at time scale 2.07 from its own benchmark. The decode slowdown was only ×1.66, so the runs got about 8.8 scorer-minutes. The session used 8.34 quota-hours, which leaves 21.66 until the Nov 7 refresh.
  - **At equal scorer-minute caps** (`capsim.py --vs tb1024`):

    | Cap (min) | 5 | 5.5 | 6 | 6.5 | 7 | 7.4 |
    |---|---|---|---|---|---|---|
    | v5 resolved | 33 | 35 | 38 | 38 | 38 | 38 |
    | tb1024 resolved | 41 | 43 | 45 | 46 | 46 | 46 |

    At 7 minutes, 5 tasks were resolved only by v5 and 13 only by tb1024 (McNemar p = 0.10). At its own cap v5 resolved 41.
  - **Against our other GPU runs**, at 7 minutes on the 114 tasks all five ran: v5 35, v4 40, tb1024 44, l2 45 and pub5 31. 57 tasks were never resolved, 20 were resolved by all five runs, and 37 by some.
  - **Its misses are no less alike than v4's:** 15 tasks differ between v5 and tb1024, and 14 between v4 and tb1024. So a different prompt doesn't make a second final pick more complementary.
  - **What its checks did:**
    - pytest ran after the edit in 31 of v5's 41 resolved runs and in 23 of its 29 wrong-fix runs (runs that edited a gold file and ended on their own). For tb1024 it was 6 of 47 and 7 of 32.
    - Still, 18 unresolved runs broke an existing test, against tb1024's 13 (5 each where every FAIL_TO_PASS test passed).
    - Of v5's 18, 10 ran no pytest after the edit and 13 never ran the broken test's file. 2 saw the failing test, then ran out of calls (click-3239) or time (pennylane-9298) before fixing it, as in ab2.
  - **What they cost** (each run at its own cap):
    - 29 runs hit the 40-call cap, against tb1024's 17; 25 hit the time cap, against 23.
    - Fewer runs ended on their own: 71 against 85, and 48% of those resolved, against 53%.
    - The median run made 31 tool calls against 24. 15 patches were empty against 13.
    - At the 7-minute cap v5 took 5.48 scorer-minutes per task against 4.97: a 13.2-hour projection against 12.2.
  - **Runtime:** v5 scored within 12 hours although its dev projection at 7 minutes is 13.2 hours. So capsim's projection overstates the hidden run, by at least 10% for v5: hidden tasks may run faster, or the overhead may be under 1 minute per task. The largest projection that has finished is now 13.2 hours, but that holds for v5's own time distribution, not as a general margin.
  - **Finals:** tb7 (v4-tb1024-7m) leads on local evidence.
    - On the dev set the second pick is v4-7m (44 by replay) ahead of v5 (38), with equal complementarity.
    - v5's public 12/58 against 10/58, and ab2's tie, pull the two back to about equal.
    - So v5 and v4-tb1024-7m stay the finals for now. The Dec 2 selection weighs all the evidence then, and v4-7m is the alternative to v5.
  - **What v5 keeps:** its line telling the agent to stop after `submit_patch` cut runs with more than one submit from 30 to 3 in ab2, and submit calls from 1,295 to 73. It costs no calls, so any later bundle should keep it.
  - **Prompt changes have now all tied or lost on the dev set:** v1, v3, v5 and pub5. The thinking budget (1024 instead of 2048) is the only change that pointed up. The outputs are in `~/gemma4-work/results/v5dev/v5`.
- 2026-10-31: **ab3's first session was cancelled, not by us.** It was pushed at 05:15 UTC and passed its benchmark: 35.1 tokens/s alone, time scale 2.07. Kaggle cancelled it (CANCEL_ACKNOWLEDGED) at about 05:50, 10 minutes after the runs began, while the task environments were building; its log stops at 05:40:36 with no error. It used about 0.5 quota-hours, and it was re-pushed unchanged at 05:51 (version 2, 21.2 quota-hours left). This is the fourth unexplained cancellation (CLAUDE.md); its files are in `~/gemma4-work/results/ab3_cancel1*`.
  - **The re-push was cancelled at the same point:** benchmark passed (35.2 tokens/s, time scale 2.08), runs begun at 06:19:39, log silent from 617 s into the container, CANCEL_ACKNOWLEDGED by 06:29. In v5dev the first environments were reported 204 s after the same line. The two sessions differ from v5dev only in holding two bundles and two arms (devab1 ran two arms on Oct 12 without trouble). Together they used 0.86 quota-hours (20.8 left). Files in `~/gemma4-work/results/ab3_cancel2*`.
  - **Next:** tb512 alone in a new notebook (`g4agent-tb512`, pushed 06:31), compared with tb1024's Oct 24 run, as v5dev was. If it survives, the tb1024 rerun gets a session of its own; if it is cancelled at the same point too, the cause is on Kaggle's side, and the next attempt waits some hours.
- 2026-10-31: **tb512: a thinking budget of 512 resolves fewer dev tasks than 1024, so tb1024 stays.** `g4agent-tb512` ran `agents/v4-tb512-7m` alone, pushed at 06:31 UTC. It got past the point where ab3 was cancelled twice. Its benchmark decoded 35.2 tokens/s alone (time scale 2.07), and its 125 runs went from 06:58 to 10:20 UTC. The decode slowdown was ×1.71, so the runs got about 8.6 scorer-minutes. The session used 7.27 quota-hours, which leaves 13.53 until the Nov 7 refresh.
  - **At equal scorer-minute caps** (`capsim.py --vs tb1024`):

    | Cap (min) | 5 | 5.5 | 6 | 6.5 | 7 |
    |---|---|---|---|---|---|
    | tb512 resolved | 36 | 39 | 39 | 39 | 39 |
    | tb1024 resolved | 41 | 43 | 45 | 46 | 46 |
    | tb512 projection (h) | 10.3 | 10.7 | 11.0 | 11.2 | 11.4 |
    | tb1024 projection (h) | 10.7 | 11.1 | 11.5 | 11.9 | 12.2 |

    At 7 minutes, 6 tasks were resolved only by tb512 and 13 only by tb1024 (McNemar p = 0.17). At its own cap tb512 resolved 40.
  - **The time it saves doesn't pay for the tasks:** at 7 minutes it takes 8% less time per task (4.57 scorer-minutes against 4.97), but tb1024 at 6 minutes projects the same 11.5 hours and resolves 45.
  - **The budget held:** 0.5% of tb512's calls thought past 512 tokens, against 12.8% of tb1024's (90th percentile 490 tokens against 655).
  - **Where it lost:**
    - With shorter thoughts it made more calls (median 27 tool calls against 24) and hit the 40-call cap more often (29 runs against 17; the time cap 10 against 23).
    - The loss is in the runs that ended on their own: 34 of 86 resolved (40%), against tb1024's 45 of 85 (53%).
    - So the long thoughts it cut were decisions about the fix, not padding.
  - **Thinking budget so far,** one run each at 7 minutes: 2048 resolved 44 (v4, by replay), 1024 resolved 46 and 512 resolved 39.
  - **All five GPU dev runs at 7 minutes:** tb1024 46, v4 44, tb512 39, v5 38 and pub5 35. Together they resolved 57 tasks: 20 resolved in all five runs, 68 in none. tb512 and v5, both run on Oct 31, are 1 task apart.
  - **Next:** `g4agent-tb7r` (pushed 10:34 UTC, about 8.2 quota-hours) runs v4-tb1024-7m again, alone, on the 125 tasks. It shows how far one bundle moves between sessions, and whether tb7's lead holds now that both Oct 31 runs resolved fewer tasks. It uses this week's quota. The outputs are in `~/gemma4-work/results/tb512/tb512`.
- 2026-10-31: **Compaction removes the issue text, in most runs before the fix is final. `agents/v6` keeps it in the system prompt; the TPU A/B ab4 is pushed.**
  - **What compaction does** (read in the `--log-llm` logs): once a prompt passes 14,336 tokens, ADK replaces every event but the last 5 with the model's own summary, sent as a user message ("For context: ... said: <summary>"). The first user message, which holds the issue, goes with them.
    - In tb1024's dev run, 101 of 125 runs compacted (the first time at the 14th agent call, median), and 100 of them lost the issue text.
    - 74 runs edited source after it was gone. tb512, v5 and v4 look the same.
  - **Before or after the first edit** (runs, with resolved runs in parentheses):

    | | tb1024 | tb512 | v5 | v4 |
    |---|---|---|---|---|
    | compacted before the first edit | 48 (14) | 54 (10) | 51 (11) | 45 (9) |
    | compacted after it | 48 (18) | 37 (15) | 55 (22) | 54 (24) |
    | never compacted | 24 (15) | 30 (15) | 14 (8) | 21 (13) |
    | compacted, never edited | 5 (0) | 4 (0) | 5 (0) | 5 (0) |

    So about 40% of runs write their fix from a summary of the issue, and those resolve 19–29%. Long runs are also the harder tasks, so this doesn't measure the effect. The mechanism is direct, though: the prompt says to copy the issue's names and strings character for character, and after compaction they're gone. Interface tasks list the exact function names and signatures at the end of the statement.
  - **Swing tasks:** 37 tasks were resolved by some of the five GPU runs at 7 minutes but not all. Comparing resolved and unresolved runs of the same task:
    - Unresolved runs more often hit a cap (60% vs 23%).
    - They more often edited a source file outside the gold patch (0.23 files vs 0.04).
    - They ran more code before their first edit (2.3 commands vs 1.2).
    - 28% left an empty patch, mostly pub5's.
    - Resolved runs had larger patches (19 lines vs 12) and more often touched every gold file (47% vs 30%).
  - **v6** is tb7 with a final prompt section, "The issue, verbatim": "Long conversations get summarized, and a summary can drop exact names, signatures and strings. This copy of the issue stays unchanged:", followed by `{problem_description}`.
    - The harness puts the issue in session state, and ADK fills the placeholder on every call. With the mock model, the system prompt held the issue verbatim.
    - Cost: the issue sits in the context twice until the first compaction (median 1,654 characters, 90th percentile 4,838), so compaction comes about one call earlier.
    - Zip `~/gemma4-work/submissions/v6.zip` (sha256 6af139da9ea8dd92…).
  - **TPU A/B ab4** (`g4agent-tpu-ab4`, pushed 10:46 UTC): tb7 against v6 on the 125 dev tasks (`env/tpuab4_tasks.txt`, spread over repositories), two interleaved passes each, set up like ab2.
    - vLLM-TPU ignores the thinking budget. That applies to both arms alike, and it makes compaction come sooner.
    - The TPU quota was unused this week. If v6 wins there, the GPU checks it after the Nov 7 refresh.
  - **Two later checks weaken the case for v6:**
    - After the first compaction, only a median 39% of the issue's specific tokens (backticked spans, quoted strings, dotted or underscored names) are still in the context (tb1024; v5 34%, tb512 40%). But resolved and unresolved runs keep about as much (40% vs 44%).
    - On the 18 interface tasks, runs that compacted before their first edit still added the listed interface names more often than the others (86% vs 58% of names), yet resolved 4 of 20 runs against 19 of 35.
    - So the low resolve rate of runs that compact early is probably mostly the harder tasks. v6 may gain little; ab4 measures it at no GPU cost.
- 2026-10-31: **tb7r: v4-tb1024-7m resolves 48 of 125 at 7 minutes, against 46 on Oct 24. tb7's lead holds, and one bundle moves about ±2 tasks between sessions.**
  - **The session:** `g4agent-tb7r` was pushed at 10:34 UTC, and its 125 runs went from 10:56 to about 14:20 UTC. The time scale was 2.06 and the decode slowdown ×1.73, so the runs got about 8.5 scorer-minutes. It used 7.35 quota-hours, which leaves 6.18 until the Nov 7 refresh. The outputs are in `~/gemma4-work/results/tb7r/tb7r`.
  - **Two sessions of one bundle,** resolved at equal caps:

    | Cap (min) | 5 | 5.5 | 6 | 6.5 | 7 | 8 |
    |---|---|---|---|---|---|---|
    | tb7r (Oct 31) | 43 | 45 | 47 | 48 | 48 | 51 |
    | tb1024 (Oct 24) | 41 | 43 | 45 | 46 | 46 | — |

    - At 7 minutes, 38 tasks were resolved in both sessions, 18 in only one (10 only in tb7r, 8 only in tb1024) and 69 in neither.
    - 18 tasks that differ is what the noise model assumed: σ_diff ≈ 4.4 tasks per 125-task comparison, and √18 ≈ 4.2.
  - **The same day:** at 7 minutes tb7r resolved 48, tb512 39 and v5 38 (McNemar p = 0.08 and 0.05). So the other Oct 31 runs weren't low because of the day: tb512 and v5 are worse bundles.
  - **All six GPU dev runs at 7 minutes:** tb7r 48, tb1024 46, v4 44, tb512 39, v5 38 and pub5 35.
    - Together they resolved 63 tasks: 18 in all six runs, and 62 in none.
    - tb7 averages 47 over its two sessions (38%).
  - **An 8-minute cap** (`agents/v4-tb1024-8m`, section 9 item 8):
    - Replayed at 8 scorer-minutes, tb7r resolves 51 instead of 48, at a mean of 5.05 minutes per task (12.4 h projected).
    - v4's dev run averaged 5.24 minutes at 7 (12.7 h) and v5's 5.48 (13.2 h). Both scored within 12 hours, so their hidden runs took about as long per task as the dev runs, or less. tb7 at 8 minutes is shorter than either.
    - The other runs with longer caps gained 1 task (tb512, 7 to 8.6 minutes) and 2 (v5, 7 to 8.8).
    - Expect about +2 of 125 dev tasks, or about 1 of 60 private tasks.
  - **The submit loops cost little:** after a run's final patch was submitted, tb7 spent a mean of 0.13–0.28 scorer-minutes on repeated `submit_patch` calls, and v5, with its stop line, 0.07. Cutting them would save at most half an hour of the 12, so 8 minutes doesn't need the stop line.
  - **Compaction in tb7r** (runs, resolved in parentheses) looks like tb1024's run:
    - compacted before the first edit: 41 (11)
    - compacted after it: 51 (25)
    - never compacted: 25 (15)
    - compacted, never edited: 8 (0)

    After the first compaction a median 40% of the issue's specific tokens were still in the context: 46% in resolved runs and 43% in unresolved ones.
  - **Where unresolved runs fail:** we compared the units of the gold fix and of the agent's patch, where a unit is a file plus the top-level function or class named in a hunk header (approximate).
    - Of tb7r's 74 unresolved runs, 12 left an empty patch and 40 changed none of the gold fix's units. 17 changed some of them, and 5 changed all.
    - tb1024, tb512 and v5 look the same: 41, 49 and 43 runs changed none of the gold units.
    - So most failures change the wrong function or nothing at all, rather than make the wrong edit in the right place.
- 2026-10-31: **v4-tb1024-8m submitted** at the user's request (ref 57849697, 20:15 UTC): tb7 with an 8-minute cap, notebook `jarski/g4agent-submit` version 7, zip sha256 a4438a4f… (matched the notebook's output). It tests whether 8 minutes fits in 12 hours, and it is a candidate final if it does.
- 2026-11-02: **ab4: v6 resolves more dev tasks than tb7 on the TPU, and the gain is where the mechanism predicts it.**
  - **The session:** `g4agent-tpu-ab4` was pushed on Oct 31 at 10:46 UTC. It waited 30.6 hours in the queue, then ran its full 8.4 hours (Nov 1 17:23 to Nov 2 01:47 UTC) and completed. The replayed GPU requests matched token for token. 4 agents decoded 48.2 tokens/s per sequence, for a time scale of 0.72, and the runs got a median of about 7.4 scorer-minutes. It made 410 runs: tb7a 102 (33 resolved), tb7b 106 (30), v6a 101 (36) and v6b 101 (38). The outputs are in `~/gemma4-work/results/tpu_ab4/gen`. TPU quota left: 11.58 h until Nov 7.
  - **At equal caps on the 101 tasks every arm ran** (`ana/abn.py`). "v6 better" and "tb7 better" count tasks where one bundle resolved more of its two passes:

    | Cap (min) | 5 | 5.5 | 6 | 6.5 | 7 | 8 |
    |---|---|---|---|---|---|---|
    | tb7, 2 passes | 52 | 55 | 57 | 57 | 60 | 63 |
    | v6, 2 passes | 51 | 56 | 61 | 65 | 70 | 73 |
    | v6 better / tb7 better | 15 / 16 | 13 / 13 | 14 / 13 | 17 / 12 | 18 / 11 | 17 / 9 |
    | sign test p | 1.00 | 1.00 | 1.00 | 0.46 | 0.27 | 0.17 |

    - At 7 minutes, both v6 passes (35, 35) beat both tb7 passes (31, 29).
    - The gain appears only from 6.5 minutes on, so v6 needs time to use the issue it keeps.
  - **Where it gains:** tasks were split by the two GPU runs of tb7 (tb7r and tb1024), which are independent of ab4. Resolved runs at 7 minutes:
    - The 49 tasks where a GPU run compacted before its first edit: tb7 11, v6 20 (v6 better on 10, tb7 better on 4).
    - The other 52 tasks: tb7 49, v6 50 (8 and 7).
    - Split by ab4's own tb7 runs instead, it looks the same: 19 against 29 on the 55 tasks with early compaction, and 41 against 41 on the rest.
    - Interface tasks, whose statements list the exact names the tests use, went 12 to 7 for v6 (better on 4, worse on none).
    - v6 gained on the shorter half of the issues (38 against 29), not on the longer half (32 against 31). A long issue costs v6 more context to keep, and makes compaction come sooner.
  - **Compaction** (runs, resolved in parentheses):

    | | tb7a | tb7b | v6a | v6b |
    |---|---|---|---|---|
    | compacted before the first edit | 38 (10) | 38 (5) | 33 (9) | 37 (11) |
    | compacted after it | 39 (13) | 37 (12) | 47 (18) | 42 (19) |
    | never compacted | 19 (10) | 21 (13) | 17 (9) | 14 (8) |
    | compacted, never edited | 5 (0) | 5 (0) | 4 (0) | 8 (0) |

    v6 compacts a little more often (1.57 summaries per run against 1.41), but it resolves more runs that compacted, both before and after their first edit.
  - **Runtime:** v6 took 3% longer per task (mean 5.80 scorer-minutes against 5.61 on the TPU). Applied to tb7r's GPU run at 8 minutes (5.05), v6 at 8 minutes would average about 5.2. That is about v4-7m's 5.24, which scored within 12 hours.
  - **Earlier thoughts stay in the context, and should:** they are about 22% of the context before the first compaction. `include_thoughts: false` would drop them and delay compaction. But the Gemma 4 chat template renders a tool loop's earlier thoughts, so the model was trained with them, and the community measured a loss without them (35 vs 48–51 of 129, forum 746250). So it isn't worth testing.
  - **Hints:** the hidden tasks may have `hints_text` (the data page says it may be empty), which compaction would drop like the issue. Our dev and public tasks have none, so a `{hints?}` copy can't be tested, and a long one would make compaction come sooner. v6 stays as tested.
  - **Next:**
    - The GPU runs v6 on the 125 dev tasks after the Nov 7 refresh, compared with tb7r and tb1024.
    - A second TPU A/B (ab5) runs the 8-minute bundles, v6-8m against tb8, starting with the 24 tasks ab4 didn't reach.
    - If both confirm the gain, v6-8m is the next submission, once tb8 shows that 8 minutes fits. (It did, on Nov 2.)
- 2026-11-02: **v4-tb1024-8m scored 0.15** (9/58, ref 57849697) **within the 12-hour limit**. It was submitted Oct 31 at 20:15 UTC and was COMPLETE by Nov 2 at 05:38, after 33 hours.
  - **Runtime:** an 8-minute cap fits for a bundle that averages 5.05 scorer-minutes per dev task (12.4 h projected). v5's 5.48 at 7 minutes (13.2 h) fit too.
  - **Score:** 9 against tb7's 10 is within noise.
    - On the dev set, two runs of one bundle disagree on about 14% of tasks, and fewer at the hidden set's lower resolve rate.
    - So a difference between two submissions on the same 58 tasks has σ ≈ 2.5 tasks.
    - Public scores of the v4 family so far: v4 10, v4-7m 10, tb7 10, v5 12 and tb8 9, a mean of 10.2 (17.6%).
  - **Finals:** the dev replay puts the extra minute at +1 to +3 of 125 tasks: +3 for tb7r, +1 for tb512 and +2 for v5 from 7 to about 8.5 minutes. That is about +1 of 58, and the public score doesn't overturn it. So tb8 replaces tb7 as a final.
  - **Leaderboard on Nov 2:** 4,381 teams, so gold is the top 18.
    - One team has 0.29, 8 have 0.24 and 61 have 0.22.
    - We are 290th at 0.20 (v5).
  - **v6's long-issue risk** (`ana/issuetok.py` on ab4's request logs):
    - v6's copy of the issue costs 0.29 tokens per character.
    - tb7's first prompt has a median of 3,428 tokens and at most 7,017, so v6's reaches the 24,576-token limit only with issues over about 37,000 characters.
    - Such issues: 6 of 6,542 SWE-rebench tasks (0.09%), 2 of the dev source's 361 and none of the 129 public tasks, whose issues have a median of 418 characters and at most 10,095.
    - At worst that loses a task or so, which tb7 would rarely resolve anyway.
- 2026-11-02: **v6-8m submitted** at the user's request (ref 57922671, 22:09 UTC): v6 with an 8-minute cap, notebook `jarski/g4agent-submit` version 8, zip sha256 72bb74e8… (matched the notebook's output). It checks that v6's extra 3% of time per task still fits in 12 hours at 8 minutes, and it is a candidate final if ab5 and the GPU run confirm ab4.
- 2026-11-04: **ab5: on the TPU, v6-8m resolves more dev tasks than tb8, as v6 did against tb7 in ab4.**
  - **The session:** `g4agent-tpu-ab5`.
    - It was pushed on Nov 2 at 02:03 UTC, waited 36.7 hours in the queue, then ran its 8.4 hours (Nov 3, 14:48 to 23:00 UTC) and completed.
    - It made 426 runs: tb8a 108 (32 resolved), tb8b 106 (28), v68a 108 (34) and v68b 104 (32).
    - Time scale 0.67–0.68, median cap about 8.4 scorer-minutes. TPU quota left: about 3.2 h until Nov 7.
    - The outputs are in `~/gemma4-work/results/tpu_ab5/gen`.
  - **At equal caps on the 104 tasks every arm ran** (`ana/abn.py`):

    | Cap (min) | 5 | 6 | 6.5 | 7 | 8 |
    |---|---|---|---|---|---|
    | tb8, 2 passes | 42 | 47 | 47 | 51 | 55 |
    | v6-8m, 2 passes | 49 | 54 | 58 | 60 | 65 |
    | v6-8m better / tb8 better | 13 / 9 | 14 / 9 | 16 / 7 | 16 / 8 | 15 / 7 |
    | sign test p | 0.52 | 0.41 | 0.09 | 0.15 | 0.13 |

    Both v6-8m passes beat both tb8 passes at 7 minutes (32 and 28 against 27 and 24) and at 8 (33 and 32 against 28 and 27).
  - **Pooled with ab4** (`ana/abpool.py`): 125 tasks, 80 of them in both sessions, 410 passes per bundle.
    - At 7 minutes the baseline (tb7 in ab4, tb8 in ab5) resolved 111 runs and v6 130. v6 was better on 26 tasks and worse on 15 (p = 0.12).
    - At 8 minutes: 118 against 138, better on 25 and worse on 12 (p = 0.047).
  - **Where it gains, again.** Tasks were split by the GPU runs of tb7, as for ab4. Pooled at 7 minutes:
    - The 66 tasks where a GPU run compacted before its first edit went from 23 to 38.
    - The other 59 went from 88 to 92.
    - In ab5 alone: 12 to 18, and 39 to 42.
    - On the 24 tasks ab4 hadn't reached, v6-8m did no better: 11 against 13 at 7 minutes, and 13 each at 8. That is a small sample.
  - **Runtime:** v6-8m's passes averaged 5.85 and 6.11 scorer-minutes, against 5.86 and 6.07 for tb8's. With ab4's +3%, v6 costs about 1–2% more time.
  - **The stated budget:** on the 80 tasks both sessions ran, we compared each bundle with its own 8-minute version at equal caps.
    - tb8 (its first message says 8 minutes) resolved fewer than tb7 (says 7): 35 against 43 at 6 minutes, and 38 against 46 at 7.
    - v6-8m and v6 tied: 45 against 45, and 49 against 50.
    - At those caps the stated budget is the only difference between the bundles, and it changed nothing for v6, so tb's gap is most likely noise between the sessions.
    - Each at its own cap, the four resolved: tb7 46, tb8 42, v6 50 and v6-8m 52.
    - The harness tells the agent its time only in the first message and in `get_status`. The `budget_warning` counts only tool calls.
  - **Verdict:** the two TPU sessions agree. v6 resolves about 17% more runs than tb7 (130 against 111 at 7 minutes), mostly where tb7 loses the issue to compaction before its first edit. v6-8m is the lead candidate for a final, once its submission shows it fits in 12 hours. The GPU run after the Nov 7 refresh checks it on the scorer's own stack: v6 at 7 minutes, against tb7r and tb1024.
- 2026-11-04: **v6-8m scored 0.17** (10/58, ref 57922671) **within the 12-hour limit**. It was submitted Nov 2 at 22:09 UTC and was COMPLETE by Nov 4 at 06:12, after 32 hours.
  - **Score:** 10 against tb8's 9 and tb7's 10 is within noise (σ ≈ 2.5 tasks for a difference on the same 58 tasks).
    - The TPU A/Bs' +17% (relative) would predict about +1.7 tasks over tb7 on 58, so the score neither confirms nor contradicts them.
    - Public scores of the v4 family: v4 10, v4-7m 10, tb7 10, v5 12, tb8 9 and v6-8m 10.
  - **Runtime:** v6 at 8 minutes fits, so the issue copy's extra time per task does too.
  - **What binds at 8 minutes** (tb7r replayed, and how its runs ended):
    - At 8 scorer-minutes only 14 of 125 runs were still going, and none of tb7r's resolved runs needed more than 8.
    - The run cap was about 8.5. Of all 125 runs:
      - 88 ended on their own (48 resolved)
      - 26 hit the 40-call cap (3 resolved)
      - 11 hit the time cap (none resolved)
    - tb1024 (cap about 7.3): 80, 20 (2) and 25 (4).
    - So from 8 minutes on, the call cap ends more runs than the time cap does.
    - A 9-minute cap would add about 0.1 minutes per task and little else.
- 2026-11-04: **Next lever: the call cap.** ab6 and ab7 (section 9 item 8) test `agents/v6-8m-50c`: v6-8m with 50 tool calls in `eval_config.yaml` and in the prompt's budget line. The runs that hit 40 calls:
  - tb7r had 26: 18 with a patch, 5 never edited, 3 resolved. 13 made their first edit after call 30, i.e. only after the harness's `budget_warning` ("Only N tool call(s) remaining … Finalize your edits"), which starts at 10 calls left.
  - v6's TPU runs (ab4 + ab5) had 73: 60 with a patch, 12 resolved, 29 first edited after call 30.
  - So about half the capped runs are still exploring when the warning comes, and half are iterating on an edit. With 50 calls the warning comes at call 40.
- **Ideas checked in v6-8m's ab5 runs (8,300 agent calls) and set aside:**
  - **Output tokens:** a mean of 261 per call: about 170 of thought, 70 of tool arguments, and almost no visible text. The forum's "restating a file after read_file" (755291, a 12B audit) doesn't happen here.
  - **Re-reads:** 197 of 2,333 `read_file` calls (8%) repeated an earlier read of the same range, with no edit to that file in between. That is about one call per run, half of them after a compaction. Cutting them would gain about one call in 40.
  - **`submit_patch`:** 1,951 calls, the TPU's submit loops. They use no tool calls and, on the GPU, little time (log, Oct 31).
- 2026-11-05: **ab6** (`g4agent-tpu-ab6`, v6-8m against `agents/v6-8m-50c` on the first 40 tasks of `env/tpuab7_tasks.txt`) ran for its 3.08 hours (14:35–17:40 UTC) and was stopped at its deadline.
  - Runs per arm: v6-8m 27 and 27, 50c 27 and 24. 24 tasks were run in all four arms.
  - At 8 minutes on those 24, v6-8m resolved 8 runs (3 + 5) and 50c 11 (7 + 4). 50c was better on 6 tasks and worse on 4 (p = 0.75). At 7 minutes: 7 against 11 (p = 0.51).
  - **Time:** on these call-heavy tasks, 50c's passes averaged 6.67 and 7.67 scorer-minutes, against 6.24 and 6.54 for v6-8m.
  - Too small to judge alone; it gets pooled with ab7 (`ana/ab6_abn.txt`).
- 2026-11-07: **v6 on the GPU (`g4agent-v6dev`) shows no gain over tb7.**
  - **Setup:** v6 at its nominal 7 minutes on the 125 dev tasks, run like tb7r and tb1024 (6 workers, time scale 2.08 from the session's benchmark, run cap about 8.3 scorer-minutes). Pushed Nov 7 at 00:34 UTC, COMPLETE by 04:52.
  - **Resolved:** 50 of 125 as run. At equal caps (`capsim.py --vs`; `union.py` at 8):

    | scorer-minutes | v6 | tb7r | tb1024 |
    |---|---|---|---|
    | 6 | 44 | 47 | 45 |
    | 7 | 46 | 48 | 46 |
    | 8 | 48 | 51 | 47 (run cap 7.4) |

    McNemar against tb7r: p = 0.66, 0.83 and 0.65; against tb1024, 1.0 at every cap.
  - **Not even where the TPU gained** (`ana/gpusplit.py`, output in `ana/v6gpu_split.txt`). Tasks were split by two other GPU runs, tb512 and v4dev, so the split is independent of all three runs compared.
    - The 72 tasks where one or both of those runs compacted before their first edit: v6 17, tb7r 17, tb1024 17 at 7 minutes. On the TPU the pooled gain was there (23 to 38).
    - The other 53: 29, 31 and 29.
    - v6's own runs compacted before their first edit more often: 55 runs (13 resolved), against tb7r's 41 (11) and tb1024's 48 (14). The issue copy makes the system prompt longer, so the first compaction comes a call earlier (median call 13 against 14).
  - **Time:** v6 averaged 5.23 scorer-minutes per task at 7 minutes (tb7r 4.89, tb1024 4.97) and 5.49 at 8 (tb7r 5.05). That is 5–9% more (5.23 against 4.97 is 5%), where the TPU had shown 1–3%.
    - Model time per run: median 505 s against 414 and 412.
    - Output tokens per run: mean 9,393 against 8,762 and 8,572.
    - Summaries per run: 1.6 against 1.4.
    - Ends: 82 on its own (47 resolved), 23 at the time cap (none), 20 at the call cap (3). tb7r: 88, 11 and 26.
    - At 8 minutes the 120-task projection is 13.2 h against 12.4 h. v6-8m scored within 12 hours anyway (Nov 4).
  - **Verdict:**
    - On the scorer's own stack v6 resolves no more than tb7 (46 against a mean of 47 at 7 minutes), and nothing more on the tasks where its mechanism should work.
    - One GPU run gives this comparison σ ≈ 4 tasks. The TPU's predicted +5 or +6 is about 1.7σ away. Combined with the TPU A/Bs, v6 gains about 3 of 125, which is not significant, at 5–9% more time.
    - So v6-8m is no longer the clear first final. tb8 and v6-8m are about even, and Kaggle counts the better of two finals, so for now the finals are those two (section 9 item 8).
  - **Why the TPU and GPU differ is open.** vLLM-TPU ignores the thinking budget, so the TPU's runs may fill their context differently. Or the TPU's +17% was partly noise: p = 0.047 pooled, after a choice of caps and splits.
- 2026-11-08: **ab7: 50 tool calls resolve no more than 40** (`g4agent-tpu-ab7`: v6-8m against `agents/v6-8m-50c`, three passes each on `env/tpuab7_tasks.txt`).
  - It ran its full 8.4 hours (Nov 7, 14:41–23:05 UTC) and was stopped at its deadline: 59–61 runs per arm, 58 tasks in all six arms (`ana/ab7_abn.txt`).
  - At 8 minutes on those 58, v6-8m resolved 50 runs (15 + 14 + 21) and 50c 47 (18 + 15 + 14). 50c was better on 7 tasks and worse on 10 (p = 0.63). At 7 minutes: 41 against 44 (p = 0.80).
  - **Pooled with ab6** (`ana/abpool.py`, output in `ana/abpool_ab6ab7.txt`; 58 tasks, 222 passes per bundle):
    - At 8 minutes: 58 against 58, better on 7 tasks and worse on 9 (p = 0.80).
    - At 7 minutes: 48 against 55, better on 9 and worse on 5 (p = 0.42).
  - **How the runs ended** (all runs of both sessions; `ana/callpast2.py`, output in `ana/ab67_callpast.txt`):

    | bundle | on its own | call cap | time cap | turn limit | resolved |
    |---|---|---|---|---|---|
    | v6-8m (40 calls), 232 runs | 73 | 73 | 61 | 25 | 59 |
    | v6-8m-50c, 233 runs | 93 | 57 | 56 | 27 | 59 |

    With 50 calls, 16 fewer runs hit the call cap and 20 more ended on their own, but no more were resolved. The runs that a 40-call cap cuts short are mostly lost anyway: in tb7r's GPU run, 3 of 26 resolved (log, Nov 4).
  - **Time:** 50c's passes averaged 6.56 scorer-minutes on ab7's shared tasks, against 6.57 for v6-8m, and 7.17 against 6.39 in ab6. Pooled, that is about 2.5% more.
  - **Verdict:** no gain, at a little more time. 50c won't ship and gets no GPU check. The finals stay tb8 and v6-8m.
  - **Tool calls the harness doesn't count.** When vLLM's gemma4 parser drops an argument (mostly `old_string`), ADK rejects the call ("mandatory input parameters are not present") before the harness's budget counts it.
    - The model then often retries the same call. A v6-8m run in ab7 retried `edit_file` 10 times in a row before patching with `run_command`, and each retry cost a model call.
    - In the GPU dev runs (`ana/badcalls.py`, output in `ana/badcalls_gpu.txt`), 6–24 of 125 runs per bundle had such calls (tb7r 11, tb1024 15, v6 24), with a median of 3–7 per affected run and up to 57.
    - Pooled over six GPU runs, 30% of the affected runs resolved, against 38% of the others. Even if they all resolved at the others' rate, the gain would be about 1.4 tasks of 125, and less in fact, since harder tasks need larger edits. A prompt line against it isn't worth a session on its own.
  - **The time stated in the prompt.** Every 7- and 8-minute bundle of the v4 family still carries v4's line "You have 40 tool calls and 6 minutes" in its system prompt, while the harness's first message states the real 7 or 8. All their scored runs had it. On the TPU the first message's 7 or 8 changed nothing for v6 (log, Nov 4), and a prompt that says 8 might make runs longer, which the 12-hour limit can't afford. Left as it is.
- 2026-11-08: **Why `edit_file` calls lose `old_string`, and `agents/v6-8m-ef`.**
  - **The cause, from the raw output** (token ids decoded with the 31B's tokenizer; `ana/badraw.py`, `ana/badwhy.py`): the model closes a string argument with a backtick instead of Gemma's string delimiter `<|"|>`. vLLM's gemma4 parser then runs that string on into the next argument (`new_string` swallows `,old_string:`), so `old_string` is missing and ADK rejects the call.
  - **How often** (six GPU dev runs, 750 runs; `ana/badtrig.py`, `ana/badesc.py`): 751 of 2,900 `edit_file` and `write_file` calls broke this way (26%; a paper-track writeup reports about 28%, forum 756607).
    - First attempts broke 7.4% of the time (167 of 2,251). A retry right after a broken call broke again 90% of the time (584 of 649).
    - `write_file` never broke (333 calls).
  - **What predicts it** (first attempts, by how `old_string` was written):
    - one line holding `\n` escapes instead of line breaks: 21% (389 calls)
    - a single plain line: 11.5% (156)
    - several real lines: 4.8% (1,371)
    - Strings ending with a line break broke 3.4% of the time, others 10.1%. Triple quotes and backticks inside the string barely mattered.
    - Escaped calls that did parse mostly worked (268 of 307 edits succeeded), so the harm is the broken calls and the retry loop, not the escapes.
  - **On the TPU it is worse** (ab7's v6-8m arms, call-heavy tasks): first attempts broke 34%, 38% and 17% in the same three forms, retries 91–99.6%. 64 of 178 runs had rejected calls, and they resolved 20% against 32%.
  - The forum (756607) reports the same mechanism and a one-line prompt fix that cut affected calls from 4.5% to 1.2%, with no gain on the public leaderboard.
  - **`agents/v6-8m-ef`** is v6-8m with two lines in its edit section:
    - Write `old_string` and `new_string` as whole lines, with real line breaks instead of `\n` escapes, each ending with a line break.
    - What the error means (a string ended with a backtick instead of its closing quote), and never to resend the call unchanged.
  - **The expected gain is small.** On the GPU, 13% of runs had rejected calls and resolved 30% against 38%, so even a full fix gains about 1.4 of 125 dev tasks. It should also save time: each broken call costs a model call, and one affected run lost 57.
  - **Tests, on free quota:**
    - TPU A/B `g4agent-tpu-ab8`: v6-8m against v6-8m-ef, three passes each on the 75 dev tasks where the most earlier runs had rejected calls (`env/tpuab8_tasks.txt`). Pushed Nov 7 at 23:29 UTC.
    - GPU run `g4agent-v6efdev`: v6-8m-ef on the 125 dev tasks, set up like v6dev. Pushed Nov 7 at 23:29 UTC.
    - Proposed rule: if the broken calls drop and the resolved counts are no lower, v6-8m-ef replaces v6-8m as a final, once a submission (at your request) shows it fits in 12 hours.
- 2026-11-08: **v6-8m-ef on the GPU: the fix backfired, so it won't ship.** `g4agent-v6efdev` ran it on the 125 dev tasks (pushed Nov 7 at 23:29 UTC, COMPLETE Nov 8 at 03:58, 251 minutes of runs, about 9 quota-hours).
  - **Resolved:** 47 of 125 as run (run cap about 9.3 scorer-minutes). At equal caps: 39 against v6's 46 and tb7r's 48 at 7 minutes, and 43 against 48 and 51 at 8 (p = 0.38 and 0.13).
  - **Broken calls went up, not down** (`ana/badcalls.py`, `ana/badesc.py`, `ana/badwhy.py`; output in `~/gemma4-work/results/v6efdev_log/compare.txt`):
    - 29 runs had rejected calls (v6: 24), 299 calls in all (194), a median of 11 per affected run (7).
    - First attempts followed the new line: fewer escaped one-liners (60 against 75), more multi-line strings (258 against 211). But multi-line strings now broke 11.2% of the time against 6.2%. Most broken strings now ended with a line break followed by the backtick (70 against 16).
    - Retries still broke 90–100% of the time.
    - So naming the backtick in the prompt seems to have primed it, and "never resend it unchanged" didn't stop the loops.
  - **Time:** 5.62 scorer-minutes per task at 8 minutes, against v6's 5.49.
  - **Verdict:** v6-8m-ef won't ship. ab8 (TPU, queued) still runs, because the TPU quota has no other use before Nov 14; it measures the same with three passes per bundle on the 75 most affected tasks.
- 2026-11-08: **Decisions:** write a paper-track entry (draft in `paper/` by Nov 10, for you to review and post by Nov 12), and remove four Docker items (done: `g4agent-tunix-cpu`, `g4agent-kaggle-sim`, the build cache and a stopped container, about 7 GB).
- 2026-11-10: **Paper draft revised; a parser repair tested offline; forum and leaderboard check.**
  - **Paper** (`paper/writeup.md`, drafted Nov 8): the references are checked against arXiv and the proceedings, and section 4 now ends with the offline test below. The abstract said "26% of `edit_file` calls"; 26% is `edit_file` and `write_file` together, and `edit_file` alone is 29% (752 of 2,558). 2,947 words with references. You review it and post it by Nov 12, 23:59 UTC (`paper/notes.md`).
  - **A parser repair, tested offline** (`tools/parser_repair.py`). vLLM's own parsing functions, run from the 0.19.1 wheel's source, reproduce the server's parse of all 24,433 tool calls in the six GPU dev sessions. The repair: a string ends at a backtick or straight quote followed by `,<parameter name>:`, and a backtick that ends the last string is dropped.
    - It completes 600 of 767 broken calls (78%), and every broken call in 82 of the 102 affected runs. 767 counts every call missing a parameter its schema requires; Nov 8's 751 checked only the strings and missed 15 `write_file` calls that had lost their `filepath`.
    - It changes 6 well-formed calls, each by removing a stray backtick: 5 file paths such as ``repro.py` `` (the harness had created files with that name) and one `old_string` that ended in "`,filepath:".
    - 73% of the repaired edits have an `old_string` found verbatim in file text the model had read. Well-formed edits that pass this test applied 96% of the time (948 of 990), others 73% (478 of 651).
    - On v6efdev it completes 234 of 297 (79%). On TPU ab7, parsed with the GPU's parser, 721 of 944 (76%); its 26 changed well-formed calls are stray backticks too, and one call whose code had been parsed as extra keys.
    - It can't ship: the parser runs on the scorer's server. It supports lesson 3 of the paper.
    - Five responses held a well-formed call that the server didn't return: vLLM's reasoning parser kept it inside the thought (5 of about 20,000).
  - **Forum, Nov 10:**
    - The harness wheels are unchanged since Oct 12.
    - vLLM 0.19.1's gemma4 parser loops forever on an array argument whose element isn't wrapped in `<|"|>` and contains `]`, and the server then stalls for the rest of a scoring run (753973; fixed upstream in vLLM #41991; no host answer). Only `get_code_subgraph` and skills' `run_skill_script` take arrays, and our finals declare neither.
    - Another team found the same `old_string` mechanism and a one-line prompt fix that cut affected calls fourfold, with no gain on the public leaderboard (756607).
    - A public "0.24" bundle, rerun unchanged, scored 0.17 (757588): published scores are the best of several draws.
    - Open questions to the host: whether in-sandbox testing is on in scoring (757564), whether a skill script may call the inference server (757336), and whether linked issues reach the agent (757149).
  - **Leaderboard, Nov 10:** 5,257 teams, so gold is about the top 20. One team has 0.29, 11 have 0.24, 74 have 0.22 and 416 have 0.20 (757588). Gold today takes 0.24, or 0.22 with an early timestamp; our best is 0.20 (v5).
  - **Small-model leaderboard** (the host's notebook, Nov 10), for the Nov 28 check: 832 teams have an E2B or E4B score. The best is 0.12 (7/58, one team), then 0.10 (16 teams), 0.08 (79), 0.06 (222) and 0.05 (230). Small models reach about half the 31B's public scores.
  - **Compaction can't be tuned by a bundle:** the harness takes `events_compaction_config` from the scorer's config, never from the bundle (read in swegemma 0.2.11).
  - **Quota:** 12.9 GPU-hours and 11.6 TPU-hours until the Nov 14 refresh. ab8 is still queued (pushed Nov 7, 23:29 UTC).
- 2026-11-10: **Code release for the paper** (you chose it). Source in `paper/kit/` (`build.sh`, `README.md`, `make_notebook.py`).
  - The private dataset `jarski/gemma-4-agent-measurement-kit` (566 MB): our tools, `env/` without the files about the competition's public tasks (`pins.json` left empty), the 227-task SWE-rebench selection (CC BY 4.0) and the 125 valid ids, vLLM 0.19.1's gemma4 tool parser (Apache-2.0), and seven GPU dev runs (tb7r, tb1024, v6dev, v4dev, tb512, v5dev, v6efdev: timing, traces, model-call logs). No agent bundles, but each logged request shows its bundle's prompt. A scan for personal and secret strings found none.
  - The private CPU notebook `jarski/gemma-4-agent-measurement-kit-reproduce` reruns sections 2–5's GPU numbers from it: the parser test, and every equal-cap comparison of the paper (all match; tested locally under Python 3.11).
  - Checking the paper against the kit corrected two details: v6's extra time per task is 5–9%, not 6–9% (5.23 against 4.97 scorer-minutes is 5%; also fixed above and in CLAUDE.md), and the two sessions of "the same agent" differ in the time their first message states (6 and 7 minutes).
  - You attach both under the Writeup's Project Links; attached private resources become public after the Nov 12 deadline.
- 2026-11-10: **Paper submitted** (by you, about 19:40 UTC): the Writeup "Most Agent Fixes Don't Survive Measurement" in the paper track (`paper/writeup.md`; fields as listed in `paper/notes.md`).
  - Before posting, the body was cut by 75 words so that it is under 3,000 however counted (2,985 by `wc -w`, which counts table pipes; 2,890 as rendered). Section 5's "59 runs" became "no more runs were resolved", since its table's 58 counts the shared passes.
  - Card image `paper/card.png` (`paper/make_card.py`): a title tile for the square thumbnail and the five GPU comparisons inside the ±2σ noise bar. Track: "Total Prizes Available", the only one.
  - Project Links: the notebook and the dataset of the code release, which become public after the deadline. No DOI for now (permanent, and it doesn't affect judging; it can be generated later).
  - Correction: the notebook reruns the parser test and the equal-cap comparisons, not every GPU number of sections 2–5 (section 3's compaction counts and section 4's break-rate table come from the same logs but aren't in it).
  - Editable until Nov 12, 23:59 UTC.
- 2026-11-13: **TPU A/B ab8: on the TPU the prompt against broken calls helped, the opposite of its GPU run.** `g4agent-tpu-ab8` ran v6-8m (arms v68a–c) against v6-8m-ef (efa–c), three passes each, on the 75 dev tasks most prone to broken calls. Its container started Nov 10 at 13:31 UTC, and its deadline stopped it at 21:55 UTC after 63 tasks in all six arms (`~/gemma4-work/results/tpu_ab8_log/compare.txt`).
  - **Resolved:** at 8 minutes 63 runs for v6-8m-ef against 56 for v6-8m, over 189 passes each (better on 13 tasks, worse on 6; p = 0.17). At 7 minutes 61 against 52 (p = 0.12).
  - **Broken calls fell by 29%:** 680 rejected calls against 952, in 62 of 199 runs against 86 of 190.
    - First attempts followed the new line: fewer escaped one-liners (114 against 155), which broke less often (21% against 35%), and more multi-line strings (429 against 365), which broke about as often (15% against 17%).
    - Retries still broke 92–99% of the time in both.
  - **Time:** 5.8 scorer-minutes per task against 6.2, as run.
  - **On the GPU, the scorer's stack, the same prompt did the opposite** (log, Nov 8): 299 broken calls against 194, and 43 resolved tasks against 48 at 8 minutes. The GPU decides, so v6-8m-ef stays out.
  - **This is the third prompt change whose TPU A/B looked better than its GPU run:** v5 tied on the TPU and lost on the GPU, v6 gained on the TPU but not on the GPU, and now v6-8m-ef. The TPU serves bf16 weights and ignores the thinking budget, so its token-level behaviour differs from the scorer's int4 stack, broken calls included. From now on a TPU A/B can't decide a change on its own; only a GPU run can.
  - **Paper:** ab8 finished on Nov 10 at 22:03 UTC, before the Writeup deadline, but it wasn't read until Nov 13, so the paper doesn't mention it. Its limitations already say that TPU results may not transfer.
- 2026-11-14: **Leaderboard, forum and broken calls; temperature run pushed.**
  - **Leaderboard, Nov 13, 23:30 UTC:** 5,645 teams, so gold is about the top 21. One team has 0.29, 13 have 0.24, 88 have 0.22, 475 have 0.20 and 1,023 have 0.18. We have 0.20 (v5) at rank 320.
  - **Forum since Nov 10:**
    - The harness wheels are unchanged since Oct 12.
    - Submissions made on Nov 9 (11:00–16:00 UTC) have been pending for 4+ days, which blocks those teams' next submission. No host reply yet (747519, 758599, 758953).
    - A bundle whose only tool was a skill script scored 0.00 twice, though it resolved tasks locally in the harness's Docker mode: skill scripts may not run on the scorer (758547). Neither of our finals uses skills.
    - Another team traced the lost `old_string` to the template's sorted arguments too, and fixing it offline didn't raise their solves (758968). Their LoRA scored below its base, with thinking silenced by the adapter.
    - No host answer on whether in-sandbox testing is on during scoring (757564).
  - **Broken edit calls, by GPU dev run** (`ana/badthink.py`, `ana/badesc.py`, `ana/badcalls.py`). Share of first attempts at `edit_file` that broke:

    | Run | Thinking budget | First attempts broken | Runs with rejected calls | Rejected calls |
    |---|---|---|---|---|
    | v4dev | 2048 | 11 of 310 (3.5%) | 6 | 42 |
    | tb7r | 1024 | 15 of 321 (4.7%) | 11 | 66 |
    | tb1024 | 1024 | 24 of 301 (8.0%) | 15 | 132 |
    | tb512 | 512 | 28 of 314 (8.9%) | 21 | 129 |
    | v5dev | 1024 | 41 of 348 (11.8%) | 24 | 202 |
    | v6dev | 1024 | 47 of 322 (14.6%) | 24 | 194 |
    | v6efdev | 1024 | 55 of 331 (16.6%) | 29 | 299 |

    - **The thinking budget's cut is not the cause.** Pooled over the five runs with budget 1024, first attempts after a thought the budget cut off broke 8.0% of the time (23 of 287), against 11.9% after thoughts that ended on their own (159 of 1,336). Thoughts that leave a code fence open broke 8.1% of the time.
    - **The prompt matters more.** v5, v6 and v6-8m-ef, whose prompts are longer (v6 repeats the issue in the system prompt), break 2–3 times as often as tb7. The escaped one-line form breaks most: 12–21% in tb7's runs and 39% in v6's.
    - **In tb8's own runs the cost is small.** tb7's runs with rejected calls resolved 4 of 11 and 3 of 15, against 47 of 114 and 44 of 110 without. Removing every break might gain 1–3 of 125 tasks.
    - **Edits that parse but don't apply cost more calls:** in tb7r 25 of 310 parsed edits (8%) failed because `old_string` didn't match the file, and 24 of 283 in tb1024. Another 9 in tb7r came after the call budget was spent.
  - **Caps past 8 minutes, from replays:** tb7r resolves 51 at 8 and at 8.5 scorer-minutes. v6dev goes from 48 to 50 at 8.3, v6efdev from 43 to 46 at 9 (47 at 9.3), v5dev from 38 to 40 at 8.8, and tb512 stays at 40 at 8.6. tb7r's mean is 5.05 scorer-minutes at 8 and 5.10 at 8.5. v6efdev's is 5.62 at 8 and 5.82 at 9.
  - **Pushed: `g4agent-t03dev`, tb8 at temperature 0.3** (`agents/v4-tb1024-8m-t03`), on the 125 dev tasks, set up like tb7r, v6dev and v6efdev.
    - Halving the temperature squares the odds of a minority token. If a break or a miscopied `old_string` is a minority choice at 0.6, it should get much rarer at 0.3; if it is the model's first choice, it won't.
    - Risk: lower temperatures can make reasoning models repeat themselves. Thinking is capped at 1,024 tokens per call, which limits that. The forum's only comparison found 0.2 no better than 0.4–1.0, on another bundle.
- 2026-11-14: **Temperature 0.3 made broken calls more common, not rarer; temperature 1.0 is next.** `g4agent-t03dev` (tb8 at temperature 0.3, `agents/v4-tb1024-8m-t03`) ran 00:10–04:25 UTC on the 125 dev tasks (8.5 quota-hours; `~/gemma4-work/results/t03dev_log/compare.txt`).
  - **Resolved:** at 5, 6, 7 and 8 scorer-minutes it resolved 33, 39, 41 and 43, against tb7r's 43, 47, 48 and 51 (at 8: better on 5 tasks, worse on 13; p = 0.10). Against tb1024 at 7 minutes: 41 to 46 (p = 0.36). Against v6dev at 8: 43 to 48 (p = 0.33).
  - **Time:** 5.61 scorer-minutes per task at an 8-minute cap against tb7r's 5.05, a 13.5-hour projection against 12.4. The median run made 38 model calls and 30 tool calls, against tb7r's 30 and 24: about 200 more `edit_file` calls, nearly all broken resends, and 13% more `read_file` calls. More runs hit the call cap (30 against 26) and the time cap (13 against 10), and its first edit came later (median 276 s against 233; 58 runs compacted before it, against 41).
  - **Broken calls rose instead of falling:** 264 rejected `edit_file` calls in 22 runs, against 65 in 10 (tb7r) and 130 in 15 (tb1024).
    - First attempts broke 13.0% of the time (47 of 362), against 4.7% and 8.0%. The escaped one-line form was more common (20% of first attempts against 15%) and broke more (31% against 12%); multi-line strings broke 7.9% against 3.2%.
    - Resends broke 96% of the time (220 of 229), against 89% (50 of 56) in tb7r. 199 tool calls repeated the previous one exactly (submits aside), in 30 runs, against 65 in 23.
  - **Edits that parse but don't apply didn't change:** `old_string` not found in 24 of 322 parsed edits (7.5%), against 8.1%, 8.5% and 8.3% in tb7r, tb1024 and v6dev (`ana/editreply.py`). Nine matched more than once, against one or two.
  - **So neither slip is a minority token that a lower temperature suppresses.** At 0.3 the model settles into the broken form more often and stays in it. Thought lengths barely changed (median 41 tokens per call against 35).
  - It won't ship.
  - **Next: `agents/v4-tb1024-8m-t10`, tb8 at temperature 1.0**, the model's own default (`generation_config.json`: temperature 1.0, top_p 0.95, top_k 64). If a lower temperature locks the model into the broken form, a higher one should loosen it. The risk is noisier edits, but the `old_string` misses didn't move between 0.3 and 0.6. Its GPU run `g4agent-t10dev` (one arm, 125 tasks, set up like t03dev) pushes automatically when `g4agent-tb10dev` ends, which pushed at 04:25 UTC with 21.5 quota-hours left. `--max-hours` is cut to fit the quota left, so the session ends before the quota does. The forum's only comparison found 0.2 no better than 0.4–1.0, and the sample bundle, v0 and pub5 all use 0.2.
- 2026-11-14: **10-minute cap: minutes past 8 add about one task, and a third tb run shows the run-to-run noise.** `g4agent-tb10dev` (`agents/v4-tb1024-10m`: tb8 with a 10-minute cap) ran 04:25–08:53 UTC on the 125 dev tasks (8.9 quota-hours; `~/gemma4-work/results/tb10dev_log/compare.txt`). Its runs had about 12.3 scorer-minutes each.
  - **Replayed at shorter caps** it resolves 38, 42, 44, 44, 45, 45 and 46 at 5, 6, 7, 8, 9, 10 and 12.3 scorer-minutes. The mean per task is 5.32 minutes at 8 (12.9-hour projection), 5.53 at 9 and 5.66 at 10. Over all eight GPU runs replayed past 8 minutes, the gain from 8 to about 9 is 0–3 tasks, about one per run. **No tb9:** the runtime risk buys about one task.
  - Only 4 runs reached its time cap (tb7r: 10). 28 hit the 40-call cap (4 resolved, 6 empty), and 93 finished on their own (42 resolved).
  - **Noise:** it is the third run of tb7's bundle (tb1024 had a 6-minute cap, tb7r 7, tb10dev 10). At 8 scorer-minutes they resolve 51 (tb7r), 44 (tb10dev) and 47 (tb1024, at its 7.4-minute run cap), a mean of 47.3. 32 tasks were resolved by all three, 17 by two and 12 by one: 29 of the 61 tasks any of them resolved flipped. tb10dev against tb7r: better on 7, worse on 14 (p = 0.19). **A gap of 7 tasks between two single runs of the same bundle is ordinary, so single-run resolve counts can't rank bundles that are within about 5 tasks of each other.**
    - **So temperature 0.3's resolve count is within the noise:** 43 at 8 minutes against tb10dev's 44 (p = 1.0) and tb7r's 51. Its broken calls and time per task are outside it: 264 rejected `edit_file` calls against 65, 130 and 131 in the three tb runs; first attempts broke 13.0% of the time against 4.7%, 8.0% and 6.1%; 5.61 scorer-minutes per task against 5.05 and 5.32. It still won't ship.
  - **Broken calls and edits in tb10dev:** 131 rejected `edit_file` calls (and 20 `write_file`) in 15 runs, one with 60. Resends broke 92% of the time (109 of 118). `old_string` wasn't found in 31 of 342 parsed edits (9.1%).
- 2026-11-14: **`g4agent-t10dev` (temperature 1.0) was cancelled by Kaggle** about 3 minutes into building the task environments (09:13–09:15 UTC, 0.44 quota-hours). Its log simply stops, as ab3's did twice on Oct 31, while t03dev and tb10dev had run the identical setup to the end. Re-pushed at about 09:25 UTC with 12.2 quota-hours left; a session cancelled within 45 minutes is pushed once more.
- 2026-11-14: **Temperature 1.0 doesn't help either: broken calls rose, resolves stayed at tb8's level, and the temperature stays at 0.6.** `g4agent-t10dev` (tb8 at temperature 1.0, `agents/v4-tb1024-8m-t10`), pushed again after the cancel, ran 09:24–13:31 UTC on the 125 dev tasks (7.8 quota-hours; `~/gemma4-work/results/t10dev_log/compare.txt`). The retry chain skipped the download, because the cancelled attempt had left a `results/t10dev/` folder behind (now `t10dev_cancel1/`), so the outputs were collected by hand. A retry has to move that folder aside first.
  - **Resolved:** at 5, 6, 7 and 8 scorer-minutes it resolved 40, 45, 47 and 48. The three tb runs (tb7r, tb1024, tb10dev) resolved 43/41/38, 47/45/42, 48/46/44 and 51/47/44. At 8 minutes that is 48 against their mean of 47.3: 48 to 51 against tb7r (p = 0.63) and 48 to 44 against tb10dev (p = 0.50). At its own run cap, about 9.7 scorer-minutes, it resolved 50.
    - By stratum at 8 minutes (`ana/vspool.py`, where each tb run is scored against the other two), t10 resolved:
      - 89% of the tasks both other runs resolved, against 85% for a tb run;
      - 45% of the tasks one resolved, against 59%;
      - 8% of the tasks neither resolved, against 6%.
    - It resolved 5 of the 64 tasks that no tb run resolved. No GPU run of any bundle had resolved 2 of them, so the union of the seven GPU runs at 8 minutes grows from 66 to 68.
  - **Time:**
    - 5.33 scorer-minutes per task at 8 minutes (a 12.9-hour projection), against 5.05 for tb7r and 5.32 for tb10dev.
    - Median 33 model calls per run, as in tb10dev (tb7r: 30), and 288 output tokens per call against 245 and 283.
    - Run endings: 93 runs finished on their own (46 resolved), 23 hit the call cap (4 resolved), and 9 hit the time cap (none resolved).
  - **Broken calls rose:** 166 rejected `edit_file` calls in 22 runs, plus 5 `write_file` calls. The three tb runs had 65, 130 and 131, and the run at 0.3 had 264.
    - **First attempts** broke 13.3% of the time (42 of 316), as at 0.3 (13.0%), against 4.7%, 8.0% and 6.1% in the tb runs. Each form broke about twice as often as in tb10dev:
      - escaped one-line strings: 29.5% (tb10dev: 16.7%)
      - multi-line strings: 9.0% (3.7%)
      - single plain lines: 12.5% (6.7%)
    - **Resends** broke 88% of the time (125 of 142), against 89% (tb7r) and 92% (tb10dev) at 0.6 and 96% at 0.3. A higher temperature barely breaks the resend loop, which suggests the broken call already in the context, not the sampling, sets the next one.
  - **Edits that parse but don't apply rose a little:** `old_string` wasn't found in 33 of 286 parsed edits (11.5%), against 8.1–9.1% at 0.6 and 7.5% at 0.3.
  - **So in tb8's bundle, 0.6 breaks the fewest calls of the three temperatures,** and neither 0.3 nor 1.0 moves resolves beyond the noise. t10 won't ship, and the temperature stays at 0.6.
  - **GPU quota:** 4.4 hours are left until the Nov 21 refresh, too few for another dev run.
- 2026-11-14: **Next lever: earlier thoughts take a fifth of the context, so `agents/v4-tb1024-8m-nt` drops them** (`include_thoughts: false`, nothing else changed).
  - **How the harness handles thoughts:** since adk-submission 0.2.13, `include_thoughts: false` strips thought parts from responses before they enter the session history, and strips `reasoning_content` from outgoing messages. A thinking budget above 0 still enables thinking on every call: the compiled bundle sends `enable_thinking: true` and `thinking_token_budget: 1024`, the same as tb8.
  - **ADK compacts on the last response's real prompt tokens,** at 14,336 (`token_threshold`), keeping 5 events (`kaggle_eval.py`, the scorer's settings).
  - **In tb8's GPU runs (tb7r, tb10dev) every request carries all earlier thoughts.** A snippet of an earlier thought appeared in 40 of 40 decoded prompts checked (`ana/thoughtshare.py`).
    - Share of the prompt that is earlier thoughts: about 12% at the 5th call, 17–20% from the 10th call on, and a median of 19–21% (2.9–3.1k of 14.8k tokens) in the last request before a compaction.
    - Without them, compaction should come about 3–4 calls later than now (median first compaction at call 14–15) and less often. In tb7r, 49 of 125 runs compacted before their first edit (8 of them never edited), and those runs resolve least.
  - **Pilot, `g4agent-ntpilot`:** the 4.4 quota-hours left before the Nov 21 refresh would otherwise expire unused. It runs the bundle on the 43 dev tasks that the seven GPU runs (tb7r, tb1024, tb10dev, t03dev, t10dev, v6dev, v4dev) disagree on at 8 scorer-minutes, most uncertain first (`env/ntpilot_tasks.txt`, `ana/pickinf.py`). A run like that pool would resolve 21.7 of the 43. `--max-hours` is cut to fit the quota, so it should reach about 30 tasks.
  - **Comparison:** `ana/ctxcmp.py` compares it with the reference runs on the same tasks, on resolves and time at each cap, compactions, the first compaction's call, prompt sizes, and broken edits. A full run after the refresh (`g4agent-ntdev`) follows if compaction comes later and nothing gets worse.
- 2026-11-14: **Without its earlier thoughts in the context, the model stops thinking on most calls, and resolves fall. `include_thoughts` stays true.** `g4agent-ntpilot` (`agents/v4-tb1024-8m-nt`) ran 13:56–15:10 UTC with the quota left before the refresh (2.3 quota-hours; 2.2 left). It reached 35 of the 43 uncertain dev tasks before its `--max-hours` (`~/gemma4-work/results/ntpilot_log/compare.txt`).
  - **The mechanism worked as intended,** compared with tb7r, tb10dev and tb1024 on the same 35 tasks (`ana/ctxcmp.py`):
    - First compaction at agent call 21.5 (median), against 14–15.
    - 32 summarizer calls in all, against 46–58.
    - 11 runs compacted before their first edit, against 15–18.
    - Prompts at the 14th call were 9.2k tokens, against 10.5–10.6k.
  - **But the model mostly stopped thinking** (`ana/thinkrate.py`):
    - Every call thought in calls 1–3, then 66% of calls 4–7, 40% of calls 8–15 and 27% after that: 41% of all calls.
    - Every run that keeps its thoughts thinks on 97–100% of calls throughout (tb7r, tb10dev, tb1024, t10dev).
    - The calls that still thought ran longer: 400 thought tokens on average, against 173–219.
    - The model copies its visible history. Once earlier turns show no thinking, it mostly stops, much as it resends a broken call it can see (88–96%).
  - **Resolved:** 10, 10, 10 and 11 of the 35 at 5, 6, 7 and 8 scorer-minutes.
    - At 8 the seven reference runs resolved 12 to 20 of the same tasks (tb7r 20, v6 18, tb1024 17, t10 17, v4 17, tb10 13, t03 12), and a run like the pool would resolve 16.3.
    - Below every one of them, with a mechanism behind it, so it is harm and not noise. Time per task fell (4.65 scorer-minutes at 8 against 4.94–5.53), because most calls no longer think.
  - **Broken calls:** 85 rejected `edit_file` calls, 68 of them in one run (vprusso__toqito-1538), which sent one broken call 57 times in a row. The other 34 runs had 17 between them.
  - **It won't ship, and `g4agent-ntdev` won't run.** This confirms the forum's advice to keep thought summaries on, now for the 0.2.13 meaning of the setting.
  - **What's left:** every single-setting change to tb8 since tb1024 (thinking budget, temperature both ways, call cap, time cap, prompts, thoughts in context) has tied or lost on the GPU. Next week's 30 GPU-hours have no experiment queued. The finals stay tb8 and v6-8m unless a new idea with a mechanism the traces support turns up by about Nov 22, or you want a small-model candidate.
- 2026-11-16: **Weekly checks: nothing changes the plan.**
  - **Harness:** the wheelhouse is unchanged since Oct 12, 19:51 UTC, so no regression run is needed.
  - **Leaderboard (Nov 16, 02:04 UTC):** 5,830 teams. One has 0.29, 14 have 0.24, 100 have 0.22 and 509 have 0.20. We are rank 333 at 0.20 (v5).
  - **Queue (747519, read from Nov 12 on):** the Nov 9 cohort, submitted about 11:30–16:45 UTC, is still pending after 5–7 days with no host reply, which blocks those teams' next submissions. Later submissions are scoring. Our finals are scored, so this matters only for a new submission, which could get stuck and block the next one.
  - **Nov 25 (759388, unanswered):** the competition metadata disables notebook publishing after Nov 25, 23:59 UTC. That probably means making notebooks public, but it may block new private versions, which is how we submit. So any later submission should have its notebook version pushed before then.
  - **Noise, from other teams (759329, 759154):**
    - The same zip has scored 0.20, 0.18 and 0.15 for one team and 0.12–0.17 for another.
    - A public 0.24 bundle re-ran at 0.17 for another team, so part of the 0.24 band is luck.
    - One team suggests the time a submission takes to score as a check for infrastructure faults: about 12–20 hours for an 8-minute bundle.
  - **Thinking, from another team (759329):** a LoRA trained on targets without thought text learned to skip thinking, the team reports. That fits our pilot: the model thinks as its visible history does.
- 2026-11-16: **Other teams' write-ups and public notebooks: no idea earns a GPU run, and the finals stay.** Two background reviews read the paper track's write-ups (public since Nov 12) and the public notebooks from Oct 23 on. Notes in `~/gemma4-work/reviews/1116/` (`writeups.md`, `notebooks.md`, the small-model board as a CSV).
  - **What was read:**
    - Write-ups: 1,494 are published. 717 were fetched; about 22 were read in full, about 90 by abstract, and keyword searches covered all 717. Every write-up from a top-115 team was covered, except six that are off topic by title.
    - Notebooks: 40, read as text only. They are every notebook from Oct 23 on with 10+ votes or a claim of 0.22+.
  - **Nothing new to test.** Every idea falls into one of these:
    - One we tested: thinking budget, temperature, call and time caps, pinning the issue, prompt lines against broken calls, `include_thoughts: false`, LoRA on our own runs.
    - One that several teams found doesn't move solves:
      - Edit routes other than `edit_file`: at least eight teams cut malformed calls to near zero and solved no more.
      - Rescue steps and forced patches: 0–1 of 33 failed tasks rescued.
      - Forced early edits.
    - One that fails on the scorer or can't be shipped: multi-agent and sub-agent bundles scored 0.03–0.08, and compaction can't be switched off in a bundle.
    - One backed only by a single leaderboard draw.
    - The mechanisms that were new to us have little room in tb8's traces: tb7r has 12 empty patches (11 never tried a source edit), and 1 run in 375 undid its own edit after a failing check.
  - **The 0.24s are lucky draws, by their own teams' resubmissions:**
    - Rank 3 is the strongest public recipe at temperature 1.0. It drew 14 of 58 once, and the unchanged archive drew 10 and then 8.
    - Rank 7 drew 0.19, 0.17, 0.16, 0.18 and 0.24 with one package.
    - Rank 8 calls its 0.24 "one lucky reading". Rank 12's 0.24 came from resubmitting, unchanged, a bundle that first scored 0.15.
    - Rank 19 (Budget-Fit plus one prompt line) drew 12, 13, 9 and 9. Rank 53 (Budget-Fit unchanged) drew 13, 9, 9, 10, 11 and 13.
    - Ranks 1, 2, 5 and 6 have no write-up, and rank 13 withholds its recipe.
    - Public bundles average 9.3–10.8 of 58. Our six scored 31B draws since v4 average 10.2.
  - **Pinning the issue (our v6) has null to negative outside evidence:**
    - The largest paired test lost: 96 against 113 solved of 316 attempts (p = 0.008). It was 5.2% slower, and the loss grew with the issue's length.
    - The other tests found +5 of 112 (pinning combined with dropping tools), +1 of 70, no change, and +3 of 254 on E4B.
    - Pooled with our own GPU tie (48 against the tb runs' 51, 47 and 44 at 8 minutes), v6 is at tb8's level or a few percent below. That is about what tb7 gives up with its minute less (2 of 125 dev tasks).
    - So v6-8m and tb7 are equal choices for the second final, and it stays v6-8m.
  - **Runtime:** standard bundles sometimes overrun 12 hours on the scorer:
    - the public 28-call 8-minute recipe once;
    - a 36-call bundle twice, in byte-identical runs;
    - 7 minutes with 36 calls once;
    - 60 calls at 8 minutes.
    Our finals have scored, so this only matters for a new submission.
  - **Small-model board (the host's notebook, Nov 14):**
    - 1,066 teams have an E2B or E4B submission. The best public score is 0.12 (7/58, 2 teams), then 24 teams at 0.10 and 110 at 0.08.
    - E4B draws pool to about 0.06 (3.7 of 58), about 6 tasks below the 31B. A distilled E4B adapter that doubled its local solves sits at 0.06 on the board.
    - Winning would take the best private score among 1,000+ entrants at 3–7 tasks of 60, mostly a draw, and it would cost one of our two 31B picks. So I recommend not entering (decision 5 is yours).
  - **Our prompts understate the time cap:**
    - Every v4-derived bundle with a cap past 6 minutes still says "You have 40 tool calls and 6 minutes". That covers v4-7m, tb7, tb8, v5, v6, v6-8m and the dev-run variants. The harness's first message states the real cap.
    - The model almost never checks its clock: `get_status` was called in 18 of tb7r's 125 runs.
    - Every dev run and score measured the bundles as they are. Other teams found numeric budget rules ignored, or understating the cap harmless. So it's not a candidate.
  - **Final selection:**
    - Unselected, Kaggle picks the finals itself (`pages/10_foundational-rules.md`), by public score. That would be v5 (0.20) and one of the four bundles at 0.17, leaving tb8 out.
    - So the finals should be selected on the Submissions page now: tb8 (ref 57849697) and v6-8m (ref 57922671). The selection can change until Dec 2, 23:59 UTC.

### 2026-11-22: **The two finals are selected: v4-tb1024-8m and v6-8m.**
- You ticked both on the Submissions page:
  - v4-tb1024-8m (tb8), Oct 31, public 0.15 (9/58), ref 57849697;
  - v6-8m, Nov 2, public 0.17 (10/58), ref 57922671.
- Neither the kaggle CLI nor the Kaggle MCP tools can show the selection, so this entry rests on your word.
- The private score of each is already fixed by its scoring run. The final result is the better of the two.

### 2026-11-22: **A public snapshot of the repository is prepared, to publish after the results.**
- You asked for a separate repository that can be made public once the results are out.
- **Where:** `~/gemma4-work/public/gemma-4-developer-agent` (outside Dropbox), built by `tools/make_public.py`.
- **History:** one commit with the author `jarski <>`, so neither your email nor the 177 Claude session links in our commit messages are in it.
- **Left out:**
  - `pages/` (Kaggle's text);
  - `agents/pub5` (another team's bundle);
  - the lists of the competition's public tasks and the contents of `env/pins.json`, as in the paper's code release;
  - the private README.
- **Added:**
  - `public/README.md` (what it is, the result, the findings, what's missing, how to run);
  - `LICENSE` (Apache 2.0, the winner licence anyway);
  - `NOTICE`, crediting robust-edit and the notebook v0 came from (`agents/v0/README.md` now names it);
  - a note at the top of `CLAUDE.md`.
- **Checks:**
  - No secret ever entered the repository, and `data/` never did.
  - The export scans every file for the git email, the Kaggle token, local paths, session links, key-like strings and data files. It found none in the 246 files (1.5 MB), and it caught each of them in a planted test.
- **Still to do, after the results** (section 9): fill in the README's TODOs (private scores, final rank, the write-up's Kaggle link), rebuild with `--replace`, create the remote and push, and post the link on the competition forum.

### 2026-11-23: **The public snapshot is MIT-licensed, and it goes to GitHub when the results are live.**
- **Your decisions:** license MIT; create the repository with the GitHub CLI once the private leaderboard is out; poll for the results with a scheduled task.
- **License:**
  - `public/LICENSE` is the MIT text. `public/NOTICE` lists the two parts that stay under Apache 2.0: robust-edit in `kit/` and the v0 bundle. The snapshot carries the Apache text as `LICENSES/Apache-2.0.txt`.
  - v4's prompt and its derivatives are changed versions of v0's prompt. The text they keep from it stays Apache 2.0, and our changes are MIT.
  - The rules allow MIT. Publicly shared code must be under an OSI-approved license that doesn't limit commercial use (foundational rules, 2.b). The Apache 2.0 winner license binds only prize winners, who can grant it separately.
  - The earlier releases keep their licenses: the Kaggle dataset (code Apache 2.0, run data CC BY 4.0) and the write-up on Kaggle (CC BY 4.0).
- **GitHub:**
  - The CLI is logged in as `jarski`, and its token may create repositories. The name `jarski/gemma-4-developer-agent` is free.
  - The snapshot's commit author is `jarski <1267882+jarski@users.noreply.github.com>`, the account's no-reply address. It is now `make_public.py`'s default.
- **Forum post: it can't be posted from here.**
  - The Kaggle CLI (2.2.4) and its SDK only list and show topics, and so do the Kaggle MCP tools.
  - The draft is `public/forum_post.md`, to paste by hand. The export leaves it out.
- **Write-up link found:** https://www.kaggle.com/competitions/gemma-4-developer-agent-paper/writeups/most-agent-fixes-dont-survive-measurement. The Kaggle MCP tool `get_writeup_by_slug` returns it when asked for the paper competition. It replaces the README's TODO.
- **New tools:**
  - `tools/final_results.py [--leaderboard]` lists our submissions' public and private scores and exits 0 once the private ones are out. With `--leaderboard` it prints our rank, the number of teams and the medal places. Today: no private scores, rank 369 of 6,578 on the public board at 0.20, gold to rank 23.
  - `tools/make_public.py OUT --check` verifies a snapshot without changing it: its files are exactly what HEAD exports, nothing is uncommitted, and the scan finds nothing in the files or in the commits' authors and messages. The build now runs it too.
- **The draft snapshot was rebuilt and verified:**
  - `--check` passes: every file matches the export of HEAD, with one commit and no remote.
  - Greps of our own found no email address, no home-folder path and no token. (This entry then added the GitHub no-reply address, the only address in the snapshot.) Your name appears once, in `leaderboard.md`, as our team's name on Kaggle's public leaderboard.
  - Against this repository it lacks only `pages/`, `agents/pub5`, the three public-task lists, `public/` and `make_public.py`, and it adds `LICENSE`, `NOTICE` and `LICENSES/Apache-2.0.txt`.
  - All 73 Python files compile.
  - The two finals, zipped from the snapshot with its own `check_bundle.py`, have the sha256 of the submitted zips: a4438a4f (v4-tb1024-8m) and 72bb74e8 (v6-8m).
  - `--check` caught each fault we planted in copies: a changed file, an added file holding the git email, and a second commit authored with that email.
- **Poll:** a one-shot task in the Claude Code session runs on Dec 3 at 02:23 EET. If the private scores aren't out, it starts a 2-hourly poll, which Claude Code ends after 7 days. Both live only in that session. Section 9 has the steps to run by hand otherwise.
- **Still open:** the README's three private scores and final rank, which the results fill in.

### 2026-12-17: **Final result: private 0.15 (9 of 58), rank 1,865 of 7,142. Among honest agents the private board was a lottery.**
- **Our submissions on both boards** (tasks of 58; the private half also has 58 tasks, since every private score is a truncated multiple of 1/58):

  | bundle | public | private | final pick |
  |---|---|---|---|
  | v0 | 9 | 8 | |
  | v2-6m | 7 | 10 | |
  | v4 | 10 | 8 | |
  | v4-7m | 10 | 9 | |
  | v4-tb1024-7m | 10 | 10 | |
  | v5 | 12 | 7 | |
  | v4-tb1024-8m | 9 | **9** | yes |
  | v6-8m | 10 | 8 | yes |

  - **Mean private 8.6, SD 1.06.** v5, our best public score, drew the lowest private score. We had kept it out of the finals on dev-set evidence.
  - **The finals drew 9 and 8; two other bundles drew 10.** That difference is within the noise.
- **The final private board (7,142 teams):**

  | private score | tasks of 58 | teams | ranks |
  |---|---|---|---|
  | 0.34 | 20 | 1 | 1 |
  | 0.22 | 13 | 3 | 2–4 |
  | 0.20 | 12 | 37 | 5–41 |
  | 0.18 | 11 | 253 | 42–294 |
  | 0.17 | 10 | 954 | 295–1,248 |
  | 0.15 | 9 | 1,694 | 1,249–2,942 |

  - Gold was ranks 1–24, silver 25–357, bronze 358–714. So gold needed 12/58 and a good tie position, and 10/58 gave bronze to the earlier part of its block.
  - We were 3 tasks from gold.
- **Public scores did not predict private ones among working agents.** The two boards were joined by team:
  - Among the 4,608 teams at 9/58 or more on public, the correlation is 0.20, with a private mean of 8.65.
  - The 21 teams at public 0.24 averaged 9.05 private, and the 156 at public 0.22 averaged 9.21.
  - One unchanged zip submitted 12 times by another team scored 7–11 private (forum 764404).
- **Ties go to the earlier submission.** The host said so on Nov 18 (760126), and the board agrees: in our block, every team whose last submission came before our scored final ranks above us, exactly 616 teams. With our dates (Oct 25 to Nov 2), a 12/58 would have been gold, an 11/58 silver and a 10/58 bronze (about rank 525–630).
- **We were one coin flip from bronze.**
  - On Nov 16 we called tb7 and v6-8m equal choices for the second final, and kept v6-8m.
  - tb7 drew 10/58 privately and v6-8m drew 8.
  - At least 230 teams at 10/58 provably submitted before tb7 (Oct 25), so tb7 would have ranked about 525th, a bronze. The same bound gives our real place exactly.
  - Ex ante the two were equal; the draw decided.
- **The board is mostly luck, on top of small real differences between teams.**
  - A model in which every team has the same agent, fitted to the board, predicts only 3–16 teams at 12/58 or more. The board has 37.
  - Adding a spread of about 0.7 tasks in true per-run means between teams fits far better, and predicts 30–50.
  - The field's per-run mean is about 8.1. Ours is 8.6, about 0.5 task above.
  - Repeated identical submissions confirm real differences of up to about 2 tasks between configurations (765064, 764415).
- **Our odds,** from the better of two picks, per-run SD 1.09 (95% interval 0.83–1.59) and the date tie-break:
  - P(gold) about 1% (under 0.1% to 7%) and P(any medal) about 38%.
  - A true gain of +1 task gives 8% and 79%, +2 gives 38% and 98%, and +3 gives 79% for gold.
  - An even chance at gold needed about +2.3 tasks, from 15% to 19% of hidden tasks.
- **Who finished on top:**
  - **1st place (0.34) gamed the grader, by its own write-up (764384).**
    - Its first method made pytest report target tests as passed without running them; the hosts fixed this on Nov 18.
    - Its second method patches the source so that objects compare equal to anything, active only during the tests the hidden test patch adds.
    - Other teams have asked the hosts to rule on it (764490, 764437). As of Dec 17 it is still first, and the hosts' recap (768409) names no winners.
  - **2nd–4th (0.22) were lucky draws:**
    - 2nd had public 0.17 (public rank 2,729); a forum post says it was public code (764632), unverified.
    - 3rd made two submissions in total (public 0.15, public rank 4,307).
    - 13th place submitted an unmodified public baseline (765409).
- **Teams that trained with RL on paid clusters drew 0.15–0.17.** Single draws can't show whether their local gains, +1.7 to +3.0 tasks of 58 at face value, held on the hidden tasks:
  - One team: GRPO + SFT, +2.9 points over 40 local rounds (764759); private 0.15.
  - Another team: SFT + GRPO, +5.2 points on 700 held-out tasks, "did not translate into LB improvements" (766686); private 0.17.
  - A third: GRPO (765315); private 0.15.
- **The paper track** announced its three winners on Dec 9; we were not among them. One winner, CompactFork, studied the same compaction mechanism as our paper.
- **Our findings were confirmed by other teams:**
  - compaction drops the issue (CompactFork; a solver run as an `agent_tool` sub-agent escapes compaction, +2 points locally in 766686);
  - broken `edit_file` calls (764648, 767003, 764415);
  - the chat template's newline before `<channel|>` corrupts LoRA targets (764759).
- **Post-mortem, checked by an independent audit against this log, the raw board files and the forum.** The costliest gaps:
  - we never priced the goal as odds per medal tier against true gain;
  - RL on paid hardware, the only lever with local gains near the size gold needed, was never put to you;
  - the 0.29 at the top in October was not investigated; it was a grader exploit;
  - we believed compaction couldn't be switched off in a bundle. A solver run as an `agent_tool` sub-agent escapes it (766686).

### 2026-12-18: **The public repository is published: https://github.com/jarski/gemma-4-developer-agent**
- **What was published:** the snapshot built by `tools/make_public.py --replace` from commit 295e4a6. It is one commit (794df6c), authored with the GitHub no-reply address, with 248 files (1.5 MB), MIT license; GitHub detects the license as MIT.
- **Checks before the push:**
  - `make_public.py --check` passed: every file matches the export of HEAD, nothing is uncommitted, and the scan found nothing.
  - Both finals, zipped from the snapshot, have the sha256 of the submitted zips (a4438a4f and 72bb74e8).
- **The forum post** is `public/forum_post.md`, handed to you to paste. The Kaggle CLI and API can't post to the forum.
- **Later changes:** commit here, run `make_public.py ~/gemma4-work/public/gemma-4-developer-agent --update`, then `git -C ~/gemma4-work/public/gemma-4-developer-agent push`.

### 2026-12-18: **The hosts disqualified the preliminary 1st place; we are 1,864th of 7,139.**
- **The update:** "Update to the final leaderboard" (topic 769860, 21:17 UTC) disqualifies teams, including the preliminary 1st-place team. It also updates medals and prize eligibility.
  - The reason: its patch read the hidden tests' source and returned tailored values, proxy objects and forged exceptions. The hosts call that "tampering with the evaluation process, not optimizing a metric".
  - They ask competitors to report evaluation flaws to the host privately while a competition runs, and say doing so carries no penalty.
- **The board** now has 7,139 teams, 3 fewer. The three teams at 0.22 are now 1st–3rd. Gold still goes to rank 24, silver to 356, bronze to 713. We moved from 1,865th to 1,864th.
- **Found by the weekly watch:** its first run (session `cse_01SMCbcjQSrJW6J3kjX19bYR`) reported the update 23 minutes after it was posted.

### 2026-12-18: **The public repository was rebuilt without the leaderboard snapshots, and its history replaced.**
- **Why:** you asked to remove the old leaderboards from the public repository, because they list other people's names.
- **Removed:**
  - `make_public.py` now leaves out `leaderboard.md` and `leaderboard.json`.
  - The few names of other teams in leaderboard notes (this log and `discussions.md`) are now replaced by topic numbers or ranks.
- **The check:** every team and user name on both boards (11,513 names of 6+ characters) was searched in the export. The only real name left is honghanhhh, credited for v0 as the license requires.
- **History:** a plain deletion would have kept the files in the history, so the snapshot was rebuilt as one fresh commit (03ab0ce) and force-pushed. The repository had 0 stars, forks and watchers. GitHub may keep the two replaced commits reachable by their direct links for a while.
- **Forum post:** `public/forum_post.md` is rewritten in your first person, with one line saying that the work was done with Claude Code.

### 2026-12-19: **The public README is in your first person, and what this project used is upvoted.**
- **README:** `public/README.md` now reads as your work ("I", "my") and says in one paragraph how Claude Code was used, under the playbook's rule for public writing (2026-12-18). It also says that the working notes (this log, `CLAUDE.md`, `discussions.md`) say "we" because Claude Code wrote most of them. Pushed with `make_public.py --update`.
- **Upvotes:** at your request, every public notebook, dataset and model that this project used or cited is upvoted on Kaggle from your account: 10 notebooks and datasets, and the Gemma 4 model. None had been upvoted before. The playbook now makes this a standing rule.
