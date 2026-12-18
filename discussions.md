# Discussion digest (fetched 2026-10-09, updated 2026-11-16)

Forum: https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion (165 topics at fetch time).
Summaries below are condensed from the threads; follow the links for full text.

## Host announcements (pinned)

### Update on "Kaggle Error" submissions & queue delays — [747519](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/747519) (2026-10-08)
- High L4 demand → long queues; submissions waiting >15h were marked "Kaggle Error". Queue timeout now drastically extended; affected runs are being re-scored automatically (no resubmit needed).
- **New pending-submission limit**: you cannot submit again while your previous submission is still scoring (separate from the 1/day limit). You may lose a daily slot this way.
- Host (Oct 9): queue is >1 day long; expected to drain back to "same-day" turnaround in ~1 week.
- Host updated wheelhouse packages Oct 8 (**swegemma 0.2.10, adk_submission 0.2.13**) to fix tool-calling and thought-budget edge cases; detailed post promised. (Community notes 0.2.11 also exists.)

### Bonus prize for small models: $10,000 — [751104](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/751104) (2026-10-20)
- $10,000 to the highest-ranking submission on the private test set that uses **Gemma E2B or E4B** as its base model. Same rules and tie-breaking; LoRA allowed as in the main track.
- **It must be one of the team's two selected final submissions**, so competing for it spends one of the two final picks on a small model. Such a submission stays eligible for the main leaderboard and the paper track.
- The host publishes a daily public standings notebook for eligible entries: `ryanholbrook/gemma-4-developer-agent-small-model-leaderboard`.

### New Gemma 4 models: 12B, E4B and E2B — [748287](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/748287) (2026-10-11)
- Bundles may now use `gemma-4-12b-it-qat-w4a16-ct`, `gemma-4-e4b-it-qat-w4a16-ct` or `gemma-4-e2b-it-qat-w4a16-ct` instead of the 31B. Every agent and sub-agent must use the same variant (adapters may differ).
- Same scoring conditions as the 31B: 4×L4, 12 h, the bundle's per-task budgets. Unquantized versions for LoRA training are on the Kaggle model page.
- vLLM 0.19.1 fails to start the 12B (`Gemma4UnifiedForConditionalGeneration` falls back to the Transformers backend). Fix: `extra_args=('--hf-overrides', '{"architectures": ["Gemma4ForCausalLM"], "model_type": "gemma4"}')` in `VllmConfig`; the scorer already does this.
- A participant reports `ParallelAgent` is broken in ADK 1.36 ([adk-python#7324](https://github.com/google/adk-python/issues/7324): compaction can drop a branch's function call but keep its response, then contents assembly fails; fixed in ADK 2.5, not backported). The host considers moving to ADK 2 too risky.

### Note on code graphs for async functions — [745998](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/745998)
- `async def` functions are **not** in the code graphs. Affects some public fastapi/httpx tasks only.
- No private-set task touches `async def` functions; they are ≤1.8% of functions in private repos. Graphs will not be updated.

### Welcome — [743007](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/743007)
- Starter assets: `sample_submission`, `tasks.jsonl`, `graphs/`, `embeddings/`.

### Getting started + Discord — [742815](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/742815)
- discord.gg/kaggle (not monitored by staff; keep important Q&A on forums).

## Important technical findings

### Public tasks: gold patches fail in the public eval env — [747248](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/747248)
- With the public harness (swegemma 0.2.7), `wheels/` has pydantic 2.13 but no `typing_inspection` → nearly all fastapi tests fail to import. Repo-under-test wheels in site-packages also shadow `/workspace`.
- Local gold-patch check: fastapi 1/67, rich 39/48, requests 3/13, httpx 0/1 → 43/129.
- **Host (Oct 9): none of the training-task repos are in the test set; every test-set task validates 100% with the gold patch.** Host is fixing the training tasks.
- Community rebuilt grader notebook: https://www.kaggle.com/code/busyaprime/119-of-129-sound-the-gemma-4-grader-rebuilt

### Missing FastAPI test dependencies — [745775](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/745775)
- `inline-snapshot`, `dirty-equals` (and many more: sqlmodel, flask, trio, PyJWT, python-multipart, uvicorn[standard], pytest-httpbin, …) missing; ~35 tasks affected locally.
- Dependency versions matter (e.g. rich_3296 passes only with Pygments 2.17.2).
- In swegemma 0.2.10/0.2.11 `install_test_dependencies()` is a no-op for `SubprocessManager` sandbox.

### URL-only problem statements — [746944](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/746944)
- `hints_text` empty for all 129 tasks; ~18 statements are just a title + GitHub link (mostly rich); sandbox has no network. No host answer yet.

## Community experiments

### Stronger models barely beat Gemma 4 31B in this harness — [747168](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/747168)
- 124 locally-scorable tasks, 25 min / 50 tool calls: Gemma 54/124 & 53/123; DeepSeek V4 Pro 58/124; Qwen3.6-27B 59/123. Union of 4 runs 73/123; 48 tasks solved by nobody.
- Run-to-run noise ~15% of tasks flip. Teachers are faster (3.5–3.9 vs 5.2 min median).
- Gotchas: `run_command` is synchronous (blocks event loop when running tasks concurrently in one process); vLLM gemma4 tool parser sometimes mangles `edit_file` calls containing `"""`, model then retries the same call many times.

### Sampling, thinking, time limits, tool ablations — [746250](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/746250)
- Keep **thinking on** (off: 23/129 vs ~48–51) and **thought summaries on** (off: 35/129). Temp 0.4 ≈ 1.0 > 0.2; top-p 0.95; thinking budget 4096 (2048 fine, 6144 no gain).
- Graph tools: no observed benefit (semantic search returned empty in all 21 uses).
- Analyzer subagent: +1 task, within noise. Halving tool calls 50→25: −14 tasks.
- **Kaggle 4×L4 calibration**: ~1,110 tok/s, ~8.7 s per model call with thinking. 12h ÷ ~120 tasks → plan **~5.5 min/task** worst case. Going over 12h errors the whole submission. A 4.5-min cap took ~10h in a scored run (~0.5 min/task setup+verify overhead).

### Time, budget, thinking experiments (v2–v24) — [747696](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/747696)
- Best public LB from this author 0.17 (v19, 7.5-min budget, tracing as a localization step).
- Public notebooks: https://www.kaggle.com/code/yiyu0716/g4-pack-yiyu-v19-fixed-trace-t7p5 , https://www.kaggle.com/code/yiyu0716/g4-v19-complete-harness-source , budget-fit baseline https://www.kaggle.com/code/verracodeguacas/gemma-4-agent-budget-fit-single-agent
- DeepSeek-flash in same harness: 66/129 vs Gemma 44–49/129.

### Settings and scores of one team — [748168](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/748168) (2026-10-10)
- With their skills-based agent and thinking 4096: 8 min with 32 calls exceeded 12 h (no score), as did a run with no eval config; 5 min with 24 calls scored 0.13, 5 min with 28 calls 0.15; thinking off scored 0.05–0.08.
- Their rule of thumb: about 2 h of the 12 h goes to setup and grading, so about 5 min per task remains for the agent.

### Submission infra issues — [744807](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/744807), [746480](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/746480), [746541](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/746541)
- Oct 1 failures were a GPU outage (resolved). Many reports of 24–30h pending runs; requests for 1 sub/day to be raised or cancellable pending runs.

### Scoring takes 13–46 h from submission — [748443](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/748443) (2026-10-12)
- One team (6-min cap, 45 calls) saw submission-to-score times of 13 h, under 24 h twice, and 46 h; grading with the wheel's own `verify_task` takes about 5 s of setup plus 1–40 s of pytest per task. Queue time must explain the long ones. They asked whether the 12 h limit counts queue time; no answer yet (747519 says it doesn't).

### An identical zip timed out a day after it scored — [753058](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/753058) (2026-10-27)
- A config-only 31B bundle (28 calls) scored 0.15 when submitted Oct 25. The byte-identical zip, submitted Oct 26, ended in "Notebook Timeout" after about 25 hours in "Notebook Running". The team asked for a rerun; no host answer yet.
- So the scorer's runtime varies between runs of the same zip, and a bundle near the 12-hour limit can fail one run after passing another. A scored submission keeps its scores, so this costs a day's slot, not a final pick.
- Also new: 752672 reports that the notebook's subprocess sandbox imports the host's requests and rich instead of the snapshot (our `--isolated` avoids that), and asks whether scoring uses Docker; no answer yet. 752511 lists generic budget advice after a timeout.

### Scoring run times and timeouts — [752017](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/752017) (2026-10-23)
- One team's "displayed scoring runs" took 8.9–11.9 h; they don't say where Kaggle displays this. They asked the host whether the budget is exactly 43,200 s and which phases count; no answer yet.
- Another team (rank 142) added one step to an agent that had scored twice: re-running the whole touched test file on every check. It ended in "Notebook Timeout" after about 12 hours, with no partial score and the day's slot used. Locally it had cost only about 5% more time per task, so local timing can understate test-running steps on the hidden repos.
- Our v4 submission shows only the submit notebook's own run (17.6 s, it just copies the zip; checked by the user on Oct 24). Neither the CLI's submission list nor the MCP's submission detail (Unauthenticated) gives the scoring run's duration.

### LoRA at the top of the leaderboard — [748051](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/748051) (2026-10-10, comments to Oct 12)
- One participant's view: prompt and orchestration changes stall at about 0.17–0.18; the top scores come from teams that trained LoRAs. A reply guesses 0.18–0.19 as the ceiling without one.

### The 12B and the wheelhouse's vLLM (our finding, Oct 12; reply to 748287 drafted, not yet posted)
- With the host's `--hf-overrides`, vLLM 0.19.1 still can't load `gemma-4-12b-it-qat-w4a16-ct`: the checkpoint's `model.vision_embedder.*` weights aren't on `Gemma4ForCausalLM`'s skip list. Adding `"vision_embedder."` to it makes the 12B load and serve (66.6 tokens/s alone on 4×L4). An earlier comment in 748287 hit a different error, without the override.

### Final picks: the better private score counts — [752220](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/752220) (2026-10-24)
- Host (Elan Markowitz): a team's private score is the better of its two selected submissions' private scores; there is no downside to selecting a second one.

### Zips with directory entries fail — [752282](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/752282) (2026-10-24)
- One team lost two submissions that failed about an hour in, with no message. They blame directory entries in the zip, and recommend `zip -D -X -r ../submission.zip .`. Our `check_bundle.py` zips contain file entries only.

### A local screen that never ranked hidden scores — [751973](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/751973) (2026-10-23)
- A team (best 0.17) published its whole entry: https://github.com/rodriguescarson/gemma-swe-agent.
  - Two configurations tied at 28/74 locally and scored 0.17 and 0.10 hidden.
  - A change that won 9–0 against its parent locally scored lower hidden.
  - Single tweaks moved about one task either way.
- That matches the scorer's noise of about ±0.05 per run (750350).

### Scorer conventions that make reference fixes fail — [751707](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/751707) (2026-10-22)
- An audit ran 1,143 real post-release fixes from 38 libraries under swegemma's verification conventions. 277 (24%) failed only because of one of them:
  - `-p no:anyio` (all of starlette's fixes, many of uvicorn's);
  - the pytest.ini overwrite dropping `asyncio_mode = auto` and plugin registrations;
  - non-test `.py` files in the test patch collected as targets;
  - required tests skipped on Linux;
  - JUnit reports over the 10 MiB output cap.
- If the host validated the hidden tasks with the same harness, such tasks were filtered out. The lesson for agents: don't rely on a repository's pytest configuration or async plugins in a reproduction.
- The data is published as FreshSWE-Py (663 validated tasks from 33 repositories, in this competition's layout).

### LoRA poll — [752312](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/752312) (2026-10-24)
- "Upvote if you have no success with LoRA so far, downvote otherwise": net −5 (2 up). A few voters, more of them claiming success than not.

### The tool parser keeps plain JSON quotes — [746336](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/746336) (comment of 2026-10-25)
- vLLM 0.19.1's gemma4 parser unwraps only strings written between `<|"|>` delimiters. A string argument the model writes in plain JSON quotes arrives with the quotes kept, so a path or skill name no longer matches (vllm#51284; the fix is still open). A plain-quoted array element containing `]` hangs the server (the topic's first report; fixed only in vLLM 0.21).
- The poster's mitigations target skills' `args` arrays: spell the delimiter in the prompt, keep argv flat, and keep source code out of arrays.
- Our bundles pass no array arguments. In our dev runs about one string argument in 3,800 tool calls kept its quotes (tb1024: 1 of 3,884; v4dev: 1 of 3,729), so there is nothing to change.

### Scorer errors on unchanged bundles — [752128](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/752128), [752490](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/752490), [752513](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/752513) (2026-10-23 to 25)
- E4B bundles that differ from a scored 31B bundle only in the model line came back with "Submission Scoring Error: incorrect format": 57552206 on Oct 23, and 57610130 on Oct 25, although the same bundle had scored the day before. The host hasn't answered yet. This matters for the small-model check (Nov 28).
- An unchanged 31B baseline that scored 0.17 later failed twice with "Notebook Threw Exception" and no traceback. Its team asks the host for the scorer's backend, Python version, image digest and limits. Another team asks whether such failures are re-run as promised (751339). Neither has a host answer yet.

### LoRAs give others no gain either — [752797](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/752797), [748051](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/748051) (comments of 2026-10-26)
- One team reports "little to no change outside of noise" from various adapters and data sets, on the 31B and the E4B. Another got LoRAs to run on the scorer, but they "scored worse than baseline". The topic's author can't get past 0.05 with QLoRA plus GRPO.
- A participant who reran an identical package got 0.17, 0.15, 0.13 and 0.15 (748051). An analysis of the public score distribution finds it explained by binomial noise around a few low means. Our l1 (−8 dev tasks) and l2 (±0) agree: nobody has shown a LoRA gain.
- [752848](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/752848) asks why no score passes 0.24; replies so far only say the model is weak.

### The tool parser's array hang can void a run — [753973](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/753973) (2026-10-29)
- Root cause, read in vLLM 0.19.1's `gemma4_tool_parser.py` (we checked the wheel): `_parse_gemma4_array` scans a bare (not `<|"|>`-delimited) array element only up to the first `]`. If the element holds a `]`, as in `args:["Fix list[str] handling"]`, the next pass makes no progress, so the loop never ends.
- The loop runs on the API server's event loop, so every later request hangs as well. Each later task then spends its whole time cap with no model call and scores 0, and the run can pass 12 hours. The reporter saw 3 such tasks in a validation run, after an issue whose text contained `Json[list[str]]`. Another team reproduced it on the Oct 12 wheelhouse build. No host answer yet.
- **Our check (Oct 31):** the hang needs an array-valued argument. Our six tools take none, and none of the 18,119 logged tool calls in five GPU dev runs (v4dev, tb1024, v5dev, l2eval, pub5dev) passed one. So there is nothing to change. Skills with `args` arrays are the exposed case.

### Public-score noise, measured by repeats — [753524](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/753524) (2026-10-28, comments to Oct 29)
- A simulation puts the gap between two runs of one agent at about 3 tasks (1 sd) on 58 if every task is a coin flip.
- One team's measured numbers:
  - same-config resubmissions landed 0 tasks apart twice ((0.17, 0.17) and (0.18, 0.18));
  - over 200+ runs of one configuration, σ was about 1 task per 7-task repetition, about 2 tasks on 58;
  - 35 of the 38 practice tasks with a multi-file gold patch were never solved by any model or configuration;
  - a 154-run replay of a cap raise was null (net −1), and their budget-raise submission returned a scorer error.
- So a single public score is within about ±2 tasks of its configuration's mean, a little tighter than our ±3 assumption.

### The top of the leaderboard moved to 0.29 — [752848](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/752848) (comments to 2026-10-30)
- The team at rank 1 wrote on Oct 26 that 0.31 "is pretty reachable". It scored 0.29 (17/58) on Oct 29, 3 tasks above everyone else, and hasn't said how.
- Other replies: compaction can't be configured, and Gemma 4 "behaves similarly no matter what the system prompt is", repeating the same mistakes.

### LoRA doesn't beat the base model for others either — [753793](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/753793) (2026-10-29)
- An E4B team tried SFT on public trajectories, SFT on teacher trajectories (31B, DeepSeek V4.1 Flash) and rejection sampling on E4B's own successful runs. Over repeated runs no adapter beat the base model.
- The adapters learned style (shorter runs, fewer tool calls), not skill, and decode slower on Kaggle.
- Another team says only localization SFT helped: an explorer agent trained on a stronger model's trajectories.

### Other new topics (Oct 29–31)
- [754295](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/754295) asks whether the private leaderboard averages several runs or reuses each submission's scoring run (the host said in 747519 that one run produces both scores). No answer yet.
- A first submission at 10 minutes and 60 calls per task ended in "Notebook Timeout" (comment in 748287, Oct 31).

## Paper-track write-ups (public since Nov 12; read 2026-11-16)

Of 1,494 published write-ups, 717 were fetched; about 22 were read in full and about 90 by abstract. Full notes are in `~/gemma4-work/reviews/1116/writeups.md`, and PLAN.md's log of Nov 16 has the conclusions.
- **The 0.24s are lucky draws, by their own teams' resubmissions.**
  - Rank 3 is the strongest public recipe at T 1.0. It drew 14 of 58 once, and its unchanged archive drew 10 and 8 ([git-history-as-a-gym](https://www.kaggle.com/competitions/gemma-4-developer-agent-paper/writeups/new-writeup-1792515810319)).
  - Rank 7 read 0.19, 0.17, 0.16, 0.18 and 0.24 from one package ([capability-without-reliability](https://www.kaggle.com/competitions/gemma-4-developer-agent-paper/writeups/capability-without-reliability)).
  - Rank 12's 0.24 is an unchanged resubmission of a bundle that first scored 0.15 ([moving-failures-around](https://www.kaggle.com/competitions/gemma-4-developer-agent-paper/writeups/moving-failures-around)).
  - Rank 19 drew 12, 13, 9 and 9 ([clean-161](https://www.kaggle.com/competitions/gemma-4-developer-agent-paper/writeups/clean-161-an-offline-benchmark-and-paired-protoco)), and rank 53 (Budget-Fit unchanged) drew 13, 9, 9, 10, 11 and 13 ([thirteen-then-nine](https://www.kaggle.com/competitions/gemma-4-developer-agent-paper/writeups/thirteen-then-nine)).
  - Same-bundle SD is about 1.6–1.9 tasks of 58.
- **Pinning the issue (our v6):** the largest paired test lost 96 vs 113 of 316 attempts (p = 0.008), more on long issues ([eval kit](https://www.kaggle.com/competitions/gemma-4-developer-agent-paper/writeups/new-writeup-1792418170967)). Other tests were null: +5 of 112, +1 of 70, no change.
- **Edit routes other than `edit_file`** (heredoc editors, repair proxies): at least eight teams cut malformed calls to near zero, and solves didn't move.
- **Rescue steps and forced patches** rescued 0–1 of 33 failed tasks. Rescuers rarely get a call, because the budget is already spent.
- **Multi-agent and sub-agent bundles scored 0.03–0.08** on the scorer, and YAML `before_tool_callbacks` are silently dropped.
- **Runtime:** standard bundles sometimes overrun 12 h: the public 28-call 8-minute recipe once, and a 36-call bundle twice in byte-identical runs.
- **Small-model board** (host notebook `ryanholbrook/gemma-4-developer-agent-small-model-leaderboard`, Nov 14): 1,066 teams with an E2B/E4B entry. The best is 0.12 (2 teams), then 24 at 0.10 and 110 at 0.08. E4B pools to about 0.06, about 6 tasks of 58 below the 31B.

## Other open topics (not fetched in full)
- [747791](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/747791) Can the harness compact and retry on context-window overflow?
- [747641](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/747641), [747740](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/747740), [747635](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/747635), [747752](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/747752), [747718](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/747718), [747708](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/747708) — stuck/pending submissions

### A submission with a skill scored 0.00 with no error — [750350](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/750350) (2026-10-17)
- A Master's submission of Oct 16 scored 0.00; it differed from their 0.15 one only by one skill on the root agent (a standard-library script) and prompt lines about it. They suspect almost no task produced a patch.
- A second participant reports 0.03–0.05 for anything beyond a single main agent with `system.md`, against 0.18 for the plain one. No host answer yet. Our v4 is a plain single agent with no skills.
- Follow-up (Oct 18–20): the first participant's other skill-based submissions scored 0.06–0.12, never 0.00, and their byte-identical 0.15 zip, resubmitted, scored 0.10. So skills still run on the scorer, and one artifact has scored 0.22, 0.17 and 0.15 in separate runs: the scorer's run-to-run noise is about ±0.05. Another reports a sequential agent with skills at 0.03–0.08 (5 min) and timeouts at 7–8 min. A third says the agent runner's error handling changed between swegemma 0.2.7 and 0.2.11.

### TPU v5e-8 queues of 14+ hours — [745817](https://www.kaggle.com/discussions/general/745817) (general forum, 2026-10-04)
- A session waited more than 14 hours in the queue. Replies blame people serving LLMs as free APIs on Kaggle TPUs; no fix.

