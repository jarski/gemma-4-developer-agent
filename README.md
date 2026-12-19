# Gemma 4 Developer Agent: my Kaggle entry and measurement tools

This repository holds my work for the Kaggle competition [Google – The Gemma 4 Developer Agent](https://www.kaggle.com/competitions/gemma-4-developer-agent) (October to December 2026). The task was to turn Gemma 4 into a coding agent that fixes real issues in Python repositories, in the style of SWE-bench. A submission is a declarative Google ADK agent: prompts, budgets, skills and optionally LoRA adapters. The host's harness runs it on `gemma-4-31b-it-qat-w4a16-ct` on 4×L4 GPUs, against hidden tasks from private repositories, within 12 hours for about 120 tasks.

This repository is a snapshot of my private working repository, without its history. Its paper-track write-up is [`paper/writeup.md`](paper/writeup.md), ["Most Agent Fixes Don't Survive Measurement"](https://www.kaggle.com/competitions/gemma-4-developer-agent-paper/writeups/most-agent-fixes-dont-survive-measurement) on Kaggle. Its code and run data are also on Kaggle as the dataset [jarski/gemma-4-agent-measurement-kit](https://www.kaggle.com/datasets/jarski/gemma-4-agent-measurement-kit) and the notebook [jarski/gemma-4-agent-measurement-kit-reproduce](https://www.kaggle.com/code/jarski/gemma-4-agent-measurement-kit-reproduce).

I worked with Claude Code, an AI coding agent. It wrote most of the code, ran the experiments on Kaggle, helped me analyse the runs and wrote most of the working notes here (`PLAN.md`, `CLAUDE.md`, `discussions.md`), which is why they say "we". The decisions were mine.

## Result

| Submission | What it is | Public score (58 tasks) | Private score |
|---|---|---|---|
| `agents/v4-tb1024-8m` (final pick) | v0's single agent and prompt, 40 tool calls, 8 minutes, thinking budget 1024 | 0.15 | **0.15** |
| `agents/v6-8m` (final pick) | the same with the issue kept verbatim at the end of the system prompt | 0.17 | 0.13 |
| `agents/v5` (best public score) | checks its fix (the issue's example and the changed code's test file) before submitting | 0.20 | 0.12 |

**Final rank: 1,864 of 7,139** (private 0.15, 9 of 58 tasks; gold took 12 of 58). Both halves of the hidden set have 58 tasks, so one task is worth 0.017.

I chose the finals by my own dev-set runs, not by public score. One task is worth 0.017 of the score, and the same bundle submitted again moves by about 2 tasks of 58. My entries with equal or higher public scores (v5 at 0.20; v4, v4-7m and v4-tb1024-7m at 0.17) did no better than the finals on the dev set. On the private set v5 drew 0.12, my lowest score, and v4-tb1024-7m and v2-6m drew 0.17. Differences of a task or two are within the noise.

## What I found

Details are in the results log in [`PLAN.md`](PLAN.md) and in the write-up.

- **Measure on unseen repositories, on the scorer's hardware, and more than once.**
  - I built a dev set of 125 recent SWE-rebench tasks from repositories outside the public data.
  - I ran agents on Kaggle's free 4×L4 GPUs with the scorer's vLLM settings.
  - Three runs of the same agent, compared at the same 8-minute cap, resolved 51, 47 and 44 of the 125 tasks. About 15% of tasks flip between identical runs. So single runs within about 5 tasks of each other can't be ranked, and most public-leaderboard differences are noise.
- **The public development environment needed repair.** The stock environment passes only 42 of the 129 public reference patches. My repaired one (`tools/devenv.py`) passes 119.
- **Little helped, and only a little:**
  - A thinking budget of 1024 tokens instead of 2048 resolved 45 tasks against 40 and took 4% less time.
  - A longer time cap helped, up to the 8 minutes that still fit the 12-hour limit.
- **Most changes didn't help:**
  - A LoRA adapter trained on the model's own resolved runs (on Kaggle TPUs, with Tunix): no gain.
  - Checking the fix before submitting: 38 resolved against 46. The checks cost calls and time, and rarely left time to fix what they caught.
  - Temperature 0.3 or 1.0 instead of 0.6.
  - 50 tool calls instead of 40.
  - Hiding earlier thoughts from the context (`include_thoughts: false`): the model then stopped thinking on most calls.
  - Prompt lines against broken edit calls: more broken calls on the GPU.
- **TPU A/B tests misled me.** Two prompt changes looked better in A/B tests on Kaggle TPUs (vLLM-TPU, unquantized weights) but showed no gain on the GPU, and a third tied on the TPU and lost on the GPU. From then on, only GPU runs decided.
- **The harness has costly failure modes:**
  - ADK's context compaction drops the first user message, which holds the issue. In one dev run, 100 of 125 runs lost it, 48 of them before their first edit.
  - vLLM's gemma4 tool parser breaks string arguments that the model closes with a backtick. This hit 29% of `edit_file` calls, and the model resends the broken call about 90% of the time.
  - An array argument whose element contains `]` can freeze vLLM's server for the rest of a scoring run.
- **The chat template corrupts LoRA training targets.** It re-renders earlier turns differently from what the model generated, with a newline after every thought. Training on the re-rendered tokens teaches the wrong ones (`tools/sft_data.py --mode twin` handles this).

## What's here

- `agents/` holds the submission bundles. [`CLAUDE.md`](CLAUDE.md) describes each one and its result.
- `kit/` is a helper skill (locate, show, edit, test, finish) that the early bundles used.
- `tools/` holds my scripts:
  - bundle checking and packaging, and Kaggle submit and eval notebooks;
  - the repaired local environment;
  - the GPU and TPU runners;
  - the unseen-repo dev-set builder;
  - LoRA data and training (Tunix on TPU);
  - runtime projection (`capsim.py`) and reports.
- `env/` holds Dockerfiles, dependency locks and the task lists of my runs.
- `paper/` holds the paper-track write-up, its card and the build script of its code release.
- [`PLAN.md`](PLAN.md) is the strategy and the dated results log, written during the competition.
- [`discussions.md`](discussions.md) is a digest of the competition's forum threads and paper write-ups, with links.
- [`CLAUDE.md`](CLAUDE.md) is the project briefing for Claude Code, the AI coding agent I did most of the work with. It is also the most compact technical overview: the harness, the scoring, the budgets and every command.

## What's not here

- **The competition data.** The rules forbid redistributing it. Accept the rules on Kaggle, then download it with `kaggle competitions download gemma-4-developer-agent`.
- **The competition's pages.** Read them on the competition website.
- **Things tied to the competition's public tasks:**
  - the lists of those tasks that my runs used (`env/excluded.txt`, `env/panel12.txt`, `env/ab60_public.txt`);
  - the contents of `env/pins.json`, which is left empty. Regenerate it with `tools/compute_pins.py`.
- **Leaderboard snapshots,** which list other teams by name.
- **Another team's bundle.** `agents/pub5` was an unchanged copy of another team's public bundle, kept only for a comparison. Its source is the later versions of the notebook credited in `agents/v0/README.md`.
- **Generated artifacts:** the LoRA adapter weights, the run outputs and the built zips. Seven GPU dev runs' logs are in the Kaggle dataset above.
- **The ad-hoc analysis scripts** that some log entries in `PLAN.md` mention.

Paths under `~/gemma4-work/` in the docs refer to the working folder outside the repository.

## Running it

You need:
- a Kaggle account that has accepted the competition rules;
- the `kaggle` CLI;
- Python 3.12 with the harness wheels from the Kaggle dataset `metric/gemma-4-developer-agent-wheelhouse`;
- Docker, for local scoring;
- Kaggle GPU quota, for agent runs.

The Commands section of `CLAUDE.md` lists the steps: checking and zipping a bundle, submitting it through a notebook, running a bundle on Kaggle's 4×L4, collecting and scoring the runs, and projecting their runtime.

## License

MIT License (`LICENSE`).

Two parts come from others and stay under the Apache License 2.0: robust-edit in `kit/`, and the v0 bundle from a public Kaggle notebook. `NOTICE` has the details, and `LICENSES/Apache-2.0.txt` the license text.
