# Most Agent Fixes Don't Survive Measurement

### Failure modes and null results for a budget-capped Gemma 4 coding agent: compaction that drops the task, tool calls that break and repeat, and LoRA targets corrupted by the chat template

## Abstract

We report what we learned building an agent for the Gemma 4 Developer Agent competition, where Gemma 4 31B (int4) runs inside a fixed Google ADK harness with 8 minutes and 40 tool calls per task. To measure changes, we replicated the scorer on Kaggle's free GPUs, built a 125-task development set from SWE-rebench, and compared agents at equal time caps by replaying their runs. Three mechanisms waste much of the budget. (1) ADK's compaction summarizes without seeing any tool result, and drops the issue text: 100 of 125 runs lost it, 48 before their first edit. (2) 29% of `edit_file` calls lost an argument, mostly because the model closed a string with a backtick instead of Gemma's delimiter, and 90% of retries broke again, because the mangled call stays in context. A few-line parser repair, replayed on 24,433 logged calls, completes 78% of the broken ones. (3) LoRA fine-tuning on the agent's own successful runs made it think longer: the chat template re-renders past thoughts with an extra newline, and masking that mismatch removed the loss on the token that ends a thought. Yet the fixes we could deploy, and most budget changes, gave no gain beyond run-to-run noise; one that looked significant on TPUs (p = 0.047) vanished on the scorer's GPUs.

## 1. Introduction

The competition asks for a coding agent that resolves real GitHub issues on modest hardware. A submission is a declarative bundle for a fixed harness built on Google's Agent Development Kit (ADK): prompts, sampling settings, budgets, optional skills and LoRA adapters, but no code in the agent loop.

Each hidden task runs once, in a sandbox without network access, within the bundle's per-task limits. All of the roughly 120 tasks must finish within 12 hours on four L4 GPUs, which allows about 6 minutes per task. Gemma 4 31B decodes about 35 tokens per second there.

We found three mechanisms that waste much of the budget, traced each to a root cause in the framework, the parser or our training pipeline, and tested fixes under careful measurement. Almost none survived.

Contributions:
- A measurement setup that reproduces the scorer on free Kaggle hardware, released with our run logs, and an estimate of how noisy agent comparisons are (Section 2).
- Three mechanisms, each with its root cause: compaction that drops the task (Section 3), broken tool calls that repeat (Section 4), and fine-tuning targets corrupted by template re-rendering (Section 6).
- Controlled tests of fixes and budget changes, mostly null, including a result that reversed between TPU and GPU serving stacks, and an offline test of a parser repair (Sections 3–6).
- Lessons for agent frameworks, tool-call parsers and fine-tuning on agent traces (Section 7).

## 2. Setup and measurement

**Agent.** Our bundles descend from the public "contract-first" starter: one `LlmAgent` with the harness's file and shell tools. Its system prompt tells the agent to copy the issue's names exactly, to edit by the 15th tool call, to run at most one focused check, and to submit. On top of it we tuned the budgets: temperature 0.6, a thinking budget of 1,024 tokens, 40 tool calls and an 8-minute cap.

**Development set.** The competition's 129 public tasks come from four repositories that the hidden set doesn't share, and the stock environment passed only 42 of their reference patches. So we built a development set from 227 SWE-rebench tasks (October 2025 to March 2026, 162 repositories) on Kaggle CPU notebooks: each task gets its repository snapshot and an environment from its own install command, with dependencies frozen as wheels. 125 tasks are valid: the reference patch passes and an empty patch fails, in a sandbox built like the scorer's (Python 3.13, no network, editable install).

**Runs.** On Kaggle's free 4×L4 machines we serve the model with the scorer's vLLM build and harness wheels, with six agents in parallel against one server. Parallel decoding is 1.7–1.8 times slower per sequence, as measured at the start of each session, so time limits are stretched by that factor and times are converted back to "scorer minutes".

A replay tool cuts each run at any shorter cap, to compare agents at equal time and to project the hidden set's 12-hour runtime. A 125-task run costs about 9 of the 30 GPU hours Kaggle gives each week, so most GPU comparisons are one run per agent. For paired A/B tests we used Kaggle's free TPU v5e-8 (vLLM-TPU with bf16 weights, 24 agents, two or three interleaved passes per agent).

**Noise.** The same agent, run in two sessions (whose first message stated 6 and 7 minutes), resolved 46 and 48 of 125 tasks at 7 minutes, and the two runs disagreed on 18 tasks. A comparison of two single runs therefore has a standard deviation of about 4 tasks. On the public leaderboard (58 tasks), six of our variants scored between 9 and 12. There, the difference between two submissions has a standard deviation of about 2.5 tasks.

## 3. Compaction drops the task

ADK keeps a long session within the 32k-token context by compaction. Once a prompt passes 14,336 tokens, ADK replaces every event except the last five with a summary written by the same model.

The summarizer's input is built by `LlmEventSummarizer._format_events_for_prompt`, which keeps only the text parts of events: the first user message, which holds the issue, and the agent's own thoughts. Tool calls and their results never reach it. Its prompt asks for a concise summary of "key information and decisions". The first user message is itself among the events replaced.

In one 125-task run, 101 runs compacted, the first time at the 14th agent call (median). 100 of them lost the issue text, and 48 compacted before their first source edit, so they wrote their fix from a summary. After the first compaction, a median 39% of the issue's specific tokens (backticked spans, quoted strings, dotted names) remained in context. Yet the prompt insists on copying names and strings character for character.

**Fix.** ADK fills `{problem_description}` in the instruction from session state on every call. So a final instruction section, "The issue, verbatim", keeps the issue in the system prompt, which compaction never touches.

**Results.** On TPUs, two A/B sessions with two passes per agent agreed. The fix resolved 130 runs against 111 at 7 minutes (p = 0.12, sign test over tasks), and 138 against 118 at 8 minutes (p = 0.047). The gain sat where the mechanism predicts: on the 66 tasks where a baseline GPU run had compacted before its first edit, resolved runs went from 23 to 38.

On the scorer's GPU stack the gain vanished. The fix resolved 46 tasks against 48 and 46 for two baseline runs at 7 minutes. On the 72 tasks where two other runs had compacted before their first edit, it resolved 17, against 17 and 17. It also cost 5–9% more time per task: the longer system prompt brought compaction one call earlier, and the model wrote 8% more tokens.

We don't know which result to believe. vLLM-TPU ignores the thinking budget and serves bf16 weights, so TPU runs think longer and compact sooner, and the TPU result may be partly noise after our choices of caps and splits. The safe lesson is procedural: test on the stack that will score you.

## 4. Broken tool calls that repeat

Gemma 4 writes tool calls in its own syntax, with string arguments delimited by a special token:

```
call:edit_file{filepath:<|"|>pkg/mod.py<|"|>,new_string:<|"|>...<|"|>,old_string:<|"|>...<|"|>}
```

Sometimes the model ends a string with a backtick instead of `<|"|>`. vLLM's gemma4 parser then reads on to the next delimiter: `new_string` swallows `,old_string:`, and the rest becomes a key made of code. ADK rejects the call ("mandatory input parameters are not present: old_string") before the harness counts it, so the call costs a model call but no tool call.

In six GPU sessions of 125 runs each (2,900 `edit_file` and `write_file` calls), 26% of calls (767) broke this way. First attempts broke 7.4% of the time. A retry right after a broken call broke again 90% of the time, and one run made 57 broken calls.

The retries repeat because the mangled call stays in context. The chat template re-renders it with its arguments sorted and each wrong fragment wrapped in proper delimiters. The model therefore sees a call that apparently included `old_string`, next to an error saying it didn't, and copies its own previous call.

How the model wrote `old_string` predicted whether a first attempt broke:

| Form of `old_string` | First attempts | Broken |
|---|---|---|
| One line holding `\n` escapes | 389 | 21% |
| One plain line | 156 | 12% |
| Several real lines | 1,371 | 5% |

**Impact.** On the GPU, 13% of runs had broken calls, and those runs resolved 30% of their tasks against 38% for the others. Even a perfect fix would gain about 1.4 tasks of 125, and less if harder tasks simply need larger edits.

**A fix that backfired.** We added two prompt lines: write `old_string` and `new_string` as whole lines with real line breaks, and the error means "a string ended with a backtick instead of its closing quote", so never resend the call unchanged.

The model followed the format advice: escaped one-line strings fell from 75 to 60 first attempts. Yet it broke more often: 299 rejected calls against 194, with broken strings now ending in a line break and the backtick (70 cases against 16). Retries still failed 90–100% of the time, and the agent resolved 43 tasks against 48 at 8 minutes.

Naming the backtick seems to have primed it. This failure needs a fix below the prompt.

**A parser repair, tested offline.** Our repair closes a string at a backtick or straight quote followed by `,<parameter name>:`, and drops a backtick that ends the last string. We replayed the six GPU sessions' 24,433 logged tool calls through vLLM's own parsing code, which reproduced every server-side parse, and through the repair. The repair completed 600 of the 767 broken calls (78%), and all of them in 82 of the 102 affected runs. It changed six well-formed calls, each by removing a stray backtick, one of which had become part of a file name. Of the repaired edits, 73% had an `old_string` found verbatim in file text the model had read; good edits that passed this test applied 96% of the time.

## 5. Budget allocation

At equal time caps on the development set:

| Change | Resolved (dev, equal caps) | Time per task |
|---|---|---|
| Thinking budget 2,048 → 1,024 | 40 → 45 at 6 min (p = 0.36) | 4–7% less |
| Thinking budget 1,024 → 512 | 46 → 39 at 7 min (p = 0.17) | 8% less |
| Time cap 7 → 8 min (replay) | 48 → 51 | 3% more |
| Tool calls 40 → 50 (TPU, 222 runs each) | 58 → 58 at 8 min | 2.5% more |
| "Check your fix" prompt | 46 → 38 at 7 min (p = 0.10) | more |
| Gemma 4 12B instead of 31B | 18 → 10 of 50 at 6 min (p = 0.02) | decodes 1.9× faster |

A thinking budget of 1,024 tokens did as well as 2,048 or better, and saved time. The GPU stack enforces the budget: at 2,048, the 99th-percentile completion was 2,244 tokens. At 512, the agent lost tasks faster than it saved time.

Extra tool calls didn't help. With 50 calls, 16 fewer runs hit the call cap, yet no more runs were resolved. Runs that hit the cap are mostly lost already: on the GPU, 3 of 26 resolved.

The "check your fix" prompt made the agent run the issue's example and the changed code's whole test file. Its checks caught real regressions, but rarely in time to fix them, and they cost calls. The 12B model's speed went into more, weaker calls.

## 6. Self-distillation with LoRA

We tried rejection-sampling fine-tuning: we ran the agent on 644 training tasks from SWE-rebench repositories disjoint from the development set and kept the resolved runs. On them we trained a LoRA adapter on the model's own tokens: rank 16 on all projections, two epochs. Each chain of calls between two compactions is one sequence, of up to 20k tokens.

We trained on a TPU v5e-8 with JAX and Tunix. To fit the 31B, a custom-VJP rematerialization makes XLA compute the LoRA gradients layer by layer, and an XLA flag removes defensive copies of the frozen weights: memory fell from 20.6 GB to 13.0 GB per chip at 8k tokens.

The first adapter, trained on 607 sequences (7.2M tokens), resolved 32 tasks against the base agent's 40 at 6 minutes (p = 0.10). It thought longer: its median thought was 203 characters against 152. On top of that, serving an adapter already slows decoding by about 8%.

**Cause.** Training sequences are rendered by the chat template. On the GPU stack the template re-renders each earlier thought with one more newline before the token that ends it than the model generated. We masked the tokens where the rendering differed from the generated ids.

In 2,609 of 2,635 earlier steps, the first difference fell exactly where a thought ended. So the decision to stop thinking received a loss only in each chain's last step (215 of 2,850 steps), while every decision to keep thinking was trained. The adapter learned to stop later.

**Fix.** We cut each chain twice. One copy is the re-rendered chain, trained up to and including each step's first difference, with that token labeled as generated. The other has the earlier steps spliced in as generated, and is trained on the rest. Every generated token then trains exactly once.

The second adapter tied the base agent at 6.5–7 minutes (44 against 44, and 45 against 44) and lost at 5–6 minutes (41 against 43 at 6). It still wrote slightly longer calls.

Held-out loss couldn't have ranked these adapters. Raising the resolve rate from 32% to 40% changes a successful trajectory's likelihood by only about 0.2 nats, spread over some 20k tokens.

## 7. Lessons

1. **Measure at equal time, on the deployment stack, with repeated runs.** Two runs of one agent differ on 14% of tasks, and a TPU result at p = 0.047 didn't hold on the scorer's GPUs.
2. **Compaction should keep the task and see tool results.** A summary of only the text parts of a coding session drops exactly what the agent learned from its tools.
3. **Tool-call parsers need repair or precise errors.** With special-token delimiters, one slip becomes a loop, because the model imitates its own mangled call. A few lines of repair would have completed 78% of our broken calls.
4. **Prompts are a blunt fix for format slips,** and naming the error can prime it.
5. **When training on a model's own generations, compare the training tokens with the generated token ids,** not with re-rendered text, because templates aren't invertible.
6. **Under a hard time cap, cheaper thinking beat longer thinking,** and extra tool calls added nothing.

## 8. Related work

SWE-bench (Jimenez et al., 2024) established issue resolution as a benchmark, and SWE-rebench (Badertdinov et al., 2025) supplies the fresh tasks we used for development. SWE-agent (Yang et al., 2024) showed that the agent–computer interface shapes performance; our broken-call loop is an interface failure one level below the one that work studied.

OpenHands (Wang et al., 2025) and Agentless (Xia et al., 2024) are open scaffolds, while ours was fixed by the competition. Training agents on their own successful trajectories follows rejection sampling (Zelikman et al., 2022) and SWE-Gym (Pan et al., 2025); we add a pitfall in how such data is tokenized.

Context loss in long sessions relates to MemGPT (Packer et al., 2023) and to position effects in long contexts (Liu et al., 2024). On evaluation noise we follow Miller (2024). LoRA is from Hu et al. (2022), and vLLM from Kwon et al. (2023).

## 9. Limitations

We studied one model and one harness. Our development set uses public repositories that may overlap the model's training data, and its tasks resolve twice as often as the hidden ones (37% against 17%), so effects may differ there.

Most GPU comparisons are single runs (σ ≈ 4 tasks), and TPU results may not transfer (Section 3). We could deploy only declarative changes. The parser repair is tested offline on logged outputs, and its effect on resolve rates is unmeasured; the compaction changes we propose for ADK are untested.

## References

- Badertdinov, I., et al. (2025). SWE-rebench: An automated pipeline for task collection and decontaminated evaluation of software engineering agents. NeurIPS Datasets and Benchmarks Track. arXiv:2505.20411.
- Hu, E. J., et al. (2022). LoRA: Low-rank adaptation of large language models. ICLR.
- Jimenez, C. E., et al. (2024). SWE-bench: Can language models resolve real-world GitHub issues? ICLR.
- Kwon, W., et al. (2023). Efficient memory management for large language model serving with PagedAttention. SOSP.
- Liu, N. F., et al. (2024). Lost in the middle: How language models use long contexts. TACL.
- Miller, E. (2024). Adding error bars to evals: A statistical approach to language model evaluations. arXiv:2411.00640.
- Packer, C., et al. (2023). MemGPT: Towards LLMs as operating systems. arXiv:2310.08560.
- Pan, J., et al. (2025). Training software engineering agents and verifiers with SWE-Gym. ICML.
- Wang, X., et al. (2025). OpenHands: An open platform for AI software developers as generalist agents. ICLR.
- Xia, C. S., et al. (2024). Agentless: Demystifying LLM-based software engineering agents. arXiv:2407.01489.
- Yang, J., et al. (2024). SWE-agent: Agent-computer interfaces enable automated software engineering. NeurIPS.
- Zelikman, E., et al. (2022). STaR: Bootstrapping reasoning with reasoning. NeurIPS.
- Google (2026). Agent Development Kit, version 1.36.1: `google/adk/apps/llm_event_summarizer.py`.
