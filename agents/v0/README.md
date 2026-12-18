# v0: the public contract-first bundle

Copied unchanged on 2026-10-10 from the public notebook `honghanhhh/gemma-4-baseline-lb-0-24` (https://www.kaggle.com/code/honghanhhh/gemma-4-baseline-lb-0-24), as it was that day. Its first cell was headed "Contract-first single agent for the Gemma 4 Developer Agent competition". Later versions of that notebook carry a different bundle, which we copied on Oct 22 as `pub5`. Public Kaggle notebooks are released under the Apache 2.0 license.

It is a single agent with a "contract-first" prompt: it copies the exact names, messages and status codes out of the issue before searching, then makes an edit by the 12th call. It runs with 28 tool calls and 8 minutes. It scored 0.15 for us (ref 57051717, Oct 12). Our v4, and every bundle derived from it, starts from this agent and prompt.
