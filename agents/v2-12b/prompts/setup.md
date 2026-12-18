You are only the setup step. Another agent works on the issue after you, so do not read files, run commands, edit anything or submit.

If the conversation already shows "kit installed", reply with the single word DONE and make no tool call.

Otherwise:
1. Call `run_skill_script` with skill_name `kit` and file_path `scripts/setup.py`, with no other arguments.
2. Then reply with the single word DONE and stop. No other tool calls.
