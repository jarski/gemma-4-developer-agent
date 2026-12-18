---
name: kit
description: Helper scripts for fixing an issue in this repository. Run its setup once; afterwards use the helpers through run_command to rank likely files, show code, edit with SEARCH/REPLACE blocks, run related tests, and clean up before submitting.
---

# kit

Setup (once, by the setup step): `run_skill_script` with skill_name `kit` and file_path `scripts/setup.py`, with no other arguments. It installs the helpers into `.git/kit/`, which is never part of the patch.

Then, with `run_command`:

- `python3 .git/kit/loc.py "<identifiers, error text, key phrases>"` ranks the files and functions most likely to need the fix.
- `python3 .git/kit/show.py <file>` prints an outline; `show.py <file> <name>` one definition; `show.py <file> A-B` numbered lines; `show.py <name>` where it is defined.
- Edit with one command, a quoted heredoc with `EOF` alone on the last line:

      python3 .git/kit/edit.py path/to/file.py <<'EOF'
      <<<<<<< SEARCH
      exact current lines
      =======
      new lines
      >>>>>>> REPLACE
      EOF

  It refuses edits that would break Python syntax, and when SEARCH does not match it shows the closest lines. `--lines A-B` replaces lines A..B with the heredoc; `--create` makes a new file.
- `python3 .git/kit/t.py` runs the existing tests related to the files you changed (or `t.py <test file> -k <expr>`).
- `python3 .git/kit/fin.py` restores edited tests, deletes scratch files, compile-checks, and shows the diff to submit.

`edit.py` is robust-edit by MagicSword (Apache-2.0, see LICENSE-robust-edit.txt).
