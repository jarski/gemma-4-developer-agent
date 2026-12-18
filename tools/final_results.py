#!/usr/bin/env python3
"""Show whether the competition's private scores are out, and our final result.

  python3 -I tools/final_results.py [--leaderboard]

It lists our submissions with their public and private scores, from `kaggle competitions submissions`.
Exit code 0 means every scored submission has a private score, 3 that none has one yet, 4 that only some have.

--leaderboard also downloads the leaderboard and prints:
  - which board it is (the file's name says public or private) and the number of teams;
  - our team's row;
  - the medal places that Kaggle's rule gives for that many teams (an estimate; Kaggle awards the medals).
"""
from __future__ import annotations

import argparse
import csv
import io
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

COMP = 'gemma-4-developer-agent'
USER = 'jarski'
FINALS = {'57849697', '57922671'}  # v4-tb1024-8m and v6-8m, selected on Nov 22 (PLAN.md log)
KAGGLE = shutil.which('kaggle') or str(Path.home() / '.local' / 'bin' / 'kaggle')


def kaggle(*args):
    return subprocess.run([KAGGLE, *args], check=True, capture_output=True, text=True).stdout


def submissions():
    lines = kaggle('competitions', 'submissions', COMP, '--csv').splitlines()
    k = next(i for i, line in enumerate(lines) if line.startswith('ref,'))
    return list(csv.DictReader(io.StringIO('\n'.join(lines[k:]))))


def leaderboard():
    """The leaderboard file's name and rows. The zip is read in place, in a folder of its own."""
    with tempfile.TemporaryDirectory() as t:
        kaggle('competitions', 'leaderboard', COMP, '-d', '-p', t)
        with zipfile.ZipFile(next(Path(t).glob('*.zip'))) as f:
            name = f.namelist()[0]
            rows = list(csv.DictReader(io.TextIOWrapper(f.open(name), encoding='utf-8-sig')))
    return name, rows


def medal_places(teams: int):
    """Last rank of each medal by Kaggle's rule: gold is the top 10 + 0.2% with 1,000+ teams."""
    if teams >= 1000:
        return 10 + teams // 500, int(teams * 0.05), int(teams * 0.10)
    if teams >= 250:
        return 10 + teams // 500, 50, 100
    if teams >= 100:
        return 10, int(teams * 0.20), int(teams * 0.40)
    return int(teams * 0.10), int(teams * 0.20), int(teams * 0.40)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--leaderboard', action='store_true', help='also download the leaderboard and show our row')
    a = ap.parse_args()

    subs = [s for s in submissions() if s['status'].endswith('COMPLETE')]
    print(f'{"ref":<10}{"bundle":<18}{"public":>7}{"private":>9}  final pick')
    for s in subs:
        bundle = s['description'].split(':')[0]
        print(f'{s["ref"]:<10}{bundle:<18}{s["publicScore"] or "-":>7}{s["privateScore"] or "-":>9}'
              f'  {"yes" if s["ref"] in FINALS else ""}')
    scored = [s for s in subs if s['privateScore']]
    finals = [s for s in scored if s['ref'] in FINALS]
    if finals:
        best = max(finals, key=lambda s: float(s['privateScore']))
        print(f'our result: {best["privateScore"]}, the better private score of the finals '
              f'({best["description"].split(":")[0]}), which is {round(float(best["privateScore"]) * 60)} of about 60 tasks')
    code = 0 if subs and len(scored) == len(subs) else 4 if scored else 3
    print({0: 'private scores: out', 3: 'private scores: not out yet', 4: 'private scores: only some are out'}[code])

    if a.leaderboard:
        name, rows = leaderboard()
        kind = 'private' if 'private' in name.lower() else 'public'
        print(f'leaderboard file: {name} (the {kind} board), {len(rows)} teams')
        ours = [r for r in rows if USER in (r.get('TeamMemberUserNames') or '').lower().split(',')]
        for r in ours:
            print(f'our row: rank {r["Rank"]} of {len(rows)}, score {r["Score"]}, team {r["TeamName"]!r}')
            public_best = max((s['publicScore'] for s in subs), key=float, default='')
            if finals and float(r['Score']) != float(best['privateScore']):
                print('  that score is not our private result' +
                      (': it is our best public score, so this is still the public board'
                       if float(r['Score']) == float(public_best) else ''))
        if not ours:
            print(f'our row: not found (no team with member {USER})')
        gold, silver, bronze = medal_places(len(rows))
        print(f'medal places for {len(rows)} teams (estimate): gold to rank {gold}, silver to {silver}, '
              f'bronze to {bronze}; prizes go to ranks 1-3')
    sys.exit(code)


if __name__ == '__main__':
    main()
