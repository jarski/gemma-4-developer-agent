"""Draw the Writeup's card and thumbnail image: card.png (1120x560) and card_560.png (560x280, Kaggle's size).
Kaggle shows the card at 2:1 and cuts a square thumbnail from it, so the left half is a title tile that works alone.
  python make_card.py <out dir>      # needs matplotlib; uses Roboto from ~/Library/Fonts if it is there
The chart: each change against its baseline, in resolved development tasks of 125 at equal time caps on the scorer's
GPU stack (writeup.md, Sections 3-5). The grey bar is +-2 sigma for the difference of two single runs (sigma ~ 4
tasks, Section 2)."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle

for f in ('Roboto-Regular.ttf', 'Roboto-Bold.ttf'):
    p = Path.home() / 'Library/Fonts' / f
    if p.exists():
        font_manager.fontManager.addfont(str(p))
        plt.rcParams['font.family'] = 'Roboto'

W, H = 1120, 560
NAVY, ACCENT, INK, MUTED, BAR, PALE = '#0b1f3a', '#ff7a3d', '#111827', '#6b7280', '#e3e6eb', '#c7d2e0'
PT = 72 / 100   # points per pixel at 100 dpi

# label, changed agent's resolved tasks minus each baseline run's (Sections 3-5)
ROWS = [
    ('Thinking budget 1,024 instead of 2,048', [+5]),   # 45 vs 40 at 6 min
    ('Thinking budget 512 instead of 1,024', [-7]),     # 39 vs 46 at 7
    ('“Check your fix” prompt', [-8]),        # 38 vs 46 at 7
    ('Issue kept in the system prompt', [-2, 0]),       # 46 vs 48 and 46 at 7
    ('Prompt against broken tool calls', [-5]),         # 43 vs 48 at 8
]
NOISE = 8   # 2 sigma


def text(ax, x, y, s, px, color, bold=False, **kw):
    return ax.text(x, y, s, fontsize=px * PT, color=color, fontweight='bold' if bold else 'normal', **kw)


def fit(ax, lines, px, width, **kw):
    """Largest font size (px) at which every line fits in width."""
    r = ax.figure.canvas.get_renderer()
    while True:
        ts = [text(ax, 0, 0, s, px, 'none', **kw) for s in lines]
        w = max(t.get_window_extent(r).width for t in ts)
        for t in ts:
            t.remove()
        if w <= width:
            return px
        px -= 1


fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis('off')
ax.add_patch(Rectangle((0, 0), W, H, color='white'))

# Title tile: the left square.
ax.add_patch(Rectangle((0, 0), H, H, color=NAVY))
ax.add_patch(Rectangle((48, 462), 64, 7, color=ACCENT))
title = ['Most Agent Fixes', 'Don’t Survive', 'Measurement']
px = fit(ax, title, 64, H - 2 * 48, bold=True)
for i, s in enumerate(title):
    text(ax, 46, 392 - i * px * 1.15, s, px, 'white', bold=True)
sub = ['Failure modes and null results', 'for a budget-capped', 'Gemma 4 coding agent']
for i, s in enumerate(sub):
    text(ax, 48, 168 - i * 34, s, 26, PALE)

# Chart: the right half.
x0, x1 = 605, 1085


def X(d):
    return 805 + 20 * d


text(ax, x0, 500, 'Each change against its baseline', 25, INK, bold=True)
text(ax, x0, 470, 'Δ resolved tasks of 125, same time cap, scorer’s GPUs', 17, MUTED)
for i, (label, ds) in enumerate(ROWS):
    y = 400 - i * 66
    text(ax, x0, y + 15, label, 18, INK)
    ax.add_patch(FancyBboxPatch((X(-NOISE), y - 7), X(NOISE) - X(-NOISE), 14,
                                boxstyle='round,pad=0,rounding_size=7', color=BAR, lw=0))
    ax.plot([X(0), X(0)], [y - 12, y + 12], color=INK, lw=1.6, solid_capstyle='butt')
    if len(ds) > 1:
        ax.plot([X(min(ds)), X(max(ds))], [y, y], color=ACCENT, lw=3)
    for d in ds:
        ax.add_patch(Circle((X(d), y), 9, color=ACCENT, ec='white', lw=1.5, zorder=3))
    val = ' / '.join(f'{d:+d}'.replace('-', '−').replace('+0', '0') for d in ds)
    text(ax, x1, y - 7, val, 20, INK, bold=True, ha='right')
yb = 400 - len(ROWS) * 66 + 30
for d in (-NOISE, 0, NOISE):
    text(ax, X(d), yb, f'{d:+d}'.replace('-', '−').replace('+0', '0'), 15, MUTED, ha='center')
ax.add_patch(FancyBboxPatch((x0, 42), 34, 12, boxstyle='round,pad=0,rounding_size=6', color=BAR, lw=0))
text(ax, x0 + 44, 42, '±2σ between two runs of the same agent', 15, MUTED)

out = Path(sys.argv[1])
fig.savefig(out / 'card.png', dpi=100)
fig.savefig(out / 'card_560.png', dpi=50)
print('wrote', out / 'card.png', 'and', out / 'card_560.png')
