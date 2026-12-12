#!/usr/bin/env python3
"""
plot_long_tail.py -- rank-frequency plot of observations per species (long-tail figure).
--noun sets the wording (default "training observations"; e.g. "observations" for train + test).

Reads the per-class table written by bin_stats.py --per-class
(columns: class_index, label, n_obs, n_images, bin) and draws:
  x = species rank (1 = most observations), linear
  y = training observations of that species, log scale
with thin reference lines at the Table 2 bin edges (5, 10, 20, 50 observations = lower edge of
each bin above 1-4) and each bin labelled with its number and share of species.
Writes one PNG (refuses to overwrite). Nothing else is read or written.

Example
  python3 analysis/plot_long_tail.py --per-class bin_stats_train_full_per_class.tsv --label "This study" \
      --out long_tail.png
"""
import argparse
import csv
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--per-class", required=True, help="TSV written by bin_stats.py --per-class")
ap.add_argument("--label", required=True, help='name of the data set in the title, e.g. "This study"')
ap.add_argument("--out", required=True, help="output PNG")
ap.add_argument("--dpi", type=int, default=300)
ap.add_argument("--noun", default="training observations",
                help='what n_obs counts, for the axis labels and title (e.g. "observations" for train + test)')
args = ap.parse_args()

if not os.path.isfile(args.per_class):
    sys.exit(f"ERROR: missing {args.per_class}")
if os.path.exists(args.out):
    sys.exit(f"ERROR: exists already, not overwriting: {args.out}")
if not args.out.lower().endswith(".png"):
    sys.exit("ERROR: --out must end in .png")

counts = []
with open(args.per_class, newline="", encoding="utf-8") as f:
    for r in csv.DictReader(f, delimiter="\t"):
        counts.append(int(r["n_obs"]))
if not counts or min(counts) < 1:
    sys.exit("ERROR: no classes, or a class with 0 observations")
counts.sort(reverse=True)
n = len(counts)
total = sum(counts)
ranks = range(1, n + 1)

# bins as in Table 2: (low, high, label)
BINS = [(1, 4, "1–4"), (5, 9, "5–9"), (10, 19, "10–19"), (20, 49, "20–49"), (50, None, "50+")]
EDGES = [5, 10, 20, 50]
LINE, REF, INK, INK_2, SURFACE = "#2a78d6", "#b4b2a9", "#1f1f1e", "#5f5e5a", "#ffffff"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
                     "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2})
fig, ax = plt.subplots(figsize=(9, 5.2))

for e in EDGES:
    ax.axhline(e - 0.5, color=REF, linewidth=0.8, linestyle=(0, (4, 3)), zorder=1)
ax.fill_between(ranks, counts, 0.8, color=LINE, alpha=0.12, linewidth=0, zorder=2)
ax.plot(ranks, counts, color=LINE, linewidth=2, zorder=3)

ax.set_yscale("log")
ymax = counts[0] * 1.6
ax.set_ylim(0.8, ymax)
ax.set_xlim(0, n * 1.0)
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}" if v >= 1 else ""))
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
ax.set_xlabel(f"Species rank (1 = most {args.noun})")
ax.set_ylabel(f"{args.noun[0].upper() + args.noun[1:]} (log scale)")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
for s in ("left", "bottom"):
    ax.spines[s].set_color(REF)
ax.grid(False)

# bin labels, vertically centred (geometric mean) in each band
for lo, hi, name in BINS:
    k = sum(1 for c in counts if c >= lo and (hi is None or c <= hi))
    y_lo = lo - 0.5 if lo > 1 else 0.8
    y_hi = (hi + 0.5) if hi is not None else ymax
    y = math.sqrt(y_lo * y_hi) if hi is not None else math.sqrt(50 * counts[0])
    # bins below 50 sit at the left, above the tail's line; 50+ at the right, above the steep head
    x, ha = (n * 0.985, "right") if hi is None else (n * 0.012, "left")
    ax.text(x, y, f"{name} observations\n{k:,} species ({k / n:.1%})", ha=ha, va="center",
            fontsize=8, linespacing=1.15, color=INK_2, zorder=4)

# head / tail facts
top10 = sum(counts[: max(1, round(n * 0.10))])
ax.annotate(f"most observed: {counts[0]:,}", xy=(1, counts[0]), xytext=(n * 0.06, counts[0] * 0.9),
            fontsize=8.5, color=INK_2, va="center",
            arrowprops={"arrowstyle": "-", "color": REF, "linewidth": 0.8})
ax.set_title(f"{args.label}: {args.noun} per species, {n:,} species, {total:,} observations\n"
             f"top 10% of species hold {top10 / total:.1%} of observations; median {counts[n // 2]:,}",
             fontsize=11, color=INK, loc="left")
fig.tight_layout()
fig.savefig(args.out, dpi=args.dpi, facecolor=SURFACE)
print(f"written: {args.out}")
print(f"species {n:,}; observations {total:,}; max {counts[0]:,}; median {counts[n // 2]:,}; "
      f"top 10% of species = {top10 / total:.2%} of observations")
