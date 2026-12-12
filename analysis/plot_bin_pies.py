#!/usr/bin/env python3
"""
plot_bin_pies.py -- pie charts of species per training-observation bin: a data set vs Wang et al. (2025) Table 2.

Reads the table written by bin_stats.py --out (columns: bin, species, ..., paper_species, ...)
and draws two pies side by side, the share of classes in each bin (1-4, 5-9, 10-19, 20-49, 50+):
  left  = the data set (the --label text), right = Wang et al. (2025), Table 2.
Writes one PNG (refuses to overwrite). Nothing else is read or written.

Colours: one blue hue, light -> dark with the bin (bins are ordered), an ordinal ramp.
Each wedge is labelled with its percentage, number of species and mean observations per species (from the
table's mean_obs / paper_mean_obs columns); a shared legend names the bins.

Example
  python3 analysis/plot_bin_pies.py --table bin_stats_train_full.tsv --label "This study" --out species_bins_pie.png
"""
import argparse
import csv
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--table", required=True, help="TSV written by bin_stats.py --out")
ap.add_argument("--label", required=True, help='name of the data set in the figure, e.g. "This study"')
ap.add_argument("--out", required=True, help="output PNG")
ap.add_argument("--dpi", type=int, default=300)
args = ap.parse_args()

if not os.path.isfile(args.table):
    sys.exit(f"ERROR: missing {args.table}")
if os.path.exists(args.out):
    sys.exit(f"ERROR: exists already, not overwriting: {args.out}")
if not args.out.lower().endswith(".png"):
    sys.exit("ERROR: --out must end in .png")

BINS = ["1 to 4", "5 to 9", "10 to 19", "20 to 49", "50+"]
LEGEND = ["1–4 observations", "5–9", "10–19", "20–49", "50 or more"]
COLOURS = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281"]   # ordinal blue ramp (light -> dark)
INK, INK_2, SURFACE = "#1f1f1e", "#5f5e5a", "#ffffff"

ours, paper, ours_mo, paper_mo = {}, {}, {}, {}
with open(args.table, newline="", encoding="utf-8") as f:
    for r in csv.DictReader(f, delimiter="\t"):
        if r["bin"] in BINS:
            ours[r["bin"]] = int(r["species"])
            paper[r["bin"]] = int(r["paper_species"])
            ours_mo[r["bin"]] = float(r["mean_obs"])
            paper_mo[r["bin"]] = float(r["paper_mean_obs"])
missing = [b for b in BINS if b not in ours]
if missing:
    sys.exit(f"ERROR: bins missing from {args.table}: {missing}")

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK})
fig, axes = plt.subplots(1, 2, figsize=(11, 6))


def pie(ax, counts, mean_obs, title):
    vals = [counts[b] for b in BINS]
    total = sum(vals)
    wedges, _ = ax.pie(vals, colors=COLOURS, startangle=90, counterclock=False,
                       wedgeprops={"linewidth": 2, "edgecolor": SURFACE})
    for w, v, b in zip(wedges, vals, BINS):
        ang = (w.theta1 + w.theta2) / 2
        x, y = math.cos(math.radians(ang)), math.sin(math.radians(ang))
        ax.annotate(f"{v / total:.1%}\n{v:,} species\nmean {mean_obs[b]:.2f} obs", xy=(x, y),
                    xytext=(1.36 * x, 1.36 * y), linespacing=1.15,
                    ha="center", va="center", fontsize=9, color=INK)
    ax.set_title(f"{title}\n{total:,} species", fontsize=11, color=INK, pad=22)
    ax.set_aspect("equal")
    return wedges


w = pie(axes[0], ours, ours_mo, args.label)
pie(axes[1], paper, paper_mo, "Wang et al. (2025)")
fig.legend(w, LEGEND, loc="lower center", ncol=5, frameon=False, fontsize=9,
           title="Training observations per species", title_fontsize=9, labelcolor=INK_2)
fig.suptitle("Share of species by number of training observations", fontsize=12, color=INK, y=0.98)
fig.subplots_adjust(left=0.07, right=0.93, top=0.80, bottom=0.15, wspace=0.55)
fig.savefig(args.out, dpi=args.dpi, facecolor=SURFACE)
print(f"written: {args.out}")
