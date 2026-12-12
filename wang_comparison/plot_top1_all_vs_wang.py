#!/usr/bin/env python3
"""
plot_top1_all_vs_wang.py -- top-1 test accuracy vs epoch: the full test set (evaluation/evaluate.py) vs the
species shared with Wang et al. (2025) only (wang_comparison/evaluate_wang.py), same theme as
analysis/plot_curves.py.

Inputs: the summary_epoch<N>.json files of both evaluation folders. The legend's species and image counts are
read from the summaries (species = classes with test images, summed over kingdoms; images = test images).
y range: by default fitted to the checkpoints after the head-only stage (train.epochs_head), where the curves
are close together; earlier checkpoints lie below it. --ymin/--ymax override.
Writes <out>.pdf and <out>.png (refuses to overwrite). Read-only on all inputs.

    python wang_comparison/plot_top1_all_vs_wang.py --config config.yaml
"""
import argparse
import glob
import json
import math
import os
import re
import sys
import time

import yaml

pre = argparse.ArgumentParser(add_help=False)
pre.add_argument("--config", default="config.yaml")
with open(pre.parse_known_args()[0].config) as f:
    CFG = yaml.safe_load(f)
W = CFG["work_dir"]
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                             parents=[pre])
ap.add_argument("--eval-dir", default=os.path.join(W, CFG["evaluate"]["out_dir"]))
ap.add_argument("--wang-eval-dir", default=os.path.join(W, CFG["wang"]["eval_out_dir"]))
ap.add_argument("--out", default=os.path.join(W, CFG["analysis"]["out_dir"],
                                              time.strftime("fig_top1_all_vs_wang_%Y%m%d_%H%M")),
                help="output path without extension")
ap.add_argument("--ymin", type=float)
ap.add_argument("--ymax", type=float)
args = ap.parse_args()

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SERIES = ["#2a78d6", "#eb6834"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.labelsize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "text.color": INK, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": INK2, "axes.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "legend.frameon": False, "pdf.fonttype": 42, "savefig.bbox": "tight",
})


def read(folder):
    s = {}
    for p in glob.glob(os.path.join(folder, "summary_epoch*.json")):
        m = re.fullmatch(r"summary_epoch(\d+)\.json", os.path.basename(p))
        if m:
            with open(p, encoding="utf-8") as f:
                s[int(m.group(1))] = json.load(f)
    if not s:
        sys.exit(f"ERROR: no summary_epoch*.json in {folder}")
    e = sorted(s)
    last = s[e[-1]]
    species = sum(k["classes_with_test_images"] for k in last["kingdoms"].values())
    return e, [s[x]["top"]["top1"] for x in e], species, last["n_images"]


for ext in ("pdf", "png"):
    if os.path.exists(f"{args.out}.{ext}"):
        sys.exit(f"ERROR: exists already, not overwriting: {args.out}.{ext}")
all_x, all_y, all_sp, all_im = read(args.eval_dir)
w_x, w_y, w_sp, w_im = read(args.wang_eval_dir)

head = CFG["train"]["epochs_head"]
late = [y for x, y in zip(all_x + w_x, all_y + w_y) if x > head] or (all_y + w_y)
ymin = args.ymin if args.ymin is not None else 2 * math.floor(min(late) / 2) - 2
ymax = args.ymax if args.ymax is not None else min(100, 2 * math.ceil(max(late) / 2) + 2)

os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
fig, ax = plt.subplots(figsize=(6.0, 3.4))
ax.plot(all_x, all_y, color=SERIES[0], linewidth=1.0,
        label=f"Full test set ({all_sp:,} species, {all_im:,} images)")
ax.plot(w_x, w_y, color=SERIES[1], linewidth=1.0,
        label=f"Species shared with Wang et al. ({w_sp:,} species, {w_im:,} images)")
ax.set_xlabel("Epoch")
ax.set_ylabel("Top-1 test accuracy (%)")
ax.set_xlim(0, max(all_x + w_x))
ax.set_ylim(ymin, ymax)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1)
for ext in ("pdf", "png"):
    fig.savefig(f"{args.out}.{ext}", dpi=200 if ext == "png" else None)
print(f"written: {args.out}.pdf, {args.out}.png (y range {ymin:g}..{ymax:g})")
