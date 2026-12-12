#!/usr/bin/env python3
"""
plot_curves.py -- figures in the style of Wang et al. (2025), model S: Figs 1a, 1b, 4a, 5a-5d, 6,
from the evaluation summaries (summary_epoch<N>.json) and the training run's TensorBoard event files.

  * 1a top-1..5 vs epoch; 1b training loss (raw train/loss, every 100 steps, x = step / steps per epoch) + test
    loss per checkpoint; 4a top-1 per frequency bin; 5a top-1 per kingdom; 5b kingdom confusion matrix;
    5c/5d class-average precision/recall per kingdom; 6 abstention (confidence, margin, entropy)
  * all evaluated checkpoints found in the evaluation folder (re-run to redraw when more exist)
  * "best epoch" (5b, 6) = highest overall top-1 among the evaluated checkpoints (ties: earliest); this selects on
    the test set, so say so in the caption
  * steps per epoch (for 1b) are computed from the training run's run_config_*.json (images, GPUs, per-GPU batch,
    gradient accumulation); --steps-per-epoch overrides
  * vector PDF per panel (+ PNG preview), sized for an A4 page
Also writes the plotted numbers as CSV next to each figure. Read-only on inputs; refuses to write into an existing
output folder (default: <work_dir>/<analysis.out_dir>/curves_<date>_<time>).
"""
import argparse
import csv
import glob
import json
import math
import os
import re
import sys
import time

import yaml

SIZES = {"s": 256, "m": 96, "l": 48}  # per-GPU batch of each model size (as training)

pre = argparse.ArgumentParser(add_help=False)
pre.add_argument("--config", default="config.yaml")
with open(pre.parse_known_args()[0].config) as f:
    CFG = yaml.safe_load(f)
W = CFG["work_dir"]
TRAIN_DIR = os.path.join(W, CFG["train"]["out_dir"])
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                             parents=[pre])
ap.add_argument("--eval-dir", default=os.path.join(W, CFG["evaluate"]["out_dir"]))
ap.add_argument("--tb-dir", default=os.path.join(TRAIN_DIR, "tensorboard"))
ap.add_argument("--steps-per-epoch", type=int, default=0, help="0 = from the training run's run_config_*.json")
ap.add_argument("--out", default=os.path.join(W, CFG["analysis"]["out_dir"], time.strftime("curves_%Y%m%d_%H%M")),
                help="new folder for the figures")
ap.add_argument("--width", type=float, default=6.0, help="figure width in inches")
ap.add_argument("--height", type=float, default=3.4, help="figure height in inches")
args = ap.parse_args()

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# palette: categorical order validated for colour-vision deficiency; colour plus legend encodes the series
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
LW = 1.0  # thin solid lines, no markers: every fluctuation stays visible
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
BLUES = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
BIN_NAMES = ["1-4", "5-9", "10-19", "20-49", "50+"]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.labelsize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "text.color": INK, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": INK2, "axes.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "legend.frameon": False, "pdf.fonttype": 42, "savefig.bbox": "tight",
    "lines.linewidth": 1.0,
})

if os.path.exists(args.out):
    sys.exit(f"ERROR: {args.out} exists already; not overwriting (choose a new --out)")


def steps_per_epoch():
    if args.steps_per_epoch:
        return args.steps_per_epoch
    cfgs = sorted(glob.glob(os.path.join(TRAIN_DIR, "run_config_*.json")))
    if not cfgs:
        sys.exit(f"ERROR: no run_config_*.json in {TRAIN_DIR}; give --steps-per-epoch")
    rc = json.load(open(cfgs[-1], encoding="utf-8"))
    per_rank = math.ceil(rc["n_images"] / rc["gpus"])               # DistributedSampler pads to equal shares
    micro = math.ceil(per_rank / SIZES[rc["model_size"]])
    spe = math.ceil(micro / rc["accumulation"])
    print(f"steps per epoch {spe:,} (from {cfgs[-1]}: {rc['n_images']:,} images, {rc['gpus']} GPUs, "
          f"accumulation {rc['accumulation']})")
    return spe


# ---------------------------------------------------------------- inputs
summ = {}
for p in glob.glob(os.path.join(args.eval_dir, "summary_epoch*.json")):
    m = re.fullmatch(r"summary_epoch(\d+)\.json", os.path.basename(p))
    if m:
        with open(p, encoding="utf-8") as f:
            summ[int(m.group(1))] = json.load(f)
if not summ:
    sys.exit(f"ERROR: no summary_epoch*.json in {args.eval_dir}")
E = sorted(summ)
best = max(E, key=lambda e: (summ[e]["top"]["top1"], -e))
sb = summ[best]
kingdoms = sb["kingdom_order"]
print(f"summaries: {len(E)} checkpoints, epochs {E[0]}..{E[-1]}; best overall top-1: epoch {best} "
      f"({sb['top']['top1']:.2f}%)")

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator  # noqa: E402
ea = EventAccumulator(args.tb_dir, size_guidance={"scalars": 0})
ea.Reload()
if "train/loss" not in ea.Tags()["scalars"]:
    sys.exit(f"ERROR: no train/loss tag in {args.tb_dir}")
SPE = steps_per_epoch()
tl = ea.Scalars("train/loss")
tl_x = np.array([s.step for s in tl], dtype=float) / SPE
tl_y = np.array([s.value for s in tl], dtype=float)
print(f"train/loss: {len(tl):,} points, steps {tl[0].step}..{tl[-1].step} (epochs {tl_x[0]:.2f}..{tl_x[-1]:.2f})")

os.makedirs(args.out)
written = []


def save(fig, name, header, rows):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(args.out, f"{name}.{ext}"), dpi=200 if ext == "png" else None)
    plt.close(fig)
    with open(os.path.join(args.out, f"{name}.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    written.append(name)


def new(ylabel, xlabel="Epoch"):
    fig, ax = plt.subplots(figsize=(args.width, args.height))
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    return fig, ax


def lines(ax, x, series, labels):
    for i, (y, lab) in enumerate(zip(series, labels)):
        ax.plot(x, y, color=SERIES[i % len(SERIES)], linewidth=LW, label=lab)
    ax.set_xlim(min(x), max(x))


def legend_below(ax, ncol, title=None):
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=ncol, title=title, title_fontsize=8)


def val(v):
    return float("nan") if v is None else float(v)


# ---------------------------------------------------------------- 1a top-k
fig, ax = new("Top-k test accuracy (%)")
ys = [[summ[e]["top"][f"top{k}"] for e in E] for k in range(1, 6)]
lines(ax, E, ys, [f"top-{k}" for k in range(1, 6)])
legend_below(ax, 5)
save(fig, "fig1a_topk_accuracy", ["epoch"] + [f"top{k}" for k in range(1, 6)],
     [[e] + [y[i] for y in ys] for i, e in enumerate(E)])

# ---------------------------------------------------------------- 1b loss
fig, ax = new("Loss (cross-entropy)")
ax.plot(tl_x, tl_y, color=SERIES[0], linewidth=0.5, alpha=0.6, label="training (every 100 steps)")
ax.plot(E, [summ[e]["loss"] for e in E], color=SERIES[1], linewidth=LW, label="test (per checkpoint)")
ax.set_xlim(0, max(max(E), float(tl_x[-1])))
ax.set_ylim(bottom=0)
ax.legend(loc="upper right")
rows = [["train", f"{x:.4f}", f"{y:.6f}"] for x, y in zip(tl_x, tl_y)] + \
       [["test", e, f"{summ[e]['loss']:.6f}"] for e in E]
save(fig, "fig1b_loss", ["series", "epoch", "loss"], rows)

# ---------------------------------------------------------------- 4a bins
fig, ax = new("Top-1 test accuracy (%)")
ys = [[val(summ[e]["bins"][b]["top1"]) for e in E] for b in BIN_NAMES]
lines(ax, E, ys, [f"{b.replace('-', '–')} obs." for b in BIN_NAMES])
ax.set_ylim(0, 100)
legend_below(ax, 5, "Training observations per species")
save(fig, "fig4a_bins", ["epoch"] + BIN_NAMES, [[e] + [y[i] for y in ys] for i, e in enumerate(E)])


# ---------------------------------------------------------------- 5a, 5c, 5d kingdoms
def kplot(name, key, ylabel, ylim):
    fig, ax = new(ylabel)
    ys = [[val(summ[e]["kingdoms"][k][key]) for e in E] for k in kingdoms]
    lines(ax, E, ys, kingdoms)
    ax.set_ylim(*ylim)
    legend_below(ax, 6)
    save(fig, name, ["epoch"] + kingdoms, [[e] + [y[i] for y in ys] for i, e in enumerate(E)])


kplot("fig5a_kingdom_top1", "top1", "Top-1 test accuracy (%)", (0, 100))
kplot("fig5c_kingdom_precision", "class_avg_precision", "Class-average precision", (0, 1))
kplot("fig5d_kingdom_recall", "class_avg_recall", "Class-average recall", (0, 1))

# ---------------------------------------------------------------- 5b confusion (best epoch)
cm = np.array(sb["kingdom_confusion"], dtype=float)
row = cm.sum(1, keepdims=True)
pct = np.divide(100 * cm, row, out=np.zeros_like(cm), where=row > 0)
n = len(kingdoms)
fig, ax = plt.subplots(figsize=(args.width * 0.8, args.width * 0.7))
ax.grid(False)
cmap = matplotlib.colors.LinearSegmentedColormap.from_list("blues", BLUES)
im = ax.imshow(np.log10(1 + pct), cmap=cmap, vmin=0, vmax=math.log10(101))
for i in range(n):
    for j in range(n):
        txt = f"{pct[i, j]:.1f}" if pct[i, j] >= 0.05 else ("0" if cm[i, j] == 0 else "<0.1")
        ax.text(j, i, txt, ha="center", va="center", fontsize=7.5,
                color="#ffffff" if pct[i, j] >= 30 else INK)
ax.set_xticks(range(n), kingdoms, rotation=30, ha="right")
ax.set_yticks(range(n), [f"{k} ({int(row[i, 0]):,})" for i, k in enumerate(kingdoms)])
ax.set_xlabel("Predicted kingdom")
ax.set_ylabel("True kingdom (test images)")
for s in ax.spines.values():
    s.set_visible(False)
cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
ticks = [0, 1, 10, 100]
cb.set_ticks([math.log10(1 + t) for t in ticks], labels=[f"{t}%" for t in ticks])
cb.set_label("Share of the true kingdom's test images (log scale)")
cb.outline.set_visible(False)
save(fig, f"fig5b_kingdom_confusion_epoch{best}", ["true\\predicted"] + kingdoms,
     [[k] + [int(v) for v in cm[i]] for i, k in enumerate(kingdoms)])

# ---------------------------------------------------------------- 6 abstention (best epoch)
fig, ax = new("Top-1 accuracy on accepted images (%)", xlabel="Accepted test images (%)")
rows = []
for i, (meth, lab) in enumerate([("confidence", "confidence"), ("margin", "margin"), ("entropy", "entropy")]):
    pts = [(r["acceptance_pct"], r["top1_on_accepted"], r["threshold"]) for r in sb["abstention"][meth]
           if r["accepted"]]
    ax.plot([p[0] for p in pts], [p[1] for p in pts], color=SERIES[i], linewidth=LW, label=lab)
    rows += [[meth, p[2], f"{p[0]:.4f}", f"{p[1]:.4f}"] for p in pts]
ax.set_xlim(0, 100)
ax.legend(loc="lower left", title="Abstention score", title_fontsize=8)
save(fig, f"fig6_abstention_epoch{best}", ["score", "threshold", "accepted_pct", "top1_on_accepted_pct"], rows)

print(f"written to {args.out}: " + ", ".join(written) + " (each as .pdf, .png, .csv)")
