#!/usr/bin/env python3
"""
plot_top_species.py -- per-species precision and recall for the most observed species (default 20),
as a horizontal dot plot (+ CSV table), from the evaluation's per-image results.

  * "most observed" = distinct training observations per class in train_full.tsv (the count behind the
    frequency bins); ties broken by class index
  * checkpoint: highest overall top-1 among the evaluated checkpoints (same rule as plot_curves.py), or --epoch
  * names: scientific name + common name (iNaturalist preferred_common_name from the taxon CSV, looked up by the
    iNaturalist taxon IDs of the class's folders in the sanitation plan; empty if not found)
  * recall = correct / test images of the species; precision = correct / test images predicted as the species
    (top-1, from test_epoch<N>.csv)
Writes fig_top<K>_species_epoch<N>.{pdf,png,csv} into --out (an existing folder is fine; existing files are not
overwritten). Read-only on all inputs.
"""
import argparse
import csv
import glob
import json
import os
import re
import sys
from collections import defaultdict

import yaml

pre = argparse.ArgumentParser(add_help=False)
pre.add_argument("--config", default="config.yaml")
with open(pre.parse_known_args()[0].config) as f:
    CFG = yaml.safe_load(f)
W = CFG["work_dir"]
SPL = os.path.join(W, CFG["split"]["out_dir"])
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                             parents=[pre])
ap.add_argument("--eval-dir", default=os.path.join(W, CFG["evaluate"]["out_dir"]))
ap.add_argument("--train-list", default=os.path.join(SPL, "train_full.tsv"))
ap.add_argument("--classes", default=os.path.join(SPL, "classes.tsv"))
ap.add_argument("--plan", default=os.path.join(W, CFG["sanitise"]["plan"]))
ap.add_argument("--taxa", default=os.path.join(W, CFG["taxa"]["dir"], CFG["taxa"]["csv"]),
                help="taxon CSV with columns id, name, preferred_common_name")
ap.add_argument("--epoch", type=int, help="checkpoint to use (default: highest overall top-1)")
ap.add_argument("--top", type=int, default=20)
ap.add_argument("--out", default=os.path.join(W, CFG["analysis"]["out_dir"]))
args = ap.parse_args()

for p in (args.train_list, args.classes, args.plan, args.taxa):
    if not os.path.isfile(p):
        sys.exit(f"ERROR: missing {p}")

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SERIES = ["#2a78d6", "#eb6834"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.labelsize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "text.color": INK, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": INK2, "axes.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "pdf.fonttype": 42,
    "savefig.bbox": "tight",
})

# ---------------------------------------------------------------- checkpoint
summ = {}
for p in glob.glob(os.path.join(args.eval_dir, "summary_epoch*.json")):
    m = re.fullmatch(r"summary_epoch(\d+)\.json", os.path.basename(p))
    if m:
        with open(p, encoding="utf-8") as f:
            summ[int(m.group(1))] = json.load(f)["top"]["top1"]
if not summ:
    sys.exit(f"ERROR: no summaries in {args.eval_dir}")
if args.epoch is not None:
    if args.epoch not in summ:
        sys.exit(f"ERROR: epoch {args.epoch} not evaluated; evaluated: {sorted(summ)}")
    best = args.epoch
else:
    best = max(summ, key=lambda e: (summ[e], -e))
csv_path = os.path.join(args.eval_dir, f"test_epoch{best}.csv")
if not os.path.isfile(csv_path):
    sys.exit(f"ERROR: missing {csv_path}")
stem = f"fig_top{args.top}_species_epoch{best}"
outs = [os.path.join(args.out, f"{stem}.{x}") for x in ("pdf", "png", "csv")]
for o in outs:
    if os.path.exists(o):
        sys.exit(f"ERROR: exists already, not overwriting: {o}")
print(f"checkpoint: epoch {best} (overall top-1 {summ[best]:.2f}%), {csv_path}")

# ---------------------------------------------------------------- classes, observations, names
labels = {}
with open(args.classes, encoding="utf-8", newline="") as f:
    for r in csv.DictReader(f, delimiter="\t"):
        labels[int(r["index"])] = r["label"]
n_classes = len(labels)
obs = [set() for _ in range(n_classes)]
with open(args.train_list, encoding="utf-8") as f:
    for line in f:
        line = line.rstrip("\n")
        if line:
            rel, idx = line.split("\t")
            obs[int(idx)].add(os.path.basename(rel).split("-")[0])
n_obs = [len(s) for s in obs]
del obs
top = sorted(range(n_classes), key=lambda i: (-n_obs[i], i))[:args.top]

ids = defaultdict(list)  # final label -> taxon ids of its folders
with open(args.plan, encoding="utf-8", newline="") as f:
    for r in csv.DictReader(f, delimiter="\t"):
        if r["action"] in ("KEEP", "MERGE") and (r["taxon_id"] or "").strip():
            ids[r["final_label"]].append(r["taxon_id"].strip())
common = {}
with open(args.taxa, encoding="utf-8", newline="") as f:
    for r in csv.DictReader(f):
        if r.get("id") and r.get("preferred_common_name"):
            common.setdefault(r["id"].strip(), r["preferred_common_name"].strip())

# ---------------------------------------------------------------- precision / recall from the per-image CSV
want = set(top)
support = {i: 0 for i in top}
tp = {i: 0 for i in top}
predicted = {i: 0 for i in top}
n_img = correct_all = 0
with open(csv_path, encoding="utf-8") as f:
    next(f)
    for line in f:
        t, p, _ = line.split(",")
        t, p = int(t), int(p)
        n_img += 1
        correct_all += t == p
        if t in want:
            support[t] += 1
            tp[t] += t == p
        if p in want:
            predicted[p] += 1
overall = 100.0 * correct_all / n_img
print(f"{n_img:,} test images; overall top-1 from the CSV {overall:.2f}%")

rows = []
for i in top:
    cn = next((common[x] for x in ids.get(labels[i], []) if x in common), "")
    rec = 100.0 * tp[i] / support[i] if support[i] else float("nan")
    prec = 100.0 * tp[i] / predicted[i] if predicted[i] else float("nan")
    rows.append((i, labels[i], cn, n_obs[i], support[i], predicted[i], tp[i], rec, prec))
missing = [r[1] for r in rows if not r[2]]
if missing:
    print(f"no common name found for {len(missing)}: {missing}")

# ---------------------------------------------------------------- figure
os.makedirs(args.out, exist_ok=True)
n = len(rows)
fig, ax = plt.subplots(figsize=(6.0, 0.28 * n + 1.1))
ys = list(range(n))[::-1]  # most observed at the top
for y, r in zip(ys, rows):
    ax.plot([r[7], r[8]], [y, y], color=GRID, linewidth=1.5, zorder=1)
ax.scatter([r[7] for r in rows], ys, s=22, color=SERIES[0], zorder=3, label="recall", edgecolors="white",
           linewidths=0.6)
ax.scatter([r[8] for r in rows], ys, s=22, color=SERIES[1], zorder=3, label="precision", edgecolors="white",
           linewidths=0.6)
ax.axvline(overall, color=INK2, linewidth=0.8, linestyle=(0, (3, 2)), zorder=0)
ax.text(overall, n - 0.4, f" overall top-1 {overall:.1f}%", color=INK2, fontsize=7.5, va="bottom")


def name(r):
    sci = r[1]
    if re.fullmatch(r"[A-Za-z][A-Za-z .-]*", sci):  # italic via mathtext only for plain Latin names
        sci = "$\\it{" + sci.replace(" ", "~") + "}$"
    return sci + (f" ({r[2]})" if r[2] else "")


ax.set_yticks(ys, [name(r) for r in rows])
ax.tick_params(axis="y", length=0)
vals = [v for r in rows if r[4] for v in (r[7], r[8]) if v == v]
lo = min(vals) if vals else overall
ax.set_xlim(max(0, (int(min(lo, overall)) // 10) * 10 - 5), 100.5)
ax.set_ylim(-0.7, n - 0.2)
ax.set_xlabel("Recall and precision (%, top-1)")
ax.grid(axis="x", color=GRID, linewidth=0.6)
ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, borderaxespad=0.2)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(args.out, f"{stem}.{ext}"), dpi=200 if ext == "png" else None)
plt.close(fig)
with open(os.path.join(args.out, f"{stem}.csv"), "w", encoding="utf-8", newline="") as f:
    w = csv.writer(f)
    w.writerow(["rank", "class_index", "scientific_name", "common_name", "training_observations", "test_images",
                "predicted_as", "correct", "recall_pct", "precision_pct"])
    for k, r in enumerate(rows, 1):
        w.writerow([k, *r[:7], f"{r[7]:.2f}", f"{r[8]:.2f}"])
for k, r in enumerate(rows, 1):
    print(f"{k:>2} {r[1]} ({r[2]}): obs {r[3]:,}, test {r[4]:,}, recall {r[7]:.2f}, precision {r[8]:.2f}")
print(f"written: {', '.join(outs)}")
