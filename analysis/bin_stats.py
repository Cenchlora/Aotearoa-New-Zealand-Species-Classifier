#!/usr/bin/env python3
"""
bin_stats.py -- Table 2 of Wang et al. (2025) from split files (read-only).

Table 2: classes are put into bins by their number of TRAINING observations
(1-4, 5-9, 10-19, 20-49, 50+), and for each bin it gives
  number of species, mean observations per species, mean instances (images) per species.

Reads only the split lines (data/<folder>/<obs_id>-<photo_id>.<ext> <TAB> class_index);
no image is opened.
  images per class       = number of lines with that class index
  observations per class = number of distinct obs_ids with that class index
                           (counted per class, so the same observation under two merged
                            folders counts once; such cases are reported)

Arguments
  --split FILE    split file(s) that make up the set to count; give more than once to combine
                  (default: train_full.tsv of the split; e.g. --split train_full.tsv --split test.tsv for all data)
  --classes FILE  classes.tsv (default: the split's); adds the number of classes with no line in the split(s)
  --out FILE      optional TSV of the table (refuses to overwrite)
  --per-class FILE  optional TSV: class_index, label, n_obs, n_images, bin (refuses to overwrite)

Wang et al.'s values (Table 2, p. 2226) are printed alongside for comparison.
"""
import argparse
import collections
import csv
import os
import sys

import yaml

BINS = [(1, 4, "1 to 4"), (5, 9, "5 to 9"), (10, 19, "10 to 19"), (20, 49, "20 to 49"), (50, None, "50+")]
PAPER = {  # bin -> (species, mean obs, mean instances), Wang et al. Table 2
    "1 to 4": (7224, 1.53, 3.84), "5 to 9": (1806, 6.98, 17.28), "10 to 19": (1399, 14.04, 34.38),
    "20 to 49": (1563, 31.80, 71.56), "50+": (2999, 305.93, 565.65),
}

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--config", default="config.yaml")
ap.add_argument("--split", action="append")
ap.add_argument("--classes")
ap.add_argument("--out")
ap.add_argument("--per-class")
args = ap.parse_args()
with open(args.config) as f:
    cfg = yaml.safe_load(f)
SPL = os.path.join(cfg["work_dir"], cfg["split"]["out_dir"])
args.split = args.split or [os.path.join(SPL, "train_full.tsv")]
args.classes = args.classes or os.path.join(SPL, "classes.tsv")

for f in args.split + [args.classes]:
    if not os.path.isfile(f):
        sys.exit(f"ERROR: missing {f}")
for f in (args.out, args.per_class):
    if f and os.path.exists(f):
        sys.exit(f"ERROR: exists already, not overwriting: {f}")


def bin_of(n):
    for lo, hi, name in BINS:
        if n >= lo and (hi is None or n <= hi):
            return name
    return None


n_img = collections.Counter()
obs = collections.defaultdict(set)              # class -> obs ids
obs_folders = collections.defaultdict(set)      # (class, obs id) -> folders
bad = 0
for path in args.split:
    lines = 0
    with open(path, encoding="utf-8", errors="surrogateescape") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            try:
                p, i = line.rsplit("\t", 1)
                i = int(i)
                _, folder, fname = p.split("/", 2)
                o = fname.split("-", 1)[0]
            except ValueError:
                bad += 1
                continue
            lines += 1
            n_img[i] += 1
            obs[i].add(o)
            obs_folders[(i, o)].add(folder)
    print(f"{path}: {lines:,} lines")
if bad:
    print(f"WARNING: {bad:,} lines not of the form data/<folder>/<obs>-<photo>.<ext><TAB><index>; skipped")
multi = sum(1 for v in obs_folders.values() if len(v) > 1)
print(f"observations found under more than one folder of the same class (counted once): {multi:,}")

labels = {}
with open(args.classes, newline="", encoding="utf-8") as f:
    for r in csv.DictReader(f, delimiter="\t"):
        labels[int(r["index"])] = r["label"]
absent = set(labels) - set(n_img)
unknown = set(n_img) - set(labels)
print(f"classes.tsv: {len(labels):,} classes; with no line in the split(s): {len(absent):,}; "
      f"indices not in classes.tsv: {len(unknown):,}")

agg = {name: [0, 0, 0] for _, _, name in BINS}   # species, obs, images
for i in n_img:
    a = agg[bin_of(len(obs[i]))]
    a[0] += 1
    a[1] += len(obs[i])
    a[2] += n_img[i]

hdr = ["bin", "species", "mean_obs", "mean_images", "total_obs", "total_images",
       "paper_species", "paper_mean_obs", "paper_mean_images"]
rows = []
for _, _, name in BINS:
    s, o, im = agg[name]
    ps, po, pi = PAPER[name]
    rows.append([name, s, o / s if s else 0, im / s if s else 0, o, im, ps, po, pi])
tot = [sum(agg[n][k] for n in agg) for k in range(3)]

print()
print(f"{'bin':<10}{'species':>9}{'mean obs':>10}{'mean img':>10}{'total obs':>12}{'total img':>12}"
      f"   | Wang et al.: {'species':>7}{'mean obs':>10}{'mean img':>10}")
for r in rows:
    print(f"{r[0]:<10}{r[1]:>9,}{r[2]:>10.2f}{r[3]:>10.2f}{r[4]:>12,}{r[5]:>12,}"
          f"   |              {r[6]:>7,}{r[7]:>10.2f}{r[8]:>10.2f}")
print(f"{'total':<10}{tot[0]:>9,}{'':>10}{'':>10}{tot[1]:>12,}{tot[2]:>12,}"
      f"   |              {sum(v[0] for v in PAPER.values()):>7,}")

if args.out:
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(hdr)
        for r in rows:
            w.writerow([r[0], r[1], f"{r[2]:.2f}", f"{r[3]:.2f}", r[4], r[5], r[6], r[7], r[8]])
        w.writerow(["total", tot[0], "", "", tot[1], tot[2], sum(v[0] for v in PAPER.values()), "", ""])
    print(f"table: {args.out}")
if args.per_class:
    with open(args.per_class, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["class_index", "label", "n_obs", "n_images", "bin"])
        for i in sorted(n_img):
            w.writerow([i, labels.get(i, ""), len(obs[i]), n_img[i], bin_of(len(obs[i]))])
    print(f"per class: {args.per_class}")
