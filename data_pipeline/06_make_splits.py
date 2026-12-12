#!/usr/bin/env python3
"""
06_make_splits.py -- seeded train / validation / test split BY OBSERVATION, built from the sanitation plan.

Reads
  sanitise plan    only KEEP and MERGE rows are used; DROP / EMPTY folders are left out
  manifest         the file list (paths like data/<folder>/<obs_id>-<photo_id>.<ext>)

Files left out before splitting (each counted in summary.txt and listed in excluded_files.tsv):
  * files that could not be resized (<logs_dir>/resize_failures_*.log)
  * observations found in more than one class (all of their files)
  * GIFs, except in classes where GIFs make up at least split.gif_min_share of the images
  * paths listed in the optional split.exclude_lists files

Rule per class (n = number of observations in the class, after merging), nested on Wang et al.'s rule:
  test  = ceil(n/10) observations if n >= 2, else 0     <- the Wang et al. repo rule (instance_ids[::10])
  r     = n - test
  val   = ceil(r/10) if r >= 2, else 0                  <- same rule again, applied to what is left
  train = the rest
So train_full = train + val is Wang et al.'s two-way training set, and test is their held-out set.
All photos of one observation always go to the same split.

Reproducible: classes, observations and files are sorted before shuffling, and every class gets its own
random generator seeded from (split.seed, class label), so adding or removing one class doesn't change the others.

Writes (into split.out_dir)
  classes.tsv    index, label, n_obs, n_images, source folders  (index = alphabetical order of labels)
  train.tsv, val.tsv, test.tsv   relative_path <TAB> class_index   (paths as in the manifest)
  train_full.tsv                 train + val
  excluded_files.tsv             relative_path <TAB> reason
  summary.txt    counts per split and per frequency group
For the resized images use the same files: replace the leading "data/" with "data_512/" and the extension
with ".png". Nothing in the image folders is moved, copied or changed.
"""
import argparse
import collections
import csv
import glob
import hashlib
import math
import os
import random
import sys

import yaml

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--config", default="config.yaml")
args = ap.parse_args()
with open(args.config) as f:
    cfg = yaml.safe_load(f)
W = cfg["work_dir"]
spc = cfg["split"]
PLAN = os.path.join(W, cfg["sanitise"]["plan"])
MANIFEST = os.path.join(W, cfg["manifest"])
SRC_DIR = cfg["download"]["data_dir"]
OUT_DIR = os.path.join(W, spc["out_dir"])
SEED = int(spc["seed"])
GIF_MIN_SHARE = float(spc["gif_min_share"])
CFG_DIR = os.path.dirname(os.path.abspath(args.config))
EXTRA = [os.path.join(CFG_DIR, p) for p in (spc.get("exclude_lists") or [])]
RESIZE_LOGS = sorted(glob.glob(os.path.join(W, cfg["logs_dir"], "resize_failures_*.log")))

for f in [PLAN, MANIFEST] + EXTRA:
    if not os.path.isfile(f):
        sys.exit(f"ERROR: '{f}' not found")

# ---- plan: folder -> final label, for KEEP / MERGE only
folder_label, counts = {}, collections.Counter()
with open(PLAN, newline="", encoding="utf-8") as f:
    for r in csv.DictReader(f, delimiter="\t"):
        counts[r["action"]] += 1
        if r["action"] in ("KEEP", "MERGE"):
            folder_label[r["folder"]] = r["final_label"]
if counts.get("FLAG"):
    sys.exit(f"ERROR: the plan still has {counts['FLAG']} FLAG rows")
print("plan actions: " + ", ".join(f"{k} {v:,}" for k, v in sorted(counts.items())))

# ---- exclusion lists
excluded = {}                                     # path -> reason
for log in RESIZE_LOGS:
    with open(log, encoding="utf-8", errors="surrogateescape") as f:
        for l in f:
            if l.strip():
                excluded.setdefault(l.rstrip("\n").split("\t", 1)[0], "could not be resized")
for ex in EXTRA:
    with open(ex, encoding="utf-8", errors="surrogateescape") as f:
        for l in f:
            if l.strip() and not l.startswith("#"):
                excluded.setdefault(l.rstrip("\n"), f"listed in {os.path.basename(ex)}")
print(f"resize failure logs: {len(RESIZE_LOGS)}; extra exclusion lists: {len(EXTRA)}")

# ---- manifest: label -> obs_id -> [paths]
prefix = SRC_DIR.rstrip("/") + "/"
by_class = collections.defaultdict(lambda: collections.defaultdict(list))
skipped = collections.Counter()
with open(MANIFEST, encoding="utf-8", errors="surrogateescape") as f:
    for line in f:
        p = line.rstrip("\n")
        if not p.startswith(prefix):
            skipped["outside data folder"] += 1
            continue
        parts = p[len(prefix):].split("/")
        if len(parts) != 2:
            skipped["unexpected depth"] += 1
            continue
        folder, fname = parts
        if folder not in folder_label:
            skipped["folder not KEEP/MERGE"] += 1
            continue
        if p in excluded:
            skipped[excluded[p]] += 1
            continue
        if fname.lower().endswith(".txt"):
            skipped[".txt file"] += 1
            continue
        obs = fname.split("-", 1)[0]
        by_class[folder_label[folder]][obs].append(p)

# ---- observations in more than one class: leave out every copy
obs_classes = collections.defaultdict(set)
for lab, d in by_class.items():
    for o in d:
        obs_classes[o].add(lab)
dup_obs = {o: labs for o, labs in obs_classes.items() if len(labs) > 1}
for o, labs in sorted(dup_obs.items()):
    for lab in labs:
        for p in by_class[lab].pop(o):
            excluded[p] = "observation in more than one class"
            skipped["observation in more than one class"] += 1

# ---- GIFs: kept only in classes where they are at least GIF_MIN_SHARE of the images
gif_kept_classes = []
for lab in sorted(by_class):
    files = [p for ps in by_class[lab].values() for p in ps]
    gifs = [p for p in files if p.lower().endswith(".gif")]
    if not gifs:
        continue
    if len(gifs) >= GIF_MIN_SHARE * len(files):
        gif_kept_classes.append(f"{lab} ({len(gifs)} of {len(files)})")
        continue
    gif_set = set(gifs)
    for o in list(by_class[lab]):
        keep = [p for p in by_class[lab][o] if p not in gif_set]
        for p in by_class[lab][o]:
            if p in gif_set:
                excluded[p] = "GIF"
                skipped["GIF"] += 1
        if keep:
            by_class[lab][o] = keep
        else:
            del by_class[lab][o]
for lab in [l for l in by_class if not by_class[l]]:
    del by_class[lab]
print("manifest lines left out: " + (", ".join(f"{k} {v:,}" for k, v in skipped.items()) or "none"))

# ---- split
labels = sorted(by_class)
index = {lab: i for i, lab in enumerate(labels)}
splits = {"train": [], "val": [], "test": []}
group_stats = collections.defaultdict(lambda: collections.Counter())
cls_rows = []


def group(n):
    return "1" if n == 1 else "2" if n == 2 else "3-9" if n < 10 else "10-99" if n < 100 else "100+"


for lab in labels:
    obs_ids = sorted(by_class[lab])
    n = len(obs_ids)
    seed = int(hashlib.sha256(f"{SEED}|{lab}".encode()).hexdigest()[:16], 16)
    random.Random(seed).shuffle(obs_ids)
    n_test = math.ceil(n / 10) if n >= 2 else 0
    r = n - n_test
    n_val = math.ceil(r / 10) if r >= 2 else 0
    parts = {"test": obs_ids[:n_test], "val": obs_ids[n_test:n_test + n_val], "train": obs_ids[n_test + n_val:]}
    g = group(n)
    group_stats[g]["classes"] += 1
    group_stats[g]["with_val"] += n_val > 0
    group_stats[g]["with_test"] += n_test > 0
    for s, ids in parts.items():
        for o in ids:
            for p in sorted(by_class[lab][o]):
                splits[s].append((p, index[lab]))
                group_stats[g][s + "_img"] += 1
            group_stats[g][s + "_obs"] += 1
    folders = sorted(fo for fo, l in folder_label.items() if l == lab)
    cls_rows.append((index[lab], lab, n, sum(len(v) for v in by_class[lab].values()), "|".join(folders)))

# ---- sanity: no observation in two splits
seen = {}
for s, items in splits.items():
    for p, _ in items:
        key = p.rsplit("/", 1)[1].split("-", 1)[0]
        if seen.setdefault(key, s) != s:
            sys.exit(f"BUG: observation {key} in both {seen[key]} and {s}")

# ---- write
os.makedirs(OUT_DIR, exist_ok=True)


def write(name, lines):
    path = os.path.join(OUT_DIR, name)
    with open(path + ".tmp", "w", encoding="utf-8", errors="surrogateescape") as f:
        f.writelines(lines)
    os.replace(path + ".tmp", path)


write("classes.tsv", ["index\tlabel\tn_obs\tn_images\tfolders\n"] + ["\t".join(map(str, row)) + "\n" for row in cls_rows])
splits_out = dict(splits, train_full=splits["train"] + splits["val"])
for s, items in splits_out.items():
    write(f"{s}.tsv", [f"{p}\t{i}\n" for p, i in sorted(items)])
write("excluded_files.tsv", ["path\treason\n"] + [f"{p}\t{why}\n" for p, why in sorted(excluded.items())])

lines = [f"plan {PLAN} | manifest {MANIFEST} | seed {SEED} | rule: test ceil(n/10), val ceil(r/10)",
         f"classes {len(labels):,}", "",
         "left out: " + (", ".join(f"{k} {v:,}" for k, v in skipped.items()) or "none")]
if dup_obs:
    lines.append("observations in more than one class: " +
                 "; ".join(f"{o} ({', '.join(sorted(l))})" for o, l in sorted(dup_obs.items())))
if gif_kept_classes:
    lines.append(f"GIFs kept (at least {GIF_MIN_SHARE:.0%} of the class's images): " + "; ".join(gif_kept_classes))
lines.append("")
tot_img = sum(len(v) for v in splits.values())
for s in ("train", "val", "test"):
    o = sum(group_stats[g][s + "_obs"] for g in group_stats)
    lines.append(f"{s:<10} {len(splits[s]):>10,} images ({len(splits[s]) / tot_img:6.2%})  {o:>10,} observations")
o = sum(group_stats[g]["train_obs"] + group_stats[g]["val_obs"] for g in group_stats)
lines.append(f"{'train_full':<10} {len(splits['train']) + len(splits['val']):>10,} images "
             f"({(len(splits['train']) + len(splits['val'])) / tot_img:6.2%})  {o:>10,} observations  (= train + val)")
lines += ["", f"{'obs/class':<10}{'classes':>9}{'train img':>12}{'val img':>10}{'test img':>10}{'with val':>10}{'with test':>11}"]
for g in ["1", "2", "3-9", "10-99", "100+"]:
    st = group_stats[g]
    if st["classes"]:
        lines.append(f"{g:<10}{st['classes']:>9,}{st['train_img']:>12,}{st['val_img']:>10,}{st['test_img']:>10,}"
                     f"{st['with_val']:>10,}{st['with_test']:>11,}")
txt = "\n".join(lines)
write("summary.txt", [txt + "\n"])
print("\n" + txt + f"\n\nWritten to {OUT_DIR}/")
