#!/usr/bin/env python3
"""
wang_gbif_rebuild.py -- reconstruct per-species counts of Wang et al.'s (2025) RESEARCH-GRADE data from their GBIF
download.

Input: the Darwin Core Archive zip of GBIF download 0002035-230828120925497 (DOI 10.15468/dl.6f7wzs; config
wang.gbif_zip), read in place with zipfile (nothing is extracted). Uses occurrence.txt (gbifID,
verbatimScientificName) and multimedia.txt (gbifID, format, identifier).

Follows the authors' code:
  * class = verbatimScientificName of the occurrence (download_res_grade.py names the class folder after it)
  * one image per multimedia.txt row, skipped if download_res_grade.py would skip it: neither the identifier
    nor "<...>.<format subtype>" ends in '.' or a torchvision 0.15 image extension
  * held-out split (split.py): for n >= 2 observations, ceil(n/10) go to test, the rest to training;
    n = 1 stays in training
  * training-observation counts per class are therefore exact (they don't depend on the random draw)
  * training IMAGES depend on which observations went to test; the authors' draw can't be recovered, so the split
    is SIMULATED: per class, observation ids sorted, shuffled with random.Random(seed derived from --seed and the
    class name), test = every 10th from the first (split.py's [::10]). One plausible assignment, not theirs.

NOT covered (state this with any figure): the captive/cultivated export (1,282 of their classes came only from it),
their sanitation (renames / merges), and images whose download failed for them.

Writes into <wang.analysis_dir> (created if missing; refuses to overwrite any output):
  wang_rg_per_class.tsv  class_index, label, n_obs (= training obs), n_images (= simulated training images), bin,
                         n_obs_all, n_images_all      -> works with analysis/plot_long_tail.py --per-class
  wang_rg_bins.tsv       same columns as analysis/bin_stats.py --out (bin table + Table 2 values)
                         -> works with analysis/plot_bin_pies.py
  wang_rg_summary.txt    the console summary

    python wang_comparison/wang_gbif_rebuild.py --config config.yaml
"""
import argparse
import collections
import csv
import hashlib
import io
import math
import os
import random
import sys
import zipfile

import yaml

IMG_EXTENSIONS = (".jpg", ".jpeg", ".png", ".ppm", ".bmp", ".pgm", ".tif", ".tiff", ".webp")  # torchvision 0.15
BINS = [(1, 4, "1 to 4"), (5, 9, "5 to 9"), (10, 19, "10 to 19"), (20, 49, "20 to 49"), (50, None, "50+")]
PAPER = {"1 to 4": (7224, 1.53, 3.84), "5 to 9": (1806, 6.98, 17.28), "10 to 19": (1399, 14.04, 34.38),
         "20 to 49": (1563, 31.80, 71.56), "50+": (2999, 305.93, 565.65)}

pre = argparse.ArgumentParser(add_help=False)
pre.add_argument("--config", default="config.yaml")
with open(pre.parse_known_args()[0].config) as f:
    CFG = yaml.safe_load(f)
WCFG = CFG["wang"]
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                             parents=[pre])
ap.add_argument("--zip", default=WCFG.get("gbif_zip") or "", help="GBIF download zip (DwC-A)")
ap.add_argument("--out-dir", default=os.path.join(CFG["work_dir"], WCFG["analysis_dir"]))
ap.add_argument("--seed", type=int, default=0, help="for the simulated split")
args = ap.parse_args()

if not args.zip:
    print("wang.gbif_zip is not set; skipping the GBIF reconstruction (nothing written)")
    sys.exit(0)
OUTS = {k: os.path.join(args.out_dir, k) for k in ("wang_rg_per_class.tsv", "wang_rg_bins.tsv", "wang_rg_summary.txt")}
if not os.path.isfile(args.zip):
    sys.exit(f"ERROR: missing {args.zip}")
for p in OUTS.values():
    if os.path.exists(p):
        sys.exit(f"ERROR: exists already, not overwriting: {p}")
os.makedirs(args.out_dir, exist_ok=True)

lines = []


def say(s=""):
    print(s, flush=True)
    lines.append(s)


def rows(zf, name, wanted):
    """Yield dicts with the wanted columns of a tab-separated DwC-A file (no quoting, as GBIF writes it)."""
    with zf.open(name) as raw:
        f = io.TextIOWrapper(raw, encoding="utf-8", newline="")
        r = csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
        head = next(r)
        missing = [w for w in wanted if w not in head]
        if missing:
            sys.exit(f"ERROR: {name} has no column(s) {missing}")
        idx = [head.index(w) for w in wanted]
        n_bad = 0
        for rec in r:
            if len(rec) != len(head):
                n_bad += 1
                continue
            yield {w: rec[i] for w, i in zip(wanted, idx)}
        say(f"{name}: rows with a wrong number of fields (skipped): {n_bad:,}")


def bin_of(n):
    for lo, hi, name in BINS:
        if n >= lo and (hi is None or n <= hi):
            return name


say(f"wang_gbif_rebuild.py  zip {args.zip}  seed {args.seed}")
with zipfile.ZipFile(args.zip) as zf:
    names = zf.namelist()
    for need in ("occurrence.txt", "multimedia.txt"):
        if need not in names:
            sys.exit(f"ERROR: {need} not in the zip (has: {names[:10]})")

    name_of = {}
    empty_name = 0
    for d in rows(zf, "occurrence.txt", ["gbifID", "verbatimScientificName"]):
        nm = d["verbatimScientificName"]
        if nm == "":
            empty_name += 1
            nm = "nan"   # pandas reads an empty cell as NaN; the authors' folder would be 'res_grade/nan'
        name_of[d["gbifID"]] = nm
    say(f"occurrence.txt: {len(name_of):,} occurrences; empty verbatimScientificName: {empty_name:,}")

    imgs = collections.Counter()      # gbifID -> image rows kept
    n_media = n_skipped = n_orphan = 0
    for d in rows(zf, "multimedia.txt", ["gbifID", "format", "identifier"]):
        n_media += 1
        fake_name = "x." + (d["format"] or "nan").split("/")[-1]
        if not (d["identifier"].lower().endswith((".",) + IMG_EXTENSIONS)
                or fake_name.lower().endswith((".",) + IMG_EXTENSIONS)):
            n_skipped += 1
            continue
        if d["gbifID"] not in name_of:
            n_orphan += 1
            continue
        imgs[d["gbifID"]] += 1
    say(f"multimedia.txt: {n_media:,} rows; skipped by the authors' extension check: {n_skipped:,}; "
        f"gbifID not in occurrence.txt: {n_orphan:,}; kept: {sum(imgs.values()):,}")

# observations with at least one kept image, per class
by_class = collections.defaultdict(list)
no_img = 0
for gid, nm in name_of.items():
    if imgs[gid]:
        by_class[nm].append(gid)
    else:
        no_img += 1
say(f"occurrences without a kept image (no folder content for the authors): {no_img:,}")

labels = sorted(by_class)
rows_out = []
for ci, lab in enumerate(labels):
    obs = sorted(by_class[lab], key=lambda g: (len(g), g))
    n = len(obs)
    seed = int(hashlib.sha256(f"{args.seed}|{lab}".encode()).hexdigest()[:16], 16)
    random.Random(seed).shuffle(obs)
    test = set(obs[::10]) if n > 1 else set()
    train = [g for g in obs if g not in test]
    n_img_all = sum(imgs[g] for g in obs)
    n_img_train = sum(imgs[g] for g in train)
    assert len(train) == (n - math.ceil(n / 10) if n > 1 else 1)
    rows_out.append((ci, lab, len(train), n_img_train, bin_of(len(train)), n, n_img_all))

with open(OUTS["wang_rg_per_class.tsv"], "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f, delimiter="\t")
    w.writerow(["class_index", "label", "n_obs", "n_images", "bin", "n_obs_all", "n_images_all"])
    w.writerows(rows_out)

agg = {name: [0, 0, 0] for _, _, name in BINS}
for _, _, o, im, b, _, _ in rows_out:
    agg[b][0] += 1
    agg[b][1] += o
    agg[b][2] += im
tot = [sum(v[k] for v in agg.values()) for k in range(3)]

say(f"\nclasses (distinct verbatimScientificName with images): {len(labels):,}")
say(f"all observations {sum(r[5] for r in rows_out):,}, all images {sum(r[6] for r in rows_out):,}; "
    f"training observations {tot[1]:,} (exact), training images {tot[2]:,} (simulated split)")
say("\nresearch-grade part only, before sanitation; bins by training observations; images = simulated split")
say(f"{'bin':<10}{'species':>9}{'mean obs':>10}{'mean img':>10}{'total obs':>12}{'total img':>12}"
    f"   | Table 2: {'species':>7}{'mean obs':>10}{'mean img':>10}")
with open(OUTS["wang_rg_bins.tsv"], "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f, delimiter="\t")
    w.writerow(["bin", "species", "mean_obs", "mean_images", "total_obs", "total_images",
                "paper_species", "paper_mean_obs", "paper_mean_images"])
    for _, _, name in BINS:
        s, o, im = agg[name]
        ps, po, pi = PAPER[name]
        mo, mi = (o / s, im / s) if s else (0, 0)
        w.writerow([name, s, f"{mo:.2f}", f"{mi:.2f}", o, im, ps, po, pi])
        say(f"{name:<10}{s:>9,}{mo:>10.2f}{mi:>10.2f}{o:>12,}{im:>12,}   |          {ps:>7,}{po:>10.2f}{pi:>10.2f}")
    w.writerow(["total", tot[0], "", "", tot[1], tot[2], sum(v[0] for v in PAPER.values()), "", ""])
say(f"{'total':<10}{tot[0]:>9,}{'':>20}{tot[1]:>12,}{tot[2]:>12,}   |          "
    f"{sum(v[0] for v in PAPER.values()):>7,}")
say("(Wang et al.'s training set: 1,010,473 observations, 1,915,282 images, incl. the captive/cultivated part)")

with open(OUTS["wang_rg_summary.txt"], "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
for p in OUTS.values():
    print(f"written: {p}")
