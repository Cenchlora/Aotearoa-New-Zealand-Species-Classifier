#!/usr/bin/env python3
"""
wang_bins_estimate.py -- ESTIMATE which of Wang et al.'s (2025) 14,991 classes fall into which Table 2 bin.

Their per-class training-observation counts were not released, so this rebuilds them from:
  * their GBIF download (config wang.gbif_zip; zip read in place): occurrence.txt (gbifID, verbatimScientificName)
    and multimedia.txt (gbifID, format, identifier) -- the research-grade part, as in wang_gbif_rebuild.py
    (class folder = verbatimScientificName; image rows skipped exactly like download_res_grade.py);
  * their sanitation list refined_instructions.txt (config wang.instructions), applied like
    perform_sanitise_instructions.py:
      D,<name>                 dropped
      K,<name>                 kept as <name>
      R,<target>,<source>      <source> renamed to <target>
      M,<target>,<s1>,<s2>,... sources merged into <target>
    any other line (e.g. a remaining "FLAG ...") is ignored by their script, so it is ignored here too (counted);
  * their final class list species_14991_metadata.json (config wang.metadata_json; keys 0..14990,
    scientific_name, kingdom).

Per final class: research-grade observations n (with at least one kept image) -> training observations
n - ceil(n/10) for n >= 2, 1 for n = 1 (split.py) -> bin. Training observations do not depend on their random
draw, so they are exact FOR THE RESEARCH-GRADE PART.

Known limits (state them with any result):
  * their captive/cultivated export (39,740 images, 3,768 classes) is not available: classes that got captive
    observations may really be in a higher bin than estimated here;
  * classes with no research-grade observation (expected: the ~1,282 captive-only classes) get bin "unknown";
  * downloads that failed for them are not known.

Writes into <wang.analysis_dir> (created if missing; refuses to overwrite):
  wang_est_per_class.tsv  wang_key, scientific_name, kingdom, rg_obs_all, rg_images_all, train_obs_est, bin_est,
                          sources (raw names merged into the class)
  wang_est_bins.tsv       bin table (bins with an estimate only) + Table 2 columns
                          -> works with analysis/plot_bin_pies.py
                          (mean_images uses ALL research-grade images x training share, a rough figure)
  wang_est_summary.txt    console summary

    python wang_comparison/wang_bins_estimate.py --config config.yaml
"""
import argparse
import collections
import csv
import io
import json
import math
import os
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
ap.add_argument("--zip", default=WCFG.get("gbif_zip") or "")
ap.add_argument("--instructions", default=WCFG.get("instructions") or "", help="refined_instructions.txt")
ap.add_argument("--wang-json", default=WCFG.get("metadata_json") or "", help="species_14991_metadata.json")
ap.add_argument("--out-dir", default=os.path.join(CFG["work_dir"], WCFG["analysis_dir"]))
args = ap.parse_args()

unset = [k for k, v in (("wang.gbif_zip", args.zip), ("wang.instructions", args.instructions),
                        ("wang.metadata_json", args.wang_json)) if not v]
if unset:
    print(f"{', '.join(unset)} not set; skipping the bin estimate (nothing written)")
    sys.exit(0)
OUTS = {k: os.path.join(args.out_dir, k) for k in ("wang_est_per_class.tsv", "wang_est_bins.tsv", "wang_est_summary.txt")}
for f in (args.zip, args.instructions, args.wang_json):
    if not os.path.isfile(f):
        sys.exit(f"ERROR: missing {f}")
for p in OUTS.values():
    if os.path.exists(p):
        sys.exit(f"ERROR: exists already, not overwriting: {p}")
os.makedirs(args.out_dir, exist_ok=True)

lines = []


def say(s=""):
    print(s, flush=True)
    lines.append(s)


def rows(zf, name, wanted):
    with zf.open(name) as raw:
        r = csv.reader(io.TextIOWrapper(raw, encoding="utf-8", newline=""), delimiter="\t", quoting=csv.QUOTE_NONE)
        head = next(r)
        missing = [w for w in wanted if w not in head]
        if missing:
            sys.exit(f"ERROR: {name} has no column(s) {missing}")
        idx = [head.index(w) for w in wanted]
        bad = 0
        for rec in r:
            if len(rec) != len(head):
                bad += 1
                continue
            yield [rec[i] for i in idx]
        say(f"{name}: rows with a wrong number of fields (skipped): {bad:,}")


def bin_of(n):
    for lo, hi, name in BINS:
        if n >= lo and (hi is None or n <= hi):
            return name


say("wang_bins_estimate.py")
# ---- research-grade observations and images per raw name (as wang_gbif_rebuild.py)
with zipfile.ZipFile(args.zip) as zf:
    name_of = {}
    for gid, nm in rows(zf, "occurrence.txt", ["gbifID", "verbatimScientificName"]):
        name_of[gid] = nm if nm != "" else "nan"
    imgs = collections.Counter()
    for gid, fmt, ident in rows(zf, "multimedia.txt", ["gbifID", "format", "identifier"]):
        fake = "x." + (fmt or "nan").split("/")[-1]
        if not (ident.lower().endswith((".",) + IMG_EXTENSIONS) or fake.lower().endswith((".",) + IMG_EXTENSIONS)):
            continue
        if gid in name_of:
            imgs[gid] += 1
raw_obs = collections.Counter()
raw_img = collections.Counter()
for gid, nm in name_of.items():
    if imgs[gid]:
        raw_obs[nm] += 1
        raw_img[nm] += imgs[gid]
say(f"raw research-grade names with images: {len(raw_obs):,}; observations {sum(raw_obs.values()):,}; "
    f"images {sum(raw_img.values()):,}")

# ---- sanitation (perform_sanitise_instructions.py)
sources = collections.defaultdict(list)    # final name -> raw names
kind = collections.Counter()
dropped = set()
with open(args.instructions, encoding="utf-8") as f:
    for line in f.read().split("\n"):
        if "," not in line:
            continue
        p = line.split(",")
        if p[0] == "D":
            dropped.add(p[1])
        elif p[0] == "K":
            sources[p[1]].append(p[1])
        elif p[0] == "R":
            sources[p[1]].append(p[2])
        elif p[0] == "M":
            sources[p[1]].extend(p[2:])
        else:
            kind["ignored (" + p[0][:12] + ")"] += 1
            continue
        kind[p[0]] += 1
say("instructions: " + ", ".join(f"{k} {v:,}" for k, v in sorted(kind.items())))
used = {s for v in sources.values() for s in v}
say(f"final classes in instructions: {len(sources):,}; raw RG names used {len(used & set(raw_obs)):,}, "
    f"dropped {len(dropped & set(raw_obs)):,} ({sum(raw_obs[n] for n in dropped):,} obs), "
    f"in no instruction {len(set(raw_obs) - used - dropped):,} "
    f"({sum(raw_obs[n] for n in set(raw_obs) - used - dropped):,} obs)")

# ---- final class list
wang = json.load(open(args.wang_json, encoding="utf-8"))
keys = sorted(wang, key=int)
out_rows = []
status = collections.Counter()
for k in keys:
    e = wang[k]
    nm = e.get("scientific_name", "")
    srcs = sources.get(nm, [])
    n = sum(raw_obs[s] for s in srcs)
    im = sum(raw_img[s] for s in srcs)
    if not srcs:
        st = "NOT_IN_INSTRUCTIONS"
    elif n == 0:
        st = "NO_RESEARCH_GRADE_DATA"
    else:
        st = "OK"
    status[st] += 1
    tr = (n - math.ceil(n / 10) if n > 1 else n) if n else 0
    out_rows.append([k, nm, e.get("kingdom") or "", n, im, tr, bin_of(tr) if tr else "unknown", "|".join(srcs)])
say(f"Wang classes {len(keys):,}: " + ", ".join(f"{k} {v:,}" for k, v in status.most_common()))
not_in_json = set(sources) - {r[1] for r in out_rows}
say(f"final classes in the instructions but not in the JSON: {len(not_in_json):,}")

with open(OUTS["wang_est_per_class.tsv"], "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f, delimiter="\t")
    w.writerow(["wang_key", "scientific_name", "kingdom", "rg_obs_all", "rg_images_all", "train_obs_est", "bin_est",
                "sources"])
    w.writerows(out_rows)

agg = {b: [0, 0, 0.0] for _, _, b in BINS}
unknown = 0
for r in out_rows:
    if r[6] == "unknown":
        unknown += 1
        continue
    a = agg[r[6]]
    a[0] += 1
    a[1] += r[5]
    a[2] += r[4] * (r[5] / r[3])
say("\nestimated bins (research-grade part, their sanitation applied; bins by training observations)")
say(f"{'bin':<10}{'species':>9}{'mean obs':>10}   | Table 2: {'species':>7}{'mean obs':>10}")
with open(OUTS["wang_est_bins.tsv"], "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f, delimiter="\t")
    w.writerow(["bin", "species", "mean_obs", "mean_images", "total_obs", "total_images",
                "paper_species", "paper_mean_obs", "paper_mean_images"])
    for _, _, b in BINS:
        s, o, im = agg[b]
        ps, po, pi = PAPER[b]
        w.writerow([b, s, f"{o / s:.2f}" if s else "0", f"{im / s:.2f}" if s else "0", o, round(im), ps, po, pi])
        say(f"{b:<10}{s:>9,}{(o / s if s else 0):>10.2f}   |          {ps:>7,}{po:>10.2f}")
say(f"{'unknown':<10}{unknown:>9,}   (no research-grade data: captive-only or not matched)")
say(f"{'total':<10}{len(out_rows):>9,}   |          {sum(v[0] for v in PAPER.values()):>7,}")
with open(OUTS["wang_est_summary.txt"], "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
for p in OUTS.values():
    print(f"written: {p}")
