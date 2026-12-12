#!/usr/bin/env python3
"""
make_labels.py -- label file for the app: one row per model output (index = ONNX output number = metadata key),
built from the class list and the sanitation plan. Read-only on all inputs; refuses to overwrite the output.

Columns: index, scientific_name, kingdom, inat_taxon_ids, merged_names, wang_keys
  - scientific_name  = classes.tsv `label`
  - kingdom          = the plan's kingdom (KEEP/MERGE rows, final_label), as in training/evaluation
  - inat_taxon_ids   = the plan's taxon_id of every folder in the class (KEEP/MERGE rows), pipe-separated
  - merged_names     = folder names of the class other than its label (pipe-separated; usually empty)
  - wang_keys        = key(s) of the same species in Wang et al.'s app metadata (species_14991_metadata.json),
                       from the Wang comparison (<wang.match_dir>/matched_classes.tsv); the column is empty when
                       that comparison has not been run
A class without a numeric taxon ID gets an empty cell and is listed in the output (the file is still written).
Stops (nothing written) if: indices are not 0..N-1 in order, a class has no or conflicting kingdoms, or the plan's
folders for a class differ from classes.tsv's `folders`.

    python export/make_labels.py --config config.yaml
"""
import argparse
import csv
import hashlib
import os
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
ap.add_argument("--classes", default=f"{SPL}/classes.tsv")
ap.add_argument("--plan", default=os.path.join(W, CFG["sanitise"]["plan"]))
ap.add_argument("--wang", default=os.path.join(W, CFG["wang"]["match_dir"], "matched_classes.tsv"),
                help="optional: output of the Wang comparison")
ap.add_argument("--out", default=os.path.join(W, CFG["export"]["out_dir"], "labels.tsv"))
args = ap.parse_args()


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


if os.path.exists(args.out):
    sys.exit(f"ERROR: exists already, not overwriting: {args.out}")
for p in (args.classes, args.plan):
    if not os.path.isfile(p):
        sys.exit(f"ERROR: input not found: {p}; nothing written")
use_wang = os.path.isfile(args.wang)
if not use_wang:
    print(f"note: {args.wang} not found (Wang comparison not run); the wang_keys column stays empty")

classes = []
with open(args.classes, encoding="utf-8", newline="") as f:
    for r in csv.DictReader(f, delimiter="\t"):
        classes.append((int(r["index"]), r["label"], [x for x in r["folders"].split("|") if x]))
if [c[0] for c in classes] != list(range(len(classes))):
    sys.exit(f"ERROR: {args.classes} indices are not 0..{len(classes) - 1} in order; nothing written")

kingdoms = defaultdict(set)
folders_of = defaultdict(list)       # final_label -> [(folder, taxon_id)]
with open(args.plan, encoding="utf-8", newline="") as f:
    for r in csv.DictReader(f, delimiter="\t"):
        if r["action"] in ("KEEP", "MERGE"):
            kingdoms[r["final_label"]].add((r["kingdom"] or "").strip() or "Unknown")
            folders_of[r["final_label"]].append((r["folder"], (r["taxon_id"] or "").strip()))

wang = {}
if use_wang:
    with open(args.wang, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            wang[int(r["class_index"])] = r["wang_indices"]
    bad_wang = [k for k in wang if not 0 <= k < len(classes)]
    if bad_wang:
        sys.exit(f"ERROR: {args.wang} has class_index values outside 0..{len(classes) - 1}: {bad_wang[:5]}")

errors, missing_ids, out_rows = [], [], []
n_multi = n_merged = 0
for idx, label, folders in classes:
    ks = kingdoms.get(label, set())
    if len(ks) != 1:
        errors.append(f"{idx} {label}: kingdoms {sorted(ks) or 'none'}")
        continue
    plan_folders = folders_of[label]
    if sorted(x for x, _ in plan_folders) != sorted(folders):
        errors.append(f"{idx} {label}: plan folders {sorted(x for x, _ in plan_folders)} != classes.tsv {sorted(folders)}")
        continue
    ids, bad = [], []
    for folder, tid in sorted(plan_folders):
        if tid.isdigit():
            if tid not in ids:
                ids.append(tid)
        else:
            bad.append(f"{folder}={tid!r}")
    if bad or not ids:
        missing_ids.append(f"{idx} {label}: " + (", ".join(bad) if bad else "no taxon_id"))
    n_multi += len(ids) > 1
    merged = [x for x in folders if x != label]
    n_merged += bool(merged)
    out_rows.append([str(idx), label, next(iter(ks)), "|".join(ids), "|".join(merged), wang.get(idx, "")])

if errors:
    print(f"ERROR: {len(errors)} classes with problems; nothing written. First 20:")
    for e in errors[:20]:
        print("  " + e)
    sys.exit(1)

os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
tmp = args.out + ".tmp"
with open(tmp, "w", encoding="utf-8", newline="") as f:
    f.write("index\tscientific_name\tkingdom\tinat_taxon_ids\tmerged_names\twang_keys\n")
    for row in out_rows:
        f.write("\t".join(row) + "\n")
os.replace(tmp, args.out)

kc = defaultdict(int)
for row in out_rows:
    kc[row[2]] += 1
print(f"classes: {len(out_rows):,} (index 0..{len(out_rows) - 1}, same order as {args.classes})")
print(f"with >= 1 taxon ID: {len(out_rows) - len(missing_ids):,}; with several IDs: {n_multi:,}; "
      f"classes with merged names: {n_merged:,}; with Wang keys: {sum(1 for r in out_rows if r[5]):,}")
print("classes per kingdom: " + ", ".join(f"{k} {v:,}" for k, v in sorted(kc.items())))
print(f"classes without a usable taxon ID (cell left empty): {len(missing_ids):,}")
for m in missing_ids:
    print("  " + m)
print("inputs:")
for p in (args.classes, args.plan) + ((args.wang,) if use_wang else ()):
    print(f"  {md5(p)}  {p}")
print(f"written: {args.out} (md5 {md5(args.out)})")
