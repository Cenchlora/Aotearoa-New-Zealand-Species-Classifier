#!/usr/bin/env python3
"""
07_check_splits.py -- read-only checks of the split written by 06_make_splits.py.

Reads the split folder (classes.tsv, train.tsv, val.tsv, test.tsv, train_full.tsv, excluded_files.tsv),
the sanitation plan and the manifest. Writes only the report (<split.out_dir>/check_report.txt).

Checks
  1. no observation in two splits, and no observation id in two classes
  2. the class index of every line = the classes.tsv index of the folder's plan label
  3. classes.tsv n_obs / n_images match the split files; train_full = train + val
  4. no file of excluded_files.tsv is in a split
  5. every manifest file of a KEEP/MERGE folder is either in exactly one split or in excluded_files.tsv
  6. plan classes (KEEP/MERGE labels) missing from classes.tsv, with the reason (all files excluded)
Exit code 0 if every check passes, 1 otherwise.
"""
import argparse
import collections
import csv
import os
import sys

import yaml

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--config", default="config.yaml")
args = ap.parse_args()
with open(args.config) as f:
    cfg = yaml.safe_load(f)
W = cfg["work_dir"]
D = os.path.join(W, cfg["split"]["out_dir"])
PLAN = os.path.join(W, cfg["sanitise"]["plan"])
MANIFEST = os.path.join(W, cfg["manifest"])
SRC_DIR = cfg["download"]["data_dir"].rstrip("/")
REPORT = os.path.join(D, "check_report.txt")
SPLITS = ("train", "val", "test")

for f in [os.path.join(D, n) for n in ("classes.tsv", "train.tsv", "val.tsv", "test.tsv", "train_full.tsv",
                                       "excluded_files.tsv")] + [PLAN, MANIFEST]:
    if not os.path.isfile(f):
        sys.exit(f"ERROR: missing {f}")

out, problems = [], []


def say(s=""):
    print(s, flush=True)
    out.append(s)


def parts(path):
    # data/<folder>/<obs>-<photo>.<ext>
    _, folder, fname = path.split("/", 2)
    return folder, fname.split("-", 1)[0]


def read_split(name):
    rows = []
    with open(os.path.join(D, name + ".tsv"), encoding="utf-8", errors="surrogateescape") as f:
        for line in f:
            p, i = line.rstrip("\n").rsplit("\t", 1)
            rows.append((p, int(i)))
    return rows


say("07_check_splits.py")
folder_label = {}
with open(PLAN, newline="", encoding="utf-8") as f:
    for r in csv.DictReader(f, delimiter="\t"):
        if r["action"] in ("KEEP", "MERGE"):
            folder_label[r["folder"]] = r["final_label"]
info = {}
with open(os.path.join(D, "classes.tsv"), newline="", encoding="utf-8") as f:
    for r in csv.DictReader(f, delimiter="\t"):
        info[r["label"]] = (int(r["index"]), int(r["n_obs"]), int(r["n_images"]))
excluded = {}
with open(os.path.join(D, "excluded_files.tsv"), newline="", encoding="utf-8", errors="surrogateescape") as f:
    for r in csv.DictReader(f, delimiter="\t"):
        excluded[r["path"]] = r["reason"]
lines = {s: read_split(s) for s in SPLITS + ("train_full",)}
for s in lines:
    say(f"  {s}.tsv: {len(lines[s]):,} lines")
say(f"  classes {len(info):,}; excluded files {len(excluded):,}")

# ---- 1-4
seen_split, seen_class, in_split = {}, {}, collections.Counter()
two_splits = two_classes = bad_index = in_excl = 0
cnt_img = collections.Counter()
cnt_obs = collections.defaultdict(set)
for s in SPLITS:
    for p, i in lines[s]:
        folder, o = parts(p)
        in_split[p] += 1
        if seen_split.setdefault(o, s) != s:
            two_splits += 1
        if seen_class.setdefault(o, i) != i:
            two_classes += 1
        lab = folder_label.get(folder)
        if lab is None or info.get(lab, (None,))[0] != i:
            bad_index += 1
        if p in excluded:
            in_excl += 1
        cnt_img[i] += 1
        cnt_obs[i].add(o)
bad_counts = sum(1 for lab, (i, no, ni) in info.items() if cnt_img[i] != ni or len(cnt_obs[i]) != no)
full_ok = sorted(lines["train_full"]) == sorted(lines["train"] + lines["val"])
say("\n=== structure ===")
say(f"observations in two splits: {two_splits}")
say(f"observation ids in two classes: {two_classes}")
say(f"lines whose class index != classes.tsv index of the folder's plan label: {bad_index}")
say(f"lines that are in excluded_files.tsv: {in_excl}")
say(f"classes.tsv rows whose n_obs / n_images differ from the files: {bad_counts}")
say(f"train_full = train + val: {'yes' if full_ok else 'NO'}")
for v, what in ((two_splits, "observations in two splits"), (two_classes, "observation ids in two classes"),
                (bad_index, "wrong class indices"), (in_excl, "excluded files in the split"),
                (bad_counts, "classes.tsv counts differ")):
    if v:
        problems.append(f"{v} {what}")
if not full_ok:
    problems.append("train_full is not train + val")

# ---- 5. completeness against the manifest
say("\n=== completeness ===")
missing = twice = 0
miss_examples = []
reason_by_label = collections.defaultdict(collections.Counter)
files_by_label = collections.Counter()
with open(MANIFEST, encoding="utf-8", errors="surrogateescape") as f:
    for line in f:
        p = line.rstrip("\n")
        sp = p.split("/")
        if len(sp) != 3 or sp[0] != SRC_DIR or sp[1] not in folder_label:
            continue
        lab = folder_label[sp[1]]
        files_by_label[lab] += 1
        if p in excluded:
            reason_by_label[lab][excluded[p]] += 1
        elif p.lower().endswith(".txt"):
            reason_by_label[lab][".txt file"] += 1
        elif in_split[p] == 0:
            missing += 1
            if len(miss_examples) < 10:
                miss_examples.append(p)
        elif in_split[p] > 1:
            twice += 1
say(f"manifest files of KEEP/MERGE folders: {sum(files_by_label.values()):,}")
say(f"neither in a split nor excluded: {missing}" + ("" if not miss_examples else "  e.g. " + "; ".join(miss_examples)))
say(f"in more than one split line: {twice}")
if missing:
    problems.append(f"{missing} manifest files neither in a split nor excluded")
if twice:
    problems.append(f"{twice} files listed more than once")

# ---- 6. plan classes missing from the split
say("\n=== plan classes missing from the split ===")
plan_labels = set(folder_label.values())
absent = sorted(plan_labels - set(info))
say(f"plan classes {len(plan_labels):,}; in classes.tsv {len(info):,}; missing {len(absent):,}")
unexplained = 0
for lab in absent:
    c = reason_by_label[lab]
    if sum(c.values()) != files_by_label[lab] or not files_by_label[lab]:
        unexplained += 1
    say(f"  {lab}: {files_by_label[lab]} files; " + ", ".join(f"{k} {v}" for k, v in sorted(c.items())))
say(f"missing classes not explained by excluded files: {unexplained}")
if unexplained:
    problems.append(f"{unexplained} missing classes not explained")
extra = sorted(set(info) - plan_labels)
if extra:
    problems.append(f"{len(extra)} classes in classes.tsv that are not plan labels")
    say(f"classes in classes.tsv that are not plan labels: {extra[:10]}")

say("\n" + ("RESULT: OK" if not problems else "RESULT: PROBLEMS\n  " + "\n  ".join(problems)))
with open(REPORT, "w", encoding="utf-8") as f:
    f.write("\n".join(out) + "\n")
print(f"report: {REPORT}")
sys.exit(1 if problems else 0)
