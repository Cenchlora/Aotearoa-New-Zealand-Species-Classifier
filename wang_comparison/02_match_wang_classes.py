#!/usr/bin/env python3
"""
02_match_wang_classes.py -- match Wang et al.'s (2025) classes to this data set's classes (classes.tsv).
Read-only on all inputs; writes only into a NEW output folder (refuses to run if it exists).

  * Wang et al.'s list: species_14991_metadata.json (keys 0..N-1; scientific_name, kingdom)
  * match 1, EXACT: normalised name equal to a class's label or to any name in its `folders` column.
    Normalisation as 01_check_wang_names.py: " x " -> " × ", collapse whitespace, lower case.
  * match 2, RENAME: for Wang names with no exact match, the iNaturalist lookups of 01_check_wang_names.py
    (<wang.names_dir>/inat_name_cache.json; no API calls here); if the status is RENAMED, each current name is
    matched like EXACT.
  * Wang names matched neither way are listed with a reason (the looked-up status, or NOT_CHECKED if the name is
    not in the cache, i.e. 01_check_wang_names.py has not been run on this class list).
  * many-to-one cases (one Wang name -> several classes; several Wang names -> one class) are counted and listed;
    nothing is dropped.
  * kingdom mismatches (Wang's kingdom vs the plan's kingdom of the matched class) are flagged and kept.
  * also counted: matched classes with test images and test images in matched classes (test.tsv).

Outputs in <wang.match_dir>
  wang_to_classes.tsv   one row per Wang class: match type, reason if unmatched, class indices/labels/kingdoms, flags
  matched_classes.tsv   one row per matched class (the class set of evaluate_wang.py; also read by
                        export/make_labels.py): class_index, label, kingdom, wang_indices, wang_names, match_types,
                        n_test_images, flags
  many_to_one.tsv       the many-to-one cases, both directions
  summary.txt           the console summary, plus md5 of each input

    python wang_comparison/02_match_wang_classes.py --config config.yaml
"""
import argparse
import collections
import csv
import hashlib
import json
import os
import re
import sys

import yaml

pre = argparse.ArgumentParser(add_help=False)
pre.add_argument("--config", default="config.yaml")
with open(pre.parse_known_args()[0].config) as f:
    CFG = yaml.safe_load(f)
W = CFG["work_dir"]
WCFG = CFG["wang"]
SPL = os.path.join(W, CFG["split"]["out_dir"])
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                             parents=[pre])
ap.add_argument("--wang", default=WCFG.get("metadata_json") or "", help="species_14991_metadata.json")
ap.add_argument("--classes", default=os.path.join(SPL, "classes.tsv"))
ap.add_argument("--cache", default=os.path.join(W, WCFG["names_dir"], "inat_name_cache.json"))
ap.add_argument("--plan", default=os.path.join(W, CFG["sanitise"]["plan"]))
ap.add_argument("--test-list", default=os.path.join(SPL, "test.tsv"))
ap.add_argument("--out", default=os.path.join(W, WCFG["match_dir"]))
args = ap.parse_args()


def norm(s):
    return re.sub(r"\s+", " ", re.sub(r"(?<=\s)x(?=\s)", "×", s)).strip().lower()


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


if not args.wang:
    print("wang.metadata_json is not set; skipping the class matching (nothing written)")
    sys.exit(0)
if os.path.exists(args.out):
    sys.exit(f"ERROR: {args.out} already exists; nothing written (choose another --out or move it)")
for p in (args.wang, args.classes, args.plan, args.test_list):
    if not os.path.isfile(p):
        sys.exit(f"ERROR: input not found: {p}; nothing written")
if not os.path.isfile(args.cache):
    print(f"WARNING: {args.cache} not found (run 01_check_wang_names.py first); only exact matches are possible")

lines = []


def say(s=""):
    print(s, flush=True)
    lines.append(s)


# ---------------------------------------------------------------- inputs
wang_raw = json.load(open(args.wang, encoding="utf-8"))
if sorted(int(k) for k in wang_raw) != list(range(len(wang_raw))):
    sys.exit("ERROR: Wang JSON keys are not 0..N-1")
wang = [(i, wang_raw[str(i)]["scientific_name"], (wang_raw[str(i)].get("kingdom") or "").strip() or "Unknown")
        for i in range(len(wang_raw))]

classes = []  # (index, label, folders)
with open(args.classes, encoding="utf-8", newline="") as f:
    for r in csv.DictReader(f, delimiter="\t"):
        classes.append((int(r["index"]), r["label"], [x for x in r["folders"].split("|") if x]))
if [c[0] for c in classes] != list(range(len(classes))):
    sys.exit(f"ERROR: {args.classes} does not have indices 0..{len(classes) - 1} in order")
n_classes = len(classes)

ours = collections.defaultdict(set)  # normalised name -> class indices
for idx, label, folders in classes:
    for n in [label] + folders:
        ours[norm(n)].add(idx)
shared_names = {n: s for n, s in ours.items() if len(s) > 1}

king_of_label, conflicts = {}, 0
with open(args.plan, encoding="utf-8", newline="") as f:
    for r in csv.DictReader(f, delimiter="\t"):
        if r["action"] in ("KEEP", "MERGE"):
            k = (r["kingdom"] or "").strip() or "Unknown"
            conflicts += king_of_label.setdefault(r["final_label"], k) != k
missing = [label for _, label, _ in classes if label not in king_of_label]
if missing or conflicts:
    sys.exit(f"ERROR: {len(missing)} classes without a kingdom (e.g. {missing[:3]}), {conflicts} conflicts in plan")
our_king = [king_of_label[label] for _, label, _ in classes]

cache = json.load(open(args.cache, encoding="utf-8")) if os.path.isfile(args.cache) else {}
cache_norm = {norm(k): v for k, v in cache.items()}

test_n = [0] * n_classes
n_test = 0
with open(args.test_list, encoding="utf-8") as f:
    for line in f:
        line = line.rstrip("\n")
        if line:
            test_n[int(line.split("\t")[1])] += 1
            n_test += 1

# ---------------------------------------------------------------- matching
rows = []  # per Wang class
wang_norm_count = collections.Counter(norm(n) for _, n, _ in wang)
for i, name, king in wang:
    key = norm(name)
    hits, mtype, reason, via = set(), "NONE", "", ""
    if key in ours:
        hits, mtype = set(ours[key]), "EXACT"
    else:
        c = cache.get(name) or cache_norm.get(key)
        if c is None:
            reason = "NOT_CHECKED"
        elif c.get("status") == "RENAMED":
            for cur in c.get("current_names") or []:
                if norm(cur) in ours:
                    hits |= ours[norm(cur)]
            if hits:
                mtype, via = "RENAME", "|".join(c.get("current_names") or [])
            else:
                reason = "RENAMED_NOT_IN_CLASSES"
        else:
            reason = c.get("status") or "UNKNOWN_STATUS"
            if reason == "VALID_SAME_NAME":
                reason = "VALID_NAME_NOT_IN_CLASSES"
    rows.append({"wang_index": i, "wang_name": name, "wang_kingdom": king, "match_type": mtype,
                 "unmatched_reason": reason, "rename_to": via, "hits": sorted(hits), "flags": []})

by_class = collections.defaultdict(list)  # class index -> Wang rows
for r in rows:
    for h in r["hits"]:
        by_class[h].append(r)
for r in rows:
    if len(r["hits"]) > 1:
        r["flags"].append("ONE_WANG_TO_MANY")
    if r["hits"] and r["wang_kingdom"] not in {our_king[h] for h in r["hits"]}:
        r["flags"].append("KINGDOM_MISMATCH")
    if any(len(by_class[h]) > 1 for h in r["hits"]):
        r["flags"].append("MANY_WANG_TO_ONE")
    if wang_norm_count[norm(r["wang_name"])] > 1:
        r["flags"].append("DUPLICATE_WANG_NAME")

# ---------------------------------------------------------------- outputs
os.makedirs(args.out)
with open(os.path.join(args.out, "wang_to_classes.tsv"), "w", encoding="utf-8") as f:
    f.write("wang_index\twang_name\twang_kingdom\tmatch_type\tunmatched_reason\trename_to\tclass_indices\t"
            "class_labels\tclass_kingdoms\tflags\n")
    for r in rows:
        f.write("\t".join([str(r["wang_index"]), r["wang_name"], r["wang_kingdom"], r["match_type"],
                           r["unmatched_reason"], r["rename_to"], "|".join(map(str, r["hits"])),
                           "|".join(classes[h][1] for h in r["hits"]), "|".join(our_king[h] for h in r["hits"]),
                           "|".join(r["flags"])]) + "\n")

matched = sorted(by_class)
with open(os.path.join(args.out, "matched_classes.tsv"), "w", encoding="utf-8") as f:
    f.write("class_index\tlabel\tkingdom\twang_indices\twang_names\tmatch_types\tn_test_images\tflags\n")
    for h in matched:
        ws = by_class[h]
        fl = sorted({x for w in ws for x in w["flags"]})
        f.write("\t".join([str(h), classes[h][1], our_king[h], "|".join(str(w["wang_index"]) for w in ws),
                           "|".join(w["wang_name"] for w in ws), "|".join(sorted({w["match_type"] for w in ws})),
                           str(test_n[h]), "|".join(fl)]) + "\n")

with open(os.path.join(args.out, "many_to_one.tsv"), "w", encoding="utf-8") as f:
    f.write("direction\twang_indices\twang_names\tmatch_types\tclass_indices\tclass_labels\n")
    for r in rows:
        if len(r["hits"]) > 1:
            f.write("\t".join(["ONE_WANG_TO_MANY", str(r["wang_index"]), r["wang_name"], r["match_type"],
                               "|".join(map(str, r["hits"])), "|".join(classes[h][1] for h in r["hits"])]) + "\n")
    for h in matched:
        ws = by_class[h]
        if len(ws) > 1:
            f.write("\t".join(["MANY_WANG_TO_ONE", "|".join(str(w["wang_index"]) for w in ws),
                               "|".join(w["wang_name"] for w in ws), "|".join(w["match_type"] for w in ws),
                               str(h), classes[h][1]]) + "\n")

# ---------------------------------------------------------------- summary
mt = collections.Counter(r["match_type"] for r in rows)
reasons = collections.Counter(r["unmatched_reason"] for r in rows if r["match_type"] == "NONE")
flags = collections.Counter(x for r in rows for x in r["flags"])
say(f"Wang classes: {len(rows):,} (distinct normalised names {len(wang_norm_count):,})")
say(f"classes: {n_classes:,}; normalised names shared by >1 class: {len(shared_names):,}")
say(f"match types: EXACT {mt['EXACT']:,}, RENAME {mt['RENAME']:,}, NONE {mt['NONE']:,}")
say("unmatched reasons: " + (", ".join(f"{k} {v:,}" for k, v in reasons.most_common()) or "none"))
say("flags (Wang rows): " + (", ".join(f"{k} {v:,}" for k, v in flags.most_common()) or "none"))
n_m2o = sum(1 for h in matched if len(by_class[h]) > 1)
say(f"many-to-one: ONE_WANG_TO_MANY {sum(1 for r in rows if len(r['hits']) > 1):,} Wang rows; "
    f"MANY_WANG_TO_ONE {n_m2o:,} classes")
with_test = [h for h in matched if test_n[h] > 0]
img = sum(test_n[h] for h in matched)
say(f"matched classes: {len(matched):,} ({len(with_test):,} with test images); "
    f"test images in them: {img:,} of {n_test:,} ({100.0 * img / max(n_test, 1):.2f}%)")
kc = collections.Counter(our_king[h] for h in matched)
ki = collections.Counter()
for h in matched:
    ki[our_king[h]] += test_n[h]
say("matched classes / test images per kingdom (plan): "
    + ", ".join(f"{k} {kc[k]:,} / {ki[k]:,}" for k in sorted(kc)))
for flag in ("KINGDOM_MISMATCH", "ONE_WANG_TO_MANY", "MANY_WANG_TO_ONE", "DUPLICATE_WANG_NAME"):
    ex = [r for r in rows if flag in r["flags"]][:10]
    if ex:
        say(f"examples {flag}:")
        for r in ex:
            say(f"  {r['wang_index']} {r['wang_name']} ({r['wang_kingdom']}, {r['match_type']}) -> "
                + "; ".join(f"{h} {classes[h][1]} ({our_king[h]})" for h in r["hits"]))
say("inputs:")
for p in (args.wang, args.classes, args.cache, args.plan, args.test_list):
    if os.path.isfile(p):
        say(f"  {md5(p)}  {p}")
say(f"written: {args.out}/ (wang_to_classes.tsv, matched_classes.tsv, many_to_one.tsv, summary.txt)")
with open(os.path.join(args.out, "summary.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
