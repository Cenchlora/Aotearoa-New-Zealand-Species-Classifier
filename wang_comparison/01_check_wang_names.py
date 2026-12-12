#!/usr/bin/env python3
"""
01_check_wang_names.py -- for every class name of Wang et al. (2025) that has no exact match among this data
set's classes, ask iNaturalist whether the name is still valid or has been renamed, and whether a renamed taxon
is among the classes under its new name.

Inputs : Wang et al.'s species_14991_metadata.json (config wang.metadata_json; keys 0..N-1, scientific_name),
         the split's classes.tsv (label and folders)
Outputs: <wang.names_dir>/wang_name_status.tsv, plus a summary on screen
Cache  : <wang.names_dir>/inat_name_cache.json (resumable: re-running skips names already looked up;
         --refresh looks every name up again)

Name normalisation (also used by 02_match_wang_classes.py): " x " -> " × ", whitespace collapsed, lower case;
on this data set's side the class label and every folder name of the class count.
Read-only towards iNaturalist; about 1 request per second.

Statuses
  VALID_SAME_NAME           the name is an active iNaturalist taxon (so it is not among the classes)
  RENAMED                   the name is inactive (or a synonym) and has current name(s)
  INACTIVE_NO_REPLACEMENT   the name is inactive and has no current replacement
  NOT_FOUND                 no taxon of that name
In the TSV a RENAMED row is split into RENAMED_IN_CLASSES / RENAMED_NOT_IN_CLASSES.

    python wang_comparison/01_check_wang_names.py --config config.yaml
"""
import argparse
import collections
import csv
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request

import yaml

pre = argparse.ArgumentParser(add_help=False)
pre.add_argument("--config", default="config.yaml")
with open(pre.parse_known_args()[0].config) as f:
    CFG = yaml.safe_load(f)
W = CFG["work_dir"]
WCFG = CFG["wang"]
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                             parents=[pre])
ap.add_argument("--wang", default=WCFG.get("metadata_json") or "", help="species_14991_metadata.json")
ap.add_argument("--classes", default=os.path.join(W, CFG["split"]["out_dir"], "classes.tsv"))
ap.add_argument("--out-dir", default=os.path.join(W, WCFG["names_dir"]))
ap.add_argument("--refresh", action="store_true", help="look every name up again, ignoring the cache")
args = ap.parse_args()

if not args.wang:
    print("wang.metadata_json is not set; skipping the name check (nothing written)")
    sys.exit(0)
for p in (args.wang, args.classes):
    if not os.path.isfile(p):
        sys.exit(f"ERROR: missing {p}")
os.makedirs(args.out_dir, exist_ok=True)
CACHE = os.path.join(args.out_dir, "inat_name_cache.json")
OUT = os.path.join(args.out_dir, "wang_name_status.tsv")
API = "https://api.inaturalist.org/v1"
UA = {"User-Agent": "aotearoa-species-classifier/1.0"}


def norm(s):
    return re.sub(r"\s+", " ", re.sub(r"(?<=\s)x(?=\s)", "×", s)).strip().lower()


def get(url):
    for attempt in range(6):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                time.sleep(1.05)
                return json.load(r)
        except Exception as e:
            print(f"  API error ({e}); retry {attempt + 1}/6 in 30 s", flush=True)
            time.sleep(30)
    sys.exit("ERROR: iNaturalist API not reachable; re-run later (finished names are cached)")


def lookup(name):
    """-> dict(status, inat_id, inat_name, current_names)"""
    q = urllib.parse.quote(name)
    exact_active, exact_inactive, via_synonym = None, None, []
    for active in ("true", "false"):
        res = get(f"{API}/taxa?q={q}&is_active={active}&per_page=30")["results"]
        for t in res:
            if norm(t.get("name", "")) == norm(name):
                if t.get("is_active"):
                    exact_active = exact_active or t
                else:
                    exact_inactive = exact_inactive or t
            elif norm(t.get("matched_term", "")) == norm(name) and t.get("is_active"):
                via_synonym.append(t["name"])
        if exact_active:
            break
    if exact_active:
        return {"status": "VALID_SAME_NAME", "inat_id": exact_active["id"], "inat_name": exact_active["name"],
                "current_names": []}
    if exact_inactive:
        tid = exact_inactive["id"]
        full = get(f"{API}/taxa/{tid}")["results"]
        ids = (full[0].get("current_synonymous_taxon_ids") or []) if full else []
        names = []
        if ids:
            names = [t["name"] for t in get(f"{API}/taxa/" + ",".join(map(str, ids)))["results"]]
        return {"status": "RENAMED" if names else "INACTIVE_NO_REPLACEMENT", "inat_id": tid,
                "inat_name": exact_inactive["name"], "current_names": names}
    if via_synonym:
        return {"status": "RENAMED", "inat_id": "", "inat_name": "", "current_names": sorted(set(via_synonym))}
    return {"status": "NOT_FOUND", "inat_id": "", "inat_name": "", "current_names": []}


wang_raw = json.load(open(args.wang, encoding="utf-8"))
if sorted(int(k) for k in wang_raw) != list(range(len(wang_raw))):
    sys.exit("ERROR: Wang JSON keys are not 0..N-1")
wang_names = [wang_raw[str(i)]["scientific_name"] for i in range(len(wang_raw))]

ours = {}
with open(args.classes, encoding="utf-8", newline="") as f:
    for r in csv.DictReader(f, delimiter="\t"):
        for n in [r["label"]] + [x for x in r["folders"].split("|") if x]:
            ours[norm(n)] = r["label"]

names = list(dict.fromkeys(n for n in wang_names if norm(n) not in ours))  # unique, in Wang's order
print(f"Wang classes: {len(wang_names):,}; exact matches: {len(wang_names) - sum(norm(n) not in ours for n in wang_names):,}; "
      f"names to check: {len(names):,}", flush=True)

cache = {}
if os.path.exists(CACHE) and not args.refresh:
    cache = json.load(open(CACHE, encoding="utf-8"))
todo = [n for n in names if n not in cache]
print(f"{len(todo):,} still to look up (about {len(todo) * 1.5 / 60:.0f}+ min)", flush=True)
for i, n in enumerate(todo, 1):
    cache[n] = lookup(n)
    if i % 25 == 0 or i == len(todo):
        with open(CACHE + ".tmp", "w", encoding="utf-8") as f:
            json.dump(cache, f)
        os.replace(CACHE + ".tmp", CACHE)
        print(f"  {i:,}/{len(todo):,}", flush=True)

cat = collections.Counter()
with open(OUT + ".tmp", "w", encoding="utf-8") as f:
    f.write("wang_name\tstatus\tinat_id\tcurrent_names\tin_classes_as\n")
    for n in names:
        c = cache[n]
        hits = sorted({ours[norm(x)] for x in c["current_names"] if norm(x) in ours})
        st = c["status"]
        if st == "RENAMED":
            st = "RENAMED_IN_CLASSES" if hits else "RENAMED_NOT_IN_CLASSES"
        cat[st] += 1
        f.write(f"{n}\t{st}\t{c['inat_id']}\t{'|'.join(c['current_names'])}\t{'|'.join(hits)}\n")
os.replace(OUT + ".tmp", OUT)
print(f"\n{len(names):,} Wang names without an exact match:")
for k, v in cat.most_common():
    print(f"  {k:<24} {v:,}")
print(f"written: {OUT} (cache {CACHE})")
