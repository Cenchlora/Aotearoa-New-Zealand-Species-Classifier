#!/usr/bin/env python3
"""
04_sanitise_taxa.py -- decide, for every species folder in the data folder, whether it becomes a training class.

Wang et al. had to sanitise because their labels were raw GBIF names: genus-level IDs, subspecies,
varieties and hybrids all arrived as separate folders. Here the labels come from the iNaturalist taxon list
(02_taxon_collected_data.csv), so most of that work is already done. What is left, decided automatically:

  * DROP    viruses and any other kingdom listed in sanitise.drop_kingdoms
  * DROP    taxa whose rank is neither species nor hybrid (e.g. complex)
  * RELABEL taxa that are inactive on iNaturalist get the name of their single current replacement;
            taxa whose iNaturalist name has changed get the current name. An inactive taxon without exactly
            one active replacement is dropped.
  * KEEP    informal names of undescribed species ("Cortinarius sp. 'tag'", "Woodworthia 'southern alps'"):
            they are separate iNaturalist taxa
  * MERGE   two or more folders that end up with the same label (e.g. "x" and "×" spellings of a hybrid,
            or a relabelled taxon whose current name is another class)
  * KEEP    everything else; hybrid names are normalised "A x B" -> "A × B" (as Wang did)
  * DROP    classes below sanitise.min_images / sanitise.min_obs (off by default)
Decisions can be changed by hand in the overrides file (folder, action, final_label, reason).

Nothing is moved or copied. The output is a plan file (sanitise_plan.tsv); the split step reads it and uses
only KEEP/MERGE rows. Because the originals stay untouched, the same plan works for the original and the
resized images.

The iNaturalist answers are cached (sanitise.cache), so a re-run does not ask again.
"""
import argparse
import collections
import csv
import json
import os
import re
import sys
import time
import urllib.request

import yaml

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--config", default="config.yaml")
args = ap.parse_args()
with open(args.config) as f:
    cfg = yaml.safe_load(f)
sc = cfg["sanitise"]
W = cfg["work_dir"]
TAXA = os.path.join(W, cfg["taxa"]["dir"], cfg["taxa"]["csv"])
MANIFEST = os.path.join(W, cfg["manifest"])
SRC_DIR = cfg["download"]["data_dir"]
OUT = os.path.join(W, sc["plan"])
CACHE = os.path.join(W, sc["cache"])
# the overrides file belongs to the code, so its path is relative to the config file
OVERRIDES = os.path.join(os.path.dirname(os.path.abspath(args.config)), sc["overrides"]) if sc.get("overrides") else None
HYBRIDS = sc.get("hybrids", "keep")
if HYBRIDS not in ("keep", "drop"):
    sys.exit("ERROR: sanitise.hybrids must be 'keep' or 'drop'")
MIN_IMAGES = int(sc.get("min_images", 0))
MIN_OBS = int(sc.get("min_obs", 0))

# ---------- 1. taxon list ----------
if not os.path.isfile(TAXA):
    sys.exit(f"ERROR: taxon CSV '{TAXA}' not found")
taxa = {}                                   # name -> list of rows (more than one = homonym)
with open(TAXA, newline="", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        taxa.setdefault(r["name"], []).append(r)
rank_counts = collections.Counter(r["taxon"] for rows in taxa.values() for r in rows)

# ---------- 2. images and observations per folder, from the manifest ----------
if not os.path.isfile(MANIFEST):
    sys.exit(f"ERROR: manifest '{MANIFEST}' not found")
n_img = collections.Counter()
obs = collections.defaultdict(set)
prefix = SRC_DIR.rstrip("/") + "/"
with open(MANIFEST, encoding="utf-8", errors="surrogateescape") as f:
    for line in f:
        p = line.rstrip("\n")
        if not p.startswith(prefix):
            continue
        parts = p[len(prefix):].split("/")
        if len(parts) != 2:
            continue
        folder, fname = parts
        n_img[folder] += 1
        obs[folder].add(fname.split("-", 1)[0])           # file names are <obs_id>-<photo_id>.<ext>

# ---------- 3. iNaturalist API ----------
cache = {}
if os.path.exists(CACHE):
    with open(CACHE, encoding="utf-8") as f:
        cache = json.load(f)


def save_cache():
    tmp = CACHE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(cache, f)
    os.replace(tmp, CACHE)


def fetch(ids):
    url = "https://api.inaturalist.org/v1/taxa/" + ",".join(ids)
    req = urllib.request.Request(url, headers={"User-Agent": "aotearoa-species-classifier/1.0"})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r)["results"]
        except Exception as e:
            print(f"  API error ({e}); retry {attempt + 1}/5 in 30 s", flush=True)
            time.sleep(30)
    sys.exit("ERROR: iNaturalist API not reachable; re-run later (cached answers are kept)")


def lookup(ids):
    todo = sorted({str(i) for i in ids if str(i) not in cache})
    for k in range(0, len(todo), 30):
        batch = todo[k:k + 30]
        got = {str(t["id"]): t for t in fetch(batch)}
        for i in batch:
            t = got.get(i)
            cache[i] = None if t is None else {
                "name": t.get("name"), "rank": t.get("rank"), "is_active": t.get("is_active"),
                "ancestor_ids": t.get("ancestor_ids") or [],
                "current_synonymous_taxon_ids": t.get("current_synonymous_taxon_ids") or []}
        save_cache()
        print(f"  iNaturalist API: {min(k + 30, len(todo)):,}/{len(todo):,}", flush=True)
        time.sleep(1.1)                  # stay under the API's 1 request/second guideline


all_ids = [r["id"] for rows in taxa.values() for r in rows]
print(f"Asking iNaturalist about {len(all_ids):,} taxa ({sum(1 for i in all_ids if i not in cache):,} not cached)")
lookup(all_ids)
# current replacements of inactive taxa
lookup({s for i in all_ids if cache.get(i) and cache[i]["is_active"] is False
        for s in cache[i].get("current_synonymous_taxon_ids", [])})
# the kingdom is whichever ancestor has rank "kingdom"; look those ancestors up too
lookup({str(c["ancestor_ids"][1]) for c in list(cache.values()) if c and len(c["ancestor_ids"]) > 1})
info = cache


def kingdom_of(tid):
    rec = info.get(tid)
    if not rec:
        return ""
    for a in rec["ancestor_ids"][:3]:
        k = info.get(str(a))
        if k and k.get("rank") == "kingdom":
            return k["name"]
    return "?"


# ---------- 4. decide ----------
BINOMIAL = re.compile(r"^[A-Z][a-z-]+ [a-z][a-z-]+$")
HYBRID = re.compile(r"\s[x×]\s|^×\s?|\s×[A-Za-z]")
drop_k = set(sc.get("drop_kingdoms") or [])


def norm_label(name):
    return re.sub(r"\s+", " ", re.sub(r"(?<=\s)x(?=\s)", "×", name)).strip()


rows = []
folders = sorted(set(n_img) | set(taxa))
for folder in folders:
    recs = taxa.get(folder, [])
    r0 = recs[0] if recs else {}
    tid, rank = r0.get("id", ""), r0.get("taxon", "")
    common = r0.get("preferred_common_name", "")
    king = kingdom_of(tid)
    ni, no = n_img.get(folder, 0), len(obs.get(folder, ()))
    action, label, reasons = "KEEP", norm_label(folder), []

    def drop(why):
        global action
        action = "DROP"
        reasons.append(why)

    if ni == 0:
        action, reasons = "EMPTY", ["no images in manifest"]
    else:
        if not recs:
            drop("folder not in taxon list")
        elif len(recs) > 1:
            drop("name appears %d times in taxon list (ids %s)" % (len(recs), ",".join(r["id"] for r in recs)))
        if "virus" in folder.lower() or "virus" in (common or "").lower() or king == "Viruses":
            drop("virus")
        elif king and king in drop_k:
            drop(f"kingdom {king}")
        if rank == "hybrid" or (rank == "" and HYBRID.search(folder)):
            if HYBRIDS == "drop":
                drop("hybrid")
        elif recs and rank != "species":
            drop(f"rank '{rank}'")
        elif recs and not BINOMIAL.match(folder):
            reasons.append("informal name (undescribed species), kept")
        if tid and action != "DROP":
            rec = info.get(tid)
            if rec is None:
                drop("not returned by iNaturalist API")
            elif rec["is_active"] is False:
                repl = [info.get(str(s)) for s in rec.get("current_synonymous_taxon_ids", [])]
                repl = [t for t in repl if t and t.get("is_active") and t.get("name")]
                if len(repl) == 1:
                    label = norm_label(repl[0]["name"])
                    reasons.append(f"inactive on iNaturalist, relabelled to current taxon '{repl[0]['name']}'")
                else:
                    drop(f"inactive on iNaturalist with {len(repl)} active replacements")
            elif rec["name"] and norm_label(rec["name"]) != norm_label(folder):
                label = norm_label(rec["name"])
                reasons.append(f"iNaturalist name is now '{rec['name']}', relabelled")
    rows.append({"folder": folder, "taxon_id": tid, "rank": rank, "kingdom": king, "n_images": ni,
                 "n_obs": no, "action": action, "final_label": label, "reason": "; ".join(reasons)})

# manual overrides (optional): folder <TAB> action (KEEP/DROP) <TAB> final_label (empty = unchanged) <TAB> reason
if OVERRIDES and os.path.isfile(OVERRIDES):
    by_folder = {r["folder"]: r for r in rows}
    with open(OVERRIDES, newline="", encoding="utf-8") as f:
        ovr = [o for o in csv.DictReader((l for l in f if not l.startswith("#")), delimiter="\t")]
    for o in ovr:
        r = by_folder.get(o["folder"])
        act = (o.get("action") or "").strip()
        if r is None:
            sys.exit(f"ERROR: override for a folder that does not exist: {o['folder']!r}")
        if act not in ("KEEP", "DROP"):
            sys.exit(f"ERROR: override action must be KEEP or DROP: {o['folder']!r} {act!r}")
        r["action"] = act
        if (o.get("final_label") or "").strip():
            r["final_label"] = norm_label(o["final_label"])
        r["reason"] = "; ".join(filter(None, [r["reason"], f"override: {act} ({(o.get('reason') or '').strip()})"]))
    print(f"Overrides applied: {len(ovr)}")

# two folders -> same label: MERGE (only among rows that will be used)
by_label = collections.defaultdict(list)
for r in rows:
    if r["action"] in ("KEEP", "MERGE"):
        by_label[r["final_label"]].append(r)
for lab, group in by_label.items():
    if len(group) > 1:
        for r in group:
            r["action"] = "MERGE"
            r["reason"] = "; ".join(filter(None, [r["reason"], f"{len(group)} folders share label '{lab}'"]))

# size thresholds are applied per final class, i.e. after merging
groups = collections.defaultdict(list)
for r in rows:
    if r["action"] in ("KEEP", "MERGE"):
        groups[r["final_label"]].append(r)
for lab, group in groups.items():
    gi = sum(r["n_images"] for r in group)
    go = len(set().union(*(obs[r["folder"]] for r in group)))
    why = []
    if MIN_IMAGES and gi < MIN_IMAGES:
        why.append(f"class has only {gi} images")
    if MIN_OBS and go < MIN_OBS:
        why.append(f"class has only {go} observations")
    if why:
        for r in group:
            r["action"] = "DROP"
            r["reason"] = "; ".join(filter(None, [r["reason"]] + why))

# ---------- 5. write and summarise ----------
cols = ["action", "final_label", "folder", "taxon_id", "rank", "kingdom", "n_images", "n_obs", "reason"]
tmp = OUT + ".tmp"
with open(tmp, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=cols, delimiter="\t")
    w.writeheader()
    for r in sorted(rows, key=lambda r: (r["action"], r["folder"])):
        w.writerow({c: r[c] for c in cols})
os.replace(tmp, OUT)

print(f"\nTaxon list: {sum(rank_counts.values()):,} rows; ranks: " +
      ", ".join(f"{k} {v:,}" for k, v in rank_counts.most_common()))
kc = collections.Counter(r["kingdom"] or "-" for r in rows if r["n_images"])
print("Kingdoms (folders with images): " + ", ".join(f"{k} {v:,}" for k, v in kc.most_common()))
act = collections.Counter(r["action"] for r in rows)
img = collections.Counter()
for r in rows:
    img[r["action"]] += r["n_images"]
print(f"\n{'action':<6} {'folders':>8} {'images':>11}")
for a in ["KEEP", "MERGE", "DROP", "EMPTY"]:
    print(f"{a:<6} {act[a]:>8,} {img[a]:>11,}")
n_classes = len({r['final_label'] for r in rows if r['action'] in ('KEEP', 'MERGE')})
print(f"\nClasses: {n_classes:,}")
relab = [r for r in rows if r["action"] in ("KEEP", "MERGE") and r["final_label"] != norm_label(r["folder"])]
for title, sel in (("Relabelled", relab), ("MERGE", [r for r in rows if r["action"] == "MERGE"]),
                   ("DROP", [r for r in rows if r["action"] == "DROP"])):
    if sel:
        print(f"\n{title} ({len(sel)}), first 40:")
        for r in sel[:40]:
            print(f"  {r['folder']:<45} -> {r['final_label']:<40} {r['n_images']:>7,} img  {r['reason']}")
print(f"\nPlan written to {OUT}.")
