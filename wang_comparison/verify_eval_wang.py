#!/usr/bin/env python3
"""
verify_eval_wang.py -- independent check of evaluate_wang.py's results for ONE checkpoint.

Re-computes everything in the most direct way (one checkpoint, one device, plain loop, validate.py's own mask
functions, per-class counts in NumPy) and compares with summary_epoch<N>.json and test_epoch<N>.csv written by
evaluate_wang.py. It does not import evaluate_wang.py.
As in evaluate_wang.py: test images whose true class is not in the class set (matched_classes.tsv) are dropped
BEFORE --subset; logits of classes outside the set are set to -inf; the entropy mask divides by
ln(number of classes in the set).

    CUDA_VISIBLE_DEVICES=0 python wang_comparison/verify_eval_wang.py --config config.yaml --epoch 5 --subset 500 \\
        --eval-out /path/to/eval_wang_check
(--subset and --seed must be the values given to evaluate_wang.py.)
"""
import argparse
import csv
import json
import math
import os
import sys

import numpy as np
import yaml

pre = argparse.ArgumentParser(add_help=False)
pre.add_argument("--config", default="config.yaml")
with open(pre.parse_known_args()[0].config) as f:
    CFG = yaml.safe_load(f)
W = CFG["work_dir"]
EC = CFG["evaluate"]
SPL = os.path.join(W, CFG["split"]["out_dir"])
SRC_DIR = CFG["download"]["data_dir"].rstrip("/")
PNG_DIR = CFG["resize"]["dst_dir"].rstrip("/")

ap = argparse.ArgumentParser(parents=[pre])
ap.add_argument("--epoch", type=int, required=True)
ap.add_argument("--eval-out", default=os.path.join(W, CFG["wang"]["eval_out_dir"]),
                help="the output folder of evaluate_wang.py")
ap.add_argument("--root", default=W)
ap.add_argument("--test-list", default=f"{SPL}/test.tsv")
ap.add_argument("--train-list", default=f"{SPL}/train_full.tsv")
ap.add_argument("--classes", default=f"{SPL}/classes.tsv")
ap.add_argument("--plan", default=os.path.join(W, CFG["sanitise"]["plan"]))
ap.add_argument("--ckpt-dir", default=os.path.join(W, CFG["train"]["out_dir"]))
ap.add_argument("--wang-classes", default=os.path.join(W, CFG["wang"]["match_dir"], "matched_classes.tsv"))
ap.add_argument("--model", default=f"tf_efficientnetv2_{CFG['train']['model_size']}")
ap.add_argument("--subset", type=int, default=0)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--resize", type=int, default=EC["resize"])
ap.add_argument("--crop", type=int, default=EC["crop"])
args = ap.parse_args()

import timm  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torchvision.transforms as T  # noqa: E402
from PIL import Image  # noqa: E402

torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
dev = torch.device("cuda")

# class set
with open(args.wang_classes, encoding="utf-8", newline="") as f:
    wang_idx = sorted(int(r["class_index"]) for r in csv.DictReader(f, delimiter="\t"))
WANG = set(wang_idx)
K = len(WANG)


# validate.py's masks, verbatim except the entropy divisor: ln(K) instead of ln(probabilities.shape[1])
def confidence_mask(probabilities, threshold):
    return probabilities.max(1)[0] > threshold


def margin_mask(probabilities, threshold):
    top_probabilities, _ = torch.topk(probabilities, 2, 1)
    return top_probabilities[:, 0] - top_probabilities[:, 1] > threshold


def entropy_mask(probabilities, threshold):
    return 1 + (probabilities * torch.log(probabilities).nan_to_num()).sum(1) / math.log(K) > threshold


abstentions = {"confidence": confidence_mask, "margin": margin_mask, "entropy": entropy_mask}
thresholds = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.96, 0.97, 0.98, 0.99,
              0.995, 0.998, 0.999]

# lists
rows = [line.rstrip("\n").split("\t") for line in open(args.test_list, encoding="utf-8") if line.strip()]
rows = [r for r in rows if int(r[1]) in WANG]  # filter before the subset
if args.subset:
    keep = np.sort(np.random.default_rng(args.seed).choice(len(rows), size=min(args.subset, len(rows)), replace=False))
    rows = [rows[i] for i in keep]
files = [os.path.join(args.root, PNG_DIR, os.path.splitext(r[0][len(SRC_DIR) + 1:])[0] + ".png") for r in rows]
labels = np.array([int(r[1]) for r in rows])
cls_rows = list(csv.DictReader(open(args.classes, encoding="utf-8"), delimiter="\t"))
C = len(cls_rows)
label_of = {int(r["index"]): r["label"] for r in cls_rows}
obs = {}
for line in open(args.train_list, encoding="utf-8"):
    if line.strip():
        rel, i = line.rstrip("\n").split("\t")
        obs.setdefault(int(i), set()).add(os.path.basename(rel).split("-")[0])


def bin_of(c):
    n = len(obs.get(c, ()))
    return 0 if n < 5 else (1 if n < 10 else (2 if n < 20 else (3 if n < 50 else 4)))  # validate.py's rule


king = {}
for r in csv.DictReader(open(args.plan, encoding="utf-8"), delimiter="\t"):
    if r["action"] in ("KEEP", "MERGE"):
        king[r["final_label"]] = (r["kingdom"] or "").strip() or "Unknown"  # as evaluate.py
king_of = [king[label_of[c]] for c in range(C)]

# model
ck = torch.load(f"{args.ckpt_dir}/checkpoint_epoch{args.epoch}.pth", map_location="cpu", weights_only=False)
model = timm.create_model(args.model, pretrained=False, num_classes=C)
model.load_state_dict(ck["model"])
model = model.to(dev).eval()
outside = torch.ones(C, dtype=torch.bool)
outside[wang_idx] = False
outside = outside.to(dev)
tf = T.Compose([T.Resize(args.resize), T.CenterCrop(args.crop), T.ToTensor(),
                T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])])

loss_sum, preds, confs, top5 = 0.0, [], [], []
abst = {a: [[0, 0] for _ in thresholds] for a in abstentions}
with torch.no_grad():
    for s in range(0, len(files), 64):
        x = torch.stack([tf(Image.open(f).convert("RGB")) for f in files[s:s + 64]]).to(dev)
        y = torch.as_tensor(labels[s:s + 64]).to(dev)
        out = model(x)
        out[:, outside] = float("-inf")
        loss_sum += float(nn.functional.cross_entropy(out, y, reduction="sum"))
        p = torch.softmax(out, -1)
        c, t = torch.topk(p, 5, 1)
        preds += t[:, 0].tolist()
        confs += c[:, 0].tolist()
        top5 += t.tolist()
        correct = t[:, 0] == y
        for a, fn in abstentions.items():
            for i, th in enumerate(thresholds):
                m = fn(p, th)
                abst[a][i][0] += int(m.sum())
                abst[a][i][1] += int((m & correct).sum())

N = len(files)
preds = np.array(preds)
mine = {"loss": loss_sum / N}
for k in range(5):
    mine[f"top{k + 1}"] = 100.0 * sum(labels[i] in top5[i][:k + 1] for i in range(N)) / N
names = sorted(set(king_of))
for b, bn in enumerate(["1-4", "5-9", "10-19", "20-49", "50+"]):
    sel = [i for i in range(N) if bin_of(labels[i]) == b]
    mine[f"bin {bn}"] = 100.0 * sum(preds[i] == labels[i] for i in sel) / len(sel) if sel else float("nan")
conf_m = np.zeros((len(names), len(names)), dtype=int)
for i in range(N):
    conf_m[names.index(king_of[labels[i]]), names.index(king_of[preds[i]])] += 1
for k in names:
    sel = [i for i in range(N) if king_of[labels[i]] == k]
    mine[f"kingdom {k}"] = 100.0 * sum(preds[i] == labels[i] for i in sel) / len(sel) if sel else float("nan")
    classes = sorted({labels[i] for i in sel})
    prec, rec = [], []
    for c in classes:
        tp = int(((preds == c) & (labels == c)).sum())
        npred = int((preds == c).sum())
        prec.append(tp / npred if npred else 0.0)
        rec.append(tp / int((labels == c).sum()))
    mine[f"precision {k}"] = float(np.mean(prec)) if classes else float("nan")
    mine[f"recall {k}"] = float(np.mean(rec)) if classes else float("nan")
mine["predictions outside the class set"] = float(sum(int(q) not in WANG for q in preds))  # must be 0

js = json.load(open(f"{args.eval_out}/summary_epoch{args.epoch}.json"))
theirs = {"loss": js["loss"], **{k: v for k, v in js["top"].items()}}
for bn, r in js["bins"].items():
    theirs[f"bin {bn}"] = r["top1"]
for k, r in js["kingdoms"].items():
    theirs[f"kingdom {k}"] = r["top1"]
    theirs[f"precision {k}"] = r["class_avg_precision"]
    theirs[f"recall {k}"] = r["class_avg_recall"]
theirs["predictions outside the class set"] = 0.0

bad = 0
print(f"epoch {args.epoch}, {N} images, {K} classes in the set: independent value vs evaluate_wang.py")
n_meta = js["meta"].get("n_classes_in_set")
print(f"  summary meta: n_classes_in_set {n_meta}, n_images {js['n_images']}")
bad += n_meta != K or js["n_images"] != N
for key in mine:
    a, b = mine[key], theirs.get(key, float("nan"))
    same = (math.isnan(a) and math.isnan(b)) or abs(a - b) <= (1e-4 if key == "loss" else 1e-6) * max(1, abs(a))
    bad += not same
    print(f"  {key:34s} {a:12.6f} {b:12.6f} {'ok' if same else 'DIFFERENT'}")
same_conf = conf_m.tolist() == js["kingdom_confusion"] and names == js["kingdom_order"]
bad += not same_conf
print(f"  kingdom confusion matrix identical: {same_conf}")
n_ab = sum(abst[a][i] == [js["abstention"][a][i]["accepted"], js["abstention"][a][i]["correct"]]
           for a in abstentions for i in range(len(thresholds)))
bad += n_ab != 3 * len(thresholds)
print(f"  abstention counts identical: {n_ab}/{3 * len(thresholds)}")
csv_rows = list(csv.reader(open(f"{args.eval_out}/test_epoch{args.epoch}.csv")))[1:]
csv_ok = (len(csv_rows) == N and all(int(r[0]) == labels[i] and int(r[1]) == preds[i] for i, r in enumerate(csv_rows))
          and max(abs(float(r[2]) - confs[i]) for i, r in enumerate(csv_rows)) < 1e-6)
bad += not csv_ok
print(f"  CSV (true label, predicted label, confidence per image) identical: {csv_ok}")
print("RESULT:", "all checks passed" if bad == 0 else f"{bad} checks DIFFERENT")
sys.exit(1 if bad else 0)
