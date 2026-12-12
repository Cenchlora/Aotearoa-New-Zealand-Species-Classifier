#!/usr/bin/env python3
"""
evaluate_wang.py -- evaluate the training checkpoints on the held-out test set restricted to the classes matched
to Wang et al.'s (2025) class list (output of 02_match_wang_classes.py).

Same evaluation as evaluation/evaluate.py, with these differences:
  * class set: the classes in <wang.match_dir>/matched_classes.tsv (column class_index)
  * test images: only those whose true class is in the class set (filtered BEFORE --subset is applied)
  * predictions: logits of all other classes set to -inf before loss, softmax, top-k, abstention,
    precision/recall
  * normalised entropy divides by ln(number of classes in the set), not ln(all classes)
  * frequency bins from train_full.tsv and kingdoms from the plan, as in evaluate.py
  * no Custom Scalars layout is written (evaluate.py's layout uses the same tags; in TensorBoard this output is
    shown as the run 'test_wang', see training/tensorboard.sh); the per-image CSV keeps evaluate.py's format
    (rows = the kept test images, in test.tsv order)
  * the summaries' meta records the class-set file, its md5 and size, and the entropy divisor

As in Wang et al.'s validate.py (and evaluate.py)
  * timm tf_efficientnetv2_<size>, pretrained=False, weights from checkpoint['model']; model.eval(), torch.no_grad()
  * Resize(416) (bilinear, torchvision default) -> CenterCrop(384) -> ToTensor -> Normalize(0.5, 0.5); batch 64
  * fp32, no torch.compile, cudnn.benchmark left at its default (off)
  * metrics: top-1..top-5; top-1 per frequency bin (training observations per class: 1-4, 5-9, 10-19, 20-49, 50+);
    abstention with confidence (top-1 probability), margin (top-1 minus top-2) and normalised entropy, with
    validate.py's masks (strict ">") and thresholds; per-image CSV true_label,pred_label,confidence
  * TensorBoard: summary values at step = checkpoint epoch; abstention curves per checkpoint with
    step = rounded acceptance rate (%), value = top-1 accuracy (%) on the accepted images

Implementation
  * each test image is read and decoded once; every batch goes through all checkpoints, which are spread over the
    GPUs (one thread per GPU). Results are the same as evaluating one checkpoint at a time.
  * strict fp32: TF32 switched off for convolutions and matrix multiplications
  * paths data/<folder>/<file>.<ext> -> data_512/<folder>/<file>.png
  * loss: exact per-image mean (sum of losses / images)
  * also: top-1 per kingdom; kingdom confusion matrix (rows = true kingdom, columns = predicted kingdom);
    class-average precision and recall per kingdom, averaged over the kingdom's classes that have test images,
    precision of a never-predicted class counted as 0. Kingdoms from the sanitation plan (KEEP/MERGE rows).
  * outputs in the output folder: test_epoch<N>.csv, summary_epoch<N>.json, tensorboard/ (tags test/...,
    test_bin/..., test_kingdom/..., test_precision_kingdom/..., test_recall_kingdom/..., test_abstention/...)
  * checkpoints that already have summary_epoch<N>.json are skipped, so re-running adds new checkpoints only
  * only checkpoint_epoch<N>.pth files are picked; checkpoint_latest.pth is never read
  * results (CSV, JSON, TensorBoard) are written only after ALL batches are done
  * guard: stops before loading anything if the output folder already holds summaries written for a different
    checkpoint folder

Settings come from config.yaml (evaluate: and wang: sections); command-line options override them, e.g.
    CUDA_VISIBLE_DEVICES=0,1,2,3 python wang_comparison/evaluate_wang.py --config config.yaml
Short check: a seeded random subset of the test set and two checkpoints, into a separate folder:
    CUDA_VISIBLE_DEVICES=0,1,2,3 python wang_comparison/evaluate_wang.py --config config.yaml --epochs 0,5 --subset 500 \\
        --out /path/to/eval_wang_check
"""
import argparse
import csv
import hashlib
import json
import math
import os
import platform
import queue
import re
import sys
import threading
import time
from pathlib import Path

import numpy as np
import yaml

# ---------------------------------------------------------------- settings: config.yaml, then the command line
pre = argparse.ArgumentParser(add_help=False)
pre.add_argument("--config", default="config.yaml")
with open(pre.parse_known_args()[0].config) as f:
    CFG = yaml.safe_load(f)
W = CFG["work_dir"]
EC = CFG["evaluate"]
SPLIT_DIR = os.path.join(W, CFG["split"]["out_dir"])
SRC_DIR = CFG["download"]["data_dir"].rstrip("/")
PNG_DIR = CFG["resize"]["dst_dir"].rstrip("/")

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                             parents=[pre])
ap.add_argument("--root", default=W, help="folder that contains the resized images")
ap.add_argument("--test-list", default=os.path.join(SPLIT_DIR, "test.tsv"))
ap.add_argument("--train-list", default=os.path.join(SPLIT_DIR, "train_full.tsv"),
                help="for the frequency bins (training observations per class)")
ap.add_argument("--classes", default=os.path.join(SPLIT_DIR, "classes.tsv"))
ap.add_argument("--plan", default=os.path.join(W, CFG["sanitise"]["plan"]), help="kingdom of each class")
ap.add_argument("--ckpt-dir", default=os.path.join(W, CFG["train"]["out_dir"]))
ap.add_argument("--out", default=os.path.join(W, CFG["wang"]["eval_out_dir"]))
ap.add_argument("--wang-classes", default=os.path.join(W, CFG["wang"]["match_dir"], "matched_classes.tsv"),
                help="classes matched to Wang et al.'s list (column class_index)")
ap.add_argument("--epochs", default=str(EC["epochs"]),
                help="'all' = every checkpoint_epoch<N>.pth in --ckpt-dir, or a list such as 0,5,135")
ap.add_argument("--model", default=f"tf_efficientnetv2_{CFG['train']['model_size']}")
ap.add_argument("--resize", type=int, default=EC["resize"])
ap.add_argument("--crop", type=int, default=EC["crop"])
ap.add_argument("--batch", type=int, default=EC["batch"], help="validate.py: 64")
ap.add_argument("--workers", type=int, default=EC["workers"], help="data-loading worker processes")
ap.add_argument("--print-every", type=int, default=100, help="console line every N batches")
ap.add_argument("--subset", type=int, default=0, help="CHECK RUN: N random test images (seeded) instead of all")
ap.add_argument("--seed", type=int, default=0, help="for --subset only")
args = ap.parse_args()

OUT = Path(args.out)
BIN_NAMES = ["1-4", "5-9", "10-19", "20-49", "50+"]  # training observations per class (Wang et al., Fig. 4)
BIN_LOWER = [1, 5, 10, 20, 50]
ABSTENTIONS = ["confidence", "margin", "entropy"]
THRESHOLDS = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.96, 0.97, 0.98,
              0.99, 0.995, 0.998, 0.999]  # validate.py


def log(*a):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), *a, flush=True)


def norm(p):
    return os.path.normpath(os.path.abspath(p))


def guard_out_folder():
    """Stop if the output folder already holds summaries written for a different checkpoint folder."""
    if not OUT.is_dir():
        return
    mine = norm(args.ckpt_dir)
    foreign = []
    for p in sorted(OUT.glob("summary_epoch*.json")):
        try:
            other = json.loads(p.read_text())["meta"]["ckpt_dir"]
        except (OSError, ValueError, KeyError, TypeError) as ex:
            sys.exit(f"ERROR (guard): cannot read meta.ckpt_dir from {p}: {ex!r}; not touching {OUT}")
        if norm(other) != mine:
            foreign.append((p.name, other))
    if foreign:
        sys.exit(f"ERROR (guard): {OUT} already holds {len(foreign)} summaries for a different checkpoint folder "
                 f"(e.g. {foreign[0][0]}: {foreign[0][1]}); this run's --ckpt-dir is {mine}. Nothing written.")


# ---------------------------------------------------------------- lists and class groups
def to_png(rel):
    """data/<folder>/<file>.<ext>  ->  data_512/<folder>/<file>.png"""
    if not rel.startswith(SRC_DIR + "/"):
        raise ValueError(f"unexpected path in list: {rel!r}")
    return PNG_DIR + "/" + os.path.splitext(rel[len(SRC_DIR) + 1:])[0] + ".png"


def read_tsv_list(path):
    rels, labels = [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if line:
                rel, idx = line.split("\t")
                rels.append(rel)
                labels.append(int(idx))
    return rels, np.asarray(labels, dtype=np.int64)


def class_groups(n_classes):
    """Per class: frequency bin (training observations in --train-list) and kingdom (from --plan)."""
    obs = [set() for _ in range(n_classes)]
    with open(args.train_list, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if line:
                rel, idx = line.split("\t")
                obs[int(idx)].add(os.path.basename(rel).split("-")[0])  # file name <obs_id>-<photo_id>.<ext>
    n_obs = np.array([len(s) for s in obs], dtype=np.int64)
    del obs
    cls_bin = np.zeros(n_classes, dtype=np.int64)
    for b, lo in enumerate(BIN_LOWER):
        cls_bin[n_obs >= lo] = b
    with open(args.classes, encoding="utf-8", newline="") as f:
        labels = {int(r["index"]): r["label"] for r in csv.DictReader(f, delimiter="\t")}
    if sorted(labels) != list(range(n_classes)):
        sys.exit(f"ERROR: {args.classes} does not have indices 0..{n_classes - 1}")
    king_of_label, conflicts = {}, 0
    with open(args.plan, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["action"] in ("KEEP", "MERGE"):
                k = (r["kingdom"] or "").strip() or "Unknown"
                conflicts += king_of_label.setdefault(r["final_label"], k) != k
    missing = [labels[i] for i in range(n_classes) if labels[i] not in king_of_label]
    if missing or conflicts:
        sys.exit(f"ERROR: {len(missing)} classes without a kingdom (e.g. {missing[:3]}), {conflicts} conflicts "
                 f"in {args.plan}")
    names = sorted(set(king_of_label[labels[i]] for i in range(n_classes)))
    k_index = {k: j for j, k in enumerate(names)}
    cls_king = np.array([k_index[king_of_label[labels[i]]] for i in range(n_classes)], dtype=np.int64)
    return cls_bin, cls_king, names, n_obs


def find_epochs():
    have = {}
    for p in Path(args.ckpt_dir).glob("checkpoint_epoch*.pth"):
        m = re.fullmatch(r"checkpoint_epoch(\d+)\.pth", p.name)
        if m:
            have[int(m.group(1))] = p
    if args.epochs == "all":
        wanted = sorted(have)
    else:
        wanted = sorted({int(e) for e in args.epochs.split(",") if e.strip()})
        absent = [e for e in wanted if e not in have]
        if absent:
            sys.exit(f"ERROR: no checkpoint for epochs {absent} in {args.ckpt_dir}")
    done = [e for e in wanted if (OUT / f"summary_epoch{e}.json").exists()]
    todo = [e for e in wanted if e not in done]
    return todo, done, have


# ---------------------------------------------------------------- dataset (module level so workers can use it)
class ListDataset:
    """(path, label) pairs; images opened like torchvision's default loader. Returns the list position too."""

    def __init__(self, root, paths, labels, tf):
        self.root, self.paths, self.labels, self.tf = root, paths, labels, tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        from PIL import Image
        with Image.open(os.path.join(self.root, self.paths[i].decode("utf-8"))) as im:
            img = im.convert("RGB")
        return self.tf(img), int(self.labels[i]), i


# ---------------------------------------------------------------- per-checkpoint accumulator (lives on one device)
class Stats:
    """All counts for one checkpoint, kept on its device and only read back at the end (no per-batch syncs)."""

    def __init__(self, torch, dev, n_images, n_classes, n_bins, n_king):
        z = lambda *s, dt=torch.int64: torch.zeros(*s, dtype=dt, device=dev)  # noqa: E731
        self.loss = z((), dt=torch.float64)
        self.topk = z(5)                        # correct within top-k, k = 1..5
        self.bin_correct = z(n_bins)
        self.king_correct = z(n_king)
        self.confusion = z(n_king * n_king)     # true kingdom * n_king + predicted kingdom
        self.tp = z(n_classes)                  # per class: correct top-1 predictions (true = predicted = class)
        self.predicted = z(n_classes)           # per class: how often it was the top-1 prediction
        self.abst_n = z(len(ABSTENTIONS), len(THRESHOLDS))
        self.abst_c = z(len(ABSTENTIONS), len(THRESHOLDS))
        self.pred = z(n_images, dt=torch.int32)        # per image, in test-list order (for the CSV)
        self.conf = z(n_images, dt=torch.float32)


def update(torch, F, st, out, y, idx, cls_bin_d, cls_king_d, thr_d, n_king, keep_d, log_k):
    """validate.py's per-batch statistics, accumulated on the device."""
    if out.requires_grad:
        raise RuntimeError("gradients are on during evaluation")
    out = out.masked_fill(~keep_d, float("-inf"))  # only the class set can be predicted
    st.loss += F.cross_entropy(out, y, reduction="sum").double()
    prob = torch.softmax(out, dim=-1)                          # validate.py: nn.Softmax(dim=-1)
    conf, top = torch.topk(prob, 5, 1)                         # validate.py: torch.topk(probabilities, 5, 1)
    hit = top == y.unsqueeze(1)
    st.topk += hit.cumsum(1).sum(0)                            # correct within top-1, top-2, ..., top-5
    c1 = hit[:, 0]
    p1 = top[:, 0]
    c1l = c1.long()
    st.bin_correct.index_add_(0, cls_bin_d[y], c1l)
    kt, kp = cls_king_d[y], cls_king_d[p1]
    st.king_correct.index_add_(0, kt, c1l)
    st.confusion.index_add_(0, kt * n_king + kp, torch.ones_like(c1l))
    st.tp.index_add_(0, y, c1l)
    st.predicted.index_add_(0, p1, torch.ones_like(c1l))
    st.pred[idx] = p1.int()
    st.conf[idx] = conf[:, 0]
    # abstention scores exactly as validate.py's masks: score > threshold
    margin = conf[:, 0] - conf[:, 1]
    entropy = 1 + (prob * torch.log(prob).nan_to_num()).sum(1) / log_k  # ln(classes in the set)
    for a, score in enumerate((conf[:, 0], margin, entropy)):
        mask = score.unsqueeze(1) > thr_d.unsqueeze(0)       # images x thresholds
        st.abst_n[a] += mask.sum(0)
        st.abst_c[a] += (mask & c1.unsqueeze(1)).sum(0)


# ---------------------------------------------------------------- results of one checkpoint
def finish(epoch, st, n_images, labels, cls_bin, cls_king, king_names, test_bin_n, test_king_n, support, meta,
           writer):
    def pct(a, n):
        return 100.0 * a / n if n else float("nan")

    topk = st.topk.cpu().numpy()
    bin_c = st.bin_correct.cpu().numpy()
    king_c = st.king_correct.cpu().numpy()
    nk = len(king_names)
    conf_m = st.confusion.cpu().numpy().reshape(nk, nk)
    tp = st.tp.cpu().numpy()
    predicted = st.predicted.cpu().numpy()
    abst_n = st.abst_n.cpu().numpy()
    abst_c = st.abst_c.cpu().numpy()
    loss = float(st.loss.item()) / n_images

    res = {"epoch": epoch, "n_images": int(n_images), "loss": loss,
           "top": {f"top{k + 1}": pct(int(topk[k]), n_images) for k in range(5)},
           "top_correct": {f"top{k + 1}": int(topk[k]) for k in range(5)},
           "bins": {}, "kingdoms": {}, "kingdom_order": king_names,
           "kingdom_confusion": conf_m.tolist(), "abstention": {}}
    for b, name in enumerate(BIN_NAMES):
        res["bins"][name] = {"images": int(test_bin_n[b]), "correct": int(bin_c[b]),
                             "top1": pct(int(bin_c[b]), int(test_bin_n[b]))}
    with np.errstate(divide="ignore", invalid="ignore"):
        recall_c = np.where(support > 0, tp / np.maximum(support, 1), np.nan)
        precision_c = np.where(predicted > 0, tp / np.maximum(predicted, 1), 0.0)  # 0/0 counted as 0
    for j, name in enumerate(king_names):
        cls = (cls_king == j) & (support > 0)  # the kingdom's classes that have test images
        res["kingdoms"][name] = {
            "images": int(test_king_n[j]), "correct": int(king_c[j]), "top1": pct(int(king_c[j]), int(test_king_n[j])),
            "classes_with_test_images": int(cls.sum()),
            "class_avg_precision": float(precision_c[cls].mean()) if cls.any() else float("nan"),
            "class_avg_recall": float(recall_c[cls].mean()) if cls.any() else float("nan"),
            "classes_never_predicted": int((cls & (predicted == 0)).sum())}
    for a, name in enumerate(ABSTENTIONS):
        res["abstention"][name] = [{"threshold": t, "accepted": int(abst_n[a, i]), "correct": int(abst_c[a, i]),
                                    "acceptance_pct": pct(int(abst_n[a, i]), n_images),
                                    "top1_on_accepted": pct(int(abst_c[a, i]), int(abst_n[a, i]))}
                                   for i, t in enumerate(THRESHOLDS)]
    res["meta"] = dict(meta, finished=time.strftime("%Y-%m-%d %H:%M:%S"))

    # per-image CSV, as validate.py (true_label,pred_label,confidence), in test-list order
    pred = st.pred.cpu().numpy()
    conf = st.conf.cpu().numpy()
    tmp = OUT / f"test_epoch{epoch}.csv.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write("true_label,pred_label,confidence\n")
        f.writelines(f"{t},{p},{float(c)}\n" for t, p, c in zip(labels.tolist(), pred.tolist(), conf.tolist()))
    os.replace(tmp, OUT / f"test_epoch{epoch}.csv")

    # TensorBoard
    w = writer
    w.add_scalar("test/loss", loss, epoch)
    for k in range(5):
        w.add_scalar(f"test/top{k + 1}", res["top"][f"top{k + 1}"], epoch)
    for name, r in res["bins"].items():
        if r["images"]:
            w.add_scalar(f"test_bin/{name}", r["top1"], epoch)
    for name, r in res["kingdoms"].items():
        if r["images"]:
            w.add_scalar(f"test_kingdom/{name}", r["top1"], epoch)
            w.add_scalar(f"test_precision_kingdom/{name}", r["class_avg_precision"], epoch)
            w.add_scalar(f"test_recall_kingdom/{name}", r["class_avg_recall"], epoch)
    for name, rows in res["abstention"].items():
        for r in rows:  # as validate.py: x = rounded acceptance rate (%), y = accuracy on accepted images (%)
            w.add_scalar(f"test_abstention/{name}/epoch_{epoch}",
                         0.0 if r["accepted"] == 0 else r["top1_on_accepted"], round(r["acceptance_pct"]))
    w.flush()

    # summary last (tmp + rename): its presence marks the checkpoint as done
    tmp = OUT / f"summary_epoch{epoch}.json.tmp"
    tmp.write_text(json.dumps(res, indent=1))
    os.replace(tmp, OUT / f"summary_epoch{epoch}.json")
    b = ", ".join(f"{n} {r['top1']:.2f}" for n, r in res["bins"].items())
    k = ", ".join(f"{n} {r['top1']:.2f}" for n, r in res["kingdoms"].items())
    log(f"epoch {epoch}: loss {loss:.4f}, top-1 {res['top']['top1']:.2f}, top-5 {res['top']['top5']:.2f}; "
        f"bins: {b}; kingdoms: {k}")


# ---------------------------------------------------------------- main
def main():
    guard_out_folder()  # before anything is created or loaded

    import timm
    import torch
    import torch.nn.functional as F
    import torchvision
    import torchvision.transforms as T
    from torch.utils.data import DataLoader
    from torch.utils.tensorboard import SummaryWriter

    # strict fp32: no TF32 anywhere
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.set_grad_enabled(False)

    OUT.mkdir(parents=True, exist_ok=True)
    with open(args.classes, encoding="utf-8") as f:
        n_classes = sum(1 for line in f if line.strip()) - 1
    rels, labels = read_tsv_list(args.test_list)
    if labels.min() < 0 or labels.max() >= n_classes:
        sys.exit(f"ERROR: class index out of range 0..{n_classes - 1} in {args.test_list}")
    # class set and test-image filter (before --subset)
    if not os.path.isfile(args.wang_classes):
        sys.exit(f"ERROR: missing {args.wang_classes} (run 02_match_wang_classes.py first)")
    keep_cls = np.zeros(n_classes, dtype=bool)
    with open(args.wang_classes, encoding="utf-8", newline="") as f:
        idxs = [int(r["class_index"]) for r in csv.DictReader(f, delimiter="\t")]
    if not idxs or len(set(idxs)) != len(idxs) or min(idxs) < 0 or max(idxs) >= n_classes:
        sys.exit(f"ERROR: {args.wang_classes}: empty, duplicate or out-of-range class_index")
    keep_cls[idxs] = True
    n_keep_cls = int(keep_cls.sum())
    with open(args.wang_classes, "rb") as f:
        wang_md5 = hashlib.md5(f.read()).hexdigest()
    n_all = len(rels)
    sel = np.flatnonzero(keep_cls[labels])
    rels = [rels[i] for i in sel]
    labels = labels[sel]
    log(f"class set {args.wang_classes} (md5 {wang_md5}): {n_keep_cls:,} of {n_classes:,} classes; "
        f"test images kept {len(rels):,} of {n_all:,}; entropy divisor ln({n_keep_cls:,})")
    n_full = len(rels)
    if args.subset:
        keep = np.sort(np.random.default_rng(args.seed).choice(n_full, size=min(args.subset, n_full), replace=False))
        rels = [rels[i] for i in keep]
        labels = labels[keep]
    n_images = len(rels)
    paths = np.array([to_png(r).encode("utf-8") for r in rels])
    cls_bin, cls_king, king_names, _ = class_groups(n_classes)
    support = np.bincount(labels, minlength=n_classes)
    test_bin_n = np.bincount(cls_bin[labels], minlength=len(BIN_NAMES))
    test_king_n = np.bincount(cls_king[labels], minlength=len(king_names))
    log(f"test list {args.test_list}: {n_full:,} images" + (f", subset of {n_images:,} (seed {args.seed})"
                                                           if args.subset else "")
        + f"; {n_classes:,} classes, {int((support > 0).sum()):,} with test images")
    log("test images per bin: " + ", ".join(f"{n} {int(test_bin_n[b]):,}" for b, n in enumerate(BIN_NAMES))
        + "; classes per bin: " + ", ".join(f"{n} {int((cls_bin == b).sum()):,}" for b, n in enumerate(BIN_NAMES)))
    log("test images per kingdom: " + ", ".join(f"{k} {int(test_king_n[j]):,}" for j, k in enumerate(king_names))
        + "; classes per kingdom: " + ", ".join(f"{k} {int((cls_king == j).sum()):,}"
                                                for j, k in enumerate(king_names)))

    todo, done, have = find_epochs()
    log(f"checkpoints: {len(todo)} to evaluate {todo}; {len(done)} already done (skipped) {done}")
    if not todo:
        log("nothing to do")
        return

    n = torch.cuda.device_count()
    if n == 0:
        sys.exit("ERROR: no GPU visible (set CUDA_VISIBLE_DEVICES)")
    devices = [torch.device("cuda", i) for i in range(n)]
    n_dev = len(devices)
    groups = [todo[i::n_dev] for i in range(n_dev)]  # round-robin: checkpoints per device

    # models
    models, stats = {}, {}
    t0 = time.time()
    for d, (dev, eps) in enumerate(zip(devices, groups)):
        for e in eps:
            ck = torch.load(have[e], map_location="cpu", weights_only=False)
            if ck.get("epoch") != e:
                sys.exit(f"ERROR: {have[e]} says epoch {ck.get('epoch')}")
            m = timm.create_model(args.model, pretrained=False, num_classes=n_classes)
            m.load_state_dict(ck["model"])  # strict: every tensor must match
            del ck
            models[e] = m.to(dev).eval()
            stats[e] = Stats(torch, dev, n_images, n_classes, len(BIN_NAMES), len(king_names))
        log(f"device {d} ({dev}): checkpoints {eps}")
    log(f"{len(models)} checkpoints loaded in {time.time() - t0:.0f} s")
    consts = []
    for dev in devices:
        consts.append((torch.as_tensor(cls_bin, device=dev), torch.as_tensor(cls_king, device=dev),
                       torch.tensor(THRESHOLDS, dtype=torch.float32, device=dev),
                       torch.as_tensor(keep_cls, device=dev)))

    tf = T.Compose([T.Resize(args.resize), T.CenterCrop(args.crop), T.ToTensor(),
                    T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])])
    ds = ListDataset(args.root, paths, labels, tf)
    loader = DataLoader(ds, batch_size=args.batch, shuffle=False, num_workers=args.workers,
                        pin_memory=True, persistent_workers=False,
                        multiprocessing_context="fork" if args.workers else None)

    # one thread per device; each takes every batch from its own queue and runs it through its checkpoints
    queues = [queue.Queue(maxsize=4) for _ in devices]
    errors = []

    def device_worker(d):
        dev = devices[d]
        cb, ck, thr, keep_d = consts[d]
        torch.set_grad_enabled(False)  # grad mode is per thread: the main thread's setting does not apply here
        try:
            while True:
                item = queues[d].get()
                if item is None:
                    break
                x, y, idx = item
                x = x.to(dev, non_blocking=True)
                y = y.to(dev, non_blocking=True)
                idx = idx.to(dev, non_blocking=True)
                for e in groups[d]:
                    update(torch, F, stats[e], models[e](x), y, idx, cb, ck, thr, len(king_names),
                           keep_d, math.log(n_keep_cls))
            torch.cuda.synchronize(dev)
        except BaseException as ex:  # noqa: BLE001  report in the main thread
            errors.append((d, ex))
            while True:  # keep draining so the main thread never blocks
                if queues[d].get() is None:
                    break

    threads = [threading.Thread(target=device_worker, args=(d,), daemon=True) for d in range(n_dev)]
    for t in threads:
        t.start()

    n_batches = len(loader)
    log(f"evaluating {n_images:,} images in {n_batches:,} batches of {args.batch}, {args.workers} workers, "
        f"{n_dev} devices, strict fp32 (cudnn.allow_tf32={torch.backends.cudnn.allow_tf32}, "
        f"matmul.allow_tf32={torch.backends.cuda.matmul.allow_tf32})")
    t_start = t_int = time.time()
    seen = seen_int = 0
    for b, (x, y, idx) in enumerate(loader, 1):
        if errors:
            break
        for q in queues:
            q.put((x, y, idx))
        seen += len(y)
        seen_int += len(y)
        if b % args.print_every == 0 or b == n_batches:
            el = time.time() - t_start
            rate = seen_int / (time.time() - t_int)
            log(f"batch {b:,}/{n_batches:,}: {seen:,} images, {rate:,.0f} img/s now, {seen / el:,.0f} img/s mean, "
                f"{el / 60:.1f} min elapsed, ~{el / seen * (n_images - seen) / 60:.1f} min left")
            t_int, seen_int = time.time(), 0
    for q in queues:
        q.put(None)
    for t in threads:
        t.join()
    if errors:
        d, ex = errors[0]
        raise RuntimeError(f"device {d} failed") from ex
    el = time.time() - t_start
    log(f"all batches done: {n_images:,} images x {len(models)} checkpoints in {el / 60:.1f} min "
        f"({n_images / el:,.0f} img/s, {n_images * len(models) / el:,.0f} predictions/s)")

    meta = {"script": os.path.abspath(__file__), "host": platform.node(),
            "python": platform.python_version(),
            "torch": torch.__version__, "torchvision": torchvision.__version__, "timm": timm.__version__,
            "cudnn": torch.backends.cudnn.version(), "devices": [str(d) for d in devices],
            "gpu_names": [torch.cuda.get_device_name(d) for d in devices],
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "tf32": False,
            "test_list": args.test_list, "subset": args.subset, "seed": args.seed, "batch": args.batch,
            "resize": args.resize, "crop": args.crop, "model": args.model, "ckpt_dir": args.ckpt_dir,
            "eval_minutes_all_checkpoints_together": el / 60,
            "wang_classes": args.wang_classes, "wang_classes_md5": wang_md5,
            "n_classes_in_set": n_keep_cls, "test_images_before_filter": n_all,
            "entropy_divisor": f"ln({n_keep_cls})", "masked_logits": True}
    writer = SummaryWriter(str(OUT / "tensorboard"))
    for e in todo:
        finish(e, stats[e], n_images, labels, cls_bin, cls_king, king_names, test_bin_n, test_king_n, support,
               dict(meta, checkpoint=str(have[e])), writer)
    writer.close()
    log(f"done: {len(todo)} checkpoints; outputs in {OUT}")


if __name__ == "__main__":
    main()
