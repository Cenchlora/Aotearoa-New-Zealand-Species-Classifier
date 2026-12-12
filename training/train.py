#!/usr/bin/env python3
"""
train.py -- train the Aotearoa species classifier: Wang et al.'s fine_tune.py setup
(repo: data_training_validation/fine_tune.py) on the dataset built by data_pipeline/.

Training setup (as in Wang et al.'s code)
  * timm EfficientNetV2 pretrained on ImageNet-21k, new linear head, cross-entropy (no label smoothing)
  * RMSprop(alpha 0.9, eps 1e-8, weight_decay 1e-5, momentum 0.9), lr = 1e-6 * global_batch / 16
  * lr x 0.99 per epoch, applied smoothly at every optimiser step: lr = base * 0.99 ** (epoch + step / steps_per_epoch)
  * stages: 5 epochs head only (backbone frozen; BatchNorm still in train mode), then 495 epochs whole model,
    each stage with a fresh optimiser; the lr decay continues across stages
  * batch 256 per GPU (S), global batch 1,024; fp16 mixed precision with a gradient scaler; DDP + torch.compile
  * augmentation: RandomResizedCrop(300 for S), RandomHorizontalFlip, AutoAugment (ImageNet), Normalize(0.5, 0.5)
  * checkpoint_epoch0.pth before training, then one every 5 epochs

Implementation
  * reads the split list (train_full.tsv) instead of ImageFolder; data/<folder>/<file>.<ext> -> data_512/<folder>/<file>.png
  * --gpus 1, 2 or 4: gradient accumulation = 4 / gpus, so the global batch and lr stay the same
  * fixed seed; the gradient-scaler state is saved in checkpoints
  * console line every 10 steps; TensorBoard logging in <out>/tensorboard
  * data-loading workers split evenly over the GPUs
  * before a fresh start, every listed PNG is checked to exist (skipped on resume unless --check-files)
  * stage switch: after the backbone is unfrozen, DDP is rebuilt, torch.compile's cache cleared and the model
    recompiled, with find_unused_parameters=False in stage 2; a compiled stage-1 graph would otherwise be reused
    and the backbone would get no gradients
  * safety check at the first optimiser step of each stage: every trainable tensor must have a gradient and no
    frozen tensor may have one; otherwise the run stops with an error
  * after a resume, the loaded checkpoint is freed from GPU memory once its contents are applied
  * training accuracy per epoch, from the predictions each step already makes (augmented training images, weights
    changing during the epoch): top-1 and top-5; top-1 per frequency bin (training observations per class:
    1-4, 5-9, 10-19, 20-49, 50+); top-1 per kingdom (from the sanitation plan). TensorBoard tags train_acc/...,
    train_acc_bin/..., train_acc_kingdom/..., at step = epoch. No held-out data is used.
  * checkpoint_latest.pth after every epoch that gets no numbered checkpoint (train.latest_every; 0 = off),
    overwritten each time, so a restart loses at most one epoch
  * --resume N (checkpoint_epochN.pth) or --resume latest (the newest of checkpoint_latest.pth and
    checkpoint_epoch<N>.pth); on a resume, TensorBoard points logged after the resumed checkpoint are discarded
    (SummaryWriter purge_step), so the curves don't overlap. Random-number states are not saved, so a resumed run
    is not bit-identical to an uninterrupted one.
  * <out>/RESTART.md is (re)written at every start with the exact command that resumes the run
  * stop file: if <out>/STOP exists when a checkpoint has just been saved, the run stops cleanly there; the file is
    renamed STOP_done_epoch<N> so the next start isn't stopped too
  * at the end (finished or stopped), every process waits for the others, shuts down its data-loading workers,
    closes TensorBoard and the process group, and exits

Settings come from config.yaml (train: section); command-line options override them.
Choose the GPUs with CUDA_VISIBLE_DEVICES, e.g.
    CUDA_VISIBLE_DEVICES=0,1,2,3 python training/train.py --config config.yaml --gpus 4
Resume after an interruption:
    CUDA_VISIBLE_DEVICES=0,1,2,3 python training/train.py --config config.yaml --gpus 4 --resume latest
"""
import argparse
import gc
import json
import math
import os
import platform
import random
import sys
import time
import weakref
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import yaml

# per-GPU batch, training crop and timm name for each model size (Wang et al.: BATCH_SIZES, RandomResizedCrop)
SIZES = {"s": (256, 300), "m": (96, 384), "l": (48, 384)}
PAPER_GPUS = 4  # Wang et al.'s WORLD_SIZE; the global batch is PAPER_GPUS * per-GPU batch

# ---------------------------------------------------------------- settings: config.yaml, then the command line
pre = argparse.ArgumentParser(add_help=False)
pre.add_argument("--config", default="config.yaml")
cfg_path = pre.parse_known_args()[0].config
with open(cfg_path) as f:
    CFG = yaml.safe_load(f)
W = CFG["work_dir"]
TC = CFG["train"]
SPLIT_DIR = os.path.join(W, CFG["split"]["out_dir"])
SRC_DIR = CFG["download"]["data_dir"].rstrip("/")
PNG_DIR = CFG["resize"]["dst_dir"].rstrip("/")

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                             parents=[pre])
ap.add_argument("--gpus", type=int, default=TC["gpus"], choices=[1, 2, 4],
                help="number of GPUs; gradient accumulation = 4 / gpus")
ap.add_argument("--model-size", default=TC["model_size"], choices=list(SIZES))
ap.add_argument("--root", default=W, help="folder that contains the resized images")
ap.add_argument("--train-list", default=os.path.join(SPLIT_DIR, "train_full.tsv"))
ap.add_argument("--classes", default=os.path.join(SPLIT_DIR, "classes.tsv"))
ap.add_argument("--out", default=os.path.join(W, TC["out_dir"]),
                help="checkpoints here, TensorBoard logs in <out>/tensorboard")
ap.add_argument("--resume", default=None,
                help="epoch number N of checkpoint_epochN.pth, or 'latest' (newest checkpoint)")
ap.add_argument("--epochs-head", type=int, default=TC["epochs_head"], help="Wang et al.: 5")
ap.add_argument("--epochs-full", type=int, default=TC["epochs_full"], help="Wang et al.: 495")
ap.add_argument("--ckpt-every", type=int, default=TC["ckpt_every"], help="Wang et al.: 5")
ap.add_argument("--latest-every", type=int, default=TC["latest_every"],
                help="checkpoint_latest.pth every N epochs between numbered checkpoints (0 = off)")
ap.add_argument("--seed", type=int, default=TC["seed"])
ap.add_argument("--total-workers", type=int, default=TC["total_workers"], help="data-loading workers over all GPUs")
ap.add_argument("--print-every", type=int, default=10, help="console line every N optimiser steps")
ap.add_argument("--tb-every", type=int, default=100, help="TensorBoard point every N optimiser steps (Wang et al.: 100)")
ap.add_argument("--port", default=str(TC["port"]), help="local port for DDP")
ap.add_argument("--no-compile", action="store_true", default=not TC.get("compile", True))
ap.add_argument("--check-files", action="store_true", help="run the missing-PNG check even when resuming")
ap.add_argument("--check-threads", type=int, default=64)
ap.add_argument("--plan", default=os.path.join(W, CFG["sanitise"]["plan"]),
                help="sanitation plan with final_label and kingdom columns (training accuracy per kingdom)")
ap.add_argument("--stop-file", default=None, help="stop after the next checkpoint if this file exists "
                                                  "(default <out>/STOP)")
# smoke-test options (leave at defaults for a real run)
ap.add_argument("--subset", type=int, default=0, help="SMOKE TEST: use N random images (seeded) instead of all")
ap.add_argument("--max-steps", type=int, default=0, help="SMOKE TEST: stop each epoch after N optimiser steps")
args = ap.parse_args()

PER_GPU_BATCH, CROP = SIZES[args.model_size]
ACCUM = PAPER_GPUS // args.gpus
GLOBAL_BATCH = args.gpus * PER_GPU_BATCH * ACCUM
BASE_LR = 1e-6 * GLOBAL_BATCH / 16
WORKERS_PER_GPU = max(1, args.total_workers // args.gpus)
EPOCHS = [args.epochs_head, args.epochs_full]
TOTAL_EPOCHS = sum(EPOCHS)
OUT = Path(args.out)
TIMM_NAME = f"tf_efficientnetv2_{args.model_size}.in21k"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------- data list (main process, before spawn)
def to_png(rel):
    """data/<folder>/<file>.<ext>  ->  data_512/<folder>/<file>.png"""
    if not rel.startswith(SRC_DIR + "/"):
        raise ValueError(f"unexpected path in list: {rel!r}")
    stem = os.path.splitext(rel[len(SRC_DIR) + 1:])[0]
    return PNG_DIR + "/" + stem + ".png"


def read_list():
    with open(args.classes, encoding="utf-8") as f:
        n_classes = sum(1 for line in f if line.strip()) - 1  # header
    paths, labels = [], []
    with open(args.train_list, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            rel, idx = line.split("\t")
            paths.append(to_png(rel))
            labels.append(int(idx))
    labels = np.asarray(labels, dtype=np.int64)
    if labels.min() < 0 or labels.max() >= n_classes:
        sys.exit(f"ERROR: class index out of range 0..{n_classes - 1} in {args.train_list}")
    if args.subset:
        rng = np.random.default_rng(args.seed)
        keep = np.sort(rng.choice(len(paths), size=min(args.subset, len(paths)), replace=False))
        paths = [paths[i] for i in keep]
        labels = labels[keep]
    # numpy byte strings: no per-item Python objects, so forked workers don't copy the list
    return np.array([p.encode("utf-8") for p in paths]), labels, n_classes


def check_files(paths):
    root = args.root
    total = len(paths)
    t0 = time.time()
    missing = []

    def exists(b):
        p = os.path.join(root, b.decode("utf-8"))
        return None if os.path.isfile(p) else p

    log(f"checking that {total:,} PNGs exist ({args.check_threads} threads)...")
    step = max(1, total // 20)
    with ThreadPoolExecutor(args.check_threads) as ex:
        for i, r in enumerate(ex.map(exists, paths, chunksize=1000), 1):
            if r is not None:
                missing.append(r)
            if i % step == 0 or i == total:
                el = time.time() - t0
                log(f"  {i:,}/{total:,} checked ({100 * i / total:.0f}%), {len(missing):,} missing, "
                    f"{el / 60:.1f} min elapsed, ~{el / i * (total - i) / 60:.1f} min left")
    if missing:
        f = OUT / "missing_pngs.txt"
        f.write_text("\n".join(missing) + "\n", encoding="utf-8")
        sys.exit(f"ERROR: {len(missing):,} PNGs missing; list written to {f}. Not starting.")
    log(f"all {total:,} PNGs present ({(time.time() - t0) / 60:.1f} min)")


# ---------------------------------------------------------------- training-accuracy logging
# Only counts and logs; never changes the model, the optimiser, the data order or any random numbers.
BIN_NAMES = ["1-4", "5-9", "10-19", "20-49", "50+"]  # training observations per class (Wang et al., Fig. 4)
BIN_LOWER = [1, 5, 10, 20, 50]


def class_groups(n_classes):
    """Per class: frequency-bin index (by training observations in --train-list) and kingdom index (from --plan).
    Uses the full training list, also with --subset, so the bins are the real ones."""
    import csv
    # training observations per class: file names are <obs_id>-<photo_id>.<ext>
    obs = [set() for _ in range(n_classes)]
    with open(args.train_list, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            rel, idx = line.split("\t")
            obs[int(idx)].add(os.path.basename(rel).split("-")[0])
    n_obs = np.array([len(s) for s in obs], dtype=np.int64)
    del obs
    cls_bin = np.zeros(n_classes, dtype=np.int64)
    for b, lo in enumerate(BIN_LOWER):
        cls_bin[n_obs >= lo] = b
    # kingdom of each class label (classes.tsv: index, label, ...; plan: KEEP / MERGE rows, final_label -> kingdom)
    with open(args.classes, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    labels = {int(r["index"]): r["label"] for r in rows}
    king_of_label, conflicts = {}, 0
    try:
        with open(args.plan, encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                if r["action"] not in ("KEEP", "MERGE"):
                    continue
                k = (r["kingdom"] or "").strip() or "Unknown"
                old = king_of_label.setdefault(r["final_label"], k)
                conflicts += old != k
    except (OSError, KeyError) as e:  # logging must never stop the run: fall back to "Unknown"
        log(f"WARNING: kingdoms not read from {args.plan} ({e!r}); all classes counted as Unknown")
    names = sorted(set(king_of_label.get(labels[i], "Unknown") for i in range(n_classes)))
    k_index = {k: j for j, k in enumerate(names)}
    cls_king = np.array([k_index[king_of_label.get(labels[i], "Unknown")] for i in range(n_classes)],
                        dtype=np.int64)
    n_unknown = sum(1 for i in range(n_classes) if labels[i] not in king_of_label)
    log("training-accuracy groups: classes per bin "
        + ", ".join(f"{n} {int((cls_bin == b).sum()):,}" for b, n in enumerate(BIN_NAMES))
        + "; classes per kingdom "
        + ", ".join(f"{k} {int((cls_king == j).sum()):,}" for j, k in enumerate(names))
        + f"; {n_unknown} classes without a kingdom, {conflicts} kingdom conflicts in the plan")
    return cls_bin, cls_king, names


class TrainAcc:
    """Counts correct training predictions on the device, without synchronising; summed over GPUs once per epoch.
    Layout of the counter: [images, top-1, top-5, images per bin, top-1 per bin, images per kingdom,
    top-1 per kingdom]."""

    def __init__(self, torch, dev, cls_bin, cls_king, king_names):
        self.torch, self.names = torch, king_names
        self.nb, self.nk = len(BIN_NAMES), len(king_names)
        self.bin = torch.as_tensor(cls_bin, device=dev)
        self.king = torch.as_tensor(cls_king, device=dev)
        self.c = torch.zeros(3 + 2 * self.nb + 2 * self.nk, dtype=torch.int64, device=dev)

    def update(self, out, y):
        torch = self.torch
        with torch.no_grad():
            k = min(5, out.shape[1])
            hit = out.detach().topk(k, dim=1).indices == y.unsqueeze(1)
            c1 = hit[:, 0].long()
            nb, nk = self.nb, self.nk
            self.c[0] += y.numel()
            self.c[1] += c1.sum()
            self.c[2] += hit.any(dim=1).long().sum()
            b, kg = self.bin[y], self.king[y]
            self.c[3:3 + nb].index_add_(0, b, torch.ones_like(c1))
            self.c[3 + nb:3 + 2 * nb].index_add_(0, b, c1)
            self.c[3 + 2 * nb:3 + 2 * nb + nk].index_add_(0, kg, torch.ones_like(c1))
            self.c[3 + 2 * nb + nk:].index_add_(0, kg, c1)

    def epoch_end(self, dist, writer, epoch):
        """Called by every rank at the end of an epoch: sum over GPUs, log (rank 0), reset."""
        dist.all_reduce(self.c)
        c = self.c.tolist()
        self.c.zero_()
        if writer is None or c[0] == 0:
            return
        nb, nk = self.nb, self.nk

        def pct(a, n):
            return 100.0 * a / n if n else float("nan")

        writer.add_scalar("train_acc/top1", pct(c[1], c[0]), epoch)
        writer.add_scalar("train_acc/top5", pct(c[2], c[0]), epoch)
        writer.add_scalar("train_acc/images", c[0], epoch)
        parts = []
        for b, name in enumerate(BIN_NAMES):
            if c[3 + b]:
                writer.add_scalar(f"train_acc_bin/{name}", pct(c[3 + nb + b], c[3 + b]), epoch)
                parts.append(f"{name} {pct(c[3 + nb + b], c[3 + b]):.2f}")
        kparts = []
        for j, name in enumerate(self.names):
            n = c[3 + 2 * nb + j]
            if n:
                writer.add_scalar(f"train_acc_kingdom/{name}", pct(c[3 + 2 * nb + nk + j], n), epoch)
                kparts.append(f"{name} {pct(c[3 + 2 * nb + nk + j], n):.2f}")
        writer.flush()
        log(f"epoch {epoch} training accuracy (augmented images, {c[0]:,}): top-1 {pct(c[1], c[0]):.2f}, "
            f"top-5 {pct(c[2], c[0]):.2f}; by bin: {', '.join(parts)}; by kingdom: {', '.join(kparts)}")


def purge_step_for_resume(start_epoch, steps_per_epoch):
    """Global step from which TensorBoard drops older points when resuming (the steps logged after the resumed
    checkpoint by the run that was stopped). Epoch-level tags use step = epoch and are far below this."""
    return None if args.resume is None else start_epoch * steps_per_epoch + 1


def stop_requested(dist, torch, dev, main, epoch):
    """After a checkpoint: does the stop file exist? Rank 0 decides, all ranks follow. Renames the file."""
    f = Path(args.stop_file) if args.stop_file else OUT / "STOP"
    flag = torch.tensor([1 if (main and f.exists()) else 0], device=dev)
    dist.all_reduce(flag)
    if int(flag.item()) and main:
        f.rename(f.with_name(f"{f.name}_done_epoch{epoch}"))
        log(f"stop file {f} found after checkpoint {epoch}: stopping cleanly (renamed to {f.name}_done_epoch{epoch})")
    return bool(int(flag.item()))


# ---------------------------------------------------------------- dataset (module level so workers can use it)
class ListDataset:
    """(path, label) pairs from the split list; images opened like torchvision's default loader."""

    def __init__(self, root, paths, labels, tf):
        self.root, self.paths, self.labels, self.tf = root, paths, labels, tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        from PIL import Image
        with Image.open(os.path.join(self.root, self.paths[i].decode("utf-8"))) as im:
            img = im.convert("RGB")
        return self.tf(img), int(self.labels[i])


# ---------------------------------------------------------------- worker process (one per GPU)
def train(rank, paths, labels, n_classes, groups, resume):
    # groups: (bin, kingdom, kingdom names) per class; resume: (epoch, checkpoint path) or None
    import timm
    import torch
    import torch.distributed as dist
    import torch.nn as nn
    import torchvision.transforms as T
    from torch.optim import RMSprop
    from torch.utils.data import DataLoader
    from torch.utils.data.distributed import DistributedSampler

    dev = torch.device("cuda", rank)
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = args.port
    dist.init_process_group("nccl", rank=rank, world_size=args.gpus, device_id=dev)
    torch.cuda.set_device(dev)
    torch.backends.cudnn.benchmark = True  # as Wang et al.
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)  # same head initialisation on every rank (DDP also broadcasts rank 0's)
    main = rank == 0

    tf = T.Compose([
        T.RandomResizedCrop(CROP),
        T.RandomHorizontalFlip(),
        T.AutoAugment(),
        T.ToTensor(),
        T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])
    ds = ListDataset(args.root, paths, labels, tf)
    sampler = DistributedSampler(ds, num_replicas=args.gpus, rank=rank, shuffle=True, seed=args.seed)
    # per-rank generator: each rank's workers get their own augmentation random numbers
    gen = torch.Generator().manual_seed(args.seed * 1000 + rank)
    loader = DataLoader(ds, batch_size=PER_GPU_BATCH, sampler=sampler, num_workers=WORKERS_PER_GPU,
                        pin_memory=True, persistent_workers=WORKERS_PER_GPU > 0, generator=gen,
                        multiprocessing_context="fork")  # fork: workers share the path list instead of copying it
    micro_per_epoch = len(loader)
    steps_per_epoch = math.ceil(micro_per_epoch / ACCUM)  # optimiser steps per epoch
    if args.max_steps:
        steps_per_epoch = min(steps_per_epoch, args.max_steps)

    start_epoch = 0 if args.resume is None else resume[0]
    ckpt = None
    if args.resume is not None:
        ckpt = torch.load(resume[1], map_location=dev)
        if ckpt["epoch"] != resume[0]:
            raise RuntimeError(f"checkpoint {resume[1]} says epoch {ckpt['epoch']}, expected {resume[0]}")

    model = timm.create_model(TIMM_NAME, pretrained=args.resume is None, num_classes=n_classes).to(dev)
    if ckpt is not None:
        model.load_state_dict(ckpt["model"])
    net = model  # the plain network; checkpoints save net.state_dict()
    use_compile = not args.no_compile

    def wrap(find_unused):
        """DDP around the plain network, then torch.compile (unless switched off)."""
        d = nn.parallel.DistributedDataParallel(net, device_ids=[rank], find_unused_parameters=find_unused)
        return d, (torch.compile(d) if use_compile else d)

    # Wang et al.: find_unused_parameters=True while the backbone is frozen (and False when resuming into stage 2)
    wrapped_stage = 0 if start_epoch < EPOCHS[0] else 1
    ddp, model = wrap(find_unused=wrapped_stage == 0)
    criterion = nn.CrossEntropyLoss().to(dev)
    scaler = torch.amp.GradScaler("cuda")
    if ckpt is not None and "scaler" in ckpt:
        scaler.load_state_dict(ckpt["scaler"])
    tacc = TrainAcc(torch, dev, *groups)

    writer = None
    if main:
        from torch.utils.tensorboard import SummaryWriter
        purge = purge_step_for_resume(start_epoch, steps_per_epoch)
        writer = SummaryWriter(str(OUT / "tensorboard"), purge_step=purge)
        if purge is not None:
            log(f"TensorBoard: points from global step {purge:,} on (after checkpoint {start_epoch}) are discarded")
        log(f"model {TIMM_NAME}, {n_classes:,} classes, {len(ds):,} images, gpus {args.gpus}, "
            f"accumulation {ACCUM}, per-GPU batch {PER_GPU_BATCH}, global batch {GLOBAL_BATCH}, "
            f"base lr {BASE_LR:.3g}, {WORKERS_PER_GPU} workers/GPU, {steps_per_epoch:,} steps/epoch, "
            f"compile {'on' if use_compile else 'off'}")

    def save(epoch, optimizer, name=None):  # name: e.g. checkpoint_latest.pth
        if main:
            path = OUT / (name or f"checkpoint_epoch{epoch}.pth")
            tmp = path.with_name(path.name + ".tmp")
            torch.save({"epoch": epoch, "model": net.state_dict(), "optim": optimizer.state_dict(),
                        "scaler": scaler.state_dict(), "args": vars(args)}, tmp)
            os.replace(tmp, path)  # never leaves a half-written checkpoint
            log(f"saved {path}")
        dist.barrier()

    def grad_check(stage):
        """First optimiser step of a stage: trainable tensors must have gradients, frozen ones must not."""
        trainable = [(n, p) for n, p in net.named_parameters() if p.requires_grad]
        frozen = [(n, p) for n, p in net.named_parameters() if not p.requires_grad]
        missing = [n for n, p in trainable if p.grad is None]
        leaked = [n for n, p in frozen if p.grad is not None]
        zero = sum(1 for n, p in trainable if p.grad is not None and not bool(p.grad.any()))
        bad = torch.tensor([len(missing), len(leaked)], device=dev)
        dist.all_reduce(bad)  # every rank learns whether any rank failed, so all stop together
        if main:
            log(f"gradient check, stage {stage + 1}: {len(trainable) - len(missing)}/{len(trainable)} trainable "
                f"tensors have gradients ({zero} all-zero); {len(frozen)} frozen tensors, {len(leaked)} with "
                f"gradients; all ranks: {int(bad[0])} missing, {int(bad[1])} leaked")
        if int(bad.sum()):
            if main:
                (OUT / "grad_check_failed.txt").write_text(
                    "missing:\n" + "\n".join(missing) + "\nleaked:\n" + "\n".join(leaked) + "\n")
            raise RuntimeError(f"gradient check failed in stage {stage + 1} "
                               f"(details in {OUT / 'grad_check_failed.txt'}); stopping")

    # start frozen, as Wang et al.
    net.requires_grad_(False)
    epoch_base = 0
    stopping = False
    for stage, n_ep in enumerate(EPOCHS):
        if stage == 0:
            net.classifier.requires_grad_(True)
        else:
            net.requires_grad_(True)
        stage_end = epoch_base + n_ep
        if start_epoch >= stage_end:  # this stage is already done
            epoch_base = stage_end
            continue
        if stage > 0 and wrapped_stage == 0:
            # the stage-1 DDP/compiled graph must not be reused once the backbone is unfrozen
            old = weakref.ref(ddp)
            del model, ddp
            if use_compile:
                torch._dynamo.reset()
            gc.collect()
            ddp, model = wrap(find_unused=False)
            wrapped_stage = stage
            if main:
                log(f"stage {stage + 1}: DDP rebuilt (find_unused_parameters=False)"
                    + (", compile cache cleared and model recompiled" if use_compile else "")
                    + ("; WARNING: old DDP object still alive" if old() is not None else ""))
        check_pending = True
        optimizer = RMSprop([p for p in net.parameters() if p.requires_grad], lr=BASE_LR,
                            alpha=0.9, eps=1e-8, weight_decay=1e-5, momentum=0.9)
        # the saved optimiser belongs to this stage only if we resume inside it (Wang et al.'s rule)
        if ckpt is not None and epoch_base < start_epoch < stage_end:
            optimizer.load_state_dict(ckpt["optim"])
        if ckpt is not None:  # everything needed from the loaded checkpoint has been applied: free it
            ckpt = None
            gc.collect()
            torch.cuda.empty_cache()
        if stage == 0 and args.resume is None:
            save(0, optimizer)  # Wang et al.: checkpoint_epoch0.pth before training

        for epoch in range(max(epoch_base, start_epoch), stage_end):
            model.train()
            sampler.set_epoch(epoch)
            t_epoch = t_int = time.time()
            torch.cuda.reset_peak_memory_stats(dev)
            step = micro = 0
            loss_sum = torch.zeros((), device=dev)
            int_loss, int_n, epoch_loss, epoch_n, int_imgs = 0.0, 0, 0.0, 0, 0
            optimizer.zero_grad(set_to_none=True)
            for x, y in loader:
                x = x.to(dev, non_blocking=True)
                y = y.to(dev, non_blocking=True)
                last_micro = (micro + 1) % ACCUM == 0 or micro + 1 == micro_per_epoch
                ctx = model.no_sync() if (ACCUM > 1 and not last_micro) else _null()
                with ctx:
                    with torch.amp.autocast("cuda"):
                        out = model(x)
                        loss = criterion(out, y)
                    scaler.scale(loss / ACCUM).backward()
                loss_sum += loss.detach() / ACCUM
                tacc.update(out, y)
                int_imgs += x.shape[0]
                micro += 1
                if not last_micro:
                    continue
                if check_pending:
                    grad_check(stage)
                    check_pending = False
                for g in optimizer.param_groups:  # Wang et al.'s LambdaLR, computed directly
                    g["lr"] = BASE_LR * 0.99 ** (epoch + step / steps_per_epoch)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                if step % args.print_every == 0 or step % args.tb_every == 0 or step == steps_per_epoch:
                    lv = loss_sum.item()  # this rank's loss for this optimiser step
                else:
                    lv = None
                loss_sum.zero_()
                if lv is not None:
                    int_loss += lv
                    int_n += 1
                    epoch_loss += lv
                    epoch_n += 1
                if main and lv is not None:
                    gstep = epoch * steps_per_epoch + step
                    if step % args.print_every == 0:
                        el = time.time() - t_int
                        ips = int_imgs * args.gpus / el
                        mem = torch.cuda.max_memory_reserved(dev) / 2**30
                        log(f"epoch {epoch} step {step}/{steps_per_epoch} loss {lv:.4f} "
                            f"lr {optimizer.param_groups[0]['lr']:.3e} {ips:,.0f} img/s peak mem {mem:.1f} GiB")
                        t_int, int_imgs = time.time(), 0
                    if step % args.tb_every == 0:
                        writer.add_scalar("train/loss", lv, gstep)
                        writer.add_scalar("train/loss_avg", int_loss / int_n, gstep)
                        writer.add_scalar("train/lr", optimizer.param_groups[0]["lr"], gstep)
                        writer.add_scalar("system/peak_mem_GiB", torch.cuda.max_memory_reserved(dev) / 2**30, gstep)
                        int_loss, int_n = 0.0, 0
                if step >= steps_per_epoch:
                    break
            # end of epoch
            dt = time.time() - t_epoch
            mem = torch.cuda.max_memory_reserved(dev) / 2**30
            print(f"{time.strftime('%H:%M:%S')} rank {rank} epoch {epoch} done in {dt / 60:.1f} min, "
                  f"peak GPU memory {mem:.1f} GiB", flush=True)
            if main:
                imgs = step * GLOBAL_BATCH
                writer.add_scalar("epoch/time_min", dt / 60, epoch)
                writer.add_scalar("epoch/img_per_s", imgs / dt, epoch)
                if epoch_n:
                    writer.add_scalar("epoch/loss_sampled_mean", epoch_loss / epoch_n, epoch)
                writer.flush()
            tacc.epoch_end(dist, writer, epoch)
            if (epoch + 1) % args.ckpt_every == 0 or epoch + 1 == TOTAL_EPOCHS:
                save(epoch + 1, optimizer)
                if stop_requested(dist, torch, dev, main, epoch + 1):
                    stopping = True
                    break
            elif args.latest_every and (epoch + 1) % args.latest_every == 0:
                save(epoch + 1, optimizer, name="checkpoint_latest.pth")
        epoch_base = stage_end
        if stopping:
            break

    # ---- shutdown: all ranks finish together, then release workers, TensorBoard and the process group
    dist.barrier()
    if writer:
        writer.close()
    it = getattr(loader, "_iterator", None)  # persistent data-loading workers
    if it is not None:
        it._shutdown_workers()
    del loader
    dist.destroy_process_group()
    if main:
        log("training " + ("stopped by the stop file" if stopping else "finished") + "; all processes exiting")
    sys.stdout.flush()
    sys.stderr.flush()
    # Everything is written and closed. Exit at once so that no library teardown (forked loader workers, NCCL,
    # compiled-graph caches) can keep the process and its GPU memory alive.
    os._exit(0)


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


# ---------------------------------------------------------------- resume and restart helpers
def resolve_resume():
    """--resume N -> checkpoint_epochN.pth; --resume latest -> the newest of checkpoint_latest.pth and
    checkpoint_epoch<N>.pth (epoch read from the file name, or from inside checkpoint_latest.pth; on a tie the
    numbered checkpoint). Returns (epoch, path) or None. train() checks the epoch stored in the file again."""
    import re
    import torch
    if args.resume is None:
        return None
    if args.resume != "latest":
        try:
            n = int(args.resume)
        except ValueError:
            sys.exit(f"ERROR: --resume must be an epoch number or 'latest', not {args.resume!r}")
        p = OUT / f"checkpoint_epoch{n}.pth"
        if not p.exists():
            sys.exit(f"ERROR: {p} not found")
        return n, str(p)
    cands = []
    for p in OUT.glob("checkpoint_epoch*.pth"):
        m = re.fullmatch(r"checkpoint_epoch(\d+)\.pth", p.name)
        if m:
            cands.append((int(m.group(1)), 1, str(p)))
    lp = OUT / "checkpoint_latest.pth"
    if lp.exists():
        cands.append((int(torch.load(lp, map_location="cpu")["epoch"]), 0, str(lp)))
    if not cands:
        sys.exit(f"ERROR: --resume latest, but there is no checkpoint in {OUT}")
    e, _, p = max(cands)
    log(f"--resume latest: epoch {e} from {p}")
    return e, p


def write_restart_note():
    """<out>/RESTART.md: the command that resumes this run (same options, --resume latest), written atomically."""
    import shlex
    argv, skip = [], False
    for a in sys.argv[1:]:
        if skip:
            skip = False
            continue
        if a == "--resume":
            skip = True
            continue
        if a.startswith("--resume="):
            continue
        argv.append(a)
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    cmd = ((f"CUDA_VISIBLE_DEVICES={cvd} " if cvd is not None else "")
           + f"{shlex.quote(sys.executable)} {shlex.quote(os.path.abspath(sys.argv[0]))} "
           + " ".join(shlex.quote(a) for a in argv) + " --resume latest")
    log_path = shlex.quote(str(OUT / "console.log"))
    text = (f"# Resuming this run after a restart\n\n"
            f"Written {time.strftime('%Y-%m-%d %H:%M:%S')} on {platform.node()} by {os.path.basename(sys.argv[0])} "
            f"(at every start).\n\n"
            f"1. Check that the run is not still going and the GPUs are free: `nvidia-smi`\n"
            f"2. In a terminal that stays open (e.g. tmux or screen), run (console appended to "
            f"{OUT / 'console.log'}):\n\n"
            f"```bash\n{cmd} 2>&1 | tee -a {log_path}\n```\n\n"
            f"`--resume latest` takes the newest of checkpoint_latest.pth and checkpoint_epoch<N>.pth.\n")
    tmp = OUT / "RESTART.md.tmp"
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, OUT / "RESTART.md")
    log(f"restart command written to {OUT / 'RESTART.md'}")


# ---------------------------------------------------------------- main
if __name__ == "__main__":
    import torch
    import torch.multiprocessing as mp

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "tensorboard").mkdir(exist_ok=True)
    if torch.cuda.device_count() < args.gpus:
        sys.exit(f"ERROR: --gpus {args.gpus} but only {torch.cuda.device_count()} visible "
                 f"(set CUDA_VISIBLE_DEVICES)")
    resume = resolve_resume()  # (epoch, path) or None
    if args.resume is None and (any(OUT.glob("checkpoint_epoch*.pth")) or (OUT / "checkpoint_latest.pth").exists()):
        sys.exit(f"ERROR: {OUT} already has checkpoints; use --resume N or --resume latest, or another --out")

    paths, labels, n_classes = read_list()
    log(f"{len(paths):,} images, {n_classes:,} classes from {args.train_list}")
    if args.resume is None or args.check_files:
        check_files(paths)
    groups = class_groups(n_classes)

    import timm, torchvision  # noqa: E401  (versions for the record)
    run_cfg = dict(vars(args), accumulation=ACCUM, global_batch=GLOBAL_BATCH, base_lr=BASE_LR,
                   workers_per_gpu=WORKERS_PER_GPU, timm_name=TIMM_NAME, n_images=len(paths), n_classes=n_classes,
                   torch=torch.__version__, torchvision=torchvision.__version__, timm=timm.__version__,
                   python=platform.python_version(), host=platform.node(),
                   cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
                   started=time.strftime("%Y-%m-%d %H:%M:%S"))
    name = f"run_config_{time.strftime('%Y%m%d_%H%M%S')}.json"
    (OUT / name).write_text(json.dumps(run_cfg, indent=2))
    log(f"config written to {OUT / name}")
    write_restart_note()

    os.environ.setdefault("TORCH_NCCL_BLOCKING_WAIT", "1")  # Wang et al. set NCCL_BLOCKING_WAIT=1 (old name)
    mp.spawn(train, args=(paths, labels, n_classes, groups, resume), nprocs=args.gpus)
    log("all training processes have exited")
