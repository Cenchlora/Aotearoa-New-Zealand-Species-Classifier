#!/usr/bin/env python3
"""
export_onnx.py -- export one training checkpoint to ONNX for a mobile app (ONNX Runtime) and check the ONNX file
against the PyTorch model.

  * checkpoint: the last checkpoint_epoch<N>.pth of the training run, or the epoch set in export.epoch / --epoch
  * interface: input float32 [1, 3, 384, 384] (fixed), output = raw logits [1, n_classes]; no softmax in the
    model (the app applies it); opset 17; PyTorch's non-dynamo exporter. The exporter leaves the output's batch
    dimension symbolic; it is set to 1 to match the fixed input (the computation is not changed).
  * check: seeded test images (default 2,000), ONNX Runtime on the CPU vs the PyTorch model on the CPU;
    preprocessing as in evaluation: Resize(416) -> CenterCrop(384) -> ToTensor -> Normalize(0.5, 0.5).
    Also compared with the evaluation's per-image CSV (test_epoch<N>.csv) where it exists.

The checkpoint is only read; the script refuses to overwrite the ONNX file or the report.
Writes: <export.out_dir>/species_classifier_ep<N>_fp32_<crop>_<crop>.onnx and <same name>.check.json

    python export/export_onnx.py --config config.yaml [--epoch N]
"""
import argparse
import csv
import hashlib
import json
import os
import platform
import re
import sys
import time
from pathlib import Path

import numpy as np
import yaml

pre = argparse.ArgumentParser(add_help=False)
pre.add_argument("--config", default="config.yaml")
with open(pre.parse_known_args()[0].config) as f:
    CFG = yaml.safe_load(f)
W = CFG["work_dir"]
XC = CFG["export"]
EC = CFG["evaluate"]
SPL = os.path.join(W, CFG["split"]["out_dir"])
SRC_DIR = CFG["download"]["data_dir"].rstrip("/")
PNG_DIR = CFG["resize"]["dst_dir"].rstrip("/")

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                             parents=[pre])
ap.add_argument("--ckpt-dir", default=os.path.join(W, CFG["train"]["out_dir"]))
ap.add_argument("--epoch", type=int, default=XC.get("epoch"),
                help="checkpoint epoch to export (default: export.epoch, or the last checkpoint if that is empty)")
ap.add_argument("--classes", default=f"{SPL}/classes.tsv")
ap.add_argument("--test-list", default=f"{SPL}/test.tsv")
ap.add_argument("--root", default=W, help="folder that contains the resized images")
ap.add_argument("--eval-dir", default=os.path.join(W, EC["out_dir"]),
                help="evaluation output folder (its test_epoch<N>.csv is compared when present)")
ap.add_argument("--out-dir", default=os.path.join(W, XC["out_dir"]))
ap.add_argument("--model", default=f"tf_efficientnetv2_{CFG['train']['model_size']}")
ap.add_argument("--size", type=int, default=EC["crop"])
ap.add_argument("--resize", type=int, default=EC["resize"])
ap.add_argument("--opset", type=int, default=XC["opset"])
ap.add_argument("--check-n", type=int, default=XC["check_images"])
ap.add_argument("--seed", type=int, default=XC["seed"])
args = ap.parse_args()


def log(*a):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), *a, flush=True)


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def pick_checkpoint():
    have = {}
    for p in Path(args.ckpt_dir).glob("checkpoint_epoch*.pth"):
        m = re.fullmatch(r"checkpoint_epoch(\d+)\.pth", p.name)
        if m:
            have[int(m.group(1))] = p
    if not have:
        sys.exit(f"ERROR: no checkpoint_epoch<N>.pth in {args.ckpt_dir}")
    epoch = max(have) if args.epoch is None else int(args.epoch)
    if epoch not in have:
        sys.exit(f"ERROR: no checkpoint for epoch {epoch} in {args.ckpt_dir} (have {sorted(have)[:5]}...)")
    return epoch, str(have[epoch])


def main():
    import onnx
    import onnxruntime as ort
    import timm
    import torch
    import torchvision.transforms as T
    from PIL import Image

    epoch, ckpt_path = pick_checkpoint()
    name = f"species_classifier_ep{epoch}_fp32_{args.size}_{args.size}.onnx"
    out_dir = Path(args.out_dir)
    onnx_path = out_dir / name
    report_path = out_dir / (name + ".check.json")
    for p in (onnx_path, report_path):
        if p.exists():
            sys.exit(f"ERROR: exists already, not overwriting: {p}")
    out_dir.mkdir(parents=True, exist_ok=True)

    # classes
    with open(args.classes, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    n_classes = len(rows)
    if [int(r["index"]) for r in rows] != list(range(n_classes)):
        sys.exit(f"ERROR: {args.classes} indices are not 0..{n_classes - 1}")
    log(f"classes: {n_classes:,} ({args.classes})")

    # model from the checkpoint (weights only)
    torch.set_grad_enabled(False)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if ck.get("epoch") != epoch:
        sys.exit(f"ERROR: {ckpt_path} says epoch {ck.get('epoch')}, expected {epoch}")
    model = timm.create_model(args.model, pretrained=False, num_classes=n_classes)
    model.load_state_dict(ck["model"])  # strict
    del ck
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    log(f"checkpoint {ckpt_path} (epoch {epoch}, md5 {md5(ckpt_path)}): {n_params:,} parameters")

    # export
    dummy = torch.zeros(1, 3, args.size, args.size, dtype=torch.float32)
    tmp = out_dir / (name + ".tmp")
    torch.onnx.export(model, (dummy,), str(tmp), input_names=["input"], output_names=["logits"],
                      opset_version=args.opset, do_constant_folding=True, dynamo=False)
    m = onnx.load(str(tmp))
    # the exporter leaves the output's batch dimension symbolic; the input is fixed at 1, so declare 1
    fixed_dims = []
    for v in m.graph.output:
        d0 = v.type.tensor_type.shape.dim[0]
        if not d0.HasField("dim_value"):
            fixed_dims.append(f"{v.name}: {d0.dim_param!r} -> 1")
            d0.ClearField("dim_param")
            d0.dim_value = 1
    if fixed_dims:
        onnx.save(m, str(tmp))
        log("declared output batch dimension set to 1: " + "; ".join(fixed_dims))
    onnx.checker.check_model(m)

    def shape(v):
        return [d.dim_value if d.HasField("dim_value") else d.dim_param for d in v.type.tensor_type.shape.dim]

    ins = [(v.name, shape(v)) for v in m.graph.input]
    outs = [(v.name, shape(v)) for v in m.graph.output]
    opsets = {o.domain or "ai.onnx": o.version for o in m.opset_import}
    del m
    if ins != [("input", [1, 3, args.size, args.size])] or outs != [("logits", [1, n_classes])]:
        sys.exit(f"ERROR: unexpected ONNX interface: inputs {ins}, outputs {outs} (left as {tmp})")
    os.replace(tmp, onnx_path)
    onnx_md5 = md5(onnx_path)
    log(f"ONNX written: {onnx_path} ({onnx_path.stat().st_size:,} bytes, md5 {onnx_md5}); "
        f"inputs {ins}; outputs {outs}; opsets {opsets}")

    # check on seeded test images: ONNX Runtime (CPU) vs PyTorch (CPU)
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    with open(args.test_list, encoding="utf-8") as f:
        test = [line.rstrip("\n").split("\t") for line in f if line.strip()]
    pick = np.sort(np.random.default_rng(args.seed).choice(len(test), size=min(args.check_n, len(test)),
                                                           replace=False))
    tf = T.Compose([T.Resize(args.resize), T.CenterCrop(args.size), T.ToTensor(),
                    T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])])
    eval_csv = os.path.join(args.eval_dir, f"test_epoch{epoch}.csv")
    gpu_pred = None
    if os.path.exists(eval_csv):
        with open(eval_csv, encoding="utf-8") as f:
            next(f)
            gpu_pred = np.array([int(line.split(",")[1]) for line in f], dtype=np.int64)
        if len(gpu_pred) != len(test):
            log(f"WARNING: {eval_csv} has {len(gpu_pred):,} rows, test list {len(test):,}; not compared")
            gpu_pred = None

    max_abs, sum_abs, max_prob = 0.0, 0.0, 0.0
    agree1 = agree5 = c_torch = c_onnx = agree_gpu = 0
    t0 = time.time()
    for j, i in enumerate(pick, 1):
        rel, lab = test[i]
        lab = int(lab)
        path = os.path.join(args.root, PNG_DIR, os.path.splitext(rel[len(SRC_DIR) + 1:])[0] + ".png")
        with Image.open(path) as im:
            x = tf(im.convert("RGB")).unsqueeze(0)
        a = model(x)[0].numpy().astype(np.float64)
        out = sess.run(["logits"], {"input": x.numpy()})[0]
        if out.shape != (1, n_classes):
            sys.exit(f"ERROR: ONNX Runtime returned shape {out.shape}, expected (1, {n_classes})")
        b = out[0].astype(np.float64)
        d = np.abs(a - b)
        max_abs = max(max_abs, float(d.max()))
        sum_abs += float(d.mean())
        pa = np.exp(a - a.max()); pa /= pa.sum()
        pb = np.exp(b - b.max()); pb /= pb.sum()
        max_prob = max(max_prob, float(np.abs(pa - pb).max()))
        ta, tb = int(a.argmax()), int(b.argmax())
        agree1 += ta == tb
        agree5 += set(np.argsort(-a)[:5].tolist()) == set(np.argsort(-b)[:5].tolist())
        c_torch += ta == lab
        c_onnx += tb == lab
        if gpu_pred is not None:
            agree_gpu += tb == int(gpu_pred[i])
        if j % 250 == 0 or j == len(pick):
            log(f"  checked {j:,}/{len(pick):,} images ({(time.time() - t0) / j:.2f} s/image)")

    n = len(pick)
    rep = {
        "checkpoint": ckpt_path, "epoch": epoch, "onnx": str(onnx_path), "onnx_md5": onnx_md5,
        "onnx_bytes": onnx_path.stat().st_size, "inputs": ins, "outputs": outs, "opsets": opsets,
        "n_classes": n_classes, "parameters": n_params,
        "preprocessing": f"Resize({args.resize}) -> CenterCrop({args.size}) -> ToTensor -> Normalize(0.5, 0.5)",
        "check_images": n, "seed": args.seed, "test_list": args.test_list,
        "max_abs_logit_diff": max_abs, "mean_abs_logit_diff": sum_abs / n, "max_abs_softmax_diff": max_prob,
        "top1_agreement": agree1, "top5_set_agreement": agree5,
        "top1_correct_pytorch": c_torch, "top1_correct_onnx": c_onnx,
        "top1_agreement_with_gpu_eval_csv": agree_gpu if gpu_pred is not None else None,
        "versions": {"python": platform.python_version(), "torch": torch.__version__, "timm": timm.__version__,
                     "onnx": onnx.__version__, "onnxruntime": ort.__version__},
        "host": platform.node(), "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    report_path.write_text(json.dumps(rep, indent=1))
    log(f"check on {n:,} images: max |logit diff| {max_abs:.3g}, mean {sum_abs / n:.3g}, max |softmax diff| "
        f"{max_prob:.3g}; top-1 agreement {agree1}/{n}, top-5 set agreement {agree5}/{n}; top-1 correct "
        f"PyTorch {c_torch}/{n} ({100 * c_torch / n:.2f}%), ONNX {c_onnx}/{n} ({100 * c_onnx / n:.2f}%)"
        + (f"; ONNX top-1 = GPU evaluation CSV for {agree_gpu}/{n}" if gpu_pred is not None else ""))
    log(f"report: {report_path}")


if __name__ == "__main__":
    main()
