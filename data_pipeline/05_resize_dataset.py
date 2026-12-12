#!/usr/bin/env python3
"""
05_resize_dataset.py -- resize every image so its SHORTER side is 512 px (aspect ratio kept), save as PNG.

  data/<species>/<name>.<ext>   ->   data_512/<species>/<name>.png     (file name stem preserved)

* reads the manifest (one path per line), never touches the originals
* resumable: finished files are skipped; each PNG is written to a temp name and renamed, so a crash or
  power cut never leaves a half-written .png behind
* EXIF rotation is applied (phone photos end up upright); all images are converted to 8-bit RGB
  (an animated GIF keeps its first frame)
* LANCZOS resampling; images with a shorter side below 512 are upscaled unless resize.upscale is false
* several machines can share the work with --shard K/N (every N-th manifest line starting at K)
* failures (unreadable files) are written to <logs_dir>/resize_failures_<K>of<N>.log; the split step
  leaves these files out

Check disk space first:   --estimate 300   encodes 300 random images in memory and projects the total size.
"""
import argparse
import io
import os
import random
import shutil
import socket
import sys
import time
from multiprocessing import Pool

import yaml
from PIL import Image, ImageOps

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--config", default="config.yaml")
ap.add_argument("--shard", default="0/1", help="K/N: process every N-th manifest line starting at line K")
ap.add_argument("--estimate", type=int, default=0, help="only estimate output size from N random images, then exit")
ap.add_argument("--limit", type=int, default=0, help="testing: stop after N files")
args = ap.parse_args()
with open(args.config) as f:
    cfg = yaml.safe_load(f)
rc = cfg["resize"]
W = cfg["work_dir"]
MANIFEST = os.path.join(W, cfg["manifest"])
SRC_DIR = cfg["download"]["data_dir"]          # folder name at the start of every manifest path
DST_DIR = rc["dst_dir"]
SIZE = int(rc["size"])
UPSCALE = bool(rc["upscale"])
WORKERS = int(rc.get("workers") or 0) or os.cpu_count() or 4
NICE = int(rc.get("nice", 10))
LOGS = os.path.join(W, cfg["logs_dir"])


def die(msg):
    sys.exit(f"ERROR: {msg}")


if not os.path.isdir(os.path.join(W, SRC_DIR)):
    die(f"folder '{os.path.join(W, SRC_DIR)}' not found")
if not os.path.isfile(MANIFEST):
    die(f"manifest '{MANIFEST}' not found")

HOST = socket.gethostname().split(".")[0]
if args.estimate:
    K, N = 0, 1
else:
    K, N = (int(x) for x in args.shard.split("/"))
if not 0 <= K < N:
    die(f"bad shard {K}/{N}")


def convert(src):
    with Image.open(src) as im:
        im = ImageOps.exif_transpose(im)
        im = im.convert("RGB")
        w, h = im.size
        s = min(w, h)
        if s == SIZE or (not UPSCALE and s < SIZE):
            return im.copy()
        if w <= h:
            new = (SIZE, max(1, round(h * SIZE / w)))
        else:
            new = (max(1, round(w * SIZE / h)), SIZE)
        return im.resize(new, Image.Resampling.LANCZOS)


def dst_path(rel):
    folder, name = os.path.split(rel)
    return os.path.join(W, DST_DIR, folder, os.path.splitext(name)[0] + ".png")


def work(path):
    """path: manifest line, <SRC_DIR>/<species>/<file>"""
    rel = os.path.relpath(path, SRC_DIR)
    dst = dst_path(rel)
    if os.path.exists(dst):
        return ("skip", path, "")
    try:
        out = convert(os.path.join(W, path))
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        tmp = f"{dst}.{os.getpid()}.tmp"
        out.save(tmp, format="PNG")
        os.replace(tmp, dst)
        return ("ok", path, "")
    except Exception as e:
        return ("fail", path, f"{type(e).__name__}: {e}")


def human(n):
    for u in ["B", "KB", "MB", "GB", "TB"]:
        if n < 1024 or u == "TB":
            return f"{n:.1f} {u}"
        n /= 1024


with open(MANIFEST, encoding="utf-8", errors="surrogateescape") as f:
    paths = [l.rstrip("\n") for l in f if l.strip()]
print(f"{len(paths):,} files in manifest", flush=True)

if args.estimate:
    random.seed(1)
    sample = random.sample(paths, min(args.estimate, len(paths)))
    src_bytes = dst_bytes = n = fails = 0
    t0 = time.time()
    for p in sample:
        try:
            out = convert(os.path.join(W, p))
            buf = io.BytesIO()
            out.save(buf, format="PNG")
            dst_bytes += buf.tell()
            src_bytes += os.stat(os.path.join(W, p)).st_size
            n += 1
        except Exception:
            fails += 1
    if not n:
        die("no image in the sample could be read")
    sec = (time.time() - t0) / n
    print(f"sampled {n} images ({fails} unreadable)")
    print(f"mean original  : {human(src_bytes / n)}")
    print(f"mean {SIZE}px PNG : {human(dst_bytes / n)}   ({dst_bytes / src_bytes:.2f}x the original)")
    print(f"projected total: {human(dst_bytes / n * len(paths))}  (originals: {human(src_bytes / n * len(paths))})")
    print(f"time per image : {sec * 1000:.0f} ms on one core  ->  about {sec * len(paths) / WORKERS / 3600:.1f} h "
          f"with {WORKERS} workers (one machine, I/O permitting)")
    print(f"free space where {DST_DIR}/ will be created: {human(shutil.disk_usage(W).free)}")
    sys.exit(0)

try:
    os.nice(NICE)                            # worker processes inherit the lower priority
except (AttributeError, OSError):
    pass
mine = paths[K::N]
if args.limit:
    mine = mine[:args.limit]
print(f"host {HOST}  ->  shard {K}/{N}  |  {len(mine):,} files  |  {WORKERS} workers, nice {NICE}"
      f"  |  {SRC_DIR}/ -> {DST_DIR}/  |  manifest {MANIFEST}", flush=True)

os.makedirs(LOGS, exist_ok=True)
counts = {"ok": 0, "skip": 0, "fail": 0}
t0 = time.time()
logname = os.path.join(LOGS, f"resize_failures_{K}of{N}.log")
# the log is rewritten on every run, so it always lists exactly the files that cannot be converted
with open(logname, "w", encoding="utf-8", errors="surrogateescape") as flog, Pool(WORKERS) as pool:
    for i, (status, path, msg) in enumerate(pool.imap_unordered(work, mine, chunksize=64), 1):
        counts[status] += 1
        if status == "fail":
            flog.write(f"{path}\t{msg}\n")
            flog.flush()
        if i % 20000 == 0 or i == len(mine):
            el = time.time() - t0
            rate = counts["ok"] / el if el else 0
            print(f"  {i:,}/{len(mine):,}  new {counts['ok']:,}  skipped {counts['skip']:,}  failed {counts['fail']:,}"
                  f"  ({el/60:.0f} min, {rate:.0f} img/s)", flush=True)
print(f"\nDone. new {counts['ok']:,}  already existed {counts['skip']:,}  failed {counts['fail']:,}"
      + (f"  (see {logname})" if counts["fail"] else ""))
