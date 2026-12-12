#!/usr/bin/env bash
# Start TensorBoard on the training logs and the test results side by side.
#
#   bash training/tensorboard.sh [config.yaml] [port]
#
# Runs shown (only those whose folder exists):
#   train      <work_dir>/<train.out_dir>/tensorboard          training loss, lr, training accuracy
#   test       <work_dir>/<evaluate.out_dir>/tensorboard       test-set results per checkpoint
#   test_wang  <work_dir>/<wang.eval_out_dir>/tensorboard      test-set results on Wang et al.'s classes
# The training-vs-test charts are under the "Custom Scalars" tab.
#
# TensorBoard listens on 127.0.0.1 only. To view it from another computer, forward the port over SSH, e.g.
#   ssh -N -L 6006:localhost:6006 user@server      then open http://localhost:6006
set -euo pipefail

CONFIG="${1:-config.yaml}"
PORT="${2:-6006}"

SPEC="$(python3 - "$CONFIG" <<'EOF'
import os, sys, yaml
cfg = yaml.safe_load(open(sys.argv[1]))
w = cfg["work_dir"]
runs = [("train", cfg["train"]["out_dir"]), ("test", cfg["evaluate"]["out_dir"])]
if cfg.get("wang", {}).get("eval_out_dir"):
    runs.append(("test_wang", cfg["wang"]["eval_out_dir"]))
parts = []
for name, d in runs:
    p = os.path.join(w, d, "tensorboard")
    if os.path.isdir(p):
        parts.append(f"{name}:{p}")
if not parts:
    sys.exit("ERROR: no TensorBoard folder found yet (train or evaluate first)")
print(",".join(parts))
EOF
)"

echo "TensorBoard runs: ${SPEC}"
echo "Open http://localhost:${PORT} (through an SSH tunnel when working remotely)."
exec tensorboard --logdir_spec "${SPEC}" --host 127.0.0.1 --port "${PORT}"
