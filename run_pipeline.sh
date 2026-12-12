#!/usr/bin/env bash
# run_pipeline.sh -- run the whole pipeline, or a range of its stages, with the settings in config.yaml.
#
# Stages, in order:
#   taxa       01 taxon lists from the iNaturalist API, 02 merged taxon CSV
#   download   03 images (re-run automatically while species are incomplete)
#   manifest   list of downloaded files (<work_dir>/<manifest>)
#   sanitise   04 sanitation plan (labels, merges, drops)
#   resize     05 shorter side 512 px PNGs; leftover temporary files removed; PNG count checked
#   split      06 train/val/test split, 07 check of the split
#   train      training (two stages: head, then whole network)
#   evaluate   evaluation of every checkpoint on the test set
#   wang       comparison with Wang et al. (2025); steps whose input files are not set in config.yaml are skipped
#   export     ONNX model and label file for the app
#   analysis   tables and figures (new dated folder under <work_dir>/<analysis.out_dir>)
#
# Usage
#   ./run_pipeline.sh [--config FILE] [--from STAGE] [--to STAGE] [--gpus N] [--resume]
#   ./run_pipeline.sh --update  [--config FILE]       # add newly added observations, then a fresh split
#   ./run_pipeline.sh --prune   [--config FILE]       # full download pass that also sets aside removed observations
#   ./run_pipeline.sh --shard K/N --from download --to download    # one machine's share of the download
#   ./run_pipeline.sh --shard K/N --from resize --to resize        # one machine's share of the resize
#
# Options
#   --config FILE      settings (default: config.yaml next to this script)
#   --from / --to      first / last stage to run (default: taxa / analysis)
#   --gpus N           GPUs for training (default: train.gpus); evaluation uses the GPUs in CUDA_VISIBLE_DEVICES
#   --resume           continue training from checkpoint_latest.pth of train.out_dir
#   --update           stages taxa..split only: refresh the taxon lists, download observations added or changed
#                      since the previous download, then sanitise, resize and split again. The split is made afresh,
#                      so train into a new train.out_dir (and evaluate into a new evaluate.out_dir) afterwards.
#   --prune            like --update, but the download makes full passes and moves the files of observations no
#                      longer returned by iNaturalist (deleted, or licence changed) to download.pruned_dir
#   --shard K/N        split the download or resize over N machines (this is machine K, 0-based); only the stages
#                      download and resize can run with N > 1. Run the other stages once, on one machine, after all
#                      shards of the stage before them have finished.
#   --retries N        download: how many times to re-run while species are incomplete (default 20)
#   --wait MIN         download: minutes to wait between those re-runs (default 15)
#   --python PATH      Python interpreter (default: python3, or $PYTHON)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STAGES=(taxa download manifest sanitise resize split train evaluate wang export analysis)
CONFIG="$HERE/config.yaml"
FROM=taxa
TO=analysis
GPUS=""
RESUME=0
MODE=""
SHARD="0/1"
RETRIES=20
WAIT_MIN=15
PY="${PYTHON:-python3}"

die() { echo "ERROR: $*" >&2; exit 1; }
usage() { sed -n '2,40p' "$0" | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --config)  CONFIG="$2"; shift 2 ;;
    --from)    FROM="$2"; shift 2 ;;
    --to)      TO="$2"; shift 2 ;;
    --gpus)    GPUS="$2"; shift 2 ;;
    --resume)  RESUME=1; shift ;;
    --update)  [[ -z "$MODE" ]] || die "--update and --prune exclude each other"; MODE=update; shift ;;
    --prune)   [[ -z "$MODE" ]] || die "--update and --prune exclude each other"; MODE=prune; shift ;;
    --shard)   SHARD="$2"; shift 2 ;;
    --retries) RETRIES="$2"; shift 2 ;;
    --wait)    WAIT_MIN="$2"; shift 2 ;;
    --python)  PY="$2"; shift 2 ;;
    -h|--help) usage 0 ;;
    *) echo "unknown option: $1" >&2; usage 1 ;;
  esac
done

[[ -f "$CONFIG" ]] || die "config file not found: $CONFIG"
CONFIG="$(cd "$(dirname "$CONFIG")" && pwd)/$(basename "$CONFIG")"

index_of() { local i; for i in "${!STAGES[@]}"; do [[ "${STAGES[$i]}" == "$1" ]] && { echo "$i"; return; }; done; die "unknown stage: $1 (stages: ${STAGES[*]})"; }
if [[ -n "$MODE" ]]; then
  # an update ends with a fresh split; training on it is a separate, deliberate step
  [[ "$(index_of "$TO")" -le "$(index_of split)" ]] || TO="split"
fi
I_FROM=$(index_of "$FROM")
I_TO=$(index_of "$TO")
[[ "$I_FROM" -le "$I_TO" ]] || die "--from $FROM comes after --to $TO"

[[ "$SHARD" =~ ^([0-9]+)/([0-9]+)$ ]] || die "--shard must be K/N, e.g. 0/2"
SHARD_N="${BASH_REMATCH[2]}"
if [[ "$SHARD_N" -gt 1 ]]; then
  for ((i = I_FROM; i <= I_TO; i++)); do
    [[ "${STAGES[$i]}" == download || "${STAGES[$i]}" == resize ]] \
      || die "with --shard K/N (N > 1) only the stages download and resize can run (asked for ${STAGES[$i]})"
  done
fi

# settings needed by this script
cfg() { "$PY" - "$CONFIG" "$1" <<'EOF'
import sys, yaml
v = yaml.safe_load(open(sys.argv[1]))
for k in sys.argv[2].split("."):
    v = (v or {}).get(k) if isinstance(v, dict) else None
print("" if v is None else v)
EOF
}
W="$(cfg work_dir)"
[[ -n "$W" && "$W" != /path/to/work_dir ]] || die "set work_dir in $CONFIG"
mkdir -p "$W"
LOGS="$W/$(cfg logs_dir)"
MANIFEST="$W/$(cfg manifest)"
DATA_DIR="$(cfg download.data_dir)"
PNG_DIR="$(cfg resize.dst_dir)"
mkdir -p "$LOGS"

run() { echo "+ $*"; "$@"; }
py() { run "$PY" "$HERE/$1" --config "$CONFIG" "${@:2}"; }
want() { local i; i=$(index_of "$1"); [[ "$i" -ge "$I_FROM" && "$i" -le "$I_TO" ]]; }
stage() { echo; echo "=== $(date '+%Y-%m-%d %H:%M:%S')  $1"; }

# ------------------------------------------------------------------ data
if want taxa; then
  stage "taxa"
  if [[ -n "$MODE" ]]; then py data_pipeline/01_inaturalist_api_retrieval.py --refresh
  else py data_pipeline/01_inaturalist_api_retrieval.py; fi
  py data_pipeline/02_create_taxon_csv.py
fi

if want download; then
  stage "download (shard $SHARD${MODE:+, $MODE})"
  extra=(--shard "$SHARD")
  [[ -n "$MODE" ]] && extra+=("--$MODE")
  for ((attempt = 1; ; attempt++)); do
    set +e
    py data_pipeline/03_download_images.py ${extra[@]+"${extra[@]}"}
    rc=$?
    set -e
    [[ $rc -eq 0 ]] && break
    [[ $rc -eq 2 ]] || die "download stopped with exit code $rc"
    [[ $attempt -le $RETRIES ]] || die "species still incomplete after $RETRIES re-runs; run the stage again later"
    echo "some species are incomplete; re-run $attempt/$RETRIES in $WAIT_MIN min"
    sleep "$((WAIT_MIN * 60))"
    # a re-run only fetches what is still missing: species whose passes finished are skipped by their markers
    [[ "$MODE" == prune ]] && extra=(--shard "$SHARD")
  done
fi

if want manifest; then
  stage "manifest"
  ( cd "$W" && find "$DATA_DIR" -mindepth 2 -type f ! -name '.*' ! -name '*.tmp' | LC_ALL=C sort ) > "$MANIFEST.tmp"
  mv "$MANIFEST.tmp" "$MANIFEST"
  echo "$(wc -l < "$MANIFEST") files listed in $MANIFEST"
fi

if want sanitise; then
  stage "sanitise"
  py data_pipeline/04_sanitise_taxa.py
fi

if want resize; then
  stage "resize (shard $SHARD)"
  py data_pipeline/05_resize_dataset.py --shard "$SHARD"
  find "$W/$PNG_DIR" -type f -name '*.tmp' -delete 2>/dev/null || true
  if [[ "$SHARD_N" -eq 1 ]]; then
    n_files=$(wc -l < "$MANIFEST")
    n_fail=$(cat "$LOGS"/resize_failures_*.log 2>/dev/null | cut -f1 | LC_ALL=C sort -u | wc -l)
    n_png=$(find "$W/$PNG_DIR" -type f -name '*.png' | wc -l)
    echo "manifest $n_files, resize failures $n_fail, PNGs $n_png"
    [[ "$n_png" -eq $((n_files - n_fail)) ]] \
      || die "PNG count $n_png differs from manifest - failures = $((n_files - n_fail)); re-run the resize stage"
  else
    echo "shard run: check the PNG count after all shards have finished (./run_pipeline.sh --from resize --to resize)"
  fi
fi

if want split; then
  stage "split"
  py data_pipeline/06_make_splits.py
  py data_pipeline/07_check_splits.py
fi

# ------------------------------------------------------------------ model
if want train; then
  stage "train"
  extra=()
  [[ -n "$GPUS" ]] && extra+=(--gpus "$GPUS")
  [[ $RESUME -eq 1 ]] && extra+=(--resume latest)
  py training/train.py ${extra[@]+"${extra[@]}"}
fi

if want evaluate; then
  stage "evaluate"
  py evaluation/evaluate.py
fi

if want wang; then
  stage "wang"
  WANG_MATCH="$W/$(cfg wang.match_dir)"
  WANG_ANALYSIS="$W/$(cfg wang.analysis_dir)"
  py wang_comparison/01_check_wang_names.py
  if [[ -d "$WANG_MATCH" ]]; then echo "$WANG_MATCH exists; class matching kept (move it to match again)"
  else py wang_comparison/02_match_wang_classes.py; fi
  if [[ -f "$WANG_MATCH/matched_classes.tsv" ]]; then py wang_comparison/evaluate_wang.py
  else echo "no matched classes; evaluation on Wang et al.'s classes skipped"; fi
  if [[ -f "$WANG_ANALYSIS/wang_rg_per_class.tsv" ]]; then echo "GBIF reconstruction exists; kept"
  else py wang_comparison/wang_gbif_rebuild.py; fi
  if [[ -f "$WANG_ANALYSIS/wang_est_per_class.tsv" ]]; then echo "bin estimate exists; kept"
  else py wang_comparison/wang_bins_estimate.py; fi
fi

if want export; then
  stage "export"
  EXPORT_DIR="$W/$(cfg export.out_dir)"
  if compgen -G "$EXPORT_DIR/*.onnx" > /dev/null; then
    echo "ONNX model exists in $EXPORT_DIR; kept (export another epoch with export/export_onnx.py --epoch N)"
  else py export/export_onnx.py; fi
  if [[ -f "$EXPORT_DIR/labels.tsv" ]]; then echo "$EXPORT_DIR/labels.tsv exists; kept"
  else py export/make_labels.py; fi
fi

if want analysis; then
  stage "analysis"
  FIG="$W/$(cfg analysis.out_dir)/$(date +%Y%m%d_%H%M%S)"
  mkdir -p "$FIG"
  py analysis/bin_stats.py --out "$FIG/bin_stats.tsv" --per-class "$FIG/bin_stats_per_class.tsv"
  run "$PY" "$HERE/analysis/plot_long_tail.py" --per-class "$FIG/bin_stats_per_class.tsv" --label "This study" \
    --out "$FIG/long_tail.png"
  run "$PY" "$HERE/analysis/plot_bin_pies.py" --table "$FIG/bin_stats.tsv" --label "This study" \
    --out "$FIG/species_bins_pie.png"
  py analysis/plot_curves.py --out "$FIG/curves"
  py analysis/plot_top_species.py --out "$FIG"
  WANG_EVAL="$W/$(cfg wang.eval_out_dir)"
  if compgen -G "$WANG_EVAL/summary_epoch*.json" > /dev/null; then
    py wang_comparison/plot_top1_all_vs_wang.py --out "$FIG/fig_top1_all_vs_wang"
  fi
  WANG_ANALYSIS="$W/$(cfg wang.analysis_dir)"
  if [[ -f "$WANG_ANALYSIS/wang_rg_per_class.tsv" ]]; then
    run "$PY" "$HERE/analysis/plot_long_tail.py" --per-class "$WANG_ANALYSIS/wang_rg_per_class.tsv" \
      --label "Wang et al. (research grade)" --out "$FIG/long_tail_wang_research_grade.png"
  fi
  if [[ -f "$WANG_ANALYSIS/wang_est_bins.tsv" ]]; then
    run "$PY" "$HERE/analysis/plot_bin_pies.py" --table "$WANG_ANALYSIS/wang_est_bins.tsv" \
      --label "Wang et al. (estimated)" --out "$FIG/species_bins_pie_wang_estimate.png"
  fi
  echo "figures and tables: $FIG"
fi

echo
echo "=== $(date '+%Y-%m-%d %H:%M:%S')  done: stages $FROM..$TO"
