# Aotearoa species classifier

An image classifier for the species of Aotearoa New Zealand, trained on research-grade and captive/cultivated
observations from [iNaturalist](https://www.inaturalist.org). The training method follows Wang et al. (2025),
*Automatic species identification from images for Aotearoa* (see [References](#references)): an EfficientNetV2
model pretrained on ImageNet-21k, fine-tuned on a split by observation, and evaluated on a held-out test set with
the same metrics (top-k accuracy, accuracy per frequency bin and per kingdom, abstention curves).

The repository contains every step, from the species list to the exported app model:

```
species list → image download → label sanitation → resize → train/val/test split
            → training → evaluation → comparison with Wang et al. → app export → tables and figures
```

All settings are in one file, `config.yaml`, and `run_pipeline.sh` runs the steps in order.

## Contents

| Folder / file | What it does |
|---|---|
| `config.yaml` | All settings: working folder, iNaturalist query, download limits, resize, split, training, evaluation, export |
| `run_pipeline.sh` | Runs all stages, or a range of them, with the settings in `config.yaml` |
| `requirements.txt` | Python packages |
| `data_pipeline/01_inaturalist_api_retrieval.py` | Species of New Zealand with research-grade and captive/cultivated observations under the chosen licences (two lists, from the iNaturalist API) |
| `data_pipeline/02_create_taxon_csv.py` | Merges the two lists into one taxon table |
| `data_pipeline/03_download_images.py` | Downloads the photos of every listed species; update and prune modes |
| `data_pipeline/04_sanitise_taxa.py` | Sanitation plan: current iNaturalist names, merges of synonyms, drops |
| `data_pipeline/label_overrides.tsv` | Optional manual corrections to the sanitation plan (empty by default) |
| `data_pipeline/05_resize_dataset.py` | Resizes every photo so its shorter side is 512 px (PNG) |
| `data_pipeline/06_make_splits.py` | Train / validation / test split by observation |
| `data_pipeline/07_check_splits.py` | Independent check of the split |
| `training/train.py` | Training (multi-GPU, resumable) |
| `training/tensorboard.sh` | Starts TensorBoard on training and test results side by side |
| `evaluation/evaluate.py` | Evaluates every checkpoint on the test set |
| `evaluation/verify_eval.py` | Independent re-computation of one checkpoint's results |
| `wang_comparison/` | Matching with Wang et al.'s class list, evaluation on the shared species, reconstruction of their data statistics |
| `export/` | ONNX model and label file for an app, with a hand-over note (`export/README.md`) |
| `analysis/` | Tables and figures (frequency bins, long tail, accuracy curves, per-species precision and recall) |

## Requirements

### Software

- Linux, Python 3.12, bash.
- The packages in `requirements.txt`. Install PyTorch for the machine's CUDA version first
  (see [pytorch.org](https://pytorch.org)), then the rest:
  ```bash
  python3 -m venv venv && . venv/bin/activate
  pip install -r requirements.txt
  ```
- Only the data stages (01–07) and the figures run without a GPU.

### Hardware and resources

The figures below are for the full New Zealand dataset (about 19,000 classes and 4.8 million photos) and the
S model. They give an order of magnitude; actual numbers depend on the date of the download and on the machine.

| Stage | Needs | Notes |
|---|---|---|
| Download | about 2 TB of disk for the original photos; network | iNaturalist allows 50 API requests per minute, 9,000 per day, 4.5 GB of photos per hour and 22 GB per day, per public IP address (see [API recommended practices](https://www.inaturalist.org/pages/api+recommended+practices)). The script keeps to these limits, so a full download takes several weeks to over one month. It can be stopped and restarted at any time. |
| Resize | about 3.3 TB of disk for the 512 px PNGs; CPU cores | Several hours to days, depending on the number of cores and the storage. Use `--estimate` first to project the size. |
| Sanitation, split | a few GB of RAM | Minutes; sanitation queries the iNaturalist API once per taxon (cached). |
| Training | 4 GPUs with at least 32 GB each (training used about 26 GB per GPU with the S model); fast storage for the PNGs; about 100 CPU cores for data loading | With 4 × A100 40 GB: about 20–30 minutes per epoch, about 7–10 days for 500 epochs. Reading the images was the limiting factor; local SSD storage helps. 1 or 2 GPUs also work (same results, longer time). Each checkpoint is about 0.5 GB; a full run keeps 101 of them. |
| Evaluation | 1 or more GPUs | All 101 checkpoints on the about 500,000 test images: roughly a day on 4 GPUs. Every image is read once for all checkpoints. |

The M and L model sizes (`train.model_size`) need the same GPUs with smaller batches per GPU, as in Wang et al.

## Quick start

1. Set `work_dir` in `config.yaml` to a folder with enough space. Everything the pipeline writes goes there; the
   repository itself is not changed.
2. Look through the other settings in `config.yaml` (comments explain each one). The defaults reproduce the
   setup of the dissertation model.
3. Run everything:
   ```bash
   ./run_pipeline.sh --config config.yaml
   ```
   or a range of stages:
   ```bash
   ./run_pipeline.sh --from download --to split      # data only
   ./run_pipeline.sh --from train --to train --gpus 4
   ./run_pipeline.sh --from evaluate                 # evaluation, comparison, export, figures
   ```
   `./run_pipeline.sh --help` lists all options.

The whole run takes several weeks, so start it in a terminal session that survives a disconnect
(e.g. `tmux`). Every stage can be stopped and run again: finished work is kept and skipped.

## The pipeline

### 1. Species list (`taxa`)

`01_inaturalist_api_retrieval.py` asks the iNaturalist API (`observations/species_counts`) for all species with
observations in New Zealand (`place_id` 6803) under the licences in `inaturalist.licenses` (default CC0, CC BY,
CC BY-NC): once for research-grade observations and once for captive/cultivated ones. `02_create_taxon_csv.py`
merges both lists into `taxa/02_taxon_collected_data.csv` (taxon id, name, common name, research-grade and
captive counts).

### 2. Download (`download`, `manifest`)

`03_download_images.py` downloads, for every species, all photos of every observation whose licence is in
`inaturalist.licenses`, in two passes (research grade, captive/cultivated), into
`data/<species>/<observation id>-<photo id>.<ext>`.

- It keeps to iNaturalist's rate limits (`download:` section) and retries temporary errors.
- Files are written under a temporary name and renamed when complete, so an interrupted run never leaves a partial
  photo. A marker file per species and pass records that the pass finished; a re-run skips finished passes.
- Photos that are permanently unavailable (HTTP 403/404/410, or not an image) are listed in
  `logs/unavailable_photos_<K>of<N>.tsv` and do not hold up the species.
- The script exits with code 2 while species are incomplete; `run_pipeline.sh` then waits and runs it again
  (`--retries`, `--wait`).

The `manifest` stage then lists all downloaded files in `manifest.txt`, the input of every later stage.

### 3. Label sanitation (`sanitise`)

`04_sanitise_taxa.py` looks up every species folder on iNaturalist (cached in `inat_taxa_cache.json`) and writes
`sanitise_plan.tsv`, one row per folder with its action:

- **KEEP** under its current iNaturalist name (renamed taxa get the new name);
- **MERGE** into another folder's class when both now have the same name (synonyms, hybrid spellings with "x" and
  "×");
- **DROP** when the taxon is inactive without exactly one replacement, not in the species list, of another rank,
  a duplicate name, not found on iNaturalist, or in a kingdom listed in `sanitise.drop_kingdoms` (default: Viruses);
- **EMPTY** for folders without photos.

Manual corrections go into `data_pipeline/label_overrides.tsv`. No photo is moved or deleted; the plan only decides
how folders become classes.

### 4. Resize (`resize`)

`05_resize_dataset.py` writes `data_512/<species>/<name>.png` for every file in the manifest: EXIF orientation
applied, RGB, shorter side 512 px (Lanczos; smaller photos are enlarged), as Wang et al. stored their training
images. Unreadable files are listed in `logs/resize_failures_<K>of<N>.log` and left out of the split.
`run_pipeline.sh` checks that the number of PNGs equals the manifest minus these failures.

### 5. Split (`split`)

`06_make_splits.py` splits each class **by observation**, so the photos of one observation never end up in
different sets. Per class with *n* observations: *⌈n/10⌉* go to the test set (if *n* ≥ 2), then *⌈r/10⌉* of the
remaining *r* to the validation set (if *r* ≥ 2), the rest to training. The draw is seeded per class
(`split.seed` and the class name), so classes that do not change keep their split when the data set is rebuilt.

Left out automatically: resize failures; observations that appear in more than one class; GIFs, except in
classes where they are at least `split.gif_min_share` (default half) of the photos; files in the optional lists
`split.exclude_lists`.

Outputs in `splits/`: `classes.tsv` (class index, label, observations, photos, folders), `train.tsv`, `val.tsv`,
`test.tsv`, `train_full.tsv` (= train + val), `excluded_files.tsv` and `summary.txt`. `07_check_splits.py`
re-checks structure and completeness and writes `check_report.txt`.

### 6. Training (`train`)

`training/train.py` follows Wang et al.'s `fine_tune.py`:

- timm `tf_efficientnetv2_s.in21k` (or `_m`, `_l`) with a new classification head; cross-entropy loss;
- RMSprop (alpha 0.9, eps 1e-8, weight decay 1e-5, momentum 0.9), learning rate 1e-6 × global batch / 16, decayed
  by 0.99 per epoch;
- 5 epochs with only the head trained, then 495 epochs of the whole network;
- batch 256 per GPU (S), global batch 1,024; with 1 or 2 GPUs, gradient accumulation keeps the global batch and
  learning rate the same;
- RandomResizedCrop (300 px for S), horizontal flip, AutoAugment; fp16 mixed precision; DDP and `torch.compile`;
- trained on `train_full.tsv`; the validation set is not used during training.

Outputs in `training_output/`: `checkpoint_epoch<N>.pth` (epoch 0 and every 5 epochs), `checkpoint_latest.pth`
(after every other epoch), TensorBoard logs (loss, learning rate, training accuracy overall, per frequency bin and
per kingdom), and a `run_config_<time>.json` with all settings and package versions.

**Stopping and resuming.** Creating a file named `STOP` in the output folder stops the run cleanly after the next
numbered checkpoint. To continue after a stop or a crash:
```bash
./run_pipeline.sh --from train --to train --resume      # or: python training/train.py --resume latest
```
`training_output/RESTART.md` always holds the exact command for the current run.

**Quick test.** Before a long run, a short test with a few images checks the setup:
```bash
CUDA_VISIBLE_DEVICES=0 python training/train.py --config config.yaml --gpus 1 --subset 2048 --max-steps 5 \
    --epochs-head 1 --epochs-full 1 --out /path/to/train_test
```

### 7. Evaluation (`evaluate`)

`evaluation/evaluate.py` evaluates every numbered checkpoint on `test.tsv`, as Wang et al.'s `validate.py`:
Resize 416 → CenterCrop 384, fp32. It reports top-1 to top-5 accuracy, top-1 per frequency bin (training
observations per class: 1–4, 5–9, 10–19, 20–49, 50+), top-1 per kingdom, the kingdom confusion matrix, class-average
precision and recall per kingdom, and abstention curves (confidence, margin, normalised entropy). Results go to
`evaluation_output/` (`summary_epoch<N>.json`, per-image `test_epoch<N>.csv`, TensorBoard logs). Checkpoints
already evaluated are skipped, so the stage can run while training continues.

`evaluation/verify_eval.py` re-computes one checkpoint's results in the simplest possible way and compares them
with the evaluation output; run it once on a small subset to check the setup:
```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python evaluation/evaluate.py --config config.yaml --epochs 0,5 --subset 500 \
    --out /path/to/eval_check
CUDA_VISIBLE_DEVICES=0 python evaluation/verify_eval.py --config config.yaml --epoch 5 --subset 500 \
    --eval-out /path/to/eval_check
```

### 8. TensorBoard

```bash
bash training/tensorboard.sh config.yaml 6006
```
shows the training logs (`train`), the test results (`test`) and, if present, the results on Wang et al.'s
species (`test_wang`). The "Custom Scalars" tab has training-vs-test charts. TensorBoard listens on localhost
only; from another computer, forward the port: `ssh -N -L 6006:localhost:6006 user@server`.

### 9. Comparison with Wang et al. (`wang`)

These steps compare the model with Wang et al. (2025) on the species both data sets share. They need files from
the authors, which are not part of this repository; set their paths in the `wang:` section of `config.yaml`.
Steps whose files are not set are skipped.

| Setting | File | Where to get it |
|---|---|---|
| `wang.metadata_json` | `species_14991_metadata.json` (their class list) | The authors' repository [`aotearoa-species-classifier`](https://github.com/Waikato/aotearoa-species-classifier), `wit-app/assets/labels/` |
| `wang.instructions` | `refined_instructions.txt` (their label sanitation) | The same repository, `data_training_validation/` |
| `wang.gbif_zip` | GBIF download `0002035-230828120925497` | [doi.org/10.15468/dl.6f7wzs](https://doi.org/10.15468/dl.6f7wzs) (Darwin Core Archive zip) |

- `01_check_wang_names.py` looks up on iNaturalist every class name of Wang et al. that does not match a class
  here exactly (renamed or inactive names; cached).
- `02_match_wang_classes.py` matches their classes to these classes (exact names, then current names of renamed
  taxa) and writes `wang_match/matched_classes.tsv`, with many-to-one cases and kingdom mismatches flagged.
- `evaluate_wang.py` evaluates every checkpoint on the test images of the matched classes, with predictions
  restricted to those classes; `verify_eval_wang.py` is its independent check.
- `wang_gbif_rebuild.py` and `wang_bins_estimate.py` rebuild per-species statistics of their research-grade data
  from the GBIF download (Table 2 of the paper); their captive/cultivated data is not available, so these are
  estimates and say so in their output.

### 10. App export (`export`)

`export/export_onnx.py` exports the last checkpoint (or `export.epoch`) as an ONNX model (input 1 × 3 × 384 × 384,
output raw logits) and checks it against PyTorch on seeded test images. `export/make_labels.py` writes
`labels.tsv`, which maps each model output to its scientific name, kingdom, iNaturalist taxon ids and, after the
comparison stage, the matching entries of Wang et al.'s app metadata. `export/README.md` describes the files and
the preprocessing for app developers.

### 11. Tables and figures (`analysis`)

Each run writes a new folder `figures/<date_time>/` with:
- `bin_stats.tsv`: species, mean observations and mean photos per frequency bin, next to Wang et al.'s Table 2;
- the long-tail plot of training observations per species and pie charts of species per bin;
- accuracy curves in the style of Wang et al.'s figures (top-k, loss, bins, kingdoms, confusion matrix, abstention;
  PDF, PNG and CSV of the plotted values);
- precision and recall of the 20 most observed species;
- top-1 accuracy on the full test set vs on the species shared with Wang et al., when that evaluation exists.

"Best checkpoint" in these figures means the highest overall top-1 accuracy on the test set; the captions should
say so.

## Results

The dissertation model was trained with the settings in `config.yaml` (S model, 500 epochs) on 19,340 classes
(4,297,451 training photos) and evaluated on the held-out test set (497,486 photos of 14,786 classes; classes with a
single observation have no test photos).

Best checkpoint: **epoch 425, top-1 accuracy 80.83%**.

The checkpoint was selected on the test set (highest top-1 accuracy among the evaluated checkpoints), so its test
accuracy is slightly optimistic. For comparison, Wang et al. (2025) report a best top-1 accuracy of 76.86% for their
S model on 14,991 classes; the data sets differ, so the numbers are not directly comparable (the `wang` stage
evaluates on the shared species).

## Updating the dataset

iNaturalist grows every day. To add new observations without downloading everything again:
```bash
./run_pipeline.sh --update
```
This fetches the species lists again, then downloads, per species, only the observations added or changed since
that species' previous download (iNaturalist's `updated_since`, with a margin of `download.update_margin_hours`).
New species are downloaded in full. An observation that was re-identified as another species is downloaded into
its new folder, and its old copy is moved to `superseded/` (logged in `logs/superseded_<K>of<N>.tsv`). The update
then rewrites the manifest and runs sanitation, resize and the split again, and stops there.

`./run_pipeline.sh --prune` does the same with full passes, and in addition moves the photos of observations that
iNaturalist no longer returns (deleted, or licence changed) to `pruned/` (logged in `logs/pruned_<K>of<N>.tsv`).
It takes as long as a full download; run it occasionally rather than with every update.

Notes:
- The split is made afresh. Classes whose observations did not change keep their split; classes that changed are
  re-drawn, so some former training photos can move to the test set and the other way round.
- **Train a new model from the pretrained weights** after an update (with a new `train.out_dir` and
  `evaluate.out_dir`). Fine-tuning an earlier checkpoint on the new split would let it see test photos during its
  earlier training, and its test results would be too optimistic.
- The class list changes with the data, so a model trained after an update needs its own `labels.tsv`.

## Running on several machines

Download and resize can be split over several machines that share the working folder:
```bash
# on machine K of N (K = 0 .. N-1)
./run_pipeline.sh --shard K/N --from download --to download
# after all shards have finished, on one machine
./run_pipeline.sh --from manifest --to sanitise
# on machine K of N
./run_pipeline.sh --shard K/N --from resize --to resize
# after all shards have finished, on one machine (checks the PNG count, then continues)
./run_pipeline.sh --from resize
```
iNaturalist's rate limits apply per public IP address; machines behind the same address share them, and the
limits in `config.yaml` should then be divided between the shards.

## Dataset files

The lists that define the dissertation model's data are attached to the repository's
[GitHub Releases](../../releases) (no photos; the photos remain on iNaturalist under their owners' licences). They
describe observations and photos downloaded from iNaturalist between September and November 2026:

| File | Contents |
|---|---|
| `classes.tsv` | Class index, label, observations, photos and species folders of every class |
| `train.tsv`, `val.tsv`, `test.tsv`, `train_full.tsv` | Every photo of each set (`data/<species>/<observation id>-<photo id>.<ext>`) with its class index |
| `excluded_files.tsv` | Photos left out of the split, with the reason |
| `sanitise_plan.tsv` | How each species folder became a class (KEEP / MERGE / DROP / EMPTY) |

With them, the training and test sets can be compared with a new download, or rebuilt as far as the photos are
still available on iNaturalist: the observation and photo ids in the file names identify each photo
(`https://www.inaturalist.org/observations/<observation id>`).

## Licences of the data and models

- **Photos:** the photos belong to their iNaturalist observers and were used under CC0, CC BY or CC BY-NC
  licences. They are not part of this repository and remain subject to their own licences.
- **Model weights:** trained weights are not published with this repository. Because part of the training photos
  is licensed CC BY-NC, weights trained with it are best shared under a non-commercial licence, as Wang et al. did
  for theirs (CC BY-NC 4.0).
- **Pretrained weights:** training starts from the `timm/tf_efficientnetv2_s.in21k` checkpoint, distributed under
  the Apache License 2.0, whose terms and upstream notices continue to apply to that component.

## References

Wang, H., Schlumbom, P., Frank, E., Vetrova, V., Holmes, G., Pfahringer, B., Lim, N. & Bifet, A. (2025).
Automatic species identification from images for Aotearoa. *Journal of the Royal Society of New Zealand*, 55(6),
2216–2232. https://doi.org/10.1080/03036758.2025.2525161
Code: https://github.com/Waikato/aotearoa-species-classifier

## Acknowledgements

The species-list scripts (`01`, `02`) are based on Paul Schlumbom's
[inaturalist-data-processing](https://github.com/P-Schlumbom/inaturalist-data-processing/tree/multithread) scripts. The
training and evaluation setup follows the code of Wang et al. (2025). Observations and photos: the iNaturalist
community.
