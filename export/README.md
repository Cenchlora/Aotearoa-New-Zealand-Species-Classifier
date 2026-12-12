# Using the trained model in an app

`export_onnx.py` and `make_labels.py` write everything an app needs into `<work_dir>/<export.out_dir>/`:

| File | What it is |
|---|---|
| `species_classifier_ep<N>_fp32_384_384.onnx` | The model (ONNX, fp32, opset 17), from training checkpoint `<N>` |
| `species_classifier_ep<N>_fp32_384_384.onnx.check.json` | Check of the ONNX file against the PyTorch model (seeded test images) |
| `labels.tsv` | What each model output means (one row per output) |

The exported checkpoint is the last one of the training run unless `export.epoch` (or `--epoch`) names another.
Record the md5 checksums (printed by both scripts) and check them after copying the files.

## The model

- **Input:** name `input`, float32, shape `[1, 3, 384, 384]` (NCHW, RGB).
- **Output:** name `logits`, float32, shape `[1, number of classes]`: **raw logits**. Apply softmax in the app to
  get probabilities.
- **Preprocessing** (the same as in evaluation):
  1. apply the photo's EXIF orientation;
  2. resize so the shorter side is 416 px (bilinear);
  3. centre-crop 384 × 384;
  4. scale to [0, 1] (divide by 255);
  5. normalise with mean 0.5 and standard deviation 0.5 per channel, giving [−1, 1].
- It runs with ONNX Runtime on the device's CPU.

## The label file (`labels.tsv`)

UTF-8, tab-separated, with a header. **Row *i* describes model output *i*.** The rows are in alphabetical order of
`scientific_name`.

| Column | Meaning |
|---|---|
| `index` | Model output number, 0 … (number of classes − 1) |
| `scientific_name` | Scientific name (iNaturalist names at the time of the download; hybrids written with "×") |
| `kingdom` | Kingdom of the class |
| `inat_taxon_ids` | iNaturalist taxon ID(s), separated by `\|` when several folders were merged into one class |
| `merged_names` | Other names merged into this class (usually empty) |
| `wang_keys` | Key(s) of the same species in Wang et al.'s app metadata file (`species_14991_metadata.json`); empty for species it doesn't have, or when the Wang comparison has not been run |

## Species information for the app

An app usually shows more than the scientific name: common names (English and Māori), a short description, links,
and pest status. Such a metadata file must have **one entry per model output, in the same order as `labels.tsv`**
(for a JSON dict: keys `"0"`, `"1"`, …). Entries of an existing metadata file can be reused through `wang_keys`;
others can be looked up by `inat_taxon_ids` (e.g. on iNaturalist and Wikipedia).

Before using a metadata file, check that:
- it has exactly as many entries as `labels.tsv` has rows;
- for every *i*, the scientific name of entry *i* equals `scientific_name` in row *i* of `labels.tsv`.

A wrong order gives wrong species names with no visible error.

## Changes in an existing app

When the model replaces an earlier one, update:
- the number of classes the app expects (output size checks included);
- the model file in the app's assets;
- the metadata file;
- saved history, if it stores class *numbers* rather than names: the numbering changes with every new class list,
  so old entries would point to different species. Clear or migrate it.

## Confidence threshold

Apps typically name a species only when its probability is above a threshold. The evaluation's
`summary_epoch<N>.json` (key `abstention` → `confidence`) gives, for thresholds from 0 to 0.999, the share of test
photos that would be named (`acceptance_pct`) and the accuracy on those (`top1_on_accepted`). Use it to choose the
threshold. Users' own photos may behave somewhat differently from the iNaturalist test photos.
