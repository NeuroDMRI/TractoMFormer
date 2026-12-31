# Paired G1/G2 benchmark

Run the following commands from `TractoFormer-MVIT-main/` after [setup](../INSTALL.md).
This entry point uses the same MViT and [attention inverse](../attention_inverse/README.md)
as the general classifier. It constructs the five-block FA1 model and uses paired
streamline samples. The seven-block NIfTI training example has different inputs.

## Evaluate the existing five folds

Set the paths to your authorized local files. The cache and model folder can come
from the original experiment or from the steps below. Use a new output directory.

```bash
CACHE=/path/to/clean50cv5_v1
WEIGHTS=/path/to/side50_1230/aug
SUBJECTS=/path/to/subjects
OUT=/path/to/fresh-results
python -m g1g2 evaluate --cache "$CACHE" --weights "$WEIGHTS" \
  --subjects "$SUBJECTS" --output "$OUT"
```

The default runs on CPU. Add `--vtk` to export 3D geometry for every case.
For a single case, use the [inverse CLI](../attention_inverse/README.md)
with the saved archive and a fresh destination.

```bash
ID=100001  # replace with the numeric participant ID
python -m attention_inverse "$SUBJECTS/$ID" "$OUT/cases/$ID/rollout.npz" \
  "$OUT/cases/$ID/vtk" --top-percent 30 --seed "$ID" --tract CST
```

- Each `fold_0` through `fold_4` directory contains `final.pt` (raw state dict
  including the training-means buffer), `means.json`, `preflight.json`,
  `done.json` and `oof.npz`. The evaluator checks held-out membership, file
  hashes, subject order and full G2 predictions against the recorded probabilities.
- The model sees only the complete G2 image for localization. The cache stores
  left, right and commissural planes (LRC). The network receives CLR.
  Rollout uses `symmetric=True` and `skip_first=True`, ranks occupied pixels
  across branches at Top 30% and uses the numeric participant ID for ties.
  The bilateral prior is specific to this intervention.
- `results.json` gives participant-level scores and their means. The evaluator
  recomputes both recalls and both precisions from each new
  `cases/ID/top30/selection.npz`. Classification accuracy uses the saved
  held-out probabilities over 100 sampled views, with mean G2 probability
  strictly above 0.5 classified as G2. It is separate from full-view rollout.
- The [reference results](../../README.md#synthetic-cst-benchmark) use the
  original saved weights. Exact replication requires the same participant
  files, folds and checkpoints. No participant inputs or classification weights
  are bundled.

## Prepare the paired cache

Use one CSV row per participant with columns `SUB_ID,fold` (100 numeric IDs,
20 per fold, numbered 0–4). Provide a full [subject directory](../../README.md#prepare-embeddings)
for each ID, with aligned streamline geometry and tract names. The clean FA1
directory must contain one `ID.npy` per participant, a floating-point vector in
original streamline order with values in (0, 1]. These are line values before
pixel averaging. Preserve the source ordering and verify it before synthesis.

```bash
CACHE=/path/to/new-paired-cache
python -m g1g2 prepare --subjects "$SUBJECTS" --fa-dir /path/to/clean-fa1 \
  --folds /path/to/folds.csv --cache "$CACHE"
```

G1 retains the original values. G2 halves FA1 on bilateral CST lines only,
with no added noise. Each pair shares a sample of 80% of the streamlines,
drawn without replacement, using a participant-specific seed. There are
100 sampled views and a full view at index 100. The three resolutions use
the same draws. The cache stores occupied pixel IDs in `Dp.npy` and FA1
arrays of shape `[101, 2, occupied]` in `Dval.npy` for D = 320, 160, 80.
Training uses the first 100 views of the training subjects only.

## Train fresh models

Use a new weights directory. Each command trains one fold with 80 participants
and evaluates the other 20. The example runs the folds sequentially. Select an
available device under the resource policy of your system.

```bash
WEIGHTS=/path/to/new-weights
for k in 0 1 2 3 4; do
  python -m g1g2 train --cache "$CACHE" --weights "$WEIGHTS" --fold "$k" --device cuda || break
done
```

Use the evaluation command above with these same paths. The portable trainer
uses eager PyTorch and omits the cluster scheduler and CUDA graph replay.
A fresh training run can produce different weights and scores.

| Parameter | Value |
|---|---|
| Model | Three MViT branches, five blocks, initial width 16, patch kernel and stride 4, zero padding |
| Supervision | G1/G2 cross-entropy only, no spatial labels in the loss |
| Augmentation | Per-example and per-branch scaling in [0.95, 1.05], 10% erasing on a 20×20 grid with training-fold branch means and preserved empty pixels |
| Sampling | One paired view per participant per epoch, 100 permutations of the training order, seed 20261226 + fold |
| Optimizer | AdamW, learning rate 0.0002, five-epoch warmup, cosine decay, weight decay 0.05, gradient norm limit 1 |
| Batch | Two images per forward pass, 16 pairs per update, five updates per epoch |
| Checkpoint | Final epoch 100, no held-out checkpoint selection |

## CPU tests

```bash
python -m unittest -v g1g2.test_protocol attention_inverse.test_mapping attention_inverse.test_pooling
```
