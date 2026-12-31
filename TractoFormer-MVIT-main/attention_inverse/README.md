# Pooling-aware attention rollout to original streamlines

Use one full or sampled view of a single participant. The method reads
post-softmax attention from a trained three-branch TractoMFormer in evaluation
mode. It needs no paired control, class label, gradient, tract target or new
training. A map describes how the model routes attention for this input. It
does not measure a class-specific effect, identify a lesion or establish that
an individual streamline caused a prediction.

## Check the checkpoint and input first

The supported models use CLS, five or seven blocks and three square inputs
(320, 160 and 80). Use the same modalities, scaling, view and branch order as
training. Native NIfTI files store **CLR** (commissural, left, right). The
inverse archive stores **LRC** (left, right, commissural) on native x, y axes.

**Important for older models:** the repository's current
[training loader](../mvit/datasets/tractoembedding.py) indexes anatomical
plane 0 in every branch in its fusion loop. Check the actual training code
used for each checkpoint. A model trained with three copies of the
commissural plane cannot support a left/right interpretation. Feeding it
distinct planes at inference changes the input distribution. Rollout rejects
identical planes, but cannot infer the training history from the weights.
Use verified three-plane checkpoints for anatomical interpretation.

## Extract one view

Run in `TractoFormer-MVIT-main/` with the model environment and
`python -m pip install -r attention_inverse/requirements.txt`. The following
example assumes a loaded model with CLR branches trained on unnormalized
FA1, density and trace1 in that order. Use a held-out subject.

```python
from pathlib import Path
from attention_inverse import load_clr_scales, save_pooling

root = Path("/path/to/SUBJECT")
view = "da-full"
model.eval()
device = next(model.parameters()).device
scales = [x.to(device) for x in load_clr_scales(root, view)]
prediction = save_pooling(
    "rollout.npz", model, scales, subject_id=root.name, view=view,
    branch_order="CLR",
)
```

For FA1-only weights pass `modalities=("FA1",)` to `load_clr_scales`.
For custom preprocessing pass your own three tensors of shape
`[1, 3, modalities, D, D]` in model order. The call runs one evaluation
forward, returns its original prediction and saves the three maps. For
in-memory use, `prediction, maps = pooling_rollout(model, scales)` and
`select_pooling(load_subject(root), maps)` avoid writing an archive.

## Recover the original tracks

```bash
python -m attention_inverse /path/to/SUBJECT rollout.npz results/subject01 --top-percent 15
```

Use a new output directory and the same subject folder used for extraction. For a sampled view pass the same
`--view da-00001` to the CLI that you used at extraction. Add `--no-vtk`
for counts and IDs if the original VTP is unavailable. The optional
`--tract AF` changes only the reference for overlap reporting (default CST).
All tracts compete in the ranking. A disease cohort has no implied CST
ground truth. Per-tract overlap with anatomical labels measures composition,
not disease localization accuracy.

| Subject input | Purpose |
| --- | --- |
| `embed.npy` | One native x, y pair per original line |
| `tracts/SUBJECT.h5` | Original tract indices and names |
| `tractoembedding/da-full/fiber_indices.npy` | Source IDs for the selected view |
| `tractoembedding/da-full/SUBJECT-<measure>_CLR_sz<D>.nii.gz` | Model inputs for the example |
| `tracts/SUBJECT.vtp` | Original RAS geometry with cluster_idx for VTK export |

For a full view with no index file, the code checks that all lines reproduce
the three saved CLR density images exactly under NumPy indexing. Only use
this fallback for known full exports with one copy per original line.
Sampled views always require their actual indices. Out-of-grid lines are
excluded at each scale by default. Use `--edge numpy` for embeddings built
with negative-index wrapping. Match the convention used at image creation.

| Output | Contents |
| --- | --- |
| `selected.vtk` | All selected streamlines with SourceCellId, TractIndex, PixelLRC and AttentionScore |
| `overlap.vtk` | Selected lines in the requested reference tract, if any |
| `selection.npz` | Source IDs, overlap and reference IDs, pixel indices, selected pixel IDs, score_lrc and attention_score |
| `summary.json` | Selection settings, tract counts, exclusions and reference overlap |

Open the VTK files as FiberBundle in 3D Slicer with SlicerDMRI. Empty sets
produce no corresponding VTK. Reference counts include all unique reference
lines in the view, including those excluded by the boundary rule.

## How the score is constructed

1. Start with unit mass on the final CLS token of each branch. Average heads
   and normalize each attention row. Traverse all blocks in reverse order.
2. Divide the current mass equally among the attention path, block skip and,
   where enabled, the query residual on spatial tokens. Propagate attention
   via the value grid. For each path distribute mass uniformly over valid
   positions in its actual pooling window, including overlaps and padding.
   This geometric approximation ignores learned kernel weights and max-pool
   switches. It is not a mathematical inverse of the network.
3. At the inputs to zero-based blocks 4 and 2, assign the newly concatenated
   patch channels their fraction of the input width. Continue upstream with
   the rest. Backproject each scale through its patch convolution windows.
   Spatial mass plus retained CLS mass must sum to one per branch.
4. Sum scores at each original streamline's three coordinates. Average the
   scores of unique lines sharing a 320 pixel. Rank occupied pixels jointly
   across LRC and return all lines in the top fraction, rounded up. The
   default 15% is an area budget, not a calibrated clinical threshold.
   A fixed seed resolves ties (default 0, override with `--seed`).

## Archive compatibility and checks

The CLI accepts a single-subject, three-scale rollout archive generated
by `save_pooling`. It checks the subject folder name, view and archive
format before loading source lines. The standard rollout uses all blocks
and keeps the two hemispheres independent. Earlier standard pooling
archives with the same format remain readable. If you only have a single
map or a nonstandard experimental archive, repeat extraction from the
checkpoint. No training step is required.

Run from `TractoFormer-MVIT-main/` with PyTorch installed to include the
model tests.

```bash
python -m unittest -v attention_inverse.test_mapping attention_inverse.test_pooling
```

[Optional FA1 restoration tests](VALIDATION.md) apply only to the paired
synthetic FA1 experiment.
