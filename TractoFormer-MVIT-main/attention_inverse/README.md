# From attention pixels to streamlines

This module maps the last MViT block's CLS attention to the original tractography.
It reads the coordinates and line IDs saved by [embed.py](../../Spectral-embedding/embed.py).
It does not require retraining or editing the source VTP.

## Run on a saved map

Run from `TractoFormer-MVIT-main/` with Python 3.9+ in a separate environment or
your existing model environment.

```bash
python -m pip install -r attention_inverse/requirements.txt
python -m attention_inverse /path/to/SUBJECT cls.npy results/subject01
```

Pass a new output directory. The subject folder should contain these matching files.

```text
SUBJECT/
├── embed.npy                         # one (x, y) per original VTP line
├── tractoembedding/da-full/fiber_indices.npy
└── tracts/
    ├── SUBJECT.h5                    # tract_list and tract_name
    └── SUBJECT.vtp                   # RAS polylines with cluster_idx
```

Use the numeric map before color mapping, rotation or cropping. The default
shape is `[3, 320, 320]` in **left, right, commissural (LRC)** order, with
native embedding axes `[x, y]`. For an NPZ pass `maps.npz --key cls5`.
Use `--order CLR` for a map stored in commissural, left, right order.
Use `--view da-00001` only if the map came from that exact sampled view.
For a group map, average the aligned, peak-normalized individual maps
before z-scoring and run the command separately for each subject's geometry.

| Output | Meaning |
| --- | --- |
| `selected.vtk` | All unique lines in suprathreshold pixels, across all tracts |
| `overlap.vtk` | Subset with the requested reference label (default CST) |
| `selection.npz` | Original IDs, reference IDs, overlap IDs, native z maps and pixel indices |
| `summary.json` | Counts by tract, number excluded, recall and precision for the requested tract |

Open the VTKs as **FiberBundle** in 3D Slicer with SlicerDMRI. Use point
fiber orientation for directional colors. Each line carries `SourceCellId`
(zero-based), `TractIndex`, `AttentionZ` and `PixelLRC`. Empty selections
produce no corresponding VTK. Use `--no-vtk` for IDs and counts without VTK.

## Get a map from the existing model

Use the trained, held-out three-branch FusionModel in evaluation mode.
In the FA1 experiment the model receives **CLR** and the saved map uses **LRC**.
Each input below is a tensor of shape `[B, 3, 1, D, D]` in **LRC** order.
Keep channel and scale order consistent with the checkpoint. Check that the
loader supplies three distinct anatomical channels. Some older loaders repeat
channel 0 for every branch, which cannot support lateralized interpretation.

```python
import numpy as np
import torch
from attention_inverse import final_cls

model.eval()
scales = [x320, x160, x80]  # Full view, same subjects, on the model device
with torch.no_grad():
    prediction = model([[x[:, branch] for x in scales] for branch in (2, 0, 1)])
    maps = final_cls(model)  # Read immediately, before another forward pass
np.save("cls.npy", maps[0])
```

For each branch, `final_cls` averages heads, reads the CLS query over spatial
keys, normalizes by the spatial maximum and upsamples with bilinear
interpolation (`align_corners=False`). The CLI standardizes the full grid
within each branch using population SD and selects **z > 2** by default
(`--threshold`). This is a final-layer map, distinct from attention rollout.

## Check the inverse

The native coordinate is `round(embed * (D / 6.4)) + D // 2 - D // 10` on
both axes. The synthetic experiment excludes out-of-grid lines. Use
`--edge numpy` for legacy NumPy negative-index wrapping. Each pixel may
contain multiple streamlines. Repeated draws contribute to a forward mean,
but an original ID appears only once in the exported selection.

```python
import numpy as np

with np.load("results/subject01/selection.npz") as result:
    x, y = 160, 160
    pixel = np.ravel_multi_index((0, x, y), result["z_lrc"].shape)
    ids = result["ids"]
    print(ids[result["pixel_lrc"][ids] == pixel])  # selected left lines
```

The tract names assign the original branches. The requested target
(`--tract CST` or e.g. `--tract AF`) filters the result only after selection.
Overlap measures localization against reference labels. It does not establish
that each line was necessary for classification.

- [Optional FA1 restoration and conditional group tests](VALIDATION.md)
- Run `python -m unittest -v attention_inverse.test_mapping` for synthetic tests.
  Model tests require the repository's PyTorch environment.
