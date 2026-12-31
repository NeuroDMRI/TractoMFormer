# TractoMFormer

TractoMFormer classifies participants from diffusion MRI tractography. DTractoEmbedding projects streamlines onto 2D grids. A multiscale vision transformer (MViT) processes each anatomical branch, and the classifier averages the branch predictions. **Pooling-aware attention rollout** traces attention back to the original 3D streamlines for one participant and one view.

| Starting point | Where to begin |
|---|---|
| Whole-brain tractography | [Prepare embeddings](#prepare-embeddings) |
| Embedding images and participant labels | [Train a classifier](#train-a-classifier) |
| A trained three-branch model and a held-out participant | [Recover streamlines](#recover-streamlines) |
| The bilateral CST experiment | [Synthetic CST benchmark](#synthetic-cst-benchmark) |
| A previously saved single attention map | [Legacy maps](#legacy-maps) |
| A comparison model | [Baselines](#baselines) |

## Setup

Use the [MViT dependency list](TractoFormer-MVIT-main/INSTALL.md) and a matching PyTorch and torchvision installation. Use Python 3.9 or later for the inverse module. The source tree can be imported directly with `PYTHONPATH`. Run the MViT and inverse examples from `TractoFormer-MVIT-main/`.

```bash
git clone https://github.com/NeuroDMRI/TractoMFormer.git
cd TractoMFormer/TractoFormer-MVIT-main
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python -m pip install pandas -r attention_inverse/requirements.txt
python -m attention_inverse --help
python -m unittest -v attention_inverse.test_mapping attention_inverse.test_pooling
```

The unit tests use synthetic inputs. Run them with PyTorch installed to exercise the rollout tests. Access to participant data and trained classification weights is required for real predictions.

## Prepare embeddings

[embed.py](Spectral-embedding/embed.py) is a site-specific driver for UKF tractography. It calls [DeepWMA](https://github.com/zhangfanmark/DeepWMA), separates anatomical branches, embeds streamlines using the atlas model and produces images with the [embedding tools](Spectral-embedding/embed_tools). If you already have these outputs, skip the driver.

Before running the driver on a new system, set its input and output roots, subject list, GPU IDs, interpreter paths, external scripts and model paths. Check syntax with `python -m py_compile ../Spectral-embedding/embed.py` after adapting it.

Keep the original streamline order consistent across these files. Replace `SUBJECT` with the participant ID.

```text
SUBJECT/
├── embed.npy                            # one embedding coordinate pair per line
├── tracts/
│   ├── SUBJECT.h5                       # tract names and indices
│   └── SUBJECT.vtp                      # geometry for 3D export
└── tractoembedding/
    ├── da-full/
    │   ├── fiber_indices.npy            # original line IDs for this view
    │   ├── SUBJECT-FA1_CLR_sz320.nii.gz
    │   ├── SUBJECT-FA1_CLR_sz160.nii.gz
    │   └── SUBJECT-FA1_CLR_sz80.nii.gz
    └── da-00001/                        # optional sampled view with its own IDs
```

Repeat the three image files for each additional modality. Sampled views require their own index files. For a full view without an index file, the inverse loader checks the identity mapping against all three density images. See the [input conventions](TractoFormer-MVIT-main/attention_inverse/README.md#recover-the-original-tracks).

| Dimension | Meaning | Example |
|---|---|---|
| Anatomical branches | Separate models for the anatomical planes | Native **CLR** order is commissural, left, right |
| Channels | Measures per branch, in training order | `FA1`, `density`, `trace1` |
| Scales | Grids supplied to each branch, in model order | 320 × 320, 160 × 160, 80 × 80 |
| View | The streamlines used to make the images | `da-full` or a sampled view such as `da-00001` |

## Train a classifier

### Check the loader before training

> **Checkpoint compatibility.** The [NIfTI loader](TractoFormer-MVIT-main/mvit/datasets/tractoembedding.py) now indexes each anatomical plane separately. Older versions passed plane 0 to every branch. Verify the original training pipeline before interpreting historical checkpoints. Changing inference inputs cannot repair weights trained with duplicate planes.

1. Set `TRACTO_ROOT` to the parent directory of the participant folders. It defaults to the directory containing the CSV. `DATA.PATH_TO_DATA_DIR` points to that CSV.
2. The loader takes the first `MODEL.IN_CHANS` measures from `FA1, density, trace1`. Use 1 for FA1 alone and 3 for the [default seven-block model](TractoFormer-MVIT-main/configs/MVITv2_mri.yaml). For paired G1/G2 data, use the [five-block benchmark commands](TractoFormer-MVIT-main/g1g2/README.md).
3. Prepare a CSV with the exact header below. The [entry point](TractoFormer-MVIT-main/tools/main.py) runs five folds numbered 0–4 and sets two classes. The loader subtracts one from `DX_GROUP`, so encode the classes as 1 and 2. Keep all views and synthetic conditions of the same participant in one fold.

```csv
SUB_ID,DX_GROUP,fold
100001,1,0
100002,2,0
100003,1,1
100004,2,1
```

The rows illustrate the format. Include both classes and all five folds in the full file. Each fold holds out the rows with that fold ID and trains on the others.

### Launch five-fold training

After the checks above, adapt the paths, GPU count and batch size to your environment.

```bash
export TRACTO_ROOT=/path/to/subjects
python tools/main.py --cfg configs/MVITv2_mri.yaml \
  DATA.PATH_TO_DATA_DIR /path/to/fold.csv \
  NUM_GPUS 2 TRAIN.BATCH_SIZE 10 \
  OUTPUT_DIR /path/to/runs/tractomformer \
  DATA_MODE fusion DATA_NUM 3 DATA_AUG_NUM 1 MIXUP.ENABLE False
```

- `DATA_NUM` controls the number of branches. The inverse module requires all three. With indexed CLR planes, the first two planes are commissural and left. Explicitly select the desired indices for subsets.
- `DATA_AUG_NUM 1` reads `da-full`. A value of `N > 1` uses numbered views `da-00001` through `da-N` with five-digit padding. All requested views must exist.
- Pass the top-level `DATA_NUM` and `DATA_AUG_NUM` explicitly. The loader reads these keys independently of `DATA.NUM` and `DATA.AUG_NUM`.
- Outputs use suffixes `_0` through `_4`. Use a fresh output path for a new experiment and the matching held-out checkpoint for each participant.

<a id="37-mapping-attention-back-to-3d-streamlines"></a>
<a id="37-pooling-aware-attention-rollout"></a>

## Recover streamlines

### 1. Load a held-out checkpoint

Pooling-aware rollout supports three-branch MViTs with CLS tokens and five or seven blocks. One forward pass is sufficient. Ranking uses no paired control, gradient or target tract.

The following Python snippets share one session. This example uses a standard seven-block checkpoint from [the repository training code](TractoFormer-MVIT-main/mvit/utils/checkpoint.py), native CLR inputs and the three unnormalized measures in the supplied YAML. Adjust the paths first. If you already have a loaded model, skip the model construction and supply its exact training preprocessing.

```python
from pathlib import Path
import torch
from mvit.config.defaults import get_cfg
from mvit.models import build_model
from attention_inverse import load_clr_scales, save_pooling

root = Path("/path/to/SUBJECT")
checkpoint = Path("/path/to/held_out_checkpoint.pyth")
cfg = get_cfg()
cfg.merge_from_file("configs/MVITv2_mri.yaml")
cfg.NUM_GPUS = 0
cfg.DATA_NUM = 3
model = build_model(cfg)
state = torch.load(checkpoint, map_location="cpu", weights_only=True)
model.load_state_dict(state["model_state"], strict=True)
model.eval()
```

Use a PyTorch version that supports `weights_only=True`. Custom checkpoints may use a different state dictionary or architecture. Reconstruct the training model before loading them. Keep strict weight checks enabled.

### 2. Save attention for a single view

```python
view = "da-full"
device = next(model.parameters()).device
scales = [x.to(device) for x in load_clr_scales(
    root, view, modalities=("FA1", "density", "trace1")
)]
prediction = save_pooling(
    "rollout.npz", model, scales, subject_id=root.name,
    view=view, branch_order="CLR", symmetric=False, skip_first=False,
)
```

The input tensors have shape `[1, 3, channels, D, D]` for `D = 320, 160, 80`. The returned prediction is the model output for that view. The new archive holds `map320`, `map160` and `map80` in **LRC** order (left, right, commissural). Choose a fresh filename for each subject and view.

### 3. Export original streamlines

Use the same subject folder and view as above, and a new output directory.

```bash
python -m attention_inverse /path/to/SUBJECT rollout.npz results/subject01 \
  --view da-full --top-percent 15 --seed 0 --tract CST
```

| Output | How to use it |
|---|---|
| `selected.vtk` | Open all selected streamlines in 3D Slicer with SlicerDMRI. |
| `overlap.vtk` | Inspect selected streamlines belonging to the reference tract. |
| `selection.npz` | Recover source IDs, selected pixels and scores for quantitative analysis. |
| `summary.json` | Read the settings, tract counts, exclusions, streamline recall and precision. |

Use `--no-vtk` for IDs and counts only. Empty sets produce no corresponding VTK file. Changing `--tract CST` to `--tract AF` changes the overlap report while preserving the ranked selection. For a sampled view, pass the matching `--view` at both stages.

### How the ranking works

The [rollout and selection code](TractoFormer-MVIT-main/attention_inverse/pooling.py) performs four steps.

1. Start at the final CLS token in each branch. Average attention heads and trace the attention, skip and applicable query-residual paths backwards through the blocks.
2. Distribute each path's score over the valid positions in its actual pooling and patch windows. At multiscale concatenations, allocate scores according to the incoming channel widths. This geometric approximation ignores learned kernel weights and max-pool switches.
3. Sum the three map values at each original streamline's embedding coordinates. Average these sums across the unique streamlines sharing a 320-grid pixel.
4. Rank occupied pixels jointly across all three branches. Select the top fraction, rounding up, and recover **every streamline** in the selected pixels. The seed resolves ties.

A 15% budget covers 15% of occupied pixels, subject to rounding. The fraction of streamlines can differ because pixel occupancy varies. A high score describes attention routing. To test whether selected inputs affect a prediction, see the [FA1 intervention protocol](TractoFormer-MVIT-main/attention_inverse/VALIDATION.md).

## Synthetic CST benchmark

**[Run the paired G1/G2 workflow](TractoFormer-MVIT-main/g1g2/README.md)** to build the paired views, train five folds or evaluate saved checkpoints. The command below reads the benchmark cache and existing fold weights, reruns full G2 rollout and calculates both streamline and pixel metrics. Use a fresh output directory. Optional `--vtk` exports 3D geometry.

```bash
python -m g1g2 evaluate --cache /path/to/cache --weights /path/to/weights \
  --subjects /path/to/subjects --output /path/to/new-results
```

**Question.** When FA1 is reduced by 50% in both corticospinal tracts (CST), how much of the modified region does the selected area cover?

The experiment used 100 HCP participants in five subject-level folds (80 training and 20 held out per fold), with no added Gaussian noise. G1 retained the original FA1 and G2 contained the bilateral reduction. The five-block, FA1-only models used independent scaling and random erasing during training. Rollout used only the **full G2 view** for each held-out participant.

| Setting | General example | Bilateral CST experiment |
|---|---|---|
| Input | FA1, density, trace1 | Modified G2 FA1 only |
| `symmetric` | `False` | `True` |
| `skip_first` | `False` | `True` |
| Occupied pixel budget | 15% | 30% |
| Tie-breaking seed | 0 | Numeric participant ID |

`symmetric=True` averages left and right maps at each scale and leaves the commissural map unchanged. This assumes aligned bilateral changes and can highlight an unaffected side. Keep it off for unknown or unilateral changes. `skip_first=True` omits only block 0's attention path during rollout. Both options leave the original classifier output unchanged.

### Apply the benchmark settings

These settings reproduce the **extraction and selection protocol**. Exact numerical replication also requires the original five trained models, held-out splits, modified G2 tensors and matching embedding indices. The repository does not include these participant-level experiment assets. The default training YAML describes a different architecture.

Use the matching five-block model in evaluation mode. Set `root` to the subject directory with matching streamline geometry. Supply `g2_scales` in CLR order from the modified G2 inputs, with one FA1 channel at each scale. If that directory contains the actual modified images, load them as follows. For cached G2 tensors, use those tensors directly instead of reloading unmodified images.

```python
model.eval()
device = next(model.parameters()).device
g2_scales = [x.to(device) for x in load_clr_scales(
    root, "da-full", modalities=("FA1",)
)]
prediction = save_pooling(
    "g2_rollout.npz", model, g2_scales, subject_id=root.name,
    view="da-full", branch_order="CLR", symmetric=True, skip_first=True,
)
```

```bash
SUBJECT_DIR=/path/to/100001
ID=$(basename "$SUBJECT_DIR")
python -m attention_inverse "$SUBJECT_DIR" g2_rollout.npz "results/$ID/top30" \
  --top-percent 30 --seed "$ID" --tract CST --view da-full
```

### Measure coverage and precision

`summary.json` reports streamline overlap. To calculate pixel metrics, count each occupied branch and coordinate pair once, even if it contains several CST streamlines or a mixture of tracts. The following example assumes all reference CST lines have valid coordinates, as verified for this experiment.

```python
import numpy as np

with np.load(Path("results") / root.name / "top30" / "selection.npz") as z:
    truth = z["reference_ids"]
    selected = z["ids"]
    target_pixels = np.unique(z["pixel_lrc"][truth])
    chosen_pixels = z["selected_pixels"]
    assert len(truth) and len(selected) and np.all(target_pixels >= 0)
    assert len(chosen_pixels)
    for name, ref, chosen in [
        ("Streamline", truth, selected),
        ("Pixel", target_pixels, chosen_pixels),
    ]:
        hits = np.intersect1d(ref, chosen).size
        print(name, f"recall={hits / len(ref):.2%}", f"precision={hits / len(chosen):.2%}")
```

Compute ratios per participant, then average the unrounded ratios. Recall divides hits by the reference count. Precision divides hits by the selected count.

| Target at Top 30% | Mean recall | Mean precision | Participants with recall ≥ 98% |
|---|---:|---:|---:|
| CST streamlines | **98.94%** | 5.51% | 86/100 |
| Pixels containing a modified CST streamline | **98.27%** | 12.02% | 72/100 |

Both recalls reached 98% in 72 of 100 participants. The last fold fell below 98% on both measures.

<details>
<summary>Held-out recall by fold (20 participants per fold)</summary>

| Fold ID | Streamline recall | Pixel recall | Both ≥ 98% |
|---|---:|---:|---:|
| 0 | 99.47% | 99.07% | 17/20 |
| 1 | 99.00% | 98.33% | 14/20 |
| 2 | 98.89% | 98.09% | 13/20 |
| 3 | 99.94% | 99.88% | 20/20 |
| 4 | 97.41% | 96.00% | 8/20 |

</details>

Many other tracts were also selected. These results measure coverage in a fixed bilateral simulation. They do not establish classification accuracy, individual lesion localization or performance in CNP or PPMI. When applying rollout to a clinical cohort, check each checkpoint's training inputs and interpret anatomical overlap as tract composition unless independent ground truth is available.

## Legacy maps

Existing single-map `.npy` or `.npz` inputs use a per-branch z-score threshold (default `z > 2`). A final CLS map lacks the intermediate attentions required for multiscale rollout. See the [inverse module guide](TractoFormer-MVIT-main/attention_inverse/README.md#earlier-single-map-workflow).

```bash
python -m attention_inverse /path/to/SUBJECT cls.npy results/legacy \
  --order LRC --threshold 2 --tract CST
```

## Baselines

Use the same participant splits and label definitions when comparing models. The commands below start from the repository root.

**[FC-1DCNN](FC-1DCNN/dti/main.py)** trains on numerical tract features. This five-fold example uses two trace measures for sex classification. See [CLI options](FC-1DCNN/dti/DTI/cli.py) for feature and model choices.

```bash
cd FC-1DCNN/dti
python main.py --data-path /path/to/tract_csvs \
  --demographics-csv /path/to/demographics.csv \
  --subject-col SUB_ID --dx-col DX_GROUP --MODEL 1D-CNN \
  --INPUT-FEATURES trace1.Mean trace2.Mean \
  --HEMISPHERES left-hemisphere right-hemisphere commissural \
  --target sex --NUM_CLASSES 2 --LOSS CE --epochs 200 --L2 1e-4
```

**[ResNet50](ResNet/run.py)** uses DTractoEmbedding images and ImageNet initialization. Set `root_dir`, `csv_path`, `module` and `size` in the script. It imports [the data loader](ResNet/dataloader.py) and runs five folds.

```bash
cd ResNet
python run.py
```
