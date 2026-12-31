# TractoMFormer: MViT Classification with DTractoEmbedding Images as inputs

This repository provides the implementation of **TractoMFormer**, which performs subject-level classification based on DTractoEmbedding images generated from diffusion MRI tractography data.

The pipeline has three stages.

1. **Spectral Embedding / DTractoEmbedding Image Generation**
2. **MViT-based Classification with Multiple Input Modalities**
3. **[Pooling-aware attention rollout and streamline recovery](#37-pooling-aware-attention-rollout)**

In addition, this repository also includes baseline models for comparison, including FC-1DCNN and ResNet-based classification methods.

---

## 1. Environment Setup

Build the environment following [INSTALL.md](TractoFormer-MVIT-main/INSTALL.md).

---

## 2. Spectral Embedding for DTractoEmbedding Image Generation

The first part of TractoMFormer is to generate DTractoEmbedding images from DTI inputs using the spectral embedding pipeline.

Use [embed.py](Spectral-embedding/embed.py) to generate embedding images from DTI inputs.

The related codes are included in the [embed_tools](Spectral-embedding/embed_tools) folder.

Some codes were originally from the `DeepWMA` folder, which can be downloaded in [DeepWMA](https://github.com/zhangfanmark/DeepWMA).

---

## 3. MViT-based Classification

The second part of TractoMFormer uses MViT to perform classification based on the generated DTractoEmbedding images.

The example configuration uses FA1, density and trace1. Run the training commands from `TractoFormer-MVIT-main/`.

### 3.1 Dataset and Configuration Settings

Set the dataset root in the loader’s `__load__` method in the following file.

```bash
./mvit/datasets/tractoembedding.py
```

For model settings, edit the configuration file:

```bash
./configs/MVITv2_mri.yaml
```

### 3.2 Editing the Modalities Used

Edit the list of modalities in `_load_data` in the following file.

```bash
./mvit/datasets/tractoembedding.py
```

For example:

```python
for mode in ['FA1', 'density', 'trace1']:
```

Then change the parameter `IN_CHANS` in:

```bash
./configs/MVITv2_mri.yaml
```

`IN_CHANS` should be set to the number of selected modalities.

For example, if three modalities are used, set:

```yaml
IN_CHANS: 3
```

### 3.3 Running the Code

Execute the code as follows:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
PYTHONPATH=$(pwd) \
nohup python ./tools/main.py \
    --cfg configs/MVITv2_mri.yaml \
    DATA.PATH_TO_DATA_DIR fold.csv \
    NUM_GPUS 2 \
    TRAIN.BATCH_SIZE 10 \
    OUTPUT_DIR path/to/your/model \
    DATA_NUM {num} \
    DATA_AUG_NUM {N} \
    > output_new500_v2.log 2>&1 &
```

### 3.4 CSV File Format

The CSV file should contain three columns:

```text
SUB_ID, DX_GROUP, fold
```

The program supports multi-fold evaluation. Five-fold cross-validation is recommended.

### 3.5 Parameter Description

`DATA_NUM` sets the number of model branches. Use `3` for attention rollout.
The checkpoint must have been trained with distinct anatomical planes.
The current [dataset loader](TractoFormer-MVIT-main/mvit/datasets/tractoembedding.py)
uses plane 0 for every branch in its fusion loop. Before training for
anatomical interpretation, ensure the input expression selects
`data_dict[precision][..., i]` for branch `i` and verify the actual plane order.
Increasing `DATA_NUM` alone does not select different planes.

`DATA_AUG_NUM` indicates the number of augmented samples used.

### 3.6 Data Path Format

The data path should follow this format:

```bash
/path/to/SUBJECT/tractoembedding/da-full/SUBJECT-trace1_CLR_sz320.nii.gz
```

The path components are defined as follows:

1. `/path/to/SUBJECT/tractoembedding`: root path
2. `SUBJECT`: subject ID
3. `da-full`: augmentation index
4. `trace1`: modality
5. `sz320`: resolution

The inverse module reads three native grids in descending order (320, 160, 80).
Each grid has separate commissural, left and right planes (CLR).

### 3.7 Pooling-aware attention rollout

[Pooling-aware rollout](TractoFormer-MVIT-main/attention_inverse/README.md)
is the only attention inverse in this repository. It traces the final CLS
token through every block of a five- or seven-block MViT. At each scale it
distributes scores over the model's pooling and patch windows. It then
looks up each original streamline at its three embedding coordinates.

**Before running** verify the training inputs as described in Section 3.5.
Use a loaded three-branch checkpoint, one subject and one matching view.
A checkpoint trained on three copies of one plane cannot support left/right
interpretation. The example assumes unnormalized FA1, density and trace1
in that order. Match the original preprocessing if yours differs.

#### 1. Install the inverse dependencies

```bash
cd TractoFormer-MVIT-main
python -m pip install -r attention_inverse/requirements.txt
```

#### 2. Save a rollout for one subject

In your inference script, after loading the trained model, run the following
once for the subject. Choose a new output filename.

```python
from pathlib import Path
from attention_inverse import load_clr_scales, save_pooling

root = Path("/path/to/SUBJECT")
model.eval()
device = next(model.parameters()).device
scales = [x.to(device) for x in load_clr_scales(root, "da-full")]
prediction = save_pooling(
    "rollout.npz", model, scales,
    subject_id=root.name, view="da-full", branch_order="CLR",
)
```

The archive holds three native maps in left, right, commissural order
(LRC), plus subject and view metadata. A previously saved single attention
image lacks the intermediate layers. Regenerate the archive from the
original checkpoint without retraining.

#### 3. Recover streamlines

```bash
python -m attention_inverse /path/to/SUBJECT rollout.npz results/subject01 --top-percent 15
```

The command averages streamline scores within each occupied 320 pixel,
ranks these pixels jointly across the three branches and retrieves every
unique streamline in the top 15% of pixels. This percentage controls area,
not the fraction of fibers or the expected recall.

| File | Contents |
| --- | --- |
| `selected.vtk` | Selected 3D streamlines with original IDs and pixel scores |
| `overlap.vtk` | Selected streamlines in the reference tract, when present |
| `selection.npz` | Selected IDs, pixel indices and the 320-grid score map |
| `summary.json` | Settings, tract counts and reference overlap metrics |

Use `--no-vtk` if the original geometry is unavailable. The reference
tract (default CST, change with `--tract AF`) affects reporting only.
Attention coverage alone cannot establish a streamline's causal effect on
classification or identify a disease-specific abnormality.

See the [module guide](TractoFormer-MVIT-main/attention_inverse/README.md)
for input files, sampled views, FA1-only models, score construction and tests.

---

# Baseline Models

This repository also includes baseline methods for comparison with TractoMFormer.

## 1. FC-1DCNN Baseline

FC-1DCNN is a CNN-based baseline model that performs classification directly on raw DTI-derived tract features, such as FA, trace, and fiber count measurements.

Different from TractoMFormer, this method does not use DTractoEmbedding images. Instead, it uses numerical tract features as input and trains CNN-based classifiers for subject-level prediction.

### Key Features

- Uses raw DTI-derived tract features as input
- Supports feature selection, such as FA, trace, and fiber count
- Supports different hemisphere settings, including left hemisphere, right hemisphere, and commissural streamlines
- Supports several CNN-based architectures, such as 1D-CNN, 2D-CNN, LeNet, and 1.5D-CNN
- Supports 5-fold cross-validation
- Can be used for classification tasks such as sex classification or disease/control classification

### Quick Start

```bash
cd FC-1DCNN/dti

nohup python main.py \
  --data-path /data05/learn2reg/zixi/csv_CNP_150 \
  --demographics-csv /data05/learn2reg/CNP_150_clean.csv \
  --subject-col SUB_ID \
  --dx-col DX_GROUP \
  --MODEL 1D-CNN \
  --INPUT-FEATURES trace1.Mean trace2.Mean \
  --HEMISPHERES left-hemisphere right-hemisphere commissural \
  --target sex \
  --NUM_CLASSES 2 \
  --LOSS CE \
  --epochs 200 \
  --L2 1e-4 \
  > train_cnp_trace.log 2>&1 &
```

---

## 2. ResNet Baseline

The ResNet baseline performs classification using spectral embedding images. It uses a ResNet50 backbone pre-trained on ImageNet and replaces the final classifier head for the target classification task.

Compared with TractoMFormer, this baseline uses a conventional CNN backbone instead of MViT. It is used to evaluate whether transformer-based multi-scale modeling can improve classification performance on DTractoEmbedding images.

### Key Features

- Uses spectral embedding images as input
- Uses ResNet50 as the backbone network
- Supports transfer learning with ImageNet pre-trained weights
- Supports different modalities, such as FA, density, and trace
- Supports different image resolutions, such as 80, 160, and 320
- Supports 5-fold cross-validation
- Automatically saves model checkpoints during training

### Quick Start

```bash
python dataloader.py

CUDA_VISIBLE_DEVICES=1 nohup python run.py > train_FA1_160.log 2>&1 &
```
