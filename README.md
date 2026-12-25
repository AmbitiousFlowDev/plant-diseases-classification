<div align="center">

# Transfer Learning for Plant Disease Detection

**A Comparative Study of EfficientNetV2, MobileNetV3, ConvNeXtV2, and ViT-Base**

**Under Three Adaptation Regimes: Feature Extraction · Partial Fine-Tuning · Full Fine-Tuning**

![Course](https://img.shields.io/badge/Course-Deep%20Learning-blue)
![Program](https://img.shields.io/badge/Master-ISI%20S3-green)
![Year](https://img.shields.io/badge/Academic%20Year-2026--2027-green)
![Framework](https://img.shields.io/badge/PyTorch%20%2B%20timm-orange)
![Tracking](https://img.shields.io/badge/Tracking-MLflow-lightgrey)
![Status](https://img.shields.io/badge/Status-In%20Progress-yellow)

Département d'Informatique · Faculté des Sciences Semlalia, Université Cadi Ayyad, Marrakech

Supervised by **Pr. Mustapha AATILA**

</div>

---

## Overview

Plant diseases cause significant agricultural losses, and manual diagnosis is slow, subjective and hard to scale. This project asks:

> **To what extent can Transfer Learning enhance plant disease classification, and which combination of architecture and adaptation strategy yields the optimal balance of accuracy, computational efficiency, and robustness?**

Pre-trained ImageNet backbones are adapted to a 21-class leaf-disease dataset with three strategies of increasing depth, and compared with a CNN trained from scratch that has no pre-training. Every model is trained under the same hyperparameters, data splits and training loop, so differences come from the architecture and the strategy alone.

### Progress

| Item | Status |
|---|---|
| Dataset download, validation, stratified split | ✅ Done — [`01_data_and_preprocessing.ipynb`](notebooks/01_data_and_preprocessing.ipynb) |
| EfficientNetV2-S × 3 strategies | ✅ Done — [`02_efficientnetv2_strategies_classification.ipynb`](notebooks/02_efficientnetv2_strategies_classification.ipynb) |
| ConvNeXtV2-Tiny × 3 strategies | ✅ Done — [`03_convnextv2_strategies_classification.ipynb`](notebooks/03_convnextv2_strategies_classification.ipynb) |
| ViT-Base/16 × 3 strategies | ✅ Done — [`04_vit_base_strategies_classification.ipynb`](notebooks/04_vit_base_strategies_classification.ipynb) |
| MobileNetV3-Large × 3 strategies | ✅ Done — [`05_MobileNetV3Large.ipynb`](notebooks/05_MobileNetV3Large.ipynb) |
| Baseline CNN trained from scratch | ✅ Done — [`06_cnn_scratch_baseline.ipynb`](notebooks/06_cnn_scratch_baseline.ipynb) |
| Grad-CAM interpretability | ✅ Done — [`07_gradcam_interpretability.ipynb`](notebooks/07_gradcam_interpretability.ipynb) |
| Efficiency benchmarks, robustness tests, multi-seed runs | ⏳ Pending |
| Paper | 🚧 Draft in [`paper/`](paper/) |

## Dataset

[Plant Leaf Diseases](https://www.kaggle.com/datasets/moazawadali/plant-leaf-diseases) (Kaggle, `moazawadali/plant-leaf-diseases`, version 3), downloaded with `kagglehub`.

- **40,223 images, 21 classes, 4 crops:** Corn (4 classes), Grape (4), Potato (3), Tomato (10).
- **Imbalance:** from 1,000 images (Potato Early Blight, Potato Late Blight) to 3,235 (Tomato Late Blight), a 3.2 : 1 ratio.
- **Split:** stratified 70 / 15 / 15 with seed 42, after removing unreadable files. The split is saved once in [`data/splits/`](data/splits/) and reused by every model.

| Split | Images |
|---|---|
| Train | 28,156 |
| Validation | 6,033 |
| Test | 6,034 |

Per-class counts are in [`results/split_counts.csv`](results/split_counts.csv).

![Class distribution per split](results/figures/split_class_counts.png)

## Method

### Models

All backbones come from [timm](https://github.com/huggingface/pytorch-image-models) with ImageNet-pretrained weights. The original classifier is replaced by a new 21-class linear head.

| Model | timm checkpoint | Parameters | Pre-training |
|---|---|---|---|
| EfficientNetV2-S | `tf_efficientnetv2_s` | 20.2M | ImageNet-1k |
| ConvNeXtV2-Tiny | `convnextv2_tiny.fcmae_ft_in22k_in1k` | 27.9M | FCMAE, ImageNet-22k → 1k |
| ViT-Base/16 | `vit_base_patch16_224.augreg2_in21k_ft_in1k` | 85.8M | ImageNet-21k → 1k |
| MobileNetV3-Large | `mobilenetv3_large_100.ra_in1k` | 4.2M | ImageNet-1k (RandAugment recipe) |

### Baseline: CNN trained from scratch

To measure what pre-training contributes, a plain CNN with random initialisation is trained on the same data ([`06_cnn_scratch_baseline.ipynb`](notebooks/06_cnn_scratch_baseline.ipynb)).

| Setting | Value |
|---|---|
| Architecture | 5 VGG-style blocks of 2 × (3×3 conv → BatchNorm → ReLU) + 2×2 max-pool, with 32 / 64 / 128 / 256 / 256 channels, then global average pooling, dropout 0.3 and a 21-class linear layer |
| Parameters | 2.36M, all trainable (about the size of MobileNetV3-L) |
| Initialisation | Kaiming-normal for convolutions, PyTorch default for the linear layer |
| Learning rate | 1e-3 for every layer (the rate the transfer models use for their new head, since every weight is new) |
| Normalisation | Per-channel mean/std of the training split, computed in the notebook: mean (0.456, 0.482, 0.399), std (0.200, 0.185, 0.212) |

Two runs:

- **`scratch`** uses the shared 30-epoch budget and is the controlled comparison.
- **`scratch_extended`** allows up to 40 epochs, with everything else unchanged. It checks whether the 30-epoch budget still limits the scratch CNN, and is not part of the controlled comparison.

### Adaptation strategies

| Strategy | What trains | EfficientNetV2-S | ConvNeXtV2-T | ViT-B/16 | MobileNetV3-L |
|---|---|---|---|---|---|
| **Feature extraction** | New head only, backbone frozen | 26.9K (0.1%) | 16.1K (0.1%) | 16.1K (0.02%) | 26.9K (0.6%) |
| **Partial fine-tuning** | Head + last part of the backbone | last 2 stages + `conv_head`/`bn2`: 18.4M (91.0%) | last 2 of 4 stages + `head.norm`: 26.6M (95.5%) | last 6 of 12 blocks + `norm`: 42.5M (49.6%) | last 2 of 7 stages + `conv_head`: 3.4M (81.3%) |
| **Full fine-tuning** | Everything | 20.2M (100%) | 27.9M (100%) | 85.8M (100%) | 4.2M (100%) |

Frozen BatchNorm layers (EfficientNetV2, MobileNetV3) are kept in inference mode so their running statistics do not change. ConvNeXt and ViT use LayerNorm, which has no running statistics.

### Shared training conditions

Every run reads the same [`configs/base.yaml`](configs/base.yaml) and uses the same training code.

| Setting | Value |
|---|---|
| Input size | 224 × 224 (resize) |
| Normalization | The backbone's own pre-training mean/std (0.5/0.5 for EfficientNetV2 and ViT, ImageNet statistics for ConvNeXtV2 and MobileNetV3; training-split statistics for the scratch CNN) |
| Data augmentation | None |
| Optimizer | Adam |
| Learning rate | 1e-3 for the new head, 1e-5 for unfrozen backbone layers |
| Batch size | 32 |
| Epochs | At most 30; early stopping on validation loss (patience 5, min Δ 0.001); the weights from the best epoch are restored |
| Loss | Cross-entropy |
| Precision | Automatic mixed precision (CUDA) |
| Seed | 42 |

Metrics are computed on the held-out test set. Precision, recall and F1 are macro-averaged (each class counts equally); AUC is macro one-vs-rest.

## Results

Single seed (42), 6,034 test images. Source: [`results/summary.csv`](results/summary.csv).

| Model | Strategy | Accuracy | Precision | Recall | F1 | AUC | Trainable / total | Epochs (best) | Training time |
|---|---|---|---|---|---|---|---|---|---|
| EfficientNetV2-S | Feature extraction | 0.9528 | 0.9635 | 0.9621 | 0.9627 | 0.9989 | 26.9K / 20.2M | 21 (16) | 22 min |
| EfficientNetV2-S | Partial | 0.9725 | 0.9792 | 0.9780 | 0.9785 | 0.9995 | 18.4M / 20.2M | 18 (13) | 25 min |
| EfficientNetV2-S | Full | 0.9705 | 0.9764 | 0.9772 | 0.9767 | 0.9994 | 20.2M / 20.2M | 13 (8) | 25 min |
| ConvNeXtV2-T | Feature extraction | 0.9526 | 0.9632 | 0.9617 | 0.9623 | 0.9989 | 16.1K / 27.9M | 18 (13) | 18 min |
| ConvNeXtV2-T | Partial | 0.9798 | 0.9844 | 0.9841 | 0.9841 | 0.9996 | 26.6M / 27.9M | 9 (4) | 16 min |
| ConvNeXtV2-T | Full | 0.9745 | 0.9807 | 0.9801 | 0.9803 | 0.9995 | 27.9M / 27.9M | 8 (3) | 23 min |
| ViT-B/16 | Feature extraction | 0.9629 | 0.9716 | 0.9705 | 0.9708 | 0.9991 | 16.1K / 85.8M | 12 (7) | 12 min |
| ViT-B/16 | **Partial** | **0.9857** | **0.9892** | **0.9898** | **0.9893** | **0.9997** | 42.5M / 85.8M | 9 (4) | 16 min |
| ViT-B/16 | Full | 0.9821 | 0.9863 | 0.9859 | 0.9858 | **0.9997** | 85.8M / 85.8M | 8 (3) | 29 min |
| MobileNetV3-L | Feature extraction | 0.9519 | 0.9627 | 0.9623 | 0.9624 | 0.9987 | 26.9K / 4.2M | 23 (18) | 22 min |
| MobileNetV3-L | Partial | 0.9697 | 0.9750 | 0.9759 | 0.9753 | 0.9993 | 3.4M / 4.2M | 13 (8) | 13 min |
| MobileNetV3-L | Full | 0.9723 | 0.9778 | 0.9790 | 0.9783 | 0.9995 | 4.2M / 4.2M | 17 (12) | 17 min |
| *CNN (scratch)* | *Baseline, ≤ 30 epochs* | *0.9660* | *0.9733* | *0.9726* | *0.9726* | *0.9994* | *2.4M / 2.4M* | *30 (26)* | *27 min* |
| *CNN (scratch)* | *Extended, ≤ 40 epochs* | *0.9667* | *0.9748* | *0.9755* | *0.9747* | *0.9993* | *2.4M / 2.4M* | *33 (28)* | *29 min* |

> **Training times are not comparable between models.** They are wall-clock times, and the GPU was not always dedicated to one run (other notebook kernels were sometimes running at the same time). Compare times only within one model, or re-run on a single dedicated GPU before drawing conclusions about cost.

### Observations

All runs below use the 30-epoch budget. Every run except the scratch CNN stopped early, before reaching the limit.

- **Best model:** ViT-B/16 with partial fine-tuning: 98.57% accuracy, macro-F1 0.989, 86 errors out of 6,034. ViT-B/16 full (98.21%, 108 errors) and ConvNeXtV2-T partial (97.98%, 122 errors) follow. The best EfficientNetV2-S run (partial, 97.25%, 166 errors) and the best MobileNetV3-L run (full, 97.23%, 167 errors) are almost tied.
- **Fine-tuning a pre-trained model beats training from scratch.** The scratch CNN reaches 96.60% (205 errors). The best run of each model gains between +0.6 points (EfficientNetV2-S, MobileNetV3-L) and +2.0 points (ViT-B/16) over it, which cuts errors by 19% to 58%. With up to 40 epochs the scratch CNN barely moves (96.67%, 201 errors), so the epoch budget does not explain the remaining gap.
- **Feature extraction loses to training from scratch.** With frozen ImageNet features, all four models (95.19%–96.29%) score below the scratch CNN. Even ViT, which has the strongest frozen features, is 0.3 points below it. On a dataset of this size (28K training images), the gain from pre-training comes from adapting the backbone, not from reusing its features unchanged.
- **The same tomato classes are hardest with or without pre-training.** For both the scratch CNN and ViT-B/16 partial, the lowest per-class F1 scores are Tomato Leaf Mold and Late Blight, followed by Septoria Leaf Spot and Early Blight. Pre-training raises them (Leaf Mold 0.89 → 0.93, Late Blight 0.91 → 0.94) without changing which classes they are.
- **Fine-tuning beats feature extraction for every model.** From feature extraction to the best fine-tuned run, accuracy rises by +2.0 points for EfficientNetV2, +2.7 for ConvNeXtV2, +2.3 for ViT and +2.0 for MobileNetV3.
- **Partial is better than full for three of the four models:** ViT (+0.4 points), ConvNeXtV2 (+0.5) and EfficientNetV2 (+0.2). MobileNetV3-L is the exception, where full beats partial by 0.3 points. With a single seed, gaps of this size are within noise, but unfreezing the whole backbone gives no consistent gain here, and partial usually trains faster.
- **MobileNetV3-L is the efficiency option.** With 4.2M parameters (5–20× fewer than the others), its full run reaches 97.23%, the same as EfficientNetV2-S partial (97.25%) with a fifth of the parameters.
- **The scratch CNN is the only run that used the whole budget.** At 30 epochs, its best epoch was 26. The extended run stopped early at epoch 33 (best epoch 28) and gained only +0.07 points.
- **Fine-tuned models converge fast:** they reached their best validation loss at epoch 3–13, and the ViT and ConvNeXtV2 runs at epoch 3–4. Feature extraction is slower (best epoch 7–18), because only the head learns.
- **AUC is at least 0.998 for every run,** so it barely separates the models. Macro-F1 and accuracy are the more informative metrics here.

### Figures

![Every run against the scratch baseline](results/figures/scratch_vs_transfer.png)

<details>
<summary>Training curves and confusion matrices</summary>

**EfficientNetV2-S**

![EfficientNetV2 curves](results/figures/efficientnetv2_curves.png)
![EfficientNetV2 confusion matrices](results/figures/efficientnetv2_confusion.png)

**ConvNeXtV2-T**

![ConvNeXtV2 curves](results/figures/convnextv2_curves.png)
![ConvNeXtV2 confusion matrices](results/figures/convnextv2_confusion.png)

**ViT-B/16**

![ViT-Base curves](results/figures/vit_base_curves.png)
![ViT-Base confusion matrices](results/figures/vit_base_confusion.png)

**MobileNetV3-L**

![MobileNetV3-Large curves](results/figures/mobilenetv3large_curves.png)
![MobileNetV3-Large confusion matrices](results/figures/mobilenetv3large_confusion.png)

**CNN from scratch**

![CNN scratch curves](results/figures/cnn_scratch_curves.png)
![CNN scratch confusion matrices](results/figures/cnn_scratch_confusion.png)

</details>

## Interpretability (Grad-CAM)

[`07_gradcam_interpretability.ipynb`](notebooks/07_gradcam_interpretability.ipynb) applies Grad-CAM (Selvaraju et al., 2017, [`selvaraju2017gradcam`](paper/references.bib)) to the saved weights of 13 runs (all except the extended scratch run). Nothing is retrained. Grad-CAM weights the last spatial feature map by the gradient of a class score, which shows which image regions drive that score.

| Model | Target layer | CAM grid |
|---|---|---|
| EfficientNetV2-S | `bn2` (after `conv_head`) | 7×7 |
| ConvNeXtV2-T | `stages[-1]` | 7×7 |
| ViT-B/16 | `blocks[-1].norm1`, patch tokens reshaped (CLS token dropped) | 14×14 |
| MobileNetV3-L | `blocks[-1]` (`conv_head` acts on the pooled vector) | 7×7 |
| CNN (scratch) | Last ReLU before the final max-pool | 14×14 |

**Sanity check.** Each reloaded model was run on 256 test images, and its predictions match the saved `preds.npz` for all 13 runs (100% agreement).

**Image set.** All 6,034 test images of the current split. No model was trained on them.

### Leaf focus

To measure whether the models look at the leaf or the background, a colour-based mask separates the leaf from the plain studio backdrop. It is applied to 680 grape, potato and tomato images, 40 per class for 17 classes (corn images are close-ups and are excluded). On average the leaf covers 46% of the image. Two scores per image:

- **Leaf energy:** share of the CAM's total mass that falls on the leaf. Above 0.46 means the model prefers the leaf to the background.
- **Peak on leaf** ("pointing game"): whether the CAM's maximum lies on the leaf.

Source: [`results/gradcam/leaf_focus_summary.csv`](results/gradcam/leaf_focus_summary.csv).

| Model | Leaf energy: FE → partial → full | Peak on leaf: FE → partial → full |
|---|---|---|
| EfficientNetV2-S | 0.58 → 0.62 → 0.63 | 88% → **94%** → 94% |
| ConvNeXtV2-T | 0.60 → 0.64 → 0.63 | 72% → 80% → 81% |
| ViT-B/16 | 0.72 → **0.83** → 0.82 | 80% → 92% → 91% |
| MobileNetV3-L | 0.65 → 0.70 → 0.69 | 87% → 92% → 93% |
| *CNN (scratch)* | *0.65* | *90%* |

![Grad-CAM leaf focus per run](results/figures/gradcam_leaf_focus.png)

### Findings

- **Every model looks at the leaf more than at the background.** Leaf energy is between 0.58 and 0.83 for all 13 runs, above the 0.46 leaf area, and the CAM peak lies on the leaf in 72%–94% of images.
- **Fine-tuning moves attention onto the leaf.** For every model, both fine-tuned runs score higher than feature extraction on both measures. The largest gains are ViT (leaf energy 0.72 → 0.83, peak 80% → 92%) and ConvNeXtV2 (peak 72% → 80%). Frozen ImageNet features spread part of their evidence over the backdrop.
- **Partial and full fine-tuning focus on the leaf equally.** For every model the two differ by about 0.01 in leaf energy and at most 1 point in peak on leaf.
- **ViT-B/16 puts the most CAM energy on the leaf** (0.83 for partial, the most accurate run). The fine-tuned EfficientNetV2-S runs have the highest peak on leaf (94%). Their coarser 7×7 maps spill over leaf edges, which lowers leaf energy but matters less for the peak (see [Limitations](#limitations)).
- **The scratch CNN focuses on the leaf about as well as the fine-tuned CNNs** (leaf energy 0.65, peak 90%). Its CAM peak lands on the leaf more often than for any frozen backbone (72%–88%). Its lower accuracy does not come from looking at the background.
- **The hardest classes are confused in pairs, mostly in one direction.** ViT-B/16 partial makes 70 errors on the four hardest tomato classes. 45 of them are Leaf Mold ↔ Late Blight, and 38 of those are Late Blight predicted as Leaf Mold. The next most frequent are Septoria Leaf Spot → Bacterial Spot (6) and Early Blight ↔ Late Blight (7).
- **Pre-training fixes almost half of the scratch CNN's errors.** 97 of its 205 test errors are classified correctly by all four transfer models shown in the gallery.
- **Wrong predictions tend to look less at the leaf.** In 12 of the 13 runs, wrong predictions put less CAM energy on the leaf than correct ones. The gap ranges from small (ViT-B/16 full: 0.82 vs 0.81) to large (ConvNeXtV2-T full: 0.63 vs 0.44; ViT-B/16 partial: 0.83 vs 0.60). ConvNeXtV2 feature extraction is the exception (0.60 vs 0.60). Each run has only 7–26 errors among these 680 images, so this is a tendency, not a firm result.

<details>
<summary>Grad-CAM figures</summary>

**Gallery:** one correctly classified image for two classes per crop. Columns: the most accurate run of each model, ViT-B/16 partial, ConvNeXtV2-T partial, EfficientNetV2-S partial, MobileNetV3-L full, and the CNN (scratch).

![Grad-CAM gallery](results/figures/gradcam_gallery.png)

**Strategies:** the same images through feature extraction, partial and full fine-tuning (frame: green = correct, red = wrong).

![Grad-CAM per strategy](results/figures/gradcam_strategies.png)

**Hard tomato classes:** ViT-B/16 partial errors, with the CAM for the predicted (wrong) class and for the true class.

![Grad-CAM hard classes](results/figures/gradcam_hard_classes.png)

**Scratch vs transfer:** images the scratch CNN misclassifies and every transfer model gets right.

![Grad-CAM scratch vs transfer](results/figures/gradcam_scratch_vs_transfer.png)

**Leaf masks** used for the leaf-focus scores (backdrop darkened).

![Leaf masks](results/figures/gradcam_leaf_masks.png)

</details>

## Repository Structure

```text
.
├── configs/base.yaml          # Shared hyperparameters for every model
├── data/
│   ├── provenance.json        # Kaggle source and download time
│   ├── raw/                   # Dataset (git-ignored, filled by notebook 01)
│   └── splits/                # train/val/test CSVs, class list, normalization stats
├── notebooks/
│   ├── 01_data_and_preprocessing.ipynb
│   ├── 02_efficientnetv2_strategies_classification.ipynb
│   ├── 03_convnextv2_strategies_classification.ipynb
│   ├── 04_vit_base_strategies_classification.ipynb
│   ├── 05_MobileNetV3Large.ipynb
│   ├── 06_cnn_scratch_baseline.ipynb
│   └── 07_gradcam_interpretability.ipynb
├── src/
│   ├── datasets/              # PlantDataset and Preprocessor (resize + normalize)
│   └── tracking.py            # MLflow setup (local SQLite store)
├── results/
│   ├── <model>_<strategy>/    # config_used.yaml, history.csv, metrics.json, preds.npz (+ model.pt, git-ignored)
│   ├── cnn_scratch[_extended]/ # same files for the baseline (+ norm_stats.json)
│   ├── figures/               # Curves, confusion matrices, dataset plots, Grad-CAM figures
│   ├── gradcam/               # Leaf-focus tables (per image, per run)
│   ├── split_counts.csv
│   └── summary.csv            # One row per run
├── mlflow.db, mlruns/         # MLflow runs and artifacts
├── paper/                     # main.tex, references.bib
└── requirements.txt
```

## Setup

The notebooks were run on Linux (WSL 2, Ubuntu 24.04) with Python 3.12 and an NVIDIA RTX 3070 (8 GB). Peak GPU memory for the largest run, ViT-B/16 full fine-tuning at batch 32, is about 3.5 GB.

```bash
git clone https://github.com/AmbitiousFlowDev/plant-diseases-classification.git
cd plant-diseases-classification
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # installs CUDA builds of PyTorch
```

Run the notebooks in order:

1. **`01_data_and_preprocessing.ipynb`** downloads the dataset into `data/raw/` (`kagglehub`, no token needed), validates it, writes the splits and normalization statistics, and logs a data run to MLflow.
2. **`02`, `03`, `04`, `05`** each train one model with the three strategies. Each writes `results/<model>_<strategy>/`, adds its rows to `results/summary.csv`, saves its figures, and logs every run to MLflow.
3. **`06`** trains the from-scratch CNN baseline: the 30-epoch run, plus the extended run unless `RUN_EXTENDED = False`. Run it after `02`–`05`, because its last figure compares every row in `summary.csv`.
4. **`07`** computes Grad-CAM maps from the saved `results/<run>/model.pt` weights (no retraining) and checks first that each reloaded model reproduces its saved test predictions.

### Experiment tracking

Runs are logged to a local MLflow store (`mlflow.db`, artifacts in `mlruns/`) under the experiment `plant-disease-transfer-learning`. To browse them:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

`src/tracking.py` points the experiment's artifact folder at the current checkout on every start. This is needed because `mlflow.db` is committed and would otherwise contain another machine's absolute paths.

## Limitations

- **No near-duplicate filtering.** The splits are stratified by class but not checked for near-duplicate images. This Kaggle dataset contains near-duplicates, so some test images may closely resemble training images and test accuracy may be optimistic.
- **Single seed.** Each configuration was trained once; differences below about 0.5 points may not be significant.
- **One shared recipe.** Plain Adam with no augmentation, warmup or weight decay is fair across models but not optimal for each. ViT in particular usually benefits from AdamW, warmup and augmentation.
- **Partial fine-tuning is not equally deep.** It trains 91–95% of the parameters for EfficientNetV2 and ConvNeXtV2, 81% for MobileNetV3, but 50% for ViT, because ViT's blocks are all the same size.
- **The scratch baseline is one untuned design.** The CNN uses the shared recipe (no augmentation and no learning-rate schedule) and a single architecture. A tuned scratch model would probably narrow the gap, so the gains above measure pre-training under this recipe, not its upper bound.
- **`data/splits/norm_stats.json` has a wrong `dataset` entry.** It gives a mean of 0.1672 for all three channels, while the training split's real mean is about (0.456, 0.482, 0.399). No result depends on it: notebooks 02–05 use their backbones' statistics, and notebook 06 computes its own.
- **Grad-CAM scores are approximate.** The leaf mask is a colour heuristic (it can miss pale or heavily diseased tissue), corn is excluded, and 7×7 CAMs (EfficientNetV2, ConvNeXtV2, MobileNetV3) spill over leaf edges more than 14×14 ones (ViT, scratch CNN) once upsampled, which slightly lowers their leaf energy. The leaf-focus scores use 680 images (40 per class), so each run has only 7–26 errors in that set.
- **Controlled imagery.** Most images are lab-style leaf photos, which may not generalize to field conditions.

## Research Team

| Name | Primary Responsibilities |
|---|---|
| Saad eddine Laakik | ConvNeXtV2-Tiny and ViT-Base/16 experiments, CNN-from-scratch baseline, code refactoring, documentation |
| [AmbitiousFlowDev](https://github.com/AmbitiousFlowDev) | Project setup, dataset preparation, MLflow integration, EfficientNetV2-S experiments |
| Achiban | MobileNetV3-Large experiments |

## References

The bibliography is in [`paper/references.bib`](paper/references.bib).

---

<div align="center">

<sub>Master ISI S3 · Deep Learning (Transfer Learning) · FSSM, Université Cadi Ayyad · Academic Year 2026–2027</sub>

</div>
