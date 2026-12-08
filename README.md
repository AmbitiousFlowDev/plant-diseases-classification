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
| Grad-CAM interpretability | ⏳ Pending (`grad-cam` is already in `requirements.txt`) |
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

- **`scratch`** uses the shared 15-epoch budget and is the controlled comparison.
- **`scratch_extended`** allows up to 40 epochs, with everything else unchanged. It shows how much of the gap comes from the 15-epoch budget alone, and is not part of the controlled comparison.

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
| Epochs | At most 15; early stopping on validation loss (patience 5, min Δ 0.001); the weights from the best epoch are restored |
| Loss | Cross-entropy |
| Precision | Automatic mixed precision (CUDA) |
| Seed | 42 |

Metrics are computed on the held-out test set. Precision, recall and F1 are macro-averaged (each class counts equally); AUC is macro one-vs-rest.

## Results

Single seed (42), 6,034 test images. Source: [`results/summary.csv`](results/summary.csv).

| Model | Strategy | Accuracy | Precision | Recall | F1 | AUC | Trainable / total | Epochs (best) | Training time |
|---|---|---|---|---|---|---|---|---|---|
| EfficientNetV2-S | Feature extraction | 0.9490 | 0.9594 | 0.9598 | 0.9595 | 0.9986 | 26.9K / 20.2M | 15 (12) | 23 min |
| EfficientNetV2-S | Partial | 0.9664 | 0.9733 | 0.9740 | 0.9736 | 0.9993 | 18.4M / 20.2M | 12 (7) | 24 min |
| EfficientNetV2-S | Full | 0.9713 | 0.9779 | 0.9780 | 0.9779 | 0.9994 | 20.2M / 20.2M | 15 (13) | 42 min |
| ConvNeXtV2-T | Feature extraction | 0.9572 | 0.9680 | 0.9657 | 0.9662 | 0.9988 | 16.1K / 27.9M | 15 (14) | 32 min |
| ConvNeXtV2-T | Partial | 0.9809 | 0.9853 | 0.9852 | 0.9852 | 0.9996 | 26.6M / 27.9M | 9 (4) | 37 min |
| ConvNeXtV2-T | **Full** | **0.9819** | **0.9858** | **0.9860** | **0.9859** | 0.9996 | 27.9M / 27.9M | 9 (4) | 88 min |
| ViT-B/16 | Feature extraction | 0.9707 | 0.9775 | 0.9776 | 0.9774 | 0.9993 | 16.1K / 85.8M | 15 (15) | 16 min |
| ViT-B/16 | Partial | 0.9761 | 0.9837 | 0.9800 | 0.9815 | **0.9997** | 42.5M / 85.8M | 10 (5) | 22 min |
| ViT-B/16 | Full | 0.9808 | 0.9852 | 0.9854 | 0.9852 | **0.9997** | 85.8M / 85.8M | 9 (4) | 29 min |
| MobileNetV3-L | Feature extraction | 0.9453 | 0.9579 | 0.9541 | 0.9558 | 0.9984 | 26.9K / 4.2M | 15 (11) | 19 min |
| MobileNetV3-L | Partial | 0.9685 | 0.9744 | 0.9744 | 0.9744 | 0.9993 | 3.4M / 4.2M | 15 (10) | 19 min |
| MobileNetV3-L | Full | 0.9647 | 0.9714 | 0.9730 | 0.9721 | 0.9993 | 4.2M / 4.2M | 13 (8) | 17 min |
| *CNN (scratch)* | *Baseline, 15 epochs* | *0.9531* | *0.9651* | *0.9631* | *0.9637* | *0.9989* | *2.4M / 2.4M* | *15 (14)* | *24 min* |
| *CNN (scratch)* | *Extended, ≤ 40 epochs* | *0.9601* | *0.9699* | *0.9688* | *0.9690* | *0.9989* | *2.4M / 2.4M* | *24 (19)* | *23 min* |

> **Training times are not comparable between models.** They are wall-clock times, and the runs were not all done on the same machine or with the GPU to themselves. Compare times only within one model, or re-run on a single dedicated GPU before drawing conclusions about cost.

### Observations

- **Best model:** ConvNeXtV2-T with full fine-tuning: 98.19% accuracy, macro-F1 0.986, 109 errors out of 6,034. ViT-B/16 full fine-tuning is close (98.08%, 116 errors); EfficientNetV2-S full is behind (97.13%, 173 errors), and MobileNetV3-L's best run (partial, 96.85%, 190 errors) is last.
- **Fine-tuning a pre-trained model beats training from scratch.** The scratch CNN reaches 95.31% (283 errors). The best run of each model gains between +1.5 points (MobileNetV3-L) and +2.9 points (ConvNeXtV2-T) over it, which cuts errors by 33% to 61%. Even with up to 40 epochs, the scratch CNN (96.01%, 241 errors) stays below every fine-tuned run.
- **Feature extraction is not always better than training from scratch.** With frozen ImageNet features, EfficientNetV2-S (94.90%) and MobileNetV3-L (94.53%) score below the scratch CNN, and ConvNeXtV2-T is only 0.4 points above it. Only ViT's frozen features (97.07%) clearly beat it. On a dataset of this size (28K training images), the gain from pre-training comes mostly from adapting the backbone, not from reusing its features unchanged.
- **The same tomato classes are hardest with or without pre-training.** For both the scratch CNN and ConvNeXtV2-T full, the four lowest per-class F1 scores are Tomato Leaf Mold, Late Blight, Septoria Leaf Spot and Early Blight. Pre-training raises them (Leaf Mold 0.84 → 0.92, Late Blight 0.87 → 0.92) without changing which classes they are.
- **The scratch CNN is under-trained at 15 epochs.** Its best epoch was 14 of 15, and its validation loss fluctuated a lot from epoch to epoch at a constant 1e-3 learning rate. The extended run stopped early at epoch 24 (best epoch 19) and gained +0.7 points.
- **Fine-tuning beats feature extraction for every model.** From feature extraction to the best fine-tuned run, accuracy rises by +2.2 points for EfficientNetV2, +2.5 for ConvNeXtV2, +1.0 for ViT and +2.3 for MobileNetV3.
- **Full is not always better than partial.** MobileNetV3-L is the exception: partial (96.85%) beats full (96.47%) by 0.4 points. With a single seed this gap is within noise, but it shows that unfreezing the early layers of a small network gives no gain here.
- **MobileNetV3-L is the efficiency option.** With 4.2M parameters (5–20× fewer than the others) its partial run reaches 96.85%, close to EfficientNetV2-S full (97.13%) with a fifth of the parameters.
- **ViT has the strongest frozen features:** 97.07% with only the head trained, ahead of the other models' feature extraction (95.72%, 94.90% and 94.53%) and even EfficientNetV2's full fine-tuning. Its validation loss was still falling at epoch 15, so the 15-epoch budget limits it.
- **Partial is almost as good as full** for ConvNeXtV2 (−0.1 points) and ViT (−0.5 points), at a lower training cost, and better than full for MobileNetV3 (+0.4 points).
- **Fine-tuned models converge fast:** most reached their best validation loss at epoch 4–10. EfficientNetV2 full (best epoch 13) and MobileNetV3 partial (best epoch 10, ran all 15 epochs) converged slowest.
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
│   └── 06_cnn_scratch_baseline.ipynb
├── src/
│   ├── datasets/              # PlantDataset and Preprocessor (resize + normalize)
│   └── tracking.py            # MLflow setup (local SQLite store)
├── results/
│   ├── <model>_<strategy>/    # config_used.yaml, history.csv, metrics.json, preds.npz (+ model.pt, git-ignored)
│   ├── cnn_scratch[_extended]/ # same files for the baseline (+ norm_stats.json)
│   ├── figures/               # Curves, confusion matrices, dataset plots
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
3. **`06`** trains the from-scratch CNN baseline: the 15-epoch run, plus the extended run unless `RUN_EXTENDED = False`. Run it after `02`–`05`, because its last figure compares every row in `summary.csv`.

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
