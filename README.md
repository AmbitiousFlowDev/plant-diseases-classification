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
| Efficiency benchmarks | ✅ Done — [`08_efficiency_benchmarks.ipynb`](notebooks/08_efficiency_benchmarks.ipynb) |
| Robustness to image corruptions | ✅ Done — [`09_robustness_corruptions.ipynb`](notebooks/09_robustness_corruptions.ipynb) |
| Train/test near-duplicate check | ✅ Done — [`10_near_duplicates.ipynb`](notebooks/10_near_duplicates.ipynb) |
| Multi-seed runs (3 seeds per configuration) | ✅ Done — [`11_multi_seed.ipynb`](notebooks/11_multi_seed.ipynb) |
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

Single seed (42), 6,034 test images. Source: [`results/summary.csv`](results/summary.csv). About a third of the test images have a copy in the training set, which inflates these accuracies by 0.6–1.9 points; leak-free estimates are in [Train/test leakage](#traintest-leakage). Means over three seeds are in [Multi-seed runs](#multi-seed-runs); where they change a conclusion below, the bullet says so.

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

> **Training time is wall-clock time,** including data loading, and the GPU was not always dedicated to one run. Use the controlled training compute in [Efficiency](#efficiency) to compare costs. For most runs the wall-clock time is 0.9–1.35× that compute. The MobileNetV3-L runs (1.6–4.8×) and EfficientNetV2-S feature extraction (1.9×) were probably held back by data loading, because their GPU steps are the fastest, so their wall-clock times overstate their cost.

### Observations

All runs below use the 30-epoch budget. Every run except the scratch CNN stopped early, before reaching the limit.

- **Best model:** ViT-B/16 with partial fine-tuning: 98.57% accuracy, macro-F1 0.989, 86 errors out of 6,034. ViT-B/16 full (98.21%, 108 errors) and ConvNeXtV2-T partial (97.98%, 122 errors) follow. The best EfficientNetV2-S run (partial, 97.25%, 166 errors) and the best MobileNetV3-L run (full, 97.23%, 167 errors) are almost tied.
- **Fine-tuning a pre-trained model beats training from scratch, except for MobileNetV3-L.** The scratch CNN reaches 96.60% (205 errors). The best run of each model gains between +0.6 points (EfficientNetV2-S, MobileNetV3-L) and +2.0 points (ViT-B/16) over it, which cuts errors by 19% to 58%. With up to 40 epochs the scratch CNN barely moves (96.67%, 201 errors), so the epoch budget does not explain the remaining gap. Over three seeds, the gain holds for ViT-B/16, ConvNeXtV2-T and EfficientNetV2-S. MobileNetV3-L's gain comes only from leaked test images: on clean images, its fine-tuned runs tie with the scratch CNN.
- **Frozen features don't beat training from scratch.** With frozen ImageNet features, all four models (95.19%–96.29%) score below the scratch CNN in seed 42. Over three seeds, ViT's frozen features tie with the scratch CNN (95.21% vs 95.20% leak-free), and the other three models stay 0.5–1.2 points below it. On a dataset of this size (28K training images), the gain from pre-training comes from adapting the backbone, not from reusing its features unchanged.
- **The same tomato classes are hardest with or without pre-training.** For both the scratch CNN and ViT-B/16 partial, the lowest per-class F1 scores are Tomato Leaf Mold and Late Blight, followed by Septoria Leaf Spot and Early Blight. Pre-training raises them (Leaf Mold 0.89 → 0.93, Late Blight 0.91 → 0.94) without changing which classes they are.
- **Fine-tuning beats feature extraction for every model.** From feature extraction to the best fine-tuned run, accuracy rises by +2.0 points for EfficientNetV2, +2.7 for ConvNeXtV2, +2.3 for ViT and +2.0 for MobileNetV3.
- **Partial is better than full for three of the four models:** ViT (+0.4 points), ConvNeXtV2 (+0.5) and EfficientNetV2 (+0.2). MobileNetV3-L is the exception, where full beats partial by 0.3 points. Over three seeds, only the ConvNeXtV2 gap survives (+0.3 points, partial ahead in every seed). ViT, EfficientNetV2 and MobileNetV3 partial and full tie on clean images. Unfreezing the whole backbone never clearly helps, and partial is cheaper to train (see [Efficiency](#efficiency)).
- **MobileNetV3-L is the efficiency option.** With 4.2M parameters (5–20× fewer than the others), its full run reaches 97.23%, the same as EfficientNetV2-S partial (97.25%) with a fifth of the parameters, and it runs 4× faster on a CPU (12.5 vs 48.3 ms per image).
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

## Train/test leakage

The Kaggle dataset stores augmented copies of many photos as separate files: flips, rotations, brightness and colour changes, `copy` files, and the same PlantVillage photo under two unrelated names. The split in notebook 01 is stratified per file, so a photo can be in the training set while its copy is in the test set. [`10_near_duplicates.ipynb`](notebooks/10_near_duplicates.ipynb) measures how often that happens and how much it inflates the results. No retraining is needed.

- **Filenames.** The notebook strips the UUID prefix and the augmentation suffix (`_flipTB`, `_180deg`, `_new30degFlipLR`, `_newPixel25`, `_mirror`, ` copy 2`, and 10 others) to get the original photo's ID. 6,725 of the 40,223 files (17%) carry such a suffix.
- **Image similarity.** It also catches copies whose names don't match. Every image is embedded with an ImageNet-pretrained ConvNeXtV2-T that was never fine-tuned on this data. Each test image is compared, in all 8 flips and 90° rotations, with every training image. A pair counts as a copy at a cosine similarity of 0.99 or more. This threshold comes from inspecting pairs at every similarity level:
  - at 0.99 or more, pairs are the same photo, sometimes flipped or rotated;
  - between 0.95 and 0.99, they are mostly different photos of the same or a neighbouring leaf;
  - the notebook's sensitivity table shows that other thresholds change the conclusions very little.
- **Leaked test image:** one whose photo is in train by filename, or whose nearest training image is a copy of the same class.

**Result: 2,093 of the 6,034 test images (34.7%) have a copy in the training set.** 1,214 of them are found by filename and 879 only by image. Leakage is concentrated in a few classes: Corn Northern Leaf Blight 93%, Corn Gray Leaf Spot 88%, Tomato Mosaic Virus 78%, Corn Healthy 70%, Tomato Leaf Mold 67%, Tomato Early Blight 63%. 8 classes have none, including all four grape classes ([`per_class.csv`](results/near_duplicates/per_class.csv)).

**Effect on accuracy.** Leaked images sit mostly in a few hard classes, so a plain comparison of leaked and clean images mixes the effect of leakage with how hard each class is. Two class-controlled measures separate them:

- **Within-class gain:** accuracy on leaked minus clean images of the same class (13 classes with at least 20 of each).
- **Leak-free estimate:** per-class accuracy on clean images only, weighted by each class's share of the full test set. Every class keeps at least 28 clean images, so differences under about 0.3 points between runs are within noise.

Source: [`results/near_duplicates/impact.csv`](results/near_duplicates/impact.csv).

| Model | Strategy | Reported accuracy | Leak-free estimate | Inflation | Within-class gain on leaked images |
|---|---|---|---|---|---|
| ViT-B/16 | Partial | 98.57% | **97.69%** | +0.88 pt | +2.5 pt |
| ViT-B/16 | Full | 98.21% | 97.19% | +1.02 pt | +2.9 pt |
| ConvNeXtV2-T | Partial | 97.98% | 96.83% | +1.15 pt | +3.3 pt |
| ConvNeXtV2-T | Full | 97.45% | 96.06% | +1.38 pt | +4.0 pt |
| EfficientNetV2-S | Full | 97.05% | 95.91% | +1.14 pt | +3.3 pt |
| MobileNetV3-L | Partial | 96.97% | 95.86% | +1.11 pt | +3.2 pt |
| EfficientNetV2-S | Partial | 97.25% | 95.84% | +1.41 pt | +4.1 pt |
| *CNN (scratch)* | *Extended, ≤ 40 epochs* | *96.67%* | *95.62%* | *+1.05 pt* | *+3.0 pt* |
| *CNN (scratch)* | *Baseline, ≤ 30 epochs* | *96.60%* | *95.59%* | *+1.01 pt* | *+2.9 pt* |
| ViT-B/16 | Feature extraction | 96.29% | 95.37% | +0.92 pt | +2.6 pt |
| MobileNetV3-L | Full | 97.23% | 95.31% | +1.93 pt | +5.6 pt |
| ConvNeXtV2-T | Feature extraction | 95.26% | 94.65% | +0.61 pt | +1.8 pt |
| EfficientNetV2-S | Feature extraction | 95.28% | 93.96% | +1.32 pt | +3.8 pt |
| MobileNetV3-L | Feature extraction | 95.19% | 93.70% | +1.49 pt | +4.3 pt |

![Similarity of each test image to the training set](results/figures/near_duplicates_similarity.png)

### Findings

- **A copy in the training set makes a test image 1.8–5.6 points easier** within its class, for every run. The models partly recognise images they trained on.
- **Reported accuracies are inflated by 0.6–1.9 points** (about 1.2 on average). The leak-free accuracy of the best run, ViT-B/16 partial, is about 97.7% rather than 98.57%.
- **The ranking at the top holds.** ViT-B/16 partial, ViT-B/16 full and ConvNeXtV2-T partial stay first, second and third. Feature extraction stays last for every model.
- **The runs that fit the training images most closely gain most from leakage.** MobileNetV3-L full is the most inflated run (+1.9 pt). Its leak-free estimate (95.31%) falls below the scratch CNN (95.59%) and below its own partial run (95.86%). EfficientNetV2-S partial and full become a tie (95.84% vs 95.91%, within noise). These are seed-42 numbers; over three seeds, MobileNetV3-L partial, full and the scratch CNN all tie (see [Multi-seed runs](#multi-seed-runs)).
- **The other conclusions hold:** fine-tuning beats feature extraction for every model; frozen ImageNet features don't beat the scratch CNN; the efficiency and robustness results compare runs on the same images.
- **The fix for future work is a grouped split.** A photo and all its copies (by filename or image similarity) should go to the same split. The validation set has the same problem, which affects early stopping.

## Multi-seed runs

The results above come from one training run per configuration (seed 42). [`11_multi_seed.ipynb`](notebooks/11_multi_seed.ipynb) retrains all 13 configurations with seeds 1 and 2, with the same split, code and hyperparameters. The seed changes the head's initialisation (the whole network for the scratch CNN), the order of the training batches and dropout; the split and the pre-trained weights stay the same. Each run is scored on the full test set and with the class-weighted leak-free estimate from [Train/test leakage](#traintest-leakage). The 26 extra runs took 7.8 hours.

Source: [`results/seeds/summary.csv`](results/seeds/summary.csv) (per run: [`per_seed.csv`](results/seeds/per_seed.csv)). Mean ± standard deviation over seeds 42, 1 and 2; sorted by leak-free mean.

| Model | Strategy | Reported accuracy (%) | Range | Leak-free estimate (%) | Range | Epochs (mean) |
|---|---|---|---|---|---|---|
| ViT-B/16 | **Partial** | **98.27 ± 0.38** | 97.85–98.57 | **97.29 ± 0.36** | 96.99–97.69 | 9 |
| ViT-B/16 | Full | 98.24 ± 0.12 | 98.14–98.38 | 97.28 ± 0.14 | 97.19–97.45 | 8 |
| ConvNeXtV2-T | Partial | 97.99 ± 0.15 | 97.85–98.14 | 96.86 ± 0.35 | 96.53–97.23 | 9 |
| ConvNeXtV2-T | Full | 97.67 ± 0.22 | 97.45–97.90 | 96.49 ± 0.48 | 96.06–97.01 | 9 |
| EfficientNetV2-S | Full | 97.09 ± 0.07 | 97.05–97.17 | 95.98 ± 0.06 | 95.91–96.04 | 16 |
| EfficientNetV2-S | Partial | 97.09 ± 0.18 | 96.90–97.25 | 95.80 ± 0.14 | 95.65–95.91 | 18 |
| ViT-B/16 | Feature extraction | 96.42 ± 0.41 | 96.09–96.88 | 95.21 ± 0.69 | 94.45–95.80 | 14 |
| *CNN (scratch)* | *Baseline, ≤ 30 epochs* | *96.32 ± 0.47* | *95.77–96.60* | *95.20 ± 0.57* | *94.54–95.59* | *27* |
| MobileNetV3-L | Partial | 96.64 ± 0.30 | 96.39–96.97 | 95.02 ± 0.74 | 94.45–95.86 | 13 |
| MobileNetV3-L | Full | 96.95 ± 0.25 | 96.77–97.23 | 94.96 ± 0.30 | 94.76–95.31 | 15 |
| ConvNeXtV2-T | Feature extraction | 95.06 ± 0.41 | 94.58–95.33 | 94.67 ± 0.22 | 94.46–94.91 | 17 |
| EfficientNetV2-S | Feature extraction | 95.35 ± 0.12 | 95.28–95.49 | 94.27 ± 0.28 | 93.96–94.52 | 19 |
| MobileNetV3-L | Feature extraction | 95.38 ± 0.17 | 95.19–95.53 | 94.05 ± 0.45 | 93.70–94.55 | 22 |

![Accuracy of each configuration over three seeds](results/figures/seeds_accuracy.png)

### Findings

- **Seed noise is up to about 0.5 points.** The standard deviation across seeds is 0.07–0.47 points on the reported accuracy and 0.06–0.74 points on the leak-free estimate. The three seeds of one configuration can span up to 1.4 points (ViT-B/16 feature extraction and MobileNetV3-L partial, leak-free). Gaps of this size between single runs are not evidence.
- **ViT-B/16 is the best model, but partial and full tie.** Both average 97.3% leak-free. Full fine-tuning is the more stable of the two (standard deviation 0.14 vs 0.36), but each epoch costs about 1.5× as much compute. ViT partial is ahead of ConvNeXtV2-T partial by 0.4 points on average, but their ranges overlap: in seed 2, ConvNeXtV2-T partial beats ViT partial.
- **Partial versus full is a tie for three of the four models.**
  - ConvNeXtV2-T is the only clear case. Partial beats full in all three seeds, by 0.3–0.4 points on average.
  - ViT-B/16, EfficientNetV2-S and MobileNetV3-L tie on clean images, within 0.2 points.
  - MobileNetV3-L full looks 0.3 points better on reported accuracy, but that lead disappears without leaked images.
  - So the seed-42 claim that partial beats full for three models holds only for ConvNeXtV2. What does hold is that full fine-tuning never clearly beats partial, and partial is cheaper.
- **Fine-tuning beats feature extraction for every model.** The gain is 1.5–2.2 points leak-free for EfficientNetV2-S, ConvNeXtV2-T and ViT-B/16, with no overlap between seeds. For MobileNetV3-L it is about 1 point, and the ranges touch: the worst partial seed (94.45%) is just below the best feature-extraction seed (94.55%).
- **Frozen ViT features match the scratch CNN.** ViT feature extraction and the scratch CNN tie (96.42% vs 96.32% reported, 95.21% vs 95.20% leak-free). The other three frozen backbones score 0.5–1.2 points below the scratch CNN leak-free; EfficientNetV2-S's range does not even overlap with it. So the seed-42 finding that frozen features lose to training from scratch holds for the CNN backbones, not for ViT.
- **Fine-tuned MobileNetV3-L does not beat the scratch CNN on clean images.** Its reported accuracy is 0.3–0.6 points higher, but its leak-free estimate is the same (95.0% vs 95.2%). It is still the cheapest pre-trained model to run (see [Efficiency](#efficiency)), but its accuracy advantage over a small CNN trained from scratch is not established. EfficientNetV2-S partial beats MobileNetV3-L full in every seed (+0.8 points leak-free).
- **The ranking by mean is clear at both ends:** ViT-B/16 (either fine-tuning strategy), then ConvNeXtV2-T, then EfficientNetV2-S at the top; the frozen ConvNeXtV2-T, EfficientNetV2-S and MobileNetV3-L backbones at the bottom. In the middle, ViT feature extraction, the scratch CNN and both fine-tuned MobileNetV3-L runs are within 0.3 points of each other on clean images.

## Efficiency

[`08_efficiency_benchmarks.ipynb`](notebooks/08_efficiency_benchmarks.ipynb) measures how much each model costs to run and to train, under controlled conditions. Speed and memory depend on the architecture, not on the weight values, so each model is built with random weights and fed random 224×224 tensors. Data loading is excluded. All numbers come from one machine with the GPU to itself: an NVIDIA RTX 3070 (8 GB) and an AMD Ryzen 7 5800X, under WSL 2, with PyTorch 2.15 and timm 1.0.31. Times are medians after warm-up.

- **GFLOPs:** one 224×224 image, counted with `torch.utils.flop_counter` (one multiply-add = 2 FLOPs).
- **AMP:** automatic mixed precision (fp16), as used in training.
- **Step time:** one Adam training step at batch 32 with AMP. It uses the exact trainable layers of each strategy and keeps frozen BatchNorm in eval mode, as in training.
- **Training compute:** `epochs_run` × (880 training steps + 189 validation batches per epoch), from the measured step times. This is the GPU time the run would take with instant data loading.

Sources: [`results/efficiency/inference.csv`](results/efficiency/inference.csv), [`results/efficiency/training.csv`](results/efficiency/training.csv).

### Inference

Strategy does not change the architecture, so there is one row per model. The last column is the accuracy of its most accurate run.

| Model | Parameters | Weights (fp32) | GFLOPs / image | CPU latency, 1 image | GPU latency, 1 image (fp32) | GPU throughput, batch 32: fp32 / AMP | GPU memory, batch 32 (AMP) | Best accuracy |
|---|---|---|---|---|---|---|---|---|
| ViT-B/16 | 85.8M | 327 MB | 35.1 | 111.5 ms | 6.9 ms | 263 / 716 img/s | 493 MB | 98.57% (partial) |
| ConvNeXtV2-T | 27.9M | 106 MB | 8.9 | 53.5 ms | 6.7 ms | 468 / 660 img/s | 605 MB | 97.98% (partial) |
| EfficientNetV2-S | 20.2M | 77 MB | 5.7 | 48.3 ms | 18.7 ms | 676 / 1,016 img/s | 226 MB | 97.25% (partial) |
| MobileNetV3-L | 4.2M | 16 MB | 0.43 | 12.5 ms | 5.4 ms | 2,658 / 4,293 img/s | 159 MB | 97.23% (full) |
| CNN (scratch) | 2.4M | 9 MB | 5.6 | 18.6 ms | 1.5 ms | 1,362 / 2,270 img/s | 420 MB | 96.60% (scratch) |

### Training

| Model | Strategy | Step time | Peak GPU memory | Epochs | Training compute | Measured wall-clock | Accuracy |
|---|---|---|---|---|---|---|---|
| EfficientNetV2-S | Feature extraction | 31 ms | 0.2 GB | 21 | 11.5 min | 22.4 min (1.94×) | 95.28% |
| EfficientNetV2-S | Partial | 74 ms | 1.7 GB | 18 | 21.2 min | 25.3 min (1.19×) | 97.25% |
| EfficientNetV2-S | Full | 112 ms | 2.7 GB | 13 | 22.4 min | 24.8 min (1.10×) | 97.05% |
| ConvNeXtV2-T | Feature extraction | 50 ms | 0.6 GB | 18 | 16.1 min | 18.2 min (1.13×) | 95.26% |
| ConvNeXtV2-T | Partial | 113 ms | 1.8 GB | 9 | 16.3 min | 16.0 min (0.98×) | 97.98% |
| ConvNeXtV2-T | Full | 201 ms | 3.8 GB | 8 | 25.0 min | 23.0 min (0.92×) | 97.45% |
| ViT-B/16 | Feature extraction | 47 ms | 0.5 GB | 12 | 10.0 min | 11.9 min (1.19×) | 96.29% |
| ViT-B/16 | Partial | 108 ms | 2.0 GB | 9 | 15.5 min | 16.0 min (1.03×) | 98.57% |
| ViT-B/16 | Full | 171 ms | 3.5 GB | 8 | 21.2 min | 28.8 min (1.35×) | 98.21% |
| MobileNetV3-L | Feature extraction | 11 ms | 0.2 GB | 23 | 4.6 min | 21.7 min (4.75×) | 95.19% |
| MobileNetV3-L | Partial | 17 ms | 0.2 GB | 13 | 3.6 min | 12.6 min (3.54×) | 96.97% |
| MobileNetV3-L | Full | 40 ms | 0.8 GB | 17 | 10.4 min | 17.0 min (1.63×) | 97.23% |
| *CNN (scratch)* | *Baseline, ≤ 30 epochs* | *50 ms* | *1.1 GB* | *30* | *23.1 min* | *26.8 min (1.16×)* | *96.60%* |
| *CNN (scratch)* | *Extended, ≤ 40 epochs* | *50 ms* | *1.1 GB* | *33* | *25.5 min* | *28.9 min (1.14×)* | *96.67%* |

![Accuracy against deployment and training cost](results/figures/efficiency_tradeoff.png)

### Findings

- **ViT-B/16 partial is the best trade-off for training.** It is the most accurate run and needs 15.5 GPU minutes, less than full fine-tuning of any of the three larger models (21.2–25.0 min) and less than the scratch CNN (23.1 min).
- **Partial fine-tuning is cheaper than full for every model.** A partial step takes 43%–66% of the time of a full step and about half the memory (EfficientNetV2 1.7 vs 2.7 GB, ConvNeXtV2 1.8 vs 3.8 GB, ViT 2.0 vs 3.5 GB, MobileNetV3 0.2 vs 0.8 GB). Each partial run also needs less total compute than the full run of the same model. For ViT, ConvNeXtV2 and EfficientNetV2, partial is cheaper *and* at least as accurate.
- **Feature-extraction steps are cheap, but the runs are not.** A feature-extraction step costs about one forward pass, 3.6–4.0× less than a full step. These runs need more epochs (12–23), however, so their total compute (4.6–16.1 min) is not much lower: ConvNeXtV2 feature extraction (16.1 min) costs as much as ConvNeXtV2 partial (16.3 min), for 2.7 points less accuracy.
- **The scratch CNN is expensive for its accuracy.** At 23.1 GPU minutes it is the second most expensive of the 13 controlled runs, after ConvNeXtV2 full. Its 2.4M parameters hide 5.6 GFLOPs per image, as many as EfficientNetV2-S and 13× MobileNetV3-L, because its first convolutions run at the full 224×224 resolution. Few parameters does not mean little compute.
- **On a CPU, accuracy costs latency.** ViT-B/16 takes 111.5 ms per image, 9× MobileNetV3-L (12.5 ms), for +1.3 points of accuracy. ConvNeXtV2 (53.5 ms) and EfficientNetV2 (48.3 ms) sit in between. For CPU or edge deployment, MobileNetV3-L is the clear choice on speed, but its fully fine-tuned run is also the least robust to image corruptions (see [Robustness](#robustness)).
- **GPU speed does not follow FLOPs.** ViT-B/16 has 4× the FLOPs of ConvNeXtV2-T, but higher AMP throughput (716 vs 660 images/s). AMP speeds ViT up 2.7×, against 1.4–1.7× for the convolutional models, probably because ViT's large matrix multiplications make good use of the GPU's fp16 units. At batch 1, GPU latency mostly measures per-layer overhead, not compute: EfficientNetV2-S, with many small layers, is the slowest (18.7 ms) despite moderate FLOPs.
- **Memory is not a constraint at this scale.** Training needs at most 3.8 GB (ConvNeXtV2 full), and inference at batch 32 needs less than 0.7 GB for every model.

## Robustness

The test images are clean lab photos, while field photos are noisy, blurred, badly exposed or heavily compressed. [`09_robustness_corruptions.ipynb`](notebooks/09_robustness_corruptions.ipynb) re-evaluates the saved weights of all 13 runs on corrupted test images, following ImageNet-C (Hendrycks & Dietterich, 2019, [`hendrycks2019benchmarking`](paper/references.bib)). Nothing is retrained.

- **Corruptions:** 7 types × 5 severities. Gaussian noise, Gaussian blur and contrast use ImageNet-C's levels; JPEG uses its quality settings. Motion blur is a horizontal line kernel of 5–21 px, brightness adds 0.1–0.5, and darkness multiplies by 0.7–0.15.
- **Pipeline:** each corruption is applied after the same 224×224 resize as in training. The result is quantised to 8 bits and normalised for each model.
- **Image set:** a stratified subset of the test set, 100 images per class (2,100 images, fixed seed). Every run sees exactly the same corrupted pixels.
- **Sanity check:** on clean images, the reloaded models reproduce their saved predictions (100% agreement for 12 runs, 99.95% for ViT feature extraction).

**Metrics**

- **mCA:** mean accuracy over the 35 corrupted conditions.
- **Relative:** mCA divided by clean accuracy.
- **mCE:** mean corruption error relative to the scratch CNN, as ImageNet-C reports errors relative to AlexNet. For each corruption, the run's errors summed over the 5 severities are divided by the scratch CNN's, then averaged over the 7 corruptions. Below 100% means more robust than the scratch CNN.

Sources: [`results/robustness/`](results/robustness/) (`summary.csv`, `per_corruption.csv`, and `accuracy.csv` with every run × corruption × severity).

| Model | Strategy | Clean | mCA | Relative | mCE (vs scratch) | Worst corruption |
|---|---|---|---|---|---|---|
| ViT-B/16 | Partial | 99.1% | 85.1% | 86% | 26% | Gaussian noise (73.5%) |
| ViT-B/16 | Full | 98.5% | 79.2% | 80% | 34% | Gaussian noise (66.7%) |
| ConvNeXtV2-T | Partial | 98.5% | 76.7% | 78% | 40% | Gaussian noise (52.0%) |
| ViT-B/16 | Feature extraction | 97.0% | 76.2% | 79% | 41% | Gaussian blur (59.9%) |
| ConvNeXtV2-T | Full | 98.0% | 74.7% | 76% | 44% | Gaussian blur (52.4%) |
| ConvNeXtV2-T | Feature extraction | 95.9% | 72.7% | 76% | 49% | Gaussian noise (47.8%) |
| EfficientNetV2-S | Feature extraction | 96.0% | 63.8% | 66% | 59% | Gaussian noise (43.9%) |
| EfficientNetV2-S | Partial | 97.3% | 60.8% | 62% | 63% | Gaussian noise (34.7%) |
| MobileNetV3-L | Partial | 97.3% | 60.6% | 62% | 65% | Gaussian blur (34.1%) |
| MobileNetV3-L | Feature extraction | 95.9% | 58.9% | 61% | 68% | Gaussian blur (39.2%) |
| EfficientNetV2-S | Full | 97.3% | 49.4% | 51% | 86% | Gaussian noise (17.4%) |
| *CNN (scratch)* | *From scratch* | *96.8%* | *39.8%* | *41%* | *100%* | *Contrast (11.2%)* |
| MobileNetV3-L | Full | 98.0% | 39.3% | 40% | 99% | Gaussian noise (5.8%) |

![Accuracy against corruption severity, best run of each model](results/figures/robustness_curves.png)

<details>
<summary>Mean accuracy per corruption (%, averaged over the 5 severities) and the other figures</summary>

| Model | Strategy | Gaussian noise | Gaussian blur | Motion blur | Brightness | Darkness | Contrast | JPEG |
|---|---|---|---|---|---|---|---|---|
| ViT-B/16 | Partial | **73.5** | **73.7** | **77.6** | **98.2** | 97.6 | 93.2 | **82.0** |
| ViT-B/16 | Full | 66.7 | 66.9 | 75.3 | 97.6 | 88.4 | 80.2 | 79.6 |
| ConvNeXtV2-T | Partial | 52.0 | 57.8 | 61.8 | 97.6 | **98.1** | **97.3** | 71.9 |
| ViT-B/16 | Feature extraction | 62.7 | 59.9 | 63.3 | 94.9 | 92.2 | 84.9 | 75.4 |
| ConvNeXtV2-T | Full | 53.4 | 52.4 | 63.2 | 95.7 | 94.4 | 92.2 | 71.9 |
| ConvNeXtV2-T | Feature extraction | 47.8 | 54.0 | 57.3 | 93.6 | 95.0 | 94.0 | 66.9 |
| EfficientNetV2-S | Feature extraction | 43.9 | 47.3 | 66.4 | 87.7 | 74.7 | 52.1 | 74.4 |
| EfficientNetV2-S | Partial | 34.7 | 42.6 | 63.6 | 89.3 | 78.4 | 44.7 | 72.2 |
| MobileNetV3-L | Partial | 43.1 | 34.1 | 48.9 | 93.8 | 82.1 | 55.5 | 66.4 |
| MobileNetV3-L | Feature extraction | 39.5 | 39.2 | 51.1 | 93.2 | 74.9 | 52.7 | 61.8 |
| EfficientNetV2-S | Full | 17.4 | 31.1 | 44.6 | 76.8 | 70.6 | 38.2 | 66.8 |
| *CNN (scratch)* | *From scratch* | *19.6* | *31.3* | *49.7* | *73.5* | *32.7* | *11.2* | *60.8* |
| MobileNetV3-L | Full | 5.8 | 20.8 | 34.2 | 84.7 | 58.1 | 16.2 | 55.0 |

**Clean accuracy against mean corrupted accuracy, every run**

![Clean vs corrupted accuracy](results/figures/robustness_clean_vs_corrupted.png)

**The corruptions:** one test image at every severity

![Corruption examples](results/figures/robustness_examples.png)

</details>

### Findings

- **Clean accuracy says little about robustness.** The 13 runs are within 3.2 points of each other on clean images (95.9%–99.1%), but between 39.3% and 85.1% on corrupted ones. MobileNetV3-L full has the fifth-best clean accuracy and the lowest mCA, below the scratch CNN.
- **ViT-B/16 partial is the most robust run, as well as the most accurate.** It keeps 85.1% accuracy on average under corruption and makes about a quarter of the scratch CNN's corruption errors (mCE 26%). It is the best run on 5 of the 7 corruption types, and ConvNeXtV2-T partial is best on the other two (darkness and contrast).
- **Pre-training helps robustness much more for some architectures.** Every ViT and ConvNeXtV2 run is far more robust than the scratch CNN (mCE 26%–49%). EfficientNetV2 and MobileNetV3 gain much less (mCE 59%–68%), and their fully fine-tuned runs are about as fragile as the scratch CNN (86% and 99%).
- **Partial fine-tuning is more robust than full for every model:** mCA 85.1% vs 79.2% (ViT), 76.7% vs 74.7% (ConvNeXtV2), 60.8% vs 49.4% (EfficientNetV2) and 60.6% vs 39.3% (MobileNetV3). The gap is largest for the two BatchNorm models. A likely explanation is that unfreezing the early layers lets them adapt to the clean, uniform lab images and lose some of the general low-level features learned on ImageNet. Together with [Results](#observations) and [Efficiency](#efficiency), partial fine-tuning is the better strategy on accuracy, cost *and* robustness for ViT, ConvNeXtV2 and EfficientNetV2.
- **The LayerNorm models ignore lighting changes; the BatchNorm models do not.** Under brightness, darkness and contrast changes, every ViT and ConvNeXtV2 run keeps at least 80% mean accuracy (most above 92%). The BatchNorm-based models fall much further: EfficientNetV2 to 38%–52% and MobileNetV3 to 16%–56% under contrast, and the scratch CNN to 11% under contrast and 33% under darkness. LayerNorm normalises each image's features on their own, which probably cancels most of a global brightness or contrast change. BatchNorm applies fixed statistics learned from the training set.
- **Noise and blur are the hardest corruptions for every model.** Gaussian noise or blur is the worst corruption for 12 of the 13 runs. Even the mildest noise (σ = 0.08) breaks the smaller models: at severity 1, ViT partial keeps 96.0% and ConvNeXtV2 partial 90.6%, but EfficientNetV2 partial falls to 66.2%, the scratch CNN to 51.5% and MobileNetV3 full to 8.6%.
- **For deployment, speed and robustness pull in different directions.** MobileNetV3-L is the fastest model ([Efficiency](#efficiency)), but fully fine-tuned it is the least robust run. Its partial run is equally fast, only 0.3 points less accurate on the full test set (96.97% vs 97.23%), and much more robust (mCA 60.6% vs 39.3%). In practice, a small model for field use would also need noise, blur and lighting augmentation during training, which none of these runs used.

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
│   ├── 07_gradcam_interpretability.ipynb
│   ├── 08_efficiency_benchmarks.ipynb
│   ├── 09_robustness_corruptions.ipynb
│   ├── 10_near_duplicates.ipynb
│   └── 11_multi_seed.ipynb
├── src/
│   ├── datasets/              # PlantDataset and Preprocessor (resize + normalize)
│   └── tracking.py            # MLflow setup (local SQLite store)
├── results/
│   ├── <model>_<strategy>/    # config_used.yaml, history.csv, metrics.json, preds.npz (+ model.pt, git-ignored)
│   ├── cnn_scratch[_extended]/ # same files for the baseline (+ norm_stats.json)
│   ├── figures/               # Curves, confusion matrices, dataset plots, Grad-CAM figures
│   ├── efficiency/            # Inference and training-cost benchmarks
│   ├── gradcam/               # Leaf-focus tables (per image, per run)
│   ├── near_duplicates/       # Leaked test images, per-class leakage, leak-free accuracy per run
│   ├── robustness/            # Accuracy under corruptions (per run, corruption, severity)
│   ├── seeds/                 # Seed 1 and 2 retrains (metrics, history, preds) and the mean ± std summary
│   ├── split_counts.csv
│   └── summary.csv            # One row per run
├── mlflow.db, mlruns/         # MLflow runs and artifacts
├── paper/                     # main.tex, references.bib
└── requirements.txt
```

## Setup

The notebooks were run on Linux (WSL 2, Ubuntu 24.04) with Python 3.12 and an NVIDIA RTX 3070 (8 GB). Training needs at most 3.8 GB of GPU memory (ConvNeXtV2-T full fine-tuning at batch 32 with AMP; see [Efficiency](#efficiency)).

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
5. **`08`** benchmarks inference and training cost with random weights and inputs (no dataset or saved weights needed, only `results/summary.csv`). Shut down other kernels first, so it has the GPU to itself.
6. **`09`** evaluates the saved weights on corrupted test images (about 15 minutes on the RTX 3070 for 13 runs × 36 conditions × 2,100 images).
7. **`10`** finds test images with a copy in the training set and re-scores every run's saved predictions without them (about 3 minutes).
8. **`11`** retrains all 13 configurations with seeds 1 and 2 and summarises them with seed 42 (about 8 hours on the RTX 3070). It saves no weights, writes each run's `metrics.json` last and skips runs that already have one, so it can be stopped and resumed. Run it after `10`, which provides the leaked-image list for the leak-free scores.

### Experiment tracking

Runs are logged to a local MLflow store (`mlflow.db`, artifacts in `mlruns/`) under the experiment `plant-disease-transfer-learning`. To browse them:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

`src/tracking.py` points the experiment's artifact folder at the current checkout on every start. This is needed because `mlflow.db` is committed and would otherwise contain another machine's absolute paths.

## Limitations

- **The split leaks copies of training images into the test set.** 34.7% of test images have a copy in train, which inflates reported accuracies by 0.6–1.9 points (see [Train/test leakage](#traintest-leakage)). The leak-free estimates rest on 3,941 clean images, with 28–359 per class. The validation set, used for early stopping, has the same problem. A grouped split would fix it, but would need every model retrained.
- **Three seeds.** The multi-seed runs give a mean and a range, but three runs are too few for a reliable standard deviation or a significance test. Gaps below about 0.5 points should still be read as ties. Most sections (Results, Efficiency, Robustness, Grad-CAM) use the seed-42 runs, whose weights are saved.
- **One shared recipe.** Plain Adam with no augmentation, warmup or weight decay is fair across models but not optimal for each. ViT in particular usually benefits from AdamW, warmup and augmentation.
- **Partial fine-tuning is not equally deep.** It trains 91–95% of the parameters for EfficientNetV2 and ConvNeXtV2, 81% for MobileNetV3, but 50% for ViT, because ViT's blocks are all the same size.
- **The scratch baseline is one untuned design.** The CNN uses the shared recipe (no augmentation and no learning-rate schedule) and a single architecture. A tuned scratch model would probably narrow the gap, so the gains above measure pre-training under this recipe, not its upper bound.
- **`data/splits/norm_stats.json` has a wrong `dataset` entry.** It gives a mean of 0.1672 for all three channels, while the training split's real mean is about (0.456, 0.482, 0.399). No result depends on it: notebooks 02–05 use their backbones' statistics, and notebook 06 computes its own.
- **Benchmarks come from one machine and exclude data loading.** Repeated timings of the same forward pass vary by up to about 12% (more for MobileNetV3's very short steps: one validation timing is 13 ms against 7–8 ms for its other runs). Rankings may differ on other GPUs or CPUs.
- **Synthetic corruptions are not field photos.** They test sensitivity to noise, blur, lighting and compression one at a time, but not real backgrounds, several leaves, occlusion or field disease appearance. The evaluation uses a 2,100-image subset (95% margin of about ±1.3 points at 90% accuracy and ±2 points at 50%–70%), and no run was trained with augmentation, which would probably improve robustness considerably.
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
