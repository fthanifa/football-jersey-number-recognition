# Football Jersey Number Recognition

CNN-based jersey number recognition from football broadcast footage, comparing a custom lightweight CNN against a fine-tuned ResNet-50 baseline. Built for ITS69204 — Computer Vision and Natural Language Processing at Taylor's University.

> **Update (Dec 2026):** after submission I reworked the pipeline on my own. Jersey-number accuracy on the test set went from **39.6% → 94.1%**. See [Post-submission improvements](#post-submission-improvements-v2--v21) for what changed and why.

## Overview

Manually tagging jersey numbers across match footage is slow and error-prone. This project trains a CNN to classify jersey numbers directly from player-crop images, using the SJN-210k dataset (~210,000 images from real match footage).

Two models are trained and compared:

- **CustomCNN** — a lightweight CNN built from scratch
- **ResNet-50** — pretrained on ImageNet, fine-tuned

### Key challenge: class imbalance

The dataset has a severe 9:1 imbalance — for every image with a readable jersey number, there are 9 images where the number isn't visible. A naive model can hit ~90% overall accuracy by guessing "unknown" every time while completely failing at the actual task. That's why **jersey-number accuracy** (accuracy on images where a number is actually visible) is the metric that matters here.

## Results (test set, 62,248 images)

| Version | Model | Jersey-number accuracy | Macro F1 (numbers only) | Overall accuracy |
|---|---|---|---|---|
| v1 (submitted) | CustomCNN | 39.59% | 0.270 | 87.01% |
| v1 (submitted) | ResNet-50 | 5.78% | 0.030 | 73.11% |
| v2 | CustomCNN | 93.12% | 0.745 | 97.54% |
| v2 | ResNet-50 | 91.28% | 0.723 | 97.55% |
| v2 | Ensemble | 93.38% | 0.757 | 97.77% |
| **v2.1** | CustomCNN (mean of 3 seeds) | **93.31% ± 0.29** | 0.744 | 97.56% |
| **v2.1** | CustomCNN 3-seed ensemble | **93.69%** | 0.764 | 97.60% |
| **v2.1** | ResNet-50 (no stem maxpool) | **93.34%** | 0.735 | 97.89% |
| **v2.1** | **Ensemble (3 CNNs + ResNet)** | **94.11%** | 0.756 | 97.79% |

For reference, always predicting "unknown" scores 89.6% overall accuracy on this test set, which is why the overall column says very little on its own. Full metric tables are in [`results/`](results/).

## Post-submission improvements (v2 → v2.1)

The submitted version was limited by time. Going back over it, the low scores came from how the task was set up, not from too few epochs. These are the changes I made and why.

### What was wrong in v1

1. **Misleading metric.** About 90% of images are "unknown", so the ~87–90% overall accuracy hid jersey-number accuracy of 30–47%. Checkpoints were also picked on overall accuracy, so the "best" model was the one best at saying "unknown".
2. **Horizontal flips on digits.** `RandomHorizontalFlip` mirrors the digits and swaps their order (a flipped "23" isn't 23), so the model was trained on wrong labels.
3. **101 flat classes.** Rare numbers (e.g. #47) had fewer than 50 images and nothing to learn from.
4. **The unknown class was effectively ignored.** The class-weight trick gave "unknown" a weight of 0.0006.
5. **ResNet-50 was barely trained.** It got 3 epochs at lr 1e-3 on pretrained weights, with frozen BatchNorm layers still updating.
6. **Slow and fragile pipeline.** Each epoch decoded every JPEG from disk (~35 min/epoch), and runtime restarts wiped the training history.

### v2 fixes

| Change | Why it helps |
|---|---|
| **Multi-head digit model**: a *visible?* head (2 classes), a *first digit* head (0–9) and a *second digit* head (0–9 or "none") instead of 101 flat classes | Digits are shared across numbers, so #47 learns from every 4 and every 7 in the dataset. This was the biggest single gain. |
| No flips; per-image affine (±12° rotation, scale, shift, shear), colour jitter, grayscale and random erasing, all on the GPU | Realistic augmentation that never corrupts the label |
| Balanced sampling: each epoch = all positives + a fresh random sample of negatives (1:1) | The visibility head sees both classes equally; the digit heads only train on visible numbers |
| Checkpoint and early stopping on **val jersey accuracy**; visibility threshold tuned on val | Optimises the real task, not the "unknown" shortcut |
| ResNet-50 fully fine-tuned with AdamW, a lower LR on the backbone than the heads, warmup + cosine schedule | Pretrained features adapt properly instead of being overwritten |
| Images resized once into a uint8 cache, mixed precision (AMP), `channels_last`, checkpoints + history saved every epoch with auto-resume | ~35 s/epoch instead of ~35 min; restarts no longer lose work |

### v2.1 additions

| Change | Effect |
|---|---|
| 128×96 input instead of a square resize | Keeps the tall shape of jersey crops, so digits aren't squashed |
| All ~118k training negatives instead of a 40k subset | More variety for the visible/unknown decision |
| Mild square-root-style sampling of rare numbers (p ∝ count^-0.3) | Rare-class accuracy went from 41.5% to 43.8% |
| EMA (exponential moving average) of weights, used for validation and saving | Smoother, more stable checkpoints |
| Removed ResNet-50's stem maxpool | Keeps an 8×6 final feature map for small crops. ResNet went from 91.3% to 93.3%. |
| CustomCNN trained with 3 seeds | Gives mean ± std (93.31% ± 0.29), so the result isn't one lucky run |
| Test-time augmentation (4 views) | **Didn't help**: seed 42 dropped from 93.55% to 93.43%, and macro F1 from 0.759 to 0.730. Worth switching off (`tta=False`). |

### Overfitting check

Test accuracy matches or beats validation accuracy for every model (e.g. CustomCNN: 93.1% val vs 93.1–93.6% test), and early stopping on val jersey accuracy halts training once it plateaus.

### What's still weak

- **Rare numbers.** The 18 jersey numbers with fewer than 50 training images reach only ~44% accuracy, against ~92–94% for common numbers. Several have just one or two test images.
- **Near-miss confusions.** The most common remaining errors are one digit off: 15→16, 1→7, 77→17, 27→21. The confusion pairs called out in the original report are almost gone: 2→5 is now 0%, 3→5 is 1% and 6→8 is 1.3%.
- **Possible val leakage.** The validation split is random frames from the training set, so near-duplicate frames could make it slightly optimistic. The test numbers above come from the official, untouched test split.

## Project Structure

```
├── notebooks/
│   └── jersey_number_recognition_v2.ipynb   # v2.1: full pipeline (data → training → evaluation), with outputs
├── results/
│   └── model_comparison_v2.csv              # v2 / v2.1 test-set metrics
└── README.md
```

The v1 (submitted) results above come from the original report. All training curves, confusion matrices, per-class charts and sample predictions for v2.1 are saved as outputs inside the notebook.

## Setup

```
pip install torch torchvision pandas numpy matplotlib seaborn scikit-learn pillow
```

Run on Google Colab with a **T4 GPU** runtime. The v2 notebook downloads SJN-210k from Zenodo automatically, or uses the `.tar` files if you upload them to `/content`. A full v2.1 run (3 CNN seeds + ResNet-50) takes about 2 hours on a T4. Mount Google Drive first so checkpoints survive a runtime reset.

## Dataset

SJN-210k (Cioppa et al., 2024) — publicly available on Zenodo.

## Tech Stack

Python · PyTorch · torchvision · pandas · scikit-learn · Google Colab (T4 GPU)

## Team

Fitri Hanifa · Anna Amina · Ali Zuber · Yara Matouk · Aloysius Felix Susanto

Post-submission improvements (v2 / v2.1) by Fitri Hanifa.
