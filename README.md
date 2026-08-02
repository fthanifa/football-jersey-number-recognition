# Football Jersey Number Recognition

CNN-based jersey number recognition from football broadcast footage, comparing a custom lightweight CNN against a fine-tuned ResNet-50 baseline. Built for **ITS69204 — Computer Vision and Natural Language Processing** at Taylor's University.

## Overview

Manually tagging jersey numbers across match footage is slow and error-prone. This project trains a CNN to classify jersey numbers directly from player-crop images, using the [SJN-210k dataset](https://zenodo.org/records/14247819) (~210,000 images from real match footage).

Two models are trained and compared:
- **CustomCNN** — a lightweight 4-block CNN built from scratch (2.64M parameters)
- **ResNet-50** — pretrained on ImageNet, fine-tuned with partial layer freezing (23.7M parameters)

## Key Challenge: Class Imbalance

The dataset has a severe 9:1 imbalance — for every image with a readable jersey number, there are 9 images where the number isn't visible. A naive model can hit 90% overall accuracy by simply guessing "unknown" every time while completely failing at the actual task. This is addressed with staged training: an unweighted warmup phase followed by weighted fine-tuning using inverse-frequency class weights.

## Results

| Metric (Test Set) | CustomCNN | ResNet-50 |
|---|---|---|
| Overall accuracy | 87.01% | 73.11% |
| Jersey-number accuracy | 39.59% | 5.78% |
| Macro F1 (numbers only) | 0.2695 | 0.0298 |

The compact CustomCNN outperformed ResNet-50 primarily due to training budget — ResNet-50's randomly initialised head had only 3 epochs to adapt to 101 fine-grained classes, while CustomCNN had 23 epochs total.

## Project Structure

```
├── notebooks/
│   └── jersey_number_recognition.ipynb   # Full pipeline: data → training → evaluation
├── figures/
│   ├── class_distribution.png
│   ├── sample_images.png
│   ├── training_curves.png
│   └── confusion_matrix_cnn.png
├── results/
│   └── model_comparison.csv
└── README.md
```

## Setup

```bash
pip install torch torchvision pandas numpy matplotlib seaborn scikit-learn pillow
```

Run on Google Colab with a GPU runtime (T4 or better recommended) for reasonable training times.

## Dataset

[SJN-210k](https://zenodo.org/records/14247819) (Cioppa et al., 2024) — publicly available on Zenodo. The notebook handles download and extraction automatically.

## Tech Stack

Python · PyTorch · torchvision · pandas · scikit-learn · Google Colab (T4 GPU)

## Team

Fitri Hanifa · Anna Amina · Ali Zuber · Yara Matouk · Aloysius Felix Susanto
