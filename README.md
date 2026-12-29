# DI2-Net: Progressive Expansion Lifting, Dual-Branch Decoupling, and Label-Free BN Transfer for FD-DOI

Official code and datasets for **Progressive Expansion Lifting (PEL)**, **dual-branch optical property decoupling**, and **label-free Batch Normalization (BN) transfer** in frequency-domain diffuse optical imaging (FD-DOI).

## Overview

This repository provides:
- **PEL vs. Lift-First (LF) architectures** across three backbone families:
  - **DI2-Net** (`FEB + 3 Inception + CAB` on the native $16 \times 15$ measurement grid)
  - **PEL-AUNet** (4-level batch-normalized attention U-Net on zero-padded $16 \times 16$ grids)
  - **PEL-ResNet / ResNet-Res / ResNet-Dual** (truncated ImageNet-initialized ResNet50 encoder-decoder)
- **Dual-branch terminal lifting** ($\mathcal{L}_a$, $\mathcal{L}_s$) trained with variance-balanced ROI-weighted MSE to suppress scattering-to-absorption ($\mu_s' \rightarrow \mu_a$) cross-talk.
- **Label-free BN transfer** under elliptical boundary shift (`AR 1.00–1.22`) and single-scan experimental evaluation:
  - `AdaBN-Seq` (causal sequential EMA moment update)
  - `Partial-EMA` ($w = 0.65$ moment blending)
  - `CoDA-VP` (consistency-driven internal BN affine adaptation with a differentiable variance-preserving floor and frozen physical-unit output BN heads)
  - `BN-FT` (supervised labeled reference upper bound)
- **Complete datasets** (circular simulated D2, multi-frequency elliptical D3, matched-range elliptical simulations `AR 1.00–1.22`, circular experimental phantoms, and experimental `AR 1.22` elliptical phantom) plus the MATLAB FEM generator.

## Repository Structure

```text
DI2_Net/
├── README.md
├── requirements.txt
├── .gitignore
├── src/
│   ├── data_utils.py                     # Dataset loaders, phase unwrapping, preprocessing
│   ├── models_aunet.py                   # PEL-AUNet & LF-AUNet architectures
│   ├── models_resnet.py                  # Truncated ResNet50 PEL & LF architectures
│   ├── models_pel_csd.py                 # DI2-Net, PEL-AUNet, PEL-ResNet50 (coupled & residual-decoupled)
│   ├── models_decoupled.py               # Dual-branch terminal lifting & LF dual-head controls
│   ├── metrics_decoupling.py             # SSIM, NRMSE, CRC, CNR, DSI, HD20% metrics
│   ├── metrics_real_csd.py               # K-means CSD evaluator
│   ├── train_aunet_from_scratch.py       # Attention U-Net training
│   ├── decoupling_pipeline.py            # Coupled vs. decoupled training & evaluation
│   ├── run_pel4_elliptical_bn_study.py   # BN transfer algorithms (AdaBN-Seq, Partial-EMA, CoDA-VP, BN-FT)
│   ├── run_pel4_new_elliptical_check.py  # Matched-range elliptical AR loader & evaluation
│   └── run_clean_unified_pipeline.py     # End-to-end training, profiling & elliptical BN transfer
├── data/
│   ├── circular/
│   │   ├── samples1516.mat               # D2 circular simulated pool (10 & 20 MHz)
│   │   ├── param_samples1516.mat         # D2 ground-truth optical parameters
│   │   ├── exp_data_rev_16.mat           # Unseen circular experimental phantoms
│   │   ├── mask.mat                      # 64x64 circular domain mask
│   │   └── split_indices.npz             # Deterministic D2 train/val/test split
│   ├── multifreq/
│   │   └── samples_new.mat               # D3 multi-frequency elliptical training pool (20–100 MHz)
│   └── elliptical/
│       ├── experimental_ar122.mat        # Experimental AR 1.22 silicone phantom (29 MHz, d = 85 mm)
│       ├── ratio_1.00/                   # Matched-range FEM simulations (500 samples)
│       ├── ratio_1.06/                   # Matched-range FEM simulations (500 samples)
│       ├── ratio_1.10/                   # Matched-range FEM simulations (500 samples)
│       ├── ratio_1.16/                   # Matched-range FEM simulations (500 samples)
│       └── ratio_1.22/                   # Matched-range FEM simulations (500 samples)
└── matlab_fem/
    └── generate_new_elliptical_datasets.m  # MATLAB FEM generator for AR 1.00–1.22 datasets
```

## Installation

Python 3.7+ with TensorFlow 2.x (GPU recommended):

```bash
pip install -r requirements.txt
```

## Quick Start

### 1. Run End-to-End Unified Pipeline (Training, Complexity Profiling & Elliptical BN Transfer)

```bash
python src/run_clean_unified_pipeline.py
```

This script trains the dual-branch PEL models (`DI2-Net`, `PEL-AUNet`, `ResNet-Dual`) on the merged `D2 + D3` pool with variance-balanced ROI-weighted MSE, profiles parameter counts/FLOPs/latency, and evaluates label-free BN adaptation across `AR 1.00–1.22` matched-range simulations (`400` unlabeled pool / `100` held-out test) and the experimental `AR 1.22` phantom.

### 2. Run Coupled vs. Decoupled Benchmark

```bash
python src/decoupling_pipeline.py
```

### 3. Regenerate Matched-Range Elliptical FEM Datasets (MATLAB)

Run `matlab_fem/generate_new_elliptical_datasets.m` in MATLAB to regenerate the `AR 1.00`, `1.06`, `1.10`, `1.16`, and `1.22` datasets (`500` phantoms per aspect ratio) matching the optical property, diameter, frequency, contrast, and noise distributions of `D2 + D3`.

## Data Summary

| Pool | Description | Size |
| :--- | :--- | :--- |
| `data/circular/samples1516.mat` | D2 circular FEM simulations (10 & 20 MHz; 8,499 train / 1,001 val / 500 test) | 10,000 samples |
| `data/multifreq/samples_new.mat` | D3 multi-frequency elliptical FEM simulations (20, 50, 70, 100 MHz; $98.5 \times 78.5$ mm) | 8,500 training samples |
| `data/circular/exp_data_rev_16.mat` | Circular silicone experimental phantoms (20, 50, 70 MHz) | 16 evaluation phantoms |
| `data/elliptical/ratio_1.{00,06,10,16,22}/` | Matched-range elliptical FEM simulations (400 unlabeled pool / 100 held-out test each) | 500 samples / AR |
| `data/elliptical/experimental_ar122.mat` | Experimental AR 1.22 dual-inclusion silicone phantom (29 MHz, $d = 85$ mm) | 1 scan |

## License & Contact

For questions regarding the code or datasets, please contact the corresponding author at `pan.minc@cc.ncu.edu.tw` or open an issue in this repository.
