# BMEG 591Q Final Project: Two-Stage UNet for Automated Circle of Willis Segmentation in TOF-MRA

**Authors:** Yu-Tzu (Yuki) Kuo, Tran Anh Thu Phung | **Course:** BMEG 591Q | **Term:** 2026W1

> These are the instructions for setting up the code.
> This repository contains **code only**. The data, trained models, and predictions are too large for GitHub and are hosted on Zenodo.

---

## 1. Overview

The cerebral blood supply is divided into anterior and posterior circulations, connected by the Circle of Willis (CoW), an arterial ring at the base of the brain that provides collateral blood flow and helps prevent ischemia. Variations in CoW anatomy may influence the risk and outcomes of neurovascular diseases, yet its characterization remains largely manual and time-consuming.

This project aims to develop an automated machine learning approach for segmenting CoW vessels in brain angiographic images.

| Step | Description | Notebook |
|---|---|---|
| 1 | Image preprocessing for Stage 1 | `code/01_preprocessing_stage1.ipynb` |
| 2 | Stage 1 training: coarse CoW segmentation | `code/02_training_stage1.ipynb` |
| 3 | Image preprocessing for Stage 2 | `code/03_preprocessing_stage2.ipynb` |
| 4 | Stage 2 training: fine CoW segmentation (13 classes) with skeleton-aware loss function | `code/04_training_stage2.ipynb` |
| 5 | Stage 2 training: fine CoW segmentation (13 classes) with baseline loss function | `code/05_training_stage2_baseline.ipynb` |
| 6 | Evaluation | `code/06_evaluation.ipynb` |

Notebooks are committed **with outputs cleared**. Re-run them to regenerate the results.

## 2. Datasets

| Dataset | Size | Used for | Source | License |
|---|---|---|---|---|
| TopCoW 2024 | 125 (100 train / 25 validation) | Training / validation | [TopCoW2024_Data_Release.zip](https://zenodo.org/records/15692630/files/TopCoW2024_Data_Release.zip?download=1) | Open use with attribution to the source. Commercial use requires permission from the data owner. |
| IXI MRA | 20 | External testing | [MRA_IXI_HH.zip](https://zenodo.org/records/15692630/files/MRA_IXI_HH.zip?download=1) | Creative Commons CC BY-SA 3.0 |
| Lausanne MRA | 20 | External testing | [MRA_Lausanne.zip](https://zenodo.org/records/15692630/files/MRA_Lausanne.zip?download=1) | CC0 "No Rights Reserved" |

The original datasets are **not** redistributed here. Download them from the sources above, or browse all files on the [Zenodo record page](https://zenodo.org/records/15692630).

The following nnU-Net datasets are created by this project:

| nnU-Net ID | Name | Contents |
|---|---|---|
| 002 | `Dataset002_CoarseCoWSegBuffered` | TopCoW Stage 1 training/validation data |
| 022 | `Dataset022_CoarseCoWSegBuffered` | IXI and Lausanne Stage 1 testing data |
| 004 | `Dataset004_FineCoWSegBuffered` | TopCoW Stage 2 training/validation data (skeleton-aware loss) |
| 024 | `Dataset024_FineCoWSegBuffered` | IXI and Lausanne Stage 2 testing data (skeleton-aware loss) |
| 004_baseline | `Dataset004_FineCoWSegBuffered_baseline` | TopCoW Stage 2 training/validation data (baseline loss) |
| 024_baseline | `Dataset024_FineCoWSegBuffered_baseline` | IXI and Lausanne Stage 2 testing data (baseline loss) |

## 3. Requirements

- Python 3.x
- PyTorch (CUDA recommended)
- [nnU-Net v2](https://github.com/MIC-DKFZ/nnUNet)

## 4. Folder Layout

Paths in the code are resolved relative to the parent of `code/`. **Run notebooks and scripts from inside `code/`.** Your local folders must look like this:

```
BMEG_591Q_Final_Project/
├── code/                          <- This repo
├── dataset/
│   ├── TopCoW2024_Data_Release/   <- Download using the instructions in Section 2
│   ├── MRA_Lausanne/              <- Download using the instructions in Section 2
│   └── MRA_IXI_HH/                <- Download using the instructions in Section 2
└── nnunetv2/
    ├── nnUNet_raw/
    │   ├── Dataset002_CoarseCoWSegBuffered/{imagesTr, labelsTr, dataset.json}
    │   ├── Dataset022_CoarseCoWSegBuffered/{imagesTr, labelsTr, dataset.json}
    │   ├── Dataset004_FineCoWSegBuffered/{imagesTr, labelsTr, dataset.json}
    │   └── Dataset024_FineCoWSegBuffered/{imagesTr, labelsTr, dataset.json}
    ├── nnUNet_preprocessed/       <- Preprocessed results
    │   ├── Dataset002_CoarseCoWSegBuffered/{gt_segmentations, nnUNetPlans_2d, nnUNetPlans_3d_fullres, dataset.json, dataset_fingerprint.json, nnUNetPlans.json, splits_final.json}
    │   └── Dataset004_FineCoWSegBuffered/{gt_segmentations, nnUNetPlans_3d_fullres, dataset.json, dataset_fingerprint.json, nnUNetPlans.json, splits_final.json}
    ├── nnUNet_results/            <- Training results and logs
    │   ├── Dataset002_CoarseCoWSegBuffered/{nnUNetTrainer_WD__nnUNetPlans__3d_fullres}
    │   └── Dataset004_FineCoWSegBuffered/{nnUNetTrainerSkeletonRecallNoMirroring__nnUNetPlans__3d_fullres}
    ├── nnUNet_pred/               <- Predictions (TopCoW, IXI, and Lausanne)
    │   ├── Dataset002_CoarseCoWSegBuffered/{imagesTr_pred}
    │   ├── Dataset022_CoarseCoWSegBuffered/{imagesTr_pred}
    │   ├── Dataset004_FineCoWSegBuffered/{imagesTr_pred}
    │   └── Dataset024_FineCoWSegBuffered/{imagesTr_pred}
    └── nnUNet_baseline/           <- All Stage 2 baseline inputs and outputs are stored here
        ├── nnUNet_raw/{Dataset004_FineCoWSegBuffered_baseline, Dataset024_FineCoWSegBuffered_baseline}
        ├── nnUNet_preprocessed/{Dataset004_FineCoWSegBuffered_baseline}
        ├── nnUNet_results/{Dataset004_FineCoWSegBuffered_baseline}
        └── nnUNet_pred/{Dataset004_FineCoWSegBuffered_baseline, Dataset024_FineCoWSegBuffered_baseline}
```

## 5. Getting the Data and Models

| What | Where | Needed for |
|---|---|---|
| Code and folder structure | This repo | Reproducing from scratch |
| Original datasets | Official sources listed in [Section 2](#2-datasets) | Reproducing from scratch |
| Converted nnU-Net data and trained models | Download from [Zenodo](https://zenodo.org/records/24825228) | Skipping the conversion and training steps |

The produced nnU-Net folders are available on [Zenodo](https://zenodo.org/records/24825228). Download the zip files and extract them so that the folder layout in [Section 4](#4-folder-layout) is respected.

**Windows (PowerShell):**
```powershell
# from BMEG_591Q_Final_Project/
mkdir nnunetv2
tar -xf nnUNet_results.zip -C nnunetv2
tar -xf nnUNet_pred.zip -C nnunetv2
# repeat for the other zip files
```

**macOS / Linux:**
```bash
# from BMEG_591Q_Final_Project/
mkdir -p nnunetv2
unzip nnUNet_results.zip -d nnunetv2
unzip nnUNet_pred.zip -d nnunetv2
# repeat for the other zip files
```

## 6. Reproducing the Results

Complete the setup and download steps above. Once they are finished, you will have the complete folder directory required to run all six notebooks. Then run the notebooks in order, from `code/01_preprocessing_stage1.ipynb` to `code/06_evaluation.ipynb`.

