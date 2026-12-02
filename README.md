# 🧠 Brain Tumor Classification Using Machine Learning Techniques

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.5%2B-orange?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0%2B-red)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)
![Status](https://img.shields.io/badge/Status-In%20Progress-yellow)
![Course](https://img.shields.io/badge/Master%20IDIA%20(S1)-Applied%20Machine%20Learning-blueviolet)

> **Experimental reproduction and comparative extension** of *Zine-dine et al. (2024)* — *"Brain Tumor Classification Using Feature Extraction and Ensemble Learning"* — developed for the **Applied Machine Learning** module (**Master IDIA — Semester 1**).

---

## 📋 Table of Contents
- [Overview](#-overview)
- [Dataset](#-dataset)
- [Methodology & Pipeline](#-methodology--pipeline)
- [Project Roadmap & Status](#-project-roadmap--status)
- [Repository Structure](#-repository-structure)
- [Getting Started](#-getting-started)
- [Results & Benchmarks](#-results--benchmarks)
- [References](#-references)
- [Author](#-author)

---

## 🎯 Overview

Early and accurate detection of brain tumors from Magnetic Resonance Imaging (MRI) scans is critical for timely clinical intervention. While deep learning architectures (e.g., VGG-16, AlexNet, MobileNet) offer high accuracy, they often require large training datasets and significant GPU resources.

This repository implements a lightweight, interpretable **Computer-Aided Diagnosis (CAD)** pipeline based on handcrafted feature extraction, feature selection, and ensemble learning to classify brain MRI scans into two binary classes:
* **`yes` (1):** Tumor present
* **`no` (0):** No tumor / Healthy brain

### Key Objectives
1. **Scientific Synthesis:** Analyze the methodology, feature engineering, and experimental protocol of *Zine-dine et al. (2024)*.
2. **Experimental Reproduction:** Re-implement the full pipeline (preprocessing, HOG + DWT feature extraction, Random Forest Regressor feature selection, and base + ensemble classifiers) in Python.
3. **Comparative Extension:** Evaluate **at least two additional algorithms** (e.g., LightGBM, CatBoost, Extra Trees, or MLP) under the exact same feature set and evaluation protocol.
4. **Ablation & Error Analysis:** Quantify the individual vs. combined impact of **HOG** and **DWT** features and compare reproduced results against published benchmarks.

---

## 📊 Dataset

This project uses the public **Brain MRI Images for Brain Tumor Detection** dataset hosted on Kaggle (uploaded by Navoneel Chakrabarty):

* **Source:** [Kaggle — Brain MRI Images for Brain Tumor Detection](https://www.kaggle.com/datasets/navoneel/brain-mri-images-for-brain-tumor-detection)
* **Total Images:** `253` MRI scans
  * **Tumor (`yes`):** `155` images (~61.3%)
  * **Healthy (`no`):** `98` images (~38.7%)

> **Note on Folder Structure:** When downloading from Kaggle, avoid reading both the root `yes/` & `no/` folders and the duplicate `brain_tumor_dataset/` subfolder simultaneously to prevent double-counting the 253 images.

---

## ⚙️ Methodology & Pipeline

```text
Raw MRI Scans (253 images)
       │
       ▼
┌──────────────────────────────────────────────────────────┐
│ 1. Image Preprocessing                                   │
│    • Skull/Brain Contour Cropping (ROI extraction)       │
│    • Resizing & Pixel Intensity Normalization            │
│    • Data Augmentation (rotations, flips, shifts)        │
└──────────────────────────────────────────────────────────┘
       │
       ├─────────────────────────┐
       ▼                         ▼
┌─────────────────────┐   ┌──────────────────────────────┐
│ 2a. HOG Features    │   │ 2b. DWT Features             │
│ • Edge orientations │   │ • Multi-resolution sub-bands │
│ • Structural shape  │   │   (LL, LH, HL, HH)           │
└─────────────────────┘   └──────────────────────────────┘
       │                         │
       └────────────┬────────────┘
                    ▼
┌──────────────────────────────────────────────────────────┐
│ 3. Feature Fusion & Selection                            │
│    • Concatenate HOG + DWT feature vectors               │
│    • Rank & select top features via RandomForestRegressor│
└──────────────────────────────────────────────────────────┘
                    │
                    ▼
┌──────────────────────────────────────────────────────────┐
│ 4. Classification & Ensemble Benchmark                   │
│    • Reproduced: SVM, KNN, Random Forest, XGBoost,       │
│                  Stacking Classifier                     │
│    • Extended:   LightGBM, CatBoost, Extra Trees / MLP   │
└──────────────────────────────────────────────────────────┘
```

---

## 🗺️ Project Roadmap & Status

- [x] **Phase 0:** Repository setup & literature review scoping
- [ ] **Phase 1 (*Étape 1*):** Detailed scientific synthesis of *Zine-dine et al. (2024)*
- [ ] **Phase 2 (*Étape 2*):** Python implementation of preprocessing, HOG + DWT extraction, feature selection, and paper models (`SVM`, `KNN`, `RF`, `XGBoost`, `Stacking`)
- [ ] **Phase 3 (*Étape 3*):** Comparative extension with additional ML classifiers (`LightGBM`, `CatBoost`, `Extra Trees`)
- [ ] **Phase 4 (*Étape 4*):** Ablation study (`HOG` vs. `DWT` vs. `HOG + DWT`), visualizations, written report, and oral presentation slides (**Deadline: December 13, 2026**)

---

## 📁 Repository Structure

```text
brain-tumor-classification-ml/
├── data/
│   ├── raw/                  # Original Kaggle MRI images (yes/ and no/) [gitignored]
│   └── processed/            # Cropped, resized, and augmented images [gitignored]
├── notebooks/
│   ├── 01_eda_and_preprocessing.ipynb
│   ├── 02_feature_extraction_hog_dwt.ipynb
│   ├── 03_reproduction_paper_models.ipynb
│   └── 04_extension_and_ablation_study.ipynb
├── src/
│   ├── __init__.py
│   ├── preprocessing.py      # Contour cropping, resizing, normalization, augmentation
│   ├── features.py           # HOG & 2D-DWT extraction + RandomForestRegressor selection
│   ├── models.py             # Paper classifiers, Stacking ensemble & extension models
│   └── evaluate.py           # Metrics, confusion matrices, ROC curves & ablation plots
├── reports/
│   ├── figures/              # Generated plots, ROC curves, and confusion matrices
│   └── slides/               # Oral presentation deck
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 🚀 Getting Started

### 1. Clone the Repository
```bash
git clone [https://github.com/](https://github.com/)<your-username>/brain-tumor-classification-ml.git
cd brain-tumor-classification-ml
```

### 2. Create a Virtual Environment & Install Dependencies
```bash
python -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

<details>
<summary><b>Sample <code>requirements.txt</code></b></summary>

```text
numpy>=1.26.0
pandas>=2.2.0
scikit-learn>=1.5.0
scikit-image>=0.24.0
PyWavelets>=1.6.0
opencv-python>=4.10.0
xgboost>=2.1.0
lightgbm>=4.5.0
catboost>=1.2.7
matplotlib>=3.9.0
seaborn>=0.13.0
kagglehub>=0.3.0
jupyter>=1.0.0
```
</details>

### 3. Download the Dataset
Using `kagglehub` in Python:
```python
import kagglehub

path = kagglehub.dataset_download("navoneel/brain-mri-images-for-brain-tumor-detection")
print("Dataset downloaded to:", path)
```
Move or link the `yes/` and `no/` folders into `data/raw/`.

---

## 📈 Results & Benchmarks

> *Tables below will be populated upon completion of experimental runs.*

### Model Comparison (HOG + DWT Selected Features)

| Category | Model | Accuracy (%) | Precision (%) | Recall (%) | F1-Score (%) | ROC-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Paper Benchmark** | Stacking (*Zine-dine et al., 2024*) | ~94.00 | — | — | — | — |
| **Reproduced Base** | SVM | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| **Reproduced Base** | K-Nearest Neighbors (KNN) | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| **Reproduced Base** | Random Forest (RF) | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| **Reproduced Ensemble** | XGBoost | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| **Reproduced Ensemble** | Stacking Classifier | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| **Extension (+2 Models)** | LightGBM | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| **Extension (+2 Models)** | CatBoost | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |

### Feature Extraction Ablation Study

| Feature Set | Best Classifier | Accuracy (%) | F1-Score (%) | Feature Count |
| :--- | :--- | :---: | :---: | :---: |
| **HOG Only** | *TBD* | *TBD* | *TBD* | *TBD* |
| **DWT Only** | *TBD* | *TBD* | *TBD* | *TBD* |
| **HOG + DWT (Fused & Selected)** | *TBD* | *TBD* | *TBD* | *TBD* |

---

## 📚 References

1. **Primary Reference:** Zine-dine, I., Fahfouh, A., Riffi, J., El Fazazy, K., El Batteoui, I., Mahraz, M. A., & Tairi, H. (2024). *Brain Tumor Classification Using Feature Extraction and Ensemble Learning.* Machine Graphics & Vision, 33(3/4), 3–28. [PDF](https://mgv.sggw.edu.pl/article/download/9835/8996) | [DOI](https://doi.org/10.22630/MGV.2024.33.3.1)
2. **Supplementary Reference 1:** Kumar, K., Jyoti, K., & Kumar, K. (2024). *Machine Learning for Brain Tumor Classification: Evaluating Feature Extraction and Algorithm Efficiency.* Discover Artificial Intelligence, 4, 112. [DOI](https://doi.org/10.1007/s44163-024-00214-4)
3. **Supplementary Reference 2:** Zine-dine, I., Riffi, J., El Fazazy, K., El Batteoui, I., Mahraz, M. A., & Tairi, H. (2025). *A Review: Machine Learning Techniques of Brain Tumor Classification and Segmentation.* Machine Graphics & Vision, 34(3), 31–55. [DOI](https://doi.org/10.22630/MGV.2025.34.3.2)

---

## 👤 Author

* **Omar Zandag** — Master IDIA (Semester 1)
* **GitHub:** [@<your-username>](https://github.com/<your-username>)
