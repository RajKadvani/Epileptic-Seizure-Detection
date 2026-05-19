# Epileptic Seizure Detection using Classical Machine Learning on EEG Signals

CMPE 257 — Final Project · Spring 2026
**Author:** Raj Dharmendra Kadvani

A binary classification system that flags 1-second single-channel EEG segments as **seizure** or **non-seizure** using classical machine learning. Best model (SVM with RBF kernel) achieves **97.39% recall** and **0.9959 ROC-AUC** on the held-out test set.

---

## Results at a Glance

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.7065 | 0.3137 | 0.3935 | 0.3491 | 0.4987 |
| Random Forest | 0.9739 | 0.9608 | 0.9065 | 0.9329 | 0.9969 |
| **SVM (RBF)** | **0.9791** | **0.9256** | **0.9739** | **0.9492** | **0.9959** |

Metrics computed on a 2,300-sample held-out test set. SVM (RBF) catches 448 of 460 actual seizures (12 missed) with only 36 false alarms.

---

## Problem

Epilepsy affects more than 50 million people worldwide. Manual EEG interpretation by neurologists is slow, expensive, and fatigue-prone. This project builds an automated first-pass classifier for 1-second EEG segments — the kind of building block needed for continuous monitoring in ICUs or wearable alert systems.

**Approach:** classical ML on tabular features (no deep learning, single channel, single dataset). Recall is the primary metric because missing a seizure is far more costly than a false alarm.

---

## Dataset

[Epileptic Seizure Recognition (Kaggle)](https://www.kaggle.com/datasets/harunshimanto/epileptic-seizure-recognition) — originally from the UCI Machine Learning Repository.

- **11,500 rows × 180 columns** (1 ID column, 178 EEG amplitude samples, 1 target)
- Each row = one 1-second single-channel EEG segment sampled at ~178 Hz
- Original target has 5 classes (2,300 samples each); class 1 is seizure, classes 2–5 are non-seizure brain states
- After binary conversion: **9,200 non-seizure (80%)** vs. **2,300 seizure (20%)** → 4:1 imbalance

---

## How to Run

### 1. Clone

```bash
git clone <this-repo-url>
cd <repo-folder>
```

### 2. Get the dataset

Download `Epileptic Seizure Recognition.csv` from the [Kaggle page](https://www.kaggle.com/datasets/harunshimanto/epileptic-seizure-recognition) and place it in the repo root next to the notebook.

### 3. Install dependencies

```bash
pip install numpy pandas matplotlib seaborn scikit-learn jupyter
```

Tested with Python 3.10+ and the following library versions (any recent versions should work):

| Library | Tested version |
|---|---|
| numpy | 1.26+ |
| pandas | 2.0+ |
| matplotlib | 3.7+ |
| seaborn | 0.12+ |
| scikit-learn | 1.3+ |

### 4. Run the notebook

```bash
jupyter notebook Epileptic_Seizure_Detection.ipynb
```

Then **Run All Cells**. Total runtime is ~5–10 minutes on a typical laptop or Google Colab CPU runtime — the SVM grid search in Section 7 is the slow part.

---

## Repository Contents

```
.
├── Epileptic_Seizure_Detection.ipynb   # Main notebook — end-to-end pipeline
├── CMPE257_Final_Report.pdf            # Final project report
├── README.md                           # This file
└── Epileptic Seizure Recognition.csv   # Dataset (download from Kaggle, not committed)
```

---

## Notebook Structure

1. **Setup & Imports** — fixed `random_state=42` for full reproducibility
2. **Data Loading & Inspection** — load CSV, verify shape, check dtypes
3. **Binary Label Conversion** — collapse 5-class target to seizure (1) vs. non-seizure (0)
4. **Exploratory Data Analysis** — 4 diagnostic plots: class distribution, raw waveforms, mean envelope, amplitude variability
5. **Train/Test Split & Scaling** — stratified 80/20 split, `StandardScaler` fit on train only
6. **Baseline Model Training** — 5-fold stratified CV on Logistic Regression, Random Forest, SVM (RBF), all with `class_weight='balanced'`
7. **Hyperparameter Tuning** — `GridSearchCV` on Random Forest (12 combos) and SVM (4 combos), scoring by recall
8. **Final Evaluation** — confusion matrices, ROC curves, PR curves, classification report
9. **Feature Importance** — Random Forest importance across the 178 time points
10. **Conclusions & Limitations**

---

## Methodology Highlights

- **Recall-first metric strategy** — every CV score and grid search optimizes recall, not accuracy. Missing a seizure is the costly error.
- **Class weighting over SMOTE** — at a 4:1 ratio, `class_weight='balanced'` is sufficient and avoids generating synthetic samples.
- **No data leakage** — `StandardScaler` is fit on training data only, then applied to both train and test.
- **Reproducible** — `random_state=42` fixed at every stochastic step (split, model init, CV folds, grid search).
- **Three classical models across the linear-to-nonlinear spectrum** — Logistic Regression (linear baseline), Random Forest (tree ensemble with interpretability), SVM with RBF kernel (strong nonlinear).

---

## Best Model Configuration

**SVM with RBF kernel** (selected by `GridSearchCV` on training-set recall):

```python
SVC(
    kernel='rbf',
    C=1,
    gamma=0.01,
    class_weight='balanced',
    probability=True,
    random_state=42,
)
```

Cross-validated recall on training set: **0.9603** · Held-out test recall: **0.9739**

---

## Limitations

Stated honestly so anyone evaluating or extending this work knows what they're working with:

1. **No patient-level split.** The dataset's original recording IDs were dropped, so segments from the same patient may appear in both train and test sets. Test scores likely overestimate generalization to unseen patients.
2. **Single channel.** Real clinical EEG uses 16–23 channels. The model cannot leverage spatial information.
3. **No temporal context.** Each segment is classified in isolation; consecutive-window smoothing would likely improve robustness.
4. **5-class structure discarded.** Some non-seizure classes (e.g. tumor-area EEG) are clinically distinct but collapsed here as a modeling simplification.

---

## Future Work

- Split by patient/recording ID for an honest generalization estimate
- Add hand-engineered frequency features (band power in delta/theta/alpha/beta) and compare
- Apply sliding-window prediction smoothing across consecutive 1-second segments
- Cross-dataset validation on CHB-MIT
- 1D CNN on raw 178-sample input as a deep learning baseline

---

## References

1. Shah, V., et al. (2018). *The Temple University Hospital Seizure Detection Corpus.* Frontiers in Neuroinformatics. https://doi.org/10.3389/fninf.2018.00083
2. Shoeb, A., & Guttag, J. (2010). *Application of Machine Learning To Epileptic Seizure Detection.* ICML.
3. Thodoroff, P., Pineau, J., & Lim, A. (2016). *Learning Robust Features using Deep Learning for Automatic Seizure Detection.* PMLR.
4. Nafea, O., & Ismail, M. (2022). *Supervised Machine Learning and Deep Learning Techniques for Epileptic Seizure Recognition Using EEG Signals — A Systematic Literature Review.* Bioengineering, 9(12), 781. https://doi.org/10.3390/bioengineering9120781
5. Harun-Ur-Rashid. *Epileptic Seizure Recognition dataset, Kaggle.* https://www.kaggle.com/datasets/harunshimanto/epileptic-seizure-recognition
