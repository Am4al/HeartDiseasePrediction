#  Heart Disease Risk Prediction & Hospital Clinical Advisory

An end-to-end Healthcare Machine Learning pipeline built to predict heart disease risk (`heart_disease_present`: `1` vs `0`), uncover key clinical biomarkers, and provide an actionable **Cardiac Early Warning System (CEWS)** protocol for hospital triage and cardiology teams.

---

## 📌 Project Overview
* **Project:** Heart Disease Risk Prediction & Hospital Clinical Advisory
* **Domain:** Healthcare & Clinical Cardiology
* **Problem Type:** Binary Clinical Classification
* **Primary Objectives:**
  * **Task 1:** Prepare a complete clinical data analysis report (EDA & data integrity audit).
  * **Task 2:** Build, tune, and evaluate machine learning models to predict potential heart disease risk.
  * **Task 3:** Compare all classifiers, verify key risk biomarkers, and deliver practical recommendations to hospital administration to prevent life-threatening missed diagnoses.

---

## 📊 Dataset Overview
The clinical dataset merges `values.csv` (13 diagnostic predictors) and `labels.csv` (target outcome) on `patient_id`:
* **Total Cohort:** $180$ patients $\times$ $15$ columns (`0` missing values, `0` duplicate rows, `0` infinite values).
* **Target Balance:** $100$ Healthy (`55.56%`) vs. $80$ Heart Disease Present (`44.44%`).
* **Key Clinical Attributes:**
  * **Stress & Perfusion Tests:** `thal` (`normal`, `fixed_defect`, `reversible_defect`), `oldpeak_eq_st_depression`, `slope_of_peak_exercise_st_segment`, `exercise_induced_angina`
  * **Cardiac Imaging & Symptoms:** `num_major_vessels` (`0`–`3` via fluoroscopy), `chest_pain_type` (`1`–`4`), `resting_ekg_results` (`0`–`2`)
  * **Vitals & Demographics:** `resting_blood_pressure`, `serum_cholesterol_mg_per_dl`, `fasting_blood_sugar_gt_120_mg_per_dl`, `max_heart_rate_achieved`, `age`, `sex`

---

## 🛠️ Project Architecture & Pipeline

```
Clinical Tables (values.csv + labels.csv merged on patient_id: 180 Patients × 15 Columns)
       │
       ▼
[1. Structural Integrity Audit] ➔ Confirmed 0 missing, 0 duplicates, 0 infinite values
       │
       ▼
[2. Clinical EDA (Task 1)] ➔ Stress test markers, fluoroscopy severity, vital signs, skewness & correlation audit
       │
       ▼
[3. Stratified Split & Leakage-Free Pipelines] ➔ 144 Development (5-Fold CV) / 36 Untouched Holdout Test
       ├── OneHotEncoder (Nominal: thal, chest_pain_type, resting_ekg_results)
       └── StandardScaler (Continuous clinical vitals inside ColumnTransformer fit per fold)
       │
       ▼
[4. Hyperparameter Tuning & 5-Fold CV Calibration (Task 2)]
       ├── Naive Baseline (DummyClassifier)
       ├── Logistic Regression (GridSearchCV: C=0.05)
       ├── Support Vector Machine (GridSearchCV: RBF kernel, C=1.0, gamma=0.05)
       ├── Random Forest (GridSearchCV: max_depth=3, min_samples_leaf=4, n_estimators=50)
       ├── K-Nearest Neighbors (KNN)
       └── LightGBM (5-Fold CV Champion: ROC-AUC = 0.8801)
       │
       ▼
[5. Clinical Threshold Calibration (0.50 ➔ 0.40)] ➔ Minimizes fatal False Negatives (100% Holdout Sensitivity)
       │
       ▼
[6. Explainability, Subgroup Fairness Audit & Hospital Advisory (Task 3)]
```

---

## 🏆 Model Benchmarking & Performance Comparison

All models were tuned via **5-Fold Stratified Cross-Validation** on the development set ($N = 144$) and evaluated on the untouched **Holdout Test Set** ($N = 36$):

| Model | 5-Fold CV ROC-AUC | Test ROC-AUC (↑) | Test Acc @0.50 | Test Recall @0.50 | Test Recall @0.40 | Test Spec @0.40 | Test FN @0.40 | ROC-AUC Lift | Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Support Vector Machine (SVM)** | 0.8711 | **0.9719** | **94.44%** | **100.00%** | **100.0%** | **80.0%** | **0** | **+0.4719** | 0.228 |
| **Logistic Regression** | 0.8789 | 0.9531 | 91.67% | 93.75% | **100.0%** | 70.0% | **0** | +0.4531 | **0.219** |
| **Random Forest** | 0.8771 | 0.9531 | 88.89% | 93.75% | **100.0%** | 65.0% | **0** | +0.4531 | 0.676 |
| **K-Nearest Neighbors (KNN)** | 0.8181 | 0.9500 | 91.67% | **100.00%** | **100.0%** | 75.0% | **0** | +0.4500 | 0.293 |
| **LightGBM** | **0.8801** | 0.9438 | 86.11% | 93.75% | **100.0%** | 70.0% | **0** | +0.4438 | 0.230 |
| **Naive Baseline (Dummy)** | 0.5000 | 0.5000 | 55.56% | 0.00% | 0.0% | 100.0% | 16 | 0.0000 | 0.144 |

### 🚀 Recommended Hospital Production Model: **Regularized Logistic Regression (with 0.40 Clinical Threshold)**
* **Empirical vs. Clinical Selection:** While **SVM** led the 36-patient holdout test (**ROC-AUC = `0.9719`**, **94.44% accuracy**) and **LightGBM** led 5-Fold CV (**ROC-AUC = `0.8801`**), **Regularized Logistic Regression** is recommended for hospital production because it:
  1. Achieves **0 False Negatives (100.0% Sensitivity)** at the CV-verified `0.40` threshold (`0.9531` Test ROC-AUC / `0.8789` CV ROC-AUC).
  2. Provides full **clinical transparency via Odds Ratios** that cardiologists can audit directly.
  3. Executes with the **fastest ML latency (`0.219 ms/patient`)** and minimal IT footprint. *(For larger multi-hospital registries with $N > 10,000$, **LightGBM** is the recommended scalable alternative.)*

---

## 🎯 Key Clinical Biomarkers & Hospital Advisory (Task 3)

### 1. Top Predictive Biomarkers (Permutation Importance & Odds Ratios)
| Rank | Feature | Mean AUC Drop | Logistic Odds Ratio (`exp(coef)`) | Clinical Finding |
| :---: | :--- | :---: | :---: | :--- |
| **1** | `thal` (`reversible_defect`) | **0.0763** | **1.440** | `75.68%` disease rate vs. `20.41%` for normal perfusion |
| **2** | `num_major_vessels` | **0.0560** | **1.476** | Disease rate rises from `27.36%` (0 vessels) to `85.71%` (3 vessels) |
| **3** | `chest_pain_type` (`4: Asymptomatic`) | **0.0477** | **1.398** | Asymptomatic/silent ischemia carries a `71.95%` disease rate |
| **4** | `age` | **0.0281** | — | Median cardiac patient age is `58.0` vs. `53.5` years |
| **5** | `oldpeak_eq_st_depression` | **0.0221** | **1.281** | Exercise-induced ST depression strongly indicates ischemia |

### 2. Hospital Early Warning System (CEWS) Recommendations
1. **3-Tier EHR Triage Alerts:**
   * **RED ALERT (Risk $\ge 65\%$):** Immediate cardiology consult, rapid troponin testing, and cath-lab standby.
   * **AMBER CAUTION (Risk $30\%$ to $< 65\%$):** Overnight telemetry and confirmatory stress imaging before discharge.
   * **GREEN CLEAR (Risk $< 30\%$):** Routine outpatient follow-up.
2. **Prioritize Stress Perfusion & Fluoroscopy:** Do not rule out ischemia on resting ECG alone when `oldpeak` or exercise angina is elevated.
3. **Screen for Silent Ischemia:** Proactively monitor asymptomatic (`chest_pain_type == 4`) and diabetic/older patients.
4. **Operate at the `0.40` Clinical Threshold:** Eliminates fatal False Negatives across all subgroups (`100.0%` Recall across sex and age slices).

---

## 💡 Challenges Faced & Mitigation Techniques

1. **Constrained Clinical Sample Size ($N = 180$ Patients):**
   * *Mitigation:* Used **5-Fold Stratified Cross-Validation (`GridSearchCV`)** on the 144-patient development split, constrained model complexity, and reported 15-repeat permutation importance alongside holdout metrics.
2. **Asymmetric Medical Cost of Misclassification (Fatal False Negatives):**
   * *Mitigation:* Evaluated with **ROC-AUC** and **Sensitivity**, and calibrated a **`0.40` clinical operating threshold** on out-of-fold CV probabilities before evaluating `X_test`.
3. **Relational Multi-File Integration (`values.csv` + `labels.csv`):**
   * *Mitigation:* Automated file discovery and enforced an inner join on `patient_id` with assertions verifying zero lost/duplicate/missing records.
4. **Mixed Nominal Categoricals & Multi-Scale Vitals:**
   * *Mitigation:* Wrapped `OneHotEncoder` and `StandardScaler` inside fold-isolated `ColumnTransformer` pipelines to prevent data leakage and artificial ordinal encoding.

---

## 📁 Repository Structure

```
├── HeartDiseasePrediction.ipynb       # Complete executed notebook (EDA, CV tuning, explainability, & reports)
├── Data/                              # Clinical dataset files (values.csv, labels.csv, description.docx)
├── README.md                          # Comprehensive project documentation
└── .gitignore                         # Excludes checkpoints, backups, & temporary files
```

---

## 💻 How to Run

### Option 1: Google Colab (Recommended)
1. Open [Google Colab](https://colab.research.google.com/).
2. Upload `HeartDiseasePrediction.ipynb`.
3. Choose **Runtime → Run all**. If `Data/values.csv` and `Data/labels.csv` are not present locally, the notebook automatically downloads and extracts the dataset.

### Option 2: Local Jupyter Notebook
```bash
# Clone the repository
git clone https://github.com/Am4al/HeartDiseasePrediction.git
cd HeartDiseasePrediction

# Install dependencies
pip install numpy pandas matplotlib seaborn scikit-learn lightgbm

# Launch Jupyter
jupyter notebook HeartDiseasePrediction.ipynb
```

---
