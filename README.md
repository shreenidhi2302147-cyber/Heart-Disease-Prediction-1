# Heart Disease Prediction Using Clinical Data: Training Source

This is the Streamlit application and training code for the project *"Heart Disease Prediction Using Clinical Data: A Machine Learning Approach for Early Risk Assessment"*. It takes 13 routinely collected clinical attributes from the **UCI Cleveland Heart Disease dataset** and trains two classifiers on the same stratified split:

- **Logistic Regression**: a simple, interpretable baseline (scaled inputs, `max_iter=1000`)
- **Random Forest**: an ensemble of 300 trees that can capture non-linear feature interactions

**Application:** `streamlit_app.py` provides a patient input form, model-based prediction, model performance metrics, confusion matrices, and a project overview. No Flask server is required.

---

## 1. Project structure

```
heart_disease_prediction/
├── dataset/
│   ├── heart_disease.csv             training data (UCI file + header row)
│   ├── processed.cleveland.data      original UCI file, unchanged (provenance)
│   └── heart-disease.names           original UCI documentation
├── streamlit_app.py                 Streamlit user interface
├── STREAMLIT_SETUP.md                Run instructions
├── config.py                         paths, schema, split, hyperparameters, CV
├── data_loader.py                    CSV loading, schema check, binary target
├── preprocessing.py                  quality checks, X/y, stratified split, imputer/scaler, CV
├── train_logistic_regression.py      Model 1 pipeline + training + saving
├── train_random_forest.py            Model 2 pipeline + training + saving
├── train.py                          main entry point: trains both models on one split
├── requirements.txt
├── README.md
└── models/                           created when training runs
```

---

## 2. Dataset

### Source

| | |
|---|---|
| Name | Heart Disease, Cleveland Clinic Foundation subset |
| Repository | UCI Machine Learning Repository (dataset id 45), https://archive.ics.uci.edu/dataset/45/heart+disease |
| File | `processed.cleveland.data`, from https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/ |
| SHA-256 | `a74b7efa387bc9d108d7d0115d831fe9b414b29ae7124f331b622b4efa0427c8` |
| Creators | Janosi, Steinbrunn, Pfisterer, Detrano (1988) |
| Licence | CC BY 4.0 |

`heart_disease.csv` is `processed.cleveland.data` with a header row added. The data values are byte-identical to the original, including the `?` markers for missing values and the original 0–4 `num` diagnosis column. The binary target is derived in code when the data is loaded.

### Verified properties

| Property | Value |
|---|---|
| Records | 303 |
| Input features | 13 |
| Target | `num > 0` gives **1 = heart disease (139, 45.9%)**; `num == 0` gives **0 = no heart disease (164, 54.1%)** |
| Missing values | 6 in total: `ca` ×4 (rows 167, 193, 288, 303) and `thal` ×2 (rows 88, 267) |
| Duplicate records | 0 |
| Data types | 13 numeric feature columns, integer binary target |

### The 13 clinical attributes

| Attribute | Description | Type / codes (UCI) |
|---|---|---|
| `age` | Age in years | continuous (29–77) |
| `sex` | Sex | 1 = male, 0 = female |
| `cp` | Chest pain type | 1 = typical angina, 2 = atypical angina, 3 = non-anginal pain, 4 = asymptomatic |
| `trestbps` | Resting blood pressure on admission (mm Hg) | continuous (94–200) |
| `chol` | Serum cholesterol (mg/dl) | continuous (126–564) |
| `fbs` | Fasting blood sugar > 120 mg/dl | 1 = true, 0 = false |
| `restecg` | Resting ECG result | 0 = normal, 1 = ST-T wave abnormality, 2 = left ventricular hypertrophy |
| `thalach` | Maximum heart rate achieved | continuous (71–202) |
| `exang` | Exercise-induced angina | 1 = yes, 0 = no |
| `oldpeak` | ST depression induced by exercise relative to rest | continuous (0.0–6.2) |
| `slope` | Slope of the peak exercise ST segment | 1 = upsloping, 2 = flat, 3 = downsloping |
| `ca` | Number of major vessels coloured by fluoroscopy | 0–3 (4 missing) |
| `thal` | Thalassemia test result | 3 = normal, 6 = fixed defect, 7 = reversible defect (2 missing) |

### Differences between the presentation and the original UCI data

| Presentation | Original UCI Cleveland data | What this project does |
|---|---|---|
| 303 records, 13 features | 303 records, 13 features | Same |
| "No missing values" | 6 missing values (`ca`, `thal`) | Keeps all 303 records and imputes inside the pipelines (section 4) |
| 165 with disease (54%) / 138 without (46%) | **139 with disease (45.9%) / 164 without (54.1%)** | Uses the real UCI labels |
| `cp` coded 0–3, `ca` 0–4 | `cp` 1–4, `ca` 0–3, `thal` 3/6/7, `slope` 1–3 | Keeps the UCI codes unchanged |
| Test set: 33 disease cases | Test set: **28 disease / 33 no disease** | Result of the stratified split of the real data |
| 80/20 split = 242 / 61 | 242 / 61 | Same |
| Slide 5: new inputs go through "the same scaling" for Random Forest | Slide 6: scaling is for Logistic Regression | Follows slide 6 (methodology): only LR is scaled |

The presentation's figures (165/138 classes, no missing values, codes starting at 0) match a widely shared Kaggle re-encoding of this dataset (`heart.csv`), not the original UCI file. In that version the target labels are reversed and the missing values appear as extra codes (`ca = 4`, `thal = 0`). This project uses the original UCI data as requested, and no values have been changed to match the slides.

**The presentation's reported metrics (accuracy 80.33% / 81.97%, recall 90.91% / 96.97%, ROC-AUC 86.90% / 90.10%, CV 84.16% / 81.52%) have *not* been reproduced.** No training or evaluation has been run. Because the data differs as described above, results from this code are expected to differ from the slides.

---

## 3. Environment setup

**Python 3.10–3.12** is recommended. The imports and data pipeline were checked on Python 3.11 with scikit-learn 1.9.1, pandas 3.1.0, numpy 2.4.6 and joblib 1.6.0.

macOS / Linux:

```bash
cd heart_disease_prediction
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Windows (PowerShell):

```powershell
cd heart_disease_prediction
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Conda:

```bash
conda create -n heart python=3.11 -y
conda activate heart
pip install -r requirements.txt
```

Dependencies: `pandas`, `numpy`, `scikit-learn` and `joblib`.

---

## 4. Preprocessing workflow

Implemented in `data_loader.py` and `preprocessing.py`, and run by `prepare_data()`:

1. **Load** `dataset/heart_disease.csv` with pandas, reading `?` as missing (NaN).
2. **Validate the schema**: all 13 features and `num` must be present, and there must be exactly 303 rows.
3. **Derive the target**: `target = 1 if num > 0 else 0`.
4. **Report missing values**: `ca` 4, `thal` 2. They are logged but not filled at this stage.
5. **Check duplicates**: exact duplicate rows are dropped. The UCI file has none.
6. **Validate data types**: every feature must be numeric, each categorical column must contain only its documented UCI codes, and the target must be binary.
7. **Separate features and target**: `X` holds the 13 attributes and `y` holds `target`.
8. **Split**: stratified 80/20 `train_test_split` with `random_state=42`. This gives 242 training records (131 no disease / 111 disease) and 61 test records (33 / 28).

### How data leakage is avoided

- **Imputation** (`SimpleImputer(strategy="most_frequent")`) and **scaling** (`StandardScaler`) are steps inside each model's scikit-learn `Pipeline`. They are fitted only on training data.
- During cross-validation, the whole pipeline is refitted inside every fold, so the validation fold never influences the imputer or scaler.
- The test set is never used for training or cross-validation. `train.py` only records its row indices so a later evaluation step can rebuild the same test set.
- Mode imputation fits `ca` and `thal` because both are categorical. They are the only columns with missing values.

---

## 5. Models and training configuration

| | Logistic Regression | Random Forest |
|---|---|---|
| Pipeline | `SimpleImputer → StandardScaler → LogisticRegression` | `SimpleImputer → RandomForestClassifier` |
| Hyperparameters | `max_iter=1000` (other settings are scikit-learn defaults) | `n_estimators=300`, `random_state=42` (other settings are defaults) |
| Feature scaling | Yes, StandardScaler | No (not needed for trees) |
| Inputs | 13 clinical attributes | the same 13 attributes |
| Training data | the shared 242-record stratified split | the same split |

| Setting | Value |
|---|---|
| Train / test | 80% / 20%, stratified, `random_state=42` |
| Cross-validation | `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` |
| CV data | training set only (242 records) |
| CV metric | accuracy |
| Final fit | each pipeline is refitted on the full training set after CV |
| Saving | `joblib.dump` of the whole fitted pipeline (preprocessing + model) |

All of these settings are in `config.py`.

The presentation doesn't say whether its CV folds were shuffled or which data CV used. This project shuffles with seed 42 and runs CV on the training set only, which keeps the test set untouched.

---

## 6. Running training manually

Run from inside the `heart_disease_prediction/` folder with the virtual environment active.

**Recommended: both models on one shared split**

```bash
python train.py
```

**Or one model at a time**

```bash
python train_logistic_regression.py
python train_random_forest.py
```

Each standalone script runs the same `prepare_data()`, so it gets the same seeded stratified split. Only `train.py` writes `training_metadata.json`.

Training takes a few seconds on a normal laptop.

### Execution flow

```
train.py
 └─ preprocessing.prepare_data()
      ├─ data_loader.load_dataset()        load CSV, validate schema, derive target
      ├─ report_missing_values()
      ├─ remove_duplicates()
      ├─ validate_data_types()
      ├─ split_features_target()
      └─ split_train_test()                stratified 80/20, seed 42
 ├─ train_logistic_regression()            5-fold CV on train set, then fit
 │    └─ save_model()                      models/logistic_regression.joblib
 ├─ train_random_forest()                  5-fold CV on train set, then fit
 │    └─ save_model()                      models/random_forest.joblib
 └─ save_metadata()                        models/training_metadata.json
```

The console logs record counts, the missing-value report, the duplicate check, split sizes, CV mean and standard deviation per model, and the paths of the saved files.

---

## 7. Expected output files

| File | Contents |
|---|---|
| `models/logistic_regression.joblib` | fitted pipeline: imputer, scaler and Logistic Regression |
| `models/random_forest.joblib` | fitted pipeline: imputer and Random Forest |
| `models/training_metadata.json` | timestamp, Python and scikit-learn versions, feature order, split settings, class counts, test-set row indices, CV fold scores, model parameters |

Each `.joblib` file contains the whole pipeline, so a later stage can load it with `joblib.load()` and pass raw 13-attribute rows (in the column order given in `config.FEATURE_COLUMNS`) with no separate preprocessing. Load models with the same scikit-learn version that saved them.

---

## 8. Troubleshooting

| Problem | Cause / fix |
|---|---|
| `FileNotFoundError: .../dataset/heart_disease.csv` | Keep the `dataset/` folder next to `config.py`, or change `DATASET_PATH` in `config.py`. |
| `ValueError: Expected 303 records` | A different file (for example the Kaggle `heart.csv`) has been substituted. Use the supplied UCI file. |
| `ValueError: Column 'cp' has unexpected codes: [0]` | The data uses 0-based codes (Kaggle variant) instead of the UCI codes. |
| `ValueError: Input X contains NaN` | Preprocessing was bypassed. Always use the supplied pipelines, which include the imputer. |
| `ConvergenceWarning` from Logistic Regression | Unlikely with scaled inputs and `max_iter=1000`. Check that the scaler step hasn't been removed. |
| `ModuleNotFoundError: sklearn` | Run `pip install -r requirements.txt` inside the active virtual environment. The package name is `scikit-learn`. |
| `ModuleNotFoundError: config` | Run the scripts by file path from the project folder (`python train.py`). |
| `pip` can't find wheels for scikit-learn or pandas | Your Python is too new. Use Python 3.10–3.12. |
| `InconsistentVersionWarning` when loading `.joblib` | The model was saved with a different scikit-learn version. Retrain, or install the version listed in `training_metadata.json`. |
| Results differ from the presentation | Expected. See section 2: the slides are based on a re-encoded copy of the dataset. |
