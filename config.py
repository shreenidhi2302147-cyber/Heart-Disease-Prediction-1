"""
Central configuration for the Heart Disease Prediction training pipeline.

Every path, column name and hyperparameter used by the training code is
defined here, so the experiment can be reproduced or adjusted from a single
place. All paths are resolved relative to this file, so the project works
from any working directory and on any machine after extraction.

Settings follow the project presentation ("Heart Disease Prediction Using
Clinical Data"):
    * UCI Cleveland Heart Disease dataset, 303 records, 13 clinical features
    * Stratified 80/20 train-test split, random_state = 42
    * Logistic Regression (max_iter = 1000) on standardised features
    * Random Forest (300 trees, random_state = 42)
    * 5-fold stratified cross-validation
"""

from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_PATH = PROJECT_ROOT / "dataset" / "heart_disease.csv"
MODELS_DIR = PROJECT_ROOT / "models"  # created when training runs

LOGISTIC_REGRESSION_MODEL_PATH = MODELS_DIR / "logistic_regression.joblib"
RANDOM_FOREST_MODEL_PATH = MODELS_DIR / "random_forest.joblib"
TRAINING_METADATA_PATH = MODELS_DIR / "training_metadata.json"

# --------------------------------------------------------------------------- #
# Dataset schema (UCI "processed.cleveland.data", header added)
# --------------------------------------------------------------------------- #
# The 13 clinical input attributes, in the order used by the models.
FEATURE_COLUMNS = [
    "age",       # age in years
    "sex",       # 1 = male, 0 = female
    "cp",        # chest pain type (1-4)
    "trestbps",  # resting blood pressure (mm Hg)
    "chol",      # serum cholesterol (mg/dl)
    "fbs",       # fasting blood sugar > 120 mg/dl (1 = true, 0 = false)
    "restecg",   # resting ECG result (0-2)
    "thalach",   # maximum heart rate achieved
    "exang",     # exercise-induced angina (1 = yes, 0 = no)
    "oldpeak",   # ST depression induced by exercise relative to rest
    "slope",     # slope of the peak exercise ST segment (1-3)
    "ca",        # number of major vessels coloured by fluoroscopy (0-3)
    "thal",      # thalassemia: 3 = normal, 6 = fixed defect, 7 = reversible defect
]

# Original UCI diagnosis column: 0 = no disease, 1-4 = disease present.
RAW_TARGET_COLUMN = "num"
# Binary target derived at load time: 0 = no heart disease, 1 = heart disease.
TARGET_COLUMN = "target"

# Token used for missing values in the UCI file.
MISSING_VALUE_TOKEN = "?"

# Expected size of the Cleveland dataset (used for integrity validation).
EXPECTED_ROW_COUNT = 303

# Valid codes for the categorical attributes, taken from the UCI
# documentation (dataset/heart-disease.names). Used for data type validation.
ALLOWED_CATEGORY_VALUES = {
    "sex": {0, 1},
    "cp": {1, 2, 3, 4},
    "fbs": {0, 1},
    "restecg": {0, 1, 2},
    "exang": {0, 1},
    "slope": {1, 2, 3},
    "ca": {0, 1, 2, 3},
    "thal": {3, 6, 7},
}

# --------------------------------------------------------------------------- #
# Train-test split
# --------------------------------------------------------------------------- #
TEST_SIZE = 0.20      # 80% train / 20% test -> 242 / 61 records
RANDOM_STATE = 42     # shared seed for the split, CV shuffling and Random Forest

# --------------------------------------------------------------------------- #
# Missing-value handling
# --------------------------------------------------------------------------- #
# Only the categorical attributes "ca" and "thal" contain missing values, so
# the most frequent value (mode) is used. The imputer is part of each model
# pipeline and is fitted on training data only.
IMPUTATION_STRATEGY = "most_frequent"

# --------------------------------------------------------------------------- #
# Model hyperparameters
# --------------------------------------------------------------------------- #
LOGISTIC_REGRESSION_PARAMS = {
    "max_iter": 1000,
}

RANDOM_FOREST_PARAMS = {
    "n_estimators": 300,
    "random_state": RANDOM_STATE,
}

# --------------------------------------------------------------------------- #
# Cross-validation
# --------------------------------------------------------------------------- #
CV_FOLDS = 5
CV_SHUFFLE = True
CV_SCORING = "accuracy"
