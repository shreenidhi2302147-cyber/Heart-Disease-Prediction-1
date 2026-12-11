"""
Preprocessing, splitting and cross-validation set-up.

Workflow (see ``prepare_data``):
    1. Load the dataset                   -> data_loader.load_dataset
    2. Report missing values              -> report_missing_values
    3. Check and remove exact duplicates  -> remove_duplicates
    4. Validate data types and codes      -> validate_data_types
    5. Separate features and target       -> split_features_target
    6. Stratified 80/20 split (seed 42)   -> split_train_test

Avoiding data leakage:
    Missing-value imputation and feature scaling are NOT applied to the
    whole dataset here. They are returned as unfitted scikit-learn
    transformers (``build_imputer`` / ``build_scaler``) and placed inside each
    model's Pipeline, so they are fitted on training data only, and refitted
    inside every cross-validation fold.
"""

import logging

import pandas as pd
from pandas.api.types import is_numeric_dtype
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler

import config
from data_loader import load_dataset

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Data quality checks
# --------------------------------------------------------------------------- #
def report_missing_values(df):
    """
    Log the number of missing values per column and return them.

    Missing values are not filled here. They are imputed inside the model
    pipelines (fitted on training data only) to avoid leakage.
    """
    missing = df.isna().sum()
    missing = missing[missing > 0]
    if missing.empty:
        logger.info("Missing values: none")
    else:
        logger.info(
            "Missing values (imputed later inside each pipeline): %s",
            missing.to_dict(),
        )
    return missing


def remove_duplicates(df):
    """Drop exact duplicate records (features and target identical)."""
    n_duplicates = int(df.duplicated().sum())
    if n_duplicates:
        logger.warning("Removing %d exact duplicate records", n_duplicates)
        df = df.drop_duplicates().reset_index(drop=True)
    else:
        logger.info("Duplicate records: none")
    return df


def validate_data_types(df):
    """
    Check that every feature is numeric, that categorical attributes only
    contain the codes documented by UCI, and that the target is binary.

    Raises
    ------
    ValueError
        If a column has a non-numeric type or an unexpected code.
    """
    for column in config.FEATURE_COLUMNS:
        if not is_numeric_dtype(df[column]):
            raise ValueError(f"Column '{column}' is not numeric (dtype={df[column].dtype})")

    for column, allowed in config.ALLOWED_CATEGORY_VALUES.items():
        observed = set(df[column].dropna().unique())
        unexpected = observed - allowed
        if unexpected:
            raise ValueError(f"Column '{column}' has unexpected codes: {sorted(unexpected)}")

    target_values = set(df[config.TARGET_COLUMN].unique())
    if not target_values <= {0, 1}:
        raise ValueError(f"Target must be binary 0/1, found {sorted(target_values)}")

    logger.info("Data type validation passed")


# --------------------------------------------------------------------------- #
# Feature / target separation and splitting
# --------------------------------------------------------------------------- #
def split_features_target(df):
    """Return ``X`` (13 clinical features) and ``y`` (binary target)."""
    X = df[config.FEATURE_COLUMNS]
    y = df[config.TARGET_COLUMN]
    return X, y


def split_train_test(X, y):
    """
    Stratified 80/20 train-test split with ``random_state=42``.

    Stratification keeps the disease / no-disease ratio the same in both
    sets. Both models use this exact split.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=config.TEST_SIZE,
        stratify=y,
        random_state=config.RANDOM_STATE,
    )
    logger.info("Train/test split: %d / %d records (stratified)", len(X_train), len(X_test))
    return X_train, X_test, y_train, y_test


def prepare_data():
    """
    Run the complete data preparation workflow and return the shared split.

    Returns
    -------
    X_train, X_test, y_train, y_test : pandas objects
        The test set is returned so its indices can be recorded. It is not
        used for training.
    """
    df = load_dataset()
    report_missing_values(df)
    df = remove_duplicates(df)
    validate_data_types(df)
    X, y = split_features_target(df)
    return split_train_test(X, y)


# --------------------------------------------------------------------------- #
# Pipeline building blocks (unfitted, so they are fitted on training data only)
# --------------------------------------------------------------------------- #
def build_imputer():
    """Most-frequent imputer for the missing ``ca`` / ``thal`` values."""
    return SimpleImputer(strategy=config.IMPUTATION_STRATEGY)


def build_scaler():
    """StandardScaler (zero mean, unit variance), used by Logistic Regression."""
    return StandardScaler()


# --------------------------------------------------------------------------- #
# Cross-validation
# --------------------------------------------------------------------------- #
def get_cv_splitter():
    """5-fold stratified K-fold with shuffling (seed 42)."""
    return StratifiedKFold(
        n_splits=config.CV_FOLDS,
        shuffle=config.CV_SHUFFLE,
        random_state=config.RANDOM_STATE,
    )


def run_cross_validation(pipeline, X_train, y_train, model_name):
    """
    5-fold stratified cross-validation on the training set.

    The whole pipeline (imputer, scaler if present, classifier) is cloned
    and refitted in every fold, so no information from the validation fold
    leaks into preprocessing. The test set is never used.

    Returns
    -------
    numpy.ndarray
        One score per fold (metric = ``config.CV_SCORING``).
    """
    scores = cross_val_score(
        pipeline, X_train, y_train,
        cv=get_cv_splitter(),
        scoring=config.CV_SCORING,
    )
    logger.info(
        "%s %d-fold CV %s: mean=%.4f std=%.4f",
        model_name, config.CV_FOLDS, config.CV_SCORING, scores.mean(), scores.std(),
    )
    return scores
