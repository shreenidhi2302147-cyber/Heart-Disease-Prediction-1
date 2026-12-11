"""
Main training entry point: trains both models on one shared split.

Execution flow:
    1. prepare_data()   load -> missing-value report -> duplicate check
                        -> dtype validation -> X / y -> stratified 80/20 split
    2. Logistic Regression: 5-fold stratified CV on the training set, then fit
    3. Random Forest:       5-fold stratified CV on the training set, then fit
    4. Save both pipelines with joblib, plus a JSON metadata file

The split is computed once and passed to both models, so they are trained
on exactly the same 242 records. The 61 test records are not used here.
Their indices are stored in the metadata so a separate evaluation step can
reproduce the same test set.

Usage:
    python train.py
"""

import json
import logging
import platform
from datetime import datetime, timezone

import sklearn

import config
from preprocessing import prepare_data
from train_logistic_regression import save_model as save_logistic_regression
from train_logistic_regression import train_logistic_regression
from train_random_forest import save_model as save_random_forest
from train_random_forest import train_random_forest

logger = logging.getLogger(__name__)


def save_metadata(X_train, X_test, y_train, y_test, cv_results):
    """Write the training configuration, split and CV scores to JSON."""
    metadata = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "sklearn_version": sklearn.__version__,
        "dataset": str(config.DATASET_PATH.relative_to(config.PROJECT_ROOT)),
        "features": config.FEATURE_COLUMNS,
        "target": "0 = no heart disease, 1 = heart disease (UCI num > 0)",
        "split": {
            "test_size": config.TEST_SIZE,
            "random_state": config.RANDOM_STATE,
            "stratified": True,
            "n_train": len(X_train),
            "n_test": len(X_test),
            "train_class_counts": {str(k): int(v) for k, v in y_train.value_counts().sort_index().items()},
            "test_class_counts": {str(k): int(v) for k, v in y_test.value_counts().sort_index().items()},
            "test_indices": [int(i) for i in X_test.index],
        },
        "cross_validation": {
            "folds": config.CV_FOLDS,
            "shuffle": config.CV_SHUFFLE,
            "scoring": config.CV_SCORING,
            "computed_on": "training set only",
            "results": cv_results,
        },
        "models": {
            "logistic_regression": {
                "file": config.LOGISTIC_REGRESSION_MODEL_PATH.name,
                "pipeline": "SimpleImputer -> StandardScaler -> LogisticRegression",
                "params": config.LOGISTIC_REGRESSION_PARAMS,
            },
            "random_forest": {
                "file": config.RANDOM_FOREST_MODEL_PATH.name,
                "pipeline": "SimpleImputer -> RandomForestClassifier",
                "params": config.RANDOM_FOREST_PARAMS,
            },
        },
    }
    config.TRAINING_METADATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(config.TRAINING_METADATA_PATH, "w") as f:
        json.dump(metadata, f, indent=2)
    logger.info("Saved training metadata to %s", config.TRAINING_METADATA_PATH)


def main():
    # ---- Stage 1: data preparation (one shared split for both models) ----
    X_train, X_test, y_train, y_test = prepare_data()

    # ---- Stage 2: Logistic Regression ----
    lr_pipeline, lr_cv = train_logistic_regression(X_train, y_train)
    save_logistic_regression(lr_pipeline)

    # ---- Stage 3: Random Forest ----
    rf_pipeline, rf_cv = train_random_forest(X_train, y_train)
    save_random_forest(rf_pipeline)

    # ---- Stage 4: metadata ----
    cv_results = {
        name: {"fold_scores": [round(float(s), 6) for s in scores],
               "mean": round(float(scores.mean()), 6),
               "std": round(float(scores.std()), 6)}
        for name, scores in (("logistic_regression", lr_cv), ("random_forest", rf_cv))
    }
    save_metadata(X_train, X_test, y_train, y_test, cv_results)
    logger.info("Training complete. Models saved in %s", config.MODELS_DIR)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    main()
