"""
Model 1: Logistic Regression.

Pipeline:  SimpleImputer(most_frequent) -> StandardScaler -> LogisticRegression(max_iter=1000)

All preprocessing is part of the pipeline, so the imputer and scaler are
fitted on training data only, and the saved model can be applied to raw
13-attribute inputs.

Can be run on its own (trains and saves only this model):
    python train_logistic_regression.py
"""

import logging

import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

import config
from preprocessing import build_imputer, build_scaler, prepare_data, run_cross_validation

logger = logging.getLogger(__name__)

MODEL_NAME = "Logistic Regression"


def build_logistic_regression_pipeline():
    """Return the unfitted Logistic Regression pipeline."""
    return Pipeline([
        ("imputer", build_imputer()),
        ("scaler", build_scaler()),
        ("classifier", LogisticRegression(**config.LOGISTIC_REGRESSION_PARAMS)),
    ])


def train_logistic_regression(X_train, y_train):
    """
    Cross-validate, then fit the Logistic Regression pipeline on the full
    training set.

    Returns
    -------
    (Pipeline, numpy.ndarray)
        The fitted pipeline and the per-fold cross-validation scores.
    """
    pipeline = build_logistic_regression_pipeline()
    cv_scores = run_cross_validation(pipeline, X_train, y_train, MODEL_NAME)

    logger.info("Fitting %s on %d training records", MODEL_NAME, len(X_train))
    pipeline.fit(X_train, y_train)
    return pipeline, cv_scores


def save_model(pipeline, path=config.LOGISTIC_REGRESSION_MODEL_PATH):
    """Save the fitted pipeline with joblib (creates ``models/`` if needed)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, path)
    logger.info("Saved %s to %s", MODEL_NAME, path)


def main():
    X_train, _, y_train, _ = prepare_data()
    pipeline, _ = train_logistic_regression(X_train, y_train)
    save_model(pipeline)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    main()
