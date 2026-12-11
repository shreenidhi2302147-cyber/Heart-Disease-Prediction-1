"""
Model 2: Random Forest.

Pipeline:  SimpleImputer(most_frequent) -> RandomForestClassifier(n_estimators=300, random_state=42)

Following the presentation's methodology, feature scaling is used only for
Logistic Regression. Tree-based models do not depend on feature scale.
Imputation is part of the pipeline, so it is fitted on training data only.

Can be run on its own (trains and saves only this model):
    python train_random_forest.py
"""

import logging

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

import config
from preprocessing import build_imputer, prepare_data, run_cross_validation

logger = logging.getLogger(__name__)

MODEL_NAME = "Random Forest"


def build_random_forest_pipeline():
    """Return the unfitted Random Forest pipeline."""
    return Pipeline([
        ("imputer", build_imputer()),
        ("classifier", RandomForestClassifier(**config.RANDOM_FOREST_PARAMS)),
    ])


def train_random_forest(X_train, y_train):
    """
    Cross-validate, then fit the Random Forest pipeline on the full training
    set.

    Returns
    -------
    (Pipeline, numpy.ndarray)
        The fitted pipeline and the per-fold cross-validation scores.
    """
    pipeline = build_random_forest_pipeline()
    cv_scores = run_cross_validation(pipeline, X_train, y_train, MODEL_NAME)

    logger.info("Fitting %s on %d training records", MODEL_NAME, len(X_train))
    pipeline.fit(X_train, y_train)
    return pipeline, cv_scores


def save_model(pipeline, path=config.RANDOM_FOREST_MODEL_PATH):
    """Save the fitted pipeline with joblib (creates ``models/`` if needed)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, path)
    logger.info("Saved %s to %s", MODEL_NAME, path)


def main():
    X_train, _, y_train, _ = prepare_data()
    pipeline, _ = train_random_forest(X_train, y_train)
    save_model(pipeline)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    main()
