"""
Model Evaluation - Heart Disease Prediction
Evaluates Logistic Regression and Random Forest.
"""

import joblib

import config
from preprocessing import prepare_data

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score
)


def evaluate_model(model, X_test, y_test, model_name):

    print("\n" + "=" * 55)
    print(f" {model_name} MODEL EVALUATION")
    print("=" * 55)

    # Predict test data
    y_pred = model.predict(X_test)

    # Get prediction probabilities
    y_probability = model.predict_proba(X_test)[:, 1]

    # Calculate performance metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    roc_auc = roc_auc_score(y_test, y_probability)

    print(f"\nAccuracy  : {accuracy * 100:.2f}%")
    print(f"Precision : {precision * 100:.2f}%")
    print(f"Recall    : {recall * 100:.2f}%")
    print(f"F1-Score  : {f1 * 100:.2f}%")
    print(f"ROC-AUC   : {roc_auc:.4f}")

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

    print("\nConfusion Matrix:")
    print(cm)

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["No Disease", "Heart Disease"],
        zero_division=0
    ))


def main():

    print("\nHEART DISEASE PREDICTION")
    print("MODEL EVALUATION STARTED")

    # Prepare the same train-test split
    X_train, X_test, y_train, y_test = prepare_data()

    print(f"\nTesting Records: {len(X_test)}")

    # Load trained models
    logistic_model = joblib.load(
        config.LOGISTIC_REGRESSION_MODEL_PATH
    )

    random_forest_model = joblib.load(
        config.RANDOM_FOREST_MODEL_PATH
    )

    # Evaluate Logistic Regression
    evaluate_model(
        logistic_model,
        X_test,
        y_test,
        "Logistic Regression"
    )

    # Evaluate Random Forest
    evaluate_model(
        random_forest_model,
        X_test,
        y_test,
        "Random Forest"
    )

    print("\n" + "=" * 55)
    print("MODEL EVALUATION COMPLETED SUCCESSFULLY")
    print("=" * 55)


if __name__ == "__main__":
    main()
