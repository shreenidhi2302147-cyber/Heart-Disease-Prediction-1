
from pathlib import Path
import json
import joblib
import pandas as pd
import streamlit as st

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)

from preprocessing import prepare_data
import config


# -------------------------------------------------
# PAGE CONFIGURATION
# -------------------------------------------------
st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="wide"
)


# -------------------------------------------------
# CUSTOM DESIGN
# -------------------------------------------------
st.markdown("""
<style>
    .main {
        background-color: #f7f9fc;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    .hero {
        background: linear-gradient(120deg, #102a43, #176b87);
        padding: 30px;
        border-radius: 18px;
        color: white;
        margin-bottom: 22px;
    }

    .hero h1 {
        color: white;
        font-size: 34px;
    }

    .hero p {
        color: #e5f4f8;
        font-size: 16px;
    }

    .section-title {
        color: #176b87;
        font-size: 23px;
        font-weight: bold;
    }

    div[data-testid="stMetric"] {
        background-color: white;
        border: 1px solid #e2e8f0;
        padding: 16px;
        border-radius: 12px;
    }

    .note {
        background-color: #fff7e6;
        padding: 14px;
        border-radius: 10px;
        color: #76520e;
        border-left: 5px solid #e5a000;
    }
</style>
""", unsafe_allow_html=True)


# -------------------------------------------------
# LOAD TRAINED MODELS
# -------------------------------------------------
@st.cache_resource
def load_models():
    return {
        "Logistic Regression": joblib.load(
            config.LOGISTIC_REGRESSION_MODEL_PATH
        ),
        "Random Forest": joblib.load(
            config.RANDOM_FOREST_MODEL_PATH
        ),
    }


@st.cache_data
def get_evaluation_data():
    X_train, X_test, y_train, y_test = prepare_data()
    return X_test, y_test


try:
    models = load_models()
except Exception as exc:
    st.error(f"Could not load the trained model files: {exc}")
    st.info("Check that both model files are inside the models folder.")
    st.stop()


# -------------------------------------------------
# HEADER
# -------------------------------------------------
st.markdown("""
<div class="hero">
    <h1>❤️ Heart Disease Prediction</h1>
    <p>Machine Learning Based Clinical Data Analysis</p>
    <p>Academic Project | UCI Cleveland Heart Disease Dataset</p>
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div class="note">
<strong>Educational purpose only:</strong>
This application provides experimental machine-learning predictions.
It is not a medical diagnosis and must not be used for clinical decisions.
</div>
""", unsafe_allow_html=True)


# -------------------------------------------------
# NAVIGATION
# -------------------------------------------------
page = st.sidebar.radio(
    "📌 Navigation",
    [
        "🏠 Home",
        "🩺 Patient Prediction",
        "📊 Model Performance",
        "ℹ️ About Project",
    ]
)


# -------------------------------------------------
# HOME PAGE
# -------------------------------------------------
if page == "🏠 Home":

    st.markdown(
        '<p class="section-title">Welcome to our project</p>',
        unsafe_allow_html=True
    )

    st.write(
        "This project uses Machine Learning algorithms to "
        "classify heart disease labels from 13 clinical attributes."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Dataset Records", "303")

    with col2:
        st.metric("Clinical Features", "13")

    with col3:
        st.metric("ML Algorithms", "2")

    st.subheader("Project Workflow")

    st.write("""
    1. Enter the patient's 13 clinical attributes.
    2. Select a Machine Learning model.
    3. Submit the clinical details.
    4. View the model's predicted class and probability.
    5. Explore model evaluation results.
    """)

    st.info(
        "Use the Patient Prediction page to try the prediction form."
    )


# -------------------------------------------------
# PATIENT PREDICTION PAGE
# -------------------------------------------------
elif page == "🩺 Patient Prediction":

    st.markdown(
        '<p class="section-title">Enter Clinical Details</p>',
        unsafe_allow_html=True
    )

    st.write(
        "Enter all 13 attributes using the UCI Cleveland dataset codes."
    )

    with st.form("prediction_form"):

        c1, c2, c3 = st.columns(3)

        with c1:
            st.subheader("Patient Details")

            age = st.number_input(
                "Age (years)", 29, 77, 45
            )

            sex_label = st.selectbox(
                "Sex", ["Female", "Male"]
            )

            cp_label = st.selectbox(
                "Chest Pain Type",
                [
                    "Typical angina (1)",
                    "Atypical angina (2)",
                    "Non-anginal pain (3)",
                    "Asymptomatic (4)",
                ]
            )

            trestbps = st.number_input(
                "Resting Blood Pressure (mm Hg)",
                80, 220, 120
            )

            chol = st.number_input(
                "Serum Cholesterol (mg/dl)",
                100, 600, 200
            )

        with c2:
            st.subheader("Clinical Measurements")

            fbs_label = st.selectbox(
                "Fasting Blood Sugar > 120 mg/dl",
                ["No", "Yes"]
            )

            restecg_label = st.selectbox(
                "Resting ECG",
                [
                    "Normal (0)",
                    "ST-T wave abnormality (1)",
                    "Left ventricular hypertrophy (2)",
                ]
            )

            thalach = st.number_input(
                "Maximum Heart Rate Achieved",
                60, 220, 150
            )

            exang_label = st.selectbox(
                "Exercise-induced Angina",
                ["No", "Yes"]
            )

        with c3:
            st.subheader("Additional Measurements")

            oldpeak = st.number_input(
                "Oldpeak",
                0.0, 7.0, 1.0, 0.1
            )

            slope_label = st.selectbox(
                "Slope of Peak Exercise ST Segment",
                [
                    "Upsloping (1)",
                    "Flat (2)",
                    "Downsloping (3)",
                ]
            )

            ca = st.selectbox(
                "Major Vessels (ca)",
                [0, 1, 2, 3]
            )

            thal_label = st.selectbox(
                "Thalassemia",
                [
                    "Normal (3)",
                    "Fixed defect (6)",
                    "Reversible defect (7)",
                ]
            )

        st.divider()

        model_name = st.selectbox(
            "Select Prediction Model",
            list(models.keys()),
            index=1
        )

        submitted = st.form_submit_button(
            "🔍 Predict Heart Disease",
            type="primary",
            use_container_width=True
        )

    if submitted:

        row = {
            "age": age,
            "sex": 1 if sex_label == "Male" else 0,
            "cp": int(cp_label.split("(")[-1].rstrip(")")),
            "trestbps": trestbps,
            "chol": chol,
            "fbs": 1 if fbs_label == "Yes" else 0,
            "restecg": int(
                restecg_label.split("(")[-1].rstrip(")")
            ),
            "thalach": thalach,
            "exang": 1 if exang_label == "Yes" else 0,
            "oldpeak": oldpeak,
            "slope": int(
                slope_label.split("(")[-1].rstrip(")")
            ),
            "ca": ca,
            "thal": int(
                thal_label.split("(")[-1].rstrip(")")
            ),
        }

        input_df = pd.DataFrame(
            [row],
            columns=config.FEATURE_COLUMNS
        )

        model = models[model_name]

        prediction = int(model.predict(input_df)[0])

        probability = float(
            model.predict_proba(input_df)[0][1]
        )

        st.divider()
        st.subheader("🎯 Prediction Result")

        if prediction == 1:
            st.error(
                "Model output: Heart disease indicator detected"
            )
        else:
            st.success(
                "Model output: No heart disease indicator detected"
            )

        col1, col2 = st.columns(2)

        with col1:
            st.metric("Selected Model", model_name)

        with col2:
            st.metric(
                "Positive Class Probability",
                f"{probability * 100:.1f}%"
            )

        st.progress(probability)

        st.caption(
            "This probability is a model output, not a clinically "
            "validated estimate of an individual's risk."
        )

        with st.expander("View Submitted Clinical Details"):
            st.dataframe(
                input_df,
                use_container_width=True
            )


# -------------------------------------------------
# MODEL PERFORMANCE PAGE
# -------------------------------------------------
elif page == "📊 Model Performance":

    st.markdown(
        '<p class="section-title">Model Performance Analysis</p>',
        unsafe_allow_html=True
    )

    try:
        X_test, y_test = get_evaluation_data()

        rows = []

        for name, model in models.items():

            pred = model.predict(X_test)
            prob = model.predict_proba(X_test)[:, 1]

            rows.append({
                "Model": name,
                "Accuracy": accuracy_score(y_test, pred),
                "Precision": precision_score(
                    y_test, pred, zero_division=0
                ),
                "Recall": recall_score(
                    y_test, pred, zero_division=0
                ),
                "F1-score": f1_score(
                    y_test, pred, zero_division=0
                ),
                "ROC-AUC": roc_auc_score(y_test, prob),
            })

        metrics = pd.DataFrame(rows).set_index("Model")

        st.subheader("📋 Performance Comparison")

        st.dataframe(
            metrics.style.format("{:.3f}"),
            use_container_width=True
        )

        st.subheader("📈 Model Comparison Chart")

        st.bar_chart(
            metrics[
                ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]
            ]
        )

        st.subheader("Confusion Matrix")

        chosen = st.selectbox(
            "Select Model",
            list(models.keys())
        )

        cm = confusion_matrix(
            y_test,
            models[chosen].predict(X_test),
            labels=[0, 1]
        )

        cm_df = pd.DataFrame(
            cm,
            index=["Actual: No Disease", "Actual: Disease"],
            columns=["Predicted: No Disease", "Predicted: Disease"]
        )

        st.dataframe(
            cm_df,
            use_container_width=True
        )

        st.caption(
            "Metrics are calculated using the project's held-out "
            "stratified 80/20 test set. Results may differ from "
            "presentation figures."
        )

    except Exception as exc:
        st.error(f"Could not evaluate models: {exc}")


# -------------------------------------------------
# ABOUT PROJECT PAGE
# -------------------------------------------------
else:

    st.markdown(
        '<p class="section-title">About Our Project</p>',
        unsafe_allow_html=True
    )

    st.subheader("Project Objective")

    st.write(
        "To predict the presence or absence of a heart-disease "
        "label using 13 clinical attributes and Machine Learning."
    )

    st.subheader("Dataset Information")

    st.write("""
    - Dataset: UCI Cleveland Heart Disease Dataset
    - Total records: 303
    - Input attributes: 13
    - Target: Binary classification
    """)

    st.subheader("Machine Learning Algorithms")

    st.write("""
    **1. Logistic Regression**
    - Uses imputation and standard scaling.
    - Acts as an interpretable classification baseline.

    **2. Random Forest**
    - Uses imputation.
    - Uses an ensemble of 300 decision trees.
    """)

    st.subheader("Preprocessing")

    st.write("""
    - Missing-value handling
    - Data validation
    - Duplicate checking
    - Feature and target separation
    - Stratified 80/20 train-test split
    """)

    st.subheader("Evaluation Metrics")

    st.write("""
    - Accuracy
    - Precision
    - Recall
    - F1-score
    - ROC-AUC
    - Confusion Matrix
    """)

    st.warning(
        "This is an academic machine-learning demonstration. "
        "It is not a medical diagnosis tool and must not be used "
        "to make healthcare decisions."
    )


# -------------------------------------------------
# FOOTER
# -------------------------------------------------
st.divider()

st.caption(
    "Heart Disease Prediction Using Clinical Data | "
    "Final Year Academic Project"
)
