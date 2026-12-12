
from pathlib import Path
from io import StringIO
from datetime import datetime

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

import config
from preprocessing import prepare_data


# ---------------------------------------------------------
# PAGE SETTINGS
# ---------------------------------------------------------
st.set_page_config(
    page_title="CardioPred | Heart Disease Prediction",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------
# PREMIUM DARK NAVY DESIGN
# ---------------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #08111F;
    color: #E8EEF8;
}

[data-testid="stHeader"] {
    background: rgba(8, 17, 31, 0.95);
}

[data-testid="stSidebar"] {
    background: #0D1B2D;
    border-right: 1px solid #20334B;
}

[data-testid="stSidebar"] * {
    color: #E8EEF8 !important;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1250px;
}

h1, h2, h3 {
    color: #F4F7FC !important;
    font-weight: 700 !important;
}

p, label, span {
    color: #C5D2E3;
}

.hero {
    background: linear-gradient(120deg, #142A45, #102033 65%, #123B4A);
    border: 1px solid #29445E;
    padding: 30px;
    border-radius: 20px;
    margin-bottom: 22px;
}

.hero-tag {
    color: #65E0CF;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 2px;
}

.hero-title {
    color: #FFFFFF;
    font-size: 34px;
    font-weight: 800;
    margin: 10px 0;
}

.hero-sub {
    color: #B9C9DB;
    font-size: 15px;
}

.stat-card {
    background: #102137;
    border: 1px solid #243D58;
    border-radius: 16px;
    padding: 20px;
    min-height: 115px;
}

.stat-label {
    color: #9FB2C8;
    font-size: 13px;
}

.stat-value {
    color: #65E0CF;
    font-size: 29px;
    font-weight: 800;
    margin-top: 7px;
}

.section-card {
    background: #102137;
    border: 1px solid #243D58;
    border-radius: 16px;
    padding: 22px;
    margin: 12px 0;
}

div[data-testid="stForm"] {
    background: #102137;
    border: 1px solid #29445E;
    padding: 22px;
    border-radius: 18px;
}

.stButton > button,
.stFormSubmitButton > button {
    background: #20BFA9 !important;
    color: #071521 !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 800 !important;
    min-height: 45px;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    background: #55DCCB !important;
    color: #071521 !important;
}

[data-testid="stMetric"] {
    background: #102137;
    border: 1px solid #29445E;
    padding: 15px;
    border-radius: 13px;
}

[data-testid="stMetricValue"] {
    color: #65E0CF !important;
}

[data-testid="stDataFrame"] {
    background: #102137;
}

.stAlert {
    border-radius: 12px;
}

hr {
    border-color: #29445E;
}

.small-note {
    color: #91A6BD;
    font-size: 12px;
}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------
# HEADER / SIDEBAR
# ---------------------------------------------------------
with st.sidebar:
    st.markdown("## 🫀 CARDIOPRED")
    st.caption("MACHINE LEARNING HEALTH ANALYTICS")
    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Home",
            "Patient Prediction",
            "Model Performance",
            "About Project",
        ],
        index=0,
    )

    st.divider()
    st.markdown("**Project Information**")
    st.caption("UCI Cleveland Dataset")
    st.caption("13 Clinical Attributes")
    st.caption("2 ML Algorithms")

    st.markdown("---")
    st.caption("Final Year Academic Project")


# ---------------------------------------------------------
# LOAD TRAINED MODELS
# ---------------------------------------------------------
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
def get_test_data():
    X_train, X_test, y_train, y_test = prepare_data()
    return X_test, y_test


try:
    models = load_models()
except Exception as exc:
    st.error(f"Unable to load trained models: {exc}")
    st.info("Check that both trained .joblib files exist inside the models folder.")
    st.stop()


# ---------------------------------------------------------
# COMMON HERO
# ---------------------------------------------------------
def show_hero(title, subtitle, tag="HEART DISEASE ANALYTICS"):
    st.markdown(
        f"""
        <div class="hero">
            <div class="hero-tag">{tag}</div>
            <div class="hero-title">{title}</div>
            <div class="hero-sub">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------
# HOME PAGE
# ---------------------------------------------------------
if page == "Home":

    show_hero(
        "Heart Disease Prediction",
        "Clinical data analysis powered by Machine Learning.",
    )

    st.warning(
        "Academic demonstration only. This application is not a medical "
        "diagnosis tool and must not be used for clinical decisions."
    )

    a, b, c = st.columns(3)

    with a:
        st.markdown("""
        <div class="stat-card">
            <div class="stat-label">DATASET RECORDS</div>
            <div class="stat-value">303</div>
        </div>
        """, unsafe_allow_html=True)

    with b:
        st.markdown("""
        <div class="stat-card">
            <div class="stat-label">CLINICAL FEATURES</div>
            <div class="stat-value">13</div>
        </div>
        """, unsafe_allow_html=True)

    with c:
        st.markdown("""
        <div class="stat-card">
            <div class="stat-label">ML ALGORITHMS</div>
            <div class="stat-value">02</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("## Project Overview")

    left, right = st.columns(2)

    with left:
        st.markdown("""
        <div class="section-card">
            <h3>🩺 Patient Assessment</h3>
            <p>Enter 13 clinical attributes and generate a model prediction.</p>
            <p class="small-note">The form starts empty. Patient values are entered by the user.</p>
        </div>
        """, unsafe_allow_html=True)

    with right:
        st.markdown("""
        <div class="section-card">
            <h3>📊 Model Analytics</h3>
            <p>Compare Logistic Regression and Random Forest performance.</p>
            <p class="small-note">Explore accuracy, precision, recall, F1-score and ROC-AUC.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("## Project Workflow")

    st.markdown("""
    <div class="section-card">
        <p>01 &nbsp; Enter patient clinical details</p>
        <p>02 &nbsp; Select a trained ML algorithm</p>
        <p>03 &nbsp; Submit the prediction form</p>
        <p>04 &nbsp; View the model output and probability</p>
        <p>05 &nbsp; Download the prediction report</p>
    </div>
    """, unsafe_allow_html=True)


# ---------------------------------------------------------
# PATIENT PREDICTION PAGE
# ---------------------------------------------------------
elif page == "Patient Prediction":

    show_hero(
        "Patient Assessment",
        "Enter the patient's clinical measurements to generate a prediction.",
        "CLINICAL INPUT MODULE",
    )

    st.info(
        "All fields are initially blank. Enter the available clinical "
        "values before submitting the form."
    )

    with st.form("patient_prediction_form"):

        st.markdown("### Patient Information")

        col1, col2, col3 = st.columns(3)

        with col1:
            age = st.number_input(
                "Age (years)",
                min_value=29,
                max_value=77,
                value=None,
                placeholder="Enter age",
                step=1,
            )

            sex_label = st.selectbox(
                "Sex",
                ["Female", "Male"],
                index=None,
                placeholder="Select sex",
            )

            cp_label = st.selectbox(
                "Chest Pain Type",
                [
                    "Typical angina (1)",
                    "Atypical angina (2)",
                    "Non-anginal pain (3)",
                    "Asymptomatic (4)",
                ],
                index=None,
                placeholder="Select chest pain type",
            )

            trestbps = st.number_input(
                "Resting Blood Pressure (mm Hg)",
                min_value=80,
                max_value=220,
                value=None,
                placeholder="Enter blood pressure",
                step=1,
            )

            chol = st.number_input(
                "Serum Cholesterol (mg/dl)",
                min_value=100,
                max_value=600,
                value=None,
                placeholder="Enter cholesterol",
                step=1,
            )

        with col2:
            fbs_label = st.selectbox(
                "Fasting Blood Sugar > 120 mg/dl",
                ["No", "Yes"],
                index=None,
                placeholder="Select an option",
            )

            restecg_label = st.selectbox(
                "Resting ECG",
                [
                    "Normal (0)",
                    "ST-T wave abnormality (1)",
                    "Left ventricular hypertrophy (2)",
                ],
                index=None,
                placeholder="Select ECG result",
            )

            thalach = st.number_input(
                "Maximum Heart Rate Achieved",
                min_value=60,
                max_value=220,
                value=None,
                placeholder="Enter maximum heart rate",
                step=1,
            )

            exang_label = st.selectbox(
                "Exercise-induced Angina",
                ["No", "Yes"],
                index=None,
                placeholder="Select an option",
            )

        with col3:
            oldpeak = st.number_input(
                "Oldpeak",
                min_value=0.0,
                max_value=7.0,
                value=None,
                placeholder="Enter oldpeak",
                step=0.1,
                format="%.1f",
            )

            slope_label = st.selectbox(
                "Slope of Peak Exercise ST Segment",
                [
                    "Upsloping (1)",
                    "Flat (2)",
                    "Downsloping (3)",
                ],
                index=None,
                placeholder="Select slope",
            )

            ca = st.selectbox(
                "Major Vessels (ca)",
                [0, 1, 2, 3],
                index=None,
                placeholder="Select number of vessels",
            )

            thal_label = st.selectbox(
                "Thalassemia",
                [
                    "Normal (3)",
                    "Fixed defect (6)",
                    "Reversible defect (7)",
                ],
                index=None,
                placeholder="Select thalassemia",
            )

        st.divider()
        st.markdown("### Prediction Model")

        model_name = st.selectbox(
            "Choose Machine Learning Algorithm",
            list(models.keys()),
            index=None,
            placeholder="Select prediction model",
        )

        submitted = st.form_submit_button(
            "🔍  Generate Prediction",
            use_container_width=True,
        )

    if submitted:

        values = [
            age, sex_label, cp_label, trestbps, chol,
            fbs_label, restecg_label, thalach, exang_label,
            oldpeak, slope_label, ca, thal_label, model_name,
        ]

        if any(value is None for value in values):
            st.error("Please complete all 13 clinical fields and select a model.")
        else:

            row = {
                "age": int(age),
                "sex": 1 if sex_label == "Male" else 0,
                "cp": int(cp_label.split("(")[-1].rstrip(")")),
                "trestbps": int(trestbps),
                "chol": int(chol),
                "fbs": 1 if fbs_label == "Yes" else 0,
                "restecg": int(restecg_label.split("(")[-1].rstrip(")")),
                "thalach": int(thalach),
                "exang": 1 if exang_label == "Yes" else 0,
                "oldpeak": float(oldpeak),
                "slope": int(slope_label.split("(")[-1].rstrip(")")),
                "ca": int(ca),
                "thal": int(thal_label.split("(")[-1].rstrip(")")),
            }

            input_df = pd.DataFrame(
                [row],
                columns=config.FEATURE_COLUMNS,
            )

            model = models[model_name]
            prediction = int(model.predict(input_df)[0])

            probability = None
            if hasattr(model, "predict_proba"):
                probabilities = model.predict_proba(input_df)[0]
                classes = list(model.classes_)
                if 1 in classes:
                    probability = float(probabilities[classes.index(1)])

            st.markdown("---")
            st.markdown("## Prediction Result")

            if prediction == 1:
                st.error("Model output: Heart disease indicator detected.")
                result_text = "Heart disease indicator detected"
            else:
                st.success("Model output: No heart disease indicator detected.")
                result_text = "No heart disease indicator detected"

            result_col1, result_col2 = st.columns(2)

            with result_col1:
                st.metric("Selected Model", model_name)

            with result_col2:
                if probability is not None:
                    st.metric(
                        "Model Positive-Class Probability",
                        f"{probability * 100:.1f}%",
                    )
                else:
                    st.metric("Predicted Class", str(prediction))

            st.caption(
                "This is an experimental model output, not a clinically "
                "validated estimate of an individual's health risk."
            )

            with st.expander("View submitted clinical details"):
                st.dataframe(input_df, use_container_width=True)

            report = StringIO()
            report.write("HEART DISEASE PREDICTION REPORT\n")
            report.write("=" * 38 + "\n")
            report.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            report.write(f"Selected model: {model_name}\n")
            report.write(f"Prediction: {result_text}\n")
            if probability is not None:
                report.write(f"Positive-class probability: {probability * 100:.2f}%\n")
            report.write("\nPATIENT CLINICAL INPUTS\n")
            report.write(input_df.to_string(index=False))
            report.write(
                "\n\nEducational demonstration only. Not for clinical decisions.\n"
            )

            st.download_button(
                "⬇️ Download Prediction Report",
                data=report.getvalue(),
                file_name="heart_disease_prediction_report.txt",
                mime="text/plain",
                use_container_width=True,
            )


# ---------------------------------------------------------
# MODEL PERFORMANCE PAGE
# ---------------------------------------------------------
elif page == "Model Performance":

    show_hero(
        "Model Performance",
        "Evaluation and comparison of the trained machine learning models.",
        "MODEL ANALYTICS",
    )

    try:
        X_test, y_test = get_test_data()

        metric_rows = []

        for name, model in models.items():
            predictions = model.predict(X_test)
            probabilities = model.predict_proba(X_test)[:, 1]

            metric_rows.append({
                "Model": name,
                "Accuracy": accuracy_score(y_test, predictions),
                "Precision": precision_score(
                    y_test, predictions, zero_division=0
                ),
                "Recall": recall_score(
                    y_test, predictions, zero_division=0
                ),
                "F1-score": f1_score(
                    y_test, predictions, zero_division=0
                ),
                "ROC-AUC": roc_auc_score(y_test, probabilities),
            })

        metrics_df = pd.DataFrame(metric_rows).set_index("Model")

        st.markdown("## Performance Comparison")

        st.dataframe(
            metrics_df.style.format("{:.3f}"),
            use_container_width=True,
        )

        st.markdown("## Model Comparison Chart")

        chart_df = metrics_df[
            ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]
        ].T

        st.bar_chart(chart_df, use_container_width=True)

        st.markdown("## Confusion Matrix")

        selected_model = st.selectbox(
            "Select model",
            list(models.keys()),
        )

        cm = confusion_matrix(
            y_test,
            models[selected_model].predict(X_test),
            labels=[0, 1],
        )

        cm_df = pd.DataFrame(
            cm,
            index=["Actual: No disease", "Actual: Disease"],
            columns=["Predicted: No disease", "Predicted: Disease"],
        )

        st.dataframe(cm_df, use_container_width=True)

        st.caption(
            "Metrics are calculated using the project's stratified 80/20 "
            "held-out test set. They may differ from presentation figures."
        )

    except Exception as exc:
        st.error(f"Could not evaluate the models: {exc}")


# ---------------------------------------------------------
# ABOUT PROJECT PAGE
# ---------------------------------------------------------
elif page == "About Project":

    show_hero(
        "About Our Project",
        "An academic machine learning project using clinical attributes.",
        "PROJECT INFORMATION",
    )

    st.markdown("## Project Objective")

    st.markdown("""
    <div class="section-card">
        <p>To predict the presence or absence of a heart-disease label
        using 13 clinical attributes and Machine Learning algorithms.</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("## Dataset Information")

    a, b, c = st.columns(3)

    with a:
        st.metric("Dataset", "UCI Cleveland")

    with b:
        st.metric("Records", "303")

    with c:
        st.metric("Input Features", "13")

    st.markdown("## Machine Learning Algorithms")

    left, right = st.columns(2)

    with left:
        st.markdown("""
        <div class="section-card">
            <h3>Logistic Regression</h3>
            <p>Uses imputation and standard scaling.</p>
            <p>Serves as a classification baseline.</p>
        </div>
        """, unsafe_allow_html=True)

    with right:
        st.markdown("""
        <div class="section-card">
            <h3>Random Forest</h3>
            <p>Uses an ensemble of 300 decision trees.</p>
            <p>Combines multiple trees for classification.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("## Preprocessing")

    st.markdown("""
    <div class="section-card">
        <p>• Missing-value handling</p>
        <p>• Data validation</p>
        <p>• Duplicate checking</p>
        <p>• Feature and target separation</p>
        <p>• Stratified 80/20 train-test split</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("## Evaluation Metrics")

    st.write(
        "Accuracy • Precision • Recall • F1-score • ROC-AUC • Confusion Matrix"
    )

    st.warning(
        "This project is an academic demonstration only. It is not a "
        "medical diagnosis tool and must not be used to make healthcare decisions."
    )


# ---------------------------------------------------------
# FOOTER
# ---------------------------------------------------------
st.markdown("---")
st.markdown(
    "<p style='text-align:center;color:#8298B0;font-size:12px;'>"
    "Heart Disease Prediction Using Clinical Data | Final Year Academic Project"
    "</p>",
    unsafe_allow_html=True,
)
