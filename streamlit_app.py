
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

import config
from preprocessing import prepare_data


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="CARDIOPRED",
    page_icon="🫀",
    layout="wide"
)


# --------------------------------------------------
# CUSTOM DESIGN
# --------------------------------------------------

st.markdown("""
<style>
.stApp {
    background-color: #f5f7fb;
}
.main-title {
    color: #17365d;
    font-size: 38px;
    font-weight: bold;
}
.subtitle {
    color: #64748b;
    font-size: 16px;
}
div.stButton > button {
    background-color: #17365d;
    color: white;
    border-radius: 8px;
    height: 45px;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# LOAD MACHINE LEARNING MODELS
# --------------------------------------------------

@st.cache_resource
def load_models():
    return {
        "Logistic Regression": joblib.load(
            config.LOGISTIC_REGRESSION_MODEL_PATH
        ),
        "Random Forest": joblib.load(
            config.RANDOM_FOREST_MODEL_PATH
        )
    }


@st.cache_data
def get_test_data():
    X_train, X_test, y_train, y_test = prepare_data()
    return X_test, y_test


try:
    models = load_models()
except Exception as e:
    st.error(f"Model loading error: {e}")
    st.stop()


# --------------------------------------------------
# SESSION STATE INITIALIZATION
# --------------------------------------------------

defaults = {
    "page": "Home",
    "assessment_step": 1,
    "saved_age": 45,
    "saved_sex": "Male",
    "saved_cp": "Typical angina (1)",
    "saved_trestbps": 120,
    "saved_chol": 200,
    "saved_fbs": "No",
    "saved_restecg": "Normal (0)",
    "saved_thalach": 150,
    "saved_exang": "No",
    "prediction_result": None
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

st.sidebar.title("🫀 CARDIOPRED")
st.sidebar.caption("CLINICAL DATA ANALYTICS")

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Patient Assessment",
        "Model Analytics",
        "About Project"
    ]
)


# --------------------------------------------------
# HOME PAGE
# --------------------------------------------------

if page == "Home":

    st.markdown(
        '<p class="main-title">🫀 CARDIOPRED</p>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<p class="subtitle">Heart Disease Prediction Using Clinical Data</p>',
        unsafe_allow_html=True
    )

    st.divider()

    st.subheader("Welcome to CARDIOPRED")

    st.write("""
    CARDIOPRED is a machine learning-based application
    designed to analyse clinical patient information and
    predict the presence or absence of heart disease.
    """)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Dataset", "UCI Cleveland")

    with col2:
        st.metric("Clinical Attributes", "13")

    with col3:
        st.metric("ML Algorithms", "2")

    st.divider()

    st.subheader("Project Features")

    st.markdown("""
    - Patient Clinical Assessment
    - Heart Disease Prediction
    - Logistic Regression Algorithm
    - Random Forest Algorithm
    - Model Performance Analysis
    - Confusion Matrix Visualization
    """)

    if st.button("Start Patient Assessment"):
        st.session_state.assessment_step = 1
        st.session_state.prediction_result = None
        st.rerun()


# --------------------------------------------------
# PATIENT ASSESSMENT PAGE
# --------------------------------------------------

elif page == "Patient Assessment":

    st.title("Patient Assessment")

    st.write(
        "Enter the clinical details to predict heart disease."
    )

    step = st.session_state.assessment_step

    st.progress(step / 3)

    st.caption(f"STEP {step} OF 3")

    # ==============================================
    # STEP 1 - BASIC INFORMATION
    # ==============================================

    if step == 1:

        st.subheader("Step 1 – Basic Information")

        with st.form("step1_form"):

            age = st.number_input(
                "Age",
                min_value=29,
                max_value=77,
                value=int(st.session_state.saved_age)
            )

            sex = st.selectbox(
                "Sex",
                ["Male", "Female"],
                index=["Male", "Female"].index(
                    st.session_state.saved_sex
                )
            )

            cp = st.selectbox(
                "Chest Pain Type",
                [
                    "Typical angina (1)",
                    "Atypical angina (2)",
                    "Non-anginal pain (3)",
                    "Asymptomatic (4)"
                ],
                index=[
                    "Typical angina (1)",
                    "Atypical angina (2)",
                    "Non-anginal pain (3)",
                    "Asymptomatic (4)"
                ].index(st.session_state.saved_cp)
            )

            next_step = st.form_submit_button(
                "Next Step →",
                use_container_width=True
            )

        if next_step:

            st.session_state.saved_age = age
            st.session_state.saved_sex = sex
            st.session_state.saved_cp = cp

            st.session_state.assessment_step = 2
            st.rerun()

    # ==============================================
    # STEP 2 - CLINICAL MEASUREMENTS
    # ==============================================

    elif step == 2:

        st.subheader("Step 2 – Clinical Measurements")

        with st.form("step2_form"):

            trestbps = st.number_input(
                "Resting Blood Pressure (mm Hg)",
                min_value=80,
                max_value=220,
                value=int(st.session_state.saved_trestbps)
            )

            chol = st.number_input(
                "Serum Cholesterol (mg/dl)",
                min_value=100,
                max_value=600,
                value=int(st.session_state.saved_chol)
            )

            fbs = st.selectbox(
                "Fasting Blood Sugar > 120 mg/dl",
                ["No", "Yes"],
                index=["No", "Yes"].index(
                    st.session_state.saved_fbs
                )
            )

            restecg = st.selectbox(
                "Resting ECG",
                [
                    "Normal (0)",
                    "ST-T wave abnormality (1)",
                    "Left ventricular hypertrophy (2)"
                ],
                index=[
                    "Normal (0)",
                    "ST-T wave abnormality (1)",
                    "Left ventricular hypertrophy (2)"
                ].index(st.session_state.saved_restecg)
            )

            thalach = st.number_input(
                "Maximum Heart Rate Achieved",
                min_value=60,
                max_value=220,
                value=int(st.session_state.saved_thalach)
            )

            exang = st.selectbox(
                "Exercise-induced Angina",
                ["No", "Yes"],
                index=["No", "Yes"].index(
                    st.session_state.saved_exang
                )
            )

            col1, col2 = st.columns(2)

            with col1:
                previous = st.form_submit_button(
                    "← Previous"
                )

            with col2:
                next_step = st.form_submit_button(
                    "Next Step →"
                )

        if previous:

            st.session_state.assessment_step = 1
            st.rerun()

        if next_step:

            st.session_state.saved_trestbps = trestbps
            st.session_state.saved_chol = chol
            st.session_state.saved_fbs = fbs
            st.session_state.saved_restecg = restecg
            st.session_state.saved_thalach = thalach
            st.session_state.saved_exang = exang

            st.session_state.assessment_step = 3
            st.rerun()

    # ==============================================
    # STEP 3 - ADDITIONAL MEASUREMENTS
    # ==============================================

    elif step == 3:

        st.subheader("Step 3 – Additional Measurements")

        with st.form("step3_form"):

            oldpeak = st.number_input(
                "Oldpeak",
                min_value=0.0,
                max_value=7.0,
                value=1.0,
                step=0.1
            )

            slope = st.selectbox(
                "Slope of Peak Exercise ST Segment",
                [
                    "Upsloping (1)",
                    "Flat (2)",
                    "Downsloping (3)"
                ]
            )

            ca = st.selectbox(
                "Number of Major Vessels (ca)",
                [0, 1, 2, 3]
            )

            thal = st.selectbox(
                "Thalassemia",
                [
                    "Normal (3)",
                    "Fixed defect (6)",
                    "Reversible defect (7)"
                ]
            )

            model_name = st.selectbox(
                "Select Prediction Model",
                list(models.keys()),
                index=1
            )

            col1, col2 = st.columns(2)

            with col1:
                previous = st.form_submit_button(
                    "← Previous"
                )

            with col2:
                predict = st.form_submit_button(
                    "Predict Heart Disease"
                )

        if previous:

            st.session_state.assessment_step = 2
            st.rerun()

        if predict:

            try:

                # IMPORTANT:
                # Use saved values from previous steps.
                # Do not use temporary widget values.

                row = {
                    "age": int(st.session_state.saved_age),

                    "sex": (
                        1 if st.session_state.saved_sex == "Male"
                        else 0
                    ),

                    "cp": int(
                        st.session_state.saved_cp.split("(")[-1]
                        .rstrip(")")
                    ),

                    "trestbps": int(
                        st.session_state.saved_trestbps
                    ),

                    "chol": int(
                        st.session_state.saved_chol
                    ),

                    "fbs": (
                        1 if st.session_state.saved_fbs == "Yes"
                        else 0
                    ),

                    "restecg": int(
                        st.session_state.saved_restecg.split("(")[-1]
                        .rstrip(")")
                    ),

                    "thalach": int(
                        st.session_state.saved_thalach
                    ),

                    "exang": (
                        1 if st.session_state.saved_exang == "Yes"
                        else 0
                    ),

                    "oldpeak": float(oldpeak),

                    "slope": int(
                        slope.split("(")[-1].rstrip(")")
                    ),

                    "ca": int(ca),

                    "thal": int(
                        thal.split("(")[-1].rstrip(")")
                    )
                }

                input_df = pd.DataFrame(
                    [row],
                    columns=config.FEATURE_COLUMNS
                )

                model = models[model_name]

                prediction = int(
                    model.predict(input_df)[0]
                )

                probability = float(
                    model.predict_proba(input_df)[0][1]
                )

                st.session_state.prediction_result = {
                    "prediction": prediction,
                    "probability": probability,
                    "model": model_name,
                    "input": input_df
                }

                st.success("Prediction completed successfully!")

            except Exception as e:

                st.error(f"Prediction Error: {e}")

        # ==========================================
        # DISPLAY PREDICTION RESULT
        # ==========================================

        result = st.session_state.prediction_result

        if result is not None:

            st.divider()

            st.subheader("Heart Disease Prediction Result")

            if result["prediction"] == 1:

                st.error(
                    "Heart Disease Indicator Detected"
                )

            else:

                st.success(
                    "No Heart Disease Indicator Detected"
                )

            st.metric(
                "Model Estimated Positive-Class Probability",
                f"{result['probability'] * 100:.2f}%"
            )

            st.write(
                f"Selected Algorithm: {result['model']}"
            )

            with st.expander("View Patient Clinical Details"):

                st.dataframe(
                    result["input"],
                    use_container_width=True
                )

            st.caption(
                "This is an academic prediction result, "
                "not a medical diagnosis."
            )

            if st.button("Start New Assessment"):

                st.session_state.assessment_step = 1
                st.session_state.prediction_result = None
                st.rerun()


# --------------------------------------------------
# MODEL ANALYTICS PAGE
# --------------------------------------------------

elif page == "Model Analytics":

    st.title("Model Analytics")

    st.write(
        "Performance comparison of the two machine learning algorithms."
    )

    try:

        X_test, y_test = get_test_data()

        results = []

        for name, model in models.items():

            prediction = model.predict(X_test)

            probability = model.predict_proba(X_test)[:, 1]

            results.append({

                "Model": name,

                "Accuracy": accuracy_score(
                    y_test, prediction
                ),

                "Precision": precision_score(
                    y_test, prediction,
                    zero_division=0
                ),

                "Recall": recall_score(
                    y_test, prediction,
                    zero_division=0
                ),

                "F1 Score": f1_score(
                    y_test, prediction,
                    zero_division=0
                ),

                "ROC-AUC": roc_auc_score(
                    y_test, probability
                )

            })

        metrics = pd.DataFrame(results)

        st.subheader("Algorithm Performance")

        st.dataframe(
            metrics.set_index("Model").style.format("{:.3f}"),
            use_container_width=True
        )

        st.subheader("Accuracy Comparison")

        accuracy_data = metrics.set_index("Model")[
            ["Accuracy"]
        ]

        st.bar_chart(accuracy_data)

        st.subheader("Confusion Matrix")

        selected = st.selectbox(
            "Select Algorithm",
            list(models.keys())
        )

        cm = confusion_matrix(
            y_test,
            models[selected].predict(X_test),
            labels=[0, 1]
        )

        cm_df = pd.DataFrame(
            cm,
            index=["Actual No Disease", "Actual Disease"],
            columns=["Predicted No Disease", "Predicted Disease"]
        )

        st.dataframe(
            cm_df,
            use_container_width=True
        )

    except Exception as e:

        st.error(f"Analytics Error: {e}")


# --------------------------------------------------
# ABOUT PROJECT PAGE
# --------------------------------------------------

elif page == "About Project":

    st.title("About CARDIOPRED")

    st.subheader("Project Details")

    st.write("""
    **Project Title:**
    Heart Disease Prediction Using Clinical Data

    **Domain:** Machine Learning

    **Dataset:** UCI Cleveland Heart Disease Dataset

    **Dataset Records:** 303

    **Clinical Attributes:** 13

    **Target:** Heart Disease / No Heart Disease
    """)

    st.divider()

    st.subheader("Machine Learning Algorithms")

    st.markdown("""
    1. Logistic Regression
    2. Random Forest Classifier
    """)

    st.subheader("Technologies Used")

    st.markdown("""
    - Python
    - Pandas
    - NumPy
    - Scikit-learn
    - Streamlit
    - Joblib
    - Matplotlib
    """)

    st.subheader("Project Workflow")

    st.info("""
    Clinical Data Input
          ↓
    Data Preprocessing
          ↓
    Machine Learning Models
          ↓
    Model Prediction
          ↓
    Performance Evaluation
          ↓
    Heart Disease Prediction
    """)

    st.warning(
        "CARDIOPRED is an academic project. "
        "It is not a replacement for professional medical advice."
    )
