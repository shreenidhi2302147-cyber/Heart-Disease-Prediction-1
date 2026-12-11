from pathlib import Path
import json
import joblib
import pandas as pd
import streamlit as st
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from preprocessing import prepare_data
import config

st.set_page_config(page_title="Heart Disease Prediction", page_icon="❤️", layout="wide")

@st.cache_resource
def load_models():
    return {
        "Logistic Regression": joblib.load(config.LOGISTIC_REGRESSION_MODEL_PATH),
        "Random Forest": joblib.load(config.RANDOM_FOREST_MODEL_PATH),
    }

@st.cache_data
def get_evaluation_data():
    X_train, X_test, y_train, y_test = prepare_data()
    return X_test, y_test

st.title("❤️ Heart Disease Prediction Using Clinical Data")
st.caption("Machine Learning-based academic project | UCI Cleveland dataset")
st.warning("This application is for educational demonstration only. It is not a medical diagnosis or a substitute for a qualified healthcare professional.")

try:
    models = load_models()
except Exception as exc:
    st.error(f"Could not load the trained model files: {exc}")
    st.info("Make sure both .joblib files are present inside the models folder.")
    st.stop()

page = st.sidebar.radio("Navigation", ["Patient Prediction", "Model Performance", "About Project"])

if page == "Patient Prediction":
    st.subheader("Enter Clinical Details")
    st.write("Enter the 13 clinical attributes using the values recorded in the UCI Cleveland dataset.")
    with st.form("prediction_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            age = st.number_input("Age (years)", 29, 77, 45)
            sex_label = st.selectbox("Sex", ["Female", "Male"])
            cp_label = st.selectbox("Chest Pain Type", ["Typical angina (1)", "Atypical angina (2)", "Non-anginal pain (3)", "Asymptomatic (4)"])
            trestbps = st.number_input("Resting Blood Pressure (mm Hg)", 80, 220, 120)
            chol = st.number_input("Serum Cholesterol (mg/dl)", 100, 600, 200)
        with c2:
            fbs_label = st.selectbox("Fasting Blood Sugar > 120 mg/dl", ["No", "Yes"])
            restecg_label = st.selectbox("Resting ECG", ["Normal (0)", "ST-T wave abnormality (1)", "Left ventricular hypertrophy (2)"])
            thalach = st.number_input("Maximum Heart Rate Achieved", 60, 220, 150)
            exang_label = st.selectbox("Exercise-induced Angina", ["No", "Yes"])
        with c3:
            oldpeak = st.number_input("Oldpeak", 0.0, 7.0, 1.0, 0.1)
            slope_label = st.selectbox("Slope of Peak Exercise ST Segment", ["Upsloping (1)", "Flat (2)", "Downsloping (3)"])
            ca = st.selectbox("Major Vessels (ca)", [0, 1, 2, 3])
            thal_label = st.selectbox("Thalassemia", ["Normal (3)", "Fixed defect (6)", "Reversible defect (7)"])
        model_name = st.selectbox("Prediction Model", list(models.keys()), index=1)
        submitted = st.form_submit_button("Predict Heart Disease", type="primary", use_container_width=True)

    if submitted:
        row = {
            "age": age, "sex": 1 if sex_label == "Male" else 0,
            "cp": int(cp_label.split("(")[-1].rstrip(")")), "trestbps": trestbps,
            "chol": chol, "fbs": 1 if fbs_label == "Yes" else 0,
            "restecg": int(restecg_label.split("(")[-1].rstrip(")")),
            "thalach": thalach, "exang": 1 if exang_label == "Yes" else 0,
            "oldpeak": oldpeak, "slope": int(slope_label.split("(")[-1].rstrip(")")),
            "ca": ca, "thal": int(thal_label.split("(")[-1].rstrip(")")),
        }
        input_df = pd.DataFrame([row], columns=config.FEATURE_COLUMNS)
        model = models[model_name]
        prediction = int(model.predict(input_df)[0])
        probability = float(model.predict_proba(input_df)[0][1])
        st.divider()
        st.subheader("Prediction Result")
        if prediction == 1:
            st.error("Model output: Heart disease indicator detected")
        else:
            st.success("Model output: No heart disease indicator detected")
        st.metric("Model-estimated probability for positive class", f"{probability * 100:.1f}%")
        st.caption(f"Selected model: {model_name}. This probability is a model output, not an individual's clinically validated risk.")
        with st.expander("View submitted clinical values"):
            st.dataframe(input_df, use_container_width=True)

elif page == "Model Performance":
    st.subheader("Evaluation on the project's held-out test set")
    try:
        X_test, y_test = get_evaluation_data()
        rows=[]
        for name, model in models.items():
            pred=model.predict(X_test)
            prob=model.predict_proba(X_test)[:,1]
            rows.append({"Model":name,"Accuracy":accuracy_score(y_test,pred),"Precision":precision_score(y_test,pred,zero_division=0),"Recall":recall_score(y_test,pred,zero_division=0),"F1-score":f1_score(y_test,pred,zero_division=0),"ROC-AUC":roc_auc_score(y_test,prob)})
        metrics=pd.DataFrame(rows).set_index("Model")
        st.dataframe(metrics.style.format("{:.3f}"), use_container_width=True)
        chosen=st.selectbox("View confusion matrix for", list(models.keys()))
        cm=confusion_matrix(y_test, models[chosen].predict(X_test), labels=[0,1])
        st.write("Rows = actual class; columns = predicted class")
        st.dataframe(pd.DataFrame(cm,index=["Actual: No disease","Actual: Disease"],columns=["Predicted: No disease","Predicted: Disease"]),use_container_width=True)
        st.caption("Metrics are calculated from the same stratified 80/20 test split defined in preprocessing.py. They may differ from figures in presentation slides.")
    except Exception as exc:
        st.error(f"Could not evaluate models: {exc}")

else:
    st.subheader("Project Overview")
    st.markdown("""
    **Objective:** Predict the presence or absence of a heart-disease label from 13 clinical attributes using machine learning.

    **Dataset:** UCI Cleveland Heart Disease dataset (303 records; 13 input attributes).

    **Algorithms:**
    - Logistic Regression — imputation, standard scaling, and classification.
    - Random Forest — imputation and an ensemble of 300 decision trees.

    **Preprocessing:** Missing-value handling inside model pipelines, data validation, duplicate checking, and stratified 80/20 train-test split.

    **Evaluation:** Accuracy, precision, recall, F1-score, ROC-AUC, and confusion matrix.

    **Limitations:** The dataset is small and the output is an experimental classification result. It must not be used for clinical decisions.
    """)
