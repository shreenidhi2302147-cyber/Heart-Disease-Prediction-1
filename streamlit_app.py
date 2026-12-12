import streamlit as st
import pandas as pd
import joblib
import config
import textwrap

from io import StringIO
from datetime import datetime
from preprocessing import prepare_data
from database import (
    create_tables,
    login_user,
    register_user,
    create_admin_user,
    admin_exists,
    create_doctor_user
)

import sqlite3
import hashlib
import os

DB_NAME = "cardiopred.db"


def get_connection():
    return sqlite3.connect(DB_NAME, check_same_thread=False)


def hash_password(password):
    salt = os.urandom(16)
    hashed = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode(),
        salt,
        100000
    )
    return salt.hex() + ":" + hashed.hex()


def verify_password(password, stored_password):
    try:
        salt_hex, hashed_hex = stored_password.split(":")
        salt = bytes.fromhex(salt_hex)

        new_hash = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode(),
            salt,
            100000
        )

        return new_hash.hex() == hashed_hex

    except ValueError:
        return False


def create_tables():
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL,
            role TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS patients (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER,
            name TEXT NOT NULL,
            age INTEGER,
            gender TEXT,
            phone TEXT,
            FOREIGN KEY(user_id) REFERENCES users(id)
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id INTEGER,
            prediction TEXT,
            probability REAL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY(patient_id) REFERENCES patients(id)
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS appointments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id INTEGER,
            doctor_name TEXT,
            appointment_date TEXT,
            appointment_time TEXT,
            status TEXT DEFAULT 'Pending',
            FOREIGN KEY(patient_id) REFERENCES patients(id)
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS notifications (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER,
            message TEXT,
            is_read INTEGER DEFAULT 0,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY(user_id) REFERENCES users(id)
        )
    """)

    conn.commit()
    conn.close()


def register_user(username, password, role):
    conn = get_connection()
    cursor = conn.cursor()

    try:
        hashed_password = hash_password(password)

        cursor.execute(
            "INSERT INTO users (username, password, role) VALUES (?, ?, ?)",
            (username, hashed_password, role)
        )

        conn.commit()
        return True, "Registration successful!"

    except sqlite3.IntegrityError:
        return False, "Username already exists."

    finally:
        conn.close()


def login_user(username, password, role):
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        "SELECT id, username, password, role FROM users WHERE username = ? AND role = ?",
        (username, role)
    )

    user = cursor.fetchone()
    conn.close()

    if user and verify_password(password, user[2]):
        return {
            "id": user[0],
            "username": user[1],
            "role": user[3]
        }

    return None


def admin_exists():
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        "SELECT COUNT(*) FROM users WHERE role = ?",
        ("Admin",)
    )

    count = cursor.fetchone()[0]
    conn.close()

    return count > 0


def create_admin_user(username, password, setup_key, correct_setup_key):
    if not setup_key or setup_key != correct_setup_key:
        return False, "Invalid admin setup key."

    if admin_exists():
        return False, "Admin account already exists."

    if not username or not password:
        return False, "Username and password are required."

    conn = get_connection()
    cursor = conn.cursor()

    try:
        hashed_password = hash_password(password)

        cursor.execute(
            "INSERT INTO users (username, password, role) VALUES (?, ?, ?)",
            (username, hashed_password, "Admin")
        )

        conn.commit()
        return True, "Admin account created successfully!"

    except sqlite3.IntegrityError:
        return False, "Username already exists."

    finally:
        conn.close()


def create_doctor_user(username, password):
    if not username or not password:
        return False, "Username and password are required."

    conn = get_connection()
    cursor = conn.cursor()

    try:
        hashed_password = hash_password(password)

        cursor.execute(
            "INSERT INTO users (username, password, role) VALUES (?, ?, ?)",
            (username, hashed_password, "Doctor")
        )

        conn.commit()
        return True, "Doctor account created successfully!"

    except sqlite3.IntegrityError:
        return False, "Username already exists."

    finally:
        conn.close()

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

# =========================================================
# PAGE CONFIGURATION
# =========================================================
st.set_page_config(
    page_title="CardioPred | Heart Health Assessment",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded"
)
# Initialize SQLite database
create_tables()

# =========================================================
# WHITE & TEAL THEME
# =========================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #F4FAF9;
    color: #183B3A;
}

[data-testid="stHeader"] {
    background: rgba(244,250,249,0.95);
}

[data-testid="stSidebar"] {
    background: #FFFFFF;
    border-right: 1px solid #DCECE8;
}

[data-testid="stSidebar"] * {
    color: #214B49;
}

.block-container {
    max-width: 1200px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

h1, h2, h3 {
    color: #174A46 !important;
    font-weight: 750 !important;
}

p, label, span {
    color: #526C69;
}

.hero {
    background: linear-gradient(115deg, #E0F5F0, #F4FCFA);
    border: 1px solid #B9E4D9;
    padding: 32px;
    border-radius: 22px;
    margin-bottom: 24px;
}

.hero-tag {
    color: #168B7B;
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 2px;
}

.hero-title {
    color: #174A46;
    font-size: 35px;
    font-weight: 800;
    margin: 10px 0;
}

.hero-sub {
    color: #55716D;
    font-size: 15px;
    line-height: 1.7;
}

.stat-card {
    background: #FFFFFF;
    border: 1px solid #DCECE8;
    border-radius: 17px;
    padding: 21px;
    min-height: 112px;
    box-shadow: 0 3px 14px rgba(20,80,70,0.04);
}

.stat-label {
    color: #718985;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 1px;
}

.stat-value {
    color: #159987;
    font-size: 30px;
    font-weight: 800;
    margin-top: 7px;
}

.panel {
    background: #FFFFFF;
    border: 1px solid #DCECE8;
    border-radius: 18px;
    padding: 23px;
    margin: 12px 0;
    box-shadow: 0 3px 14px rgba(20,80,70,0.035);
}

div[data-testid="stForm"] {
    background: #FFFFFF;
    border: 1px solid #DCECE8;
    padding: 22px;
    border-radius: 18px;
}

.stButton > button,
.stFormSubmitButton > button {
    background: #159987 !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 700 !important;
    min-height: 43px;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    background: #087A6C !important;
    color: white !important;
}

[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #DCECE8;
    padding: 16px;
    border-radius: 14px;
}

[data-testid="stMetricValue"] {
    color: #159987 !important;
}

div[data-baseweb="input"] input,
div[data-baseweb="select"] {
    background: #FFFFFF;
}

hr {
    border-color: #DCECE8;
}

.footer {
    text-align: center;
    color: #829894;
    font-size: 12px;
    padding: 20px;
}
</style>
""", unsafe_allow_html=True)

# =========================================================
# USER AUTHENTICATION
# =========================================================

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if "user" not in st.session_state:
    st.session_state.user = None

if "auth_page" not in st.session_state:
    st.session_state.auth_page = "Login"


# =========================================================
# SESSION STATE
# =========================================================

NAV_OPTIONS = [
    "Home",
    "Patient Assessment",
    "Prediction Result",
    "Model Analytics",
    "About Project"
]

if (
    st.session_state.logged_in
    and st.session_state.user
    and st.session_state.user["role"] == "Admin"
):
    NAV_OPTIONS.append("Doctor Management")

SAVED_KEYS = [
    "saved_age",
    "saved_sex",
    "saved_cp",
    "saved_trestbps",
    "saved_chol",
    "saved_fbs",
    "saved_restecg",
    "saved_thalach",
    "saved_exang"
]

if "assessment_step" not in st.session_state:
    st.session_state.assessment_step = 1

if "prediction_result" not in st.session_state:
    st.session_state.prediction_result = None

if "patient_values" not in st.session_state:
    st.session_state.patient_values = None

if "main_navigation" not in st.session_state:
    initial_page = st.query_params.get("page", "Home")

    st.session_state.main_navigation = (
        initial_page if initial_page in NAV_OPTIONS else "Home"
    )

for key in SAVED_KEYS:
    if key not in st.session_state:
        st.session_state[key] = None


# =========================================================
# LOGIN AND REGISTRATION
# =========================================================

if not st.session_state.logged_in:

    st.title("🫀 CardioPred")
    st.subheader("Hospital Management Portal")

    if not admin_exists():
        login_tab, register_tab, admin_tab = st.tabs(
            ["Login", "Patient Registration", "Admin Setup"]
        )
    else:
        login_tab, register_tab = st.tabs(
            ["Login", "Patient Registration"]
        )

    with login_tab:
        with st.form("login_form"):
            username = st.text_input("Username")
            password = st.text_input("Password", type="password")
            role = st.selectbox(
                "Login As",
                ["Patient", "Doctor", "Admin"]
            )
            login_button = st.form_submit_button("Login")

        if login_button:
            user = login_user(username, password, role)
            if user:
                st.session_state.logged_in = True
                st.session_state.user = user
                st.rerun()
            else:
                st.error("Invalid username, password or role.")

    with register_tab:
        with st.form("register_form"):
            new_username = st.text_input("Create Username")
            new_password = st.text_input(
                "Create Password",
                type="password"
            )
            confirm_password = st.text_input(
                "Confirm Password",
                type="password"
            )
            register_button = st.form_submit_button("Register")

        if register_button:
            if not new_username.strip() or not new_password:
                st.error("Please fill all fields.")
            elif len(new_password) < 8:
                st.error("Password must contain at least 8 characters.")
            elif new_password != confirm_password:
                st.error("Passwords do not match.")
            else:
                success, message = register_user(
                    new_username.strip(),
                    new_password,
                    "Patient"
                )
                if success:
                    st.success(message)
                else:
                    st.error(message)

    if not admin_exists():
        with admin_tab:
            st.subheader("Create First Admin Account")

            with st.form("admin_setup_form"):
                admin_username = st.text_input("Admin Username")
                admin_password = st.text_input(
                    "Admin Password", type="password"
                )
                confirm_admin_password = st.text_input(
                    "Confirm Admin Password", type="password"
                )
                setup_key = st.text_input(
                    "Admin Setup Key", type="password"
                )
                create_admin = st.form_submit_button("Create Admin")

            if create_admin:
                if not admin_username.strip() or not admin_password:
                    st.error("Please fill all fields.")
                elif len(admin_password) < 8:
                    st.error("Password must contain at least 8 characters.")
                elif admin_password != confirm_admin_password:
                    st.error("Passwords do not match.")
                else:
                    correct_key = st.secrets.get("ADMIN_SETUP_KEY", "")
                    success, message = create_admin_user(
                        admin_username.strip(),
                        admin_password,
                        setup_key,
                        correct_key
                    )
                    if success:
                        st.success(message)
                    else:
                        st.error(message)

    st.stop()



# =========================================================
# LOAD MODELS
# =========================================================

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
def load_evaluation_data():

    X_train, X_test, y_train, y_test = prepare_data()

    return X_test, y_test


try:

    models = load_models()

except Exception as exc:

    st.error(f"Unable to load model files: {exc}")
    st.stop()


# =========================================================
# COMMON FUNCTIONS
# =========================================================

def hero(title, subtitle, tag="CARDIOPRED | HEART HEALTH"):

    html = f"""
    <div class="hero">
        <div class="hero-tag">{tag}</div>
        <div class="hero-title">{title}</div>
        <div class="hero-sub">{subtitle}</div>
    </div>
    """

    st.markdown(
        textwrap.dedent(html),
        unsafe_allow_html=True
    )


def stat_card(label, value):

    html = f"""
    <div class="stat-card">
        <div class="stat-label">{label}</div>
        <div class="stat-value">{value}</div>
    </div>
    """

    st.markdown(
        textwrap.dedent(html),
        unsafe_allow_html=True
    )


def validate_fields(values):

    return all(value is not None for value in values)


def go_to(page_name):
    st.session_state.pending_navigation = page_name
    st.query_params["page"] = page_name
    st.rerun()



# =========================================================
# SIDEBAR NAVIGATION
# =========================================================

if not st.session_state.logged_in:
    st.session_state.main_navigation = "Home"

with st.sidebar:

    st.markdown("## 🫀 CARDIOPRED")

    st.caption("CLINICAL DATA ANALYTICS")

    st.divider()
    
    if "pending_navigation" in st.session_state:
        st.session_state.main_navigation = st.session_state.pending_navigation
        del st.session_state.pending_navigation

    page = st.radio(
        "MAIN MENU",
        NAV_OPTIONS,
        key="main_navigation"
    )

    st.query_params["page"] = page

    st.divider()

    st.markdown("**PROJECT DETAILS**")

    st.caption("UCI Cleveland Dataset")
    st.caption("13 Clinical Attributes")
    st.caption("2 ML Algorithms")


# =========================================================
# LOGIN CHECK
# =========================================================

if not st.session_state.logged_in:
    st.info("Please login to access CardioPred.")
    st.stop()
    # =========================================================
# ADMIN - DOCTOR MANAGEMENT
# =========================================================

if page == "Doctor Management":

    if (
        not st.session_state.user
        or st.session_state.user["role"] != "Admin"
    ):
        st.error("Access denied.")
        st.stop()

    st.title("Doctor Management")
    st.write("Create login accounts for doctors.")

    with st.form("create_doctor_form"):

        doctor_username = st.text_input("Doctor Username")
        doctor_password = st.text_input(
            "Doctor Password",
            type="password"
        )
        confirm_doctor_password = st.text_input(
            "Confirm Password",
            type="password"
        )

        create_doctor = st.form_submit_button("Create Doctor Account")

    if create_doctor:

        if not doctor_username.strip() or not doctor_password:
            st.error("Please fill all fields.")

        elif len(doctor_password) < 8:
            st.error("Password must contain at least 8 characters.")

        elif doctor_password != confirm_doctor_password:
            st.error("Passwords do not match.")

        else:
            success, message = create_doctor_user(
                doctor_username.strip(),
                doctor_password
            )

            if success:
                st.success(message)
            else:
                st.error(message)

# =========================================================
# HOME PAGE
# =========================================================

if page == "Home":

    hero(
        "Heart Disease Prediction",
        "A machine learning application for analysing clinical attributes "
        "and generating experimental classification results."
    )

    c1, c2, c3 = st.columns(3)

    with c1:
        stat_card("DATASET RECORDS", "303")

    with c2:
        stat_card("CLINICAL FEATURES", "13")

    with c3:
        stat_card("ML ALGORITHMS", "02")

    st.markdown("## Welcome to CardioPred")

    left, right = st.columns(2)

    with left:

        st.markdown(
            textwrap.dedent("""
            <div class="panel">
                <h3>🩺 Patient Assessment</h3>
                <p>
                    Enter clinical information through a simple
                    step-by-step assessment.
                </p>
            </div>
            """),
            unsafe_allow_html=True
        )

        if st.button(
            "Start Patient Assessment",
            use_container_width=True
        ):

            st.session_state.assessment_step = 1
            st.session_state.prediction_result = None
            st.session_state.patient_values = None

            for key in SAVED_KEYS:
                st.session_state[key] = None

            go_to("Patient Assessment")

    with right:

        st.markdown(
            textwrap.dedent("""
            <div class="panel">
                <h3>📊 Model Analytics</h3>
                <p>
                    Explore the evaluation metrics and compare
                    the two trained machine learning algorithms.
                </p>
            </div>
            """),
            unsafe_allow_html=True
        )

        if st.button(
            "View Model Analytics",
            use_container_width=True
        ):

            go_to("Model Analytics")

    st.markdown("## Machine Learning Models")

    m1, m2 = st.columns(2)

    with m1:

        st.markdown(
            textwrap.dedent("""
            <div class="panel">
                <h3>Logistic Regression</h3>
                <p>
                    An interpretable classification baseline
                    using imputation and standard scaling.
                </p>
            </div>
            """),
            unsafe_allow_html=True
        )

    with m2:

        st.markdown(
            textwrap.dedent("""
            <div class="panel">
                <h3>Random Forest</h3>
                <p>
                    An ensemble learning algorithm using
                    300 decision trees.
                </p>
            </div>
            """),
            unsafe_allow_html=True
        )


# =========================================================
# PATIENT ASSESSMENT
# =========================================================

elif page == "Patient Assessment":


    hero(
        "Patient Assessment",
        "Complete the following three steps to enter clinical details."
    )

    step = st.session_state.assessment_step

    st.progress(step / 3)

    st.caption(f"STEP {step} OF 3")


    # =====================================================
    # STEP 1 - BASIC INFORMATION
    # =====================================================

    if step == 1:

        st.markdown("## Step 1 – Basic Information")

        with st.form("step_one_form"):

            age = st.number_input(
                "Age (years)",
                min_value=29,
                max_value=77,
                value=st.session_state.saved_age,
                placeholder="Enter patient age",
                key="patient_age"
            )

            sex_options = ["Female", "Male"]

            sex_index = (
                sex_options.index(st.session_state.saved_sex)
                if st.session_state.saved_sex in sex_options
                else None
            )

            sex = st.selectbox(
                "Sex",
                sex_options,
                index=sex_index,
                placeholder="Select sex",
                key="patient_sex"
            )

            cp_options = [
                "Typical angina (1)",
                "Atypical angina (2)",
                "Non-anginal pain (3)",
                "Asymptomatic (4)"
            ]

            cp_index = (
                cp_options.index(st.session_state.saved_cp)
                if st.session_state.saved_cp in cp_options
                else None
            )

            cp = st.selectbox(
                "Chest Pain Type",
                cp_options,
                index=cp_index,
                placeholder="Select chest pain type",
                key="patient_cp"
            )

            next_step = st.form_submit_button(
                "Continue to Step 2 →",
                use_container_width=True
            )

        if next_step:

            if not validate_fields([age, sex, cp]):

                st.error(
                    "Please complete all fields before continuing."
                )

            else:

                st.session_state.saved_age = age
                st.session_state.saved_sex = sex
                st.session_state.saved_cp = cp

                st.session_state.assessment_step = 2

                st.rerun()


    # =====================================================
    # STEP 2 - CLINICAL MEASUREMENTS
    # =====================================================

    elif step == 2:

        st.markdown("## Step 2 – Clinical Measurements")

        with st.form("step_two_form"):

            trestbps = st.number_input(
                "Resting Blood Pressure (mm Hg)",
                min_value=80,
                max_value=220,
                value=st.session_state.saved_trestbps,
                placeholder="Enter blood pressure",
                key="patient_trestbps"
            )

            chol = st.number_input(
                "Serum Cholesterol (mg/dl)",
                min_value=100,
                max_value=600,
                value=st.session_state.saved_chol,
                placeholder="Enter cholesterol",
                key="patient_chol"
            )

            fbs_options = ["No", "Yes"]

            fbs_index = (
                fbs_options.index(st.session_state.saved_fbs)
                if st.session_state.saved_fbs in fbs_options
                else None
            )

            fbs = st.selectbox(
                "Fasting Blood Sugar > 120 mg/dl",
                fbs_options,
                index=fbs_index,
                placeholder="Select an option",
                key="patient_fbs"
            )

            ecg_options = [
                "Normal (0)",
                "ST-T wave abnormality (1)",
                "Left ventricular hypertrophy (2)"
            ]

            ecg_index = (
                ecg_options.index(st.session_state.saved_restecg)
                if st.session_state.saved_restecg in ecg_options
                else None
            )

            restecg = st.selectbox(
                "Resting ECG",
                ecg_options,
                index=ecg_index,
                placeholder="Select ECG result",
                key="patient_restecg"
            )

            thalach = st.number_input(
                "Maximum Heart Rate Achieved",
                min_value=60,
                max_value=220,
                value=st.session_state.saved_thalach,
                placeholder="Enter maximum heart rate",
                key="patient_thalach"
            )

            exang_options = ["No", "Yes"]

            exang_index = (
                exang_options.index(st.session_state.saved_exang)
                if st.session_state.saved_exang in exang_options
                else None
            )

            exang = st.selectbox(
                "Exercise-induced Angina",
                exang_options,
                index=exang_index,
                placeholder="Select an option",
                key="patient_exang"
            )

            back, forward = st.columns(2)

            with back:

                previous = st.form_submit_button(
                    "← Previous",
                    use_container_width=True
                )

            with forward:

                next_step = st.form_submit_button(
                    "Continue to Step 3 →",
                    use_container_width=True
                )

        if previous:

            st.session_state.assessment_step = 1

            st.rerun()

        if next_step:

            values = [
                trestbps,
                chol,
                fbs,
                restecg,
                thalach,
                exang
            ]

            if not validate_fields(values):

                st.error(
                    "Please complete all fields before continuing."
                )

            else:

                st.session_state.saved_trestbps = trestbps
                st.session_state.saved_chol = chol
                st.session_state.saved_fbs = fbs
                st.session_state.saved_restecg = restecg
                st.session_state.saved_thalach = thalach
                st.session_state.saved_exang = exang

                st.session_state.assessment_step = 3

                st.rerun()


    # =====================================================
    # STEP 3 - ADDITIONAL MEASUREMENTS
    # =====================================================

    elif step == 3:

        st.markdown("## Step 3 – Additional Measurements")

        with st.form("step_three_form"):

            oldpeak = st.number_input(
                "Oldpeak",
                min_value=0.0,
                max_value=7.0,
                value=None,
                step=0.1,
                placeholder="Enter oldpeak",
                key="patient_oldpeak"
            )

            slope = st.selectbox(
                "Slope of Peak Exercise ST Segment",
                [
                    "Upsloping (1)",
                    "Flat (2)",
                    "Downsloping (3)"
                ],
                index=None,
                placeholder="Select slope",
                key="patient_slope"
            )

            ca = st.selectbox(
                "Major Vessels (ca)",
                [0, 1, 2, 3],
                index=None,
                placeholder="Select number of vessels",
                key="patient_ca"
            )

            thal = st.selectbox(
                "Thalassemia",
                [
                    "Normal (3)",
                    "Fixed defect (6)",
                    "Reversible defect (7)"
                ],
                index=None,
                placeholder="Select thalassemia",
                key="patient_thal"
            )

            model_name = st.selectbox(
                "Select Prediction Model",
                list(models.keys()),
                index=None,
                placeholder="Choose an ML model",
                key="patient_model"
            )

            back, predict_col = st.columns(2)

            with back:

                previous = st.form_submit_button(
                    "← Previous",
                    use_container_width=True
                )

            with predict_col:

                submit = st.form_submit_button(
                    "Generate Prediction",
                    use_container_width=True
                )

        if previous:

            st.session_state.assessment_step = 2

            st.rerun()

        if submit:

            if not validate_fields([
                oldpeak,
                slope,
                ca,
                thal,
                model_name
            ]):

                st.error(
                    "Please complete all fields and select a model."
                )

            elif any(
                st.session_state[key] is None
                for key in SAVED_KEYS
            ):

                st.error(
                    "Some earlier assessment details are missing. "
                    "Please return to Step 1 and complete the assessment again."
                )

            else:

                row = {

                    "age": int(st.session_state.saved_age),

                    "sex": (
                        1 if st.session_state.saved_sex == "Male"
                        else 0
                    ),

                    "cp": int(
                        st.session_state.saved_cp.split("(")[-1].rstrip(")")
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
                        st.session_state.saved_restecg.split("(")[-1].rstrip(")")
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

                selected_model = models[model_name]

                prediction = int(
                    selected_model.predict(input_df)[0]
                )

                probabilities = selected_model.predict_proba(input_df)[0]

                classes = list(selected_model.classes_)

                probability = None

                if 1 in classes:

                    probability = float(
                        probabilities[classes.index(1)]
                    )

                st.session_state.patient_values = input_df

                st.session_state.prediction_result = {

                    "model": model_name,

                    "prediction": prediction,

                    "probability": probability,

                    "created": datetime.now().strftime(
                        "%d-%m-%Y %H:%M"
                    )
                }

                go_to("Prediction Result")


# =========================================================
# PREDICTION RESULT DASHBOARD
# =========================================================

elif page == "Prediction Result":

    hero(
        "Prediction Result",
        "Your submitted clinical attributes have been processed "
        "by the selected model.",
        "ASSESSMENT COMPLETE"
    )

    result = st.session_state.prediction_result

    patient_df = st.session_state.patient_values

    if result is None or patient_df is None:

        st.info(
            "No prediction is available. Please complete a patient assessment."
        )

        if st.button("Start Assessment"):

            st.session_state.assessment_step = 1

            st.session_state.prediction_result = None

            st.session_state.patient_values = None

            for key in SAVED_KEYS:
                st.session_state[key] = None

            go_to("Patient Assessment")

            st.rerun()

    else:

        if result["prediction"] == 1:

            st.error(
                "Model output: Heart disease indicator detected."
            )

            result_text = "Heart disease indicator detected"

        else:

            st.success(
                "Model output: No heart disease indicator detected."
            )

            result_text = "No heart disease indicator detected"

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Selected Model",
                result["model"]
            )

        with col2:

            if result["probability"] is not None:

                st.metric(
                    "Positive-class model probability",
                    f'{result["probability"] * 100:.1f}%'
                )

        st.caption(
            "The probability is the selected model's output for the positive "
            "class. It is not a clinically validated personal risk score."
        )

        st.markdown("## Patient Clinical Summary")

        st.dataframe(
            patient_df,
            use_container_width=True
        )

        report = StringIO()

        report.write("HEART DISEASE PREDICTION REPORT\n")

        report.write("=" * 40 + "\n")

        report.write(
            f'Generated: {result["created"]}\n'
        )

        report.write(
            f'Selected model: {result["model"]}\n'
        )

        report.write(
            f'Prediction: {result_text}\n'
        )

        if result["probability"] is not None:

            report.write(
                f'Positive-class probability: '
                f'{result["probability"] * 100:.2f}%\n'
            )

        report.write("\nPATIENT CLINICAL ATTRIBUTES\n")

        report.write(
            patient_df.to_string(index=False)
        )

        report.write(
            "\n\nEducational demonstration only. "
            "Not for clinical decisions.\n"
        )

        st.download_button(
            "⬇ Download Prediction Report",
            data=report.getvalue(),
            file_name="heart_disease_prediction_report.txt",
            mime="text/plain",
            use_container_width=True
        )

        if st.button("Start New Assessment"):

            st.session_state.assessment_step = 1

            st.session_state.prediction_result = None

            st.session_state.patient_values = None

            for key in SAVED_KEYS:
                st.session_state[key] = None

            go_to("Patient Assessment")

            st.rerun()


# =========================================================
# MODEL ANALYTICS
# =========================================================

elif page == "Model Analytics":

    hero(
        "Model Performance",
        "Compare the evaluation results of the two trained classifiers.",
        "MODEL ANALYTICS"
    )

    try:

        X_test, y_test = load_evaluation_data()

        rows = []

        for name, model in models.items():

            pred = model.predict(X_test)

            prob = model.predict_proba(X_test)[:, 1]

            rows.append({

                "Model": name,

                "Accuracy": accuracy_score(y_test, pred),

                "Precision": precision_score(
                    y_test,
                    pred,
                    zero_division=0
                ),

                "Recall": recall_score(
                    y_test,
                    pred,
                    zero_division=0
                ),

                "F1-score": f1_score(
                    y_test,
                    pred,
                    zero_division=0
                ),

                "ROC-AUC": roc_auc_score(y_test, prob)
            })

        metrics_df = pd.DataFrame(rows).set_index("Model")

        st.markdown("## Performance Comparison")

        st.dataframe(
            metrics_df.style.format("{:.3f}"),
            use_container_width=True
        )

        st.markdown("## Model Comparison Chart")

        chart_data = metrics_df[
            [
                "Accuracy",
                "Precision",
                "Recall",
                "F1-score",
                "ROC-AUC"
            ]
        ].T

        st.bar_chart(
            chart_data,
            use_container_width=True
        )

        st.markdown("## Confusion Matrix")

        chosen = st.selectbox(
            "Choose model",
            list(models.keys())
        )

        cm = confusion_matrix(
            y_test,
            models[chosen].predict(X_test),
            labels=[0, 1]
        )

        cm_df = pd.DataFrame(
            cm,
            index=[
                "Actual: No disease",
                "Actual: Disease"
            ],
            columns=[
                "Predicted: No disease",
                "Predicted: Disease"
            ]
        )

        st.dataframe(
            cm_df,
            use_container_width=True
        )

        st.caption(
            "Metrics use the project's held-out stratified 80/20 test set."
        )

    except Exception as exc:

        st.error(
            f"Unable to calculate model metrics: {exc}"
        )



# =========================================================
# ABOUT PROJECT
# =========================================================

elif page == "About Project":

    hero(
        "About Our Project",
        "Heart Disease Prediction Using Clinical Data",
        "PROJECT INFORMATION"
    )

    st.markdown("## Project Objective")

    st.markdown(
        textwrap.dedent("""
        <div class="panel">
            <p>
                To predict the presence or absence of a heart-disease
                label using 13 clinical attributes and machine
                learning algorithms.
            </p>
        </div>
        """),
        unsafe_allow_html=True
    )

    st.markdown("## Dataset Information")

    a, b, c = st.columns(3)

    with a:
        stat_card("DATASET", "UCI Cleveland")

    with b:
        stat_card("RECORDS", "303")

    with c:
        stat_card("FEATURES", "13")

    st.markdown("## Machine Learning Algorithms")

    m1, m2 = st.columns(2)

    with m1:
        st.markdown(
            textwrap.dedent("""
            <div class="panel">
                <h3>Logistic Regression</h3>
                <p>Uses imputation and standard scaling.</p>
                <p>Acts as an interpretable classification baseline.</p>
            </div>
            """),
            unsafe_allow_html=True
        )

    with m2:
        st.markdown(
            textwrap.dedent("""
            <div class="panel">
                <h3>Random Forest</h3>
                <p>Uses an ensemble of 300 decision trees.</p>
                <p>Captures non-linear feature interactions.</p>
            </div>
            """),
            unsafe_allow_html=True
        )

    st.markdown("## Preprocessing")

    st.markdown(
        textwrap.dedent("""
        <div class="panel">
            <p>• Missing-value handling inside model pipelines</p>
            <p>• Data validation</p>
            <p>• Duplicate checking</p>
            <p>• Feature and target separation</p>
            <p>• Stratified 80/20 train-test split</p>
        </div>
        """),
        unsafe_allow_html=True
    )

    st.markdown("## Evaluation Metrics")

    st.write(
        "Accuracy • Precision • Recall • F1-score • ROC-AUC • Confusion Matrix"
    )


# =========================================================
# FOOTER
# =========================================================

st.markdown("---")

st.markdown(
    '<div class="footer">'
    'CardioPred | Heart Disease Prediction Using Clinical Data'
    '<br>Academic Machine Learning Project'
    '</div>',
    unsafe_allow_html=True
)
