"""
07_dashboard.py
Interactive Heart Disease Risk Calculator built with Streamlit.
Uses a pre-trained XGBoost model and SHAP for personalized explanations.

Usage:
    streamlit run scripts/07_dashboard.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap
from xgboost import XGBClassifier
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
from pathlib import Path

# ----- Page Config -----
st.set_page_config(
    page_title="Heart Disease Risk Calculator",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ----- Paths -----
BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"

# ----- Load Data and Train Model (cached) -----
@st.cache_data
def load_data():
    X_train = pd.read_csv(PROCESSED_DIR / "X_train.csv")
    y_train = pd.read_csv(PROCESSED_DIR / "y_train.csv").squeeze()
    X_test = pd.read_csv(PROCESSED_DIR / "X_test.csv")
    y_test = pd.read_csv(PROCESSED_DIR / "y_test.csv").squeeze()
    return X_train, y_train, X_test, y_test

@st.cache_resource
def train_pipeline():
    """Train scaler + SMOTE + XGBoost and return them."""
    X_train, y_train, _, _ = load_data()
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    sm = SMOTE(random_state=42)
    X_train_sm, y_train_sm = sm.fit_resample(X_train_scaled, y_train)
    model = XGBClassifier(n_estimators=100, use_label_encoder=False,
                          eval_metric='logloss', random_state=42)
    model.fit(X_train_sm, y_train_sm)
    return scaler, model

X_train, y_train, X_test, y_test = load_data()
scaler, model = train_pipeline()

feature_names = X_train.columns.tolist()

# ----- SHAP Explainer (cached) -----
@st.cache_resource
def get_explainer(_model):
    return shap.TreeExplainer(_model)

explainer = get_explainer(model)

# ----- Sidebar: Global Insights -----
st.sidebar.title("📊 Global Model Insights")
st.sidebar.markdown("Top factors influencing heart disease prediction (overall):")
if st.sidebar.checkbox("Show SHAP Bar Chart", value=True):
    # Compute SHAP on a sample of test data for global bar
    X_test_scaled = scaler.transform(X_test)
    shap_vals_global = explainer.shap_values(X_test_scaled[:200])
    fig_bar, ax_bar = plt.subplots(figsize=(6, 8))
    shap.summary_plot(shap_vals_global, X_test_scaled[:200], plot_type="bar",
                      feature_names=feature_names, show=False)
    plt.tight_layout()
    st.sidebar.pyplot(fig_bar)

# ----- Main Dashboard -----
st.title("❤️ Heart Disease Risk Calculator")
st.markdown("Enter the patient's clinical measurements to estimate the probability of heart disease and understand the contributing factors.")

# Create two columns for inputs
col1, col2 = st.columns(2)

inputs = {}
with col1:
    inputs['age'] = st.number_input("Age", min_value=29, max_value=77, value=54, help="Age in years")
    inputs['sex'] = st.selectbox("Sex", options=[0, 1], format_func=lambda x: 'Female' if x==0 else 'Male', index=1)
    inputs['cp'] = st.selectbox("Chest Pain Type (cp)", options=[0,1,2,3],
                               format_func=lambda x: {0:'Typical Angina',1:'Atypical Angina',
                                                      2:'Non-anginal Pain',3:'Asymptomatic'}[x], index=1)
    inputs['trestbps'] = st.number_input("Resting Blood Pressure (trestbps)", min_value=94, max_value=200, value=131,
                                        help="mm Hg on admission")
    inputs['chol'] = st.number_input("Serum Cholesterol (chol)", min_value=126, max_value=564, value=246,
                                     help="mg/dl")
    inputs['fbs'] = st.selectbox("Fasting Blood Sugar > 120 mg/dl (fbs)", options=[0,1],
                                 format_func=lambda x: 'True' if x==1 else 'False', index=0)

with col2:
    inputs['restecg'] = st.selectbox("Resting ECG Results (restecg)", options=[0,1,2],
                                    format_func=lambda x: {0:'Normal',1:'ST-T wave abnormality',2:'Probable LVH'}[x], index=0)
    inputs['thalach'] = st.number_input("Max Heart Rate Achieved (thalach)", min_value=71, max_value=202, value=150)
    inputs['exang'] = st.selectbox("Exercise Induced Angina (exang)", options=[0,1],
                                   format_func=lambda x: 'Yes' if x==1 else 'No', index=0)
    inputs['oldpeak'] = st.number_input("ST Depression (oldpeak)", min_value=0.0, max_value=6.2, value=1.0, step=0.1)
    inputs['slope'] = st.selectbox("Slope of Peak Exercise ST (slope)", options=[0,1,2],
                                   format_func=lambda x: {0:'Upsloping',1:'Flat',2:'Downsloping'}[x], index=1)
    inputs['ca'] = st.selectbox("Number of Major Vessels (ca)", options=[0,1,2,3,4], index=0)
    inputs['thal'] = st.selectbox("Thalassemia (thal)", options=[0,1,2,3],
                                  format_func=lambda x: {0:'Normal',1:'Fixed Defect',2:'Reversible Defect',3:'Unknown'}[x], index=2)

# Convert inputs to DataFrame
input_df = pd.DataFrame([inputs])

# Scale and predict
input_scaled = scaler.transform(input_df)
proba = model.predict_proba(input_scaled)[0]
pred_class = model.predict(input_scaled)[0]

# Display prediction
st.markdown("---")
risk = proba[1] * 100
col_risk, col_gauge = st.columns([1, 2])
with col_risk:
    if pred_class == 1:
        st.error(f"High Risk of Heart Disease")
    else:
        st.success(f"Low Risk of Heart Disease")
    st.metric("Risk Probability", f"{risk:.1f}%")
with col_gauge:
    st.progress(float(proba[1]))
    st.caption(f"Probability of disease: {proba[1]*100:.1f}%")

# SHAP Waterfall for this patient
st.subheader("🔍 Why this risk? (Personalized SHAP Explanation)")
with st.spinner("Generating explanation..."):
    shap_vals_patient = explainer.shap_values(input_scaled)
    expected_value = explainer.expected_value
    if isinstance(expected_value, np.ndarray):
        expected_value = expected_value[1] if len(expected_value) > 1 else expected_value[0]

    fig, ax = plt.subplots(figsize=(10, 5))
    shap.waterfall_plot(
        shap.Explanation(
            values=shap_vals_patient[0],
            base_values=expected_value,
            data=input_scaled[0],
            feature_names=feature_names
        ),
        max_display=10,
        show=False
    )
    plt.tight_layout()
    st.pyplot(fig)

st.markdown("---")
st.caption("This tool is for educational purposes only. Always consult a medical professional.")