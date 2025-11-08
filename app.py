import streamlit as st
import numpy as np
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt

# Load model, encoder, and feature names
model = joblib.load("model/trained_model.pkl")
encoder = joblib.load("model/encoder.pkl")
feature_names = joblib.load("model/feature_names.pkl")

st.set_page_config(page_title="Tech Workplace Mental Health Predictor", page_icon="🧠")

st.title("🧠 Mental Health Risk Prediction in Tech Workplaces")
st.write("Predict whether an employee might need mental health treatment based on workplace and demographic factors.")

# Sidebar input form
st.sidebar.header("Enter Employee Details")
age = st.sidebar.slider("Age", 18, 35, 28)
gender = st.sidebar.selectbox("Gender", ["male", "female", "other"])
country = st.sidebar.selectbox("Country", ["United States", "Other"])
family_history = st.sidebar.selectbox("Family History of Mental Health", ["Yes", "No"])
work_interfere = st.sidebar.selectbox("Work Interference", ["Never", "Rarely", "Sometimes", "Often", "Unknown"])
benefits = st.sidebar.selectbox("Employer Provides Mental Health Benefits", ["Yes", "No", "Don't know"])
care_options = st.sidebar.selectbox("Employer Provides Care Options", ["Yes", "No"])
coworkers = st.sidebar.selectbox("Can Discuss Mental Health with Coworkers?", ["Yes", "No"])

# Create input dataframe
input_data = pd.DataFrame({
    'Age': [age],
    'Gender': [gender],
    'Country': [country],
    'family_history': [family_history],
    'work_interfere': [work_interfere],
    'benefits': [benefits],
    'care_options': [care_options],
    'coworkers': [coworkers],
})

# Define categorical and numeric columns
categorical_input_cols = [
    'Gender', 'Country', 'self_employed', 'family_history', 
    'work_interfere', 'no_employees', 'remote_work', 'tech_company', 
    'benefits', 'care_options', 'wellness_program', 'seek_help', 'anonymity', 
    'leave', 'mental_health_consequence', 'phys_health_consequence', 'coworkers', 
    'supervisor', 'mental_health_interview', 'phys_health_interview', 
    'mental_vs_physical', 'obs_consequence'
]
numeric_input_cols = ['Age']


for col in categorical_input_cols:
    if col not in input_data.columns:
        input_data[col] = 'Unknown'  


encoded_data = encoder.transform(input_data[categorical_input_cols])
encoded_df = pd.DataFrame(encoded_data, columns=encoder.get_feature_names_out())

X_input = pd.concat([input_data[numeric_input_cols].reset_index(drop=True), 
                     encoded_df.reset_index(drop=True)], axis=1)

X_input = X_input.reindex(columns=feature_names, fill_value=0)

# Prediction button
if st.button("Predict Mental Health Risk"):
    pred = model.predict(X_input)[0]
    pred_prob = model.predict_proba(X_input)[0][1]

    result = "🟥 High Risk — May Need Support" if pred == 1 else "🟩 Low Risk"
    st.subheader(f"Prediction: {result}")
    st.write(f"Confidence: {pred_prob:.2f}")

    # SHAP Explanation
    explainer = shap.Explainer(model)
    shap_values = explainer(X_input)
    st.subheader("Feature Contribution (SHAP Explanation)")
    plt.figure(figsize=(10, 5))
    shap.plots.waterfall(shap_values[0], show=False)
    st.pyplot(plt.gcf())
