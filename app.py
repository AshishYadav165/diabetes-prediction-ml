import joblib
import pandas as pd
import streamlit as st

from src.config import FEATURE_COLUMNS, MODEL_PATH

st.set_page_config(page_title="Diabetes Prediction App", layout="centered")
st.title("Diabetes Prediction App")
st.write("Enter patient values to estimate diabetes risk.")
st.caption("Educational use only. Not for medical decision-making.")

if not MODEL_PATH.exists():
    st.error("Model file not found. Run `python -m src.train` first.")
    st.stop()

model = joblib.load(MODEL_PATH)

inputs = {
    "Pregnancies": st.number_input("Pregnancies", min_value=0.0, value=2.0),
    "Glucose": st.number_input("Glucose", min_value=0.0, value=120.0),
    "BloodPressure": st.number_input("Blood Pressure", min_value=0.0, value=70.0),
    "SkinThickness": st.number_input("Skin Thickness", min_value=0.0, value=20.0),
    "Insulin": st.number_input("Insulin", min_value=0.0, value=79.0),
    "BMI": st.number_input("BMI", min_value=0.0, value=28.0),
    "DiabetesPedigreeFunction": st.number_input(
        "Diabetes Pedigree Function", min_value=0.0, value=0.47
    ),
    "Age": st.number_input("Age", min_value=1.0, value=33.0),
}

if st.button("Predict"):
    X_new = pd.DataFrame([inputs], columns=FEATURE_COLUMNS)
    prediction = int(model.predict(X_new)[0])
    probability = float(model.predict_proba(X_new)[0][1])

    st.subheader("Result")
    st.write(f"Predicted class: {prediction}")
    st.write(f"Predicted probability of diabetes: {probability:.4f}")
    if prediction == 1:
        st.warning("Model indicates elevated diabetes risk.")
    else:
        st.success("Model indicates lower diabetes risk.")
