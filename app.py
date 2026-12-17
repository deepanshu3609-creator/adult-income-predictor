import joblib
import pandas as pd
import streamlit as st

# Load the saved pipeline
model = joblib.load('salary_model.pkl')

st.title("Salary Bracket Predictor")
st.write("Enter details below to predict whether annual income is **<=50K** or **>50K**.")

# User inputs
age = st.number_input("Age", min_value=17, max_value=90, value=30)
education_num = st.slider("Education Level (1=Preschool, 9=HS-grad, 13=Bachelors, 16=Doctorate)", 1, 16, 10)
gender_text = st.selectbox("Gender", ["Male", "Female"])
race_text = st.selectbox("Race", ["White", "Black"])
hours_per_week = st.number_input("Hours per Week", min_value=1, max_value=99, value=40)

# Map text inputs to the exact numbers your model expects
gender = 1 if gender_text == "Male" else 0
race = 1 if race_text == "White" else 0

if st.button("Predict Salary"):
    input_df = pd.DataFrame([{
        'age': age,
        'education-num': education_num,
        'gender': gender,
        'race': race,
        'hours-per-week': hours_per_week
    }])

    pred = model.predict(input_df)[0]
    prob = model.predict_proba(input_df)[0][pred]

    if pred == 1:
        st.success(f"Predicted Salary: **>50K** ({prob:.1%} confidence)")
    else:
        st.info(f"Predicted Salary: **<=50K** ({prob:.1%} confidence)")