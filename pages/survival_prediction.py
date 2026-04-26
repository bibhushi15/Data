import streamlit as st
import pandas as pd
import pickle

with open("models/model_pipeline.pkl","rb") as file:
    model = pickle.load(file)

st.title("Predict Titanic Survival")

st.sidebar.header("Passenger Details")

sex = st.sidebar.selectbox("Sex", ["male", "female"])
age = st.sidebar.slider("Age", 0, 100, 30)
fare = st.sidebar.slider("Fare", 0.0, 500.0, 50.0)
pclass = st.sidebar.selectbox("Passenger Class", [1,2,3])
sibsp = st.sidebar.number_input("Siblngs/Spouses Abroad", min_value=0, max_value=10, value=0)
parch = st.sidebar.number_input("Parents/Spouses Abroad", min_value=0, max_value=10, value=0)
parch = st.sidebar.number_input("Parents/Children Aboard", min_value=0, max_value=10, value=0)
embarked = st.sidebar.selectbox("Port of Embarked", ["C", "Q", "S"])
title = st.sidebar.selectbox("Title", ["Mr", "Mrs", "Miss", "Master", "Other"])

input_df = pd.DataFrame({
    "sex": [sex],
    "age": [age],
    "fare": [fare],
    "pclass": [pclass],
    "sibsp": [sibsp],
    "parch": [parch],
    "embarked": [embarked],
    "title": [title],
})

if st.button("Predict Survival"):
    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1] * 100
    st.write(f"Survival Probability: {probability:.2f}%")
    if prediction ==1:
        st.success("✅ Passenger has survived.")
    else:
        st.errior("❌ The passenger is predicted not to survive.")