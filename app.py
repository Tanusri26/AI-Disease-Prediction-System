
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Health Prediction Dashboard", layout="wide")

st.title("AI-Based Disease Prediction System")

@st.cache_data
def load_data():
    return pd.read_csv("dataset.csv")

data = load_data()

model = joblib.load("model.pkl")

st.sidebar.header("Enter Symptoms")

features = data.columns[:-1]

user_input = []
for feature in features:
    val = st.sidebar.selectbox(feature, [0,1])
    user_input.append(val)

if st.sidebar.button("Predict"):
    prediction = model.predict([user_input])
    st.success(f"Predicted Disease: {prediction[0]}")

st.subheader("Dataset Preview")
st.dataframe(data.head())
