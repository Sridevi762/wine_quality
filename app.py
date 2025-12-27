import streamlit as st
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

st.title("🍷 Wine Quality Prediction App")

# Load dataset (make sure wine_df is already prepared correctly)
wine_df = pd.read_csv("winequality-red.csv")

# Split features and target
X = wine_df.drop("quality", axis=1)
y = wine_df["quality"]

# Train model
model = RandomForestClassifier()
model.fit(X, y)

st.subheader("Enter Wine Chemical Properties")

# Input fields (11 features)
fixed_acidity = st.number_input("Fixed Acidity", value=7.4)
volatile_acidity = st.number_input("Volatile Acidity", value=0.7)
citric_acid = st.number_input("Citric Acid", value=0.0)
residual_sugar = st.number_input("Residual Sugar", value=0.076)
chlorides = st.number_input("Chlorides", value=11.0)
free_sulfur = st.number_input("Free Sulfur Dioxide", value=34.0)
density = st.number_input("Density", value=0.9978)
ph = st.number_input("pH", value=3.51)
sulphates = st.number_input("Sulphates", value=0.56)
alcohol = st.number_input("Alcohol", value=9.4)
extra_feature = st.number_input("Extra Feature", value=12.8)

# Predict button
if st.button("Predict Wine Quality"):
    sample_data = np.array([
        fixed_acidity,
        volatile_acidity,
        citric_acid,
        residual_sugar,
        chlorides,
        free_sulfur,
        density,
        ph,
        sulphates,
        alcohol,
        extra_feature
    ]).reshape(1, -1)

    prediction = model.predict(sample_data)
    st.success(f"Predicted Wine Quality: {prediction[0]}")


