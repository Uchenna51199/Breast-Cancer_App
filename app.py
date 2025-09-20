import streamlit as st
import joblib
import pickle
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

st.header("Breast Cancer Diagnosis")

# Load your model and scaler
model = joblib.load("Breast_Cancer.pkl")
scaler = joblib.load("scaler.pkl")

#load data for visualization
df = pd.read_csv('data.csv')
df=df.drop(['id'], axis=1)
df=df.drop(['Unnamed: 32'],axis=1)

st.write("Hello world, I am an expert in daignosing breast canerous " \
"tissues. Connect this app to your cytolgy lab to help diagnose breast cancer from " \
"your tisssue sample. This app utilizes a well trained machine model to predict whether a breast " \
"mass is benign or malignant based on measurements it recieaves from your cytosis lab. " \
"You can update the measurements using the sliders in the sidebar.")

st.sidebar.header("Input Features")

input_features = []

feature_names = df.columns[1:]  # All except 'diagnosis'
for feature in feature_names:
    val = st.sidebar.slider(f"{feature}", float(df[feature].min()), float(df[feature].max()))
    input_features.append(val)

input_data = np.array(input_features).reshape(1, -1)
scaled_input = scaler.transform(input_data)

# Predict button
if st.sidebar.button("Predict Diagnosis"):
    prediction = model.predict(scaled_input)
    prediction_proba = model.predict_proba(scaled_input)

    if prediction[0] == 1:
        st.error("The model predicts: **Malignant (Cancer detected)**")
    else:
        st.success("The model predicts: **Benign (No Cancer detected)**")

    st.subheader("Prediction Probability")
    st.write(pd.DataFrame(prediction_proba, columns=["Benign", "Malignant"]))

# Convert diagnosis to numeric
df["diagnosis"] = df["diagnosis"].map({"B": 0, "M": 1})

st.header("Data Visualization")
# Visualization
feature_to_plot = st.selectbox("Select a feature to visualize:", feature_names)
features = feature_to_plot

benign = df[df["diagnosis"] == 0][feature_to_plot]
malignant = df[df["diagnosis"] == 1][feature_to_plot]

# Debug: Check counts
st.write("Benign count:", len(benign))
st.write("Malignant count:", len(malignant))

fig, ax = plt.subplots()
ax.hist([benign, malignant],
        label=["Benign", "Malignant"], bins=20, alpha=0.7)
ax.set_title(f"Distribution of {feature_to_plot} by Diagnosis")
ax.set_xlabel(feature_to_plot)
ax.set_ylabel("Count")
ax.legend()

st.pyplot(fig)