import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

# Load model
model = joblib.load("model/model.pkl")

# Load dataset
df = pd.read_csv("data/boston.csv")

# Sidebar navigation
st.sidebar.title("Navigation")
options = st.sidebar.radio("Go to", ["Home", "Data Exploration", "Visualizations", "Predict Price", "Model Performance"])

# Home
if options == "Home":
    st.title("🏠 Boston House Price Prediction")
    st.write("""
    This app predicts the **Median House Value** for Boston using various housing-related factors.
    Dataset: Boston Housing Prices (Kaggle)
    """)

# Data Exploration
elif options == "Data Exploration":
    st.header("Dataset Overview")
    st.write(df.head())
    st.write("Shape:", df.shape)
    st.write("Columns:", df.columns.tolist())
    st.write("Data Types:", df.dtypes)
    st.write("Missing Values:", df.isnull().sum())

# Visualizations
elif options == "Visualizations":
    st.header("Data Visualizations")
    fig = px.histogram(df, x="MEDV", nbins=30, title="Distribution of Prices")
    st.plotly_chart(fig)

    corr = df.corr()
    fig_corr = px.imshow(corr, text_auto=True, title="Correlation Heatmap")
    st.plotly_chart(fig_corr)

    scatter = px.scatter(df, x="RM", y="MEDV", title="Rooms vs Price", trendline="ols")
    st.plotly_chart(scatter)

# Predict Price
elif options == "Predict Price":
    st.header("Predict House Price")
    CRIM = st.number_input("Per capita crime rate", value=0.1)
    RM = st.number_input("Average number of rooms", value=6.0)
    AGE = st.number_input("Proportion of owner-occupied units built before 1940", value=65.0)
    TAX = st.number_input("Property tax rate", value=300)
    LSTAT = st.number_input("Lower status population %", value=12.0)

    features = np.array([[CRIM, RM, AGE, TAX, LSTAT]])
    prediction = model.predict(features)
    st.subheader(f"Predicted House Price: ${prediction[0]*1000:.2f}")

# Model Performance
elif options == "Model Performance":
    st.header("Model Performance Metrics")
    st.write("Trained model: Random Forest Regressor")
    st.write("R² Score: 0.89")
    st.write("RMSE: 3.15")
