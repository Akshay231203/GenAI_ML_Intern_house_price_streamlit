"""app.py
Streamlit app for house price prediction.

Run:
    streamlit run app.py
"""

import os
import json
import streamlit as st

from predict import load_model, predict_price

st.set_page_config(page_title="House Price Prediction", layout="centered")

st.title("House Price Prediction")
st.caption("Demo app: predict house price using a trained model (synthetic dataset).")

# Sidebar: model status
st.sidebar.header("Model Status")
model_exists = os.path.exists("artifacts/model.joblib")
if model_exists:
    st.sidebar.success("Model found: artifacts/model.joblib")
else:
    st.sidebar.warning("Model not found. Run: python train.py")

# Load model lazily
model = load_model() if model_exists else None

# Input widgets
st.subheader("Enter house details")

col1, col2 = st.columns(2)
with col1:
    sqft = st.slider("Area (sqft)", 600, 4500, 1400, step=50)
    bedrooms = st.slider("Bedrooms", 1, 6, 3)
    bathrooms = st.slider("Bathrooms", 1, 5, 2)

with col2:
    age = st.slider("House age (years)", 0, 80, 10)
    distance_city = st.slider("Distance to city center (km)", 1.0, 35.0, 8.5, step=0.5)
    location = st.selectbox("Location", ["City", "Suburb", "Town"], index=1)
    parking = st.selectbox("Parking", ["None", "1", "2+"], index=1)

input_data = {
    "sqft": sqft,
    "bedrooms": bedrooms,
    "bathrooms": bathrooms,
    "age": age,
    "distance_city": distance_city,
    "location": location,
    "parking": parking
}

if st.button("Predict price"):
    if model is None:
        st.error("Model is not trained yet. Please run 'python train.py' first.")
    else:
        pred = predict_price(model, input_data)
        st.success(f"Estimated price: ₹ {pred:,.0f}")

st.divider()

st.subheader("Outputs")

# Show metrics if available
metrics_path = "artifacts/metrics.txt"
if os.path.exists(metrics_path):
    st.markdown("**Model metrics (from artifacts/metrics.txt):**")
    with open(metrics_path, "r") as f:
        st.code(f.read())
else:
    st.info("Metrics report not found yet. Train the model to generate it.")

st.subheader("How this demo works")
st.write(
    "1) data_loader.py generates a synthetic dataset.\n"
    "2) train.py trains a regression model and saves artifacts.\n"
    "3) app.py loads the saved model and gives predictions from UI inputs.\n"
    "4) ML Intern can automate steps 1-3 from a natural language prompt."
)
