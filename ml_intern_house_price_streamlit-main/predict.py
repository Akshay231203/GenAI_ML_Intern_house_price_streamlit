"""predict.py
Small helper for inference. Used by Streamlit app.

Usage:
    python predict.py
"""

import joblib
import pandas as pd

MODEL_PATH = "artifacts/model.joblib"


def load_model(path: str = MODEL_PATH):
    return joblib.load(path)


def predict_price(model, input_dict: dict) -> float:
    df = pd.DataFrame([input_dict])
    pred = model.predict(df)[0]
    return float(pred)


def main():
    model = load_model()

    sample = {
        "sqft": 1400,
        "bedrooms": 3,
        "bathrooms": 2,
        "age": 10,
        "distance_city": 8.5,
        "location": "Suburb",
        "parking": "1"
    }

    price = predict_price(model, sample)
    print(f"Sample prediction: {price:,.0f}")


if __name__ == "__main__":
    main()
