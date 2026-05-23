"""train.py
Trains a house price regression model and saves artifacts.

Usage:
    python train.py

Artifacts:
- artifacts/model.joblib
- artifacts/feature_columns.json
- artifacts/metrics.txt
"""

import os
import json
import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor


RANDOM_STATE = 42


def load_config(path: str = "config.json") -> dict:
    with open(path, "r") as f:
        return json.load(f)


def build_pipeline(model):
    """Preprocess + model in a single pipeline."""
    numeric_features = ["sqft", "bedrooms", "bathrooms", "age", "distance_city"]
    categorical_features = ["location", "parking"]

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median"))
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )

    pipe = Pipeline(steps=[
        ("preprocess", preprocessor),
        ("model", model)
    ])

    return pipe, (numeric_features + categorical_features)


def evaluate(y_true, y_pred) -> dict:
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    return {
        "MAE": float(mae),
        "RMSE": float(rmse),
        "R2": float(r2)
    }


def main():
    cfg = load_config()
    dataset_path = cfg["dataset_path"]
    target = cfg["target_column"]

    df = pd.read_csv(dataset_path)

    X = df.drop(columns=[target])
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=cfg["test_size"], random_state=cfg["random_state"]
    )

    # Baseline model
    baseline_model = LinearRegression()
    baseline_pipe, feature_cols = build_pipeline(baseline_model)
    baseline_pipe.fit(X_train, y_train)
    baseline_pred = baseline_pipe.predict(X_test)
    baseline_metrics = evaluate(y_test, baseline_pred)

    # Main model
    rf_model = RandomForestRegressor(
        n_estimators=300,
        max_depth=None,
        random_state=cfg["random_state"],
        n_jobs=-1
    )

    model_pipe, feature_cols = build_pipeline(rf_model)
    model_pipe.fit(X_train, y_train)
    pred = model_pipe.predict(X_test)
    metrics = evaluate(y_test, pred)

    # Save artifacts
    os.makedirs(cfg["artifacts_dir"], exist_ok=True)
    joblib.dump(model_pipe, os.path.join(cfg["artifacts_dir"], "model.joblib"))

    with open(os.path.join(cfg["artifacts_dir"], "feature_columns.json"), "w") as f:
        json.dump(feature_cols, f, indent=2)

    report_path = os.path.join(cfg["artifacts_dir"], "metrics.txt")
    with open(report_path, "w") as f:
        f.write("HOUSE PRICE PREDICTION - METRICS\n")
        f.write("=" * 60 + "\n\n")

        f.write("Baseline (LinearRegression)\n")
        for k, v in baseline_metrics.items():
            f.write(f"  {k}: {v:.4f}\n")
        f.write("\n")

        f.write("Model (RandomForestRegressor)\n")
        for k, v in metrics.items():
            f.write(f"  {k}: {v:.4f}\n")
        f.write("\n")

        f.write("Notes:\n")
        f.write("- Lower MAE/RMSE is better. Higher R2 is better.\n")
        f.write("- Dataset is synthetic; numbers are for demo purposes.\n")

    print("Training complete.")
    print(f"Saved model to: {os.path.join(cfg['artifacts_dir'], 'model.joblib')}")
    print(f"Saved metrics to: {report_path}")


if __name__ == "__main__":
    main()
