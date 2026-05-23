# House Price Prediction (Streamlit) — ML Intern Demo

This is a small end-to-end project for **House Price Prediction** (dummy/synthetic dataset) with a **Streamlit UI**.
It’s designed to be a clean demo for Hugging Face **ML Intern**: Natural language → generate code → train model → run app.

---

## Project structure

```
ml_intern_house_price_streamlit/
├── app.py                 # Streamlit UI
├── data_loader.py          # Generates synthetic house price dataset
├── train.py                # Trains model, writes metrics, saves artifacts
├── predict.py              # Small helper for prediction (used by app)
├── config.json             # Configuration
├── requirements.txt        # Dependencies
├── prompts.txt             # Ready-to-paste ML Intern prompts
├── README.md               # This file
├── data/                   # Dataset folder (created by data_loader.py)
│   └── house_prices.csv
└── artifacts/              # Saved model + metrics (created by train.py)
    ├── model.joblib
    ├── feature_columns.json
    └── metrics.txt
```

---

## Quick start (manual)

### 1) Create virtual environment

**PowerShell (Windows):**
```powershell
python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### 2) Install dependencies
```powershell
pip install -r requirements.txt
```

### 3) Generate dataset
```powershell
python data_loader.py
```

### 4) Train model
```powershell
python train.py
```

### 5) Run Streamlit app
```powershell
streamlit run app.py
```

---

## ML Intern demo (recommended)

1) Start ML Intern from this folder:
```powershell
ml-intern
```

2) Paste prompts from `prompts.txt`.

---

## What you will see

- A trained model saved to `artifacts/model.joblib`
- A metrics report saved to `artifacts/metrics.txt`
- A Streamlit UI where you can adjust house features and get a predicted price

---

## Notes

- This dataset is synthetic but realistic (non-linear + noise).
- The project is intentionally small and fast to run (good for demos).
