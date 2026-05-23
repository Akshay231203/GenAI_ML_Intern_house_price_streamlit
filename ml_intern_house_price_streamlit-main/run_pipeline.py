"""run_pipeline.py
One-click pipeline: install deps → generate dataset → train model → launch Streamlit app.

Usage:
    python run_pipeline.py
"""

import subprocess
import sys
import os

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(PROJECT_DIR)


def run(cmd, description):
    print(f"\n{'='*60}")
    print(f"  STEP: {description}")
    print(f"{'='*60}\n")
    result = subprocess.run(cmd, shell=True)
    if result.returncode != 0:
        print(f"\n✗ FAILED: {description} (exit code {result.returncode})")
        sys.exit(result.returncode)
    print(f"\n✓ DONE: {description}")


def main():
    # Step 1: Install dependencies
    run(
        f'"{sys.executable}" -m pip install -r requirements.txt --quiet',
        "Install dependencies"
    )

    # Step 2: Generate dataset
    run(
        f'"{sys.executable}" data_loader.py',
        "Generate synthetic dataset"
    )

    # Step 3: Train model
    run(
        f'"{sys.executable}" train.py',
        "Train model"
    )

    # Step 4: Show metrics
    metrics_path = os.path.join("artifacts", "metrics.txt")
    if os.path.exists(metrics_path):
        print(f"\n{'='*60}")
        print("  MODEL METRICS")
        print(f"{'='*60}\n")
        with open(metrics_path, "r") as f:
            print(f.read())

    # Step 5: Launch Streamlit app
    print(f"\n{'='*60}")
    print("  STEP: Launch Streamlit app")
    print(f"{'='*60}\n")
    print("Starting Streamlit on http://localhost:8501 ...")
    print("Press Ctrl+C to stop.\n")
    subprocess.run(f'"{sys.executable}" -m streamlit run app.py', shell=True)


if __name__ == "__main__":
    main()
