"""data_loader.py
Generates a realistic synthetic house price dataset.

Usage:
    python data_loader.py
"""

import os
import numpy as np
import pandas as pd


def generate_house_data(n_rows: int = 2000, seed: int = 42) -> pd.DataFrame:
    """Create a synthetic but realistic house-price dataset."""
    rng = np.random.default_rng(seed)

    # Core numeric features
    sqft = rng.integers(600, 4500, size=n_rows)                 # total area
    bedrooms = rng.integers(1, 6, size=n_rows)
    bathrooms = rng.integers(1, 5, size=n_rows)
    age = rng.integers(0, 80, size=n_rows)                      # house age
    distance_city = rng.uniform(0.5, 35.0, size=n_rows)          # km from city center

    # Categorical-ish features
    location = rng.choice(["City", "Suburb", "Town"], size=n_rows, p=[0.30, 0.55, 0.15])
    parking = rng.choice(["None", "1", "2+"], size=n_rows, p=[0.25, 0.50, 0.25])

    # A simple, realistic pricing function with non-linearities
    base = 15000

    # Location effect
    loc_multiplier = np.where(location == "City", 1.45, np.where(location == "Suburb", 1.15, 0.95))

    # Parking effect
    parking_bonus = np.where(parking == "None", 0, np.where(parking == "1", 60000, 110000))

    # Nonlinear effects and interactions
    price = (
        base
        + (sqft * 650)                                 # area is the biggest driver
        + (bedrooms * 90000)
        + (bathrooms * 110000)
        - (age * 3500)                                  # older homes slightly cheaper
        - (distance_city * 12000)                        # far from city is cheaper
        + parking_bonus
    )

    # Location multiplier applied
    price = price * loc_multiplier

    # Add noise (market variability)
    noise = rng.normal(0, 120000, size=n_rows)
    price = price + noise

    # Prevent negative or unrealistic prices
    price = np.clip(price, 500000, None)

    # Build DataFrame
    df = pd.DataFrame({
        "sqft": sqft,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "age": age,
        "distance_city": np.round(distance_city, 2),
        "location": location,
        "parking": parking,
        "price": np.round(price, 0).astype(int)
    })

    # Introduce a few missing values (to simulate real-world data)
    miss_idx = rng.choice(n_rows, size=20, replace=False)
    df.loc[miss_idx, "distance_city"] = np.nan

    return df


def main():
    os.makedirs("data", exist_ok=True)

    df = generate_house_data(n_rows=2000, seed=42)
    out_path = "data/house_prices.csv"
    df.to_csv(out_path, index=False)

    print(f"Dataset created: {out_path}")
    print(f"Shape: {df.shape}")
    print("Sample rows:")
    print(df.head())
    print("Missing values:")
    print(df.isna().sum()[df.isna().sum() > 0])


if __name__ == "__main__":
    main()
