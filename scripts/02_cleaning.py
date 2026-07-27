"""
02_cleaning.py
Loads the raw Heart Disease CSV, performs data cleaning:
- Checks and handles missing values
- Converts categorical-like numeric columns to proper types
- Caps outliers in continuous clinical measurements using IQR
Saves cleaned data to data/processed/heart_clean.csv

Usage:
    py scripts/02_cleaning.py
"""

import pandas as pd
import numpy as np
from pathlib import Path

# ----- Paths -----
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# ----- Load Raw Data -----
raw_files = list(RAW_DIR.glob("*.csv"))
if not raw_files:
    raise FileNotFoundError("No CSV files found in data/raw/. Run 01_download_data.py first.")

raw_file = raw_files[0]
print(f"Loading data from: {raw_file.name}")
df = pd.read_csv(raw_file)

print(f"Original shape: {df.shape}")
print(f"Columns: {df.columns.tolist()}")

# ----- 1. Handle Missing Values -----
missing = df.isnull().sum()
missing_cols = missing[missing > 0]
if not missing_cols.empty:
    print("Found missing values:")
    print(missing_cols)
    # For demonstration, we'll drop rows with missing values (usually very few)
    df.dropna(inplace=True)
    print(f"Shape after dropping missing: {df.shape}")
else:
    print("No missing values found.")

# ----- 2. Identify Column Types -----
# Many columns are categorical but stored as int/float. We'll keep them as int/float
# but treat them correctly in EDA. No conversion needed for modeling.

# Continuous clinical features (where outlier capping makes sense)
continuous_cols = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']
# Binary/Categorical features (will not cap)
categorical_cols = ['sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'ca', 'thal', 'target']

# ----- 3. Cap Outliers in Continuous Features -----
print("\nCapping outliers in continuous features (IQR method)...")
for col in continuous_cols:
    if col not in df.columns:
        continue
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    n_before = ((df[col] < lower) | (df[col] > upper)).sum()
    if n_before > 0:
        df[col] = df[col].clip(lower=lower, upper=upper)
        print(f"  {col}: capped {n_before} values to [{lower:.1f}, {upper:.1f}]")
    else:
        print(f"  {col}: no outliers detected.")

# ----- 4. Ensure Reasonable Data Types -----
# Convert target to int (0/1)
if 'target' in df.columns:
    df['target'] = df['target'].astype(int)
# Keep other categorical columns as int (they represent codes)

# ----- 5. Final Check -----
print(f"\nCleaned dataset shape: {df.shape}")
print("Column types after cleaning:")
print(df.dtypes)
print("\nSummary statistics of continuous features:")
print(df[continuous_cols].describe())

# ----- Save Cleaned Data -----
output_path = PROCESSED_DIR / "heart_clean.csv"
df.to_csv(output_path, index=False)
print(f"\nSaved cleaned dataset to: {output_path}")