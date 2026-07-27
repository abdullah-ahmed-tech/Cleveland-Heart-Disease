"""
04_feature_engineering.py
Splits the cleaned Heart Disease dataset into train/test sets (stratified)
and saves them to data/processed/ for modeling.

Usage:
    py scripts/04_feature_engineering.py
"""

import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

# ----- Paths -----
BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# ----- Load Cleaned Data -----
print("Loading cleaned data...")
df = pd.read_csv(PROCESSED_DIR / "heart_clean.csv")
print(f"Shape: {df.shape}")

# ----- Separate Features and Target -----
target_col = 'target'
X = df.drop(columns=[target_col])
y = df[target_col]

# ----- Train/Test Split (Stratified) -----
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Train size: {X_train.shape}, Test size: {X_test.shape}")
print(f"Train target distribution:\n{y_train.value_counts()}")
print(f"Test target distribution:\n{y_test.value_counts()}")

# ----- Save Splits -----
X_train.to_csv(PROCESSED_DIR / "X_train.csv", index=False)
X_test.to_csv(PROCESSED_DIR / "X_test.csv", index=False)
y_train.to_csv(PROCESSED_DIR / "y_train.csv", index=False, header=True)
y_test.to_csv(PROCESSED_DIR / "y_test.csv", index=False, header=True)

print("Saved train/test splits to data/processed/.")
print("Feature engineering completed.")