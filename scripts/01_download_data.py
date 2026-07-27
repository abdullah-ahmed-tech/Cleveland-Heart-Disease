"""
01_download_data.py
Downloads the Heart Disease dataset from Kaggle (Cleveland) and performs quick inspection.

Usage:
    py scripts/01_download_data.py
"""

import os
import shutil
import pandas as pd
import kagglehub
from pathlib import Path

# ----- Path Setup -----
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DATA_DIR = BASE_DIR / "data" / "processed"

RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

def download_heart_data():
    """
    Downloads the Heart Disease Dataset (Cleveland) via kagglehub
    and copies CSV files to data/raw/.
    """
    print("Downloading Heart Disease dataset...")
    # Use the common dataset: "heart-disease-uci" or "johnsmith88/heart-disease-dataset"
    temp_path = kagglehub.dataset_download("johnsmith88/heart-disease-dataset")
    print(f"Downloaded to: {temp_path}")

    copied_count = 0
    for file in Path(temp_path).glob("*.csv"):
        dest = RAW_DATA_DIR / file.name
        if not dest.exists():
            shutil.copy2(file, dest)
            copied_count += 1
            print(f"   Copied: {file.name}")

    if copied_count == 0:
        print("Already present.")
    else:
        print(f"{copied_count} CSV file(s) copied to data/raw/.")

def quick_inspect():
    """Reads each CSV and prints info."""
    print("\n===== Quick Inspection =====")
    csv_files = sorted(RAW_DATA_DIR.glob("*.csv"))
    if not csv_files:
        print("No CSV files found.")
        return

    for file in csv_files:
        print(f"\n--- {file.name} ---")
        try:
            df = pd.read_csv(file)
            print(f"Shape: {df.shape}")
            print(f"Columns: {df.columns.tolist()}")
            print(df.head(3).to_string(index=False))
            missing = df.isnull().sum()
            missing_cols = missing[missing > 0]
            if not missing_cols.empty:
                print("Missing values:")
                for col, cnt in missing_cols.items():
                    print(f"   - {col}: {cnt} ({cnt/len(df)*100:.1f}%)")
            else:
                print("No missing values.")
            if 'target' in df.columns:
                print("\nTarget distribution:")
                print(df['target'].value_counts())
        except Exception as e:
            print(f"Error: {e}")

def main():
    download_heart_data()
    quick_inspect()
    print("\nDone.")

if __name__ == "__main__":
    main()