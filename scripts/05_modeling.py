"""
05_modeling.py
Loads train/test splits, applies StandardScaler + SMOTE, and trains
Logistic Regression, Random Forest, and XGBoost.
Saves evaluation report to reports/modeling_results.txt.

Usage:
    py scripts/05_modeling.py
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix
)
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
import warnings
warnings.filterwarnings('ignore')

# ----- Paths -----
BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
REPORTS_DIR = BASE_DIR / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# ----- Load Data -----
print("Loading train/test splits...")
X_train = pd.read_csv(PROCESSED_DIR / "X_train.csv")
y_train = pd.read_csv(PROCESSED_DIR / "y_train.csv").squeeze()
X_test = pd.read_csv(PROCESSED_DIR / "X_test.csv")
y_test = pd.read_csv(PROCESSED_DIR / "y_test.csv").squeeze()

print(f"Train: {X_train.shape}, Test: {X_test.shape}")
print(f"Train target distribution:\n{y_train.value_counts()}")

# ----- Models with Pipeline (Scaler + SMOTE + Classifier) -----
models = {
    'Logistic Regression': ImbPipeline([
        ('scaler', StandardScaler()),
        ('smote', SMOTE(random_state=42)),
        ('clf', LogisticRegression(max_iter=1000, random_state=42))
    ]),
    'Random Forest': ImbPipeline([
        ('scaler', StandardScaler()),
        ('smote', SMOTE(random_state=42)),
        ('clf', RandomForestClassifier(n_estimators=100, random_state=42))
    ]),
    'XGBoost': ImbPipeline([
        ('scaler', StandardScaler()),
        ('smote', SMOTE(random_state=42)),
        ('clf', XGBClassifier(n_estimators=100, use_label_encoder=False,
                              eval_metric='logloss', random_state=42))
    ])
}

results = []

for name, model in models.items():
    print(f"\nTraining {name}...")
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc = roc_auc_score(y_test, y_proba) if y_proba is not None else np.nan
    cm = confusion_matrix(y_test, y_pred)

    results.append(f"Model: {name}")
    results.append(f"  Accuracy:  {acc:.4f}")
    results.append(f"  Precision: {prec:.4f}")
    results.append(f"  Recall:    {rec:.4f}")
    results.append(f"  F1-score:  {f1:.4f}")
    results.append(f"  ROC-AUC:   {roc:.4f}" if not np.isnan(roc) else f"  ROC-AUC:   N/A")
    results.append(f"  Confusion Matrix:\n{cm}\n")

    print(f"  {name} - Accuracy: {acc:.3f}, ROC-AUC: {roc:.3f}")

# ----- Save Report -----
report_path = REPORTS_DIR / "modeling_results.txt"
with open(report_path, "w", encoding="utf-8") as f:
    for line in results:
        f.write(line + "\n")

print("\n" + "="*60)
print("Modeling completed. Results saved to reports/modeling_results.txt")
print("="*60)
for line in results:
    print(line)