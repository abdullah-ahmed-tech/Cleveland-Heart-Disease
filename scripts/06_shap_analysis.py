"""
06_shap_analysis.py
Trains an XGBoost model on the Heart Disease data, computes SHAP values,
and generates explanation plots saved in reports/figures/.

Usage:
    py scripts/06_shap_analysis.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap
from xgboost import XGBClassifier
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# ----- Paths -----
BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
REPORTS_DIR = BASE_DIR / "reports" / "figures"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# ----- Load Data -----
print("Loading train/test splits...")
X_train = pd.read_csv(PROCESSED_DIR / "X_train.csv")
y_train = pd.read_csv(PROCESSED_DIR / "y_train.csv").squeeze()
X_test = pd.read_csv(PROCESSED_DIR / "X_test.csv")
y_test = pd.read_csv(PROCESSED_DIR / "y_test.csv").squeeze()

feature_names = X_train.columns.tolist()

# ----- Preprocess and Train XGBoost (replicate pipeline) -----
print("Scaling and applying SMOTE...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

sm = SMOTE(random_state=42)
X_train_sm, y_train_sm = sm.fit_resample(X_train_scaled, y_train)

print("Training XGBoost...")
model = XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss', random_state=42)
model.fit(X_train_sm, y_train_sm)

# ----- SHAP Explanation -----
print("Computing SHAP values...")
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test_scaled)

# ----- 1. Bar Plot -----
plt.figure()
shap.summary_plot(shap_values, X_test_scaled, plot_type="bar", show=False, feature_names=feature_names)
plt.title("SHAP Feature Importance (Heart Disease Prediction)")
plt.tight_layout()
path = REPORTS_DIR / 'shap_bar_importance.png'
plt.savefig(path, dpi=150, bbox_inches='tight')
plt.close()
print(f"Saved: {path.name}")

# ----- 2. Summary Dot Plot -----
plt.figure()
shap.summary_plot(shap_values, X_test_scaled, show=False, feature_names=feature_names)
plt.title("SHAP Summary Plot")
plt.tight_layout()
path = REPORTS_DIR / 'shap_summary_dot.png'
plt.savefig(path, dpi=150, bbox_inches='tight')
plt.close()
print(f"Saved: {path.name}")

# ----- 3. Dependence Plots for Top 3 Features -----
mean_shap = np.abs(shap_values).mean(axis=0)
top_indices = np.argsort(-mean_shap)[:3]
top_features = [feature_names[i] for i in top_indices]
print(f"Top 3 influential features: {top_features}")

for i, feat_idx in enumerate(top_indices):
    plt.figure()
    shap.dependence_plot(feat_idx, shap_values, X_test_scaled, feature_names=feature_names, show=False)
    plt.title(f"SHAP Dependence: {top_features[i]}")
    plt.tight_layout()
    path = REPORTS_DIR / f"shap_dependence_{top_features[i]}.png"
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {path.name}")

print("\nSHAP analysis completed. All plots saved to reports/figures/.")