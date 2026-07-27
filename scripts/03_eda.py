"""
03_eda.py
Exploratory Data Analysis on cleaned Heart Disease dataset.
Generates visualizations showing relationships between features and target,
saving figures to reports/figures/.

Usage:
    py scripts/03_eda.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# ----- Style & Paths -----
sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 150
plt.rcParams['savefig.dpi'] = 150

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
REPORTS_DIR = BASE_DIR / "reports" / "figures"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# ----- Load Cleaned Data -----
print("Loading cleaned data...")
df = pd.read_csv(PROCESSED_DIR / "heart_clean.csv")
print(f"Shape: {df.shape}")
print(f"Target distribution:\n{df['target'].value_counts()}")

# Define feature groups
cont_features = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']
cat_features = ['sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'ca', 'thal']

# Map numeric codes to labels for better visualization
sex_map = {0: 'Female', 1: 'Male'}
target_map = {0: 'No Disease', 1: 'Disease'}
df['sex_label'] = df['sex'].map(sex_map)
df['target_label'] = df['target'].map(target_map)

# ================== 1. Age Distribution by Target ==================
def plot_age_distribution():
    fig, ax = plt.subplots(figsize=(10, 5))
    for label, color in zip(['No Disease', 'Disease'], ['seagreen', 'tomato']):
        subset = df[df['target_label'] == label]
        ax.hist(subset['age'], bins=20, alpha=0.6, label=label, color=color)
    ax.set_title('Age Distribution by Heart Disease Status')
    ax.set_xlabel('Age')
    ax.set_ylabel('Count')
    ax.legend()
    path = REPORTS_DIR / '01_age_distribution.png'
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {path.name}")

plot_age_distribution()

# ================== 2. Categorical Features vs Target ==================
def plot_categorical_features():
    fig, axes = plt.subplots(2, 4, figsize=(18, 10))
    axes = axes.flatten()
    for i, col in enumerate(cat_features):
        ax = axes[i]
        # Compute proportion of disease per category
        crosstab = pd.crosstab(df[col], df['target'], normalize='index') * 100
        crosstab.columns = ['No Disease', 'Disease']
        crosstab.plot(kind='bar', stacked=True, color=['seagreen', 'tomato'], ax=ax)
        ax.set_title(f'{col} vs Disease')
        ax.set_xlabel(col)
        ax.set_ylabel('Percentage')
        ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
        if i > 0:
            ax.legend().remove()
    # Remove empty subplots if any
    for j in range(i+1, len(axes)):
        fig.delaxes(axes[j])
    fig.tight_layout()
    path = REPORTS_DIR / '02_categorical_vs_target.png'
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {path.name}")

plot_categorical_features()

# ================== 3. Continuous Features vs Target ==================
def plot_continuous_boxplots():
    fig, axes = plt.subplots(1, 5, figsize=(20, 6))
    for i, col in enumerate(cont_features):
        ax = axes[i]
        sns.boxplot(x='target_label', y=col, data=df, palette=['seagreen','tomato'], ax=ax)
        ax.set_title(col)
        ax.set_xlabel('')
    fig.tight_layout()
    path = REPORTS_DIR / '03_continuous_boxplots.png'
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {path.name}")

plot_continuous_boxplots()

# ================== 4. Correlation Heatmap ==================
def plot_correlation():
    # Select all numeric columns (including binary/categorical codes)
    corr_cols = cont_features + cat_features + ['target']
    corr = df[corr_cols].corr()
    fig, ax = plt.subplots(figsize=(12, 10))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, cmap='coolwarm', center=0,
                square=True, linewidths=.5, ax=ax, fmt='.2f')
    ax.set_title('Correlation Matrix (All Numeric Features)')
    path = REPORTS_DIR / '04_correlation_heatmap.png'
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {path.name}")

plot_correlation()

# ================== 5. Gender & Age Group ==================
def plot_gender_age():
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    # Disease count by gender
    gender_counts = df.groupby(['sex_label','target_label']).size().unstack()
    gender_counts.plot(kind='bar', stacked=True, color=['seagreen','tomato'], ax=axes[0])
    axes[0].set_title('Heart Disease by Gender')
    axes[0].set_xlabel('Gender')
    axes[0].set_ylabel('Count')
    axes[0].set_xticklabels(axes[0].get_xticklabels(), rotation=0)
    # Age groups
    df['age_group'] = pd.cut(df['age'], bins=[29,40,50,60,70,80], labels=['30-39','40-49','50-59','60-69','70-79'])
    age_group_counts = df.groupby(['age_group','target_label']).size().unstack()
    age_group_counts.plot(kind='bar', stacked=True, color=['seagreen','tomato'], ax=axes[1])
    axes[1].set_title('Heart Disease by Age Group')
    axes[1].set_xlabel('Age Group')
    axes[1].set_ylabel('Count')
    axes[1].set_xticklabels(axes[1].get_xticklabels(), rotation=0)
    fig.tight_layout()
    path = REPORTS_DIR / '05_gender_age.png'
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {path.name}")

plot_gender_age()

print("\nEDA completed. All figures saved to reports/figures/.")