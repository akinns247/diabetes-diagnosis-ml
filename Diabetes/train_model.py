"""
Baseline model: predict diabetes risk from patient health indicators.
Focus: interpretability — logistic regression was chosen specifically
because its coefficients are directly readable as "this factor raises or
lowers risk," which a baseline model prioritizing interpretability should be.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
import matplotlib.pyplot as plt

df = pd.read_csv("diabetes_clean.csv")

FEATURES = [
    "pregnancies", "glucose", "blood_pressure", "skin_thickness",
    "insulin", "bmi", "diabetes_pedigree", "age",
]
TARGET = "outcome"

X = df[FEATURES]
y = df[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# --- Naive baseline ---
dummy = DummyClassifier(strategy="most_frequent", random_state=42)
dummy.fit(X_train_scaled, y_train)
dummy_pred = dummy.predict(X_test_scaled)

# --- Logistic Regression (interpretable baseline) ---
model = LogisticRegression(random_state=42, max_iter=1000)
model.fit(X_train_scaled, y_train)
pred = model.predict(X_test_scaled)
pred_proba = model.predict_proba(X_test_scaled)[:, 1]


def report(name, y_true, y_pred, y_proba=None):
    print(f"\n--- {name} ---")
    print(f"Accuracy:  {accuracy_score(y_true, y_pred):.3f}")
    print(f"Precision: {precision_score(y_true, y_pred, zero_division=0):.3f}")
    print(f"Recall:    {recall_score(y_true, y_pred, zero_division=0):.3f}")
    print(f"F1 score:  {f1_score(y_true, y_pred, zero_division=0):.3f}")
    if y_proba is not None:
        print(f"ROC-AUC:   {roc_auc_score(y_true, y_proba):.3f}")


report("Naive baseline (always predict majority class)", y_test, dummy_pred)
report("Logistic Regression", y_test, pred, pred_proba)

cm = confusion_matrix(y_test, pred)
print("\n--- Confusion matrix (Logistic Regression) ---")
print(cm)

print("\n--- Full classification report ---")
print(classification_report(y_test, pred, target_names=["No diabetes", "Diabetes"]))

# --- Interpretability: feature coefficients ---
coef_df = pd.DataFrame({
    "feature": FEATURES,
    "coefficient": model.coef_[0]
}).sort_values("coefficient", key=abs, ascending=False)
print("\n--- Feature importance (logistic regression coefficients) ---")
print(coef_df.to_string(index=False))

# --- Confusion matrix chart ---
fig, ax = plt.subplots(figsize=(4.5, 4))
im = ax.imshow(cm, cmap="Blues")
ax.set_xticks([0, 1]); ax.set_xticklabels(["No diabetes", "Diabetes"])
ax.set_yticks([0, 1]); ax.set_yticklabels(["No diabetes", "Diabetes"])
ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
ax.set_title("Confusion Matrix — Logistic Regression")
for i in range(2):
    for j in range(2):
        ax.text(j, i, cm[i, j], ha="center", va="center",
                 color="white" if cm[i, j] > cm.max() / 2 else "black")
plt.colorbar(im)
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)

# --- Feature importance chart ---
fig2, ax2 = plt.subplots(figsize=(6, 4))
colors = ["#DC2626" if c > 0 else "#2563EB" for c in coef_df["coefficient"]]
ax2.barh(coef_df["feature"], coef_df["coefficient"], color=colors)
ax2.set_xlabel("Coefficient (standardized)")
ax2.set_title("Feature Importance — red raises risk, blue lowers it")
ax2.axvline(0, color="black", linewidth=0.8)
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=150)
print("\nSaved confusion_matrix.png and feature_importance.png")
