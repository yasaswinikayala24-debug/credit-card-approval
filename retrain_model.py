"""
Credit Card Approval — Retrain with Balanced Class Weights
==========================================================
Re-trains a Random Forest with class_weight='balanced' to
handle the ~8:1 approved/rejected imbalance in the training data.
Saves the improved model as model.pkl.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import pickle
import warnings
warnings.filterwarnings("ignore")


# ── Step 1: Load Data ─────────────────────────────────────────
print("=" * 55)
print("Loading datasets...")
print("=" * 55)

app = pd.read_csv("data/application_record.csv")
credit = pd.read_csv("data/credit_record.csv")

print(f"Application : {app.shape[0]:,} rows")
print(f"Credit      : {credit.shape[0]:,} rows")


# ── Step 2: Clean ─────────────────────────────────────────────
print("\nCleaning data...")

app = app.drop_duplicates()
credit = credit.drop_duplicates()
app.drop(columns=["OCCUPATION_TYPE"], inplace=True)


# ── Step 3: Target Variable ───────────────────────────────────
# 1 = Approved (good credit), 0 = Rejected (bad credit)
credit["TARGET"] = credit["STATUS"].apply(
    lambda x: 1 if x in ["1", "2", "3", "4", "5"] else 0
)
credit = credit.groupby("ID").agg({"TARGET": "max"}).reset_index()
credit["TARGET"] = credit["TARGET"].replace({1: 0, 0: 1})

print("\nTarget distribution:")
print(credit["TARGET"].value_counts().to_string())
print("  1 = Approved | 0 = Rejected")


# ── Step 4: Merge ─────────────────────────────────────────────
merged = pd.merge(app, credit, on="ID", how="inner")
print(f"\nMerged dataset: {merged.shape[0]:,} rows × {merged.shape[1]} cols")


# ── Step 5: Encode Categoricals ───────────────────────────────
encoder = LabelEncoder()
cat_cols = [
    "CODE_GENDER", "FLAG_OWN_CAR", "FLAG_OWN_REALTY",
    "NAME_INCOME_TYPE", "NAME_EDUCATION_TYPE",
    "NAME_FAMILY_STATUS", "NAME_HOUSING_TYPE"
]

for col in cat_cols:
    merged[col] = encoder.fit_transform(merged[col])


# ── Step 6: Features & Target ─────────────────────────────────
X = merged.drop(["ID", "TARGET"], axis=1)
y = merged["TARGET"]

print(f"Features ({X.shape[1]}): {X.columns.tolist()}")


# ── Step 7: Train/Test Split (stratified) ─────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

print(f"\nTraining : {X_train.shape[0]:,} samples")
print(f"Testing  : {X_test.shape[0]:,} samples")


# ── Step 8: Train Balanced Random Forest ──────────────────────
print("\n" + "=" * 55)
print("Training Random Forest (class_weight='balanced')...")
print("=" * 55)

rf = RandomForestClassifier(
    n_estimators=200,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)
rf.fit(X_train, y_train)

preds = rf.predict(X_test)
accuracy = accuracy_score(y_test, preds)

print(f"\nAccuracy: {accuracy * 100:.2f}%")
print("\nClassification Report:")
print(classification_report(y_test, preds,
                            target_names=["Rejected", "Approved"]))


# ── Step 9: Save Model ────────────────────────────────────────
with open("model.pkl", "wb") as f:
    pickle.dump(rf, f)

print("✅ Balanced model saved as model.pkl")


# ── Step 10: Sanity Check ─────────────────────────────────────
print("\n" + "=" * 55)
print("Sanity Check — Test Predictions")
print("=" * 55)

test_cases = {
    "Likely REJECT (low income, young, student)": [
        0, 0, 0, 3, 30000, 3, 0, 3, 5, 20 * -365, 365, 1, 0, 0, 0, 4
    ],
    "Likely APPROVE (high income, employed, assets)": [
        1, 1, 1, 0, 200000, 4, 3, 1, 1, 35 * -365, -8 * 365, 1, 1, 1, 1, 2
    ],
}

for label, sample in test_cases.items():
    pred = rf.predict([sample])[0]
    proba = rf.predict_proba([sample])[0]
    result = "APPROVED ✅" if pred == 1 else "REJECTED ❌"
    print(f"\n  {label}")
    print(f"  → {result}  (P_reject={proba[0]:.2f}, P_approve={proba[1]:.2f})")

print("\n" + "=" * 55)
print("RETRAINING COMPLETE")
print("=" * 55)
