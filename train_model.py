"""
Credit Card Approval Prediction — Model Training Script
========================================================
Loads application_record.csv & credit_record.csv, preprocesses data,
trains three classifiers, compares accuracy, and saves the best model.

Datasets are NOT modified — same CSVs, same preprocessing pipeline.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")                        # non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pickle
import warnings
warnings.filterwarnings("ignore")


# ╔══════════════════════════════════════════════════════════════╗
# ║  STEP 1 — Load Datasets                                     ║
# ╚══════════════════════════════════════════════════════════════╝

print("=" * 60)
print("STEP 1 — Loading Datasets")
print("=" * 60)

app = pd.read_csv("data/application_record.csv")
credit = pd.read_csv("data/credit_record.csv")

print(f"Application records : {app.shape[0]:,} rows × {app.shape[1]} cols")
print(f"Credit records      : {credit.shape[0]:,} rows × {credit.shape[1]} cols")

print("\n── Application Dataset (first 5 rows) ──")
print(app.head())

print("\n── Credit Dataset (first 5 rows) ──")
print(credit.head())


# ╔══════════════════════════════════════════════════════════════╗
# ║  STEP 2 — Exploratory Data Analysis (EDA)                   ║
# ╚══════════════════════════════════════════════════════════════╝

print("\n" + "=" * 60)
print("STEP 2 — Exploratory Data Analysis")
print("=" * 60)

# Dataset info
print("\n── Application Dataset Info ──")
app.info()

print("\n── Statistical Summary ──")
print(app.describe())

# Missing values
print("\n── Missing Values (Application) ──")
print(app.isnull().sum())
print(f"\n── Missing Values (Credit) ──")
print(credit.isnull().sum())

# Duplicates
print(f"\nDuplicate rows in Application : {app.duplicated().sum():,}")
print(f"Duplicate rows in Credit      : {credit.duplicated().sum():,}")

# Data types
print("\n── Data Types (Application) ──")
print(app.dtypes)

# ── Visualizations ────────────────────────────────────────────
print("\nGenerating EDA plots...")

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

sns.countplot(x="CODE_GENDER", data=app, ax=axes[0], palette="viridis")
axes[0].set_title("Gender Distribution")

sns.countplot(x="NAME_INCOME_TYPE", data=app, ax=axes[1], palette="magma")
axes[1].set_title("Income Type Distribution")
axes[1].tick_params(axis="x", rotation=45)

sns.countplot(x="NAME_EDUCATION_TYPE", data=app, ax=axes[2], palette="coolwarm")
axes[2].set_title("Education Level Distribution")
axes[2].tick_params(axis="x", rotation=45)

plt.tight_layout()
plt.savefig("static/images/eda_distributions.png", dpi=120)
plt.close()

# Correlation heatmap
numeric_app = app.copy()
encoder = LabelEncoder()
for col in numeric_app.select_dtypes(include="object").columns:
    numeric_app[col] = encoder.fit_transform(numeric_app[col].astype(str))

plt.figure(figsize=(12, 8))
sns.heatmap(numeric_app.corr(), cmap="coolwarm", annot=False, linewidths=0.5)
plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig("static/images/correlation_heatmap.png", dpi=120)
plt.close()

# Pair plot (selected features)
pair_data = numeric_app[["AMT_INCOME_TOTAL", "CNT_CHILDREN",
                          "CNT_FAM_MEMBERS", "DAYS_BIRTH"]]
pair_fig = sns.pairplot(pair_data, diag_kind="kde", plot_kws={"alpha": 0.4})
pair_fig.savefig("static/images/pair_plot.png", dpi=100)
plt.close("all")

print("EDA plots saved to static/images/")


# ╔══════════════════════════════════════════════════════════════╗
# ║  STEP 3 — Data Cleaning                                     ║
# ╚══════════════════════════════════════════════════════════════╝

print("\n" + "=" * 60)
print("STEP 3 — Data Cleaning")
print("=" * 60)

# Remove duplicates
app = app.drop_duplicates()
credit = credit.drop_duplicates()
print(f"After dedup — Application : {app.shape[0]:,} rows")
print(f"After dedup — Credit      : {credit.shape[0]:,} rows")

# Drop OCCUPATION_TYPE (too many missing values)
app.drop(columns=["OCCUPATION_TYPE"], inplace=True)
print("Dropped column: OCCUPATION_TYPE (high null %)")

print("\n── Missing Values After Cleaning ──")
print(app.isnull().sum())


# ╔══════════════════════════════════════════════════════════════╗
# ║  STEP 4 — Create Target Variable                            ║
# ╚══════════════════════════════════════════════════════════════╝

print("\n" + "=" * 60)
print("STEP 4 — Creating Target Variable")
print("=" * 60)

# STATUS values 1–5 indicate bad credit → mark as 1, then flip
credit["TARGET"] = credit["STATUS"].apply(
    lambda x: 1 if x in ["1", "2", "3", "4", "5"] else 0
)

# One record per customer (worst status wins)
credit = credit.groupby("ID").agg({"TARGET": "max"}).reset_index()

# Flip: bad credit (1) → Rejected (0), good credit (0) → Approved (1)
credit["TARGET"] = credit["TARGET"].replace({1: 0, 0: 1})

print("Target distribution:")
print(credit["TARGET"].value_counts())
print("  1 = Approved (good credit)")
print("  0 = Rejected (bad credit)")


# ╔══════════════════════════════════════════════════════════════╗
# ║  STEP 5 — Merge Datasets                                    ║
# ╚══════════════════════════════════════════════════════════════╝

print("\n" + "=" * 60)
print("STEP 5 — Merging Datasets")
print("=" * 60)

merged = pd.merge(app, credit, on="ID", how="inner")
print(f"Merged dataset : {merged.shape[0]:,} rows × {merged.shape[1]} cols")
print(f"\nTarget distribution after merge:")
print(merged["TARGET"].value_counts())


# ╔══════════════════════════════════════════════════════════════╗
# ║  STEP 6 — Encode Categorical Columns                        ║
# ╚══════════════════════════════════════════════════════════════╝

print("\n" + "=" * 60)
print("STEP 6 — Encoding Categorical Columns")
print("=" * 60)

encoder = LabelEncoder()
categorical_columns = [
    "CODE_GENDER",
    "FLAG_OWN_CAR",
    "FLAG_OWN_REALTY",
    "NAME_INCOME_TYPE",
    "NAME_EDUCATION_TYPE",
    "NAME_FAMILY_STATUS",
    "NAME_HOUSING_TYPE"
]

for col in categorical_columns:
    merged[col] = encoder.fit_transform(merged[col])
    print(f"  Encoded: {col}")

print("\n── Encoded Dataset (first 5 rows) ──")
print(merged.head())


# ╔══════════════════════════════════════════════════════════════╗
# ║  STEP 7 — Feature Selection & Train/Test Split              ║
# ╚══════════════════════════════════════════════════════════════╝

print("\n" + "=" * 60)
print("STEP 7 — Feature Selection & Train/Test Split")
print("=" * 60)

X = merged.drop(["ID", "TARGET"], axis=1)
y = merged["TARGET"]

print(f"Features ({X.shape[1]}): {X.columns.tolist()}")
print(f"Feature matrix shape : {X.shape}")
print(f"Target vector shape  : {y.shape}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

print(f"\nTraining set : {X_train.shape[0]:,} samples")
print(f"Testing set  : {X_test.shape[0]:,} samples")


# ╔══════════════════════════════════════════════════════════════╗
# ║  STEP 8 — Model Training & Comparison                       ║
# ╚══════════════════════════════════════════════════════════════╝

print("\n" + "=" * 60)
print("STEP 8 — Training Models")
print("=" * 60)

results = {}

# ── 8.1  Logistic Regression ──────────────────────────────────
print("\n▸ Training Logistic Regression...")
log_model = LogisticRegression(max_iter=1000)
log_model.fit(X_train, y_train)
log_pred = log_model.predict(X_test)
log_acc = accuracy_score(y_test, log_pred)
results["Logistic Regression"] = {"model": log_model, "accuracy": log_acc}
print(f"  Accuracy: {log_acc * 100:.2f}%")

# ── 8.2  Decision Tree ────────────────────────────────────────
print("\n▸ Training Decision Tree...")
dt_model = DecisionTreeClassifier(random_state=42)
dt_model.fit(X_train, y_train)
dt_pred = dt_model.predict(X_test)
dt_acc = accuracy_score(y_test, dt_pred)
results["Decision Tree"] = {"model": dt_model, "accuracy": dt_acc}
print(f"  Accuracy: {dt_acc * 100:.2f}%")

# ── 8.3  Random Forest ────────────────────────────────────────
print("\n▸ Training Random Forest...")
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)
rf_acc = accuracy_score(y_test, rf_pred)
results["Random Forest"] = {"model": rf_model, "accuracy": rf_acc}
print(f"  Accuracy: {rf_acc * 100:.2f}%")


# ╔══════════════════════════════════════════════════════════════╗
# ║  STEP 9 — Accuracy Comparison & Best Model Selection        ║
# ╚══════════════════════════════════════════════════════════════╝

print("\n" + "=" * 60)
print("STEP 9 — Model Accuracy Comparison")
print("=" * 60)

print(f"\n  {'Model':<25} {'Accuracy':>10}")
print("  " + "-" * 37)
for name, data in results.items():
    print(f"  {name:<25} {data['accuracy']*100:>9.2f}%")

# Auto-select the best model
best_name = max(results, key=lambda k: results[k]["accuracy"])
best_model = results[best_name]["model"]
best_acc = results[best_name]["accuracy"]

print(f"\n  🏆 Best Model: {best_name} ({best_acc*100:.2f}%)")

# Detailed classification report for best model
best_pred = best_model.predict(X_test)
print(f"\n── Classification Report ({best_name}) ──")
print(classification_report(y_test, best_pred,
                            target_names=["Rejected", "Approved"]))


# ╔══════════════════════════════════════════════════════════════╗
# ║  STEP 10 — Save Best Model                                  ║
# ╚══════════════════════════════════════════════════════════════╝

print("=" * 60)
print("STEP 10 — Saving Best Model")
print("=" * 60)

with open("model.pkl", "wb") as f:
    pickle.dump(best_model, f)

print(f"\n✅ {best_name} model saved as model.pkl")
print(f"   Accuracy: {best_acc*100:.2f}%")
print(f"   Features: {X.columns.tolist()}")

# Save training summary to file
with open("training_results.txt", "w") as f:
    f.write("Credit Card Approval — Training Results\n")
    f.write("=" * 45 + "\n\n")
    for name, data in results.items():
        f.write(f"{name}: {data['accuracy']*100:.2f}%\n")
    f.write(f"\nBest Model: {best_name} ({best_acc*100:.2f}%)\n")
    f.write(f"Features: {X.columns.tolist()}\n")

print("   Results saved to training_results.txt")
print("\n" + "=" * 60)
print("TRAINING COMPLETE")
print("=" * 60)
