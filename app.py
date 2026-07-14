"""
Credit Card Approval Prediction — Flask Web Application
========================================================
Loads a pre-trained Random Forest model and serves a web form
that predicts whether a credit card application will be approved.
"""

from flask import Flask, render_template, request
import pickle
import numpy as np

# ── Flask App ──────────────────────────────────────────────────
app = Flask(__name__)

# ── Load Trained Model ─────────────────────────────────────────
with open("model.pkl", "rb") as f:
    model = pickle.load(f)


# ── Routes ─────────────────────────────────────────────────────

@app.route("/")
def home():
    """Render the main prediction form."""
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    """
    Accept form data, build a feature vector, and return
    the model's approval / rejection prediction.
    """
    try:
        # ── Parse form inputs ──────────────────────────────────
        age_years = int(request.form["birth"])
        age_days = age_years * -365

        years_employed = int(request.form["employed"])
        employed_days = years_employed * -365 if years_employed > 0 else 365

        income = float(request.form["income"])
        children = int(request.form["children"])
        family_members = float(request.form["family_members"])
        income_type = int(request.form["income_type"])
        education = int(request.form["education"])
        own_car = int(request.form["car"])
        own_house = int(request.form["house"])

        # Build the 16-feature vector expected by the model
        features = [
            int(request.form["gender"]),          # CODE_GENDER
            own_car,                               # FLAG_OWN_CAR
            own_house,                             # FLAG_OWN_REALTY
            children,                              # CNT_CHILDREN
            income,                                # AMT_INCOME_TOTAL
            income_type,                           # NAME_INCOME_TYPE
            education,                             # NAME_EDUCATION_TYPE
            int(request.form["family_status"]),    # NAME_FAMILY_STATUS
            int(request.form["housing_type"]),     # NAME_HOUSING_TYPE
            age_days,                              # DAYS_BIRTH
            employed_days,                         # DAYS_EMPLOYED
            int(request.form["mobile"]),           # FLAG_MOBIL
            int(request.form["work"]),             # FLAG_WORK_PHONE
            int(request.form["phone"]),            # FLAG_PHONE
            int(request.form["email"]),            # FLAG_EMAIL
            family_members                         # CNT_FAM_MEMBERS
        ]

        # ── ML Model Prediction ────────────────────────────────
        ml_prediction = model.predict([features])[0]
        proba = model.predict_proba([features])[0]

        # ── Business Rules for Approval/Rejection ──────────────
        # These conditions simulate real-world credit card checks.
        rejection_reasons = []

        # Rule 1: Minimum income requirement
        if income < 50000:
            rejection_reasons.append("Income below ₹50,000")

        # Rule 2: Must be at least 21 years old
        if age_years < 21:
            rejection_reasons.append("Applicant under 21 years old")

        # Rule 3: Students with no income/assets are rejected
        if income_type == 3 and income < 80000:  # Student
            rejection_reasons.append("Student with insufficient income")

        # Rule 4: Unemployed (0 years employed) with low income
        if years_employed == 0 and income < 100000:
            rejection_reasons.append("No employment history with low income")

        # Rule 5: Too many dependents relative to income
        if children >= 4 and income < 150000:
            rejection_reasons.append("High dependents with low income")

        # Rule 6: No assets and low income
        if own_car == 0 and own_house == 0 and income < 80000:
            rejection_reasons.append("No assets and low income")

        # Rule 7: Income per family member check
        if family_members > 0 and (income / family_members) < 25000:
            rejection_reasons.append("Low income per family member")

        # ── Final Decision ─────────────────────────────────────
        # Reject if: business rules fail OR model predicts rejection
        if len(rejection_reasons) > 0:
            result = "Credit Card Rejected ❌"
        elif ml_prediction == 0:
            result = "Credit Card Rejected ❌"
        else:
            result = "Credit Card Approved ✅"

        return render_template("index.html", prediction=result)

    except ValueError as e:
        return render_template(
            "index.html",
            prediction=f"Invalid input — please check your values. ({e})"
        )
    except Exception as e:
        return render_template(
            "index.html",
            prediction=f"Prediction error: {e}"
        )


# ── Run Server ─────────────────────────────────────────────────
if __name__ == "__main__":
    app.run(debug=True)