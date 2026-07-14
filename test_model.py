"""
Credit Card Approval — Model Testing Script
============================================
Loads model.pkl and runs several test scenarios to verify
that the model produces sensible predictions.
"""

import pickle
import sys

# ── Load Model ─────────────────────────────────────────────────
print("=" * 55)
print("Credit Card Approval — Model Test Suite")
print("=" * 55)

try:
    with open("model.pkl", "rb") as f:
        model = pickle.load(f)
    print("✅ Model loaded successfully\n")
except FileNotFoundError:
    print("❌ model.pkl not found! Run train_model.py first.")
    sys.exit(1)


# ── Test Cases ─────────────────────────────────────────────────
# Each test: (description, feature_vector, expected_outcome)
# Feature order: gender, car, house, children, income, income_type,
#                education, family_status, housing_type, days_birth,
#                days_employed, mobile, work_phone, phone, email, family_members

test_cases = [
    (
        "High income, employed, owns assets",
        [1, 1, 1, 0, 200000, 4, 3, 1, 1, 35*-365, -8*365, 1, 1, 1, 1, 2],
        "APPROVED"
    ),
    (
        "Low income, unemployed, student",
        [0, 0, 0, 3, 30000, 3, 0, 3, 5, 20*-365, 365, 1, 0, 0, 0, 4],
        "REJECTED"
    ),
    (
        "Mid income, pensioner, owns house",
        [0, 0, 1, 1, 120000, 1, 1, 1, 1, 60*-365, -30*365, 1, 0, 1, 0, 2],
        "APPROVED"
    ),
    (
        "Very low income, no assets, many children",
        [1, 0, 0, 5, 15000, 4, 0, 0, 4, 25*-365, -1*365, 1, 0, 0, 0, 7],
        "REJECTED"
    ),
    (
        "Average profile, working, renting",
        [0, 1, 0, 1, 90000, 4, 1, 1, 4, 30*-365, -3*365, 1, 1, 0, 1, 3],
        "APPROVED"
    ),
]


# ── Run Tests ──────────────────────────────────────────────────
passed = 0
failed = 0

for desc, features, expected in test_cases:
    pred = model.predict([features])[0]
    proba = model.predict_proba([features])[0]
    result = "APPROVED" if pred == 1 else "REJECTED"

    status = "✅ PASS" if result == expected else "⚠️  MISMATCH"
    if result == expected:
        passed += 1
    else:
        failed += 1

    print(f"  {status} | {desc}")
    print(f"         Predicted: {result}  |  Expected: {expected}")
    print(f"         P(reject)={proba[0]:.3f}  P(approve)={proba[1]:.3f}")
    print()


# ── Summary ────────────────────────────────────────────────────
print("=" * 55)
print(f"Results: {passed} passed, {failed} mismatched out of {len(test_cases)} tests")
if failed == 0:
    print("🎉 All test predictions match expected outcomes!")
else:
    print("⚠️  Some predictions differ — review model or test expectations.")
print("=" * 55)
