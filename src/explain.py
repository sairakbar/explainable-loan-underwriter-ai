"""
SHAP-based explainability for individual credit decisions.

Wraps a fitted sklearn Pipeline (preprocess + tree-based clf) and a
pre-fitted shap.TreeExplainer to produce per-applicant "key contributing
factors" in plain English, suitable for showing a loan officer or
including in an adverse-action notice.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

FEATURE_DISPLAY_NAMES = {
    "age": "Applicant age",
    "annual_income_gbp": "Annual income",
    "employment_length_yrs": "Employment length",
    "credit_history_len_yrs": "Credit history length",
    "credit_utilisation_pct": "Credit utilisation",
    "num_late_payments_2yr": "Late payments (last 2 years)",
    "num_open_accounts": "Number of open accounts",
    "savings_balance_gbp": "Savings balance",
    "monthly_debt_payments_gbp": "Monthly debt payments",
    "loan_amount_gbp": "Requested loan amount",
    "loan_term_months": "Loan term",
    "debt_to_income": "Debt-to-income ratio",
    "payment_to_income": "Payment-to-income ratio",
}


@dataclass
class FactorContribution:
    feature: str
    display_name: str
    value: float
    shap_value: float
    direction: str  # "increases_risk" | "decreases_risk"


def explain_applicant(pipe, explainer, applicant_row: pd.DataFrame, numeric_features: list,
                       top_k: int = 5) -> list:
    """Return the top_k features driving this applicant's PD, ranked by |SHAP value|."""
    X_transformed = pipe.named_steps["preprocess"].transform(applicant_row[numeric_features])
    shap_values = explainer.shap_values(X_transformed)

    if isinstance(shap_values, list):  # some explainer configs return a list per class
        shap_values = shap_values[-1]

    sv = np.asarray(shap_values).reshape(-1)
    order = np.argsort(-np.abs(sv))[:top_k]

    contributions = []
    for i in order:
        feat = numeric_features[i]
        val = float(applicant_row.iloc[0][feat])
        s = float(sv[i])
        contributions.append(FactorContribution(
            feature=feat,
            display_name=FEATURE_DISPLAY_NAMES.get(feat, feat),
            value=val,
            shap_value=s,
            direction="increases_risk" if s > 0 else "decreases_risk",
        ))
    return contributions


def contributions_to_plain_english(contributions: list) -> list:
    """Convert SHAP contributions into loan-officer-friendly sentences."""
    sentences = []
    for c in contributions:
        verb = "increased" if c.direction == "increases_risk" else "reduced"
        sentences.append(f"{c.display_name} ({_fmt(c.feature, c.value)}) {verb} predicted risk.")
    return sentences


def _fmt(feature: str, value: float) -> str:
    if "gbp" in feature:
        return f"£{value:,.0f}"
    if "pct" in feature or "ratio" in feature or feature in ("debt_to_income", "payment_to_income"):
        return f"{value:.2f}" if feature in ("debt_to_income", "payment_to_income") else f"{value:.0f}%"
    return f"{value:.1f}"
