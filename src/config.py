"""Central config: feature lists, paths, thresholds — single source of truth."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "loan_applications.csv"
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "pd_model.joblib"
EXPLAINER_PATH = MODEL_DIR / "shap_explainer.joblib"
BACKGROUND_PATH = MODEL_DIR / "shap_background.joblib"
AUDIT_LOG_PATH = ROOT / "logs" / "audit_log.jsonl"

# Model input features (gender / protected attrs deliberately EXCLUDED from training)
NUMERIC_FEATURES = [
    "age",
    "annual_income_gbp",
    "employment_length_yrs",
    "credit_history_len_yrs",
    "credit_utilisation_pct",
    "num_late_payments_2yr",
    "num_open_accounts",
    "savings_balance_gbp",
    "monthly_debt_payments_gbp",
    "loan_amount_gbp",
    "loan_term_months",
    "debt_to_income",
    "payment_to_income",
]

TARGET = "default"

# Attributes used ONLY for fairness auditing, never fed to the model
PROTECTED_ATTRS = ["gender"]

# Decision threshold on predicted PD (probability of default) above which we decline.
# Exposed as a config value so risk/compliance teams can tune policy without retraining.
APPROVAL_PD_THRESHOLD = 0.35

# Features the Counterfactual Engine is allowed to "move" when searching for
# actionable recourse (must be genuinely actionable by an applicant).
ACTIONABLE_FEATURES = {
    "credit_utilisation_pct": {"direction": "decrease", "step": 2.0, "min": 0.0, "max": 100.0},
    "savings_balance_gbp": {"direction": "increase", "step": 200.0, "min": 0.0, "max": 100000.0},
    "monthly_debt_payments_gbp": {"direction": "decrease", "step": 50.0, "min": 0.0, "max": None},
    "num_late_payments_2yr": {"direction": "decrease", "step": 1.0, "min": 0.0, "max": None},
}
