"""
FastAPI backend for the Explainable Loan Underwriter.

Endpoints:
  POST /predict        -> PD score, decision, key factors, counterfactual recs
  GET  /fairness        -> latest fairness audit (from models/fairness_by_group.csv)
  GET  /audit-log        -> recent decision records
  GET  /health

Run:
    uvicorn api.main:app --reload --port 8000
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.audit import log_decision, read_audit_log
from src.config import (
    MODEL_PATH, EXPLAINER_PATH, NUMERIC_FEATURES, APPROVAL_PD_THRESHOLD, MODEL_DIR,
)
from src.counterfactual import find_counterfactual
from src.explain import explain_applicant, contributions_to_plain_english

app = FastAPI(title="Explainable Loan Underwriter AI", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_model = None
_explainer = None
MODEL_VERSION = "gbc_pd_model_v1"


def get_model():
    global _model, _explainer
    if _model is None:
        if not MODEL_PATH.exists():
            raise HTTPException(status_code=503, detail="Model not trained yet. Run `python -m src.train` first.")
        _model = joblib.load(MODEL_PATH)
        _explainer = joblib.load(EXPLAINER_PATH)
    return _model, _explainer


class ApplicantRequest(BaseModel):
    age: float = Field(..., ge=18, le=100)
    annual_income_gbp: float = Field(..., gt=0)
    employment_length_yrs: float = Field(..., ge=0)
    credit_history_len_yrs: float = Field(..., ge=0)
    credit_utilisation_pct: float = Field(..., ge=0, le=100)
    num_late_payments_2yr: int = Field(..., ge=0)
    num_open_accounts: int = Field(..., ge=0)
    savings_balance_gbp: float = Field(..., ge=0)
    monthly_debt_payments_gbp: float = Field(..., ge=0)
    loan_amount_gbp: float = Field(..., gt=0)
    loan_term_months: int = Field(..., gt=0)
    officer_id: str = "loan_officer"


class PredictResponse(BaseModel):
    pd_score: float
    approval_probability: float
    decision: str
    threshold: float
    top_factors: list
    plain_english_factors: list
    counterfactual: dict
    audit_record_id: str
    model_version: str


def _derive_row(req: ApplicantRequest) -> pd.DataFrame:
    monthly_income = req.annual_income_gbp / 12
    dti = (req.monthly_debt_payments_gbp * 12) / req.annual_income_gbp
    installment = req.loan_amount_gbp / req.loan_term_months
    payment_to_income = installment / monthly_income

    row = {
        "age": req.age,
        "annual_income_gbp": req.annual_income_gbp,
        "employment_length_yrs": req.employment_length_yrs,
        "credit_history_len_yrs": req.credit_history_len_yrs,
        "credit_utilisation_pct": req.credit_utilisation_pct,
        "num_late_payments_2yr": req.num_late_payments_2yr,
        "num_open_accounts": req.num_open_accounts,
        "savings_balance_gbp": req.savings_balance_gbp,
        "monthly_debt_payments_gbp": req.monthly_debt_payments_gbp,
        "loan_amount_gbp": req.loan_amount_gbp,
        "loan_term_months": req.loan_term_months,
        "debt_to_income": dti,
        "payment_to_income": payment_to_income,
    }
    return pd.DataFrame([row])[NUMERIC_FEATURES]


@app.get("/health")
def health():
    return {"status": "ok", "model_trained": MODEL_PATH.exists()}


@app.post("/predict", response_model=PredictResponse)
def predict(req: ApplicantRequest):
    pipe, explainer = get_model()
    row = _derive_row(req)

    pd_score = float(pipe.predict_proba(row)[:, 1][0])
    decision = "DECLINE" if pd_score >= APPROVAL_PD_THRESHOLD else "APPROVE"

    contributions = explain_applicant(pipe, explainer, row, NUMERIC_FEATURES, top_k=5)
    top_factors = [
        {"feature": c.feature, "display_name": c.display_name, "value": c.value,
         "shap_value": round(c.shap_value, 4), "direction": c.direction}
        for c in contributions
    ]
    plain_english = contributions_to_plain_english(contributions)

    cf_result = find_counterfactual(pipe, row.iloc[0])
    counterfactual = {
        "found": cf_result.found,
        "original_approval_probability": round(1 - cf_result.original_pd, 4),
        "new_approval_probability": round(1 - cf_result.new_pd, 4),
        "changes": cf_result.changes,
        "narrative": cf_result.narrative,
    }

    record_id = log_decision(
        applicant_input=req.dict(exclude={"officer_id"}),
        pd_score=pd_score,
        decision=decision,
        model_version=MODEL_VERSION,
        top_factors=top_factors,
        officer_id=req.officer_id,
    )

    return PredictResponse(
        pd_score=round(pd_score, 4),
        approval_probability=round(1 - pd_score, 4),
        decision=decision,
        threshold=APPROVAL_PD_THRESHOLD,
        top_factors=top_factors,
        plain_english_factors=plain_english,
        counterfactual=counterfactual,
        audit_record_id=record_id,
        model_version=MODEL_VERSION,
    )


@app.get("/fairness")
def fairness():
    path = MODEL_DIR / "fairness_by_group.csv"
    if not path.exists():
        raise HTTPException(status_code=503, detail="No fairness report yet. Run `python -m src.train` first.")
    df = pd.read_csv(path)
    return {"by_group": df.to_dict(orient="records")}


@app.get("/audit-log")
def audit_log(limit: int = 50):
    return {"records": read_audit_log(limit=limit)}
