# 🧠⚖️ Explainable Loan Underwriter AI

**A human-in-the-loop credit decisioning platform that explains itself, audits its own fairness,
and tells declined applicants exactly what to change — not just that they were rejected.**

![Python](https://img.shields.io/badge/Python-3.10-blue)
![scikit--learn](https://img.shields.io/badge/scikit--learn-1.7-orange)
![SHAP](https://img.shields.io/badge/SHAP-explainability-red)
![Fairlearn](https://img.shields.io/badge/Fairlearn-bias%20audit-purple)
![MLflow](https://img.shields.io/badge/MLflow-experiment%20tracking-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-backend-teal)
![Streamlit](https://img.shields.io/badge/Streamlit-frontend-ff4b4b)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

---

## Why this project exists

Most "credit risk model" portfolio projects stop at a ROC-AUC number. Real banks can't ship
that — UK/EU regulation (FCA Consumer Duty, GDPR Article 22, the EU AI Act's classification of
credit scoring as "high-risk") requires that automated credit decisions be **explainable,
contestable, and auditable for bias**. This project is built around that constraint instead of
around it: every prediction ships with *why*, every model is audited for disparate impact
*before* it's usable, and every decision — human-overridden or not — is logged.

## What makes this different from a typical "SHAP + Streamlit" demo

Most explainability projects stop at "here's why the model said no." **This one goes one step
further and answers the question the applicant actually has: *what do I do now?*** The
Counterfactual Recommendation Engine searches over an applicant's genuinely actionable levers
(utilisation, savings, debt payments, payment history) and returns the smallest realistic change
that would flip a decline into an approval:

> *"If the applicant reduced utilisation from 71% to 67%, cut monthly debt payments from £320 to
> £270, and cleared their one late payment, approval probability would rise from 49% to 66%."*

That single feature turns this from a classification exercise into a genuine **decision-support
tool** — which is what a bank would actually deploy.

## What it does, end to end

A loan officer submits an application and gets, in one screen:

| Output | Powered by |
|---|---|
| Approval / decline recommendation + calibrated PD score | Scikit-learn (Gradient Boosting) |
| Key contributing factors, in plain English and as a chart | SHAP (TreeExplainer) |
| Group-level fairness metrics (demographic parity, equalized odds) | Fairlearn |
| **Counterfactual recourse** — the minimal actionable path to approval | Custom bounded search engine |
| An immutable, timestamped decision record | Custom JSONL audit log |
| Full experiment history across model versions | MLflow |
## Screenshots

**Application scoring — decline with counterfactual recourse:**
![Score decline](screenshots/score-decline-counterfactual.png)

**Application scoring — approval:**
![Score approve](screenshots/score-approve.png)

**Fairness dashboard:**
![Fairness dashboard](screenshots/fairness-dashboard.png)

**Audit log:**
![Audit log](screenshots/audit-log.png)
## Architecture

```
┌─────────────────┐      ┌──────────────────┐      ┌─────────────────────┐
│  Streamlit UI     │ ──▶ │   FastAPI backend  │ ──▶ │  sklearn Pipeline     │
│  (loan officer)    │ ◀── │   /predict          │ ◀── │  (GBM classifier)      │
│  3 tabs: score /   │     │   /fairness          │     │  + SHAP TreeExplainer   │
│  fairness / audit   │     │   /audit-log          │     │  + Counterfactual search │
└─────────────────┘      └──────────────────┘      └─────────────────────┘
                                    │                              │
                                    ▼                              ▼
                          logs/audit_log.jsonl          models/*.joblib, MLflow runs
```

```
data/generate_data.py   → synthetic UK-style loan applications (protected attr = gender, audit-only)
src/config.py            → single source of truth: features, thresholds, paths
src/train.py               → trains GBM, logs to MLflow, fits SHAP explainer, runs fairness audit
src/fairness.py             → Fairlearn MetricFrame + demographic parity / equalized odds
src/explain.py                → SHAP values → plain-English "key factors"
src/counterfactual.py          → greedy bounded search for minimal actionable recourse
src/audit.py                     → append-only JSONL decision log
api/main.py                       → FastAPI: /predict /fairness /audit-log
app/streamlit_app.py               → loan-officer UI (3 tabs: score / fairness / audit)
```

## Key design decisions (and why)

**Protected attributes are audit-only, never model inputs.** `gender` is deliberately excluded
from the training features but retained purely for the fairness audit. This mirrors real
regulatory practice — a model can't directly discriminate on a variable it never sees — while
still letting Fairlearn surface **proxy discrimination** driven by correlated features, which is
the failure mode regulators actually investigate.

**The counterfactual engine is a bounded greedy search, not DiCE / growing-spheres.** It only
moves features an applicant can plausibly control, in a fixed direction, with capped step sizes —
trading a little mathematical optimality for something more valuable in a regulated context:
every step of "why did it suggest *this* change?" is fully inspectable and explainable to a
compliance reviewer.

**A mild, realistic proxy-bias channel is deliberately injected into the synthetic data**
(via a region-deprivation proxy, itself excluded from model features) so the fairness dashboard
has something genuine to detect. An audit that never finds anything proves nothing.

## Results (on synthetic data — see limitations below)

- **ROC AUC: 0.82** — strong discrimination between defaulters and non-defaulters
- **Demographic parity ratio: 0.82** — passes the commonly-cited "four-fifths rule" fairness
  screen (values ≥ 0.8 are generally considered low-risk for disparate impact)
- **Equalized odds difference: 0.04** — the model's true/false positive rates are close across
  gender groups, despite gender never being a training feature

## Quickstart

```bash
pip install -r requirements.txt

python data/generate_data.py --n 8000       # 1. synthetic data
python -m src.train                          # 2. train + log to MLflow + fit SHAP + audit fairness
uvicorn api.main:app --reload --port 8000     # 3. API (terminal 1)
streamlit run app/streamlit_app.py             # 4. UI (terminal 2)
mlflow ui                                       # 5. optional: experiment tracking dashboard
```

Then open the Streamlit app and try the ready-made walkthrough in **[DEMO_SCENARIOS.md](DEMO_SCENARIOS.md)**
— three pre-built applicants (a fixable decline, a borderline approve, and a strong applicant)
with verified expected outputs, designed for a 2–3 minute live demo.

## Testing

```bash
pytest tests/
```

`tests/test_counterfactual.py` only depends on scikit-learn (no shap/fairlearn/mlflow needed),
so it runs in constrained CI environments. It asserts the counterfactual search is monotonically
risk-reducing and short-circuits correctly for already-approved applicants.

## Responsible AI notes & limitations (worth knowing, and worth saying out loud in an interview)

- **Synthetic data.** Labels come from a hand-specified latent risk model with injected noise —
  this demonstrates the *pipeline*, not a claim about real-world credit risk drivers. Swap in a
  real, consented, compliant dataset via `src/config.py::NUMERIC_FEATURES`.
- **The proxy-bias channel is intentionally engineered in**, so the fairness dashboard has
  something real to catch. In a genuine deployment you would never engineer bias in — you'd
  audit to find out if it's already there.
- **The 0.35 decision threshold is a policy placeholder**, not a calibrated business decision —
  see `APPROVAL_PD_THRESHOLD` in `src/config.py`.
- **Human-in-the-loop by design.** The API returns a *recommendation*, not a final decision. The
  audit log has explicit `human_override` / `override_reason` fields because a loan officer is
  expected to be able to overrule the model — and that override itself becomes part of the
  auditable record.

## Tech stack

`Python` · `scikit-learn` · `SHAP` · `Fairlearn` · `MLflow` · `FastAPI` · `Streamlit` · `Pydantic` · `Plotly`

## License

MIT — see [LICENSE](LICENSE).
