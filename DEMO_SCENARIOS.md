# Demo Scenarios

Three pre-built applicants to run through the Streamlit app for a confident, repeatable demo
(e.g. in an interview or portfolio walkthrough). Numbers below were verified against the trained
model — your exact numbers may vary slightly depending on your random seed / package versions,
but should be close.

---

## Scenario A — "Declined, but fixable" (the counterfactual engine's star moment)

| Field | Value |
|---|---|
| Age | 32 |
| Annual income | £31,000 |
| Employment length | 3 yrs |
| Credit history length | 5 yrs |
| Credit utilisation | **71%** |
| Late payments (2yr) | 1 |
| Open accounts | 6 |
| Savings balance | £900 |
| Monthly debt payments | £320 |
| Loan amount | £14,000 |
| Term | 36 months |

**Expected result:** DECLINE, PD ≈ 51%, approval probability ≈ 49%.

**Counterfactual narrative:**
> "If the applicant changed credit utilisation from 71% to 67%, monthly debt payments from £320
> to £270, and late payments (2yr) from 1 to 0, approval probability would increase from 49% to 66%."

This is the single best scenario to lead a demo with — it shows a realistic borderline decline
and a genuinely actionable recovery path, not just "the model said no."

---

## Scenario B — "Borderline approve"

| Field | Value |
|---|---|
| Age | 41 |
| Annual income | £34,000 |
| Employment length | 5 yrs |
| Credit history length | 8 yrs |
| Credit utilisation | 55% |
| Late payments (2yr) | 1 |
| Open accounts | 5 |
| Savings balance | £1,800 |
| Monthly debt payments | £300 |
| Loan amount | £12,000 |
| Term | 36 months |

**Expected result:** APPROVE, PD ≈ 14%, approval probability ≈ 86%. Good for showing that
the model doesn't just decline everyone with any risk factors — it weighs them together.

---

## Scenario C — "Strong applicant"

| Field | Value |
|---|---|
| Age | 45 |
| Annual income | £52,000 |
| Employment length | 12 yrs |
| Credit history length | 15 yrs |
| Credit utilisation | 18% |
| Late payments (2yr) | 0 |
| Open accounts | 4 |
| Savings balance | £9,000 |
| Monthly debt payments | £250 |
| Loan amount | £10,000 |
| Term | 24 months |

**Expected result:** APPROVE, PD ≈ 1.3%, approval probability ≈ 99%. Use this to show the SHAP
factor chart on a clean approval — every factor should point "decreases risk," which is a nice
sanity check that the explanations are coherent, not random.

---

## Suggested demo flow (2–3 minutes)

1. **Score Scenario A** → point out the DECLINE, the SHAP chart showing utilisation/debt as top
   red (risk-increasing) factors, then the counterfactual box — this is the "wow" moment.
2. **Score Scenario C** → show a clean APPROVE with all-green SHAP factors, contrast with A.
3. **Switch to the Fairness Dashboard tab** → show the approval-rate-by-gender table and explain
   gender was never a model input, yet the audit still checks for disparate impact.
4. **Switch to the Audit Log tab** → show that both decisions you just made are already logged
   with timestamps and record IDs — this is the governance/compliance angle.
