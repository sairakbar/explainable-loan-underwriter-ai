"""
Counterfactual Recommendation Engine.

Given a declined (or marginal) applicant, searches over a small set of
*actionable* features (utilisation, savings, debt payments, late payments)
to find the smallest realistic change that pushes predicted PD below the
approval threshold — producing statements like:

  "If utilisation dropped from 78% to 42% and savings rose by £1,200,
   approval probability would rise from 41% to 73%."

Approach: coordinate-descent style greedy search over discretised steps
per actionable feature (bounded, monotonic direction per feature), which
is fast, deterministic, and easy to explain to a compliance reviewer —
deliberately simpler than DiCE/growing spheres so behaviour is auditable.
"""
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from src.config import ACTIONABLE_FEATURES, APPROVAL_PD_THRESHOLD


@dataclass
class CounterfactualResult:
    found: bool
    original_pd: float
    new_pd: float
    changes: list = field(default_factory=list)  # list of dicts: feature, from, to
    narrative: str = ""


FEATURE_LABELS = {
    "credit_utilisation_pct": ("credit utilisation", "%"),
    "savings_balance_gbp": ("savings balance", "£"),
    "monthly_debt_payments_gbp": ("monthly debt payments", "£"),
    "num_late_payments_2yr": ("late payments (2yr)", ""),
}


def _predict_pd(pipe, row: pd.DataFrame) -> float:
    return float(pipe.predict_proba(row)[:, 1][0])


def find_counterfactual(
    pipe,
    applicant: pd.Series,
    feature_order: Optional[list] = None,
    max_steps_per_feature: int = 40,
    threshold: float = APPROVAL_PD_THRESHOLD,
) -> CounterfactualResult:
    """Greedy coordinate search: repeatedly take the single actionable step
    (across all actionable features) that most reduces PD, until PD crosses
    the approval threshold or no feature can improve further.
    """
    row = applicant.copy()
    original_pd = _predict_pd(pipe, pd.DataFrame([row]))

    if original_pd < threshold:
        return CounterfactualResult(
            found=True, original_pd=original_pd, new_pd=original_pd, changes=[],
            narrative="Applicant already meets the approval threshold.",
        )

    feature_order = feature_order or list(ACTIONABLE_FEATURES.keys())
    changes = {}
    current_pd = original_pd
    current_row = row.copy()

    for _ in range(max_steps_per_feature * len(feature_order)):
        if current_pd < threshold:
            break

        best_feat, best_row, best_pd = None, None, current_pd
        for feat in feature_order:
            spec = ACTIONABLE_FEATURES[feat]
            trial_row = current_row.copy()
            val = trial_row[feat]
            step = spec["step"] if spec["direction"] == "increase" else -spec["step"]
            new_val = val + step
            if spec["min"] is not None:
                new_val = max(new_val, spec["min"])
            if spec["max"] is not None:
                new_val = min(new_val, spec["max"])
            if new_val == val:
                continue  # hit bound, can't move further
            trial_row[feat] = new_val
            trial_pd = _predict_pd(pipe, pd.DataFrame([trial_row]))
            if trial_pd < best_pd:
                best_pd, best_feat, best_row = trial_pd, feat, trial_row

        if best_feat is None:
            break  # no single step improves PD further

        changes[best_feat] = current_row[best_feat] if best_feat not in changes else changes[best_feat]
        current_row = best_row
        current_pd = best_pd

    found = current_pd < threshold
    change_list = []
    for feat in feature_order:
        if row[feat] != current_row[feat]:
            change_list.append({
                "feature": feat,
                "from": round(float(row[feat]), 2),
                "to": round(float(current_row[feat]), 2),
            })

    narrative = _build_narrative(change_list, original_pd, current_pd, found, threshold)

    return CounterfactualResult(
        found=found, original_pd=original_pd, new_pd=current_pd,
        changes=change_list, narrative=narrative,
    )


def _fmt_value(feat: str, val: float) -> str:
    label, unit = FEATURE_LABELS.get(feat, (feat, ""))
    if unit == "£":
        return f"£{val:,.0f}"
    if unit == "%":
        return f"{val:.0f}%"
    return f"{val:.0f}"


def _build_narrative(changes: list, original_pd: float, new_pd: float, found: bool, threshold: float) -> str:
    if not changes:
        return (
            "No combination of the applicant's controllable factors "
            "(utilisation, savings, monthly debt payments, late-payment history) "
            f"was found within search bounds to bring approval probability above "
            f"{100 - threshold*100:.0f}%. Manual underwriter review recommended."
        )

    parts = []
    for c in changes:
        label, _ = FEATURE_LABELS.get(c["feature"], (c["feature"], ""))
        parts.append(
            f"{label} from {_fmt_value(c['feature'], c['from'])} to {_fmt_value(c['feature'], c['to'])}"
        )
    change_str = " and ".join(parts) if len(parts) <= 2 else ", ".join(parts[:-1]) + f", and {parts[-1]}"

    verb = "would increase" if found else "would improve, though not yet cross the approval line —"
    return (
        f"If the applicant changed {change_str}, approval probability {verb} "
        f"from {100*(1-original_pd):.0f}% to {100*(1-new_pd):.0f}%."
    )
