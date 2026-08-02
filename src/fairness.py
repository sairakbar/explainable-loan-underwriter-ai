"""
Fairness auditing using Fairlearn.

Computes group-level metrics (approval rate, TPR, FPR) across a protected
attribute (e.g. gender) even though that attribute is NEVER used as a model
input — this is precisely how disparate impact / proxy discrimination is
detected in practice (protected attributes are used for audit, not training).
"""
import numpy as np
import pandas as pd
from fairlearn.metrics import (
    MetricFrame,
    demographic_parity_difference,
    demographic_parity_ratio,
    equalized_odds_difference,
    selection_rate,
    true_positive_rate,
    false_positive_rate,
)
from sklearn.metrics import recall_score

def audit_fairness(y_true: np.ndarray, y_pred: np.ndarray, sensitive_features: np.ndarray) -> dict:
    metric_fns = {
        "decline_rate": selection_rate,
        "true_positive_rate": true_positive_rate,
        "false_positive_rate": false_positive_rate,
    }

    mf = MetricFrame(
        metrics=metric_fns,
        y_true=y_true,
        y_pred=y_pred,
        sensitive_features=sensitive_features,
    )

    by_group = mf.by_group.rename_axis("group").reset_index()
    by_group["approval_rate"] = 1 - by_group["decline_rate"]

    summary = {
        "demographic_parity_difference": demographic_parity_difference(
            y_true, y_pred, sensitive_features=sensitive_features
        ),
        "demographic_parity_ratio": demographic_parity_ratio(
            y_true, y_pred, sensitive_features=sensitive_features
        ),
        "equalized_odds_difference": equalized_odds_difference(
            y_true, y_pred, sensitive_features=sensitive_features
        ),
    }

    return {"by_group": by_group, "summary_metrics": summary}



def fairness_verdict(summary_metrics: dict) -> str:
    """Simple traffic-light interpretation for a non-technical loan officer /
    compliance reviewer. Thresholds loosely follow the commonly-cited
    'four-fifths rule' (demographic parity ratio >= 0.8) used in US/UK
    disparate-impact screening, adapted for illustrative purposes.
    """
    dpr = summary_metrics.get("demographic_parity_ratio", 1.0)
    eod = summary_metrics.get("equalized_odds_difference", 0.0)

    if dpr >= 0.8 and eod <= 0.10:
        return "PASS – no significant disparity detected across groups."
    if dpr >= 0.6:
        return "REVIEW – moderate disparity detected; recommend human compliance review."
    return "FAIL – significant disparity detected; model should not be deployed as-is."
