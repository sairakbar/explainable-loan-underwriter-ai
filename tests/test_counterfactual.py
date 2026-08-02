"""
Lightweight tests that don't require shap/mlflow/fairlearn (only sklearn),
so they can run in restricted / offline environments.

Run: pytest tests/
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

from src.config import NUMERIC_FEATURES, TARGET, DATA_PATH
from src.counterfactual import find_counterfactual


def _fit_quick_pipe():
    df = pd.read_csv(DATA_PATH)
    X, y = df[NUMERIC_FEATURES], df[TARGET]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    pre = ColumnTransformer([("num", StandardScaler(), NUMERIC_FEATURES)])
    clf = GradientBoostingClassifier(n_estimators=150, max_depth=3, random_state=42)
    pipe = Pipeline([("preprocess", pre), ("clf", clf)])
    pipe.fit(Xtr, ytr)
    return pipe, Xte.reset_index(drop=True)


def test_counterfactual_never_increases_pd():
    pipe, Xte = _fit_quick_pipe()
    applicant = Xte.iloc[0]
    result = find_counterfactual(pipe, applicant)
    assert result.new_pd <= result.original_pd + 1e-9


def test_counterfactual_already_approved_short_circuits():
    pipe, Xte = _fit_quick_pipe()
    proba = pipe.predict_proba(Xte)[:, 1]
    idx = proba.argmin()
    applicant = Xte.iloc[idx]
    result = find_counterfactual(pipe, applicant)
    assert result.found is True
    assert result.changes == []


if __name__ == "__main__":
    test_counterfactual_never_increases_pd()
    test_counterfactual_already_approved_short_circuits()
    print("All tests passed.")
