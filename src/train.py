"""
Train the PD (probability of default) model, log the run to MLflow,
and persist the model + a SHAP explainer for reuse by the API.

Run:
    python -m src.train
"""
import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score, brier_score_loss, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import (
    DATA_PATH, MODEL_DIR, MODEL_PATH, EXPLAINER_PATH, BACKGROUND_PATH,
    NUMERIC_FEATURES, TARGET, PROTECTED_ATTRS,
)
from src.fairness import audit_fairness


def build_pipeline() -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[("num", StandardScaler(), NUMERIC_FEATURES)]
    )
    clf = GradientBoostingClassifier(
        n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.9, random_state=42
    )
    return Pipeline([("preprocess", preprocessor), ("clf", clf)])


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_PATH)

    X = df[NUMERIC_FEATURES]
    y = df[TARGET]
    sensitive = df[PROTECTED_ATTRS]

    X_train, X_test, y_train, y_test, sens_train, sens_test = train_test_split(
        X, y, sensitive, test_size=0.2, random_state=42, stratify=y
    )

    mlflow.set_experiment("explainable-loan-underwriter")
    with mlflow.start_run(run_name="gbc_pd_model") as run:
        pipe = build_pipeline()
        pipe.fit(X_train, y_train)

        proba = pipe.predict_proba(X_test)[:, 1]
        preds = (proba >= 0.35).astype(int)

        metrics = {
            "roc_auc": roc_auc_score(y_test, proba),
            "brier_score": brier_score_loss(y_test, proba),
            "precision": precision_score(y_test, preds, zero_division=0),
            "recall": recall_score(y_test, preds, zero_division=0),
        }
        mlflow.log_params({
            "model": "GradientBoostingClassifier",
            "n_estimators": 200,
            "max_depth": 3,
            "learning_rate": 0.05,
            "n_features": len(NUMERIC_FEATURES),
            "decision_threshold": 0.35,
        })
        mlflow.log_metrics(metrics)

        # ---- Fairness audit (Fairlearn), logged as MLflow metrics/artifact ----
        fairness_report = audit_fairness(y_test.values, preds, sens_test["gender"].values)
        for k, v in fairness_report["summary_metrics"].items():
            mlflow.log_metric(f"fairness_{k}", v)
        fairness_report["by_group"].to_csv(MODEL_DIR / "fairness_by_group.csv", index=False)
        mlflow.log_artifact(str(MODEL_DIR / "fairness_by_group.csv"))

        # ---- SHAP explainer fit on a background sample for fast TreeExplainer ----
        background = X_train.sample(min(200, len(X_train)), random_state=42)
        explainer = shap.TreeExplainer(pipe.named_steps["clf"],
                                        pipe.named_steps["preprocess"].transform(background))

        joblib.dump(pipe, MODEL_PATH)
        joblib.dump(explainer, EXPLAINER_PATH)
        joblib.dump(background, BACKGROUND_PATH)

        mlflow.sklearn.log_model(pipe, "model")

        print("=== Training complete ===")
        print("Metrics:", {k: round(v, 4) for k, v in metrics.items()})
        print("Fairness summary:", fairness_report["summary_metrics"])
        print(f"Run ID: {run.info.run_id}")


if __name__ == "__main__":
    main()
