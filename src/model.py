"""
Logistic regression model for customer churn prediction.

Usage (CLI):
    python src/model.py --data output/clean_dataset.csv --save output/model.pkl

Usage (Python):
    from src.model import ChurnModel
    model = ChurnModel()
    X, y = model.prepare_features(df)
    metrics = model.train(X, y)
    df_scored = model.predict_proba(df)
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Feature configuration
NUMERIC_FEATURES = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "service_count",
    "charges_per_month",
]

# Interpretable labels used in the feature-importance chart
FEATURE_LABELS = {
    "tenure": "Customer tenure (months)",
    "MonthlyCharges": "Monthly charges ($)",
    "TotalCharges": "Total charges ($)",
    "service_count": "Number of services",
    "charges_per_month": "Charges per month ratio",
    "Contract_ordinal": "Contract type",
    "InternetService_DSL": "DSL internet",
    "InternetService_Fiber optic": "Fibre optic internet",
    "InternetService_Cable": "Cable internet",
    "InternetService_No": "No internet service",
    "TechSupport_binary": "Tech support",
    "PaperlessBilling_binary": "Paperless billing",
    "SeniorCitizen": "Senior citizen",
}


class ChurnModel:
    """Train, evaluate, and score a logistic regression churn model."""

    def __init__(self) -> None:
        self._pipeline: Pipeline | None = None
        self._feature_names: list[str] = []
        self._metrics: dict[str, Any] = {}

    # Feature engineering

    def prepare_features(self, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series | None]:
        """
        Return (X, y) ready for sklearn.

        *y* is None when the Churn column is absent (prediction-only mode).
        """
        df = df.copy()

        parts: list[pd.DataFrame | pd.Series] = []
        feature_names: list[str] = []

        # Numeric features — passed straight through (pipeline applies scaling)
        for col in NUMERIC_FEATURES:
            if col in df.columns:
                parts.append(df[[col]].fillna(0))
                feature_names.append(col)

        # Encoded categoricals
        if "Contract" in df.columns:
            mapping = {"Month-to-month": 0, "One year": 1, "Two year": 2}
            encoded = df["Contract"].map(mapping).fillna(0).astype(float)
            parts.append(encoded.rename("Contract_ordinal").to_frame())
            feature_names.append("Contract_ordinal")

        if "InternetService" in df.columns:
            dummies = pd.get_dummies(df["InternetService"], prefix="InternetService")
            # Include Cable as a category (present in the real IBM Telco dataset)
            expected_internet_cols = [
                "InternetService_DSL",
                "InternetService_Fiber optic",
                "InternetService_Cable",
                "InternetService_No",
            ]
            for col in expected_internet_cols:
                if col not in dummies.columns:
                    dummies[col] = 0
            parts.append(dummies[expected_internet_cols])
            feature_names.extend(expected_internet_cols)

        for col in ["TechSupport", "PaperlessBilling"]:
            if col in df.columns:
                encoded = df[col].isin(["Yes"]).astype(float)
                col_name = f"{col}_binary"
                parts.append(encoded.rename(col_name).to_frame())
                feature_names.append(col_name)

        if "SeniorCitizen" in df.columns:
            parts.append(df[["SeniorCitizen"]].fillna(0).astype(float))
            feature_names.append("SeniorCitizen")

        X = pd.concat(parts, axis=1)
        X.columns = feature_names
        self._feature_names = feature_names

        y: pd.Series | None = None
        if "Churn" in df.columns:
            y = (df["Churn"] == "Yes").astype(int)

        return X, y

    # Training and evaluation

    def train(self, X: pd.DataFrame, y: pd.Series) -> dict[str, Any]:
        """
        Fit the model on *X*, *y* with an 80/20 split and 5-fold CV.

        Returns a metrics dict with train-set evaluation and CV AUC.
        """
        print("[MODEL] Training logistic regression …")

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        self._pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        solver="lbfgs",
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=42,
                    ),
                ),
            ]
        )
        self._pipeline.fit(X_train, y_train)

        # 5-fold CV AUC on the full training split
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        cv_scores = cross_val_score(
            self._pipeline, X_train, y_train, cv=cv, scoring="roc_auc"
        )

        train_metrics = self.evaluate(X_test, y_test)
        train_metrics["cv_mean_auc"] = round(float(cv_scores.mean()), 4)
        train_metrics["cv_std_auc"] = round(float(cv_scores.std()), 4)
        self._metrics = train_metrics

        print(
            f"[MODEL] AUC-ROC: {train_metrics['auc_roc']:.3f}  "
            f"CV AUC: {train_metrics['cv_mean_auc']:.3f} ± {train_metrics['cv_std_auc']:.3f}"
        )
        return train_metrics

    def evaluate(self, X_test: pd.DataFrame, y_test: pd.Series) -> dict[str, Any]:
        """Compute classification metrics on a held-out test set."""
        if self._pipeline is None:
            raise RuntimeError("Model has not been trained. Call train() first.")

        y_pred = self._pipeline.predict(X_test)
        y_proba = self._pipeline.predict_proba(X_test)[:, 1]

        return {
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
            "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
            "auc_roc": round(float(roc_auc_score(y_test, y_proba)), 4),
            "cv_mean_auc": 0.0,  # filled in by train()
            "cv_std_auc": 0.0,
            "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
            "classification_report": classification_report(y_test, y_pred),
        }

    def predict_proba(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Append churn_probability, risk_tier, and recommended_action to *df*.

        Returns an enriched copy — the original DataFrame is not modified.
        """
        print("[PREDICT] Scoring customers …")
        if self._pipeline is None:
            raise RuntimeError("Model has not been trained. Call train() first.")

        X, _ = self.prepare_features(df)
        proba = self._pipeline.predict_proba(X)[:, 1]

        result = df.copy()
        result["churn_probability"] = proba.round(4)

        result["risk_tier"] = pd.cut(
            result["churn_probability"],
            bins=[-0.001, 0.3, 0.6, 1.001],
            labels=["Low", "At Risk", "High Risk"],
        )

        result["recommended_action"] = result.apply(
            self._recommend_action, axis=1
        )

        print(
            f"[PREDICT] High Risk: {(result['risk_tier'] == 'High Risk').sum()}  "
            f"At Risk: {(result['risk_tier'] == 'At Risk').sum()}  "
            f"Low: {(result['risk_tier'] == 'Low').sum()}"
        )
        return result

    # Feature importance

    def get_feature_importance(self) -> pd.DataFrame:
        """Return a DataFrame with feature name, coefficient, and direction."""
        if self._pipeline is None:
            raise RuntimeError("Model has not been trained. Call train() first.")

        clf = self._pipeline.named_steps["clf"]
        coefs = clf.coef_[0]

        records = []
        for name, coef in zip(self._feature_names, coefs):
            records.append(
                {
                    "feature": name,
                    "label": FEATURE_LABELS.get(name, name),
                    "coefficient": round(float(coef), 4),
                    "direction": "Increases risk" if coef > 0 else "Decreases risk",
                }
            )

        return (
            pd.DataFrame(records)
            .sort_values("coefficient", key=abs, ascending=False)
            .reset_index(drop=True)
        )

    # Persistence

    def save(self, filepath: str | Path) -> None:
        """Pickle the trained pipeline and feature names to *filepath*."""
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, "wb") as fh:
            pickle.dump(
                {
                    "pipeline": self._pipeline,
                    "feature_names": self._feature_names,
                    "metrics": self._metrics,
                },
                fh,
            )
        print(f"[MODEL] Saved → {filepath}")

    def load(self, filepath: str | Path) -> None:
        """Restore a previously saved model from *filepath*."""
        filepath = Path(filepath)
        if not filepath.exists():
            raise FileNotFoundError(f"Model file not found: {filepath}")
        with open(filepath, "rb") as fh:
            data = pickle.load(fh)
        self._pipeline = data["pipeline"]
        self._feature_names = data["feature_names"]
        self._metrics = data.get("metrics", {})
        print(f"[MODEL] Loaded ← {filepath}")

    # Private helpers

    def _recommend_action(self, row: pd.Series) -> str:
        """Return a plain-English retention action based on risk tier and features."""
        tier = str(row.get("risk_tier", "Low"))
        contract = str(row.get("Contract", ""))
        tech = str(row.get("TechSupport", ""))
        is_high_value = bool(row.get("is_high_value", False))

        if tier == "High Risk":
            if "month-to-month" in contract.lower():
                return "Offer annual contract discount"
            if tech in ("No", "No internet service"):
                return "Proactively offer tech support bundle"
            return "Flag for account review"
        if tier == "At Risk":
            return "Schedule check-in call"
        return "Standard retention programme"


# CLI entry point

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate the ChurnModel.")
    parser.add_argument("--data", required=True, type=Path, help="Path to clean_dataset.csv")
    parser.add_argument("--save", default="output/model.pkl", type=Path, help="Where to save the model")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    df = pd.read_csv(args.data)

    model = ChurnModel()
    X, y = model.prepare_features(df)
    metrics = model.train(X, y)

    print("\n[MODEL] Evaluation metrics:")
    for k, v in metrics.items():
        if k != "classification_report":
            print(f"  {k}: {v}")
    print("\n" + metrics["classification_report"])

    model.save(args.save)
    print(f"\n[MODEL] Complete — model saved to {args.save}")
