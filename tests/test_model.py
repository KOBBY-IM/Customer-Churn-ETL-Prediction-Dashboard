"""
Unit tests for src/model.py — ChurnModel class.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.etl import ChurnETL
from src.model import ChurnModel

# ─────────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────────


def _make_df(n: int = 150) -> pd.DataFrame:
    """Return a transformed DataFrame large enough to train on."""
    import numpy as np

    rng = np.random.default_rng(0)
    contracts = rng.choice(["Month-to-month", "One year", "Two year"], n)
    internet = rng.choice(["DSL", "Fiber optic", "No"], n)
    tech = rng.choice(["Yes", "No", "No internet service"], n)
    tenure = rng.integers(1, 73, n)
    monthly = rng.uniform(20, 120, n).round(2)

    df = pd.DataFrame(
        {
            "CustomerID": [f"C{i:04d}" for i in range(n)],
            "gender": rng.choice(["Male", "Female"], n),
            "SeniorCitizen": rng.choice([0, 1], n, p=[0.8, 0.2]),
            "tenure": tenure,
            "PhoneService": rng.choice(["Yes", "No"], n, p=[0.9, 0.1]),
            "MultipleLines": rng.choice(["Yes", "No"], n),
            "InternetService": internet,
            "OnlineSecurity": rng.choice(["Yes", "No"], n),
            "TechSupport": tech,
            "Contract": contracts,
            "PaperlessBilling": rng.choice(["Yes", "No"], n),
            "PaymentMethod": rng.choice(["Electronic check", "Credit card (automatic)"], n),
            "MonthlyCharges": monthly,
            "TotalCharges": (monthly * tenure + rng.normal(0, 10, n)).clip(0).round(2),
            "Churn": rng.choice(["Yes", "No"], n, p=[0.27, 0.73]),
        }
    )

    etl = ChurnETL()
    clean, _ = etl.validate(df)
    return etl.transform(clean)


@pytest.fixture(scope="module")
def transformed_df() -> pd.DataFrame:
    return _make_df(150)


@pytest.fixture(scope="module")
def trained_model(transformed_df: pd.DataFrame) -> ChurnModel:
    model = ChurnModel()
    X, y = model.prepare_features(transformed_df)
    model.train(X, y)
    return model


# ─────────────────────────────────────────────────────────────────────────────
# Feature preparation
# ─────────────────────────────────────────────────────────────────────────────


def test_prepare_features_returns_correct_shape(
    transformed_df: pd.DataFrame,
) -> None:
    model = ChurnModel()
    X, y = model.prepare_features(transformed_df)
    assert len(X) == len(transformed_df)
    # At minimum the numeric features should all be present
    for col in ["tenure", "MonthlyCharges", "TotalCharges", "service_count"]:
        assert col in X.columns
    assert y is not None
    assert len(y) == len(transformed_df)


# ─────────────────────────────────────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────────────────────────────────────


def test_train_returns_metrics(trained_model: ChurnModel) -> None:
    assert trained_model._metrics, "Metrics dict should not be empty after training"
    expected_keys = ["accuracy", "precision", "recall", "f1_score", "auc_roc", "cv_mean_auc"]
    for key in expected_keys:
        assert key in trained_model._metrics, f"Missing metric: {key}"


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation
# ─────────────────────────────────────────────────────────────────────────────


def test_evaluate_returns_auc(
    trained_model: ChurnModel, transformed_df: pd.DataFrame
) -> None:
    X, y = trained_model.prepare_features(transformed_df)
    metrics = trained_model.evaluate(X, y)
    assert "auc_roc" in metrics
    assert 0.0 <= metrics["auc_roc"] <= 1.0


# ─────────────────────────────────────────────────────────────────────────────
# Prediction
# ─────────────────────────────────────────────────────────────────────────────


def test_predict_proba_between_0_and_1(
    trained_model: ChurnModel, transformed_df: pd.DataFrame
) -> None:
    scored = trained_model.predict_proba(transformed_df)
    assert "churn_probability" in scored.columns
    assert (scored["churn_probability"] >= 0).all()
    assert (scored["churn_probability"] <= 1).all()


def test_risk_tier_values_are_valid(
    trained_model: ChurnModel, transformed_df: pd.DataFrame
) -> None:
    scored = trained_model.predict_proba(transformed_df)
    valid_tiers = {"Low", "At Risk", "High Risk"}
    assert set(scored["risk_tier"].unique()).issubset(valid_tiers)


def test_recommended_action_not_empty(
    trained_model: ChurnModel, transformed_df: pd.DataFrame
) -> None:
    scored = trained_model.predict_proba(transformed_df)
    assert "recommended_action" in scored.columns
    assert scored["recommended_action"].notna().all()
    assert (scored["recommended_action"].str.len() > 0).all()


# ─────────────────────────────────────────────────────────────────────────────
# Feature importance
# ─────────────────────────────────────────────────────────────────────────────


def test_feature_importance_has_all_features(
    trained_model: ChurnModel, transformed_df: pd.DataFrame
) -> None:
    fi = trained_model.get_feature_importance()
    assert "feature" in fi.columns
    assert "coefficient" in fi.columns
    assert "direction" in fi.columns
    # The importance table should cover all features the model was trained on
    assert len(fi) == len(trained_model._feature_names)
    assert fi["direction"].isin(["Increases risk", "Decreases risk"]).all()


# ─────────────────────────────────────────────────────────────────────────────
# Persistence
# ─────────────────────────────────────────────────────────────────────────────


def test_save_and_load_model(
    trained_model: ChurnModel, transformed_df: pd.DataFrame, tmp_path: Path
) -> None:
    model_path = tmp_path / "model.pkl"
    trained_model.save(model_path)
    assert model_path.exists()

    loaded = ChurnModel()
    loaded.load(model_path)
    scored = loaded.predict_proba(transformed_df)
    assert len(scored) == len(transformed_df)
