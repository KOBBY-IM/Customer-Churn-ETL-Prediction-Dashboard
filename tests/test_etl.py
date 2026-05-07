"""
Unit tests for src/etl.py — ChurnETL class.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pandas as pd
import pytest

from src.etl import ChurnETL

# ─────────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────────

REQUIRED_COLUMNS = [
    "CustomerID", "gender", "SeniorCitizen", "tenure",
    "PhoneService", "MultipleLines", "InternetService",
    "OnlineSecurity", "TechSupport", "Contract",
    "PaperlessBilling", "PaymentMethod",
    "MonthlyCharges", "TotalCharges", "Churn",
]


def _minimal_df(n: int = 10) -> pd.DataFrame:
    """Return a small valid DataFrame with all required columns."""
    return pd.DataFrame(
        {
            "CustomerID": [f"C{i:03d}" for i in range(n)],
            "gender": ["Male"] * n,
            "SeniorCitizen": [0] * n,
            "tenure": list(range(1, n + 1)),
            "PhoneService": ["Yes"] * n,
            "MultipleLines": ["No"] * n,
            "InternetService": ["DSL"] * n,
            "OnlineSecurity": ["Yes"] * n,
            "TechSupport": (["Yes", "No"] * (n // 2 + 1))[:n],
            "Contract": (["Month-to-month", "One year", "Two year"] * (n // 3 + 1))[:n],
            "PaperlessBilling": ["Yes"] * n,
            "PaymentMethod": ["Electronic check"] * n,
            "MonthlyCharges": [50.0 + i for i in range(n)],
            "TotalCharges": [500.0 + i * 10 for i in range(n)],
            "Churn": (["No"] * (n - 2) + ["Yes", "Yes"]),
        }
    )


@pytest.fixture
def etl() -> ChurnETL:
    return ChurnETL()


@pytest.fixture
def sample_csv(tmp_path: Path) -> Path:
    """Write a minimal CSV to a temp file and return its path."""
    csv_path = tmp_path / "test.csv"
    _minimal_df().to_csv(csv_path, index=False)
    return csv_path


# ─────────────────────────────────────────────────────────────────────────────
# Extract
# ─────────────────────────────────────────────────────────────────────────────


def test_extract_loads_csv(etl: ChurnETL, sample_csv: Path) -> None:
    df = etl.extract(sample_csv)
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 10
    assert set(REQUIRED_COLUMNS).issubset(df.columns)


# ─────────────────────────────────────────────────────────────────────────────
# Validate
# ─────────────────────────────────────────────────────────────────────────────


def test_validate_detects_nulls(etl: ChurnETL) -> None:
    df = _minimal_df(10)
    df.loc[0, "MonthlyCharges"] = None  # non-critical null
    _, issues = etl.validate(df)
    assert issues["nulls"]["MonthlyCharges"] >= 1


def test_validate_detects_duplicates(etl: ChurnETL) -> None:
    df = _minimal_df(10)
    # Duplicate first row CustomerID
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    _, issues = etl.validate(df)
    assert issues["duplicates"] == 1


def test_validate_raises_on_missing_column(etl: ChurnETL) -> None:
    df = _minimal_df(5).drop(columns=["Churn"])
    with pytest.raises(ValueError, match="Missing required columns"):
        etl.validate(df)


def test_validate_drops_null_churn_rows(etl: ChurnETL) -> None:
    df = _minimal_df(10)
    df.loc[0, "Churn"] = None
    clean, issues = etl.validate(df)
    assert issues["rows_after"] == 9
    assert clean["Churn"].isnull().sum() == 0


# ─────────────────────────────────────────────────────────────────────────────
# Transform
# ─────────────────────────────────────────────────────────────────────────────


def test_transform_creates_tenure_band(etl: ChurnETL) -> None:
    df = _minimal_df(10)
    clean, _ = etl.validate(df)
    transformed = etl.transform(clean)
    assert "tenure_band" in transformed.columns
    assert transformed["tenure_band"].notna().all()


def test_transform_creates_service_count(etl: ChurnETL) -> None:
    df = _minimal_df(10)
    clean, _ = etl.validate(df)
    transformed = etl.transform(clean)
    assert "service_count" in transformed.columns
    # All rows have PhoneService=Yes so service_count >= 1
    assert (transformed["service_count"] >= 1).all()


def test_transform_creates_risk_score_raw(etl: ChurnETL) -> None:
    df = _minimal_df(10)
    clean, _ = etl.validate(df)
    transformed = etl.transform(clean)
    assert "risk_score_raw" in transformed.columns


def test_risk_score_clipped_between_0_and_1(etl: ChurnETL) -> None:
    df = _minimal_df(20)
    # Force extreme values to test clipping
    df["tenure"] = 0
    df["MonthlyCharges"] = 120.0
    df["Contract"] = "Month-to-month"
    df["TechSupport"] = "No"
    clean, _ = etl.validate(df)
    transformed = etl.transform(clean)
    assert (transformed["risk_score_raw"] >= 0).all()
    assert (transformed["risk_score_raw"] <= 1).all()


# ─────────────────────────────────────────────────────────────────────────────
# Load
# ─────────────────────────────────────────────────────────────────────────────


def test_load_writes_output_files(etl: ChurnETL, tmp_path: Path) -> None:
    df = _minimal_df(20)
    clean, _ = etl.validate(df)
    transformed = etl.transform(clean)
    paths = etl.load(transformed, tmp_path)

    assert paths["clean_dataset"].exists()
    assert paths["at_risk"].exists()
    assert paths["summary_stats"].exists()

    # Validate summary JSON is parseable and has expected keys
    with open(paths["summary_stats"]) as fh:
        summary = json.load(fh)
    required_keys = [
        "total_customers", "churn_rate_pct", "at_risk_count",
        "avg_monthly_charges", "revenue_at_risk",
        "churn_by_contract", "churn_by_tenure_band",
    ]
    for key in required_keys:
        assert key in summary, f"Missing key in summary_stats.json: {key}"
