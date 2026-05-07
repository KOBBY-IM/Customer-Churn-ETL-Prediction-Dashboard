"""
ETL pipeline for customer churn data.

Accepts two CSV formats automatically:
  • Synthetic format  — column names as in data/sample/telco_churn.csv
  • IBM Kaggle format — the full 50-column Telco dataset (telco.csv)
    The pipeline detects the Kaggle format by the presence of "Churn Label"
    and normalises column names/values before validation.

Usage (CLI):
    python src/etl.py --input data/sample/telco.csv --output output/

Usage (Python):
    from src.etl import ChurnETL
    etl = ChurnETL()
    clean_df = etl.run("data/sample/telco.csv", "output/")
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# Mapping from the Kaggle 50-column schema → our standard schema.
# Only columns we actually use are listed here.
KAGGLE_COL_MAP: dict[str, str] = {
    "Customer ID": "CustomerID",
    "Gender": "gender",
    "Senior Citizen": "SeniorCitizen",   # Yes/No → 1/0 (handled in normaliser)
    "Tenure in Months": "tenure",
    "Phone Service": "PhoneService",
    "Multiple Lines": "MultipleLines",
    "Online Security": "OnlineSecurity",
    "Premium Tech Support": "TechSupport",
    "Contract": "Contract",              # value casing normalised below
    "Paperless Billing": "PaperlessBilling",
    "Payment Method": "PaymentMethod",   # value names normalised below
    "Monthly Charge": "MonthlyCharges",
    "Total Charges": "TotalCharges",
    "Churn Label": "Churn",
}

# Contract value casing: Kaggle uses Title Case
KAGGLE_CONTRACT_MAP = {
    "Month-to-Month": "Month-to-month",
    "One Year": "One year",
    "Two Year": "Two year",
}

# Payment method names differ between the two datasets
KAGGLE_PAYMENT_MAP = {
    "Bank Withdrawal": "Bank transfer (automatic)",
    "Credit Card": "Credit card (automatic)",
    "Mailed Check": "Mailed check",
}

REQUIRED_COLUMNS = [
    "CustomerID",
    "gender",
    "SeniorCitizen",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "TechSupport",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
    "Churn",
]

# Columns considered "service" fields for the service_count feature
SERVICE_COLUMNS = [
    "PhoneService",
    "MultipleLines",
    "OnlineSecurity",
    "TechSupport",
    "PaperlessBilling",
]

# Weights used in the heuristic risk score before ML scoring
RISK_WEIGHTS = {
    "tenure_per_month": -0.03,
    "monthly_charge_per_dollar": 0.01,
    "contract_month_to_month": 0.4,
    "contract_one_year": 0.1,
    "contract_two_year": -0.2,
    "tech_support_no": 0.2,
    "tech_support_yes": -0.1,
}


class ChurnETL:
    """Extract, validate, transform, and load customer churn data."""

    # Public interface

    def extract(self, filepath: str | Path) -> pd.DataFrame:
        """Load raw CSV from *filepath* into a DataFrame.

        Automatically detects the IBM Kaggle Telco format (identified by the
        presence of the "Churn Label" column) and normalises it to our standard
        schema before returning, so all downstream steps are format-agnostic.
        """
        filepath = Path(filepath)
        print(f"[EXTRACT] Reading {filepath}")
        if not filepath.exists():
            raise FileNotFoundError(f"Input file not found: {filepath}")
        df = pd.read_csv(filepath)
        print(f"[EXTRACT] Loaded {len(df):,} rows × {len(df.columns)} columns")

        if "Churn Label" in df.columns:
            print("[EXTRACT] Kaggle IBM Telco format detected — normalising columns …")
            df = self._normalize_kaggle(df)
            print(f"[EXTRACT] Normalised to {len(df.columns)} standard columns")

        return df

    def validate(self, df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
        """
        Check data quality and return a cleaned copy plus an issues report.

        The issues dict contains:
            nulls, duplicates, type_errors, rows_before, rows_after
        """
        print("[VALIDATE] Running data-quality checks …")
        issues: dict[str, Any] = {
            "rows_before": len(df),
            "nulls": {},
            "duplicates": 0,
            "type_errors": [],
            "rows_after": 0,
        }
        df = df.copy()

        # 1. Required columns
        missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

        # 2. Null counts — drop rows without CustomerID or Churn
        issues["nulls"] = df.isnull().sum().to_dict()
        critical_nulls = df["CustomerID"].isnull() | df["Churn"].isnull()
        dropped_nulls = int(critical_nulls.sum())
        if dropped_nulls:
            print(f"[VALIDATE] Dropping {dropped_nulls} rows with null CustomerID or Churn")
            df = df[~critical_nulls].copy()

        # 3. CustomerID uniqueness
        dup_mask = df.duplicated(subset=["CustomerID"], keep="first")
        issues["duplicates"] = int(dup_mask.sum())
        if issues["duplicates"]:
            print(f"[VALIDATE] Removing {issues['duplicates']} duplicate CustomerIDs")
            df = df[~dup_mask].copy()

        # 4. Numeric positivity
        for col in ["MonthlyCharges", "TotalCharges"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            non_positive = df[col].isnull() | (df[col] < 0)
            if non_positive.any():
                issues["type_errors"].append(
                    f"{col}: {int(non_positive.sum())} non-positive / non-numeric values set to NaN"
                )

        # 5. tenure >= 0
        df["tenure"] = pd.to_numeric(df["tenure"], errors="coerce")
        bad_tenure = df["tenure"].isnull() | (df["tenure"] < 0)
        if bad_tenure.any():
            issues["type_errors"].append(
                f"tenure: {int(bad_tenure.sum())} negative / non-numeric values"
            )

        # 6. Churn values
        invalid_churn = ~df["Churn"].isin(["Yes", "No"])
        if invalid_churn.any():
            issues["type_errors"].append(
                f"Churn: {int(invalid_churn.sum())} values outside Yes/No"
            )

        issues["rows_after"] = len(df)
        print(
            f"[VALIDATE] Complete — {issues['rows_after']:,} clean rows "
            f"(removed {issues['rows_before'] - issues['rows_after']:,})"
        )
        return df, issues

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Enrich the clean DataFrame with derived features for modelling."""
        print("[TRANSFORM] Engineering features …")
        df = df.copy()

        # tenure_band — business-readable cohort label
        bins = [0, 12, 24, 48, 72]
        labels = ["0-12m", "13-24m", "25-48m", "49-72m"]
        df["tenure_band"] = pd.cut(
            df["tenure"], bins=bins, labels=labels, include_lowest=True
        )

        # charges_per_month — normalised spend (avoids div-by-zero with tenure+1)
        df["charges_per_month"] = df["TotalCharges"] / (df["tenure"] + 1)

        # service_count — breadth of engagement
        df["service_count"] = (
            df[SERVICE_COLUMNS].apply(lambda col: col == "Yes").sum(axis=1)
        )

        # is_high_value — top-quartile spender flag
        q75 = df["MonthlyCharges"].quantile(0.75)
        df["is_high_value"] = df["MonthlyCharges"] > q75

        # risk_score_raw — interpretable heuristic used before the model is trained
        score = np.zeros(len(df))
        score += RISK_WEIGHTS["tenure_per_month"] * df["tenure"].fillna(0)
        score += RISK_WEIGHTS["monthly_charge_per_dollar"] * df["MonthlyCharges"].fillna(0)

        contract = df["Contract"].str.lower().fillna("")
        score += np.where(contract == "month-to-month", RISK_WEIGHTS["contract_month_to_month"], 0)
        score += np.where(contract == "one year", RISK_WEIGHTS["contract_one_year"], 0)
        score += np.where(contract == "two year", RISK_WEIGHTS["contract_two_year"], 0)

        tech = df["TechSupport"].fillna("No")
        score += np.where(tech == "No", RISK_WEIGHTS["tech_support_no"], 0)
        score += np.where(tech == "Yes", RISK_WEIGHTS["tech_support_yes"], 0)

        df["risk_score_raw"] = np.clip(score, 0.0, 1.0)

        print(f"[TRANSFORM] Done — {len(df.columns)} columns in output")
        return df

    def load(self, df: pd.DataFrame, output_dir: str | Path) -> dict[str, Path]:
        """
        Persist pipeline outputs to *output_dir* and return a dict of written paths.

        Writes:
            clean_dataset.csv  — full transformed dataset
            at_risk.csv        — rows where risk_score_raw > 0.6
            summary_stats.json — KPI summary consumed by the dashboard
        """
        print("[LOAD] Writing output files …")
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        paths: dict[str, Path] = {}

        # Full dataset
        clean_path = output_dir / "clean_dataset.csv"
        df.to_csv(clean_path, index=False)
        paths["clean_dataset"] = clean_path
        print(f"[LOAD]   ✓ clean_dataset.csv ({len(df):,} rows)")

        # At-risk subset
        at_risk = df[df["risk_score_raw"] > 0.6].copy()
        at_risk_path = output_dir / "at_risk.csv"
        at_risk.to_csv(at_risk_path, index=False)
        paths["at_risk"] = at_risk_path
        print(f"[LOAD]   ✓ at_risk.csv ({len(at_risk):,} rows)")

        # Summary statistics
        summary = self._build_summary(df, at_risk)
        stats_path = output_dir / "summary_stats.json"
        with open(stats_path, "w") as fh:
            json.dump(summary, fh, indent=2)
        paths["summary_stats"] = stats_path
        print(f"[LOAD]   ✓ summary_stats.json")

        return paths

    def run(self, filepath: str | Path, output_dir: str | Path) -> pd.DataFrame:
        """Execute the full ETL pipeline and return the clean, transformed DataFrame."""
        raw = self.extract(filepath)
        clean, _ = self.validate(raw)
        transformed = self.transform(clean)
        self.load(transformed, output_dir)
        return transformed

    # Private helpers

    def _normalize_kaggle(self, df: pd.DataFrame) -> pd.DataFrame:
        """Convert the IBM Kaggle Telco dataset into our standard column schema."""
        df = df.copy()

        # Rename columns that have a direct 1-to-1 mapping
        df = df.rename(columns=KAGGLE_COL_MAP)

        # Derive InternetService from Internet Service (Yes/No) + Internet Type
        # Kaggle splits these into two columns; we merge them back into one.
        if "Internet Type" in df.columns:
            def _map_internet(row: pd.Series) -> str:
                if str(row.get("Internet Service", "Yes")).strip().lower() == "no":
                    return "No"
                itype = str(row["Internet Type"]).strip()
                return {
                    "Fiber Optic": "Fiber optic",
                    "DSL": "DSL",
                    "Cable": "Cable",
                }.get(itype, "No")

            df["InternetService"] = df.apply(_map_internet, axis=1)

        # SeniorCitizen: "Yes"/"No" → 1/0
        if "SeniorCitizen" in df.columns:
            df["SeniorCitizen"] = df["SeniorCitizen"].map({"Yes": 1, "No": 0}).fillna(0).astype(int)

        # Contract value casing
        if "Contract" in df.columns:
            df["Contract"] = df["Contract"].replace(KAGGLE_CONTRACT_MAP)

        # Payment method value names
        if "PaymentMethod" in df.columns:
            df["PaymentMethod"] = df["PaymentMethod"].replace(KAGGLE_PAYMENT_MAP)

        # MultipleLines: Kaggle only has Yes/No; add "No phone service" for rows with no phone
        if "MultipleLines" in df.columns and "PhoneService" in df.columns:
            no_phone = df["PhoneService"].str.strip().str.lower() == "no"
            df.loc[no_phone, "MultipleLines"] = "No phone service"

        # OnlineSecurity / TechSupport: add "No internet service" for rows without internet
        no_internet = df.get("InternetService", pd.Series("Yes", index=df.index)) == "No"
        for col in ["OnlineSecurity", "TechSupport"]:
            if col in df.columns:
                df.loc[no_internet, col] = "No internet service"

        # Keep only the columns our pipeline expects (drop Kaggle-only extras)
        df = df[[c for c in REQUIRED_COLUMNS if c in df.columns]]

        return df

    def _build_summary(
        self, df: pd.DataFrame, at_risk: pd.DataFrame
    ) -> dict[str, Any]:
        """Compile KPI summary statistics for the dashboard."""
        churn_mask = df["Churn"] == "Yes"

        def churn_rate_by(col: str) -> dict[str, float]:
            return (
                df.groupby(col, observed=True)["Churn"]
                .apply(lambda s: round((s == "Yes").mean() * 100, 1))
                .to_dict()
            )

        top_drivers = [
            "Month-to-month contract",
            "Fiber optic internet",
            "No tech support",
            "High monthly charges",
            "Low tenure (< 12 months)",
        ]

        return {
            "total_customers": len(df),
            "churn_rate_pct": round(churn_mask.mean() * 100, 1),
            "at_risk_count": len(at_risk),
            "avg_monthly_charges": round(df["MonthlyCharges"].mean(), 2),
            "revenue_at_risk": round(at_risk["MonthlyCharges"].sum(), 2),
            "churn_by_contract": churn_rate_by("Contract"),
            "churn_by_tenure_band": churn_rate_by("tenure_band"),
            "churn_by_internet_service": churn_rate_by("InternetService"),
            "top_churn_drivers": top_drivers,
        }


# CLI entry point

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the ChurnETL pipeline.")
    parser.add_argument("--input", required=True, type=Path, help="Path to raw CSV")
    parser.add_argument(
        "--output", default="output/", type=Path, help="Output directory"
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    etl = ChurnETL()
    result = etl.run(args.input, args.output)
    print(f"\n[ETL] Pipeline complete — {len(result):,} rows ready for modelling.")
