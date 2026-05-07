"""
Customer Churn Analysis Dashboard — Streamlit entry point.

Run:
    streamlit run app.py

This file is deliberately kept as a thin presentation layer.
All data logic lives in src/etl.py and src/model.py.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.etl import ChurnETL
from src.model import ChurnModel

# Constants
# Accept both the real Kaggle file and the synthetic fallback
_KAGGLE_PATH = Path("data/sample/telco.csv")
_SYNTHETIC_PATH = Path("data/sample/telco_churn.csv")
SAMPLE_DATA_PATH = _KAGGLE_PATH if _KAGGLE_PATH.exists() else _SYNTHETIC_PATH
OUTPUT_DIR = Path("output")
MODEL_PATH = OUTPUT_DIR / "model.pkl"
ACCENT = "#185FA5"
RISK_COLOURS = {"Low": "#28a745", "At Risk": "#fd7e14", "High Risk": "#dc3545"}

# Page configuration
st.set_page_config(
    page_title="Customer Churn Analysis",
    page_icon="📉",
    layout="wide",
)

st.markdown(
    """
    <style>
    /* Metric card */
    div[data-testid="metric-container"] {
        background: #F8F9FA;
        border: 1px solid #E9ECEF;
        border-radius: 8px;
        padding: 16px 20px;
    }
    /* Section headings */
    h2 { color: #185FA5 !important; }
    </style>
    """,
    unsafe_allow_html=True,
)

# Session helpers

@st.cache_resource(show_spinner=False)
def _get_etl() -> ChurnETL:
    return ChurnETL()


@st.cache_resource(show_spinner=False)
def _get_model() -> ChurnModel:
    return ChurnModel()


@st.cache_data(show_spinner=False)
def _run_pipeline(csv_bytes: bytes) -> tuple[pd.DataFrame, dict, list[str]]:
    """ETL → model pipeline, cached on the raw CSV bytes.

    Routes through etl.extract() so that the Kaggle IBM Telco column
    normaliser runs automatically before validation.
    """
    import tempfile

    etl = _get_etl()
    model = _get_model()
    logs: list[str] = []

    # Write bytes to a temp file so etl.extract() can detect the format
    # and apply the Kaggle normaliser if needed.
    with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as tmp:
        tmp.write(csv_bytes)
        tmp_path = tmp.name

    raw_df = etl.extract(tmp_path)
    logs.append(f"[EXTRACT] Loaded {len(raw_df):,} rows")

    # ETL
    validated, issues = etl.validate(raw_df)
    transformed = etl.transform(validated)
    etl.load(transformed, OUTPUT_DIR)
    logs += [
        f"[VALIDATE] {issues['rows_after']:,} clean rows "
        f"(removed {issues['rows_before'] - issues['rows_after']:,})",
        f"[TRANSFORM] Feature engineering complete",
        f"[LOAD] Output written to {OUTPUT_DIR}/",
    ]

    # Model — train fresh or load cached
    X, y = model.prepare_features(transformed)
    if MODEL_PATH.exists():
        model.load(MODEL_PATH)
        logs.append(f"[MODEL] Loaded saved model from {MODEL_PATH}")
    else:
        metrics = model.train(X, y)
        model.save(MODEL_PATH)
        logs.append(
            f"[MODEL] Trained — AUC-ROC {metrics['auc_roc']:.3f}, "
            f"CV AUC {metrics['cv_mean_auc']:.3f}"
        )

    scored = model.predict_proba(transformed)
    logs.append(
        f"[PREDICT] {(scored['risk_tier'] == 'High Risk').sum()} High Risk, "
        f"{(scored['risk_tier'] == 'At Risk').sum()} At Risk"
    )

    return scored, issues, logs


# SECTION 1 — Data load
st.title("📉 Customer Churn Analysis")
st.caption("Logistic regression pipeline · ETL + ML scoring · Portfolio Project 2 of 6")
st.markdown("---")

st.header("1 · Data Load")

use_sample = st.toggle("Use sample data", value=True)
uploaded_file = None if use_sample else st.file_uploader(
    "Upload a Telco-format CSV", type="csv"
)

# Resolve the CSV bytes to process
if use_sample:
    if not SAMPLE_DATA_PATH.exists():
        st.error(
            "Sample data not found. Run `python scripts/generate_sample_data.py` first."
        )
        st.stop()
    csv_bytes = SAMPLE_DATA_PATH.read_bytes()
elif uploaded_file is not None:
    csv_bytes = uploaded_file.read()
else:
    st.info("Upload a CSV file or enable the sample data toggle to continue.")
    st.stop()

with st.spinner("Running ETL pipeline and scoring model …"):
    df, issues, logs = _run_pipeline(csv_bytes)

# Pipeline execution log
with st.expander("Pipeline execution log", expanded=False):
    for line in logs:
        colour = (
            "#28a745" if "[EXTRACT]" in line or "[LOAD]" in line
            else "#185FA5" if "[VALIDATE]" in line or "[TRANSFORM]" in line
            else "#fd7e14" if "[MODEL]" in line
            else "#6c757d"
        )
        st.markdown(
            f'<span style="font-family:monospace;color:{colour}">{line}</span>',
            unsafe_allow_html=True,
        )

# Data quality report
st.subheader("Data quality report")
q1, q2, q3, q4 = st.columns(4)
q1.metric("Rows loaded", f"{issues['rows_before']:,}")
q2.metric(
    "Nulls removed",
    sum(v for v in issues["nulls"].values() if isinstance(v, (int, float)) and v > 0),
)
q3.metric("Duplicates removed", issues["duplicates"])
q4.metric("Clean rows", f"{issues['rows_after']:,}")

st.dataframe(df.head(), use_container_width=True, hide_index=True)

# SECTION 2 — KPI Header
st.markdown("---")
st.header("2 · Key Performance Indicators")

high_risk = df[df["risk_tier"] == "High Risk"]
churn_rate = round((df["Churn"] == "Yes").mean() * 100, 1)
revenue_at_risk = high_risk["MonthlyCharges"].sum()

k1, k2, k3, k4 = st.columns(4)
k1.metric("Total customers", f"{len(df):,}")
k2.metric(
    "Overall churn rate",
    f"{churn_rate}%",
    delta=f"{churn_rate - 25:.1f}pp vs 25% benchmark",
    delta_color="inverse",
)
k3.metric("High-risk customers", f"{len(high_risk):,}")
k4.metric(
    "Monthly revenue at risk",
    f"${revenue_at_risk:,.0f}",
    help="Sum of MonthlyCharges for all High Risk customers",
)

# SECTION 3 — Analysis charts
st.markdown("---")
st.header("3 · Churn Analysis")

model_obj = _get_model()

# Ensure the model is trained for feature importance
if model_obj._pipeline is None:
    X_all, y_all = model_obj.prepare_features(df)
    if y_all is not None:
        model_obj.train(X_all, y_all)
        model_obj.save(MODEL_PATH)

row1_left, row1_right = st.columns(2)

# Churn rate by contract type
with row1_left:
    st.subheader("Churn rate by contract type")
    contract_churn = (
        df.groupby("Contract")["Churn"]
        .apply(lambda s: (s == "Yes").mean() * 100)
        .reset_index()
        .rename(columns={"Churn": "Churn Rate (%)"})
        .sort_values("Churn Rate (%)", ascending=True)
    )
    fig_contract = px.bar(
        contract_churn,
        x="Churn Rate (%)",
        y="Contract",
        orientation="h",
        color="Churn Rate (%)",
        color_continuous_scale=[[0, "#cce5ff"], [1, ACCENT]],
        template="plotly_white",
        text_auto=".1f",
    )
    fig_contract.update_traces(texttemplate="%{x:.1f}%", textposition="outside")
    fig_contract.update_layout(
        coloraxis_showscale=False,
        margin=dict(l=0, r=30, t=10, b=0),
        height=280,
    )
    st.plotly_chart(fig_contract, use_container_width=True)

# Churn rate by tenure band
with row1_right:
    st.subheader("Churn rate by tenure band")
    tenure_order = ["0-12m", "13-24m", "25-48m", "49-72m"]
    tenure_churn = (
        df.groupby("tenure_band", observed=True)["Churn"]
        .apply(lambda s: (s == "Yes").mean() * 100)
        .reset_index()
        .rename(columns={"Churn": "Churn Rate (%)"})
    )
    tenure_churn["tenure_band"] = pd.Categorical(
        tenure_churn["tenure_band"], categories=tenure_order, ordered=True
    )
    tenure_churn = tenure_churn.sort_values("tenure_band")
    fig_tenure = px.line(
        tenure_churn,
        x="tenure_band",
        y="Churn Rate (%)",
        markers=True,
        template="plotly_white",
        color_discrete_sequence=[ACCENT],
    )
    fig_tenure.update_traces(line_width=3, marker_size=8)
    fig_tenure.update_layout(
        margin=dict(l=0, r=0, t=10, b=0),
        height=280,
        xaxis_title="Tenure band",
    )
    st.plotly_chart(fig_tenure, use_container_width=True)

row2_left, row2_right = st.columns(2)

# Feature importance
with row2_left:
    st.subheader("Feature importance (model coefficients)")
    if model_obj._pipeline is not None:
        fi = model_obj.get_feature_importance().head(10)
        fi["colour"] = fi["coefficient"].apply(
            lambda c: "#dc3545" if c > 0 else "#28a745"
        )
        fig_fi = go.Figure(
            go.Bar(
                x=fi["coefficient"],
                y=fi["label"],
                orientation="h",
                marker_color=fi["colour"],
                text=fi["coefficient"].apply(lambda c: f"{c:+.3f}"),
                textposition="outside",
            )
        )
        fig_fi.update_layout(
            template="plotly_white",
            margin=dict(l=0, r=40, t=10, b=0),
            height=320,
            xaxis_title="Coefficient (log-odds)",
            yaxis=dict(autorange="reversed"),
        )
        st.plotly_chart(fig_fi, use_container_width=True)
        st.caption(
            "🔴 Positive → increases churn risk &nbsp;|&nbsp; "
            "🟢 Negative → decreases churn risk",
            unsafe_allow_html=True,
        )
    else:
        st.info("Model not yet trained.")

# Risk tier donut
with row2_right:
    st.subheader("Risk tier distribution")
    tier_counts = df["risk_tier"].value_counts().reset_index()
    tier_counts.columns = ["Risk Tier", "Count"]
    fig_donut = go.Figure(
        go.Pie(
            labels=tier_counts["Risk Tier"],
            values=tier_counts["Count"],
            hole=0.55,
            marker_colors=[
                RISK_COLOURS.get(t, "#6c757d") for t in tier_counts["Risk Tier"]
            ],
            textinfo="label+percent",
            hovertemplate="%{label}: %{value} customers<extra></extra>",
        )
    )
    fig_donut.update_layout(
        template="plotly_white",
        margin=dict(l=0, r=0, t=10, b=0),
        height=320,
        showlegend=False,
    )
    st.plotly_chart(fig_donut, use_container_width=True)

# SECTION 4 — At-risk customer table
st.markdown("---")
st.header("4 · Customers Requiring Attention")

# Filter controls
fc1, fc2, fc3 = st.columns([2, 2, 2])
with fc1:
    tier_filter = st.multiselect(
        "Risk tier",
        ["High Risk", "At Risk", "Low"],
        default=["High Risk", "At Risk"],
    )
with fc2:
    contract_options = sorted(df["Contract"].dropna().unique().tolist())
    contract_filter = st.multiselect(
        "Contract type", contract_options, default=contract_options
    )
with fc3:
    min_prob = st.slider("Min churn probability (%)", 0, 100, 30, step=5)

# Apply filters
filtered = df[
    (df["risk_tier"].isin(tier_filter))
    & (df["Contract"].isin(contract_filter))
    & (df["churn_probability"] >= min_prob / 100)
].sort_values("churn_probability", ascending=False)

st.caption(
    f"Showing **{len(filtered):,}** customers — sorted by churn probability"
)

display_cols = {
    "CustomerID": "CustomerID",
    "tenure": "Tenure (mo.)",
    "Contract": "Contract",
    "MonthlyCharges": "Monthly $",
    "churn_probability": "Churn Prob.",
    "risk_tier": "Risk Tier",
    "recommended_action": "Recommended Action",
}

table_df = filtered[list(display_cols.keys())].rename(columns=display_cols).copy()
table_df["Churn Prob."] = (table_df["Churn Prob."] * 100).round(1).astype(str) + "%"
table_df["Monthly $"] = table_df["Monthly $"].apply(lambda v: f"${v:,.2f}")

st.dataframe(
    table_df,
    use_container_width=True,
    hide_index=True,
    column_config={
        "Risk Tier": st.column_config.TextColumn("Risk Tier", width="small"),
        "Churn Prob.": st.column_config.TextColumn("Churn Prob.", width="small"),
    },
)

# Export button
csv_export = filtered.to_csv(index=False).encode()
st.download_button(
    label="⬇ Export at-risk customers (CSV)",
    data=csv_export,
    file_name="at_risk_customers.csv",
    mime="text/csv",
)

# Footer
st.markdown("---")
st.caption(
    "Project 2 of 6 · Data & Business Analyst Portfolio · "
    "Theophilus Nyarko-Mensah · "
    "[LinkedIn](https://www.linkedin.com/in/theophilus-nyarko-mensah-8b2063129) · "
    "[View source on GitHub](https://github.com/YOUR_USERNAME/customer-churn)"
)
