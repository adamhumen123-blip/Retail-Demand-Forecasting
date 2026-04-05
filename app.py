"""
=============================================================================
  DEMAND FORECASTING — STREAMLIT DASHBOARD
  ------------------------------------------
  A simple, non-technical interface for running and viewing forecasts.

  Run:  streamlit run app.py
=============================================================================
"""

import warnings
warnings.filterwarnings("ignore")

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import timedelta

# ── Import the forecasting engine ──
from demand_forecast import (
    generate_synthetic_data, preprocess_data, feature_engineering,
    train_baseline, train_prophet, train_xgboost,
    evaluate_models, forecast_future, generate_insights,
    FEATURE_COLS, plot_forecasts, plot_feature_importance,
)

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(page_title="Demand Forecaster", page_icon="📦", layout="wide")

st.markdown("""
<style>
    .block-container {padding-top: 1.5rem;}
    h1 {font-size: 1.8rem !important;}
    .metric-card {
        background: #f8f9fb; border-radius: 10px;
        padding: 1rem; text-align: center; border: 1px solid #e0e4ea;
    }
</style>
""", unsafe_allow_html=True)

st.title("📦 Retail Demand Forecasting")
st.caption("Upload your sales CSV or run with demo data — get forecasts and insights in seconds.")

# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Settings")

    uploaded = st.file_uploader("Upload Sales CSV", type=["csv"],
                                 help="Needs columns: Date, Product_ID, Sales, Promotion")

    use_demo = st.checkbox("Use demo data", value=True if uploaded is None else False)

    test_days = st.slider("Test period (days)", 14, 90, 30)
    horizon   = st.slider("Forecast horizon (days)", 7, 90, 30)

    st.markdown("---")
    run_btn = st.button("🚀  Run Forecast", use_container_width=True, type="primary")

# ─────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────
@st.cache_data
def load(uploaded_file):
    if uploaded_file is not None:
        return pd.read_csv(uploaded_file, parse_dates=["Date"])
    return generate_synthetic_data()


raw = load(uploaded if not use_demo else None)
products = sorted(raw["Product_ID"].unique().tolist())

with st.sidebar:
    product_id = st.selectbox("Select Product", products)

# ─────────────────────────────────────────────
# RUN
# ─────────────────────────────────────────────
if run_btn:
    with st.spinner("Training models — hang tight …"):

        # preprocess + features
        df   = preprocess_data(raw, product_id)
        df_f = feature_engineering(df)

        split = df_f["Date"].max() - timedelta(days=test_days)
        train = df_f[df_f["Date"] <= split]
        test  = df_f[df_f["Date"] >  split]

        preds = {}

        # baseline
        preds["Baseline"] = train_baseline(train, test)

        # prophet
        _, pfc = train_prophet(train, test_days + horizon)
        pfc_test = pfc[pfc["ds"].isin(test["Date"])]
        preds["Prophet"] = pfc_test["yhat"].values[:len(test)]

        # xgboost
        xgb_model, xgb_p = train_xgboost(train, test, FEATURE_COLS)
        preds["XGBoost"] = xgb_p

        # evaluate
        eval_df = evaluate_models(test["Sales"].values, preds)

        # future
        future = forecast_future(xgb_model, df_f, FEATURE_COLS, horizon)

        # insights text
        insights = generate_insights(df, eval_df)

    # ── RESULTS ──
    st.success("✅  Forecast complete!")

    # metrics row
    best = eval_df.iloc[0]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Best Model", best["Model"])
    c2.metric("MAPE", f"{best['MAPE (%)']:.1f}%")
    c3.metric("RMSE", f"{best['RMSE']:.0f}")
    c4.metric("Avg Daily Sales", f"{df['Sales'].mean():.0f}")

    st.markdown("---")

    # ── Forecast chart ──
    st.subheader("📈 Actual vs Forecast")
    fig = plot_forecasts(train, test, preds,
                         title=f"Demand Forecast — {product_id}")
    st.pyplot(fig)

    # ── Future forecast chart ──
    st.subheader("🔮 30-Day Forward Forecast (XGBoost)")
    fig2, ax2 = plt.subplots(figsize=(12, 4))
    ax2.plot(future["Date"], future["Sales"], marker="o", ms=4,
             color="#1f77b4", lw=1.3)
    ax2.fill_between(future["Date"], future["Sales"] * 0.9,
                     future["Sales"] * 1.1, alpha=0.15, color="#1f77b4")
    ax2.set_title("Forecasted Daily Demand", fontsize=12)
    ax2.set_ylabel("Predicted Sales")
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    fig2.autofmt_xdate()
    plt.tight_layout()
    st.pyplot(fig2)
    plt.close(fig2)

    # ── Model comparison table ──
    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("🏆 Model Comparison")
        st.dataframe(eval_df.style.highlight_min(subset=["MAPE (%)", "RMSE"],
                      color="#d4edda"), use_container_width=True)

    with col_right:
        st.subheader("📊 Feature Importance")
        fig3 = plot_feature_importance(xgb_model, FEATURE_COLS)
        st.pyplot(fig3)

    # ── Insights ──
    st.markdown("---")
    st.subheader("💡 Business Insights")
    st.code(insights, language="text")

    # ── Download ──
    st.subheader("📥 Download Forecast")
    csv_bytes = future.to_csv(index=False).encode()
    st.download_button("Download 30-day forecast CSV", csv_bytes,
                       file_name="forecast_30d.csv", mime="text/csv")

else:
    # landing state
    st.info("👈  Configure settings in the sidebar and click **Run Forecast** to begin.")

    st.subheader("📋 Data Preview")
    prod_df = raw[raw["Product_ID"] == product_id].tail(60)
    st.line_chart(prod_df.set_index("Date")["Sales"], height=250)
    st.dataframe(raw[raw["Product_ID"] == product_id].tail(10), use_container_width=True)
