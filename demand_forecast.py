"""
=============================================================================
  RETAIL DEMAND FORECASTING SYSTEM
  ---------------------------------
  A production-ready demand forecasting pipeline that:
    • Generates or loads retail sales data
    • Engineers time-series features (lags, rolling stats, calendar)
    • Trains & compares Baseline / Prophet / XGBoost models
    • Produces 30-day forecasts with business insights

  Author : Senior Data Science Team
  Version: 1.0
=============================================================================
"""

import warnings, os, sys
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                       # headless-safe backend
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
from datetime import timedelta

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error

try:
    from prophet import Prophet
except ImportError:
    from fbprophet import Prophet

import xgboost as xgb

# ─────────────────────────────────────────────
# 1. DATA GENERATION
# ─────────────────────────────────────────────
def generate_synthetic_data(
    start_date: str = "2022-01-01",
    end_date:   str = "2023-12-31",
    products:   list = None,
    seed:       int  = 42,
) -> pd.DataFrame:
    """
    Create a realistic retail dataset with trend, seasonality,
    promotions, price variation, missing dates, and demand spikes.
    """
    np.random.seed(seed)
    products = products or ["SKU_A", "SKU_B", "SKU_C"]
    dates = pd.date_range(start_date, end_date, freq="D")

    rows = []
    for pid in products:
        base   = np.random.randint(80, 200)           # base demand
        trend  = np.random.uniform(0.02, 0.08)        # daily trend slope
        base_price = round(np.random.uniform(5, 30), 2)

        for i, dt in enumerate(dates):
            # — skip ~3 % of dates to simulate missing data —
            if np.random.random() < 0.03:
                continue

            # seasonality (weekly + yearly)
            weekly   = 15 * np.sin(2 * np.pi * dt.dayofweek / 7)
            yearly   = 25 * np.sin(2 * np.pi * dt.dayofyear / 365)
            promo    = int(np.random.random() < 0.12)     # ~12 % promo days
            promo_lift = promo * np.random.randint(20, 60)

            noise  = np.random.normal(0, 10)
            sales  = max(0, round(base + trend * i + weekly + yearly
                                  + promo_lift + noise))
            price  = round(base_price * (0.85 if promo else 1.0)
                           + np.random.normal(0, 0.5), 2)

            rows.append({
                "Date":       dt,
                "Product_ID": pid,
                "Sales":      sales,
                "Promotion":  promo,
                "Price":      max(1.0, price),
            })

    df = pd.DataFrame(rows)
    return df


# ─────────────────────────────────────────────
# 2. DATA LOADING & PREPROCESSING
# ─────────────────────────────────────────────
def load_data(path: str = None) -> pd.DataFrame:
    """Load CSV or generate synthetic data."""
    if path and os.path.exists(path):
        df = pd.read_csv(path, parse_dates=["Date"])
    else:
        print("⚙  No file found — generating synthetic dataset …")
        df = generate_synthetic_data()
    return df


def preprocess_data(df: pd.DataFrame, product_id: str = None) -> pd.DataFrame:
    """
    • Filter to one product (or the first found)
    • Reindex to a complete daily calendar
    • Fill gaps & cap outliers
    """
    if product_id is None:
        product_id = df["Product_ID"].unique()[0]

    pdf = df[df["Product_ID"] == product_id].copy()
    pdf = pdf.set_index("Date").sort_index()

    # complete daily index
    full_idx = pd.date_range(pdf.index.min(), pdf.index.max(), freq="D")
    pdf = pdf.reindex(full_idx)
    pdf.index.name = "Date"

    # fill missing values
    pdf["Sales"]     = pdf["Sales"].interpolate(method="linear").fillna(0).astype(int)
    pdf["Promotion"] = pdf["Promotion"].fillna(0).astype(int)
    if "Price" in pdf.columns:
        pdf["Price"] = pdf["Price"].interpolate().bfill().ffill()
    pdf["Product_ID"] = product_id

    # outlier capping (IQR × 2.5)
    q1, q3 = pdf["Sales"].quantile(0.25), pdf["Sales"].quantile(0.75)
    iqr = q3 - q1
    upper = q3 + 2.5 * iqr
    pdf["Sales"] = pdf["Sales"].clip(upper=upper).astype(int)

    pdf = pdf.reset_index().rename(columns={"index": "Date"})
    return pdf


# ─────────────────────────────────────────────
# 3. FEATURE ENGINEERING
# ─────────────────────────────────────────────
def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build features that capture trend, lags, rolling stats,
    calendar effects, and promotion flags.
    """
    df = df.copy()

    # lag features
    for lag in [1, 7, 14]:
        df[f"lag_{lag}"] = df["Sales"].shift(lag)

    # rolling statistics
    for win in [7, 14]:
        df[f"roll_mean_{win}"]  = df["Sales"].shift(1).rolling(win).mean()
        df[f"roll_std_{win}"]   = df["Sales"].shift(1).rolling(win).std()

    # calendar features
    df["dayofweek"]  = df["Date"].dt.dayofweek
    df["month"]      = df["Date"].dt.month
    df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)
    df["day"]        = df["Date"].dt.day
    df["quarter"]    = df["Date"].dt.quarter

    # trend proxy (ordinal day)
    df["trend"] = (df["Date"] - df["Date"].min()).dt.days

    # drop rows without enough history for features
    df = df.dropna().reset_index(drop=True)
    return df


# ─────────────────────────────────────────────
# 4. MODEL TRAINING
# ─────────────────────────────────────────────
FEATURE_COLS = [
    "lag_1", "lag_7", "lag_14",
    "roll_mean_7", "roll_mean_14",
    "roll_std_7", "roll_std_14",
    "dayofweek", "month", "is_weekend",
    "day", "quarter", "trend", "Promotion",
]


def _safe_mape(y_true, y_pred):
    """MAPE that ignores zero-actual rows."""
    mask = y_true != 0
    if mask.sum() == 0:
        return 0.0
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def train_baseline(train: pd.DataFrame, test: pd.DataFrame):
    """7-day rolling average baseline."""
    preds = train["Sales"].rolling(7).mean().iloc[-1]
    forecast = np.full(len(test), preds)
    return forecast


def train_prophet(train: pd.DataFrame, forecast_periods: int):
    """Facebook Prophet with promotion regressor."""
    pr = train.rename(columns={"Date": "ds", "Sales": "y"})[["ds", "y", "Promotion"]]
    m = Prophet(yearly_seasonality=True, weekly_seasonality=True,
                daily_seasonality=False, changepoint_prior_scale=0.05)
    m.add_regressor("Promotion")
    m.fit(pr)

    future = m.make_future_dataframe(periods=forecast_periods)
    # for the forecast horizon assume no promo (conservative)
    future = future.merge(pr[["ds", "Promotion"]], on="ds", how="left")
    future["Promotion"] = future["Promotion"].fillna(0)

    fc = m.predict(future)
    return m, fc


def train_xgboost(train: pd.DataFrame, test: pd.DataFrame, feature_cols: list):
    """Gradient boosted trees via XGBoost."""
    X_tr, y_tr = train[feature_cols], train["Sales"]
    X_te = test[feature_cols]

    model = xgb.XGBRegressor(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbosity=0,
    )
    model.fit(X_tr, y_tr)
    preds = model.predict(X_te)
    return model, preds


# ─────────────────────────────────────────────
# 5. EVALUATION
# ─────────────────────────────────────────────
def evaluate_models(actual, preds_dict: dict) -> pd.DataFrame:
    """Return a comparison DataFrame of MAPE & RMSE for each model."""
    rows = []
    for name, preds in preds_dict.items():
        rmse = np.sqrt(mean_squared_error(actual, preds))
        mape = _safe_mape(np.array(actual), np.array(preds))
        rows.append({"Model": name, "RMSE": round(rmse, 2), "MAPE (%)": round(mape, 2)})
    return pd.DataFrame(rows).sort_values("MAPE (%)")


# ─────────────────────────────────────────────
# 6. VISUALIZATION
# ─────────────────────────────────────────────
def plot_forecasts(train, test, preds_dict, title="", save_path=None):
    """Actual vs forecast comparison plot."""
    fig, ax = plt.subplots(figsize=(14, 5))

    ax.plot(train["Date"], train["Sales"], color="#333", lw=0.8, label="Train")
    ax.plot(test["Date"],  test["Sales"],  color="black", lw=1.2, label="Actual (test)")

    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
    for i, (name, preds) in enumerate(preds_dict.items()):
        ax.plot(test["Date"], preds, lw=1.3, ls="--",
                color=colors[i % len(colors)], label=name)

    ax.axvspan(test["Date"].iloc[0], test["Date"].iloc[-1],
               alpha=0.07, color="orange", label="Forecast horizon")
    ax.set_title(title or "Demand Forecast — Actual vs Models", fontsize=13)
    ax.set_xlabel("Date"); ax.set_ylabel("Sales")
    ax.legend(fontsize=9)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    fig.autofmt_xdate()
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return fig


def plot_feature_importance(model, feature_cols, save_path=None):
    """XGBoost feature importance bar chart."""
    imp = pd.Series(model.feature_importances_, index=feature_cols).sort_values()
    fig, ax = plt.subplots(figsize=(7, 5))
    imp.plot.barh(ax=ax, color="#1f77b4")
    ax.set_title("XGBoost — Feature Importance", fontsize=12)
    ax.set_xlabel("Importance")
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return fig


# ─────────────────────────────────────────────
# 7. BUSINESS INSIGHTS
# ─────────────────────────────────────────────
def generate_insights(df: pd.DataFrame, eval_table: pd.DataFrame) -> str:
    """Produce a plain-English insights summary."""
    best = eval_table.iloc[0]
    avg_sales = df["Sales"].mean()
    promo_avg = df.loc[df["Promotion"] == 1, "Sales"].mean()
    no_promo  = df.loc[df["Promotion"] == 0, "Sales"].mean()
    promo_lift_pct = ((promo_avg - no_promo) / no_promo * 100) if no_promo else 0

    weekday_avg = (df.groupby(df["Date"].dt.day_name())["Sales"]
                     .mean().sort_values(ascending=False))
    peak_day = weekday_avg.index[0]
    low_day  = weekday_avg.index[-1]

    monthly = df.groupby(df["Date"].dt.month)["Sales"].mean()
    peak_month = monthly.idxmax()
    low_month  = monthly.idxmin()

    lines = [
        "=" * 60,
        "  BUSINESS INSIGHTS REPORT",
        "=" * 60,
        "",
        f"📊  Average daily sales : {avg_sales:.0f} units",
        f"📈  Promotion impact    : +{promo_lift_pct:.1f}% lift vs non-promo days",
        f"🗓   Peak weekday        : {peak_day}   |  Slowest: {low_day}",
        f"📅  Peak month          : Month {peak_month}   |  Lowest: Month {low_month}",
        "",
        f"🏆  Best model          : {best['Model']}  "
        f"(MAPE {best['MAPE (%)']:.1f}%, RMSE {best['RMSE']:.1f})",
        "",
        "💡  RECOMMENDATIONS:",
        f"   • Schedule promotions around {low_day}s to lift slow-day demand.",
        f"   • Stock up for Month {peak_month} (historical demand peak).",
        f"   • Use {best['Model']} forecasts for replenishment planning.",
        "   • Re-train monthly as new sales data accumulates.",
        "=" * 60,
    ]
    return "\n".join(lines)


# ─────────────────────────────────────────────
# 8. FUTURE FORECAST (BEYOND AVAILABLE DATA)
# ─────────────────────────────────────────────
def forecast_future(model_xgb, df_feat: pd.DataFrame,
                    feature_cols: list, horizon: int = 30) -> pd.DataFrame:
    """
    Roll forward day-by-day for `horizon` days using the XGBoost model,
    feeding each prediction back into lag / rolling features.
    """
    history = df_feat.copy()
    future_rows = []

    last_date = history["Date"].max()
    for d in range(1, horizon + 1):
        new_date = last_date + timedelta(days=d)
        row = {}
        row["Date"]      = new_date
        row["Promotion"] = 0                          # assume no promo
        row["trend"]     = (new_date - history["Date"].min()).days
        row["dayofweek"] = new_date.weekday()
        row["month"]     = new_date.month
        row["is_weekend"]= int(new_date.weekday() >= 5)
        row["day"]       = new_date.day
        row["quarter"]   = (new_date.month - 1) // 3 + 1

        recent = pd.concat([history[["Date", "Sales"]],
                            pd.DataFrame(future_rows)[["Date", "Sales"]]]
                           if future_rows else [history[["Date", "Sales"]]])
        recent = recent.sort_values("Date").reset_index(drop=True)

        row["lag_1"]  = recent["Sales"].iloc[-1]
        row["lag_7"]  = recent["Sales"].iloc[-7]  if len(recent) >= 7  else recent["Sales"].mean()
        row["lag_14"] = recent["Sales"].iloc[-14] if len(recent) >= 14 else recent["Sales"].mean()
        row["roll_mean_7"]  = recent["Sales"].iloc[-7:].mean()
        row["roll_mean_14"] = recent["Sales"].iloc[-14:].mean()
        row["roll_std_7"]   = recent["Sales"].iloc[-7:].std()
        row["roll_std_14"]  = recent["Sales"].iloc[-14:].std()

        X = pd.DataFrame([row])[feature_cols]
        pred = float(model_xgb.predict(X)[0])
        row["Sales"] = max(0, round(pred))
        future_rows.append(row)

    return pd.DataFrame(future_rows)


# ─────────────────────────────────────────────
# 9. MAIN PIPELINE
# ─────────────────────────────────────────────
def run_pipeline(csv_path: str = None, product_id: str = None,
                 test_days: int = 30, forecast_horizon: int = 30,
                 output_dir: str = "output"):
    """End-to-end run: load → preprocess → train → evaluate → forecast → insights."""
    os.makedirs(output_dir, exist_ok=True)

    # ── Load ──
    raw = load_data(csv_path)
    products = raw["Product_ID"].unique().tolist()
    if product_id is None:
        product_id = products[0]
    print(f"✅  Products found: {products}")
    print(f"✅  Running pipeline for: {product_id}\n")

    # ── Preprocess ──
    df = preprocess_data(raw, product_id)
    df_feat = feature_engineering(df)

    # ── Train / test split (last N days) ──
    split_date = df_feat["Date"].max() - timedelta(days=test_days)
    train = df_feat[df_feat["Date"] <= split_date].copy()
    test  = df_feat[df_feat["Date"] >  split_date].copy()
    print(f"   Train: {len(train)} rows  |  Test: {len(test)} rows")

    # ── Models ──
    preds = {}

    # Baseline
    baseline_fc = train_baseline(train, test)
    preds["Baseline (7d MA)"] = baseline_fc

    # Prophet
    prophet_model, prophet_fc = train_prophet(train, forecast_periods=test_days + forecast_horizon)
    prophet_test = prophet_fc[prophet_fc["ds"].isin(test["Date"])]
    preds["Prophet"] = prophet_test["yhat"].values[: len(test)]

    # XGBoost
    xgb_model, xgb_preds = train_xgboost(train, test, FEATURE_COLS)
    preds["XGBoost"] = xgb_preds

    # ── Evaluate ──
    eval_table = evaluate_models(test["Sales"].values, preds)
    print("\n📊  MODEL COMPARISON")
    print(eval_table.to_string(index=False))

    # ── Plots ──
    fig1 = plot_forecasts(train, test, preds,
                          title=f"Demand Forecast — {product_id}",
                          save_path=os.path.join(output_dir, "forecast_plot.png"))
    fig2 = plot_feature_importance(xgb_model, FEATURE_COLS,
                                   save_path=os.path.join(output_dir, "feature_importance.png"))

    # ── Future forecast ──
    future_df = forecast_future(xgb_model, df_feat, FEATURE_COLS, horizon=forecast_horizon)
    future_df.to_csv(os.path.join(output_dir, "future_forecast.csv"), index=False)

    # ── Insights ──
    insights = generate_insights(df, eval_table)
    print("\n" + insights)
    with open(os.path.join(output_dir, "insights.txt"), "w") as f:
        f.write(insights)

    # ── Save comparison ──
    eval_table.to_csv(os.path.join(output_dir, "model_comparison.csv"), index=False)

    return {
        "eval_table":   eval_table,
        "future":       future_df,
        "insights":     insights,
        "xgb_model":    xgb_model,
        "prophet_model": prophet_model,
        "train":        train,
        "test":         test,
        "preds":        preds,
        "products":     products,
        "raw":          raw,
    }


# ─────────────────────────────────────────────
if __name__ == "__main__":
    csv = sys.argv[1] if len(sys.argv) > 1 else None
    run_pipeline(csv_path=csv)
