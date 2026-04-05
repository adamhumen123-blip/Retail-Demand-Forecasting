# 📦 Retail Demand Forecasting System

A production-ready demand forecasting solution that predicts future product demand using multiple ML models, compares their accuracy, and generates actionable business insights.

---

## 🚀 Quick Start

### 1. Install dependencies

```bash
pip install pandas numpy scikit-learn xgboost prophet matplotlib seaborn streamlit
```

### 2. Run the pipeline (command line)

```bash
# With synthetic demo data
python demand_forecast.py

# With your own CSV
python demand_forecast.py path/to/your_sales.csv
```

Results (plots, forecasts, insights) are saved in the `output/` folder.

### 3. Run the Streamlit dashboard

```bash
streamlit run app.py
```

Open **http://localhost:8501** in your browser.

---

## 📂 Your CSV Format

If using your own data, the CSV should have these columns:

| Column     | Type   | Description                  |
|------------|--------|------------------------------|
| Date       | date   | Daily date (YYYY-MM-DD)      |
| Product_ID | string | Product identifier           |
| Sales      | int    | Units sold (target variable)  |
| Promotion  | int    | 1 = promo day, 0 = no promo  |
| Price      | float  | (Optional) unit price         |

---

## 🧠 Models Compared

| Model              | Approach                                  |
|--------------------|-------------------------------------------|
| Baseline (7d MA)   | Simple 7-day moving average               |
| Prophet            | Facebook's time-series model (seasonality)|
| XGBoost            | Gradient-boosted trees with lag features  |

---

## 📁 Project Structure

```
demand_forecasting/
├── demand_forecast.py   # Core forecasting module (all functions)
├── app.py               # Streamlit dashboard
├── README.md            # This file
└── output/              # Generated after running the pipeline
    ├── forecast_plot.png
    ├── feature_importance.png
    ├── future_forecast.csv
    ├── model_comparison.csv
    └── insights.txt
```

---

## 💡 Key Features

- **Synthetic data generator** — works out of the box, no dataset needed
- **Handles missing dates, outliers, and zero-sales edge cases**
- **Feature engineering** — lags, rolling stats, calendar, promotions
- **Model comparison** with MAPE & RMSE
- **30-day forward forecast** using recursive XGBoost prediction
- **Business insights** — promotion impact, peak days/months, recommendations
- **Streamlit UI** — upload CSV, pick a product, see results instantly

---

## 📝 License

MIT — free to use, modify, and distribute.
