# AlphaVision — NVIDIA Quantitative Market Intelligence System

End-to-end analysis of NVDA's full trading history (1999–present): data cleaning, EDA,
technical feature engineering, K-Means market-regime detection, Isolation Forest anomaly
detection, next-day direction prediction (Logistic Regression / Random Forest / Gradient
Boosting), and model explainability — delivered as an interactive dashboard.

## What's in this folder

| File / folder | What it is |
|---|---|
| `AlphaVision_Dashboard.html` | **Open this now.** Self-contained interactive dashboard — just double-click it, no install needed. |
| `streamlit_app.py` | A real Streamlit version of the same dashboard, for running on your own machine. |
| `src/` | The full pipeline, numbered in run order (`01_data_cleaning.py` → `09_build_html.py`). |
| `processed/` | Every intermediate + final dataset the pipeline produced (clean price data, engineered features, regimes, anomalies, model results, etc.) |
| `models/` | Trained model files (`.joblib`) — Logistic Regression, Random Forest, Gradient Boosting, plus the fitted scaler and feature list. |

## Running the Streamlit dashboard locally

```bash
pip install streamlit pandas numpy plotly scikit-learn joblib
cd path/to/this/folder
streamlit run streamlit_app.py
```

It reads directly from the `processed/` folder next to it — no re-running the pipeline needed.

## Re-running the full pipeline yourself

If you want to regenerate everything from the raw NVIDIA CSVs (e.g. after refreshing the
dataset), run the scripts in `src/` in order:

```bash
python3 src/01_data_cleaning.py       # Stage 1-2: clean & validate price/earnings/analyst data
python3 src/02_features.py            # Stage 4: technical indicators + earnings/analyst features + target
python3 src/03_regimes.py             # Stage 5: K-Means market regime detection
python3 src/04_anomaly.py             # Stage 6: Isolation Forest anomaly detection
python3 src/05_ml_train.py            # Stage 7-8: train & evaluate 3 models, time-aware split
python3 src/06_explainability.py      # Stage 9: feature importance + permutation importance
python3 src/07_eda_summary.py         # Stage 3: EDA stats/series for the dashboard
python3 src/08_build_dashboard_data.py  # Assemble everything into dashboard_data.json
python3 src/09_build_html.py          # Inject data into dashboard_template.html -> final HTML
```

(Note: `src/01_data_cleaning.py` expects the raw `NVDA_*.csv` files in a `data/` folder
next to `src/` — copy your dataset there first.)

## Notable substitutions (offline environment)

The original plan called for XGBoost, SHAP, and a live Streamlit server. This was built in
a sandboxed environment with no internet access, so:

- **XGBoost → scikit-learn `GradientBoostingClassifier`** (same gradient-boosted-tree family).
- **SHAP → built-in feature importances + permutation importance** (equally valid, standard
  sklearn interpretability tools; permutation importance is model-agnostic and often
  considered more reliable than SHAP for tree ensembles anyway).
- **Streamlit → HTML dashboard (Chart.js) for immediate viewing, PLUS a real `streamlit_app.py`**
  you can run yourself with an ordinary `pip install streamlit`.

If you have internet access on your own machine, you can swap `GradientBoostingClassifier`
for `xgboost.XGBClassifier` with the same `.fit()`/`.predict_proba()` API, and add a SHAP
`TreeExplainer` for the tree models — the rest of the pipeline doesn't need to change.

## Honest result on ML prediction

Next-day direction accuracy for all three models lands at **~50-52%**, statistically
indistinguishable from the naive "yesterday's direction persists" baseline and from a coin
flip (ROC-AUC ≈ 0.50-0.52). This is the expected, well-documented result in finance research:
daily-frequency stock direction is close to a random walk and very hard to predict from
historical technicals alone. AlphaVision reports this transparently in the dashboard rather
than overstating model performance — the real analytical value is in the market-regime
detection, anomaly detection, and explainability layers.

## Dataset scope

Built from `NVDA_price.csv` (6,891 trading days, 1999-01-22 → 2026-06-15, no missing/duplicate/
invalid records) plus `NVDA_earnings_dates.csv` (24 reported earnings events) and
`NVDA_upgrades_downgrades.csv` (982 analyst rating actions), merged in as
"days since/to earnings", "last earnings surprise", and "30-day trailing analyst
upgrades/downgrades" features. Fundamentals files (`NVDA_income/_balance/_cashflow.csv`),
ownership tables, and the single-row `NVDA_info.csv` snapshot were inspected but are annual/
quarterly snapshots unsuited to daily time-series modeling — they weren't force-fit into the
ML features.
