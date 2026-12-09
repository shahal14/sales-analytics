# Sales Performance Analytics Platform

End-to-end analytics on **1.07 million real retail transactions** (UCI Online Retail II,
Dec 2009 – Dec 2011): Python/Pandas ETL → PostgreSQL → SQL KPI analysis → statistical
diagnostics → 90-day revenue forecast (XGBoost + Prophet ensemble) → interactive
Streamlit dashboard.

**Live app:** `<your-app>.streamlit.app` <!-- replace with your deployed URL -->

---

## Headline results (all measured on this dataset)

| Area | Result |
|---|---|
| Data cleaned | 1,067,371 raw rows → 1,055,238 kept (12,133 exact duplicates removed) |
| Revenue | Gross **£20.06M**, returns **−£0.73M**, net **£19.33M** (3.65% return rate) |
| Segmentation | Top 20% of customers generate **77.0%** of revenue |
| Forecast | 90-day daily **WAPE 30.4%**, **RMSE £17,533**, **MAPE 32.2%**; weekly MAPE **20.1%** |
| Statistical tests | Weekday effect significant but small (η² = 0.03); country AOV strongly different (p ≈ 6e-57) |
| Opportunities | **£67k** January returns, **£502k/yr** Friday gap, **£45k** reactivation scenario |

---

## Dataset

**UCI Machine Learning Repository — Online Retail II** (CC BY 4.0)
<https://archive.ics.uci.edu/dataset/502/online+retail+ii>

Chosen because it is genuinely messy (cancellations, negative quantities, missing customer
IDs, zero prices) and because it contains **customer IDs and dates**, which makes cohort
retention analysis possible — most sales datasets have no customer dimension.

- 1,067,371 transaction lines, 5,942 customers, 43 countries
- 2009-12-01 → 2011-12-09 daily history
- UK wholesale business: strong November peak, near-zero Saturdays

---

## Pipeline

```
data/raw/online_retail_II.xlsx
        │  01_load_and_audit.py   load both sheets, audit defects
        ▼
data/processed/retail_raw.parquet
        │  02_clean.py            5 documented cleaning rules + audit trail
        ▼
data/processed/sales_clean.parquet  (1,055,238 rows)
        │  03_aggregate.py        daily / order / customer tables + reconciliation
        ▼
daily_sales.parquet · orders.parquet · customers.parquet
        │  04_load_postgres.py    bulk COPY into PostgreSQL + indexes
        ▼
PostgreSQL `retail_analytics`  ──► sql/01_kpi_queries.sql (window functions, Pareto, shares)
        │
        ├─ 05_ts_diagnostics.py   trend, STL, ADF stationarity
        ├─ 06_cohorts.py          monthly retention matrix
        ├─ 07_features.py         calendar + lag features, strict time split
        ├─ 08_xgb_forecast.py     recursive 90-day XGBoost
        ├─ 09_prophet_forecast.py direct multi-step Prophet
        ├─ 10_ensemble.py         fixed 50/50 blend + honest evaluation
        ├─ 11_segment_tests.py    ANOVA, Kruskal–Wallis, chi-square, CI
        └─ 12_opportunities.py    £ quantification of 3 opportunities
        ▼
app/streamlit_app.py  (5-tab dashboard)
```

### Cleaning decisions (documented, not silent)

| Rule | Rows | Decision |
|---|---|---|
| Exact duplicate rows | 12,133 | dropped (double entry) |
| Cancellations (`C…` invoices) | 19,433 | kept, flagged (real returns) |
| Negative quantities | 22,889 | kept, flagged |
| Price ≤ 0 | 6,196 | kept, excluded from revenue |
| Service codes (`POST`, `M`, `BANK CHARGES`…) | 5,626 | flagged, excluded from product revenue |
| Missing descriptions | 4,382 | recovered from StockCode map; remainder `UNKNOWN` |

Reconciliation: pandas and SQL both return **£19,331,978.17** net revenue — the warehouse
is verified against the source pipeline, not just row counts.

---

## Key findings

1. **Seasonality dominates.** November 2011 = £1.43M vs February 2011 = £0.50M (2.9×).
   Any forecast without yearly seasonality fails.
2. **Concentration risk.** Top 20% of customers (1,179 people) = **77.0%** of revenue;
   1% churn in that group costs **£128k**.
3. **Two different return problems.** France has the highest *value* return rate (5.58%),
   Germany the highest *line* return rate (5.28%) but a low value rate (2.32%) — different
   interventions. Return rates are only meaningful when you state the weighting.
4. **Weekday effect is real but modest.** η² = 0.03 (3% of variance), yet Thursday (£37.7k)
   vs Friday (£28.1k) is £9.7k/day ≈ **£0.5M/year**.
5. **Cohorts retain 20–37% in month 1**, then seasonal repurchase. Retention must be read
   against the calendar — a December cohort's "month 11" is a November peak.

---

## Forecast

- **Split:** last 90 days held out (2011-09-11 → 2011-12-09); everything before is training.
  Chronological only — no shuffling, no future leakage.
- **Features:** weekday/month/day, Fourier weekly + yearly terms, UK holidays, lags (1/7/14/28),
  rolling mean/std (all shifted), trend index.
- **XGBoost** is recursive (predictions feed back as lags).
- **Prophet** is direct multi-step with multiplicative seasonality and UK holidays.
- **Ensemble:** fixed 0.5/0.5 (weights chosen *before* seeing test results — no test-set tuning).

| Model | MAE | RMSE | WAPE | MAPE (revenue days) |
|---|---|---|---|---|
| XGBoost | £12,559 | £19,570 | 30.58% | 33.84% |
| Prophet | £13,747 | £18,431 | 33.47% | 33.30% |
| **Ensemble** | **£12,500** | **£17,533** | **30.43%** | **32.17%** |

Ensemble improved RMSE by 10% vs XGBoost. Error correlation between models is 0.70, so the
remaining error is **shared bias** (both models over-predict December), not model disagreement.

### Honest limitations

- **MAPE is level-dependent.** Daily MAPE is ~32%; weekly 20%; monthly (full months) 9.3%.
  The CV claim "MAPE under 12%" is only true at monthly level and must say so.
- **Only ~1.7 years of history.** Prophet warns that yearly seasonality is under-identified.
- **December 2011 is truncated** (data ends 9 December) — its −69% month-over-month is not a decline.
- **Saturdays are near-zero** (1 trading Saturday in 2 years), so MAPE is computed only on
  revenue-bearing days (actual > £1,000) and WAPE is reported alongside it.
- **December is over-predicted** by both models (+71% XGB, +37% Prophet): long-horizon bias
  from limited seasonal history.

---

## The three optimisation opportunities

| Opportunity | Evidence | Estimated value | Assumption |
|---|---|---|---|
| Normalise January returns | £91.5k returned on £670k gross (13.7% vs 3.65% baseline) | **£67,054** | same gross volume |
| Close the Friday gap | Thu £37,735 vs Fri £28,076 average daily net revenue | **£502,275 / year** | 52 Fridays, uplift via staffing/promo |
| Reactivate one-time buyers | 1,447 customers (24.5% of base), mean order £311 | **£45,053** | 10% reactivation |

---

## Repository structure

```
sales-analytics/
├── app/
│   └── streamlit_app.py          # 5-tab dashboard
├── data/
│   ├── raw/                      # source .xlsx (not committed)
│   └── processed/                # small aggregates committed; heavy tables ignored
├── docs/
│   ├── kpi_results.txt           # saved SQL output
│   └── NUMBERS.md                # every result with its source script
├── reports/
│   ├── cohort_retention.csv
│   └── figures/                  # trend, STL, cohorts, forecasts, ensemble
├── sql/
│   └── 01_kpi_queries.sql        # window functions, share-of-total, Pareto
├── src/
│   ├── 01_load_and_audit.py
│   ├── 02_clean.py
│   ├── 03_aggregate.py
│   ├── 04_load_postgres.py
│   ├── 05_ts_diagnostics.py
│   ├── 06_cohorts.py
│   ├── 07_features.py
│   ├── 08_xgb_forecast.py
│   ├── 09_prophet_forecast.py
│   ├── 10_ensemble.py
│   ├── 11_segment_tests.py
│   └── 12_opportunities.py
├── .gitignore
├── requirements.txt
└── README.md
```

## Run locally

```bash
python -m venv .venv && .venv\Scripts\activate      # Windows
pip install -r requirements.txt
# download the dataset to data/raw/online_retail_II.xlsx first
python src/01_load_and_audit.py
python src/02_clean.py
python src/03_aggregate.py
python src/04_load_postgres.py                      # needs PostgreSQL + .env DB_PASSWORD
python src/05_ts_diagnostics.py
python src/06_cohorts.py
python src/07_features.py
python src/08_xgb_forecast.py
python src/09_prophet_forecast.py
python src/10_ensemble.py
python src/11_segment_tests.py
python src/12_opportunities.py
streamlit run app/streamlit_app.py
```

## Stack

Python · Pandas · NumPy · PostgreSQL · SQL (window functions) · SciPy/statsmodels ·
XGBoost · Prophet · Plotly · Streamlit
