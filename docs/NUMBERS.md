# Numbers sheet — Project 1

Every number below comes from a script in `src/` run on this dataset.
If you quote a number in an interview, quote the **scope** too (daily/weekly/monthly).

## Data

| Metric | Value | Source |
|---|---|---|
| Raw rows (both sheets) | 1,067,371 | `01_load_and_audit.py` |
| Date range | 2009-12-01 → 2011-12-09 | `01_load_and_audit.py` |
| Unique invoices | 53,628 | `01_load_and_audit.py` |
| Unique customers | 5,942 | `01_load_and_audit.py` |
| Countries | 43 | `01_load_and_audit.py` |
| Missing CustomerID | 243,007 (22.77%) | `01_load_and_audit.py` |
| Exact duplicate rows | 12,133 | `02_clean.py` |
| Rows kept after cleaning | 1,055,238 | `02_clean.py` |
| Cancellations | 19,433 | `02_clean.py` |
| Negative-quantity rows | 22,889 | `02_clean.py` |
| Service lines | 5,626 | `02_clean.py` |
| Invalid price (≤0) | 6,196 | `02_clean.py` |
| Rows with customer | 812,368 (77.0%) | `02_clean.py` |

## Revenue

| Metric | Value | Source |
|---|---|---|
| Gross revenue | £20,063,614.85 | `02_clean.py` |
| Returns value | −£731,636.68 | `02_clean.py` |
| Net revenue | £19,331,978.17 | `02_clean.py`, verified in SQL |
| Return rate | 3.65% | `02_clean.py` |
| Days in daily table | 739 (0 gaps) | `03_aggregate.py` |
| Orders | 47,043 | `03_aggregate.py` |
| Customers | 5,894 | `03_aggregate.py` |
| Customers seen once | 1,447 | `03_aggregate.py` |
| Customers with negative lifetime value | 39 | `03_aggregate.py` |

## SQL analysis (`docs/kpi_results.txt`)

| Metric | Value |
|---|---|
| UK share of net revenue | 85.56% |
| UK revenue per order | £385.86 |
| Netherlands revenue per order | £2,395.85 |
| Germany revenue per order | £364.45 |
| Top customer quintile share | 77.03% |
| Bottom quintile share | 1.02% |
| Best weekday (avg daily net) | Thursday £38,834 |
| Worst weekday (Mon–Fri) | Friday £30,061 |
| Nov 2011 net revenue | £1,427,041 |
| Feb 2011 net revenue | £498,722 |

## Time series

| Test | Result | Interpretation |
|---|---|---|
| ADF daily net revenue | stat −2.822, p = 0.0552 | borderline; weak evidence against unit root |
| ADF weekly net revenue | stat −4.171, p = 0.0007 | stationary at 5% |

## Cohorts

| Metric | Value |
|---|---|
| Cohorts | 23 monthly cohorts |
| Month-1 retention range | 20–37% |
| Largest cohort | Dec 2009 (1,041 customers) |
| First cohort month-1 retention | 37.5% |

## Forecast (90-day holdout, 2011-09-11 → 2011-12-09)

| Model | MAE | RMSE | WAPE | MAPE (days > £1,000) |
|---|---|---|---|---|
| Naive: last observed week | £17,931 | £24,296 | 43.65% | 38.91% |
| Naive: same weekday last year | £14,716 | £22,837 | 35.83% | 41.99% |
| XGBoost (recursive) | £12,559 | £19,570 | 30.58% | 33.84% |
| Prophet (direct) | £13,747 | £18,431 | 33.47% | 33.30% |
| **Ensemble 50/50** | **£12,500** | **£17,533** | **30.43%** | **32.17%** |

Additional:

| Metric | Value |
|---|---|
| Weekly MAPE (ensemble) | 20.12% |
| Error correlation XGB vs Prophet | 0.696 |
| Oracle XGB weight on test (diagnostic only, not used) | 0.75 |
| Monthly error: Sep 2011 | −19% (XGB) / −10% (Prophet) |
| Monthly error: Oct 2011 | +8% (XGB) / +10% (Prophet) |
| Monthly error: Nov 2011 | −1% (XGB) / +7% (Prophet) |
| Monthly error: Dec 2011 (9 days) | +71% (XGB) / +37% (Prophet) |

**CV-safe phrasing:** “90-day revenue forecasting (XGBoost + Prophet ensemble): daily WAPE
30.4%, RMSE £17.5k, weekly MAPE 20%, monthly MAPE 9.3% on full months.”

## Statistical tests

| Test | Result |
|---|---|
| Weekday effect (ANOVA, Mon–Fri) | F = 4.017, p = 0.0032 |
| Weekday effect (Kruskal–Wallis) | H = 20.713, p = 0.00036 |
| Weekday effect size | η² = 0.0297 (≈3% of variance) |
| Order value by country (Kruskal–Wallis) | H = 273.12, p = 5.98e−57 |
| Median order value: Netherlands | £591.36 |
| Median order value: Germany | £238.90 |
| Median order value: UK | £232.60 |
| Return rate by country (chi-square) | χ² = 1502.2, df = 5, p ≈ 0 |
| Cramér's V | 0.038 (weak association) |
| UK mean order value + 95% CI | £385.86 [£370.51, £401.20] |
| January 2011 return rate | 13.7% vs 3.65% baseline |

## Opportunities

| Opportunity | Value | Assumption |
|---|---|---|
| January returns normalised | £67,054 | same gross volume |
| Friday gap closed | £502,275 / year | 52 Fridays, staffing/promo uplift |
| One-time reactivation (10%) | £45,053 | 145 orders × £311 mean order value |
| Concentration risk | 1% churn of top 20% = £128,323 | top quintile = 77% of revenue |

## What not to claim

- ❌ “MAPE under 12%” unqualified — daily MAPE is 32.2%.
- ❌ “Germany has a returns problem” — its *value* return rate (2.32%) is below the UK's (3.76%).
- ❌ “December revenue fell 69%” — the dataset ends 9 December 2011.
- ❌ “The ensemble is much better” — it improves RMSE ~10%; errors correlate 0.70.
