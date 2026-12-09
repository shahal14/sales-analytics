# Step 4A: trend, seasonality, stationarity diagnostics for daily net revenue.
import pandas as pd
import matplotlib
matplotlib.use("Agg")                 # save figures, don't block
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import adfuller
from pathlib import Path

OUT = Path("data/processed"); FIG = Path("reports/figures")
FIG.mkdir(parents=True, exist_ok=True)

d = pd.read_parquet(OUT / "daily_sales.parquet").set_index("date").sort_index()
s = d["net_revenue"].asfreq("D")

# ---- 1) Trend plot: daily + 7-day rolling mean
fig, ax = plt.subplots(figsize=(12, 4))
ax.plot(s.index, s, lw=.6, alpha=.5, label="daily net revenue")
ax.plot(s.index, s.rolling(7).mean(), lw=2, label="7-day rolling mean")
ax.set_title("Daily net revenue with 7-day rolling mean"); ax.legend()
fig.tight_layout(); fig.savefig(FIG/"01_trend.png", dpi=110); plt.close(fig)

# ---- 2) Weekly seasonality: average by day of week
wk = s.groupby(s.index.day_of_week).mean()
print("Average net revenue by weekday (0=Mon):")
print(wk.round(0).to_string())

# ---- 3) STL decomposition (weekly period = 7)
stl = STL(s, period=7, robust=True).fit()
fig, axs = plt.subplots(4, 1, figsize=(12, 8), sharex=True)
for ax, part, name in zip(axs, [s, stl.trend, stl.seasonal, stl.resid],
                          ["observed", "trend", "weekly seasonal", "residual"]):
    ax.plot(part, lw=.8); ax.set_ylabel(name)
axs[0].set_title("STL decomposition of daily net revenue (period=7)")
fig.tight_layout(); fig.savefig(FIG/"02_stl.png", dpi=110); plt.close(fig)

# ---- 4) ADF stationarity test (daily and weekly)
def adf_report(x, label):
    r = adfuller(x.dropna(), autolag="AIC")
    verdict = "STATIONARY (reject unit root)" if r[1] < 0.05 else "NON-STATIONARY (cannot reject unit root)"
    print(f"\nADF [{label}]  stat={r[0]:.3f}  p={r[1]:.4f}  lags={r[2]}")
    print("  critical values:", {k: round(v,3) for k, v in r[4].items()})
    print("  verdict:", verdict)

adf_report(s, "daily net revenue")
adf_report(s.resample("W").sum(), "weekly net revenue")

# ---- 5) Yearly seasonality: monthly average across the 2 full years
m = s.resample("MS").sum()
print("\nMonthly net revenue (last 12):")
print(m.tail(12).round(0).to_string())