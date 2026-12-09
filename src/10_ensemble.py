# Step 8: fixed 50/50 ensemble + weekly metrics + error correlation.
import pandas as pd, numpy as np
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT, FIG = Path("data/processed"), Path("reports/figures")
x = pd.read_parquet(OUT/"xgb_preds.parquet")
p = pd.read_parquet(OUT/"prophet_preds.parquet")
r = pd.DataFrame({"date": pd.to_datetime(x.date),
                  "actual": x.actual.values,
                  "xgb": x.xgb.values,
                  "prophet": p.yhat.values})
r["ensemble"] = 0.5*r.xgb + 0.5*r.prophet          # fixed a priori

def daily(a, f, name):
    e = a - f; mk = a > 1000
    return dict(model=name, MAE=np.mean(np.abs(e)), RMSE=np.sqrt(np.mean(e**2)),
                WAPE=np.sum(np.abs(e))/np.sum(a)*100,
                MAPE=np.mean(np.abs(e[mk]/a[mk]))*100)

tab = pd.DataFrame([daily(r.actual.values, r[c].values, c)
                    for c in ["xgb","prophet","ensemble"]])
print("DAILY metrics:\n", tab.round(2).to_string(index=False))

# weekly view (partial last week included)
w = r.set_index("date").resample("W")[["actual","xgb","prophet","ensemble"]].sum()
w = w.iloc[1:]                                     # drop first partial week
wk = pd.DataFrame([{"model": c,
                    "weekly_MAPE": np.mean(np.abs(w[c]-w.actual)/w.actual)*100}
                   for c in ["xgb","prophet","ensemble"]])
print("\nWEEKLY MAPE (%):\n", wk.round(2).to_string(index=False))

err_corr = np.corrcoef(r.actual-r.xgb, r.actual-r.prophet)[0,1]
print(f"\ncorrelation of model errors: {err_corr:.3f}  "
      f"(near 0 = good ensemble candidate)")

# DIAGNOSTIC ONLY — never report as the achieved result
grid = np.arange(0, 1.01, 0.05)
best = min(grid, key=lambda a: np.sum(np.abs(r.actual-(a*r.xgb+(1-a)*r.prophet)))
                                    /np.sum(r.actual))
print(f"[diagnostic only, NOT used] oracle xgb weight on test = {best:.2f}")

fig, ax = plt.subplots(figsize=(13,4))
ax.plot(r.date, r.actual, label="actual", lw=1.6)
ax.plot(r.date, r.ensemble, label="ensemble", lw=1.4)
ax.plot(r.date, r.xgb, lw=.8, alpha=.5, label="xgb")
ax.plot(r.date, r.prophet, lw=.8, alpha=.5, label="prophet")
ax.set_title("Ensemble forecast vs actual"); ax.legend()
fig.tight_layout(); fig.savefig(FIG/"06_ensemble.png", dpi=110); plt.close(fig)
r.to_parquet(OUT/"ensemble_preds.parquet", index=False)
print("\nSaved 06_ensemble.png / ensemble_preds.parquet")