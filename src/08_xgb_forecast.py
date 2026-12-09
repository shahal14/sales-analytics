# Step 6: recursive 90-day XGBoost forecast + baselines + metrics.
import pandas as pd, numpy as np, holidays
from xgboost import XGBRegressor
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT, FIG = Path("data/processed"), Path("reports/figures")
train = pd.read_parquet(OUT/"train.parquet")
test  = pd.read_parquet(OUT/"test.parquet")
daily = pd.read_parquet(OUT/"daily_sales.parquet").sort_values("date")

FEATS = ["day_of_week","month","day","weekofyear","is_weekend","is_holiday",
         "dow_sin","dow_cos","yr_sin1","yr_cos1","yr_sin2","yr_cos2","trend",
         "lag_1","lag_7","lag_14","lag_28","roll_mean_7","roll_mean_28","roll_std_28"]

model = XGBRegressor(n_estimators=800, learning_rate=0.03, max_depth=4,
                     subsample=0.8, colsample_bytree=0.8,
                     objective="reg:squarederror", random_state=42)
model.fit(train[FEATS], train["net_revenue"])

origin = train.date.max()
h = daily.set_index("date")["net_revenue"].loc[:origin].copy()
uk = holidays.UK(years=[2011, 2012])

def row_for(d):
    wk = d.weekday()
    win = h.loc[d-pd.Timedelta(days=28):d-pd.Timedelta(days=1)]
    return {"day_of_week": wk, "month": d.month, "day": d.day,
            "weekofyear": d.isocalendar().week,
            "is_weekend": int(wk >= 5), "is_holiday": int(d.date() in uk),
            "dow_sin": np.sin(2*np.pi*wk/7), "dow_cos": np.cos(2*np.pi*wk/7),
            "yr_sin1": np.sin(2*np.pi*d.day_of_year/365.25),
            "yr_cos1": np.cos(2*np.pi*d.day_of_year/365.25),
            "yr_sin2": np.sin(4*np.pi*d.day_of_year/365.25),
            "yr_cos2": np.cos(4*np.pi*d.day_of_year/365.25),
            "trend": (d - daily.date.min()).days,
            "lag_1":  h.loc[d-pd.Timedelta(days=1)],
            "lag_7":  h.loc[d-pd.Timedelta(days=7)],
            "lag_14": h.loc[d-pd.Timedelta(days=14)],
            "lag_28": h.loc[d-pd.Timedelta(days=28)],
            "roll_mean_7":  win.mean(),
            "roll_mean_28": h.loc[d-pd.Timedelta(days=28):d-pd.Timedelta(days=1)].mean(),
            "roll_std_28":  h.loc[d-pd.Timedelta(days=28):d-pd.Timedelta(days=1)].std()}

preds = []
for d in test.date:
    r = row_for(pd.Timestamp(d))
    p = max(float(model.predict(pd.DataFrame([r])[FEATS])[0]), 0)
    preds.append(p)
    h.loc[pd.Timestamp(d)] = p

res = pd.DataFrame({"date": test.date.values,
                    "actual": test.net_revenue.values, "xgb": preds})

# legit baselines: repeat last observed week; same weekday last year
last_week = h.loc[origin-pd.Timedelta(days=6):origin].values
res["naive_week"] = np.resize(last_week, len(res))
full = daily.set_index("date")["net_revenue"]
res["naive_year"] = [full.loc[pd.Timestamp(d)-pd.Timedelta(days=364)] for d in res.date]

def score(a, p, name):
    e = a - p
    mape_mask = a > 1000
    out = dict(model=name, MAE=np.mean(np.abs(e)), RMSE=np.sqrt(np.mean(e**2)),
               WAPE=np.sum(np.abs(e))/np.sum(a)*100,
               MAPE=np.mean(np.abs(e[mape_mask]/a[mape_mask]))*100,
               n_MAPE=int(mape_mask.sum()))
    return out

table = pd.DataFrame([score(res.actual.values, res[c].values, c)
                      for c in ["xgb","naive_week","naive_year"]])
print(table.round(2).to_string(index=False))

print("\nMonthly totals (actual vs xgb):")
m = res.set_index("date").resample("MS")[["actual","xgb"]].sum()
m["err_%"] = (m.xgb-m.actual)/m.actual*100
print(m.round(0).to_string())

imp = (pd.Series(model.feature_importances_, index=FEATS)
         .sort_values(ascending=False).head(10))
print("\nTop features:\n", imp.round(3).to_string())

fig, ax = plt.subplots(figsize=(13,4))
ax.plot(res.date, res.actual, label="actual", lw=1.5)
ax.plot(res.date, res.xgb, label="XGBoost 90-day forecast", lw=1.5)
ax.plot(res.date, res.naive_year, label="naive: last year", lw=1, ls="--", alpha=.6)
ax.set_title("90-day forecast vs actual"); ax.legend()
fig.tight_layout(); fig.savefig(FIG/"04_xgb_forecast.png", dpi=110); plt.close(fig)
res.to_parquet(OUT/"xgb_preds.parquet", index=False)
print("\nSaved reports/figures/04_xgb_forecast.png and xgb_preds.parquet")