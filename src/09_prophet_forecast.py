# Step 7: Prophet 90-day direct forecast (multiplicative seasonality + UK holidays)
import pandas as pd, numpy as np, holidays
from prophet import Prophet
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT, FIG = Path("data/processed"), Path("reports/figures")
train = pd.read_parquet(OUT/"train.parquet")
test  = pd.read_parquet(OUT/"test.parquet")

df = train[["date","net_revenue"]].rename(columns={"date":"ds","net_revenue":"y"})

uk = holidays.UK(years=[2009, 2010, 2011])
hol = pd.DataFrame({"holiday": "uk_holiday",
                    "ds": pd.to_datetime(sorted(uk.keys())),
                    "lower_window": -1, "upper_window": 1})

m = Prophet(seasonality_mode="multiplicative",
            yearly_seasonality=True, weekly_seasonality=True,
            daily_seasonality=False,
            changepoint_prior_scale=0.05,     # conservative trend flexibility
            holidays=hol)
m.fit(df)

future = m.make_future_dataframe(periods=len(test), freq="D")
fc = m.predict(future).set_index("ds")
pred = fc.loc[test.date.values, ["yhat","yhat_lower","yhat_upper"]].copy()
pred = pred.clip(lower=0)
pred["actual"] = test.net_revenue.values
pred["date"] = test.date.values

def score(a, p, name):
    e = a - p; mk = a > 1000
    return dict(model=name, MAE=np.mean(np.abs(e)), RMSE=np.sqrt(np.mean(e**2)),
                WAPE=np.sum(np.abs(e))/np.sum(a)*100,
                MAPE=np.mean(np.abs(e[mk]/a[mk]))*100, n_MAPE=int(mk.sum()))

xgb = pd.read_parquet(OUT/"xgb_preds.parquet")
tab = pd.DataFrame([score(pred.actual.values, pred.yhat.values, "prophet"),
                    score(xgb.actual.values, xgb.xgb.values, "xgb (recursive)")])
print(tab.round(2).to_string(index=False))

print("\nMonthly totals (actual vs prophet vs xgb):")
mm = (pred.assign(xgb=xgb.xgb.values, date=pd.to_datetime(pred.date))
          .set_index("date").resample("MS")[["actual","yhat","xgb"]].sum())
mm["prophet_err_%"] = (mm.yhat-mm.actual)/mm.actual*100
print(mm.round(0).to_string())

fig, ax = plt.subplots(figsize=(13,4))
ax.plot(pred.date, pred.actual, label="actual", lw=1.5)
ax.plot(pred.date, pred.yhat, label="Prophet", lw=1.5)
ax.fill_between(pred.date, pred.yhat_lower, pred.yhat_upper, alpha=.15, label="80% interval")
ax.set_title("Prophet 90-day forecast vs actual"); ax.legend()
fig.tight_layout(); fig.savefig(FIG/"05_prophet_forecast.png", dpi=110); plt.close(fig)

pred.to_parquet(OUT/"prophet_preds.parquet", index=False)
print("\nSaved 05_prophet_forecast.png and prophet_preds.parquet")