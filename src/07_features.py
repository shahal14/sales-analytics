# Step 5: calendar + lag features, then a strict time-based split.
import pandas as pd, numpy as np
import holidays
from pathlib import Path

OUT = Path("data/processed")
d = pd.read_parquet(OUT / "daily_sales.parquet").sort_values("date").reset_index(drop=True)
s = d["net_revenue"]

# ---------- calendar features ----------
d["day"]         = d.date.dt.day
d["weekofyear"]  = d.date.dt.isocalendar().week.astype(int)
d["day_of_year"] = d.date.dt.day_of_year
uk = holidays.UK(years=[2009, 2010, 2011])
d["is_holiday"]  = d.date.isin(uk).astype(int)

# Fourier terms: smooth weekly + yearly cycles (helps trees and Prophet-style models)
d["dow_sin"] = np.sin(2*np.pi*d.day_of_week/7);  d["dow_cos"] = np.cos(2*np.pi*d.day_of_week/7)
for k in (1, 2):
    d[f"yr_sin{k}"] = np.sin(2*np.pi*k*d.day_of_year/365.25)
    d[f"yr_cos{k}"] = np.cos(2*np.pi*k*d.day_of_year/365.25)

# trend: days since start
d["trend"] = (d.date - d.date.min()).dt.days

# ---------- lag / rolling features (ALL shifted: never use today's value) ----------
for L in (1, 7, 14, 28):
    d[f"lag_{L}"] = s.shift(L)
d["roll_mean_7"]  = s.shift(1).rolling(7).mean()
d["roll_mean_28"] = s.shift(1).rolling(28).mean()
d["roll_std_28"]  = s.shift(1).rolling(28).std()

# ---------- time-based split: last 90 days = test ----------
CUT = d.date.max() - pd.Timedelta(days=89)      # 90 test days incl. both ends
train = d[d.date <  CUT].dropna().reset_index(drop=True)
test  = d[d.date >= CUT].reset_index(drop=True)

FEATS = ["day_of_week","month","day","weekofyear","is_weekend","is_holiday",
         "dow_sin","dow_cos","yr_sin1","yr_cos1","yr_sin2","yr_cos2","trend",
         "lag_1","lag_7","lag_14","lag_28",
         "roll_mean_7","roll_mean_28","roll_std_28"]

# ---------- leakage assertions ----------
assert train.date.max() < test.date.min(), "split not chronological!"
assert train[FEATS].isna().sum().sum() == 0, "NaNs in train features"
print(f"train: {train.date.min().date()} -> {train.date.max().date()}  ({len(train)} rows)")
print(f"test : {test.date.min().date()} -> {test.date.max().date()}  ({len(test)} rows)")
print(f"features: {len(FEATS)}")
print(f"\nlast train day  : {train.date.max().date()}  net={train.net_revenue.iloc[-1]:,.2f}")
print(f"first test day  : {test.date.min().date()}  net={test.net_revenue.iloc[0]:,.2f}")
print("\nSample train row:")
print(train[["date","net_revenue"] + FEATS[:8]].tail(3).to_string(index=False))

train.to_parquet(OUT/"train.parquet", index=False)
test.to_parquet(OUT/"test.parquet", index=False)
print("\nSaved train.parquet / test.parquet")