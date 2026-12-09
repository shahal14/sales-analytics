# Step 10 (corrected): 3 quantified opportunities + return-rate metric comparison.
import pandas as pd
from pathlib import Path

OUT = Path("data/processed")
tx  = pd.read_parquet(OUT/"sales_clean.parquet")
b   = tx[tx.is_valid_price & ~tx.is_service]

# --- the metric lesson: value-based vs line-based return rates
rows = []
for c in ["United Kingdom","Germany","France","EIRE","Netherlands"]:
    x = b[b.country == c]
    gross = x.loc[x.revenue > 0, "revenue"].sum()
    val_rate = -x.loc[x.revenue < 0, "revenue"].sum() / gross * 100
    line_rate = (x.revenue < 0).mean() * 100
    rows.append(dict(country=c, gross=round(gross), value_rate=round(val_rate,2),
                     line_rate=round(line_rate,2)))
print("Return rate: value-weighted vs line-count (opposite stories!):")
print(pd.DataFrame(rows).to_string(index=False))

# ---- O1: post-Christmas return spike
jan = b[(b.date >= "2011-01-01") & (b.date < "2011-02-01")]
jg = jan.loc[jan.revenue > 0, "revenue"].sum(); jr = -jan.loc[jan.revenue < 0, "revenue"].sum()
print(f"\nO1 JANUARY RETURNS: £{jr:,.0f} on £{jg:,.0f} gross ({jr/jg*100:.1f}% vs 3.65%)")
print(f"   saving if normalised: £{jr - jg*3.65/100:,.0f}")

# ---- O2: Friday revenue gap
d = pd.read_parquet(OUT/"daily_sales.parquet"); d = d[d.day_of_week <= 4]
thu = d[d.day_of_week == 3].net_revenue.mean(); fri = d[d.day_of_week == 4].net_revenue.mean()
print(f"\nO2 FRIDAY GAP: Thu £{thu:,.0f} vs Fri £{fri:,.0f} -> £{(thu-fri)*52:,.0f}/yr")

# ---- O3: reactivate one-time buyers (scenario, assumption stated)
o = pd.read_parquet(OUT/"orders.parquet")
cnt = o.groupby("customer").size()
once = cnt[cnt == 1].index
one_val = o[o.customer.isin(once)].revenue.mean()
print(f"\nO3 ONE-TIME BUYERS: {len(once):,} customers, mean order £{one_val:,.2f}")
print(f"   10% reactivation -> {len(once)*0.10:,.0f} orders x £{one_val:,.0f} = "
      f"£{len(once)*0.10*one_val:,.0f}")

# ---- risk context
top = o.groupby("customer").revenue.sum().sort_values(ascending=False)
q = len(top)//5
print(f"\nRISK: top 20% customers = {top.head(q).sum()/top.sum()*100:.1f}% of revenue; "
      f"1% churn there = £{top.head(q).sum()*0.01:,.0f}")