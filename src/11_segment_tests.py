# Step 9: hypothesis tests comparing segments (weekday, country AOV, return rate).
import pandas as pd, numpy as np
from scipy import stats
from pathlib import Path

OUT = Path("data/processed")
orders = pd.read_parquet(OUT/"orders.parquet")
daily  = pd.read_parquet(OUT/"daily_sales.parquet")
tx     = pd.read_parquet(OUT/"sales_clean.parquet")

# ---------- TEST 1: does revenue differ by weekday? (validates our weekly feature)
wd = daily[daily.day_of_week <= 4]                 # Mon-Fri only (B2B, Sat/Sun near zero)
groups = [g.net_revenue.values for _, g in wd.groupby("day_of_week")]
F, p_anova = stats.f_oneway(*groups)
H, p_kw    = stats.kruskal(*groups)
eta2 = (F * (len(groups)-1)) / (F * (len(groups)-1) + (len(wd) - len(groups)))
print("TEST 1 - weekday effect on daily net revenue (Mon-Fri)")
print(f"  means: {wd.groupby('day_of_week').net_revenue.mean().round(0).to_dict()}")
print(f"  ANOVA      F={F:.3f}  p={p_anova:.6f}")
print(f"  Kruskal    H={H:.3f}  p={p_kw:.6f}   eta^2={eta2:.4f}")

# ---------- TEST 2: AOV differs by country? (top 6 with >=50 orders)
top = orders.country.value_counts().head(6).index
aov = [orders.loc[orders.country == c, "revenue"].values for c in top]
H2, p2 = stats.kruskal(*aov)
print("\nTEST 2 - order value by country (Kruskal-Wallis, top 6)")
print(orders[orders.country.isin(top)].groupby("country").revenue
      .agg(["count","median","mean"]).round(2).to_string())
print(f"  H={H2:.2f}  p={p2:.3e}")

# ---------- TEST 3: return rate independent of country? (chi-square)
b = tx[tx.is_valid_price & ~tx.is_service].copy()
b["returned"] = b["revenue"] < 0
cont = (b[b.country.isin(top)]
        .groupby(["country", "returned"]).size().unstack(fill_value=0))
chi2, p3, dof, _ = stats.chi2_contingency(cont)
n = cont.values.sum(); cramers_v = np.sqrt(chi2 / (n * (min(cont.shape)-1)))
print("\nTEST 3 - return rate by country (chi-square)")
cont["return_rate_%"] = (cont[True] / (cont[True] + cont[False]) * 100).round(2)
print(cont.to_string())
print(f"  chi2={chi2:.1f}  dof={dof}  p={p3:.3e}  CramersV={cramers_v:.3f}")

# ---------- 95% CI for mean order value, UK
uk = orders.loc[orders.country == "United Kingdom", "revenue"]
ci = stats.t.interval(0.95, len(uk)-1, loc=uk.mean(), scale=stats.sem(uk))
print(f"\nUK mean order value: GBP {uk.mean():,.2f}  95% CI [{ci[0]:,.2f}, {ci[1]:,.2f}]")

# ---------- business magnitude: post-Christmas returns
jan11 = tx[(tx.date >= "2011-01-01") & (tx.date < "2011-02-01") & tx.is_valid_price & ~tx.is_service]
gross = jan11.loc[jan11.revenue > 0, "revenue"].sum()
ret   = -jan11.loc[jan11.revenue < 0, "revenue"].sum()
print(f"\nJan 2011: gross GBP {gross:,.0f}, returns GBP {ret:,.0f} "
      f"({ret/gross*100:.1f}% vs 3.65% baseline)")