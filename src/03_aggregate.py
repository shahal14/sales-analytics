# Step 2B: build daily / order / customer tables from clean transactions.
import pandas as pd
from pathlib import Path

IN  = Path("data/processed/sales_clean.parquet")
OUT = Path("data/processed")
df  = pd.read_parquet(IN)

# Analysis base = valid price, not service lines (returns INCLUDED as negatives)
base = df[df.is_valid_price & ~df.is_service].copy()

# ---------- 1) DAILY TABLE (KPIs + forecasting) ----------
# 1) daily aggregation
daily = (base.groupby("date")
             .agg(gross_revenue =("revenue",  lambda s: s[s > 0].sum()),
                  returns_value =("revenue",  lambda s: s[s < 0].sum()),
                  net_revenue   =("revenue",  "sum"),
                  units         =("quantity", "sum"),
                  invoices      =("invoice",  "nunique"),
                  customers     =("customer_id", "nunique"))
             .reset_index())

# Fill missing calendar days with 0 -> no gaps for time-series models
full_dates = pd.date_range(daily.date.min(), daily.date.max(), freq="D")
daily = (daily.set_index("date").reindex(full_dates, fill_value=0)
              .rename_axis("date").reset_index())

daily["day_of_week"] = daily.date.dt.day_of_week      # 0=Mon
daily["month"]       = daily.date.dt.month
daily["year"]        = daily.date.dt.year
daily["is_weekend"]  = (daily.day_of_week >= 5).astype(int)

# ---------- 2) ORDER TABLE (invoice-level) ----------
# 2) orders
orders = (base.groupby("invoice")
              .agg(customer=("customer_id", "first"),
                   date    =("date", "min"),
                   revenue =("revenue", "sum"),
                   lines   =("stock_code", "size"),
                   units   =("quantity", "sum"),
                   country =("country", "first"))
              .reset_index())

# ---------- 3) CUSTOMER TABLE (RFM base) ----------
# ---------- 3) CUSTOMER TABLE (RFM base) ----------
snapshot  = base.date.max()              # "today" for recency
cust      = base[base.has_customer]
customers = (cust.groupby("customer_id")
                 .agg(country       =("country", "first"),
                      first_purchase=("date", "min"),
                      last_purchase =("date", "max"),
                      frequency     =("invoice", "nunique"),
                      monetary      =("revenue", "sum"),
                      units         =("quantity", "sum"))
                 .reset_index())
customers["recency_days"]    = (snapshot - customers.last_purchase).dt.days
customers["tenure_days"]     = (customers.last_purchase - customers.first_purchase).dt.days
customers["avg_order_value"] = customers.monetary / customers.frequency

# ---------- RECONCILIATION (must match, else bug) ----------
gross_tx = base.loc[base.revenue > 0, "revenue"].sum()
print("="*58); print("RECONCILIATION"); print("="*58)
print(f"days in daily table     : {len(daily)}")
print(f"date gaps               : {len(full_dates) - len(daily)}")
print(f"gross tx vs daily sum   : {gross_tx:,.2f} vs {daily.gross_revenue.sum():,.2f}")
print(f"matches                 : {abs(gross_tx - daily.gross_revenue.sum()) < 0.01}")
print(f"orders                  : {len(orders):,}")
print(f"customers               : {len(customers):,}")
print(f"customers w/ negative $ : {(customers.monetary < 0).sum()}")
print(f"customers seen once     : {(customers.frequency == 1).sum()}")

print("\nDAILY head:"); print(daily.head(3).to_string(index=False))
print("\nCUSTOMERS head:"); print(customers.head(3).to_string(index=False))

daily.to_parquet(OUT/"daily_sales.parquet", index=False)
orders.to_parquet(OUT/"orders.parquet", index=False)
customers.to_parquet(OUT/"customers.parquet", index=False)
print("\nSaved: daily_sales.parquet, orders.parquet, customers.parquet")