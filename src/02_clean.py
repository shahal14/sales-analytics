# Step 2: Apply cleaning rules, keep an audit trail, save clean transactions.
import pandas as pd
from pathlib import Path

IN  = Path("data/processed/retail_raw.parquet")
OUT = Path("data/processed")

df = pd.read_parquet(IN)
n_start = len(df)

# --- Rule 1: exact duplicates are errors -> drop
df = df.drop_duplicates().copy()
n_dupes = n_start - len(df)

# --- Rule 2: FLAGS, not deletions. Returns/cancellations are real events.
df["is_cancelled"] = df["Invoice"].str.startswith("C")
df["is_return"]    = df["Quantity"] < 0
df["has_customer"] = df["CustomerID"].notna()

# --- Rule 3: service / non-product lines
SERVICE = {"POST","D","M","BANK CHARGES","C2","DOT","CRUK","PADS","SP1002","AMAZONFEE","B"}
df["is_service"] = df["StockCode"].isin(SERVICE)

# --- Rule 4: recover missing Description from the StockCode -> description map
desc_map = (df.dropna(subset=["Description"])
              .groupby("StockCode")["Description"]
              .agg(lambda s: s.mode().iat[0] if len(s.mode()) else None))
miss = df["Description"].isna()
df.loc[miss, "Description"] = df.loc[miss, "StockCode"].map(desc_map)
df["Description"] = df["Description"].fillna("UNKNOWN")
n_desc_filled = int(miss.sum())

# --- Rule 5: revenue + validity flags
df["Revenue"]        = df["Quantity"] * df["Price"]
df["is_valid_price"] = df["Price"] > 0

# --- date parts (used in EDA + modelling)
df["date"]    = df["InvoiceDate"].dt.normalize()
df["year"]    = df["InvoiceDate"].dt.year
df["month"]   = df["InvoiceDate"].dt.month
df["weekday"] = df["InvoiceDate"].dt.dayofweek   # 0=Mon
df["hour"]    = df["InvoiceDate"].dt.hour

# --- AUDIT: revenue impact of the flags
base   = (~df.is_cancelled) & (df.Quantity > 0) & df.is_valid_price & ~df.is_service
gross  = df.loc[base, "Revenue"].sum()
ret    = df.loc[df.is_return & df.is_valid_price & ~df.is_service, "Revenue"].sum()
net    = gross + ret

print("="*58); print("CLEANING AUDIT"); print("="*58)
print(f"rows start            : {n_start:,}")
print(f"exact duplicates drop : {n_dupes:,}")
print(f"rows kept (clean)     : {len(df):,}")
print(f"descriptions filled   : {n_desc_filled:,}")
print(f"cancellations         : {df.is_cancelled.sum():,}")
print(f"negative-qty returns  : {df.is_return.sum():,}")
print(f"service lines         : {df.is_service.sum():,}")
print(f"invalid price <=0     : {(~df.is_valid_price).sum():,}")
print(f"rows with customer    : {df.has_customer.sum():,} ({df.has_customer.mean()*100:.1f}%)")
print(f"\nGROSS revenue (valid product sales): {gross:,.2f}")
print(f"RETURNS value                      : {ret:,.2f}")
print(f"NET revenue                        : {net:,.2f}")
print(f"return rate (% of gross)           : {abs(ret)/gross*100:.2f}%")

print("\nTop 5 highest-priced rows (outlier review):")
print(df.nlargest(5, "Price")[["Invoice","StockCode","Description","Quantity","Price"]].to_string(index=False))

df = df.rename(columns={"Invoice": "invoice", "CustomerID": "customer_id",
                        "StockCode": "stock_code", "Description": "description",
                        "Quantity": "quantity", "Price": "price",
                        "InvoiceDate": "invoice_date", "Country": "country"})
# Final safety net: one lowercase naming contract for every layer
df.columns = [c.lower() for c in df.columns]
df.to_parquet(OUT/"sales_clean.parquet", index=False)
print("\nSaved:", OUT/"sales_clean.parquet")