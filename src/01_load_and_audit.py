# Step 1: Load both Excel sheets, inspect structure, audit data quality.
import pandas as pd
from pathlib import Path

RAW = Path("data/raw/online_retail_II.xlsx")
OUT = Path("data/processed"); OUT.mkdir(parents=True, exist_ok=True)

# 1) Load all sheets in one go (dict: sheet_name -> DataFrame)
print("Reading Excel... (this can take 1-3 minutes)")
sheets = pd.read_excel(RAW, sheet_name=None, engine="openpyxl")
print("Sheets:", list(sheets.keys()))

# 2) Per-sheet structure
for name, df in sheets.items():
    print(f"\n=== {name} ===")
    print("shape:", df.shape)
    print("columns:", list(df.columns))
    print(df.head(3).to_string())

# 3) Combine into one frame, tag the source year, tidy names
df = pd.concat([d.assign(source=name) for name, d in sheets.items()], ignore_index=True)
df = df.rename(columns={"Customer ID": "CustomerID", "InvoiceDate": "InvoiceDate"})
df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

# 4) DATA QUALITY AUDIT
print("\n" + "=" * 60)
print("DATA QUALITY AUDIT")
print("=" * 60)
print("total rows:", len(df))
print("date range:", df["InvoiceDate"].min(), "->", df["InvoiceDate"].max())
# Force pyarrow-safe dtypes:
# - all text-like columns -> nullable "string" (handles NaN + mixed values)
# - CustomerID -> nullable integer
for col in ["Invoice", "StockCode", "Description", "Country", "source"]:
    df[col] = df[col].astype("string")
df["CustomerID"] = df["CustomerID"].astype("Int64")
print("unique invoices:", df["Invoice"].nunique())
print("unique customers:", df["CustomerID"].nunique(), "(NaN not counted)")
print("unique countries:", df["Country"].nunique())

miss = df.isna().sum()
print("\nMissing values:")
print(pd.DataFrame({"missing": miss, "pct": (miss / len(df) * 100).round(2)}).to_string())

print("\nexact duplicate rows:", df.duplicated().sum())
print("duplicate (Invoice, StockCode):", df.duplicated(subset=["Invoice", "StockCode"]).sum())
print("Quantity <= 0:", (df["Quantity"] <= 0).sum())
print("Quantity == 0:", (df["Quantity"] == 0).sum())
print("Price <= 0:", (df["Price"] <= 0).sum())
print("cancelled invoices (start with C):", df["Invoice"].astype(str).str.startswith("C").sum())
print("rows with missing CustomerID:", df["CustomerID"].isna().sum())
print("Description missing:", df["Description"].isna().sum())

# 5) Save to Parquet: ~10x faster to reload than Excel
df.to_parquet(OUT / "retail_raw.parquet", index=False)
print("\nSaved:", OUT / "retail_raw.parquet")