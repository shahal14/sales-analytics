# Step 3: load processed tables into PostgreSQL (small tables via to_sql,
# 1M-row transactions via fast COPY).
import os
import pandas as pd
import psycopg2
from pathlib import Path
from sqlalchemy import create_engine, text
from dotenv import load_dotenv

load_dotenv()
PW  = os.getenv("DB_PASSWORD")
from urllib.parse import quote_plus
URI = (f"postgresql+psycopg2://postgres:{quote_plus(PW)}"
       f"@localhost:5432/retail_analytics")
engine = create_engine(URI)
OUT = Path("data/processed")

RENAME = {"CustomerID": "customer_id", "StockCode": "stock_code",
          "InvoiceDate": "invoice_date"}

def tidy(df):
    df = df.rename(columns=RENAME)
    df.columns = [c.lower().replace(" ", "_") for c in df.columns]
    return df

def load_small(df, name):
    tidy(df).to_sql(name, engine, if_exists="replace", index=False)
    print(f"loaded {name:<15} {len(df):>9,} rows")

def load_big(df, name):
    df = tidy(df)
    df.head(0).to_sql(name, engine, if_exists="replace", index=False)  # empty schema
    tmp = OUT / "_tmp.csv"
    df.to_csv(tmp, index=False, na_rep="\\N")
    raw = psycopg2.connect(host="localhost", dbname="retail_analytics",
                           user="postgres", password=PW)
    with raw, raw.cursor() as cur, open(tmp, encoding="utf-8") as f:
        cur.copy_expert(f"COPY {name} FROM STDIN "
                        f"WITH (FORMAT csv, HEADER true, NULL '\\N')", f)
    tmp.unlink()
    print(f"loaded {name:<15} {len(df):>9,} rows (COPY)")

# --- load
tx        = pd.read_parquet(OUT / "sales_clean.parquet")
daily     = pd.read_parquet(OUT / "daily_sales.parquet")
orders    = pd.read_parquet(OUT / "orders.parquet")
customers = pd.read_parquet(OUT / "customers.parquet")

load_big(tx, "transactions")
load_small(daily, "daily_sales")
load_small(orders, "orders")
load_small(customers, "customers")

# --- indexes: the difference between 2s and 2min on 1M rows
with engine.begin() as conn:
    conn.execute(text('CREATE INDEX IF NOT EXISTS idx_tx_date     ON transactions(date);'))
    conn.execute(text('CREATE INDEX IF NOT EXISTS idx_tx_customer ON transactions(customer_id);'))
    conn.execute(text('CREATE INDEX IF NOT EXISTS idx_tx_invoice  ON transactions(invoice);'))
print("indexes created")

# --- verify in SQL (not pandas!)
with engine.connect() as conn:
    q = lambda s: conn.execute(text(s)).scalar()
    print("\nVERIFY")
    print("transactions rows :", f"{q('SELECT count(*) FROM transactions'):,}")
    print("net revenue (SQL) :", q("""SELECT round(sum(revenue)::numeric,2) FROM transactions
                                     WHERE NOT is_service AND is_valid_price"""))
    print("date range        :", q("SELECT min(date)||' -> '||max(date) FROM transactions"))
    print("customers rows    :", f"{q('SELECT count(*) FROM customers'):,}")