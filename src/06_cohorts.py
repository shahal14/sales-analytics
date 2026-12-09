# Step 4B: monthly acquisition cohorts + retention matrix.
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

FIG = Path("reports/figures"); FIG.mkdir(parents=True, exist_ok=True)
tx = pd.read_parquet("data/processed/sales_clean.parquet")

# customer-level activity: one row per (customer, invoice)
act = (tx[tx.has_customer & tx.is_valid_price & ~tx.is_service]
       .groupby(["invoice", "customer_id"])
       .agg(date=("date", "min"))
       .reset_index())

# month of each activity + month of first purchase (the cohort)
act["month"]  = act.date.dt.to_period("M").dt.to_timestamp()
first = act.groupby("customer_id")["month"].min().rename("cohort")
act = act.join(first, on="customer_id")

# periods since acquisition, in months
act["period"] = ((act.month.dt.year  - act.cohort.dt.year) * 12
               + (act.month.dt.month - act.cohort.dt.month))

# retention = distinct customers active in period k / cohort size
mat = (act.groupby(["cohort", "period"])["customer_id"].nunique()
          .unstack(fill_value=0))
cohort_size = mat[0]
ret = (mat.div(cohort_size, axis=0) * 100).round(1)

print("cohort sizes (first 5):"); print(cohort_size.head().to_string())
print("\nretention % (first 8 periods):")
print(ret.iloc[:12, :8].to_string())

# heatmap
fig, ax = plt.subplots(figsize=(12, 7))
sns.heatmap(ret.iloc[:, :13], annot=True, fmt=".0f", cmap="YlGnBu",
            cbar_kws={"label": "% retained"}, ax=ax)
ax.set_title("Customer retention by acquisition cohort (%)")
ax.set_xlabel("months since first purchase"); ax.set_ylabel("cohort")
fig.tight_layout(); fig.savefig(FIG/"03_cohort_heatmap.png", dpi=110); plt.close(fig)

ret.to_csv("reports/cohort_retention.csv")
print("\nSaved heatmap + reports/cohort_retention.csv")