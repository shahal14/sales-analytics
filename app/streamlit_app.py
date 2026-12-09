# Streamlit dashboard: KPIs, trends, segments, cohorts, forecast, opportunities.
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Sales Performance Analytics", layout="wide")
D = Path("data/processed")


@st.cache_data
def load():
    daily = pd.read_parquet(D / "daily_sales.parquet")
    orders = pd.read_parquet(D / "orders.parquet")
    ens = pd.read_parquet(D / "ensemble_preds.parquet")
    prop = pd.read_parquet(D / "prophet_preds.parquet")
    coh = pd.read_csv("reports/cohort_retention.csv", index_col=0)
    return daily, orders, ens, prop, coh


daily, orders, ens, prop, coh = load()
ens["date"] = pd.to_datetime(ens["date"])
prop["date"] = pd.to_datetime(prop["date"])

st.title("Sales Performance Analytics — Online Retail II")
st.caption("Dec 2009 – Dec 2011 · net revenue (gross − returns) unless stated")

dmin, dmax = daily.date.min().date(), daily.date.max().date()
rng = st.sidebar.date_input("Date range", (dmin, dmax), min_value=dmin, max_value=dmax)
if isinstance(rng, (tuple, list)) and len(rng) == 2:
    lo, hi = pd.Timestamp(rng[0]), pd.Timestamp(rng[1])
else:
    lo, hi = pd.Timestamp(dmin), pd.Timestamp(dmax)

d = daily[(daily.date >= lo) & (daily.date <= hi)]
o = orders[(orders.date >= lo) & (orders.date <= hi)]

t1, t2, t3, t4, t5 = st.tabs(
    ["Overview", "Trends", "Segments", "Cohorts", "Forecast & actions"]
)

with t1:
    c = st.columns(5)
    c[0].metric("Net revenue", f"£{d.net_revenue.sum() / 1e6:.2f}M")
    c[1].metric("Orders", f"{len(o):,}")
    c[2].metric("Customers", f"{o.customer.nunique():,}")
    c[3].metric("AOV (mean)", f"£{o.revenue.mean():,.0f}")
    c[4].metric("Return rate", f"{-d.returns_value.sum() / d.gross_revenue.sum() * 100:.2f}%")

    m = d.set_index("date").resample("MS")[["gross_revenue", "net_revenue"]].sum().reset_index()
    st.plotly_chart(
        px.line(m, x="date", y=["gross_revenue", "net_revenue"], markers=True,
                title="Monthly revenue"),
        width="stretch",
    )

with t2:
    wk = d.groupby("day_of_week").net_revenue.mean().reindex(range(7), fill_value=0)
    st.plotly_chart(
        px.bar(x=["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], y=wk.values,
               title="Average net revenue by weekday"),
        width="stretch",
    )
    dd = d.copy()
    dd["month"] = dd.date.dt.month
    piv = dd.pivot_table(index="month", columns="year", values="net_revenue", aggfunc="sum")
    st.plotly_chart(
        px.imshow(piv, text_auto=".2s", aspect="auto",
                  title="Month × year revenue heatmap"),
        width="stretch",
    )

with t3:
    g = (
        o.groupby("country")
        .agg(net_revenue=("revenue", "sum"), orders=("revenue", "size"),
             aov_mean=("revenue", "mean"), aov_median=("revenue", "median"))
        .sort_values("net_revenue", ascending=False)
        .head(12)
        .reset_index()
    )
    st.plotly_chart(
        px.bar(g, x="country", y="net_revenue", title="Top countries by net revenue"),
        width="stretch",
    )
    st.dataframe(g.round(0), width="stretch")

with t4:
    st.plotly_chart(
        px.imshow(coh.iloc[:, :13], text_auto=".0f", aspect="auto",
                  color_continuous_scale="YlGnBu",
                  labels=dict(color="% retained"),
                  title="Customer retention by cohort (%)"),
        width="stretch",
    )

with t5:
    f = ens.merge(prop[["date", "yhat_lower", "yhat_upper"]], on="date", how="left")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=f.date, y=f.actual, name="actual"))
    fig.add_trace(go.Scatter(x=f.date, y=f.ensemble, name="ensemble"))
    fig.add_trace(go.Scatter(x=f.date, y=f.yhat_upper, line=dict(width=0), showlegend=False))
    fig.add_trace(
        go.Scatter(x=f.date, y=f.yhat_lower, fill="tonexty", line=dict(width=0),
                   name="80% interval")
    )
    fig.update_layout(title="90-day forecast")
    st.plotly_chart(fig, width="stretch")

    mk = f.actual > 1000
    wape = np.abs(f.actual - f.ensemble).sum() / f.actual.sum() * 100
    mape = (np.abs(f.actual - f.ensemble)[mk] / f.actual[mk]).mean() * 100
    c = st.columns(2)
    c[0].metric("90-day WAPE", f"{wape:.1f}%")
    c[1].metric("MAPE (revenue days)", f"{mape:.1f}%")

    st.divider()
    st.subheader("Three optimisation opportunities")
    a, b, e = st.columns(3)
    a.metric("January returns", "£67,054", "if normalised")
    a.caption("£91.5k returned on £670k gross in Jan 2011 (13.7% vs 3.65%).")
    b.metric("Friday gap", "£502,275 / yr", "Thu − Fri")
    b.caption("Thu £37.7k vs Fri £28.1k average daily net revenue.")
    e.metric("One-time reactivation", "£45,053", "10% of 1,447")
    e.caption("145 orders × £311 mean order value — scenario, not a result.")
    st.warning("Risk: top 20% of customers = 77% of revenue; 1% churn = £128,323.")
