# %% [markdown]
# # Global Supply Chain Analytics - EDA
# Goals: (1) KPI baseline (OTD, OTIF), (2) root cause of First Class 100% SLA breach, (3) 36-month benchmark gap,
# (4) SLA risk heatmap, (5) low-stock / in-full link. Run top-to-bottom (script or notebook-style cells).

# %% Imports
import os, warnings, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from scipy import stats
warnings.filterwarnings("ignore"); sns.set_theme(style="whitegrid")
OUT = "eda_outputs"; os.makedirs(OUT, exist_ok=True)
def save(n): plt.tight_layout(); plt.savefig(f"{OUT}/{n}.png", dpi=130); plt.close()
BENCH = 0.95

# %% 1. Load, join, audit
f = pd.read_csv("fact_orders.csv", parse_dates=["order_date","ship_date","delivery_date"])
cust, prod = pd.read_csv("dim_customer.csv"), pd.read_csv("dim_product.csv"); inv = pd.read_csv("fact_inventory_snapshot.csv")
print("Raw rows:", len(f), "| duplicate order_item_id:", f.order_item_id.duplicated().sum(), "| null discount:", f.discount_rate.isna().sum())
f = f.drop_duplicates("order_item_id"); f["discount_rate"] = f.discount_rate.fillna(0)
f = f.merge(cust[["customer_id","segment","country","region","market"]], on="customer_id").merge(prod[["product_id","category"]], on="product_id")
f["month"] = f.order_date.dt.to_period("M").dt.to_timestamp(); f["year"] = f.order_date.dt.year
f["profit_ratio"] = f.profit / f.sales
print(f"Order lines: {len(f):,} | Orders: {f.order_id.nunique():,} | Revenue: ${f.sales.sum():,.0f} | Profit: ${f.profit.sum():,.0f} | {f.month.nunique()} months")
d = f[f.delivered_flag == 1]                                     # delivery KPIs exclude canceled/fraud
print(f"OTD {d.on_time.mean():.1%} | In-full {d.in_full.mean():.1%} | OTIF {d.otif.mean():.1%} | Late rate {1-d.on_time.mean():.1%}")
print(f.order_status.value_counts(normalize=True).round(3))

# %% 2. Sales overview
fig, ax = plt.subplots(2, 2, figsize=(15, 9))
f.groupby("month").sales.sum().div(1e6).plot(ax=ax[0,0], color="#1F3864", marker="o", ms=3); ax[0,0].set_title("Monthly revenue ($M)")
f.groupby("market").sales.sum().sort_values().div(1e6).plot.barh(ax=ax[0,1], color="#2E75B6"); ax[0,1].set_title("Revenue by market ($M)")
f.groupby("category").sales.sum().sort_values().tail(10).div(1e6).plot.barh(ax=ax[1,0], color="#C55A11"); ax[1,0].set_title("Top-10 categories ($M)")
ct = f.groupby("country").sales.sum().sort_values(ascending=False); (ct.cumsum()/ct.sum()*100).reset_index(drop=True).plot(ax=ax[1,1], marker="o"); ax[1,1].set_title("Country revenue concentration (cum %)"); ax[1,1].set_xlabel("country rank")
save("01_sales_overview")
print("Top-5 countries share:", f"{ct.head(5).sum()/ct.sum():.1%}")

# %% 3. 36-month OTD / OTIF vs benchmark
m = d.groupby("month").agg(OTD=("on_time","mean"), OTIF=("otif","mean"), in_full=("in_full","mean"), lines=("order_item_id","count")).reset_index()
print(f"Months below {BENCH:.0%} OTD benchmark: {(m.OTD < BENCH).sum()}/{len(m)} | best month {m.OTD.max():.1%} | worst {m.OTD.min():.1%} | mean gap {(m.OTD.mean()-BENCH)*100:.1f} pts")
plt.figure(figsize=(12, 4.8)); plt.plot(m.month, m.OTD*100, marker="o", label="OTD"); plt.plot(m.month, m.OTIF*100, marker="s", label="OTIF"); plt.plot(m.month, m.in_full*100, ls=":", label="In-full")
plt.axhline(BENCH*100, c="r", ls="--", label="95% benchmark"); plt.ylim(0, 100); plt.ylabel("%"); plt.title("OTD / OTIF vs benchmark - all 36 months below target"); plt.legend(); save("02_otd_otif_monthly")

# %% 4. Shipping-mode performance (the First Class story)
sm = d.groupby("shipping_mode").agg(lines=("order_item_id","count"), sales=("sales","sum"), scheduled=("scheduled_days","mean"), actual=("actual_days","mean"),
                                   OTD=("on_time","mean"), OTIF=("otif","mean"), avg_late_days=("late_days","mean"), profit_ratio=("profit_ratio","mean")).round(3)
sm["breach_rate"] = 1 - sm.OTD; print(sm.sort_values("breach_rate", ascending=False))
fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
sm.breach_rate.sort_values().mul(100).plot.barh(ax=ax[0], color=["#70AD47","#FFC000","#ED7D31","#C00000"]); ax[0].set_title("SLA breach rate by shipping mode (%)")
x = np.arange(len(sm)); ax[1].bar(x-.2, sm.scheduled, .4, label="Scheduled"); ax[1].bar(x+.2, sm.actual, .4, label="Actual"); ax[1].set_xticks(x); ax[1].set_xticklabels(sm.index, rotation=20); ax[1].legend(); ax[1].set_title("Scheduled vs actual days")
sns.countplot(data=d, x="shipping_mode", hue="delivery_status", ax=ax[2]); ax[2].tick_params(axis="x", rotation=20); ax[2].set_title("Delivery status mix")
save("03_shipping_mode")

# %% 5. Root-cause: is First Class breach regional, seasonal, product- or customer-driven?
fc = d[d.shipping_mode == "First Class"]
print("First Class lines:", len(fc), "| late:", f"{fc.late_delivery_risk.mean():.1%}", "| actual_days values:", sorted(fc.actual_days.unique()), "| scheduled:", sorted(fc.scheduled_days.unique()))
drivers = {c: fc.groupby(c).late_delivery_risk.mean() for c in ["market","warehouse_id","segment","category","year"]}
for k, v in drivers.items(): print(f"  breach by {k:<13} min {v.min():.0%}  max {v.max():.0%}")
print("-> breach is 100% in every market, warehouse, segment, category and year: systemic (promise-vs-process mismatch), not local.")
print("Share of ALL late lines caused by First Class:", f"{(fc.late_delivery_risk.sum() / d.late_delivery_risk.sum()):.1%}")
fig, ax = plt.subplots(1, 3, figsize=(17, 4.5))
sns.barplot(x=drivers["market"].index, y=drivers["market"].values*100, ax=ax[0], color="#C00000"); ax[0].set_title("First Class breach % by market"); ax[0].set_ylim(0, 110)
sns.barplot(x=drivers["warehouse_id"].index, y=drivers["warehouse_id"].values*100, ax=ax[1], color="#C00000"); ax[1].set_title("First Class breach % by warehouse"); ax[1].set_ylim(0, 110)
fcm = fc.groupby("month").late_delivery_risk.mean()*100; ax[2].plot(fcm.index, fcm.values, color="#C00000"); ax[2].set_ylim(0, 110); ax[2].set_title("First Class breach % by month")
save("04_first_class_rootcause")
# SLA-fix simulation: what would OTD be if First Class were promised 2 days (or delivered in 1)?
fix = d.copy(); fix.loc[fix.shipping_mode == "First Class", "late_days"] = 0
print(f"Scenario: fixing First Class -> overall OTD {d.on_time.mean():.1%} -> {(fix.late_days <= 0).mean():.1%}")
fcd = d.shipping_mode == "First Class"
print(f"Revenue at risk (First Class late): ${d.loc[fcd, 'sales'].sum():,.0f} ({d.loc[fcd,'sales'].sum()/d.sales.sum():.1%} of delivered revenue)")

# %% 6. SLA risk heatmaps
fig, ax = plt.subplots(1, 2, figsize=(16, 5))
hm = d.pivot_table(index="shipping_mode", columns="market", values="late_delivery_risk", aggfunc="mean")*100
sns.heatmap(hm, annot=True, fmt=".0f", cmap="Reds", vmin=0, vmax=100, ax=ax[0]); ax[0].set_title("SLA breach % - mode x market")
hm2 = d.pivot_table(index="region", columns="shipping_mode", values="late_delivery_risk", aggfunc="mean")*100
sns.heatmap(hm2, annot=True, fmt=".0f", cmap="Reds", vmin=0, vmax=100, ax=ax[1]); ax[1].set_title("SLA breach % - region x mode")
save("05_sla_heatmaps")
mix = pd.crosstab(d.market, d.shipping_mode, normalize="index").round(3)*100; print("Mode mix by market (%):\n", mix.round(1))

# %% 7. Late delivery impact on profit & customers
print(d.groupby("late_delivery_risk")[["profit_ratio","sales"]].mean().round(4))
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
sns.boxplot(data=d, x="shipping_mode", y="profit_ratio", hue="late_delivery_risk", showfliers=False, ax=ax[0]); ax[0].set_title("Profit ratio: on-time vs late"); ax[0].tick_params(axis="x", rotation=20)
sns.histplot(d, x="late_days", hue="shipping_mode", multiple="stack", discrete=True, ax=ax[1]); ax[1].set_title("Late-days distribution")
save("06_late_impact")
a, b = d.loc[d.late_delivery_risk == 1, "profit_ratio"], d.loc[d.late_delivery_risk == 0, "profit_ratio"]
mw = stats.mannwhitneyu(a, b); print(f"Mann-Whitney profit ratio late vs on-time: p={mw.pvalue:.2e} (median late {a.median():.3f} vs on-time {b.median():.3f})")
chi = stats.chi2_contingency(pd.crosstab(d.shipping_mode, d.late_delivery_risk)); print(f"Chi-square lateness x shipping mode: chi2={chi[0]:,.0f}, p={chi[1]:.2e}")
print("Cramer's V:", round(np.sqrt(chi[0] / (len(d) * (min(pd.crosstab(d.shipping_mode, d.late_delivery_risk).shape) - 1))), 3))

# %% 8. Inventory: low-stock alerts & in-full relationship
inv = inv.merge(prod[["product_id","category","product_name"]], on="product_id")
inv["days_cover"] = inv.on_hand_units / inv.avg_daily_demand.replace(0, np.nan)
inv["alert"] = np.select([inv.on_hand_units <= inv.safety_stock, inv.on_hand_units <= inv.reorder_point], ["CRITICAL","REORDER"], "OK")
print(inv.alert.value_counts()); print(inv.groupby("warehouse_id").low_stock_alert.mean().round(3))
fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
pd.crosstab(inv.warehouse_id, inv.alert).plot.bar(stacked=True, ax=ax[0], color=["#C00000","#70AD47","#FFC000"]); ax[0].set_title("Stock alerts by warehouse"); ax[0].tick_params(axis="x", rotation=0)
inv.groupby("category").low_stock_alert.mean().sort_values().mul(100).plot.barh(ax=ax[1], color="#7030A0"); ax[1].set_title("% SKU-warehouse pairs on alert by category")
alert_pairs = inv[["product_id","warehouse_id","low_stock_alert"]]
dd = d.merge(alert_pairs, on=["product_id","warehouse_id"], how="left")
sf = dd.groupby("low_stock_alert").agg(in_full=("in_full","mean"), otif=("otif","mean"), n=("in_full","size")); print(sf.round(3))
sf[["in_full","otif"]].mul(100).plot.bar(ax=ax[2], color=["#2E75B6","#ED7D31"]); ax[2].set_title("In-full / OTIF: stock alert (1) vs ok (0)"); ax[2].tick_params(axis="x", rotation=0); ax[2].set_ylim(0, 100)
save("07_inventory_alerts")
z = stats.chi2_contingency(pd.crosstab(dd.low_stock_alert, dd.in_full)); print(f"Chi-square in-full x low-stock alert: p={z[1]:.2e}")
print("Top-10 critical SKU-warehouse pairs:\n", inv[inv.alert == "CRITICAL"].sort_values("days_cover").head(10)[["warehouse_id","product_name","on_hand_units","reorder_point","days_cover"]].round(1).to_string(index=False))

# %% 9. Customer segment & seasonality
fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
sns.barplot(data=d, x="segment", y="on_time", ax=ax[0], color="#2E75B6", errorbar=None); ax[0].set_title("OTD by customer segment"); ax[0].set_ylim(0, 1)
hm3 = d.assign(mo=d.order_date.dt.month).pivot_table(index="year", columns="mo", values="on_time", aggfunc="mean")*100
sns.heatmap(hm3, annot=True, fmt=".0f", cmap="RdYlGn", vmin=30, vmax=70, ax=ax[1]); ax[1].set_title("OTD % by year x month")
save("08_segment_seasonality")

# %% 10. Export summary tables
with pd.ExcelWriter(f"{OUT}/eda_summary_tables.xlsx") as w:
    m.to_excel(w, sheet_name="Monthly_KPI", index=False); sm.to_excel(w, sheet_name="Shipping_Mode")
    hm.round(1).to_excel(w, sheet_name="SLA_Heatmap"); inv[inv.alert != "OK"].sort_values("days_cover").to_excel(w, sheet_name="Low_Stock_Alerts", index=False)
    f.groupby("market").agg(sales=("sales","sum"), profit=("profit","sum"), otd=("on_time","mean")).round(3).to_excel(w, sheet_name="Market")
print("Done ->", OUT)
