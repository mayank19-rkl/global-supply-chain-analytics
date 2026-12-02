"""
Synthetic data generator - Global Supply Chain Analytics project.
~180K order-line records, ~$36.8M revenue, 36 months (Jan 2023 - Dec 2025).
Built-in behaviours to be discovered in EDA:
  * First Class shipping: scheduled 1 day, actual always 2 days  -> 100% SLA breach
  * Every month's OTD is below the 95% benchmark (36 months)
  * Low-stock SKUs drive short shipments (OTIF loss)
"""
import numpy as np, pandas as pd
rng = np.random.default_rng(2026)
N_ITEMS, N_ORDERS, N_CUST, TARGET_REV = 180_519, 65_752, 20_652, 36_800_000

# ---------------- geography ----------------
geo = {  # market: {region: [countries]}
 "LATAM":        {"South America": ["Brazil","Argentina","Colombia","Peru"], "Central America": ["Mexico","Guatemala","Honduras"], "Caribbean": ["Cuba","Dominican Republic"]},
 "Europe":       {"Western Europe": ["France","Germany","United Kingdom","Netherlands"], "Southern Europe": ["Italy","Spain"], "Northern Europe": ["Sweden"], "Eastern Europe": ["Poland","Turkey"]},
 "Pacific Asia": {"Southeast Asia": ["Indonesia","Vietnam","Thailand"], "Eastern Asia": ["China","Japan","South Korea"], "Oceania": ["Australia"], "South Asia": ["India"]},
 "USCA":         {"US Center": ["United States"], "East of USA": ["United States"], "West of USA": ["United States"], "Canada": ["Canada"]},
 "Africa":       {"West Africa": ["Nigeria","Ghana"], "North Africa": ["Egypt","Morocco"], "East Africa": ["Kenya"], "Southern Africa": ["South Africa"]},
}
market_w = {"LATAM": .31, "Europe": .29, "Pacific Asia": .26, "USCA": .09, "Africa": .05}
rows = [(m, r, c) for m, rs in geo.items() for r, cs in rs.items() for c in cs]
geo_df = pd.DataFrame(rows, columns=["market","region","country"]).reset_index(names="geo_id")
geo_df["w"] = geo_df.market.map(market_w) / geo_df.groupby("market").geo_id.transform("count")
warehouse_of_market = {"LATAM": "WH-SAO", "Europe": "WH-RTM", "Pacific Asia": "WH-SIN", "USCA": "WH-DAL", "Africa": "WH-JNB"}

# ---------------- customers ----------------
cust = pd.DataFrame({"customer_id": np.arange(1, N_CUST + 1)})
cust["segment"] = rng.choice(["Consumer","Corporate","Home Office"], N_CUST, p=[.52,.30,.18])
cust["geo_id"] = rng.choice(geo_df.geo_id, N_CUST, p=geo_df.w / geo_df.w.sum())
cust = cust.merge(geo_df[["geo_id","market","region","country"]], on="geo_id")
cust["customer_name"] = [f"Customer {i:05d}" for i in cust.customer_id]
cust["zipcode"] = np.where(rng.random(len(cust)) < .02, None, rng.integers(10000, 99999, len(cust)).astype(str))

# ---------------- products ----------------
cats = {"Cleats":(60,.06),"Men's Footwear":(95,.05),"Women's Apparel":(45,.07),"Indoor/Outdoor Games":(70,.07),"Fishing":(220,.06),
        "Water Sports":(240,.05),"Camping & Hiking":(110,.06),"Cardio Equipment":(130,.05),"Shop By Sport":(40,.08),"Electronics":(150,.04),
        "Golf Apparel":(35,.06),"Accessories":(25,.06),"Trade-In":(20,.05),"Girls' Apparel":(30,.06)}
prod = []
for cname, (p, share) in cats.items():
    for k in range(rng.integers(6, 11)):
        prod.append((cname, f"{cname} Item {k+1}", round(float(p * rng.lognormal(0, .45)), 2)))
prod = pd.DataFrame(prod, columns=["category","product_name","list_price"]).reset_index(names="product_id")
prod["product_id"] += 1000
prod["unit_cost"] = (prod.list_price * rng.uniform(.55, .85, len(prod))).round(2)
prod["popularity"] = rng.zipf(1.6, len(prod)).clip(max=40).astype(float)
prod["stock_risk"] = rng.random(len(prod)) < .12            # chronically tight SKUs

# ---------------- shipping modes ----------------
ship = pd.DataFrame({"shipping_mode":["Standard Class","Second Class","First Class","Same Day"], "scheduled_days":[4,2,1,0], "mix":[.597,.195,.154,.054]})
actual = {"Standard Class": ([2,3,4,5,6],[.15,.20,.27,.19,.19]),
          "Second Class":   ([1,2,3,4,5,6],[.04,.20,.31,.27,.13,.05]),
          "First Class":    ([2],[1.0]),                 # <-- systematic breach: promised 1 day, always 2
          "Same Day":       ([0,1],[.50,.50])}

# ---------------- orders (header level) ----------------
sizes = rng.multinomial(N_ITEMS - N_ORDERS, np.ones(N_ORDERS) / N_ORDERS) + 1
start, end = pd.Timestamp("2023-01-01"), pd.Timestamp("2025-12-31")
days = pd.date_range(start, end); t = np.arange(len(days))
w = (1 + .0006 * t) * (1 + .12 * np.sin(2*np.pi*(np.asarray(days.dayofyear) - 80)/365.25)); w = w / w.sum()
o = pd.DataFrame({"order_id": np.arange(100001, 100001 + N_ORDERS)})
o["order_date"] = days[rng.choice(len(days), N_ORDERS, p=w)] + pd.to_timedelta(rng.integers(0, 86400, N_ORDERS), unit="s")
o["customer_id"] = rng.integers(1, N_CUST + 1, N_ORDERS)
o["shipping_mode"] = rng.choice(ship.shipping_mode, N_ORDERS, p=ship.mix)
o = o.merge(cust[["customer_id","market","region","country"]], on="customer_id")
o["warehouse_id"] = o.market.map(warehouse_of_market)
o["order_status"] = rng.choice(["COMPLETE","CLOSED","PENDING_PAYMENT","PROCESSING","PENDING","ON_HOLD","PAYMENT_REVIEW","CANCELED","SUSPECTED_FRAUD"],
                               N_ORDERS, p=[.34,.11,.20,.11,.08,.05,.01,.07,.03])
o["scheduled_days"] = o.shipping_mode.map(dict(zip(ship.shipping_mode, ship.scheduled_days)))
# mild monthly noise on delay so months differ but all stay far below benchmark
o["actual_days"] = 0
for m, (vals, p) in actual.items():
    idx = o.shipping_mode == m
    o.loc[idx, "actual_days"] = rng.choice(vals, idx.sum(), p=p)
o = o.sort_values("order_id").reset_index(drop=True)
o = o.loc[np.repeat(o.index, sizes)].reset_index(drop=True)          # expand to item level

# ---------------- item level ----------------
f = o.copy(); n = len(f)
f["order_item_id"] = np.arange(1, n + 1)
pr = prod.sample(n, replace=True, weights="popularity", random_state=7).reset_index(drop=True)
f["product_id"], f["category"] = pr.product_id, pr.category
f["unit_price"], f["unit_cost"], f["stock_risk"] = pr.list_price, pr.unit_cost, pr.stock_risk
f["quantity"] = rng.choice([1,2,3,4,5], n, p=[.55,.2,.12,.08,.05])
f["discount_rate"] = np.round(rng.choice([0,.02,.05,.10,.15,.20,.25], n, p=[.2,.1,.2,.2,.15,.1,.05]), 2)
scale = TARGET_REV / (f.unit_price * f.quantity * (1 - f.discount_rate)).sum()
f["unit_price"] = (f.unit_price * scale).round(2); f["unit_cost"] = (f.unit_cost * scale).round(2)
f["sales"] = (f.unit_price * f.quantity * (1 - f.discount_rate)).round(2)
f["late_days"] = f.actual_days - f.scheduled_days
f["delivery_status"] = np.select([f.order_status.isin(["CANCELED","SUSPECTED_FRAUD"]), f.late_days > 0, f.late_days < 0],
                                 ["Shipping canceled","Late delivery","Advance shipping"], "Shipping on time")
f["ship_date"] = f.order_date.dt.normalize() + pd.Timedelta(days=0)
f["delivery_date"] = f.order_date.dt.normalize() + pd.to_timedelta(f.actual_days, unit="D")
# profit: cost + penalty on late shipments
margin = f.sales - f.unit_cost * f.quantity
late_pen = np.where(f.late_days > 0, f.sales * rng.uniform(.01, .06, n) * (1 + .5*(f.shipping_mode == "First Class")), 0)
f["profit"] = (margin - late_pen).round(2)
# in-full: tight SKUs short-ship far more often
p_short = np.where(f.stock_risk, .22, .04)
short = rng.random(n) < p_short
f["quantity_shipped"] = np.where(short, np.maximum(0, f.quantity - rng.integers(1, 3, n)), f.quantity)
f.loc[f.delivery_status == "Shipping canceled", "quantity_shipped"] = 0
f["in_full"] = (f.quantity_shipped >= f.quantity).astype(int)
f["on_time"] = (f.late_days <= 0).astype(int)
f["delivered_flag"] = (f.delivery_status != "Shipping canceled").astype(int)
f["otif"] = ((f.on_time == 1) & (f.in_full == 1) & (f.delivered_flag == 1)).astype(int)
f["late_delivery_risk"] = (f.late_days > 0).astype(int)
f = f.merge(cust[["customer_id","segment"]], on="customer_id")
# a few injected data-quality problems
f.loc[rng.choice(n, 25, replace=False), "discount_rate"] = np.nan
dup = f.sample(40, random_state=1); f = pd.concat([f, dup]).sort_values("order_item_id").reset_index(drop=True)  # duplicate rows
f["order_date"] = f.order_date.dt.strftime("%Y-%m-%d %H:%M:%S"); f["ship_date"] = pd.to_datetime(f.ship_date).dt.strftime("%Y-%m-%d"); f["delivery_date"] = pd.to_datetime(f.delivery_date).dt.strftime("%Y-%m-%d")
fact_cols = ["order_item_id","order_id","order_date","ship_date","delivery_date","customer_id","product_id","warehouse_id","shipping_mode","scheduled_days","actual_days",
             "late_days","delivery_status","late_delivery_risk","order_status","quantity","quantity_shipped","unit_price","discount_rate","sales","profit","in_full","on_time","otif","delivered_flag"]
fact = f[fact_cols]

# ---------------- inventory snapshot (product x warehouse) ----------------
g = f.merge(prod[["product_id"]], on="product_id").groupby(["product_id","warehouse_id"]).quantity.sum().reset_index()
inv = pd.MultiIndex.from_product([prod.product_id, sorted(warehouse_of_market.values())], names=["product_id","warehouse_id"]).to_frame(index=False)
inv = inv.merge(g, how="left", on=["product_id","warehouse_id"]).fillna({"quantity": 0})
inv["avg_daily_demand"] = (inv.quantity / 1095).round(3)
inv["lead_time_days"] = rng.integers(5, 30, len(inv))
inv["safety_stock"] = np.ceil(inv.avg_daily_demand * np.sqrt(inv.lead_time_days) * 1.65 * 1.5 + 3).astype(int)
inv["reorder_point"] = np.ceil(inv.avg_daily_demand * inv.lead_time_days + inv.safety_stock).astype(int)
risk = inv.product_id.map(prod.set_index("product_id").stock_risk).values
cover = np.where(risk, rng.uniform(.3, 1.1, len(inv)), rng.uniform(.7, 3.5, len(inv)))
inv["on_hand_units"] = np.ceil(inv.reorder_point * cover).astype(int)
inv["low_stock_alert"] = (inv.on_hand_units <= inv.reorder_point).astype(int)
inv["snapshot_date"] = "2025-12-31"
inv = inv.drop(columns="quantity")

# ---------------- date dimension ----------------
dd = pd.DataFrame({"date": days}); dd["date_key"] = dd.date.dt.strftime("%Y%m%d").astype(int)
dd["year"], dd["quarter"], dd["month"], dd["month_name"] = dd.date.dt.year, dd.date.dt.quarter, dd.date.dt.month, dd.date.dt.strftime("%b")
dd["week"], dd["weekday"], dd["is_weekend"] = dd.date.dt.isocalendar().week.astype(int), dd.date.dt.day_name(), (dd.date.dt.weekday >= 5).astype(int)
dd["date"] = dd.date.dt.strftime("%Y-%m-%d")

dim_prod = prod[["product_id","product_name","category","list_price","unit_cost"]].copy()
dim_ship = ship[["shipping_mode","scheduled_days"]].assign(sla_target_otd=0.95)
dim_cust = cust[["customer_id","customer_name","segment","country","region","market","zipcode"]]
dim_wh = pd.DataFrame({"warehouse_id": list(warehouse_of_market.values()), "market": list(warehouse_of_market.keys())})

for name, d in {"fact_orders":fact,"fact_inventory_snapshot":inv,"dim_customer":dim_cust,"dim_product":dim_prod,"dim_shipping_mode":dim_ship,"dim_warehouse":dim_wh,"dim_date":dd}.items():
    d.to_csv(f"{name}.csv", index=False); print(f"{name:26s}{d.shape}")
print("Revenue:", f"${f.drop_duplicates('order_item_id').sales.sum():,.0f}", "| orders:", f.order_id.nunique())
