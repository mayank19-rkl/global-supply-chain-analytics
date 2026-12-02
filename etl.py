"""
ETL: CSV -> clean/validate -> KPI layer -> warehouse.
Default target is a local SQLite file (so it runs anywhere); pass --sqlserver "<SQLAlchemy URL>" to load SQL Server, e.g.
  mssql+pyodbc://user:pwd@SERVER/SupplyChainDW?driver=ODBC+Driver+17+for+SQL+Server
Run schema.sql on SQL Server first (it creates the star schema); here tables are loaded with append.
"""
import argparse, sqlite3, pandas as pd, numpy as np

BENCH_OTD, BENCH_OTIF = 0.95, 0.90
def extract(path="."):
    t = {n: pd.read_csv(f"{path}/{n}.csv") for n in ["fact_orders","fact_inventory_snapshot","dim_customer","dim_product","dim_shipping_mode","dim_warehouse","dim_date"]}
    return t

def transform(t):
    f = t["fact_orders"]; log = {"rows_in": len(f)}
    f = f.drop_duplicates("order_item_id");                           log["duplicates_removed"] = log["rows_in"] - len(f)
    log["null_discount_filled"] = int(f.discount_rate.isna().sum()); f["discount_rate"] = f.discount_rate.fillna(0)
    for c in ["order_date","ship_date","delivery_date"]: f[c] = pd.to_datetime(f[c])
    assert (f.sales >= 0).all() and f.order_item_id.is_unique
    f["order_month"] = f.order_date.dt.to_period("M").dt.to_timestamp()
    t["fact_orders"] = f; log["rows_out"] = len(f)
    return t, log

def kpis(f):
    d = f[f.delivered_flag == 1]
    m = d.groupby("order_month").agg(lines=("order_item_id","count"), otd=("on_time","mean"), in_full=("in_full","mean"), otif=("otif","mean"), sales=("sales","sum")).reset_index()
    m["otd_gap_vs_benchmark"] = m.otd - BENCH_OTD; m["below_benchmark"] = (m.otd < BENCH_OTD).astype(int)
    s = d.groupby("shipping_mode").agg(lines=("order_item_id","count"), otd=("on_time","mean"), otif=("otif","mean"), avg_late_days=("late_days","mean")).reset_index()
    s["sla_breach_rate"] = 1 - s.otd
    return m, s

def load(t, m, s, sqlserver=None, sqlite_path="supply_chain_dw.db"):
    if sqlserver:
        from sqlalchemy import create_engine          # needs: pip install sqlalchemy pyodbc
        con, mode = create_engine(sqlserver, fast_executemany=True), "append"
    else:
        import os; os.path.exists(sqlite_path) and os.remove(sqlite_path)
        con, mode = sqlite3.connect(sqlite_path), "replace"
    for name, df in t.items():
        out = df.drop(columns=["order_month"]) if name == "fact_orders" else df.copy()
        for c in out.columns:
            if str(out[c].dtype).startswith("datetime"): out[c] = out[c].dt.strftime("%Y-%m-%d %H:%M:%S")
        out.to_sql(name, con, if_exists=mode, index=False, chunksize=5000)
    mm = m.assign(order_month=m.order_month.dt.strftime("%Y-%m-%d"))
    mm.to_sql("kpi_monthly", con, if_exists="replace", index=False); s.to_sql("kpi_shipping_mode", con, if_exists="replace", index=False)
    return con

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--sqlserver"); ap.add_argument("--path", default="."); a = ap.parse_args()
    t = extract(a.path); t, log = transform(t); m, s = kpis(t["fact_orders"])
    print("ETL log:", log); print(s.round(3).to_string(index=False))
    print(f"Months below {BENCH_OTD:.0%} OTD benchmark: {int(m.below_benchmark.sum())} / {len(m)}")
    eng = load(t, m, s, a.sqlserver); print("Loaded to", "SQL Server" if a.sqlserver else "SQLite (supply_chain_dw.db)")
