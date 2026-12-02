/* =====================================================================
   Global Supply Chain Data Warehouse  -  SQL Server (T-SQL) star schema
   Fact: fact_orders (order-line grain), fact_inventory_snapshot
   Dims: dim_date, dim_customer, dim_product, dim_shipping_mode, dim_warehouse
   ===================================================================== */
CREATE DATABASE SupplyChainDW;  
GO
USE SupplyChainDW;
GO

CREATE TABLE dbo.dim_date (
    date_key INT PRIMARY KEY, [date] DATE NOT NULL, [year] SMALLINT, [quarter] TINYINT, [month] TINYINT,
    month_name CHAR(3), [week] TINYINT, [weekday] VARCHAR(10), is_weekend BIT);
CREATE TABLE dbo.dim_customer (
    customer_id INT PRIMARY KEY, customer_name VARCHAR(60), segment VARCHAR(20), country VARCHAR(40),
    region VARCHAR(40), market VARCHAR(20), zipcode VARCHAR(10) NULL);
CREATE TABLE dbo.dim_product (
    product_id INT PRIMARY KEY, product_name VARCHAR(80), category VARCHAR(40), list_price DECIMAL(10,2), unit_cost DECIMAL(10,2));
CREATE TABLE dbo.dim_shipping_mode (
    shipping_mode VARCHAR(20) PRIMARY KEY, scheduled_days TINYINT NOT NULL, sla_target_otd DECIMAL(4,3) NOT NULL);
CREATE TABLE dbo.dim_warehouse (warehouse_id VARCHAR(10) PRIMARY KEY, market VARCHAR(20));

CREATE TABLE dbo.fact_orders (
    order_item_id INT PRIMARY KEY, order_id INT NOT NULL, order_date DATETIME2, ship_date DATE, delivery_date DATE,
    customer_id INT NOT NULL REFERENCES dbo.dim_customer(customer_id),
    product_id  INT NOT NULL REFERENCES dbo.dim_product(product_id),
    warehouse_id VARCHAR(10) REFERENCES dbo.dim_warehouse(warehouse_id),
    shipping_mode VARCHAR(20) REFERENCES dbo.dim_shipping_mode(shipping_mode),
    scheduled_days TINYINT, actual_days TINYINT, late_days SMALLINT, delivery_status VARCHAR(20), late_delivery_risk BIT,
    order_status VARCHAR(20), quantity SMALLINT, quantity_shipped SMALLINT, unit_price DECIMAL(10,2), discount_rate DECIMAL(4,2),
    sales DECIMAL(12,2), profit DECIMAL(12,2), in_full BIT, on_time BIT, otif BIT, delivered_flag BIT);
CREATE NONCLUSTERED INDEX ix_fo_date  ON dbo.fact_orders(order_date) INCLUDE (sales, profit, on_time, otif);
CREATE NONCLUSTERED INDEX ix_fo_mode  ON dbo.fact_orders(shipping_mode, delivered_flag) INCLUDE (on_time, in_full, otif);
CREATE NONCLUSTERED INDEX ix_fo_cust  ON dbo.fact_orders(customer_id);

CREATE TABLE dbo.fact_inventory_snapshot (
    product_id INT REFERENCES dbo.dim_product(product_id), warehouse_id VARCHAR(10) REFERENCES dbo.dim_warehouse(warehouse_id),
    avg_daily_demand DECIMAL(10,3), lead_time_days SMALLINT, safety_stock INT, reorder_point INT, on_hand_units INT,
    low_stock_alert BIT, snapshot_date DATE, PRIMARY KEY (product_id, warehouse_id, snapshot_date));
GO

/* ---------------- KPI views (feed Power BI) ---------------- */
CREATE OR ALTER VIEW dbo.vw_kpi_monthly AS
SELECT DATEFROMPARTS(YEAR(order_date), MONTH(order_date), 1) AS order_month,
       COUNT(*) AS delivered_lines,
       AVG(CAST(on_time AS FLOAT)) AS OTD, AVG(CAST(in_full AS FLOAT)) AS in_full_rate, AVG(CAST(otif AS FLOAT)) AS OTIF,
       SUM(sales) AS sales, SUM(profit) AS profit,
       CASE WHEN AVG(CAST(on_time AS FLOAT)) < 0.95 THEN 1 ELSE 0 END AS below_benchmark
FROM dbo.fact_orders WHERE delivered_flag = 1
GROUP BY DATEFROMPARTS(YEAR(order_date), MONTH(order_date), 1);
GO
CREATE OR ALTER VIEW dbo.vw_sla_risk_heatmap AS      -- shipping mode x market breach rate
SELECT f.shipping_mode, c.market, COUNT(*) AS lines, 1.0 - AVG(CAST(f.on_time AS FLOAT)) AS sla_breach_rate,
       SUM(CASE WHEN f.on_time = 0 THEN f.sales ELSE 0 END) AS sales_at_risk
FROM dbo.fact_orders f JOIN dbo.dim_customer c ON c.customer_id = f.customer_id
WHERE f.delivered_flag = 1 GROUP BY f.shipping_mode, c.market;
GO
CREATE OR ALTER VIEW dbo.vw_low_stock_alerts AS
SELECT i.warehouse_id, p.category, p.product_name, i.on_hand_units, i.reorder_point, i.safety_stock,
       CAST(i.on_hand_units AS FLOAT) / NULLIF(i.avg_daily_demand, 0) AS days_of_cover,
       CASE WHEN i.on_hand_units <= i.safety_stock THEN 'CRITICAL' WHEN i.on_hand_units <= i.reorder_point THEN 'REORDER' ELSE 'OK' END AS alert_level
FROM dbo.fact_inventory_snapshot i JOIN dbo.dim_product p ON p.product_id = i.product_id
WHERE i.on_hand_units <= i.reorder_point;
GO
CREATE OR ALTER PROCEDURE dbo.usp_otif_by_period @from DATE, @to DATE AS
BEGIN
  SET NOCOUNT ON;
  SELECT shipping_mode, COUNT(*) AS lines, AVG(CAST(on_time AS FLOAT)) AS OTD, AVG(CAST(otif AS FLOAT)) AS OTIF
  FROM dbo.fact_orders WHERE delivered_flag = 1 AND order_date >= @from AND order_date < DATEADD(DAY,1,@to)
  GROUP BY shipping_mode ORDER BY OTD;
END;
GO
