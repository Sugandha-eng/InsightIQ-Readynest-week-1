-- InsightIQ — SQLite Analytical Queries
-- Database: data/insightiq.db (created automatically by src/database.py)
--
-- Actual Schema (SQLAlchemy models in src/database.py):
--   datasets               (id, content_hash, name, source_type, row_count,
--                           column_count, schema_json, created_at, updated_at)
--   dataset_records        (dataset_id, record_index, row_json)
--   dataset_upload_history (id, dataset_id, source_name, source_type, row_count,
--                           records_inserted, is_duplicate_import, uploaded_at)
--   analysis_summaries     (id, dataset_id, summary_type, filter_hash,
--                           summary_json, created_at, updated_at)
--
-- Each row in dataset_records stores canonicalized JSON fields in row_json:
--   'Row ID', 'order_id', 'order_date', 'ship_date', 'Ship Mode', 'customer_id',
--   'customer_name', 'segment', 'Country', 'City', 'state', 'Postal Code',
--   'region', 'Product ID', 'category', 'sub_category', 'product_name',
--   'sales', 'quantity', 'discount', 'profit'
--
-- Note: All queries below target the most recently created dataset
--   (dataset_id = (SELECT id FROM datasets ORDER BY id DESC LIMIT 1)).
-- Tested with SQLite 3.50.4 (requires SQLite JSON1 / built-in json_extract).

-- ---------------------------------------------------------------------------
-- 0. Inspect Stored Datasets and Import History
-- ---------------------------------------------------------------------------
SELECT
    id,
    name,
    source_type,
    row_count,
    column_count,
    created_at
FROM datasets
ORDER BY id DESC;

-- ---------------------------------------------------------------------------
-- 1. Total Sales, Profit, Orders, Customers, and Profit Margin
-- ---------------------------------------------------------------------------
SELECT
    COUNT(*) AS order_line_rows,
    COUNT(DISTINCT json_extract(dr.row_json, '$.order_id')) AS total_orders,
    COUNT(DISTINCT json_extract(dr.row_json, '$.customer_id')) AS total_customers,
    ROUND(SUM(CAST(json_extract(dr.row_json, '$.sales') AS REAL)), 2) AS total_sales,
    ROUND(SUM(CAST(json_extract(dr.row_json, '$.profit') AS REAL)), 2) AS total_profit,
    ROUND(
        SUM(CAST(json_extract(dr.row_json, '$.profit') AS REAL)) * 100.0
        / NULLIF(SUM(CAST(json_extract(dr.row_json, '$.sales') AS REAL)), 0),
        2
    ) AS profit_margin_pct
FROM dataset_records AS dr
WHERE dr.dataset_id = (SELECT id FROM datasets ORDER BY id DESC LIMIT 1);

-- ---------------------------------------------------------------------------
-- 2. Monthly Sales and Profit Trend
-- ---------------------------------------------------------------------------
SELECT
    SUBSTR(json_extract(dr.row_json, '$.order_date'), 1, 7) AS order_month,
    COUNT(DISTINCT json_extract(dr.row_json, '$.order_id')) AS orders,
    ROUND(SUM(CAST(json_extract(dr.row_json, '$.sales') AS REAL)), 2) AS monthly_sales,
    ROUND(SUM(CAST(json_extract(dr.row_json, '$.profit') AS REAL)), 2) AS monthly_profit
FROM dataset_records AS dr
WHERE dr.dataset_id = (SELECT id FROM datasets ORDER BY id DESC LIMIT 1)
  AND json_extract(dr.row_json, '$.order_date') IS NOT NULL
GROUP BY order_month
ORDER BY order_month ASC;

-- ---------------------------------------------------------------------------
-- 3. Category-wise Sales, Profit, and Profit Margin
-- ---------------------------------------------------------------------------
SELECT
    COALESCE(json_extract(dr.row_json, '$.category'), 'Unknown') AS category,
    COUNT(DISTINCT json_extract(dr.row_json, '$.order_id')) AS orders,
    SUM(CAST(json_extract(dr.row_json, '$.quantity') AS INTEGER)) AS total_quantity,
    ROUND(SUM(CAST(json_extract(dr.row_json, '$.sales') AS REAL)), 2) AS total_sales,
    ROUND(SUM(CAST(json_extract(dr.row_json, '$.profit') AS REAL)), 2) AS total_profit,
    ROUND(
        SUM(CAST(json_extract(dr.row_json, '$.profit') AS REAL)) * 100.0
        / NULLIF(SUM(CAST(json_extract(dr.row_json, '$.sales') AS REAL)), 0),
        2
    ) AS profit_margin_pct
FROM dataset_records AS dr
WHERE dr.dataset_id = (SELECT id FROM datasets ORDER BY id DESC LIMIT 1)
GROUP BY category
ORDER BY total_sales DESC;

-- ---------------------------------------------------------------------------
-- 4. Region-wise Sales, Profit, and Customers
-- ---------------------------------------------------------------------------
SELECT
    COALESCE(json_extract(dr.row_json, '$.region'), 'Unknown') AS region,
    COUNT(DISTINCT json_extract(dr.row_json, '$.customer_id')) AS customers,
    COUNT(DISTINCT json_extract(dr.row_json, '$.order_id')) AS orders,
    ROUND(SUM(CAST(json_extract(dr.row_json, '$.sales') AS REAL)), 2) AS total_sales,
    ROUND(SUM(CAST(json_extract(dr.row_json, '$.profit') AS REAL)), 2) AS total_profit,
    ROUND(
        SUM(CAST(json_extract(dr.row_json, '$.profit') AS REAL)) * 100.0
        / NULLIF(SUM(CAST(json_extract(dr.row_json, '$.sales') AS REAL)), 0),
        2
    ) AS profit_margin_pct
FROM dataset_records AS dr
WHERE dr.dataset_id = (SELECT id FROM datasets ORDER BY id DESC LIMIT 1)
GROUP BY region
ORDER BY total_sales DESC;

-- ---------------------------------------------------------------------------
-- 5. Top 10 Customers by Total Sales
-- ---------------------------------------------------------------------------
SELECT
    json_extract(dr.row_json, '$.customer_id') AS customer_id,
    MAX(json_extract(dr.row_json, '$.customer_name')) AS customer_name,
    COUNT(DISTINCT json_extract(dr.row_json, '$.order_id')) AS unique_orders,
    ROUND(SUM(CAST(json_extract(dr.row_json, '$.sales') AS REAL)), 2) AS total_sales,
    ROUND(SUM(CAST(json_extract(dr.row_json, '$.profit') AS REAL)), 2) AS total_profit
FROM dataset_records AS dr
WHERE dr.dataset_id = (SELECT id FROM datasets ORDER BY id DESC LIMIT 1)
  AND json_extract(dr.row_json, '$.customer_id') IS NOT NULL
GROUP BY customer_id
ORDER BY total_sales DESC
LIMIT 10;

-- ---------------------------------------------------------------------------
-- 6. Bonus: Customer Segment Breakdown & Upload History Check
-- ---------------------------------------------------------------------------
SELECT
    COALESCE(json_extract(dr.row_json, '$.segment'), 'Unknown') AS segment,
    COUNT(DISTINCT json_extract(dr.row_json, '$.customer_id')) AS customers,
    ROUND(SUM(CAST(json_extract(dr.row_json, '$.sales') AS REAL)), 2) AS total_sales,
    ROUND(SUM(CAST(json_extract(dr.row_json, '$.profit') AS REAL)), 2) AS total_profit
FROM dataset_records AS dr
WHERE dr.dataset_id = (SELECT id FROM datasets ORDER BY id DESC LIMIT 1)
GROUP BY segment
ORDER BY total_sales DESC;
