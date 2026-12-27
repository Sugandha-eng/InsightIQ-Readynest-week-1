# InsightIQ — Data Dictionary (`Sample - Superstore.csv`)

This data dictionary documents **all 21 columns** of the actual local source dataset inspected in `data/raw/Sample - Superstore.csv`.

## Dataset Overview

| Property | Value |
| --- | --- |
| **Source File** | `data/raw/Sample - Superstore.csv` |
| **Cleaned Copy** | `data/processed/cleaned_superstore.csv` |
| **Source URL** | [Kaggle — Sample Superstore Sales Dataset](https://www.kaggle.com/datasets/vivek468/superstore-dataset-final) (originally derived from Tableau Sample Superstore data) |
| **License / Sharing Note** | Kaggle lists license as *Other (specified in description)*. Per licensing caution, the CSV files are kept local and excluded from GitHub via `.gitignore`; use **Upload a CSV** in the deployed app. |
| **Encoding** | Windows-1252 (`cp1252`) for raw CSV; UTF-8 (`utf-8-sig`) for cleaned CSV |
| **Rows × Columns** | **9,994 rows × 21 columns** (each row represents one product order line) |
| **Order Date Range** | `2014-01-03` to `2017-12-30` |
| **Ship Date Range** | `2014-01-07` to `2018-01-05` |
| **Missing / Blank Values** | `0` nulls and `0` whitespace-only blanks across all 21 columns |
| **Exact Duplicate Rows** | `0` |
| **File Size** | `2,287,806` bytes (2.18 MB raw) / `2,306,602` bytes (2.20 MB cleaned) |

---

## Column Definitions (All 21 Columns)

> **Data Type Note:** In `raw` Pandas `read_csv()` output (Pandas 3.0), text/date columns load as `str` (`object` in Pandas 2.x). After cleaning (`src/data_cleaning.py`), `Order Date` and `Ship Date` are converted to `datetime64`, and numeric measures remain `float64`/`int64`. The **Cleaned / DB Key** column shows the exact key stored inside `dataset_records.row_json` in `data/insightiq.db`.

| # | Original Column Name | Cleaned / DB Key | Raw Pandas Type | Analytical Type | Nulls | Unique Values | Example Value | Description | Business Meaning |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | `Row ID` | `Row ID` | `int64` | Identifier (Integer) | 0 | 9,994 | `1` | Sequential unique row number (`1` to `9994`). | Technical row identifier; not summed or used in outlier detection. |
| 2 | `Order ID` | `order_id` | `str` | Identifier (Text) | 0 | 5,009 | `CA-2016-152156` | Unique order reference code shared by line items within the same order. | Used to count distinct **Total Orders**, compute **Average Order Value (AOV)**, and measure RFM **Frequency**. |
| 3 | `Order Date` | `order_date` | `str` | Date (`datetime64` after cleaning) | 0 | 1,237 | `11/8/2016` | Date when the customer placed the order (`2014-01-03` to `2017-12-30`). | Drives monthly sales/profit trends, MoM growth, RFM **Recency**, date filtering, and sales forecasting. |
| 4 | `Ship Date` | `ship_date` | `str` | Date (`datetime64` after cleaning) | 0 | 1,334 | `11/11/2016` | Date when the order was shipped (`2014-01-07` to `2018-01-05`). | Enables fulfillment lead-time analysis (`Ship Date - Order Date`). |
| 5 | `Ship Mode` | `Ship Mode` | `str` | Categorical | 0 | 4 | `Second Class` | Delivery tier chosen: `First Class`, `Same Day`, `Second Class`, `Standard Class`. | Describes shipping urgency and service-level preference. |
| 6 | `Customer ID` | `customer_id` | `str` | Identifier (Text) | 0 | 793 | `CG-12520` | Unique identifier assigned to each customer. | Primary key for **Total Customers**, repeat-customer tracking, customer value analysis, and RFM segmentation. |
| 7 | `Customer Name` | `customer_name` | `str` | Text / Label | 0 | 793 | `Claire Gute` | Sample full name of the customer (1-to-1 with `Customer ID`). | Display label for top-customer charts and tables. |
| 8 | `Segment` | `segment` | `str` | Categorical | 0 | 3 | `Consumer` | Customer market group: `Consumer`, `Corporate`, `Home Office`. | Supports customer-segment revenue breakdown and global filtering. |
| 9 | `Country` | `Country` | `str` | Geographic (Categorical) | 0 | 1 | `United States` | Country of delivery (`United States` for all records). | Confirms dataset geographic scope is U.S. retail orders. |
| 10 | `City` | `City` | `str` | Geographic (Categorical) | 0 | 531 | `Henderson` | City of delivery. | Enables city-level sales and logistics analysis. |
| 11 | `State` | `state` | `str` | Geographic (Categorical) | 0 | 49 | `Kentucky` | U.S. state (or federal district) of delivery. | Powers top-10 state performance charts and global/regional filters. |
| 12 | `Postal Code` | `Postal Code` | `int64` | Identifier (Geographic Code) | 0 | 631 | `42420` | U.S. ZIP/postal code (`1040` to `99301`). | Geographic identifier; leading zeros dropped as integer, excluded from numeric outlier/KPI aggregation. |
| 13 | `Region` | `region` | `str` | Geographic (Categorical) | 0 | 4 | `South` | U.S. sales region: `Central`, `East`, `South`, `West`. | Core grouping dimension for regional revenue/profit comparisons and global filtering. |
| 14 | `Product ID` | `Product ID` | `str` | Identifier (Text) | 0 | 1,862 | `FUR-BO-10001798` | Unique SKU/product code. | Identifies products uniquely across orders and categories. |
| 15 | `Category` | `category` | `str` | Categorical | 0 | 3 | `Furniture` | Top-level product category: `Furniture`, `Office Supplies`, `Technology`. | Core grouping dimension for category revenue, profit, margin, and global filtering. |
| 16 | `Sub-Category` | `sub_category` | `str` | Categorical | 0 | 17 | `Bookcases` | Detailed product sub-group inside a category (e.g., Bookcases, Chairs, Phones). | Enables granular product-mix analysis and global filtering. |
| 17 | `Product Name` | `product_name` | `str` | Text / Label | 0 | 1,850 | `Bush Somerset Collection Bookcase` | Descriptive product name sold on the order line. | Used in Top-10 Products charts and product-level sales tables. |
| 18 | `Sales` | `sales` | `float64` | Measure (Currency, USD) | 0 | 5,825 | `261.96` | Order-line sales amount after discount (`0.444` to `22,638.48`). | Primary revenue metric for KPIs, trends, RFM **Monetary**, and forecasting. |
| 19 | `Quantity` | `quantity` | `int64` | Measure (Integer Count) | 0 | 14 | `2` | Number of units ordered on the line (`1` to `14`). | Measures physical sales volume (`Total Quantity Sold`). |
| 20 | `Discount` | `discount` | `float64` | Measure (Fraction `0–1`) | 0 | 12 | `0.0` | Fractional discount applied (`0.0` = 0% up to `0.8` = 80%). | Tracks promotional discounting and its impact on profit margin. |
| 21 | `Profit` | `profit` | `float64` | Measure (Currency, USD) | 0 | 7,287 | `41.9136` | Net profit or loss on the order line (`-6,599.978` to `8,399.976`). | Core profitability metric; negative values highlight loss-making orders. |

---

## Data Quality Notes Observed on Inspection

- **No missing values** and **no exact duplicate rows** exist in the source CSV.
- **Date columns** (`Order Date`, `Ship Date`) are formatted as `M/D/YYYY` strings in the raw CSV and parsed to ISO dates (`YYYY-MM-DD`) during cleaning and database serialization.
- **`Postal Code`** is stored as `int64` in the raw CSV, so East Coast 4-digit codes (e.g., `1040`) lack a leading zero; it is treated as an identifier rather than a numeric measure.
- **`Profit`** includes negative values (minimum `-$6,599.98`), indicating valid loss-making transactions (typically tied to high discounts), which are intentionally retained.
- **`Order ID`** appears across multiple rows (`9,994` rows for `5,009` unique orders), so order counts and RFM frequency always use `nunique()` rather than row count.
