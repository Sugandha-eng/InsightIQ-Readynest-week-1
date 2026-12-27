# InsightIQ – Business Intelligence & Sales Analytics Platform

ReadyNest Winter Internship 2026–27 project. InsightIQ is a modular business
intelligence and sales analytics application built with Python, Streamlit, and
Pandas. The Kaggle Sample Superstore dataset is integrated as a real source
dataset; no fabricated sales data is used.

## Problem statement

Business teams need one place to inspect sales performance, customer value,
regional results, data quality, and future sales. Spreadsheet-only workflows
make these analyses difficult to repeat, filter consistently, and share.
InsightIQ provides an interactive dashboard that calculates these results from
the selected real dataset.

## Project objectives

- Provide reusable and tested data-loading, cleaning, analysis, segmentation,
  forecasting, persistence, and report-generation modules.
- Keep KPIs and visualizations responsive to the selected dataset and shared
  filters.
- Expose data-quality problems and preserve source data during cleaning.
- Offer explainable, deterministic customer segmentation and chronologically
  validated forecasts.
- Support filtered CSV and PDF exports without inventing missing metrics.

## Features

- Default Kaggle CSV, cleaned CSV, and user-uploaded CSV sources with flexible
  column mapping and required-field validation.
- Dataset preview, data types, missing values, duplicate detection, invalid
  value reporting, IQR outlier review, and non-destructive cleaning.
- Shared date, region, state, category, sub-category, and customer-segment
  filters across dashboard pages.
- Overview and dedicated sales, customer, regional, EDA, and data-quality
  pages with interactive Plotly charts.
- RFM scoring and deterministic customer segments; monthly model comparison,
  validation, and forecasting.
- Local SQLite storage for dataset metadata, records, import history, and
  saved report summaries.
- Filter-aware CSV and PDF reports, including available KPIs, insights, charts,
  customer summaries, and forecast results.

## Technology stack

| Area | Technologies |
| --- | --- |
| Application | Python, Streamlit |
| Data handling | Pandas, NumPy |
| Charts | Plotly |
| Persistence | SQLite, SQLAlchemy |
| Segmentation and forecasting | Scikit-learn, Statsmodels |
| PDF export | ReportLab |
| Notebooks and tests | Jupyter, pytest |

## Project layout

```text
app.py                  Streamlit entry point, dataset selection, shared filters
pages/                  Overview and analytics pages
src/                    Reusable loading, cleaning, analysis, RFM, forecast,
                        database, and reporting modules
data/raw/               Original source CSVs (not committed by default)
data/processed/         Cleaned datasets (not committed by default)
data/exports/           User-generated report exports
notebooks/              Data understanding, cleaning, EDA, and RFM notebooks
assets/                 Shared responsive styling
tests/                  Unit and Streamlit app tests
requirements.txt        Runtime dependencies for local and Cloud app
requirements-dev.txt    Notebook and test dependencies
```

## Requirements

- Python 3.10 or newer
- pip

## Set up a virtual environment in VS Code

1. Open the `InsightIQ` folder in VS Code (`File` → `Open Folder...`).
2. Open the integrated terminal (`Terminal` → `New Terminal`).
3. Create and activate a virtual environment from the project root.

   **macOS / Linux**

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

   **Windows PowerShell**

   ```powershell
   py -m venv .venv
   .venv\Scripts\Activate.ps1
   ```

4. Install the project dependencies:

   ```bash
   python -m pip install --upgrade pip
   pip install -r requirements-dev.txt
   ```

5. In VS Code, select the environment with `Cmd+Shift+P` (macOS) or
   `Ctrl+Shift+P` (Windows/Linux) → **Python: Select Interpreter** → choose the
   interpreter inside `.venv`.

## Run the application

From the `InsightIQ` project root, with the virtual environment activated:

```bash
streamlit run app.py
```

Streamlit opens the InsightIQ overview in your browser. Use the sidebar to
choose the cleaned Kaggle data, raw Kaggle CSV, or a CSV upload. The sidebar
also provides global date, region, state, category, sub-category, and customer
segment filters. Reset them with **Reset global filters**. These filters carry
across the Overview, Exploratory Analysis, Customer Segmentation, Customer
Analytics, Sales Analytics, Regional Analytics, Forecasting, and Reports pages.
Stop the local server with `Ctrl+C` in the integrated terminal.

## Screenshots

Screenshots are not included yet. Add reviewed, non-sensitive screenshots to a
`screenshots/` folder and link them here, for example:

```markdown
![InsightIQ overview](screenshots/overview.png)
```

## Deploy to Streamlit Community Cloud

1. Create a GitHub repository with the contents of the `InsightIQ` project
   directory as its repository root.
2. Push the project to GitHub. The `.gitignore` intentionally excludes the
   local Kaggle CSV, cleaned output, SQLite file, and exports.
3. If permitted by the dataset's license and your sharing requirements, add a
   deployment copy of the CSV to the repository. Otherwise, deploy without the
   data and upload the CSV in the app after launch.
4. In Streamlit Community Cloud, choose **Create app**, select the repository
   and branch, and set the main file path to `app.py`.
5. Deploy. Community Cloud installs the runtime packages from
   `requirements.txt`; the local database is created automatically under
   `data/` when a dataset is selected.

The Community Cloud filesystem and its local SQLite database are ephemeral.
For durable multi-user persistence, configure a managed database in a future
deployment rather than relying on the local SQLite file. The app does not
require API keys or credentials for the current Kaggle CSV workflow.

## Jupyter notebooks

With the environment activated, launch Jupyter from the project root:

```bash
jupyter lab
```

The notebooks are staged for future analysis and document that source data must
be real and approved.

## Kaggle Superstore CSV

The local workspace includes the real CSV from the
[Sample Superstore Sales dataset on Kaggle](https://www.kaggle.com/datasets/vivek468/superstore-dataset-final)
at `data/raw/Sample - Superstore.csv`. If setting up another copy of the
workspace, download the CSV and place it in `data/raw/`. The app automatically
lists CSV files in that folder and initially selects a filename containing
`Superstore`. The loader supports UTF-8 and Windows-1252 CSV files. Source data
in `data/raw/` is excluded from Git.

To inspect a different file, choose **Upload a CSV** in the app sidebar.
Column headings are matched against common aliases; use **Review or adjust
column mapping** to manually match unfamiliar headings. An order date and sales
amount are required; other recognized fields are optional. The app shows a
preview, row and column totals, inferred data types, and numerical and
categorical columns.

## Data cleaning and preprocessing

In the sidebar, select a source dataset, map its order date and sales amount if
needed, then open **Data Quality** and select **Run Data Cleaning**. The report
includes missing-value counts and percentages, exact
duplicates, invalid date/numeric values, categorical variants standardized,
column data types, and IQR outliers.

- Exact duplicate input rows are removed; the original CSV in `data/raw/` is
  never modified.
- Order and ship dates are parsed as datetimes. Sales, profit, quantity, and
  discount are converted to numeric values. Invalid parses become missing and
  are reported.
- Categorical text is whitespace-normalized; known category fields are
  title-cased. Missing categorical values become `Unknown`. Missing dates and
  numeric values remain missing rather than being imputed with fabricated
  values.
- IQR outliers are reported and retained.
- Cleaning the raw Kaggle Superstore saves the result to
  `data/processed/cleaned_superstore.csv`. Other raw or uploaded sources use
  source-specific output filenames so they cannot overwrite the canonical
  Kaggle cleaned file. The result can also be downloaded from **Data Quality**.

## Exploratory data analysis

Open **Exploratory Analysis** from the Streamlit sidebar to analyze the
selected dataset. Its date, region, category, sub-category, segment, and state
filters apply on top of the global sidebar selection; **Reset EDA filters**
restores the full global selection. KPIs, grouped tables, charts, and calculated
business insights all use the resulting filtered rows. The analysis module
resolves both canonical names and original Superstore headings.

The full dataset currently contains 9,994 order-line records and 21 columns.
Revenue, profit, order/customer counts, average order value, quantity,
discount, monthly trends, category/region/segment performance, top products
and customers, profit-versus-sales, and month-over-month sales growth are
calculated from the cleaned source.

## Business intelligence dashboard

The **Overview** uses the reusable functions in `src/analysis.py` to calculate
revenue, profit, distinct orders and customers, average order value, quantity,
and discount from the currently selected data. It includes monthly revenue and
profit trends, category and regional revenue, customer-segment distribution,
top products, profit versus sales, and monthly sales growth charts. Performance
insights are recalculated from those same filtered records. Optional fields
that are absent from an uploaded CSV are reported as unavailable rather than
being filled with synthetic values.

The **Sales Analytics**, **Regional Analytics**, and **Reports** pages use the
same selected dataset and global filters. Exploratory Analysis and Customer
Segmentation retain their additional page-level filters; those apply on top of
the shared global selection.

## Sales forecasting

Open **Forecasting** to model monthly revenue for the selected dataset and
shared global filter selection. Monthly transaction totals are aggregated from
Order Date and Sales; missing calendar months between the first and last
observations are treated as zero-sales months. At least six monthly
observations are required.

The page compares a naive baseline, a recursive three-month moving average,
and Statsmodels exponential smoothing. It holds out the final 20% of monthly
observations (up to 12 months) without shuffling, selects the model with the
lowest validation RMSE, then refits that model on all available history.
Annual additive seasonality is considered only when at least 24 months exist
and decomposition strength is at least 0.1. MAE and RMSE are reported; MAPE
ignores zero-actual periods and is N/A when all validation actuals are zero.
Choose a 3-, 6-, or 12-month horizon and download the resulting forecast CSV.

## Database-backed reporting

InsightIQ creates a local SQLite database at `data/insightiq.db` the first time
a valid dataset is selected. Each distinct dataset is stored once using a
content hash, with its column schema and JSON-serialized records. Re-imports
reuse existing records while recording a separate upload-history event.
Analysis summaries are stored by dataset, report type, and active filter
selection. Dataset metadata, stored records, import history, and summaries are
available through the CRUD helpers in `src/database.py`.

The Reports page uses the active dataset and global filters for its KPI and
performance summaries, cleaned/filtered/segmentation/summary CSV downloads,
forecast CSV, and PDF report. PDF exports include current KPIs, business
insights, regional and category revenue charts, customer segment summaries,
and forecast results when the selected rows support forecasting. If the
forecast or customer analysis cannot be computed for the chosen data, the page
explains that instead of substituting sample values.

The default SQLite database location can be overridden with
`INSIGHTIQ_DATABASE_URL` or the `DATABASE_URL` value in a local `.env` file.
For example:

```dotenv
DATABASE_URL=sqlite:///data/insightiq.db
```

Database files, processed data, and exports are excluded from Git. Keep any
uploaded customer data local and follow the dataset's privacy and sharing
requirements.

## Customer segmentation

Open **Customer Segmentation** from the Streamlit sidebar to run RFM analysis on
the selected dataset. Recency uses a documented dataset reference date of one
day after the latest valid order date (December 31, 2017 for the current
Superstore data). Frequency counts distinct order IDs, and monetary value sums
valid sales lines. Exact duplicate input rows are removed before aggregation;
separate order lines still contribute to monetary value.

Scores use deterministic scikit-learn quantile transformations from 1 to 5,
with higher recency scores representing more recent activity. The page documents
the ordered rules for Champions, Loyal Customers, Potential Loyalists, New
Customers, At Risk, and Hibernating Customers. Region, state, category, and
segment filters update the RFM table, KPI cards, summaries, and charts; the
reset control restores all values. The page offers complete RFM, segment
summary, and filtered-customer CSV exports.

Run the test suite from the project root:

```bash
python -m pytest -q
```

For a development environment, install `requirements-dev.txt`; this includes
the runtime requirements plus Jupyter and pytest. Streamlit Community Cloud
uses the smaller `requirements.txt`.

## Configuration and data handling

- `.env.example` documents the local SQLite URL configuration placeholder. Copy
  it to `.env` to customize the local database location; do not commit `.env`
  or credentials.
- Keep original inputs in `data/raw/`; that directory's contents are ignored by
  Git by default. Processed data and exports are also excluded.
- SQLite is provided by Python; SQLAlchemy and ReportLab support database
  persistence and PDF report generation.
- Review data permissions and remove personally identifying or confidential
  information before using or sharing datasets.

## Current status

The project includes reusable CSV loading, data quality cleaning, an
interactive business intelligence dashboard, exploratory analysis, RFM
customer segmentation, monthly sales forecasting, SQLite dataset persistence,
and filtered CSV/PDF reporting.

## Future enhancements

- Add role-based access and shared, durable storage using a managed database.
- Add automated deployment checks and scheduled refresh workflows.
- Expand customer retention, cohort, and product profitability analyses.
- Add model monitoring and forecast uncertainty intervals.
- Add curated application screenshots and accessibility checks.
