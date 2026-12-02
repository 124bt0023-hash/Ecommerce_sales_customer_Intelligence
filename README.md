# E-Commerce Sales & Customer Intelligence Platform

An end-to-end Data Analytics & Customer Intelligence portfolio application built with **Python**, **Pandas**, **NumPy**, **SQL**, **Plotly**, and **Streamlit** using the **Brazilian E-Commerce Public Dataset by Olist**.

> **Currency & Domain Note:** All monetary KPIs, charts, and tables are reported in **Brazilian Real (BRL / R$)** based on historical Olist transactions. Completed sales exclude `canceled` and `unavailable` orders and evaluate `delivered` orders.

---

## Key Business Questions Answered

1. **Which products & categories generate the most revenue?**
2. **Which Brazilian states generate the highest sales and AOV?**
3. **Who are the most valuable customers (RFM Segmentation)?**
4. **How many customers make repeat purchases, and how does cohort retention evolve?**
5. **How are monthly sales, freight ratios, and payment methods changing over time?**
6. **Which customers are `At Risk` or `Hibernating` and need reactivation?**

---

## Application Modules

1. **Executive Dashboard** — Total item revenue (BRL), delivered orders, AOV, unique customers, repeat customer rate, freight vs total order value, average review score, MoM growth, monthly trend, payment share, top categories, and top states.
2. **Sales Analytics** — Monthly item revenue vs freight, monthly order volume & MoM growth %, state-level revenue & AOV ranking, payment method & installment analysis, and filtered CSV export.
3. **Product Analytics** — Category revenue & units sold comparison, category ranking table (including freight % of price and review score), top products, and freight vs item price scatter analysis.
4. **Customer Intelligence** — RFM segmentation (`Champions`, `Loyal Customers`, `Potential Loyalists`, `At Risk`, `Hibernating`), historical reference-date disclosure, customer lifetime spend distribution, frequency vs monetary analysis, and monthly cohort retention heatmap.
5. **Data Explorer** — Interactive search, order-status filtering, preview, and CSV export across enriched orders, items/products, RFM records, payments, and reviews.

---

## Project Structure

```text
ecommerce_sales_customer_intelligence/
├── app.py                     # Main 5-module Streamlit dashboard
├── src/
│   ├── __init__.py
│   ├── data.py                # CSV loading, cleaning, pre-aggregation, joins & demo generator
│   └── analytics.py           # KPIs, monthly/state/category analytics, RFM & cohort retention
├── data/
│   ├── raw/                   # Place the 8 Olist Kaggle CSV files here
│   └── processed/             # Optional cleaned analytical CSV exports
├── sql/
│   └── analysis_queries.sql   # 6 portfolio SQL queries (MySQL/PostgreSQL ready)
├── tests/
│   └── test_pipeline.py       # Automated unit & SQLite verification tests
├── .streamlit/
│   └── config.toml            # Dashboard dark theme & server configuration
├── requirements.txt           # Python dependencies
├── .gitignore
└── README.md
```

---

## Data Pipeline & Analytical Safeguards

- **Pre-Aggregation Before Joins:** `olist_order_payments_dataset.csv` and `olist_order_reviews_dataset.csv` can have multiple records per `order_id`. `src/data.py` aggregates payments and reviews per `order_id` before joining onto orders to prevent duplicate-row revenue inflation.
- **Customer Identity:** Uses `customer_unique_id` (not per-order `customer_id`) for Unique Customers, Repeat Customer Rate, Customer Lifetime Spend, RFM Segmentation, and Cohort Retention.
- **Revenue Transparency:** Clearly separates **Item Revenue** (`SUM(price)`), **Freight Charges** (`SUM(freight_value)`), and **Total Order Value** (`SUM(price + freight_value)`).
- **Order Status Integrity:** Excludes `canceled` and `unavailable` orders from completed sales; evaluates `delivered` orders for revenue, AOV, RFM, and cohorts.
- **Historical RFM Reference Date:** Recency is calculated against the latest delivered purchase timestamp in the dataset rather than today's wall-clock date.

---

## Local Setup

### 1. Download the Dataset
Download the **Brazilian E-Commerce Public Dataset by Olist** from Kaggle:
<https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce>

Copy these 8 CSV files into `data/raw/`:
- `olist_orders_dataset.csv`
- `olist_customers_dataset.csv`
- `olist_order_items_dataset.csv`
- `olist_products_dataset.csv`
- `olist_order_payments_dataset.csv`
- `olist_order_reviews_dataset.csv`
- `olist_sellers_dataset.csv`
- `product_category_name_translation.csv`

*(Alternatively, launch the app without CSVs to upload the Kaggle ZIP directly in the UI or explore with the built-in synthetic Olist-schema Demo Mode.)*

### 2. Create a Virtual Environment & Install Dependencies
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Run the Streamlit Application
```bash
streamlit run app.py
```
Open <http://localhost:8501> in your browser.

---

## SQL Portfolio Queries

See [`sql/analysis_queries.sql`](sql/analysis_queries.sql) for 6 interview-ready SQL queries covering:
1. Monthly sales, freight, and AOV (`GROUP BY`, `DATE_FORMAT`)
2. Top 10 product categories (`JOIN`, `SUM`, `LIMIT`)
3. State-wise revenue & average freight (Multiple `JOIN`s)
4. Repeat customer rate & lifetime spend (`CTE`, `CASE WHEN`)
5. Payment method & installment distribution (`GROUP BY`)
6. Category review score analysis (`JOIN`, `AVG`)

---

## GitHub & Streamlit Community Cloud Deployment

### 1. Push to GitHub
```bash
git init
git add .
git commit -m "Initial commit: E-Commerce Sales & Customer Intelligence Platform"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/ecommerce-sales-customer-intelligence.git
git push -u origin main
```

### 2. Make the Dataset Accessible in the Cloud
Choose **one** of these options before deploying:
- **Option A (Simplest — Commit Olist CSVs):** Each of the 8 required CSVs (without `geolocation`) is well below GitHub's 100 MB file limit. Force-add them past `.gitignore`:
  ```bash
  git add -f data/raw/*.csv
  git commit -m "Add Olist dataset CSVs for deployment"
  git push
  ```
- **Option B (External Hosting):** Host the 8 CSVs in a public bucket or GitHub Release and set `DATA_BASE_URL = "https://..."` in Streamlit Community Cloud **App Settings -> Secrets**.
- **Option C (ZIP Upload / Demo Mode):** Even without preloaded CSVs, the deployed app boots cleanly with a Kaggle ZIP uploader and Demo Mode toggle.

### 3. Deploy on Streamlit Community Cloud
1. Sign in at <https://share.streamlit.io/> with GitHub.
2. Click **Create app** and select your repository, branch `main`, and main file `app.py`.
3. Click **Deploy**.
