-- ============================================================================
-- E-Commerce Sales & Customer Intelligence Platform
-- Analytical SQL Queries (Olist Brazilian E-Commerce Dataset)
-- Currency: BRL (Brazilian Real)
-- Note: Written in MySQL 8.0+ syntax (DATE_FORMAT). PostgreSQL equivalents
--       (e.g., TO_CHAR(col, 'YYYY-MM')) are noted in comments where applicable.
--       Completed sales exclude 'canceled' and 'unavailable' orders by
--       filtering on order_status = 'delivered'.
-- ============================================================================


-- ----------------------------------------------------------------------------
-- 1. Monthly Sales, Freight & Order Volume Trend (GROUP BY, DATE_FORMAT)
--    Tracks monthly item revenue, freight charges, total order value,
--    delivered orders, and Average Order Value (AOV) in BRL.
-- ----------------------------------------------------------------------------
SELECT
    DATE_FORMAT(o.order_purchase_timestamp, '%Y-%m') AS order_month,
    -- PostgreSQL equivalent: TO_CHAR(o.order_purchase_timestamp, 'YYYY-MM') AS order_month
    COUNT(DISTINCT o.order_id) AS delivered_orders,
    COUNT(DISTINCT c.customer_unique_id) AS unique_customers,
    ROUND(SUM(oi.price), 2) AS total_item_revenue_brl,
    ROUND(SUM(oi.freight_value), 2) AS total_freight_brl,
    ROUND(SUM(oi.price + oi.freight_value), 2) AS total_order_value_brl,
    ROUND(SUM(oi.price) / NULLIF(COUNT(DISTINCT o.order_id), 0), 2) AS avg_order_value_brl
FROM olist_orders_dataset AS o
INNER JOIN olist_customers_dataset AS c
    ON o.customer_id = c.customer_id
INNER JOIN olist_order_items_dataset AS oi
    ON o.order_id = oi.order_id
WHERE o.order_status = 'delivered'
GROUP BY DATE_FORMAT(o.order_purchase_timestamp, '%Y-%m')
ORDER BY order_month ASC;


-- ----------------------------------------------------------------------------
-- 2. Top 10 Product Categories by Revenue (JOIN, SUM, LIMIT)
--    Translates Portuguese category names to English and compares item
--    revenue against freight charges and units sold.
-- ----------------------------------------------------------------------------
SELECT
    COALESCE(t.product_category_name_english, p.product_category_name, 'uncategorized') AS category_english,
    COUNT(*) AS units_sold,
    COUNT(DISTINCT oi.order_id) AS delivered_orders,
    ROUND(SUM(oi.price), 2) AS total_item_revenue_brl,
    ROUND(SUM(oi.freight_value), 2) AS total_freight_brl,
    ROUND(AVG(oi.price), 2) AS avg_item_price_brl,
    ROUND(SUM(oi.freight_value) / NULLIF(SUM(oi.price), 0) * 100, 2) AS freight_pct_of_price
FROM olist_order_items_dataset AS oi
INNER JOIN olist_orders_dataset AS o
    ON oi.order_id = o.order_id
LEFT JOIN olist_products_dataset AS p
    ON oi.product_id = p.product_id
LEFT JOIN product_category_name_translation AS t
    ON p.product_category_name = t.product_category_name
WHERE o.order_status = 'delivered'
GROUP BY COALESCE(t.product_category_name_english, p.product_category_name, 'uncategorized')
ORDER BY total_item_revenue_brl DESC
LIMIT 10;


-- ----------------------------------------------------------------------------
-- 3. State-wise Revenue & Customer Performance (Multiple JOINs)
--    Evaluates geographic revenue concentration across Brazilian states.
-- ----------------------------------------------------------------------------
SELECT
    c.customer_state,
    COUNT(DISTINCT o.order_id) AS delivered_orders,
    COUNT(DISTINCT c.customer_unique_id) AS unique_customers,
    ROUND(SUM(oi.price), 2) AS total_item_revenue_brl,
    ROUND(SUM(oi.freight_value), 2) AS total_freight_brl,
    ROUND(SUM(oi.price) / NULLIF(COUNT(DISTINCT o.order_id), 0), 2) AS aov_brl,
    ROUND(SUM(oi.freight_value) / NULLIF(COUNT(DISTINCT o.order_id), 0), 2) AS avg_freight_per_order_brl
FROM olist_orders_dataset AS o
INNER JOIN olist_customers_dataset AS c
    ON o.customer_id = c.customer_id
INNER JOIN olist_order_items_dataset AS oi
    ON o.order_id = oi.order_id
WHERE o.order_status = 'delivered'
GROUP BY c.customer_state
ORDER BY total_item_revenue_brl DESC;


-- ----------------------------------------------------------------------------
-- 4. Repeat Customer Rate & Lifetime Spend (CTE, CASE WHEN)
--    Uses customer_unique_id (not per-order customer_id) to measure true
--    repeat purchase behaviour and customer lifetime spend in BRL.
-- ----------------------------------------------------------------------------
WITH customer_order_summary AS (
    SELECT
        c.customer_unique_id,
        COUNT(DISTINCT o.order_id) AS delivered_order_count,
        ROUND(SUM(oi.price), 2) AS customer_lifetime_spend_brl
    FROM olist_orders_dataset AS o
    INNER JOIN olist_customers_dataset AS c
        ON o.customer_id = c.customer_id
    INNER JOIN olist_order_items_dataset AS oi
        ON o.order_id = oi.order_id
    WHERE o.order_status = 'delivered'
    GROUP BY c.customer_unique_id
)
SELECT
    COUNT(*) AS total_unique_customers,
    SUM(CASE WHEN delivered_order_count >= 2 THEN 1 ELSE 0 END) AS repeat_customers,
    SUM(CASE WHEN delivered_order_count = 1 THEN 1 ELSE 0 END) AS one_time_customers,
    ROUND(
        SUM(CASE WHEN delivered_order_count >= 2 THEN 1 ELSE 0 END) * 100.0
        / NULLIF(COUNT(*), 0),
        2
    ) AS repeat_customer_rate_pct,
    ROUND(AVG(customer_lifetime_spend_brl), 2) AS avg_lifetime_spend_brl,
    ROUND(
        AVG(CASE WHEN delivered_order_count >= 2 THEN customer_lifetime_spend_brl END),
        2
    ) AS avg_repeat_customer_spend_brl
FROM customer_order_summary;


-- ----------------------------------------------------------------------------
-- 5. Payment Method Distribution & Installment Analysis (GROUP BY)
--    Analyzes payment volume, share, and installment usage on delivered orders.
-- ----------------------------------------------------------------------------
SELECT
    op.payment_type,
    COUNT(*) AS payment_records,
    COUNT(DISTINCT op.order_id) AS unique_orders,
    ROUND(SUM(op.payment_value), 2) AS total_payment_value_brl,
    ROUND(AVG(op.payment_value), 2) AS avg_payment_value_brl,
    ROUND(AVG(op.payment_installments), 2) AS avg_installments,
    ROUND(
        SUM(op.payment_value) * 100.0
        / NULLIF(SUM(SUM(op.payment_value)) OVER (), 0),
        2
    ) AS payment_value_share_pct
FROM olist_order_payments_dataset AS op
INNER JOIN olist_orders_dataset AS o
    ON op.order_id = o.order_id
WHERE o.order_status = 'delivered'
GROUP BY op.payment_type
ORDER BY total_payment_value_brl DESC;


-- ----------------------------------------------------------------------------
-- 6. Product Category Review Score Analysis (JOIN, AVG)
--    Aggregates reviews per order first (or uses distinct order reviews) and
--    evaluates average customer satisfaction by English product category.
-- ----------------------------------------------------------------------------
WITH order_review_avg AS (
    SELECT
        order_id,
        AVG(review_score) AS order_review_score
    FROM olist_order_reviews_dataset
    GROUP BY order_id
),
order_categories AS (
    SELECT DISTINCT
        oi.order_id,
        COALESCE(t.product_category_name_english, p.product_category_name, 'uncategorized') AS category_english
    FROM olist_order_items_dataset AS oi
    LEFT JOIN olist_products_dataset AS p
        ON oi.product_id = p.product_id
    LEFT JOIN product_category_name_translation AS t
        ON p.product_category_name = t.product_category_name
)
SELECT
    oc.category_english,
    COUNT(DISTINCT o.order_id) AS reviewed_delivered_orders,
    ROUND(AVG(ora.order_review_score), 2) AS avg_review_score,
    SUM(CASE WHEN ora.order_review_score >= 4 THEN 1 ELSE 0 END) AS positive_reviews,
    SUM(CASE WHEN ora.order_review_score <= 2 THEN 1 ELSE 0 END) AS negative_reviews
FROM olist_orders_dataset AS o
INNER JOIN order_categories AS oc
    ON o.order_id = oc.order_id
INNER JOIN order_review_avg AS ora
    ON o.order_id = ora.order_id
WHERE o.order_status = 'delivered'
GROUP BY oc.category_english
HAVING COUNT(DISTINCT o.order_id) >= 30
ORDER BY avg_review_score DESC, reviewed_delivered_orders DESC;
