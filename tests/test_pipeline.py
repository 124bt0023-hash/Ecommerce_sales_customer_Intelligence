"""End-to-end unit and integration tests for Olist data pipeline and analytics."""

from __future__ import annotations

import io
import sqlite3
import tempfile
import unittest
import zipfile
from contextlib import closing
from pathlib import Path

import pandas as pd

from src.analytics import (
    RFM_SEGMENT_ORDER,
    apply_global_filters,
    calculate_category_performance,
    calculate_cohort_retention,
    calculate_executive_kpis,
    calculate_monthly_sales,
    calculate_payment_analysis,
    calculate_rfm_segmentation,
    calculate_state_performance,
    summarize_rfm_segments,
)
from src.data import (
    REQUIRED_FILES,
    build_analytical_dataset,
    extract_zip_to_raw_dir,
    generate_demo_dataset,
    load_olist_from_directory,
    save_processed_tables,
)


def _make_minimal_raw_tables() -> dict[str, pd.DataFrame]:
    """Create deterministic raw Olist tables testing multi-payment, multi-review, repeat buyers, and exclusions."""
    orders = pd.DataFrame(
        [
            # Delivered order 1 for cust_u1 (split payment: voucher + credit_card, 2 reviews)
            {
                "order_id": "o1",
                "customer_id": "c1",
                "order_status": "delivered",
                "order_purchase_timestamp": "2018-01-10 10:00:00",
                "order_approved_at": "2018-01-10 11:00:00",
                "order_delivered_carrier_date": "2018-01-11 10:00:00",
                "order_delivered_customer_date": "2018-01-15 10:00:00",
                "order_estimated_delivery_date": "2018-01-25 00:00:00",
            },
            # Delivered order 2 for same unique customer cust_u1 in next month
            {
                "order_id": "o2",
                "customer_id": "c2",
                "order_status": "delivered",
                "order_purchase_timestamp": "2018-02-12 14:00:00",
                "order_approved_at": "2018-02-12 15:00:00",
                "order_delivered_carrier_date": "2018-02-13 10:00:00",
                "order_delivered_customer_date": "2018-02-18 10:00:00",
                "order_estimated_delivery_date": "2018-02-28 00:00:00",
            },
            # Canceled order (must be excluded from completed sales)
            {
                "order_id": "o3",
                "customer_id": "c3",
                "order_status": "canceled",
                "order_purchase_timestamp": "2018-02-15 09:00:00",
                "order_approved_at": None,
                "order_delivered_carrier_date": None,
                "order_delivered_customer_date": None,
                "order_estimated_delivery_date": "2018-03-01 00:00:00",
            },
            # Unavailable order (must be excluded from completed sales)
            {
                "order_id": "o4",
                "customer_id": "c4",
                "order_status": "unavailable",
                "order_purchase_timestamp": "2018-02-18 09:00:00",
                "order_approved_at": None,
                "order_delivered_carrier_date": None,
                "order_delivered_customer_date": None,
                "order_estimated_delivery_date": "2018-03-05 00:00:00",
            },
        ]
    )
    customers = pd.DataFrame(
        [
            {"customer_id": "c1", "customer_unique_id": "cust_u1", "customer_zip_code_prefix": 1000, "customer_city": "sao paulo", "customer_state": "sp"},
            {"customer_id": "c2", "customer_unique_id": "cust_u1", "customer_zip_code_prefix": 1000, "customer_city": "sao paulo", "customer_state": "sp"},
            {"customer_id": "c3", "customer_unique_id": "cust_u2", "customer_zip_code_prefix": 2000, "customer_city": "rio de janeiro", "customer_state": "rj"},
            {"customer_id": "c4", "customer_unique_id": "cust_u3", "customer_zip_code_prefix": 3000, "customer_city": "belo horizonte", "customer_state": "mg"},
        ]
    )
    order_items = pd.DataFrame(
        [
            {"order_id": "o1", "order_item_id": 1, "product_id": "p1", "seller_id": "s1", "shipping_limit_date": "2018-01-12 00:00:00", "price": 100.0, "freight_value": 20.0},
            {"order_id": "o2", "order_item_id": 1, "product_id": "p2", "seller_id": "s1", "shipping_limit_date": "2018-02-14 00:00:00", "price": 200.0, "freight_value": 30.0},
            {"order_id": "o3", "order_item_id": 1, "product_id": "p1", "seller_id": "s1", "shipping_limit_date": "2018-02-17 00:00:00", "price": 999.0, "freight_value": 50.0},
        ]
    )
    products = pd.DataFrame(
        [
            {"product_id": "p1", "product_category_name": "beleza_saude", "product_name_lenght": 30, "product_description_lenght": 200, "product_photos_qty": 2, "product_weight_g": 400, "product_length_cm": 20, "product_height_cm": 10, "product_width_cm": 15},
            {"product_id": "p2", "product_category_name": None, "product_name_lenght": 25, "product_description_lenght": 150, "product_photos_qty": 1, "product_weight_g": 600, "product_length_cm": 22, "product_height_cm": 12, "product_width_cm": 16},
        ]
    )
    payments = pd.DataFrame(
        [
            {"order_id": "o1", "payment_sequential": 1, "payment_type": "voucher", "payment_installments": 1, "payment_value": 40.0},
            {"order_id": "o1", "payment_sequential": 2, "payment_type": "credit_card", "payment_installments": 3, "payment_value": 80.0},
            {"order_id": "o2", "payment_sequential": 1, "payment_type": "boleto", "payment_installments": 1, "payment_value": 230.0},
            {"order_id": "o3", "payment_sequential": 1, "payment_type": "credit_card", "payment_installments": 2, "payment_value": 1049.0},
        ]
    )
    reviews = pd.DataFrame(
        [
            {"review_id": "r1", "order_id": "o1", "review_score": 5, "review_comment_title": None, "review_comment_message": None, "review_creation_date": "2018-01-16", "review_answer_timestamp": "2018-01-17"},
            {"review_id": "r2", "order_id": "o1", "review_score": 3, "review_comment_title": None, "review_comment_message": None, "review_creation_date": "2018-01-17", "review_answer_timestamp": "2018-01-18"},
            {"review_id": "r3", "order_id": "o2", "review_score": 5, "review_comment_title": None, "review_comment_message": None, "review_creation_date": "2018-02-19", "review_answer_timestamp": "2018-02-20"},
            {"review_id": "r4", "order_id": "o3", "review_score": 1, "review_comment_title": None, "review_comment_message": None, "review_creation_date": "2018-02-20", "review_answer_timestamp": "2018-02-21"},
        ]
    )
    sellers = pd.DataFrame(
        [{"seller_id": "s1", "seller_zip_code_prefix": 1000, "seller_city": "sao paulo", "seller_state": "sp"}]
    )
    translation = pd.DataFrame(
        [{"product_category_name": "beleza_saude", "product_category_name_english": "health_beauty"}]
    )

    return {
        "orders": orders,
        "customers": customers,
        "order_items": order_items,
        "products": products,
        "payments": payments,
        "reviews": reviews,
        "sellers": sellers,
        "category_translation": translation,
    }


class PipelineAndAnalyticsTests(unittest.TestCase):
    def test_preaggregation_and_status_exclusions(self) -> None:
        raw = _make_minimal_raw_tables()
        ds = build_analytical_dataset(raw, is_demo=False)

        # Must preserve 1 row per order despite o1 having 2 payments and 2 reviews
        self.assertEqual(len(ds.orders), 4)

        kpis = calculate_executive_kpis(ds.orders)
        # Only o1 (100) + o2 (200) = 300 item revenue; o3 (999 canceled) excluded!
        self.assertAlmostEqual(kpis["total_item_revenue"], 300.0, places=2)
        self.assertAlmostEqual(kpis["total_freight"], 50.0, places=2)
        self.assertAlmostEqual(kpis["total_order_value"], 350.0, places=2)
        self.assertEqual(kpis["delivered_orders"], 2)
        self.assertEqual(kpis["excluded_orders"], 2)
        self.assertAlmostEqual(kpis["aov"], 150.0, places=2)
        # Both o1 and o2 belong to cust_u1 -> 1 unique customer, 100% repeat rate
        self.assertEqual(kpis["unique_customers"], 1)
        self.assertEqual(kpis["repeat_customers"], 1)
        self.assertAlmostEqual(kpis["repeat_customer_rate"], 100.0, places=2)
        # Average review across o1 (mean(5,3)=4) and o2 (5) -> 4.5
        self.assertAlmostEqual(kpis["avg_review_score"], 4.5, places=2)
        # MoM growth Jan (100) -> Feb (200) = +100%
        self.assertAlmostEqual(kpis["latest_mom_growth_pct"], 100.0, places=2)

    def test_demo_dataset_full_analytics_suite(self) -> None:
        ds = generate_demo_dataset(seed=7, n_orders=1200)
        self.assertTrue(ds.is_demo)

        kpis = calculate_executive_kpis(ds.orders)
        self.assertGreater(kpis["delivered_orders"], 1000)
        self.assertGreater(kpis["total_item_revenue"], 0)
        self.assertGreater(kpis["repeat_customer_rate"], 0)

        monthly = calculate_monthly_sales(ds.orders)
        self.assertGreater(len(monthly), 10)

        states = calculate_state_performance(ds.orders)
        self.assertIn("SP", states["customer_state"].values)
        self.assertAlmostEqual(states["revenue_share_pct"].sum(), 100.0, places=2)

        payments = calculate_payment_analysis(ds.payments, ds.orders)
        self.assertAlmostEqual(payments["share_pct"].sum(), 100.0, places=2)

        categories = calculate_category_performance(ds.items, ds.orders)
        self.assertGreater(len(categories), 5)
        self.assertEqual(categories["rank"].iloc[0], 1)

        rfm, ref_date = calculate_rfm_segmentation(ds.orders)
        self.assertIsNotNone(ref_date)
        self.assertEqual(rfm["recency"].min(), 0)
        self.assertTrue(set(rfm["segment"].unique()).issubset(set(RFM_SEGMENT_ORDER)))
        seg_summary = summarize_rfm_segments(rfm)
        self.assertAlmostEqual(seg_summary["customer_share_pct"].sum(), 100.0, places=2)

        counts, rates = calculate_cohort_retention(ds.orders, max_months=6)
        self.assertFalse(counts.empty)
        self.assertTrue((rates[0] == 100.0).all())

        # Verify global filtering consistency
        sp_filtered = apply_global_filters(ds, states=["SP"])
        self.assertTrue((sp_filtered.orders["customer_state"] == "SP").all())
        self.assertTrue((sp_filtered.items["customer_state"] == "SP").all())

    def test_csv_roundtrip_and_zip_extraction(self) -> None:
        raw = _make_minimal_raw_tables()
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            zip_buf = io.BytesIO()
            with zipfile.ZipFile(zip_buf, "w") as zf:
                for key, fname in REQUIRED_FILES.items():
                    zf.writestr(f"nested/{fname}", raw[key].to_csv(index=False))

            raw_dir = tmp_path / "raw"
            extracted = extract_zip_to_raw_dir(zip_buf.getvalue(), raw_dir)
            self.assertEqual(len(extracted), len(REQUIRED_FILES))

            loaded = load_olist_from_directory(raw_dir)
            self.assertFalse(loaded.is_demo)
            self.assertEqual(len(loaded.orders), 4)

            proc_dir = tmp_path / "processed"
            written = save_processed_tables(loaded, proc_dir)
            self.assertEqual(len(written), 4)
            for p in written:
                self.assertTrue(p.is_file())

    def test_sql_logic_in_sqlite(self) -> None:
        raw = _make_minimal_raw_tables()
        with closing(sqlite3.connect(":memory:")) as conn:
            for key, table_name in REQUIRED_FILES.items():
                sql_table = table_name.replace(".csv", "")
                raw[key].to_sql(sql_table, conn, index=False, if_exists="replace")

            # Verify Query 4 logic (Repeat customer rate via CTE + CASE WHEN)
            q4 = """
            WITH customer_order_summary AS (
                SELECT
                    c.customer_unique_id,
                    COUNT(DISTINCT o.order_id) AS delivered_order_count,
                    ROUND(SUM(oi.price), 2) AS customer_lifetime_spend_brl
                FROM olist_orders_dataset AS o
                INNER JOIN olist_customers_dataset AS c ON o.customer_id = c.customer_id
                INNER JOIN olist_order_items_dataset AS oi ON o.order_id = oi.order_id
                WHERE o.order_status = 'delivered'
                GROUP BY c.customer_unique_id
            )
            SELECT
                COUNT(*) AS total_unique_customers,
                SUM(CASE WHEN delivered_order_count >= 2 THEN 1 ELSE 0 END) AS repeat_customers
            FROM customer_order_summary;
            """
            res = pd.read_sql_query(q4, conn)
            self.assertEqual(int(res.loc[0, "total_unique_customers"]), 1)
            self.assertEqual(int(res.loc[0, "repeat_customers"]), 1)

    def test_streamlit_app_all_modules_smoke(self) -> None:
        from streamlit.testing.v1 import AppTest

        app_path = str(Path(__file__).resolve().parent.parent / "app.py")
        at = AppTest.from_file(app_path, default_timeout=30)
        at.run()
        self.assertFalse(at.exception, f"Onboarding failed: {at.exception}")

        # Click "Launch Interactive Demo Mode"
        demo_btn = [b for b in at.button if "Demo Mode" in b.label][0]
        demo_btn.click().run()
        self.assertFalse(at.exception, f"Executive Dashboard failed: {at.exception}")

        # Step through the remaining 4 modules via sidebar radio
        for module_name in [
            "Sales Analytics",
            "Product Analytics",
            "Customer Intelligence",
            "Data Explorer",
        ]:
            at.sidebar.radio[0].set_value(module_name).run()
            self.assertFalse(at.exception, f"{module_name} failed: {at.exception}")


if __name__ == "__main__":
    unittest.main()
