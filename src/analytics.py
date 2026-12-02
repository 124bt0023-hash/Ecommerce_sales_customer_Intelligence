"""Business KPIs, product analytics, RFM customer segmentation, and cohort retention."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Optional, Tuple

import numpy as np
import pandas as pd

from src.data import COMPLETED_ORDER_STATUS, EXCLUDED_ORDER_STATUSES, OlistDataset

RFM_SEGMENT_ORDER = [
    "Champions",
    "Loyal Customers",
    "Potential Loyalists",
    "At Risk",
    "Hibernating",
]

RFM_SEGMENT_DESCRIPTIONS: Dict[str, str] = {
    "Champions": "Recent, frequent, high-spending customers",
    "Loyal Customers": "Frequent repeat purchasers across multiple orders",
    "Potential Loyalists": "Recent customers with strong growth potential",
    "At Risk": "Previously active or higher-value customers losing recency",
    "Hibernating": "Inactive customers with low purchase frequency",
}


@dataclass
class FilteredData:
    """Globally filtered views of the Olist analytical tables."""

    orders: pd.DataFrame
    items: pd.DataFrame
    payments: pd.DataFrame
    reviews: pd.DataFrame


def get_completed_orders(orders_df: pd.DataFrame) -> pd.DataFrame:
    """Return delivered orders only, excluding canceled and unavailable records."""
    if orders_df.empty:
        return orders_df.copy()
    mask = (
        ~orders_df["order_status"].isin(EXCLUDED_ORDER_STATUSES)
        & (orders_df["order_status"] == COMPLETED_ORDER_STATUS)
    )
    return orders_df.loc[mask].copy()


def apply_global_filters(
    dataset: OlistDataset,
    start_date: Optional[pd.Timestamp] = None,
    end_date: Optional[pd.Timestamp] = None,
    states: Optional[Iterable[str]] = None,
    categories: Optional[Iterable[str]] = None,
    payment_types: Optional[Iterable[str]] = None,
) -> FilteredData:
    """Apply consistent date, state, category, and payment filters across all tables."""
    orders = dataset.orders
    items = dataset.items
    payments = dataset.payments
    reviews = dataset.reviews

    order_mask = pd.Series(True, index=orders.index)

    if start_date is not None:
        order_mask &= orders["order_date"] >= pd.Timestamp(start_date).normalize()
    if end_date is not None:
        order_mask &= orders["order_date"] <= pd.Timestamp(end_date).normalize()

    state_list = list(states) if states else []
    if state_list:
        order_mask &= orders["customer_state"].isin(state_list)

    payment_list = list(payment_types) if payment_types else []
    if payment_list:
        matching_pay_orders = payments.loc[
            payments["payment_type"].isin(payment_list), "order_id"
        ].unique()
        order_mask &= orders["order_id"].isin(matching_pay_orders)

    category_list = list(categories) if categories else []
    if category_list:
        matching_cat_orders = items.loc[
            items["category_label"].isin(category_list), "order_id"
        ].unique()
        order_mask &= orders["order_id"].isin(matching_cat_orders)

    filtered_orders = orders.loc[order_mask].copy()
    valid_order_ids = filtered_orders["order_id"].unique()

    item_mask = items["order_id"].isin(valid_order_ids)
    if category_list:
        item_mask &= items["category_label"].isin(category_list)
    filtered_items = items.loc[item_mask].copy()

    pay_mask = payments["order_id"].isin(valid_order_ids)
    if payment_list:
        pay_mask &= payments["payment_type"].isin(payment_list)
    filtered_payments = payments.loc[pay_mask].copy()

    filtered_reviews = reviews.loc[reviews["order_id"].isin(valid_order_ids)].copy()

    return FilteredData(
        orders=filtered_orders,
        items=filtered_items,
        payments=filtered_payments,
        reviews=filtered_reviews,
    )


def calculate_monthly_sales(orders_df: pd.DataFrame) -> pd.DataFrame:
    """Calculate monthly item revenue, freight, order volume, AOV, and MoM growth."""
    completed = get_completed_orders(orders_df)
    if completed.empty:
        return pd.DataFrame(
            columns=[
                "order_year_month",
                "item_revenue",
                "freight_total",
                "order_total_value",
                "orders",
                "customers",
                "aov",
                "mom_revenue_growth_pct",
            ]
        )

    monthly = (
        completed.groupby("order_year_month", as_index=False)
        .agg(
            item_revenue=("item_revenue", "sum"),
            freight_total=("freight_total", "sum"),
            order_total_value=("order_total_value", "sum"),
            orders=("order_id", "nunique"),
            customers=("customer_unique_id", "nunique"),
        )
        .sort_values("order_year_month")
        .reset_index(drop=True)
    )
    monthly["aov"] = np.where(
        monthly["orders"] > 0, monthly["item_revenue"] / monthly["orders"], 0.0
    )
    monthly["mom_revenue_growth_pct"] = monthly["item_revenue"].pct_change() * 100.0
    return monthly


def calculate_executive_kpis(orders_df: pd.DataFrame) -> Dict[str, object]:
    """Compute core e-commerce KPIs from delivered orders (in BRL)."""
    completed = get_completed_orders(orders_df)
    total_all_orders = int(orders_df["order_id"].nunique()) if not orders_df.empty else 0
    excluded_orders = (
        int(orders_df.loc[orders_df["is_excluded_status"], "order_id"].nunique())
        if not orders_df.empty
        else 0
    )

    if completed.empty:
        return {
            "total_item_revenue": 0.0,
            "total_freight": 0.0,
            "total_order_value": 0.0,
            "delivered_orders": 0,
            "total_all_orders": total_all_orders,
            "excluded_orders": excluded_orders,
            "aov": 0.0,
            "aov_with_freight": 0.0,
            "unique_customers": 0,
            "repeat_customers": 0,
            "repeat_customer_rate": 0.0,
            "avg_review_score": 0.0,
            "avg_customer_lifetime_spend": 0.0,
            "avg_delivery_days": 0.0,
            "latest_mom_growth_pct": None,
            "latest_mom_month": None,
        }

    total_item_revenue = float(completed["item_revenue"].sum())
    total_freight = float(completed["freight_total"].sum())
    total_order_value = float(completed["order_total_value"].sum())
    delivered_orders = int(completed["order_id"].nunique())
    unique_customers = int(completed["customer_unique_id"].nunique())

    customer_order_counts = completed.groupby("customer_unique_id")["order_id"].nunique()
    repeat_customers = int((customer_order_counts >= 2).sum())
    repeat_rate = (repeat_customers / unique_customers * 100.0) if unique_customers > 0 else 0.0

    aov = total_item_revenue / delivered_orders if delivered_orders > 0 else 0.0
    aov_with_freight = total_order_value / delivered_orders if delivered_orders > 0 else 0.0
    avg_ltv = total_item_revenue / unique_customers if unique_customers > 0 else 0.0

    avg_review = float(completed["review_score"].dropna().mean()) if completed["review_score"].notna().any() else 0.0
    valid_delivery = completed["delivery_days"].dropna()
    avg_delivery_days = float(valid_delivery.mean()) if not valid_delivery.empty else 0.0

    monthly = calculate_monthly_sales(completed)
    latest_mom_growth = None
    latest_mom_month = None
    if len(monthly) >= 2:
        valid_mom = monthly.dropna(subset=["mom_revenue_growth_pct"])
        if not valid_mom.empty:
            latest_mom_growth = float(valid_mom.iloc[-1]["mom_revenue_growth_pct"])
            latest_mom_month = str(valid_mom.iloc[-1]["order_year_month"])

    return {
        "total_item_revenue": total_item_revenue,
        "total_freight": total_freight,
        "total_order_value": total_order_value,
        "delivered_orders": delivered_orders,
        "total_all_orders": total_all_orders,
        "excluded_orders": excluded_orders,
        "aov": aov,
        "aov_with_freight": aov_with_freight,
        "unique_customers": unique_customers,
        "repeat_customers": repeat_customers,
        "repeat_customer_rate": repeat_rate,
        "avg_review_score": avg_review,
        "avg_customer_lifetime_spend": avg_ltv,
        "avg_delivery_days": avg_delivery_days,
        "latest_mom_growth_pct": latest_mom_growth,
        "latest_mom_month": latest_mom_month,
    }


def calculate_state_performance(orders_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate completed sales, orders, customers, AOV, and freight by Brazilian state."""
    completed = get_completed_orders(orders_df)
    if completed.empty:
        return pd.DataFrame(
            columns=[
                "customer_state",
                "customer_state_name",
                "item_revenue",
                "freight_total",
                "order_total_value",
                "orders",
                "customers",
                "aov",
                "avg_freight",
                "avg_review_score",
                "revenue_share_pct",
            ]
        )

    state_df = (
        completed.groupby(["customer_state", "customer_state_name"], as_index=False)
        .agg(
            item_revenue=("item_revenue", "sum"),
            freight_total=("freight_total", "sum"),
            order_total_value=("order_total_value", "sum"),
            orders=("order_id", "nunique"),
            customers=("customer_unique_id", "nunique"),
            avg_review_score=("review_score", "mean"),
        )
        .sort_values("item_revenue", ascending=False)
        .reset_index(drop=True)
    )
    total_rev = state_df["item_revenue"].sum()
    state_df["aov"] = np.where(
        state_df["orders"] > 0, state_df["item_revenue"] / state_df["orders"], 0.0
    )
    state_df["avg_freight"] = np.where(
        state_df["orders"] > 0, state_df["freight_total"] / state_df["orders"], 0.0
    )
    state_df["revenue_share_pct"] = (
        state_df["item_revenue"] / total_rev * 100.0 if total_rev > 0 else 0.0
    )
    return state_df


def calculate_payment_analysis(
    payments_df: pd.DataFrame,
    orders_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Analyze payment methods for completed orders."""
    if payments_df.empty:
        return pd.DataFrame(
            columns=[
                "payment_type",
                "payment_label",
                "payment_records",
                "unique_orders",
                "total_payment_value",
                "avg_payment_value",
                "avg_installments",
                "share_pct",
            ]
        )

    if orders_df is not None:
        completed_ids = get_completed_orders(orders_df)["order_id"].unique()
        pay_completed = payments_df.loc[payments_df["order_id"].isin(completed_ids)].copy()
    else:
        pay_completed = payments_df.loc[payments_df["is_completed"]].copy()

    if pay_completed.empty:
        return pd.DataFrame(
            columns=[
                "payment_type",
                "payment_label",
                "payment_records",
                "unique_orders",
                "total_payment_value",
                "avg_payment_value",
                "avg_installments",
                "share_pct",
            ]
        )

    summary = (
        pay_completed.groupby("payment_type", as_index=False)
        .agg(
            payment_records=("payment_sequential", "count"),
            unique_orders=("order_id", "nunique"),
            total_payment_value=("payment_value", "sum"),
            avg_payment_value=("payment_value", "mean"),
            avg_installments=("payment_installments", "mean"),
        )
        .sort_values("total_payment_value", ascending=False)
        .reset_index(drop=True)
    )
    total_val = summary["total_payment_value"].sum()
    summary["share_pct"] = (
        summary["total_payment_value"] / total_val * 100.0 if total_val > 0 else 0.0
    )
    summary["payment_label"] = summary["payment_type"].str.replace("_", " ").str.title()
    return summary


def calculate_category_performance(
    items_df: pd.DataFrame,
    orders_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Rank product categories by item revenue, units sold, freight ratio, and reviews."""
    completed_items = items_df.loc[items_df["is_completed"]].copy()
    if completed_items.empty:
        return pd.DataFrame(
            columns=[
                "rank",
                "category_label",
                "product_category_name_english",
                "item_revenue",
                "freight_total",
                "total_value",
                "units_sold",
                "orders",
                "avg_price",
                "avg_freight",
                "freight_pct_of_price",
                "avg_review_score",
                "revenue_share_pct",
            ]
        )

    if orders_df is not None and "review_score" in orders_df.columns:
        order_reviews = orders_df[["order_id", "review_score"]].drop_duplicates("order_id")
        completed_items = completed_items.merge(order_reviews, on="order_id", how="left")
    elif "review_score" not in completed_items.columns:
        completed_items["review_score"] = np.nan

    cat_df = (
        completed_items.groupby(
            ["category_label", "product_category_name_english"], as_index=False
        )
        .agg(
            item_revenue=("price", "sum"),
            freight_total=("freight_value", "sum"),
            total_value=("item_total_value", "sum"),
            units_sold=("order_item_id", "count"),
            orders=("order_id", "nunique"),
            avg_price=("price", "mean"),
            avg_freight=("freight_value", "mean"),
            avg_review_score=("review_score", "mean"),
        )
        .sort_values("item_revenue", ascending=False)
        .reset_index(drop=True)
    )
    total_rev = cat_df["item_revenue"].sum()
    cat_df["freight_pct_of_price"] = np.where(
        cat_df["item_revenue"] > 0,
        cat_df["freight_total"] / cat_df["item_revenue"] * 100.0,
        0.0,
    )
    cat_df["revenue_share_pct"] = (
        cat_df["item_revenue"] / total_rev * 100.0 if total_rev > 0 else 0.0
    )
    cat_df.insert(0, "rank", np.arange(1, len(cat_df) + 1))
    return cat_df


def calculate_top_products(items_df: pd.DataFrame, top_n: int = 20) -> pd.DataFrame:
    """Return top-N revenue-generating individual products for completed orders."""
    completed_items = items_df.loc[items_df["is_completed"]].copy()
    if completed_items.empty:
        return pd.DataFrame(
            columns=[
                "product_id",
                "category_label",
                "item_revenue",
                "freight_total",
                "units_sold",
                "orders",
                "avg_price",
                "avg_freight",
                "freight_pct_of_price",
            ]
        )

    prod_df = (
        completed_items.groupby(["product_id", "category_label"], as_index=False)
        .agg(
            item_revenue=("price", "sum"),
            freight_total=("freight_value", "sum"),
            units_sold=("order_item_id", "count"),
            orders=("order_id", "nunique"),
            avg_price=("price", "mean"),
            avg_freight=("freight_value", "mean"),
        )
        .sort_values("item_revenue", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )
    prod_df["freight_pct_of_price"] = np.where(
        prod_df["item_revenue"] > 0,
        prod_df["freight_total"] / prod_df["item_revenue"] * 100.0,
        0.0,
    )
    return prod_df


def _quantile_score(series: pd.Series, ascending: bool = True, q: int = 5) -> pd.Series:
    """Compute 1..q scores safely even when duplicate values exist in small samples."""
    if series.empty:
        return pd.Series(dtype=int)
    ranked = series.rank(method="first", ascending=ascending)
    try:
        bins = pd.qcut(ranked, q=q, labels=range(1, q + 1))
        return bins.astype(int)
    except ValueError:
        return pd.Series(3, index=series.index, dtype=int)


def _assign_rfm_segment(row: pd.Series) -> str:
    r = int(row["r_score"])
    f = int(row["f_score"])
    m = int(row["m_score"])

    if r >= 4 and f >= 3 and m >= 3:
        return "Champions"
    if f >= 3:
        return "Loyal Customers"
    if r >= 4:
        return "Potential Loyalists"
    if (r == 2 and m >= 2) or (r == 3):
        return "At Risk"
    return "Hibernating"


def calculate_rfm_segmentation(
    orders_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, Optional[pd.Timestamp]]:
    """Calculate customer-level RFM metrics, 1-5 scores, and business segments.

    Recency is measured in days relative to the latest delivered purchase
    timestamp in the historical dataset (not the current wall-clock date).
    """
    completed = get_completed_orders(orders_df)
    if completed.empty:
        empty = pd.DataFrame(
            columns=[
                "customer_unique_id",
                "customer_state",
                "first_purchase",
                "last_purchase",
                "recency",
                "frequency",
                "monetary",
                "total_order_value",
                "r_score",
                "f_score",
                "m_score",
                "rfm_score",
                "rfm_total",
                "segment",
            ]
        )
        return empty, None

    reference_date = completed["order_purchase_timestamp"].max()

    rfm = (
        completed.sort_values("order_purchase_timestamp")
        .groupby("customer_unique_id", as_index=False)
        .agg(
            customer_state=("customer_state", "last"),
            first_purchase=("order_purchase_timestamp", "min"),
            last_purchase=("order_purchase_timestamp", "max"),
            frequency=("order_id", "nunique"),
            monetary=("item_revenue", "sum"),
            total_order_value=("order_total_value", "sum"),
        )
    )
    rfm["recency"] = (reference_date - rfm["last_purchase"]).dt.days.clip(lower=0)

    # Lower recency (more recent) gets higher score (5)
    rfm["r_score"] = _quantile_score(rfm["recency"], ascending=False, q=5)
    # Explicit frequency tiers avoid arbitrary tie-breaking across single-order Olist buyers
    rfm["f_score"] = np.select(
        [
            rfm["frequency"] >= 4,
            rfm["frequency"] == 3,
            rfm["frequency"] == 2,
        ],
        [5, 4, 3],
        default=1,
    )
    rfm["m_score"] = _quantile_score(rfm["monetary"], ascending=True, q=5)

    rfm["rfm_score"] = (
        rfm["r_score"].astype(str)
        + "-"
        + rfm["f_score"].astype(str)
        + "-"
        + rfm["m_score"].astype(str)
    )
    rfm["rfm_total"] = rfm["r_score"] + rfm["f_score"] + rfm["m_score"]
    rfm["segment"] = rfm.apply(_assign_rfm_segment, axis=1)
    return rfm, reference_date


def summarize_rfm_segments(rfm_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize customer count, revenue share, and averages per RFM segment."""
    if rfm_df.empty:
        return pd.DataFrame(
            columns=[
                "segment",
                "description",
                "customers",
                "customer_share_pct",
                "total_monetary",
                "revenue_share_pct",
                "avg_monetary",
                "avg_recency_days",
                "avg_frequency",
            ]
        )

    summary = (
        rfm_df.groupby("segment", as_index=False)
        .agg(
            customers=("customer_unique_id", "count"),
            total_monetary=("monetary", "sum"),
            avg_monetary=("monetary", "mean"),
            avg_recency_days=("recency", "mean"),
            avg_frequency=("frequency", "mean"),
        )
    )
    total_cust = summary["customers"].sum()
    total_rev = summary["total_monetary"].sum()
    summary["customer_share_pct"] = (
        summary["customers"] / total_cust * 100.0 if total_cust > 0 else 0.0
    )
    summary["revenue_share_pct"] = (
        summary["total_monetary"] / total_rev * 100.0 if total_rev > 0 else 0.0
    )
    summary["description"] = summary["segment"].map(RFM_SEGMENT_DESCRIPTIONS).fillna("")
    summary["segment"] = pd.Categorical(
        summary["segment"], categories=RFM_SEGMENT_ORDER, ordered=True
    )
    return summary.sort_values("segment").reset_index(drop=True)


def calculate_cohort_retention(
    orders_df: pd.DataFrame,
    max_months: int = 12,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compute monthly customer cohort retention counts and percentage rates."""
    completed = get_completed_orders(orders_df)
    if completed.empty:
        return pd.DataFrame(), pd.DataFrame()

    df = completed[["customer_unique_id", "order_purchase_timestamp"]].copy()
    df["order_month"] = df["order_purchase_timestamp"].dt.to_period("M")
    df["cohort_month"] = df.groupby("customer_unique_id")["order_month"].transform("min")

    df["cohort_index"] = (
        (df["order_month"].dt.year - df["cohort_month"].dt.year) * 12
        + (df["order_month"].dt.month - df["cohort_month"].dt.month)
    )
    df = df.loc[df["cohort_index"] <= max_months]

    cohort_counts = (
        df.groupby(["cohort_month", "cohort_index"])["customer_unique_id"]
        .nunique()
        .unstack(fill_value=0)
        .sort_index()
    )
    cohort_counts.index = cohort_counts.index.astype(str)

    if cohort_counts.empty or 0 not in cohort_counts.columns:
        return pd.DataFrame(), pd.DataFrame()

    cohort_sizes = cohort_counts[0].replace(0, np.nan)
    retention_rates = cohort_counts.divide(cohort_sizes, axis=0) * 100.0
    return cohort_counts, retention_rates.round(2)
