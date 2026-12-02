"""Streamlit application for E-Commerce Sales & Customer Intelligence Platform."""

from __future__ import annotations

import os
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.analytics import (
    RFM_SEGMENT_DESCRIPTIONS,
    RFM_SEGMENT_ORDER,
    apply_global_filters,
    calculate_category_performance,
    calculate_cohort_retention,
    calculate_executive_kpis,
    calculate_monthly_sales,
    calculate_payment_analysis,
    calculate_rfm_segmentation,
    calculate_state_performance,
    calculate_top_products,
    get_completed_orders,
    summarize_rfm_segments,
)
from src.data import (
    DEFAULT_PROCESSED_DIR,
    DEFAULT_RAW_DIR,
    REQUIRED_FILES,
    OlistDataset,
    check_raw_files,
    download_raw_files_from_base_url,
    extract_zip_to_raw_dir,
    generate_demo_dataset,
    get_env_data_base_url,
    load_olist_from_directory,
    save_processed_tables,
)

st.set_page_config(
    page_title="E-Commerce Sales & Customer Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2rem;
    }
    div[data-testid="stMetric"] {
        background-color: #111827;
        border: 1px solid #1F2937;
        border-radius: 10px;
        padding: 0.85rem 1rem;
    }
    .section-subtitle {
        color: #94A3B8;
        font-size: 0.92rem;
        margin-top: -0.5rem;
        margin-bottom: 1rem;
    }
    .currency-pill {
        display: inline-block;
        background-color: #0C4A6E;
        color: #E0F2FE;
        border: 1px solid #0284C7;
        border-radius: 999px;
        padding: 0.2rem 0.7rem;
        font-size: 0.78rem;
        font-weight: 600;
        margin-bottom: 0.5rem;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

SEGMENT_COLORS: Dict[str, str] = {
    "Champions": "#10B981",
    "Loyal Customers": "#0EA5E9",
    "Potential Loyalists": "#8B5CF6",
    "At Risk": "#F59E0B",
    "Hibernating": "#EF4444",
}


def format_brl(value: float, decimals: int = 2) -> str:
    """Format a numeric amount in Brazilian Real (BRL)."""
    return f"R$ {value:,.{decimals}f}"


def style_plotly_fig(fig: go.Figure, height: int = 380) -> go.Figure:
    """Apply consistent dark-theme chart styling."""
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(17,24,39,0.55)",
        height=height,
        margin=dict(l=16, r=16, t=44, b=16),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        font=dict(color="#E2E8F0"),
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="rgba(148,163,184,0.15)")
    return fig


def _get_configured_data_url() -> Optional[str]:
    try:
        secret_url = st.secrets.get("DATA_BASE_URL", "")
        if secret_url:
            return str(secret_url).strip()
    except Exception:
        pass
    return get_env_data_base_url()


@st.cache_data(show_spinner="Loading and joining Olist e-commerce tables...")
def load_real_dataset_cached(raw_dir_str: str) -> OlistDataset:
    return load_olist_from_directory(DEFAULT_RAW_DIR if not raw_dir_str else DEFAULT_RAW_DIR.__class__(raw_dir_str))


@st.cache_data(show_spinner="Generating synthetic Olist-schema demo dataset...")
def load_demo_dataset_cached(seed: int = 42, n_orders: int = 3200) -> OlistDataset:
    return generate_demo_dataset(seed=seed, n_orders=n_orders)


def render_dataset_onboarding(missing_files: List[str]) -> Optional[OlistDataset]:
    """Render setup instructions, remote download, ZIP upload, or demo mode toggle."""
    st.title("E-Commerce Sales & Customer Intelligence Platform")
    st.markdown(
        '<span class="currency-pill">Currency: Brazilian Real (BRL / R$) · Olist Schema</span>',
        unsafe_allow_html=True,
    )
    st.warning(
        "Olist raw CSV files were not found in `data/raw/`. "
        "Add the Kaggle dataset locally, upload the Kaggle ZIP below, or launch Demo Mode."
    )

    configured_url = _get_configured_data_url()
    if configured_url:
        if st.button("Download Dataset from Configured DATA_BASE_URL", type="primary"):
            with st.spinner("Downloading Olist CSV files..."):
                download_raw_files_from_base_url(configured_url, DEFAULT_RAW_DIR)
            st.cache_data.clear()
            st.rerun()

    col_left, col_right = st.columns([1.3, 1.0])
    with col_left:
        st.subheader("Option 1: Load Real Olist Dataset")
        st.markdown(
            "1. Download the **Brazilian E-Commerce Public Dataset by Olist** from Kaggle.\n"
            "2. Place the 8 required CSV files inside `data/raw/`, **or** upload the Kaggle ZIP below."
        )
        uploaded_zip = st.file_uploader(
            "Upload Olist Kaggle ZIP archive (optional)",
            type=["zip"],
            help="Extracts the 8 required Olist CSV files directly into data/raw/.",
        )
        if uploaded_zip is not None:
            extracted = extract_zip_to_raw_dir(uploaded_zip.getvalue(), DEFAULT_RAW_DIR)
            if extracted:
                st.success(f"Extracted {len(extracted)} file(s): {', '.join(extracted)}")
                st.cache_data.clear()
                st.rerun()
            else:
                st.error("No matching Olist CSV files were found inside the uploaded ZIP.")

        with st.expander("Missing CSV files in data/raw/"):
            for fname in missing_files:
                st.code(fname, language="text")

    with col_right:
        st.subheader("Option 2: Preview with Demo Dataset")
        st.markdown(
            "Explore all 5 analytical modules immediately using a synthetic "
            "Olist-schema dataset (3,200 Brazilian e-commerce orders, BRL pricing, "
            "repeat customers, multi-payment splits, and review scores)."
        )
        if st.button("Launch Interactive Demo Mode", type="primary", width="stretch"):
            st.session_state["use_demo_mode"] = True
            st.rerun()

    return None


def resolve_dataset() -> Optional[OlistDataset]:
    """Load real dataset if available, otherwise handle remote fetch or Demo Mode."""
    raw_ready, missing = check_raw_files(DEFAULT_RAW_DIR)

    if raw_ready:
        use_demo_override = st.sidebar.toggle(
            "Preview Demo Mode instead of local CSVs",
            value=False,
            key="demo_override_toggle",
        )
        if use_demo_override:
            return load_demo_dataset_cached()
        return load_real_dataset_cached(str(DEFAULT_RAW_DIR))

    configured_url = _get_configured_data_url()
    if configured_url and st.session_state.get("auto_fetch_attempted") is not True:
        st.session_state["auto_fetch_attempted"] = True
        try:
            with st.spinner("Fetching Olist dataset from DATA_BASE_URL..."):
                download_raw_files_from_base_url(configured_url, DEFAULT_RAW_DIR)
            st.cache_data.clear()
            return load_real_dataset_cached(str(DEFAULT_RAW_DIR))
        except Exception as exc:
            st.sidebar.error(f"Remote dataset fetch failed: {exc}")

    if st.session_state.get("use_demo_mode", False):
        return load_demo_dataset_cached()

    render_dataset_onboarding(missing)
    return None


def render_sidebar_controls(dataset: OlistDataset) -> tuple[str, dict]:
    """Render navigation menu and global filters in the sidebar."""
    st.sidebar.title("Navigation")
    module = st.sidebar.radio(
        "Select Module",
        [
            "Executive Dashboard",
            "Sales Analytics",
            "Product Analytics",
            "Customer Intelligence",
            "Data Explorer",
        ],
        label_visibility="collapsed",
    )

    st.sidebar.divider()
    if dataset.is_demo:
        st.sidebar.info("Mode: **Demo Dataset** (Synthetic Olist Schema)")
        if st.sidebar.button("Exit Demo Mode", width="stretch"):
            st.session_state["use_demo_mode"] = False
            st.rerun()
    else:
        st.sidebar.success("Mode: **Olist Production CSVs**")
        if st.sidebar.button("Export Cleaned CSVs to data/processed/", width="stretch"):
            written = save_processed_tables(dataset, DEFAULT_PROCESSED_DIR)
            st.sidebar.success(f"Saved {len(written)} processed files.")

    st.sidebar.divider()
    st.sidebar.subheader("Global Filters")

    min_dt = dataset.orders["order_date"].min().date()
    max_dt = dataset.orders["order_date"].max().date()
    date_range = st.sidebar.date_input(
        "Purchase Date Range",
        value=(min_dt, max_dt),
        min_value=min_dt,
        max_value=max_dt,
    )
    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_date, end_date = date_range
    else:
        start_date, end_date = min_dt, max_dt

    all_states = sorted(dataset.orders["customer_state"].dropna().unique().tolist())
    selected_states = st.sidebar.multiselect("Brazilian State", options=all_states, default=[])

    all_categories = sorted(dataset.items["category_label"].dropna().unique().tolist())
    selected_categories = st.sidebar.multiselect(
        "Product Category", options=all_categories, default=[]
    )

    all_payments = sorted(dataset.payments["payment_type"].dropna().unique().tolist())
    selected_payments = st.sidebar.multiselect(
        "Payment Method", options=all_payments, default=[]
    )

    st.sidebar.caption(
        "Completed sales KPIs & RFM exclude `canceled` and `unavailable` orders "
        "and evaluate `delivered` orders in **BRL (R$)**."
    )

    filters = {
        "start_date": pd.Timestamp(start_date),
        "end_date": pd.Timestamp(end_date),
        "states": selected_states,
        "categories": selected_categories,
        "payment_types": selected_payments,
    }
    return module, filters


def render_header(title: str, subtitle: str, is_demo: bool) -> None:
    badge = " · DEMO MODE (Synthetic Olist-Schema Data)" if is_demo else ""
    st.markdown(
        f'<span class="currency-pill">Currency: BRL (R$){badge}</span>',
        unsafe_allow_html=True,
    )
    st.title(title)
    st.markdown(f'<p class="section-subtitle">{subtitle}</p>', unsafe_allow_html=True)


def render_executive_dashboard(filtered, is_demo: bool) -> None:
    render_header(
        "Executive Dashboard",
        "High-level business performance across completed (delivered) orders, revenue, customers, and regional demand.",
        is_demo,
    )

    kpis = calculate_executive_kpis(filtered.orders)
    if kpis["delivered_orders"] == 0:
        st.info("No delivered orders match the selected filters.")
        return

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric(
        "Total Item Revenue",
        format_brl(kpis["total_item_revenue"]),
        help="Sum of item prices across delivered orders (excludes freight, canceled, and unavailable orders).",
    )
    c2.metric(
        "Delivered Orders",
        f"{kpis['delivered_orders']:,}",
        delta=f"-{kpis['excluded_orders']:,} canceled/unavail." if kpis["excluded_orders"] else None,
        delta_color="off",
    )
    c3.metric(
        "Average Order Value",
        format_brl(kpis["aov"]),
        help="Total Item Revenue / Delivered Orders.",
    )
    c4.metric(
        "Unique Customers",
        f"{kpis['unique_customers']:,}",
        help="Distinct customer_unique_id across delivered orders.",
    )
    c5.metric(
        "Repeat Customer Rate",
        f"{kpis['repeat_customer_rate']:.2f}%",
        delta=f"{kpis['repeat_customers']:,} repeat buyers",
        delta_color="off",
    )

    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Freight Charges", format_brl(kpis["total_freight"]))
    s2.metric("Total Order Value (Item + Freight)", format_brl(kpis["total_order_value"]))
    s3.metric("Average Review Score", f"{kpis['avg_review_score']:.2f} / 5.00")
    mom_val = kpis["latest_mom_growth_pct"]
    s4.metric(
        f"MoM Revenue Growth ({kpis['latest_mom_month'] or 'N/A'})",
        f"{mom_val:+.2f}%" if mom_val is not None else "N/A",
    )

    monthly = calculate_monthly_sales(filtered.orders)
    payments_summary = calculate_payment_analysis(filtered.payments, filtered.orders)
    category_summary = calculate_category_performance(filtered.items, filtered.orders)
    state_summary = calculate_state_performance(filtered.orders)

    col_a, col_b = st.columns([1.65, 1.0])
    with col_a:
        fig_rev = px.area(
            monthly,
            x="order_year_month",
            y="item_revenue",
            title="Monthly Item Revenue Trend (BRL)",
            labels={"order_year_month": "Month", "item_revenue": "Item Revenue (BRL)"},
            markers=True,
            color_discrete_sequence=["#0EA5E9"],
        )
        fig_rev.update_traces(hovertemplate="Month: %{x}<br>Revenue: R$ %{y:,.2f}<extra></extra>")
        st.plotly_chart(style_plotly_fig(fig_rev, height=370), width="stretch")

    with col_b:
        fig_pay = px.pie(
            payments_summary,
            names="payment_label",
            values="total_payment_value",
            hole=0.52,
            title="Payment Method Share (BRL)",
            color_discrete_sequence=px.colors.qualitative.Set2,
        )
        fig_pay.update_traces(
            textposition="inside",
            textinfo="percent+label",
            hovertemplate="%{label}<br>R$ %{value:,.2f} (%{percent})<extra></extra>",
        )
        st.plotly_chart(style_plotly_fig(fig_pay, height=370), width="stretch")

    col_c, col_d = st.columns(2)
    with col_c:
        top_cats = category_summary.head(10).sort_values("item_revenue", ascending=True)
        fig_cat = px.bar(
            top_cats,
            x="item_revenue",
            y="category_label",
            orientation="h",
            title="Top 10 Product Categories by Item Revenue (BRL)",
            labels={"item_revenue": "Item Revenue (BRL)", "category_label": ""},
            color="item_revenue",
            color_continuous_scale="Blues",
        )
        fig_cat.update_layout(coloraxis_showscale=False)
        fig_cat.update_traces(hovertemplate="%{y}<br>Revenue: R$ %{x:,.2f}<extra></extra>")
        st.plotly_chart(style_plotly_fig(fig_cat, height=390), width="stretch")

    with col_d:
        top_states = state_summary.head(10).sort_values("item_revenue", ascending=True)
        fig_state = px.bar(
            top_states,
            x="item_revenue",
            y="customer_state",
            orientation="h",
            title="Top 10 Brazilian States by Item Revenue (BRL)",
            labels={"item_revenue": "Item Revenue (BRL)", "customer_state": "State"},
            text="revenue_share_pct",
            color="item_revenue",
            color_continuous_scale="Teal",
        )
        fig_state.update_layout(coloraxis_showscale=False)
        fig_state.update_traces(
            texttemplate="%{text:.1f}%",
            textposition="outside",
            hovertemplate="State: %{y}<br>Revenue: R$ %{x:,.2f}<extra></extra>",
        )
        st.plotly_chart(style_plotly_fig(fig_state, height=390), width="stretch")


def render_sales_analytics(filtered, is_demo: bool) -> None:
    render_header(
        "Sales Analytics",
        "Monthly revenue & order dynamics, Brazilian state distribution, payment method behavior, and order-level export.",
        is_demo,
    )

    monthly = calculate_monthly_sales(filtered.orders)
    if monthly.empty:
        st.info("No delivered orders match the selected filters.")
        return

    state_df = calculate_state_performance(filtered.orders)
    payment_df = calculate_payment_analysis(filtered.payments, filtered.orders)

    c1, c2 = st.columns(2)
    with c1:
        fig_mrev = go.Figure()
        fig_mrev.add_trace(
            go.Bar(
                x=monthly["order_year_month"],
                y=monthly["item_revenue"],
                name="Item Revenue (BRL)",
                marker_color="#0EA5E9",
                hovertemplate="Month: %{x}<br>Item Revenue: R$ %{y:,.2f}<extra></extra>",
            )
        )
        fig_mrev.add_trace(
            go.Bar(
                x=monthly["order_year_month"],
                y=monthly["freight_total"],
                name="Freight Charges (BRL)",
                marker_color="#38BDF8",
                opacity=0.65,
                hovertemplate="Month: %{x}<br>Freight: R$ %{y:,.2f}<extra></extra>",
            )
        )
        fig_mrev.update_layout(barmode="stack", title="Monthly Item Revenue vs Freight Charges (BRL)")
        st.plotly_chart(style_plotly_fig(fig_mrev, height=380), width="stretch")

    with c2:
        fig_mord = go.Figure()
        fig_mord.add_trace(
            go.Scatter(
                x=monthly["order_year_month"],
                y=monthly["orders"],
                name="Delivered Orders",
                mode="lines+markers",
                line=dict(color="#10B981", width=3),
            )
        )
        fig_mord.add_trace(
            go.Bar(
                x=monthly["order_year_month"],
                y=monthly["mom_revenue_growth_pct"],
                name="MoM Revenue Growth (%)",
                yaxis="y2",
                marker_color=np.where(
                    monthly["mom_revenue_growth_pct"].fillna(0) >= 0, "#22C55E", "#EF4444"
                ),
                opacity=0.45,
            )
        )
        fig_mord.update_layout(
            title="Monthly Order Volume & MoM Revenue Growth (%)",
            yaxis=dict(title="Delivered Orders"),
            yaxis2=dict(title="MoM Growth (%)", overlaying="y", side="right", showgrid=False),
        )
        st.plotly_chart(style_plotly_fig(fig_mord, height=380), width="stretch")

    st.subheader("Revenue & AOV by Brazilian State")
    col_s1, col_s2 = st.columns([1.15, 1.0])
    with col_s1:
        fig_st = px.bar(
            state_df.head(15),
            x="customer_state",
            y="item_revenue",
            color="aov",
            color_continuous_scale="Viridis",
            title="Top 15 States: Item Revenue (Colored by AOV in BRL)",
            labels={
                "customer_state": "State",
                "item_revenue": "Item Revenue (BRL)",
                "aov": "AOV (BRL)",
            },
        )
        st.plotly_chart(style_plotly_fig(fig_st, height=370), width="stretch")

    with col_s2:
        display_state = state_df.rename(
            columns={
                "customer_state": "State",
                "customer_state_name": "State Name",
                "orders": "Orders",
                "customers": "Customers",
                "item_revenue": "Item Revenue (BRL)",
                "freight_total": "Freight (BRL)",
                "aov": "AOV (BRL)",
                "avg_freight": "Avg Freight (BRL)",
                "revenue_share_pct": "Share (%)",
            }
        )[
            [
                "State",
                "State Name",
                "Orders",
                "Customers",
                "Item Revenue (BRL)",
                "AOV (BRL)",
                "Avg Freight (BRL)",
                "Share (%)",
            ]
        ]
        st.dataframe(
            display_state.style.format(
                {
                    "Orders": "{:,}",
                    "Customers": "{:,}",
                    "Item Revenue (BRL)": "R$ {:,.2f}",
                    "AOV (BRL)": "R$ {:,.2f}",
                    "Avg Freight (BRL)": "R$ {:,.2f}",
                    "Share (%)": "{:.2f}%",
                }
            ),
            width="stretch",
            height=370,
            hide_index=True,
        )

    st.subheader("Payment Method Analysis")
    col_p1, col_p2 = st.columns([1.0, 1.15])
    with col_p1:
        fig_pm = px.bar(
            payment_df,
            x="payment_label",
            y="total_payment_value",
            color="avg_installments",
            color_continuous_scale="Blues",
            title="Total Payment Value & Avg Installments by Method",
            labels={
                "payment_label": "Payment Method",
                "total_payment_value": "Payment Value (BRL)",
                "avg_installments": "Avg Installments",
            },
        )
        st.plotly_chart(style_plotly_fig(fig_pm, height=340), width="stretch")

    with col_p2:
        display_pay = payment_df.rename(
            columns={
                "payment_label": "Payment Method",
                "unique_orders": "Orders",
                "payment_records": "Transactions",
                "total_payment_value": "Total Value (BRL)",
                "avg_payment_value": "Avg Payment (BRL)",
                "avg_installments": "Avg Installments",
                "share_pct": "Share (%)",
            }
        )[
            [
                "Payment Method",
                "Orders",
                "Transactions",
                "Total Value (BRL)",
                "Avg Payment (BRL)",
                "Avg Installments",
                "Share (%)",
            ]
        ]
        st.dataframe(
            display_pay.style.format(
                {
                    "Orders": "{:,}",
                    "Transactions": "{:,}",
                    "Total Value (BRL)": "R$ {:,.2f}",
                    "Avg Payment (BRL)": "R$ {:,.2f}",
                    "Avg Installments": "{:.2f}",
                    "Share (%)": "{:.2f}%",
                }
            ),
            width="stretch",
            height=340,
            hide_index=True,
        )

    st.subheader("Export Filtered Completed Orders")
    completed_orders = get_completed_orders(filtered.orders)
    export_cols = [
        "order_id",
        "order_status",
        "order_purchase_timestamp",
        "customer_unique_id",
        "customer_city",
        "customer_state",
        "primary_category",
        "primary_payment_type",
        "item_count",
        "item_revenue",
        "freight_total",
        "order_total_value",
        "payment_total",
        "review_score",
    ]
    csv_bytes = completed_orders[export_cols].to_csv(index=False).encode("utf-8")
    st.download_button(
        label=f"Download {len(completed_orders):,} Delivered Orders (CSV)",
        data=csv_bytes,
        file_name="olist_filtered_delivered_orders.csv",
        mime="text/csv",
    )


def render_product_analytics(filtered, is_demo: bool) -> None:
    render_header(
        "Product Analytics",
        "Category performance ranking, units sold, top revenue-generating products, and freight vs item price economics.",
        is_demo,
    )

    cat_df = calculate_category_performance(filtered.items, filtered.orders)
    if cat_df.empty:
        st.info("No completed product items match the selected filters.")
        return

    top_products = calculate_top_products(filtered.items, top_n=15)

    c1, c2 = st.columns(2)
    with c1:
        top12 = cat_df.head(12).sort_values("item_revenue", ascending=True)
        fig_cat_rev = px.bar(
            top12,
            x="item_revenue",
            y="category_label",
            orientation="h",
            color="avg_review_score",
            color_continuous_scale="RdYlGn",
            range_color=[3.0, 5.0],
            title="Top 12 Categories by Revenue (Colored by Avg Review Score)",
            labels={
                "item_revenue": "Item Revenue (BRL)",
                "category_label": "",
                "avg_review_score": "Avg Review",
            },
        )
        st.plotly_chart(style_plotly_fig(fig_cat_rev, height=400), width="stretch")

    with c2:
        top12_units = cat_df.sort_values("units_sold", ascending=False).head(12).sort_values(
            "units_sold", ascending=True
        )
        fig_cat_units = px.bar(
            top12_units,
            x="units_sold",
            y="category_label",
            orientation="h",
            title="Top 12 Categories by Units Sold",
            labels={"units_sold": "Units Sold", "category_label": ""},
            color="units_sold",
            color_continuous_scale="Tealgrn",
        )
        fig_cat_units.update_layout(coloraxis_showscale=False)
        st.plotly_chart(style_plotly_fig(fig_cat_units, height=400), width="stretch")

    st.subheader("Category Performance Ranking")
    display_cat = cat_df.rename(
        columns={
            "rank": "Rank",
            "category_label": "Category",
            "item_revenue": "Item Revenue (BRL)",
            "freight_total": "Freight (BRL)",
            "units_sold": "Units Sold",
            "orders": "Orders",
            "avg_price": "Avg Price (BRL)",
            "avg_freight": "Avg Freight (BRL)",
            "freight_pct_of_price": "Freight % of Price",
            "avg_review_score": "Avg Review",
            "revenue_share_pct": "Revenue Share (%)",
        }
    )[
        [
            "Rank",
            "Category",
            "Item Revenue (BRL)",
            "Units Sold",
            "Orders",
            "Avg Price (BRL)",
            "Avg Freight (BRL)",
            "Freight % of Price",
            "Avg Review",
            "Revenue Share (%)",
        ]
    ]
    st.dataframe(
        display_cat.style.format(
            {
                "Item Revenue (BRL)": "R$ {:,.2f}",
                "Units Sold": "{:,}",
                "Orders": "{:,}",
                "Avg Price (BRL)": "R$ {:,.2f}",
                "Avg Freight (BRL)": "R$ {:,.2f}",
                "Freight % of Price": "{:.1f}%",
                "Avg Review": "{:.2f}",
                "Revenue Share (%)": "{:.2f}%",
            }
        ),
        width="stretch",
        height=360,
        hide_index=True,
    )

    col_f1, col_f2 = st.columns([1.25, 1.0])
    with col_f1:
        st.subheader("Freight vs Item Price Relationship")
        completed_items = filtered.items.loc[filtered.items["is_completed"]].copy()
        valid_scatter = completed_items.loc[
            (completed_items["price"] > 0) & (completed_items["price"] <= completed_items["price"].quantile(0.99))
        ]
        if len(valid_scatter) > 3000:
            scatter_df = valid_scatter.sample(n=3000, random_state=42)
            sample_note = " (3,000-item random sample)"
        else:
            scatter_df = valid_scatter
            sample_note = ""

        top_cat_names = set(cat_df.head(6)["category_label"])
        scatter_df = scatter_df.copy()
        scatter_df["category_group"] = np.where(
            scatter_df["category_label"].isin(top_cat_names),
            scatter_df["category_label"],
            "Other Categories",
        )
        corr = valid_scatter["price"].corr(valid_scatter["freight_value"])
        fig_scatter = px.scatter(
            scatter_df,
            x="price",
            y="freight_value",
            color="category_group",
            opacity=0.6,
            title=f"Item Price vs Freight Cost (BRL){sample_note} · Corr: {corr:.2f}",
            labels={
                "price": "Item Price (BRL)",
                "freight_value": "Freight Value (BRL)",
                "category_group": "Category",
            },
        )
        st.plotly_chart(style_plotly_fig(fig_scatter, height=380), width="stretch")

    with col_f2:
        st.subheader("Top Best-Selling Products")
        display_prod = top_products.rename(
            columns={
                "product_id": "Product ID",
                "category_label": "Category",
                "item_revenue": "Item Revenue (BRL)",
                "units_sold": "Units Sold",
                "avg_price": "Avg Price (BRL)",
                "freight_pct_of_price": "Freight %",
            }
        )[["Product ID", "Category", "Item Revenue (BRL)", "Units Sold", "Avg Price (BRL)", "Freight %"]]
        st.dataframe(
            display_prod.style.format(
                {
                    "Item Revenue (BRL)": "R$ {:,.2f}",
                    "Units Sold": "{:,}",
                    "Avg Price (BRL)": "R$ {:,.2f}",
                    "Freight %": "{:.1f}%",
                }
            ),
            width="stretch",
            height=380,
            hide_index=True,
        )


def render_customer_intelligence(filtered, is_demo: bool) -> None:
    render_header(
        "Customer Intelligence",
        "RFM segmentation, customer lifetime spend, repeat purchasing patterns, and monthly cohort retention.",
        is_demo,
    )

    rfm_df, ref_date = calculate_rfm_segmentation(filtered.orders)
    if rfm_df.empty or ref_date is None:
        st.info("No delivered customer orders match the selected filters.")
        return

    st.info(
        f"**Historical RFM Reference Date:** `{ref_date.strftime('%Y-%m-%d %H:%M')}` "
        "(latest delivered purchase in the filtered dataset). Recency measures days elapsed "
        "relative to this historical reference point, not today's date."
    )

    seg_summary = summarize_rfm_segments(rfm_df)

    col_seg1, col_seg2 = st.columns([1.05, 1.2])
    with col_seg1:
        fig_seg = px.bar(
            seg_summary,
            x="segment",
            y="customers",
            color="segment",
            color_discrete_map=SEGMENT_COLORS,
            text="customer_share_pct",
            title="Customer Count by RFM Segment",
            labels={"segment": "RFM Segment", "customers": "Unique Customers"},
        )
        fig_seg.update_layout(showlegend=False)
        fig_seg.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        st.plotly_chart(style_plotly_fig(fig_seg, height=370), width="stretch")

    with col_seg2:
        fig_seg_rev = px.bar(
            seg_summary,
            x="segment",
            y="total_monetary",
            color="segment",
            color_discrete_map=SEGMENT_COLORS,
            text="revenue_share_pct",
            title="Total Monetary Value (BRL) by RFM Segment",
            labels={"segment": "RFM Segment", "total_monetary": "Monetary Value (BRL)"},
        )
        fig_seg_rev.update_layout(showlegend=False)
        fig_seg_rev.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        st.plotly_chart(style_plotly_fig(fig_seg_rev, height=370), width="stretch")

    st.subheader("RFM Segment Profiles")
    display_seg = seg_summary.rename(
        columns={
            "segment": "Segment",
            "description": "Meaning",
            "customers": "Customers",
            "customer_share_pct": "Customer Share (%)",
            "total_monetary": "Total Spend (BRL)",
            "revenue_share_pct": "Revenue Share (%)",
            "avg_monetary": "Avg Spend (BRL)",
            "avg_recency_days": "Avg Recency (Days)",
            "avg_frequency": "Avg Orders",
        }
    )[
        [
            "Segment",
            "Meaning",
            "Customers",
            "Customer Share (%)",
            "Total Spend (BRL)",
            "Revenue Share (%)",
            "Avg Spend (BRL)",
            "Avg Recency (Days)",
            "Avg Orders",
        ]
    ]
    st.dataframe(
        display_seg.style.format(
            {
                "Customers": "{:,}",
                "Customer Share (%)": "{:.2f}%",
                "Total Spend (BRL)": "R$ {:,.2f}",
                "Revenue Share (%)": "{:.2f}%",
                "Avg Spend (BRL)": "R$ {:,.2f}",
                "Avg Recency (Days)": "{:.1f}",
                "Avg Orders": "{:.2f}",
            }
        ),
        width="stretch",
        hide_index=True,
    )

    with st.expander("How RFM Scoring & Segments are Calculated"):
        st.markdown(
            "- **Recency (R, 1-5):** Quintiles of days since last delivered purchase (5 = most recent).\n"
            "- **Frequency (F, 1-5):** Domain tiers tailored for e-commerce (`1 order -> 1`, `2 orders -> 3`, `3 orders -> 4`, `4+ orders -> 5`).\n"
            "- **Monetary (M, 1-5):** Quintiles of total customer item spend in BRL (5 = highest spend).\n"
            + "\n".join(
                f"- **{seg}:** {desc}" for seg, desc in RFM_SEGMENT_DESCRIPTIONS.items()
            )
        )

    col_sp1, col_sp2 = st.columns(2)
    with col_sp1:
        st.subheader("Customer Spending Patterns")
        p99 = rfm_df["monetary"].quantile(0.99)
        spend_clipped = rfm_df.loc[rfm_df["monetary"] <= p99]
        fig_hist = px.histogram(
            spend_clipped,
            x="monetary",
            nbins=40,
            color="segment",
            color_discrete_map=SEGMENT_COLORS,
            category_orders={"segment": RFM_SEGMENT_ORDER},
            title="Customer Lifetime Spend Distribution (BRL, up to 99th pct)",
            labels={"monetary": "Lifetime Item Spend (BRL)", "segment": "Segment"},
        )
        st.plotly_chart(style_plotly_fig(fig_hist, height=370), width="stretch")

    with col_sp2:
        st.subheader("Frequency vs Monetary Analysis")
        if len(rfm_df) > 4000:
            rfm_sample = rfm_df.sample(n=4000, random_state=42)
            sample_caption = " (4,000-customer sample)"
        else:
            rfm_sample = rfm_df
            sample_caption = ""

        fig_fm = px.scatter(
            rfm_sample,
            x="frequency",
            y="monetary",
            color="segment",
            color_discrete_map=SEGMENT_COLORS,
            category_orders={"segment": RFM_SEGMENT_ORDER},
            size="rfm_total",
            opacity=0.7,
            title=f"Order Frequency vs Customer Monetary Spend (BRL){sample_caption}",
            labels={
                "frequency": "Delivered Orders (Frequency)",
                "monetary": "Total Item Spend (BRL)",
                "segment": "Segment",
            },
            hover_data=["recency", "rfm_score", "customer_state"],
        )
        st.plotly_chart(style_plotly_fig(fig_fm, height=370), width="stretch")

    st.subheader("Monthly Cohort Retention Analysis (%)")
    cohort_counts, retention_rates = calculate_cohort_retention(filtered.orders, max_months=12)
    if retention_rates.empty:
        st.info("Not enough multi-month history in the current filter to build cohort retention.")
    else:
        fig_cohort = px.imshow(
            retention_rates.values,
            x=[f"Month {c}" for c in retention_rates.columns],
            y=retention_rates.index.tolist(),
            color_continuous_scale="Blues",
            zmin=0,
            zmax=min(100.0, max(5.0, float(retention_rates.iloc[:, 1:].max().max()) * 2 if retention_rates.shape[1] > 1 else 100.0)),
            text_auto=".2f",
            aspect="auto",
            title="Customer Retention Rate (%) by Acquisition Cohort Month",
            labels={"x": "Months Since First Purchase", "y": "Cohort Month", "color": "Retention %"},
        )
        st.plotly_chart(style_plotly_fig(fig_cohort, height=460), width="stretch")

        with st.expander("Inspect Cohort Customer Counts & Retention Table"):
            st.dataframe(retention_rates.style.format("{:.2f}%"), width="stretch")
            st.caption("Underlying active unique customer counts per cohort:")
            st.dataframe(cohort_counts, width="stretch")


def render_data_explorer(filtered, is_demo: bool) -> None:
    render_header(
        "Data Explorer",
        "Search, filter, inspect, and export cleaned orders, products, payments, reviews, and RFM customer records.",
        is_demo,
    )

    dataset_choice = st.selectbox(
        "Select Analytical Table",
        [
            "Orders (Enriched)",
            "Order Items & Products",
            "Customer RFM Records",
            "Payments",
            "Reviews",
        ],
    )

    col_ctrl1, col_ctrl2, col_ctrl3 = st.columns([1.4, 1.0, 0.8])
    with col_ctrl1:
        search_query = st.text_input(
            "Search (ID, city, state, category, payment type, or segment)",
            placeholder="e.g. SP, health_beauty, credit_card, Champions...",
        ).strip()
    with col_ctrl2:
        status_options = sorted(filtered.orders["order_status"].dropna().unique().tolist())
        selected_statuses = st.multiselect(
            "Order Status Filter",
            options=status_options,
            default=status_options,
        )
    with col_ctrl3:
        preview_limit = st.selectbox("Preview Rows", [100, 250, 500, 1000], index=1)

    if dataset_choice == "Orders (Enriched)":
        df = filtered.orders.loc[filtered.orders["order_status"].isin(selected_statuses)].copy()
        filename = "olist_orders_explorer.csv"
    elif dataset_choice == "Order Items & Products":
        df = filtered.items.loc[filtered.items["order_status"].isin(selected_statuses)].copy()
        filename = "olist_items_products_explorer.csv"
    elif dataset_choice == "Customer RFM Records":
        rfm_df, _ = calculate_rfm_segmentation(
            filtered.orders.loc[filtered.orders["order_status"].isin(selected_statuses)]
        )
        df = rfm_df
        filename = "olist_customer_rfm_explorer.csv"
    elif dataset_choice == "Payments":
        df = filtered.payments.loc[filtered.payments["order_status"].isin(selected_statuses)].copy()
        filename = "olist_payments_explorer.csv"
    else:
        df = filtered.reviews.loc[filtered.reviews["order_status"].isin(selected_statuses)].copy()
        filename = "olist_reviews_explorer.csv"

    if search_query and not df.empty:
        q_lower = search_query.lower()
        str_cols = df.select_dtypes(include=["object", "string", "category"]).columns
        if len(str_cols) > 0:
            match_mask = pd.Series(False, index=df.index)
            for col in str_cols:
                match_mask |= df[col].astype(str).str.lower().str.contains(q_lower, na=False)
            df = df.loc[match_mask]

    st.caption(f"Matching records: **{len(df):,}** (showing up to {min(len(df), preview_limit):,} rows)")
    st.dataframe(df.head(preview_limit), width="stretch", height=460, hide_index=True)

    export_df = df.head(100_000)
    if len(df) > 100_000:
        st.info("CSV export is capped at 100,000 rows for browser stability; narrow filters to export a specific subset.")
    st.download_button(
        label=f"Export {min(len(df), 100_000):,} Records to CSV",
        data=export_df.to_csv(index=False).encode("utf-8"),
        file_name=filename,
        mime="text/csv",
    )


def main() -> None:
    dataset = resolve_dataset()
    if dataset is None:
        return

    module, filters = render_sidebar_controls(dataset)
    filtered = apply_global_filters(
        dataset,
        start_date=filters["start_date"],
        end_date=filters["end_date"],
        states=filters["states"],
        categories=filters["categories"],
        payment_types=filters["payment_types"],
    )

    if module == "Executive Dashboard":
        render_executive_dashboard(filtered, dataset.is_demo)
    elif module == "Sales Analytics":
        render_sales_analytics(filtered, dataset.is_demo)
    elif module == "Product Analytics":
        render_product_analytics(filtered, dataset.is_demo)
    elif module == "Customer Intelligence":
        render_customer_intelligence(filtered, dataset.is_demo)
    elif module == "Data Explorer":
        render_data_explorer(filtered, dataset.is_demo)


if __name__ == "__main__":
    main()
