"""Data ingestion, cleaning, pre-aggregation, and relational joining for the Olist dataset."""

from __future__ import annotations

import io
import os
import urllib.request
import zipfile
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DEFAULT_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

REQUIRED_FILES: Dict[str, str] = {
    "orders": "olist_orders_dataset.csv",
    "customers": "olist_customers_dataset.csv",
    "order_items": "olist_order_items_dataset.csv",
    "products": "olist_products_dataset.csv",
    "payments": "olist_order_payments_dataset.csv",
    "reviews": "olist_order_reviews_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
    "category_translation": "product_category_name_translation.csv",
}

EXCLUDED_ORDER_STATUSES = ("canceled", "unavailable")
COMPLETED_ORDER_STATUS = "delivered"

BRAZIL_STATE_NAMES: Dict[str, str] = {
    "AC": "Acre",
    "AL": "Alagoas",
    "AM": "Amazonas",
    "AP": "Amapa",
    "BA": "Bahia",
    "CE": "Ceara",
    "DF": "Distrito Federal",
    "ES": "Espirito Santo",
    "GO": "Goias",
    "MA": "Maranhao",
    "MG": "Minas Gerais",
    "MS": "Mato Grosso do Sul",
    "MT": "Mato Grosso",
    "PA": "Para",
    "PB": "Paraiba",
    "PE": "Pernambuco",
    "PI": "Piaui",
    "PR": "Parana",
    "RJ": "Rio de Janeiro",
    "RN": "Rio Grande do Norte",
    "RO": "Rondonia",
    "RR": "Roraima",
    "RS": "Rio Grande do Sul",
    "SC": "Santa Catarina",
    "SE": "Sergipe",
    "SP": "Sao Paulo",
    "TO": "Tocantins",
}


@dataclass
class OlistDataset:
    """Container for cleaned and joined Olist analytical tables."""

    orders: pd.DataFrame
    items: pd.DataFrame
    payments: pd.DataFrame
    reviews: pd.DataFrame
    products: pd.DataFrame
    sellers: pd.DataFrame
    customers: pd.DataFrame
    is_demo: bool = False
    source_summary: Dict[str, object] = field(default_factory=dict)


def check_raw_files(raw_dir: Path = DEFAULT_RAW_DIR) -> Tuple[bool, List[str]]:
    """Check whether all required Olist CSV files exist in ``raw_dir``."""
    missing = [
        filename
        for filename in REQUIRED_FILES.values()
        if not (Path(raw_dir) / filename).is_file()
    ]
    return len(missing) == 0, missing


def download_raw_files_from_base_url(
    base_url: str,
    raw_dir: Path = DEFAULT_RAW_DIR,
    overwrite: bool = False,
) -> List[Path]:
    """Download missing Olist CSV files from a remote base URL into ``raw_dir``."""
    raw_path = Path(raw_dir)
    raw_path.mkdir(parents=True, exist_ok=True)
    cleaned_base = base_url.rstrip("/")
    downloaded: List[Path] = []

    for filename in REQUIRED_FILES.values():
        dest = raw_path / filename
        if dest.exists() and not overwrite:
            continue
        url = f"{cleaned_base}/{filename}"
        urllib.request.urlretrieve(url, dest)  # noqa: S310 - user-configured dataset URL
        downloaded.append(dest)

    return downloaded


def extract_zip_to_raw_dir(zip_bytes: bytes, raw_dir: Path = DEFAULT_RAW_DIR) -> List[str]:
    """Extract required Olist CSVs from an uploaded Kaggle ZIP archive into ``raw_dir``."""
    raw_path = Path(raw_dir)
    raw_path.mkdir(parents=True, exist_ok=True)
    target_names = set(REQUIRED_FILES.values())
    extracted: List[str] = []

    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as archive:
        for member in archive.infolist():
            basename = Path(member.filename).name
            if basename in target_names and not member.is_dir():
                dest = raw_path / basename
                with archive.open(member) as src_file, dest.open("wb") as out_file:
                    out_file.write(src_file.read())
                extracted.append(basename)

    return sorted(extracted)


def _format_category_label(name: Optional[str]) -> str:
    if not name or pd.isna(name):
        return "Uncategorized"
    return str(name).strip().replace("_", " ").title()


def _parse_datetime_columns(df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    for col in columns:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")
    return df


def _coerce_numeric_columns(df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    for col in columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def _clean_raw_tables(raw_tables: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
    """Standardize data types, missing values, and category translations on raw tables."""
    orders = raw_tables["orders"].copy()
    customers = raw_tables["customers"].copy()
    order_items = raw_tables["order_items"].copy()
    products = raw_tables["products"].copy()
    payments = raw_tables["payments"].copy()
    reviews = raw_tables["reviews"].copy()
    sellers = raw_tables["sellers"].copy()
    translation = raw_tables["category_translation"].copy()

    orders = _parse_datetime_columns(
        orders,
        [
            "order_purchase_timestamp",
            "order_approved_at",
            "order_delivered_carrier_date",
            "order_delivered_customer_date",
            "order_estimated_delivery_date",
        ],
    )
    orders["order_status"] = orders["order_status"].astype(str).str.strip().str.lower()
    orders = orders.dropna(subset=["order_id", "customer_id", "order_purchase_timestamp"])

    customers["customer_state"] = (
        customers["customer_state"].fillna("UNKNOWN").astype(str).str.strip().str.upper()
    )
    customers["customer_city"] = (
        customers["customer_city"].fillna("Unknown").astype(str).str.strip().str.title()
    )

    sellers["seller_state"] = (
        sellers["seller_state"].fillna("UNKNOWN").astype(str).str.strip().str.upper()
    )
    sellers["seller_city"] = (
        sellers["seller_city"].fillna("Unknown").astype(str).str.strip().str.title()
    )

    translation["product_category_name"] = (
        translation["product_category_name"].astype(str).str.strip()
    )
    translation["product_category_name_english"] = (
        translation["product_category_name_english"].astype(str).str.strip()
    )
    translation = translation.drop_duplicates(subset=["product_category_name"])

    products["product_category_name"] = (
        products["product_category_name"].fillna("uncategorized").astype(str).str.strip()
    )
    products = products.merge(translation, on="product_category_name", how="left")
    products["product_category_name_english"] = products[
        "product_category_name_english"
    ].fillna(products["product_category_name"])
    products["category_label"] = products["product_category_name_english"].map(
        _format_category_label
    )
    products = _coerce_numeric_columns(
        products,
        [
            "product_name_lenght",
            "product_description_lenght",
            "product_photos_qty",
            "product_weight_g",
            "product_length_cm",
            "product_height_cm",
            "product_width_cm",
        ],
    )

    order_items = _parse_datetime_columns(order_items, ["shipping_limit_date"])
    order_items = _coerce_numeric_columns(
        order_items, ["order_item_id", "price", "freight_value"]
    )
    order_items["price"] = order_items["price"].fillna(0.0)
    order_items["freight_value"] = order_items["freight_value"].fillna(0.0)

    payments = _coerce_numeric_columns(
        payments, ["payment_sequential", "payment_installments", "payment_value"]
    )
    payments["payment_type"] = (
        payments["payment_type"].fillna("not_defined").astype(str).str.strip().str.lower()
    )
    payments["payment_value"] = payments["payment_value"].fillna(0.0)
    payments["payment_installments"] = payments["payment_installments"].fillna(1).astype(int)

    reviews = _parse_datetime_columns(
        reviews, ["review_creation_date", "review_answer_timestamp"]
    )
    reviews = _coerce_numeric_columns(reviews, ["review_score"])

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


def build_analytical_dataset(
    raw_tables: Dict[str, pd.DataFrame],
    is_demo: bool = False,
) -> OlistDataset:
    """Clean, pre-aggregate, and join Olist tables into an :class:`OlistDataset`."""
    cleaned = _clean_raw_tables(raw_tables)
    orders = cleaned["orders"]
    customers = cleaned["customers"]
    order_items = cleaned["order_items"]
    products = cleaned["products"]
    payments = cleaned["payments"]
    reviews = cleaned["reviews"]
    sellers = cleaned["sellers"]

    # Join item-level details first (order_items -> products -> sellers)
    items_enriched = order_items.merge(
        products[
            [
                "product_id",
                "product_category_name",
                "product_category_name_english",
                "category_label",
                "product_weight_g",
            ]
        ],
        on="product_id",
        how="left",
    ).merge(
        sellers[["seller_id", "seller_city", "seller_state"]],
        on="seller_id",
        how="left",
    )
    items_enriched["category_label"] = items_enriched["category_label"].fillna("Uncategorized")
    items_enriched["product_category_name_english"] = items_enriched[
        "product_category_name_english"
    ].fillna("uncategorized")
    items_enriched["item_total_value"] = items_enriched["price"] + items_enriched["freight_value"]
    items_enriched["freight_ratio"] = np.where(
        items_enriched["price"] > 0,
        items_enriched["freight_value"] / items_enriched["price"],
        np.nan,
    )

    # Pre-aggregate items per order_id to prevent row multiplication on order joins
    primary_category_per_order = (
        items_enriched.sort_values(["order_id", "price"], ascending=[True, False])
        .drop_duplicates(subset=["order_id"])[["order_id", "category_label"]]
        .rename(columns={"category_label": "primary_category"})
    )

    items_agg = (
        items_enriched.groupby("order_id", as_index=False)
        .agg(
            item_revenue=("price", "sum"),
            freight_total=("freight_value", "sum"),
            order_total_value=("item_total_value", "sum"),
            item_count=("order_item_id", "count"),
            unique_products=("product_id", "nunique"),
        )
        .merge(primary_category_per_order, on="order_id", how="left")
    )

    # Pre-aggregate payments per order_id (avoids multiplying orders with split payments)
    primary_payment_per_order = (
        payments.sort_values(["order_id", "payment_value"], ascending=[True, False])
        .drop_duplicates(subset=["order_id"])[["order_id", "payment_type"]]
        .rename(columns={"payment_type": "primary_payment_type"})
    )
    payments_agg = (
        payments.groupby("order_id", as_index=False)
        .agg(
            payment_total=("payment_value", "sum"),
            payment_count=("payment_sequential", "count"),
            max_installments=("payment_installments", "max"),
        )
        .merge(primary_payment_per_order, on="order_id", how="left")
    )

    # Pre-aggregate reviews per order_id (avoids multiplying orders with multiple reviews)
    reviews_agg = reviews.groupby("order_id", as_index=False).agg(
        review_score=("review_score", "mean"),
        review_count=("review_id", "count"),
        latest_review_date=("review_creation_date", "max"),
    )

    # Join orders -> customers -> aggregated items/payments/reviews
    orders_enriched = (
        orders.merge(
            customers[
                [
                    "customer_id",
                    "customer_unique_id",
                    "customer_zip_code_prefix",
                    "customer_city",
                    "customer_state",
                ]
            ],
            on="customer_id",
            how="left",
        )
        .merge(items_agg, on="order_id", how="left")
        .merge(payments_agg, on="order_id", how="left")
        .merge(reviews_agg, on="order_id", how="left")
    )

    for col in ("item_revenue", "freight_total", "order_total_value", "payment_total"):
        orders_enriched[col] = orders_enriched[col].fillna(0.0)
    for col in ("item_count", "unique_products", "payment_count", "review_count"):
        orders_enriched[col] = orders_enriched[col].fillna(0).astype(int)
    orders_enriched["max_installments"] = (
        orders_enriched["max_installments"].fillna(1).astype(int)
    )
    orders_enriched["primary_category"] = orders_enriched["primary_category"].fillna(
        "Uncategorized"
    )
    orders_enriched["primary_payment_type"] = orders_enriched["primary_payment_type"].fillna(
        "not_defined"
    )
    orders_enriched["customer_state_name"] = (
        orders_enriched["customer_state"].map(BRAZIL_STATE_NAMES).fillna(orders_enriched["customer_state"])
    )
    orders_enriched["order_date"] = orders_enriched["order_purchase_timestamp"].dt.normalize()
    orders_enriched["order_year_month"] = (
        orders_enriched["order_purchase_timestamp"].dt.to_period("M").astype(str)
    )
    orders_enriched["delivery_days"] = (
        orders_enriched["order_delivered_customer_date"]
        - orders_enriched["order_purchase_timestamp"]
    ).dt.total_seconds() / 86400.0
    orders_enriched["is_excluded_status"] = orders_enriched["order_status"].isin(
        EXCLUDED_ORDER_STATUSES
    )
    orders_enriched["is_completed"] = orders_enriched["order_status"] == COMPLETED_ORDER_STATUS

    # Enrich item, payment, and review tables with order & customer context for unified filtering
    order_context_cols = [
        "order_id",
        "order_status",
        "order_purchase_timestamp",
        "order_date",
        "order_year_month",
        "is_completed",
        "is_excluded_status",
        "customer_unique_id",
        "customer_city",
        "customer_state",
        "primary_payment_type",
    ]
    items_enriched = items_enriched.merge(
        orders_enriched[order_context_cols], on="order_id", how="left"
    )
    payments_enriched = payments.merge(
        orders_enriched[
            [
                "order_id",
                "order_status",
                "order_purchase_timestamp",
                "order_date",
                "order_year_month",
                "is_completed",
                "is_excluded_status",
                "customer_unique_id",
                "customer_state",
                "primary_category",
            ]
        ],
        on="order_id",
        how="left",
    )
    reviews_enriched = reviews.merge(
        orders_enriched[
            [
                "order_id",
                "order_status",
                "order_purchase_timestamp",
                "order_date",
                "order_year_month",
                "is_completed",
                "is_excluded_status",
                "customer_unique_id",
                "customer_state",
                "primary_category",
                "primary_payment_type",
            ]
        ],
        on="order_id",
        how="left",
    )

    status_counts = orders_enriched["order_status"].value_counts().to_dict()
    source_summary = {
        "total_orders": int(len(orders_enriched)),
        "delivered_orders": int(orders_enriched["is_completed"].sum()),
        "excluded_orders": int(orders_enriched["is_excluded_status"].sum()),
        "total_items": int(len(items_enriched)),
        "total_payments": int(len(payments_enriched)),
        "total_reviews": int(len(reviews_enriched)),
        "unique_customers": int(orders_enriched["customer_unique_id"].nunique()),
        "status_counts": status_counts,
        "min_date": orders_enriched["order_purchase_timestamp"].min(),
        "max_date": orders_enriched["order_purchase_timestamp"].max(),
    }

    return OlistDataset(
        orders=orders_enriched,
        items=items_enriched,
        payments=payments_enriched,
        reviews=reviews_enriched,
        products=products,
        sellers=sellers,
        customers=customers,
        is_demo=is_demo,
        source_summary=source_summary,
    )


def load_olist_from_directory(raw_dir: Path = DEFAULT_RAW_DIR) -> OlistDataset:
    """Load the 8 required Olist CSV files from ``raw_dir`` and build analytical tables."""
    raw_path = Path(raw_dir)
    ok, missing = check_raw_files(raw_path)
    if not ok:
        raise FileNotFoundError(
            f"Missing Olist CSV files in '{raw_path}': {', '.join(missing)}"
        )

    raw_tables = {
        key: pd.read_csv(raw_path / filename, low_memory=False)
        for key, filename in REQUIRED_FILES.items()
    }
    return build_analytical_dataset(raw_tables, is_demo=False)


def save_processed_tables(
    dataset: OlistDataset,
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
) -> List[Path]:
    """Export cleaned analytical tables to ``data/processed/`` as CSV files."""
    out_dir = Path(processed_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "orders_enriched.csv": dataset.orders,
        "items_enriched.csv": dataset.items,
        "payments_cleaned.csv": dataset.payments,
        "reviews_cleaned.csv": dataset.reviews,
    }
    written: List[Path] = []
    for filename, df in outputs.items():
        path = out_dir / filename
        df.to_csv(path, index=False)
        written.append(path)
    return written


def generate_demo_dataset(seed: int = 42, n_orders: int = 3200) -> OlistDataset:
    """Generate a realistic synthetic Olist-schema dataset for previews and testing.

    All column names, Brazilian states, Portuguese->English product categories,
    multi-payment splits, repeat customers, and order statuses mirror the real
    Olist Brazilian E-Commerce dataset structure.
    """
    rng = np.random.default_rng(seed)

    categories_map = [
        ("cama_mesa_banho", "bed_bath_table", 115.0, 22.0),
        ("beleza_saude", "health_beauty", 135.0, 19.0),
        ("esporte_lazer", "sports_leisure", 145.0, 24.0),
        ("informatica_acessorios", "computers_accessories", 185.0, 26.0),
        ("moveis_decoracao", "furniture_decor", 160.0, 34.0),
        ("utilidades_domesticas", "housewares", 98.0, 21.0),
        ("relogios_presentes", "watches_gifts", 220.0, 18.0),
        ("telefonia", "telephony", 125.0, 16.0),
        ("automotivo", "auto", 170.0, 25.0),
        ("brinquedos", "toys", 105.0, 19.0),
        ("perfumaria", "perfumery", 140.0, 17.0),
        ("eletronicos", "electronics", 260.0, 23.0),
    ]
    translation_df = pd.DataFrame(
        [(pt, en) for pt, en, _, _ in categories_map],
        columns=["product_category_name", "product_category_name_english"],
    )

    n_products = 240
    cat_choices = rng.integers(0, len(categories_map), size=n_products)
    products_df = pd.DataFrame(
        {
            "product_id": [f"prod_{i:04d}" for i in range(n_products)],
            "product_category_name": [categories_map[i][0] for i in cat_choices],
            "product_name_lenght": rng.integers(25, 65, size=n_products),
            "product_description_lenght": rng.integers(120, 900, size=n_products),
            "product_photos_qty": rng.integers(1, 6, size=n_products),
            "product_weight_g": rng.integers(150, 8500, size=n_products),
            "product_length_cm": rng.integers(12, 65, size=n_products),
            "product_height_cm": rng.integers(5, 45, size=n_products),
            "product_width_cm": rng.integers(10, 50, size=n_products),
        }
    )
    prod_base_price = {
        f"prod_{i:04d}": categories_map[cat_choices[i]][2] for i in range(n_products)
    }
    prod_base_freight = {
        f"prod_{i:04d}": categories_map[cat_choices[i]][3] for i in range(n_products)
    }

    states = ["SP", "RJ", "MG", "RS", "PR", "SC", "BA", "DF", "GO", "PE", "CE", "ES"]
    state_weights = np.array([0.41, 0.13, 0.12, 0.06, 0.05, 0.04, 0.04, 0.03, 0.03, 0.03, 0.03, 0.03])
    state_cities = {
        "SP": "Sao Paulo",
        "RJ": "Rio De Janeiro",
        "MG": "Belo Horizonte",
        "RS": "Porto Alegre",
        "PR": "Curitiba",
        "SC": "Florianopolis",
        "BA": "Salvador",
        "DF": "Brasilia",
        "GO": "Goiania",
        "PE": "Recife",
        "CE": "Fortaleza",
        "ES": "Vitoria",
    }

    n_sellers = 60
    seller_states = rng.choice(states[:7], size=n_sellers, p=[0.50, 0.12, 0.12, 0.08, 0.08, 0.05, 0.05])
    sellers_df = pd.DataFrame(
        {
            "seller_id": [f"seller_{i:03d}" for i in range(n_sellers)],
            "seller_zip_code_prefix": rng.integers(1000, 99999, size=n_sellers),
            "seller_city": [state_cities[s] for s in seller_states],
            "seller_state": seller_states,
        }
    )

    # Create unique customers where ~14% make repeat orders for rich RFM & cohort visuals
    n_unique_customers = int(n_orders * 0.84)
    unique_cust_ids = [f"cust_uniq_{i:05d}" for i in range(n_unique_customers)]
    unique_cust_states = rng.choice(states, size=n_unique_customers, p=state_weights)

    assigned_cust_indices = np.concatenate(
        [
            np.arange(n_unique_customers),
            rng.choice(
                np.arange(int(n_unique_customers * 0.45)),
                size=n_orders - n_unique_customers,
                replace=True,
            ),
        ]
    )
    rng.shuffle(assigned_cust_indices)

    customers_df = pd.DataFrame(
        {
            "customer_id": [f"cust_ord_{i:05d}" for i in range(n_orders)],
            "customer_unique_id": [unique_cust_ids[idx] for idx in assigned_cust_indices],
            "customer_zip_code_prefix": rng.integers(1000, 99999, size=n_orders),
            "customer_city": [state_cities[unique_cust_states[idx]] for idx in assigned_cust_indices],
            "customer_state": [unique_cust_states[idx] for idx in assigned_cust_indices],
        }
    )

    # Historical dates matching Olist timeframe (Jan 2017 - Aug 2018) with upward trend
    start_ts = pd.Timestamp("2017-01-05")
    end_ts = pd.Timestamp("2018-08-29")
    total_days = (end_ts - start_ts).days
    # Bias slightly toward later months to reflect e-commerce growth
    day_offsets = (rng.beta(1.45, 0.95, size=n_orders) * total_days).astype(int)
    hour_offsets = rng.integers(0, 24, size=n_orders)
    purchase_ts = pd.to_datetime(
        [start_ts + timedelta(days=int(d), hours=int(h)) for d, h in zip(day_offsets, hour_offsets)]
    )

    statuses = rng.choice(
        ["delivered", "shipped", "canceled", "unavailable", "processing"],
        size=n_orders,
        p=[0.935, 0.025, 0.018, 0.012, 0.010],
    )
    delivery_lags = rng.integers(3, 22, size=n_orders)
    delivered_ts = pd.Series(
        [
            ts + timedelta(days=int(lag)) if st == "delivered" else pd.NaT
            for ts, lag, st in zip(purchase_ts, delivery_lags, statuses)
        ]
    )

    orders_df = pd.DataFrame(
        {
            "order_id": [f"ord_{i:05d}" for i in range(n_orders)],
            "customer_id": customers_df["customer_id"],
            "order_status": statuses,
            "order_purchase_timestamp": purchase_ts,
            "order_approved_at": purchase_ts + pd.to_timedelta(rng.integers(1, 18, size=n_orders), unit="h"),
            "order_delivered_carrier_date": purchase_ts + pd.to_timedelta(rng.integers(1, 4, size=n_orders), unit="D"),
            "order_delivered_customer_date": delivered_ts,
            "order_estimated_delivery_date": purchase_ts + pd.to_timedelta(np.full(n_orders, 20), unit="D"),
        }
    )

    # Order items (1 to 3 items per order)
    item_rows = []
    order_totals = {}
    for idx, ord_id in enumerate(orders_df["order_id"]):
        if statuses[idx] == "unavailable" and rng.random() < 0.6:
            order_totals[ord_id] = 0.0
            continue
        n_items = int(rng.choice([1, 2, 3], p=[0.84, 0.12, 0.04]))
        ord_sum = 0.0
        for item_seq in range(1, n_items + 1):
            prod_id = f"prod_{int(rng.integers(0, n_products)):04d}"
            seller_id = f"seller_{int(rng.integers(0, n_sellers)):03d}"
            price = round(float(prod_base_price[prod_id] * rng.lognormal(0.0, 0.35)), 2)
            state_mult = 1.0 if customers_df.loc[idx, "customer_state"] == "SP" else 1.25
            freight = round(
                float(prod_base_freight[prod_id] * state_mult * rng.uniform(0.75, 1.45)),
                2,
            )
            ord_sum += price + freight
            item_rows.append(
                {
                    "order_id": ord_id,
                    "order_item_id": item_seq,
                    "product_id": prod_id,
                    "seller_id": seller_id,
                    "shipping_limit_date": purchase_ts[idx] + timedelta(days=4),
                    "price": price,
                    "freight_value": freight,
                }
            )
        order_totals[ord_id] = round(ord_sum, 2)

    order_items_df = pd.DataFrame(item_rows)

    # Payments (include split payments with voucher + credit_card on ~7% of orders)
    payment_rows = []
    for ord_id in orders_df["order_id"]:
        total_val = max(order_totals.get(ord_id, 0.0), 10.0)
        ptype = rng.choice(
            ["credit_card", "boleto", "voucher", "debit_card"],
            p=[0.74, 0.19, 0.05, 0.02],
        )
        if ptype == "credit_card" and rng.random() < 0.07:
            voucher_part = round(total_val * float(rng.uniform(0.15, 0.4)), 2)
            card_part = round(total_val - voucher_part, 2)
            payment_rows.append(
                {
                    "order_id": ord_id,
                    "payment_sequential": 1,
                    "payment_type": "voucher",
                    "payment_installments": 1,
                    "payment_value": voucher_part,
                }
            )
            payment_rows.append(
                {
                    "order_id": ord_id,
                    "payment_sequential": 2,
                    "payment_type": "credit_card",
                    "payment_installments": int(rng.choice([1, 2, 3, 4, 6, 10], p=[0.35, 0.2, 0.15, 0.12, 0.1, 0.08])),
                    "payment_value": card_part,
                }
            )
        else:
            installments = (
                int(rng.choice([1, 2, 3, 5, 8, 10], p=[0.35, 0.2, 0.15, 0.12, 0.1, 0.08]))
                if ptype == "credit_card"
                else 1
            )
            payment_rows.append(
                {
                    "order_id": ord_id,
                    "payment_sequential": 1,
                    "payment_type": ptype,
                    "payment_installments": installments,
                    "payment_value": total_val,
                }
            )

    payments_df = pd.DataFrame(payment_rows)

    # Reviews
    review_rows = []
    for idx, ord_id in enumerate(orders_df["order_id"]):
        st = statuses[idx]
        if st == "delivered":
            score = int(rng.choice([5, 4, 3, 2, 1], p=[0.57, 0.19, 0.09, 0.05, 0.10]))
        elif st in EXCLUDED_ORDER_STATUSES:
            score = int(rng.choice([1, 2, 3], p=[0.75, 0.15, 0.10]))
        else:
            score = int(rng.choice([4, 3, 2, 1], p=[0.35, 0.25, 0.20, 0.20]))
        review_rows.append(
            {
                "review_id": f"rev_{idx:05d}",
                "order_id": ord_id,
                "review_score": score,
                "review_comment_title": None,
                "review_comment_message": None,
                "review_creation_date": purchase_ts[idx] + timedelta(days=12),
                "review_answer_timestamp": purchase_ts[idx] + timedelta(days=13),
            }
        )
    reviews_df = pd.DataFrame(review_rows)

    raw_tables = {
        "orders": orders_df,
        "customers": customers_df,
        "order_items": order_items_df,
        "products": products_df,
        "payments": payments_df,
        "reviews": reviews_df,
        "sellers": sellers_df,
        "category_translation": translation_df,
    }
    return build_analytical_dataset(raw_tables, is_demo=True)


def get_env_data_base_url() -> Optional[str]:
    """Read optional remote CSV base URL from environment."""
    val = os.environ.get("DATA_BASE_URL", "").strip()
    return val or None
