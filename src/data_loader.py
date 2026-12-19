
import pandas as pd
import os

pd.set_option("display.max_columns", None)
pd.set_option("display.max_rows", None)
pd.set_option("display.max_colwidth", None)
pd.set_option("display.width", None)

BASE_PATH = "../datasets"

RAW_PATH = os.path.join(BASE_PATH, "raw")
PROCESSED_PATH = os.path.join(BASE_PATH, "processed")

files = {
    "customers": "olist_customers_dataset.csv",
    "orders": "olist_orders_dataset.csv",
    "items": "olist_order_items_dataset.csv",
    "payments": "olist_order_payments_dataset.csv",
    "reviews": "olist_order_reviews_dataset.csv",
    "products": "olist_products_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
    "geolocation": "olist_geolocation_dataset.csv",
    "category_translation": "product_category_name_translation.csv",
    "master_df":"master_orders.csv"
}


def load_datasets():
    """Load original datasets without modifying raw files."""

    data = {}

    for name, filename in files.items():
        path = os.path.join(RAW_PATH, filename)
        data[name] = pd.read_csv(path)

    return data


def save_processed_datasets(data):
    """Save cleaned datasets separately."""

    os.makedirs(PROCESSED_PATH, exist_ok=True)

    for name, df in data.items():
        path = os.path.join(PROCESSED_PATH, f"{name}.csv")
        df.to_csv(path, index=False)

        print(f"Saved: {path}")


def load_processed_datasets():
    """Load previously cleaned datasets."""

    data = {}

    for name in files:
        path = os.path.join(PROCESSED_PATH, f"{name}.csv")

        if os.path.exists(path):
            data[name] = pd.read_csv(path)

    return data
