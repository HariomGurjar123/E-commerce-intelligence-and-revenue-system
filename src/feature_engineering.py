import numpy as np
import pandas as pd


def generate_customer_features(
    orders: pd.DataFrame,
    cutoff_date
) -> dict:

    orders = orders.copy()

    required_columns = [
        "order_date",
        "amount",
        "products",
        "freight",
        "delivery_days",
        "delivery_delay",
        "installments"
    ]

    missing = set(required_columns) - set(orders.columns)

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    if orders.empty:
        raise ValueError(
            "At least one historical order is required."
        )

    orders["order_date"] = pd.to_datetime(
        orders["order_date"],
        errors="raise"
    )

    cutoff_date = pd.Timestamp(cutoff_date)

    numeric_columns = required_columns[1:]

    orders[numeric_columns] = orders[
        numeric_columns
    ].apply(pd.to_numeric, errors="raise")

    if orders[required_columns].isna().any().any():
        raise ValueError("Please complete all order fields.")

    if not np.isfinite(
        orders[numeric_columns].to_numpy()
    ).all():
        raise ValueError("Invalid numeric values.")

    non_negative = [
        "amount",
        "freight",
        "delivery_days",
        "installments"
    ]

    if orders[non_negative].lt(0).any().any():
        raise ValueError(
            "Order values cannot be negative."
        )

    if (
        (orders["products"] < 1)
        | (orders["products"] % 1 != 0)
    ).any():
        raise ValueError(
            "Products must be positive whole numbers."
        )

    if (orders["order_date"] >= cutoff_date).any():
        raise ValueError(
            "Orders must occur before the prediction date."
        )

    delivery_dates = (
        orders["order_date"]
        + pd.to_timedelta(
            orders["delivery_days"], unit="D"
        )
    )

    if (delivery_dates >= cutoff_date).any():
        raise ValueError(
            "Only orders delivered before the "
            "prediction date are allowed."
        )

    first_purchase = orders["order_date"].min()
    last_purchase = orders["order_date"].max()

    frequency = len(orders)

    tenure = (cutoff_date - first_purchase).days

    recency = (cutoff_date - last_purchase).days

    active_period = (
        last_purchase - first_purchase
    ).days

    features = {
        "recency": recency,

        "frequency": frequency,

        "monetary": float(orders["amount"].sum()),

        "avg_order_value": float(
            orders["amount"].mean()
        ),

        "max_order_value": float(
            orders["amount"].max()
        ),

        "min_order_value": float(
            orders["amount"].min()
        ),

        "spending_std": (
            float(orders["amount"].std(ddof=1))
            if frequency > 1 else None
        ),

        "total_products": int(
            orders["products"].sum()
        ),

        "avg_products_per_order": float(
            orders["products"].mean()
        ),

        "total_freight": float(
            orders["freight"].sum()
        ),

        "avg_delivery_days": float(
            orders["delivery_days"].mean()
        ),

        "avg_delivery_delay": float(
            orders["delivery_delay"].mean()
        ),

        "avg_installments": float(
            orders["installments"].mean()
        ),

        "customer_tenure": tenure,

        "active_period": active_period,

        "avg_purchase_interval": (
            active_period / (frequency - 1)
            if frequency > 1 else None
        ),

        "monthly_purchase_rate": (
            frequency / (max(tenure, 30) / 30)
        ),

        "weekend_purchase_ratio": float(
            (
                orders["order_date"].dt.dayofweek >= 5
            ).mean()
        ),

        "is_repeat_customer": int(frequency > 1)
    }

    return features