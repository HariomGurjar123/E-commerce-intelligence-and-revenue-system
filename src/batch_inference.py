import numpy as np
import pandas as pd

from src.model_loader import load_model
from src.logger import get_logger

logger = get_logger(__name__)


def prepare_batch(df, features):

    missing = set(features) - set(df.columns)

    if missing:
        raise ValueError(f"Missing features: {missing}")

    X = df[features].copy()

    X = X.apply(pd.to_numeric, errors="raise")

    if np.isinf(X.to_numpy(dtype=float)).any():
        raise ValueError("Infinite feature values found")

    return X


def predict_batch(customers: pd.DataFrame):

    if customers.empty:
        raise ValueError("Customer dataset is empty")

    if customers["customer_unique_id"].duplicated().any():
        raise ValueError("Duplicate customer IDs found")

    purchase = load_model("purchase")
    spending = load_model("spending")
    segmentation = load_model("segmentation")

    # 1. Purchase prediction

    X_purchase = prepare_batch(
        customers,
        purchase["features"]
    )

    probabilities = purchase["model"].predict_proba(
        X_purchase
    )[:, 1]

    predictions = (
        probabilities >= purchase["threshold"]
    ).astype(int)

    # 2. Spending prediction

    X_spending = prepare_batch(
        customers,
        spending["features"]
    )

    if spending["model_type"] == "two_part":

        X_probability = prepare_batch(
            customers,
            spending["purchase_features"]
        )

        spending_probability = spending[
            "purchase_model"
        ].predict_proba(X_probability)[:, 1]

        conditional_amount = np.clip(
            spending["model"].predict(X_spending),
            0,
            None
        )

        expected_spending = (
            spending_probability * conditional_amount
        )

    else:

        expected_spending = spending[
            "model"
        ].predict(X_spending)

    expected_spending = np.clip(
        expected_spending,
        0,
        None
    )

    # 3. Customer segmentation

    X_segment = prepare_batch(
        customers,
        segmentation["features"]
    )

    clusters = segmentation["model"].predict(
        X_segment
    )

    # 4. Combine results

    results = customers[[
        "customer_unique_id",
        "recency",
        "frequency",
        "monetary"
    ]].copy()

    results["purchase_probability"] = probabilities

    results["purchase_prediction"] = predictions

    results["expected_spending"] = expected_spending

    results["cluster"] = clusters

    results["segment"] = results["cluster"].map(
        segmentation["segment_names"]
    )

    results = results.sort_values(
        "purchase_probability",
        ascending=False
    ).reset_index(drop=True)

    results.insert(
        0,
        "rank",
        np.arange(1, len(results) + 1)
    )

    logger.info(
        f"Batch prediction completed: {len(results)} customers"
    )

    return results