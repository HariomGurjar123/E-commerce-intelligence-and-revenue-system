import pandas as pd
import pytest

from src.feature_engineering import (
    generate_customer_features
)


def sample_orders():

    return pd.DataFrame({
        "order_date": [
            "2018-01-10",
            "2018-02-15",
            "2018-04-01"
        ],
        "amount": [200, 300, 400],
        "products": [2, 3, 1],
        "freight": [20, 30, 15],
        "delivery_days": [8, 10, 12],
        "delivery_delay": [-2, 1, 0],
        "installments": [2, 3, 4]
    })


def test_feature_calculation():

    features = generate_customer_features(
        sample_orders(),
        "2018-05-01"
    )

    assert len(features) == 19

    assert features["frequency"] == 3

    assert features["monetary"] == 900

    assert features["avg_order_value"] == 300

    assert features["spending_std"] == pytest.approx(100)

    assert features["recency"] == 30

    assert features["total_products"] == 6


def test_single_order():

    features = generate_customer_features(
        sample_orders().iloc[[0]],
        "2018-05-01"
    )

    assert features["spending_std"] is None

    assert features["avg_purchase_interval"] is None

    assert features["is_repeat_customer"] == 0


def test_empty_orders():

    with pytest.raises(ValueError):

        generate_customer_features(
            sample_orders().iloc[:0],
            "2018-05-01"
        )


def test_future_order():

    with pytest.raises(ValueError):

        generate_customer_features(
            sample_orders(),
            "2018-01-01"
        )


def test_undelivered_order():

    orders = sample_orders()

    orders.loc[2, "delivery_days"] = 60

    with pytest.raises(ValueError):

        generate_customer_features(
            orders,
            "2018-05-01"
        )