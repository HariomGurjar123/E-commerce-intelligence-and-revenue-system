import numpy as np
import pandas as pd
import pytest

from src.batch_inference import predict_batch
from src.inference import predict_customer
from src.config import DATA_DIR


@pytest.fixture(scope="module")
def customers():

    return pd.read_csv(
        DATA_DIR / "final_test.csv",
        nrows=100
    )


def test_batch_size(customers):

    results = predict_batch(customers)

    assert len(results) == len(customers)


def test_probability_range(customers):

    results = predict_batch(customers)

    assert results[
        "purchase_probability"
    ].between(0, 1).all()


def test_non_negative_spending(customers):

    results = predict_batch(customers)

    assert (
        results["expected_spending"] >= 0
    ).all()


def test_customer_ranking(customers):

    results = predict_batch(customers)

    assert results[
        "purchase_probability"
    ].is_monotonic_decreasing


def test_valid_clusters(customers):

    results = predict_batch(customers)

    assert results["cluster"].isin(
        [0, 1, 2, 3]
    ).all()


def test_empty_batch(customers):

    with pytest.raises(ValueError):

        predict_batch(customers.iloc[:0])


def test_single_batch_consistency(customers):

    customer = customers.iloc[0]

    payload = customer.to_dict()

    single = predict_customer(payload)

    batch = predict_batch(
        customers.iloc[[0]]
    ).iloc[0]

    assert np.isclose(
        single["purchase"]["purchase_probability"],
        batch["purchase_probability"],
        atol=1e-6
    )

    assert np.isclose(
        single["spending"]["expected_spending"],
        batch["expected_spending"],
        atol=0.005001
    )

    assert (
        single["segmentation"]["cluster"]
        == batch["cluster"]
    )