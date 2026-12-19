import pytest

from fastapi.testclient import TestClient

from api.main import app


@pytest.fixture(scope="module")
def client():

    with TestClient(app) as test_client:

        yield test_client


@pytest.fixture
def customer():

    return {
        "recency": 30,
        "frequency": 2,
        "monetary": 500,
        "avg_order_value": 250,
        "max_order_value": 300,
        "min_order_value": 200,
        "spending_std": 70.71,
        "total_products": 4,
        "avg_products_per_order": 2,
        "total_freight": 40,
        "avg_delivery_days": 10,
        "avg_delivery_delay": -2,
        "avg_installments": 3,
        "customer_tenure": 180,
        "active_period": 150,
        "avg_purchase_interval": 150,
        "monthly_purchase_rate": 0.3333,
        "weekend_purchase_ratio": 0.5,
        "is_repeat_customer": 1
    }


def test_health(client):

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
    assert response.json()["models_loaded"] is True


def test_models(client):

    response = client.get("/models")

    assert response.status_code == 200

    data = response.json()

    assert "classification" in data
    assert "regression" in data
    assert "segmentation" in data

    def test_purchase(client, customer):

        response = client.post(
            "/predict/purchase",
            json=customer
        )

        assert response.status_code == 200

        data = response.json()

        assert 0 <= data["purchase_probability"] <= 1
        assert data["prediction"] in [0, 1]

def test_purchase(client, customer):

    response = client.post(
        "/predict/purchase",
        json=customer
    )

    assert response.status_code == 200

    data = response.json()

    assert 0 <= data["purchase_probability"] <= 1
    assert data["prediction"] in [0, 1]

def test_spending(client, customer):

    response = client.post(
        "/predict/spending",
        json=customer
    )

    assert response.status_code == 200

    data = response.json()

    assert data["expected_spending"] >= 0
    assert data["currency"] == "BRL"


def test_segmentation(client, customer):

    features = [
        "recency",
        "frequency",
        "monetary",
        "avg_order_value",
        "customer_tenure"
    ]

    payload = {
        key: customer[key]
        for key in features
    }

    response = client.post(
        "/predict/segment",
        json=payload
    )

    assert response.status_code == 200

    data = response.json()

    assert data["cluster"] in range(4)
    assert isinstance(data["segment"], str)


def test_combined_prediction(client, customer):

    response = client.post(
        "/predict/customer",
        json=customer
    )

    assert response.status_code == 200

    data = response.json()

    assert "purchase" in data
    assert "spending" in data
    assert "segmentation" in data


def test_negative_frequency(client, customer):

    customer["frequency"] = -5

    response = client.post(
        "/predict/customer",
        json=customer
    )

    assert response.status_code == 422


def test_missing_feature(client, customer):

    customer.pop("recency")

    response = client.post(
        "/predict/customer",
        json=customer
    )

    assert response.status_code == 422


def test_invalid_type(client, customer):

    customer["monetary"] = "invalid"

    response = client.post(
        "/predict/customer",
        json=customer
    )

    assert response.status_code == 422


def test_model_cache(client):

    from src.model_loader import load_model

    model1 = load_model("purchase")
    model2 = load_model("purchase")

    assert model1 is model2