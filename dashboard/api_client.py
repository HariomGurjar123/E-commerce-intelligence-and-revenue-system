from io import StringIO
import pandas as pd
import os
import requests

API_URL = os.getenv(
    "API_URL",
    "http://127.0.0.1:8000"
).rstrip("/")

TIMEOUT = 120


def check_health():

    try:

        response = requests.get(
            f"{API_URL}/health",
            timeout=3
        )

        response.raise_for_status()

        return response.json().get(
            "models_loaded", False
        )

    except (requests.RequestException, ValueError):

        return False


def predict_customer(customer_data: dict):

    response = requests.post(
        f"{API_URL}/predict/customer",
        json=customer_data,
        timeout=TIMEOUT
    )

    if response.status_code == 422:

        raise ValueError(
            f"Invalid customer data: {response.text}"
        )

    response.raise_for_status()

    return response.json()


def get_model_information():

    response = requests.get(
        f"{API_URL}/models",
        timeout=TIMEOUT
    )

    response.raise_for_status()

    return response.json()




def predict_batch_customers(top_percent=100):

    response = requests.get(
        f"{API_URL}/predict/batch",
        params={
            "top_percent": top_percent
        },
        timeout=120
    )

    response.raise_for_status()

    return pd.read_csv(
        StringIO(response.text)
    )