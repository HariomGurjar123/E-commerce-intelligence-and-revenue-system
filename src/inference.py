import numpy as np

from src.model_loader import load_model
from src.validation import prepare_input
from src.logger import get_logger

logger = get_logger(__name__)

def predict_purchase(customer_data:dict) -> dict:
    artifact = load_model("purchase")

    X = prepare_input(
        customer_data,
        artifact["features"]
    )

    probability = float(
        artifact["model"].predict_proba(X)[0,1]
    )

    threshold = float(
        artifact["threshold"]
    )

    prediction = int(
        probability >= threshold
    )

    return {
        "model" : artifact["model_name"],
        
        "purchase_probability" : round(probability,6),

        "prediction": prediction,

        "threshold": threshold,

        "prediction_days": artifact["prediction_days"],

        "calibration_verified": False
    }


def predict_spending(customer_data: dict) -> dict:

    artifact = load_model("spending")

    X = prepare_input(
        customer_data,
        artifact["features"]
    )

    model = artifact["model"]

    if artifact["model_type"] == "two_part":

        purchase_X = prepare_input(
            customer_data,
            artifact["purchase_features"]
        )

        probability = artifact[
            "purchase_model"
        ].predict_proba(purchase_X)[0, 1]

        conditional_spending = max(
            0,
            float(model.predict(X)[0])
        )

        prediction = (
            probability * conditional_spending
        )

    else:

        prediction = max(
            0,
            float(model.predict(X)[0])
        )

    return {
        "model": artifact["model_name"],

        "expected_spending": round(
            float(prediction), 2
        ),

        "currency": artifact["currency"],

        "prediction_days": artifact["prediction_days"],

        "experimental_baseline": True
    }


def predict_segment(customer_data: dict) -> dict:

    artifact = load_model("segmentation")

    X = prepare_input(
        customer_data,
        artifact["features"]
    )

    if X.lt(0).any().any():
        raise ValueError(
            "Segmentation features cannot be negative"
        )

    cluster = int(
        artifact["model"].predict(X)[0]
    )

    segment_name = artifact[
        "segment_names"
    ].get(
        cluster,
        f"Cluster {cluster}"
    )

    return {
        "model": artifact["model_name"],

        "cluster": cluster,

        "segment": segment_name
    }


def predict_customer(customer_data: dict) -> dict:

    try:

        result = {
            "purchase": predict_purchase(
                customer_data
            ),

            "spending": predict_spending(
                customer_data
            ),

            "segmentation": predict_segment(
                customer_data
            )
        }

        logger.info(
            "Customer prediction completed"
        )

        return result

    except Exception:

        logger.exception(
            "Customer prediction failed"
        )

        raise


