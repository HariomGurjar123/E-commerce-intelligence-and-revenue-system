from fastapi import APIRouter, HTTPException

import pandas as pd
import numpy as np
from fastapi import Query
from fastapi.responses import Response

from src.batch_inference import predict_batch
from src.config import DATA_DIR

from api.schemas import (
    CustomerRequest,
    SegmentRequest,
    PurchaseResponse,
    SpendingResponse,
    SegmentResponse,
    CustomerResponse
)

from src.inference import (
    predict_purchase,
    predict_spending,
    predict_segment,
    predict_customer
)

from src.model_loader import load_model
from src.logger import get_logger

router = APIRouter()

logger = get_logger(__name__)

def execute_prediction(service,data):
    
    try:
        
        return service(data.model_dump())
    
    except ValueError as error:

        raise HTTPException(
            status_code = 422,
            detail=str(error)
        ) from error

    except Exception as error:

        logger.exception("Prediction failed")

        raise HTTPException(
            status_code = 500,
            detail="Internal prediction error"
        ) from error


@router.post(
    "/predict/purchase",
    response_model=PurchaseResponse,
    tags=["Predictions"]
)
def purchase_prediction(data: CustomerRequest):

    return execute_prediction(
        predict_purchase, data
    )


@router.post(
    "/predict/spending",
    response_model=SpendingResponse,
    tags=["Predictions"]
)
def spending_prediction(data: CustomerRequest):

    return execute_prediction(
        predict_spending, data
    )


@router.post(
    "/predict/segment",
    response_model=SegmentResponse,
    tags=["Predictions"]
)
def segment_prediction(data: SegmentRequest):

    return execute_prediction(
        predict_segment, data
    )


@router.post(
    "/predict/customer",
    response_model=CustomerResponse,
    tags=["Predictions"]
)
def customer_prediction(data: CustomerRequest):

    return execute_prediction(
        predict_customer, data
    )


@router.get("/models", tags=["System"])
def model_information():

    purchase = load_model("purchase")
    spending = load_model("spending")
    segmentation = load_model("segmentation")

    return {
        "classification": {
            "algorithm": purchase["model_name"],
            "features": purchase["features"],
            "threshold": purchase["threshold"],
            "prediction_days": purchase["prediction_days"],
            "calibration_verified": False
        },

        "regression": {
            "algorithm": spending["model_name"],
            "features": spending["features"],
            "experimental_baseline": True
        },

        "segmentation": {
            "algorithm": segmentation["model_name"],
            "features": segmentation["features"],
            "n_clusters": segmentation["n_clusters"],
            "segments": segmentation["segment_names"]
        }
    }

@router.get(
    "/predict/batch",
    tags=["Predictions"]
)
def batch_prediction(
    top_percent: float = Query(
        default=100,
        gt=0,
        le=100
    )
):

    try:

        customers = pd.read_csv(
            DATA_DIR / "serving_customers.csv"
        )

        results = predict_batch(customers)

        selected_count = max(
            1,
            int(np.ceil(
                len(results) * top_percent / 100
            ))
        )

        selected = results.head(selected_count)

        return Response(
            content=selected.to_csv(index=False),
            media_type="text/csv",
            headers={
                "Content-Disposition":
                    "attachment; filename=customer_predictions.csv"
            }
        )

    except Exception:

        logger.exception("Batch prediction failed")

        raise HTTPException(
            status_code=500,
            detail="Batch prediction failed"
        )