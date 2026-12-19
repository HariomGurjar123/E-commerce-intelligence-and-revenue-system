import os 
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

ARTIFACT_DIR = Path(
    os.getenv("ARTIFACT_DIR",str(BASE_DIR/"artifacts"))
)

DATA_DIR = BASE_DIR / "datasets" / "processed"

REPORT_DIR = BASE_DIR / "reports"

PURCHASE_MODEL_PATH = (
    ARTIFACT_DIR / "customer_purchase_model.joblib"
)

SPENDING_MODEL_PATH = ARTIFACT_DIR / os.getenv(
    "SPENDING_MODEL_FILE",
    "customer_dynamic_spending_model.joblib"
)

SEGMENTATION_MODEL_PATH = (
    ARTIFACT_DIR / "customer_segmentation_model.joblib"
)

APP_NAME = "E-Commerce Intelligence"

APP_VERSION = "1.0.0"

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")