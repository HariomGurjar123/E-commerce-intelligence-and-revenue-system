import joblib

from functools import lru_cache

# Why use lru_cache?
# Without caching, every API request might reload the model from disk.

from src.config import (
    PURCHASE_MODEL_PATH,
    SPENDING_MODEL_PATH,
    SEGMENTATION_MODEL_PATH
)

from src.logger import get_logger

logger = get_logger(__name__)

@lru_cache(maxsize=3)
def load_model(model_name:str):

    model_path = {
        "purchase":PURCHASE_MODEL_PATH,
        "spending":SPENDING_MODEL_PATH,
        "segmentation":SEGMENTATION_MODEL_PATH
    }

    if model_name not in model_path:
        raise ValueError(
            f"Unknown model: {model_name}"
        )

    path = model_path[model_name]

    if not path.is_file():
        raise FileNotFoundError(
            f"Model artifact not found: {path}"
        )

    try:
        artifact = joblib.load(path)

        logger.info(
            "Model loaded: %s",
            model_name
        )

        return artifact

    except Exception:
        logger.exception(
            "Failed to load model: %s",
            model_name
        )
        raise