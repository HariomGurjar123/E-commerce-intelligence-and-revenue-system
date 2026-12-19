from contextlib import asynccontextmanager

from fastapi import FastAPI

from api.routes import router

from api.schemas import (
    CustomerRequest,
    SegmentRequest
)

from src.config import APP_NAME, APP_VERSION
from src.model_loader import load_model
from src.logger import get_logger


logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):

    logger.info("Starting application")

    schemas = {
        "purchase": CustomerRequest,
        "spending": CustomerRequest,
        "segmentation": SegmentRequest
    }

    for name, schema in schemas.items():

        artifact = load_model(name)

        required = set(artifact["features"])
        available = set(schema.model_fields)

        missing = required - available

        if missing:
            raise RuntimeError(
                f"{name} schema missing features: {missing}"
            )

    app.state.models_loaded = True

    logger.info("All models loaded successfully")

    yield

    app.state.models_loaded = False

    logger.info("Application shutting down")


app = FastAPI(
    title=APP_NAME,
    version=APP_VERSION,
    description=(
        "Customer repeat purchase prediction, "
        "experimental spending estimation and "
        "customer segmentation using machine learning."
    ),
    lifespan=lifespan
)


app.include_router(router)


@app.get("/", tags=["System"])
def root():

    return {
        "application": APP_NAME,
        "version": APP_VERSION,
        "documentation": "/docs"
    }


@app.get("/health", tags=["System"])
def health_check():

    return {
        "status": "healthy",
        "models_loaded": app.state.models_loaded,
        "version": APP_VERSION
    }