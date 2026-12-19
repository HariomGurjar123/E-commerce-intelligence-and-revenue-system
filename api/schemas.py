from pydantic import BaseModel, Field, ConfigDict


class SegmentRequest(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False
    )

    recency: float = Field(ge=0)
    frequency: int = Field(ge=1)
    monetary: float | None = Field(ge=0)
    avg_order_value: float | None = Field(ge=0)
    customer_tenure: float = Field(ge=0)


class CustomerRequest(SegmentRequest):

    max_order_value: float | None = Field(ge=0)
    min_order_value: float | None = Field(ge=0)
    spending_std: float | None = Field(ge=0)

    total_products: float | None = Field(ge=0)
    avg_products_per_order: float | None = Field(ge=0)

    total_freight: float | None = Field(ge=0)

    avg_delivery_days: float | None = Field(ge=0)
    avg_delivery_delay: float | None

    avg_installments: float | None = Field(ge=0)

    weekend_purchase_ratio: float | None = Field(
        ge=0, le=1
    )

    active_period: float = Field(ge=0)

    avg_purchase_interval: float | None = Field(ge=0)

    monthly_purchase_rate: float = Field(ge=0)

    is_repeat_customer: int = Field(ge=0, le=1)


class PurchaseResponse(BaseModel):

    model: str
    purchase_probability: float
    prediction: int
    threshold: float
    prediction_days: int
    calibration_verified: bool


class SpendingResponse(BaseModel):

    model: str
    expected_spending: float
    currency: str
    prediction_days: int
    experimental_baseline: bool


class SegmentResponse(BaseModel):

    model: str
    cluster: int
    segment: str


class CustomerResponse(BaseModel):

    purchase: PurchaseResponse
    spending: SpendingResponse
    segmentation: SegmentResponse

