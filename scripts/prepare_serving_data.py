import pandas as pd

from src.config import DATA_DIR
from src.model_loader import load_model

purchase = load_model("purchase")
spending = load_model("spending")
segmentation = load_model("segmentation")

features = list(dict.fromkeys(
    purchase["features"]
    + spending["features"]
    + spending.get("purchase_features", [])
    + segmentation["features"]
))

columns = ["customer_unique_id"] + features

customers = pd.read_csv(
    DATA_DIR / "final_test.csv",
    usecols=columns
)

customers = customers[columns]

customers.to_csv(
    DATA_DIR / "serving_customers.csv",
    index=False
)

print("Serving dataset created")
print("Shape:", customers.shape)
print("Columns:", customers.columns.tolist())