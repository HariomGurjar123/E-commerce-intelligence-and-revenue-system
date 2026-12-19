import json
import pandas as pd

from src.config import DATA_DIR
from src.model_loader import load_model
from src.inference import predict_customer
from src.inference import predict_purchase

df = pd.read_csv(
    DATA_DIR / "final_test.csv"
)

features = load_model(
    "purchase"
)["features"]

customer_data = df[features].iloc[0].to_dict()

result = predict_customer(customer_data)

print(
    json.dumps(result, indent=4)
)