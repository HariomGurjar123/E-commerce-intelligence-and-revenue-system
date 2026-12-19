import time
import pandas as pd

from src.batch_inference import predict_batch
from src.config import DATA_DIR

customers = pd.read_csv(
    DATA_DIR / "final_test.csv"
)

start = time.perf_counter()

results = predict_batch(customers)

end = time.perf_counter()

print(results.head(10).to_string(index=False))

print("\nTotal Customers:", len(results))

print(
    "Execution Time:",
    round(end - start, 2),
    "seconds"
)

print(
    "Unique Spending Predictions:",
    results["expected_spending"].nunique()
)