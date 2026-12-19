import numpy as np
import pandas as pd

def prepare_input(
    customer_data: dict,
    required_features: list
) -> pd.DataFrame:

    missing_features = [
        feature
        for feature in required_features
        if feature not in customer_data
    ]

    if missing_features:
        raise ValueError(
            f"Missing features: {missing_features}"
        )

    validated = {}

    for feature in required_features:

        value = customer_data[feature]

        if value is None:
            validated[feature] = np.nan
            continue

        if isinstance(value, (bool, np.bool_)):
            raise ValueError(
                f"{feature} must be numeric"
            )

        try:
            value = float(value)

        except (TypeError, ValueError):
            raise ValueError(
                f"{feature} must be numeric"
            )

        if np.isinf(value):
            raise ValueError(
                f"{feature} cannot be infinite"
            )

        validated[feature] = value

    return pd.DataFrame(
        [validated],
        columns=required_features
    )