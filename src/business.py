from __future__ import annotations

import numpy as np
import pandas as pd


def retention_value_table(
    y_true,
    probabilities,
    thresholds,
    contact_cost: float = 10.0,
    retained_customer_value: float = 250.0,
    offer_acceptance_rate: float = 0.30,
) -> pd.DataFrame:
    y_true = np.asarray(y_true)
    rows = []
    for threshold in thresholds:
        targeted = probabilities >= threshold
        true_churners_targeted = int(((y_true == 1) & targeted).sum())
        customers_targeted = int(targeted.sum())
        expected_saved = true_churners_targeted * offer_acceptance_rate
        expected_value = expected_saved * retained_customer_value - customers_targeted * contact_cost
        rows.append(
            {
                "threshold": float(threshold),
                "customers_targeted": customers_targeted,
                "true_churners_targeted": true_churners_targeted,
                "expected_customers_saved": float(expected_saved),
                "expected_net_value": float(expected_value),
            }
        )
    return pd.DataFrame(rows)


def assign_risk_segment(probabilities) -> pd.Categorical:
    return pd.cut(
        probabilities,
        bins=[-0.01, 0.30, 0.60, 1.0],
        labels=["Low", "Medium", "High"],
    )

