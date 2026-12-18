"""Engineered features. They live in the sklearn Pipeline so the saved .pkl accepts the six raw
sensor inputs and computes everything else itself (training and the agent can never drift apart).

IMPORTANT: this function is pickled by reference as `pm_agent.features.add_features`.
Do not rename or move it after training, or old .pkl files will fail to load.
"""
import numpy as np
import pandas as pd

AIR = "Air temperature [K]"
PROC = "Process temperature [K]"
RPM = "Rotational speed [rpm]"
TORQUE = "Torque [Nm]"
WEAR = "Tool wear [min]"

RAW_FEATURES = ["Type", AIR, PROC, RPM, TORQUE, WEAR]
ENGINEERED = ["temp_diff", "power_w", "wear_x_torque"]


def add_features(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    X["temp_diff"] = X[PROC] - X[AIR]                      # heat-dissipation signal
    X["power_w"] = X[TORQUE] * X[RPM] * 2 * np.pi / 60     # mechanical power in watts
    X["wear_x_torque"] = X[WEAR] * X[TORQUE]               # overstrain signal (minNm)
    return X
