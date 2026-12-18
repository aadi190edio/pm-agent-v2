"""Tool 1: the Random Forest failure predictor, wrapped so the LLM can call it."""
import warnings

import joblib
import pandas as pd
from langchain_core.tools import tool

from .config import MODEL_PATH

# Failure-mode flags that exist in the AI4I dataset. They are labels, not sensor readings.
LEAKY_FLAGS = ["TWF", "HDF", "PWF", "OSF", "RNF"]

# Min/max seen in the AI4I 2020 training data. Outside this the model is extrapolating.
TRAIN_RANGES = {
    "air_temp": (295.3, 304.5, "K"),
    "process_temp": (305.7, 313.8, "K"),
    "rpm": (1168, 2886, "rpm"),
    "torque": (3.8, 76.6, "Nm"),
    "tool_wear": (0, 253, "min"),
}

_model = None


def _get_model():
    """Load the pipeline once, on first use."""
    global _model
    if _model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")
        _model = joblib.load(MODEL_PATH)
        expected = list(_model.feature_names_in_)  # raw inputs the pipeline's first step expects
        if any(flag in expected for flag in LEAKY_FLAGS):
            warnings.warn(
                "The loaded model was trained WITH the failure-flag columns "
                "(TWF/HDF/PWF/OSF/RNF). Those are labels, not sensors, so its accuracy is "
                "inflated. Run `python train_model.py` to retrain without them.",
                stacklevel=2,
            )
    return _model


def risk_category(p: float) -> str:
    if p < 0.30:
        return "Low"
    if p <= 0.60:
        return "Medium"
    return "High"


def failure_probabilities(rows: list[dict]) -> list[float]:
    """Batch version used by the live monitor: one model call for the whole fleet.

    rows: dicts with machine_type, air_temp, process_temp, rpm, torque, tool_wear.
    """
    model = _get_model()
    frame = pd.DataFrame(
        {
            "Type": [str(r["machine_type"]).strip().upper() for r in rows],
            "Air temperature [K]": [r["air_temp"] for r in rows],
            "Process temperature [K]": [r["process_temp"] for r in rows],
            "Rotational speed [rpm]": [r["rpm"] for r in rows],
            "Torque [Nm]": [r["torque"] for r in rows],
            "Tool wear [min]": [r["tool_wear"] for r in rows],
        }
    )
    for col in model.feature_names_in_:  # old leaky models still expect the flag columns
        if col not in frame:
            frame[col] = 0
    return [float(p) for p in model.predict_proba(frame[list(model.feature_names_in_)])[:, 1]]


@tool
def predict_machine_failure(
    machine_type: str,
    air_temp: float,
    process_temp: float,
    rpm: float,
    torque: float,
    tool_wear: float,
) -> str:
    """Predict the probability that a machine fails, from its current sensor readings.

    machine_type: 'H', 'M' or 'L' (product quality variant)
    air_temp: air temperature in Kelvin
    process_temp: process temperature in Kelvin
    rpm: rotational speed in rpm
    torque: torque in Nm
    tool_wear: tool wear in minutes
    """
    try:
        machine_type = machine_type.strip().upper()
        if machine_type not in {"H", "M", "L"}:
            return "Error: machine_type must be 'H', 'M' or 'L'. Ask the user which type it is."

        values = {
            "air_temp": air_temp,
            "process_temp": process_temp,
            "rpm": rpm,
            "torque": torque,
            "tool_wear": tool_wear,
        }
        warnings_out = []
        for name, val in values.items():
            lo, hi, unit = TRAIN_RANGES[name]
            if not (lo <= val <= hi):
                warnings_out.append(
                    f"{name}={val} {unit} is outside the training range {lo}-{hi} {unit}"
                )

        model = _get_model()
        row = {
            "Type": machine_type,
            "Air temperature [K]": air_temp,
            "Process temperature [K]": process_temp,
            "Rotational speed [rpm]": rpm,
            "Torque [Nm]": torque,
            "Tool wear [min]": tool_wear,
        }
        # Old leaky models still expect the flag columns; the retrained model does not.
        for col in model.feature_names_in_:
            row.setdefault(col, 0)

        prob = float(model.predict_proba(pd.DataFrame([row]))[:, 1][0])
        out = f"Failure probability: {prob:.1%} | Priority: {risk_category(prob)}"
        if warnings_out:
            out += " | WARNING: " + "; ".join(warnings_out) + ". Treat this prediction as unreliable."
        return out
    except Exception as exc:  # the agent should see a readable error, not crash
        return f"Error while predicting: {exc}"
