"""Rule checker for the four rule-based failure modes of the AI4I 2020 dataset.

Thresholds come from the public dataset description. RNF (random failure) cannot be checked.
Used in two places: as a tool the agent can call (explains WHY), and as a baseline in train_model.py.
"""
import math

from langchain_core.tools import tool

OSF_LIMIT = {"L": 11000, "M": 12000, "H": 13000}  # tool wear x torque, minNm
HDF_GAP_K = 8.6
HDF_RPM = 1380
PWF_LOW, PWF_HIGH = 3500, 9000
TWF_WINDOW_START, TWF_WINDOW_END = 200, 240
NEAR = 0.10  # "near" = within 10% of a limit


def evaluate_rules(machine_type, air_temp, process_temp, rpm, torque, tool_wear):
    """Return {mode: (status, detail)} with status in OK / NEAR / TRIGGERED."""
    t = str(machine_type).strip().upper()
    gap = process_temp - air_temp
    power = torque * rpm * 2 * math.pi / 60
    out = {}

    # Tool wear
    if tool_wear >= TWF_WINDOW_END:
        out["TWF"] = ("TRIGGERED", f"tool wear {tool_wear:.0f} min is past the {TWF_WINDOW_END} min limit")
    elif tool_wear >= TWF_WINDOW_START:
        out["TWF"] = ("NEAR", f"tool wear {tool_wear:.0f} min is inside the {TWF_WINDOW_START}-{TWF_WINDOW_END} min replacement window")
    else:
        out["TWF"] = ("OK", f"tool wear {tool_wear:.0f} min, replacement window starts at {TWF_WINDOW_START}")

    # Heat dissipation: gap below 8.6 K AND rpm below 1380
    if gap < HDF_GAP_K and rpm < HDF_RPM:
        out["HDF"] = ("TRIGGERED", f"temperature gap {gap:.1f} K < {HDF_GAP_K} K and speed {rpm:.0f} rpm < {HDF_RPM} rpm")
    elif gap < HDF_GAP_K * (1 + NEAR) and rpm < HDF_RPM * (1 + NEAR):
        # both conditions must hold for HDF, so "near" means BOTH are within 10% of their limits
        out["HDF"] = ("NEAR", f"gap {gap:.1f} K (limit {HDF_GAP_K}) and speed {rpm:.0f} rpm (limit {HDF_RPM}) are both close")
    else:
        out["HDF"] = ("OK", f"gap {gap:.1f} K, speed {rpm:.0f} rpm")

    # Power outside 3500-9000 W
    if power < PWF_LOW or power > PWF_HIGH:
        out["PWF"] = ("TRIGGERED", f"power {power:.0f} W is outside {PWF_LOW}-{PWF_HIGH} W")
    elif power < PWF_LOW * (1 + NEAR) or power > PWF_HIGH * (1 - NEAR):
        out["PWF"] = ("NEAR", f"power {power:.0f} W is close to the {PWF_LOW}-{PWF_HIGH} W limits")
    else:
        out["PWF"] = ("OK", f"power {power:.0f} W")

    # Overstrain: wear x torque above the variant limit
    limit = OSF_LIMIT.get(t, OSF_LIMIT["L"])
    strain = tool_wear * torque
    if strain > limit:
        out["OSF"] = ("TRIGGERED", f"wear x torque = {strain:.0f} exceeds the type {t} limit of {limit} minNm")
    elif strain > limit * (1 - NEAR):
        out["OSF"] = ("NEAR", f"wear x torque = {strain:.0f} is within 10% of the type {t} limit of {limit} minNm")
    else:
        out["OSF"] = ("OK", f"wear x torque = {strain:.0f} (type {t} limit {limit})")
    return out


def rule_predicts_failure(machine_type, air_temp, process_temp, rpm, torque, tool_wear) -> int:
    """Baseline: failure if any rule is TRIGGERED."""
    res = evaluate_rules(machine_type, air_temp, process_temp, rpm, torque, tool_wear)
    return int(any(status == "TRIGGERED" for status, _ in res.values()))


@tool
def check_failure_rules(
    machine_type: str,
    air_temp: float,
    process_temp: float,
    rpm: float,
    torque: float,
    tool_wear: float,
) -> str:
    """Check the known physical failure conditions (tool wear, heat dissipation, power, overstrain)
    against the sensor readings and say which are triggered or close. Use it together with
    predict_machine_failure to explain WHY a machine is at risk.

    machine_type: 'H', 'M' or 'L'; air_temp and process_temp in Kelvin; rpm; torque in Nm; tool_wear in minutes
    """
    try:
        if str(machine_type).strip().upper() not in OSF_LIMIT:
            return "Error: machine_type must be 'H', 'M' or 'L'."
        res = evaluate_rules(machine_type, air_temp, process_temp, rpm, torque, tool_wear)
        lines = [f"{mode}: {status} - {detail}" for mode, (status, detail) in res.items()]
        flagged = [m for m, (s, _) in res.items() if s != "OK"]
        head = ("Conditions triggered or close: " + ", ".join(flagged)) if flagged else "No failure condition is triggered or close."
        return head + "\n" + "\n".join(lines) + "\n(RNF random failures cannot be checked from sensors.)"
    except Exception as exc:
        return f"Error while checking rules: {exc}"
