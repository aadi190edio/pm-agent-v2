"""Tool 4: remaining useful life (RUL) of NASA C-MAPSS FD002 turbofan engines.

HOW THE SAVED MODEL WORKS
models/cmapss_v2_FD002.joblib is a dict: config, a fitted `Features` object, a
HistGradientBoostingRegressor, safety margins and the winning model name. The regressor does not
take raw sensors. It takes 180 engineered features per engine, built from that engine's recent history:
  21 raw sensors | 21 regime-normalised z-scores | mean/std/slope of both over the last 15 cycles
  | cycles elapsed | one-hot of the operating regime (altitude bin + mach bin)

WHAT IS RECONSTRUCTED (important)
The `Features` class lives in a package called `v2_cmaps` that was not given to us, so this module
rebuilds the same 180 features from the fitted state stored in the file (per-regime reference means
and stds, global stats, the one-hot encoder). The column names and order are checked against the
model, but exact formulas (std ddof, slope definition, zero-std handling) are inferred.
Run `python verify_rul.py` to score the rebuild on test_FD002 with the real RUL labels.
If the original `v2_cmaps` package is importable it is used for loading instead of the shim below.
"""
import json
import sys
import types
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from langchain_core.tools import tool

from .config import (
    CMAPSS_DATA_PATH,
    RUL_HIGH_CYCLES,
    RUL_MEDIUM_CYCLES,
    RUL_MODEL_PATH,
    RUL_REPORT_PATH,
)

# NASA C-MAPSS .txt layout: unit, cycle, 3 operating settings, 21 sensors (26 columns)
RAW_COLUMNS = ["machine_id", "cycle", "altitude", "mach", "tra"] + [f"sensor_{i}" for i in range(1, 22)]
STD_FLOOR = 1e-6          # per-regime std below this means "constant sensor": z is set to ~0
UNKNOWN_REGIME_DIST = 1.5  # in bin widths; farther than this from every known regime = unfamiliar


class _LegacyFeatures:
    """Stand-in for v2_cmaps.features.Features. Only holds the saved state; we never call methods on it."""


def _install_shim():
    try:
        import v2_cmaps.features  # noqa: F401  (the real package is present: use it)
        return
    except ImportError:
        pass
    pkg = types.ModuleType("v2_cmaps")
    pkg.__path__ = []
    mod = types.ModuleType("v2_cmaps.features")
    mod.Features = _LegacyFeatures
    pkg.features = mod
    sys.modules["v2_cmaps"] = pkg
    sys.modules["v2_cmaps.features"] = mod


_bundle = None


def load_bundle():
    """Load the joblib once and unpack what we need."""
    global _bundle
    if _bundle is None:
        if not RUL_MODEL_PATH.exists():
            raise FileNotFoundError(f"RUL model not found: {RUL_MODEL_PATH}")
        _install_shim()
        raw = joblib.load(RUL_MODEL_PATH)
        state = dict(vars(raw["features"]))
        cfg = raw["config"]
        widths = [cfg["regime_bin_widths"][c] for c in cfg["regimes"]]
        centres = {k: tuple(float(v) * w for v, w in zip(k, widths)) for k in state["references"]}
        _bundle = {
            "cfg": cfg,
            "est": raw["estimator"],
            "state": state,
            "margin": float(raw["margins"][0]),
            "per_regime_margin": raw["margins"][1],
            "widths": widths,
            "centres": centres,
        }
    return _bundle


def load_telemetry(path: Path = CMAPSS_DATA_PATH) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Telemetry file not found: {path}")
    if path.suffix.lower() == ".txt":
        return pd.read_csv(path, sep=r"\s+", header=None, usecols=range(26), names=RAW_COLUMNS)
    return pd.read_csv(path)  # a csv must already use the RAW_COLUMNS names


def _assign_regimes(h: pd.DataFrame, b):
    """Snap every row to the nearest KNOWN regime. Safer than re-rounding noisy settings."""
    cols, widths = b["cfg"]["regimes"], np.array(b["widths"])
    keys = list(b["centres"])
    centres = np.array([b["centres"][k] for k in keys])
    pts = h[cols].to_numpy(float)
    d = np.sqrt((((pts[:, None, :] - centres[None, :, :]) / widths) ** 2).sum(axis=2))
    return [keys[i] for i in d.argmin(axis=1)], d.min(axis=1)


def build_features(history: pd.DataFrame, b=None):
    """One engine's full history -> a 1 x 180 feature row for its latest cycle."""
    b = b or load_bundle()
    cfg, st = b["cfg"], b["state"]
    sensors, w, tcol = cfg["sensors"], cfg["window"], cfg["time"]

    h = history.sort_values(tcol).reset_index(drop=True)
    if len(h) < w:
        raise ValueError(f"needs at least {w} cycles of history, got {len(h)}")

    keys, dist = _assign_regimes(h, b)
    refs = st["references"]
    g_mu, g_sd = st["global_mean"][sensors].to_numpy(float), st["global_std"][sensors].to_numpy(float)
    mu = np.vstack([refs[k][0][sensors].to_numpy(float) if k in refs else g_mu for k in keys])
    sd = np.vstack([refs[k][1][sensors].to_numpy(float) if k in refs else g_sd for k in keys])
    sd = np.where(~np.isfinite(sd) | (sd < STD_FLOOR), 1.0, sd)

    X = h[sensors].to_numpy(float)
    Z = (X - mu) / sd
    Xw, Zw = X[-w:], Z[-w:]
    t = h[tcol].to_numpy(float)[-w:]
    tc = t - t.mean()

    def slope(a):
        return (tc[:, None] * (a - a.mean(axis=0))).sum(axis=0) / (tc**2).sum()

    blocks = {
        "": X[-1], "z:": Z[-1],
        "mean:": Xw.mean(0), "mean:z:": Zw.mean(0),
        "std:": Xw.std(0, ddof=1), "std:z:": Zw.std(0, ddof=1),
        "slope:": slope(Xw), "slope:z:": slope(Zw),
    }
    row = {}
    for prefix, vals in blocks.items():
        for s, v in zip(sensors, vals):
            row[f"{prefix}{s}"] = float(v)
    row["elapsed"] = float(h[tcol].iloc[-1] - h[tcol].iloc[0])

    onehot = st["encoder"].transform(pd.DataFrame([list(keys[-1])], columns=cfg["regimes"]))
    for i, v in enumerate(np.asarray(onehot).ravel()):
        row[f"regime:{i}"] = float(v)

    cols = list(b["est"].feature_names_in_)
    missing = [c for c in cols if c not in row]
    if missing:
        raise RuntimeError(f"feature rebuild is missing columns the model expects: {missing[:5]}")
    info = {
        "regime": keys[-1],
        "regime_distance": float(dist[-1]),
        "cycle": int(h[tcol].iloc[-1]),
        "altitude": float(h["altitude"].iloc[-1]),
        "mach": float(h["mach"].iloc[-1]),
    }
    return pd.DataFrame([row])[cols], info


def predict_rul(history: pd.DataFrame) -> dict:
    b = load_bundle()
    X, info = build_features(history, b)
    cap = float(b["cfg"]["rul_cap"])
    rul = float(np.clip(b["est"].predict(X)[0], 0, cap))
    # Per-regime margins in the file are all 0, so the global margin is what applies.
    margin = float(b["per_regime_margin"].get(info["regime"], 0) or b["margin"])
    return {"rul": rul, "conservative": max(rul - margin, 0.0), "margin": margin, "cap": cap, **info}


_telemetry = None


def _get_telemetry():
    global _telemetry
    if _telemetry is None:
        _telemetry = load_telemetry()
    return _telemetry


def _verification_note() -> str:
    if RUL_REPORT_PATH.exists():
        try:
            rep = json.loads(RUL_REPORT_PATH.read_text())
            if rep.get("ok"):
                return f"Pipeline check on test_FD002: RMSE {rep['rmse_estimate']:.1f} cycles."
            return "WARNING: verify_rul.py found the feature rebuild unreliable. Do not trust this number."
        except Exception:
            pass
    return "NOTE: feature pipeline rebuilt without the original source and not yet verified (run verify_rul.py)."


@tool
def predict_remaining_life(machine_id: int) -> str:
    """Estimate the remaining useful life (RUL, in operating cycles) of a turbofan ENGINE.

    Use this only when the user gives an engine/unit ID (a number) from the engine telemetry data.
    It reads that engine's stored sensor history itself, so do NOT ask the user for sensor values.
    Do not use it for workshop machines described by type, rpm, torque and tool wear: use
    predict_machine_failure for those.

    machine_id: the engine/unit number in the telemetry data
    """
    try:
        tel = _get_telemetry()
        ids = tel["machine_id"]
        hist = tel[ids == int(machine_id)]
        if hist.empty:
            return f"Error: no engine with id {machine_id}. Available ids run from {ids.min()} to {ids.max()}."
        r = predict_rul(hist)

        at_cap = r["rul"] >= r["cap"] - 1
        est = f"{r['cap']:.0f}+ cycles (at the model's cap, the engine looks healthy)" if at_cap else f"{r['rul']:.0f} cycles"
        cons = r["conservative"]
        priority = "High" if cons <= RUL_HIGH_CYCLES else ("Medium" if cons <= RUL_MEDIUM_CYCLES else "Low")
        out = (
            f"Engine {int(machine_id)} at cycle {r['cycle']}: estimated RUL {est}; "
            f"conservative RUL {cons:.0f} cycles (estimate minus a {r['margin']:.1f}-cycle safety margin) | "
            f"Priority: {priority} | operating point altitude {r['altitude']:.0f}, mach {r['mach']:.2f}."
        )
        if r["regime_distance"] > UNKNOWN_REGIME_DIST:
            out += " WARNING: this operating condition is far from every training regime, so treat the estimate as unreliable."
        return out + " " + _verification_note()
    except Exception as exc:
        return f"Error while estimating RUL: {exc}"
