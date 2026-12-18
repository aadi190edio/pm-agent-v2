"""Check that the rebuilt RUL feature pipeline actually works, using real labels.

Needs two NASA C-MAPSS files in data/cmapss/:
  test_FD002.txt   sensor history of the test engines
  RUL_FD002.txt    the true remaining life of each test engine at its last recorded cycle

For every engine we predict RUL at its last cycle and compare with the truth. Because the model was
trained with RUL capped at 125, the truth is capped at 125 as well. A model that only guesses the
average gets a certain RMSE; if the rebuilt pipeline cannot beat that clearly, something is wrong.

Run:  python verify_rul.py      Writes models/rul_verification.json (read by the agent tool).
"""
import json

import numpy as np

from pm_agent.config import CMAPSS_DATA_PATH, RUL_LABELS_PATH, RUL_REPORT_PATH
from pm_agent.rul import load_bundle, load_telemetry, predict_rul


def nasa_score(d):
    """NASA asymmetric score: late predictions (d > 0) cost more than early ones."""
    d = np.asarray(d, float)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)))


def main():
    for p in (CMAPSS_DATA_PATH, RUL_LABELS_PATH):
        if not p.exists():
            raise SystemExit(f"Missing {p}. Copy it from the NASA C-MAPSS download into data/cmapss/.")
    tel = load_telemetry()
    cap = float(load_bundle()["cfg"]["rul_cap"])
    ids = sorted(tel["machine_id"].unique())
    truth = np.loadtxt(RUL_LABELS_PATH).ravel()
    if len(truth) != len(ids):
        raise SystemExit(f"{len(ids)} engines in telemetry but {len(truth)} labels.")
    y = np.minimum(truth, cap)

    est, cons = [], []
    for i in ids:
        r = predict_rul(tel[tel["machine_id"] == i])
        est.append(r["rul"])
        cons.append(r["conservative"])
    est, cons = np.array(est), np.array(cons)

    baseline = float(np.sqrt(np.mean((y - y.mean()) ** 2)))  # RMSE of always guessing the mean
    print(f"{len(ids)} engines | always-guess-the-mean baseline RMSE: {baseline:.1f} cycles\n")
    report = {"engines": len(ids), "baseline_rmse": baseline}
    for name, p in [("estimate", est), ("conservative", cons)]:
        d = p - y
        rmse = float(np.sqrt(np.mean(d**2)))
        print(f"{name:13s} RMSE {rmse:6.1f} | NASA score {nasa_score(d):10.0f} | predicted too late: {(d > 0).mean():.0%}")
        report[f"rmse_{name}"] = rmse
        report[f"nasa_{name}"] = nasa_score(d)
        report[f"late_share_{name}"] = float((d > 0).mean())

    report["ok"] = report["rmse_estimate"] < 0.75 * baseline
    verdict = ("The rebuilt pipeline learns real signal." if report["ok"]
               else "NOT OK: the rebuild does not clearly beat the baseline. The feature formulas probably differ "
                    "from the original v2_cmaps code. Ask whoever trained it for features.py.")
    print("\n" + verdict)
    print("The conservative column should lower the 'too late' share and the NASA score vs the estimate; "
          "if it does not, the margin is not meant to be subtracted that way.")
    RUL_REPORT_PATH.write_text(json.dumps(report, indent=2))
    print(f"Saved -> {RUL_REPORT_PATH}")


if __name__ == "__main__":
    main()
