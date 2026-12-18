"""Train the failure model on sensor data only and report honest results.

What this script does differently from the original notebook:
  1. Drops TWF/HDF/PWF/OSF/RNF (they are the failure labels split by cause, i.e. the answer).
  2. Adds three physics-motivated features inside the Pipeline (temp_diff, power_w, wear_x_torque).
  3. Scores with 5-fold cross-validation on out-of-fold predictions, not one lucky split.
  4. Compares against a rule-based baseline and against the same model without engineered features.
  5. Checks that the Low/Medium/High risk bands mean something (actual failure rate per band).

Needs data/ai4i2020.csv. Run:  python train_model.py
Writes models/rf_predictive_maintenance.pkl and models/training_report.txt
"""
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score, brier_score_loss, f1_score, precision_score,
    recall_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from pm_agent.config import DATASET_PATH, MODEL_PATH
from pm_agent.features import ENGINEERED, RAW_FEATURES, add_features
from pm_agent.rules import rule_predicts_failure

TARGET = "Machine failure"
LEAKY = ["TWF", "HDF", "PWF", "OSF", "RNF"]
SEED = 42
REPORT = []


def log(line=""):
    print(line)
    REPORT.append(line)


def build_model(engineered: bool) -> Pipeline:
    numeric = [c for c in RAW_FEATURES if c != "Type"] + (ENGINEERED if engineered else [])
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["Type"]),
    ])
    steps = []
    if engineered:
        steps.append(("features", FunctionTransformer(add_features, validate=False)))
    steps += [
        ("preprocessor", pre),
        # No class_weight on purpose: it inflates probabilities, and the agent reads them as risk.
        ("classifier", RandomForestClassifier(
            n_estimators=400, min_samples_leaf=2, random_state=SEED, n_jobs=-1)),
    ]
    return Pipeline(steps)


def scores(y, prob, thr):
    pred = (prob >= thr).astype(int)
    return (f"precision {precision_score(y, pred, zero_division=0):.3f} | "
            f"recall {recall_score(y, pred):.3f} | F1 {f1_score(y, pred):.3f}")


def main():
    if not DATASET_PATH.exists():
        raise SystemExit(f"Put the AI4I 2020 csv at {DATASET_PATH} first.")
    df = pd.read_csv(DATASET_PATH)
    y = df[TARGET].astype(int)
    X = df[RAW_FEATURES]  # sensors + Type only. Leaky columns are never selected.
    log(f"Rows: {len(df)} | failures: {y.sum()} ({y.mean():.2%})")
    log(f"Features used: {RAW_FEATURES}  (+ engineered inside the pipeline: {ENGINEERED})")
    log(f"Left out on purpose: {LEAKY}\n")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof = {}
    for name, eng in [("RF raw features only", False), ("RF + engineered features", True)]:
        oof[name] = cross_val_predict(build_model(eng), X, y, cv=cv, method="predict_proba")[:, 1]

    rule_pred = df.apply(lambda r: rule_predicts_failure(
        r["Type"], r["Air temperature [K]"], r["Process temperature [K]"],
        r["Rotational speed [rpm]"], r["Torque [Nm]"], r["Tool wear [min]"]), axis=1).astype(int)

    log("=== 5-fold out-of-fold results (every row scored by a model that never saw it) ===")
    log(f"Rule baseline (any rule triggered)      : precision {precision_score(y, rule_pred):.3f} | "
        f"recall {recall_score(y, rule_pred):.3f} | F1 {f1_score(y, rule_pred):.3f}")
    for name, prob in oof.items():
        log(f"\n{name}")
        log(f"  ROC-AUC {roc_auc_score(y, prob):.3f} | PR-AUC {average_precision_score(y, prob):.3f} | "
            f"Brier {brier_score_loss(y, prob):.4f}")
        log(f"  at threshold 0.30: {scores(y, prob, 0.30)}")
        log(f"  at threshold 0.50: {scores(y, prob, 0.50)}")

    best = oof["RF + engineered features"]
    bands = pd.cut(best, [-0.01, 0.30, 0.60, 1.01], labels=["Low (<30%)", "Medium (30-60%)", "High (>60%)"])
    table = pd.DataFrame({"band": bands, "failed": y}).groupby("band", observed=True)["failed"].agg(["count", "mean"])
    log("\n=== Do the risk bands mean something? (actual failure rate inside each band) ===")
    for band, row in table.iterrows():
        log(f"  {band:16s} rows {int(row['count']):5d} | actual failure rate {row['mean']:.1%}")

    model = build_model(True).fit(X, y)  # final model uses all rows
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    (MODEL_PATH.parent / "training_report.txt").write_text("\n".join(REPORT), encoding="utf-8")
    log(f"\nSaved model -> {MODEL_PATH}\nSaved report -> {MODEL_PATH.parent / 'training_report.txt'}")


if __name__ == "__main__":
    main()
