"""Turns raw readings into a judgement about each asset. No LLM here: this must be fast, repeatable and explainable.

For a workshop machine four independent checks run, and the worst one decides the status:
  1. Physical rules   (rules.py)  TRIGGERED -> CRITICAL, NEAR -> WARNING
  2. ML probability   (the Random Forest)  >=60% -> CRITICAL, >=30% -> WARNING
  3. Trend forecast   tool wear closing in on a limit -> WATCH
  4. Anomaly check    a signal far from its own recent baseline -> WATCH
For an engine: remaining useful life (conservative figure) against the configured bands.

Statuses: OK < WATCH < WARNING < CRITICAL  (UNKNOWN = could not be assessed, counts as OK for ranking)
"""
import math
import time
from dataclasses import dataclass, field

import numpy as np

from .config import (
    ANOMALY_Z,
    PROB_CRITICAL,
    PROB_WARNING,
    RUL_HIGH_CYCLES,
    RUL_MEDIUM_CYCLES,
    RUL_WATCH_CYCLES,
    SMOOTH_N,
    WATCH_WEAR_MARGIN,
)
from .rules import OSF_LIMIT, TWF_WINDOW_END, TWF_WINDOW_START, evaluate_rules

STATUS_ORDER = {"UNKNOWN": 0, "OK": 0, "WATCH": 1, "WARNING": 2, "CRITICAL": 3}
ACTION = {
    "CRITICAL": "stop or isolate the asset and inspect before restarting",
    "WARNING": "schedule maintenance soon",
    "WATCH": "keep monitoring",
    "OK": "no action",
    "UNKNOWN": "check the data feed",
}
ENGINE_ACTION = {
    "CRITICAL": "withdraw the engine from service and schedule an overhaul",
    "WARNING": "plan an overhaul within the remaining cycles",
    "WATCH": "keep monitoring",
    "OK": "no action",
    "UNKNOWN": "check the data feed",
}


def action_for(a) -> str:
    return (ENGINE_ACTION if a.kind == "engine" else ACTION)[a.status]


# smallest believable change per signal, so a perfectly flat baseline does not give absurd z-scores
Z_FLOOR = {"torque": 0.5, "rpm": 5.0, "process_temp": 0.05, "air_temp": 0.05, "gap": 0.05}


@dataclass
class Assessment:
    asset_id: str
    kind: str
    ts: float
    status: str = "OK"
    reasons: list = field(default_factory=list)    # [(severity, text)]
    signals: dict = field(default_factory=dict)    # smoothed latest values
    prob: float | None = None                       # ML failure probability (machines)
    rules: dict = field(default_factory=dict)      # mode -> (status, detail)
    forecast: dict = field(default_factory=dict)
    anomalies: list = field(default_factory=list)
    rul: dict | None = None                         # engines
    notes: list = field(default_factory=list)

    def top_reasons(self, n=3) -> list[str]:
        ordered = sorted(self.reasons, key=lambda r: -STATUS_ORDER[r[0]])
        return [t for _, t in ordered[:n]]

    def flagged_rules(self) -> list[str]:
        return [f"{m} {s}" for m, (s, _) in self.rules.items() if s != "OK"]


def worst(reasons) -> str:
    return max((s for s, _ in reasons), key=lambda s: STATUS_ORDER[s], default="OK")


class Analyzer:
    def __init__(self, store, smooth_n: int = SMOOTH_N):
        self.store = store
        self.smooth_n = smooth_n
        self._rul_cache: dict[str, tuple[int, dict]] = {}
        self.rul_history: dict[str, list] = {}   # asset -> [(cycle, estimate, conservative)]
        self._ml_error: str | None = None
        self._ml_retry_at = 0.0

    # ------------------------------------------------------------------ public
    def assess_all(self) -> dict[str, Assessment]:
        out: dict[str, Assessment] = {}
        machines = [a for a, k in self.store.assets().items() if k == "machine" and self.store.latest(a)]
        if machines:
            out.update(self._assess_machines(machines))
        for aid, kind in self.store.assets().items():
            if kind == "engine" and self.store.latest(aid):
                out[aid] = self._assess_engine(aid)
        return out

    def assess_one(self, asset_id: str) -> Assessment | None:
        return self.assess_all().get(asset_id)

    def forget(self):
        """Called when the factory is restarted: old engine results no longer apply."""
        self._rul_cache.clear()
        self.rul_history.clear()

    @property
    def ml_note(self) -> str | None:
        return self._ml_error

    def warm_up(self, include_rul: bool = False) -> float:
        """Do the slow one-time work (imports, loading the model files) NOW, so the first alerts are not late.
        On a cold start (antivirus, OneDrive, slow disk) this can take several seconds. Returns the seconds spent."""
        t0 = time.time()
        try:
            from .tools import failure_probabilities

            failure_probabilities([dict(machine_type="L", air_temp=300.0, process_temp=310.0, rpm=1500.0, torque=40.0, tool_wear=50.0)])
            self._ml_error = None
        except Exception as exc:
            self._ml_error = f"ML failure model unavailable ({exc}); using physical rules only"
            self._ml_retry_at = time.time() + 60
        if include_rul:
            try:
                from .rul import load_bundle

                load_bundle()
            except Exception:
                pass  # reported per engine when it is assessed
        return time.time() - t0

    # ---------------------------------------------------------------- machines
    def _signals(self, aid: str) -> tuple[dict, list]:
        recent = self.store.recent(aid, 90)
        tail = recent[-self.smooth_n:]
        pick = lambda key: float(np.median([r.values[key] for r in tail]))
        sig = {
            "type": tail[-1].values["type"],
            "air_temp": pick("air_temp"),
            "process_temp": pick("process_temp"),
            "rpm": pick("rpm"),
            "torque": pick("torque"),
            "tool_wear": float(tail[-1].values["tool_wear"]),
        }
        sig["gap"] = sig["process_temp"] - sig["air_temp"]
        sig["power_w"] = sig["torque"] * sig["rpm"] * 2 * math.pi / 60
        return sig, recent

    def _probabilities(self, sigs: dict) -> dict:
        if self._ml_error and time.time() < self._ml_retry_at:
            return {}
        try:
            from .tools import failure_probabilities

            ids = list(sigs)
            rows = [dict(machine_type=sigs[a]["type"], air_temp=sigs[a]["air_temp"], process_temp=sigs[a]["process_temp"],
                         rpm=sigs[a]["rpm"], torque=sigs[a]["torque"], tool_wear=sigs[a]["tool_wear"]) for a in ids]
            self._ml_error = None
            return dict(zip(ids, failure_probabilities(rows)))
        except Exception as exc:
            self._ml_error = f"ML failure model unavailable ({exc}); using physical rules only"
            self._ml_retry_at = time.time() + 60
            return {}

    def _assess_machines(self, ids: list[str]) -> dict[str, Assessment]:
        data = {a: self._signals(a) for a in ids}
        probs = self._probabilities({a: d[0] for a, d in data.items()})
        out = {}
        for aid, (sig, recent) in data.items():
            a = Assessment(aid, "machine", recent[-1].ts, signals=sig)
            a.rules = evaluate_rules(sig["type"], sig["air_temp"], sig["process_temp"], sig["rpm"], sig["torque"], sig["tool_wear"])
            for mode, (st, detail) in a.rules.items():
                if st == "TRIGGERED":
                    a.reasons.append(("CRITICAL", f"{mode} rule TRIGGERED: {detail}"))
                elif st == "NEAR":
                    a.reasons.append(("WARNING", f"{mode} rule NEAR: {detail}"))
            if aid in probs:
                a.prob = probs[aid]
                if a.prob >= PROB_CRITICAL:
                    a.reasons.append(("CRITICAL", f"ML failure probability {a.prob:.0%} (High)"))
                elif a.prob >= PROB_WARNING:
                    a.reasons.append(("WARNING", f"ML failure probability {a.prob:.0%} (Medium)"))
            elif self._ml_error:
                a.notes.append(self._ml_error)
            a.forecast = self._forecast(sig, recent)
            self._forecast_reasons(a)
            a.anomalies = self._anomalies(recent)
            for text in a.anomalies:
                a.reasons.append(("WATCH", text))
            a.status = worst(a.reasons)
            out[aid] = a
        return out

    @staticmethod
    def _forecast(sig: dict, recent: list) -> dict:
        """Where tool wear is heading, from the trend of the current tool (a tool change resets the trend)."""
        wear = np.array([r.values["tool_wear"] for r in recent], float)
        ts = np.array([r.ts for r in recent], float)
        resets = np.where(np.diff(wear) < -1.0)[0]
        if len(resets):
            wear, ts = wear[resets[-1] + 1:], ts[resets[-1] + 1:]
        fc = {}
        if len(wear) >= 6 and ts[-1] > ts[0]:
            per_min = float(np.polyfit(ts - ts[0], wear, 1)[0]) * 60.0   # tool-minutes added per real minute
            fc["wear_per_real_min"] = per_min
        else:
            per_min = None
        now_wear, limit = sig["tool_wear"], OSF_LIMIT.get(sig["type"], OSF_LIMIT["L"])

        def eta(remaining):  # real minutes until `remaining` more tool-minutes accumulate
            return remaining / per_min if per_min and per_min > 0.05 else None

        if now_wear < TWF_WINDOW_START:
            fc["to_twf_window"] = TWF_WINDOW_START - now_wear
            fc["eta_twf_window_min"] = eta(fc["to_twf_window"])
        if now_wear < TWF_WINDOW_END:
            fc["to_twf_limit"] = TWF_WINDOW_END - now_wear
            fc["eta_twf_limit_min"] = eta(fc["to_twf_limit"])
        if sig["torque"] > 1:
            osf_wear = limit / sig["torque"]
            if osf_wear > now_wear:
                fc["to_osf"] = osf_wear - now_wear
                fc["eta_osf_min"] = eta(fc["to_osf"])
                fc["osf_wear"] = osf_wear
        return fc

    @staticmethod
    def _forecast_reasons(a: Assessment):
        fc = a.forecast
        twf = fc.get("to_twf_window")
        if twf is not None and twf <= WATCH_WEAR_MARGIN and a.rules["TWF"][0] == "OK":
            when = f" (about {fc['eta_twf_window_min']:.1f} min of real time at the current pace)" if fc.get("eta_twf_window_min") else ""
            a.reasons.append(("WATCH", f"tool wear {a.signals['tool_wear']:.0f} min: the {TWF_WINDOW_START} min replacement window is {twf:.0f} tool-min away{when}"))
        osf = fc.get("to_osf")
        if osf is not None and osf <= WATCH_WEAR_MARGIN and a.rules["OSF"][0] == "OK":
            a.reasons.append(("WATCH", f"at {a.signals['torque']:.0f} Nm the overstrain limit is reached at {fc['osf_wear']:.0f} min of wear, only {osf:.0f} tool-min away"))

    def _anomalies(self, recent: list) -> list[str]:
        """Compare the last few readings with the machine's own history before them."""
        n = self.smooth_n
        if len(recent) < n + 20:
            return []
        base, cur = recent[:-n], recent[-n:]
        found = []
        series = {
            "torque": lambda r: r.values["torque"],
            "rpm": lambda r: r.values["rpm"],
            "process_temp": lambda r: r.values["process_temp"],
            "gap": lambda r: r.values["process_temp"] - r.values["air_temp"],
        }
        for name, get in series.items():
            b = np.array([get(r) for r in base[-60:]], float)
            c = float(np.median([get(r) for r in cur]))
            sd = max(float(b.std()), Z_FLOOR[name])
            z = (c - float(b.mean())) / sd
            if abs(z) >= ANOMALY_Z:
                label = "temperature gap" if name == "gap" else name.replace("_", " ")
                found.append(f"{label} is {abs(z):.1f} std-devs {'above' if z > 0 else 'below'} its recent baseline "
                             f"(now {c:.1f}, baseline {b.mean():.1f})")
        return found

    # ----------------------------------------------------------------- engines
    def _assess_engine(self, aid: str) -> Assessment:
        latest = self.store.latest(aid)
        cycle = int(latest.values["cycle"])
        a = Assessment(aid, "engine", latest.ts, signals={"cycle": cycle})
        cached = self._rul_cache.get(aid)
        try:
            if cached and cached[0] == cycle:
                r = cached[1]
            else:
                from .rul import predict_rul

                r = predict_rul(self.store.engine_history(aid))
                self._rul_cache[aid] = (cycle, r)
                self.rul_history.setdefault(aid, []).append((cycle, r["rul"], r["conservative"]))
        except Exception as exc:
            a.status = "UNKNOWN"
            a.notes.append(f"RUL could not be estimated: {exc}")
            return a
        a.rul = r
        at_cap = r["rul"] >= r["cap"] - 1
        cons = r["conservative"]
        est = f"{r['cap']:.0f}+" if at_cap else f"{r['rul']:.0f}"
        if not at_cap or cons <= RUL_WATCH_CYCLES:
            text = f"remaining life {est} cycles (conservative {cons:.0f}) at cycle {cycle}"
            if cons <= RUL_HIGH_CYCLES:
                a.reasons.append(("CRITICAL", text + f", at or below the {RUL_HIGH_CYCLES}-cycle limit"))
            elif cons <= RUL_MEDIUM_CYCLES:
                a.reasons.append(("WARNING", text + f", at or below {RUL_MEDIUM_CYCLES} cycles"))
            elif cons <= RUL_WATCH_CYCLES:
                a.reasons.append(("WATCH", text + f", at or below {RUL_WATCH_CYCLES} cycles"))
        if r.get("regime_distance", 0) > 1.5:
            a.notes.append("operating condition far from every training regime: RUL estimate may be unreliable")
        a.status = worst(a.reasons)
        return a
