"""The plant: a simulated factory that produces telemetry continuously.

Two kinds of asset:
  * Workshop machines (AI4I-style): type L/M/H, air temp, process temp, rpm, torque, tool wear.
    Each machine has its own operating point, noise and tool life. Faults can be injected
    (by hand with /inject, or at random) so there is always something to detect.
  * Turbofan engines: real recorded NASA C-MAPSS FD002 flights, replayed one cycle at a time.
    Only used if data/cmapss/test_FD002.txt exists.

TIME COMPRESSION: one tick (default 2 s) adds FACTORY_SIM_MIN_PER_TICK minutes of tool wear (default 1),
so a tool ages 30 minutes per real minute. That is what makes events happen while you watch.
To plug in a REAL plant, replace Factory with anything that calls store.add_reading(Reading(...)) with
the same value names (see README, "Connecting real telemetry").
"""
import math
import random
import threading
import time

import numpy as np

from .config import (
    CMAPSS_DATA_PATH,
    ENGINE_REPLAY_CYCLES,
    ENGINE_TICKS_PER_CYCLE,
    FACTORY_AUTO_FAULT_MEAN_TICKS,
    FACTORY_AUTO_FAULTS,
    FACTORY_N_ENGINES,
    FACTORY_N_MACHINES,
    FACTORY_SEED,
    FACTORY_SIM_MIN_PER_TICK,
    FACTORY_TICK_SECONDS,
    RUL_LABELS_PATH,
)
from .store import Reading, Store

FAULTS = {
    "overstrain": "torque climbs until power passes the 9000 W limit (power / overstrain failure)",
    "heat": "cooling degrades: temperature gap shrinks and speed drops (heat dissipation failure)",
    "wear": "tool wears 8x faster than normal (tool wear failure)",
}
RAMP_TICKS = 10      # a fault builds up over this many ticks instead of appearing instantly
WARMUP_TICKS = 25    # no random faults while the monitors are still building baselines


class SimMachine:
    def __init__(self, asset_id: str, mtype: str, rng: np.random.Generator, wear_per_tick: float):
        self.asset_id, self.type, self.rng, self.wear_per_tick = asset_id, mtype, rng, wear_per_tick
        self.rpm_set = rng.uniform(1430, 1620)
        self.torque_set = rng.uniform(28, 42)
        self.air_offset = rng.uniform(-0.8, 0.8)
        self.gap_base = rng.uniform(9.9, 10.4)
        self.wear = rng.uniform(40, 200)          # fleet is at different stages of tool life
        self.change_at = max(self.wear + 10, rng.uniform(205, 265))  # operator swaps the tool around here
        self.fault: dict | None = None

    # ---- faults
    def inject(self, kind: str, duration: int | None):
        self.fault = {"type": kind, "age": 0, "duration": duration}

    def _factor(self) -> float:
        f = self.fault
        if not f:
            return 0.0
        up = min(1.0, f["age"] / RAMP_TICKS)
        if f["duration"] is not None and f["age"] > f["duration"]:
            return max(0.0, min(up, 1.0 - (f["age"] - f["duration"]) / RAMP_TICKS))
        return up

    def service(self):
        """Maintenance performed: new tool, fault gone."""
        self.wear = float(self.rng.uniform(0, 3))
        self.change_at = float(self.rng.uniform(205, 265))
        self.fault = None

    # ---- one tick
    def step(self, ambient: float) -> tuple[dict, list[str]]:
        notes, rng = [], self.rng
        k, f = self._factor(), self.fault
        rate = self.wear_per_tick * rng.uniform(0.9, 1.1)
        if f and f["type"] == "wear":
            rate *= 1 + 7 * k
        self.wear += rate
        if self.wear >= self.change_at:
            notes.append(f"operator replaced the tool at {self.wear:.0f} min of wear")
            self.wear = float(rng.uniform(0, 3))
            self.change_at = float(rng.uniform(205, 265))

        air = ambient + self.air_offset + rng.normal(0, 0.12)
        gap = self.gap_base + rng.normal(0, 0.12)
        rpm = self.rpm_set + rng.normal(0, 18)
        torque = self.torque_set + rng.normal(0, 3.0)
        if f:
            if f["type"] == "overstrain":
                # push power ~10% past the 9000 W limit at the current speed (never less than +24 Nm)
                need = 9900 * 60 / (2 * math.pi * max(rpm, 1000)) - self.torque_set
                torque += max(24.0, need) * k
            elif f["type"] == "heat":
                gap += (7.0 - self.gap_base) * k
                rpm += (1290 - self.rpm_set) * k
            f["age"] += 1
            if f["duration"] is not None and f["age"] > f["duration"] + RAMP_TICKS:
                self.fault = None
        values = {
            "type": self.type,
            "air_temp": round(air, 2),
            "process_temp": round(air + gap, 2),
            "rpm": round(rpm, 1),
            "torque": round(max(torque, 0.5), 1),
            "tool_wear": round(self.wear, 1),
        }
        return values, notes


class EngineReplay:
    """Replays recorded C-MAPSS engines. Raises FileNotFoundError if the NASA file is not there."""

    def __init__(self, n_engines: int, rng: np.random.Generator):
        from .rul import load_telemetry  # local import: keeps telemetry importable without the RUL stack

        df = load_telemetry(CMAPSS_DATA_PATH)
        ids = sorted(int(i) for i in df["machine_id"].unique())
        chosen = self._pick(ids, n_engines)
        self.engines = {}
        for uid in chosen:
            rows = df[df["machine_id"] == uid].sort_values("cycle")
            start = max(15, len(rows) - ENGINE_REPLAY_CYCLES)
            recs = [{k: (int(v) if k in ("machine_id", "cycle") else float(v)) for k, v in r.items()}
                    for r in rows.to_dict("records")]
            self.engines[f"ENG-{uid:03d}"] = {"unit": uid, "pre": recs[:start], "queue": recs[start:], "ended": False}

    @staticmethod
    def _pick(ids: list[int], n: int) -> list[int]:
        """Spread the demo engines from 'nearly failed' to 'healthy' when the answer key is around,
        otherwise spread them evenly over the id range. (Only used to choose WHICH engines to replay.)"""
        n = max(1, min(n, len(ids)))
        try:
            labels = np.loadtxt(RUL_LABELS_PATH).ravel()
            if len(labels) == len(ids):
                order = [ids[i] for i in np.argsort(labels)]
                pos = np.linspace(0, 0.9, n)
                return [order[int(p * (len(order) - 1))] for p in pos]
        except OSError:
            pass
        return [ids[int(i * (len(ids) - 1) / max(n - 1, 1))] for i in range(n)]

    def register(self, store: Store):
        for aid, e in self.engines.items():
            store.register_asset(aid, "engine", {"unit": e["unit"]})
            store.preload_engine_history(aid, e["pre"])

    def step(self, tick: int, now: float) -> tuple[list[Reading], list[tuple[str, str]]]:
        out, notes = [], []
        if tick % ENGINE_TICKS_PER_CYCLE:
            return out, notes
        for aid, e in self.engines.items():
            if e["queue"]:
                out.append(Reading(aid, "engine", now, tick, e["queue"].pop(0)))
            elif not e["ended"]:
                e["ended"] = True
                notes.append((aid, "recorded flight data ended; the engine now shows its last known state"))
        return out, notes


class Factory:
    def __init__(self, store: Store, on_event=None, tick_seconds: float = FACTORY_TICK_SECONDS,
                 n_machines: int = FACTORY_N_MACHINES, n_engines: int = FACTORY_N_ENGINES,
                 auto_faults: bool = FACTORY_AUTO_FAULTS, seed=FACTORY_SEED):
        self.store, self.on_event = store, on_event
        self.tick_seconds, self.n_machines, self.n_engines, self.auto_faults = tick_seconds, n_machines, n_engines, auto_faults
        self.seed = int(seed) if seed not in (None, "") else None
        self.tick = 0
        self.machines: dict[str, SimMachine] = {}
        self.engines: EngineReplay | None = None
        self.engine_note = ""
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._lock = threading.RLock()

    # ---- lifecycle
    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def setup(self):
        """Create the machines (and engines) and register them in the store."""
        self.rng = np.random.default_rng(self.seed)
        self.pyrng = random.Random(self.seed)
        self.store.clear_assets()
        self.tick, self.machines, self.engines, self.engine_note = 0, {}, None, ""
        self.drift = 0.0
        types = ["L"] * max(1, round(self.n_machines * 0.6)) + ["M"] * round(self.n_machines * 0.3)
        types += ["H"] * (self.n_machines - len(types))
        types = types[: self.n_machines]
        for i, t in enumerate(types, start=1):
            aid = f"CNC-{i:02d}"
            self.machines[aid] = SimMachine(aid, t, self.rng, FACTORY_SIM_MIN_PER_TICK)
            self.store.register_asset(aid, "machine", {"type": t})
        if self.n_engines > 0:
            try:
                self.engines = EngineReplay(self.n_engines, self.rng)
                self.engines.register(self.store)
            except FileNotFoundError:
                self.engine_note = f"no engines: {CMAPSS_DATA_PATH.name} not found in data/cmapss/"
            except Exception as exc:  # corrupt file etc.: the plant still runs without engines
                self.engine_note = f"no engines: could not load telemetry ({exc})"

    def start(self):
        if self.running:
            return False
        self.setup()
        self.step()  # first readings exist immediately
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="factory", daemon=True)
        self._thread.start()
        return True

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=self.tick_seconds * 2 + 1)
        self._thread = None

    def _loop(self):
        nxt = time.monotonic()
        while not self._stop.is_set():
            try:
                self.step()
            except Exception as exc:  # the plant must keep running whatever happens
                self._emit("WARNING", None, "SIMULATOR", f"factory simulator error: {exc}")
            nxt += self.tick_seconds
            self._stop.wait(max(0.0, nxt - time.monotonic()))

    # ---- one tick
    def step(self):
        with self._lock:
            self.tick += 1
            now = time.time()
            self.drift += -0.02 * self.drift + self.rng.normal(0, 0.03)
            ambient = 300.0 + 1.2 * math.sin(self.tick / 80.0) + self.drift
            if self.auto_faults:
                self._maybe_random_fault()
            for aid, m in self.machines.items():
                values, notes = m.step(ambient)
                self.store.add_reading(Reading(aid, "machine", now, self.tick, values))
                for n in notes:
                    self._emit("INFO", aid, "TOOL_CHANGE", f"{aid}: {n}")
            if self.engines:
                readings, notes = self.engines.step(self.tick, now)
                for r in readings:
                    self.store.add_reading(r)
                for aid, n in notes:
                    self._emit("INFO", aid, "REPLAY_END", f"{aid}: {n}")

    def _maybe_random_fault(self):
        if self.tick < WARMUP_TICKS or self.pyrng.random() > 1.0 / max(FACTORY_AUTO_FAULT_MEAN_TICKS, 1):
            return
        free = [a for a, m in self.machines.items() if m.fault is None]
        if not free:
            return
        aid, kind = self.pyrng.choice(free), self.pyrng.choice(list(FAULTS))
        duration = self.pyrng.randint(40, 80)
        self.machines[aid].inject(kind, duration)
        self._emit("INFO", aid, "SIMULATOR", f"[simulator] random '{kind}' fault started on {aid} (lasts ~{duration} ticks)")

    # ---- operator-style controls (used by /inject /clear /service)
    def inject(self, asset_id: str, kind: str, duration: int | None = None) -> str:
        with self._lock:
            m = self.machines.get(asset_id)
            if m is None:
                return f"{asset_id} is not a workshop machine in this factory."
            if kind not in FAULTS:
                return f"Unknown fault '{kind}'. Choose one of: {', '.join(FAULTS)}."
            m.inject(kind, duration)
        self._emit("INFO", asset_id, "SIMULATOR", f"[simulator] '{kind}' fault injected on {asset_id}: {FAULTS[kind]}")
        return f"Injected '{kind}' on {asset_id}."

    def clear(self, asset_id: str) -> str:
        with self._lock:
            m = self.machines.get(asset_id)
            if m is None:
                return f"{asset_id} is not a workshop machine in this factory."
            had = m.fault is not None
            m.fault = None
        self._emit("INFO", asset_id, "SIMULATOR", f"[simulator] fault cleared on {asset_id}")
        return f"Fault cleared on {asset_id}." if had else f"{asset_id} had no active fault."

    def service(self, asset_id: str) -> str:
        with self._lock:
            m = self.machines.get(asset_id)
            if m is None:
                return f"{asset_id} is not a workshop machine in this factory."
            m.service()
        self.store.close_work_orders(asset_id=asset_id)
        self._emit("INFO", asset_id, "SERVICE", f"{asset_id}: maintenance performed (new tool, faults cleared); open work orders closed")
        return f"{asset_id} serviced."

    def active_faults(self) -> dict:
        with self._lock:
            return {a: m.fault["type"] for a, m in self.machines.items() if m.fault}

    def _emit(self, severity, asset_id, kind, message):
        ev = self.store.add_event(severity, asset_id, kind, message)
        if self.on_event:
            try:
                self.on_event(ev)
            except Exception:
                pass
