"""The always-on watcher. No LLM: it must react in seconds, never rate-limit and never hallucinate.

Every MONITOR_EVAL_SECONDS it asks the Analyzer for the status of every asset, then decides what is worth telling
anyone:
  * a new status must hold for CONFIRM_EVALS evaluations in a row before it counts (one noisy sample is ignored)
  * going UP in severity creates an event immediately; going back to OK creates a RECOVERED event
  * a WARNING/CRITICAL that stays active is repeated only every REALERT_SECONDS, so nobody drowns in alerts
CRITICAL transitions also call `on_critical` so the supervisor agent can write an incident brief.
"""
import threading
import time

from .analytics import STATUS_ORDER, Analyzer, Assessment, action_for
from .config import CONFIRM_EVALS, MONITOR_EVAL_SECONDS, REALERT_SECONDS
from .store import Store


class Monitor:
    def __init__(self, store: Store, analyzer: Analyzer | None = None, notify=None, on_critical=None,
                 eval_seconds: float = MONITOR_EVAL_SECONDS, confirm_n: int = CONFIRM_EVALS,
                 realert_seconds: int = REALERT_SECONDS):
        self.store = store
        self.analyzer = analyzer or Analyzer(store)
        self.notify, self.on_critical = notify, on_critical
        self.eval_seconds, self.confirm_n, self.realert_seconds = eval_seconds, confirm_n, realert_seconds
        self.latest: dict[str, Assessment] = {}
        self._state: dict[str, dict] = {}
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._last_error = ""

    # ---- lifecycle
    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self):
        if self.running:
            return
        self.latest, self._state = {}, {}
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="monitor", daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=self.eval_seconds + 2)
        self._thread = None

    def _loop(self):
        while not self._stop.is_set():
            try:
                self.evaluate_once()
            except Exception as exc:  # never let the watcher die; say so once per distinct error
                msg = f"monitor error: {exc}"
                if msg != self._last_error:
                    self._last_error = msg
                    self._emit(self.store.add_event("WARNING", None, "MONITOR", msg))
            self._stop.wait(self.eval_seconds)

    # ---- one evaluation (also called directly by tests)
    def evaluate_once(self) -> dict[str, Assessment]:
        results = self.analyzer.assess_all()
        now = time.time()
        for aid, a in results.items():
            self._update(aid, a, now)
        self.latest = results
        return results

    def _update(self, aid: str, a: Assessment, now: float):
        st = self._state.setdefault(aid, {"status": "OK", "since": now, "pending": None, "count": 0, "notified": 0.0})
        cur, new = st["status"], a.status
        if new == cur:
            st["pending"], st["count"] = None, 0
            if STATUS_ORDER[cur] >= STATUS_ORDER["WARNING"] and now - st["notified"] >= self.realert_seconds:
                st["notified"] = now
                self._raise(aid, a, "STILL_ACTIVE", prefix="still active: ")
            return
        if st["pending"] == new:
            st["count"] += 1
        else:
            st["pending"], st["count"] = new, 1
        # Stepping DOWN needs more confirmations than stepping UP: an asset hovering around a limit should not
        # produce a fresh alert every few seconds.
        need = self.confirm_n if STATUS_ORDER[new] > STATUS_ORDER[cur] else self.confirm_n * 2
        if st["count"] < need:
            return
        st.update(status=new, since=now, pending=None, count=0)
        if STATUS_ORDER[new] > STATUS_ORDER[cur]:
            st["notified"] = now
            if STATUS_ORDER[new] >= STATUS_ORDER["WATCH"]:
                self._raise(aid, a, "ALERT")
            if new == "CRITICAL" and self.on_critical:
                try:
                    self.on_critical(aid, a)
                except Exception:
                    pass
        elif new == "OK" and STATUS_ORDER[cur] >= STATUS_ORDER["WARNING"]:
            self._emit(self.store.add_event("INFO", aid, "RECOVERED", f"{aid} is back to normal (was {cur})", self._details(a)))
        elif STATUS_ORDER[new] < STATUS_ORDER[cur]:
            st["notified"] = now
            self._emit(self.store.add_event("INFO", aid, "IMPROVED", f"{aid} improved from {cur} to {new}", self._details(a)))

    # ---- helpers
    @staticmethod
    def _details(a: Assessment) -> dict:
        d = {"signals": a.signals, "status": a.status, "reasons": [t for _, t in a.reasons]}
        if a.prob is not None:
            d["failure_probability"] = round(a.prob, 4)
        if a.rul:
            d["rul"] = {k: (round(v, 2) if isinstance(v, float) else v) for k, v in a.rul.items() if k != "regime"}
        return d

    def _raise(self, aid: str, a: Assessment, kind: str, prefix: str = ""):
        label = a.signals.get("type")
        who = f"{aid} (type {label})" if label else aid
        text = "; ".join(a.top_reasons(3)) or "status changed"
        msg = f"{who} -> {a.status}: {prefix}{text}. Action: {action_for(a)}."
        self._emit(self.store.add_event(a.status, aid, kind, msg, self._details(a)))

    def _emit(self, event: dict):
        if self.notify:
            try:
                self.notify(event)
            except Exception:
                pass

    # ---- views used by reports and tools
    def status_counts(self) -> dict:
        counts = {"OK": 0, "WATCH": 0, "WARNING": 0, "CRITICAL": 0, "UNKNOWN": 0}
        for a in self.latest.values():
            counts[a.status] = counts.get(a.status, 0) + 1
        return counts

    def active_problems(self) -> list[dict]:
        """Assets whose CONFIRMED status is WARNING or CRITICAL, worst first."""
        out = []
        for aid, st in self._state.items():
            if STATUS_ORDER[st["status"]] >= STATUS_ORDER["WARNING"]:
                out.append({"asset_id": aid, "status": st["status"], "since": st["since"]})
        return sorted(out, key=lambda d: (-STATUS_ORDER[d["status"]], d["since"]))

    def confirmed_status(self, aid: str) -> str:
        return self._state.get(aid, {}).get("status", "OK")
