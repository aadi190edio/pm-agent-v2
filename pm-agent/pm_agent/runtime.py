"""One shared 'plant' object: store + factory + monitor + supervisor.

The chat commands and the agent's live tools both reach the plant through get_runtime(), so there is
exactly one copy of the plant state no matter who asks.
"""
from .analytics import Analyzer
from .config import CMAPSS_DATA_PATH, DB_PATH, FACTORY_N_ENGINES, LIVE_LOG_DIR, LOG_READINGS
from .monitor import Monitor
from .store import Store
from .supervisor import Supervisor
from .telemetry import Factory


class Runtime:
    def __init__(self, db_path=DB_PATH):
        self.store = Store(db_path, log_dir=LIVE_LOG_DIR if LOG_READINGS else None)
        self.analyzer = Analyzer(self.store)
        self.listeners = []  # callables that receive every new event dict (the console registers one)
        self.supervisor = Supervisor(self)
        self.monitor = Monitor(self.store, self.analyzer, notify=self.broadcast, on_critical=self.supervisor.request_brief)
        self.factory = Factory(self.store, on_event=self.broadcast)

    def broadcast(self, event: dict):
        for fn in list(self.listeners):
            try:
                fn(event)
            except Exception:
                pass

    # ---- plant control
    @property
    def live(self) -> bool:
        return self.factory.running

    def start_factory(self) -> str:
        if self.factory.running:
            return "The factory is already running."
        self.analyzer.forget()
        warm = self.analyzer.warm_up(include_rul=FACTORY_N_ENGINES > 0 and CMAPSS_DATA_PATH.exists())
        self.factory.start()
        self.monitor.start()
        n_m = sum(1 for k in self.store.assets().values() if k == "machine")
        n_e = sum(1 for k in self.store.assets().values() if k == "engine")
        msg = (f"Factory started: {n_m} machines, {n_e} engines, one reading every {self.factory.tick_seconds:g}s per asset "
               f"(models loaded in {warm:.1f}s).")
        if self.analyzer.ml_note:
            msg += "\n  NOTE: " + self.analyzer.ml_note
        if self.factory.engine_note:
            msg += f"\n  ({self.factory.engine_note})"
        return msg

    def stop_factory(self) -> str:
        if not self.factory.running:
            return "The factory is not running."
        self.factory.stop()
        self.monitor.stop()
        return "Factory stopped. Events, work orders and reports are kept."

    def shutdown(self):
        self.supervisor.stop()
        self.monitor.stop()
        self.factory.stop()
        self.store.close()


_RT: Runtime | None = None


def get_runtime() -> Runtime:
    global _RT
    if _RT is None:
        _RT = Runtime()
    return _RT


def set_runtime(rt: Runtime | None):
    """Tests use this to swap in a runtime with its own database."""
    global _RT
    _RT = rt
