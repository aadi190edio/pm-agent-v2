"""Shared memory of the running plant.

* Live readings live in RAM (a ring buffer per asset; engines keep their whole history because the
  RUL model needs "cycles elapsed since the start").
* Events (alerts, recoveries, tool changes ...) and work orders live in SQLite, so they survive a restart
  and "past events" can be reported later.

Everything is guarded by one lock: the factory, the monitor, the supervisor and the chat all use it.
"""
import csv
import json
import sqlite3
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

SEVERITY_ORDER = {"INFO": 0, "WATCH": 1, "WARNING": 2, "CRITICAL": 3}

ENGINE_COLUMNS = ["machine_id", "cycle", "altitude", "mach", "tra"] + [f"sensor_{i}" for i in range(1, 22)]


@dataclass
class Reading:
    asset_id: str
    kind: str      # "machine" or "engine"
    ts: float      # wall-clock epoch seconds
    tick: int
    values: dict = field(default_factory=dict)


def clock(ts: float, with_date=False) -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S" if with_date else "%H:%M:%S", time.localtime(ts))


class Store:
    def __init__(self, db_path: Path, buffer_size: int = 900, log_dir: Path | None = None):
        db_path = Path(db_path)
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._db = sqlite3.connect(str(db_path), check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self.run_id = time.strftime("%Y%m%d_%H%M%S")
        self.started_at = time.time()
        self._buffer_size = buffer_size
        self._buf: dict[str, deque] = {}
        self._kind: dict[str, str] = {}
        self._meta: dict[str, dict] = {}
        self._engine_rows: dict[str, list] = {}
        self._log_dir = Path(log_dir) if log_dir else None
        self._log_file = None
        self._log_writer = None
        self._log_rows = 0
        self._init_schema()

    # ---------------------------------------------------------------- schema
    def _init_schema(self):
        with self._lock:
            self._db.executescript(
                """
                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL, run_id TEXT, asset_id TEXT,
                    severity TEXT NOT NULL, kind TEXT NOT NULL,
                    message TEXT NOT NULL, details TEXT, acked INTEGER DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS work_orders (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL, run_id TEXT, asset_id TEXT NOT NULL,
                    priority TEXT NOT NULL, title TEXT NOT NULL, description TEXT,
                    status TEXT NOT NULL DEFAULT 'OPEN', created_by TEXT, closed_ts REAL
                );
                CREATE INDEX IF NOT EXISTS idx_events_ts ON events(ts);
                CREATE INDEX IF NOT EXISTS idx_wo_asset ON work_orders(asset_id, status);
                """
            )
            self._db.commit()

    # --------------------------------------------------------------- assets
    def register_asset(self, asset_id: str, kind: str, meta: dict | None = None):
        with self._lock:
            self._kind[asset_id] = kind
            self._meta[asset_id] = dict(meta or {})
            self._buf.setdefault(asset_id, deque(maxlen=self._buffer_size))
            if kind == "engine":
                self._engine_rows.setdefault(asset_id, [])

    def clear_assets(self):
        """Forget all assets and readings (used when the factory is started again). Events stay."""
        with self._lock:
            self._buf.clear(); self._kind.clear(); self._meta.clear(); self._engine_rows.clear()

    def assets(self) -> dict:
        """asset_id -> kind, in registration order."""
        with self._lock:
            return dict(self._kind)

    def meta(self, asset_id: str) -> dict:
        with self._lock:
            return dict(self._meta.get(asset_id, {}))

    def resolve(self, text: str) -> str | None:
        """Forgiving lookup: 'cnc-3', 'CNC03', 'eng 12' -> the registered id, or None."""
        if not text:
            return None
        raw = str(text).strip().upper().replace(" ", "-").replace("_", "-")
        with self._lock:
            ids = list(self._kind)
        if raw in ids:
            return raw
        letters = "".join(c for c in raw if c.isalpha())
        digits = "".join(c for c in raw if c.isdigit())
        if letters and digits:
            for aid in ids:
                a_letters = "".join(c for c in aid if c.isalpha())
                a_digits = "".join(c for c in aid if c.isdigit())
                if a_letters == letters and int(a_digits or -1) == int(digits):
                    return aid
        return None

    # ------------------------------------------------------------- readings
    def add_reading(self, r: Reading):
        with self._lock:
            self._buf.setdefault(r.asset_id, deque(maxlen=self._buffer_size)).append(r)
            if r.kind == "engine":
                self._engine_rows.setdefault(r.asset_id, []).append(dict(r.values))
            self._log(r)

    def preload_engine_history(self, asset_id: str, rows: list[dict]):
        """Cycles that happened before monitoring started (needed for 'cycles elapsed')."""
        with self._lock:
            self._engine_rows[asset_id] = [dict(r) for r in rows]

    def latest(self, asset_id: str) -> Reading | None:
        with self._lock:
            buf = self._buf.get(asset_id)
            return buf[-1] if buf else None

    def recent(self, asset_id: str, n: int = 60) -> list[Reading]:
        with self._lock:
            buf = self._buf.get(asset_id)
            return list(buf)[-n:] if buf else []

    def since(self, asset_id: str, ts: float) -> list[Reading]:
        with self._lock:
            buf = self._buf.get(asset_id)
            return [r for r in buf if r.ts >= ts] if buf else []

    def engine_history(self, asset_id: str) -> pd.DataFrame:
        with self._lock:
            rows = list(self._engine_rows.get(asset_id, []))
        return pd.DataFrame(rows, columns=ENGINE_COLUMNS) if rows else pd.DataFrame(columns=ENGINE_COLUMNS)

    def last_reading_ts(self) -> float | None:
        with self._lock:
            stamps = [b[-1].ts for b in self._buf.values() if b]
        return max(stamps) if stamps else None

    def _log(self, r: Reading):
        """Optional raw telemetry log. Any file problem (OneDrive lock, full disk) switches it off quietly."""
        if self._log_dir is None:
            return
        try:
            if self._log_writer is None:
                self._log_dir.mkdir(parents=True, exist_ok=True)
                self._log_file = open(self._log_dir / f"readings_{self.run_id}.csv", "a", newline="", encoding="utf-8")
                self._log_writer = csv.writer(self._log_file)
                self._log_writer.writerow(["ts", "tick", "asset_id", "kind", "values_json"])
            self._log_writer.writerow([f"{r.ts:.3f}", r.tick, r.asset_id, r.kind, json.dumps(r.values)])
            self._log_rows += 1
            if self._log_rows % 25 == 0:
                self._log_file.flush()
        except OSError:
            self._log_dir = None

    def close(self):
        with self._lock:
            if self._log_file:
                try:
                    self._log_file.close()
                except OSError:
                    pass
                self._log_file = None
                self._log_writer = None

    # --------------------------------------------------------------- events
    def add_event(self, severity: str, asset_id: str | None, kind: str, message: str, details: dict | None = None) -> dict:
        ts = time.time()
        with self._lock:
            cur = self._db.execute(
                "INSERT INTO events (ts, run_id, asset_id, severity, kind, message, details) VALUES (?,?,?,?,?,?,?)",
                (ts, self.run_id, asset_id, severity, kind, message, json.dumps(details or {}, default=str)),
            )
            self._db.commit()
            return {"id": cur.lastrowid, "ts": ts, "run_id": self.run_id, "asset_id": asset_id,
                    "severity": severity, "kind": kind, "message": message, "details": details or {}, "acked": 0}

    def events(self, limit: int = 20, since_ts: float | None = None, until_ts: float | None = None,
               asset_id: str | None = None, min_severity: str = "INFO", this_run_only: bool = False,
               include_sim: bool = True, unacked_only: bool = False, kinds: list | None = None) -> list[dict]:
        """Newest first."""
        q, args = "SELECT * FROM events WHERE 1=1", []
        if since_ts is not None:
            q += " AND ts >= ?"; args.append(since_ts)
        if until_ts is not None:
            q += " AND ts < ?"; args.append(until_ts)
        if asset_id:
            q += " AND asset_id = ?"; args.append(asset_id)
        if this_run_only:
            q += " AND run_id = ?"; args.append(self.run_id)
        if not include_sim:
            q += " AND kind != 'SIMULATOR'"
        if unacked_only:
            q += " AND acked = 0"
        if kinds:
            q += " AND kind IN (%s)" % ",".join("?" * len(kinds)); args.extend(kinds)
        floor = SEVERITY_ORDER.get(min_severity, 0)
        allowed = [s for s, v in SEVERITY_ORDER.items() if v >= floor]
        q += " AND severity IN (%s) ORDER BY ts DESC, id DESC LIMIT ?" % ",".join("?" * len(allowed))
        args.extend(allowed); args.append(int(limit))
        with self._lock:
            rows = self._db.execute(q, args).fetchall()
        out = []
        for row in rows:
            d = dict(row)
            try:
                d["details"] = json.loads(d.get("details") or "{}")
            except ValueError:
                d["details"] = {}
            out.append(d)
        return out

    def ack(self, event_id: int | None = None) -> int:
        """Acknowledge one event, or all if event_id is None. Returns how many were changed."""
        with self._lock:
            if event_id is None:
                cur = self._db.execute("UPDATE events SET acked = 1 WHERE acked = 0 AND severity IN ('WARNING','CRITICAL')")
            else:
                cur = self._db.execute("UPDATE events SET acked = 1 WHERE id = ? AND acked = 0", (int(event_id),))
            self._db.commit()
            return cur.rowcount

    # ---------------------------------------------------------- work orders
    def add_work_order(self, asset_id: str, priority: str, title: str, description: str, created_by: str) -> tuple[dict, bool]:
        """Create an OPEN work order. If one with the same asset and priority is already open, return it instead."""
        priority = priority.strip().capitalize()
        with self._lock:
            row = self._db.execute(
                "SELECT * FROM work_orders WHERE asset_id=? AND priority=? AND status='OPEN' ORDER BY id DESC LIMIT 1",
                (asset_id, priority),
            ).fetchone()
            if row:
                return dict(row), False
            ts = time.time()
            cur = self._db.execute(
                "INSERT INTO work_orders (ts, run_id, asset_id, priority, title, description, created_by) VALUES (?,?,?,?,?,?,?)",
                (ts, self.run_id, asset_id, priority, title, description, created_by),
            )
            self._db.commit()
            new = self._db.execute("SELECT * FROM work_orders WHERE id=?", (cur.lastrowid,)).fetchone()
            return dict(new), True

    def work_orders(self, status: str | None = "OPEN", asset_id: str | None = None, limit: int = 50) -> list[dict]:
        q, args = "SELECT * FROM work_orders WHERE 1=1", []
        if status:
            q += " AND status = ?"; args.append(status.upper())
        if asset_id:
            q += " AND asset_id = ?"; args.append(asset_id)
        q += " ORDER BY id DESC LIMIT ?"; args.append(int(limit))
        with self._lock:
            return [dict(r) for r in self._db.execute(q, args).fetchall()]

    def close_work_orders(self, asset_id: str | None = None, order_id: int | None = None) -> int:
        with self._lock:
            if order_id is not None:
                cur = self._db.execute("UPDATE work_orders SET status='CLOSED', closed_ts=? WHERE id=? AND status='OPEN'",
                                       (time.time(), int(order_id)))
            else:
                cur = self._db.execute("UPDATE work_orders SET status='CLOSED', closed_ts=? WHERE asset_id=? AND status='OPEN'",
                                       (time.time(), asset_id))
            self._db.commit()
            return cur.rowcount
