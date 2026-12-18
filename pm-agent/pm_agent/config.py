"""Central settings. Everything path-like or tunable lives here."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")  # reads GROQ_API_KEY, LANGSMITH_* etc. from .env


def _float(name, default):
    return float(os.getenv(name, default))


def _int(name, default):
    return int(os.getenv(name, default))


def _flag(name, default):
    return os.getenv(name, "1" if default else "0").strip().lower() not in {"0", "false", "no", "off"}


# --- LLM -------------------------------------------------------------------
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
LLM_TEMPERATURE = 0  # tool-calling agents behave better when deterministic
LLM_TIMEOUT_SECONDS = 60  # a stuck request must not freeze the supervisor thread

# --- ML model (AI4I workshop machines) ---------------------------------------
MODEL_PATH = ROOT / "models" / "rf_predictive_maintenance.pkl"
DATASET_PATH = ROOT / "data" / "ai4i2020.csv"  # only needed for train_model.py

# --- RUL model (NASA C-MAPSS FD002 turbofan engines) ------------------------
RUL_MODEL_PATH = ROOT / "models" / "cmapss_v2_FD002.joblib"
RUL_REPORT_PATH = ROOT / "models" / "rul_verification.json"   # written by verify_rul.py
CMAPSS_DATA_PATH = ROOT / "data" / "cmapss" / "test_FD002.txt"  # engine telemetry
RUL_LABELS_PATH = ROOT / "data" / "cmapss" / "RUL_FD002.txt"    # true RUL, only for verify_rul.py
# Project-defined alert bands in cycles (placeholders: tune with domain experts)
RUL_HIGH_CYCLES = 30     # conservative RUL at or below this  -> CRITICAL
RUL_MEDIUM_CYCLES = 60   # ... at or below this               -> WARNING
RUL_WATCH_CYCLES = 90    # ... at or below this               -> WATCH

# --- Where live data and outputs go -------------------------------------------
DB_PATH = Path(os.getenv("PM_AGENT_DB", ROOT / "data" / "pm_agent.db"))      # events + work orders
REPORTS_DIR = Path(os.getenv("PM_AGENT_REPORTS", ROOT / "reports"))          # supervisor reports (.md)
LIVE_LOG_DIR = ROOT / "data" / "live"                                        # optional raw telemetry log
LOG_READINGS = _flag("FACTORY_LOG_READINGS", False)                          # off by default

# --- Simulated factory (replace with your real feed later: see README) --------
FACTORY_N_MACHINES = _int("FACTORY_N_MACHINES", 8)
FACTORY_N_ENGINES = _int("FACTORY_N_ENGINES", 3)          # replayed from test_FD002.txt if that file exists
FACTORY_TICK_SECONDS = _float("FACTORY_TICK_SECONDS", 2.0)  # real seconds between readings
FACTORY_SIM_MIN_PER_TICK = _float("FACTORY_SIM_MIN_PER_TICK", 1.0)  # tool-wear minutes added per tick (time compression)
FACTORY_AUTO_FAULTS = _flag("FACTORY_AUTO_FAULTS", True)   # random faults so the plant is never boring
FACTORY_AUTO_FAULT_MEAN_TICKS = _int("FACTORY_AUTO_FAULT_MEAN_TICKS", 75)
FACTORY_SEED = os.getenv("FACTORY_SEED")                   # set a number for repeatable demos
ENGINE_TICKS_PER_CYCLE = _int("ENGINE_TICKS_PER_CYCLE", 2)  # one engine cycle every N ticks
ENGINE_REPLAY_CYCLES = _int("ENGINE_REPLAY_CYCLES", 70)     # how many final cycles of each engine are replayed live

# --- Monitor (deterministic watcher: rules + ML + trends, no LLM) -------------
MONITOR_EVAL_SECONDS = _float("MONITOR_EVAL_SECONDS", 4.0)  # how often every asset is re-assessed
CONFIRM_EVALS = _int("CONFIRM_EVALS", 2)    # a new status must hold this many evaluations in a row (kills one-sample spikes)
SMOOTH_N = _int("SMOOTH_N", 5)              # median of the last N readings is what the rules see
REALERT_SECONDS = _int("REALERT_SECONDS", 300)  # repeat a still-active WARNING/CRITICAL after this long
PROB_WARNING = 0.30   # ML failure probability bands (same as the chat agent's prompt)
PROB_CRITICAL = 0.60
WATCH_WEAR_MARGIN = 20  # WATCH when a wear limit is closer than this many tool-minutes
ANOMALY_Z = 4.0         # WATCH when a signal sits this many std-devs from its own recent baseline

# --- Supervisor agent (LLM that writes reports) --------------------------------
REPORT_MINUTES = _float("REPORT_MINUTES", 2.0)
INCIDENT_BRIEF_COOLDOWN_SECONDS = _int("INCIDENT_BRIEF_COOLDOWN_SECONDS", 120)
