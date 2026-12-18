# Predictive maintenance agent: live plant edition

A simulated factory streams telemetry, a monitor watches it and raises alerts, and a supervisor agent
(an LLM) writes a report every few minutes. You can also chat with the agent at any time.

```
 factory (simulator)  ->  store  ->  monitor (rules + ML + trends, NO LLM)  ->  alerts on your screen
   8 machines + engines     |                    |
                            |                    +-> on CRITICAL: incident brief + work-order proposal (supervisor agent)
                            +-> supervisor agent, every N min: reports/report_<time>.md
 you  ->  chat agent (memory + tools that read the live store)
```

Why the alerts do not use the LLM: they must arrive in seconds, never hit a rate limit and never be invented.
The LLM does what it is good at: reading the evidence, explaining it and recommending actions.

## Run

```
pip install -r requirements.txt
python chat.py
```
```
you> /start_factory          telemetry starts; alerts appear as they happen
you> /status                 live table of every asset
you> /on_supervisor 2        a written report every 2 minutes (saved in reports/)
you> /inject CNC-03 overstrain    demo: break something, watch the alert, the brief and the report
you> which machines need attention?     normal questions work at any time
you> /service CNC-03         "maintenance done": new tool, fault gone, work orders closed
you> /help                   all commands
```

Check the install without a Groq key: `python smoke_test.py`

## What the monitor decides (no LLM)

For each workshop machine, four independent checks; the worst one sets the status:

| Check | Result |
|---|---|
| Physical rules (tool wear, heat dissipation, power, overstrain) | TRIGGERED = CRITICAL, NEAR = WARNING |
| Random Forest failure probability | 60% or more = CRITICAL, 30% or more = WARNING |
| Trend forecast: tool wear closing in on a limit | WATCH |
| Anomaly: a signal far from its own recent baseline | WATCH |

Engines (if `data/cmapss/test_FD002.txt` exists): conservative remaining life of 30 cycles or less is CRITICAL,
60 or less WARNING, 90 or less WATCH (bands in `config.py` are placeholders: tune them with domain experts).

Noise handling: rules see the median of the last 5 readings; a new status must hold for 2 evaluations
before it counts; stepping back down takes twice as long; a still-active alert repeats only every 5 minutes.

## What the supervisor agent does

* **Report** every N minutes: tables and the event list are built by code from the monitor's data (they cannot be
  hallucinated); the LLM writes the headline, analysis and recommended actions, and may call tools to look closer.
  If the LLM is down, the report is still written with a rule-based analysis and says so.
* **Incident brief** when an asset turns CRITICAL: what is happening, likely cause, what to do now. It also files a
  work-order *proposal* (`/orders`, `/close <id>`). Agents advise; they never control machines.
* Reports are plain Markdown with fixed headings, so they open in any editor and are ready to be indexed for RAG later.

## Files

```
chat.py                  the terminal: slash commands + chat
smoke_test.py            offline self-test
train_model.py           retrain the AI4I failure model (writes models/rf_predictive_maintenance.pkl)
verify_rul.py            score the RUL model against the NASA answer key
pm_agent/
  config.py              every setting (also overridable with environment variables / .env)
  telemetry.py           the factory simulator, fault injection, C-MAPSS replay
  store.py               live readings (RAM) + events and work orders (SQLite, data/pm_agent.db)
  analytics.py           rules + ML + forecast + anomaly -> status per asset
  monitor.py             alert logic (confirmation, escalation, recovery, repeat control)
  supervisor.py          the report writer and incident briefer (LLM)
  live_tools.py          tools that let the chat/supervisor agents read the live plant
  agent.py               the chat agent and its prompt
  commands.py, console.py, runtime.py     the shell, colours, and the shared plant object
  tools.py, rules.py, features.py, rul.py   the two models and the physical rules
reports/                 supervisor reports (created at run time)
```

## Settings worth knowing (environment variables or .env)

| Variable | Default | Meaning |
|---|---|---|
| `FACTORY_TICK_SECONDS` | 2 | seconds between readings |
| `FACTORY_SIM_MIN_PER_TICK` | 1 | tool-wear minutes added per reading. 1 means a tool ages 30 min per real minute (demo speed). Set `0.033` for real time |
| `FACTORY_AUTO_FAULTS` | 1 | random faults; set 0 for a calm plant |
| `FACTORY_SEED` | none | a number makes the simulation repeatable |
| `FACTORY_N_MACHINES` / `FACTORY_N_ENGINES` | 8 / 3 | fleet size |
| `REPORT_MINUTES` | 2 | default for `/on_supervisor` |

## Engines (the RUL model)

Engines are replayed from real NASA C-MAPSS flights, so they need `data/cmapss/test_FD002.txt` (and `RUL_FD002.txt`
for `verify_rul.py`). Without the file the plant simply runs without engines and says so.
`cmapss_v2_FD002.joblib` is not self-contained: its feature code (`v2_cmaps`) is missing, so `pm_agent/rul.py` rebuilds the
180 input features from the state stored in the file. **Run `python verify_rul.py` before trusting any RUL number.**
Assumptions to confirm with the model's author: the 9.7-cycle safety margin is subtracted to give the conservative RUL,
predictions are capped at 125 cycles, and the exact std/slope formulas.

## Connecting real telemetry later

Nothing outside `telemetry.py` knows the data is simulated. A real feed (OPC UA, MQTT, a PLC gateway, a CSV tail) only has to do:

```python
from pm_agent.runtime import get_runtime
from pm_agent.store import Reading
import time

rt = get_runtime()
rt.store.register_asset("CNC-01", "machine", {"type": "L"})
rt.store.add_reading(Reading("CNC-01", "machine", time.time(), tick, {
    "type": "L", "air_temp": 300.1, "process_temp": 310.2, "rpm": 1500.0, "torque": 40.0, "tool_wear": 112.0}))
rt.monitor.start()
```
Set `FACTORY_SIM_MIN_PER_TICK` aside: with a real feed, tool wear comes from the machine.

## Upgrade notes

1. Python 3.12 or newer is required (scikit-learn 1.9.1, which the RUL model was saved with).
2. After upgrading scikit-learn, re-run `python train_model.py`: old pickles do not load on a different version. Until you do,
   `/status` shows "ML failure model unavailable" and the monitor runs on the physical rules alone.
3. The RAG layer was removed. Delete the leftovers if you still have them: `ingest.py`, `pm_agent/rag.py`, `vectorstore/`, `data/manuals/`.
   The saved reports in `reports/` are meant to become the knowledge base later.
