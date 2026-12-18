"""Offline self-test: runs the whole live pipeline with NO Groq key and NO network.

    python smoke_test.py

It uses a temporary database and report folder, so it never touches your real events or reports.
The supervisor's LLM is switched off, which exercises the rule-based fallback report.
Each step WAITS for its condition (up to a time limit) instead of sleeping a fixed time, because the first
start can be slow while the model files load.
"""
import os
import sys
import tempfile
import time
import warnings

tmp = tempfile.mkdtemp(prefix="pm_smoke_")
os.environ.update(PM_AGENT_DB=os.path.join(tmp, "smoke.db"), PM_AGENT_REPORTS=os.path.join(tmp, "reports"),
                  FACTORY_SEED="1", FACTORY_AUTO_FAULTS="0")
warnings.filterwarnings("ignore")

from pm_agent.commands import Shell                # noqa: E402  (env vars must be set before the imports)
from pm_agent.runtime import Runtime, set_runtime  # noqa: E402

results = []


def check(name, ok, hint=""):
    results.append(bool(ok))
    print(("PASS  " if ok else "FAIL  ") + name + ("" if ok else f"   <- {hint}"))


def wait_for(condition, timeout, step=0.2):
    """Poll until condition() is truthy. Returns (ok, seconds waited)."""
    t0 = time.time()
    while time.time() - t0 < timeout:
        if condition():
            return True, time.time() - t0
        time.sleep(step)
    return False, time.time() - t0


def main():
    rt = Runtime()
    set_runtime(rt)
    rt.factory.tick_seconds, rt.monitor.eval_seconds = 0.05, 0.1   # fast-forward
    rt.supervisor._ask = lambda kind, prompt: ("", [], "LLM disabled in the smoke test")
    shell = Shell(agent=None, rt=rt, out=print)

    t0 = time.time()
    shell.handle("/start_factory")
    machines = [a for a, k in rt.store.assets().items() if k == "machine"]
    check("factory produces readings for all machines", len(machines) == 8 and all(rt.store.latest(a) for a in machines))
    ok, waited = wait_for(lambda: len(rt.monitor.latest) >= 8, 60)
    check(f"monitor assessed every asset (after {time.time() - t0:.1f}s)", ok,
          f"only {len(rt.monitor.latest)} assessed after {waited:.0f}s of waiting; monitor events: "
          f"{[e['message'] for e in rt.store.events(limit=5, kinds=['MONITOR'])]}")
    machine_assessments = [a for a in rt.monitor.latest.values() if a.kind == "machine"]
    if rt.analyzer.ml_note:
        print("NOTE  " + rt.analyzer.ml_note + "  (run `python train_model.py`; the smoke test continues on rules only)")
    else:
        check("ML failure model is used", machine_assessments and all(a.prob is not None for a in machine_assessments),
              "no failure probabilities in the assessments")

    shell.handle("/inject CNC-03 overstrain")
    ok, waited = wait_for(lambda: rt.monitor.confirmed_status("CNC-03") == "CRITICAL", 45)
    check(f"injected fault is confirmed CRITICAL by the monitor ({waited:.1f}s)", ok,
          f"status after {waited:.0f}s: {rt.monitor.confirmed_status('CNC-03')}")
    check("a CRITICAL event was logged for CNC-03", rt.store.events(limit=20, asset_id="CNC-03", min_severity="CRITICAL"),
          "no CRITICAL event for CNC-03")

    path = rt.supervisor.generate_report("smoke test")
    text = path.read_text(encoding="utf-8")
    check("report file written", path.exists() and path.suffix == ".md")
    check("report has tables, events and open items", all(h in text for h in ("## Machines", "## Events in this window", "## Open items")))
    check("report lists CNC-03 as CRITICAL", "| CNC-03 | " in text and "CRITICAL" in text)

    shell.handle("/service CNC-03")
    check("service clears the fault", rt.factory.active_faults().get("CNC-03") is None)
    ok, waited = wait_for(lambda: rt.monitor.confirmed_status("CNC-03") != "CRITICAL", 45)
    check(f"CNC-03 leaves CRITICAL after service ({waited:.1f}s)", ok, f"still {rt.monitor.confirmed_status('CNC-03')}")
    shell.handle("/stop_factory")
    rt.shutdown()
    print(f"\n{sum(results)}/{len(results)} checks passed. Report written to: {path}")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
