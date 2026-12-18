"""The supervisor agent: an LLM that reads what the plant did and writes the shift report.

Division of labour (this is deliberate):
  * Numbers, tables and the event list are produced by CODE from the monitor's data, so they cannot be hallucinated.
  * The LLM only writes the interpretation: headline, analysis, recommended actions. It may call the live tools
    to look deeper at flagged assets, and it may file work-order PROPOSALS for CRITICAL assets.
  * If the LLM is unavailable (no key, rate limit, network) the report is still written, with a rule-based analysis.

Two jobs:
  1. generate_report(): every N minutes (and on demand) -> reports/report_<time>.md
  2. brief_incident():  when an asset turns CRITICAL -> a short operator brief, printed at once
"""
import queue
import threading
import time
from pathlib import Path

from .analytics import STATUS_ORDER, Assessment, action_for
from .config import INCIDENT_BRIEF_COOLDOWN_SECONDS, REPORTS_DIR, REPORT_MINUTES

BRIEF_MIN_GAP_SECONDS = 8.0  # minimum pause between two incident briefs
from .store import clock

SUPERVISOR_PROMPT = """You are the plant supervisor agent of a predictive-maintenance system. Every few minutes the \
monitoring system hands you a digest of what the plant did, and you write the analysis part of the shift report that \
maintenance staff will read.

GROUND RULES
- The digest comes from deterministic checks and is the source of truth. Quote its numbers exactly. Never invent readings, \
probabilities, times or asset names.
- You may call tools for more detail on assets that are WARNING or CRITICAL (get_asset_status, get_asset_history, \
forecast_asset, get_recent_events). Use at most 4 tool calls in total. Never call tools for assets that are OK.
- For every CRITICAL asset that has no open work order listed in the digest, call create_work_order once with priority \
High. These are proposals that a human approves.
- You only advise. You cannot stop or control machines: write "recommend stopping", never "I stopped".
- Separate what is known from what is a guess. If the digest says the ML model was unavailable, say the assessment relied \
on physical rules only.
- Meaning of the numbers: failure probability below 30% is healthy, 30-60% means maintenance this week, above 60% means stop \
and inspect. A TRIGGERED rule outranks a low probability. For engines quote the conservative remaining life.
- Compare with the previous report's headline when the digest gives one (better, worse, same).

OUTPUT FORMAT (plain Markdown, no title and no tables - the tables are added automatically)
HEADLINE: one sentence a plant manager can read in five seconds.
### Analysis
One bullet per asset that needs attention: what is wrong, the evidence (rule, probability, trend) and how fast it is moving. \
If everything is normal, say so in one bullet.
### Recommended actions
A numbered list, most urgent first. Name the asset, the action and the time frame.
### Watch next period
At most three things to look at in the next report.
"""

BRIEF_PROMPT = """You are the plant supervisor agent. An asset has just turned CRITICAL. Write a short brief for the operator \
standing at the plant. At most 120 words, plain text, no headings:
1) what is happening and the evidence, 2) the most likely cause (say so if you are unsure), 3) what to do right now.
Quote numbers exactly from the details below; do not invent any. You only advise; you cannot control machines.
If no open work order exists for this asset, call create_work_order once with priority High. Use at most 2 other tool calls.
"""


def _md(text) -> str:
    return str(text).replace("|", "/").replace("\n", " ")


def _content_text(content) -> str:
    """Chat models may return a string or a list of content blocks."""
    if isinstance(content, str):
        return content
    parts = []
    for block in content or []:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") == "text":
            parts.append(block.get("text", ""))
    return "".join(parts)


class Supervisor:
    def __init__(self, rt, llm=None):
        self.rt = rt
        self._llm = llm              # tests inject a fake; otherwise Groq is created on first use
        self._agents: dict = {}
        self.enabled = False
        self.interval_min = REPORT_MINUTES
        self.notify = print          # the console replaces this so output appears above the prompt
        self.last_report_path: Path | None = None
        self.report_count = 0
        self._armed_at = time.time()
        self._last_report_ts: float | None = None
        self._last_headline = ""
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._llm_lock = threading.Lock()          # one LLM job at a time
        self._briefs: queue.Queue = queue.Queue()
        self._brief_thread: threading.Thread | None = None
        self._last_brief: dict[str, float] = {}
        self.last_error = ""
        self._brief_failure_shown = False

    # ------------------------------------------------------------ lifecycle
    def start(self, minutes: float | None = None):
        if minutes:
            self.interval_min = float(minutes)
        self.stop()
        self.enabled = True
        self._armed_at = time.time()
        self._last_report_ts = None
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="supervisor", daemon=True)
        self._thread.start()
        self._brief_thread = threading.Thread(target=self._brief_loop, name="supervisor-briefs", daemon=True)
        self._brief_thread.start()

    def stop(self):
        self.enabled = False
        self._stop.set()
        for t in (self._thread, self._brief_thread):
            if t and t.is_alive():
                t.join(timeout=2)
        self._thread = self._brief_thread = None

    def _loop(self):
        due = time.time() + self.interval_min * 60
        while not self._stop.wait(1.0):
            if time.time() < due:
                continue
            due = time.time() + self.interval_min * 60
            if self.rt.live:
                try:
                    self.generate_report("scheduled")
                except Exception as exc:  # a failed report must not kill the schedule
                    self.last_error = str(exc)
                    self.notify(f"[supervisor] report failed: {exc}")

    # ----------------------------------------------------------------- LLM
    def _get_agent(self, kind: str):
        """One agent per job type, each with its own instructions but the same tools and the same LLM."""
        if kind not in self._agents:
            from langchain.agents import create_agent

            from .agent import make_llm
            from .live_tools import SUPERVISOR_TOOLS

            if self._llm is None:
                self._llm = make_llm()
            prompt = SUPERVISOR_PROMPT if kind == "report" else BRIEF_PROMPT
            self._agents[kind] = create_agent(model=self._llm, tools=SUPERVISOR_TOOLS, system_prompt=prompt)
        return self._agents[kind]

    def _ask(self, kind: str, prompt: str) -> tuple[str, list[str], str]:
        """Run one agent job. Returns (text, tool_calls_used, error). Never raises."""
        with self._llm_lock:
            try:
                agent = self._get_agent(kind)
                result = agent.invoke({"messages": [{"role": "user", "content": prompt}]}, config={"recursion_limit": 14})
                msgs = result["messages"]
                used = [f"{c['name']}({', '.join(f'{k}={v}' for k, v in c['args'].items())})"
                        for m in msgs for c in (getattr(m, "tool_calls", None) or [])]
                text = _content_text(msgs[-1].content).strip()
                if not text:
                    return "", used, "the model returned an empty answer"
                return text, used, ""
            except Exception as exc:
                return "", [], f"{type(exc).__name__}: {exc}"

    # --------------------------------------------------------------- report
    def generate_report(self, reason: str = "manual") -> Path:
        rt, now = self.rt, time.time()
        since = self._last_report_ts or self._armed_at
        snap = dict(rt.monitor.latest) or rt.analyzer.assess_all()
        if not snap:
            raise RuntimeError("no telemetry yet: start the factory first")

        digest = self._digest(snap, since, now)
        text, used, err = self._ask("report", digest)
        if err:
            self.last_error = err
            analysis = self._fallback_analysis(snap)
            llm_note = f"The AI analysis was unavailable ({err}); the analysis below was generated by fixed rules instead."
            headline = self._fallback_headline(snap)
        else:
            headline, analysis = self._split_headline(text, snap)
            llm_note = ""
        self._last_headline = headline

        self.report_count += 1
        path = self._write(snap, since, now, reason, headline, analysis, used, llm_note)
        self._last_report_ts = now
        self.last_report_path = path
        counts = self._counts(snap)
        self.notify(f"[supervisor] report #{self.report_count} saved: {self._rel(path)}\n"
                    f"   {counts}\n   HEADLINE: {headline}" + (f"\n   (note: {llm_note})" if llm_note else ""))
        return path

    @staticmethod
    def _rel(path: Path) -> str:
        try:
            return str(path.relative_to(Path.cwd()))
        except ValueError:
            return str(path)

    @staticmethod
    def _counts(snap) -> str:
        c = {}
        for a in snap.values():
            c[a.status] = c.get(a.status, 0) + 1
        return ", ".join(f"{n} {s}" for s, n in sorted(c.items(), key=lambda kv: -STATUS_ORDER[kv[0]]))

    @staticmethod
    def _split_headline(text: str, snap) -> tuple[str, str]:
        lines = text.strip().splitlines()
        for i, line in enumerate(lines):
            if line.strip().upper().startswith("HEADLINE"):
                head = line.split(":", 1)[1].strip(" *") if ":" in line else line.strip()
                rest = "\n".join(lines[:i] + lines[i + 1:]).strip()
                return head or Supervisor._fallback_headline(snap), rest
        first = lines[0].strip(" #*") if lines else ""
        return first[:200] or Supervisor._fallback_headline(snap), text.strip()

    # ------------------------------------------------------------- digest
    def _window_stats(self, a: Assessment, since: float) -> str:
        rows = self.rt.store.since(a.asset_id, since)
        if not rows:
            return ""
        if a.kind == "engine":
            return f"window: cycles {rows[0].values['cycle']} to {rows[-1].values['cycle']}"
        def rng(key, fn=None):
            v = [(fn(r.values) if fn else r.values[key]) for r in rows]
            return v
        torque, rpm = rng("torque"), rng("rpm")
        gap = rng(None, lambda v: v["process_temp"] - v["air_temp"])
        wear = rng("tool_wear")
        return (f"window: torque mean {sum(torque)/len(torque):.1f} max {max(torque):.1f}; rpm mean {sum(rpm)/len(rpm):.0f} min {min(rpm):.0f}; "
                f"gap mean {sum(gap)/len(gap):.1f} min {min(gap):.1f}; wear {wear[0]:.0f} -> {wear[-1]:.0f}")

    def _digest(self, snap: dict, since: float, until: float) -> str:
        from .live_tools import _signals_line, forecast_text

        rt = self.rt
        n_m = sum(1 for a in snap.values() if a.kind == "machine")
        n_e = len(snap) - n_m
        out = [f"WINDOW {clock(since)} -> {clock(until)} ({(until - since) / 60:.1f} min). Fleet: {n_m} machines, {n_e} engines. "
               f"Status now: {self._counts(snap)}.",
               "ML failure model: " + ("UNAVAILABLE, rules only" if rt.analyzer.ml_note else "available"), ""]
        attention = [a for a in snap.values() if a.status in ("WATCH", "WARNING", "CRITICAL")]
        out.append("ASSETS NEEDING ATTENTION" + ("" if attention else ": none"))
        for a in sorted(attention, key=lambda x: (-STATUS_ORDER[x.status], x.asset_id)):
            label = f" type {a.signals['type']}" if a.kind == "machine" else ""
            prob = f" | ML failure probability {a.prob:.0%}" if a.prob is not None else ""
            out.append(f"- {a.asset_id}{label} {a.status}{prob}: {'; '.join(t for _, t in a.reasons)}")
            out.append(f"    latest: {_signals_line(a)}")
            if a.kind == "machine" and forecast_text(a):
                out.append(f"    forecast: {forecast_text(a)}")
            ws = self._window_stats(a, since)
            if ws:
                out.append(f"    {ws}")
        healthy = [a for a in snap.values() if a not in attention]
        if healthy:
            out.append("HEALTHY: " + ", ".join(
                f"{a.asset_id}" + (f" ({a.prob:.0%})" if a.prob is not None else "") for a in sorted(healthy, key=lambda x: x.asset_id)))
        out.append("")
        events = [e for e in rt.store.events(limit=60, since_ts=since, include_sim=False, min_severity="INFO") if e["kind"] != "BRIEF"][:25]
        out.append("EVENTS IN WINDOW (newest 25, shortened)" + ("" if events else ": none"))
        for e in reversed(events):
            msg = e["message"] if len(e["message"]) <= 170 else e["message"][:167] + "..."
            out.append(f"- {clock(e['ts'])} {e['severity']} {e['asset_id'] or '-'}: {msg}")
        orders = rt.store.work_orders("OPEN")
        out.append("OPEN WORK ORDERS: " + ("; ".join(f"#{o['id']} {o['asset_id']} [{o['priority']}] {o['title']}" for o in orders) or "none"))
        if self._last_headline:
            out.append(f"PREVIOUS REPORT HEADLINE: {self._last_headline}")
        return "\n".join(out)

    # --------------------------------------------------------- report file
    def _write(self, snap, since, now, reason, headline, analysis, used, llm_note) -> Path:
        rt = self.rt
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        path = REPORTS_DIR / f"report_{time.strftime('%Y%m%d_%H%M%S', time.localtime(now))}.md"
        n_m = sum(1 for a in snap.values() if a.kind == "machine")
        L = ["# Plant supervisor report", "",
             f"- Generated: {clock(now, True)} ({reason})",
             f"- Window: {clock(since)} to {clock(now)} ({(now - since) / 60:.1f} min)",
             f"- Run: {rt.store.run_id}, report #{self.report_count}",
             f"- Fleet: {n_m} machines, {len(snap) - n_m} engines: {self._counts(snap)}", "",
             f"**Headline:** {headline}", ""]
        if llm_note:
            L += [f"> {llm_note}", ""]

        machines = sorted((a for a in snap.values() if a.kind == "machine"), key=lambda a: (-STATUS_ORDER[a.status], a.asset_id))
        if machines:
            L += ["## Machines", "", "| Asset | Type | Status | Failure prob | Wear (min) | Torque (Nm) | Speed (rpm) | Temp gap (K) | Flags |",
                  "|---|---|---|---|---|---|---|---|---|"]
            for a in machines:
                s = a.signals
                prob = f"{a.prob:.0%}" if a.prob is not None else "n/a"
                L.append(f"| {a.asset_id} | {s['type']} | {a.status} | {prob} | {s['tool_wear']:.0f} | {s['torque']:.1f} | "
                         f"{s['rpm']:.0f} | {s['gap']:.1f} | {_md(', '.join(a.flagged_rules()) or '-')} |")
            L.append("")
        engines = sorted((a for a in snap.values() if a.kind == "engine"), key=lambda a: (-STATUS_ORDER[a.status], a.asset_id))
        if engines:
            L += ["## Engines", "", "| Asset | Status | Cycle | RUL estimate | RUL conservative | Note |", "|---|---|---|---|---|---|"]
            for a in engines:
                r = a.rul
                est = (f"{r['cap']:.0f}+" if r["rul"] >= r["cap"] - 1 else f"{r['rul']:.0f}") if r else "n/a"
                cons = f"{r['conservative']:.0f}" if r else "n/a"
                L.append(f"| {a.asset_id} | {a.status} | {a.signals.get('cycle', '-')} | {est} | {cons} | {_md('; '.join(a.notes) or '-')} |")
            L.append("")

        events = rt.store.events(limit=30, since_ts=since, include_sim=False)
        L += ["## Events in this window", ""]
        if events:
            L += ["| Time | Severity | Asset | Event |", "|---|---|---|---|"]
            L += [f"| {clock(e['ts'])} | {e['severity']} | {e['asset_id'] or '-'} | {_md(e['message'])} |" for e in reversed(events)]
        else:
            L.append("No events in this window.")
        L += ["", "## Supervisor analysis", "", analysis.strip(), ""]

        L += ["## Open items", ""]
        problems = rt.monitor.active_problems()
        L += [f"- {p['asset_id']} has been {p['status']} since {clock(p['since'])}" for p in problems] or ["- No asset is currently WARNING or CRITICAL."]
        orders = rt.store.work_orders("OPEN")
        L += [f"- Work order #{o['id']} ({o['priority']}) {o['asset_id']}: {_md(o['title'])} [proposed by {o['created_by']}, awaiting a human]" for o in orders]
        unacked = rt.store.events(limit=100, min_severity="WARNING", unacked_only=True, this_run_only=True, include_sim=False)
        L.append(f"- {len(unacked)} unacknowledged WARNING/CRITICAL events this run (use /ack).")

        older = rt.store.events(limit=10, until_ts=since, min_severity="WARNING", include_sim=False)
        L += ["", "## Earlier events (WARNING and above, before this window)", ""]
        L += [f"- {clock(e['ts'], True)} {e['severity']} {e['asset_id'] or '-'}: {_md(e['message'])}" for e in older] or ["- None recorded."]
        if used:
            L += ["", f"_Tools the supervisor used for this report: {', '.join(used)}_"]
        path.write_text("\n".join(L) + "\n", encoding="utf-8")
        return path

    # ----------------------------------------------------------- fallbacks
    @staticmethod
    def _fallback_headline(snap) -> str:
        crit = [a.asset_id for a in snap.values() if a.status == "CRITICAL"]
        warn = [a.asset_id for a in snap.values() if a.status == "WARNING"]
        if crit:
            return f"CRITICAL: {', '.join(crit)} need immediate attention" + (f"; WARNING: {', '.join(warn)}" if warn else "") + "."
        if warn:
            return f"WARNING: {', '.join(warn)} need maintenance soon; nothing critical."
        return "All monitored assets are within normal limits."

    @staticmethod
    def _fallback_analysis(snap) -> str:
        bad = sorted((a for a in snap.values() if a.status in ("WATCH", "WARNING", "CRITICAL")),
                     key=lambda a: (-STATUS_ORDER[a.status], a.asset_id))
        if not bad:
            return "### Analysis\n- Every asset is within normal limits.\n\n### Recommended actions\n1. No action needed."
        lines = ["### Analysis"]
        lines += [f"- {a.asset_id} {a.status}: {'; '.join(t for _, t in a.reasons)}" for a in bad]
        lines += ["", "### Recommended actions"]
        lines += [f"{i}. {a.asset_id}: {action_for(a)}." for i, a in enumerate(bad, 1)]
        return "\n".join(lines)

    # ----------------------------------------------------------- incidents
    def request_brief(self, asset_id: str, assessment: Assessment):
        """Called by the monitor when an asset turns CRITICAL. Queued so the monitor never waits for the LLM."""
        if not self.enabled:
            return
        now = time.time()
        if now - self._last_brief.get(asset_id, 0) < INCIDENT_BRIEF_COOLDOWN_SECONDS:
            return
        if self._briefs.qsize() >= 4:   # a storm of alerts: the table and the report will cover the rest
            return
        self._last_brief[asset_id] = now
        self._briefs.put((asset_id, assessment))

    def _brief_loop(self):
        while not self._stop.is_set():
            try:
                aid, a = self._briefs.get(timeout=1.0)
            except queue.Empty:
                continue
            try:
                self.brief_incident(aid, a)
            except Exception as exc:
                self.notify(f"[supervisor] incident brief for {aid} failed: {exc}")
            self._stop.wait(BRIEF_MIN_GAP_SECONDS)

    def brief_incident(self, asset_id: str, a: Assessment) -> str:
        from .live_tools import _signals_line, forecast_text

        rt = self.rt
        detail = [f"INCIDENT: {asset_id} just became CRITICAL.", f"Reasons: {'; '.join(t for _, t in a.reasons)}",
                  f"Latest: {_signals_line(a)}"]
        if a.prob is not None:
            detail.append(f"ML failure probability: {a.prob:.0%}")
        if a.kind == "machine" and forecast_text(a):
            detail.append("Forecast: " + forecast_text(a))
        orders = rt.store.work_orders("OPEN", asset_id)
        detail.append("Open work orders for this asset: " + ("; ".join(f"#{o['id']} {o['priority']} {o['title']}" for o in orders) or "none"))
        text, used, err = self._ask("brief", "\n".join(detail))
        if err:
            if not self._brief_failure_shown:   # say it once; the alerts themselves do not depend on the LLM
                self._brief_failure_shown = True
                self.notify(f"[supervisor] incident briefs are unavailable right now ({err}). Alerts and reports still work; "
                            "I will stay quiet about this until it recovers.")
            return ""
        self._brief_failure_shown = False
        rt.store.add_event("INFO", asset_id, "BRIEF", text, {"tools": used})
        self.notify(f"[supervisor] incident brief for {asset_id}:\n" + "\n".join("   " + ln for ln in text.splitlines()))
        return text
