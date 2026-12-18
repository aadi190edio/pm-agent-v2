"""The chat shell: slash commands for the plant, plain text for the agent.

Kept separate from chat.py so it can be tested without a terminal.
"""
import os
import time
import uuid

from . import console
from .analytics import STATUS_ORDER
from .config import REPORTS_DIR
from .runtime import Runtime, get_runtime
from .store import clock
from .supervisor import _content_text
from .telemetry import FAULTS

HELP = """\
PLANT
  /start_factory            start the factory: telemetry streams in and the monitor starts watching
  /stop_factory             stop telemetry and the monitor
  /status                   live table of every asset (no AI call, instant)
  /alerts [n] [level]       recent events, e.g. /alerts 20 warning     (level: info, watch, warning, critical)
  /ack [id|all]             acknowledge alerts
SUPERVISOR AGENT
  /on_supervisor [minutes]  switch on the supervisor: a written report every N minutes (default 2) + incident briefs
  /off_supervisor           switch it off
  /report                   write a report right now
  /reports                  list the saved reports
WORK ORDERS
  /orders [closed]          list work orders (the agent only PROPOSES them)
  /close <id>               mark a work order done
DEMO CONTROLS (simulator only)
  /inject <asset> <fault>   overstrain | heat | wear     e.g. /inject CNC-03 overstrain
  /clear <asset>            remove a fault
  /service <asset>          perform maintenance: new tool, fault gone, open work orders closed
CHAT
  anything else             ask the agent, e.g. "which machines need attention?" or "when does CNC-02 need a tool change?"
  /new                      forget this conversation      /quit  exit
"""


class Shell:
    def __init__(self, agent=None, rt: Runtime | None = None, out=print):
        self.rt = rt or get_runtime()
        self.agent, self.out = agent, out
        self.thread_id = str(uuid.uuid4())
        self._unseen: list[dict] = []   # WARNING/CRITICAL alerts the chat agent has not been told about yet
        self.rt.listeners.append(self._on_event)
        self.rt.supervisor.notify = self.out

    # ------------------------------------------------------------ events
    def _on_event(self, ev: dict):
        text = console.format_event(ev)
        if text:
            self.out(text)
        if ev["severity"] in ("WARNING", "CRITICAL") and ev["kind"] in ("ALERT", "STILL_ACTIVE"):
            self._unseen.append(ev)
            del self._unseen[:-20]

    # ---------------------------------------------------------- dispatch
    def handle(self, line: str) -> bool:
        """Process one line. Returns False when the user wants to quit."""
        line = line.strip()
        if not line:
            return True
        if not line.startswith("/"):
            self.chat(line)
            return True
        cmd, *args = line.split()
        cmd = cmd.lower()
        try:
            if cmd in ("/quit", "/exit"):
                return False
            fn = getattr(self, "cmd_" + cmd[1:], None)
            if fn is None:
                self.out(f"Unknown command {cmd}. Type /help.")
            else:
                fn(args)
        except Exception as exc:  # a typo must never kill the session
            self.out(f"[error] {type(exc).__name__}: {exc}")
        return True

    # ------------------------------------------------------------ plant
    def cmd_help(self, args):
        self.out(HELP)

    def cmd_start_factory(self, args):
        if not self.rt.factory.running:
            self.out("Loading the models (the first start can take a few seconds)...")
        self.out(self.rt.start_factory())
        if not self.rt.supervisor.enabled:
            self.out("Tip: /status shows the fleet; /on_supervisor adds written reports and incident briefs.")

    def cmd_stop_factory(self, args):
        self.out(self.rt.stop_factory())

    def cmd_status(self, args):
        rt = self.rt
        if not rt.live and not rt.store.assets():
            return self.out("The factory is not running. Type /start_factory.")
        snap = rt.monitor.latest if rt.monitor.running and rt.monitor.latest else rt.analyzer.assess_all()
        self.out(console.fleet_table(snap))
        if rt.analyzer.ml_note:
            self.out("NOTE: " + rt.analyzer.ml_note)
        if rt.factory.engine_note:
            self.out("NOTE: " + rt.factory.engine_note)

    def cmd_alerts(self, args):
        n, level = 15, "INFO"
        for a in args:
            if a.isdigit():
                n = int(a)
            elif a.upper() in STATUS_ORDER:
                level = a.upper()
        self.out(console.event_lines(self.rt.store.events(limit=n, min_severity=level)))
        self.out("(* = needs acknowledging)")

    def cmd_ack(self, args):
        arg = args[0] if args else "all"
        if arg.lower() == "all":
            self.out(f"Acknowledged {self.rt.store.ack(None)} alert(s).")
        elif arg.isdigit():
            self.out(f"Acknowledged {self.rt.store.ack(int(arg))} alert(s).")
        else:
            self.out("Usage: /ack <event id>  or  /ack all")

    # -------------------------------------------------------- supervisor
    def cmd_on_supervisor(self, args):
        minutes = None
        if args:
            try:
                minutes = float(args[0])
                if minutes <= 0:
                    raise ValueError
            except ValueError:
                return self.out("Usage: /on_supervisor [minutes], for example /on_supervisor 3")
        sup = self.rt.supervisor
        sup.start(minutes)
        self.out(f"Supervisor ON: a report every {sup.interval_min:g} min in {REPORTS_DIR.name}/, plus an incident brief when an asset turns CRITICAL.")
        if sup._llm is None and not os.getenv("GROQ_API_KEY"):
            self.out("WARNING: GROQ_API_KEY is not set, so reports will fall back to rule-based text.")
        if not self.rt.live:
            self.out("The factory is not running yet; reporting starts once you type /start_factory.")

    def cmd_off_supervisor(self, args):
        self.rt.supervisor.stop()
        self.out("Supervisor OFF. Alerts from the monitor continue.")

    def cmd_report(self, args):
        if not self.rt.live and not self.rt.store.assets():
            return self.out("Start the factory first (/start_factory).")
        self.out("Writing a report (the supervisor agent may call a few tools, so this can take 10-30 s)...")
        self.rt.supervisor.generate_report("manual")

    def cmd_reports(self, args):
        files = sorted(REPORTS_DIR.glob("report_*.md"), reverse=True)[:10] if REPORTS_DIR.exists() else []
        self.out("\n".join(f"{p.name}   ({time.strftime('%H:%M:%S', time.localtime(p.stat().st_mtime))})" for p in files) or "No reports yet.")

    # -------------------------------------------------------- work orders
    def cmd_orders(self, args):
        status = "CLOSED" if args and args[0].lower() == "closed" else "OPEN"
        orders = self.rt.store.work_orders(status)
        self.out("\n".join(f"#{o['id']} {clock(o['ts'])} {o['asset_id']} [{o['priority']}] {o['title']} (by {o['created_by']})" for o in orders)
                 or f"No {status} work orders.")

    def cmd_close(self, args):
        if not args or not args[0].isdigit():
            return self.out("Usage: /close <work order id>")
        n = self.rt.store.close_work_orders(order_id=int(args[0]))
        self.out(f"Closed work order #{args[0]}." if n else f"No open work order #{args[0]}.")

    # ----------------------------------------------------------- demo
    def _asset(self, args, usage):
        if not args:
            self.out(usage)
            return None
        aid = self.rt.store.resolve(args[0])
        if not aid:
            self.out(f"Unknown asset '{args[0]}'. Start the factory and use /status to see the ids.")
        return aid

    def cmd_inject(self, args):
        if len(args) < 2:
            return self.out("Usage: /inject <asset> <fault>\n" + "\n".join(f"  {k:<11}{v}" for k, v in FAULTS.items()))
        aid = self._asset(args, "")
        if aid:
            self.out(self.rt.factory.inject(aid, args[1].lower(), None))

    def cmd_clear(self, args):
        aid = self._asset(args, "Usage: /clear <asset>")
        if aid:
            self.out(self.rt.factory.clear(aid))

    def cmd_service(self, args):
        aid = self._asset(args, "Usage: /service <asset>")
        if aid:
            self.out(self.rt.factory.service(aid))

    def cmd_new(self, args):
        self.thread_id = str(uuid.uuid4())
        self.out("(new conversation)")

    # --------------------------------------------------------------- chat
    def chat(self, text: str):
        if self.agent is None:
            return self.out("No agent is configured.")
        prefix = ""
        if self._unseen:
            lines = [f"- {clock(e['ts'])} {e['severity']}: {e['message']}" for e in self._unseen[-5:]]
            prefix = "[Plant alerts since your last message (from the monitor)]\n" + "\n".join(lines) + "\n\nUser message: "
            self._unseen.clear()
        try:
            result = self.agent.invoke({"messages": [{"role": "user", "content": prefix + text}]},
                                       config={"configurable": {"thread_id": self.thread_id}})
        except KeyboardInterrupt:
            return self.out("(interrupted)")
        except Exception as exc:
            return self.out(f"[error] the agent call failed: {type(exc).__name__}: {exc}")
        msgs = result["messages"]
        last_human = max(i for i, m in enumerate(msgs) if m.type == "human")
        for m in msgs[last_human + 1:]:
            for call in getattr(m, "tool_calls", None) or []:
                self.out(console.paint(f"   [tool] {call['name']}({call['args']})", console.DIM))
        self.out(f"\nagent> {_content_text(msgs[-1].content).strip()}\n")
