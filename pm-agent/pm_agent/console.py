"""Small helpers for terminal output: colours and the fixed-width tables."""
import os
import sys

from .analytics import STATUS_ORDER, Assessment
from .store import clock

RESET, BOLD, DIM = "\033[0m", "\033[1m", "\033[2m"
COLORS = {"CRITICAL": "\033[1;97;41m", "WARNING": "\033[1;33m", "WATCH": "\033[36m", "OK": "\033[32m", "UNKNOWN": "\033[2m"}
TEXT_COLORS = {"CRITICAL": "\033[1;31m", "WARNING": "\033[33m", "WATCH": "\033[36m", "OK": "\033[32m", "UNKNOWN": "\033[2m"}

_use_color = True


def setup(color: bool | None = None):
    """Turn on ANSI colours (also on Windows consoles). Colours are skipped if output is not a terminal."""
    global _use_color
    _use_color = sys.stdout.isatty() if color is None else color
    if os.name == "nt":
        os.system("")  # enables ANSI escape processing in the Windows console


def paint(text: str, code: str) -> str:
    return f"{code}{text}{RESET}" if _use_color else text


def format_event(ev: dict) -> str | None:
    """How a new event looks on the console. None = do not print (stored only)."""
    t = clock(ev["ts"])
    sev, kind, msg = ev["severity"], ev["kind"], ev["message"]
    if kind == "SIMULATOR":
        return paint(f"[{t}] {msg}", DIM)
    if kind in ("TOOL_CHANGE", "SERVICE", "REPLAY_END", "WORK_ORDER"):
        return paint(f"[{t}] {msg}", DIM)
    if kind == "BRIEF":
        return None  # the supervisor prints briefs itself
    if kind == "RECOVERED":
        return paint(f"[{t}] OK       {msg}", TEXT_COLORS["OK"])
    if kind == "IMPROVED":
        return paint(f"[{t}] {msg}", TEXT_COLORS["OK"])
    if sev == "CRITICAL":
        bar = "=" * 70
        body = [f"{bar}", f"!!! CRITICAL ALERT  {t}  !!!", msg, f"  (event #{ev['id']}; /ack {ev['id']} to acknowledge)", bar]
        return "\n".join(paint(line, TEXT_COLORS["CRITICAL"]) for line in body)
    if sev == "WARNING":
        return paint(f"[{t}] WARNING  {msg}", TEXT_COLORS["WARNING"])
    return None  # WATCH and INFO are kept in the log (/alerts) but do not interrupt


def fleet_table(snap: dict[str, Assessment]) -> str:
    if not snap:
        return "No assessments yet. Give the factory a few seconds after /start_factory."
    head = f"{'ASSET':<9}{'TYPE':<5}{'STATUS':<10}{'FAIL%':<7}{'WEAR':<7}{'TORQUE':<8}{'RPM':<7}{'GAP K':<7}WHY"
    lines = [paint(head, BOLD)]
    for aid, a in sorted(snap.items(), key=lambda kv: (-STATUS_ORDER[kv[1].status], kv[0])):
        if a.kind == "machine":
            s = a.signals
            prob = f"{a.prob:.0%}" if a.prob is not None else "-"
            row = f"{aid:<9}{s['type']:<5}{a.status:<10}{prob:<7}{s['tool_wear']:<7.0f}{s['torque']:<8.1f}{s['rpm']:<7.0f}{s['gap']:<7.1f}"
        else:
            r = a.rul
            est = "-" if not r else (f"{r['cap']:.0f}+" if r["rul"] >= r["cap"] - 1 else f"{r['rul']:.0f}")
            cons = "-" if not r else f"{r['conservative']:.0f}"
            row = f"{aid:<9}{'eng':<5}{a.status:<10}{'-':<7}{'RUL ' + est:<7}{'cons ' + cons:<8}{'cyc ' + str(a.signals.get('cycle', '-')):<7}{'':<7}"
        why = "; ".join(a.top_reasons(2))[:90]
        lines.append(paint(row, TEXT_COLORS.get(a.status, "")) + why)
    return "\n".join(lines)


def event_lines(events: list[dict]) -> str:
    if not events:
        return "No events yet."
    out = []
    for e in reversed(events):  # oldest first reads naturally
        ack = " " if e["acked"] or e["severity"] not in ("WARNING", "CRITICAL") else "*"
        out.append(f"#{e['id']:<4}{ack}{clock(e['ts'])} {e['severity']:<8} {e['asset_id'] or '-':<8} {e['message']}")
    return "\n".join(out)
