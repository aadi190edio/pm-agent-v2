"""Agent tools that read the LIVE plant (and file work orders). They are advisory: nothing here controls a machine."""
import time

from langchain_core.tools import tool

from .analytics import STATUS_ORDER, Assessment
from .runtime import get_runtime
from .store import clock

NOT_LIVE = "There is no live telemetry: the factory has not been started. Tell the user to type /start_factory."


def _snapshot(rt) -> dict[str, Assessment]:
    """The monitor's latest view if it is fresh, otherwise a new assessment."""
    if rt.monitor.running and rt.monitor.latest:
        return rt.monitor.latest
    return rt.analyzer.assess_all()


def _signals_line(a: Assessment) -> str:
    if a.kind == "machine":
        s = a.signals
        return (f"wear {s['tool_wear']:.0f} min, torque {s['torque']:.1f} Nm, rpm {s['rpm']:.0f}, "
                f"temp gap {s['gap']:.1f} K, power {s['power_w']:.0f} W")
    if a.rul:
        r = a.rul
        est = f"{r['cap']:.0f}+" if r["rul"] >= r["cap"] - 1 else f"{r['rul']:.0f}"
        return f"cycle {a.signals.get('cycle')}, RUL {est} cycles (conservative {r['conservative']:.0f})"
    return f"cycle {a.signals.get('cycle')}"


def _fmt_event(e: dict) -> str:
    return f"#{e['id']} {clock(e['ts'])} {e['severity']} {e['asset_id'] or '-'}: {e['message']}"


@tool
def get_fleet_status() -> str:
    """Current status of EVERY asset in the live plant (workshop machines and engines), worst first.
    Use it for questions like 'how is the plant doing', 'what needs attention', 'which machines are at risk'."""
    rt = get_runtime()
    if not rt.live:
        return NOT_LIVE
    snap = _snapshot(rt)
    if not snap:
        return "The factory just started; no assessment is ready yet. Try again in a few seconds."
    counts = {}
    for a in snap.values():
        counts[a.status] = counts.get(a.status, 0) + 1
    head = f"Plant status at {clock(time.time())}: " + ", ".join(f"{n} {s}" for s, n in sorted(counts.items(), key=lambda kv: -STATUS_ORDER[kv[0]]))
    lines = [head]
    for aid, a in sorted(snap.items(), key=lambda kv: (-STATUS_ORDER[kv[1].status], kv[0])):
        label = f" ({a.signals['type']})" if a.kind == "machine" else ""
        prob = f" | failure prob {a.prob:.0%}" if a.prob is not None else ""
        why = f" | {'; '.join(a.top_reasons(2))}" if a.reasons else ""
        lines.append(f"{aid}{label} {a.status}{prob} | {_signals_line(a)}{why}")
    if rt.analyzer.ml_note:
        lines.append("NOTE: " + rt.analyzer.ml_note)
    return "\n".join(lines)


@tool
def get_asset_status(asset_id: str) -> str:
    """Full picture of ONE live asset: latest readings, ML failure probability, which physical rules are
    triggered or near, trends, anomalies, open work orders and its recent events.
    asset_id looks like 'CNC-03' (workshop machine) or 'ENG-012' (engine)."""
    rt = get_runtime()
    if not rt.live:
        return NOT_LIVE
    aid = rt.store.resolve(asset_id)
    if not aid:
        return f"Unknown asset '{asset_id}'. Known assets: {', '.join(rt.store.assets())}."
    a = _snapshot(rt).get(aid) or rt.analyzer.assess_one(aid)
    if a is None:
        return f"No readings for {aid} yet."
    lines = [f"{aid} status {a.status} (confirmed {rt.monitor.confirmed_status(aid)}) - {_signals_line(a)}"]
    if a.kind == "machine":
        s = a.signals
        lines.append(f"Type {s['type']}; air {s['air_temp']:.1f} K, process {s['process_temp']:.1f} K; readings are the median of the last few samples.")
        lines.append("ML failure probability: " + (f"{a.prob:.0%}" if a.prob is not None else "unavailable"))
        for mode, (st, detail) in a.rules.items():
            lines.append(f"Rule {mode}: {st} - {detail}")
        lines.append("Forecast: " + (forecast_text(a) or "not enough data yet"))
        if a.anomalies:
            lines.append("Anomalies: " + "; ".join(a.anomalies))
    elif a.rul:
        r = a.rul
        lines.append(f"RUL estimate {r['rul']:.0f} cycles, safety margin {r['margin']:.1f}, conservative {r['conservative']:.0f}; "
                     f"altitude {r['altitude']:.0f}, mach {r['mach']:.2f}.")
        hist = rt.analyzer.rul_history.get(aid, [])[-6:]
        if len(hist) >= 2:
            lines.append("RUL trend (cycle: estimate): " + ", ".join(f"{c}: {e:.0f}" for c, e, _ in hist))
    for n in a.notes:
        lines.append("NOTE: " + n)
    if a.reasons:
        lines.append("Why the status: " + "; ".join(t for _, t in a.reasons))
    orders = rt.store.work_orders("OPEN", aid)
    if orders:
        lines.append("Open work orders: " + "; ".join(f"#{o['id']} {o['priority']} '{o['title']}'" for o in orders))
    events = rt.store.events(limit=3, asset_id=aid, include_sim=False, min_severity="WATCH")
    if events:
        lines.append("Recent events: " + " | ".join(_fmt_event(e) for e in events))
    return "\n".join(lines)


def forecast_text(a: Assessment) -> str:
    fc, parts = a.forecast, []
    if fc.get("wear_per_real_min") is not None:
        parts.append(f"tool wear grows about {fc['wear_per_real_min']:.1f} tool-min per real minute")

    def eta(key_rem, key_eta, what):
        if key_rem in fc:
            when = f", about {fc[key_eta]:.1f} real min away" if fc.get(key_eta) else ""
            parts.append(f"{what} in {fc[key_rem]:.0f} tool-min{when}")

    eta("to_twf_window", "eta_twf_window_min", "the 200 min replacement window starts")
    eta("to_twf_limit", "eta_twf_limit_min", "the 240 min wear limit is reached")
    if "to_osf" in fc:
        eta("to_osf", "eta_osf_min", f"overstrain limit is reached at {fc['osf_wear']:.0f} min of wear (at the current torque)")
    return "; ".join(parts)


@tool
def forecast_asset(asset_id: str) -> str:
    """When will a live workshop machine hit its next wear or overstrain limit, extrapolated from its current trend?
    Use it for 'when does CNC-03 need a tool change' or 'how long until it fails'."""
    rt = get_runtime()
    if not rt.live:
        return NOT_LIVE
    aid = rt.store.resolve(asset_id)
    if not aid:
        return f"Unknown asset '{asset_id}'. Known assets: {', '.join(rt.store.assets())}."
    a = _snapshot(rt).get(aid) or rt.analyzer.assess_one(aid)
    if a is None:
        return f"No readings for {aid} yet."
    if a.kind == "engine":
        hist = rt.analyzer.rul_history.get(aid, [])
        if len(hist) < 2:
            return f"{aid}: not enough cycles replayed yet to see a trend."
        (c0, e0, _), (c1, e1, k1) = hist[0], hist[-1]
        per_cycle = (e0 - e1) / max(c1 - c0, 1)
        return (f"{aid}: RUL estimate went from {e0:.0f} (cycle {c0}) to {e1:.0f} (cycle {c1}), about {per_cycle:.2f} cycles of life lost per cycle; "
                f"conservative RUL is now {k1:.0f} cycles.")
    return f"{aid}: " + (forecast_text(a) or "not enough data for a trend yet.")


@tool
def get_asset_history(asset_id: str, minutes: float = 5.0) -> str:
    """Min / mean / max of an asset's signals over the last N real minutes (default 5), to see a trend or a spike."""
    rt = get_runtime()
    if not rt.live:
        return NOT_LIVE
    aid = rt.store.resolve(asset_id)
    if not aid:
        return f"Unknown asset '{asset_id}'. Known assets: {', '.join(rt.store.assets())}."
    rows = rt.store.since(aid, time.time() - max(minutes, 0.1) * 60)
    if not rows:
        return f"No readings for {aid} in the last {minutes:g} minutes."
    head = f"{aid}: {len(rows)} readings from {clock(rows[0].ts)} to {clock(rows[-1].ts)}"
    if rows[0].kind == "engine":
        return head + f"; cycles {rows[0].values['cycle']} to {rows[-1].values['cycle']}."
    def stat(name, fn):
        v = [fn(r.values) for r in rows]
        return f"{name} first {v[0]:.1f} / last {v[-1]:.1f} (min {min(v):.1f}, mean {sum(v)/len(v):.1f}, max {max(v):.1f})"
    return "\n".join([head,
                      stat("torque Nm", lambda v: v["torque"]), stat("speed rpm", lambda v: v["rpm"]),
                      stat("process temp K", lambda v: v["process_temp"]),
                      stat("temp gap K", lambda v: v["process_temp"] - v["air_temp"]),
                      stat("tool wear min", lambda v: v["tool_wear"])])


@tool
def get_recent_events(limit: int = 10, min_severity: str = "WARNING", asset_id: str = "") -> str:
    """Recent plant events (alerts, recoveries, tool changes), newest first, from the persistent event log.
    min_severity: INFO, WATCH, WARNING or CRITICAL. asset_id optional, e.g. 'CNC-03'."""
    rt = get_runtime()
    aid = rt.store.resolve(asset_id) if asset_id else None
    if asset_id and not aid:
        return f"Unknown asset '{asset_id}'."
    sev = min_severity.upper() if min_severity.upper() in STATUS_ORDER else "WARNING"
    events = rt.store.events(limit=max(1, min(int(limit), 40)), min_severity=sev, asset_id=aid, include_sim=False)
    if not events:
        return f"No events of severity {sev} or higher" + (f" for {aid}." if aid else ".")
    return "\n".join(_fmt_event(e) for e in events)


@tool
def get_latest_report() -> str:
    """The most recent shift report written by the supervisor agent (the start of it)."""
    rt = get_runtime()
    path = rt.supervisor.last_report_path
    if not path or not path.exists():
        return "No supervisor report has been written yet. The user can turn it on with /on_supervisor or ask for one with /report."
    text = path.read_text(encoding="utf-8")
    return f"{path.name}\n" + (text if len(text) < 4000 else text[:4000] + "\n[... truncated ...]")


@tool
def create_work_order(asset_id: str, priority: str, title: str, description: str) -> str:
    """Open a maintenance work order for a live asset. It is only a PROPOSAL until a human approves it.
    priority: High, Medium or Low. If an open order with the same asset and priority exists, that one is returned."""
    rt = get_runtime()
    aid = rt.store.resolve(asset_id)
    if not aid:
        return f"Unknown asset '{asset_id}'. Known assets: {', '.join(rt.store.assets()) or 'none (factory not started)'}."
    if priority.strip().capitalize() not in {"High", "Medium", "Low"}:
        return "priority must be High, Medium or Low."
    order, created = rt.store.add_work_order(aid, priority, title.strip()[:120], description.strip()[:600], "agent")
    if created:
        ev = rt.store.add_event("INFO", aid, "WORK_ORDER", f"work order #{order['id']} proposed for {aid}: [{order['priority']}] {order['title']}")
        rt.broadcast(ev)
        return f"Work order #{order['id']} created for {aid} (priority {order['priority']}, status OPEN). It is a proposal: a human must approve and carry it out."
    return f"An open work order already exists for {aid} at priority {order['priority']}: #{order['id']} '{order['title']}'. No duplicate created."


@tool
def list_work_orders(status: str = "OPEN") -> str:
    """List maintenance work orders. status: OPEN or CLOSED."""
    rt = get_runtime()
    orders = rt.store.work_orders(status.upper() if status.upper() in {"OPEN", "CLOSED"} else "OPEN")
    if not orders:
        return f"No {status.upper()} work orders."
    return "\n".join(f"#{o['id']} {clock(o['ts'])} {o['asset_id']} [{o['priority']}] {o['title']} - {o['description']}" for o in orders)


# What each agent may use
SUPERVISOR_TOOLS = [get_asset_status, get_asset_history, forecast_asset, get_recent_events, create_work_order, list_work_orders]
CHAT_LIVE_TOOLS = [get_fleet_status, get_asset_status, get_asset_history, forecast_asset, get_recent_events,
                   get_latest_report, create_work_order, list_work_orders]
