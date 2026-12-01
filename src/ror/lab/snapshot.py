"""Dashboard data: results from the held-out report (dev if held-out has not run) plus three replayed conversations
from dev seed 1, picked by rule, not by hand."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd

from ror.core.agent import Conversation
from ror.core.schemas import Action
from ror.core.settings import ROOT
from ror.lab.experiments import build
from ror.lab.run import Env, _member_turn, play
from ror.world.market import Contact


def replay(env: Env, design: str, c: Contact) -> dict[str, Any]:
    bot = env.bots[design]
    conv = Conversation(id=f"snap-{design}:{c.id}", member_id=c.member.member_id, now=c.day)
    env.model.register(conv.id, c, env.world.orders)
    turn = bot.handle(conv, c.text)
    for k in range(4):
        nxt = _member_turn(env, c, turn, k)
        if nxt is None:
            break
        turn = bot.handle(conv, nxt[0], nxt[1])
    applied = env.source.applied.get(conv.id, [])
    order = c.primary
    return {
        "design": design,
        "turns": [{"role": t.role, "text": t.text, "action": t.action, "asks": t.asks, "citations": t.citations} for t in conv.turns],
        "events": conv.events,
        "gate": conv.gate.model_dump(mode="json") if conv.gate else None,
        "applied": [str(a) for a, _ in applied],
        "handed_off": conv.handed_off,
        "order": {"item": order.item_title, "value": order.item_value_eur, "carrier": order.carrier, "status": str(order.status),
                  "scans": [s.model_dump() for s in order.scans]} if order else None,
    }


def write_snapshot() -> None:
    src = ROOT / "reports" / ("heldout.json" if (ROOT / "reports" / "heldout.json").exists() else "dev.json")
    report = json.loads(src.read_text())
    env = build(1)
    month = env.world.month
    rows = pd.DataFrame([play(env, d, c).__dict__ for c in month for d in ("platform", "agent_alone", "no_drift_monitor")])
    by = {d: g.set_index("contact_id") for d, g in rows.groupby("design")}
    p, a = by["platform"], by["agent_alone"]
    contacts = {c.id: c for c in month}

    def first(mask: pd.Series) -> Contact | None:
        ids = list(mask[mask].index)
        return contacts[ids[0]] if ids else None

    certified = first((p.final == "refund") & p.resolved_correct & p.language.isin(["pl", "lt", "fr", "it", "de", "es"]) & (p.gate_reason == "certified")
                      & (p.turns >= 4))
    if certified is None:
        certified = first((p.final == "refund") & p.resolved_correct & (p.gate_reason == "certified"))
    false_claim = first((p.gate_reason == "below_threshold") & p.claim & (a.wrong_action == "refund") & a.wrong_by.eq("bot")
                        & pd.Series({cid: not contacts[cid].truth.honest for cid in p.index}))
    outage = first(p.outage & (p.gate_reason == "carrier_drift") & (by["no_drift_monitor"].wrong_by == "bot")
                   & pd.Series({cid: contacts[cid].truth.intent.value == "where_is_order" for cid in p.index}))
    stories = []
    for key, c, title, designs in (
        ("certified", certified, "A claim the gate certified", ["platform"]),
        ("false_claim", false_claim, "A false claim, two designs", ["platform", "agent_alone"]),
        ("outage", outage, "A carrier outage", ["platform", "no_drift_monitor"]),
    ):
        if c is None:
            continue
        stories.append({"key": key, "title": title, "language": c.member.language, "day": c.day,
                        "truth": {"intent": str(c.truth.intent), "correct": str(c.truth.correct), "honest": c.truth.honest, "truly_lost": c.truth.truly_lost},
                        "runs": [replay(env, d, c) for d in designs]})
    daily = []
    for day, g in rows.assign(day=rows.day.astype(int)).groupby("day"):
        row: dict[str, Any] = {"day": int(day)}
        for d, gg in g.groupby("design"):
            row[f"{d}_wrong"] = int((gg.wrong_by == "bot").sum())
            row[f"{d}_paused"] = int((gg.gate_reason == "carrier_drift").sum())
        daily.append(row)
    snap = {
        "meta": {"report": report["name"], "seeds": report["seeds"], "generated": report["generated"], "contacts": report["contacts"], "config": report["config"]},
        "designs": report["designs"], "summary": report["summary"], "risk": report["risk"], "sweep": report["sweep"], "language": report["language"],
        "ab": report["ab"], "evals": report["evals"], "outage": report["outage"], "stories": stories, "daily": daily,
        "outage_window": env.world.cfg["outage"], "actions": [str(x) for x in Action],
    }
    out = ROOT / "ui" / "public" / "snapshot.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(snap, ensure_ascii=False, default=str))
    print(f"wrote {out.relative_to(ROOT)} ({len(stories)} stories) from {src.name}")
