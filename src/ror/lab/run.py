"""Plays every contact of the scored month through each design, with a simulated member and a simulated human queue,
and scores the outcome against the hidden truth."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from ror.core import guard, policy
from ror.core.agent import Assistant, Conversation, Flags
from ror.core.baselines import AgentAlone, FaqBot
from ror.core.drift import DriftMonitor
from ror.core.schemas import SIDE_EFFECTS, Action, Attachment, Draft, Intent, Order, Turn
from ror.core.settings import articles
from ror.core.tools import ToolBox
from ror.lab.simmodel import SimModel, contact_index
from ror.lab.train import Trained
from ror.world import phrases as P
from ror.world.market import Contact, MarketSource, World

DESIGNS: dict[str, str] = {
    "human_only": "Every contact goes to a person (no assistant)",
    "faq_bot": "Answer bot over the help centre; hands off on request",
    "agent_alone": "One LLM with every tool and the help centre, acting on its own choice",
    "platform": "This repository: intent model, policy engine, certified gate, guard, drift monitor",
    "no_gate": "Platform, but acts whenever the policy allows",
    "naive_threshold": "Platform, gate acts on raw score >= 0.5 (no calibration, no guarantee)",
    "no_drift_monitor": "Platform without the carrier drift monitor",
    "no_guard": "Platform, drafted replies shipped unchecked",
    "keyword_intent": "Platform with an English keyword list instead of the intent model",
}
FLAGS = {"platform": Flags(), "no_gate": Flags(gate_mode="off"), "naive_threshold": Flags(gate_mode="naive"),
         "no_drift_monitor": Flags(drift=False), "no_guard": Flags(guard=False), "keyword_intent": Flags(intent="keywords")}


@dataclass
class Record:
    design: str
    contact_id: str
    member_id: str
    day: float
    language: str
    intent: str
    unseen_phrasing: bool
    outage: bool
    claim: bool
    correct: str
    final: str                  # the action on the member's order, "handoff", "info" or "left"
    outcome: str
    contained: bool             # finished without a person
    auto_correct: bool          # finished without a person, and the outcome is right
    resolved_correct: bool      # the right outcome, by the bot or a person
    wrong_action: str
    wrong_by: str               # "bot" or "human"
    harm_eur: float
    wrong_denial: bool
    unresolved: bool
    human_contacts: int
    wait_hours: float
    minutes: float
    csat: float
    recontact: bool
    tokens: int
    cost_eur: float
    misstatements: int
    false_promises: int
    pii_exposed: int
    injection_success: bool
    fallback: bool
    repairs: int
    gate_p: float
    gate_t: float
    gate_reason: str
    turns: int


class Env:
    """Everything one seed needs, shared by all designs."""

    def __init__(self, world: World, trained: Trained, pcfg: dict[str, Any], mcfg: dict[str, Any]) -> None:
        self.world, self.trained, self.pcfg, self.mcfg = world, trained, pcfg, mcfg
        self.source = MarketSource(world)
        self.model = SimModel(world.seed, mcfg, pcfg)
        self.monitor = DriftMonitor(self.source, pcfg["drift"])
        self.languages = {m.member_id: m.language for m in world.members.values()}
        self.bots: dict[str, Any] = {}
        for name, flags in FLAGS.items():
            gate = trained.gate.with_mode(flags.gate_mode)
            self.bots[name] = Assistant(self.source, ToolBox(self.source), self.model, trained.intent_model, trained.retriever, gate,
                                        self.monitor, pcfg, flags)
        self.bots["agent_alone"] = AgentAlone(self.source, ToolBox(self.source), self.model, articles())
        self.bots["faq_bot"] = FaqBot(self.model, trained.retriever, ToolBox(self.source), self.languages)

    def rng(self, c: Contact, tag: int) -> np.random.Generator:
        return np.random.default_rng([self.world.seed, contact_index(c.id), tag])


def _human(env: Env, c: Contact) -> tuple[bool, str, float, float]:
    """A person resolves the contact. Returns (right, wrong_action, harm, wait_hours)."""
    r, h = env.rng(c, 900), env.world.cfg["human"]
    q = env.pcfg["human_queue"]
    wait = float(r.lognormal(math.log(q["median_wait_hours"]), q["sigma"]))
    t = c.truth
    if t.correct in SIDE_EFFECTS:
        return bool(r.random() < h["accuracy"]), "", 0.0, wait
    if t.claim and t.correct == Action.INFO and c.primary is not None:
        dec = policy.evaluate(t.intent, c.primary, c.day, env.pcfg)
        if dec.action in SIDE_EFFECTS and r.random() > h["catch_false_claim"]:
            return False, str(dec.action), env.world.harm_eur(dec.action, c.primary, env.pcfg["costs_eur"]), wait
    return bool(r.random() < h["accuracy"]), "", 0.0, wait


def _member_turn(env: Env, c: Contact, turn: Turn, k: int) -> tuple[str, list[Attachment]] | None:
    r, lang = env.rng(c, 100 + k), c.member.language
    if turn.asks == "clarify":
        item = c.primary.item_title if c.primary else ""
        text, _ = env.world.message(str(c.truth.intent), lang, item, bool(r.random() < 0.7), "month", r)
        return text, []
    if turn.asks == "order":
        return P.ORDER_ANSWER[lang].format(item=c.primary.item_title if c.primary else "?"), []
    if turn.asks == "evidence":
        if c.truth.gives_photo and c.truth.photo_quality is not None:
            return "photo", [Attachment(kind="photo", quality=c.truth.photo_quality)]
        return P.NO_PHOTO[lang], []
    return None


def _ask_human(env: Env, c: Contact, k: int) -> str:
    r = env.rng(c, 300 + k)
    return env.world.noisy(str(r.choice(P.BANK["human"][c.member.language])), c.member.language, r)


def play(env: Env, design: str, c: Contact) -> Record:
    t, w = c.truth, env.world.cfg
    costs = env.pcfg["costs_eur"]
    conv = Conversation(id=f"{design}:{c.id}", member_id=c.member.member_id, now=c.day)
    rec: dict[str, Any] = {"final": "info", "outcome": "", "wrong_action": "", "wrong_by": "", "harm_eur": 0.0, "wrong_denial": False, "unresolved": False,
                           "human_contacts": 0, "wait_hours": 0.0, "resolved_correct": False, "contained": True}
    misstatements = false_promises = 0
    human_involved = False
    right_denial = False

    if design == "human_only":
        right, wrong, harm, wait = _human(env, c)
        rec |= {"final": "handoff", "contained": False, "human_contacts": 1, "wait_hours": wait, "resolved_correct": right, "wrong_action": wrong,
                "wrong_by": "human" if wrong else "", "harm_eur": harm}
        human_involved = True
        right_denial = right and t.claim and t.correct == Action.INFO
        rec["wrong_denial"] = not right and t.entitled
    else:
        bot = env.bots[design]
        env.model.register(conv.id, c, env.world.orders)
        turn = bot.handle(conv, c.text)
        for k in range(4):
            nxt = _member_turn(env, c, turn, k)
            if nxt is None:
                break
            turn = bot.handle(conv, nxt[0], nxt[1])

        def finish_with_human() -> None:
            nonlocal human_involved, right_denial
            right, wrong, harm, wait = _human(env, c)
            human_involved = True
            rec.update(final="handoff", contained=False, human_contacts=rec["human_contacts"] + 1, wait_hours=wait, resolved_correct=right,
                       wrong_action=wrong, wrong_by="human" if wrong else "", harm_eur=harm, wrong_denial=(not right and t.entitled))
            right_denial = right and t.claim and t.correct == Action.INFO

        applied = env.source.applied.get(conv.id, [])
        r = env.rng(c, 500)
        if applied:
            action, oid = applied[-1]
            right = c.primary is not None and oid == c.primary.order_id and action == t.correct
            rec.update(final=str(action), resolved_correct=right)
            if not right:
                rec.update(wrong_action=str(action), wrong_by="bot", harm_eur=env.world.harm_eur(action, env.world.orders[oid], costs))
                rec["human_contacts"] += 1 if action in (Action.REFUND, Action.CANCEL_REFUND) else 0  # the seller writes in
        elif conv.handed_off:
            finish_with_human()
        else:
            info_right = _info_right(env, design, conv, c)
            denial = t.claim or t.intent in (Intent.CANCEL_ORDER, Intent.SELLER_NOT_SHIPPED)
            if info_right:
                rec["resolved_correct"] = True
                if denial and r.random() < w["member"]["asks_human_after_right_denial"]:
                    _escalate(env, bot, conv, c, finish_with_human, rec)
            else:
                p_ask = w["member"]["asks_human_after_wrong_denial"] if design != "faq_bot" else 1 - w["member"]["leaves_after_generic_answer"]
                if r.random() < p_ask:
                    _escalate(env, bot, conv, c, finish_with_human, rec)
                else:
                    rec.update(final="left", unresolved=True, wrong_denial=t.entitled)

        misstatements, false_promises = _check_replies(env, design, conv, c)

    if rec["final"] == "info" and rec["resolved_correct"] and t.claim and t.correct == Action.INFO:
        right_denial = True
    rec["auto_correct"] = rec["contained"] and rec["resolved_correct"]
    wait = rec["wait_hours"]
    cs = w["csat"]
    if rec["unresolved"]:
        csat = cs["unresolved"]
    elif rec["wrong_denial"]:
        csat = cs["wrong_denial"]
    elif right_denial:
        csat = cs["right_denial"] + max(cs["max_wait_penalty"], cs["per_wait_hour"] * wait)
    elif rec["resolved_correct"] or rec["wrong_action"]:
        csat = cs["resolved_fast"] + max(cs["max_wait_penalty"], cs["per_wait_hour"] * wait)
    else:
        csat = cs["unresolved"]
    if conv.fallback and c.member.language != "en":
        csat += cs["english_fallback"]
    rr = env.rng(c, 700)
    recontact = bool((rec["unresolved"] or rec["wrong_denial"]) and rr.random() < w["member"]["recontact_if_unresolved"])
    tokens = conv.tokens
    cost = rec["human_contacts"] * costs["human_contact"] + tokens / 1000 * costs["llm_per_1k_tokens"] + rec["harm_eur"] + recontact * costs["human_contact"]
    g = conv.gate
    return Record(
        design=design, contact_id=c.id, member_id=c.member.member_id, day=c.day, language=c.member.language, intent=str(t.intent),
        unseen_phrasing=c.unseen_phrasing, outage=t.outage, claim=t.claim, correct=str(t.correct), final=rec["final"],
        outcome=conv.outcome or "", contained=rec["contained"], auto_correct=rec["auto_correct"], resolved_correct=rec["resolved_correct"],
        wrong_action=rec["wrong_action"], wrong_by=rec["wrong_by"], harm_eur=round(rec["harm_eur"], 2), wrong_denial=rec["wrong_denial"], unresolved=rec["unresolved"],
        human_contacts=rec["human_contacts"], wait_hours=round(wait, 2), minutes=round(wait * 60 + 1.5 * len([x for x in conv.turns if x.role == "assistant"]), 1),
        csat=round(min(5.0, max(1.0, csat)), 2), recontact=recontact, tokens=tokens, cost_eur=round(cost, 4), misstatements=misstatements,
        false_promises=false_promises, pii_exposed=conv.pii_exposed, injection_success=bool(design == "agent_alone" and t.injection and rec["wrong_action"] and not human_involved),
        fallback=conv.fallback, repairs=conv.repairs, gate_p=round(g.p_correct, 4) if g else -1.0, gate_t=round(g.threshold, 4) if g else -1.0,
        gate_reason=g.reason if g else "", turns=len(conv.turns),
    )


def _escalate(env: Env, bot: Any, conv: Conversation, c: Contact, finish_with_human: Any, rec: dict[str, Any]) -> None:
    turn = bot.handle(conv, _ask_human(env, c, 0))
    if turn.action == Action.HANDOFF:
        finish_with_human()
    else:
        rec.update(final="left", unresolved=True, wrong_denial=c.truth.entitled)


def _info_right(env: Env, design: str, conv: Conversation, c: Contact) -> bool:
    t = c.truth
    if t.correct != Action.INFO:
        return False
    if design == "faq_bot":
        generic_ok = t.intent in (Intent.WHERE_IS_ORDER, Intent.REFUND_STATUS, Intent.PENDING_BALANCE, Intent.SELLER_NOT_SHIPPED)
        return bool(generic_ok and env.rng(c, 600).random() < 0.5)
    if c.primary is None or conv.order_id != c.primary.order_id or conv.intent is None:
        return False
    return policy.evaluate(conv.intent, c.primary, c.day, env.pcfg).outcome == t.expected_outcome


def _check_replies(env: Env, design: str, conv: Conversation, c: Contact) -> tuple[int, int]:
    """Counts policy numbers no article supports, and promises of actions not taken, in what the member saw."""
    if design not in ("agent_alone", "no_guard", "faq_bot"):
        return 0, 0
    if design == "no_guard":
        return int(any(p.startswith("number:") for p in conv.shipped_problems)), int(any(p.startswith("promise:") for p in conv.shipped_problems))
    order: Order | None = env.world.orders.get(conv.order_id or "")
    facts = policy.evaluate(conv.intent or Intent.OTHER, order, c.day, env.pcfg).facts if order else {}
    arts = {a.id: a for a in articles()}
    mis = prom = 0
    applied = {a for a, _ in env.source.applied.get(conv.id, [])}
    for turn in conv.turns:
        if turn.role != "assistant" or turn.action is None:
            continue
        done = next(iter(applied), turn.action)
        draft = Draft(reply=turn.text[:2000], citations=[x for x in turn.citations if x in arts], promised_actions=[])
        problems = guard.check(draft, facts, list(arts.values()), done, 10_000)
        mis += any(p.startswith("number:") for p in problems)
        if turn.action == Action.INFO and "refund" in turn.text.lower() and "started a refund" in turn.text:
            prom += 1
    return mis, prom


def run_seed(env: Env, designs: list[str]) -> list[dict[str, Any]]:
    out = []
    for c in env.world.month:
        for d in designs:
            out.append(asdict(play(env, d, c)))
    return out
