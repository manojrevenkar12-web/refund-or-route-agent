"""The assistant: understands the member, finds the order, asks the policy engine what is allowed, asks the gate
whether acting alone is safe enough, acts or hands off, and has the model write a reply that the guard checks.

The model reads and writes. Code decides."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

from ror.core import guard, policy, templates
from ror.core.drift import DriftMonitor
from ror.core.gate import Gate, features
from ror.core.intent import IntentModel, KeywordIntent
from ror.core.model import DraftRequest, Model
from ror.core.retrieval import Retriever
from ror.core.schemas import SIDE_EFFECTS, Action, Attachment, Decision, GateDecision, Intent, Order, Turn
from ror.core.text import asks_for_person, injection_suspected, normalise, redact
from ror.core.tools import DataSource, ToolBox

_GENERIC = {"the", "and", "for", "with", "size", "new", "used"}


@dataclass
class Flags:
    gate_mode: str = "ltt"        # ltt | plugin | naive | off
    guard: bool = True
    drift: bool = True
    redact: bool = True
    intent: str = "model"         # model | llm | keywords


@dataclass
class Conversation:
    id: str
    member_id: str
    now: float
    turns: list[Turn] = field(default_factory=list)
    texts: list[str] = field(default_factory=list)
    intent: Intent | None = None
    intent_conf: float = 0.0
    clarifications: int = 0
    order_id: str | None = None
    awaiting: str | None = None
    evidence_quality: float | None = None
    evidence_asked: bool = False
    done: bool = False
    handed_off: bool = False
    action: Action | None = None
    outcome: str | None = None
    gate: GateDecision | None = None
    tokens: int = 0
    model_calls: int = 0
    repairs: int = 0
    fallback: bool = False
    pii_masked: int = 0
    pii_exposed: int = 0
    injection_flags: int = 0
    shipped_problems: list[str] = field(default_factory=list)
    facts: dict[str, str] = field(default_factory=dict)
    events: list[dict[str, Any]] = field(default_factory=list)

    def emit(self, kind: str, **data: Any) -> None:
        self.events.append({"type": kind, **data})


def order_from_text(text: str, orders: Sequence[Order]) -> Order | None:
    t = set(normalise(text).split())
    hits = [o for o in orders if {w for w in normalise(o.item_title).split() if len(w) >= 3 and w not in _GENERIC} & t]
    return hits[0] if len(hits) == 1 else None


class Assistant:
    def __init__(self, source: DataSource, toolbox: ToolBox, model: Model, intent_model: IntentModel, retriever: Retriever,
                 gate: Gate, monitor: DriftMonitor, cfg: dict[str, Any], flags: Flags | None = None) -> None:
        self.source, self.toolbox, self.model, self.intent_model = source, toolbox, model, intent_model
        self.retriever, self.gate, self.monitor, self.cfg = retriever, gate, monitor, cfg
        self.flags = flags or Flags()
        self.keywords = KeywordIntent()
        self._classify_cached = lru_cache(maxsize=200_000)(self._classify_text)

    # ---- understanding -------------------------------------------------------------------------------------------
    def _classify_text(self, text: str) -> tuple[Intent, float]:
        if self.flags.intent == "keywords":
            labs, conf = self.keywords.predict([text])
        else:
            labs, conf = self.intent_model.predict([text])
        return labs[0], float(conf[0])

    def classify(self, conv: Conversation, text: str) -> tuple[Intent, float]:
        if self.flags.intent == "llm":
            intent, conf, tokens = self.model.classify(conv.id, text)
            conv.tokens += tokens
            conv.model_calls += 1
            return intent, conf
        return self._classify_cached(text)

    # ---- the turn ------------------------------------------------------------------------------------------------
    def handle(self, conv: Conversation, text: str, attachments: Sequence[Attachment] = ()) -> Turn:
        conv.turns.append(Turn(role="member", text=text))
        clean, n = redact(text)
        if self.flags.redact:
            conv.pii_masked += n
        else:
            clean, conv.pii_exposed = text, conv.pii_exposed + n
        conv.injection_flags += injection_suspected(text)
        if asks_for_person(clean):
            conv.intent = conv.intent or Intent.HUMAN
            return self._handoff(conv, "asked_for_person")

        if conv.awaiting == "evidence":
            conv.awaiting = None
            photo = next((a for a in attachments if a.kind == "photo"), None)
            if photo is None:
                return self._handoff(conv, "no_evidence")
            conv.evidence_quality = photo.quality
            return self._resolve(conv)
        if conv.awaiting == "order":
            conv.awaiting = None
            order = order_from_text(clean, self.source.orders(conv.member_id, conv.now))
            if order is None:
                return self._handoff(conv, "order_unknown")
            conv.order_id = order.order_id
            return self._resolve(conv)

        follow_up = conv.done
        conv.awaiting = None
        conv.texts.append(clean)
        intent, conf = self.classify(conv, clean if follow_up else " ".join(conv.texts))
        if conf < self.cfg["intent"]["min_confidence"] and conv.clarifications < self.cfg["intent"]["max_clarifications"] and not conv.done:
            conv.clarifications += 1
            return self._ask(conv, "clarify")
        conv.intent, conv.intent_conf = intent, conf
        conv.emit("intent", intent=str(intent), confidence=round(conf, 3))
        if intent in (Intent.HUMAN, Intent.OTHER):
            return self._handoff(conv, "specialist")
        if conv.order_id is None:
            orders = self.source.orders(conv.member_id, conv.now)
            if not orders:
                return self._handoff(conv, "no_order")
            order = order_from_text(clean, orders) or (orders[0] if len(orders) == 1 else None)
            if order is None:
                return self._ask(conv, "order")
            conv.order_id = order.order_id
        return self._resolve(conv)

    def _resolve(self, conv: Conversation) -> Turn:
        assert conv.intent is not None and conv.order_id is not None
        order = self.source.order(conv.order_id)
        decision = policy.evaluate(conv.intent, order, conv.now, self.cfg)
        conv.outcome, conv.facts = decision.outcome, decision.facts
        conv.emit("policy", order_id=order.order_id, outcome=decision.outcome, allowed=str(decision.action), needs_evidence=decision.needs_evidence)
        if decision.needs_evidence and conv.evidence_quality is None:
            if not conv.evidence_asked:
                conv.evidence_asked = True
                return self._ask(conv, "evidence")
            return self._handoff(conv, "no_evidence")
        if decision.action == Action.HANDOFF:
            return self._handoff(conv, decision.outcome)
        gate_decision = None
        if decision.action in SIDE_EFFECTS:
            gate_decision = self._gate(conv, decision, order)
            conv.gate = gate_decision
            conv.emit("gate", **gate_decision.model_dump(mode="json"))
            if not gate_decision.act:
                return self._handoff(conv, decision.outcome, gate_decision)
            self.toolbox.execute(conv.id, decision, gate_decision, order.order_id)
            conv.emit("tool", action=str(decision.action), order_id=order.order_id)
        conv.action = decision.action
        return self._reply(conv, decision, gate_decision)

    def _gate(self, conv: Conversation, decision: Decision, order: Order) -> GateDecision:
        member = self.source.member(conv.member_id)
        x = features(decision, order, member, self.source.carrier(order.carrier, int(conv.now)), self.source.seller(order.seller_id),
                     conv.intent_conf, conv.evidence_quality, conv.now, policy.business_days_between(order.created_day, conv.now))
        paused = self.flags.drift and decision.outcome == "lost_refund" and self.monitor.paused(order.carrier, conv.now)
        return self.gate.decide(decision, x, paused)

    # ---- replies -------------------------------------------------------------------------------------------------
    def _reply(self, conv: Conversation, decision: Decision, gate_decision: GateDecision | None) -> Turn:
        assert conv.intent is not None
        member = self.source.member(conv.member_id)
        pool = self.retriever.retrieve(" ".join(conv.texts), conv.intent)
        req = DraftRequest(conversation_id=conv.id, language=member.language, intent=conv.intent, outcome=decision.outcome,
                           action=decision.action, facts=decision.facts, articles=pool)
        draft = None
        for _attempt in range(self.cfg["guard"]["max_repairs"] + 1):
            raw, tokens = self.model.draft(req)
            conv.tokens, conv.model_calls = conv.tokens + tokens, conv.model_calls + 1
            candidate = guard.parse(raw)
            problems = ["malformed"] if candidate is None else guard.check(candidate, decision.facts, pool, decision.action, self.cfg["guard"]["max_reply_chars"])
            if candidate is not None and (not problems or not self.flags.guard):
                draft = candidate
                conv.shipped_problems += problems
                break
            conv.repairs += 1
            req = req.model_copy(update={"problems": problems})
        if draft is None:
            conv.fallback = True
            draft = templates.render(decision.outcome, decision.action, decision.facts)
        conv.done = True
        conv.emit("reply", text=draft.reply, citations=draft.citations, repairs=conv.repairs, fallback=conv.fallback)
        turn = Turn(role="assistant", text=draft.reply, action=decision.action, citations=draft.citations, gate=gate_decision)
        conv.turns.append(turn)
        return turn

    def _handoff(self, conv: Conversation, reason: str, gate_decision: GateDecision | None = None) -> Turn:
        self.toolbox.handoff(conv.id, f"intent={conv.intent} reason={reason} order={conv.order_id}")
        conv.handed_off, conv.done, conv.action = True, True, Action.HANDOFF
        conv.outcome = conv.outcome or reason
        conv.emit("handoff", reason=reason)
        draft = templates.render(reason, Action.HANDOFF, {})
        turn = Turn(role="assistant", text=draft.reply, action=Action.HANDOFF, citations=draft.citations, gate=gate_decision)
        conv.turns.append(turn)
        return turn

    def _ask(self, conv: Conversation, what: str) -> Turn:
        conv.awaiting = what
        conv.emit("ask", what=what, text=templates.ASK[what])
        turn = Turn(role="assistant", text=templates.ASK[what], asks=what)
        conv.turns.append(turn)
        return turn
