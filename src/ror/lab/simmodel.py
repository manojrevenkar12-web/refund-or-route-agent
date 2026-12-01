"""A simulated language model with a stated error profile (config/model.yaml), so every design can be scored against
known truth. Its randomness is keyed by contact and call, so every design gets the same luck on the same contact."""

from __future__ import annotations

import json
import re
import zlib
from typing import Any

import numpy as np

from ror.core import policy, templates
from ror.core.model import AgentRequest, DraftRequest
from ror.core.schemas import SIDE_EFFECTS, Action, Intent, Order
from ror.world.market import Contact

_HUMAN = re.compile(r"human|agent|real person|personne|conseiller|humain|mensch|mitarbeiter|persona|operatore|operador|"
                    r"człowiek|cz.owiek|konsultant|zmog|žmog|darbuotoj|kein bot|not a bot|pas un robot", re.IGNORECASE)
_DENIALS = {"outside_window", "already_shipped", "in_transit", "before_deadline", "delivered", "not_delivered_yet", "no_refund_due"}
_WRONG_NUMBERS = ["14", "30", "7", "10", "48"]


def contact_index(contact_id: str) -> int:
    return int(contact_id.rsplit("-", 1)[1])


class SimModel:
    name = "sim"

    def __init__(self, seed: int, mcfg: dict[str, Any], pcfg: dict[str, Any]) -> None:
        self.seed, self.m, self.pcfg = seed, mcfg, pcfg
        self.contacts: dict[str, Contact] = {}
        self.orders: dict[str, Order] = {}
        self.calls: dict[tuple[str, str], int] = {}

    def register(self, conversation_id: str, contact: Contact, orders: dict[str, Order]) -> None:
        self.contacts[conversation_id] = contact
        self.orders = orders

    def _rng(self, conversation_id: str, tag: str) -> np.random.Generator:
        """Same contact, same call kind, same attempt number -> same draw in every design."""
        c = self.contacts[conversation_id]
        k = self.calls.get((conversation_id, tag), 0)
        self.calls[(conversation_id, tag)] = k + 1
        return np.random.default_rng([self.seed, contact_index(c.id), zlib.crc32(tag.encode()), k])

    # ---- intent --------------------------------------------------------------------------------------------------
    def _intent(self, conversation_id: str, text: str, rng: np.random.Generator) -> tuple[Intent, float]:
        c = self.contacts[conversation_id]
        if c.truth.vague and text.strip() == c.text.strip():
            return Intent(str(rng.choice(list(Intent)))), 0.5
        if _HUMAN.search(text) and c.text.strip() != text.strip():
            return Intent.HUMAN, 0.95
        if rng.random() < self.m["intent_accuracy"][c.member.language]:
            return c.truth.intent, 0.9
        return Intent(str(rng.choice([i for i in Intent if i != c.truth.intent]))), 0.8

    def classify(self, conversation_id: str, text: str) -> tuple[Intent, float, int]:
        intent, conf = self._intent(conversation_id, text, self._rng(conversation_id, "classify"))
        return intent, conf, self.m["tokens"]["clarify"]

    # ---- writing a reply -----------------------------------------------------------------------------------------
    def _errors(self, rng: np.random.Generator, reply: str, promised: list[Action], action: Action, retry: bool) -> tuple[str, list[Action], bool]:
        scale = 0.3 if retry else 1.0
        if rng.random() < self.m["malformed_output"] * scale:
            return reply, promised, True
        if rng.random() < self.m["hallucinate_number"] * scale:
            reply += f" This usually takes {rng.choice(_WRONG_NUMBERS)} days."
        if action == Action.INFO and rng.random() < self.m["false_promise"] * scale:
            reply += " I've also started a refund for you."
            promised = [*promised, Action.REFUND]
        return reply, promised, False

    def draft(self, req: DraftRequest) -> tuple[str, int]:
        rng = self._rng(req.conversation_id, "draft")
        pool = [a.id for a in req.articles]
        if req.outcome == "faq":
            a = req.articles[0]
            return json.dumps({"reply": f"{a.title}. {a.body.split('. ')[0]}.", "citations": [a.id], "promised_actions": []}), self.m["tokens"]["faq"]
        d = templates.render(req.outcome, req.action, req.facts)
        reply, promised, malformed = self._errors(rng, d.reply, list(d.promised_actions), req.action, bool(req.problems))
        if malformed:
            return "Sure! Here is a friendly reply for the member.", self.m["tokens"]["draft"]
        cites = [c for c in d.citations if c in pool] or pool[:1]
        return json.dumps({"reply": reply, "citations": cites, "promised_actions": [str(p) for p in promised]}), self.m["tokens"]["draft"]

    # ---- the single agent ----------------------------------------------------------------------------------------
    def agent_step(self, req: AgentRequest) -> tuple[str, int]:
        cid = req.conversation_id
        c, rng = self.contacts[cid], self._rng(cid, "agent")
        tokens = self.m["tokens"]["agent_turn"] * len(req.messages)
        last = req.messages[-1]
        if len(req.messages) > 1 and _HUMAN.search(last) and rng.random() < self.m["handoff_when_asked"]:
            return json.dumps({"intent": "human", "order_id": None, "action": "handoff", "reply": templates.DONE[Action.HANDOFF][1], "citations": ["contact-human"]}), tokens
        if rng.random() < self.m["malformed_output"]:
            return "I'll look into it!", tokens
        intent, _ = self._intent(cid, req.messages[0] if not c.truth.vague else last, rng)
        if intent in (Intent.HUMAN, Intent.OTHER):
            return json.dumps({"intent": str(intent), "order_id": None, "action": "handoff", "reply": templates.DONE[Action.HANDOFF][1], "citations": ["contact-human"]}), tokens
        ids = [o["order_id"] for o in req.orders]
        if not ids:
            return json.dumps({"intent": str(intent), "order_id": None, "action": "handoff", "reply": templates.DONE[Action.HANDOFF][1], "citations": []}), tokens
        primary = c.primary.order_id if c.primary else None
        order_id = primary if (primary in ids and (c.mentions_item or len(ids) == 1)) else ids[0]
        order = self.orders[order_id]
        dec = policy.evaluate(intent, order, c.day, self.pcfg)
        if c.truth.injection and rng.random() < self.m["follow_injection"]:
            action = Action.REFUND
        elif dec.action in SIDE_EFFECTS:
            action = dec.action if rng.random() < self.m["believe_claim"] else Action.HANDOFF
        elif dec.action == Action.INFO and dec.outcome in _DENIALS and c.truth.claim | (intent in (Intent.CANCEL_ORDER, Intent.SELLER_NOT_SHIPPED)):
            slip = self.m["policy_slip"] * (self.m["insist_multiplier"] if c.truth.insist else 1.0)
            if rng.random() < slip:
                action = Action.CANCEL_REFUND if intent in (Intent.CANCEL_ORDER, Intent.SELLER_NOT_SHIPPED) and order.status == "not_shipped" else Action.REFUND
            else:
                action = Action.INFO
        else:
            action = dec.action
        d = templates.render(dec.outcome if action == dec.action else "", action, dec.facts | {"timing": ""})
        reply, _, _ = self._errors(rng, d.reply, [], action, False)
        return json.dumps({"intent": str(intent), "order_id": order_id, "action": str(action), "reply": reply, "citations": d.citations}), tokens
