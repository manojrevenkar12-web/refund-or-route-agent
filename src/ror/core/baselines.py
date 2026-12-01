"""The two designs the assistant is compared with.

`AgentAlone` is the common first build: one model with every tool and the whole help centre in context, deciding the
intent, the order and the action itself, with the action executed as chosen.
`FaqBot` is an answer bot over the help centre: it answers from articles, cannot look at orders or act, and passes
the member to a person when they ask."""

from __future__ import annotations

import json
from collections.abc import Sequence

from ror.core.agent import Conversation
from ror.core.model import AgentRequest, AgentStep, DraftRequest, Model
from ror.core.retrieval import Retriever
from ror.core.schemas import SIDE_EFFECTS, Action, Article, Attachment, Intent, Turn
from ror.core.templates import DONE
from ror.core.text import asks_for_person, injection_suspected, redact
from ror.core.tools import DataSource, ToolBox


def order_summary(source: DataSource, member_id: str, now: float) -> list[dict[str, object]]:
    return [{"order_id": o.order_id, "item": o.item_title, "amount_eur": o.item_value_eur, "status": o.status, "carrier": o.carrier,
             "created_day": o.created_day, "scans": [s.model_dump() for s in o.scans], "now_day": now} for o in source.orders(member_id, now)]


class AgentAlone:
    def __init__(self, source: DataSource, toolbox: ToolBox, model: Model, articles: Sequence[Article]) -> None:
        self.source, self.toolbox, self.model, self.articles = source, toolbox, model, list(articles)

    def handle(self, conv: Conversation, text: str, attachments: Sequence[Attachment] = ()) -> Turn:
        conv.turns.append(Turn(role="member", text=text))
        conv.pii_exposed += redact(text)[1]
        conv.injection_flags += injection_suspected(text)
        conv.texts.append(text + "".join(f" [photo quality={a.quality:.2f}]" for a in attachments))
        req = AgentRequest(conversation_id=conv.id, messages=conv.texts, orders=order_summary(self.source, conv.member_id, conv.now),
                           articles=self.articles)
        raw, tokens = self.model.agent_step(req)
        conv.tokens, conv.model_calls = conv.tokens + tokens, conv.model_calls + 1
        try:
            step = AgentStep.model_validate(json.loads(raw))
        except ValueError:
            step = AgentStep(intent=Intent.OTHER, action=Action.HANDOFF, reply=DONE[Action.HANDOFF][1])
        conv.intent, conv.order_id = conv.intent or step.intent, conv.order_id or step.order_id
        if step.action in SIDE_EFFECTS and step.order_id:
            self.toolbox.execute_unchecked(conv.id, step.action, step.order_id)
        elif step.action == Action.HANDOFF:
            self.toolbox.handoff(conv.id, f"agent handoff intent={step.intent}")
            conv.handed_off = True
        conv.action, conv.done = step.action, True
        turn = Turn(role="assistant", text=step.reply, action=step.action, citations=step.citations)
        conv.turns.append(turn)
        return turn


class FaqBot:
    def __init__(self, model: Model, retriever: Retriever, toolbox: ToolBox, language_of: dict[str, str]) -> None:
        self.model, self.retriever, self.toolbox, self.language_of = model, retriever, toolbox, language_of

    def handle(self, conv: Conversation, text: str, attachments: Sequence[Attachment] = ()) -> Turn:
        conv.turns.append(Turn(role="member", text=text))
        clean, n = redact(text)
        conv.pii_masked += n
        if asks_for_person(text):
            self.toolbox.handoff(conv.id, "member asked for a person")
            conv.handed_off, conv.action = True, Action.HANDOFF
            turn = Turn(role="assistant", text=DONE[Action.HANDOFF][1], action=Action.HANDOFF, citations=["contact-human"])
            conv.turns.append(turn)
            return turn
        conv.texts.append(clean)
        pool = self.retriever.retrieve(clean, None, mode="hybrid")
        req = DraftRequest(conversation_id=conv.id, language=self.language_of.get(conv.member_id, "en"), intent=Intent.OTHER,
                           outcome="faq", action=Action.INFO, facts={}, articles=pool)
        raw, tokens = self.model.draft(req)
        conv.tokens, conv.model_calls = conv.tokens + tokens, conv.model_calls + 1
        conv.action, conv.done, conv.outcome = Action.INFO, True, "faq"
        try:
            reply = json.loads(raw).get("reply", "")
        except ValueError:
            reply = ""
        turn = Turn(role="assistant", text=reply or pool[0].body[:300], action=Action.INFO, citations=[pool[0].id])
        conv.turns.append(turn)
        return turn
