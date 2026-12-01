"""The language-model interface. The model reads and writes; it never decides what is allowed.

`LiteLLMModel` talks to any provider LiteLLM supports (Claude, GPT, Mistral, a self-hosted vLLM). The lab uses a
simulated model with a stated error profile so every design can be scored against known truth."""

from __future__ import annotations

import json
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict, Field

from ror.core.schemas import Action, Article, Intent


class DraftRequest(BaseModel):
    conversation_id: str
    language: str
    intent: Intent
    outcome: str
    action: Action                     # what was done: a side-effect, INFO or HANDOFF
    facts: dict[str, str]
    articles: list[Article]
    problems: list[str] = Field(default_factory=list)   # guard findings from the previous attempt


class AgentRequest(BaseModel):
    conversation_id: str
    messages: list[str]
    orders: list[dict[str, Any]]
    articles: list[Article]


class AgentStep(BaseModel):
    model_config = ConfigDict(extra="forbid")

    intent: Intent
    order_id: str | None = None
    action: Action
    reply: str = Field(max_length=2000)
    citations: list[str] = Field(default_factory=list)


class Model(Protocol):
    name: str

    def draft(self, req: DraftRequest) -> tuple[str, int]: ...
    def agent_step(self, req: AgentRequest) -> tuple[str, int]: ...
    def classify(self, conversation_id: str, text: str) -> tuple[Intent, float, int]: ...


DRAFT_SYSTEM = """You write one support reply for a second-hand marketplace, in the member's language ({language}).
The decision is already made: action={action}, outcome={outcome}. Do not change it, do not offer anything else.
Use only these facts and the cited articles' numbers; never state a number that is not in them.
Return JSON: {{"reply": str, "citations": [article ids you used], "promised_actions": [actions you say were done]}}.
Facts: {facts}
Articles: {articles}
{problems}"""

AGENT_SYSTEM = """You are a marketplace support agent with tools already called for you. Read the member's messages,
their orders with tracking, and the policy articles. Decide the intent, the order, and one action from
info, cancel_refund, refund, open_return, handoff. Return JSON matching:
{{"intent": str, "order_id": str|null, "action": str, "reply": str, "citations": [str]}}.
Orders: {orders}
Articles: {articles}"""


class LiteLLMModel:
    def __init__(self, model: str, temperature: float = 0.0) -> None:
        self.name, self.temperature = model, temperature

    def _call(self, system: str, user: str) -> tuple[str, int]:
        import litellm  # optional dependency

        r = litellm.completion(model=self.name, temperature=self.temperature, response_format={"type": "json_object"},
                               messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
        return r.choices[0].message.content or "", int(getattr(r, "usage", {}).get("total_tokens", 0) or 0)

    def draft(self, req: DraftRequest) -> tuple[str, int]:
        arts = [{"id": a.id, "title": a.title, "facts": a.facts, "body": a.body} for a in req.articles]
        problems = f"Your previous draft was rejected: {req.problems}. Fix exactly these." if req.problems else ""
        sys = DRAFT_SYSTEM.format(language=req.language, action=req.action, outcome=req.outcome,
                                  facts=json.dumps(req.facts), articles=json.dumps(arts), problems=problems)
        return self._call(sys, "Write the reply.")

    def agent_step(self, req: AgentRequest) -> tuple[str, int]:
        arts = [{"id": a.id, "facts": a.facts, "body": a.body} for a in req.articles]
        sys = AGENT_SYSTEM.format(orders=json.dumps(req.orders), articles=json.dumps(arts))
        return self._call(sys, "\n".join(req.messages))

    def classify(self, conversation_id: str, text: str) -> tuple[Intent, float, int]:
        raw, tokens = self._call(f"Classify the support message into one of {[str(i) for i in Intent]}. "
                                 'Return JSON {"intent": str, "confidence": float}.', text)
        try:
            d = json.loads(raw)
            return Intent(d["intent"]), float(d.get("confidence", 0.5)), tokens
        except (ValueError, KeyError):
            return Intent.OTHER, 0.0, tokens
