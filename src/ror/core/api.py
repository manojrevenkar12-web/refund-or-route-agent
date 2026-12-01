"""HTTP API. A conversation is started for a member; each message streams the assistant's steps as server-sent events
(intent, policy, gate, tool, ask, handoff, reply) and ends with `done`. Prometheus counters at /metrics."""

from __future__ import annotations

import itertools
import json
from collections import Counter
from collections.abc import Callable, Iterator
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse, StreamingResponse
from pydantic import BaseModel, Field

from ror.core import tracing
from ror.core.agent import Assistant, Conversation
from ror.core.schemas import Attachment


class Start(BaseModel):
    member_id: str
    now: float


class Message(BaseModel):
    text: str = Field(min_length=1, max_length=4000)
    attachments: list[Attachment] = Field(default_factory=list)


def create_app(assistant: Assistant, demo_members: list[dict[str, Any]], on_start: Callable[[str, str], None] | None = None) -> FastAPI:
    app = FastAPI(title="refund-or-route-agent")
    conversations: dict[str, Conversation] = {}
    ids = itertools.count(1)
    counters: Counter[str] = Counter()

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "model": assistant.model.name, "gate_outcomes": sorted(assistant.gate.models), "demo_members": demo_members}

    @app.post("/v1/conversations")
    def start(body: Start) -> dict[str, str]:
        try:
            assistant.source.member(body.member_id)
        except KeyError as e:
            raise HTTPException(404, "unknown member") from e
        cid = f"api-{next(ids)}"
        conversations[cid] = Conversation(id=cid, member_id=body.member_id, now=body.now)
        if on_start:
            on_start(cid, body.member_id)
        return {"conversation_id": cid}

    @app.post("/v1/conversations/{cid}/messages")
    def message(cid: str, body: Message) -> StreamingResponse:
        conv = conversations.get(cid)
        if conv is None:
            raise HTTPException(404, "unknown conversation")
        start_at = len(conv.events)
        with tracing.span("assistant.turn", **{"gen_ai.system": assistant.model.name, "conversation.id": cid}) as sp:
            turn = assistant.handle(conv, body.text, body.attachments)
            sp.set_attribute("ror.intent", str(conv.intent))
            sp.set_attribute("ror.outcome", conv.outcome or "")
            sp.set_attribute("gen_ai.usage.total_tokens", conv.tokens)
            if conv.gate:
                sp.set_attribute("ror.gate.p_correct", conv.gate.p_correct)
                sp.set_attribute("ror.gate.act", conv.gate.act)
        new = conv.events[start_at:]
        for e in new:
            counters[f'ror_events_total{{type="{e["type"]}"}}'] += 1

        def stream() -> Iterator[str]:
            for e in new:
                yield f"data: {json.dumps(e)}\n\n"
            yield f"data: {json.dumps({'type': 'done', 'text': turn.text, 'action': turn.action, 'asks': turn.asks})}\n\n"

        return StreamingResponse(stream(), media_type="text/event-stream")

    @app.get("/metrics", response_class=PlainTextResponse)
    def metrics() -> str:
        return "".join(f"{k} {v}\n" for k, v in sorted(counters.items()))

    return app
