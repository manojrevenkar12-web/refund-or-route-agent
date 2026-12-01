"""Wires the API to a trained assistant over the simulated marketplace (dev seed 1)."""

from __future__ import annotations

from fastapi import FastAPI

from ror.core.agent import Assistant, Flags
from ror.core.api import create_app
from ror.core.tools import ToolBox
from ror.lab.experiments import build


def app_for_demo(seed: int = 1, demo: int = 6) -> FastAPI:
    env = build(seed)
    assistant = Assistant(env.source, ToolBox(env.source), env.model, env.trained.intent_model, env.trained.retriever, env.trained.gate,
                          env.monitor, env.pcfg, Flags())
    picks = {c.member.member_id: c for c in env.world.month if c.primary is not None and not c.truth.vague}
    shown = list(picks.values())[:demo]
    members = [{"member_id": c.member.member_id, "now": c.day, "language": c.member.language, "example": c.text} for c in shown]

    def on_start(cid: str, member_id: str) -> None:
        # The simulated model needs the contact behind a conversation to draw its errors; a real model does not.
        if member_id in picks:
            env.model.register(cid, picks[member_id], env.world.orders)

    return create_app(assistant, members, on_start)
