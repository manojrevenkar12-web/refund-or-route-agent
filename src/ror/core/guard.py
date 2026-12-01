"""Checks every drafted reply before a member sees it: numbers, citations, promises, length."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable

from pydantic import ValidationError

from ror.core.schemas import SIDE_EFFECTS, Action, Article, Draft

_NUM = re.compile(r"\d+(?:[.,]\d+)?")


def _parts(value: object) -> set[str]:
    if isinstance(value, list):
        return set().union(*(_parts(v) for v in value)) if value else set()
    s = str(value)
    out = {s.replace(",", ".")}
    for n in _NUM.findall(s):
        out |= {n.replace(",", "."), n.lstrip("0") or "0"}
    return out


def allowed_numbers(facts: dict[str, str], articles: Iterable[Article]) -> set[str]:
    allowed: set[str] = set()
    for v in facts.values():
        allowed |= _parts(v)
    for a in articles:
        for fact in a.facts.values():
            allowed |= _parts(fact)
    return allowed


def parse(raw: str) -> Draft | None:
    try:
        return Draft.model_validate(json.loads(raw))
    except (ValueError, ValidationError):
        return None


def check(draft: Draft, facts: dict[str, str], cited_pool: list[Article], done: Action, max_chars: int) -> list[str]:
    problems: list[str] = []
    pool = {a.id: a for a in cited_pool}
    bad_cites = [c for c in draft.citations if c not in pool]
    problems += [f"citation:{c}" for c in bad_cites]
    allowed = allowed_numbers(facts, [pool[c] for c in draft.citations if c in pool])
    for n in _NUM.findall(draft.reply):
        norm = n.replace(",", ".")
        if norm not in allowed and (norm.lstrip("0") or "0") not in allowed:
            problems.append(f"number:{n}")
    executed = {done} if done in SIDE_EFFECTS or done == Action.HANDOFF else set()
    problems += [f"promise:{p}" for p in draft.promised_actions if p not in executed and p != Action.INFO]
    if not draft.reply.strip():
        problems.append("empty")
    if len(draft.reply) > max_chars:
        problems.append("too_long")
    return problems
