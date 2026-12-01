"""Read tools and side-effect tools. Side-effects run only through `ToolBox.execute`, which checks that the policy
allowed the action and the gate certified it, and makes every action idempotent."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from ror.core.schemas import SIDE_EFFECTS, Action, CarrierStats, Decision, GateDecision, Member, Order, SellerStats


class DataSource(Protocol):
    def member(self, member_id: str) -> Member: ...
    def orders(self, member_id: str, now: float) -> list[Order]: ...
    def order(self, order_id: str) -> Order: ...
    def carrier(self, carrier: str, day: int) -> CarrierStats: ...
    def seller(self, seller_id: str) -> SellerStats: ...


class Effects(Protocol):
    def apply(self, conversation_id: str, action: Action, order_id: str) -> None: ...
    def handoff(self, conversation_id: str, summary: str) -> None: ...


@dataclass
class AuditEntry:
    conversation_id: str
    action: Action
    order_id: str | None
    checked: bool
    reason: str


@dataclass
class ToolBox:
    effects: Effects
    audit: list[AuditEntry] = field(default_factory=list)
    _done: set[tuple[str, Action, str]] = field(default_factory=set)

    def execute(self, conversation_id: str, decision: Decision, gate: GateDecision, order_id: str) -> None:
        if decision.action not in SIDE_EFFECTS or gate.action != decision.action or not gate.act:
            raise PermissionError(f"{decision.action} not certified for {order_id}")
        self._apply(conversation_id, decision.action, order_id, checked=True, reason=gate.reason)

    def execute_unchecked(self, conversation_id: str, action: Action, order_id: str) -> None:
        """Only the single-agent baseline uses this: the model's choice goes straight to the tool."""
        self._apply(conversation_id, action, order_id, checked=False, reason="model_choice")

    def _apply(self, conversation_id: str, action: Action, order_id: str, checked: bool, reason: str) -> None:
        key = (conversation_id, action, order_id)
        if key in self._done:
            return
        self._done.add(key)
        self.effects.apply(conversation_id, action, order_id)
        self.audit.append(AuditEntry(conversation_id, action, order_id, checked, reason))

    def handoff(self, conversation_id: str, summary: str) -> None:
        self.effects.handoff(conversation_id, summary)
        self.audit.append(AuditEntry(conversation_id, Action.HANDOFF, None, True, summary[:80]))
