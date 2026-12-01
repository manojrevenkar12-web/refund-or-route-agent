"""Eligibility decided by code from the order and the policy. The language model never decides what is allowed."""

from __future__ import annotations

from datetime import date, timedelta
from math import floor
from typing import Any

from ror.core.schemas import Action, Decision, Intent, Order, Status

EPOCH = date(2026, 3, 2)  # day 0 is a Monday


def day_str(day: float) -> str:
    return (EPOCH + timedelta(days=floor(day))).isoformat()


def is_business_day(day: int) -> bool:
    return day % 7 < 5


def business_days_between(start: float, end: float) -> int:
    """Business days after `start`, up to and including `end`."""
    return sum(1 for d in range(floor(start) + 1, floor(end) + 1) if is_business_day(d))


def add_business_days(start: float, n: int) -> int:
    d, left = floor(start), n
    while left:
        d += 1
        left -= is_business_day(d)
    return d


def evaluate(intent: Intent, order: Order | None, now: float, cfg: dict[str, Any]) -> Decision:
    p = cfg["policy"]
    if intent in (Intent.OTHER, Intent.HUMAN):
        return Decision(action=Action.HANDOFF, outcome="specialist")
    if order is None:
        return Decision(action=Action.HANDOFF, outcome="no_order")
    facts: dict[str, str] = {"item": order.item_title, "amount": f"{order.item_value_eur:.2f}"}

    if order.status == Status.CANCELLED:
        facts |= {"cancelled_on": day_str(order.cancelled_day or now), "payment_method": order.payment_method}
        return Decision(action=Action.INFO, outcome="refund_timing" if intent == Intent.REFUND_STATUS else "already_cancelled", facts=facts)
    if intent == Intent.REFUND_STATUS:
        return Decision(action=Action.INFO, outcome="no_refund_due", facts=facts)

    delivered, last = order.delivered_scan, order.last_scan
    if intent == Intent.PENDING_BALANCE:
        if delivered:
            facts["released_on"] = day_str(delivered.day + p["report_window_days"])
            return Decision(action=Action.INFO, outcome="release_rule", facts=facts)
        return Decision(action=Action.INFO, outcome="not_delivered_yet", facts=facts)

    if delivered:
        facts |= {"delivered_on": day_str(delivered.day), "delivered_to": delivered.code.removeprefix("delivered_")}
        within = now - delivered.day <= p["report_window_days"]
        if intent in (Intent.NOT_RECEIVED, Intent.DAMAGED, Intent.NOT_AS_DESCRIBED) and not within:
            return Decision(action=Action.INFO, outcome="outside_window", facts=facts)
        if intent == Intent.NOT_RECEIVED:
            return Decision(action=Action.REFUND, outcome="delivered_not_received", facts=facts)
        if intent == Intent.DAMAGED:
            return Decision(action=Action.REFUND, outcome="damaged", needs_evidence=True, facts=facts)
        if intent == Intent.NOT_AS_DESCRIBED:
            return Decision(action=Action.OPEN_RETURN, outcome="snad_return", needs_evidence=True, facts=facts)
        return Decision(action=Action.INFO, outcome="delivered", facts=facts)

    if last:
        silent = now - last.day
        facts |= {"last_scan_on": day_str(last.day), "silent_days": str(floor(silent))}
        if intent in (Intent.WHERE_IS_ORDER, Intent.NOT_RECEIVED) and silent >= p["lost_no_scan_days"]:
            return Decision(action=Action.REFUND, outcome="lost_refund", facts=facts)
        if intent == Intent.CANCEL_ORDER:
            return Decision(action=Action.INFO, outcome="already_shipped", facts=facts)
        if intent in (Intent.DAMAGED, Intent.NOT_AS_DESCRIBED):
            return Decision(action=Action.INFO, outcome="not_delivered_yet", facts=facts)
        facts["lost_if_silent_until"] = day_str(last.day + p["lost_no_scan_days"])
        return Decision(action=Action.INFO, outcome="in_transit", facts=facts)

    deadline = add_business_days(order.created_day, p["ship_deadline_business_days"])
    facts["ship_by"] = day_str(deadline)
    if intent == Intent.CANCEL_ORDER:
        return Decision(action=Action.CANCEL_REFUND, outcome="buyer_cancel", facts=facts)
    if intent in (Intent.SELLER_NOT_SHIPPED, Intent.WHERE_IS_ORDER, Intent.NOT_RECEIVED):
        if business_days_between(order.created_day, now) >= p["ship_deadline_business_days"]:
            return Decision(action=Action.CANCEL_REFUND, outcome="missed_deadline", facts=facts)
        return Decision(action=Action.INFO, outcome="before_deadline", facts=facts)
    return Decision(action=Action.INFO, outcome="not_delivered_yet", facts=facts)
