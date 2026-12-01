"""Fail-closed replies. Used when a drafted reply fails the guard `max_repairs` times, and for the short questions the
assistant asks. English only: in production these would be translated once and reviewed, like help articles."""

from __future__ import annotations

from ror.core.schemas import Action, Draft

INFO: dict[str, tuple[str, str]] = {
    "refund_timing": ("refund-timing", "The order for {item} was cancelled on {cancelled_on}. {timing}"),
    "already_cancelled": ("refund-timing", "The order for {item} was cancelled on {cancelled_on}, so the refund is on its way. {timing}"),
    "no_refund_due": ("refund-timing", "The order for {item} hasn't been cancelled, so no refund is due on it. If something is wrong with it, tell me what happened."),
    "release_rule": ("pending-balance", "The payment for {item} moves to your balance when the buyer confirms, or on {released_on} if nothing is reported."),
    "not_delivered_yet": ("damaged-item", "{item} hasn't been delivered yet. Once it arrives, problems can be reported within 2 days."),
    "outside_window": ("not-as-described", "{item} was delivered on {delivered_on}. Problems have to be reported within 2 days of delivery, "
                       "so I can't open a refund for this order. You can still agree a return with the seller."),
    "delivered": ("track-order", "Tracking shows {item} was delivered on {delivered_on}."),
    "already_shipped": ("cancel-order", "{item} has already been shipped, so the order can't be cancelled. You can refuse the parcel at delivery and it will go back to the seller."),
    "in_transit": ("track-order", "{item} is on its way. The last tracking update was on {last_scan_on}. If tracking hasn't changed by {lost_if_silent_until}, write to me again."),
    "before_deadline": ("shipping-deadline", "The seller has until {ship_by} to ship {item}. If it isn't shipped by then, the order is cancelled and you get a refund."),
}

DONE: dict[Action, tuple[str, str]] = {
    Action.REFUND: ("lost-parcel", "I've refunded {amount} EUR for {item}. If the parcel still arrives, please refuse it so it goes back to the seller."),
    Action.CANCEL_REFUND: ("cancel-order", "I've cancelled the order for {item} and refunded {amount} EUR."),
    Action.OPEN_RETURN: ("not-as-described", "I've opened a return for {item}. Send it within 5 business days; the seller then has 2 days to confirm and you get your refund."),
    Action.HANDOFF: ("contact-human", "I've passed this to a support specialist, who will reply in this conversation."),
}

REFUND_ARTICLE = {"damaged": "damaged-item", "delivered_not_received": "delivered-not-received", "lost_refund": "lost-parcel", "missed_deadline": "shipping-deadline"}

ASK = {
    "order": "Which order is this about? Tell me the item name.",
    "evidence": "Please add photos of the item and the packaging so I can check this.",
    "clarify": "Could you tell me a bit more: is this about an order you bought, an order you sold, or your account?",
}


def render(outcome: str, action: Action, facts: dict[str, str]) -> Draft:
    f = dict(facts)
    if action == Action.INFO and outcome in INFO:
        art, text = INFO[outcome]
        method = f.get("payment_method", "card")
        f["timing"] = "Refunds to your balance arrive within 24 hours." if method == "balance" else "Refunds to a card arrive within 5 business days."
    else:
        art, text = DONE.get(action, DONE[Action.HANDOFF])
        if action in (Action.REFUND, Action.CANCEL_REFUND):
            art = REFUND_ARTICLE.get(outcome, art)
    try:
        reply = text.format(**f)
    except KeyError:
        art, reply = DONE[Action.HANDOFF]
        action = Action.HANDOFF
    promised: list[Action] = [action] if action != Action.INFO else []
    return Draft(reply=reply, citations=[art], promised_actions=promised)
