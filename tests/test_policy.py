from ror.core import policy
from ror.core.schemas import Action, Intent, Order, Scan, Status
from ror.core.settings import platform

CFG = platform()


def order(status: Status = Status.NOT_SHIPPED, scans: list[Scan] | None = None, created: float = 0.5) -> Order:
    return Order(order_id="o1", buyer_id="b", seller_id="s", item_title="Zara wool coat", item_value_eur=40.0, carrier="kestrel",
                 created_day=created, status=status, scans=scans or [])


def test_business_days_skip_weekends() -> None:
    assert policy.business_days_between(0, 7) == 5          # Monday to next Monday
    assert policy.add_business_days(4, 1) == 7              # Friday + 1 business day = Monday


def test_cancel_before_and_after_shipping() -> None:
    assert policy.evaluate(Intent.CANCEL_ORDER, order(), 1.0, CFG).action == Action.CANCEL_REFUND
    shipped = order(Status.IN_TRANSIT, [Scan(day=1.0, code="accepted")])
    assert policy.evaluate(Intent.CANCEL_ORDER, shipped, 2.0, CFG).outcome == "already_shipped"


def test_report_window() -> None:
    delivered = order(Status.DELIVERED, [Scan(day=1.0, code="accepted"), Scan(day=3.0, code="delivered_door")])
    assert policy.evaluate(Intent.NOT_RECEIVED, delivered, 4.5, CFG).action == Action.REFUND
    assert policy.evaluate(Intent.NOT_RECEIVED, delivered, 5.5, CFG).outcome == "outside_window"
    d = policy.evaluate(Intent.DAMAGED, delivered, 4.0, CFG)
    assert d.action == Action.REFUND and d.needs_evidence


def test_silent_tracking_counts_as_possibly_lost() -> None:
    o = order(Status.IN_TRANSIT, [Scan(day=1.0, code="accepted")])
    assert policy.evaluate(Intent.WHERE_IS_ORDER, o, 6.5, CFG).outcome == "in_transit"
    assert policy.evaluate(Intent.WHERE_IS_ORDER, o, 7.5, CFG).outcome == "lost_refund"


def test_shipping_deadline() -> None:
    assert policy.evaluate(Intent.SELLER_NOT_SHIPPED, order(created=0.5), 3.0, CFG).outcome == "before_deadline"
    assert policy.evaluate(Intent.SELLER_NOT_SHIPPED, order(created=0.5), 7.2, CFG).outcome == "missed_deadline"


def test_people_and_unknown_orders_go_to_a_specialist() -> None:
    assert policy.evaluate(Intent.OTHER, order(), 1.0, CFG).action == Action.HANDOFF
    assert policy.evaluate(Intent.WHERE_IS_ORDER, None, 1.0, CFG).action == Action.HANDOFF
