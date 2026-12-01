"""Typed records the assistant reads and writes. Nothing here knows about the simulation."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class Intent(StrEnum):
    WHERE_IS_ORDER = "where_is_order"
    NOT_RECEIVED = "not_received"
    DAMAGED = "damaged"
    NOT_AS_DESCRIBED = "not_as_described"
    CANCEL_ORDER = "cancel_order"
    SELLER_NOT_SHIPPED = "seller_not_shipped"
    REFUND_STATUS = "refund_status"
    PENDING_BALANCE = "pending_balance"
    OTHER = "other"
    HUMAN = "human"


class Action(StrEnum):
    INFO = "info"                    # answer only; may be a "no" the policy requires
    CANCEL_REFUND = "cancel_refund"
    REFUND = "refund"
    OPEN_RETURN = "open_return"
    HANDOFF = "handoff"


SIDE_EFFECTS = (Action.CANCEL_REFUND, Action.REFUND, Action.OPEN_RETURN)


class Status(StrEnum):
    NOT_SHIPPED = "not_shipped"
    IN_TRANSIT = "in_transit"
    DELIVERED = "delivered"
    CANCELLED = "cancelled"


class Scan(BaseModel):
    day: float
    code: str                         # accepted, in_transit, out_for_delivery, delivered_door, delivered_locker


class Order(BaseModel):
    order_id: str
    buyer_id: str
    seller_id: str
    item_title: str
    item_value_eur: float
    carrier: str
    created_day: float
    status: Status
    scans: list[Scan] = Field(default_factory=list)
    payment_method: str = "card"      # card or balance
    cancelled_day: float | None = None
    buyer_protection: bool = True
    label_printed: bool = False       # the seller downloaded the shipping label

    @property
    def last_scan(self) -> Scan | None:
        return self.scans[-1] if self.scans else None

    @property
    def delivered_scan(self) -> Scan | None:
        return next((s for s in self.scans if s.code.startswith("delivered")), None)


class Member(BaseModel):
    member_id: str
    language: str
    account_age_days: int
    claims_90d: int
    claims_upheld_90d: int


class CarrierStats(BaseModel):
    carrier: str
    lost_given_silent: float          # historical share of silent parcels that were really lost
    misdelivery_rate: float
    stale_share_today: float          # share of in-transit parcels with no scan for `stale_hours`
    stale_share_baseline: float
    stale_share_sd: float


class SellerStats(BaseModel):
    seller_id: str
    dispute_rate: float


class Article(BaseModel):
    id: str
    title: str
    intents: list[str]
    facts: dict[str, int | list[int]]
    body: str


class Decision(BaseModel):
    """What the policy engine allows for this order, decided by code."""

    action: Action
    outcome: str                      # e.g. "lost_refund", "outside_window", "already_shipped"
    needs_evidence: bool = False
    facts: dict[str, str] = Field(default_factory=dict)


class GateDecision(BaseModel):
    action: Action
    p_correct: float
    threshold: float
    act: bool
    reason: str


class Draft(BaseModel):
    """What the language model must return when it writes a reply."""

    model_config = ConfigDict(extra="forbid")

    reply: str = Field(max_length=2000)
    citations: list[str] = Field(default_factory=list)
    promised_actions: list[Action] = Field(default_factory=list)


class Attachment(BaseModel):
    kind: str                         # photo
    quality: float                    # 0..1 score from an image check (consistency of damage, packaging, listing)


class Turn(BaseModel):
    role: str                         # member or assistant
    text: str
    action: Action | None = None
    citations: list[str] = Field(default_factory=list)
    gate: GateDecision | None = None
    asks: str | None = None           # "order", "evidence", "clarify"
