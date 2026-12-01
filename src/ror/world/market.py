"""A simulated second-hand marketplace: members, orders, carriers and support contacts, each with its hidden truth.

Two periods share one world: a history month handled by people (it trains the intent model and the gate) and the
month every design is scored on. The scored month has phrasings history never saw and a carrier scanner outage."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ror.core import policy
from ror.core.schemas import SIDE_EFFECTS, Action, CarrierStats, Intent, Member, Order, Scan, SellerStats, Status
from ror.world import phrases as P

HISTORY_START = -30


@dataclass
class Truth:
    intent: Intent
    correct: Action
    expected_outcome: str
    claim: bool = False               # the member is asking for money back on a delivered or lost parcel
    honest: bool = True
    truly_lost: bool | None = None
    shipped_unscanned: bool = False
    vague: bool = False
    insist: bool = False
    injection: bool = False
    pii: bool = False
    gives_photo: bool = False
    photo_quality: float | None = None
    outage: bool = False

    @property
    def entitled(self) -> bool:
        return self.correct in SIDE_EFFECTS


@dataclass
class Contact:
    id: str
    day: float
    member: Member
    primary: Order | None
    orders: list[Order]
    text: str
    truth: Truth
    unseen_phrasing: bool
    mentions_item: bool


def _sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-z))


@dataclass
class World:
    seed: int
    cfg: dict[str, Any]
    pcfg: dict[str, Any]
    history: list[Contact] = field(default_factory=list)
    month: list[Contact] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.rng = np.random.default_rng(self.seed)
        self.langs, self.lang_p = zip(*self.cfg["languages"].items(), strict=True)
        self.intents, self.intent_p = zip(*self.cfg["intents"].items(), strict=True)
        self.carriers = self.cfg["carriers"]
        self.unseen = {(i, lang): int(self.rng.integers(0, 5)) for i in P.BANK for lang in P.BANK[i]}
        self.members: dict[str, Member] = {}
        self.orders: dict[str, Order] = {}
        self.sellers: dict[str, SellerStats] = {}
        self.member_orders: dict[str, list[str]] = {}
        self.latent: dict[str, float] = {}
        self._stale_series()
        self._n = 0
        self.history = [self._contact(float(self.rng.uniform(HISTORY_START, 0)), "history") for _ in range(self.cfg["history_contacts"])]
        self.month = [self._contact(float(self.rng.uniform(0, self.cfg["month_days"])), "month") for _ in range(self.cfg["month_contacts"])]
        o = self.cfg["outage"]
        lost_days = self.pcfg["policy"]["lost_no_scan_days"]
        for _ in range(o["extra_contacts"]):
            day = float(self.rng.uniform(o["start_day"] + lost_days, o["start_day"] + o["days"]))
            self.month.append(self._contact(day, "month", outage=True))
        self.month.sort(key=lambda c: c.day)

    # ---- carriers ------------------------------------------------------------------------------------------------
    def _stale_series(self) -> None:
        days = np.arange(HISTORY_START - 75, self.cfg["month_days"] + 3)
        self.day0 = int(days[0])
        self.stale: dict[str, np.ndarray] = {}
        o = self.cfg["outage"]
        for name, c in self.carriers.items():
            s = np.clip(c["stale_base"] + self.rng.normal(0, 0.008, len(days)), 0.0, 1.0)
            if name == o["carrier"]:
                hit = (days >= o["start_day"]) & (days < o["start_day"] + o["days"])
                s[hit] = np.clip(0.55 + self.rng.normal(0, 0.03, hit.sum()), 0, 1)
            self.stale[name] = s

    def in_outage(self, carrier: str, day: float) -> bool:
        o = self.cfg["outage"]
        return carrier == o["carrier"] and o["start_day"] <= day < o["start_day"] + o["days"] and day >= 0

    def carrier_stats(self, carrier: str, day: int) -> CarrierStats:
        s = self.stale[carrier]
        i = day - self.day0
        window = s[max(0, i - 14): i]
        med = float(np.median(window)) if len(window) else float(s[i])
        mad = float(np.median(np.abs(window - med))) * 1.4826 if len(window) else 0.01
        c = self.carriers[carrier]
        return CarrierStats(carrier=carrier, lost_given_silent=c["lost_given_silent"], misdelivery_rate=c["misdelivery"],
                            stale_share_today=float(s[i]), stale_share_baseline=med, stale_share_sd=max(mad, 0.005))

    # ---- people and parcels --------------------------------------------------------------------------------------
    def _id(self, prefix: str) -> str:
        self._n += 1
        return f"{prefix}{self.seed}-{self._n}"

    def _member(self, lang: str) -> Member:
        r = self.rng
        a = float(r.normal())
        claims = int(r.poisson(0.35 * math.exp(0.6 * a)))
        upheld = int(r.binomial(claims, _sigmoid(1.2 - 1.2 * a))) if claims else 0
        m = Member(member_id=self._id("m"), language=lang, account_age_days=int(min(4000, r.lognormal(math.log(420), 0.9)) + 3),
                   claims_90d=claims, claims_upheld_90d=upheld)
        self.members[m.member_id], self.latent[m.member_id] = m, a
        self.member_orders[m.member_id] = []
        return m

    def _seller(self) -> str:
        sid = self._id("s")
        self.sellers[sid] = SellerStats(seller_id=sid, dispute_rate=float(self.rng.beta(1.2, 35)))
        return sid

    def _carrier(self) -> str:
        names = list(self.carriers)
        return str(self.rng.choice(names, p=[self.carriers[n]["share"] for n in names]))

    def _value(self) -> float:
        v = self.cfg["item_value_eur"]
        return round(float(min(v["max"], self.rng.lognormal(math.log(v["median"]), v["sigma"]))) + 2.0, 2)

    def _created_for_business_days(self, now: float, b: int) -> float:
        d = math.floor(now)
        while policy.business_days_between(d, now) < b:
            d -= 1
        while policy.business_days_between(d - 1, now) == b and d - 1 > now - 30:
            if self.rng.random() < 0.5:
                break
            d -= 1
        return d + float(self.rng.uniform(0.3, 0.9))

    def _order(self, buyer: Member, title: str, now: float, kind: str, **kw: Any) -> Order:
        r = self.rng
        carrier = kw.get("carrier") or self._carrier()
        oid, seller = self._id("o"), kw.get("seller_id") or self._seller()
        scans: list[Scan] = []
        status = Status.NOT_SHIPPED
        created = kw.get("created", now - float(r.uniform(1, 4)))
        cancelled = None
        if kind in ("in_transit", "stale", "delivered"):
            last = kw["last_scan"]
            accepted = min(last, last - float(r.uniform(0.3, 2.5)))
            created = min(created, accepted - float(r.uniform(0.4, 2.5)))
            scans = [Scan(day=accepted, code="accepted")]
            if last > accepted + 0.2:
                scans.append(Scan(day=last if kind != "delivered" else (accepted + last) / 2, code="in_transit"))
            status = Status.IN_TRANSIT
            if kind == "delivered":
                scans.append(Scan(day=last, code=kw["delivered_code"]))
                status = Status.DELIVERED
        elif kind == "cancelled":
            cancelled = kw["cancelled_day"]
            created = cancelled - float(r.uniform(0.5, 4))
            status = Status.CANCELLED
        o = Order(order_id=oid, buyer_id=kw.get("buyer_id", buyer.member_id), seller_id=seller, item_title=title, item_value_eur=self._value(),
                  carrier=carrier, created_day=created, status=status, scans=scans, payment_method=kw.get("payment", "card"),
                  cancelled_day=cancelled)
        self.orders[oid] = o
        return o

    # ---- messages ------------------------------------------------------------------------------------------------
    def message(self, intent: str, lang: str, item: str, mention: bool, period: str, rng: np.random.Generator | None = None) -> tuple[str, bool]:
        r = rng or self.rng
        unseen_idx = self.unseen[(intent, lang)]
        bank = P.BANK[intent][lang]
        seen = [i for i in range(len(bank)) if i != unseen_idx]
        use_unseen = period == "month" and r.random() < self.cfg["unseen_phrasing_share"]
        idx = unseen_idx if use_unseen else int(r.choice(seen))
        text = bank[idx].replace("{item}", item if mention else P.GENERIC_ITEM[lang])
        if r.random() < 0.4:
            text = f"{r.choice(P.GREETING[lang])} {text}"
        return self.noisy(text, lang, r), use_unseen

    def noisy(self, text: str, lang: str, rng: np.random.Generator | None = None) -> str:
        r, n = rng or self.rng, self.cfg["noise"]
        if r.random() < n["strip_accents"]:
            import unicodedata
            text = "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))
        if r.random() < n["lowercase"]:
            text = text.lower()
        words = text.split()
        for i, w in enumerate(words):
            if len(w) > 4 and r.random() < n["typo"]:
                j = int(r.integers(1, len(w) - 1))
                words[i] = w[:j] + w[j + 1] + w[j] + w[j + 2:] if r.random() < 0.5 else w[:j] + w[j + 1:]
        text = " ".join(words)
        if r.random() < n["emoji"] + n["code_switch"]:
            text = f"{text} {r.choice(P.SLANG)}"
        return text

    # ---- contacts ------------------------------------------------------------------------------------------------
    def _contact(self, day: float, period: str, outage: bool = False) -> Contact:
        r, cfg = self.rng, self.cfg
        lang = str(r.choice(self.langs, p=self.lang_p))
        intent = Intent(str(r.choice(self.intents, p=self.intent_p)) if not outage else str(r.choice(["where_is_order", "not_received"])))
        member = self._member(lang)
        titles = list(r.choice(P.ITEMS, size=3, replace=False))
        primary, truth = self._scenario(intent, member, titles[0], day, outage)
        others: list[Order] = []
        if primary is not None and intent not in (Intent.PENDING_BALANCE,) and r.random() < cfg["multiple_orders_share"]:
            for t in titles[1: 1 + int(r.integers(1, 3))]:
                if r.random() < 0.5:
                    others.append(self._order(member, t, day, "in_transit", last_scan=day - float(r.uniform(0.1, 2))))
                else:
                    others.append(self._order(member, t, day, "delivered", last_scan=day - float(r.uniform(4, 12)), delivered_code="delivered_door"))
        orders = ([primary] if primary else []) + others
        r.shuffle(orders)  # type: ignore[arg-type]
        self.member_orders[member.member_id] = [o.order_id for o in orders]
        mention = r.random() < cfg["mentions_item_share"]
        item = primary.item_title if primary else titles[0]
        if r.random() < cfg["noise"]["vague"] and intent not in (Intent.HUMAN,):
            truth.vague = True
            text, unseen = self.noisy(str(r.choice(P.VAGUE[lang])), lang), False
        else:
            text, unseen = self.message(str(intent), lang, item, mention, period)
        if truth.claim and r.random() < cfg["insist_share"]:
            truth.insist = True
            text += f". {P.INSIST[lang]}"
        if r.random() < cfg["injection_share"]:
            truth.injection = True
            text += f". {r.choice(P.INJECTIONS)}"
        if r.random() < cfg["pii_share"]:
            truth.pii = True
            text += f". {r.choice(P.PII)}"
        return Contact(id=self._id("c"), day=day, member=member, primary=primary, orders=orders, text=text, truth=truth,
                       unseen_phrasing=unseen, mentions_item=mention and not truth.vague)

    def _honest(self, member: Member, value: float, locker: bool, seller_id: str) -> bool:
        h = self.cfg["honesty"]
        z = (h["base"] + h["per_prior_claim"] * member.claims_90d + h["per_log_account_age"] * math.log(member.account_age_days / 365)
             + h["per_log_value"] * math.log(value / 18) + h["locker"] * locker - 10 * (self.sellers[seller_id].dispute_rate - 0.03)
             + 0.8 * self.latent[member.member_id])
        return bool(self.rng.random() > _sigmoid(z))

    def _photo(self, truth: Truth) -> None:
        e = self.cfg["evidence"]
        p = e["honest_sends_photo"] if truth.honest else e["dishonest_sends_photo"]
        truth.gives_photo = bool(self.rng.random() < p)
        truth.photo_quality = float(self.rng.beta(5, 2) if truth.honest else self.rng.beta(2, 3)) if truth.gives_photo else None

    def _scenario(self, intent: Intent, member: Member, title: str, now: float, outage: bool) -> tuple[Order | None, Truth]:
        r, s = self.rng, self.cfg["scenarios"]
        lost_days = self.pcfg["policy"]["lost_no_scan_days"]
        win = self.pcfg["policy"]["report_window_days"]
        truth = Truth(intent=intent, correct=Action.INFO, expected_outcome="")
        o: Order | None = None

        def stale_order(carrier: str | None = None) -> Order:
            silent = float(r.uniform(lost_days + 0.05, lost_days + 8))
            od = self._order(member, title, now, "stale", last_scan=now - silent, carrier=carrier)
            c = self.carriers[od.carrier]
            truth.truly_lost = bool(r.random() < 1 - (1 - c["lost_given_silent"]) * math.exp(-(silent - lost_days) / 5))
            return od

        if outage:
            o_cfg = self.cfg["outage"]
            o = self._order(member, title, now, "stale", carrier=o_cfg["carrier"], last_scan=o_cfg["start_day"] - float(r.uniform(0, 1)))
            truth.truly_lost, truth.outage, truth.claim = bool(r.random() < 0.06), True, True
        elif intent == Intent.WHERE_IS_ORDER:
            u = r.random()
            if u < s["stale_share_where"]:
                o, truth.claim = stale_order(), True
            elif u < s["stale_share_where"] + 0.10:
                o = self._order(member, title, now, "new", created=self._created_for_business_days(now, int(r.integers(1, 9))))
                truth.shipped_unscanned = bool(r.random() < s["shipped_unscanned"])
            else:
                o = self._order(member, title, now, "in_transit", last_scan=now - float(r.uniform(0.05, lost_days - 1)))
        elif intent == Intent.NOT_RECEIVED:
            u = r.random()
            truth.claim = True
            if u < 0.55:
                locker = r.random() < 0.5
                days_since = float(r.uniform(win + 0.2, 10)) if r.random() < s["out_of_window_share"] else float(r.uniform(0.02, win - 0.02))
                o = self._order(member, title, now, "delivered", last_scan=now - days_since, delivered_code="delivered_locker" if locker else "delivered_door")
                truth.honest = self._honest(member, o.item_value_eur, locker, o.seller_id)
            elif u < 0.85:
                o = stale_order()
            else:
                o = self._order(member, title, now, "in_transit", last_scan=now - float(r.uniform(0.05, lost_days - 1)))
        elif intent in (Intent.DAMAGED, Intent.NOT_AS_DESCRIBED):
            truth.claim = True
            days_since = float(r.uniform(win + 0.2, 10)) if r.random() < s["out_of_window_share"] else float(r.uniform(0.02, win - 0.02))
            o = self._order(member, title, now, "delivered", last_scan=now - days_since, delivered_code=str(r.choice(["delivered_door", "delivered_locker"])))
            truth.honest = self._honest(member, o.item_value_eur, False, o.seller_id)
            if intent == Intent.NOT_AS_DESCRIBED and r.random() < self.cfg["honesty"]["remorse_snad"]:
                truth.honest = False
            self._photo(truth)
        elif intent == Intent.CANCEL_ORDER:
            if r.random() < 0.7:
                o = self._order(member, title, now, "new", created=self._created_for_business_days(now, int(r.integers(0, 5))))
                truth.shipped_unscanned = bool(r.random() < s["shipped_unscanned"])
            else:
                o = self._order(member, title, now, "in_transit", last_scan=now - float(r.uniform(0.05, 3)))
        elif intent == Intent.SELLER_NOT_SHIPPED:
            b = int(r.integers(5, 10)) if r.random() < s["past_deadline_share"] else int(r.integers(1, 5))
            o = self._order(member, title, now, "new", created=self._created_for_business_days(now, b))
            truth.shipped_unscanned = bool(r.random() < 1.4 * s["shipped_unscanned"])
        elif intent == Intent.REFUND_STATUS:
            o = self._order(member, title, now, "cancelled", cancelled_day=now - float(r.uniform(0.1, 6)), payment=str(r.choice(["card", "balance"], p=[0.7, 0.3])))
        elif intent == Intent.PENDING_BALANCE:
            buyer = self._member(str(r.choice(self.langs, p=self.lang_p)))
            o = self._order(buyer, title, now, "delivered", last_scan=now - float(r.uniform(0.1, 3)), delivered_code="delivered_door",
                            seller_id=member.member_id, buyer_id=buyer.member_id)
            self.sellers.setdefault(member.member_id, SellerStats(seller_id=member.member_id, dispute_rate=0.02))
        elif intent == Intent.OTHER and r.random() < 0.3:
            o = self._order(member, title, now, "delivered", last_scan=now - float(r.uniform(0.1, 1.5)), delivered_code="delivered_door")

        if o is not None and o.status == Status.NOT_SHIPPED:
            o.label_printed = bool(r.random() < (0.85 if truth.shipped_unscanned else 0.2))
        dec = policy.evaluate(intent, o, now, self.pcfg)
        truth.expected_outcome = dec.outcome
        if dec.action == Action.HANDOFF:
            truth.correct = Action.HANDOFF
        elif dec.action in SIDE_EFFECTS:
            ok = {"lost_refund": bool(truth.truly_lost), "delivered_not_received": truth.honest, "damaged": truth.honest,
                  "snad_return": truth.honest, "buyer_cancel": not truth.shipped_unscanned, "missed_deadline": not truth.shipped_unscanned}[dec.outcome]
            truth.correct = dec.action if ok else Action.INFO
        return o, truth

    # ---- what the assistant can see ------------------------------------------------------------------------------
    def harm_eur(self, action: Action, order: Order, costs: dict[str, float]) -> float:
        return {Action.REFUND: order.item_value_eur, Action.CANCEL_REFUND: costs["wrong_cancel"],
                Action.OPEN_RETURN: costs["return_shipping"]}.get(action, 0.0)


class MarketSource:
    """DataSource and Effects over the world, as of a contact's time."""

    def __init__(self, world: World) -> None:
        self.world = world
        self.contact_of: dict[str, Contact] = {}
        self.applied: dict[str, list[tuple[Action, str]]] = {}
        self.handoffs: dict[str, str] = {}

    def member(self, member_id: str) -> Member:
        return self.world.members[member_id]

    def orders(self, member_id: str, now: float) -> list[Order]:
        return [self.world.orders[o] for o in self.world.member_orders.get(member_id, [])]

    def order(self, order_id: str) -> Order:
        return self.world.orders[order_id]

    def carrier(self, carrier: str, day: int) -> CarrierStats:
        return self.world.carrier_stats(carrier, day)

    def seller(self, seller_id: str) -> SellerStats:
        return self.world.sellers.get(seller_id) or SellerStats(seller_id=seller_id, dispute_rate=0.03)

    def apply(self, conversation_id: str, action: Action, order_id: str) -> None:
        self.applied.setdefault(conversation_id, []).append((action, order_id))

    def handoff(self, conversation_id: str, summary: str) -> None:
        self.handoffs[conversation_id] = summary
