"""Carrier tracking monitor. A carrier whose scanners stop reporting makes moving parcels look lost; the gate's model
was trained on normal weeks and would refund them. When a carrier's share of stale in-transit parcels jumps, automatic
"lost parcel" refunds for that carrier pause until it has been normal for `clear_days`.

The baseline is the median of the last `baseline_days` days that were not themselves alerts, so a long outage never
becomes the new normal."""

from __future__ import annotations

from math import floor
from typing import Any, Protocol

import numpy as np

from ror.core.schemas import CarrierStats

LOOKBACK = 30


class CarrierFeed(Protocol):
    def carrier(self, carrier: str, day: int) -> CarrierStats: ...


class DriftMonitor:
    def __init__(self, feed: CarrierFeed, cfg: dict[str, Any]) -> None:
        self.feed, self.cfg = feed, cfg
        self._z: dict[tuple[str, int], float] = {}
        self._share: dict[tuple[str, int], float] = {}

    def share(self, carrier: str, day: int) -> float:
        key = (carrier, day)
        if key not in self._share:
            self._share[key] = self.feed.carrier(carrier, day).stale_share_today
        return self._share[key]

    def z(self, carrier: str, day: int) -> float:
        for d in range(day - LOOKBACK, day + 1):
            if (carrier, d) in self._z:
                continue
            normal = [self.share(carrier, p) for p in range(d - 1, d - LOOKBACK - 1, -1)
                      if (carrier, p) in self._z and self._z[(carrier, p)] < self.cfg["z_alert"]][: self.cfg["baseline_days"]]
            if len(normal) < 5:
                self._z[(carrier, d)] = 0.0
                continue
            base = np.array(normal)
            med = float(np.median(base))
            mad = max(float(np.median(np.abs(base - med))) * 1.4826, 0.005)
            self._z[(carrier, d)] = (self.share(carrier, d) - med) / mad
        return self._z[(carrier, day)]

    def alert(self, carrier: str, day: int) -> bool:
        return bool(self.z(carrier, day) >= self.cfg["z_alert"])

    def paused(self, carrier: str, now: float) -> bool:
        d = floor(now)
        return any(self.alert(carrier, d - k) for k in range(self.cfg["clear_days"] + 1))
