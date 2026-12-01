import numpy as np
import pytest

from ror.core.gate import Gate, ltt_threshold, plugin_threshold
from ror.core.schemas import Action, Decision, GateDecision
from ror.core.tools import ToolBox


def synthetic(n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    p = rng.beta(4, 1.2, n)
    return p, rng.random(n) < p


def test_learn_then_test_keeps_its_promise_where_the_plugin_does_not() -> None:
    rng = np.random.default_rng(0)
    alpha, delta = 0.05, 0.1
    viol = {"ltt": 0, "plugin": 0}
    reps = 300
    for _ in range(reps):
        p_cal, y_cal = synthetic(400, rng)
        p_te, y_te = synthetic(20000, rng)
        for name, t in (("ltt", ltt_threshold(p_cal, y_cal, alpha, delta, 200)), ("plugin", plugin_threshold(p_cal, y_cal, alpha, 200))):
            viol[name] += ((p_te >= t) & ~y_te).mean() > alpha
    assert viol["ltt"] / reps <= delta + 0.03
    assert viol["plugin"] > viol["ltt"]


def test_never_acts_without_enough_calibration_data() -> None:
    assert ltt_threshold(np.array([0.99] * 20), np.array([True] * 20), 0.01, 0.1, 100) > 1.0


def test_gate_modes_and_drift_pause() -> None:
    rng = np.random.default_rng(1)
    x = rng.normal(size=(3000, 3))
    y = rng.random(3000) < 1 / (1 + np.exp(-(2 * x[:, 0] + 1.5)))
    cfg = {"calibration_share": 0.35, "alpha": {"refund": 0.02}, "delta": 0.1, "grid": 200}
    g = Gate(cfg).fit(["lost_refund"] * 3000, [Action.REFUND] * 3000, x, y)
    d = Decision(action=Action.REFUND, outcome="lost_refund")
    sure = np.array([4.0, 0.0, 0.0])
    assert g.decide(d, sure).act
    assert not g.decide(d, sure, paused=True).act
    assert not g.decide(d, np.array([-3.0, 0.0, 0.0])).act
    assert g.with_mode("off").decide(d, np.array([-3.0, 0.0, 0.0])).act
    assert not g.decide(Decision(action=Action.REFUND, outcome="unknown"), sure).act


class Recorder:
    def __init__(self) -> None:
        self.applied: list[tuple[str, Action, str]] = []

    def apply(self, conversation_id: str, action: Action, order_id: str) -> None:
        self.applied.append((conversation_id, action, order_id))

    def handoff(self, conversation_id: str, summary: str) -> None:
        pass


def test_toolbox_refuses_uncertified_actions_and_is_idempotent() -> None:
    rec = Recorder()
    tb = ToolBox(rec)
    d = Decision(action=Action.REFUND, outcome="lost_refund")
    with pytest.raises(PermissionError):
        tb.execute("c1", d, GateDecision(action=Action.REFUND, p_correct=0.5, threshold=0.9, act=False, reason="below_threshold"), "o1")
    ok = GateDecision(action=Action.REFUND, p_correct=0.99, threshold=0.9, act=True, reason="certified")
    tb.execute("c1", d, ok, "o1")
    tb.execute("c1", d, ok, "o1")
    assert rec.applied == [("c1", Action.REFUND, "o1")]
