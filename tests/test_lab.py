from dataclasses import asdict

import duckdb
import pandas as pd

from ror.core.settings import ROOT
from ror.lab.experiments import summarise
from ror.lab.run import DESIGNS, Env, play


def test_every_design_plays_and_the_sql_matches_python(small_env: Env) -> None:
    rows = [asdict(play(small_env, d, c)) for c in small_env.world.month[:60] for d in DESIGNS]
    conversations = pd.DataFrame(rows)
    assert set(conversations.design) == set(DESIGNS)
    assert not conversations[conversations.design == "human_only"].contained.any()
    sql = duckdb.sql((ROOT / "sql" / "kpis.sql").read_text()).df().set_index("design")
    py = summarise(conversations, small_env.pcfg["costs_eur"], 1.3)
    for d, m in py.items():
        assert abs(sql.loc[d, "containment"] - m["contained"]) < 1e-9
        assert abs(sql.loc[d, "automation_rate"] - m["auto_correct"]) < 1e-9
        assert abs(sql.loc[d, "false_containment"] - m["false_containment"]) < 1e-9
        assert abs(sql.loc[d, "cost_per_contact_eur"] - m["cost_per_contact_eur"]) < 1e-9


def test_same_luck_for_every_design(small_env: Env) -> None:
    c = small_env.world.month[3]
    a, b = play(small_env, "platform", c), play(small_env, "no_guard", c)
    assert a.wait_hours == b.wait_hours or a.final == "handoff" or b.final == "handoff" or (a.wait_hours == 0 and b.wait_hours == 0)
