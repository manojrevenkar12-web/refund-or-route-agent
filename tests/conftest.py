from __future__ import annotations

import copy

import pytest

from ror.core.settings import load_yaml, platform
from ror.lab.run import Env
from ror.lab.train import train
from ror.world.market import World


@pytest.fixture(scope="session")
def small_env() -> Env:
    cfg = copy.deepcopy(load_yaml("world.yaml"))
    cfg["history_contacts"], cfg["month_contacts"], cfg["outage"]["extra_contacts"] = 3000, 260, 30
    world = World(5, cfg, platform())
    return Env(world, train(world, platform()), platform(), load_yaml("model.yaml"))
