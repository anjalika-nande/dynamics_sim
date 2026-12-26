"""Smoke tests: every bundled example game runs under every dynamic with a current NumPy."""
import os, sys, importlib, inspect, pkgutil
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import matplotlib; matplotlib.use("Agg")
import numpy as np
import pytest
from games.game import Game
from dynamics.replicator import Replicator
from dynamics.moran import Moran
from dynamics.wright_fisher import WrightFisher
from wrapper import GameDynamicsWrapper
import games.example_games as eg

KNOWN_BROKEN = {'cwolMultiple'}

def _example_games():
    out = []
    for m in pkgutil.iter_modules(eg.__path__):
        if m.name in KNOWN_BROKEN:      # unfinished upstream stubs (SyntaxError in payoff_matrices/cwol_multiple.py)
            continue
        mod = importlib.import_module('games.example_games.' + m.name)
        for name, cls in inspect.getmembers(mod, inspect.isclass):
            if issubclass(cls, Game) and cls.__module__ == mod.__name__ and hasattr(cls, 'DEFAULT_PARAMS'):
                out.append(cls)
    return out

GAMES = _example_games()

@pytest.mark.parametrize("game", GAMES, ids=lambda g: g.__name__)
@pytest.mark.parametrize("dyn", [Replicator, Moran, WrightFisher], ids=lambda d: d.__name__)
def test_example_game_runs(game, dyn):
    s = GameDynamicsWrapper(game, dyn)
    out = s.simulate(num_gens=5, pop_size=200, graph=False, return_labeled=False)
    assert out is not None
