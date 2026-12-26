"""Regression tests for fixes made for classroom use (NumPy 2, shared defaults, deterministic classification),
plus a few checks against closed-form results."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import matplotlib; matplotlib.use("Agg")
import numpy as np
from games.game import SymmetricNPlayerGame
from games.example_games.hawk_dove import HawkDove
from games.example_games.costly_signaling import CostlySignaling
from games.example_games.coordination import Coordination
from dynamics.replicator import Replicator
from dynamics.moran import Moran
from dynamics.wright_fisher import WrightFisher
from wrapper import GameDynamicsWrapper


def _shares(res):
    r = np.asarray(res[0]); return r / r.sum(axis=1, keepdims=True)


def test_game_kwargs_do_not_leak_into_class_defaults():
    before = dict(HawkDove.DEFAULT_PARAMS)
    GameDynamicsWrapper(HawkDove, Replicator, game_kwargs={'v': 51})
    assert HawkDove.DEFAULT_PARAMS == before
    assert GameDynamicsWrapper(HawkDove, Replicator).game_kwargs == before


def test_unequal_strategy_counts_run_under_numpy2():
    # costly signaling: player types have 2, 2 and 4 strategies -> ragged arrays internally
    s = GameDynamicsWrapper(CostlySignaling, WrightFisher, dynamics_kwargs={'selection_strengthI': 0.1})
    f, res, pay = s.simulate(num_gens=20, pop_size=400, graph=False, return_labeled=False)
    assert len(res) == 3


def test_replicator_classifies_multi_player_games():
    # used to raise IndexError: only the last player type's last row was passed to classify()
    s = GameDynamicsWrapper(Coordination, Replicator)
    freqs, res, pay = s.simulate(num_gens=5, pop_size=200, graph=False, return_labeled=False)
    assert freqs.sum() == 1


def test_hawk_dove_mixed_ess_replicator_and_wf():
    v, c = 30, 100
    for dyn in (Replicator, WrightFisher):
        np.random.seed(0)
        s = GameDynamicsWrapper(HawkDove, dyn, game_kwargs={'v': v, 'c': c}, dynamics_kwargs={'selection_strengthI': 0.01})
        f, res, pay = s.simulate(num_gens=1000, pop_size=2000, graph=False, return_labeled=False)
        assert abs(_shares(res)[-1, 0] - v / c) < 0.03, dyn.__name__


def test_moran_fixation_probability_matches_formula():
    # single D mutant in a prisoner's dilemma; DyPy's payoffs use frequency n/N (self-play included)
    N, w = 10, 0.2
    M = np.array([[3, 0], [5, 1]], float)
    class PD(SymmetricNPlayerGame):
        DEFAULT_PARAMS = {}; STRATEGY_LABELS = ('C', 'D'); EQUILIBRIA_LABELS = ()
        def __init__(self): super(PD, self).__init__(tuple(map(tuple, M)), 1)
    ratios = []
    for k in range(1, N):
        x = k / N
        pa = x * M[1, 1] + (1 - x) * M[1, 0]; pb = x * M[0, 1] + (1 - x) * M[0, 0]
        ratios.append(np.exp(w * (pb - pa)))
    rho = 1 / (1 + sum(np.cumprod(ratios)))
    runs, hits = 300, 0
    for sd in range(runs):
        np.random.seed(sd)
        s = GameDynamicsWrapper(PD, Moran, dynamics_kwargs={'selection_strengthI': w})
        f, res, pay = s.simulate(num_gens=1500, pop_size=N, graph=False, return_labeled=False,
                                 start_state=[[np.array([N - 1, 1])]])
        r = np.asarray(res[0]); hits += r[-1, 1] / r[-1].sum() > 0.99
    se = np.sqrt(rho * (1 - rho) / runs)
    assert abs(hits / runs - rho) < 4 * se, (hits / runs, rho)
