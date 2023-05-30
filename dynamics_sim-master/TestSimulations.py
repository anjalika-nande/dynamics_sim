# Testing main functions using the Hawk Dove and Hawk Dove Bourgeois games

from wrapper import GameDynamicsWrapper, VariedGame
from dynamics.wright_fisher import WrightFisher
from games.ddmGame import DDM, thresholds, total_thresh_count
from plot_thresholds import plot_contour_data_set
from games.example_games.hdb import HawkDoveBourgeois
import numpy as np
from math import floor, modf

import unittest

class TestCase(unittest.TestCase):
    def setUp(self):
        import logging
        logging.basicConfig(filename='debug.log', level=logging.DEBUG)

    def test_single_simulation(self):
        s = GameDynamicsWrapper(DDM, WrightFisher, game_kwargs=dict(d_i=2, c_min_max=[-10, 10], search_cost=215), dynamics_kwargs=dict(selection_strengthI=20, mu=0.001))
        output = s.simulate(num_gens=100, graph=False, return_labeled=False)
        data = np.array(output[1][0])
        frequencies = np.zeros(total_thresh_count ** 2)
        for period in data:  # Take average strategies
            frequencies += period / len(data)
        twoD_frequencies = [[] for _ in range(total_thresh_count)]
        for idx, freq in enumerate(frequencies):
            twoD_frequencies[floor(idx / total_thresh_count)].append(min(freq, 1))

        upperThresholds = [thresh + 1/2 for thresh in thresholds]

        ykey = 'Top Threshold'
        xkey = 'Bottom Threshold'
        plot_contour_data_set(twoD_frequencies, xkey, thresholds, ykey, upperThresholds,
                              "Equilibrium Proportion", "%s:(%.3f ... %.3f), %s:(%.3f ... %.3f) " %
                              (xkey, thresholds[0], thresholds[-1], ykey, thresholds[0], thresholds[-1]),
                              total_thresh_count ** 2, graph_options=dict(options=['area', 'smallFont'], shading='expandrb'))


    def test_many_simulation(self):  # Determines which equilibria result based upon several simulations, text output
        s = GameDynamicsWrapper(DDM, WrightFisher)
        #print(s.simulate_many(num_iterations=100, num_gens=100, graph=dict(options=['area', 'smallFont'])))

    def test_vary_one(self):  # Simulates while changing a single variable over time
        s = VariedGame(DDM, WrightFisher, dynamics_kwargs=dict(uniDist=True))
        #s.vary_param('v', (0, 5, 1), num_gens=500, num_iterations=5, graph=dict(options=['area']))

    def test_wireFrame(self):  # 3d graph of equilibrium found when varying two variables
        s = VariedGame(DDM, WrightFisher)
        #s.vary_2params('v', (0, 5, 1), 'c', (1, 5, 1), num_iterations=1, num_gens=200)

    def test_contour_graph(self):  # 2d contour color plot
        s = VariedGame(HawkDoveBourgeois, WrightFisher)
        #s.vary_2params('v', (0, 3, 1), 'c', (0, 2, 1), num_iterations=1, num_gens=500, burn=499, graph=dict(type='contour')) # , lineArray=[(0, 50, 0, 50)]

if __name__ == '__main__':
    unittest.main()
