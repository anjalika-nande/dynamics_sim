import math
from games.game import SymmetricNPlayerGame

thresh_count = 9
total_thresh_count = thresh_count + 1
thresholds = [round(tau / (2 * thresh_count), 2) for tau in range(total_thresh_count)]
integral_boxes = 5

# TODO think about adding reinforcement learning in - see MH Rock paper scissors online (see Ido al roth Learning in experimental games paper)
# TODO change prior belief to not be 1/2? Might need asym thresholds then (and priors evolving over time as well?)
# TODO add "mistakes" when doing CWOL or DWOL

class DDM(SymmetricNPlayerGame):
    """ A class used to represent the CWOL game with continuous information.
    Evolutionary simulations are run for a SINGLE value from defect
    """
    DEFAULT_PARAMS = dict(d_i=1, punish_defect=2, c_min_max=[-1, 1], no_look_reward=1, var=1, search_cost=1)
    PLAYER_LABELS = ['Agent']
    STRATEGY_LABELS = []
    for tau_lower in thresholds:
        tau_lower = -tau_lower
        for tau_upper in thresholds:
            STRATEGY_LABELS.append('Thresholds: ' + str(round(tau_lower + 1/2, 2)) +
                                   ', ' + str(round(tau_upper + 1/2, 2)))

    '''
    TODO Add subjective utility extension through redefining the strategy space as the values of subjective utilities 
    then taking the optimal action given the SU
    '''

    def __init__(self, d_i, punish_defect, c_min_max, var, search_cost, no_look_reward, equilibrium_tolerance=0.2):
        self.defect_util = d_i - punish_defect

        self.c_min_max = c_min_max
        self.expected_c = (self.c_min_max[0] + self.c_min_max[1]) / 2
        self.c_dist = [count * (self.c_min_max[1] - self.c_min_max[0]) / (integral_boxes - 1) + self.c_min_max[0] for count in
                       range(integral_boxes)]
        self.no_look_reward = no_look_reward

        self.var = var
        self.search_cost = search_cost

        tau_list = []  # Note that thresholds are relative to 1/2, i.e., a threshold of -0.3 actually is a threshold of 0.2
        for tau_lower in thresholds:
            tau_lower = -tau_lower
            for tau_upper in thresholds:
                tau_list.append(self.u_thresh(tau_lower, tau_upper))

        payoff_matrix_1 = tau_list

        payoff_matrix = [[payoff for _ in range(total_thresh_count ** 2)] for payoff in payoff_matrix_1]

        super(DDM, self).__init__(payoff_matrix=payoff_matrix, n=1, equilibrium_tolerance=equilibrium_tolerance)

    def u_thresh(self, tau_lower, tau_upper):
        total_utility = 0

        for c in self.c_dist:
            total_utility += self.u_fixed_state(tau_lower, tau_upper, c) / len(self.c_dist)

        return total_utility

    def u_forced_wait(self, tau_lower, tau_upper, length):
        pass

    def u_fixed_state(self, tau_lower, tau_upper, c):
        if tau_lower == 0 and tau_upper == 0:  # Requires either CWOL or DWOL
            return -1000
        elif tau_lower == 0:  # CWOL
            return c + self.no_look_reward
        elif tau_upper == 0:  # DWOL
            return self.defect_util

        # If not using WOL, then compute payoffs based on DDM
        alpha = 2 * (self.defect_util - c) / (self.var ** 2)
        if alpha == 0:
            p_defect = tau_upper / (-tau_lower + tau_upper)
            exp_stopping = tau_lower * tau_upper
        else:
            p_defect = (1 - math.e ** (alpha * - tau_lower)) / (math.e ** (-alpha * tau_upper) - math.e ** (alpha * - tau_lower))

            stopping_numerator = tau_upper * (1 - math.e ** (alpha * -tau_lower)) - tau_lower * (1 - math.e ** (- alpha * tau_upper))
            stopping_denominator = (self.defect_util - c) * (math.e ** (- alpha * tau_upper) - math.e ** (alpha * -tau_lower))
            exp_stopping = stopping_numerator / stopping_denominator

        utility = (1 - p_defect) * c + p_defect * self.defect_util - exp_stopping * self.search_cost

        return utility
