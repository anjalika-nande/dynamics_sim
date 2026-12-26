A generic, extensible simulation library for evolutionary game theory simulations. 
DyPy provides [Moran](http://en.wikipedia.org/wiki/Moran_process), and 
[Wright-Fisher](http://en.wikipedia.org/wiki/Genetic_drift#Wright.E2.80.93Fisher_model) processes,
 as well as [Replicator Dynamics](http://en.wikipedia.org/wiki/Replicator_equation). DyPy makes it simple
to execute complex and robust simulations across a range of parameters and visualize the results with
different types of graphs.

See original documentation [here](http://ecbtln.github.io).

# Installation and Requirements #

Clone or download the package to your local machine. You can run the simulations in the repository rootpath or to run them globally you can add its location to your PYTHONPATH.

DyPy depends on [matplotlib](http://matplotlib.org) for graphing, and [numpy](http://www.numpy.org) and 
[joblib](https://pythonhosted.org/joblib/). To install these dependencies, make sure you are in the root 
directory of the repo and run the following command, which may require sudo.

```
$ pip install -r requirements.txt
```

# General pipeline #

The easiest way to get started with DyPy is to subclass the ```Game``` class and define the game of
 interest to be simulated by defining its payoff matrix appropriately (see Wiki for detailed description and example simulations). The user can also define a function that classifies equilibria as a function of the distribution of players playing each strategy.

Once the game class is defined, choose a dynamics process (Wright-Fisher, Moran or Replicator) and execute the desired simulation. Some options are:

- Simulate a given number of generations of one simulation, and graph the dynamics of each player's 
strategies over time
- Repeat a given simulation multiple times and return the frequency of each resulting equilibria.
- Vary one or more parameters associated with the dynamics or game constructors and graph the effect of this variation on the resulting equilibria, either in the form of 2D or 3D graphs.

The ```GameDynamicsWrapper``` and ```VariedGame``` classes take care of simplifying the simulation and graphing processes, and automatically parallelize the computations across all available cores.

## Choosing the selection strength

Both stochastic dynamics (Wright-Fisher, Moran) use the fitness `exp(selection_strengthI * payoff)`, and the
Replicator takes a discrete step proportional to `selection_strengthI * payoff`. The default (0.8) is therefore only
appropriate when payoffs are of order 1. With textbook-sized payoffs it makes selection effectively
winner-take-all (or, for the Replicator, a step so large that the trajectory overshoots), and the run
can end somewhere other than the equilibrium you expect. Example: Hawk-Dove with `v=30, c=100` has a mixed ESS at
a Hawk share of `v/c = 0.30`; with the default strength both Wright-Fisher and the Replicator end with no Hawks,
whereas `dynamics_kwargs={'selection_strengthI': 0.01}` gives 0.30 (and 0.60, 0.90 for `v=60, 90`). If a result
disagrees with the analysis, lower the selection strength (and raise the population size) before suspecting the game.

Other things worth knowing when comparing a simulation with theory:
* Strategies that go extinct cannot return unless `mu` (mutation) is positive.
* Finite-population payoffs use the frequency `n/N` and so include interaction with oneself.
* Without mutation, strategies that are payoff-identical against the current population drift neutrally.

## Tests
`pip install pytest` and run `python -m pytest tests` from this folder (about 20 seconds).
