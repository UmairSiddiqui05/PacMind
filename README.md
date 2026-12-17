# PacMind: Pac-Man AI Agents

Classic AI algorithms implemented as agents for Pac-Man, built on the [UC Berkeley CS188 Pac-Man framework](http://ai.berkeley.edu). Covers search, adversarial games, reinforcement learning, probabilistic tracking and neural networks.

> The game engine, graphics and autograders are Berkeley's. The agent and algorithm implementations are mine.

| Module | What's implemented | Main files |
|---|---|---|
| [`search/`](search) | Depth-first, breadth-first, uniform-cost and A* graph search. A corners problem with an admissible, consistent heuristic, a food-search heuristic and a closest-dot agent | `search.py`, `searchAgents.py` |
| [`multiagent/`](multiagent) | A reflex agent, minimax, alpha-beta pruning and expectimax for Pac-Man vs. multiple ghosts, plus a hand-designed evaluation function | `multiAgents.py` |
| [`reinforcement/`](reinforcement) | Value iteration for MDPs, Q-learning with ε-greedy exploration, approximate Q-learning with feature extractors, and parameter analysis for Gridworld | `valueIterationAgents.py`, `qlearningAgents.py`, `analysis.py` |
| [`tracking/`](tracking) | Ghostbusters: Bayes net factor operations (join, eliminate), exact inference with HMM forward updates, and particle filtering to track invisible ghosts from noisy distance readings | `inference.py`, `factorOperations.py`, `bustersAgents.py` |
| [`neural-networks/`](neural-networks) | A perceptron, a nonlinear regression network and an MNIST digit classifier built in PyTorch | `models.py` |

## Run

Requires Python 3. Each module ships with Berkeley's autograder:

```bash
cd search
python pacman.py -l mediumMaze -p SearchAgent -a fn=astar,heuristic=manhattanHeuristic
python autograder.py

cd ../multiagent
python pacman.py -p AlphaBetaAgent -a depth=3 -l smallClassic

cd ../reinforcement
python gridworld.py -a q -k 100
python pacman.py -p PacmanQAgent -x 2000 -n 2010 -l smallGrid

cd ../tracking
python busters.py -p GreedyBustersAgent -l bigHunt

cd ../neural-networks
pip install torch numpy matplotlib
python autograder.py     # needs the CS188 data/ folder (not included, ~650 MB)
```

## Concepts

Graph search and heuristics · adversarial search and game trees · MDPs and Bellman updates · temporal-difference learning · Bayesian networks and variable elimination · hidden Markov models · particle filters · gradient descent and backpropagation
