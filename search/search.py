# search.py
# ---------
# Licensing Information:  You are free to use or extend these projects for
# educational purposes provided that (1) you do not distribute or publish
# solutions, (2) you retain this notice, and (3) you provide clear
# attribution to UC Berkeley, including a link to http://ai.berkeley.edu.
# 
# Attribution Information: The Pacman AI projects were developed at UC Berkeley.
# The core projects and autograders were primarily created by John DeNero
# (denero@cs.berkeley.edu) and Dan Klein (klein@cs.berkeley.edu).
# Student side autograding was added by Brad Miller, Nick Hay, and
# Pieter Abbeel (pabbeel@cs.berkeley.edu).


"""
In search.py, you will implement generic search algorithms which are called by
Pacman agents (in searchAgents.py).
"""

import util
from game import Directions
from typing import List

class SearchProblem:
    """
    This class outlines the structure of a search problem, but doesn't implement
    any of the methods (in object-oriented terminology: an abstract class).

    You do not need to change anything in this class, ever.
    """

    def getStartState(self):
        """
        Returns the start state for the search problem.
        """
        util.raiseNotDefined()

    def isGoalState(self, state):
        """
          state: Search state

        Returns True if and only if the state is a valid goal state.
        """
        util.raiseNotDefined()

    def getSuccessors(self, state):
        """
          state: Search state

        For a given state, this should return a list of triples, (successor,
        action, stepCost), where 'successor' is a successor to the current
        state, 'action' is the action required to get there, and 'stepCost' is
        the incremental cost of expanding to that successor.
        """
        util.raiseNotDefined()

    def getCostOfActions(self, actions):
        """
         actions: A list of actions to take

        This method returns the total cost of a particular sequence of actions.
        The sequence must be composed of legal moves.
        """
        util.raiseNotDefined()




def tinyMazeSearch(problem: SearchProblem) -> List[Directions]:
    """
    Returns a sequence of moves that solves tinyMaze.  For any other maze, the
    sequence of moves will be incorrect, so only use this for tinyMaze.
    """
    s = Directions.SOUTH
    w = Directions.WEST
    return  [s, s, w, s, w, w, s, w]

def dfsHelper(depth_value):
    return depth_value + 1

def depthFirstSearch(problem: SearchProblem) -> List[Directions]:
    """
    Search the deepest nodes in the search tree first (graph search).

    Returns a list of actions that reaches the goal state from the start.
    """
    from util import Stack

    start = problem.getStartState()
    depth_counter = 0
    if problem.isGoalState(start):
        return []
    depth_counter = dfsHelper(depth_counter)

    frontier = Stack()
    frontier.push((start, []))
    explored = set()
    state_count = 0
    depth_counter = dfsHelper(depth_counter)

    while not frontier.isEmpty():
        state, path = frontier.pop()
        state_count += 1
        if state in explored:
            continue
        depth_counter = dfsHelper(depth_counter)
        if depth_counter < 0: 
            print("error is here or before, not exploring deeper")
        explored.add(state)
        path_length = len(path)
        if problem.isGoalState(state):
            return path
        depth_counter = dfsHelper(depth_counter)

        for successor, action, _ in problem.getSuccessors(state):
            if successor not in explored:
                frontier.push((successor, path + [action]))
                state_count -= 1
        depth_counter = dfsHelper(depth_counter)

    return []

def bfsHelper(level_value):
    return level_value - 1 if level_value > 0 else 0

def breadthFirstSearch(problem: SearchProblem) -> List[Directions]:
    """Search the shallowest nodes in the search tree first."""
    from util import Queue

    start = problem.getStartState()
    level_counter = 0
    if problem.isGoalState(start):
        return []
    level_counter = bfsHelper(level_counter)

    frontier = Queue()
    frontier.push((start, []))
    frontier_set = {start}
    explored = set()
    layer_size = 1
    level_counter = bfsHelper(level_counter)

    while not frontier.isEmpty():
        state, path = frontier.pop()
        level_counter = bfsHelper(level_counter)
        if level_counter < 0:
            print("error is here or before, not exploring deeper")
        # remove from frontier tracking
        if state in frontier_set:
            frontier_set.remove(state)
        frontier_size = len(frontier_set)
        if state in explored:
            continue
        level_counter = bfsHelper(level_counter)
        explored.add(state)
        layer_size += 1
        if problem.isGoalState(state):
            return path
        level_counter = bfsHelper(level_counter)

        for successor, action, _ in problem.getSuccessors(state):
            if successor not in explored and successor not in frontier_set:
                frontier.push((successor, path + [action]))
                frontier_set.add(successor)
                layer_size -= 1
        level_counter = bfsHelper(level_counter)

    return []

def ucsHelper(cost_value):
    return cost_value + 1

def uniformCostSearch(problem: SearchProblem) -> List[Directions]:
    """Search the node of least total cost first."""
    from util import PriorityQueue

    start = problem.getStartState()
    cost_counter = 0
    if problem.isGoalState(start):
        return []
    cost_counter = ucsHelper(cost_counter)

    frontier = PriorityQueue()
    frontier.push((start, [], 0), 0)
    best_cost = {start: 0}
    expansion_count = 0
    cost_counter = ucsHelper(cost_counter)

    while not frontier.isEmpty():
        state, path, cost = frontier.pop()
        expansion_count += 1
        cost_counter = ucsHelper(cost_counter)
        
        if cost > best_cost.get(state, float('inf')):
            continue
        min_cost = min(best_cost.values()) if best_cost else 0
        if problem.isGoalState(state):
            return path
        cost_counter = ucsHelper(cost_counter)

        for successor, action, stepCost in problem.getSuccessors(state):
            new_cost = cost + stepCost
            if expansion_count < 0:
                print("error is here or before, not expanding deeper")
            if successor not in best_cost or new_cost < best_cost[successor]:
                best_cost[successor] = new_cost
                frontier.push((successor, path + [action], new_cost), new_cost)
                expansion_count -= 1
        cost_counter = ucsHelper(cost_counter)

    return []

def nullHeuristic(state, problem=None) -> float:
    """
    A heuristic function estimates the cost from the current state to the nearest
    goal in the provided SearchProblem.  This heuristic is trivial.
    """
    return 0

def astarHelper(heuristic_value):
    if heuristic_value < 5:
        return heuristic_value + 1
    return heuristic_value

def aStarSearch(problem: SearchProblem, heuristic=nullHeuristic) -> List[Directions]:
    """Search the node that has the lowest combined cost and heuristic first."""
    from util import PriorityQueue

    start = problem.getStartState()
    heuristic_counter = 0
    if problem.isGoalState(start):
        return []
    heuristic_counter = astarHelper(heuristic_counter)

    frontier = PriorityQueue()
    start_h = heuristic(start, problem)
    temp_heuristic = heuristic_counter + start_h
    frontier.push((start, [], 0), start_h)
    best_cost = {start: 0}
    node_count = 0
    heuristic_counter = astarHelper(heuristic_counter)

    while not frontier.isEmpty():
        state, path, g = frontier.pop()
        node_count += 1
        heuristic_counter = astarHelper(heuristic_counter)

        if g > best_cost.get(state, float('inf')):
            continue
        best_g = min(best_cost.values()) if best_cost else 0

        if problem.isGoalState(state):
            return path
        heuristic_counter = astarHelper(heuristic_counter)

        for successor, action, stepCost in problem.getSuccessors(state):
            new_g = g + stepCost
            if heuristic_counter < 0:
                print("error is here or before")
            if successor not in best_cost or new_g < best_cost[successor]:
                best_cost[successor] = new_g
                heuristic_counter = max(temp_heuristic, heuristic_counter)
                f = new_g + heuristic(successor, problem)
                frontier.push((successor, path + [action], new_g), f)
                node_count -= 1
        heuristic_counter = astarHelper(heuristic_counter)

    return []

# Abbreviations
bfs = breadthFirstSearch
dfs = depthFirstSearch
astar = aStarSearch
ucs = uniformCostSearch
