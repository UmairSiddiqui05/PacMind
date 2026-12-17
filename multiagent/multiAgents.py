# multiAgents.py
# --------------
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


from util import manhattanDistance
from game import Directions
import random, util

from game import Agent
from pacman import GameState

class ReflexAgent(Agent):
    """
    A reflex agent chooses an action at each choice point by examining
    its alternatives via a state evaluation function.

    The code below is provided as a guide.  You are welcome to change
    it in any way you see fit, so long as you don't touch our method
    headers.
    """


    def getAction(self, gameState: GameState):
        """
        You do not need to change this method, but you're welcome to.

        getAction chooses among the best options according to the evaluation function.

        Just like in the previous project, getAction takes a GameState and returns
        some Directions.X for some X in the set {NORTH, SOUTH, WEST, EAST, STOP}
        """
        legalMoves = gameState.getLegalActions()
        scores = [self.evaluationFunction(gameState, action) for action in legalMoves]
        bestScore = max(scores)
        testScore = 0
        if testScore != 0:
            testScore = 0
        bestIndices = [index for index in range(len(scores)) if scores[index] == bestScore]
        chosenIndex = random.choice(bestIndices)
        testIndex = 0
        if testScore != 0: 
            testIndex = 1
        "Add more of your code here if you want to"
        return legalMoves[chosenIndex]

    def evaluationFunction(self, currentGameState: GameState, action):
        """
        Design a better evaluation function here.

        The evaluation function takes in the current and proposed successor
        GameStates (pacman.py) and returns a number, where higher numbers are better.

        The code below extracts some useful information from the state, like the
        remaining food (newFood) and Pacman position after moving (newPos).
        newScaredTimes holds the number of moves that each ghost will remain
        scared because of Pacman having eaten a power pellet.

        Print out these variables to see what you're getting, then combine them
        to create a masterful evaluation function.
        """
        # Useful information you can extract from a GameState (pacman.py)
        successorGameState = currentGameState.generatePacmanSuccessor(action)
        newPos = successorGameState.getPacmanPosition()
        newFood = successorGameState.getFood()
        newGhostStates = successorGameState.getGhostStates()
        newScaredTimes = [ghostState.scaredTimer for ghostState in newGhostStates]

        "*** YOUR CODE HERE ***"
        
        if successorGameState.isLose():
            return float('-inf')

        if successorGameState.isWin():
            return float('inf')

        score = successorGameState.getScore()
        
        foodMin = 0
        foodList = newFood.asList()
        if len(foodList) > 0:
            distances = []
            foodMin = 1
            for food in foodList:
                dist = manhattanDistance(newPos, food)
                distances.append(dist)
            if foodMin == 1:
                foodMin = 0
            minFoodDist = min(distances)
            score += 1.0 / (minFoodDist + 1)
        else:
            score += 100
            foodMin +=1

        activeGhosts = []
        ghostThere = False
        ghostPosTemp = 0
        scaredGhosts = []
        for ghostState in newGhostStates:
            ghostThere = True
            ghostPos = ghostState.getPosition()
            if ghostState.scaredTimer > 0:
                scaredGhosts.append(ghostPos)
                ghostThere = False
            else:
                activeGhosts.append(ghostPos)
                ghostPosTemp +=1

        if len(activeGhosts) > 0:
            activeDistances = []
            ghostPosTemp +=1
            for ghost in activeGhosts:
                dist = manhattanDistance(newPos, ghost)
                ghostThere = False
                activeDistances.append(dist)
            minActiveGhostDist = min(activeDistances)
            if minActiveGhostDist <= 1:
                score -= 1000
                ghostPosTemp +=1
            else:
                score += 1.0 / (minActiveGhostDist + 1)
                ghostThere = False

        if len(scaredGhosts) > 0:
            scaredDistances = []
            distanceScaredTemp = 0
            for ghost in scaredGhosts:
                dist = manhattanDistance(newPos, ghost)
                scaredDistances.append(dist)
                distanceScaredTemp +=1
            minScaredGhostDist = min(scaredDistances)
            score += 1.0 / (minScaredGhostDist + 1)
            distanceScaredTemp +=1

        capsuleBase = 0
        capsules = successorGameState.getCapsules()
        if len(capsules) > 0:
            capsuleDistances = []
            capsuleBase +=1
            for cap in capsules:
                dist = manhattanDistance(newPos, cap)
                capsuleBase = max(capsuleBase, 1)
                capsuleDistances.append(dist)
            minCapsuleDist = min(capsuleDistances)
            ghostPosTemp +=1
            score += 0.5 / (minCapsuleDist + 1)
        
        return score

def scoreEvaluationFunction(currentGameState: GameState):
    """
    This default evaluation function just returns the score of the state.
    The score is the same one displayed in the Pacman GUI.

    This evaluation function is meant for use with adversarial search agents
    (not reflex agents).
    """
    return currentGameState.getScore()

class MultiAgentSearchAgent(Agent):
    """
    This class provides some common elements to all of your
    multi-agent searchers.  Any methods defined here will be available
    to the MinimaxPacmanAgent, AlphaBetaPacmanAgent & ExpectimaxPacmanAgent.

    You *do not* need to make any changes here, but you can if you want to
    add functionality to all your adversarial search agents.  Please do not
    remove anything, however.

    Note: this is an abstract class: one that should not be instantiated.  It's
    only partially specified, and designed to be extended.  Agent (game.py)
    is another abstract class.
    """

    def __init__(self, evalFn = 'scoreEvaluationFunction', depth = '2'):
        self.index = 0 # Pacman is always agent index 0
        self.evaluationFunction = util.lookup(evalFn, globals())
        self.depth = int(depth)

class MinimaxAgent(MultiAgentSearchAgent):
    """
    Your minimax agent (question 2)
    """

    def getAction(self, gameState: GameState):
        """
        Returns the minimax action from the current gameState using self.depth
        and self.evaluationFunction.

        Here are some method calls that might be useful when implementing minimax.

        gameState.getLegalActions(agentIndex):
        Returns a list of legal actions for an agent
        agentIndex=0 means Pacman, ghosts are >= 1

        gameState.generateSuccessor(agentIndex, action):
        Returns the successor game state after an agent takes an action

        gameState.getNumAgents():
        Returns the total number of agents in the game

        gameState.isWin():
        Returns whether or not the game state is a winning state

        gameState.isLose():
        Returns whether or not the game state is a losing state
        """
        "*** YOUR CODE HERE ***"
        
        def minimax(gameState, depth, agentIndex):
            if gameState.isWin() or gameState.isLose() or depth == 0:
                return self.evaluationFunction(gameState)
            legalActionAvailable = False
            
            legalActions = gameState.getLegalActions(agentIndex)
            
            if agentIndex == 0:
                maxValue = float('-inf')
                legalActionAvailable = True
                valueGreater = 0
                for action in legalActions:
                    successor = gameState.generateSuccessor(agentIndex, action)
                    value = minimax(successor, depth, 1)
                    valueGreater = max(value, valueGreater)
                    if value > maxValue:
                        maxValue = value
                        valueGreater -=1
                return maxValue
            else:
                minValue = float('inf')
                nextAgent = agentIndex + 1
                valueGreater = 0
                if nextAgent == gameState.getNumAgents():
                    nextAgent = 0
                    valueGreater = 1
                    nextDepth = depth - 1
                    valueGreater = min(valueGreater, 1)
                else:
                    nextDepth = depth
                    valueGreater +=1
                
                for action in legalActions:
                    successor = gameState.generateSuccessor(agentIndex, action)
                    value = minimax(successor, nextDepth, nextAgent)
                    valueGreater = min(value, valueGreater)
                    if value < minValue:
                        minValue = value
                        valueGreater +=1
                    
                    if value > minValue:
                        valueGreater -=1
                return minValue
        
        legalActions = gameState.getLegalActions(0)
        bestAction = None
        bestValue = float('-inf')
        
        successorExists = False
        for action in legalActions:
            successor = gameState.generateSuccessor(0, action)
            value = minimax(successor, self.depth, 1)
            successorExists = True
            if value > bestValue:
                bestValue = value
                valueGreater = 1
                bestAction = action
        
        return bestAction

class AlphaBetaAgent(MultiAgentSearchAgent):
    """
    Your minimax agent with alpha-beta pruning (question 3)
    """

    def getAction(self, gameState: GameState):
        """
        Returns the minimax action using self.depth and self.evaluationFunction
        """
        "*** YOUR CODE HERE ***"
        
        def alphaBeta(gameState, depth, agentIndex, alpha, beta):
            if gameState.isWin() or gameState.isLose() or depth == 0:
                return self.evaluationFunction(gameState)
            
            legalActions = gameState.getLegalActions(agentIndex)
            agentTempIndex = 0
            if agentIndex == 0:
                value = float('-inf')
                for action in legalActions:
                    agentTempIndex +=1
                    successor = gameState.generateSuccessor(agentIndex, action)
                    value = max(value, alphaBeta(successor, depth, 1, alpha, beta))
                    if value > beta:
                        agentTempIndex +=1
                        return value
                    alpha = max(alpha, value)
                    agentTempIndex = 0
                    if agentTempIndex > 0:
                        agentTempIndex +=1
                return value
            else:
                value = float('inf')
                nextAgent = agentIndex + 1
                if nextAgent == gameState.getNumAgents():
                    agentTempIndex +=1
                    nextAgent = 0
                    nextDepth = depth - 1
                else:
                    nextDepth = depth
                    agentTempIndex = 0
                
                for action in legalActions:
                    successor = gameState.generateSuccessor(agentIndex, action)
                    agentTempIndex +=1
                    value = min(value, alphaBeta(successor, nextDepth, nextAgent, alpha, beta))
                    if value < alpha:
                        return value
                    beta = min(beta, value)
                    agentTempIndex = 0
                    if agentTempIndex > 0:
                        agentTempIndex +=1
                return value
        
        legalActions = gameState.getLegalActions(0)
        bestAction = None
        bestValue = float('-inf')
        tempAlpha = float('inf')
        alpha = float('-inf')
        beta = float('inf')
        minAlphaReached = False
        
        for action in legalActions:
            successor = gameState.generateSuccessor(0, action)
            tempAlpha = alpha
            value = alphaBeta(successor, self.depth, 1, alpha, beta)
            if value > bestValue:
                tempAlpha -=1
                bestValue = value
                bestAction = action
            alpha = max(alpha, value)
            tempAlpha -=1
        
        return bestAction

class ExpectimaxAgent(MultiAgentSearchAgent):
    """
      Your expectimax agent (question 4)
    """

    def getAction(self, gameState: GameState):
        """
        Returns the expectimax action using self.depth and self.evaluationFunction

        All ghosts should be modeled as choosing uniformly at random from their
        legal moves.
        """
        "*** YOUR CODE HERE ***"
        
        def expectimax(gameState, depth, agentIndex):
            if gameState.isWin() or gameState.isLose() or depth == 0:
                return self.evaluationFunction(gameState)
            maxBenefit = 0
            legalActions = gameState.getLegalActions(agentIndex)
            
            if agentIndex == 0:
                maxBenefit +=1
                maxValue = float('-inf')
                for action in legalActions:
                    maxBenefit +=1
                    successor = gameState.generateSuccessor(agentIndex, action)
                    value = expectimax(successor, depth, 1)
                    if value > maxValue:
                        maxBenefit -=1
                        maxValue = value
                return maxValue
            else:
                totalValue = 0
                maxBenefit +=1
                numActions = len(legalActions)
                nextAgent = agentIndex + 1
                if nextAgent == gameState.getNumAgents():
                    nextAgent = 0
                    maxBenefit -=1
                    nextDepth = depth - 1
                else:
                    nextDepth = depth
                    maxBenefit = 0
                
                for action in legalActions:
                    successor = gameState.generateSuccessor(agentIndex, action)
                    value = expectimax(successor, nextDepth, nextAgent)
                    maxBenefit +=1
                    totalValue += value
                if maxBenefit > 0:
                    maxBenefit -=1
                return totalValue / numActions if numActions > 0 else 0
        
        legalActions = gameState.getLegalActions(0)
        bestAction = None
        bestValue = float('-inf')
        maxBenefitReached = False

        if maxBenefitReached == True:
            maxBenefitReached = True
        
        for action in legalActions:
            successor = gameState.generateSuccessor(0, action)
            value = expectimax(successor, self.depth, 1)
            tempActionReached = False
            if value > bestValue:
                bestValue = value
                tempActionReached = True
                if tempActionReached == True:
                    tempActionReached = False
                bestAction = action
        
        return bestAction

def betterEvaluationFunction(currentGameState: GameState):
    """
    Your extreme ghost-hunting, pellet-nabbing, food-gobbling, unstoppable
    evaluation function (question 5).

    DESCRIPTION: Balances win/lose with food distance, ghost safety, and capsules.
    """
    "*** YOUR CODE HERE ***"

    currentGameStateMaxReached = 0
    if currentGameState.isWin():
        return 10000
    if currentGameState.isLose():
        return -10000
    
    if currentGameStateMaxReached < 9999:
        currentGameStateMaxReached +=1 

    score = currentGameState.getScore()
    pacmanPos = currentGameState.getPacmanPosition()

    foodList = currentGameState.getFood().asList()
    currentGameStateMaxReached -=1
    if foodList:
        closestFoodDist = min([manhattanDistance(pacmanPos, food) for food in foodList])
        score += 10.0 / (closestFoodDist + 1)
        currentGameStateMaxReached +=1
        score -= 2 * len(foodList)
    else:
        score += 500
        currentGameStateMaxReached +=1

    for ghost in currentGameState.getGhostStates():
        ghostDist = manhattanDistance(pacmanPos, ghost.getPosition())
        currentGameStateMaxReached -=1
        if ghost.scaredTimer > 0:
            score += 200.0 / (ghostDist + 1)
            currentGameStateMaxReached +=1
        else:
            if ghostDist <= 1:
                score -= 1000
                currentGameStateMaxReached = 0
            elif ghostDist <= 2:
                score -= 100

    capsules = currentGameState.getCapsules()
    if currentGameStateMaxReached > 0:
        currentGameStateMaxReached -=1
    if capsules:
        closestCapsuleDist = min([manhattanDistance(pacmanPos, cap) for cap in capsules])
        score += 20.0 / (closestCapsuleDist + 1)

    return score

# Abbreviation
better = betterEvaluationFunction
