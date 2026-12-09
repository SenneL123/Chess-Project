from fiveaichess.agents.minimax_agent import MinimaxAgent
from fiveaichess.utilities.neural_network_utility import NeuralNetworkUtility
from fiveaichess.engines.uci_engine import UCIEngine

if __name__ == "__main__":
    utility = NeuralNetworkUtility()
    agent = MinimaxAgent(utility, 5.0, depth=3)
    engine = UCIEngine(agent)
    engine.run()