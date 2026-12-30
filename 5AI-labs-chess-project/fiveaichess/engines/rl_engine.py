from fiveaichess.agents.rl_agent import RLAgent
from fiveaichess.utilities.nn_utility import NNUtility
from fiveaichess.engines.uci_engine import UCIEngine

if __name__ == "__main__":
    utility = NNUtility()
    agent = RLAgent(utility, 10.0)       # at most 3 s per move
    engine = UCIEngine(agent)
    engine.run()
