from fiveaichess.agents.minimax_agent import MinimaxAgent
from fiveaichess.utilities.material_utility import MaterialUtility
from fiveaichess.engines.uci_engine import UCIEngine

if __name__ == "__main__":
    utility = MaterialUtility()
    # diepte 3 is al traag genoeg zonder snoeien (zie test_alphabeta.py)
    agent = MinimaxAgent(utility, 5.0, depth=3)
    engine = UCIEngine(agent)
    engine.run()
