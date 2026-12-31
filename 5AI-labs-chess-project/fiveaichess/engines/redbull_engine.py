from fiveaichess.agents.redbull_agent import RedBull
from fiveaichess.engines.uci_engine import UCIEngine
from fiveaichess.utilities.material_utility import MaterialUtility
from fiveaichess.utilities.redbull_utility import RedBullUtility

if __name__ == '__main__':
    agent = RedBull(RedBullUtility(), 5.0)
    engine = UCIEngine(agent)
    engine.run()
