from fiveaichess.agents.redbull_agent import RedBull
from fiveaichess.engines.uci_engine import UCIEngine

if __name__ == '__main__':
    agent = RedBull(None, 5.0)
    engine = UCIEngine(agent)
    engine.run()
