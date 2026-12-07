from fiveaichess.agents.minimax.minimax_agent import MinimaxAgent
from fiveaichess.utilities.material_utility import MaterialUtility
from fiveaichess.engines.uci_engine import UCIEngine

if __name__ == "__main__":
    # create your utility
    utility = MaterialUtility()
    # create your agent
    agent = MinimaxAgent(utility, 5.0, depth=3)
    # create the engine
    engine = UCIEngine(agent)

    # run the engine (will loop until the game is done or exited)
    engine.run()
