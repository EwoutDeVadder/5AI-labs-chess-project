from fiveaichess.agents.minimax.minimaxV2_agent import MinimaxAgent
from fiveaichess.utilities.positional_utility import PositionalUtility
from fiveaichess.engines.uci_engine import UCIEngine

if __name__ == "__main__":
    # create your utility
    utility = PositionalUtility()
    # create your agent
    agent = MinimaxAgent(utility, 5.0, depth=3)
    # create the engine
    engine = UCIEngine(agent)

    # run the engine (will loop until the game is done or exited)
    engine.run()
