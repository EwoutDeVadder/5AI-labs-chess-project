from fiveaichess.agents.kingsafety.kingsafetyV2_agent import KingsafetyAgent
from fiveaichess.utilities.kingsafety_utility import KingSafetyUtility
from fiveaichess.engines.uci_engine import UCIEngine

if __name__ == "__main__":
    # create your utility
    utility = KingSafetyUtility()
    # create your agent
    agent = KingsafetyAgent(utility, 5.0, depth=3)
    # create the engine
    engine = UCIEngine(agent)

    # run the engine (will loop until the game is done or exited)
    engine.run()

