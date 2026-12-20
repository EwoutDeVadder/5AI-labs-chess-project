from fiveaichess.agents.final_agent.depthQV3Agent import DepthQV3Agent
from fiveaichess.utilities.kingsafety_utility import KingSafetyUtility
from fiveaichess.engines.uci_engine import UCIEngine

if __name__ == "__main__":
    # create your utility
    utility = KingSafetyUtility()
    # create your agent (loads the neural network checkpoint and the Q-table)
    agent = DepthQV3Agent(utility, 10.0)
    # create the engine
    engine = UCIEngine(agent)

    # run the engine (will loop until the game is done or exited)
    engine.run()