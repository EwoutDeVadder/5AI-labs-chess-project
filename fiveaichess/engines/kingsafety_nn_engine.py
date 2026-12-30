from fiveaichess.agents.final_agent.kingsafety_nn_agent import KingSafetyNNAgent
from fiveaichess.utilities.kingsafety_utility import KingSafetyUtility
from fiveaichess.engines.uci_engine import UCIEngine

if __name__ == "__main__":
    # create your utility (the search needs one; the neural network does the evaluation)
    utility = KingSafetyUtility()
    # create your agent (loads the neural network checkpoint)
    agent = KingSafetyNNAgent(utility, 10.0)
    # create the engine
    engine = UCIEngine(agent)

    # run the engine (will loop until the game is done or exited)
    engine.run()
