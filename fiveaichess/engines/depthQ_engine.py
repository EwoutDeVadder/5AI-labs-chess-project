from fiveaichess.agents.depth_q.depthQ_agent import DepthQAgent
from fiveaichess.utilities.kingsafety_utility import KingSafetyUtility
from fiveaichess.engines.uci_engine import UCIEngine

if __name__ == "__main__":
    # create your utility
    utility = KingSafetyUtility()
    # create your agent (loads the learned Q-table: fiveaichess/agents/depth_q/depth_q_table.json)
    agent = DepthQAgent(utility, 10.0)
    # create the engine
    engine = UCIEngine(agent)

    # run the engine (will loop until the game is done or exited)
    engine.run()
