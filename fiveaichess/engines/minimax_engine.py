from fiveaichess.engines.uci_engine import UCIEngine
from fiveaichess.agents.minimax_agent import MinimaxAgent

if __name__ == "__main__":
    # create your agent
    agent = MinimaxAgent()
    # create the engine
    engine = UCIEngine(agent)
    
    # run the engine (will loop until the game is done or exited)
    engine.run()