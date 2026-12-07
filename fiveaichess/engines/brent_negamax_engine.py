from fiveaichess.agents.brent_staf.brent_negamax_agent import NegamaxAgent
from fiveaichess.utilities.brent_pesto_utility import pestoUtility
from fiveaichess.engines.uci_engine import UCIEngine

if __name__ == "__main__":
    # create your utility
    utility = pestoUtility()
    # create your agent (zelfde tijdslimiet als pesto_engine, voor een eerlijke vergelijking)
    agent = NegamaxAgent(utility, 20.0)
    # create the engine
    engine = UCIEngine(agent)

    # run the engine (will loop until the game is done or exited)
    engine.run()
