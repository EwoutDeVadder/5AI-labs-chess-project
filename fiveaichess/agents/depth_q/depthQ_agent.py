from pathlib import Path

import time

from chess import Board, Move

from fiveaichess.agents.kingsafety.kingsafetyV2_agent import KingsafetyAgent, SearchTimeout
from fiveaichess.agents.depth_q.Willem_depth_Qagent import QAgent
from fiveaichess.utilities.utility import Utility

MAX_DEPTH = 4 # the Q-learner decides after depth 1..MAX_DEPTH-1
Q_TABLE_PATH = Path(__file__).with_name("depth_q_table.json")


def compare_score(previous_score: int | None, score: int) -> int:
    """How much the score changed since the previous depth: 0 (< 30 cp), 1 (< 100 cp), 2 (more).
    A score that jumps means the position is tactical: searching deeper may change the move."""
    if previous_score is None:
        return 0
    diff = abs(score - previous_score)
    if diff < 30:
        return 0
    if diff < 100:
        return 1
    return 2


def depth_state(depth: int, stable: int, comp: int) -> tuple:
    return (depth, min(stable, 2), comp)


class DepthQAgent(KingsafetyAgent):

    name = "King Safety DepthQ"
    author = "Ewout De Vadder, William Villey"

    def __init__(self, utility: Utility, time_limit_move: float, q_agent: QAgent | None = None,
                 q_table_path: Path = Q_TABLE_PATH):
        super().__init__(utility, time_limit_move)
        if q_agent is None:
            q_agent = QAgent(epsilon=0.0)      # playing: no exploration, always the best action
            if Path(q_table_path).exists():
                q_agent.load(q_table_path)
        self.q_agent = q_agent

    def calculate_move(self, board: Board, constraints: dict[str, int] | None = None) -> Move:
        constraints = constraints or {}
        budget = self.time_budget(board, constraints)  # still a hard limit, for safety
        start = time.time()
        self.deadline = start + budget
        self.nodes = 0

        n_moves = board.legal_moves.count()
        best_move = next(iter(board.legal_moves))
        if n_moves == 1:
            return best_move                             # nothing to think about

        max_depth = max(1, constraints.get('depth', 64))
        previous, stable, previous_score = None, 0, None

        for depth in range(1, max_depth + 1):
            try:
                move = self.search_root(board.copy(), depth, best_move)
            except SearchTimeout:
                break                                    # out of time: keep the previous depth
            stable = stable + 1 if move == previous else 0
            previous = best_move = move
            comp = compare_score(previous_score, self.last_score)
            previous_score = self.last_score

            if depth < MAX_DEPTH:
                # depths the Q-table was trained for: the Q-learner decides
                if self.q_agent.policy(depth_state(depth, stable, comp)) == "EXIT":
                    break
            elif time.time() - start > budget / 2:
                # deeper than trained: same rule as King Safety V2 (the next depth won't finish)
                break
        return best_move
