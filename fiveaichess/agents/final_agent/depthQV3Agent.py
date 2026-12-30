"""
Experiment (not used in the final agent): King Safety NN + a Q-learner that chooses the search depth.

- Everything of King Safety NN (search, neural network, endgame rules).
- After depth 1..MAX_DEPTH-1 the Q-learner decides whether to stop or search deeper.
  The matches showed this is weaker than the time rule of King Safety NN (see the report, Part IV).

This is exactly the agent "depthq_v2" of the matches (scripts/match.py).
"""

import time
from pathlib import Path

from chess import Board, Move

from fiveaichess.agents.kingsafety.kingsafetyV2_agent import SearchTimeout
from fiveaichess.agents.depth_q.Willem_depth_Qagent import QAgent
from fiveaichess.agents.final_agent.kingsafety_nn_agent import KingSafetyNNAgent, CHECKPOINT_PATH
from fiveaichess.utilities.utility import Utility

MAX_DEPTH = 10        # the Q-learner decides after depth 1..MAX_DEPTH-1 (value used in match 6)

_HERE = Path(__file__).resolve().parent
# A Q-table trained with this evaluation is preferred; otherwise fall back to the old one.
Q_TABLE_PATH_V3 = _HERE / "depth_q_table_v3.json"
Q_TABLE_PATH = Q_TABLE_PATH_V3 if Q_TABLE_PATH_V3.exists() else _HERE.parent / "depth_q" / "depth_q_table.json"


def compare_score(previous_score: int | None, score: int) -> int:
    """How much the score changed since the previous depth: 0 (< 30 cp), 1 (< 100 cp), 2 (more)."""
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


class DepthQV3Agent(KingSafetyNNAgent):

    name = "King Safety NN + DepthQ (experiment)"
    author = "Ewout De Vadder, William Villey"

    def __init__(self, utility: Utility, time_limit_move: float, q_agent: QAgent | None = None,
                 q_table_path: Path = Q_TABLE_PATH, depth: int = 3,
                 use_hanging_check: bool = True, checkpoint=CHECKPOINT_PATH):
        super().__init__(utility, time_limit_move, depth, use_hanging_check, checkpoint)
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

        best_move = next(iter(board.legal_moves))
        if board.legal_moves.count() == 1:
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
                # the Q-learner decides
                if self.q_agent.policy(depth_state(depth, stable, comp)) == "EXIT":
                    break
            elif time.time() - start > budget / 2:
                break                                    # the next depth won't finish
        return best_move
