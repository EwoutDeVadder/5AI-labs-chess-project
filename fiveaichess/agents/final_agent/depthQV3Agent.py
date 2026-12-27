"""
DepthQ V3 agent = King Safety V2 search + Q-learner depth control + neural-network evaluation.

- Search (alpha-beta, iterative deepening, time budget, SearchTimeout): King Safety V2.
- Leaf evaluation: the trained NeuralNetworkClassificationModel (+ hanging-piece correction).
- After depth 1..MAX_DEPTH-1 the Q-learner decides whether to stop or search deeper.

Location: project/fiveaichess/agents/depth_q/depthQV3_agent.py
Needs:    eval_DLagent.py in fiveaichess/agents/kingsafety/
"""

import math
import time
from pathlib import Path

import chess
import numpy as np
import torch
from chess import Board, Move

from fiveaichess.agents.kingsafety.kingsafetyV2_agent import KingsafetyAgent, SearchTimeout, hanging_piece_value
from fiveaichess.agents.eval_DL.eval_DLagent import NeuralNetworkClassificationModel, encode
from fiveaichess.agents.depth_q.Willem_depth_Qagent import QAgent
from fiveaichess.utilities.utility import Utility
from fiveaichess.agents.final_agent.depthQV3_endgame_Agent import mop_up_value

PAD = 12 * 64
MAX_DEPTH = 10        # the Q-learner decides after depth 1..MAX_DEPTH-1
NN_CLAMP = 3000       # network scores can never look like a mate score
LOGIT_TO_CP = 400

_HERE = Path(__file__).resolve().parent
PROJECT_ROOT = _HERE.parents[2]   # depth_q -> agents -> fiveaichess -> project
CHECKPOINT_PATH = (PROJECT_ROOT / "data" / "DL_trainingdata" / "10M_set" / "checkpoints" / "NeuralNetworkClassificationModel_leader")
# A Q-table trained with this evaluation is preferred; otherwise fall back to the old one.
Q_TABLE_PATH_V3 = _HERE / "depth_q_table_v3.json"
Q_TABLE_PATH = Q_TABLE_PATH_V3 if Q_TABLE_PATH_V3.exists() else _HERE.parent / "depth_q" / "depth_q_table.json"


class NeuralEvaluator:
    """Loads the checkpoint and scores single positions (CPU, batch size 1)."""

    def __init__(self, checkpoint=CHECKPOINT_PATH, cache_size: int = 500_000):
        torch.set_num_threads(1)
        self.model = NeuralNetworkClassificationModel()
        self.model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        self.model.eval()
        self.cache = {}
        self.cache_size = cache_size
        self.buffer = np.zeros(PAD + 1, np.float32)  # extra slot absorbs the PAD index

    @torch.no_grad()
    def score_white(self, board: Board) -> int:
        """Centipawn-like score from white's point of view."""
        key = board._transposition_key()
        cached = self.cache.get(key)
        if cached is not None:
            return cached

        self.buffer[:] = 0.0
        self.buffer[encode(board)] = 1.0              # encode() mirrors for black to move
        x = torch.from_numpy(self.buffer[:PAD]).unsqueeze(0)
        logit = self.model(x).item()                  # side-to-move point of view

        cp = int(max(-NN_CLAMP, min(NN_CLAMP, logit * LOGIT_TO_CP)))
        if board.turn == chess.BLACK:
            cp = -cp                                  # back to white's point of view

        if len(self.cache) >= self.cache_size:
            self.cache.clear()
        self.cache[key] = cp
        return cp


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


class DepthQV3Agent(KingsafetyAgent):

    name = "King Safety DepthQ V2"
    author = "Ewout De Vadder, William Villey"

    def __init__(self, utility: Utility, time_limit_move: float, q_agent: QAgent | None = None,
                 q_table_path: Path = Q_TABLE_PATH, depth: int = 3,
                 use_hanging_check: bool = True, checkpoint=CHECKPOINT_PATH):
        super().__init__(utility, time_limit_move, depth, use_hanging_check)
        self.evaluator = NeuralEvaluator(checkpoint)
        if q_agent is None:
            q_agent = QAgent(epsilon=0.0)      # playing: no exploration, always the best action
            if Path(q_table_path).exists():
                q_agent.load(q_table_path)
        self.q_agent = q_agent

    # For endame purposes
    def minimax(self, board: Board, depth: int, alpha: int, beta: int) -> int:
        if board.is_repetition(2):
            return 0              # repeating a position = draw: a winning side will avoid it
        return super().minimax(board, depth, alpha, beta)

    def leaf_value(self, board: Board) -> int:
        """Neural-network score (white's view), corrected for hanging pieces."""
        value = mop_up_value(board)          # won endgame without pawns
        if value is not None:
            return value
        value = self.evaluator.score_white(board)
        if self.use_hanging_check:
            gain = hanging_piece_value(board)
            value += gain if board.turn == chess.WHITE else -gain
        return value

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
                # depths the Q-table was trained for: the Q-learner decides
                if self.q_agent.policy(depth_state(depth, stable, comp)) == "EXIT":
                    break
            elif time.time() - start > budget / 2:
                break                                    # the next depth won't finish
        return best_move