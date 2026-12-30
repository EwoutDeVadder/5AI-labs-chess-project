"""
King Safety NN = our final agent.

- Search: King Safety V2 (alpha-beta, iterative deepening, time budget, hanging-piece count).
  The depth is chosen by the time rule of King Safety V2: search deeper until half the time is used.
- Leaf evaluation: the trained neural network (NeuralNetworkClassificationModel).
- Endgame: a repeated position counts as a draw, and won pawnless endgames use mop_up_value.

This is exactly the agent "depthq_v2_noq" of the matches (scripts/match.py).
"""

from pathlib import Path

import chess
import numpy as np
import torch
from chess import Board

from fiveaichess.agents.kingsafety.kingsafetyV2_agent import KingsafetyAgent, hanging_piece_value
from fiveaichess.agents.eval_DL.eval_DLagent import NeuralNetworkClassificationModel, encode
from fiveaichess.agents.final_agent.depthQV3_endgame_Agent import mop_up_value
from fiveaichess.utilities.utility import Utility

PAD = 12 * 64
NN_CLAMP = 3000       # network scores can never look like a mate score
LOGIT_TO_CP = 400     # p = sigmoid(cp / 400), so cp = 400 * logit

_HERE = Path(__file__).resolve().parent
PROJECT_ROOT = _HERE.parents[2]   # final_agent -> agents -> fiveaichess -> project
CHECKPOINT_PATH = (PROJECT_ROOT / "data" / "DL_trainingdata" / "10M_set" / "checkpoints" / "NeuralNetworkClassificationModel_leader")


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


class KingSafetyNNAgent(KingsafetyAgent):

    name = "King Safety NN"
    author = "Ewout De Vadder, William Villey"

    def __init__(self, utility: Utility, time_limit_move: float, depth: int = 3,
                 use_hanging_check: bool = True, checkpoint=CHECKPOINT_PATH):
        super().__init__(utility, time_limit_move, depth, use_hanging_check)
        self.evaluator = NeuralEvaluator(checkpoint)

    # For endgame purposes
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

    # calculate_move is the one of King Safety V2 (iterative deepening + time rule)
