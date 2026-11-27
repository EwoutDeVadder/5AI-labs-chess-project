import chess
from chess import Board, Move

from fiveaichess.agents.agent import Agent
from fiveaichess.utilities.utility import Utility


MATE_SCORE = 1000
INF = 10**9


class MinimaxAgent(Agent):
    """Minimax met alpha-beta pruning op vaste diepte."""

    name = "Minimax"
    author = "Willie en Weervout"

    def __init__(self, utility: Utility, time_limit_move: float, depth: int = 3):
        super().__init__(utility, time_limit_move)
        self.depth = depth

    def minimax(self, board: Board, depth: int, alpha: int, beta: int) -> int:
        if board.is_checkmate():
            # de speler aan zet staat mat; +depth zodat een snellere mat beter scoort
            return -(MATE_SCORE + depth) if board.turn == chess.WHITE else MATE_SCORE + depth
        if board.is_game_over():
            return 0  # pat / remise
        if depth == 0:
            return self.utility.board_value(board)

        if board.turn == chess.WHITE:
            best = -INF
            for move in board.legal_moves:
                board.push(move)
                best = max(best, self.minimax(board, depth - 1, alpha, beta))
                board.pop()
                alpha = max(alpha, best)
                if alpha >= beta:
                    break
            return best
        else:
            best = INF
            for move in board.legal_moves:
                board.push(move)
                best = min(best, self.minimax(board, depth - 1, alpha, beta))
                board.pop()
                beta = min(beta, best)
                if alpha >= beta:
                    break
            return best

    def calculate_move(self, board: Board, constraints: dict[str, int] = {}) -> Move:
        depth = constraints.get('depth', self.depth)
        maximizing = board.turn == chess.WHITE
        best_move, best_score = None, None
        alpha, beta = -INF, INF
        for move in board.legal_moves:
            board.push(move)
            score = self.minimax(board, depth - 1, alpha, beta)
            board.pop()
            if best_score is None or (score > best_score if maximizing else score < best_score):
                best_move, best_score = move, score
            # het beste resultaat op wortelniveau ook als alpha/beta doorgeven
            if maximizing:
                alpha = max(alpha, best_score)
            else:
                beta = min(beta, best_score)
        return best_move
