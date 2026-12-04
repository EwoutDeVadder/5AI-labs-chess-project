"""
Het probleem (horizoneffect): minimax stopt op diepte N en evalueert de stelling,
ook als er net een stuk "in de lucht hangt". Op diepte 3 is de laatste zet altijd
van onszelf: als dat "mijn dame slaat een gedekte pion" is, ziet minimax niet dat
de dame daarna teruggeslagen wordt.

De telmethode: in elk blad van de zoekboom kijken we, vanuit de speler die aan
zet is, of er een stuk van de tegenstander hangt. Een stuk hangt als het vaker
aangevallen dan verdedigd wordt. De speler aan zet mag één stuk slaan, dus we
rekenen het waardevolste hangende stuk als verloren voor de tegenstander.
- Opmerkingen van Claude over dit systeem

Only counts for amounts, not the type of piece.
Ex. A queen will count as safe when protected by 2 pieces, even though a pawn is attacking it.
"""

import chess
from chess import Board, Move

from fiveaichess.agents.agent import Agent
from fiveaichess.utilities.utility import Utility

MATE_SCORE = 100_000 # A score > 800 (total of all materials), meaning that mate will have a higher score.
INF = 10**9

# Value of a piece if lost.
PIECE_VALUES = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330,
                chess.ROOK: 500, chess.QUEEN: 900, chess.KING: 0}


def is_hanging(board: Board, square: int) -> bool:
    """Hanging = A piece that has more attackers than defenders."""
    piece = board.piece_at(square)
    attackers = len(board.attackers(not piece.color, square))
    defenders = len(board.attackers(piece.color, square))
    return attackers > defenders


def hanging_piece_value(board: Board) -> int:
    """Value of the most valuable piece the player can take."""
    victim_color = not board.turn
    best = 0
    for square, piece in board.piece_map().items():
        if piece.color == victim_color and piece.piece_type != chess.KING:
            value = PIECE_VALUES[piece.piece_type]
            if value > best and is_hanging(board, square):
                best = value
    return best


class KingsafetyAgent(Agent):
    """Minimax with alpha-beta pruning on  a set depth."""

    name = "King Safety"
    author = "Ewout De Vadder, William Villey"

    def __init__(self, utility: Utility, time_limit_move: float, depth: int = 3,
                 use_hanging_check: bool = True):
        super().__init__(utility, time_limit_move)
        self.depth = depth
        self.use_hanging_check = use_hanging_check

    def leaf_value(self, board: Board) -> int:
        """Leaf value (evaluation score of a node), corrected for hanging pieces."""
        value = self.utility.board_value(board)
        if self.use_hanging_check:
            gain = hanging_piece_value(board)
            # The current side wins a piece, possitive for white, negative for black
            value += gain if board.turn == chess.WHITE else -gain
        return value

    def minimax(self, board: Board, depth: int, alpha: int, beta: int) -> int:
        moves = list(board.legal_moves)
        if not moves:
            if board.is_check():
                # Current player mate; depth correction to make early mate more rewarding
                return -(MATE_SCORE + depth) if board.turn == chess.WHITE else MATE_SCORE + depth
            return 0  # pat
        if board.is_insufficient_material():
            return 0
        if depth <= 0:
            return self.leaf_value(board)

        moves.sort(key=board.is_capture, reverse=True)

        if board.turn == chess.WHITE:
            best = -INF
            for move in moves:
                board.push(move)
                best = max(best, self.minimax(board, depth - 1, alpha, beta))
                board.pop()
                alpha = max(alpha, best)
                if alpha >= beta:
                    break
            return best
        else:
            best = INF
            for move in moves:
                board.push(move)
                best = min(best, self.minimax(board, depth - 1, alpha, beta))
                board.pop()
                beta = min(beta, best)
                if alpha >= beta:
                    break
            return best

    def calculate_move(self, board: Board, constraints: dict[str, int] | None = None) -> Move:
        constraints = constraints or {}
        depth = max(1, min(constraints.get('depth', self.depth), self.depth))  # never 0 or negative
        maximizing = board.turn == chess.WHITE
        moves = list(board.legal_moves)
        moves.sort(key=board.is_capture, reverse=True)
        best_move, best_score = moves[0], None
        alpha, beta = -INF, INF
        for move in moves:
            board.push(move)
            score = self.minimax(board, depth - 1, alpha, beta)
            board.pop()
            if best_score is None or (score > best_score if maximizing else score < best_score):
                best_move, best_score = move, score
            if maximizing:
                alpha = max(alpha, best_score)
            else:
                beta = min(beta, best_score)
        return best_move
