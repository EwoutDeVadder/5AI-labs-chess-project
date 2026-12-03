"""
Evaluation function of KingSafety: material + place + king safety.

    eval = material + piece-square tables + kingzone      (in centipawns, values from the internet)

positive = good for white, negative = good voor black.
"""

import chess

from fiveaichess.utilities.utility import Utility

# Material
PIECE_VALUES = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330,
                chess.ROOK: 500, chess.QUEEN: 900, chess.KING: 0}

# Place ("Simplified Evaluation Function", Michniewski)
PAWN_TABLE = [
     0,   0,   0,   0,   0,   0,   0,   0,
    50,  50,  50,  50,  50,  50,  50,  50,
    10,  10,  20,  30,  30,  20,  10,  10,
     5,   5,  10,  25,  25,  10,   5,   5,
     0,   0,   0,  20,  20,   0,   0,   0,
     5,  -5, -10,   0,   0, -10,  -5,   5,
     5,  10,  10, -20, -20,  10,  10,   5,
     0,   0,   0,   0,   0,   0,   0,   0,
]

KNIGHT_TABLE = [
    -50, -40, -30, -30, -30, -30, -40, -50,
    -40, -20,   0,   0,   0,   0, -20, -40,
    -30,   0,  10,  15,  15,  10,   0, -30,
    -30,   5,  15,  20,  20,  15,   5, -30,
    -30,   0,  15,  20,  20,  15,   0, -30,
    -30,   5,  10,  15,  15,  10,   5, -30,
    -40, -20,   0,   5,   5,   0, -20, -40,
    -50, -40, -30, -30, -30, -30, -40, -50,
]

BISHOP_TABLE = [
    -20, -10, -10, -10, -10, -10, -10, -20,
    -10,   0,   0,   0,   0,   0,   0, -10,
    -10,   0,   5,  10,  10,   5,   0, -10,
    -10,   5,   5,  10,  10,   5,   5, -10,
    -10,   0,  10,  10,  10,  10,   0, -10,
    -10,  10,  10,  10,  10,  10,  10, -10,
    -10,   5,   0,   0,   0,   0,   5, -10,
    -20, -10, -10, -10, -10, -10, -10, -20,
]

ROOK_TABLE = [
     0,   0,   0,   0,   0,   0,   0,   0,
     5,  10,  10,  10,  10,  10,  10,   5,
    -5,   0,   0,   0,   0,   0,   0,  -5,
    -5,   0,   0,   0,   0,   0,   0,  -5,
    -5,   0,   0,   0,   0,   0,   0,  -5,
    -5,   0,   0,   0,   0,   0,   0,  -5,
    -5,   0,   0,   0,   0,   0,   0,  -5,
     0,   0,   0,   5,   5,   0,   0,   0,
]

QUEEN_TABLE = [
    -20, -10, -10,  -5,  -5, -10, -10, -20,
    -10,   0,   0,   0,   0,   0,   0, -10,
    -10,   0,   5,   5,   5,   5,   0, -10,
     -5,   0,   5,   5,   5,   5,   0,  -5,
      0,   0,   5,   5,   5,   5,   0,  -5,
    -10,   5,   5,   5,   5,   5,   0, -10,
    -10,   0,   5,   0,   0,   0,   0, -10,
    -20, -10, -10,  -5,  -5, -10, -10, -20,
]

KING_MIDDLEGAME_TABLE = [
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -20, -30, -30, -40, -40, -30, -30, -20,
    -10, -20, -20, -20, -20, -20, -20, -10,
     20,  20,   0,   0,   0,   0,  20,  20,
     20,  30,  10,   0,   0,  10,  30,  20,
]

KING_ENDGAME_TABLE = [
    -50, -40, -30, -20, -20, -30, -40, -50,
    -30, -20, -10,   0,   0, -10, -20, -30,
    -30, -10,  20,  30,  30,  20, -10, -30,
    -30, -10,  30,  40,  40,  30, -10, -30,
    -30, -10,  30,  40,  40,  30, -10, -30,
    -30, -10,  20,  30,  30,  20, -10, -30,
    -30, -30,   0,   0,   0,   0, -30, -30,
    -50, -30, -30, -30, -30, -30, -30, -50,
]

TABLES = {chess.PAWN: PAWN_TABLE, chess.KNIGHT: KNIGHT_TABLE, chess.BISHOP: BISHOP_TABLE,
          chess.ROOK: ROOK_TABLE, chess.QUEEN: QUEEN_TABLE}


def table_index(square: int, color: chess.Color) -> int:
    """python-chess nummering: a1 = 0 .. h8 = 63; tabels start at row 8."""
    return square ^ 56 if color == chess.WHITE else square


def is_endgame(board: chess.Board) -> bool:
    """Endgame: no queens, or both queens but no rooks and a less-valueable piece."""
    for color in (chess.WHITE, chess.BLACK):
        if board.pieces(chess.QUEEN, color):
            minors = len(board.pieces(chess.KNIGHT, color)) + len(board.pieces(chess.BISHOP, color))
            if board.pieces(chess.ROOK, color) or minors > 1:
                return False
    return True

# King Zone: 3x3 area around the king:
# 0 = Safe Space for king
# + = Not attacked by a piece and protected/taken by own piece.
# - = Weighted attack: Danger
ATTACK_WEIGHT = {chess.PAWN: 5, chess.KNIGHT: 10, chess.BISHOP: 10,
                 chess.ROOK: 15, chess.QUEEN: 25, chess.KING: 0}
SHIELD_BONUS = 10      # Own piece in field around king
DEFENDED_BONUS = 5     # Tile covered by a piece (not king)


def king_zone_score(board: chess.Board, color: chess.Color) -> int:
    """Safety of the king of 'color', from the 'color' perspective."""
    king = board.king(color)
    if king is None:
        return 0
    enemy = not color
    zone = chess.SquareSet(chess.BB_KING_ATTACKS[king]) | chess.SquareSet(chess.BB_SQUARES[king])

    score = 0
    for square in zone:
        attackers = board.attackers(enemy, square)
        if attackers:
            score -= sum(ATTACK_WEIGHT[board.piece_type_at(a)] for a in attackers)
            continue
        piece = board.piece_at(square)
        if piece is not None and piece.color == color and piece.piece_type == chess.PAWN:
            score += SHIELD_BONUS
        else:
            defenders = board.attackers(color, square)
            defenders.discard(king)
            if defenders:
                score += DEFENDED_BONUS
        # else: free and fleeing tile -> 0
    return score


class KingSafetyUtility(Utility):
    """Material + place + king zone, in centipawns."""

    def board_value(self, board: chess.Board) -> int:
        endgame = is_endgame(board)
        king_table = KING_ENDGAME_TABLE if endgame else KING_MIDDLEGAME_TABLE

        score = 0
        for square, piece in board.piece_map().items():
            table = king_table if piece.piece_type == chess.KING else TABLES[piece.piece_type]
            value = PIECE_VALUES[piece.piece_type] + table[table_index(square, piece.color)]
            score += value if piece.color == chess.WHITE else -value

        # King has to be active in endgame: King Safety disabled.
        if not endgame:
            score += king_zone_score(board, chess.WHITE) - king_zone_score(board, chess.BLACK)
        return score
