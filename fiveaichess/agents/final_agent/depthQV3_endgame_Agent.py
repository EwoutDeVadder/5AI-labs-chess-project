import chess
from chess import Board


PIECE_VALUES = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330,
                chess.ROOK: 500, chess.QUEEN: 900, chess.KING: 0}


def material(board: Board) -> int:
    """Material in centipawns, positive = white has more."""
    score = 0
    for piece in board.piece_map().values():
        if piece.color == chess.WHITE:
            score += PIECE_VALUES[piece.piece_type]
        else:
            score -= PIECE_VALUES[piece.piece_type]
    return score


def distance_to_center(square: int) -> int:
    """0 for the 4 centre squares, 6 for a corner."""
    file, rank = chess.square_file(square), chess.square_rank(square)
    return max(3 - file, file - 4) + max(3 - rank, rank - 4)


def king_distance(a: int, b: int) -> int:
    """Number of steps between two squares (horizontal + vertical)."""
    return abs(chess.square_file(a) - chess.square_file(b)) + abs(chess.square_rank(a) - chess.square_rank(b))


def mop_up_value(board: Board) -> int | None:
    """Score for won endgames without pawns (for example rook + king against king).

    To mate, you must push the enemy king to the edge and bring your own kign close.
    Returns None when the position is not such an endgame.
    """
    if len(board.piece_map()) > 5 or board.pawns:
        return None
    mat = material(board)
    if abs(mat) < 300:
        return None                                   # nobody is clearly winning
    winner = chess.WHITE if mat > 0 else chess.BLACK
    loser_king, winner_king = board.king(not winner), board.king(winner)
    bonus = 10 * distance_to_center(loser_king) + 4 * (14 - king_distance(winner_king, loser_king))
    return mat + bonus if winner == chess.WHITE else mat - bonus
