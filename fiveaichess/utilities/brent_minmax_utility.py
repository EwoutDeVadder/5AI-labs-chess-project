import chess

from fiveaichess.utilities.utility import Utility


"""
An example of a minmax utility function
"""

class minmaxUtility(Utility):

    PIECE_VALUES = {
        chess.PAWN: 100,
        chess.KNIGHT: 320,
        chess.BISHOP: 330,
        chess.ROOK: 500,
        chess.QUEEN: 900,
    }

    MATE = 100000

    def board_value(self, board: chess.Board, depth: int=0):
        if board.is_checkmate():
            if board.turn == chess.WHITE:
                return -self.MATE-depth
            else:
                return self.MATE+depth

        if board.is_stalemate() or board.is_insufficient_material() or board.is_fifty_moves() or board.is_repetition(3):
            return 0

        score = 0

        for piece_type, piece_value in self.PIECE_VALUES.items():
            score += piece_value * len(board.pieces(piece_type=piece_type, color=chess.WHITE))
            score -= piece_value * len(board.pieces(piece_type=piece_type, color=chess.BLACK))

        return score

