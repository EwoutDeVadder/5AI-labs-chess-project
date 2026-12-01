import chess

from fiveaichess.utilities.utility import Utility


# Materiaalwaarden in centipionnen (100 = één pion).
# Centipionnen geven ruimte voor kleine bonussen: +10 voor een goed veld is dan
# een tiende van een pion, en niet meer waard dan een volle dame.
PIECE_VALUES = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330,
                chess.ROOK: 500, chess.QUEEN: 900, chess.KING: 0}

# Piece-square tables ("Simplified Evaluation Function", Tomasz Michniewski).
# Elke tabel toont het bord zoals wit het ziet: de eerste rij is rij 8 (a8..h8),
# de laatste rij is rij 1 (a1..h1). Het getal is een bonus (+) of malus (-)
# in centipionnen voor een stuk op dat veld.

PAWN_TABLE = [
     0,   0,   0,   0,   0,   0,   0,   0,
    50,  50,  50,  50,  50,  50,  50,  50,   # bijna promoveren
    10,  10,  20,  30,  30,  20,  10,  10,
     5,   5,  10,  25,  25,  10,   5,   5,
     0,   0,   0,  20,  20,   0,   0,   0,   # centrumpionnen naar voren
     5,  -5, -10,   0,   0, -10,  -5,   5,
     5,  10,  10, -20, -20,  10,  10,   5,   # d- en e-pion niet laten staan
     0,   0,   0,   0,   0,   0,   0,   0,
]

KNIGHT_TABLE = [
    -50, -40, -30, -30, -30, -30, -40, -50,
    -40, -20,   0,   0,   0,   0, -20, -40,
    -30,   0,  10,  15,  15,  10,   0, -30,
    -30,   5,  15,  20,  20,  15,   5, -30,   # paarden horen in het centrum
    -30,   0,  15,  20,  20,  15,   0, -30,
    -30,   5,  10,  15,  15,  10,   5, -30,
    -40, -20,   0,   5,   5,   0, -20, -40,
    -50, -40, -30, -30, -30, -30, -40, -50,   # "een paard aan de rand is een schande"
]

BISHOP_TABLE = [
    -20, -10, -10, -10, -10, -10, -10, -20,
    -10,   0,   0,   0,   0,   0,   0, -10,
    -10,   0,   5,  10,  10,   5,   0, -10,
    -10,   5,   5,  10,  10,   5,   5, -10,
    -10,   0,  10,  10,  10,  10,   0, -10,
    -10,  10,  10,  10,  10,  10,  10, -10,
    -10,   5,   0,   0,   0,   0,   5, -10,
    -20, -10, -10, -10, -10, -10, -10, -20,   # loper ontwikkelen
]

ROOK_TABLE = [
     0,   0,   0,   0,   0,   0,   0,   0,
     5,  10,  10,  10,  10,  10,  10,   5,   # toren op de 7e rij
    -5,   0,   0,   0,   0,   0,   0,  -5,
    -5,   0,   0,   0,   0,   0,   0,  -5,
    -5,   0,   0,   0,   0,   0,   0,  -5,
    -5,   0,   0,   0,   0,   0,   0,  -5,
    -5,   0,   0,   0,   0,   0,   0,  -5,
     0,   0,   0,   5,   5,   0,   0,   0,   # na de rokade naar het centrum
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

# De koning heeft twee tabellen: in het middenspel moet hij veilig achter zijn
# pionnen zitten (rokade), in het eindspel moet hij net actief naar het centrum.
KING_MIDDLEGAME_TABLE = [
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -20, -30, -30, -40, -40, -30, -30, -20,
    -10, -20, -20, -20, -20, -20, -20, -10,
     20,  20,   0,   0,   0,   0,  20,  20,
     20,  30,  10,   0,   0,  10,  30,  20,   # na de rokade: g1 of b1
]

KING_ENDGAME_TABLE = [
    -50, -40, -30, -20, -20, -30, -40, -50,
    -30, -20, -10,   0,   0, -10, -20, -30,
    -30, -10,  20,  30,  30,  20, -10, -30,
    -30, -10,  30,  40,  40,  30, -10, -30,   # actieve koning in het centrum
    -30, -10,  30,  40,  40,  30, -10, -30,
    -30, -10,  20,  30,  30,  20, -10, -30,
    -30, -30,   0,   0,   0,   0, -30, -30,
    -50, -30, -30, -30, -30, -30, -30, -50,
]

TABLES = {chess.PAWN: PAWN_TABLE, chess.KNIGHT: KNIGHT_TABLE, chess.BISHOP: BISHOP_TABLE,
          chess.ROOK: ROOK_TABLE, chess.QUEEN: QUEEN_TABLE}


def table_index(square: int, color: chess.Color) -> int:
    """Zet een veld van python-chess om naar een plaats in de tabel.

    python-chess nummert de velden van a1 = 0 tot h8 = 63. De tabellen hierboven
    beginnen bovenaan met rij 8. Voor wit draaien we het bord dus om (square ^ 56
    keert de rij om: a1 <-> a8). Voor zwart is het bord al gespiegeld, want zwart
    kijkt vanaf de andere kant: daar klopt het veldnummer meteen.
    """
    return square ^ 56 if color == chess.WHITE else square


def is_endgame(board: chess.Board) -> bool:
    """Eindspel volgens Michniewski: geen dames meer, of elke kant met een dame
    heeft daarnaast hoogstens één licht stuk (paard of loper) en geen torens."""
    for color in (chess.WHITE, chess.BLACK):
        if board.pieces(chess.QUEEN, color):
            minors = len(board.pieces(chess.KNIGHT, color)) + len(board.pieces(chess.BISHOP, color))
            rooks = len(board.pieces(chess.ROOK, color))
            if rooks > 0 or minors > 1:
                return False
    return True


class PositionalUtility(Utility):
    """Materiaal + plaatsing van de stukken, in centipionnen.

    Positief = goed voor wit, negatief = goed voor zwart (zoals MaterialUtility).
    """

    def board_value(self, board: chess.Board) -> int:
        king_table = KING_ENDGAME_TABLE if is_endgame(board) else KING_MIDDLEGAME_TABLE

        score = 0
        for square, piece in board.piece_map().items():
            table = king_table if piece.piece_type == chess.KING else TABLES[piece.piece_type]
            value = PIECE_VALUES[piece.piece_type] + table[table_index(square, piece.color)]
            score += value if piece.color == chess.WHITE else -value
        return score
