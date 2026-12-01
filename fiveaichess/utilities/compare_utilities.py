"""
Laat minimax met de nieuwe evaluatie (PositionalUtility) spelen tegen minimax
met de oude evaluatie (MaterialUtility). Beide zoeken even diep, dus het enige
verschil is de evaluatiefunctie: zo meet je of ze echt beter is.

    python scripts/compare_utilities.py
    python scripts/compare_utilities.py --depth 2

Minimax is deterministisch: met dezelfde kleuren speelt hij altijd dezelfde
partij. Daarom spelen we er twee, één keer met elke kleur.
"""

import argparse

import chess
import chess.pgn

from fiveaichess.agents.minimax_agent import MinimaxAgent
from fiveaichess.utilities.material_utility import MaterialUtility
from fiveaichess.utilities.positional_utility import PositionalUtility


def play(white, black, max_moves: int) -> chess.Board:
    board = chess.Board()
    while not board.is_game_over(claim_draw=True) and board.fullmove_number <= max_moves:
        player = white if board.turn == chess.WHITE else black
        board.push(player.calculate_move(board))
    return board


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--depth', type=int, default=3)
    parser.add_argument('--max-moves', type=int, default=150)
    args = parser.parse_args()

    new = MinimaxAgent(PositionalUtility(), 5.0, depth=args.depth)
    old = MinimaxAgent(MaterialUtility(), 5.0, depth=args.depth)
    names = {id(new): 'Positional', id(old): 'Material'}

    points = 0.0
    for white, black in ((new, old), (old, new)):
        board = play(white, black, args.max_moves)
        result = board.result(claim_draw=True)
        if result == '1/2-1/2' or result == '*':
            points += 0.5
        elif (result == '1-0') == (white is new):
            points += 1

        game = chess.pgn.Game.from_board(board)
        game.headers['White'], game.headers['Black'] = names[id(white)], names[id(black)]
        game.headers['Result'] = result
        print(f"{names[id(white)]} (wit) - {names[id(black)]} (zwart): {result}")
        print(game.mainline_moves(), '\n')

    print(f"Positional: {points} / 2   ('*' = na {args.max_moves} zetten afgebroken, telt als remise)")


if __name__ == '__main__':
    main()
