"""
Made by Claude
"""

import argparse

import chess
import chess.pgn

from fiveaichess.agents.minimaxV2_agent import MinimaxAgent as MinimaxV2Agent
from fiveaichess.agents.kingsafety_agent import KingsafetyAgent
from fiveaichess.utilities.kingsafety_utility import KingSafetyUtility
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
    parser.add_argument('--no-hanging', action='store_true', help='V3 zonder telmethode')
    args = parser.parse_args()

    v3 = KingsafetyAgent(KingSafetyUtility(), 5.0, depth=args.depth, use_hanging_check=not args.no_hanging)
    v2 = MinimaxV2Agent(PositionalUtility(), 5.0, depth=args.depth)
    names = {id(v3): 'V3', id(v2): 'V2'}

    points = 0.0
    for white, black in ((v3, v2), (v2, v3)):
        board = play(white, black, args.max_moves)
        result = board.result(claim_draw=True)
        if result in ('1/2-1/2', '*'):
            points += 0.5
        elif (result == '1-0') == (white is v3):
            points += 1
        print(f"{names[id(white)]} (wit) - {names[id(black)]} (zwart): {result}")
        print(chess.pgn.Game.from_board(board).mainline_moves(), '\n')

    print(f"V3: {points} / 2   ('*' = na {args.max_moves} zetten afgebroken, telt als remise)")


if __name__ == '__main__':
    main()
