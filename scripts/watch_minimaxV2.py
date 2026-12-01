"""
Kijk hoe de MinimaxAgent een partij speelt in de terminal.

    python scripts/watch_minimax.py                  # minimax (wit) tegen ExampleAgent
    python scripts/watch_minimax.py --depth 4        # dieper zoeken
    python scripts/watch_minimax.py --self           # minimax tegen zichzelf
    python scripts/watch_minimax.py --delay 0        # niet wachten tussen de zetten
    python scripts/watch_minimax.py --utility material   # de oude evaluatie (enkel materiaal)
"""

import argparse
import time

import chess
import chess.pgn

from fiveaichess.agents.example_agent import ExampleAgent
from fiveaichess.agents.minimaxV2_agent import MinimaxAgent
from fiveaichess.utilities.example_utility import ExampleUtility
from fiveaichess.utilities.material_utility import MaterialUtility
from fiveaichess.utilities.positional_utility import PositionalUtility

UTILITIES = {'material': MaterialUtility, 'positional': PositionalUtility}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--depth', type=int, default=3, help='zoekdiepte van minimax')
    parser.add_argument('--self', dest='self_play', action='store_true', help='minimax tegen zichzelf')
    parser.add_argument('--black', action='store_true', help='minimax speelt zwart')
    parser.add_argument('--delay', type=float, default=0.5, help='seconden pauze na elke zet')
    parser.add_argument('--max-moves', type=int, default=150)
    parser.add_argument('--utility', choices=UTILITIES, default='positional',
                        help='evaluatiefunctie van minimax')
    args = parser.parse_args()

    minimax = MinimaxAgent(UTILITIES[args.utility](), 5.0, depth=args.depth)
    if args.self_play:
        opponent, opponent_name = MinimaxAgent(UTILITIES[args.utility](), 5.0, depth=args.depth), f'Minimax d{args.depth}'
    else:
        opponent, opponent_name = ExampleAgent(ExampleUtility(), 5.0), 'ExampleAgent'

    white, black = (opponent, minimax) if args.black else (minimax, opponent)
    names = {chess.WHITE: f'Minimax d{args.depth}' if white is minimax else opponent_name,
             chess.BLACK: f'Minimax d{args.depth}' if black is minimax else opponent_name}

    board = chess.Board()
    while not board.is_game_over(claim_draw=True) and board.fullmove_number <= args.max_moves:
        player = white if board.turn == chess.WHITE else black
        name = names[board.turn]
        start = time.perf_counter()
        move = player.calculate_move(board)
        seconds = time.perf_counter() - start
        san = board.san(move)
        board.push(move)

        print(f'\n{board.fullmove_number - (board.turn == chess.WHITE)}. {name}: {san}   ({seconds:.2f} s)')
        print(board.unicode(invert_color=True, borders=True))
        time.sleep(args.delay)

    print('\nResultaat:', board.result(claim_draw=True), '-', board.outcome(claim_draw=True))
    game = chess.pgn.Game.from_board(board)
    game.headers['White'], game.headers['Black'] = names[chess.WHITE], names[chess.BLACK]
    print('\nPGN (plakken in En Croissant om na te spelen):\n')
    print(game)


if __name__ == '__main__':
    main()
