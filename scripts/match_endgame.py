"""
Match: King Safety NN WITH the endgame help against the same agent WITHOUT it.
Everything else is exactly the same (search, neural network, time per move).

Every pair of games starts with a few random moves and is played twice, once with each colour.
All games are saved in data/match_endgame.pgn.

    python scripts/match_endgame.py
    python scripts/match_endgame.py --games 20 --movetime 3000
"""

import argparse
import random
from pathlib import Path

import chess
import chess.pgn
from chess import Board

from fiveaichess.agents.final_agent.kingsafety_nn_agent import KingSafetyNNAgent
from fiveaichess.agents.kingsafety.kingsafetyV2_agent import KingsafetyAgent, hanging_piece_value
from fiveaichess.utilities.kingsafety_utility import KingSafetyUtility

PGN_FILE = Path(__file__).resolve().parent.parent / "data" / "match_endgame.pgn"


class KingSafetyNNNoEndgame(KingSafetyNNAgent):
    """King Safety NN without the endgame help: the way it was before."""

    name = "King Safety NN (no endgame)"

    def minimax(self, board: Board, depth: int, alpha: int, beta: int) -> int:
        # skip the repetition check of KingSafetyNNAgent: use the minimax of King Safety V2 directly
        return KingsafetyAgent.minimax(self, board, depth, alpha, beta)

    def leaf_value(self, board: Board) -> int:
        # the leaf value of KingSafetyNNAgent, without mop_up_value
        value = self.evaluator.score_white(board)
        if self.use_hanging_check:
            gain = hanging_piece_value(board)
            value += gain if board.turn == chess.WHITE else -gain
        return value


def random_opening(rng: random.Random, moves: int = 4) -> chess.Board:
    board = chess.Board()
    for _ in range(moves):
        board.push(rng.choice(list(board.legal_moves)))
    return board


def play(white, black, board: chess.Board, movetime: int) -> chess.Board:
    while not board.is_game_over(claim_draw=True) and board.fullmove_number <= 150:
        player = white if board.turn == chess.WHITE else black
        board.push(player.calculate_move(board, {"movetime": movetime}))
    return board


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", type=int, default=10)
    parser.add_argument("--movetime", type=int, default=2000, help="milliseconds per move")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    with_eg = KingSafetyNNAgent(KingSafetyUtility(), 10.0)
    without_eg = KingSafetyNNNoEndgame(KingSafetyUtility(), 10.0)
    names = {id(with_eg): "V2 with endgame", id(without_eg): "V2 without endgame"}
    rng = random.Random(args.seed)

    points = {id(with_eg): 0.0, id(without_eg): 0.0}
    PGN_FILE.parent.mkdir(exist_ok=True)
    PGN_FILE.write_text("", encoding="utf-8")        # start with an empty file

    for game in range(args.games):
        if game % 2 == 0:
            opening = random_opening(rng)
            white, black = with_eg, without_eg
        else:
            white, black = without_eg, with_eg

        board = play(white, black, opening.copy(), args.movetime)
        result = board.result(claim_draw=True)
        outcome = board.outcome(claim_draw=True)
        reason = outcome.termination.name.lower() if outcome else "stopped after 150 moves"

        if result == "1-0":
            points[id(white)] += 1
        elif result == "0-1":
            points[id(black)] += 1
        else:                                         # draw, or stopped after 150 moves
            points[id(white)] += 0.5
            points[id(black)] += 0.5

        print(f"game {game + 1}: {names[id(white)]} (white) - {names[id(black)]} (black)  "
              f"{result:7s} ({reason})   with {points[id(with_eg)]} - {points[id(without_eg)]} without",
              flush=True)

        pgn = chess.pgn.Game.from_board(board)
        pgn.headers["Event"] = "V2 with vs without endgame help"
        pgn.headers["Round"] = str(game + 1)
        pgn.headers["White"], pgn.headers["Black"] = names[id(white)], names[id(black)]
        pgn.headers["Result"] = result
        with open(PGN_FILE, "a", encoding="utf-8") as f:
            print(pgn, file=f, end="\n\n")

    print(f"\nFinal score: with endgame {points[id(with_eg)]} - {points[id(without_eg)]} without endgame")
    print(f"Games saved in {PGN_FILE}")


if __name__ == "__main__":
    main()
