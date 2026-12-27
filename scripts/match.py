"""
Match between two versions of our agent, to show that each version is better than the previous one.

    python scripts/match.py --a kingsafety --b minimax              # match 1
    python scripts/match.py --a kingsafety_v2 --b kingsafety        # match 2
    python scripts/match.py --a kingsafety --b minimax --games 30 --movetime 2000

Every pair of games starts from the same random opening (4 moves) and is played twice,
once with each colour. With the same --seed, every match uses the same openings.
Agents with a fixed depth (Minimax, King Safety) ignore the move time, as they did in En Croissant.
All games are saved in data/match_<a>_vs_<b>.pgn.
"""

import argparse
import random
from pathlib import Path

import chess
import chess.pgn

from fiveaichess.agents.minimax.minimaxV2_agent import MinimaxAgent
from fiveaichess.agents.kingsafety.kingsafety_agent import KingsafetyAgent as KingsafetyV1Agent
from fiveaichess.agents.kingsafety.kingsafetyV2_agent import KingsafetyAgent as KingsafetyV2Agent
from fiveaichess.utilities.positional_utility import PositionalUtility
from fiveaichess.utilities.kingsafety_utility import KingSafetyUtility

DATA = Path(__file__).resolve().parent.parent / "data"


def make_agent(name: str):
    """The agents exactly as their engines create them."""
    if name == "minimax":
        return MinimaxAgent(PositionalUtility(), 5.0, depth=3)         # material + piece-square tables
    if name == "kingsafety":
        return KingsafetyV1Agent(KingSafetyUtility(), 5.0, depth=3)    # + king zone + hanging pieces
    if name == "kingsafety_v2":
        return KingsafetyV2Agent(KingSafetyUtility(), 5.0, depth=3)    # + iterative deepening + clock
    raise ValueError(f"unknown agent: {name}")


AGENTS = ["minimax", "kingsafety", "kingsafety_v2"]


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
    parser.add_argument("--a", choices=AGENTS, required=True, help="the newer version")
    parser.add_argument("--b", choices=AGENTS, required=True, help="the older version")
    parser.add_argument("--games", type=int, default=30)
    parser.add_argument("--movetime", type=int, default=2000, help="milliseconds per move")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    agent_a, agent_b = make_agent(args.a), make_agent(args.b)
    names = {id(agent_a): args.a, id(agent_b): args.b}
    points = {id(agent_a): 0.0, id(agent_b): 0.0}
    wins_draws_losses = [0, 0, 0]                     # seen from agent a
    rng = random.Random(args.seed)

    pgn_file = DATA / f"match_{args.a}_vs_{args.b}.pgn"
    DATA.mkdir(exist_ok=True)
    pgn_file.write_text("", encoding="utf-8")         # start with an empty file

    for game in range(args.games):
        if game % 2 == 0:
            opening = random_opening(rng)
            white, black = agent_a, agent_b
        else:
            white, black = agent_b, agent_a

        board = play(white, black, opening.copy(), args.movetime)
        result = board.result(claim_draw=True)
        outcome = board.outcome(claim_draw=True)
        reason = outcome.termination.name.lower() if outcome else "stopped after 150 moves"

        if result == "1-0":
            winner = white
        elif result == "0-1":
            winner = black
        else:
            winner = None                             # draw, or stopped after 150 moves

        if winner is None:
            points[id(white)] += 0.5
            points[id(black)] += 0.5
            wins_draws_losses[1] += 1
        else:
            points[id(winner)] += 1
            wins_draws_losses[0 if winner is agent_a else 2] += 1

        print(f"game {game + 1}: {names[id(white)]} (white) - {names[id(black)]} (black)  "
              f"{result:7s} ({reason})   {args.a} {points[id(agent_a)]} - {points[id(agent_b)]} {args.b}",
              flush=True)

        pgn = chess.pgn.Game.from_board(board)
        pgn.headers["Event"] = f"{args.a} vs {args.b}"
        pgn.headers["Round"] = str(game + 1)
        pgn.headers["White"], pgn.headers["Black"] = names[id(white)], names[id(black)]
        pgn.headers["Result"] = result
        with open(pgn_file, "a", encoding="utf-8") as f:
            print(pgn, file=f, end="\n\n")

    w, d, l = wins_draws_losses
    print(f"\nFinal score: {args.a} {points[id(agent_a)]} - {points[id(agent_b)]} {args.b}"
          f"   ({args.a}: {w} wins, {d} draws, {l} losses)")
    print(f"Games saved in {pgn_file}")


if __name__ == "__main__":
    main()
