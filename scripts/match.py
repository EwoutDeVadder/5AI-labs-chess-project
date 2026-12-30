"""
Match between two versions of our agent, to show that each version is better than the previous one.

    python scripts/match.py --a kingsafety --b minimax                           # match 1
    python scripts/match.py --a kingsafety_v2 --b kingsafety                     # match 2
    python scripts/match.py --a depthq --b kingsafety_v2 --games 50 --clock 180 --increment 1  # match 3
    python scripts/match.py --a depthq_v2 --b depthq --games 50                  # match 4
    python scripts/match.py --a depthq_v2 --b depthq_v2_noq --games 50 --clock 180 --increment 1  # match 6
(match 5, with and without the endgame rules, is scripts/match_endgame.py)

Every pair of games starts from the same random opening (4 moves) and is played twice,
once with each colour. With the same --seed, every match uses the same openings.
Agents with a fixed depth (Minimax, King Safety) ignore the move time, as they did in En Croissant.

--movetime: every move gets the same time (default, 2 s).
--clock:    a real chess clock, e.g. --clock 180 = 3 minutes per player per game. The agents get the
            remaining time (wtime/btime, like En Croissant sends it), so time saved on one move can be
            used later. Use this for the DepthQ matches: saving time is what the Q-learner is for.
            A player whose time runs out loses the game.
All games are saved in data/match_<a>_vs_<b>.pgn.
"""

import argparse
import random
import time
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
    """The agents exactly as their engines create them.
    The DepthQ agents are imported here, so matches 1 and 2 don't need PyTorch."""
    if name == "minimax":
        return MinimaxAgent(PositionalUtility(), 5.0, depth=3)         # material + piece-square tables
    if name == "kingsafety":
        return KingsafetyV1Agent(KingSafetyUtility(), 5.0, depth=3)    # + king zone + hanging pieces
    if name == "kingsafety_v2":
        return KingsafetyV2Agent(KingSafetyUtility(), 5.0, depth=3)    # + iterative deepening + clock
    if name == "depthq":
        from fiveaichess.agents.depth_q.depthQ_agent import DepthQAgent
        return DepthQAgent(KingSafetyUtility(), 10.0)                  # + Q-learner for the depth
    if name == "depthq_v2":
        from fiveaichess.agents.final_agent.depthQV3Agent import DepthQV3Agent
        return DepthQV3Agent(KingSafetyUtility(), 10.0)                # + neural network + endgame rules
    if name == "depthq_v2_noq":
        return make_depthq_v2_without_q()                              # final agent with the time rule of V2
    raise ValueError(f"unknown agent: {name}")


def make_depthq_v2_without_q():
    """The final agent, but the depth is chosen by the time rule of King Safety V2 instead of the Q-learner:
    keep searching deeper until half of the time budget is used."""
    from fiveaichess.agents.final_agent.depthQV3Agent import DepthQV3Agent

    class DepthQV2WithoutQ(DepthQV3Agent):
        name = "King Safety DepthQ V2 (no Q-learner)"
        calculate_move = KingsafetyV2Agent.calculate_move

    return DepthQV2WithoutQ(KingSafetyUtility(), 10.0)


AGENTS = ["minimax", "kingsafety", "kingsafety_v2", "depthq", "depthq_v2", "depthq_v2_noq"]


def random_opening(rng: random.Random, moves: int = 4) -> chess.Board:
    board = chess.Board()
    for _ in range(moves):
        board.push(rng.choice(list(board.legal_moves)))
    return board


def play(white, black, board: chess.Board, movetime: int, clock: float | None, increment: float):
    """Plays one game. Returns the board, the result ("1-0", "0-1", "1/2-1/2") and the reason."""
    time_left = {chess.WHITE: clock, chess.BLACK: clock}            # seconds, only used with a clock

    while not board.is_game_over(claim_draw=True) and board.fullmove_number <= 150:
        player = white if board.turn == chess.WHITE else black
        if clock is None:
            constraints = {"movetime": movetime}
        else:
            constraints = {"wtime": int(time_left[chess.WHITE] * 1000),
                           "btime": int(time_left[chess.BLACK] * 1000),
                           "winc": int(increment * 1000), "binc": int(increment * 1000)}

        start = time.time()
        move = player.calculate_move(board, constraints)
        if clock is not None:
            time_left[board.turn] -= time.time() - start
            if time_left[board.turn] <= 0:                           # flag fell: this player loses
                return board, ("0-1" if board.turn == chess.WHITE else "1-0"), "time forfeit"
            time_left[board.turn] += increment
        board.push(move)

    outcome = board.outcome(claim_draw=True)
    reason = outcome.termination.name.lower() if outcome else "stopped after 150 moves"
    return board, board.result(claim_draw=True), reason


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--a", choices=AGENTS, required=True, help="the newer version")
    parser.add_argument("--b", choices=AGENTS, required=True, help="the older version")
    parser.add_argument("--games", type=int, default=30)
    parser.add_argument("--movetime", type=int, default=2000, help="milliseconds per move")
    parser.add_argument("--clock", type=float, default=None,
                        help="seconds per player per game (a real clock instead of --movetime)")
    parser.add_argument("--increment", type=float, default=0.0, help="seconds added after each move")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    agent_a, agent_b = make_agent(args.a), make_agent(args.b)
    names = {id(agent_a): args.a, id(agent_b): args.b}
    points = {id(agent_a): 0.0, id(agent_b): 0.0}
    wins_draws_losses = [0, 0, 0]                     # seen from agent a
    rng = random.Random(args.seed)

    suffix = "" if args.clock is None else f"_clock{args.clock:g}"
    pgn_file = DATA / f"match_{args.a}_vs_{args.b}{suffix}.pgn"
    DATA.mkdir(exist_ok=True)
    pgn_file.write_text("", encoding="utf-8")         # start with an empty file

    for game in range(args.games):
        if game % 2 == 0:
            opening = random_opening(rng)
            white, black = agent_a, agent_b
        else:
            white, black = agent_b, agent_a

        board, result, reason = play(white, black, opening.copy(), args.movetime, args.clock, args.increment)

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
        pgn.headers["Termination"] = reason
        if args.clock is not None:
            pgn.headers["TimeControl"] = f"{args.clock:g}+{args.increment:g}"
        with open(pgn_file, "a", encoding="utf-8") as f:
            print(pgn, file=f, end="\n\n")

    w, d, l = wins_draws_losses
    print(f"\nFinal score: {args.a} {points[id(agent_a)]} - {points[id(agent_b)]} {args.b}"
          f"   ({args.a}: {w} wins, {d} draws, {l} losses)")
    print(f"Games saved in {pgn_file}")


if __name__ == "__main__":
    main()
