"""
Train the Q-table of King Safety DepthQ (decides how deep to search).

Two steps:

1. collect (once)
   Play some games of King Safety against itself (with random openings, for
   variety) and save positions. For every position, search depth 1..4 and
   remember per depth: the best move, how long the search took, and how much
   worse that move is than the depth-4 move ("loss", in centipawns).

2. train
   Run Q-learning over the saved positions. One episode = one position:
       after depth d:  CONTINUE -> reward = -TIME_COST * (seconds of depth d+1)
                       EXIT     -> reward = -(loss of the depth-d move) / 100
   At depth 4 the episode ends with the depth-4 move (loss 0).
   So the agent learns: only search deeper when it is likely to change the move
   for the better, and it is worth the time.

    python scripts/train_depth_q.py                     # collect (if needed) + train
    python scripts/train_depth_q.py --positions 200     # collect more positions
    python scripts/train_depth_q.py --time-cost 0.2     # time is more expensive

made with partial help from Claude
"""

import argparse
import json
import random
import time
from multiprocessing import Pool
from pathlib import Path

import chess

from fiveaichess.agents.depth_q.Willem_depth_Qagent import QAgent
from fiveaichess.agents.depth_q.depthQ_agent import MAX_DEPTH, Q_TABLE_PATH, depth_state, compare_score
from fiveaichess.agents.kingsafety.kingsafetyV2_agent import INF, KingsafetyAgent
from fiveaichess.utilities.kingsafety_utility import KingSafetyUtility

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "depth_q_positions.json"

def self_play_positions(n_games: int, seed: int) -> list[str]:
    rng = random.Random(seed)
    agent = KingsafetyAgent(KingSafetyUtility(), 5.0)
    agent.deadline = float("inf")
    fens = []
    for _ in range(n_games):
        board = chess.Board()
        for _ in range(rng.randint(2, 8)):              # random opening for variety
            if board.is_game_over():
                break
            board.push(rng.choice(list(board.legal_moves)))
        while not board.is_game_over(claim_draw=True) and board.ply() < 100:
            agent.nodes = 0
            move = agent.search_root(board.copy(), 2, next(iter(board.legal_moves)))
            board.push(move)
            if board.ply() % 4 == 0 and board.legal_moves.count() > 1 and not board.is_game_over():
                fens.append(board.fen())
    return fens


def move_value(agent: KingsafetyAgent, board: chess.Board, move: chess.Move, depth: int) -> int:
    side = 1 if board.turn == chess.WHITE else -1
    board.push(move)
    value = agent.minimax(board, depth - 1, -INF, INF)
    board.pop()
    return side * value


def analyse(fen: str) -> dict:
    agent = KingsafetyAgent(KingSafetyUtility(), 5.0)
    agent.deadline = float("inf")
    board = chess.Board(fen)
    moves, times, scores = [], [], []
    best = next(iter(board.legal_moves))
    side = 1 if board.turn == chess.WHITE else -1
    for depth in range(1, MAX_DEPTH + 1):
        agent.nodes = 0
        start = time.perf_counter()
        best = agent.search_root(board.copy(), depth, best)
        times.append(time.perf_counter() - start)
        moves.append(best.uci())
        scores.append(side * agent.last_score)          # from the side to move

    reference = move_value(agent, board, chess.Move.from_uci(moves[-1]), MAX_DEPTH)
    values = {}
    for uci in set(moves):
        values[uci] = move_value(agent, board, chess.Move.from_uci(uci), MAX_DEPTH)
    losses = [max(0, min(reference - values[uci], 1000)) for uci in moves]

    return {"fen": fen, "moves": moves, "times": times, "losses": losses, "scores": scores,
            "n_moves": board.legal_moves.count()}


def collect(n_positions: int, seed: int) -> list[dict]:
    fens = []
    game = 0
    while len(fens) < n_positions:
        fens += self_play_positions(1, seed + game)
        game += 1
    fens = fens[:n_positions]
    print(f"{len(fens)} positions from {game} games, analysing depth 1-{MAX_DEPTH} (this takes a while)...")
    start = time.time()
    with Pool() as pool:
        data = []
        for i, item in enumerate(pool.imap_unordered(analyse, fens), 1):
            data.append(item)
            if i % 10 == 0:
                print(f"  {i}/{len(fens)}  ({time.time() - start:.0f} s)")
    return data

def episode(q: QAgent, item: dict, time_cost: float, learn: bool) -> tuple[int, float, int]:
    """Play one position with the Q-agent. Returns (loss, search time, final depth)."""
    scores = item["scores"]
    previous, stable = None, 0
    spent = item["times"][0]
    for depth in range(1, MAX_DEPTH + 1):
        move = item["moves"][depth - 1]
        stable = stable + 1 if move == previous else 0
        previous = move
        if depth == MAX_DEPTH:
            return item["losses"][-1], spent, depth

        comp = compare_score(scores[depth - 2] if depth > 1 else None, scores[depth - 1])
        state = depth_state(depth, stable, comp)
        action = q.policy(state)
        if action == "EXIT":
            if learn:
                q.update(state, action, -item["losses"][depth - 1] / 100, None, True)
            return item["losses"][depth - 1], spent, depth

        next_time = item["times"][depth]
        spent += next_time
        if learn:
            if depth + 1 == MAX_DEPTH:      # deepest depth reached: episode ends with that move
                reward = -time_cost * next_time - item["losses"][-1] / 100
                q.update(state, action, reward, None, True)
            else:
                next_stable = stable + 1 if item["moves"][depth] == move else 0
                next_comp = compare_score(scores[depth - 1], scores[depth])
                next_state = depth_state(depth + 1, next_stable, next_comp)
                q.update(state, action, -time_cost * next_time, next_state, False)


def fixed_depth(item: dict, depth: int) -> tuple[int, float, int]:
    return item["losses"][depth - 1], sum(item["times"][:depth]), depth


def report(name: str, results: list[tuple[int, float, int]], time_cost: float):
    n = len(results)
    loss = sum(r[0] for r in results) / n
    seconds = sum(r[1] for r in results) / n
    depth = sum(r[2] for r in results) / n
    wrong = sum(r[0] > 50 for r in results) / n
    score = -(loss / 100) - time_cost * seconds
    print(f"{name:14s} loss {loss:6.1f} cp   >0.5 pawn worse {100 * wrong:5.1f}%   "
          f"time {seconds:5.2f} s   depth {depth:4.2f}   reward {score:6.3f}")


def train(data: list[dict], epochs: int, time_cost: float, seed: int) -> QAgent:
    rng = random.Random(seed)
    data = list(data)
    rng.shuffle(data)
    split = int(len(data) * 0.75)
    train_set, test_set = data[:split], data[split:]

    q = QAgent(alpha=0.1, gamma=1.0, epsilon=0.2)
    random.seed(seed)
    for _ in range(epochs):
        rng.shuffle(train_set)
        for item in train_set:
            episode(q, item, time_cost, learn=True)

    q.epsilon = 0.0
    print(f"\nTest on {len(test_set)} positions not used for training (time cost {time_cost} per second):")
    for depth in range(1, MAX_DEPTH + 1):
        report(f"always depth {depth}", [fixed_depth(i, depth) for i in test_set], time_cost)
    report("DepthQ", [episode(q, i, time_cost, learn=False) for i in test_set], time_cost)
    return q


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--positions", type=int, default=160, help="positions to collect")
    parser.add_argument("--recollect", action="store_true", help="collect again, even if data exists")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--time-cost", type=float, default=0.1,
                        help="reward per second of searching (0.1: 10 s costs as much as losing a pawn)")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    if args.recollect or not DATA_PATH.exists():
        data = collect(args.positions, args.seed)
        DATA_PATH.parent.mkdir(exist_ok=True)
        DATA_PATH.write_text(json.dumps(data))
        print(f"saved {DATA_PATH}")
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))

    q = train(data, args.epochs, args.time_cost, args.seed)
    q.save(Q_TABLE_PATH)
    print(f"\nsaved {Q_TABLE_PATH} ({len(q.q)} entries)")


if __name__ == "__main__":
    main()
