import io
import math
import time

import chess
import chess.pgn
import numpy as np
import zstandard

N = 95_000_000
PAD = 12 * 64
PATH = r"X:\Github\Chess db\lichess_db_standard_rated_2026-11.pgn.zst"
STEP = 10_000

train = np.memmap("train.bin", np.int16, "w+", shape=(N, 32))
answer = np.memmap("answer.bin", np.float32, "w+", shape=(N,))

n = 0
start = time.time()

def encode(board):
    if board.turn == chess.BLACK:
        board = board.mirror()
    idx = [((p.piece_type - 1) + (0 if p.color else 6)) * 64 + sq
           for sq, p in board.piece_map().items()]
    return np.array(idx + [PAD] * (32 - len(idx)), dtype=np.int16)

def progress():
    elapsed = time.time() - start
    eta = elapsed / n * (N - n) if n else 0
    print(f"\r{100 * n / N:5.1f}%  {n:,}/{N:,}  "
          f"elapsed {elapsed / 60:.1f} min  ETA {eta / 60:.1f} min   ",
          end="", flush=True)

with open(PATH, "rb") as f:
    text = io.TextIOWrapper(
        zstandard.ZstdDecompressor().stream_reader(f), encoding="utf-8"
    )
    while n < N:
        game = chess.pgn.read_game(text)
        if game is None:
            break
        board = game.board()
        for node in game.mainline():
            was_capture = board.is_capture(node.move)
            board.push(node.move)
            ev = node.eval()  # PovScore from the %eval comment, or None
            if ev is None or board.is_check() or was_capture:
                continue  # no eval, or tactical position
            cp = max(-4000, min(4000, ev.white().score(mate_score=4000)))
            if board.turn == chess.BLACK:
                cp = -cp  # eval is from White's view, flip to side to move
            train[n], answer[n] = encode(board), 1 / (1 + math.exp(-cp / 400))
            n += 1
            if n % STEP == 0:
                progress()
            if n == N:
                break

train.flush()
answer.flush()
np.save("n.npy", n)
print(f"saved {n} positions")