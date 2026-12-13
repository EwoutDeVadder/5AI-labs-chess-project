import io
import json
import math

import chess
import numpy as np
import zstandard

from common import encode

N = 1_000_000  # first test run; raise to 10_000_000 once everything works
train = np.memmap("train.bin", np.int16, "w+", shape=(N, 32))
answer = np.memmap("test.bin", np.float32, "w+", shape=(N,))

n = 0
with open("lichess_db_eval.jsonl.zst", "rb") as f:
    reader = zstandard.ZstdDecompressor().stream_reader(f)
    for line in io.TextIOWrapper(reader, encoding="utf-8"):
        row = json.loads(line)
        pv = max(row["evals"], key=lambda e: e["depth"])["pvs"][0]
        board = chess.Board(row["fen"])
        best = chess.Move.from_uci(pv["line"].split()[0])
        if board.is_check() or board.is_capture(best):
            continue  # skip tactical positions
        if "cp" in pv:
            cp = max(-4000, min(4000, pv["cp"]))
        else:
            cp = 4000 if pv["mate"] > 0 else -4000
        if board.turn == chess.BLACK:
            cp = -cp  # Lichess scores are from White's view
        X[n], y[n] = encode(board), 1 / (1 + math.exp(-cp / 400))
        n += 1
        if n == N:
            break

train.flush()
answer.flush()
print(f"saved {n} positions")