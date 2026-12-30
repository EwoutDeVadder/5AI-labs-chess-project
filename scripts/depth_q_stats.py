"""
Prints every number of Part IV.2 of the report (and the search times of Part II.3).
Reads the saved data and Q-table only: nothing is changed or saved.

    python scripts/depth_q_stats.py
"""

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from train_depth_Q import train          # the same training as train_depth_Q.py, but without saving

DATA_PATH = ROOT / "data" / "depth_q_positions.json"
Q_TABLE_PATH = ROOT / "fiveaichess" / "agents" / "depth_q" / "depth_q_table.json"

data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
print(f"{len(data)} positions in {DATA_PATH.name}")

# Part II.3: average search time per depth
print("\nAverage search time per depth (all positions):")
for d in range(4):
    print(f"  depth {d + 1}: {statistics.mean(p['times'][d] for p in data):.3f} s")

# Part IV.2: how often a deeper search changes the move
different = sum(p["moves"][2] != p["moves"][3] for p in data) / len(data)
print(f"\nDepth 3 and depth 4 choose a different move in {different:.0%} of the positions")

# Table 2: same settings as train_depth_Q.py (300 epochs, time cost 0.1, seed 1)
q = train(data, 300, 0.1, 1)
same = all(abs(q.value(tuple(s), a) - v) < 1e-9
           for s, a, v in json.loads(Q_TABLE_PATH.read_text(encoding="utf-8")))
print(f"\nResult identical to the saved {Q_TABLE_PATH.name}: {same}")

# What it learned: the best action per state of the saved Q-table
table = {}
for state, action, value in json.loads(Q_TABLE_PATH.read_text(encoding="utf-8")):
    table.setdefault(tuple(state), {})[action] = value
print("\nLearned policy (state = depth, stable, swing):")
for state in sorted(table):
    values = table[state]
    best = max(values, key=values.get)
    shown = "   ".join(f"{a} {v:7.3f}" for a, v in sorted(values.items()))
    print(f"  {state}: {best:8s}   ({shown})")
