import json
from pathlib import Path

HERE = Path(__file__).resolve().parent   # ROOT/en-croissant
ROOT = HERE.parent                       # ROOT (one level up)
CFG = HERE / "engines.json"

# engine "name" in engines.json -> path relative to ROOT
ENGINES = {
    "example": "fiveaichess.bat",
    "minimax": "minimax_engine.bat",
    "minimax v2": "minimaxV2_engine.bat",
    "King Safety": "KingSafety.bat",
    "King Safety V2": "KingSafetyV2.bat"
}

data = json.loads(CFG.read_text(encoding="utf-8"))

# handles both a plain list and a single object
for engine in data if isinstance(data, list) else [data]:
    rel = ENGINES.get(engine.get("name"))
    if rel:
        engine["path"] = str(ROOT / rel)

CFG.write_text(json.dumps(data, indent=4), encoding="utf-8")
print("Updated", CFG)