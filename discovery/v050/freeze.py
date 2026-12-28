"""Seal validation choices without importing the parent generator or scorer."""
from pathlib import Path
import hashlib
import sys
import json
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"v040"))
from select_laws import choose

cards = {code:choose(code) for code in ("070", "071", "072")}
raw = (json.dumps(cards, allow_nan=False, indent=1)+"\n").encode()
with Path("frozen.json").open("xb") as f:
    f.write(raw)
print(hashlib.sha256(raw).hexdigest())
