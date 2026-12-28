"""Replay P308 from the selected P303 and P306 transfers."""
import os
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
from pathlib import Path
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[4]/"scripts"))
import warm
import vacuum


if __name__ == "__main__":
    history = warm.evaluate()
    results = dict(warm=history, vacuum=vacuum.evaluate(history))
    Path(__file__).with_name("results.json").write_text(
        json.dumps(results,indent=2,allow_nan=False,default=float)+"\n")
