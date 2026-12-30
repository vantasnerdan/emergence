"""One serial Julia engine per worker. Only reads development rows."""
import os
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                  JULIA_NUM_THREADS="1", PYTHON_JULIACALL_THREADS="1")
from pathlib import Path
import sys
import time
import json
import numpy as np
from pysr import PySRRegressor

SEEDS = (113, 227, 349)


def solve(x, y, seed, steps):
    reg = PySRRegressor(
        binary_operators=["+", "-", "*", "/"], unary_operators=["log", "sqrt", "exp"],
        populations=5, population_size=28, niterations=steps, ncycles_per_iteration=150,
        maxsize=19, parallelism="serial", deterministic=True, random_state=seed,
        precision=64, batching=False, progress=False, verbosity=0, temp_equation_file=True,
        update=False, print_precision=16)
    reg.fit(x, y)
    return [(int(r.complexity), r.equation) for r in reg.equations_.itertuples()]


def worker(folder, slot, count, steps):
    # Compile before loading any physics. This toy is discarded.
    rng = np.random.default_rng(37)
    x = rng.uniform(.1, 1., (32, 2))
    solve(x, x[:, 0]+x[:, 1], 1, 1)
    print("Ready", slot, flush=True)
    while True:
        done = (folder / "closed").exists()
        for path in sorted(folder.glob("*.npz")):
            for idx, seed in enumerate(SEEDS):
                if (int(path.stem)*3 + idx) % count != slot:
                    continue
                out = folder / f"{path.stem}-{steps}-{seed}.json"
                if out.exists():
                    continue
                start = time.monotonic()
                with np.load(path) as rows:
                    x = rows["X"]
                    y = rows["y"]
                fits = {}
                for label, target in [("real", y), ("shuffle", np.random.default_rng(seed).permutation(y))]:
                    fits[label] = solve(x, target, seed, steps)
                tmp = out.with_suffix(".tmp")
                tmp.write_text(json.dumps(fits, allow_nan=False))
                tmp.replace(out)
                print(out, round(time.monotonic()-start, 2), flush=True)
        if done:
            break
        time.sleep(1)


if __name__ == "__main__":
    worker(Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))
