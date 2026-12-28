"""Run from an empty scratch directory. One parent per entire warm exit."""
import os
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
import multiprocessing as mp
from pathlib import Path
import sys

import numpy as np

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(next(root.glob("proposals/P308-*/attempts/0001"))))
import warm


def parent(x):
    row = model.run(*x)
    return row["T_peak"]/200, row["C1"], row["Omega_osc"]


if __name__ == "__main__":
    model = warm.prepare()
    rng = np.random.default_rng(308)
    X = rng.uniform([.64, .001], [1.2, .004], (256, 2))
    split = rng.choice(["train", "val", "interior"], len(X), p=[.7, .17, .13])
    split[X[:, 1] > .0035] = "edge"
    with mp.get_context("fork").Pool(10) as pool:
        y = np.asarray(pool.map(parent, X, chunksize=1))
    assert np.all(np.isfinite(y) & (y > 0))
    Path("data").mkdir()
    np.savez("data/p308.npz", X=X, y=y, group=np.arange(len(X)), split=split,
             features=["I/rho200", "k"], targets=["T_peak/200", "C1", "Omega_osc"],
             kinds=["positive"]*3)
