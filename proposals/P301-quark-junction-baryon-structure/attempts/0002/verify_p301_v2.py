"""Replay the selected P301 correction. See derivation.md for scope."""
import os

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import json
from pathlib import Path
import math

import numpy as np

HERE = Path(__file__).resolve().parent
ORIGINAL = HERE.parent / "0001"


def embedding(w):
    length = np.linalg.norm(w)
    return np.r_[math.cos(length), np.sinc(length / np.pi)*w]


def check():
    def allowed(t, k):
        return (t + k) % 3 == 0
    for k in (-2, 1, 4):
        assert allowed(2, k) and k % 3 and not allowed(2, k+1)
    for k in (-3, 0, 3, 6):
        assert allowed(0, k) and not allowed(0, k+1)
    x, weights = np.polynomial.legendre.leggauss(32)
    u = np.array([1.4, 0.8])
    cross = []
    for c, weight in zip(x, weights):
        a = np.diag([math.sqrt(1-c*c), c])
        w = a @ u
        proj = np.outer(w, w) / np.dot(w, w)
        sinc = np.sinc(np.linalg.norm(w)/np.pi)
        metric = a @ (proj + sinc**2 * (np.eye(2)-proj)) @ a
        h = 1e-5
        jac = np.stack([(embedding(w+h*v)-embedding(w-h*v))/(2*h) for v in a], axis=1)
        assert np.max(abs(metric - jac.T @ jac)) < 1e-9
        cross.append(weight*metric[0, 1])
    mixed = 2*math.pi*math.fsum(cross)
    assert mixed > 0.1
    archive = json.loads((ORIGINAL / "results.json").read_text())
    study = archive["row13_fixed_q_stability_and_dynamics"]
    hessian = study["proper_fixed_q_hessian"]
    assert hessian["strictly_positive_definite"]
    assert hessian["rank1_legendre_identity_rel_err"] < 1e-10
    runs = study["unforced_realtime_symplectic_dynamics"]
    q = {name: row["I3_mean"] for name, row in runs.items() if isinstance(row, dict)}
    assert q["main_fixed_q05_relaxed_perturbed"] == 0.5
    assert q["control1_imposed_above_threshold_Om_1p15_mpi"] > 5
    return {"integrated_mixed_metric": mixed, "I3_means": q}


if __name__ == "__main__":
    result = check()
    (HERE / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("[PASS] P301", result)
