"""Replay the selected P292 correction. See derivation.md for scope."""
import os

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import json
from pathlib import Path
import math
import sys

import numpy as np
from scipy.integrate import quad
from scipy.special import zeta

HERE = Path(__file__).resolve().parent
ORIGINAL = HERE.parent / "0001"

sys.path.insert(0, str(ORIGINAL))
import verify_p292 as gravity


def check():
    s = 0.4 * math.asinh(math.sqrt(1e5 - 1))
    length = quad(lambda t: 1 / gravity.warp_p282(t), -s, s)[0]
    ceiling = 7 * zeta(3) / (4 * length**2)
    results = {}
    for name, profile in (("flat", lambda t: 0.), ("signed", lambda t: t + 0.3)):
        data = gravity.integrate_transfer(profile, s, n=224)
        floor = np.sinh(length * data["p"])**2
        ratios = data["BC"] / floor
        assert np.min(ratios) > 1 - 1e-8
        assert 0 < data["F"] <= ceiling * (1 + 1e-9)
        if name == "flat":
            assert abs(data["F"] / ceiling - 1) < 1e-9
            assert np.all(0.99 * data["B"] * data["C"] < floor)
        else:
            assert data["F"] < ceiling
        results[name] = float(data["F"])
    return {"ceiling": float(ceiling), "integrals": results}


if __name__ == "__main__":
    result = check()
    (HERE / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("[PASS] P292", result)
