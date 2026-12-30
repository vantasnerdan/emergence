"""Replay the selected P293 correction. See derivation.md for scope."""
import os

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import json
from pathlib import Path
import math
import sys

from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
ORIGINAL = HERE.parent / "0001"

sys.path.insert(0, str(ORIGINAL))
import verify_p293 as cosmos


def check():
    s = cosmos.S_STAR

    def pressure(b):
        return cosmos.evaluate_state(s, b)["dlog_Vd2_dS"]

    assert pressure(5) * pressure(60) < 0
    b = brentq(pressure, 5, 60)
    assert abs(pressure(b)) < 1e-9
    assert pressure(b - 0.1) * pressure(b + 0.1) < 0
    center = cosmos.evaluate_state(s, b)
    z = 1.5 * (center["dD_dS_MeV2"] / center["D_MeV2"])**2
    curvatures = []
    for h in (0.002, 0.001, 0.0005):
        below, above = (cosmos.evaluate_state(s + sign*h, b) for sign in (-1, 1))
        assert below["dlog_Vd2_dS"] < 0 < above["dlog_Vd2_dS"]
        curvatures.append(math.fsum((below["log_Vd2"], above["log_Vd2"],
                                     -2 * center["log_Vd2"])) / h**2)
    assert min(curvatures) > 0 and max(curvatures) - min(curvatures) < 1e-4
    assert z > 0
    return {"root_b_at_fixed_S": b, "curvatures": curvatures,
            "mass_sq_over_H_sq_at_K0": 3 * curvatures[-1] / z}


if __name__ == "__main__":
    result = check()
    (HERE / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("[PASS] P293", result)
