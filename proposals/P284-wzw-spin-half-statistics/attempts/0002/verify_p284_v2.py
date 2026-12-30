"""Replay the selected P284 correction. See derivation.md for scope."""
import os

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ORIGINAL = HERE.parent / "0001"


def check():
    data = json.loads((Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "exchange_gpu.json").read_text())
    assert data["self_checks"]["passed"]
    exchange = data["exchange_7b"]
    lifts = {}
    for name, target in [("exch_1_N80", 1), ("exch_2_N80", 2),
                         ("pair_B2_N64", 2), ("pair_B2_N80", 2),
                         ("pair_B2_alt_N80", 6), ("exch_backtrack_N80", 0)]:
        row = exchange[name]
        lift = row["Gamma_WZW_unit_over_pi"]
        assert abs(row["Gamma_WZW_unit_im"]) < 1e-10
        assert abs(lift - target) < 1e-3
        assert row["phase_re"] * (-1)**target > 0.999
        lifts[name] = lift
    for n in (64, 80):
        assert abs(data["relaxations"][f"B2_N{n}"]["B_tet"] - 2) < 1e-4
    assert abs(lifts["pair_B2_N80"] - 2) < abs(lifts["pair_B2_N64"] - 2)
    assert abs(lifts["pair_B2_N80"] - 2**2) > 1
    assert abs(data["rotation_7a"]["rot_2pi_B2_N80"]["Gamma_WZW_unit_over_pi"] - 4) < 0.01
    return lifts


if __name__ == "__main__":
    result = check()
    if len(sys.argv) == 1:
        (HERE / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("[PASS] P284", result)
