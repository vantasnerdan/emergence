"""Replay the selected P298 correction. See derivation.md for scope."""
import os

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ORIGINAL = HERE.parent / "0001"


def check():
    table = json.loads((ORIGINAL / "results.json").read_text())["meson_tower_and_ksrf"]
    bg = table["p282_background"]
    primary = table["pibeta_constrained_0p0119"]
    control = table["mutation_controls"]["constant_c_same_FA"]
    assert primary["F_A_input"] == control["F_A_input"]
    assert abs(primary["F_A_route_a"] - control["F_A_route_a"]) < 1e-9
    shift = 12 * primary["L9_plus_L10"] * (197.3269804 / bg["f_pi_MeV"])**2
    assert abs(shift - primary["delta_r2_pi_from_d_fm2"]) < 1e-9 and shift > 0
    assert bg["kappa4_minimal"] < primary["rho_pole_term"] < primary["kappa4_local"]
    widths = {row["profile"]: row["gamma_rho_MeV"] for row in (primary, control)}
    assert widths["transgression"] - widths["constant"] > 9
    branches = next(HERE.parents[2].glob("P289-*/attempts/0002/results.json"))
    inp = json.loads(branches.read_text())["branches"]
    assert any(row["k4"] == primary["kappa4_local"] and row["g_omega"] == bg["g_omega_5d_cs"]
               for row in inp.values())
    return {"widths_MeV": widths, "delta_radius_sq_fm2": shift,
            "kappa4": primary["kappa4_local"], "g_omega": bg["g_omega_5d_cs"]}


if __name__ == "__main__":
    result = check()
    (HERE / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("[PASS] P298", result)
