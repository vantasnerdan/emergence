"""Replay P295 scope corrections against the preserved first attempt."""
import json
import math
import os
from pathlib import Path

os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")

import sys

import numpy as np
from scipy.integrate import cumulative_trapezoid, trapezoid

here = Path(__file__).resolve().parent
old = here.parent / "0001"
sys.path.insert(0, str(old))
import verify_p295 as model

p290 = here.parents[2] / "P290-warped-dirac-and-charge" / "attempts" / "0001" / "results.json"
inputs = json.loads(p290.read_text())["pillar1_warped_dirac_electron"]
gp = model.compute_p282_gauge_params()
K = gp["K_MeV_inv2"]
report = {}
for branch, bulk, target in [
    ("hadronic", inputs["zero_fit_M_rho"]["M_dimless"], -154.85),
    ("matched", inputs["electron_matched"]["M_e_dimless"], -57.33),
]:
    mode = model.solve_warped_dirac_mode(bulk)
    s, rho = mode["s_grid"], mode["rho_V"]
    inv_a2 = np.cosh(2.5 * s)**(-0.8)
    v = cumulative_trapezoid(inv_a2, s, initial=0)
    v -= 0.5 * v[-1]
    proton = (1 - (v/gp["V_s"])**2) * inv_a2
    proton /= trapezoid(proton, s)
    c0 = model.flux_primitive_C_ep(s, rho, proton, 0, gp)
    c1 = model.flux_primitive_C_ep(s, rho, proton, 1, gp)
    assert abs(c1 - c0 - K) < 1e-13
    fem = model.solve_fem_kk_tower(s, rho, proton, 0, gp, N_elem=240)
    assert abs(fem["C_ep_kk_sums"]["120"]/c0 - 1) < 2e-4
    mass = mode["m0_MeV"]
    hyd = model.solve_hydrogen_radial_spectrum(mass, K, c0)
    turn = hyd["asymmetry_turn_dnu_2S_minus_2P_MHz"]
    assert abs(turn - target) < 0.1
    report[branch] = dict(mass_MeV=mass, C0=float(c0), turn_MHz=turn,
                          baseline_MHz=hyd["symmetric_baseline_dnu_2S_minus_2P_MHz_p290_p282"])
assert abs(report["matched"]["mass_MeV"] - model.M_E_PHYS_MEV) < 1e-7
assert not math.isclose(report["matched"]["C0"], report["hadronic"]["C0"], rel_tol=1e-3)

here.joinpath("results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
print("[PASS] P295 attempt 0002", report)
