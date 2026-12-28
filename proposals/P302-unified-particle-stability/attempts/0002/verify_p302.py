"""Replay P302 scope corrections against the preserved first attempt."""
import json
import math
import os
from pathlib import Path

os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")

import sys

from scipy.optimize import brentq
from scipy.special import spherical_jn

here = Path(__file__).resolve().parent
old = here.parent / "0001"
sys.path.insert(0, str(old))
import verify_p302 as model

roots = {0: math.pi, 1: brentq(lambda x: spherical_jn(1, x), math.pi, 1.5 * math.pi)}
report = {}
benchmarks = json.loads((old / "results.json").read_text())["sector1_baryon_soliton_stability"]["benchmarks"]
for name, k4 in [("P282", model.K4_P282), ("P298", model.K4_P298)]:
    rows = []
    for ell, radius, n in [(1, 8, 180), (1, 10, 200), (0, 9, 160)]:
        bvp = model.solve_baryon_bvp(k4, model.G_W, rmax=radius)
        solve = model.assemble_k0_hessian if ell == 1 else model.assemble_k1_hessian
        h = solve(bvp["sol"], k4, model.G_W, N=n, rmax=radius)
        assert h["n_negative_modes"] == 0
        omega = h["omega_min_MeV" if ell == 1 else "omega1_MeV"]
        floor = math.hypot(model.M_PI_MEV, model.FP_MEV * roots[ell] / radius)
        swapped = math.hypot(model.M_PI_MEV, model.FP_MEV * roots[1 - ell] / radius)
        assert abs(omega - floor) < 0.1 < abs(omega - swapped)
        rows.append(dict(K=1-ell, ell=ell, R=radius, omega_MeV=omega, free_floor_MeV=floor))
    assert rows[0]["omega_MeV"] > rows[1]["omega_MeV"] > model.M_PI_MEV
    for suffix in ["plus5pct", "minus5pct"]:
        run = benchmarks[name]["realtime_verlet_" + suffix]
        assert not run["blew_up_or_collapsed"] and run["t_end"] == 40.5
        assert run["max_B_quad_drift"] < 1e-5 and run["max_E_rel_drift"] < 1e-5
        assert run["rB_min_u"] > 0.8 * run["rB_init_u"]
    report[name] = rows

here.joinpath("results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
print("[PASS] P302 attempt 0002", report)
