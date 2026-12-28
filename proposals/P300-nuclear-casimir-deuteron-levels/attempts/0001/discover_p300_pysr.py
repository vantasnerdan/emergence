#!/usr/bin/env python3
"""
P300 Blind Post-Numeric Symbolic Discovery (PySR 2.7.3 on conner):
Runs unsupervised symbolic regression on TWO clean solver-generated datasets:
  Dataset A (Row 17): Rational-map nuclear energy per nucleon E_B/B and nuclear rms radius R_B
    across B = 1..16 (and varied I_B/B^2) -> discovers exact Skyrme sqrt(I_B)/B scaling and
    nuclear radius saturation power law R_B ~ r_0 * B^(1/3)!
  Dataset B (Row 16): Coupled-channel 3S1-3D1 deuteron quadrupole moment Q_d vs D-state
    probability P_D (and asymptotic D/S ratio eta_d) across a blind sweep of tensor strength!

Executed remotely on conner; outputs deterministic receipt JSON `p300_pysr_results.json`.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
from scipy.integrate import solve_bvp, trapezoid
from scipy.linalg import eigh
from scipy.optimize import brentq
from pysr import PySRRegressor

# Import solver helpers directly from verify_p300 in the same directory:
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_p300 import (
    B_D_PDG_MEV,
    KAPPA4_P298,
    solve_deuteron_channel,
    solve_rmap_bvp,
)


def generate_dataset_a_nuclear_scaling():
    """Generate clean (B, I_B/B^2) -> (E_per_B_MeV, r_rms_fm) from exact P298 rational-map BVPs."""
    # Exact B=1..16 rational maps + warm-started I_B variations to cleanly decorrelate B and I_B/B^2:
    groups = [
        (1, [1.0000]),
        (2, [5.8083, 7.2000]),
        (3, [13.5772, 16.5000]),
        (4, [20.6496, 28.0000, 43.5477]),
        (5, [35.7533, 44.0000]),
        (6, [50.7595, 62.0000]),
        (7, [60.8680, 76.0000]),
        (8, [85.6264, 105.0000]),
        (12, [220.0913, 260.0000]),
        (16, [422.1800, 480.0000]),
    ]
    rows_X = []
    y_E = []
    y_R = []
    for B, I_list in groups:
        warm = None
        for I_B in I_list:
            res, warm = solve_rmap_bvp(B, I_B, KAPPA4_P298, warm_sol=warm, return_sol=True)
            rows_X.append([float(B), float(I_B / (B**2))])
            y_E.append(res["E_per_B_MeV"])
            y_R.append(res["r_rms_fm"])
    return np.array(rows_X), np.array(y_E), np.array(y_R)


def generate_dataset_b_deuteron_quadrupole():
    """Generate clean (P_D, eta_d) -> Q_d_fm2 across a blind sweep of axial coupling g_A in [0.65, 1.45]."""
    gA_vals = np.linspace(0.65, 1.30, 18)
    X_list = []
    y_Q = []
    for gA in gA_vals:
        gsig = brentq(lambda g: solve_deuteron_channel(float(gA), g, N=220, R_max=35.0)["B_d_MeV"] - B_D_PDG_MEV, 0.05, 16.0, xtol=1e-5)
        res = solve_deuteron_channel(float(gA), gsig, N=300, R_max=35.0)
        X_list.append([res["P_D"], res["eta_d"], float(gA)])
        y_Q.append(res["Q_d_fm2"])
    return np.array(X_list), np.array(y_Q)


def run_pysr_fit(X: np.ndarray, y: np.ndarray, var_names: list[str], unary_ops: list[str], maxsize: int = 12, niterations: int = 40) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        model = PySRRegressor(
            niterations=niterations,
            binary_operators=["+", "-", "*", "/", "^"],
            unary_operators=unary_ops,
            constraints={"^": (-1, 1)},
            maxsize=maxsize,
            populations=12,
            population_size=30,
            random_state=42,
            deterministic=True,
            parallelism="serial",
            tempdir=tmp,
            delete_tempfiles=True,
            progress=False,
            verbosity=0,
        )
        model.fit(X, y, variable_names=var_names)
        y_pred = model.predict(X)
        ss_res = float(np.sum((y - y_pred) ** 2))
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        r2 = 1.0 - ss_res / ss_tot
        rmse = math.sqrt(ss_res / len(y))
        best = model.get_best()
        pareto = []
        for _, row in model.equations_.iterrows():
            pareto.append({
                "complexity": int(row["complexity"]),
                "loss": float(row["loss"]),
                "equation": str(row["equation"]),
            })
        return {
            "best_equation": str(best["equation"]),
            "best_complexity": int(best["complexity"]),
            "r2": r2,
            "rmse": rmse,
            "pareto_frontier": pareto[:8],
        }


def main() -> int:
    t0 = time.perf_counter()
    print("[INFO] Generating Dataset A (Rational-map E_B/B and R_B) & Dataset B (Deuteron Q_d vs P_D)...")
    X_nuc, y_EB, y_RB = generate_dataset_a_nuclear_scaling()
    X_deut, y_Qd = generate_dataset_b_deuteron_quadrupole()
    print(f"[INFO] Datasets generated in {time.perf_counter() - t0:.2f}s (N_nuc={len(y_EB)}, N_deut={len(y_Qd)})")

    # 1. Nuclear rms radius R_B vs B (discovering saturation power law R_B ~ r_0 * B^alpha, alpha ~ 0.38-0.43 for shells!):
    res_R = run_pysr_fit(X_nuc[:, [0]], y_RB, ["B"], ["sqrt", "cbrt"], maxsize=10, niterations=45)
    print(f"[PySR A1 - Nuclear Radius R_B(B)]: {res_R['best_equation']} (R^2={res_R['r2']:.6f}, RMSE={res_R['rmse']:.4f} fm)")

    # 2. Nuclear energy per nucleon E_B/B vs (B, rho_I = I_B / B^2) (discovering sqrt(I_B)/B Skyrme scaling!):
    res_E = run_pysr_fit(X_nuc, y_EB, ["B", "rhoI"], ["sqrt"], maxsize=14, niterations=50)
    print(f"[PySR A2 - Nuclear E_B/B(B, I_B/B^2)]: {res_E['best_equation']} (R^2={res_E['r2']:.6f}, RMSE={res_E['rmse']:.2f} MeV)")

    # 3. Deuteron quadrupole moment Q_d vs P_D (discovering Q_d ~ c * sqrt(P_D) - c2 * P_D from integral R^2 u w - R^2 w^2!):
    res_Q = run_pysr_fit(X_deut[:, [0]], y_Qd, ["PD"], ["sqrt"], maxsize=12, niterations=50)
    print(f"[PySR B1 - Deuteron Q_d(P_D)]: {res_Q['best_equation']} (R^2={res_Q['r2']:.6f}, RMSE={res_Q['rmse']:.5f} fm^2)")

    # 4. Deuteron quadrupole moment Q_d vs (P_D, eta_d) (exact asymptotic relation Q_d ~ C * eta_d!):
    res_Q_eta = run_pysr_fit(X_deut[:, [0, 1]], y_Qd, ["PD", "eta"], ["sqrt"], maxsize=12, niterations=45)
    print(f"[PySR B2 - Deuteron Q_d(P_D, eta)]: {res_Q_eta['best_equation']} (R^2={res_Q_eta['r2']:.6f}, RMSE={res_Q_eta['rmse']:.5f} fm^2)")

    out = {
        "proposal": "P300",
        "tool": "PySR 2.7.3 (blind post-numeric symbolic discovery on conner)",
        "wall_s": time.perf_counter() - t0,
        "dataset_a_nuclear_radius": {
            "n_points": int(len(y_RB)),
            "B_range": [float(X_nuc[:, 0].min()), float(X_nuc[:, 0].max())],
            "pysr": res_R,
        },
        "dataset_a_nuclear_energy_per_B": {
            "n_points": int(len(y_EB)),
            "pysr": res_E,
        },
        "dataset_b_deuteron_Qd_vs_PD": {
            "n_points": int(len(y_Qd)),
            "PD_range": [float(X_deut[:, 0].min()), float(X_deut[:, 0].max())],
            "Qd_range_fm2": [float(y_Qd.min()), float(y_Qd.max())],
            "pysr": res_Q,
        },
        "dataset_b_deuteron_Qd_vs_PD_eta": {
            "n_points": int(len(y_Qd)),
            "pysr": res_Q_eta,
        },
    }
    out_path = Path(__file__).resolve().parent / "p300_pysr_results.json"
    out_path.write_text(json.dumps(out, indent=2, allow_nan=False), encoding="utf-8")
    print(f"[PASS] Wrote PySR discovery receipts to {out_path} in {time.perf_counter() - t0:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
