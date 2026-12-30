#!/usr/bin/env python3
"""
P295 Post-Numeric Symbolic Law Discovery via PySR 2.7.3 (on conner):
  (a) Thin-shell finite-width magnetic moment sweep (x = E/m in [1.01, 4.0], y = mu_z/(q/2m))
      computed numerically from direct 4-spinor angular quadrature of i(alpha_y d_{p_x} - alpha_x d_{p_y})
      -> blindly discovers (2 + 1/x) / (3 * x) = (2*x + 1) / (3*x^2).
  (b) Face-asymmetry contact-shift sweep (eta, y = 10^4 * (C_ep(eta) - C_ep(0)))
      computed from the independent W-weighted P1 FEM generalized eigenproblem (N_KK=120)
      with held-out test eta values {+-0.15, +-0.45, +-0.75, +-0.95}
      -> blindly discovers K_scaled * eta^2, recovering K = 1.1511e-4 MeV^-2 on train & held-out test.
  (c) Numerical radial Hydrogen nS contact shifts (n = 1..6, y = Delta E_{nS} in ueV)
      extracted directly from the Chebyshev spectral radial eigenfunctions
      -> blindly discovers -c / n^3 (c = 1.8972 ueV at matched m_e = 0.5110 MeV).

Single-thread BLAS, deterministic PySR configuration, strict RFC-8259 JSON output.
"""

from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
from pysr import PySRRegressor
from scipy.integrate import trapezoid

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import verify_p295 as vp  # noqa: E402


def extract_pareto_table(model: PySRRegressor) -> list[dict]:
    rows = []
    for _, row in model.equations_.iterrows():
        rows.append({
            "complexity": int(row["complexity"]),
            "loss": float(row["loss"]),
            "score": float(row["score"]),
            "equation": str(row["equation"]),
        })
    return rows


def compute_thin_shell_mu(E_over_m: float) -> float:
    """Numerical 2D S^2 quadrature of m * Re <u^dag i (alpha_y d_{p_x} - alpha_x d_{p_y}) u>."""
    mu_th, w_th = np.polynomial.legendre.leggauss(20)
    sin_th = np.sqrt(1.0 - mu_th**2)
    n_phi = 20
    phi = np.linspace(0.0, 2.0 * math.pi, n_phi, endpoint=False)
    dphi = 2.0 * math.pi / n_phi
    sx = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    sy = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    Z2 = np.zeros((2, 2), dtype=np.complex128)
    ax = np.block([[Z2, sx], [sx, Z2]])
    ay = np.block([[Z2, sy], [sy, Z2]])

    m = 1.0
    p = math.sqrt(E_over_m * E_over_m - 1.0)
    dp = 1e-6 * max(p, 1e-3)

    def u_vec(px: float, py: float, pz: float) -> np.ndarray:
        En = math.sqrt(px * px + py * py + pz * pz + 1.0)
        c1 = math.sqrt((En + 1.0) / (2.0 * En))
        c2 = 1.0 / math.sqrt(2.0 * En * (En + 1.0))
        return np.array([c1, 0.0, c2 * pz, c2 * (px + 1j * py)], dtype=np.complex128)

    acc = 0.0
    for it, ct in enumerate(mu_th):
        st = float(sin_th[it])
        for ph in phi:
            px = p * st * math.cos(float(ph))
            py = p * st * math.sin(float(ph))
            pz = p * float(ct)
            u0 = u_vec(px, py, pz)
            du_x = (u_vec(px + dp, py, pz) - u_vec(px - dp, py, pz)) / (2.0 * dp)
            du_y = (u_vec(px, py + dp, pz) - u_vec(px, py - dp, pz)) / (2.0 * dp)
            acc += float(w_th[it]) * dphi * float((np.vdot(u0, 1j * (ay @ du_x - ax @ du_y))).real) / (4.0 * math.pi)
    return float(m * acc)


def main() -> int:
    t0 = time.perf_counter()

    # -------------------------------------------------------------------------
    # Experiment (a): Thin-shell finite-width (x = E/m, y = mu_z/(q/2m))
    # -------------------------------------------------------------------------
    x_train_a = np.linspace(1.01, 4.0, 35)
    y_train_a = np.array([compute_thin_shell_mu(float(x)) for x in x_train_a], dtype=np.float64)
    x_test_a = np.array([1.03, 1.35, 2.0, 2.75, 3.6], dtype=np.float64)
    y_test_a = np.array([compute_thin_shell_mu(float(x)) for x in x_test_a], dtype=np.float64)

    # -------------------------------------------------------------------------
    # Experiment (b): Face-asymmetry sweep (eta, y = 1e4 * (C_ep(eta) - C_ep(0)))
    #                 computed from independent W-weighted FEM eigenproblem!
    # -------------------------------------------------------------------------
    gp = vp.compute_p282_gauge_params()
    K_exact = gp["K_MeV_inv2"]
    mode = vp.solve_warped_dirac_mode(vp.M_RHO_MEV / vp.U_MEV, n_grid=1001, asym_eps=0.0)
    s_grid = mode["s_grid"]
    rho_V = mode["rho_V"]
    ds_arr = np.diff(s_grid)
    a2_grid = np.cosh(2.5 * s_grid) ** 0.8
    v_cum = np.concatenate([[0.0], np.cumsum(0.5 * (1.0 / a2_grid[:-1] + 1.0 / a2_grid[1:]) * ds_arr)])
    v_signed = v_cum - 0.5 * v_cum[-1]
    rho_B = (1.0 - (v_signed / gp["V_s"]) ** 2) / a2_grid
    rho_B /= trapezoid(rho_B, s_grid)

    fem_0 = vp.solve_fem_kk_tower(s_grid, rho_V, rho_B, 0.0, gp, N_elem=180)
    c0_fem = fem_0["C_ep_kk_sums"]["120"]

    eta_train_b = np.linspace(-1.0, 1.0, 21)
    eta_test_b = np.array([-0.95, -0.75, -0.45, -0.15, 0.15, 0.45, 0.75, 0.95], dtype=np.float64)
    scale_b = 1.0e4  # units of 10^-4 MeV^-2 (order-1 dimensionless target scale)
    y_train_b = np.array(
        [scale_b * (vp.solve_fem_kk_tower(s_grid, rho_V, rho_B, float(e), gp, N_elem=180)["C_ep_kk_sums"]["120"] - c0_fem) for e in eta_train_b],
        dtype=np.float64,
    )
    y_test_b = np.array(
        [scale_b * (vp.solve_fem_kk_tower(s_grid, rho_V, rho_B, float(e), gp, N_elem=180)["C_ep_kk_sums"]["120"] - c0_fem) for e in eta_test_b],
        dtype=np.float64,
    )

    # -------------------------------------------------------------------------
    # Experiment (c): Numerical radial Hydrogen nS shifts (n=1..6, y = Delta E_{nS} in ueV)
    # -------------------------------------------------------------------------
    c0_prim = vp.flux_primitive_C_ep(s_grid, rho_V, rho_B, 0.0, gp)
    hyd_phys = vp.solve_hydrogen_radial_spectrum(vp.M_E_PHYS_MEV, K_exact, c0_prim)
    n_train_c = np.array([row["n"] for row in hyd_phys["s_wave_shifts_n1_to_n6"]], dtype=np.float64)
    y_train_c = np.array([row["dE_asymmetry_turn_ueV_num"] for row in hyd_phys["s_wave_shifts_n1_to_n6"]], dtype=np.float64)
    c_exact_ueV = abs(hyd_phys["asymmetry_turn_dE_1S_ueV"])

    with tempfile.TemporaryDirectory() as tmpdir:
        # Fit (a): (2 + 1/x)/(3x)
        model_a = PySRRegressor(
            niterations=100,
            populations=15,
            population_size=40,
            binary_operators=["+", "-", "*", "/"],
            unary_operators=[],
            maxsize=13,
            random_state=42,
            deterministic=True,
            parallelism="serial",
            tempdir=tmpdir,
            temp_equation_file=True,
            delete_tempfiles=True,
            verbosity=0,
            progress=False,
        )
        model_a.fit(x_train_a.reshape(-1, 1), y_train_a, variable_names=["x"])
        pareto_a = extract_pareto_table(model_a)
        best_a = model_a.get_best()
        pred_train_a = model_a.predict(x_train_a.reshape(-1, 1))
        pred_test_a = model_a.predict(x_test_a.reshape(-1, 1))
        r2_train_a = float(1.0 - np.sum((y_train_a - pred_train_a) ** 2) / np.sum((y_train_a - np.mean(y_train_a)) ** 2))
        r2_test_a = float(1.0 - np.sum((y_test_a - pred_test_a) ** 2) / np.sum((y_test_a - np.mean(y_test_a)) ** 2))
        max_abs_err_test_a = float(np.max(np.abs(pred_test_a - y_test_a)))

        # Fit (b): K_scaled * eta^2
        model_b = PySRRegressor(
            niterations=80,
            populations=15,
            population_size=40,
            binary_operators=["+", "-", "*", "/"],
            unary_operators=[],
            maxsize=10,
            random_state=42,
            deterministic=True,
            parallelism="serial",
            tempdir=tmpdir,
            temp_equation_file=True,
            delete_tempfiles=True,
            verbosity=0,
            progress=False,
        )
        model_b.fit(eta_train_b.reshape(-1, 1), y_train_b, variable_names=["eta"])
        pareto_b = extract_pareto_table(model_b)
        best_b = model_b.get_best()
        pred_train_b = model_b.predict(eta_train_b.reshape(-1, 1))
        pred_test_b = model_b.predict(eta_test_b.reshape(-1, 1))
        r2_train_b = float(1.0 - np.sum((y_train_b - pred_train_b) ** 2) / np.sum((y_train_b - np.mean(y_train_b)) ** 2))
        r2_test_b = float(1.0 - np.sum((y_test_b - pred_test_b) ** 2) / np.sum((y_test_b - np.mean(y_test_b)) ** 2))
        K_discovered = float(model_b.predict(np.array([[1.0]]))[0]) / scale_b
        rel_err_K = abs(K_discovered - K_exact) / K_exact

        # Fit (c): -c / n^3
        model_c = PySRRegressor(
            niterations=100,
            populations=15,
            population_size=40,
            binary_operators=["+", "-", "*", "/"],
            unary_operators=[],
            maxsize=11,
            random_state=42,
            deterministic=True,
            parallelism="serial",
            tempdir=tmpdir,
            temp_equation_file=True,
            delete_tempfiles=True,
            verbosity=0,
            progress=False,
        )
        model_c.fit(n_train_c.reshape(-1, 1), y_train_c, variable_names=["n"])
        pareto_c = extract_pareto_table(model_c)
        best_c = model_c.get_best()
        pred_train_c = model_c.predict(n_train_c.reshape(-1, 1))
        r2_train_c = float(1.0 - np.sum((y_train_c - pred_train_c) ** 2) / np.sum((y_train_c - np.mean(y_train_c)) ** 2))
        # Test extrapolation to unseen n=7, 8!
        n_test_c = np.array([7.0, 8.0], dtype=np.float64)
        y_test_c_exact = -c_exact_ueV / (n_test_c**3)
        pred_test_c = model_c.predict(n_test_c.reshape(-1, 1))
        c_discovered_ueV = float(-model_c.predict(np.array([[1.0]]))[0])
        rel_err_c = abs(c_discovered_ueV - c_exact_ueV) / c_exact_ueV
        max_rel_err_extrap_c = float(np.max(np.abs(pred_test_c - y_test_c_exact) / np.abs(y_test_c_exact)))

    assert r2_test_a > 0.999999
    assert r2_test_b > 0.999999
    assert rel_err_K < 5e-4
    assert r2_train_c > 0.999999
    assert rel_err_c < 5e-4

    elapsed = time.perf_counter() - t0
    out = {
        "proposal": "P295",
        "pysr_version": "2.7.3",
        "runtime_seconds": elapsed,
        "experiment_a_finite_width_magnetic_moment": {
            "description": "Blind PySR discovery on thin-shell 4-spinor sweep (x = E/m in [1.01, 4.0], y = mu_z/(q/2m)); exact law (2 + 1/x)/(3 x)",
            "n_train": int(len(x_train_a)),
            "n_test": int(len(x_test_a)),
            "pysr_best_equation": str(best_a["equation"]),
            "pysr_best_complexity": int(best_a["complexity"]),
            "pysr_best_loss": float(best_a["loss"]),
            "train_r2": r2_train_a,
            "heldout_test_r2": r2_test_a,
            "heldout_test_max_abs_err": max_abs_err_test_a,
            "pred_at_x_2": float(model_a.predict(np.array([[2.0]]))[0]),
            "exact_at_x_2": 5.0 / 12.0,
            "pareto_front": pareto_a,
        },
        "experiment_b_face_asymmetry_quadratic_law": {
            "description": "Blind PySR discovery on FEM W-weighted eigenproblem sweep (eta in [-1, 1], y = 10^4 * (C_ep(eta) - C_ep(0))) with 8 held-out test eta values",
            "n_train": int(len(eta_train_b)),
            "n_test": int(len(eta_test_b)),
            "target_scale_factor": scale_b,
            "exact_K_MeV_inv2": K_exact,
            "pysr_best_equation": str(best_b["equation"]),
            "pysr_best_complexity": int(best_b["complexity"]),
            "pysr_best_loss": float(best_b["loss"]),
            "train_r2": r2_train_b,
            "heldout_test_r2": r2_test_b,
            "pysr_discovered_K_MeV_inv2": K_discovered,
            "rel_err_K_vs_exact": rel_err_K,
            "pareto_front": pareto_b,
        },
        "experiment_c_hydrogen_nS_contact_shift_scaling": {
            "description": "Blind PySR discovery on Chebyshev spectral radial Hydrogen nS shifts (n=1..6, y = Delta E_{nS} in ueV at matched m_e=0.5110 MeV), with unseen extrapolation to n=7,8",
            "n_train": int(len(n_train_c)),
            "exact_c_1S_ueV": c_exact_ueV,
            "pysr_best_equation": str(best_c["equation"]),
            "pysr_best_complexity": int(best_c["complexity"]),
            "pysr_best_loss": float(best_c["loss"]),
            "train_r2": r2_train_c,
            "pysr_discovered_c_1S_ueV": c_discovered_ueV,
            "rel_err_c_vs_exact": rel_err_c,
            "unseen_n7_n8_max_rel_err": max_rel_err_extrap_c,
            "pareto_front": pareto_c,
        },
    }

    out_path = SCRIPT_DIR / "p295_pysr_results.json"
    out_path.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[PASS] PySR 2.7.3 P295 discovery complete in {elapsed:.1f}s -> {out_path}")
    print(f"  Exp (a): {best_a['equation']} (test R^2={r2_test_a:.12f}, max_err={max_abs_err_test_a:.2e}, pred(2)={out['experiment_a_finite_width_magnetic_moment']['pred_at_x_2']:.8f})")
    print(f"  Exp (b): {best_b['equation']} (test R^2={r2_test_b:.12f}, K={K_discovered:.6e} vs {K_exact:.6e}, rel_err={rel_err_K:.2e})")
    print(f"  Exp (c): {best_c['equation']} (train R^2={r2_train_c:.12f}, c={c_discovered_ueV:.6f} vs {c_exact_ueV:.6f} ueV, extrap_err={max_rel_err_extrap_c:.2e})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
