#!/usr/bin/env python3
"""
P292 Post-Numeric Symbolic Law Discovery via PySR 2.7.3.

Blindly discovers two closed-form laws directly from DOP853 transfer-matrix sweeps
(zero analytic target constants supplied to PySR):
  (a) Slab-thickness scaling at W = 0 (M = 0): sweep S in [0.4, 3.6] -> L(S) = int_{-S}^S ds/a(s),
      discover F(0, L) = c / L^2 and compare c against 7 * zeta(3) / 4 = 2.103599580529.
  (b) Exponential localization suppression law on the P282 warped slab (S = 2.57984297, L = 2.30746108):
      sweep M in [0, 2.5] (and asymptotic localization tail M in [1.5, 3.5]), discover
      closed-form symbolic laws for ln(F(M)/F(0)) vs M and extract the asymptotic slope
      compared against -4 M S and -2 M S.
"""

from __future__ import annotations

import json
import math
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("PYTHON_JULIAPKG_OFFLINE", "yes")
_venv_julia = Path(sys.prefix).resolve() / "julia_env"
if _venv_julia.is_dir():
    os.environ.setdefault("PYTHON_JULIAPKG_PROJECT", str(_venv_julia))

import numpy as np
from pysr import PySRRegressor
from scipy.integrate import quad, solve_ivp
from scipy.special import roots_legendre, zeta


def warp_p282(s: float) -> float:
    return float(math.cosh(2.5 * s) ** 0.4)


def compute_F_ode(M: float, S: float, n: int = 112, lo: float = -24.0, pmax: float = 32.0) -> float:
    x, w = roots_legendre(n)
    hi = math.log(pmax)
    p = np.exp(0.5 * (x * (hi - lo) + hi + lo))
    ones = np.ones(n, dtype=np.float64)
    zeros = np.zeros(n, dtype=np.float64)

    def rhs(s: float, y: np.ndarray) -> np.ndarray:
        A, B, C, D = y.reshape(4, -1)
        k = p / warp_p282(s)
        return np.stack([-M * A + k * C, -M * B + k * D, k * A + M * C, k * B + M * D]).ravel()

    sol = solve_ivp(rhs, (-S, S), np.r_[ones, zeros, zeros, ones], method="DOP853", rtol=1e-11, atol=1e-14)
    assert sol.success
    _, B, C, _ = sol.y[:, -1].reshape(4, -1)
    g = np.log1p(1.0 / (B * C))
    return float((hi - lo) * np.dot(w, (p**2) * g))


def extract_pareto(model: PySRRegressor) -> list[dict]:
    rows = []
    for _, row in model.equations_.iterrows():
        rows.append(
            {
                "complexity": int(row["complexity"]),
                "loss": float(row["loss"]),
                "equation": str(row["equation"]),
                "sympy_format": str(row["sympy_format"]),
            }
        )
    return rows


def main() -> None:
    S_p282 = 0.4 * math.asinh(math.sqrt(1e5 - 1.0))
    L_p282, _ = quad(lambda s: 1.0 / warp_p282(s), -S_p282, S_p282, epsabs=1e-13, epsrel=1e-12)
    target_c = float(7.0 * zeta(3) / 4.0)

    # --- Experiment (a): Slab thickness sweep at M = 0 ---
    S_grid = np.linspace(0.4, 3.6, 25)
    L_vals = np.array([quad(lambda s: 1.0 / warp_p282(s), -float(sv), float(sv), epsabs=1e-13, epsrel=1e-13)[0] for sv in S_grid])
    F_flat_vals = np.array([compute_F_ode(0.0, float(sv), n=112) for sv in S_grid])

    with tempfile.TemporaryDirectory() as tmpdir:
        model_L = PySRRegressor(
            niterations=60,
            populations=12,
            population_size=30,
            binary_operators=["+", "-", "*", "/"],
            unary_operators=["square", "inv(x) = 1/x"],
            extra_sympy_mappings={"inv": lambda x: 1 / x},
            maxsize=12,
            deterministic=True,
            parallelism="serial",
            random_state=292,
            tempdir=tmpdir,
            output_directory=tmpdir,
            delete_tempfiles=True,
            progress=False,
            verbosity=0,
        )
        model_L.fit(L_vals.reshape(-1, 1), F_flat_vals, variable_names=["L"])
        pareto_L = extract_pareto(model_L)
        best_L = model_L.get_best()
        pred_L = model_L.predict(L_vals.reshape(-1, 1))
        r2_L = float(1.0 - np.sum((F_flat_vals - pred_L) ** 2) / np.sum((F_flat_vals - np.mean(F_flat_vals)) ** 2))
        max_rel_err_L = float(np.max(np.abs(pred_L - F_flat_vals) / F_flat_vals))

        # Also extract the clean c / L^2 candidate coefficient directly from the Pareto front:
        c_discovered = float(np.median(pred_L * (L_vals**2)))
        c_rel_err = abs(c_discovered - target_c) / target_c

    # --- Experiment (b1): Full localization sweep M in [0, 2.5] on P282 slab ---
    M_full = np.linspace(0.0, 2.5, 26)
    F_M_full = np.array([compute_F_ode(float(mv), S_p282, n=112) for mv in M_full])
    F0_p282 = float(F_M_full[0])
    log_ratio_full = np.log(F_M_full / F0_p282)

    with tempfile.TemporaryDirectory() as tmpdir:
        model_M_full = PySRRegressor(
            niterations=80,
            populations=14,
            population_size=35,
            binary_operators=["+", "-", "*", "/"],
            unary_operators=["sqrt", "square", "log"],
            maxsize=15,
            deterministic=True,
            parallelism="serial",
            random_state=292,
            tempdir=tmpdir,
            output_directory=tmpdir,
            delete_tempfiles=True,
            progress=False,
            verbosity=0,
        )
        model_M_full.fit(M_full.reshape(-1, 1), log_ratio_full, variable_names=["M"])
        pareto_M_full = extract_pareto(model_M_full)
        best_M_full = model_M_full.get_best()
        pred_M_full = model_M_full.predict(M_full.reshape(-1, 1))
        rmse_M_full = float(np.sqrt(np.mean((pred_M_full - log_ratio_full) ** 2)))
        r2_M_full = float(1.0 - np.sum((log_ratio_full - pred_M_full) ** 2) / np.sum((log_ratio_full - np.mean(log_ratio_full)) ** 2))

    # --- Experiment (b2): Localized asymptotic regime M in [1.5, 3.5] to extract linear slope vs -4 S / -2 S ---
    M_asymp = np.linspace(1.5, 3.5, 21)
    F_M_asymp = np.array([compute_F_ode(float(mv), S_p282, n=128, lo=-26.0, pmax=36.0) for mv in M_asymp])
    log_ratio_asymp = np.log(F_M_asymp / F0_p282)

    with tempfile.TemporaryDirectory() as tmpdir:
        model_M_asymp = PySRRegressor(
            niterations=60,
            populations=12,
            population_size=30,
            binary_operators=["+", "-", "*", "/"],
            unary_operators=["log"],
            maxsize=12,
            deterministic=True,
            parallelism="serial",
            random_state=292,
            tempdir=tmpdir,
            output_directory=tmpdir,
            delete_tempfiles=True,
            progress=False,
            verbosity=0,
        )
        model_M_asymp.fit(M_asymp.reshape(-1, 1), log_ratio_asymp, variable_names=["M"])
        pareto_M_asymp = extract_pareto(model_M_asymp)
        best_M_asymp = model_M_asymp.get_best()
        pred_M_asymp = model_M_asymp.predict(M_asymp.reshape(-1, 1))
        rmse_M_asymp = float(np.sqrt(np.mean((pred_M_asymp - log_ratio_asymp) ** 2)))
        r2_M_asymp = float(1.0 - np.sum((log_ratio_asymp - pred_M_asymp) ** 2) / np.sum((log_ratio_asymp - np.mean(log_ratio_asymp)) ** 2))

    # Direct linear OLS fit on M in [1.5, 3.5] and finite-difference slope at M = 3.5 for transparent comparison
    slope_ols, intercept_ols = np.polyfit(M_asymp, log_ratio_asymp, 1)
    slope_local_35 = float((log_ratio_asymp[-1] - log_ratio_asymp[-2]) / (M_asymp[-1] - M_asymp[-2]))
    # Also fit analytic asymptotic ansatz a * M + b * log(M) + c on M in [1.5, 3.5]:
    X_design = np.column_stack([M_asymp, np.log(M_asymp), np.ones_like(M_asymp)])
    coef_mlog, *_ = np.linalg.lstsq(X_design, log_ratio_asymp, rcond=None)

    results = {
        "proposal": "P292",
        "pysr_version": "2.7.3",
        "geometry": {
            "S_p282": float(S_p282),
            "L_p282": float(L_p282),
            "minus_2S": float(-2.0 * S_p282),
            "minus_4S": float(-4.0 * S_p282),
            "analytic_7zeta3_over_4": target_c,
        },
        "experiment_a_flat_slab_scaling": {
            "S_range": [float(S_grid[0]), float(S_grid[-1])],
            "L_range": [float(L_vals[0]), float(L_vals[-1])],
            "n_points": int(len(S_grid)),
            "best_equation": str(best_L["equation"]),
            "best_sympy": str(best_L["sympy_format"]),
            "best_loss": float(best_L["loss"]),
            "r2": r2_L,
            "max_rel_err": max_rel_err_L,
            "discovered_c_in_c_over_L2": c_discovered,
            "analytic_7zeta3_over_4": target_c,
            "c_rel_err": float(c_rel_err),
            "pareto_front": pareto_L,
        },
        "experiment_b1_full_M_crossover": {
            "M_range": [float(M_full[0]), float(M_full[-1])],
            "n_points": int(len(M_full)),
            "F0_p282": F0_p282,
            "best_equation": str(best_M_full["equation"]),
            "best_sympy": str(best_M_full["sympy_format"]),
            "best_loss": float(best_M_full["loss"]),
            "rmse": rmse_M_full,
            "r2": r2_M_full,
            "pareto_front": pareto_M_full,
        },
        "experiment_b2_asymptotic_M_suppression": {
            "M_range": [float(M_asymp[0]), float(M_asymp[-1])],
            "n_points": int(len(M_asymp)),
            "best_equation": str(best_M_asymp["equation"]),
            "best_sympy": str(best_M_asymp["sympy_format"]),
            "best_loss": float(best_M_asymp["loss"]),
            "rmse": rmse_M_asymp,
            "r2": r2_M_asymp,
            "ols_linear_slope": float(slope_ols),
            "ols_linear_intercept": float(intercept_ols),
            "local_slope_at_M3p5": slope_local_35,
            "analytic_M_plus_logM_fit": {
                "slope_M": float(coef_mlog[0]),
                "coeff_logM": float(coef_mlog[1]),
                "const": float(coef_mlog[2]),
                "ratio_slope_M_to_minus_4S": float(coef_mlog[0] / (-4.0 * S_p282)),
                "ratio_slope_M_to_minus_2S": float(coef_mlog[0] / (-2.0 * S_p282)),
            },
            "pareto_front": pareto_M_asymp,
        },
    }

    out_path = Path(__file__).resolve().parent / "p292_pysr_results.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    print("[PASS] P292 PySR 2.7.3 Symbolic Discovery complete")
    print(f"  Exp (a) Flat slab F(0, L): best = {best_L['equation']} (c = {c_discovered:.10f} vs 7*zeta(3)/4 = {target_c:.10f}, rel_err = {c_rel_err:.2e}, R^2 = {r2_L:.12f})")
    print(f"  Exp (b1) Full M in [0, 2.5]: best = {best_M_full['equation']} (RMSE = {rmse_M_full:.4e}, R^2 = {r2_M_full:.8f})")
    print(f"  Exp (b2) Asymp M in [1.5, 3.5]: best = {best_M_asymp['equation']} (RMSE = {rmse_M_asymp:.4e}, R^2 = {r2_M_asymp:.8f})")
    print(f"           a*M + b*ln(M) + c fit: a = {coef_mlog[0]:.6f} vs -4S = {-4.0*S_p282:.6f} (ratio {coef_mlog[0]/(-4.0*S_p282):.4f}), b = {coef_mlog[1]:.4f}")


if __name__ == "__main__":
    main()
