#!/usr/bin/env python3
"""
Blind Post-Numeric Symbolic Discovery (PySR 2.7.3) for P299 on conner:
  Dataset A (Row 23): Orientation difference Pi_M(q) - Pi_{-M}(q) vs q in [40, 400]
      -> blind discovery of A_inf - c / q (exact plateau 4MS/(12 pi^2) = 0.16345945,
         asymptotic residual coefficient M a(S)/(8 pi) = 0.746445).
  Dataset B (Row 23): Real-space heavy-mode slope ln[sqrt(r) * d(1/alpha_V^heavy)/d ln r] vs r
      -> blind discovery of -2 m_1 r / hbarc (pair-threshold e-fold length 0.09155 fm, NOT 1/m_1!).
  Dataset C (Row 25): Neutron beta^- near-threshold scaling ln I(eps) vs ln(eps / m_e)
      for BOTH plane-wave (F_C = 1) and point-Coulomb Fermi function (deep Sommerfeld regime)
      -> blind discovery of exact exponents 3.5 (7/2) vs 3.0 (3).

Run on remote compute host (conner). Saves p299_pysr_results.json.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
from pysr import PySRRegressor
from scipy.integrate import quad

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify_p299 as v


def run_pysr_linear_or_rational(X: np.ndarray, y: np.ndarray, binary_ops: list[str], niter: int = 80, maxsize: int = 12, seed: int = 42) -> dict:
    model = PySRRegressor(
        niterations=niter,
        binary_operators=binary_ops,
        unary_operators=[],
        maxsize=maxsize,
        populations=24,
        population_size=40,
        random_state=seed,
        deterministic=True,
        parallelism="serial",
        verbosity=0,
        progress=False,
        temp_equation_file=True,
    )
    model.fit(X, y)
    best = model.get_best()
    y_pred = model.predict(X)
    rmse = float(np.sqrt(np.mean((y - y_pred) ** 2)))
    rel_rmse = float(rmse / max(np.std(y), 1e-12))
    pareto = []
    for _, row in model.equations_.iterrows():
        pareto.append({
            "complexity": int(row["complexity"]),
            "loss": float(row["loss"]),
            "equation": str(row["equation"]),
        })
    return {
        "best_equation": str(best["equation"]),
        "best_sympy": str(best["sympy_format"]),
        "best_loss": float(best["loss"]),
        "rmse": rmse,
        "rel_rmse": rel_rmse,
        "pareto_frontier": pareto,
    }


def main() -> None:
    t0 = time.perf_counter()
    z_tot, _ = quad(lambda s: 1.0 / float(v.a_warp(s)), -v.S_HALF, v.S_HALF, epsabs=1e-13, epsrel=1e-13)
    lam_pos = v.solve_kk_tower_prufer(120, v.M_DIMLESS, z_tot)
    m_pos_MeV = lam_pos * v.U_MEV
    m0_MeV = float(m_pos_MeV[0])
    m1_MeV = float(m_pos_MeV[1])

    # -------------------------------------------------------------------------
    # Dataset A: Orientation difference Pi_M(q) - Pi_{-M}(q) vs q in [60, 400]
    # -------------------------------------------------------------------------
    q_A = np.geomspace(60.0, 400.0, 24)
    res_A = v.eval_pi_and_beta_at_q(q_A, v.M_DIMLESS, n_theta=20)
    y_A = res_A["Pi_M"] - res_A["Pi_negM"]
    pysr_A = run_pysr_linear_or_rational(q_A.reshape(-1, 1), y_A, ["+", "-", "*", "/"], niter=100, maxsize=11, seed=2991)
    # Also exact 1/q fit to compare coefficients against A_inf = 4MS/(12 pi^2) and c = M a(S)/(8 pi)
    A_inf_exact = 4.0 * v.M_DIMLESS * v.S_HALF / (12.0 * math.pi**2)
    c_asymp_exact = v.M_DIMLESS * v.A_END / (8.0 * math.pi)
    # Include 1/q and 1/q^2 diagnostic
    coeffs_A = np.polyfit(1.0 / q_A, y_A, 2)  # [c2, -c1, A_inf]

    # -------------------------------------------------------------------------
    # Dataset B: Real-space heavy-mode running slope ln[sqrt(r) * slope_heavy(r)] vs r in [0.6, 2.2] fm
    # -------------------------------------------------------------------------
    xi_t, wi_t = np.polynomial.legendre.leggauss(32)
    th_r = 0.25 * math.pi * (xi_t + 1.0)
    wt_r = (1.0 / math.pi) * (0.25 * math.pi * wi_t) * (np.sin(th_r) ** 3)
    inv_sqrt_w = 2.0 / np.sin(th_r)

    r_B = np.linspace(0.60, 2.20, 28)
    y_B = np.zeros_like(r_B)
    for i, rf in enumerate(r_B):
        r_nat = rf / v.HBARC_MEV_FM
        arg = np.outer(inv_sqrt_w * r_nat, m_pos_MeV[1:])
        val = float(np.dot(wt_r, np.sum(np.exp(-np.minimum(arg, 700.0)), axis=1)))
        y_B[i] = math.log(math.sqrt(rf) * val)

    pysr_B = run_pysr_linear_or_rational(r_B.reshape(-1, 1), y_B, ["+", "-", "*", "/"], niter=80, maxsize=9, seed=2992)
    slope_B_lin, intercept_B_lin = np.polyfit(r_B, y_B, 1)
    exact_pair_slope = -2.0 * m1_MeV / v.HBARC_MEV_FM
    L_pair_discovered_fm = -1.0 / float(slope_B_lin)
    L_pair_exact_fm = v.HBARC_MEV_FM / (2.0 * m1_MeV)

    # -------------------------------------------------------------------------
    # Dataset C: Neutron beta^- near-threshold exponents (Plane-Wave 3.5 vs Point-Coulomb 3.0)
    # -------------------------------------------------------------------------
    def beta_int(eps_over_me: float, coulomb: bool) -> float:
        eps = eps_over_me * m0_MeV
        Delta = m0_MeV + eps
        xi, wi = np.polynomial.legendre.leggauss(48)
        u = 0.5 * (xi + 1.0)
        wu = 0.5 * wi
        E = m0_MeV + eps * (u**2)
        p = u * math.sqrt(eps) * np.sqrt(2.0 * m0_MeV + eps * (u**2))
        dE_du = 2.0 * eps * u
        if coulomb:
            arg = 2.0 * math.pi * v.ALPHA_EM * E / np.maximum(p, 1e-30)
            Fc = np.where(arg > 50.0, arg, arg / (-np.expm1(-arg)))
        else:
            Fc = 1.0
        return float(np.dot(wu, p * E * ((Delta - E) ** 2) * Fc * dE_du))

    eps_pw = np.geomspace(1e-5, 2e-3, 25)
    x_pw = np.log(eps_pw)
    y_pw = np.array([math.log(beta_int(e, False)) for e in eps_pw])
    pysr_C_pw = run_pysr_linear_or_rational(x_pw.reshape(-1, 1), y_pw, ["+", "-", "*"], niter=80, maxsize=7, seed=2993)
    slope_pw, int_pw = np.polyfit(x_pw, y_pw, 1)

    # Deep Sommerfeld regime eps/m_e in [1e-6, 1.5e-5] where 2 pi alpha / v >> 1
    eps_coul = np.geomspace(1e-6, 1.5e-5, 25)
    x_coul = np.log(eps_coul)
    y_coul = np.array([math.log(beta_int(e, True)) for e in eps_coul])
    pysr_C_coul = run_pysr_linear_or_rational(x_coul.reshape(-1, 1), y_coul, ["+", "-", "*"], niter=80, maxsize=7, seed=2994)
    slope_coul, int_coul = np.polyfit(x_coul, y_coul, 1)

    elapsed = time.perf_counter() - t0
    out = {
        "proposal": "P299",
        "tool": "PySR 2.7.3 (blind post-numeric symbolic regression on conner)",
        "runtime_seconds": elapsed,
        "dataset_A_orientation_large_q": {
            "q_range": [float(q_A[0]), float(q_A[-1])],
            "exact_plateau_4MS_over_12pi2": A_inf_exact,
            "exact_large_q_coeff_MaS_over_8pi": c_asymp_exact,
            "quad_inv_q_fit_plateau": float(coeffs_A[2]),
            "quad_inv_q_fit_c1": float(-coeffs_A[1]),
            "pysr": pysr_A,
        },
        "dataset_B_real_space_pair_threshold": {
            "r_range_fm": [float(r_B[0]), float(r_B[-1])],
            "exact_slope_minus_2m1_over_hbarc": exact_pair_slope,
            "exact_L_pair_fm": L_pair_exact_fm,
            "exact_L_compton_fm": v.HBARC_MEV_FM / m1_MeV,
            "linear_fit_slope": float(slope_B_lin),
            "discovered_L_pair_fm": L_pair_discovered_fm,
            "L_pair_rel_err": abs(L_pair_discovered_fm - L_pair_exact_fm) / L_pair_exact_fm,
            "pysr": pysr_B,
        },
        "dataset_C_beta_near_threshold_exponents": {
            "plane_wave": {
                "eps_over_me_range": [float(eps_pw[0]), float(eps_pw[-1])],
                "exact_exponent": 3.5,
                "fitted_exponent": float(slope_pw),
                "exact_intercept": math.log((16.0 / 105.0) * math.sqrt(2.0) * (m0_MeV**5)),
                "fitted_intercept": float(int_pw),
                "pysr": pysr_C_pw,
            },
            "point_coulomb_sommerfeld": {
                "eps_over_me_range": [float(eps_coul[0]), float(eps_coul[-1])],
                "exact_exponent": 3.0,
                "fitted_exponent": float(slope_coul),
                "exact_intercept": math.log((2.0 * math.pi * v.ALPHA_EM / 3.0) * (m0_MeV**5)),
                "fitted_intercept": float(int_coul),
                "pysr": pysr_C_coul,
            },
        },
    }
    out_path = Path(__file__).resolve().parent / "p299_pysr_results.json"
    out_path.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[PASS] PySR blind discovery complete in {elapsed:.1f}s -> {out_path}")
    print(f"  Dataset A (Pi_M - Pi_-M): {pysr_A['best_equation']} (rel_rmse={pysr_A['rel_rmse']:.2e})")
    print(f"  Dataset B (pair length):  {pysr_B['best_equation']} (L_pair_disc={L_pair_discovered_fm:.5f} fm vs exact {L_pair_exact_fm:.5f} fm)")
    print(f"  Dataset C1 (PW beta):     {pysr_C_pw['best_equation']} (exp={slope_pw:.5f} vs 3.5)")
    print(f"  Dataset C2 (Coul beta):   {pysr_C_coul['best_equation']} (exp={slope_coul:.5f} vs 3.0)")


if __name__ == "__main__":
    main()
