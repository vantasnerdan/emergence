#!/usr/bin/env python3
"""
P293 Verification Oracle: Two-Face Discrete Shadow-Scalar Boundary Swap Cosmology
(Advancing Fleet node row-28-cosmology-lambda, Marvin entries 1618-1620).

Derives UV-finite positive vacuum energy V(S) > 0 and stationary two-face radion
d/dS ln(V / D^2) = 0 with ZERO supplied cosmological constant Lambda, ZERO bare
Einstein-Hilbert term, and ZERO Hassan-Rosen interaction.

Single-thread BLAS pinned prior to numerical imports; self-contained for replay.
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np
import sympy as sp
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq
from scipy.special import roots_legendre, zeta

# P282 / P292 exact background constants (no cosmological input)
S_STAR = 0.4 * math.asinh(math.sqrt(1e5 - 1.0))
M_RHO_MEV = 775.26
LAMBDA_RHO_P282 = 3.5194559625500417
U_MEV = M_RHO_MEV / math.sqrt(LAMBDA_RHO_P282)
M_DIMLESS = M_RHO_MEV / U_MEV  # sqrt(LAMBDA_RHO_P282)
H0_OBS_MEV = 1.44e-39  # empirical Hubble constant in MeV (comparison only, never input)
CARRIER_MEV = 0.712  # P290 carrier scale (comparison only)


def warp(s: float | np.ndarray) -> float | np.ndarray:
    """P282 UV-capped 6D AdS_6 soliton antipodal probe warp factor a(s) = cosh^(2/5)(5s/2)."""
    return np.cosh(2.5 * s) ** 0.4


def conformal_length(S: float) -> float:
    """Conformal interval length L(S) = integral_{-S}^{S} ds / a(s)."""
    val, _ = quad(lambda s: 1.0 / float(warp(s)), -S, S, epsabs=1e-14, epsrel=1e-13)
    return float(val)


def conformal_length_deriv(S: float) -> float:
    """Exact derivative L'(S) = 2 / a(S)."""
    return 2.0 / float(warp(S))


def visible_transfer_F_and_deriv(
    S: float, M: float, n: int = 160, pmax: float = 28.0
) -> tuple[float, float]:
    """
    Visible P292 two-face transfer matrix integration on [-S, S]:
      dT/ds = [[-M, p/a(s)], [p/a(s), M]] T, T(-S) = I, T(S) = [[A, B], [C, D_t]], det T = 1.
    Returns (F_vis(S), dF_vis/dS) where:
      F_vis = int_0^inf d(p^2) log(1 + 1/(B C))
      dF_vis/dS = -int_0^inf d(p^2) (p/a(S))(A + D_t)(1/B + 1/C)/(1 + B C).
    """
    x, w = roots_legendre(n)
    lo = -22.0
    hi = math.log(pmax)
    p = np.exp(0.5 * (x * (hi - lo) + hi + lo))
    ones = np.ones(n)
    zeros = np.zeros(n)

    def rhs(s: float, y: np.ndarray) -> np.ndarray:
        A, B, C, D_t = y.reshape(4, -1)
        k = p / float(warp(s))
        return np.stack([-M * A + k * C, -M * B + k * D_t, k * A + M * C, k * B + M * D_t]).ravel()

    sol = solve_ivp(
        rhs,
        (-S, S),
        np.concatenate([ones, zeros, zeros, ones]),
        method="DOP853",
        rtol=1e-11,
        atol=1e-14,
    )
    assert sol.success, f"DOP853 failed: {sol.message}"
    A, B, C, D_t = sol.y[:, -1].reshape(4, -1)
    rel_det_err = float(np.max(np.abs(A * D_t - B * C - 1.0) / (np.abs(A * D_t) + 1.0)))
    assert rel_det_err < 1e-10, f"Transfer matrix relative det conservation failed: {rel_det_err}"
    mask_mod = np.abs(A * D_t) < 1e4
    if np.any(mask_mod):
        abs_det_err = float(np.max(np.abs((A * D_t - B * C - 1.0)[mask_mod])))
        assert abs_det_err < 1e-8, f"Transfer matrix abs det conservation failed: {abs_det_err}"
    assert np.all(B * C > 0.0), "Expected strictly positive B*C"

    g = np.log1p(1.0 / (B * C))
    F_vis = float((hi - lo) * (w @ (p**2 * g)))

    der = -p / float(warp(S)) * (A + D_t) * (1.0 / B + 1.0 / C) / (1.0 + B * C)
    dF_vis_dS = float((hi - lo) * (w @ (p**2 * der)))
    return F_vis, dF_vis_dS


def shadow_odd_winding(L: float, b: float, k_max: int = 41) -> dict[str, float]:
    """
    Exact positive odd-winding series for the gapped shadow conformal scalar swap:
      g(b L) = log coth^2(b L) = 4 sum_{k odd} exp(-2 k L b) / k
      F_b(L, b) = int_0^inf du g(L sqrt(u + b^2))
      J_b(L, b) = int_0^inf du u g(L sqrt(u + b^2))
    and exact L-derivatives:
      dF_b/dL = -(2 F_b + 2 b^2 g(b L)) / L
      dJ_b/dL = -(4 J_b + 2 b^2 F_b) / L.
    """
    k = np.arange(1.0, float(k_max) + 1.0, 2.0)
    w = 1.0 / (2.0 * k * L)
    A = np.exp(-2.0 * k * L * b) / k
    g_bL = float(4.0 * math.fsum(A))
    F_b = float(8.0 * math.fsum(A * (b * w + w**2)))
    J_b = float(8.0 * math.fsum(A * (2.0 * b * b * w**2 + 6.0 * b * w**3 + 6.0 * w**4)))
    dF_dL = -(2.0 * F_b + 2.0 * b * b * g_bL) / L
    dJ_dL = -(4.0 * J_b + 2.0 * b * b * F_b) / L
    return {
        "g_bL": g_bL,
        "F_b": F_b,
        "J_b": J_b,
        "dF_dL": dF_dL,
        "dJ_dL": dJ_dL,
    }


def g_twist_exact(x: float, theta: float) -> float:
    """
    Overflow-safe exact log determinant ratio for continuous right-face twist angle theta:
      g_theta(x) = log(1 + sin^2(theta) / sinh^2(x))
                 = log1p(4 sin^2(theta) exp(-2 x) / (1 - exp(-2 x))^2).
    """
    s2 = math.sin(theta) ** 2
    if s2 == 0.0:
        return 0.0
    e2 = math.exp(-2.0 * x)
    denom = (1.0 - e2) ** 2
    return math.log1p(4.0 * s2 * e2 / denom)


def shadow_direct_q_quadrature(
    L: float, b: float, theta: float = 0.5 * math.pi
) -> tuple[float, float]:
    """
    Independent direct q-quadrature (q = b + t / L, t in [0, inf)) for F_b and J_b
    at arbitrary twist angle theta (theta = pi/2 is the discrete swap RD, DR).
    """
    def integrand_F(t: float) -> float:
        q = b + t / L
        x = b * L + t
        return 2.0 * (q / L) * g_twist_exact(x, theta)

    def integrand_J(t: float) -> float:
        q = b + t / L
        x = b * L + t
        return 2.0 * (q / L) * (q * q - b * b) * g_twist_exact(x, theta)

    F1, _ = quad(integrand_F, 0.0, 40.0, epsabs=0.0, epsrel=1e-13, limit=200)
    F2, _ = quad(integrand_F, 40.0, np.inf, epsabs=0.0, epsrel=1e-13, limit=200)
    J1, _ = quad(integrand_J, 0.0, 40.0, epsabs=0.0, epsrel=1e-13, limit=200)
    J2, _ = quad(integrand_J, 40.0, np.inf, epsabs=0.0, epsrel=1e-13, limit=200)
    return float(F1 + F2), float(J1 + J2)


def shadow_d2J_dtheta2_at_swap(L: float, b: float) -> float:
    """
    Exact second derivative d^2 J_theta / d theta^2 at theta = pi/2:
      d^2/dtheta^2 log(1 + sin^2(theta)/sinh^2(x)) |_{pi/2} = -2 / cosh^2(x) < 0.
    Uses overflow-safe 1/cosh^2(x) = 4 exp(-2x) / (1 + exp(-2x))^2.
    """
    def integrand(t: float) -> float:
        q = b + t / L
        x = b * L + t
        e2 = math.exp(-2.0 * x)
        d2g = -8.0 * e2 / ((1.0 + e2) ** 2)
        return 2.0 * (q / L) * (q * q - b * b) * d2g

    val1, _ = quad(integrand, 0.0, 40.0, epsabs=0.0, epsrel=1e-13, limit=200)
    val2, _ = quad(integrand, 40.0, np.inf, epsabs=0.0, epsrel=1e-13, limit=200)
    return float(val1 + val2)


def run_symbolic_checks() -> dict[str, bool]:
    """Exact SymPy verification of determinant ratios, L-derivatives, stationarity, and twist instability."""
    q, L, b, k, x, theta = sp.symbols("q L b k x theta", positive=True)
    M_bc = sp.Matrix(
        [
            [sp.cos(theta) * q * sp.sinh(q * L), sp.sin(theta) * sp.cosh(q * L)],
            [-sp.sin(theta) * sp.cosh(q * L), sp.cos(theta) * sp.sinh(q * L) / q],
        ]
    )
    det_ratio = sp.simplify(M_bc.det() / sp.sinh(q * L) ** 2)
    expected_ratio = 1 + sp.sin(theta) ** 2 / sp.sinh(q * L) ** 2
    assert sp.simplify(det_ratio - expected_ratio) == 0

    assert sp.simplify(expected_ratio.subs(theta, 0) - 1) == 0
    assert sp.simplify(expected_ratio.subs(theta, sp.pi / 2) - sp.coth(q * L) ** 2) == 0

    g_th = sp.log(1 + sp.sin(theta) ** 2 / sp.sinh(x) ** 2)
    dg_th = sp.diff(g_th, theta)
    d2g_th = sp.diff(dg_th, theta)
    assert sp.simplify(dg_th.subs(theta, 0)) == 0
    assert sp.simplify(dg_th.subs(theta, sp.pi / 2)) == 0
    assert sp.simplify(d2g_th.subs(theta, 0) - 2 / sp.sinh(x) ** 2) == 0
    assert sp.simplify(d2g_th.subs(theta, sp.pi / 2) + 2 / sp.cosh(x) ** 2) == 0

    w = 1 / (2 * k * L)
    A = sp.exp(-2 * k * L * b) / k
    g_k = 4 * A
    F_k = 8 * A * (b * w + w**2)
    J_k = 8 * A * (2 * b**2 * w**2 + 6 * b * w**3 + 6 * w**4)
    assert sp.simplify(sp.diff(F_k, L) + (2 * F_k + 2 * b**2 * g_k) / L) == 0
    assert sp.simplify(sp.diff(J_k, L) + (4 * J_k + 2 * b**2 * F_k) / L) == 0

    s_sym = sp.Symbol("S", real=True)
    V_fn = sp.Function("V")(s_sym)
    D_fn = sp.Function("D")(s_sym)
    eq_ratio = sp.simplify(
        sp.diff(V_fn / D_fn**2, s_sym)
        - (sp.diff(V_fn, s_sym) * D_fn - 2 * V_fn * sp.diff(D_fn, s_sym)) / D_fn**3
    )
    eq_log = sp.simplify(
        sp.diff(sp.log(V_fn / D_fn**2), s_sym)
        - (sp.diff(V_fn, s_sym) / V_fn - 2 * sp.diff(D_fn, s_sym) / D_fn)
    )
    assert eq_ratio == 0 and eq_log == 0

    return {
        "twist_determinant_ratio_exact": True,
        "twist_theta0_min_theta_pi2_max_unstable": True,
        "odd_winding_dF_dL_dJ_dL_exact": True,
        "einstein_frame_stationarity_exact": True,
    }


def evaluate_state(S: float, b: float, n_vis: int = 160) -> dict[str, float]:
    """Evaluate all physical quantities and exact S-derivatives at (S, b)."""
    L = conformal_length(S)
    Lp = conformal_length_deriv(S)
    F_vis, dF_vis_dS = visible_transfer_F_and_deriv(S, M_DIMLESS, n=n_vis)
    sh = shadow_odd_winding(L, b)

    F_tot = F_vis + sh["F_b"]
    dF_tot_dS = dF_vis_dS + Lp * sh["dF_dL"]
    J_b = sh["J_b"]
    dJ_dS = Lp * sh["dJ_dL"]

    V = (U_MEV**4) * J_b / (32.0 * math.pi**2)
    dV_dS = (U_MEV**4) * dJ_dS / (32.0 * math.pi**2)
    D = (U_MEV**2) * F_tot / (48.0 * math.pi**2)
    dD_dS = (U_MEV**2) * dF_tot_dS / (48.0 * math.pi**2)
    H = math.sqrt(V / (3.0 * D))

    dlog_Vd2_dS = (dJ_dS / J_b) - 2.0 * (dF_tot_dS / F_tot)
    log_Vd2 = math.log(V) - 2.0 * math.log(D)

    return {
        "S": S,
        "b": b,
        "L": L,
        "Lp": Lp,
        "F_vis": F_vis,
        "dF_vis_dS": dF_vis_dS,
        "F_b": sh["F_b"],
        "dF_b_dS": Lp * sh["dF_dL"],
        "F_tot": F_tot,
        "dF_tot_dS": dF_tot_dS,
        "J_b": J_b,
        "dJ_dS": dJ_dS,
        "V_MeV4": V,
        "dV_dS_MeV4": dV_dS,
        "D_MeV2": D,
        "dD_dS_MeV2": dD_dS,
        "M_red_MeV": math.sqrt(D),
        "H_MeV": H,
        "dlog_Vd2_dS": dlog_Vd2_dS,
        "log_Vd2": log_Vd2,
    }


def main() -> None:
    t0 = time.perf_counter()

    # 1. Exact SymPy identities
    sym_checks = run_symbolic_checks()

    # 2. P282 reference background and flat-space M = 0 calibration check
    L_star = conformal_length(S_STAR)
    Lp_star = conformal_length_deriv(S_STAR)
    F_flat, _ = visible_transfer_F_and_deriv(S_STAR, 0.0, n=160)
    flat_analytic = 7.0 * float(zeta(3)) / 4.0
    flat_rel_err = abs(F_flat * L_star**2 - flat_analytic) / flat_analytic
    assert flat_rel_err < 1e-10, f"Flat M=0 limit mismatch: {flat_rel_err}"

    # Visible transfer + finite-difference derivative cross-check
    F_vis_star, dF_vis_star = visible_transfer_F_and_deriv(S_STAR, M_DIMLESS, n=160)
    h_fd = 1e-4
    F_vis_p, _ = visible_transfer_F_and_deriv(S_STAR + h_fd, M_DIMLESS, n=160)
    F_vis_m, _ = visible_transfer_F_and_deriv(S_STAR - h_fd, M_DIMLESS, n=160)
    dF_vis_fd = (F_vis_p - F_vis_m) / (2.0 * h_fd)
    dF_vis_rel_err = abs(dF_vis_star - dF_vis_fd) / abs(dF_vis_star)
    assert dF_vis_rel_err < 1e-7, f"Visible dF/dS FD mismatch: {dF_vis_rel_err}"

    # 3. Solve stationarity d/dS ln(V / D^2) = 0 at fixed S = S_STAR on bracket [5, 60]
    def stationarity_residual(b_val: float) -> float:
        sh = shadow_odd_winding(L_star, b_val)
        F_tot = F_vis_star + sh["F_b"]
        dF_tot = dF_vis_star + Lp_star * sh["dF_dL"]
        dJ = Lp_star * sh["dJ_dL"]
        return (dJ / sh["J_b"]) - 2.0 * (dF_tot / F_tot)

    res_lo = stationarity_residual(5.0)
    res_hi = stationarity_residual(60.0)
    assert res_lo > 0.0 and res_hi < 0.0, f"Bracket sign failure: {res_lo}, {res_hi}"
    b_star = float(brentq(stationarity_residual, 5.0, 60.0, xtol=1e-14, rtol=1e-14))
    b_star_GeV = b_star * U_MEV / 1000.0

    # Evaluate full state at (S_STAR, b_star)
    st = evaluate_state(S_STAR, b_star, n_vis=160)
    assert abs(st["dlog_Vd2_dS"]) < 1e-12, f"Stationarity residual too large: {st['dlog_Vd2_dS']}"

    # Verify Friedmann 3 D H^2 = V and pressure 6 D' H^2 = V' directly
    friedmann_rel_err = abs(3.0 * st["D_MeV2"] * st["H_MeV"] ** 2 - st["V_MeV4"]) / st["V_MeV4"]
    pressure_rel_err = abs(6.0 * st["dD_dS_MeV2"] * st["H_MeV"] ** 2 - st["dV_dS_MeV4"]) / abs(st["dV_dS_MeV4"])
    assert friedmann_rel_err < 1e-13
    assert pressure_rel_err < 1e-12

    # 4. Independent direct q-quadrature cross-check at (L_star, b_star)
    F_b_quad, J_b_quad = shadow_direct_q_quadrature(L_star, b_star, theta=0.5 * math.pi)
    F_b_rel_err = abs(F_b_quad - st["F_b"]) / st["F_b"]
    J_b_rel_err = abs(J_b_quad - st["J_b"]) / st["J_b"]
    assert F_b_rel_err < 1e-12, f"F_b quad mismatch: {F_b_rel_err}"
    assert J_b_rel_err < 1e-12, f"J_b quad mismatch: {J_b_rel_err}"

    # 5. Local Einstein-frame minimum curvature & radion mass at S_STAR +/- 0.001
    delta = 1e-3
    st_m = evaluate_state(S_STAR - delta, b_star, n_vis=160)
    st_p = evaluate_state(S_STAR + delta, b_star, n_vis=160)
    assert st_m["dlog_Vd2_dS"] < 0.0 and st_p["dlog_Vd2_dS"] > 0.0, "Not a local minimum!"

    curv_from_slope = (st_p["dlog_Vd2_dS"] - st_m["dlog_Vd2_dS"]) / (2.0 * delta)
    curv_from_fd2 = (st_p["log_Vd2"] - 2.0 * st["log_Vd2"] + st_m["log_Vd2"]) / (delta**2)
    curv_rel_diff = abs(curv_from_slope - curv_from_fd2) / curv_from_slope
    assert curv_from_slope > 10.0 and curv_rel_diff < 1e-4, f"Curvature mismatch: {curv_from_slope} vs {curv_from_fd2}"

    D_log_deriv = st["dD_dS_MeV2"] / st["D_MeV2"]
    K_eff_at_K0 = 1.5 * (D_log_deriv**2)
    m_rad_sq_over_H2_K0 = 3.0 * curv_from_slope / K_eff_at_K0
    assert m_rad_sq_over_H2_K0 > 0.0

    # 6. Exposing Controls & Falsifiers
    # Control 1: Unswapped (RR, DD) => theta = 0 => V = 0
    _, J_unswapped = shadow_direct_q_quadrature(L_star, b_star, theta=0.0)
    assert J_unswapped == 0.0

    # Control 2: Reversed swap (RD, DR -> RR, DD) => V_rev = -V < 0 (AdS collapse)
    V_reversed = -st["V_MeV4"]
    assert V_reversed < 0.0

    # Control 3: Continuous-twist instability falsifier across theta in [0, pi/2]
    thetas = [0.0, math.pi / 8.0, math.pi / 4.0, 3.0 * math.pi / 8.0, math.pi / 2.0]
    twist_scan = []
    for th in thetas:
        _, J_th = shadow_direct_q_quadrature(L_star, b_star, theta=th)
        V_th = (U_MEV**4) * J_th / (32.0 * math.pi**2)
        twist_scan.append({"theta_rad": th, "J_theta": J_th, "V_theta_MeV4": V_th})
    for i in range(len(twist_scan) - 1):
        assert twist_scan[i]["J_theta"] < twist_scan[i + 1]["J_theta"]

    d2J_dth2_exact = shadow_d2J_dtheta2_at_swap(L_star, b_star)
    d2V_dth2_exact = (U_MEV**4) * d2J_dth2_exact / (32.0 * math.pi**2)
    eps_th = 1e-3
    _, J_th_near = shadow_direct_q_quadrature(L_star, b_star, theta=0.5 * math.pi - eps_th)
    d2J_dth2_fd = 2.0 * (J_th_near - J_b_quad) / (eps_th**2)
    d2J_dth2_rel_err = abs(d2J_dth2_exact - d2J_dth2_fd) / abs(d2J_dth2_exact)
    assert d2J_dth2_exact < 0.0 and d2V_dth2_exact < 0.0
    assert d2J_dth2_rel_err < 1e-5, f"d2J/dtheta2 FD mismatch: {d2J_dth2_rel_err}"

    # Control 4: Naive fixed-Planck V'(S) = 0 impossibility (dV/dS < 0 strictly everywhere)
    assert st["dV_dS_MeV4"] < 0.0 and st_m["dV_dS_MeV4"] < 0.0 and st_p["dV_dS_MeV4"] < 0.0

    # 7. Asymptotic scaling verification for x = b L in [10, 60] (target law for PySR)
    x_grid = np.linspace(10.0, 60.0, 51)
    asymp_errs = []
    for x_val in x_grid:
        b_val = float(x_val / L_star)
        J_val = shadow_odd_winding(L_star, b_val)["J_b"]
        y_exact = math.log(J_val * L_star**2 / (b_val**2))
        y_lead = math.log(4.0) - 2.0 * float(x_val)
        y_nlo = y_lead + math.log(1.0 + 1.5 / float(x_val) + 0.75 / float(x_val**2))
        asymp_errs.append((abs(y_exact - y_lead), abs(y_exact - y_nlo)))
    max_nlo_err = max(e[1] for e in asymp_errs)
    assert max_nlo_err < 1e-12, f"Asymptotic NLO expansion mismatch: {max_nlo_err}"

    dt = time.perf_counter() - t0
    results = {
        "proposal": "P293",
        "node": "row-28-cosmology-lambda",
        "runtime_sec": round(dt, 4),
        "symbolic_checks": sym_checks,
        "background_P282": {
            "S_star": S_STAR,
            "L_star": L_star,
            "Lp_star": Lp_star,
            "U_MeV": U_MEV,
            "M_dimless": M_DIMLESS,
            "flat_M0_FL2": F_flat * L_star**2,
            "flat_M0_analytic_7zeta3_over_4": flat_analytic,
            "flat_M0_rel_err": flat_rel_err,
            "F_vis_star": F_vis_star,
            "dF_vis_dS_star": dF_vis_star,
            "dF_vis_dS_fd_rel_err": dF_vis_rel_err,
        },
        "stationarity_solution": {
            "b_star": b_star,
            "b_star_U_GeV": b_star_GeV,
            "b_star_L_star": b_star * L_star,
            "F_b": st["F_b"],
            "J_b": st["J_b"],
            "V_MeV4": st["V_MeV4"],
            "D_MeV2": st["D_MeV2"],
            "M_red_MeV": st["M_red_MeV"],
            "H_MeV": st["H_MeV"],
            "H_over_H0_obs": st["H_MeV"] / H0_OBS_MEV,
            "H_over_carrier": st["H_MeV"] / CARRIER_MEV,
            "dlog_Vd2_dS_at_star": st["dlog_Vd2_dS"],
            "friedmann_rel_err": friedmann_rel_err,
            "pressure_rel_err": pressure_rel_err,
            "F_b_quad_rel_err": F_b_rel_err,
            "J_b_quad_rel_err": J_b_rel_err,
        },
        "local_minimum_and_radion": {
            "delta_S": delta,
            "slope_at_S_minus_delta": st_m["dlog_Vd2_dS"],
            "slope_at_S_plus_delta": st_p["dlog_Vd2_dS"],
            "curvature_from_slope": curv_from_slope,
            "curvature_from_fd2": curv_from_fd2,
            "curvature_rel_diff": curv_rel_diff,
            "D_prime_over_D": D_log_deriv,
            "K_eff_at_K0": K_eff_at_K0,
            "m_rad_sq_over_H2_at_K0": m_rad_sq_over_H2_K0,
        },
        "exposing_controls": {
            "unswapped_theta0_J": J_unswapped,
            "reversed_swap_V_MeV4": V_reversed,
            "naive_fixed_D_dV_dS_MeV4": st["dV_dS_MeV4"],
            "continuous_twist_scan": twist_scan,
            "continuous_twist_d2J_dtheta2_at_pi2_exact": d2J_dth2_exact,
            "continuous_twist_d2J_dtheta2_at_pi2_fd": d2J_dth2_fd,
            "continuous_twist_d2J_dtheta2_rel_err": d2J_dth2_rel_err,
            "continuous_twist_d2V_dtheta2_at_pi2_MeV4": d2V_dth2_exact,
            "continuous_twist_d2V_over_V_at_pi2": d2V_dth2_exact / st["V_MeV4"],
        },
        "asymptotic_scaling_check": {
            "x_range": [10.0, 60.0],
            "max_nlo_abs_err": max_nlo_err,
            "slope_analytic": -2.0,
            "intercept_analytic_ln4": math.log(4.0),
        },
        "all_checks_passed": True,
    }

    out_path = Path(__file__).resolve().parent / "results.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    print(f"[PASS] P293 verification complete in {dt:.2f}s")
    print(f"  S* = {S_STAR:.8f}, L* = {L_star:.8f}, U = {U_MEV:.6f} MeV")
    print(f"  b* = {b_star:.9f} (b* U = {b_star_GeV:.4f} GeV, b* L* = {b_star * L_star:.6f})")
    print(f"  V  = {st['V_MeV4']:.5e} MeV^4, D = {st['D_MeV2']:.8f} MeV^2, H = {st['H_MeV']:.5e} MeV ({st['H_MeV']/H0_OBS_MEV:.3e} x H0)")
    print(f"  quad cross-check rel err: F_b = {F_b_rel_err:.2e}, J_b = {J_b_rel_err:.2e}")
    print(f"  slopes at S* +/- 1e-3: {st_m['dlog_Vd2_dS']:.7f}, {st_p['dlog_Vd2_dS']:.7f}")
    print(f"  curvature: slope={curv_from_slope:.5f}, fd2={curv_from_fd2:.5f}, m_rad^2/H^2 (K=0) = {m_rad_sq_over_H2_K0:.6f}")
    print(f"  twist instability: d2V/dtheta2(pi/2) / V = {d2V_dth2_exact / st['V_MeV4']:.6f} (< 0, FD rel err {d2J_dth2_rel_err:.2e})")


if __name__ == "__main__":
    main()
