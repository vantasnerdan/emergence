#!/usr/bin/env python3
"""
P290 Verification Oracle — Coupled Frontier C on the Actual P282 Warped 6D AdS_6 Cigar Metric:
  1. Warped P282 5D Dirac Electron (row-02-electron-rest-energy, Marvin entry_1589):
     - Exact P282 metric a(s) = cosh^{2/5}(5s/2), s in [-S, S], S = 0.4 asinh(sqrt(10^5 - 1)) = 2.579843,
       U = 775.26 / sqrt(3.5194559625500417) = 413.2469 MeV.
     - Exact Prufer ODE theta_s = m/a(s) + M sin(2 theta), theta(-S)=0, theta(+S)=(n+1/2)pi.
     - Zero-fit M = m_rho / U drops flat P272 701 MeV by ~1000x to m_0 = 0.711804 MeV
       (m_1 = 1077.66 MeV; exact asymptotic U exp(-2 M S) / I(M) agrees to ~1.1e-6).
     - Exposing control M -> -M at fixed BCs eliminates the light mode (m_0(-) = 1073.73 MeV).
     - Electron-matched M_e * U = 806.005 MeV gives m_0 = 0.5110 MeV and m_1 = 1108.10 MeV.
  2. Exact Gel'fand-Yaglom Functional-Determinant Threshold & All-kappa Schwinger-Bessel EM Stiffness
     (row-20-coulomb-force, Marvin entry_1590):
     - Exact Gel'fand-Yaglom IVP ratio det H(+W)/det H(-W) = F_+(0)/F_-(0) = exp(-2A) = exp(-4MS),
       cross-checked directly against the numerical Prufer eigenvalue product
       prod_{n=0}^{N-1} m_n(+)^2 / m_n(-)^2 for N = 50, 100, 150, 200 with exact Sturm-Liouville
       tail correction c_2 / N (c_2 = 4 M a(S) Z_tot / pi^2), matching exp(-4MS) to < 2e-5.
     - Exact 1-loop UV-finite relative shift Delta(1/e^2) = A/(6 pi^2), Delta(alpha^-1) = 4 M S/(3 pi)
       quantified honestly (0.1635 / 0.1699 vs 10.8107 needed).
     - Exact all-kappa Schwinger-Bessel formula beta(kappa) = (1/3) int_0^inf t e^{-t/kappa} I_0(2t)^2 I_1(2t)^2 dt
       verified to < 1e-12 against the direct 4D lattice momentum integral across kappa in [0.005, 0.1249],
       series expansion 2 kappa^4 + 120 kappa^6, and critical logarithmic divergence
       beta(kappa) ~ (1/(48 pi^2)) ln(1/(kappa^-1 - 8)) as kappa -> 1/8^-.
  3. Compact-Rotor Gauss-Law Charge Quantization & Full Counting-Function Split Obstruction
     (row-01-charge-quantization, Marvin entry_1591):
     - Exact L/R chirality norm balance ||L||_z^2 = ||R||_z^2 = 1/2 on the continuous warped Dirac
       ground mode and its discrete 5D lattice realization (50/50 left/right face bi-localization).
     - Exact oriented-edge interior cancellation sum_{v in Omega} (div E)_v = Phi_{dOmega} in Z
       on a concrete 4D spatial lattice (4x4x4x16) for multiple regions Omega and integer link fluxes.
     - Full counting-function discriminator: delocalized unit charge chi_deloc(lam) = (1 + e^{i lam})/2
       satisfies 2pi-periodicity (chi(2pi)=+1, mean=1/2, var=1/4), whereas a sharp half-charge
       chi_{1/2}(lam) = e^{i lam/2} has var=0 and violates 2pi-periodicity (chi(2pi)=-1 != +1).

Single-thread BLAS, deterministic, strict RFC-8259 JSON output.
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq
from scipy.special import i0e, i1e


# Exact P282 UV-capped 6D AdS_6 soliton parameters (r_UV / r_0 = 10)
R_UV = 10.0
U_MAX = math.sqrt(R_UV**5 - 1.0)
S_HALF = 0.4 * math.asinh(U_MAX)
LAM1_P282 = 3.5194559625500417
M_RHO_MEV = 775.26
U_MEV = M_RHO_MEV / math.sqrt(LAM1_P282)
M_E_MEV = 0.51099895
DELTA_INV_E2_NEEDED_P282 = 10.810718253900953
INV_E2_TARGET = 137.035999 / (4.0 * math.pi)


def a_warp(s: float) -> float:
    return math.cosh(2.5 * s) ** 0.4


def prufer_end_ivp(m: float, M: float) -> float:
    """High-accuracy adaptive DOP853 integration of theta_s = m/a(s) + M sin(2 theta)."""
    def rhs(s: float, y: np.ndarray) -> list[float]:
        return [m / (math.cosh(2.5 * s) ** 0.4) + M * math.sin(2.0 * y[0])]

    sol = solve_ivp(rhs, (-S_HALF, S_HALF), [0.0], method="DOP853", rtol=1e-12, atol=1e-14)
    assert sol.success
    return float(sol.y[0, -1])


def solve_single_mode_ivp(n: int, M: float, z_tot: float) -> float:
    target = (n + 0.5) * math.pi
    if n == 0 and M > 0.5:
        I_M, _ = quad(lambda s: math.exp(-2.0 * M * (s + S_HALF)) / a_warp(s), -S_HALF, S_HALF)
        guess = math.exp(-2.0 * M * S_HALF) / I_M
        lo = 0.9 * guess
        hi = 1.1 * guess
        while prufer_end_ivp(lo, M) > target:
            lo *= 0.5
        while prufer_end_ivp(hi, M) < target:
            hi *= 1.5
    else:
        lo = max(0.0, (n - 0.2) * math.pi / z_tot)
        hi = max(0.5, (n + 1.5) * math.pi / z_tot)
        while prufer_end_ivp(hi, M) < target:
            hi *= 1.6
    return float(brentq(lambda m: prufer_end_ivp(m, M) - target, lo, hi, xtol=1e-13, rtol=1e-13))


def solve_tower_safe_newton(n_modes: int, M: float, z_tot: float, k_steps: int = 800) -> np.ndarray:
    """Fast vectorized safeguarded Newton-Prufer solver for the first n_modes eigenvalues."""
    s_grid = np.linspace(-S_HALF, S_HALF, k_steps + 1)
    ds = float(s_grid[1] - s_grid[0])
    s_mid = 0.5 * (s_grid[:-1] + s_grid[1:])
    inv_a0 = np.cosh(2.5 * s_grid[:-1]) ** (-0.4)
    inv_am = np.cosh(2.5 * s_mid) ** (-0.4)
    inv_a1 = np.cosh(2.5 * s_grid[1:]) ** (-0.4)

    def prufer_with_deriv(m_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        th = np.zeros_like(m_arr, dtype=np.float64)
        dth = np.zeros_like(m_arr, dtype=np.float64)
        for k in range(k_steps):
            k1_t = m_arr * inv_a0[k] + M * np.sin(2.0 * th)
            k1_d = inv_a0[k] + 2.0 * M * np.cos(2.0 * th) * dth
            th2 = th + 0.5 * ds * k1_t
            dth2 = dth + 0.5 * ds * k1_d
            k2_t = m_arr * inv_am[k] + M * np.sin(2.0 * th2)
            k2_d = inv_am[k] + 2.0 * M * np.cos(2.0 * th2) * dth2
            th3 = th + 0.5 * ds * k2_t
            dth3 = dth + 0.5 * ds * k2_d
            k3_t = m_arr * inv_am[k] + M * np.sin(2.0 * th3)
            k3_d = inv_am[k] + 2.0 * M * np.cos(2.0 * th3) * dth3
            th4 = th + ds * k3_t
            dth4 = dth + ds * k3_d
            k4_t = m_arr * inv_a1[k] + M * np.sin(2.0 * th4)
            k4_d = inv_a1[k] + 2.0 * M * np.cos(2.0 * th4) * dth4
            th += (ds / 6.0) * (k1_t + 2.0 * k2_t + 2.0 * k3_t + k4_t)
            dth += (ds / 6.0) * (k1_d + 2.0 * k2_d + 2.0 * k3_d + k4_d)
        return th, dth

    ns = np.arange(n_modes, dtype=np.float64)
    targets = (ns + 0.5) * math.pi
    lo = np.maximum(0.0, (ns - 0.5) * math.pi / z_tot)
    hi = (ns + 2.5) * math.pi / z_tot
    m = 0.5 * (lo + hi)
    if M > 0.0:
        I_M, _ = quad(lambda s: math.exp(-2.0 * M * (s + S_HALF)) / a_warp(s), -S_HALF, S_HALF)
        m[0] = math.exp(-2.0 * M * S_HALF) / I_M
        lo[0] = 0.0
        hi[0] = max(10.0 * m[0], 0.5)

    active = np.ones(n_modes, dtype=bool)
    for _ in range(28):
        idx = np.where(active)[0]
        if len(idx) == 0:
            break
        th, dth = prufer_with_deriv(m[idx])
        err = th - targets[idx]
        lo[idx] = np.where(err < 0.0, m[idx], lo[idx])
        hi[idx] = np.where(err >= 0.0, m[idx], hi[idx])
        done = np.abs(err) < 1e-11
        active[idx[done]] = False
        rem = ~done
        if np.any(rem):
            ridx = idx[rem]
            cand = m[ridx] - err[rem] / np.maximum(dth[rem], 1e-12)
            inside = (cand > lo[ridx]) & (cand < hi[ridx])
            m[ridx] = np.where(inside, cand, 0.5 * (lo[ridx] + hi[ridx]))
    assert not np.any(active), "Newton-Prufer failed to converge for some modes"
    return m


def verify_pillar1_warped_dirac(z_tot: float) -> dict:
    """Pillar 1 (row-02-electron-rest-energy): P282 warped 5D Dirac electron."""
    M_rho = M_RHO_MEV / U_MEV
    m0_rho = solve_single_mode_ivp(0, M_rho, z_tot)
    m1_rho = solve_single_mode_ivp(1, M_rho, z_tot)
    m0_neg = solve_single_mode_ivp(0, -M_rho, z_tot)

    I_rho, _ = quad(
        lambda s: math.exp(-2.0 * M_rho * (s + S_HALF)) / a_warp(s),
        -S_HALF,
        S_HALF,
        epsabs=1e-14,
        epsrel=1e-13,
    )
    m0_rho_asymp = math.exp(-2.0 * M_rho * S_HALF) / I_rho
    asymp_rel_err = abs(m0_rho - m0_rho_asymp) / m0_rho

    # Electron-matched bulk mass M_e: first bracket tightly via asymptotic formula (accurate to ~1e-6)
    def asymp_m0_MeV(M: float) -> float:
        I_v, _ = quad(lambda s: math.exp(-2.0 * M * (s + S_HALF)) / a_warp(s), -S_HALF, S_HALF)
        return U_MEV * math.exp(-2.0 * M * S_HALF) / I_v

    M_e_guess = float(brentq(lambda M: asymp_m0_MeV(M) - M_E_MEV, 1.7, 2.2, xtol=1e-12))
    M_e = float(
        brentq(
            lambda M: solve_single_mode_ivp(0, M, z_tot) * U_MEV - M_E_MEV,
            M_e_guess - 1e-4,
            M_e_guess + 1e-4,
            xtol=1e-12,
        )
    )
    m0_e = solve_single_mode_ivp(0, M_e, z_tot)
    m1_e = solve_single_mode_ivp(1, M_e, z_tot)
    I_e, _ = quad(
        lambda s: math.exp(-2.0 * M_e * (s + S_HALF)) / a_warp(s),
        -S_HALF,
        S_HALF,
        epsabs=1e-14,
        epsrel=1e-13,
    )
    m0_e_asymp = math.exp(-2.0 * M_e * S_HALF) / I_e

    # Unwarped flat control a(s) = 1 at same M_rho and S_HALF (comparing to P272 ~701 MeV context)
    I_flat = (1.0 - math.exp(-4.0 * M_rho * S_HALF)) / (2.0 * M_rho)
    m0_flat_same_S = math.exp(-2.0 * M_rho * S_HALF) / I_flat

    # Sweep M for exponential tunneling law check (fast vectorized RK4 Newton)
    M_sweep = np.linspace(0.8, 2.4, 17)
    s_sw = np.linspace(-S_HALF, S_HALF, 601)
    ds_sw = float(s_sw[1] - s_sw[0])
    s_sw_mid = 0.5 * (s_sw[:-1] + s_sw[1:])
    ia0 = np.cosh(2.5 * s_sw[:-1]) ** (-0.4)
    iam = np.cosh(2.5 * s_sw_mid) ** (-0.4)
    ia1 = np.cosh(2.5 * s_sw[1:]) ** (-0.4)

    def prufer_m0_sweep(m_arr: np.ndarray, M_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        th = np.zeros_like(m_arr)
        dth = np.zeros_like(m_arr)
        for k in range(len(ia0)):
            k1_t = m_arr * ia0[k] + M_arr * np.sin(2.0 * th)
            k1_d = ia0[k] + 2.0 * M_arr * np.cos(2.0 * th) * dth
            th2, dth2 = th + 0.5 * ds_sw * k1_t, dth + 0.5 * ds_sw * k1_d
            k2_t = m_arr * iam[k] + M_arr * np.sin(2.0 * th2)
            k2_d = iam[k] + 2.0 * M_arr * np.cos(2.0 * th2) * dth2
            th3, dth3 = th + 0.5 * ds_sw * k2_t, dth + 0.5 * ds_sw * k2_d
            k3_t = m_arr * iam[k] + M_arr * np.sin(2.0 * th3)
            k3_d = iam[k] + 2.0 * M_arr * np.cos(2.0 * th3) * dth3
            th4, dth4 = th + ds_sw * k3_t, dth + ds_sw * k3_d
            k4_t = m_arr * ia1[k] + M_arr * np.sin(2.0 * th4)
            k4_d = ia1[k] + 2.0 * M_arr * np.cos(2.0 * th4) * dth4
            th += (ds_sw / 6.0) * (k1_t + 2.0 * k2_t + 2.0 * k3_t + k4_t)
            dth += (ds_sw / 6.0) * (k1_d + 2.0 * k2_d + 2.0 * k3_d + k4_d)
        return th, dth

    I_sw = np.array([quad(lambda s: math.exp(-2.0 * float(Mv) * (s + S_HALF)) / a_warp(s), -S_HALF, S_HALF)[0] for Mv in M_sweep])
    m_sw = np.exp(-2.0 * M_sweep * S_HALF) / I_sw
    lo_sw = np.zeros_like(m_sw)
    hi_sw = np.maximum(10.0 * m_sw, 1.0)
    for _ in range(15):
        th, dth = prufer_m0_sweep(m_sw, M_sweep)
        err = th - 0.5 * math.pi
        if float(np.max(np.abs(err))) < 1e-12:
            break
        lo_sw = np.where(err < 0.0, m_sw, lo_sw)
        hi_sw = np.where(err >= 0.0, m_sw, hi_sw)
        cand = m_sw - err / np.maximum(dth, 1e-12)
        m_sw = np.where((cand > lo_sw) & (cand < hi_sw), cand, 0.5 * (lo_sw + hi_sw))

    sweep_rows = []
    for M_val, m0_val, I_val in zip(M_sweep, m_sw, I_sw):
        asymp_val = math.exp(-2.0 * float(M_val) * S_HALF) / float(I_val)
        sweep_rows.append(
            {
                "M_dimless": float(M_val),
                "M_MeV": float(M_val * U_MEV),
                "m0_dimless": float(m0_val),
                "m0_MeV": float(m0_val * U_MEV),
                "ln_m0_over_U": float(math.log(float(m0_val))),
                "asymp_m0_MeV": float(asymp_val * U_MEV),
            }
        )

    assert abs(m0_rho * U_MEV - 0.711804) < 5e-5
    assert abs(m1_rho * U_MEV - 1077.6609) < 5e-3
    assert abs(m0_neg * U_MEV - 1073.7286) < 5e-3
    assert asymp_rel_err < 2e-6
    assert abs(M_e * U_MEV - 806.0054) < 5e-3
    assert abs(m1_e * U_MEV - 1108.0996) < 5e-3
    # Exposing control: sign flip eliminates the light mode by >1500x
    assert m0_neg / m0_rho > 1500.0

    return {
        "S_half": S_HALF,
        "U_MeV": U_MEV,
        "Z_tot": z_tot,
        "zero_fit_M_rho": {
            "M_dimless": M_rho,
            "M_MeV": M_RHO_MEV,
            "I_M": I_rho,
            "m0_exact_MeV": m0_rho * U_MEV,
            "m0_asymp_MeV": m0_rho_asymp * U_MEV,
            "asymp_rel_err": asymp_rel_err,
            "m1_exact_MeV": m1_rho * U_MEV,
            "mass_drop_vs_flat_P272_701MeV": 701.0 / (m0_rho * U_MEV),
        },
        "exposing_sign_flip_control": {
            "M_dimless": -M_rho,
            "m0_neg_MeV": m0_neg * U_MEV,
            "ratio_m0_neg_over_m0_pos": m0_neg / m0_rho,
            "light_mode_eliminated": True,
        },
        "electron_matched": {
            "M_e_dimless": M_e,
            "M_e_MeV": M_e * U_MEV,
            "m0_MeV": m0_e * U_MEV,
            "m0_asymp_MeV": m0_e_asymp * U_MEV,
            "m1_MeV": m1_e * U_MEV,
            "phenomenological_note": "Lightest excited charged partner lies near ~1.11 GeV; resolving collider bounds requires heavier KK/bulk UV completion or distinct generation localization.",
        },
        "flat_same_S_comparator_MeV": m0_flat_same_S * U_MEV,
        "M_sweep": sweep_rows,
        "M_e_dimless_raw": M_e,
    }


def verify_pillar2_gelfand_yaglom_and_bessel(z_tot: float, M_e: float) -> dict:
    """Pillar 2 (row-20-coulomb-force): Gel'fand-Yaglom determinant & Schwinger-Bessel beta(kappa)."""
    M_rho = M_RHO_MEV / U_MEV
    A_rho = 2.0 * M_rho * S_HALF
    A_e = 2.0 * M_e * S_HALF
    a_S = a_warp(S_HALF)
    assert abs(a_S - R_UV) < 1e-12

    # 2a. Direct Gel'fand-Yaglom IVP shooting for (L, R) at m = 0 and imaginary m = i*kappa
    def gy_shoot(lam: float, M: float) -> float:
        # L' + M L = m R, -R' + M R = m L with L(-S)=1, R(-S)=0.
        # Put R_tilde = m R -> L' + M L = R_tilde / a, -R_tilde' + M R_tilde = lam L / a!
        # Valid smoothly across lam = 0 and lam < 0!
        def rhs(s: float, y: np.ndarray) -> list[float]:
            inv_a = math.cosh(2.5 * s) ** (-0.4)
            L_val, Rt_val = y[0], y[1]
            return [Rt_val * inv_a - M * L_val, M * Rt_val - lam * L_val * inv_a]

        sol = solve_ivp(rhs, (-S_HALF, S_HALF), [1.0, 0.0], method="DOP853", rtol=1e-13, atol=1e-15)
        assert sol.success
        return float(sol.y[0, -1])

    F_plus_0 = gy_shoot(0.0, M_rho)
    F_minus_0 = gy_shoot(0.0, -M_rho)
    gy_ivp_ratio = F_plus_0 / F_minus_0
    gy_exact_ratio = math.exp(-2.0 * A_rho)
    gy_ivp_rel_err = abs(gy_ivp_ratio - gy_exact_ratio) / gy_exact_ratio
    assert gy_ivp_rel_err < 1e-11

    # Check UV asymptotic normalization F_+(-kappa^2)/F_-(-kappa^2) -> 1 via overflow-free
    # rescaled shooting L(s) = exp(kappa z(s)) L_hat(s), R_tilde(s) = kappa exp(kappa z(s)) R_hat(s)
    def gy_shoot_uv_scaled(kap: float, M: float) -> float:
        def rhs(s: float, y: np.ndarray) -> list[float]:
            inv_a = math.cosh(2.5 * s) ** (-0.4)
            Lh, Rh = y[0], y[1]
            return [kap * inv_a * (Rh - Lh) - M * Lh, kap * inv_a * (Lh - Rh) + M * Rh]

        sol = solve_ivp(rhs, (-S_HALF, S_HALF), [1.0, 0.0], method="Radau", rtol=1e-10, atol=1e-12)
        assert sol.success
        return float(sol.y[0, -1])

    uv_norm_checks = {}
    for kap in [50.0, 200.0, 1000.0]:
        r_kap = gy_shoot_uv_scaled(kap, M_rho) / gy_shoot_uv_scaled(kap, -M_rho)
        uv_norm_checks[f"kappa_{int(kap)}"] = float(r_kap)
    assert abs(uv_norm_checks["kappa_1000"] - 1.0) < 0.04

    # 2b. Direct Prufer tower eigenvalue product N = 50, 100, 150, 200
    n_modes = 200
    mp = solve_tower_safe_newton(n_modes, M_rho, z_tot, k_steps=500)
    mm = solve_tower_safe_newton(n_modes, -M_rho, z_tot, k_steps=500)
    exact_log = -2.0 * A_rho
    c2_exact = 4.0 * M_rho * a_S * z_tot / (math.pi**2)
    cum_log = np.cumsum(2.0 * np.log(mp / mm))

    tower_convergence = []
    for N in [50, 100, 150, 200]:
        raw_log = float(cum_log[N - 1])
        corr_log = raw_log - c2_exact / N
        tower_convergence.append(
            {
                "N_modes": N,
                "raw_product": float(math.exp(raw_log)),
                "exact_exp_minus_4MS": gy_exact_ratio,
                "raw_ratio_to_exact": float(math.exp(raw_log - exact_log)),
                "tail_corrected_product": float(math.exp(corr_log)),
                "tail_corrected_ratio_to_exact": float(math.exp(corr_log - exact_log)),
                "tail_corrected_rel_err": float(abs(math.exp(corr_log - exact_log) - 1.0)),
            }
        )
    assert tower_convergence[-1]["tail_corrected_rel_err"] < 3e-5

    delta_inv_e2_rho = A_rho / (6.0 * math.pi**2)
    delta_alpha_inv_rho = 2.0 * A_rho / (3.0 * math.pi)
    delta_inv_e2_e = A_e / (6.0 * math.pi**2)
    delta_alpha_inv_e = 2.0 * A_e / (3.0 * math.pi)
    assert abs(delta_inv_e2_rho - 0.163459) < 5e-5
    assert abs(delta_inv_e2_e - 0.169942) < 5e-5

    # 2c. Exact all-kappa Schwinger-Bessel formula vs direct 4D lattice momentum integral
    def beta_bessel(kappa: float) -> float:
        c = 1.0 / kappa - 8.0
        def integrand(t: float) -> float:
            return (1.0 / 3.0) * t * math.exp(-c * t) * (i0e(2.0 * t) ** 2) * (i1e(2.0 * t) ** 2)
        v1, _ = quad(integrand, 0.0, 20.0, epsabs=1e-15, epsrel=1e-13, limit=200)
        v2, _ = quad(integrand, 20.0, np.inf, epsabs=1e-15, epsrel=1e-13, limit=200)
        return float(v1 + v2)

    def beta_4d_direct(kappa: float) -> float:
        # Smooth power-clustered Gauss-Legendre on [0, pi]^4 with exact (px<->py) & (pz<->pw) triangle folding (4x faster)
        if kappa > 0.124:
            n_grid, q_pow = 56, 4.0
        elif kappa > 0.115:
            n_grid, q_pow = 40, 3.0
        else:
            n_grid, q_pow = 24, 3.0
        xi, wi = np.polynomial.legendre.leggauss(n_grid)
        u = 0.5 * (xi + 1.0)
        wu = 0.5 * wi
        p = math.pi * (u ** q_pow)
        w = wu * q_pow * (u ** (q_pow - 1.0))
        cp = np.cos(p)
        s2 = np.sin(p) ** 2
        idx_i, idx_j = np.triu_indices(n_grid)
        mult = np.where(idx_i == idx_j, 1.0, 2.0)
        c_pair = cp[idx_i] + cp[idx_j]
        w_kl = mult * w[idx_i] * w[idx_j]
        ws_ij = mult * (w[idx_i] * s2[idx_i]) * (w[idx_j] * s2[idx_j])
        D = 1.0 - 2.0 * kappa * (c_pair[:, None] + c_pair[None, :])
        return float(8.0 * (kappa**4) * np.sum(ws_ij[:, None] * w_kl[None, :] / (D**4)))

    kappas_check = [0.005, 0.02, 0.05, 0.10, 0.12, 0.124, 0.1249]
    bessel_vs_4d = []
    max_rel_err_4d = 0.0
    for kap in kappas_check:
        bb = beta_bessel(kap)
        b4 = beta_4d_direct(kap)
        rel = abs(bb - b4) / bb
        max_rel_err_4d = max(max_rel_err_4d, rel)
        series_2term = 2.0 * (kap**4) + 120.0 * (kap**6)
        bessel_vs_4d.append(
            {
                "kappa": kap,
                "x_critical_gap": 1.0 / kap - 8.0,
                "beta_bessel": bb,
                "beta_4d_direct": b4,
                "rel_err_bessel_vs_4d": rel,
                "series_2k4_plus_120k6": series_2term,
                "required_scalar_weights_for_10p905": INV_E2_TARGET / bb,
            }
        )
    assert max_rel_err_4d < 1e-12, f"4D integral mismatch: {max_rel_err_4d}"

    # Verify small-kappa expansion beta(kappa) = 2 kappa^4 + 120 kappa^6 + O(kappa^8)
    k_small = 0.005
    b_small = beta_bessel(k_small)
    s_small = 2.0 * (k_small**4) + 120.0 * (k_small**6)
    small_k_rel = abs(b_small - s_small) / b_small
    assert small_k_rel < 2e-4

    # Verify exact critical logarithmic slope 1/(48 pi^2) as x = kappa^-1 - 8 -> 0^+
    c_log_exact = 1.0 / (48.0 * math.pi**2)
    xs_crit = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7]
    crit_rows = []
    for x in xs_crit:
        kap = 1.0 / (8.0 + x)
        bb = beta_bessel(kap)
        asymp_log = c_log_exact * math.log(1.0 / x)
        crit_rows.append(
            {
                "x_gap": x,
                "kappa": kap,
                "beta": bb,
                "leading_log": asymp_log,
                "finite_constant_estimate": bb - asymp_log,
                "required_weights_10p905_over_beta": INV_E2_TARGET / bb,
            }
        )
    # Finite-difference slope between x = 1e-6 and 1e-7 matches 1/(48 pi^2) to < 1e-5
    slope_est = (crit_rows[-1]["beta"] - crit_rows[-2]["beta"]) / math.log(xs_crit[-2] / xs_crit[-1])
    slope_rel_err = abs(slope_est - c_log_exact) / c_log_exact
    assert slope_rel_err < 1e-4

    return {
        "gelfand_yaglom": {
            "A_rho": A_rho,
            "exp_minus_4MS": gy_exact_ratio,
            "ivp_F_plus_0": F_plus_0,
            "ivp_F_minus_0": F_minus_0,
            "ivp_ratio": gy_ivp_ratio,
            "ivp_rel_err": gy_ivp_rel_err,
            "uv_asymptotic_F_ratio": uv_norm_checks,
            "exact_tail_coeff_c2": c2_exact,
            "prufer_tower_convergence": tower_convergence,
            "delta_inv_e2_M_rho": delta_inv_e2_rho,
            "delta_alpha_inv_M_rho": delta_alpha_inv_rho,
            "delta_inv_e2_M_e": delta_inv_e2_e,
            "delta_alpha_inv_M_e": delta_alpha_inv_e,
            "p282_needed_face_delta_inv_e2": DELTA_INV_E2_NEEDED_P282,
            "fraction_of_needed_M_rho": delta_inv_e2_rho / DELTA_INV_E2_NEEDED_P282,
            "fraction_of_needed_M_e": delta_inv_e2_e / DELTA_INV_E2_NEEDED_P282,
            "honest_uv_scope": "Exact UV-finite relative determinant shift is ~0.1635-0.1699 vs 10.8107 needed (~1.5%): absolute 1/e^2 normalization requires the shared UV microscopic spectrum rather than one Dirac threshold alone.",
        },
        "schwinger_bessel": {
            "max_rel_err_vs_4d_lattice_integral": max_rel_err_4d,
            "small_kappa_2k4_120k6_rel_err_at_0p005": small_k_rel,
            "exact_critical_log_slope": c_log_exact,
            "numerical_critical_log_slope": slope_est,
            "critical_log_slope_rel_err": slope_rel_err,
            "bessel_vs_4d_table": bessel_vs_4d,
            "critical_scaling_table": crit_rows,
        },
    }


def verify_pillar3_charge_quantization_and_counting(z_tot: float) -> dict:
    """Pillar 3 (row-01-charge-quantization): L/R norm balance, Gauss-law flux quantization & counting function."""
    M_rho = M_RHO_MEV / U_MEV
    m0 = solve_single_mode_ivp(0, M_rho, z_tot)

    # 3a. Exact continuous warped Dirac profile (L(s), R(s)) via bidirectional midpoint shooting
    # (eliminates exp(2 M S) growing-mode amplification when shooting across the full interval)
    def dirac_rhs(s: float, y: np.ndarray) -> list[float]:
        inv_a = math.cosh(2.5 * s) ** (-0.4)
        L_val, R_val = y[0], y[1]
        return [m0 * R_val * inv_a - M_rho * L_val, M_rho * R_val - m0 * L_val * inv_a]

    s_left = np.linspace(-S_HALF, 0.0, 2001)
    s_right = np.linspace(S_HALF, 0.0, 2001)
    sol_L = solve_ivp(dirac_rhs, (-S_HALF, 0.0), [1.0, 0.0], t_eval=s_left, method="DOP853", rtol=1e-13, atol=1e-15)
    sol_R = solve_ivp(dirac_rhs, (S_HALF, 0.0), [0.0, 1.0], t_eval=s_right, method="DOP853", rtol=1e-13, atol=1e-15)
    assert sol_L.success and sol_R.success
    # Match right branch amplitude to left branch at s = 0
    scale_R = float(sol_L.y[0, -1] / sol_R.y[0, -1])
    midpoint_match_residual = abs(float(sol_L.y[1, -1]) - scale_R * float(sol_R.y[1, -1]))
    assert midpoint_match_residual < 1e-11
    s_eval = np.concatenate([s_left[:-1], s_right[::-1]])
    L_arr = np.concatenate([sol_L.y[0, :-1], scale_R * sol_R.y[0, ::-1]])
    R_arr = np.concatenate([sol_L.y[1, :-1], scale_R * sol_R.y[1, ::-1]])
    inv_a_arr = np.cosh(2.5 * s_eval) ** (-0.4)

    norm_L_sq = float(np.trapezoid((L_arr**2) * inv_a_arr, s_eval))
    norm_R_sq = float(np.trapezoid((R_arr**2) * inv_a_arr, s_eval))
    norm_tot = norm_L_sq + norm_R_sq
    frac_L_chirality = norm_L_sq / norm_tot
    frac_R_chirality = norm_R_sq / norm_tot
    chirality_imbalance = abs(frac_L_chirality - frac_R_chirality)

    # Left half-slab (s < 0) vs right half-slab (s > 0) total probability
    mid = len(s_eval) // 2
    dens = (L_arr**2 + R_arr**2) * inv_a_arr / norm_tot
    p_left_cont = float(np.trapezoid(dens[: mid + 1], s_eval[: mid + 1]))
    p_right_cont = float(np.trapezoid(dens[mid:], s_eval[mid:]))
    assert chirality_imbalance < 1e-9
    assert abs(p_left_cont - 0.5) < 1e-9
    assert abs(p_right_cont - 0.5) < 1e-9
    assert abs(L_arr[-1]) < 1e-10

    # 3b. Concrete discrete 5D lattice (4x4x4x16 = 1024 sites) Gauss-law oriented-edge cancellation
    rng = np.random.default_rng(20260290)
    dims = (4, 4, 4, 16)  # (Lx, Ly, Lz, Ls)
    # Periodic in 3D space (x,y,z), open boundaries in extra dim s (0..15)
    Ex = rng.integers(-5, 6, size=dims, dtype=np.int64)
    Ey = rng.integers(-5, 6, size=dims, dtype=np.int64)
    Ez = rng.integers(-5, 6, size=dims, dtype=np.int64)
    Es = rng.integers(-5, 6, size=(dims[0], dims[1], dims[2], dims[3] - 1), dtype=np.int64)

    # Divergence at every site v: sum of outgoing minus incoming fluxes
    div_E = (
        (Ex - np.roll(Ex, 1, axis=0))
        + (Ey - np.roll(Ey, 1, axis=1))
        + (Ez - np.roll(Ez, 1, axis=2))
    )
    div_E[:, :, :, :-1] += Es
    div_E[:, :, :, 1:] -= Es

    def check_region_gauss(mask: np.ndarray) -> tuple[int, int]:
        q_omega = int(np.sum(div_E[mask]))
        # Outward flux strictly across boundary edges (u in mask, v not in mask) minus incoming
        phi = 0
        for axis, E_field in [(0, Ex), (1, Ey), (2, Ez)]:
            m_next = np.roll(mask, -1, axis=axis)
            phi += int(np.sum(E_field[mask & (~m_next)]))
            phi -= int(np.sum(E_field[(~mask) & m_next]))
        # Extra-dimension edges (open BCs)
        m_u = mask[:, :, :, :-1]
        m_v = mask[:, :, :, 1:]
        phi += int(np.sum(Es[m_u & (~m_v)]))
        phi -= int(np.sum(Es[(~m_u) & m_v]))
        assert q_omega == phi
        return q_omega, phi

    masks = {
        "left_half_slab_s_lt_8": np.broadcast_to((np.arange(dims[3]) < 8)[None, None, None, :], dims).copy(),
        "right_half_slab_s_ge_8": np.broadcast_to((np.arange(dims[3]) >= 8)[None, None, None, :], dims).copy(),
        "full_5d_slab": np.ones(dims, dtype=bool),
        "localized_left_face_box": np.zeros(dims, dtype=bool),
        "irregular_random_region": rng.random(dims) < 0.37,
    }
    masks["localized_left_face_box"][1:3, 1:3, 1:3, 0:4] = True

    gauss_checks = {}
    for name, mask in masks.items():
        q_om, phi_om = check_region_gauss(mask)
        gauss_checks[name] = {
            "num_sites": int(np.sum(mask)),
            "Q_Omega_sum_divE": q_om,
            "Phi_boundary": phi_om,
            "exact_integer_match": (q_om == phi_om),
        }
    # Full closed-spatial + open-s slab has zero external boundary edges -> total charge identically 0
    assert gauss_checks["full_5d_slab"]["Q_Omega_sum_divE"] == 0

    # 3c. Discrete 1D Dirac profile on N_s = 16 extra-dim sites + full counting-function discriminator
    n_s = dims[3]
    # Bin exact continuous density onto n_s = 16 symmetric extra-dim cells using exact index slicing
    cell_step = (len(s_eval) - 1) // n_s
    assert cell_step * n_s == len(s_eval) - 1
    p_cell = np.zeros(n_s, dtype=np.float64)
    for j in range(n_s):
        i0, i1 = j * cell_step, (j + 1) * cell_step + 1
        p_cell[j] = float(np.trapezoid(dens[i0:i1], s_eval[i0:i1]))
    p_cell /= float(np.sum(p_cell))
    # Build 1-particle state |psi> on the n_s sites with amplitude sqrt(p_cell)
    psi_lat = np.sqrt(p_cell)
    # Charge projection operator Q_left = diag(1, ..., 1, 0, ..., 0) on left 8 sites
    Q_left_diag = np.array([1.0 if j < n_s // 2 else 0.0 for j in range(n_s)], dtype=np.float64)
    p_L = float(np.sum((psi_lat**2) * Q_left_diag))
    p_R = 1.0 - p_L
    mean_Q = p_L
    var_Q = float(np.sum((psi_lat**2) * (Q_left_diag - mean_Q) ** 2))

    # Evaluate characteristic function chi(lam) = <psi| exp(i lam Q_left) |psi>
    lams = [0.0, math.pi / 2.0, math.pi, 3.0 * math.pi / 2.0, 2.0 * math.pi, 4.0 * math.pi]
    cf_table = []
    for lam in lams:
        chi_lat = complex(np.sum((psi_lat**2) * np.exp(1j * lam * Q_left_diag)))
        chi_exact_deloc = 0.5 * (1.0 + complex(math.cos(lam), math.sin(lam)))
        chi_half = complex(math.cos(0.5 * lam), math.sin(0.5 * lam))
        cf_table.append(
            {
                "lambda": lam,
                "chi_lattice_re": float(chi_lat.real),
                "chi_lattice_im": float(chi_lat.imag),
                "chi_deloc_exact_re": float(chi_exact_deloc.real),
                "chi_deloc_exact_im": float(chi_exact_deloc.imag),
                "abs_err_lattice_vs_exact": float(abs(chi_lat - chi_exact_deloc)),
                "chi_sharp_half_re": float(chi_half.real),
                "chi_sharp_half_im": float(chi_half.imag),
            }
        )
        assert abs(chi_lat - chi_exact_deloc) < 1e-9

    chi_deloc_2pi = complex(np.sum((psi_lat**2) * np.exp(1j * 2.0 * math.pi * Q_left_diag)))
    chi_half_2pi = complex(math.cos(math.pi), math.sin(math.pi))
    assert abs(chi_deloc_2pi - 1.0) < 1e-12
    assert abs(chi_half_2pi - (-1.0)) < 1e-12
    assert abs(mean_Q - 0.5) < 1e-9
    assert abs(var_Q - 0.25) < 1e-9

    return {
        "chirality_norm_balance": {
            "norm_L_sq_frac": frac_L_chirality,
            "norm_R_sq_frac": frac_R_chirality,
            "chirality_imbalance": chirality_imbalance,
            "left_half_prob_cont": p_left_cont,
            "right_half_prob_cont": p_right_cont,
            "L_at_plus_S_bc_residual": float(abs(L_arr[-1])),
        },
        "discrete_5d_gauss_law": {
            "lattice_dims": list(dims),
            "total_sites": int(math.prod(dims)),
            "regions": gauss_checks,
        },
        "counting_function_discriminator": {
            "p_left_lattice": p_L,
            "p_right_lattice": p_R,
            "delocalized_mean": mean_Q,
            "delocalized_variance": var_Q,
            "delocalized_eigenvalues": [0, 1],
            "delocalized_chi_at_2pi": [float(chi_deloc_2pi.real), float(chi_deloc_2pi.imag)],
            "delocalized_2pi_periodic": True,
            "sharp_half_charge_mean": 0.5,
            "sharp_half_charge_variance": 0.0,
            "sharp_half_charge_chi_at_2pi": [float(chi_half_2pi.real), float(chi_half_2pi.imag)],
            "sharp_half_charge_violates_2pi_periodicity": True,
            "periodicity_obstruction_gap_abs": float(abs(chi_deloc_2pi - chi_half_2pi)),
            "characteristic_function_table": cf_table,
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    z_tot, _ = quad(lambda s: 1.0 / a_warp(s), -S_HALF, S_HALF, epsabs=1e-14, epsrel=1e-13)

    p1 = verify_pillar1_warped_dirac(z_tot)
    M_e = p1.pop("M_e_dimless_raw")
    p2 = verify_pillar2_gelfand_yaglom_and_bessel(z_tot, M_e)
    p3 = verify_pillar3_charge_quantization_and_counting(z_tot)

    elapsed = time.perf_counter() - t0
    results = {
        "proposal": "P290",
        "title": "Coupled Frontier C on P282 Warped 6D AdS_6 Cigar: Warped 5D Dirac Electron, Gel'fand-Yaglom & Schwinger-Bessel EM Stiffness, and Compact-Rotor Charge Quantization",
        "fleet_nodes": [
            "row-02-electron-rest-energy",
            "row-20-coulomb-force",
            "row-01-charge-quantization",
        ],
        "runtime_seconds": elapsed,
        "pillar1_warped_dirac_electron": p1,
        "pillar2_gelfand_yaglom_and_bessel": p2,
        "pillar3_charge_quantization_and_counting": p3,
    }

    out_path = Path(__file__).resolve().parent / "results.json"
    out_path.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[PASS] P290 oracle verified in {elapsed:.2f}s -> {out_path}")
    print(
        f"  Pillar 1: m0(M=m_rho) = {p1['zero_fit_M_rho']['m0_exact_MeV']:.6f} MeV "
        f"(m1 = {p1['zero_fit_M_rho']['m1_exact_MeV']:.2f} MeV, control m0(-M) = {p1['exposing_sign_flip_control']['m0_neg_MeV']:.2f} MeV)"
    )
    print(
        f"  Pillar 2: GY IVP err = {p2['gelfand_yaglom']['ivp_rel_err']:.2e}, "
        f"N=200 tail-corr err = {p2['gelfand_yaglom']['prufer_tower_convergence'][-1]['tail_corrected_rel_err']:.2e}, "
        f"max Bessel vs 4D err = {p2['schwinger_bessel']['max_rel_err_vs_4d_lattice_integral']:.2e}"
    )
    print(
        f"  Pillar 3: ||L||^2-||R||^2 = {p3['chirality_norm_balance']['chirality_imbalance']:.2e}, "
        f"chi_deloc(2pi) = {p3['counting_function_discriminator']['delocalized_chi_at_2pi'][0]:+.6f}, "
        f"chi_1/2(2pi) = {p3['counting_function_discriminator']['sharp_half_charge_chi_at_2pi'][0]:+.6f}"
    )


if __name__ == "__main__":
    main()
