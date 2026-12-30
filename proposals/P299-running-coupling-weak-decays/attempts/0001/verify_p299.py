#!/usr/bin/env python3
"""
P299 Verification Oracle — Wave 4D Coupled Closure:
  1. row-23-running-coupling (Marvin entries 1673-1675):
     - Exact Euclidean P290 warped 5D Dirac transfer matrix via overflow-free Riccati log IVP
       + tangent ODE, cross-checked directly against the 2x2 matrix tangent ODE and the explicit
       Prufer KK mode sum b_M(Q) = sum_n (2/(3 pi)) Phi(Q/m_n).
     - All-scale orientation area: 0 < ln(T22/T11) <= 4MS, 0 <= Pi_M - Pi_{-M} <= 4MS/(12 pi^2)
       = 0.16345945, exact finite-window + endpoint-residual integral int (b_M - b_{-M}) d ln Q
       = 4MS/(3 pi) = 2.05409206, and large-q asymptotic residual M a(S)/(8 pi q).
     - Formal 5D Weyl limit b_M(Q) -> (3/64) q int_{-S}^S ds/a.
     - Actual real-space alpha_V(r) from exact KK spectrum (separating flat-photon quantum running
       from source-dependent massive-photon tree Yukawa terms): heavy-mode pair-threshold exponential
       decay length hbar*c/(2 m_1) = 0.09155 fm (vs 1/m_1 = 0.18311 fm), asymptotic tail
       e^{-2 m_1 r}/(2 sqrt(pi m_1 r)), short-r Weyl slope 3 Z_tot / (32 pi U r), and real-space
       orientation area matching 4MS/(3 pi).
  2. row-24-weak-muon-decay (Marvin entries 1670, 1674):
     - Exact timelike transfer matrix & Wronskian endpoint residue identity:
       |R(S)| = 1 at roots D_M(i lam_n) = 0 and b_{n,left}^2 = 2/[a(-S) |dD_M(i lam)/d lam|_{lam_n}]
       cross-checked against independent L^2 norm int L_n^2 ds/a = 1 (b_0^2 ~ 2.7541 at m_0 = 0.711804 MeV),
       plus explicit universality-violation test when b_nu varies across generations.
     - Exact 4D Dirac spinor traces (SymPy): left-endpoint R(-S)=0 forces pure (1-gamma_5) LH coupling
       (Michel xi = +1, <cos theta> = -P_mu/9); exposing controls flip to +S (RH, xi = -1, reversed
       angular asymmetry, identical lifetime) and mirrored two-face coupling (vectorlike, xi = 0).
     - Dynamical 3-body retarded survival evolution: BOTH exact discretized interaction-picture
       Schrodinger evolution (arrowhead Hamiltonian, unitarity < 1e-12) AND direct Volterra retarded
       integro-differential equation; resolves early quadratic Zeno loss -> intermediate linear FGR
       decay Gamma = 2 pi J(m_mu), matches O(G^2) sinc^2 integral, and verifies scaled-coupling
       extrapolation Gamma/G^2 -> const.
     - Honest tree muon lifetime benchmarks: mixed benchmark (m_mu = 105.658 MeV, P290 m_e = 0.711804 MeV,
       physical G_mu -> 2.18814 us) and P297 torus mass-ratio benchmarks (explicitly labeled tree/imported G_mu).
  3. row-25-weak-beta-decay (Marvin entries 1671-1672):
     - Exact 3-threshold kinematic map (Delta - m_e, Delta - (m_e - B_H), -Delta - m_e):
       at P289 LB Delta = +0.06363 MeV and P290 m_e = 0.711804 MeV (B_H = 18.938 eV), free neutron
       beta^- is identically closed while Hydrogen 1S capture is OPEN (Q = 0.64816 MeV; 0.648185 MeV at
       rounded 0.0636), with exact singlet (F=0, (1+3 g_A)^2) vs triplet (F=1, (1-g_A)^2) capture rates,
       G_mu-independent ratio Gamma_F/Gamma_mu, blind spin control (triplet dark at g_A = 1), and
       honest conditional-diagnostic labeling (~4.5 yr singlet vs ~1696 yr triplet at P283 g_A = 0.8209).
     - Independent Feynman-Hellmann scalar response g_S = d Delta_QCD / d(m_d - m_u) from the relaxed
       P289 L5+L8 baryon action (e=0 EM isolation, generalized eigenproblem c^dag (H' - E N') c / (c^dag N c),
       odd mass-spurion reversal delta -> -delta check) at BOTH P282 kappa4 = 0.0189270 and P298
       kappa4_new = 0.0289952565, plus exact Noether vs PCAC g_A re-evaluation (bare P282 0.8209 ->
       bare P298 0.9523, and L5+L8 re-relaxed values!), plus non-double-counting EFT comparison against
       lattice 3-point g_S = 1.022, dm = 2.572 MeV (raising g_S by 0.2520 crosses H stability!).
     - Allowed free neutron beta^- integral for Delta > m_e with plane-wave (7/2 law) and point-Coulomb
       Fermi function (3.0 law) controls, and spin asymmetry A_beta = 2 g_A (1 - g_A) / (1 + 3 g_A^2)
       (verifying opposite positive sign +0.09731 at P283 g_A = 0.8209, approaching zero +0.0244 at
       P298 g_A = 0.9523, and flipping to -0.11947 at PDG g_A = 1.2754; zero iff g_A in {0, 1}).

Single-thread BLAS, deterministic, self-contained, strict RFC-8259 JSON output.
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
import sympy as sy
from scipy.integrate import quad, solve_bvp, solve_ivp, trapezoid
from scipy.linalg import eigh
from scipy.optimize import brentq


# =============================================================================
# Exact P282 / P290 / P289 / P298 / P297 Upstream Constants
# =============================================================================
R_UV = 10.0
U_MAX = math.sqrt(R_UV**5 - 1.0)
S_HALF = 0.4 * math.asinh(U_MAX)
LAM1_P282 = 3.5194559625500417
M_RHO_MEV = 775.26
U_MEV = M_RHO_MEV / math.sqrt(LAM1_P282)
M_DIMLESS = M_RHO_MEV / U_MEV  # zero-fit M = m_rho / U = 1.8760213118592342
A_END = math.cosh(2.5 * S_HALF) ** 0.4  # = 10.0

HBAR_MEV_S = 6.582119569e-22
HBARC_MEV_FM = 197.3269804
ALPHA_EM = 1.0 / 137.035999084
G_MU_PHYS = 1.1663787e-11  # MeV^-2
M_MU_PDG = 105.6583755     # MeV
M_P_PDG = 938.27208816     # MeV
M_E_PDG = 0.51099895       # MeV
V_UD_SQ_ILLUST = 0.9737**2

# P282 / P289 / P298 baryon parameters
FP = 92.4
FM_U = HBARC_MEV_FM / FP
K4_P282 = 0.0189270
K4_P298 = 0.028995256547870378
G_W = 8.68840
G_W_P298 = 8.688334832198107
M_V_U = 775.26 / FP
M_PI_U = 139.57 / FP
M_PI2 = 139.57**2
M_K2 = (497.611**2 + 493.677**2) / 2.0
R_F = 1.193**2

# P297 charged-lepton mass ratio (single torus modulus Im(tau) = 1.292858)
P297_M_MU_OVER_M_E = 206.48094528729678

# Independent lattice 3-point comparator (arXiv:1806.09006, MSbar 2 GeV)
G_S_LATTICE = 1.022
DM_MSBAR_MEV = 2.572


def a_warp(s: float | np.ndarray) -> float | np.ndarray:
    return np.cosh(2.5 * s) ** 0.4


# =============================================================================
# PILLAR 1: row-23-running-coupling
# =============================================================================
def solve_kk_tower_prufer(n_modes: int, M: float, z_tot: float) -> np.ndarray:
    """Vectorized safe Newton-Prufer solver for exact warped 5D Dirac KK masses m_n/U."""
    lo = np.zeros(n_modes)
    hi = np.zeros(n_modes)
    targets = (np.arange(n_modes) + 0.5) * math.pi

    if M > 0.5:
        I_M, _ = quad(lambda s: math.exp(-2.0 * M * (s + S_HALF)) / float(a_warp(s)), -S_HALF, S_HALF, epsabs=1e-13, epsrel=1e-13)
        m0_guess = math.exp(-2.0 * M * S_HALF) / I_M
        lo[0] = 0.5 * m0_guess
        hi[0] = 1.5 * m0_guess
        start_idx = 1
    else:
        start_idx = 0

    for n in range(start_idx, n_modes):
        lo[n] = max(1e-6, (n - 1.0) * math.pi / z_tot)
        hi[n] = max(3.5, (n + 3.0) * math.pi / z_tot)

    Ns = 1200
    s_grid = np.linspace(-S_HALF, S_HALF, Ns + 1)
    h = (2.0 * S_HALF) / Ns
    s_mid = s_grid[:-1] + 0.5 * h
    inv_a0 = 1.0 / a_warp(s_grid[:-1])
    inv_am = 1.0 / a_warp(s_mid)
    inv_a1 = 1.0 / a_warp(s_grid[1:])

    def eval_theta_and_dtheta(m_vec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        th = np.zeros_like(m_vec)
        dth = np.zeros_like(m_vec)
        for i in range(Ns):
            ia0, iam, ia1 = inv_a0[i], inv_am[i], inv_a1[i]
            k1 = m_vec * ia0 + M * np.sin(2.0 * th)
            dk1 = ia0 + 2.0 * M * np.cos(2.0 * th) * dth

            th2 = th + 0.5 * h * k1
            dth2 = dth + 0.5 * h * dk1
            k2 = m_vec * iam + M * np.sin(2.0 * th2)
            dk2 = iam + 2.0 * M * np.cos(2.0 * th2) * dth2

            th3 = th + 0.5 * h * k2
            dth3 = dth + 0.5 * h * dk2
            k3 = m_vec * iam + M * np.sin(2.0 * th3)
            dk3 = iam + 2.0 * M * np.cos(2.0 * th3) * dth3

            th4 = th + h * k3
            dth4 = dth + h * dk3
            k4 = m_vec * ia1 + M * np.sin(2.0 * th4)
            dk4 = ia1 + 2.0 * M * np.cos(2.0 * th4) * dth4

            th = th + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            dth = dth + (h / 6.0) * (dk1 + 2.0 * dk2 + 2.0 * dk3 + dk4)
        return th, dth

    m = 0.5 * (lo + hi)
    active = np.ones(n_modes, dtype=bool)
    for _ in range(40):
        if not np.any(active):
            break
        idx = np.where(active)[0]
        th, dth = eval_theta_and_dtheta(m[idx])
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
    assert not np.any(active), "Newton-Prufer failed to converge"

    def prufer_dop853(mv: float) -> float:
        sol = solve_ivp(
            lambda s, y: [mv / (math.cosh(2.5 * s) ** 0.4) + M * math.sin(2.0 * y[0])],
            (-S_HALF, S_HALF),
            [0.0],
            method="DOP853",
            rtol=1e-12,
            atol=1e-14,
        )
        assert sol.success
        return float(sol.y[0, -1])

    for n in range(min(8, n_modes)):
        t_n = targets[n]
        a_b, b_b = 0.999 * m[n], 1.001 * m[n]
        while prufer_dop853(a_b) > t_n:
            a_b *= 0.95
        while prufer_dop853(b_b) < t_n:
            b_b *= 1.05
        m[n] = float(brentq(lambda mv: prufer_dop853(mv) - t_n, a_b, b_b, xtol=1e-13, rtol=1e-13))
    return m


def phi_vacuum_pol(y: np.ndarray | float) -> np.ndarray | float:
    """Exact 1-loop 4D Dirac threshold kernel Phi(y) with small-y Taylor series."""
    arr = np.asarray(y, dtype=float)
    out = np.empty_like(arr)
    small = arr < 1e-2
    ys = arr[small]
    y2 = ys * ys
    out[small] = y2 * (1.0 / 5.0 + y2 * (-3.0 / 70.0 + y2 * (2.0 / 315.0 - y2 / 1155.0)))
    yl = arr[~small]
    out[~small] = 1.0 - (6.0 / (yl * yl)) * (
        1.0 - 4.0 * np.arcsinh(0.5 * yl) / (yl * np.sqrt(4.0 + yl * yl))
    )
    return float(out) if np.ndim(y) == 0 else out


def riccati_transfer_batch(t_vec: np.ndarray, M: float, rtol: float = 1e-9, atol: float = 1e-11) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Overflow-free Riccati log IVP + tangent ODE for BOTH +M (column 1 -> D_M) and -M (column 2 -> D_{-M}).
    """
    n = len(t_vec)

    def rhs(s: float, y: np.ndarray) -> np.ndarray:
        inv_a = 1.0 / (math.cosh(2.5 * s) ** 0.4)
        ta = t_vec * inv_a
        u1 = y[0:n]
        du1 = y[2 * n : 3 * n]
        u2 = y[4 * n : 5 * n]
        du2 = y[6 * n : 7 * n]

        u1_p = ta * (1.0 - u1 * u1) + 2.0 * M * u1
        l1_p = ta * u1
        du1_p = ta * (1.0 - u1 * u1) + 2.0 * (M - ta * u1) * du1
        dl1_p = ta * (u1 + du1)

        u2_p = ta * (1.0 - u2 * u2) - 2.0 * M * u2
        l2_p = ta * u2
        du2_p = ta * (1.0 - u2 * u2) + 2.0 * (-M - ta * u2) * du2
        dl2_p = ta * (u2 + du2)

        return np.concatenate([u1_p, l1_p, du1_p, dl1_p, u2_p, l2_p, du2_p, dl2_p])

    y0 = np.zeros(8 * n, dtype=float)
    sol = solve_ivp(rhs, (-S_HALF, S_HALF), y0, method="DOP853", rtol=rtol, atol=atol)
    assert sol.success
    yf = sol.y[:, -1]
    return yf[n : 2 * n], yf[3 * n : 4 * n], yf[5 * n : 6 * n], yf[7 * n : 8 * n]


def matrix_tangent_check(t_val: float, M: float) -> tuple[float, float, float, float]:
    """Direct 2x2 transfer matrix + tangent ODE T' = H T, Tdot' = H Tdot + (H - diag H) T for cross-check."""
    def rhs(s: float, y: np.ndarray) -> np.ndarray:
        ta = t_val / (math.cosh(2.5 * s) ** 0.4)
        T = y[:4].reshape(2, 2)
        Td = y[4:].reshape(2, 2)
        H = np.array([[-M, ta], [ta, M]])
        H_off = np.array([[0.0, ta], [ta, 0.0]])
        return np.concatenate([(H @ T).ravel(), (H @ Td + H_off @ T).ravel()])

    y0 = np.array([1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0])
    sol = solve_ivp(rhs, (-S_HALF, S_HALF), y0, method="DOP853", rtol=1e-12, atol=1e-14)
    assert sol.success
    T = sol.y[:4, -1].reshape(2, 2)
    Td = sol.y[4:, -1].reshape(2, 2)
    ln_DM = math.log(T[0, 0]) + 2.0 * M * S_HALF
    d_ln_DM = Td[0, 0] / T[0, 0]
    ln_DmM = math.log(T[1, 1]) - 2.0 * M * S_HALF
    d_ln_DmM = Td[1, 1] / T[1, 1]
    return ln_DM, d_ln_DM, ln_DmM, d_ln_DmM


def eval_pi_and_beta_at_q(q_arr: np.ndarray, M: float, n_theta: int = 24) -> dict:
    """Smooth theta-quadrature evaluation of Pi_M, b_M, Pi_{-M}, b_{-M}, and endpoint residual."""
    # Use cubic map theta = (pi/2) * u^3 on u in [0, 1] so nodes cluster densely near theta = 0
    # where the light mode (m_0/U ~ 1.7e-3) has a sharp step at theta ~ 2*lam_0/q.
    xi, wi = np.polynomial.legendre.leggauss(n_theta)
    u = 0.5 * (xi + 1.0)
    wu = 0.5 * wi
    theta = 0.5 * math.pi * (u**3)
    w_th = 1.5 * math.pi * (u**2) * wu
    sin_th = np.sin(theta)
    wt_pi = (1.0 / (8.0 * math.pi**2)) * w_th * (sin_th**3)
    wt_b = 4.0 * math.pi * wt_pi

    Pi_pos = np.zeros(len(q_arr))
    b_pos = np.zeros(len(q_arr))
    Pi_neg = np.zeros(len(q_arr))
    b_neg = np.zeros(len(q_arr))
    resid_1_over_e2 = np.zeros(len(q_arr))
    max_ln_ratio = 0.0
    min_ln_ratio = 1e9

    for i, q in enumerate(q_arr):
        t_vec = 0.5 * q * sin_th
        l1, dl1, l2, dl2 = riccati_transfer_batch(t_vec, M)
        ln_T22_T11 = 4.0 * M * S_HALF - (l1 - l2)
        max_ln_ratio = max(max_ln_ratio, float(np.max(ln_T22_T11)))
        min_ln_ratio = min(min_ln_ratio, float(np.min(ln_T22_T11)))
        Pi_pos[i] = float(np.dot(wt_pi, l1))
        b_pos[i] = float(np.dot(wt_b, dl1))
        Pi_neg[i] = float(np.dot(wt_pi, l2))
        b_neg[i] = float(np.dot(wt_b, dl2))
        resid_1_over_e2[i] = float(np.dot(wt_pi, ln_T22_T11))

    return {
        "q": q_arr,
        "Pi_M": Pi_pos,
        "b_M": b_pos,
        "Pi_negM": Pi_neg,
        "b_negM": b_neg,
        "resid_1_over_e2": resid_1_over_e2,
        "min_ln_T22_over_T11": min_ln_ratio,
        "max_ln_T22_over_T11": max_ln_ratio,
    }


def verify_row23_running_coupling() -> tuple[dict, np.ndarray, np.ndarray, float]:
    z_tot, _ = quad(lambda s: 1.0 / float(a_warp(s)), -S_HALF, S_HALF, epsabs=1e-13, epsrel=1e-13)
    n_modes = 120
    lam_pos = solve_kk_tower_prufer(n_modes, M_DIMLESS, z_tot)
    lam_neg = solve_kk_tower_prufer(n_modes, -M_DIMLESS, z_tot)
    m_pos_MeV = lam_pos * U_MEV
    m_neg_MeV = lam_neg * U_MEV

    assert abs(m_pos_MeV[0] - 0.7118044047427747) < 1e-6
    assert abs(m_pos_MeV[1] - 1077.660930463608) < 1e-4

    # 1. Cross-check Riccati log IVP + tangent ODE against 2x2 matrix tangent ODE
    t_checks = [0.05, 0.5, 2.0, 5.0]
    l1_r, dl1_r, l2_r, dl2_r = riccati_transfer_batch(np.array(t_checks), M_DIMLESS, rtol=1e-12, atol=1e-14)
    max_mat_err = 0.0
    for idx, tv in enumerate(t_checks):
        l1_m, dl1_m, l2_m, dl2_m = matrix_tangent_check(tv, M_DIMLESS)
        max_mat_err = max(
            max_mat_err,
            abs(l1_r[idx] - l1_m),
            abs(dl1_r[idx] - dl1_m),
            abs(l2_r[idx] - l2_m),
            abs(dl2_r[idx] - dl2_m),
        )
    assert max_mat_err < 1e-10, f"Riccati vs 2x2 matrix mismatch: {max_mat_err}"

    # 2. Check Phi(1) = 0.16490729
    phi_at_1 = float(phi_vacuum_pol(1.0))
    assert abs(phi_at_1 - 0.16490729) < 1e-7

    # 3. Evaluate across all regimes
    q_grid = np.array([
        1e-4, 5e-4, lam_pos[0], 5e-3, 2e-2, 0.05, 0.1, 0.25, 0.5, 1.0,
        lam_pos[1], 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 400.0,
    ])
    res_q = eval_pi_and_beta_at_q(q_grid, M_DIMLESS, n_theta=24)

    # Cross-check transfer-matrix b_M(Q) against explicit KK mode sum + UV tail
    d_kk = math.pi / z_tot
    a0_kk = float(lam_pos[-1])
    K_tail = 50000
    tail_sum_pos = sum(1.0 / (a0_kk + k * d_kk) ** 2 for k in range(1, K_tail + 1)) + 1.0 / (d_kk * (a0_kk + (K_tail + 0.5) * d_kk))
    kk_cross_checks = []
    for idx, q in enumerate(q_grid):
        if q <= 5.0:
            y = q / lam_pos
            b_kk = float(np.sum((2.0 / (3.0 * math.pi)) * phi_vacuum_pol(y)))
            b_tail = (2.0 / (3.0 * math.pi)) * (q**2 / 5.0) * tail_sum_pos
            b_kk_tot = b_kk + b_tail
            rel_err = abs(b_kk_tot - res_q["b_M"][idx]) / max(res_q["b_M"][idx], 1e-12)
            kk_cross_checks.append({
                "q": float(q),
                "Q_MeV": float(q * U_MEV),
                "b_transfer": float(res_q["b_M"][idx]),
                "b_kk_sum": b_kk_tot,
                "rel_err": float(rel_err),
            })
            assert rel_err < 1e-5, f"KK vs transfer mismatch at q={q}: {rel_err}"

    qed_plateau_exact = 2.0 / (3.0 * math.pi)
    idx_plateau = int(np.where(np.isclose(q_grid, 0.1))[0][0])
    b_plateau_Q41MeV = float(res_q["b_M"][idx_plateau])
    assert abs(b_plateau_Q41MeV - qed_plateau_exact) / qed_plateau_exact < 0.015

    weyl_coeff_exact = (3.0 / 64.0) * z_tot
    b_weyl_200 = float(res_q["b_M"][-1])
    weyl_ratio_200 = float(res_q["b_M"][-2]) / (weyl_coeff_exact * 200.0)
    assert abs(weyl_ratio_200 - 1.0) < 0.01

    # 4. Exact All-Scale Orientation Area (entry_1674)
    area_inv_alpha_exact = 4.0 * M_DIMLESS * S_HALF / (3.0 * math.pi)
    area_inv_e2_exact = 4.0 * M_DIMLESS * S_HALF / (12.0 * math.pi**2)
    assert abs(area_inv_alpha_exact - 2.05409206) < 1e-7
    assert abs(area_inv_e2_exact - 0.16345945) < 1e-7

    assert 0.0 < res_q["min_ln_T22_over_T11"] <= res_q["max_ln_T22_over_T11"] <= 4.0 * M_DIMLESS * S_HALF + 1e-12
    diff_Pi = res_q["Pi_M"] - res_q["Pi_negM"]
    assert np.all(diff_Pi >= -1e-14) and np.all(diff_Pi <= area_inv_e2_exact + 1e-12)

    q_min_win, q_mid_win, q_max_win = 1e-5, 0.05, 50.0
    xi_q, wi_q = np.polynomial.legendre.leggauss(16)
    ln_q1 = 0.5 * (math.log(q_mid_win) - math.log(q_min_win)) * xi_q + 0.5 * (math.log(q_mid_win) + math.log(q_min_win))
    wt_q1 = 0.5 * (math.log(q_mid_win) - math.log(q_min_win)) * wi_q
    ln_q2 = 0.5 * (math.log(q_max_win) - math.log(q_mid_win)) * xi_q + 0.5 * (math.log(q_max_win) + math.log(q_mid_win))
    wt_q2 = 0.5 * (math.log(q_max_win) - math.log(q_mid_win)) * wi_q
    ln_q_nodes = np.concatenate([ln_q1, ln_q2])
    wt_ln_q = np.concatenate([wt_q1, wt_q2])
    win_eval = eval_pi_and_beta_at_q(np.exp(ln_q_nodes), M_DIMLESS, n_theta=18)
    int_b_diff_window = float(np.dot(wt_ln_q, win_eval["b_M"] - win_eval["b_negM"]))

    ep_eval = eval_pi_and_beta_at_q(np.array([q_min_win, q_max_win]), M_DIMLESS, n_theta=24)
    ir_tail = 4.0 * math.pi * float(ep_eval["Pi_M"][0] - ep_eval["Pi_negM"][0])
    uv_residual = 4.0 * math.pi * float(ep_eval["resid_1_over_e2"][1])
    total_area_reconstructed = ir_tail + int_b_diff_window + uv_residual
    area_rel_err = abs(total_area_reconstructed - area_inv_alpha_exact) / area_inv_alpha_exact
    assert area_rel_err < 1e-6, f"Orientation area reconstruction error: {area_rel_err}"

    c_asymp_exact = M_DIMLESS * A_END / (8.0 * math.pi)
    resid_q100 = float(res_q["resid_1_over_e2"][-3])
    resid_q200 = float(res_q["resid_1_over_e2"][-2])
    resid_q400 = float(res_q["resid_1_over_e2"][-1])
    ratio_q100 = resid_q100 / (c_asymp_exact / 100.0)
    ratio_q200 = resid_q200 / (c_asymp_exact / 200.0)
    ratio_q400 = resid_q400 / (c_asymp_exact / 400.0)
    richardson_large_q_ratio = 2.0 * ratio_q400 - ratio_q200
    assert abs(ratio_q400 - 1.0) < 0.04
    assert abs(richardson_large_q_ratio - 1.0) < 0.003

    # 5. Actual Real-Space alpha_V(r) (entry_1675)
    xi_t, wi_t = np.polynomial.legendre.leggauss(32)
    th_r = 0.25 * math.pi * (xi_t + 1.0)
    wt_r = (1.0 / math.pi) * (0.25 * math.pi * wi_t) * (np.sin(th_r) ** 3)
    inv_sqrt_w = 2.0 / np.sin(th_r)

    def real_space_slope(r_fm: float, m_arr_MeV: np.ndarray) -> float:
        r_nat = r_fm / HBARC_MEV_FM
        arg = np.outer(inv_sqrt_w * r_nat, m_arr_MeV)
        val_th = np.sum(np.exp(-np.minimum(arg, 700.0)), axis=1)
        return float(np.dot(wt_r, val_th))

    m1_MeV = float(m_pos_MeV[1])
    L_pair_fm = HBARC_MEV_FM / (2.0 * m1_MeV)
    L_compton_fm = HBARC_MEV_FM / m1_MeV
    assert abs(L_pair_fm - 0.0915534) < 1e-4
    assert abs(L_compton_fm - 0.1831068) < 1e-4

    heavy_tail_checks = []
    for r_fm in (0.30, 0.60, 1.20, 2.40):
        r_nat = r_fm / HBARC_MEV_FM
        slope_heavy = real_space_slope(r_fm, m_pos_MeV[1:])
        asymp_tail = math.exp(-2.0 * m1_MeV * r_nat) / (2.0 * math.sqrt(math.pi * m1_MeV * r_nat))
        asymp_nlo = asymp_tail * (1.0 - 17.0 / (16.0 * m1_MeV * r_nat))
        heavy_tail_checks.append({
            "r_fm": r_fm,
            "slope_heavy_exact": slope_heavy,
            "asymp_pair_tail": asymp_tail,
            "ratio_exact_over_asymp": slope_heavy / asymp_tail,
            "ratio_exact_over_nlo": slope_heavy / asymp_nlo,
        })
    assert abs(heavy_tail_checks[-1]["ratio_exact_over_asymp"] - 1.0) < 0.10
    assert abs(heavy_tail_checks[-1]["ratio_exact_over_nlo"] - 1.0) < 0.015
    s_120 = heavy_tail_checks[2]["slope_heavy_exact"]
    s_240 = heavy_tail_checks[3]["slope_heavy_exact"]
    eff_decay_len_fm = (2.40 - 1.20) / math.log((math.sqrt(1.20) * s_120) / (math.sqrt(2.40) * s_240))
    assert abs(eff_decay_len_fm - L_pair_fm) / L_pair_fm < 0.01

    m_ext_MeV = np.concatenate([
        m_pos_MeV,
        (np.arange(n_modes, 2000) + 0.5) * math.pi * U_MEV / z_tot,
    ])
    r_short_fm = 0.005
    r_short_nat = r_short_fm / HBARC_MEV_FM
    slope_short = real_space_slope(r_short_fm, m_ext_MeV)
    weyl_short_exact = 3.0 * z_tot / (32.0 * math.pi * U_MEV * r_short_nat)
    assert abs(slope_short / weyl_short_exact - 1.0) < 0.02

    sum_ln_ratio = float(np.sum(np.log(lam_neg / lam_pos)))
    c2_sl = 4.0 * M_DIMLESS * A_END * z_tot / (math.pi**2)
    sum_ln_corrected = sum_ln_ratio + c2_sl / (2.0 * n_modes)
    real_space_area = (4.0 / math.pi) * (1.0 / 6.0) * sum_ln_corrected
    real_space_area_rel_err = abs(real_space_area - area_inv_alpha_exact) / area_inv_alpha_exact
    assert real_space_area_rel_err < 1e-4

    L_yukawa_photon_fm = HBARC_MEV_FM / M_RHO_MEV

    report = {
        "Z_tot": z_tot,
        "M_dimless": M_DIMLESS,
        "m0_MeV": float(m_pos_MeV[0]),
        "m1_MeV": m1_MeV,
        "m0_negM_MeV": float(m_neg_MeV[0]),
        "riccati_vs_2x2_matrix_max_err": max_mat_err,
        "phi_at_1": phi_at_1,
        "qed_plateau_2_over_3pi": qed_plateau_exact,
        "b_M_at_Q41MeV_plateau": b_plateau_Q41MeV,
        "kk_vs_transfer_checks": kk_cross_checks,
        "weyl_5d_slope_coeff_exact": weyl_coeff_exact,
        "weyl_5d_ratio_at_q200": weyl_ratio_200,
        "orientation_area": {
            "exact_4MS_over_3pi_inv_alpha": area_inv_alpha_exact,
            "exact_4MS_over_12pi2_inv_e2": area_inv_e2_exact,
            "window_q_min": q_min_win,
            "window_q_max": q_max_win,
            "window_integral_inv_alpha": int_b_diff_window,
            "ir_tail_inv_alpha": ir_tail,
            "uv_endpoint_residual_inv_alpha": uv_residual,
            "reconstructed_total_inv_alpha": total_area_reconstructed,
            "rel_err": area_rel_err,
            "min_ln_T22_over_T11": res_q["min_ln_T22_over_T11"],
            "max_ln_T22_over_T11": res_q["max_ln_T22_over_T11"],
            "upper_bound_4MS": 4.0 * M_DIMLESS * S_HALF,
            "large_q_residual_coeff_exact": c_asymp_exact,
            "large_q_ratio_q100": ratio_q100,
            "large_q_ratio_q200": ratio_q200,
            "large_q_ratio_q400": ratio_q400,
            "large_q_richardson_ratio": richardson_large_q_ratio,
        },
        "real_space_alpha_V": {
            "L_pair_threshold_fm": L_pair_fm,
            "L_compton_1_over_m1_fm": L_compton_fm,
            "L_yukawa_massive_photon_fm": L_yukawa_photon_fm,
            "eff_heavy_decay_length_fm": eff_decay_len_fm,
            "heavy_tail_checks": heavy_tail_checks,
            "short_r_fm": r_short_fm,
            "slope_short_exact": slope_short,
            "slope_short_weyl_analytic": weyl_short_exact,
            "short_r_weyl_ratio": slope_short / weyl_short_exact,
            "real_space_orientation_area_inv_alpha": real_space_area,
            "real_space_area_rel_err": real_space_area_rel_err,
        },
    }
    return report, lam_pos, m_pos_MeV, z_tot


# =============================================================================
# PILLAR 2: row-24-weak-muon-decay
# =============================================================================
def muon_f(x: float) -> float:
    if x <= 0.0:
        return 1.0
    if x >= 1.0:
        return 0.0
    return 1.0 - 8.0 * x + 8.0 * (x**3) - (x**4) - 12.0 * (x**2) * math.log(x)


def verify_row24_weak_muon_decay(lam_pos: np.ndarray, m_pos_MeV: np.ndarray) -> dict:
    # 1. Exact Wronskian Endpoint Residue Identity (entry_1674)
    wronskian_modes = []
    for n in range(5):
        lam = float(lam_pos[n])

        def rhs_tl(s: float, y: np.ndarray) -> list[float]:
            inv_a = 1.0 / (math.cosh(2.5 * s) ** 0.4)
            L, R, dL, dR, nL, nR = y
            Lp = -M_DIMLESS * L + lam * inv_a * R
            Rp = M_DIMLESS * R - lam * inv_a * L
            dLp = -M_DIMLESS * dL + lam * inv_a * dR + inv_a * R
            dRp = M_DIMLESS * dR - lam * inv_a * dL - inv_a * L
            return [Lp, Rp, dLp, dRp, (L * L) * inv_a, (R * R) * inv_a]

        sol = solve_ivp(rhs_tl, (-S_HALF, S_HALF), [1.0, 0.0, 0.0, 0.0, 0.0, 0.0], method="DOP853", rtol=1e-12, atol=1e-14)
        assert sol.success
        L_end, R_end, dL_end, dR_end, norm_L, norm_R = [float(v) for v in sol.y[:, -1]]
        assert abs(L_end) < 1e-8, f"L(S) not zero at root n={n}: {L_end}"
        assert abs(abs(R_end) - 1.0) < 1e-9, f"|R(S)| != 1 at root n={n}: {R_end}"
        assert abs(norm_L - norm_R) / norm_L < 1e-9

        b2_wronskian = 2.0 / (A_END * abs(dL_end))
        b2_direct_L2 = 1.0 / (A_END * norm_L)
        rel_err = abs(b2_wronskian - b2_direct_L2) / b2_direct_L2
        assert rel_err < 1e-9, f"Wronskian residue mismatch at n={n}: {rel_err}"

        wronskian_modes.append({
            "n": n,
            "lam_n": lam,
            "m_n_MeV": float(m_pos_MeV[n]),
            "abs_L_end": abs(L_end),
            "abs_R_end": abs(R_end),
            "abs_dDM_dlam": abs(dL_end),
            "b2_wronskian": b2_wronskian,
            "b2_direct_L2": b2_direct_L2,
            "rel_err": rel_err,
        })

    b0_sq_exact = wronskian_modes[0]["b2_wronskian"]
    b0_sq_asymp = float(lam_pos[0]) * math.exp(2.0 * M_DIMLESS * S_HALF) / A_END
    assert abs(b0_sq_exact - 2.75412) < 1e-3
    assert abs(b0_sq_exact - b0_sq_asymp) / b0_sq_exact < 2e-4

    # 2. Universality Violation Test when b_nu varies (entry_1670)
    th12, th23, th13 = 0.583, 0.785, 0.149
    c12, s12 = math.cos(th12), math.sin(th12)
    c23, s23 = math.cos(th23), math.sin(th23)
    c13, s13 = math.cos(th13), math.sin(th13)
    U_pmns = np.array([
        [c12 * c13, s12 * c13, s13],
        [-s12 * c23 - c12 * s23 * s13, c12 * c23 - s12 * s23 * s13, s23 * c13],
        [s12 * s23 - c12 * c23 * s13, -c12 * s23 - s12 * c23 * s13, c23 * c13],
    ])
    assert np.max(np.abs(U_pmns @ U_pmns.T - np.eye(3))) < 1e-14

    b_l_deg = np.array([math.sqrt(b0_sq_exact)] * 3)
    b_nu_deg = np.array([1.0, 1.0, 1.0])
    C_deg = np.diag(b_l_deg) @ U_pmns @ np.diag(b_nu_deg)
    H_deg = C_deg @ C_deg.conj().T
    univ_deg_ratio = float(H_deg[0, 0] / H_deg[1, 1])
    assert abs(univ_deg_ratio - 1.0) < 1e-14

    b_nu_nondeg = np.array([1.0, 0.85, 0.60])
    C_nondeg = np.diag(b_l_deg) @ U_pmns @ np.diag(b_nu_nondeg)
    H_nondeg = C_nondeg @ C_nondeg.conj().T
    univ_nondeg_ratio = float(H_nondeg[0, 0] / H_nondeg[1, 1])
    assert abs(univ_nondeg_ratio - 1.0) > 0.10

    # 3. Exact 4D Dirac Spinor Traces & Chirality Controls (SymPy)
    g0 = sy.Matrix([[0, 0, 1, 0], [0, 0, 0, 1], [1, 0, 0, 0], [0, 1, 0, 0]])
    g1 = sy.Matrix([[0, 0, 0, 1], [0, 0, 1, 0], [0, -1, 0, 0], [-1, 0, 0, 0]])
    g2 = sy.Matrix([[0, 0, 0, -sy.I], [0, 0, sy.I, 0], [0, sy.I, 0, 0], [-sy.I, 0, 0, 0]])
    g3 = sy.Matrix([[0, 0, 1, 0], [0, 0, 0, -1], [-1, 0, 0, 0], [0, 1, 0, 0]])
    g5 = sy.I * g0 * g1 * g2 * g3
    I4 = sy.eye(4)
    gam = [g0, g1, g2, g3]
    eta = [1, -1, -1, -1]

    def slash(v):
        return eta[0] * v[0] * g0 + eta[1] * v[1] * g1 + eta[2] * v[2] * g2 + eta[3] * v[3] * g3

    m_s, Ee_s, P_s, x_s = sy.symbols("m Ee P x", real=True, positive=True)
    p_mu = [m_s, 0, 0, 0]
    s_mu = [0, 0, 0, P_s]

    def polarized_rate_at_cth(chirality_mode: str, cth_val: int) -> sy.Expr:
        if chirality_mode == "LH":
            P_op = I4 - g5
        elif chirality_mode == "RH":
            P_op = I4 + g5
        else:
            P_op = I4
        p_e = [Ee_s, 0, 0, cth_val * Ee_s]
        q_v = [p_mu[mu] - p_e[mu] for mu in range(4)]
        q2 = q_v[0] ** 2 - q_v[1] ** 2 - q_v[2] ** 2 - q_v[3] ** 2
        rho_mu = (slash(p_mu) + m_s * I4) * (I4 + g5 * slash(s_mu))
        rho_e = slash(p_e)
        q_slash = slash(q_v)
        # Precompute 4D Dirac traces for mu- -> e- nu_mu bar(nu_e):
        # Muon line: Tr[k1_slash gamma_mu P_op rho_mu gamma_nu P_op]
        # Electron line: Tr[p_e_slash gamma^mu P_op k2_slash gamma^nu P_op]
        total = sy.Integer(0)
        for mu in range(4):
            G_mu = gam[mu] * P_op
            for nu in range(4):
                G_nu = gam[nu] * P_op
                w_mn = eta[mu] * eta[nu]
                A_mu = G_mu * rho_mu * G_nu
                B_e = rho_e * G_mu
                tr_mu_q = (q_slash * A_mu).trace()
                tr_e_q = (B_e * q_slash * G_nu).trace()
                total += w_mn * 2 * tr_mu_q * tr_e_q
                for a_i in range(4):
                    tr_mu_a = (gam[a_i] * A_mu).trace()
                    tr_e_a = (B_e * gam[a_i] * G_nu).trace()
                    total += w_mn * q2 * eta[a_i] * tr_mu_a * tr_e_a
        return sy.expand(total.subs(Ee_s, x_s * m_s / 2))

    LH_plus = polarized_rate_at_cth("LH", +1)
    LH_minus = polarized_rate_at_cth("LH", -1)
    RH_plus = polarized_rate_at_cth("RH", +1)
    RH_minus = polarized_rate_at_cth("RH", -1)
    VEC_plus = polarized_rate_at_cth("VEC", +1)
    VEC_minus = polarized_rate_at_cth("VEC", -1)

    LH_iso = sy.simplify((LH_plus + LH_minus) / 2)
    LH_pol = sy.simplify((LH_plus - LH_minus) / (2 * P_s))
    RH_iso = sy.simplify((RH_plus + RH_minus) / 2)
    RH_pol = sy.simplify((RH_plus - RH_minus) / (2 * P_s))
    VEC_pol = sy.simplify((VEC_plus - VEC_minus) / (2 * P_s))

    assert sy.simplify(LH_iso - RH_iso) == 0, "RH face flip must preserve inclusive lifetime!"
    assert sy.simplify(LH_pol + RH_pol) == 0, "RH face flip must exactly reverse polarized asymmetry!"
    assert sy.simplify(VEC_pol) == 0, "Mirrored vectorlike coupling must destroy polarized asymmetry!"

    mean_cos_LH = float(sy.integrate(x_s * LH_pol / 3, (x_s, 0, 1)) / sy.integrate(x_s * LH_iso, (x_s, 0, 1)))
    mean_cos_RH = float(sy.integrate(x_s * RH_pol / 3, (x_s, 0, 1)) / sy.integrate(x_s * RH_iso, (x_s, 0, 1)))
    assert abs(mean_cos_LH - (-1.0 / 9.0)) < 1e-14
    assert abs(mean_cos_RH - (+1.0 / 9.0)) < 1e-14

    # 4. Dynamical 3-Body Retarded Survival Evolution (entry_1670)
    r_me = float(m_pos_MeV[0]) / M_MU_PDG
    E_min, E_max = 0.5, 1.5
    N_E = 600
    dE = (E_max - E_min) / N_E
    E_k = E_min + (np.arange(N_E) + 0.5) * dE
    omega_k = E_k - 1.0

    f_at_1 = muon_f(r_me**2)
    J_shape = np.array([(e**5) * muon_f((r_me / e) ** 2) / f_at_1 for e in E_k])

    def evolve_arrowhead(gamma_target: float, t_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        J_k = (gamma_target / (2.0 * math.pi)) * J_shape
        g_k = np.sqrt(J_k * dE)
        H = np.zeros((N_E + 1, N_E + 1), dtype=float)
        H[0, 1:] = g_k
        H[1:, 0] = g_k
        np.fill_diagonal(H[1:, 1:], omega_k)
        evals, evecs = eigh(H)
        c0 = evecs[0, :]
        phases = np.exp(-1j * np.outer(t_arr, evals))
        a_t = phases @ (c0 * c0)
        psi_end = evecs @ (c0 * phases[-1, :])
        unitarity_err = abs(float(np.vdot(psi_end, psi_end).real) - 1.0)
        return a_t, np.abs(a_t) ** 2, unitarity_err

    def evolve_volterra(gamma_target: float, t_max: float, n_steps: int) -> tuple[np.ndarray, np.ndarray]:
        dt = t_max / n_steps
        t_v = np.linspace(0.0, t_max, n_steps + 1)
        J_k = (gamma_target / (2.0 * math.pi)) * J_shape
        K_v = np.exp(-1j * np.outer(t_v, omega_k)) @ (J_k * dE)
        a_v = np.zeros(n_steps + 1, dtype=complex)
        a_v[0] = 1.0 + 0.0j
        for n in range(n_steps):
            if n == 0:
                Rn = 0.0j
            else:
                w_trap = np.ones(n + 1)
                w_trap[0] = 0.5
                w_trap[-1] = 0.5
                Rn = -dt * np.sum(w_trap * K_v[n::-1] * a_v[: n + 1])
            partial = 0.5 * K_v[n + 1] * a_v[0]
            if n >= 1:
                partial += np.sum(K_v[n:0:-1] * a_v[1 : n + 1])
            rhs_val = a_v[n] + 0.5 * dt * Rn - 0.5 * (dt**2) * partial
            a_v[n + 1] = rhs_val / (1.0 + 0.25 * (dt**2) * K_v[0])
        return t_v, a_v

    gamma_ref = 1e-3
    t_zeno = np.linspace(0.02, 0.30, 15)
    t_fgr = np.linspace(20.0, 120.0, 41)
    t_all = np.concatenate([[0.0], t_zeno, t_fgr])
    a_schr, P_schr, unit_err = evolve_arrowhead(gamma_ref, t_all)
    assert unit_err < 1e-12, f"Unitarity error too large: {unit_err}"

    t_vol, a_vol = evolve_volterra(gamma_ref, 120.0, 1200)
    a_schr_on_vol, _, unit_err_vol = evolve_arrowhead(gamma_ref, t_vol)
    volterra_max_err = float(np.max(np.abs(a_vol - a_schr_on_vol)))
    assert volterra_max_err < 1e-5, f"Volterra vs Schrodinger mismatch: {volterra_max_err}"

    Omega_Z2 = float(np.sum((gamma_ref / (2.0 * math.pi)) * J_shape * dE))
    loss_zeno = 1.0 - P_schr[1 : 1 + len(t_zeno)]
    zeno_slope_log = float(np.polyfit(np.log(t_zeno[:6]), np.log(loss_zeno[:6]), 1)[0])
    zeno_coeff_ratio = float(loss_zeno[0] / (Omega_Z2 * t_zeno[0] ** 2))
    assert abs(zeno_slope_log - 2.0) < 0.01
    assert abs(zeno_coeff_ratio - 1.0) < 0.01

    J_ref = (gamma_ref / (2.0 * math.pi)) * J_shape
    sinc2_loss_fgr = np.array([
        float(np.sum(J_ref * dE * (t**2) * (np.sinc(omega_k * t / (2.0 * math.pi)) ** 2)))
        for t in t_fgr
    ])
    neg_ln_P_fgr = -np.log(P_schr[1 + len(t_zeno) :])
    gamma_fit_ref = float(np.polyfit(t_fgr, neg_ln_P_fgr, 1)[0])
    fgr_rel_err = abs(gamma_fit_ref - gamma_ref) / gamma_ref
    sinc2_slope_fit = float(np.polyfit(t_fgr, sinc2_loss_fgr, 1)[0])
    assert fgr_rel_err < 0.015
    assert abs(sinc2_slope_fit - gamma_ref) / gamma_ref < 0.01

    scaling_rows = []
    for scale in (0.2, 0.5, 1.0, 2.0):
        g_t = gamma_ref * scale
        _, P_sc, u_e = evolve_arrowhead(g_t, t_fgr)
        assert u_e < 1e-12
        gam_meas = float(np.polyfit(t_fgr, -np.log(P_sc), 1)[0])
        scaling_rows.append({
            "G2_scale": scale,
            "gamma_exact": g_t,
            "gamma_measured": gam_meas,
            "gamma_over_G2_norm": gam_meas / g_t,
        })
    extrap_val = float(np.polyfit([r["G2_scale"] for r in scaling_rows[:3]], [r["gamma_over_G2_norm"] for r in scaling_rows[:3]], 1)[1])
    assert abs(extrap_val - 1.0) < 0.005

    # 5. Tree Muon Lifetime Benchmarks
    def tree_muon_tau_us(m_mu_MeV: float, m_e_MeV: float) -> tuple[float, float]:
        x = (m_e_MeV / m_mu_MeV) ** 2
        fx = muon_f(x)
        gamma_MeV = (G_MU_PHYS**2) * (m_mu_MeV**5) * fx / (192.0 * math.pi**3)
        tau_us = (HBAR_MEV_S / gamma_MeV) * 1e6
        return tau_us, fx

    tau_mixed_us, f_mixed = tree_muon_tau_us(M_MU_PDG, float(m_pos_MeV[0]))
    assert abs(tau_mixed_us - 2.18814) < 5e-4
    m_mu_p297_zerofit = P297_M_MU_OVER_M_E * float(m_pos_MeV[0])
    tau_p297_zerofit_us, _ = tree_muon_tau_us(m_mu_p297_zerofit, float(m_pos_MeV[0]))
    m_mu_p297_matched = P297_M_MU_OVER_M_E * M_E_PDG
    tau_p297_matched_us, _ = tree_muon_tau_us(m_mu_p297_matched, M_E_PDG)

    return {
        "wronskian_endpoint_residues": wronskian_modes,
        "b0_sq_exact": b0_sq_exact,
        "b0_sq_asymptotic": b0_sq_asymp,
        "universality_test": {
            "degenerate_b_nu_H_ee_over_H_mumu": univ_deg_ratio,
            "nondegenerate_b_nu_H_ee_over_H_mumu": univ_nondeg_ratio,
            "unitarity_alone_does_not_enforce_universality": True,
        },
        "chirality_endpoint_controls": {
            "LH_mean_cos_theta_over_Pmu": mean_cos_LH,
            "RH_flip_mean_cos_theta_over_Pmu": mean_cos_RH,
            "RH_flip_preserves_inclusive_rate": True,
            "mirrored_vectorlike_asymmetry_zero": True,
        },
        "retarded_3body_evolution": {
            "N_E_modes": N_E,
            "dE_over_m_mu": dE,
            "unitarity_err_max": max(unit_err, unit_err_vol),
            "volterra_vs_schrodinger_max_abs_err": volterra_max_err,
            "early_zeno_power_law_slope": zeno_slope_log,
            "early_zeno_coeff_ratio": zeno_coeff_ratio,
            "fgr_measured_gamma": gamma_fit_ref,
            "fgr_exact_2pi_J": gamma_ref,
            "fgr_rel_err": fgr_rel_err,
            "sinc2_slope_ratio": sinc2_slope_fit / gamma_ref,
            "scaled_coupling_extrapolation_G2_to_0": extrap_val,
            "scaling_rows": scaling_rows,
        },
        "tree_benchmarks_honestly_labeled": {
            "note": "Tree-level benchmarks with physical G_mu imported (NOT derived G_mu and NOT QED radiatively corrected).",
            "mixed_PDG_mmu_P290_me": {
                "m_mu_MeV": M_MU_PDG,
                "m_e_MeV": float(m_pos_MeV[0]),
                "f_x": f_mixed,
                "tau_tree_us": tau_mixed_us,
            },
            "P297_matched_me": {
                "m_mu_MeV": m_mu_p297_matched,
                "m_e_MeV": M_E_PDG,
                "tau_tree_us": tau_p297_matched_us,
            },
            "P297_zerofit_me": {
                "m_mu_MeV": m_mu_p297_zerofit,
                "m_e_MeV": float(m_pos_MeV[0]),
                "tau_tree_us": tau_p297_zerofit_us,
            },
        },
    }


# =============================================================================
# PILLAR 3: row-25-weak-beta-decay
# =============================================================================
T_SU3 = np.zeros((8, 3, 3), dtype=complex)
T_SU3[0] = [[0, 1, 0], [1, 0, 0], [0, 0, 0]]
T_SU3[1] = [[0, -1j, 0], [1j, 0, 0], [0, 0, 0]]
T_SU3[2] = [[1, 0, 0], [0, -1, 0], [0, 0, 0]]
T_SU3[3] = [[0, 0, 1], [0, 0, 0], [1, 0, 0]]
T_SU3[4] = [[0, 0, -1j], [0, 0, 0], [1j, 0, 0]]
T_SU3[5] = [[0, 0, 0], [0, 0, 1], [0, 1, 0]]
T_SU3[6] = [[0, 0, 0], [0, 0, -1j], [0, 1j, 0]]
T_SU3[7] = np.diag([1.0, 1.0, -2.0]) / math.sqrt(3.0)
T_SU3 *= 0.5
E_S = np.array([[1, 0], [-1j, 0], [0, 1], [0, -1j]], dtype=complex)
TAU_SU2 = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]], dtype=complex)


def solve_meson_matching_em6144() -> dict:
    r_ud, dK2_strong = 0.4529, 6144.587

    def resid(beta: float) -> float:
        if abs(beta) < 1e-14:
            a_v, b_v = M_PI2, R_F * M_K2
        else:
            a_v = (-1.0 + math.sqrt(1.0 + 4.0 * beta * M_PI2)) / (2.0 * beta)
            b_v = (-1.0 + math.sqrt(1.0 + 4.0 * beta * R_F * M_K2)) / (2.0 * beta)
        ell_v = (R_F - 1.0) / (b_v - a_v)
        delta_v = a_v * (1.0 - r_ud) / (1.0 + r_ud)
        return (1.0 + 2.0 * beta * b_v - ell_v * M_K2) * delta_v / R_F - dK2_strong

    beta = float(brentq(resid, -5e-7, 1e-5, xtol=1e-18, rtol=1e-14))
    a = (-1.0 + math.sqrt(1.0 + 4.0 * beta * M_PI2)) / (2.0 * beta)
    b = (-1.0 + math.sqrt(1.0 + 4.0 * beta * R_F * M_K2)) / (2.0 * beta)
    ell = (R_F - 1.0) / (b - a)
    delta = a * (1.0 - r_ud) / (1.0 + r_ud)
    return {"a": a, "b": b, "beta": beta, "ell": ell, "delta": delta, "r_ud": r_ud}


def solve_baryon_bvp_and_gA(
    k4: float,
    gw: float,
    ell_a: float = 0.0,
    a_u: float = M_PI_U**2,
    beta_a2_u: float = 0.0,
    rmax: float = 7.5,
    warm_start: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict:
    """Solve hedgehog baryon BVP and evaluate exact PCAC vs direct Noether g_A."""
    rb_min = 1e-3
    rbm = np.geomspace(rb_min, rmax, 360)
    rbm[0], rbm[-1] = rb_min, rmax

    def make_ode_bc(mV_c: float, k4_c: float, gw_c: float, ea_c: float, au_c: float, ba2_c: float):
        cc = gw_c / (2.0 * math.pi**2)

        def ode(r, y):
            F_, Fp_, u_, up_ = y
            sF_, cF_, s2F_ = np.sin(F_), np.cos(F_), np.sin(2.0 * F_)
            s2_ = sF_**2
            w0p_ = (r * up_ - u_) / (r**2)
            Z0 = 1.0 + ea_c * (cF_ - 1.0)
            Z0p = -ea_c * sF_
            V0p = sF_ * (au_c + ba2_c * cF_)
            denom = r**2 * Z0 + 2.0 * k4_c * s2_
            Fpp_ = (
                -2.0 * r * Z0 * Fp_
                - 0.5 * (r**2) * Z0p * (Fp_**2)
                - k4_c * s2F_ * (Fp_**2)
                + Z0p * s2_
                + s2F_ * (Z0 + k4_c * s2_ / r**2)
                + (r**2) * V0p
                + cc * w0p_ * s2_
            ) / denom
            upp_ = (mV_c**2) * u_ + cc * Fp_ * s2_ / r
            return np.vstack([Fp_, Fpp_, up_, upp_])

        def bc(ya, yb):
            Fa, Fpa, ua, upa = ya
            Fb, Fpb, ub, upb = yb
            bc_F0 = (Fa - math.pi) - Fpa * rb_min
            bc_u0 = (rb_min * upa - ua) - (1.0 / 3.0) * (mV_c**2 * ua + cc * (Fpa**3) * rb_min) * (rb_min**2)
            m_eff = math.sqrt(au_c + ba2_c)
            kr = m_eff * rmax
            slope_F = (kr**2 + 2.0 * kr + 2.0) / (rmax * (1.0 + kr))
            return np.array([bc_F0, bc_u0, Fpb + slope_F * Fb, upb + mV_c * ub])

        return ode, bc

    if warm_start is not None:
        x_c, y_c = warm_start
    else:
        F_init = 2.0 * np.arctan((0.7 / rbm) ** 2) * np.exp(-0.5 * M_PI_U * rbm)
        u_init = rbm * 0.5 * np.exp(-1.5 * rbm)
        y_c = np.vstack([F_init, np.gradient(F_init, rbm), u_init, np.gradient(u_init, rbm)])
        x_c = rbm
        for mV_s in (2.5, 4.5, 6.5, M_V_U):
            k4_s = k4 if mV_s == M_V_U else max(k4, 0.03)
            sol_s = solve_bvp(
                *make_ode_bc(mV_s, k4_s, gw, 0.0, M_PI_U**2, 0.0),
                x_c, y_c, tol=1e-7, bc_tol=1e-9, max_nodes=30000,
            )
            assert sol_s.success
            x_c, y_c = sol_s.x, sol_s.y

    sol = solve_bvp(
        *make_ode_bc(M_V_U, k4, gw, ell_a, a_u, beta_a2_u),
        x_c, y_c, tol=1e-9, bc_tol=1e-11, max_nodes=40000,
    )
    assert sol.success

    def ode_tor(r, y):
        psi_, psip_ = y
        Fv, Fpv, _, _ = sol.sol(r)
        return np.vstack([psip_, (2.0 / r**2 + M_V_U**2) * psi_ + (gw / (2.0 * math.pi**2)) * Fpv * np.sin(Fv) ** 2])

    def bc_tor(ya, yb):
        return np.array([rb_min * ya[1] - 2.0 * ya[0], yb[1] + M_V_U * yb[0]])

    psi_init = (rbm**2) * np.exp(-2.0 * rbm)
    sol_tor = solve_bvp(
        ode_tor, bc_tor, rbm, np.vstack([psi_init, np.gradient(psi_init, rbm)]),
        tol=1e-9, bc_tol=1e-11, max_nodes=40000,
    )
    assert sol_tor.success

    r = np.geomspace(rb_min, rmax, 3000)
    F, Fp, u, up = sol.sol(r)
    psi, psip = sol_tor.sol(r)
    w0 = u / r
    w0p = (r * up - u) / (r**2)

    sF = np.sin(F)
    s2 = sF**2
    cF = np.cos(F)
    s2F = np.sin(2.0 * F)
    G = Fp**2 + 2.0 * s2 / r**2
    Z0 = 1.0 + ell_a * (cF - 1.0)
    Z0p = -ell_a * sF
    V0 = a_u * (1.0 - cF) + 0.5 * beta_a2_u * s2
    V0p = sF * (a_u + beta_a2_u * cF)
    B0 = -s2 * Fp / (2.0 * math.pi**2 * r**2)

    pref = 4.0 * math.pi * FP
    E2_Z = float(pref * trapezoid(r**2 * 0.5 * Z0 * G, r))
    E4 = float(pref * trapezoid(r**2 * k4 * (s2 / r**2) * (Fp**2 + 0.5 * s2 / r**2), r))
    E_V = float(pref * trapezoid(r**2 * V0, r))
    K_w = float(pref * trapezoid(r**2 * 0.5 * w0p**2, r))
    M_w = float(pref * trapezoid(r**2 * 0.5 * (M_V_U**2) * w0**2, r))
    E_wB = float(pref * trapezoid(r**2 * gw * w0 * B0, r))
    E_tot = E2_Z + E4 + E_V - K_w - M_w + E_wB
    virial_rel = abs((E4 + K_w + 3.0 * M_w) - (E2_Z + 3.0 * E_V)) / (E2_Z + 3.0 * E_V)
    assert virial_rel < 1e-6

    m_eff = math.sqrt(a_u + beta_a2_u)
    kr_end = m_eff * rmax
    C_tail = F[-1] * (rmax**2) / (1.0 + kr_end)
    pcac_integrand = (r**3) * (V0p + 0.5 * Z0p * G)
    g_A_pcac_box = (8.0 * math.pi / 9.0) * float(trapezoid(pcac_integrand, r))
    g_A_pcac_tail = (8.0 * math.pi / 9.0) * C_tail * (3.0 + 3.0 * kr_end + kr_end**2)
    g_A_pcac_full = g_A_pcac_box + g_A_pcac_tail

    g_A_e2 = -(8.0 * math.pi / 9.0) * float(trapezoid(Z0 * (r**2 * Fp + r * s2F), r))
    g_A_e4 = -(8.0 * math.pi / 9.0) * float(trapezoid(k4 * (2.0 * s2 * Fp + r * s2F * (Fp**2 + s2 / r**2)), r))
    g_A_om = -(8.0 * math.pi / 9.0) * float(trapezoid((gw / (2.0 * math.pi**2)) * r * w0p * s2, r))
    bdy = rmax * (rmax**2 * Z0[-1] + 2.0 * k4 * s2[-1]) * Fp[-1]
    g_A_noether_box = g_A_e2 + g_A_e4 + g_A_om + (8.0 * math.pi / 9.0) * bdy
    g_A_rel_diff = abs(g_A_pcac_box - g_A_noether_box) / g_A_pcac_box
    assert g_A_rel_diff < 1e-6, f"PCAC vs Noether g_A mismatch: {g_A_rel_diff}"

    return {
        "r": r, "F": F, "Fp": Fp, "w0": w0, "psi": psi,
        "E_tot_MeV": E_tot, "virial_rel_err": virial_rel,
        "g_A_pcac_full": g_A_pcac_full,
        "g_A_noether_box_rel_diff": g_A_rel_diff,
        "g_A_breakdown": {"E2_Z": g_A_e2, "E4": g_A_e4, "omega": g_A_om},
        "k4": k4, "gw": gw, "sol_xy": (sol.x, sol.y),
    }


def eval_feynman_hellmann_gS(prof: dict, mp: dict, L: int = 4, Nt: int = 16, Ny: int = 4, mode: str = "lb") -> dict:
    """Exact Feynman-Hellmann g_S = d Delta_QCD / d(m_d - m_u) at e=0 with odd spurion-reversal control."""
    r, F, Fp, psi = prof["r"], prof["F"], prof["Fp"], prof["psi"]
    k4, gw = prof["k4"], prof["gw"]
    sF = np.sin(F)
    s2 = sF**2
    cF = np.cos(F)
    G = Fp**2 + 2.0 * s2 / r**2

    def it(y: np.ndarray) -> float:
        return float(trapezoid(y, r))

    w_lam_pi = (8.0 * math.pi / 3.0 / FP) * r**2 * s2 * (1.0 + k4 * (Fp**2 + s2 / r**2))
    w_lam_tor = -(4.0 * gw / (3.0 * math.pi * FP)) * psi * Fp * s2
    Lam_tot = it(w_lam_pi + w_lam_tor)
    I2_bare = it((2.0 * math.pi / FP) * r**2 * (1.0 - cF) * (1.0 + 0.25 * k4 * G))
    AF = it((4.0 * math.pi / FP) * r**2 * (1.0 - cF))
    J_sin2 = it((4.0 * math.pi / FP) * r**2 * s2)
    J_sin2c = it((4.0 * math.pi / FP) * r**2 * s2 * cF)
    J_1mc_c = it((4.0 * math.pi / FP) * r**2 * (1.0 - cF) * cF)
    J_1mc_2mc = it((4.0 * math.pi / FP) * r**2 * (1.0 - cF) * (2.0 - cF))
    Hc = (FP / 2.0) * it(4.0 * math.pi * r**2 * G * cF)

    ell, a, b, beta, delta = mp["ell"], mp["a"], mp["b"], mp["beta"], mp["delta"]

    def delta_I_lin(M: np.ndarray) -> np.ndarray:
        out = np.zeros((7, 7), dtype=float)
        M_ll = M[:2, :2]
        M_ls = M[:2, 2]
        xs = M[2, 2].real
        x0 = 0.5 * (M_ll[0, 0] + M_ll[1, 1]).real
        M_tl = M_ll - x0 * np.eye(2)
        out[0, 0] = out[1, 1] = out[2, 2] = ell * (2.0 / 3.0) * x0 * J_sin2c
        c_ls = ell * (1.0 / 6.0) * J_sin2
        for i in range(3):
            v = TAU_SU2[i] @ M_ls
            for al in range(4):
                val = c_ls * np.vdot(E_S[al], v).real
                out[i, 3 + al] = val
                out[3 + al, i] = val
        diag_ss = ell * 0.25 * (xs * AF + x0 * J_1mc_c)
        c_tl = -ell * (1.0 / 12.0) * J_1mc_2mc
        for al in range(4):
            out[3 + al, 3 + al] += diag_ss
            for be in range(4):
                out[3 + al, 3 + be] += c_tl * np.vdot(E_S[al], M_tl @ E_S[be]).real
        return out

    def I_mat(X_A: np.ndarray) -> np.ndarray:
        I0 = np.diag([Lam_tot - ell * a * (2.0 / 3.0) * J_sin2] * 3 + [I2_bare - ell * a * 0.5 * AF] * 4)
        return I0 + delta_I_lin(X_A)

    def V_stat(X_A: np.ndarray) -> float:
        X_ll = X_A[:2, :2]
        X_ls = X_A[:2, 2]
        tr1 = np.trace(X_ll).real
        tr2 = np.trace(X_ll @ X_ll).real
        ls2 = np.vdot(X_ls, X_ls).real
        return float(0.5 * (AF + ell * Hc) * tr1 + beta * ((1.0 / 12.0) * J_sin2 * (tr2 + tr1**2) + 0.25 * AF * ls2))

    def dV_stat(X0: np.ndarray, dX: np.ndarray) -> float:
        X0_ll = X0[:2, :2]
        X0_ls = X0[:2, 2]
        dX_ll = dX[:2, :2]
        dX_ls = dX[:2, 2]
        tr1_0 = np.trace(X0_ll).real
        d_tr1 = np.trace(dX_ll).real
        return float(
            0.5 * (AF + ell * Hc) * d_tr1
            + beta * ((1.0 / 12.0) * J_sin2 * (2.0 * np.trace(X0_ll @ dX_ll).real + 2.0 * tr1_0 * d_tr1)
                      + 0.25 * AF * 2.0 * np.vdot(X0_ls, dX_ls).real)
        )

    dim = 2 * L + 1

    def eval_basis_and_R(A: np.ndarray):
        t = (A[2, 2] * A[2, 2].conj()).real
        X = A[0, :2] * A[2, 2].conj()
        Z = -A[0, 2] * A[2, :2] * (A[2, 2].conj() ** 2)
        psi_b = np.zeros((dim, 2), dtype=complex)
        for i in range(L + 1):
            psi_b[i] = X * (t**i)
        for j in range(L):
            psi_b[L + 1 + j] = Z * (t**j)
        Rpsi = np.zeros((7, dim, 2), dtype=complex)
        for a_i in range(7):
            AT = A @ T_SU3[a_i]
            Rt = AT[2, 2] * A[2, 2].conj() - A[2, 2] * AT[2, 2].conj()
            RX = AT[0, :2] * A[2, 2].conj() - A[0, :2] * AT[2, 2].conj()
            RZ = (
                -AT[0, 2] * A[2, :2] * (A[2, 2].conj() ** 2)
                - A[0, 2] * AT[2, :2] * (A[2, 2].conj() ** 2)
                + 2.0 * A[0, 2] * A[2, :2] * A[2, 2].conj() * AT[2, 2].conj()
            )
            for i in range(L + 1):
                Rpsi[a_i, i] = RX * (t**i) + (i * X * (t ** (i - 1)) * Rt if i > 0 else 0.0)
            for j in range(L):
                Rpsi[a_i, L + 1 + j] = RZ * (t**j) + (j * Z * (t ** (j - 1)) * Rt if j > 0 else 0.0)
        return psi_b, Rpsi

    def make_A(t: float, y: float) -> np.ndarray:
        st, rt = math.sqrt(max(0.0, 1.0 - t)), math.sqrt(max(0.0, t))
        sy_v, cy_v = math.sqrt(max(0.0, y)), math.sqrt(max(0.0, 1.0 - y))
        return np.array([[cy_v, -sy_v * rt, sy_v * st], [sy_v, cy_v * rt, -cy_v * st], [0.0, st, rt]], dtype=complex)

    xt, wt = np.polynomial.legendre.leggauss(Nt)
    xt, wt = 0.5 * (xt + 1.0), 0.5 * wt
    xy, wy = np.polynomial.legendre.leggauss(Ny)
    xy, wy = 0.5 * (xy + 1.0), 0.5 * wy

    geom = []
    for it_i, t in enumerate(xt):
        for iy_i, y in enumerate(xy):
            w = 2.0 * (1.0 - t) * wt[it_i] * wy[iy_i]
            A = make_A(float(t), float(y))
            psi_b, Rpsi = eval_basis_and_R(A)
            geom.append((w, A, psi_b, Rpsi, psi_b.conj() @ psi_b.T))

    def assemble_H_and_dH(eps_spurion: float):
        G_mat = np.zeros((dim, dim), dtype=complex)
        H_mat = np.zeros((dim, dim), dtype=complex)
        dH_mat = np.zeros((dim, dim), dtype=complex)
        X_diag = np.diag([a - eps_spurion, a + eps_spurion, 2.0 * b - a])
        dX_diag = np.diag([-1.0, 1.0, 0.0])
        for w, A, psi_b, Rpsi, G_loc in geom:
            X_A = A.conj().T @ X_diag @ A
            dX_A = A.conj().T @ dX_diag @ A
            I0 = I_mat(X_A)
            I0_inv = np.linalg.inv(I0)
            dI = delta_I_lin(dX_A)
            dI_inv = -I0_inv @ dI @ I0_inv
            if mode == "lb":
                da_ld = np.zeros(7)
                d_da_ld = np.zeros(7)
                for a_i in range(7):
                    da_I0 = delta_I_lin(1j * (X_A @ T_SU3[a_i] - T_SU3[a_i] @ X_A))
                    da_dI = delta_I_lin(1j * (dX_A @ T_SU3[a_i] - T_SU3[a_i] @ dX_A))
                    da_ld[a_i] = np.trace(I0_inv @ da_I0).real
                    d_da_ld[a_i] = np.trace(dI_inv @ da_I0 + I0_inv @ da_dI).real
                Qpsi = Rpsi + (0.25j * da_ld[:, None, None]) * psi_b[None, :, :]
                dQpsi = (0.25j * d_da_ld[:, None, None]) * psi_b[None, :, :]
            else:
                Qpsi = Rpsi
                dQpsi = None
            G_mat += w * G_loc
            H_mat += w * V_stat(X_A) * G_loc
            dH_mat += w * dV_stat(X_A, dX_A) * G_loc
            IQ = np.einsum("ab,bjs->ajs", I0_inv, Qpsi)
            H_mat += w * 0.5 * np.einsum("ais,ajs->ij", Qpsi.conj(), IQ)
            dIQ = np.einsum("ab,bjs->ajs", dI_inv, Qpsi)
            dT_loc = 0.5 * np.einsum("ais,ajs->ij", Qpsi.conj(), dIQ)
            if dQpsi is not None:
                dT_loc += 0.5 * (
                    np.einsum("ais,ajs->ij", dQpsi.conj(), IQ) + np.einsum("ais,ajs->ij", IQ.conj(), dQpsi)
                )
            dH_mat += w * dT_loc
        return H_mat.real, dH_mat.real, G_mat.real

    H0, dH0, G0 = assemble_H_and_dH(0.0)
    evals0, evecs0 = eigh(H0, G0)
    c0 = evecs0[:, 0]
    c0 /= math.sqrt(float(c0 @ G0 @ c0))
    dEp_deps_FH = float(c0 @ dH0 @ c0)
    dDelta_ddelta_FH = -2.0 * dEp_deps_FH

    eps_fd = 100.0
    Hp, _, Gp = assemble_H_and_dH(+eps_fd)
    Hm, _, Gm = assemble_H_and_dH(-eps_fd)
    Ep_plus = float(eigh(Hp, Gp)[0][0])
    Ep_minus = float(eigh(Hm, Gm)[0][0])
    # Odd mass-spurion reversal: Delta(+eps) = E_p(-eps) - E_p(+eps) = -Delta(-eps)
    Delta_plus_eps = Ep_minus - Ep_plus
    Delta_minus_eps = Ep_plus - Ep_minus
    dDelta_ddelta_FD = (Delta_plus_eps - Delta_minus_eps) / (2.0 * eps_fd)
    fh_vs_fd_rel_err = abs(dDelta_ddelta_FH - dDelta_ddelta_FD) / abs(dDelta_ddelta_FH)
    assert fh_vs_fd_rel_err < 1e-6, f"Feynman-Hellmann vs odd-reversal FD mismatch: {fh_vs_fd_rel_err}"

    B0_MeV = delta / DM_MSBAR_MEV
    Delta_QCD_MeV = dDelta_ddelta_FH * delta
    g_S_FH = dDelta_ddelta_FH * B0_MeV
    assert abs(g_S_FH - Delta_QCD_MeV / DM_MSBAR_MEV) < 1e-12

    return {
        "mode": mode,
        "k4": k4,
        "dDelta_ddelta_FH_MeV_inv": dDelta_ddelta_FH,
        "dDelta_ddelta_FD_MeV_inv": dDelta_ddelta_FD,
        "fh_vs_odd_reversal_rel_err": fh_vs_fd_rel_err,
        "Delta_QCD_MeV": Delta_QCD_MeV,
        "B0_MSbar2GeV_MeV": B0_MeV,
        "g_S_model_MSbar2GeV": g_S_FH,
        "EM_isolated_e_zero": True,
    }


def verify_row25_weak_beta_decay(m_e_p290_MeV: float) -> dict:
    # 1. Exact Kinematic Threshold Map (entry_1671)
    Delta_LB_exact = 0.06362768268989305
    Delta_Haar_exact = -0.015558014002825526
    Delta_EM_LB = -1.039802007787752 + 0.18773576503191836

    mu_ep = (m_e_p290_MeV * M_P_PDG) / (m_e_p290_MeV + M_P_PDG)
    B_H_MeV = 0.5 * (ALPHA_EM**2) * mu_ep
    B_H_eV = B_H_MeV * 1e6
    assert abs(B_H_eV - 18.938) < 0.005

    def audit_thresholds(Delta_MeV: float) -> dict:
        free_beta_Q = Delta_MeV - m_e_p290_MeV
        bound_beta_Q = Delta_MeV - (m_e_p290_MeV - B_H_MeV)
        h_capture_Q = (m_e_p290_MeV - B_H_MeV) - Delta_MeV
        p_beta_plus_Q = -Delta_MeV - m_e_p290_MeV
        return {
            "Delta_MeV": Delta_MeV,
            "free_neutron_beta_Q_MeV": free_beta_Q,
            "free_neutron_beta_open": free_beta_Q > 0.0,
            "bound_neutron_beta_to_H_Q_MeV": bound_beta_Q,
            "bound_neutron_beta_to_H_open": bound_beta_Q > 0.0,
            "H_1S_capture_Q_MeV": h_capture_Q,
            "H_1S_capture_open": h_capture_Q > 0.0,
            "isolated_proton_beta_plus_Q_MeV": p_beta_plus_Q,
            "isolated_proton_beta_plus_open": p_beta_plus_Q > 0.0,
        }

    thresh_LB = audit_thresholds(Delta_LB_exact)
    thresh_LB_rounded = audit_thresholds(0.0636)
    thresh_Haar = audit_thresholds(Delta_Haar_exact)
    thresh_gap = audit_thresholds(m_e_p290_MeV - 0.5 * B_H_MeV)

    assert not thresh_LB["free_neutron_beta_open"] and thresh_LB["H_1S_capture_open"]
    assert abs(thresh_LB_rounded["H_1S_capture_Q_MeV"] - 0.648185) < 5e-6
    assert not thresh_Haar["isolated_proton_beta_plus_open"] and thresh_Haar["H_1S_capture_open"]
    assert not thresh_gap["free_neutron_beta_open"] and not thresh_gap["H_1S_capture_open"] and thresh_gap["bound_neutron_beta_to_H_open"]

    # 2. Exact Singlet (F=0) vs Triplet (F=1) Hydrogen 1S Capture Rates (entry_1671)
    M_H_MeV = M_P_PDG + m_e_p290_MeV - B_H_MeV
    m_n_MeV = M_P_PDG + Delta_LB_exact
    E_nu_MeV = (M_H_MeV**2 - m_n_MeV**2) / (2.0 * M_H_MeV)
    psi0_sq = ((ALPHA_EM * mu_ep) ** 3) / math.pi
    prefactor_MeV = (G_MU_PHYS**2) * V_UD_SQ_ILLUST * psi0_sq * (E_nu_MeV**2) / (2.0 * math.pi)
    prefactor_s_inv = prefactor_MeV / HBAR_MEV_S
    assert abs(prefactor_s_inv - 5.828e-10) / 5.828e-10 < 5e-3

    f_mu_mixed = muon_f((m_e_p290_MeV / M_MU_PDG) ** 2)
    gamma_mu_MeV = (G_MU_PHYS**2) * (M_MU_PDG**5) * f_mu_mixed / (192.0 * math.pi**3)

    def capture_rates(g_A_val: float) -> dict:
        S0 = (1.0 + 3.0 * g_A_val) ** 2
        S1 = (1.0 - g_A_val) ** 2
        S_avg = 0.25 * S0 + 0.75 * S1
        assert abs(S_avg - (1.0 + 3.0 * g_A_val**2)) < 1e-14
        G0_s = prefactor_s_inv * S0
        G1_s = prefactor_s_inv * S1
        ratio_0_formula = (96.0 * math.pi**2 * V_UD_SQ_ILLUST * psi0_sq * (E_nu_MeV**2) * S0) / (
            (M_MU_PDG**5) * f_mu_mixed
        )
        ratio_0_direct = (prefactor_MeV * S0) / gamma_mu_MeV
        assert abs(ratio_0_formula - ratio_0_direct) / ratio_0_direct < 1e-13
        sec_per_yr = 365.25 * 86400.0
        return {
            "g_A": g_A_val,
            "spin_factor_F0_singlet": S0,
            "spin_factor_F1_triplet": S1,
            "spin_average_check": S_avg,
            "Gamma_F0_s_inv": G0_s,
            "Gamma_F1_s_inv": G1_s,
            "tau_F0_s": (1.0 / G0_s) if G0_s > 0.0 else None,
            "tau_F0_yr": (1.0 / G0_s / sec_per_yr) if G0_s > 0.0 else None,
            "tau_F1_s": (1.0 / G1_s) if G1_s > 0.0 else None,
            "tau_F1_yr": (1.0 / G1_s / sec_per_yr) if G1_s > 0.0 else None,
            "Gamma_F0_over_Gamma_mu": ratio_0_formula,
        }

    # 3. Re-Evaluate Noether/PCAC g_A & Feynman-Hellmann g_S at BOTH P282 kappa4 and P298 kappa4_new
    mp = solve_meson_matching_em6144()
    ell_a = mp["ell"] * mp["a"]
    a_u = mp["a"] / (FP**2)
    beta_a2_u = mp["beta"] * (mp["a"] ** 2) / (FP**2)

    bvp_bare_p282 = solve_baryon_bvp_and_gA(K4_P282, G_W, 0.0, M_PI_U**2, 0.0)
    bvp_bare_p298 = solve_baryon_bvp_and_gA(K4_P298, G_W_P298, 0.0, M_PI_U**2, 0.0, warm_start=bvp_bare_p282["sol_xy"])
    bvp_L5L8_p282 = solve_baryon_bvp_and_gA(K4_P282, G_W, ell_a, a_u, beta_a2_u, warm_start=bvp_bare_p282["sol_xy"])
    bvp_L5L8_p298 = solve_baryon_bvp_and_gA(K4_P298, G_W_P298, ell_a, a_u, beta_a2_u, warm_start=bvp_bare_p298["sol_xy"])

    gA_bare_p282 = bvp_bare_p282["g_A_pcac_full"]
    gA_bare_p298 = bvp_bare_p298["g_A_pcac_full"]
    gA_L5L8_p282 = bvp_L5L8_p282["g_A_pcac_full"]
    gA_L5L8_p298 = bvp_L5L8_p298["g_A_pcac_full"]

    assert abs(gA_bare_p282 - 0.820925) < 5e-4
    assert abs(gA_bare_p298 - 0.9523) < 2e-3

    fh_p282_lb = eval_feynman_hellmann_gS(bvp_L5L8_p282, mp, L=4, Nt=16, Ny=4, mode="lb")
    fh_p298_lb = eval_feynman_hellmann_gS(bvp_L5L8_p298, mp, L=4, Nt=16, Ny=4, mode="lb")
    assert abs(fh_p282_lb["Delta_QCD_MeV"] - 0.9156939) < 2e-3

    delta_gS_to_H_stability = ((m_e_p290_MeV - B_H_MeV) - Delta_LB_exact) / DM_MSBAR_MEV
    assert abs(delta_gS_to_H_stability - 0.2520) < 5e-4

    Delta_QCD_lattice = G_S_LATTICE * DM_MSBAR_MEV
    spurion_shift_p282 = (G_S_LATTICE - fh_p282_lb["g_S_model_MSbar2GeV"]) * DM_MSBAR_MEV
    Delta_total_lattice_EFT = Delta_LB_exact + spurion_shift_p282
    assert abs(Delta_total_lattice_EFT - (Delta_QCD_lattice + Delta_EM_LB)) < 2e-3

    cap_p283 = capture_rates(gA_bare_p282)
    cap_p298_bare = capture_rates(gA_bare_p298)
    cap_p298_L5L8 = capture_rates(gA_L5L8_p298)
    cap_blind_gA1 = capture_rates(1.0)
    assert abs(cap_p283["tau_F0_yr"] - 4.535) < 0.05
    assert abs(cap_p283["tau_F1_yr"] - 1695.0) < 20.0
    assert cap_blind_gA1["Gamma_F1_s_inv"] == 0.0 and cap_blind_gA1["spin_factor_F0_singlet"] == 16.0

    # 4. Allowed Free Neutron beta^- Integrals & Near-Threshold Scaling
    def beta_phase_integral(Delta_MeV: float, m_e_MeV: float, coulomb: bool) -> float:
        if Delta_MeV <= m_e_MeV:
            return 0.0
        eps = Delta_MeV - m_e_MeV
        xi, wi = np.polynomial.legendre.leggauss(48)
        u = 0.5 * (xi + 1.0)
        wu = 0.5 * wi
        E = m_e_MeV + eps * (u**2)
        p = u * math.sqrt(eps) * np.sqrt(2.0 * m_e_MeV + eps * (u**2))
        dE_du = 2.0 * eps * u
        if coulomb:
            eta_c = ALPHA_EM * E / np.maximum(p, 1e-30)
            arg = 2.0 * math.pi * eta_c
            Fc = np.where(arg > 50.0, arg, arg / (-np.expm1(-arg)))
        else:
            Fc = 1.0
        integ = p * E * ((Delta_MeV - E) ** 2) * Fc * dE_du
        return float(np.dot(wu, integ))

    eps_tests = [1e-5 * m_e_p290_MeV, 1e-4 * m_e_p290_MeV, 1e-3 * m_e_p290_MeV]
    pw_checks = []
    coul_checks = []
    for eps_v in eps_tests:
        I_pw = beta_phase_integral(m_e_p290_MeV + eps_v, m_e_p290_MeV, coulomb=False)
        I_pw_asymp = (16.0 / 105.0) * m_e_p290_MeV * math.sqrt(2.0 * m_e_p290_MeV) * (eps_v**3.5)
        I_c = beta_phase_integral(m_e_p290_MeV + eps_v, m_e_p290_MeV, coulomb=True)
        I_c_asymp = (2.0 * math.pi * ALPHA_EM / 3.0) * (m_e_p290_MeV**2) * (eps_v**3.0)
        pw_checks.append({"eps_over_me": eps_v / m_e_p290_MeV, "I_exact": I_pw, "I_asymp": I_pw_asymp, "ratio": I_pw / I_pw_asymp})
        coul_checks.append({"eps_over_me": eps_v / m_e_p290_MeV, "I_exact": I_c, "I_asymp": I_c_asymp, "ratio": I_c / I_c_asymp})
    assert abs(pw_checks[0]["ratio"] - 1.0) < 1e-3
    assert abs(coul_checks[0]["ratio"] - 1.0) < 2e-3

    I_phys_coul = beta_phase_integral(1.29333236, M_E_PDG, coulomb=True)
    I_phys_pw = beta_phase_integral(1.29333236, M_E_PDG, coulomb=False)
    f_mu_pdg = muon_f((M_E_PDG / M_MU_PDG) ** 2)
    tau_n_pdg_check_s = (
        HBAR_MEV_S
        / ((G_MU_PHYS**2) * V_UD_SQ_ILLUST * (1.0 + 3.0 * 1.2754**2) * I_phys_coul / (2.0 * math.pi**3))
    )
    ratio_n_over_mu_pdg = 96.0 * V_UD_SQ_ILLUST * (1.0 + 3.0 * 1.2754**2) * I_phys_coul / ((M_MU_PDG**5) * f_mu_pdg)
    assert abs(
        ratio_n_over_mu_pdg
        - ((G_MU_PHYS**2) * V_UD_SQ_ILLUST * (1.0 + 3.0 * 1.2754**2) * I_phys_coul / (2.0 * math.pi**3))
        / ((G_MU_PHYS**2) * (M_MU_PDG**5) * f_mu_pdg / (192.0 * math.pi**3))
    ) < 1e-18

    # 5. Spin Asymmetry A_beta
    def A_beta(gA: float) -> float:
        return 2.0 * gA * (1.0 - gA) / (1.0 + 3.0 * gA**2)

    A_p283 = A_beta(gA_bare_p282)
    A_p298_bare = A_beta(gA_bare_p298)
    A_p298_L5L8 = A_beta(gA_L5L8_p298)
    A_pdg = A_beta(1.2754)
    assert abs(A_p283 - (+0.09731)) < 2e-4
    assert abs(A_pdg - (-0.11947)) < 2e-4
    assert A_p283 > 0.0 and A_p298_bare > 0.0 and A_pdg < 0.0
    assert A_beta(0.0) == 0.0 and A_beta(1.0) == 0.0

    return {
        "kinematic_threshold_map": {
            "m_e_P290_MeV": m_e_p290_MeV,
            "B_H_eV": B_H_eV,
            "P289_LB_exact": thresh_LB,
            "P289_LB_rounded_0p0636": thresh_LB_rounded,
            "P289_Haar_exact": thresh_Haar,
            "binding_width_gap_control": thresh_gap,
        },
        "hydrogen_1S_capture_conditional_diagnostic": {
            "note": "HONEST CONDITIONAL DIAGNOSTIC (NOT an observed H lifetime!). Reflects P289 LB Delta = +0.0636 MeV < P290 m_e = 0.7118 MeV.",
            "E_nu_MeV": E_nu_MeV,
            "prefactor_s_inv": prefactor_s_inv,
            "at_P283_gA_proxy": cap_p283,
            "at_P298_bare_gA": cap_p298_bare,
            "at_P298_L5L8_gA": cap_p298_L5L8,
            "blind_spin_control_gA_1": cap_blind_gA1,
        },
        "reevaluated_noether_gA": {
            "bare_P282_k4_0p01893": {
                "g_A_pcac_full": gA_bare_p282,
                "pcac_vs_noether_rel_diff": bvp_bare_p282["g_A_noether_box_rel_diff"],
                "E_tot_MeV": bvp_bare_p282["E_tot_MeV"],
                "virial_rel_err": bvp_bare_p282["virial_rel_err"],
            },
            "bare_P298_k4_0p02900": {
                "g_A_pcac_full": gA_bare_p298,
                "pcac_vs_noether_rel_diff": bvp_bare_p298["g_A_noether_box_rel_diff"],
                "E_tot_MeV": bvp_bare_p298["E_tot_MeV"],
                "virial_rel_err": bvp_bare_p298["virial_rel_err"],
            },
            "rerelaxed_L5L8_P282_k4": {
                "g_A_pcac_full": gA_L5L8_p282,
                "pcac_vs_noether_rel_diff": bvp_L5L8_p282["g_A_noether_box_rel_diff"],
                "E_tot_MeV": bvp_L5L8_p282["E_tot_MeV"],
                "virial_rel_err": bvp_L5L8_p282["virial_rel_err"],
            },
            "rerelaxed_L5L8_P298_k4": {
                "g_A_pcac_full": gA_L5L8_p298,
                "pcac_vs_noether_rel_diff": bvp_L5L8_p298["g_A_noether_box_rel_diff"],
                "E_tot_MeV": bvp_L5L8_p298["E_tot_MeV"],
                "virial_rel_err": bvp_L5L8_p298["virial_rel_err"],
            },
        },
        "feynman_hellmann_scalar_response_gS": {
            "P282_k4_L5L8_LB": fh_p282_lb,
            "P298_k4_L5L8_LB": fh_p298_lb,
            "delta_gS_to_cross_H_stability_at_LB_EM": delta_gS_to_H_stability,
            "external_lattice_comparator_arXiv_1806_09006": {
                "g_S_lattice": G_S_LATTICE,
                "dm_MSbar_2GeV_MeV": DM_MSBAR_MEV,
                "Delta_QCD_lattice_MeV": Delta_QCD_lattice,
                "non_double_counted_spurion_shift_MeV": spurion_shift_p282,
                "Delta_total_with_LB_EM_MeV": Delta_total_lattice_EFT,
                "opens_free_neutron_beta": Delta_total_lattice_EFT > m_e_p290_MeV,
            },
        },
        "free_neutron_beta_and_asymmetry": {
            "plane_wave_7_over_2_law": pw_checks,
            "point_coulomb_3_0_law": coul_checks,
            "pdg_allowed_reference_point_coulomb": {
                "I_coul_MeV5": I_phys_coul,
                "I_pw_MeV5": I_phys_pw,
                "coulomb_enhancement_factor": I_phys_coul / I_phys_pw,
                "Gamma_n_over_Gamma_mu": ratio_n_over_mu_pdg,
                "tau_n_tree_point_coulomb_s": tau_n_pdg_check_s,
            },
            "spin_asymmetry_A_beta": {
                "at_P283_bare_gA": A_p283,
                "at_P298_bare_gA": A_p298_bare,
                "at_P298_L5L8_gA": A_p298_L5L8,
                "at_PDG_gA_1p2754": A_pdg,
                "zero_crossings": [0.0, 1.0],
                "sign_mismatch_flag": "Model g_A < 1 gives POSITIVE A_beta (opposite to physical negative sign at g_A > 1), even with correct LH lepton chirality!",
            },
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    row23, lam_pos, m_pos_MeV, z_tot = verify_row23_running_coupling()
    row24 = verify_row24_weak_muon_decay(lam_pos, m_pos_MeV)
    row25 = verify_row25_weak_beta_decay(float(m_pos_MeV[0]))
    elapsed = time.perf_counter() - t0

    out = {
        "proposal": "P299",
        "title": "Wave 4D Coupled Closure: All-Mode Running Coupling & Real-Space alpha_V(r), Endpoint Weak Muon Decay & Retarded Memory Kernel, and Neutron Beta vs Hydrogen 1S Capture & Scalar Response g_S",
        "fleet_nodes": [
            "row-23-running-coupling",
            "row-24-weak-muon-decay",
            "row-25-weak-beta-decay",
        ],
        "runtime_seconds": elapsed,
        "row_23_running_coupling": row23,
        "row_24_weak_muon_decay": row24,
        "row_25_weak_beta_decay": row25,
    }
    out_path = Path(__file__).resolve().parent / "results.json"
    out_path.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[PASS] P299 verification complete in {elapsed:.2f}s -> {out_path}")
    print(f"  Row 23: area = {row23['orientation_area']['reconstructed_total_inv_alpha']:.8f} (exact {row23['orientation_area']['exact_4MS_over_3pi_inv_alpha']:.8f}), L_pair = {row23['real_space_alpha_V']['L_pair_threshold_fm']:.5f} fm")
    print(f"  Row 24: b_0^2 = {row24['b0_sq_exact']:.5f}, unitarity = {row24['retarded_3body_evolution']['unitarity_err_max']:.2e}, Volterra err = {row24['retarded_3body_evolution']['volterra_vs_schrodinger_max_abs_err']:.2e}, tau_mu_mixed = {row24['tree_benchmarks_honestly_labeled']['mixed_PDG_mmu_P290_me']['tau_tree_us']:.5f} us")
    print(f"  Row 25: g_A(P282->P298 bare) = {row25['reevaluated_noether_gA']['bare_P282_k4_0p01893']['g_A_pcac_full']:.4f} -> {row25['reevaluated_noether_gA']['bare_P298_k4_0p02900']['g_A_pcac_full']:.4f}, g_S(P282/P298) = {row25['feynman_hellmann_scalar_response_gS']['P282_k4_L5L8_LB']['g_S_model_MSbar2GeV']:.4f} / {row25['feynman_hellmann_scalar_response_gS']['P298_k4_L5L8_LB']['g_S_model_MSbar2GeV']:.4f}, A_beta(P283/P298/PDG) = {row25['free_neutron_beta_and_asymmetry']['spin_asymmetry_A_beta']['at_P283_bare_gA']:+.5f} / {row25['free_neutron_beta_and_asymmetry']['spin_asymmetry_A_beta']['at_P298_bare_gA']:+.5f} / {row25['free_neutron_beta_and_asymmetry']['spin_asymmetry_A_beta']['at_PDG_gA_1p2754']:+.5f}")


if __name__ == "__main__":
    main()
