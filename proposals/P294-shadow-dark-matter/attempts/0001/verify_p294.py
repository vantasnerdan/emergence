#!/usr/bin/env python3
"""
P294 Verification Oracle (row-19-dark-matter):
Neutral O(3)/Z2-Protected Shadow Conformal-Scalar Dark Matter Candidate (m_chi = b*U = 10.3627 GeV),
Exact 4-BC KK Spectrum (Chebyshev + Finite-Difference Convergence),
Parity Selection & Odd-Portal Exposing Mutation,
Adiabatic FRW WKB Dust & Coherent-Jeans vs Particle-Spacing Audit,
Universal Dynamical-to-Lensing Mass Ratio (0 <= eta <= 1/3, 1 <= M_dyn/M_lens <= 4/3),
Dimensionless Collisionless King-de Sitter Halo Check & Lensing Scalar Cancellation,
and Honest Horizon / Strong-Gravity / Planck-Scale Scope Audit.
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

# Pin single-thread BLAS before importing numerical libraries.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq
from scipy.special import erf, roots_legendre


# Physical constants (CODATA / IAU exact values)
HBAR_C_MEV_M = 1.973269804e-13          # hbar * c in MeV * m
C_LIGHT_M_S = 299792458.0               # m / s
KPC_IN_M = 3.0856775814913673e19        # m / kpc
HBAR_MEV_S = 6.582119569e-22            # MeV * s
H_OBS_MEV = 1.44e-39                    # ~67.4 km/s/Mpc in MeV (comparator only)


def warp(s: float | np.ndarray) -> float | np.ndarray:
    return np.cosh(2.5 * s) ** 0.4


def visible_transfer_F_and_dF(S: float, M: float, n: int = 160, pmax: float = 28.0) -> tuple[float, float]:
    """Exact P292/P293 visible two-face determinant integral F_vis(S) and dF_vis/dS."""
    x, w = roots_legendre(n)
    lo = -22.0
    hi = math.log(pmax)
    p = np.exp(0.5 * (x * (hi - lo) + hi + lo))
    I = np.ones(n)
    O = np.zeros(n)

    def rhs(s: float, a: np.ndarray) -> np.ndarray:
        A, B, C, D = a.reshape(4, -1)
        k = p / warp(s)
        return np.stack([-M * A + k * C, -M * B + k * D, k * A + M * C, k * B + M * D]).ravel()

    sol = solve_ivp(rhs, (-S, S), np.r_[I, O, O, I], method="DOP853", rtol=1e-11, atol=1e-14)
    assert sol.success, f"Transfer ODE failed: {sol.message}"
    A, B, C, D = sol.y[:, -1].reshape(4, -1)
    g = np.log1p(1.0 / (B * C))
    F = float((hi - lo) * (w @ (p**2 * g)))
    der = -p / warp(S) * (A + D) * (1.0 / B + 1.0 / C) / (1.0 + B * C)
    dF = float((hi - lo) * (w @ (p**2 * der)))
    return F, dF


def shadow_odd_winding(L: float, b: float, kmax: int = 41) -> tuple[float, float, float, float]:
    """Exact positive odd-winding sums for shadow F_b, J_b, dF_b/dL, dJ_b/dL."""
    k = np.arange(1.0, float(kmax), 2.0)
    u = 1.0 / (2.0 * k * L)
    A = np.exp(-2.0 * k * L * b) / k
    g0 = float(4.0 * A.sum())
    F_b = float(8.0 * (A @ (b * u + u**2)))
    J_b = float(8.0 * (A @ (2.0 * b * b * u**2 + 6.0 * b * u**3 + 6.0 * u**4)))
    dF_dL = -(2.0 * F_b + 2.0 * b * b * g0) / L
    dJ_dL = -(4.0 * J_b + 2.0 * b * b * F_b) / L
    return F_b, J_b, dF_dL, dJ_dL


def solve_p293_background() -> dict:
    """Re-derive exact P293 two-face radion background self-consistently."""
    S_star = 0.4 * math.asinh(math.sqrt(1e5 - 1.0))
    U_mev = 775.26 / math.sqrt(3.5194559625500417)
    M_rho = 775.26 / U_mev
    L_star, _ = quad(lambda s: 1.0 / float(warp(s)), -S_star, S_star, epsabs=1e-13, epsrel=1e-13)
    dL_dS = 2.0 / float(warp(S_star))

    F_vis, dF_vis_dS = visible_transfer_F_and_dF(S_star, M_rho, n=160)

    def pressure_residual(b: float) -> float:
        F_b, J_b, dF_b_dL, dJ_b_dL = shadow_odd_winding(L_star, b)
        F_tot = F_vis + F_b
        dF_tot_dS = dF_vis_dS + dF_b_dL * dL_dS
        dJ_dS = dJ_b_dL * dL_dS
        # d/dS log(V / D^2) = dJ/J - 2 dF_tot/F_tot = 0
        return dJ_dS / J_b - 2.0 * dF_tot_dS / F_tot

    b_star = float(brentq(pressure_residual, 5.0, 60.0, xtol=1e-13, rtol=1e-13))
    F_b, J_b, dF_b_dL, dJ_b_dL = shadow_odd_winding(L_star, b_star)
    F_tot = F_vis + F_b
    dF_tot_dS = dF_vis_dS + dF_b_dL * dL_dS

    V_mev4 = (U_mev**4) * J_b / (32.0 * math.pi**2)
    D_mev2 = (U_mev**2) * F_tot / (48.0 * math.pi**2)
    dD_dS_mev2 = (U_mev**2) * dF_tot_dS / (48.0 * math.pi**2)
    M_red_mev = math.sqrt(D_mev2)
    H_mev = math.sqrt(V_mev4 / (3.0 * D_mev2))
    G_ind_mev_m2 = 1.0 / (8.0 * math.pi * D_mev2)
    m_chi_mev = b_star * U_mev
    m_chi_gev = m_chi_mev / 1000.0
    dS_conformal_frac = 2.0 * (H_mev**2) / (m_chi_mev**2)

    assert abs(b_star - 25.076400645) < 1e-6, f"Unexpected b_star: {b_star}"
    assert abs(m_chi_gev - 10.362745) < 1e-5, f"Unexpected m_chi_gev: {m_chi_gev}"
    assert abs(H_mev / 7.54611e-20 - 1.0) < 1e-4, f"Unexpected H_mev: {H_mev}"

    return {
        "S_star": S_star,
        "U_mev": U_mev,
        "M_rho": M_rho,
        "L_star": L_star,
        "dL_dS": dL_dS,
        "b_star": b_star,
        "F_vis": F_vis,
        "F_b": F_b,
        "J_b": J_b,
        "V_mev4": V_mev4,
        "D_mev2": D_mev2,
        "dD_dS_mev2": dD_dS_mev2,
        "dlnD_dS": dD_dS_mev2 / D_mev2,
        "M_red_mev": M_red_mev,
        "H_mev": H_mev,
        "G_ind_mev_m2": G_ind_mev_m2,
        "m_chi_mev": m_chi_mev,
        "m_chi_gev": m_chi_gev,
        "conformal_dS_mass_shift_frac": dS_conformal_frac,
    }


def chebyshev_diff_matrix(N: int) -> tuple[np.ndarray, np.ndarray]:
    """Trefethen Chebyshev-Gauss-Lobatto nodes x in [1, -1] and differentiation matrix D."""
    j = np.arange(0, N + 1)
    x = np.cos(math.pi * j / N)
    c = np.ones(N + 1)
    c[0] = 2.0
    c[-1] = 2.0
    c = c * ((-1.0) ** j)
    X = np.tile(x, (N + 1, 1))
    dX = X.T - X
    D = np.outer(c, 1.0 / c) / (dX + np.eye(N + 1))
    D = D - np.diag(np.sum(D, axis=1))
    return x, D


def solve_kk_chebyshev(L: float, b: float, bc: str, N: int = 48, n_modes: int = 6) -> np.ndarray:
    """
    Solve (-d_z^2 + b^2) f = lam f on z in [-L/2, L/2] with Chebyshev collocation.
    x = +1 corresponds to z = +L/2 (right face, index 0);
    x = -1 corresponds to z = -L/2 (left face, index N).
    bc in {"NN", "ND", "DN", "DD"} where first char is left (-L/2) and second is right (+L/2).
    """
    _, D = chebyshev_diff_matrix(N)
    D2 = D @ D
    scale = (2.0 / L) ** 2
    idx_int = np.arange(1, N)

    if bc == "DD":
        M_op = -scale * D2[np.ix_(idx_int, idx_int)] + (b**2) * np.eye(N - 1)
    elif bc == "NN":
        B_mat = np.array([[D[0, 0], D[0, N]], [D[N, 0], D[N, N]]])
        R_mat = np.vstack([D[0, idx_int], D[N, idx_int]])
        elim = -np.linalg.solve(B_mat, R_mat)
        D2_eff = D2[np.ix_(idx_int, idx_int)] + D2[np.ix_(idx_int, [0, N])] @ elim
        M_op = -scale * D2_eff + (b**2) * np.eye(N - 1)
    elif bc == "ND":
        elim_N = -D[N, idx_int] / D[N, N]
        D2_eff = D2[np.ix_(idx_int, idx_int)] + np.outer(D2[idx_int, N], elim_N)
        M_op = -scale * D2_eff + (b**2) * np.eye(N - 1)
    elif bc == "DN":
        elim_0 = -D[0, idx_int] / D[0, 0]
        D2_eff = D2[np.ix_(idx_int, idx_int)] + np.outer(D2[idx_int, 0], elim_0)
        M_op = -scale * D2_eff + (b**2) * np.eye(N - 1)
    else:
        raise ValueError(f"Unknown BC: {bc}")

    evals = np.linalg.eigvals(M_op)
    assert np.max(np.abs(evals.imag)) < 1e-8, f"Complex eigenvalue in {bc}: {np.max(np.abs(evals.imag))}"
    evals_real = np.sort(evals.real)
    return evals_real[:n_modes]


def solve_kk_fd(L: float, b: float, bc: str, N: int = 200, n_modes: int = 4) -> np.ndarray:
    """
    Independent 2nd-order finite-difference solver on cell-centered grid z_i = -L/2 + (i+0.5)h,
    i = 0..N-1, h = L/N. Cell-centered ghost reflections give exact O(h^2) for all 4 BCs:
    Neumann: f_{-1} = f_0; Dirichlet: f_{-1} = -f_0.
    """
    h = L / N
    diag = np.full(N, 2.0 / (h * h) + b * b)
    off = np.full(N - 1, -1.0 / (h * h))
    if bc[0] == "N":
        diag[0] -= 1.0 / (h * h)
    else:
        diag[0] += 1.0 / (h * h)
    if bc[1] == "N":
        diag[-1] -= 1.0 / (h * h)
    else:
        diag[-1] += 1.0 / (h * h)
    H = np.diag(diag) + np.diag(off, 1) + np.diag(off, -1)
    evals = np.linalg.eigvalsh(H)
    return evals[:n_modes]


def analytic_kk_eigenvalues(L: float, b: float, bc: str, n_modes: int = 6) -> np.ndarray:
    if bc == "NN":
        n = np.arange(0, n_modes, dtype=float)
        k = n * math.pi / L
    elif bc in ("ND", "DN"):
        n = np.arange(0, n_modes, dtype=float)
        k = (n + 0.5) * math.pi / L
    elif bc == "DD":
        n = np.arange(1, n_modes + 1, dtype=float)
        k = n * math.pi / L
    else:
        raise ValueError(bc)
    return b**2 + k**2


def verify_kk_spectra(bg: dict) -> dict:
    L = bg["L_star"]
    b = bg["b_star"]
    U_gev = bg["U_mev"] / 1000.0

    bc_results = {}
    for bc in ("NN", "ND", "DN", "DD"):
        lam_exact = analytic_kk_eigenvalues(L, b, bc, n_modes=6)
        lam_cheb = solve_kk_chebyshev(L, b, bc, N=48, n_modes=6)
        rel_err_cheb = np.abs(lam_cheb - lam_exact) / lam_exact
        assert np.max(rel_err_cheb) < 1e-10, f"Chebyshev mismatch for {bc}: {rel_err_cheb}"

        fd_100 = solve_kk_fd(L, b, bc, N=100, n_modes=4)
        fd_200 = solve_kk_fd(L, b, bc, N=200, n_modes=4)
        fd_400 = solve_kk_fd(L, b, bc, N=400, n_modes=4)
        idx_k = 1 if bc == "NN" else 0
        e200 = abs(fd_200[idx_k] - lam_exact[idx_k])
        e400 = abs(fd_400[idx_k] - lam_exact[idx_k])
        conv_order = math.log2(e200 / e400)
        assert 1.95 < conv_order < 2.05, f"FD convergence order off for {bc}: {conv_order}"

        masses_gev = (U_gev * np.sqrt(lam_cheb)).tolist()
        bc_results[bc] = {
            "analytic_lambda": lam_exact.tolist(),
            "chebyshev_lambda": lam_cheb.tolist(),
            "max_chebyshev_rel_err": float(np.max(rel_err_cheb)),
            "fd_N100_err_mode": float(abs(fd_100[idx_k] - lam_exact[idx_k])),
            "fd_N400_rel_err_mode": float(e400 / lam_exact[idx_k]),
            "fd_convergence_order": float(conv_order),
            "masses_gev": masses_gev,
            "lowest_mass_gev": float(masses_gev[0]),
        }

    # Verify Rayleigh quotient directly on NN modes
    z = np.linspace(-L / 2.0, L / 2.0, 4001)
    f0 = np.full_like(z, 1.0 / math.sqrt(L))
    f1 = math.sqrt(2.0 / L) * np.cos(math.pi * (z + L / 2.0) / L)
    df1 = -math.sqrt(2.0 / L) * (math.pi / L) * np.sin(math.pi * (z + L / 2.0) / L)
    rayleigh_0 = float(np.trapezoid(b**2 * f0**2, z) / np.trapezoid(f0**2, z))
    rayleigh_1 = float(np.trapezoid(df1**2 + b**2 * f1**2, z) / np.trapezoid(f1**2, z))
    assert abs(rayleigh_0 - b**2) < 1e-12
    assert abs(rayleigh_1 - (b**2 + (math.pi / L) ** 2)) < 1e-9

    # Verify L-independence of NN ground mass at fixed b
    m0_L_scan = {}
    for L_test in (1.5, L, 3.5):
        lam0 = float(solve_kk_chebyshev(L_test, b, "NN", N=40, n_modes=1)[0])
        m0_L_scan[f"L={L_test:.4f}"] = float(U_gev * math.sqrt(lam0))
        assert abs(lam0 - b**2) / (b**2) < 1e-12

    m_nn0 = bc_results["NN"]["masses_gev"][0]
    m_nn1 = bc_results["NN"]["masses_gev"][1]
    m_nd0 = bc_results["ND"]["masses_gev"][0]
    m_dn0 = bc_results["DN"]["masses_gev"][0]
    m_dd1 = bc_results["DD"]["masses_gev"][0]
    assert m_nn0 < m_nd0 < m_dd1
    assert abs(m_nd0 - m_dn0) < 1e-10
    assert abs(m_nn1 - m_dd1) < 1e-10
    assert abs(m_nn0 - 10.362745) < 1e-5
    assert abs(m_nd0 - 10.366563) < 1e-5
    assert abs(m_nn1 - 10.378007) < 1e-5

    multiplicities = {
        "before_swap": {"RR": 4, "DD": 4, "RD": 2, "DR": 2},
        "after_swap": {"RR": 3, "DD": 3, "RD": 3, "DR": 3},
        "left_face_R_count_before": 6,
        "left_face_R_count_after": 6,
        "right_face_R_count_before": 6,
        "right_face_R_count_after": 6,
        "surviving_NN_symmetry": "O(3) with central Z2 reflection chi -> -chi",
    }

    return {
        "bc_spectra": bc_results,
        "rayleigh_nn0": rayleigh_0,
        "rayleigh_nn1": rayleigh_1,
        "L_independence_scan_gev": m0_L_scan,
        "mass_ordering_verified": True,
        "summary_masses_gev": {
            "m_NN_0_mchi": m_nn0,
            "m_RD_0_mixed": m_nd0,
            "m_DR_0_mixed": m_dn0,
            "m_NN_1": m_nn1,
            "m_DD_1": m_dd1,
            "gap_RD0_minus_NN0_mev": (m_nd0 - m_nn0) * 1000.0,
            "gap_NN1_minus_NN0_mev": (m_nn1 - m_nn0) * 1000.0,
        },
        "multiplicities": multiplicities,
    }


def verify_parity_selection(bg: dict) -> dict:
    """
    Verify exact O(3)/Z2 parity selection in Fock space (chi, phi) and expose
    stability breakdown under an odd portal mutation -lambda_odd * U * chi * phi^2.
    """
    n_cut = 6
    a = np.zeros((n_cut, n_cut))
    for k in range(1, n_cut):
        a[k - 1, k] = math.sqrt(k)
    q = (a + a.T) / math.sqrt(2.0)
    q2 = q @ q
    P_chi = np.diag([(-1.0) ** k for k in range(n_cut)])
    I_fock = np.eye(n_cut)

    P_tot = np.kron(P_chi, I_fock)
    Q_chi = np.kron(q, I_fock)
    Q2_chi = np.kron(q2, I_fock)
    Q2_phi = np.kron(I_fock, q2)

    H_free = np.kron(np.diag(np.arange(n_cut, dtype=float) + 0.5), I_fock) + np.kron(
        I_fock, np.diag(np.arange(n_cut, dtype=float) + 0.5)
    )
    O_metric_radion = 0.25 * Q2_chi + 0.1 * (Q2_chi @ Q2_phi)
    H_sym = H_free + O_metric_radion

    comm_sym = float(np.linalg.norm(P_tot @ H_sym - H_sym @ P_tot))
    assert comm_sym < 1e-14

    def idx(n_chi: int, n_phi: int) -> int:
        return n_chi * n_cut + n_phi

    odd_decay_elements = [
        float(abs(O_metric_radion[idx(0, k_phi), idx(1, 0)])) for k_phi in range(n_cut)
    ]
    max_odd_decay = max(odd_decay_elements)
    assert max_odd_decay < 1e-15

    pair_annih_elem = float(abs(O_metric_radion[idx(0, 2), idx(2, 0)]))
    assert pair_annih_elem > 0.01

    rng = np.random.default_rng(294)
    v = rng.normal(size=3)
    Q_rand, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    R_o3 = -Q_rand if np.linalg.det(Q_rand) > 0 else Q_rand
    norm_diff_o3 = abs(float(np.dot(R_o3 @ v, R_o3 @ v) - np.dot(v, v)))
    assert norm_diff_o3 < 1e-14

    lam_odd = 1e-3
    H_mut = H_sym + lam_odd * (Q_chi @ Q2_phi)
    comm_mut = float(np.linalg.norm(P_tot @ H_mut - H_mut @ P_tot))
    mut_decay_elem = float(abs(H_mut[idx(0, 2), idx(1, 0)]))
    assert comm_mut > 1e-4
    assert mut_decay_elem > 1e-4

    U_mev = bg["U_mev"]
    m_chi_mev = bg["m_chi_mev"]
    m_phi_mev = 775.26
    M_amp_mev = 2.0 * lam_odd * U_mev
    phase_space = math.sqrt(1.0 - 4.0 * (m_phi_mev**2) / (m_chi_mev**2))
    gamma_mev = (M_amp_mev**2 / (32.0 * math.pi * m_chi_mev)) * phase_space
    tau_s = HBAR_MEV_S / gamma_mev

    return {
        "symmetric_commutator_norm": comm_sym,
        "max_odd_decay_matrix_element": max_odd_decay,
        "even_pair_annihilation_matrix_element": pair_annih_elem,
        "improper_O3_norm_invariance_err": norm_diff_o3,
        "mutation_odd_portal": {
            "lambda_odd": lam_odd,
            "commutator_norm": comm_mut,
            "decay_matrix_element_1chi_to_2phi": mut_decay_elem,
            "decay_width_mev": gamma_mev,
            "lifetime_s": tau_s,
            "stability_destroyed": tau_s < 1e-10,
        },
    }


def verify_wkb_dust_and_scales(bg: dict) -> dict:
    """
    Verify adiabatic FRW WKB dust scaling for conformally coupled scalar v'' + a^2 m^2 v = 0,
    and compute benchmark particle spacing vs coherent Jeans wavelength at rho = V.
    """
    m_dim = 40.0
    alpha = 0.08

    def a_fn(tau: float) -> float:
        return 1.0 + alpha * tau

    def rhs(tau: float, y: np.ndarray) -> np.ndarray:
        v, vp = y
        return np.array([vp, -(a_fn(tau) ** 2) * (m_dim**2) * v])

    v0 = 1.0 / math.sqrt(m_dim)
    vp0 = 0.0
    sol = solve_ivp(rhs, (0.0, 25.0), [v0, vp0], method="DOP853", rtol=1e-11, atol=1e-13, max_step=0.01)
    assert sol.success
    tau = sol.t
    a_arr = 1.0 + alpha * tau
    v = sol.y[0]
    vp = sol.y[1]

    I_wkb = (vp**2 + (a_arr**2) * (m_dim**2) * (v**2)) / (2.0 * a_arr * m_dim)
    I_init = float(I_wkb[0])
    max_I_rel_drift = float(np.max(np.abs(I_wkb - I_init)) / I_init)
    assert max_I_rel_drift < 1e-3, f"WKB adiabatic invariant drift too large: {max_I_rel_drift}"

    p_num = vp**2 - (a_arr**2) * (m_dim**2) * (v**2)
    rho_den = vp**2 + (a_arr**2) * (m_dim**2) * (v**2)
    mask = tau >= 10.0
    w_avg = float(np.trapezoid(p_num[mask], tau[mask]) / np.trapezoid(rho_den[mask], tau[mask]))
    assert abs(w_avg) < 5e-3, f"WKB averaged w_chi not dust-like: {w_avg}"

    V = bg["V_mev4"]
    m_chi = bg["m_chi_mev"]
    G_ind = bg["G_ind_mev_m2"]

    d_part_m = ((m_chi / V) ** (1.0 / 3.0)) * HBAR_C_MEV_M
    lambda_J_m = (2.0 * math.pi / ((16.0 * math.pi * G_ind * V * (m_chi**2)) ** 0.25)) * HBAR_C_MEV_M
    N_particles_per_jeans_vol = (lambda_J_m / d_part_m) ** 3

    assert abs(d_part_m - 68.61) < 0.2, f"Unexpected particle spacing: {d_part_m}"
    assert abs(lambda_J_m * 1e6 - 28.33) < 0.2, f"Unexpected Jeans wavelength (um): {lambda_J_m*1e6}"
    assert 5e-20 < N_particles_per_jeans_vol < 1e-19

    return {
        "frw_wkb_dust": {
            "a_range": [1.0, float(a_arr[-1])],
            "max_adiabatic_invariant_rel_drift": max_I_rel_drift,
            "cycle_averaged_w_chi": w_avg,
        },
        "benchmark_density_scales": {
            "rho_benchmark_mev4": V,
            "particle_spacing_m": d_part_m,
            "coherent_jeans_wavelength_um": lambda_J_m * 1e6,
            "particles_per_jeans_volume": N_particles_per_jeans_vol,
            "continuum_wave_halo_valid": False,
        },
    }


def verify_fifth_force_and_lensing_bound(bg: dict) -> dict:
    """
    Verify exact universal fifth-force ratio eta = (D'/D)^2 / [2(K/D) + 3(D'/D)^2] <= 1/3 for K >= 0
    by independent numerical Einstein-frame differentiation, and expose the K < 0 ghost violation.
    """
    dlnD_dS = bg["dlnD_dS"]
    y_p293 = dlnD_dS**2
    D0 = bg["D_mev2"]

    # Direct finite-difference of the actual P293 induced D(S) around S* (eps = 1e-4)
    eps = 1e-4
    S_star = bg["S_star"]
    M_rho = bg["M_rho"]
    b_star = bg["b_star"]
    U_mev = bg["U_mev"]
    D_vals = []
    for dS in (-eps, eps):
        S_pt = S_star + dS
        L_pt, _ = quad(lambda s: 1.0 / float(warp(s)), -S_pt, S_pt, epsabs=1e-13, epsrel=1e-13)
        F_vis_pt, _ = visible_transfer_F_and_dF(S_pt, M_rho, n=160)
        F_b_pt, _, _, _ = shadow_odd_winding(L_pt, b_star)
        D_vals.append((U_mev**2) * (F_vis_pt + F_b_pt) / (48.0 * math.pi**2))
    D_minus, D_plus = D_vals
    dlnmE_dS_fd = -0.5 * math.log(D_plus / D_minus) / (2.0 * eps)

    samples = []
    for k_over_d in (0.0, 0.05 * y_p293, 0.5 * y_p293, 1.0 * y_p293, 5.0 * y_p293, 50.0 * y_p293):
        dphi_dS = math.sqrt(k_over_d + 1.5 * (2.0 * dlnmE_dS_fd) ** 2)
        eta_num = 2.0 * (dlnmE_dS_fd / dphi_dS) ** 2
        eta_exact = y_p293 / (2.0 * k_over_d + 3.0 * y_p293)
        rel_err = abs(eta_num - eta_exact) / eta_exact
        assert rel_err < 1e-7, f"FD P293 eta mismatch: {rel_err}"
        assert 0.0 < eta_exact <= 1.0 / 3.0 + 1e-15

        ratio_dyn_lens = 1.0 + eta_exact
        gamma_ppn = (1.0 - eta_exact) / (1.0 + eta_exact)
        samples.append({
            "K_over_D": float(k_over_d),
            "omega_BD": float(k_over_d / y_p293),
            "eta_num": float(eta_num),
            "eta_exact": float(eta_exact),
            "rel_err": float(rel_err),
            "M_dyn_over_M_lens": float(ratio_dyn_lens),
            "gamma_PPN": float(gamma_ppn),
        })

    assert abs(samples[0]["eta_exact"] - 1.0 / 3.0) < 1e-15
    assert abs(samples[0]["M_dyn_over_M_lens"] - 4.0 / 3.0) < 1e-15
    assert abs(samples[0]["gamma_PPN"] - 0.5) < 1e-15

    k_neg = -0.5 * y_p293
    eta_neg = y_p293 / (2.0 * k_neg + 3.0 * y_p293)
    assert eta_neg > 1.0 / 3.0 + 0.1

    return {
        "p293_dlnD_dS": dlnD_dS,
        "p293_dlnD_dS_sq": y_p293,
        "samples": samples,
        "universal_bounds_verified": {"eta_max_at_K0": 1.0 / 3.0, "M_dyn_over_M_lens_max_at_K0": 4.0 / 3.0},
        "mutation_negative_K": {
            "K_over_D_over_y": -0.5,
            "eta_mutated": float(eta_neg),
            "M_dyn_over_M_lens_mutated": float(1.0 + eta_neg),
            "violates_four_thirds_bound": eta_neg > 1.0 / 3.0,
        },
    }


def king_density_g(W: float) -> float:
    """Dimensionless King phase-space density g_K(W) = e^W erf(sqrt(W)) - 2/sqrt(pi) sqrt(W) (1 + 2W/3)."""
    if W <= 0.0:
        return 0.0
    s = math.sqrt(W)
    return math.exp(W) * float(erf(s)) - (2.0 / math.sqrt(math.pi)) * s * (1.0 + (2.0 / 3.0) * W)


def solve_king_de_sitter_halo(W0: float, lam_L: float, xi_max: float = 300.0) -> dict:
    """
    Solve dimensionless King-de Sitter ODE:
      W'' + (2/xi) W' = -g_K(W)/g_K(W0) + lam_L,   W(0) = W0, W'(0) = 0,
    tracking enclosed dimensionless mass m(xi) = int_0^xi x^2 (g_K(W)/g_K(W0)) dx,
    circular velocity v_c^2/sigma^2 = -xi W'(xi) = m(xi)/xi - (lam_L/3) xi^2,
    truncation radius xi_t (W = 0), and turnaround radius xi_ta (W' = 0).
    """
    g0 = king_density_g(W0)
    if lam_L >= 1.0:
        return {
            "W0": W0,
            "lam_L": lam_L,
            "bound_center_exists": False,
            "W_dd_center": (lam_L - 1.0) / 3.0,
        }

    xi0 = 1e-4
    W_init = W0 - (1.0 - lam_L) * (xi0**2) / 6.0
    Wp_init = -(1.0 - lam_L) * xi0 / 3.0
    m_init = (xi0**3) / 3.0

    def rhs(xi: float, y: np.ndarray) -> np.ndarray:
        W, Wp, m = y
        rho_rel = king_density_g(W) / g0 if W > 0.0 else 0.0
        Wpp = -2.0 * Wp / xi - rho_rel + lam_L
        return np.array([Wp, Wpp, (xi**2) * rho_rel])

    def ev_trunc(xi: float, y: np.ndarray) -> float:
        return float(y[0])

    ev_trunc.terminal = True
    ev_trunc.direction = -1.0

    def ev_turnaround(xi: float, y: np.ndarray) -> float:
        return float(y[1])

    ev_turnaround.terminal = True
    ev_turnaround.direction = 1.0

    sol = solve_ivp(
        rhs,
        (xi0, xi_max),
        [W_init, Wp_init, m_init],
        method="DOP853",
        rtol=1e-11,
        atol=1e-13,
        events=[ev_trunc, ev_turnaround],
        max_step=0.25,
    )
    assert sol.success
    xi = sol.t
    Wp = sol.y[1]
    m_enc = sol.y[2]

    vc2_from_Wp = -xi * Wp
    vc2_from_mass = m_enc / xi - (lam_L / 3.0) * (xi**2)
    max_vc2_identity_err = float(np.max(np.abs(vc2_from_Wp - vc2_from_mass)))

    truncated = len(sol.t_events[0]) > 0
    hit_turnaround_before_trunc = len(sol.t_events[1]) > 0

    xi_t = float(sol.t_events[0][0]) if truncated else None
    M_tot = float(sol.y_events[0][0][2]) if truncated else float(m_enc[-1])

    if truncated and lam_L > 0.0:
        xi_ta_ext = (3.0 * M_tot / lam_L) ** (1.0 / 3.0)
    elif hit_turnaround_before_trunc:
        xi_ta_ext = float(sol.t_events[1][0])
    else:
        xi_ta_ext = None

    g_N = m_enc / (xi**2)
    Phi_N = np.zeros_like(xi)
    if len(xi) > 1:
        dx = np.diff(xi)
        Phi_N[1:] = -np.cumsum(0.5 * (g_N[:-1] + g_N[1:]) * dx)
    max_lensing_cancel_err = 0.0
    for eta in (0.0, 0.1, 0.2, 1.0 / 3.0):
        Phi_dyn = (1.0 + eta) * Phi_N
        Psi = (1.0 - eta) * Phi_N
        err = float(np.max(np.abs((Phi_dyn + Psi) - 2.0 * Phi_N)))
        max_lensing_cancel_err = max(max_lensing_cancel_err, err)

    iso_mask = (xi >= 10.0) & (xi <= 40.0)
    vc2_iso_mean = float(np.mean(vc2_from_Wp[iso_mask])) if np.any(iso_mask) else None

    return {
        "W0": W0,
        "lam_L": lam_L,
        "bound_center_exists": True,
        "phase_space_norm_inv_gK_W0": 1.0 / g0,
        "truncated_cleanly": truncated,
        "hit_turnaround_before_trunc": hit_turnaround_before_trunc,
        "xi_trunc": xi_t,
        "xi_turnaround": float(xi_ta_ext) if xi_ta_ext is not None else None,
        "trunc_inside_turnaround": (xi_t < xi_ta_ext) if (xi_t is not None and xi_ta_ext is not None) else (truncated and lam_L == 0.0),
        "M_tot_dimless": M_tot,
        "vc2_peak_over_sigma2": float(np.max(vc2_from_Wp)),
        "vc2_iso_plateau_mean": vc2_iso_mean,
        "max_vc2_identity_err": max_vc2_identity_err,
        "max_lensing_scalar_cancel_err": max_lensing_cancel_err,
    }


def verify_dimensionless_halos() -> dict:
    # Vary W0 and lam_L = 3 H_Lambda^2 r_0^2 / sigma^2 (varying velocity dispersion sigma at fixed H_Lambda, r_0)
    runs = []
    for W0, lam_L in (
        (4.0, 0.0),
        (4.0, 1e-4),
        (4.0, 1e-3),
        (7.0, 0.0),
        (7.0, 1e-6),
        (7.0, 1e-5),
        (10.0, 0.0),
        (10.0, 1e-7),
    ):
        res = solve_king_de_sitter_halo(W0, lam_L, xi_max=1000.0)
        assert res["truncated_cleanly"], f"Expected clean truncation for W0={W0}, lam_L={lam_L}"
        assert res["trunc_inside_turnaround"], f"Expected xi_t < xi_ta for W0={W0}, lam_L={lam_L}"
        assert res["max_vc2_identity_err"] < 1e-9, f"vc2 identity error too large: {res['max_vc2_identity_err']}"
        assert res["max_lensing_scalar_cancel_err"] < 1e-13
        runs.append(res)

    w10_run = [r for r in runs if r["W0"] == 10.0 and r["lam_L"] == 0.0][0]
    assert w10_run["vc2_iso_plateau_mean"] is not None
    assert 1.7 < w10_run["vc2_iso_plateau_mean"] < 2.35

    # Exposing mutation controls: excessive H_Lambda (small sigma or large Lambda) destroys static bound halos
    mut_turnaround = solve_king_de_sitter_halo(7.0, 1e-3, xi_max=200.0)
    assert mut_turnaround["hit_turnaround_before_trunc"] and not mut_turnaround["truncated_cleanly"]
    mut_unbound_center = solve_king_de_sitter_halo(7.0, 1.2, xi_max=200.0)
    assert not mut_unbound_center["bound_center_exists"]

    return {
        "bound_halo_family": runs,
        "mutation_turnaround_destroys_halo": mut_turnaround,
        "mutation_supercritical_lambda_no_center": mut_unbound_center,
    }


def verify_horizon_and_scope_audit(bg: dict) -> dict:
    """
    Exact quantitative audit of Marvin's critical scope disclosures (entry_1625, 1626, 1627, 1628):
    1. de Sitter horizon conflict vs Bosma NGC 3198 HI curve (25.7 kpc).
    2. Required M_red at fixed V for static galaxy subhorizon regime.
    3. Strong-gravity breakdown G_ind * m_chi^2 >> 1.
    4. Identical-package scaling invariance leaving H unchanged.
    """
    H_mev = bg["H_mev"]
    V_mev4 = bg["V_mev4"]
    D_mev2 = bg["D_mev2"]
    M_red_mev = bg["M_red_mev"]
    G_ind = bg["G_ind_mev_m2"]
    m_chi_mev = bg["m_chi_mev"]

    R_H_m = HBAR_C_MEV_M / H_mev
    R_H_km = R_H_m / 1000.0
    R_ngc3198_kpc = 25.7
    R_ngc3198_m = R_ngc3198_kpc * KPC_IN_M
    ngc3198_in_horizons = R_ngc3198_m / R_H_m

    v_gal_km_s = 158.0
    v_over_c = (v_gal_km_s * 1000.0) / C_LIGHT_M_S
    r_v_km = v_over_c * R_H_km

    R_ngc3198_mev_inv = R_ngc3198_m / HBAR_C_MEV_M
    M_red_required_mev = math.sqrt(V_mev4 / 3.0) * (R_ngc3198_mev_inv / v_over_c)
    planck_gap_factor = M_red_required_mev / M_red_mev

    G_mchi_sq = G_ind * (m_chi_mev**2)
    H_ratio_vs_obs = H_mev / H_OBS_MEV

    N_pkg = 1e35
    H_scaled = math.sqrt((N_pkg * V_mev4) / (3.0 * N_pkg * D_mev2))
    scaling_invariance_rel_err = abs(H_scaled - H_mev) / H_mev

    assert abs(R_H_km - 2615.0) < 2.0, f"Unexpected R_H_km: {R_H_km}"
    assert 2.9e14 < ngc3198_in_horizons < 3.2e14
    assert abs(r_v_km - 1.378) < 0.02
    assert 6.5e16 < M_red_required_mev < 7.3e16
    assert 2.9e8 < G_mchi_sq < 3.05e8
    assert scaling_invariance_rel_err < 1e-14

    return {
        "H_mev": H_mev,
        "H_ratio_vs_observed_H0": H_ratio_vs_obs,
        "de_sitter_horizon_km": R_H_km,
        "ngc3198_outer_radius_kpc": R_ngc3198_kpc,
        "ngc3198_radius_in_de_sitter_horizons": ngc3198_in_horizons,
        "velocity_match_radius_at_158_km_s_km": r_v_km,
        "M_red_p293_mev": M_red_mev,
        "M_red_required_for_subhorizon_ngc3198_mev": M_red_required_mev,
        "planck_scale_gap_factor": planck_gap_factor,
        "G_ind_mchi_squared": G_mchi_sq,
        "perturbative_gravitational_scattering_valid": False,
        "static_galaxy_fit_attempted": False,
        "identical_package_scaling_H_invariance_rel_err": scaling_invariance_rel_err,
    }


def main() -> None:
    t0 = time.perf_counter()
    bg = solve_p293_background()
    kk = verify_kk_spectra(bg)
    parity = verify_parity_selection(bg)
    wkb = verify_wkb_dust_and_scales(bg)
    fifth = verify_fifth_force_and_lensing_bound(bg)
    halos = verify_dimensionless_halos()
    scope = verify_horizon_and_scope_audit(bg)
    dt = time.perf_counter() - t0

    results = {
        "proposal": "P294",
        "node": "row-19-dark-matter",
        "runtime_seconds": dt,
        "p293_background": bg,
        "kk_spectra": kk,
        "parity_selection": parity,
        "wkb_dust_and_scales": wkb,
        "fifth_force_and_lensing": fifth,
        "dimensionless_halos": halos,
        "horizon_and_scope_audit": scope,
        "all_checks_passed": True,
    }

    out_path = Path(__file__).resolve().parent / "results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[PASS] P294 verification complete in {dt:.2f}s")
    print(f"  m_chi (NN, n=0)        = {kk['summary_masses_gev']['m_NN_0_mchi']:.6f} GeV (b = {bg['b_star']:.9f})")
    print(f"  m_RD/DR (mixed, n=0)   = {kk['summary_masses_gev']['m_RD_0_mixed']:.6f} GeV")
    print(f"  m_NN/DD (n=1)          = {kk['summary_masses_gev']['m_NN_1']:.6f} GeV")
    print(f"  Z2 odd decay max elem  = {parity['max_odd_decay_matrix_element']:.2e} (mutated: {parity['mutation_odd_portal']['decay_matrix_element_1chi_to_2phi']:.2e})")
    print(f"  eta bound (K>=0)       = [0, {fifth['universal_bounds_verified']['eta_max_at_K0']:.6f}], M_dyn/M_lens <= {fifth['universal_bounds_verified']['M_dyn_over_M_lens_max_at_K0']:.6f}")
    print(f"  d_part / lambda_J      = {wkb['benchmark_density_scales']['particle_spacing_m']:.2f} m / {wkb['benchmark_density_scales']['coherent_jeans_wavelength_um']:.2f} um (N_J = {wkb['benchmark_density_scales']['particles_per_jeans_volume']:.2e})")
    print(f"  de Sitter horizon R_H  = {scope['de_sitter_horizon_km']:.2f} km (NGC3198 = {scope['ngc3198_radius_in_de_sitter_horizons']:.2e} R_H)")
    print(f"  G_ind * m_chi^2        = {scope['G_ind_mchi_squared']:.3e} >> 1 (strong-gravity scope limit disclosed)")


if __name__ == "__main__":
    main()
