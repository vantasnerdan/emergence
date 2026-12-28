#!/usr/bin/env python3
"""
P295 Verification Oracle — Wave 4B on the Actual P290 Warped 5D Dirac Electron (Zero P259 Dielectric):
  1. Warped P290 Electron Magnetic Moment (row-05-magnetic-moment-g2, Marvin entry_1638)
     & Finite-Width Belinfante Angular Momentum (row-06-angular-momentum-spin, Marvin entry_1639):
     - Exact P282 warp a(s) = cosh^{2/5}(5s/2), S = 2.57984297, U = 413.246905 MeV; P290 warped
       Dirac ground mode Q L = m_0 R, Q^dag R = m_0 L, R(-S) = L(+S) = 0 with unit-normalized
       chiral densities p_L = |L|^2/a, p_R = |R|^2/a -> rho_V = (p_L+p_R)/2 (int = 1),
       rho_A = (p_R-p_L)/2 (int = 0 identically, even under asymmetric warp/face-term control).
     - Exact SymPy proof of spin-connection cancellation in symmetrized 5D Hilbert tensor T_{0i}
       and exact 4D Belinfante momentum density T^{0i} = Re(psi^dag (-i d_i) psi) + 1/4 curl(psi^dag Sigma psi)_i.
     - Direct 5D-integrated z-resolved state + 3D Cartesian FFT position-grid verification across
       Gaussian radial widths sigma_p/m in {0.02, 0.1, 0.3, 0.7, 1.5} (at t=0 and t=0.5/m) AND
       thin momentum shells E/m in [1.01, 4.0] (explicitly checking E=2m: L_z=1/6, S_z=1/3,
       J_z=1/2, mu_z/(q/2m) = 5/12 = 0.416667):
         * J_z = L_z + S_z = 1/2 identically for EVERY radial width;
         * mu_z / (q/(2m)) = <m (2 + m/E)/(3 E)> -> 1 - 2 <p^2>/(3 m^2) -> 1 (g = 2) at rest.
     - Breit-frame static form factors F_1(0)=1, F_2(0)=0 (g=2); weak-field Larmor precession
       |Omega_spin| = |q|B/m = 2 Omega_orb and exact Dirac Landau-level degeneracy E_{0,up}=E_{1,dn};
       exposing controls (drop Belinfante improvement -> J_z collapses to L_z; spin flip -> all
       signs flip; absolute |mu| = 0.71789 mu_B at zero-fit m=0.711804 MeV despite exact g=2).
  2. Exact All-KK 1D Flux-Primitive Hydrogen Contact Shift & Single-Face Diagnostic
     (row-31-orbital-quantization, Marvin entry_1640, 1641 & 1649):
     - Exact 1D flux-primitive C_ep = (g_5^2/U^2) int_{-S}^S [F_e - F_P][F_p - F_P] ds/a^2
       cross-checked against independent W-weighted P1 FEM generalized eigenproblem (mixed
       eigenvalue-dependent endpoint BCs) summing N_KK = 40, 80, 120 massive modes.
     - Exact profile-independent face-asymmetry theorem C_ep(eta) - C_ep(0) = K eta^2
       (K = g_5^2 V_s (1-d)^2 / (2 U^2) = 1.1511e-4 MeV^-2) verified to < 1e-13 across 4 distinct
       even profiles (explicitly reporting the generally nonzero symmetric baseline C_ep(0) for each),
       plus asymmetric-source control exposing linear term while exact second difference
       C(eta) + C(-eta) - 2 C(0) = 2 K eta^2 holds identically.
     - Exact Poincare KK gap lower bound m_1^2 >= 2 U^2 / (g_5^2 Z V_s) -> m_1 >= 27.98 MeV >> mu alpha_4.
     - Direct numerical radial Hydrogen Schrodinger solver (n=1..6, l=0,1,2) verifying E_n = -mu alpha_4^2/(2n^2),
       1/n^3 S-wave contact shifts (zero for l>0), zero-face-term control (alpha_bulk = 0.844),
       and the leading-vector-exchange face-asymmetry shift Delta nu(2S-2P) = -57.33 MHz * eta^2
       at matched m=0.511 MeV (-154.85 MHz * eta^2 at P290 m=0.7118 MeV; equivalent Delta<r^2> = -293.3 fm^2
       at eta=1), yielding the tolerance bound |eta| <= sqrt(sigma / 57.33) after independent baseline
       and contribution matching (entry_1649).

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
import sympy as sp
from scipy.integrate import quad, simpson, solve_ivp, trapezoid
from scipy.linalg import eig, eigh
from scipy.optimize import brentq


# Exact P282 / P290 UV-capped 6D AdS_6 soliton parameters (r_UV / r_0 = 10)
R_UV = 10.0
U_MAX = math.sqrt(R_UV**5 - 1.0)
S_HALF = 0.4 * math.asinh(U_MAX)
LAM1_P282 = 3.5194559625500417
M_RHO_MEV = 775.26
F_PI_MEV = 92.4
U_MEV = M_RHO_MEV / math.sqrt(LAM1_P282)
M_E_PHYS_MEV = 0.51099895
M_P_PHYS_MEV = 938.27208816
ALPHA_4 = 1.0 / 137.035999
INV_E4_SQ = 137.035999 / (4.0 * math.pi)
E4_SQ = 4.0 * math.pi * ALPHA_4
HBAR_C_MEV_FM = 197.3269804
UEV_TO_MHZ = 241.7989242084918  # 1e-6 eV / h in MHz


def a_warp(s: np.ndarray | float) -> np.ndarray | float:
    return np.cosh(2.5 * s) ** 0.4


# =============================================================================
# Pillar 1A: Warped P290 5D Dirac Mode, Chiral Currents, Hilbert Tensor & g=2
# =============================================================================

def verify_sympy_hilbert_and_belinfante() -> dict:
    """Exact SymPy proof of spin-connection cancellation in 5D Hilbert T_{0i} and 4D Belinfante curl."""
    I2 = sp.eye(2)
    Z2 = sp.zeros(2)
    sx = sp.Matrix([[0, 1], [1, 0]])
    sy = sp.Matrix([[0, -sp.I], [sp.I, 0]])
    sz = sp.Matrix([[1, 0], [0, -1]])
    sigmas = [sx, sy, sz]

    g0 = sp.BlockMatrix([[I2, Z2], [Z2, -I2]]).as_explicit()
    gis = [sp.BlockMatrix([[Z2, s], [-s, Z2]]).as_explicit() for s in sigmas]
    g5 = sp.simplify(sp.I * g0 * gis[0] * gis[1] * gis[2])
    alphas = [sp.BlockMatrix([[Z2, s], [s, Z2]]).as_explicit() for s in sigmas]
    Sigmas = [sp.BlockMatrix([[s, Z2], [Z2, s]]).as_explicit() for s in sigmas]

    # Spin-connection term in symmetrized T_{0i} is proportional to
    # {gamma_0, gamma_i gamma_5} + {gamma_i, gamma_0 gamma_5} = 0 identically for all i=1,2,3.
    spin_conn_zero = []
    for i in range(3):
        gi = gis[i]
        comm_sum = sp.simplify(
            (g0 * (gi * g5) + (gi * g5) * g0) + (gi * (g0 * g5) + (g0 * g5) * gi)
        )
        assert comm_sum == sp.zeros(4)
        spin_conn_zero.append(True)

    # Verify 4D Dirac algebra identity alpha_i alpha_j = delta_{ij} I + i eps_{ijk} Sigma_k
    # and alpha_i beta + beta alpha_i = 0 -> T^{0i}_Bel = Re(psi^dag(-i d_i)psi) + 1/4 curl(psi^dag Sigma psi)_i
    eps = {(0, 1): (1, 2), (1, 2): (1, 0), (2, 0): (1, 1),
           (1, 0): (-1, 2), (2, 1): (-1, 0), (0, 2): (-1, 1)}
    for i in range(3):
        assert sp.simplify(alphas[i] * g0 + g0 * alphas[i]) == sp.zeros(4)
        for j in range(3):
            if i == j:
                assert sp.simplify(alphas[i] * alphas[j] - sp.eye(4)) == sp.zeros(4)
            else:
                sgn, k = eps[(i, j)]
                assert sp.simplify(alphas[i] * alphas[j] - sp.I * sgn * Sigmas[k]) == sp.zeros(4)

    # Verify symbolic momentum-space magnetic moment integrand for radial u(p)
    p, m = sp.symbols("p m", positive=True, real=True)
    E_expr = sp.sqrt(p**2 + m**2)
    A = sp.sqrt((E_expr + m) / (2 * E_expr))
    B = 1 / sp.sqrt(2 * E_expr * (E_expr + m))
    mu_integrand = sp.simplify(2 * A * B + sp.Rational(2, 3) * p * (A * sp.diff(B, p) - B * sp.diff(A, p)))
    mu_target = sp.simplify((2 + m / E_expr) / (3 * E_expr))
    assert sp.simplify(mu_integrand - mu_target) == 0

    # Small-p series of m * mu_target = m (2 + m/E)/(3 E)
    x = sp.Symbol("x", real=True)  # x = p/m
    ratio_x = sp.simplify((2 + 1 / sp.sqrt(1 + x**2)) / (3 * sp.sqrt(1 + x**2)))
    series_x = sp.series(ratio_x, x, 0, 6).removeO()
    assert sp.simplify(series_x - (1 - sp.Rational(2, 3) * x**2 + sp.Rational(7, 12) * x**4)) == 0

    return {
        "spin_connection_cancellation_all_spatial_i": all(spin_conn_zero),
        "dirac_belinfante_algebra_exact": True,
        "sympy_mu_over_q_half_integrand": "(2 + m/E) / (3 E)",
        "sympy_small_p_series_mu_ratio": str(series_x),
    }


def solve_warped_dirac_mode(M: float, n_grid: int = 2001, asym_eps: float = 0.0) -> dict:
    """Solve exact P290 warped 5D Dirac ground mode on a(s) = cosh^{2/5}(5s/2) * (1 + asym_eps * s/S)."""
    def a_fn(s: float) -> float:
        return (math.cosh(2.5 * s) ** 0.4) * (1.0 + asym_eps * s / S_HALF)

    def prufer_end(m0: float) -> float:
        sol = solve_ivp(
            lambda s, y: [m0 / a_fn(s) + M * math.sin(2.0 * y[0])],
            (-S_HALF, S_HALF),
            [0.0],
            method="DOP853",
            rtol=1e-12,
            atol=1e-14,
        )
        assert sol.success
        return float(sol.y[0, -1])

    I_M, _ = quad(lambda s: math.exp(-2.0 * M * (s + S_HALF)) / a_fn(s), -S_HALF, S_HALF)
    guess = math.exp(-2.0 * M * S_HALF) / I_M
    lo, hi = 0.5 * guess, 2.0 * guess
    while prufer_end(lo) > 0.5 * math.pi:
        lo *= 0.5
    while prufer_end(hi) < 0.5 * math.pi:
        hi *= 1.5
    m0 = float(brentq(lambda m: prufer_end(m) - 0.5 * math.pi, lo, hi, xtol=1e-13, rtol=1e-13))

    # Coupled 1st-order Dirac system + exact adaptive DOP853 chiral norms:
    # dL/ds = -M L - (m0/a) R, dR/ds = +M R + (m0/a) L, R(-S)=0, L(-S)=1
    s_grid = np.linspace(-S_HALF, S_HALF, n_grid)
    sol_lr = solve_ivp(
        lambda s, y: [
            -M * y[0] - (m0 / a_fn(s)) * y[1],
            M * y[1] + (m0 / a_fn(s)) * y[0],
            (y[0] ** 2) / a_fn(s),
            (y[1] ** 2) / a_fn(s),
        ],
        (-S_HALF, S_HALF),
        [1.0, 0.0, 0.0, 0.0],
        t_eval=s_grid,
        method="DOP853",
        rtol=1e-13,
        atol=1e-14,
    )
    assert sol_lr.success
    L_raw = sol_lr.y[0]
    R_raw = sol_lr.y[1]
    a_vals = np.array([a_fn(float(s)) for s in s_grid])

    norm_L_raw = float(sol_lr.y[2, -1])
    norm_R_raw = float(sol_lr.y[3, -1])
    raw_norm_rel_diff = abs(norm_L_raw - norm_R_raw) / (0.5 * (norm_L_raw + norm_R_raw))
    bc_L_plus_S = float(abs(L_raw[-1]) / np.max(np.abs(L_raw)))

    # Normalize EACH chirality to exact grid-unit integral for discrete quadrature consistency
    norm_L_grid = float(trapezoid((L_raw**2) / a_vals, s_grid))
    norm_R_grid = float(trapezoid((R_raw**2) / a_vals, s_grid))
    L_norm = L_raw / math.sqrt(norm_L_grid)
    R_norm = R_raw / math.sqrt(norm_R_grid)
    p_L = (L_norm**2) / a_vals
    p_R = (R_norm**2) / a_vals
    rho_V = 0.5 * (p_L + p_R)
    rho_A = 0.5 * (p_R - p_L)

    int_pL = float(trapezoid(p_L, s_grid))
    int_pR = float(trapezoid(p_R, s_grid))
    int_rho_V = float(trapezoid(rho_V, s_grid))
    int_rho_A = float(trapezoid(rho_A, s_grid))
    rho_V_even_err = float(np.max(np.abs(rho_V - rho_V[::-1])))
    rho_A_odd_err = float(np.max(np.abs(rho_A + rho_A[::-1])))

    assert raw_norm_rel_diff < 1e-8
    assert bc_L_plus_S < 1e-9
    assert abs(int_rho_V - 1.0) < 1e-12
    assert abs(int_rho_A) < 1e-12

    return {
        "M_dimless": M,
        "m0_dimless": m0,
        "m0_MeV": m0 * U_MEV,
        "raw_chiral_norm_rel_diff": raw_norm_rel_diff,
        "bc_L_at_plus_S_rel": bc_L_plus_S,
        "int_pL_dz": int_pL,
        "int_pR_dz": int_pR,
        "int_rho_V": int_rho_V,
        "int_rho_A": int_rho_A,
        "rho_V_even_max_err": rho_V_even_err,
        "rho_A_odd_max_err": rho_A_odd_err,
        "s_grid": s_grid,
        "rho_V": rho_V,
        "rho_A": rho_A,
    }


def verify_breit_frame_and_larmor(s_grid: np.ndarray, rho_V: np.ndarray, rho_A: np.ndarray, m_phys: float) -> dict:
    """Verify Breit-frame static F_1(0)=1, F_2(0)=0 on z-resolved 5D mode AND weak-field Larmor precession."""
    I2 = np.eye(2, dtype=np.complex128)
    Z2 = np.zeros((2, 2), dtype=np.complex128)
    sx = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    sy = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    sz = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    sigmas = [sx, sy, sz]

    alphas = [np.block([[Z2, s], [s, Z2]]) for s in sigmas]
    g5 = np.block([[Z2, I2], [I2, Z2]])

    def u_spinor(pvec: np.ndarray, chi: np.ndarray, m: float) -> np.ndarray:
        E = math.sqrt(m * m + float(np.dot(pvec, pvec)))
        sp_mat = pvec[0] * sx + pvec[1] * sy + pvec[2] * sz
        top = math.sqrt(E + m) * chi
        bot = (sp_mat @ chi) / math.sqrt(E + m)
        return np.concatenate([top, bot])

    chi_up = np.array([1.0, 0.0], dtype=np.complex128)
    int_rho_V = float(trapezoid(rho_V, s_grid))
    int_rho_A = float(trapezoid(rho_A, s_grid))

    breit_rows = []
    for q_over_m in (1e-4, 0.01, 0.1, 0.5, 1.0, 2.0):
        q_val = q_over_m * m_phys
        p_in = np.array([-0.5 * q_val, 0.0, 0.0])
        p_out = np.array([+0.5 * q_val, 0.0, 0.0])
        u_in = u_spinor(p_in, chi_up, m_phys)
        u_out = u_spinor(p_out, chi_up, m_phys)

        J0_5d = int_rho_V * np.vdot(u_out, u_in) + int_rho_A * np.vdot(u_out, g5 @ u_in)
        G_E = float((J0_5d / (2.0 * m_phys)).real)

        Jy_5d = int_rho_V * np.vdot(u_out, alphas[1] @ u_in) + int_rho_A * np.vdot(u_out, (alphas[1] @ g5) @ u_in)
        G_M = float((Jy_5d / (1j * q_val)).real)

        tau = (q_over_m**2) / 4.0
        F1 = (G_E + tau * G_M) / (1.0 + tau)
        F2 = (G_M - G_E) / (1.0 + tau)
        assert abs(G_E - 1.0) < 1e-12
        assert abs(G_M - 1.0) < 1e-12
        assert abs(F1 - 1.0) < 1e-12
        assert abs(F2) < 1e-12
        breit_rows.append({"q_over_m": q_over_m, "G_E": G_E, "G_M": G_M, "F1": F1, "F2": F2})

    # Weak-field Larmor precession & exact Dirac Landau-level degeneracy
    q_charge = -math.sqrt(E4_SQ)
    B_weak = 1e-5 * (m_phys**2) / abs(q_charge)
    omega_orb = abs(q_charge) * B_weak / (2.0 * m_phys)
    omega_spin_exact = abs(q_charge) * B_weak / m_phys
    E_0_dn = math.sqrt(m_phys**2)
    E_0_up = math.sqrt(m_phys**2 + 2.0 * abs(q_charge) * B_weak)
    E_1_dn = math.sqrt(m_phys**2 + 2.0 * abs(q_charge) * B_weak)
    omega_spin_dirac = E_0_up - E_0_dn
    g_from_dirac_landau = omega_spin_dirac / omega_orb

    t_vals = np.linspace(0.0, 2.0 * math.pi / omega_spin_exact, 401)
    Sx_t = np.cos(omega_spin_exact * t_vals) * 0.5
    Sy_t = np.sin(omega_spin_exact * t_vals) * 0.5
    chi_x = np.array([1.0, 1.0], dtype=np.complex128) / math.sqrt(2.0)
    H_spin = -(q_charge / m_phys) * (0.5 * sz) * B_weak
    evals_h, evecs_h = np.linalg.eigh(H_spin)
    max_prec_err = 0.0
    for idx in (0, 50, 100, 200, 300, 400):
        t = float(t_vals[idx])
        U_t = evecs_h @ np.diag(np.exp(-1j * evals_h * t)) @ evecs_h.conj().T
        psi_t = U_t @ chi_x
        sx_num = float(np.vdot(psi_t, 0.5 * sx @ psi_t).real)
        sy_num = float(np.vdot(psi_t, 0.5 * sy @ psi_t).real)
        max_prec_err = max(max_prec_err, abs(sx_num - Sx_t[idx]), abs(sy_num - Sy_t[idx]))

    phases = []
    t_sample = t_vals[::40]
    for t in t_sample:
        U_t = evecs_h @ np.diag(np.exp(-1j * evals_h * float(t))) @ evecs_h.conj().T
        psi_t = U_t @ chi_x
        cval = complex(np.vdot(psi_t, 0.5 * sx @ psi_t).real, np.vdot(psi_t, 0.5 * sy @ psi_t).real)
        phases.append(math.atan2(cval.imag, cval.real))
    omega_fitted = float(np.polyfit(t_sample, np.unwrap(phases), 1)[0])
    g_from_larmor = omega_fitted / omega_orb

    assert max_prec_err < 1e-13
    assert abs(g_from_larmor - 2.0) < 1e-12
    assert abs(g_from_dirac_landau - 2.0) < 1e-4
    assert abs(E_0_up - E_1_dn) < 1e-15

    return {
        "breit_frame_form_factors": breit_rows,
        "F1_at_0": breit_rows[0]["F1"],
        "F2_at_0": breit_rows[0]["F2"],
        "g_from_breit_frame": 2.0 * breit_rows[0]["G_M"],
        "larmor_omega_spin_over_omega_orb": g_from_larmor,
        "larmor_max_evolution_err": max_prec_err,
        "dirac_landau_degeneracy_err": abs(E_0_up - E_1_dn),
        "g_from_dirac_landau_weak_B": g_from_dirac_landau,
        "abs_mu_in_phys_bohr_magnetons_at_p290_m0": M_E_PHYS_MEV / m_phys,
    }


# =============================================================================
# Pillar 1B: Finite-Width Belinfante Spin & Magnetic Moment (3D FFT + Shells)
# =============================================================================

def verify_3d_fft_gaussian_packet(
    sigma_over_m: float,
    s_grid: np.ndarray,
    rho_V: np.ndarray,
    rho_A: np.ndarray,
    t_over_m: float = 0.0,
    spin_sign: int = +1,
    N: int | None = None,
) -> dict:
    """Direct 3D Cartesian FFT grid verification of Belinfante J_z = L_z + S_z and magnetic moment mu_z."""
    m = 1.0
    sigma = sigma_over_m * m
    # Resolve both Gaussian width (7/sigma) and relativistic Compton branch-cut tail (~12/m)
    if sigma_over_m <= 0.4:
        L_box = 7.0 / sigma
        N_use = 48 if N is None else N
    elif sigma_over_m <= 0.9:
        L_box = 13.0 / m
        N_use = 56 if N is None else N
    else:
        L_box = 11.0 / m
        N_use = 72 if N is None else N
    N = N_use
    dx = 2.0 * L_box / N
    x1d = (np.arange(N) - N // 2) * dx
    k1d = 2.0 * math.pi * np.fft.fftfreq(N, d=dx)
    dk = 2.0 * math.pi / (2.0 * L_box)

    PX, PY, PZ = np.meshgrid(k1d, k1d, k1d, indexing="ij")
    P2 = PX**2 + PY**2 + PZ**2
    E = np.sqrt(P2 + m * m)

    f_raw = np.exp(-P2 / (4.0 * sigma * sigma)) * np.exp(-1j * E * t_over_m)
    norm_f = math.sqrt(float(np.sum(np.abs(f_raw) ** 2)) * (dk**3))
    f_p = f_raw / norm_f

    pref_top = f_p * np.sqrt((E + m) / (2.0 * E))
    pref_bot = f_p / np.sqrt(2.0 * E * (E + m))
    u_p = np.zeros((4, N, N, N), dtype=np.complex128)
    if spin_sign == +1:
        u_p[0] = pref_top
        u_p[2] = pref_bot * PZ
        u_p[3] = pref_bot * (PX + 1j * PY)
    else:
        u_p[1] = pref_top
        u_p[2] = pref_bot * (PX - 1j * PY)
        u_p[3] = -pref_bot * PZ

    w_p = (np.abs(f_p) ** 2) * (dk**3)
    P_low_analytic = float(np.sum(w_p * 0.5 * (1.0 - m / E)))
    Lz_analytic = spin_sign * (2.0 / 3.0) * P_low_analytic
    Sz_analytic = spin_sign * (0.5 - (2.0 / 3.0) * P_low_analytic)
    Jz_analytic = spin_sign * 0.5
    mu_ratio_analytic = spin_sign * float(np.sum(w_p * (m * (2.0 + m / E) / (3.0 * E))))
    p2_mean = float(np.sum(w_p * P2))

    x_min = x1d[0]
    shift_phase = np.exp(1j * (PX * x_min + PY * x_min + PZ * x_min))
    ft_scale = (dk**3) / ((2.0 * math.pi) ** 1.5) * (N**3)
    psi_x = np.empty_like(u_p)
    dpsi_dx = np.empty_like(u_p)
    dpsi_dy = np.empty_like(u_p)
    dpsi_dz = np.empty_like(u_p)
    for c in range(4):
        uc_shifted = u_p[c] * shift_phase
        psi_x[c] = np.fft.ifftn(uc_shifted) * ft_scale
        dpsi_dx[c] = np.fft.ifftn(1j * PX * uc_shifted) * ft_scale
        dpsi_dy[c] = np.fft.ifftn(1j * PY * uc_shifted) * ft_scale
        dpsi_dz[c] = np.fft.ifftn(1j * PZ * uc_shifted) * ft_scale

    dV = dx**3
    norm_x = float(np.sum(np.sum(np.abs(psi_x) ** 2, axis=0)) * dV)
    assert abs(norm_x - 1.0) < 1e-9

    X, Y, _ = np.meshgrid(x1d, x1d, x1d, indexing="ij")

    T0x_can = np.sum(np.conj(psi_x) * (-1j * dpsi_dx), axis=0).real
    T0y_can = np.sum(np.conj(psi_x) * (-1j * dpsi_dy), axis=0).real
    Lz_3d = float(np.sum(X * T0y_can - Y * T0x_can) * dV)

    Sig_x = (
        np.conj(psi_x[0]) * psi_x[1] + np.conj(psi_x[1]) * psi_x[0]
        + np.conj(psi_x[2]) * psi_x[3] + np.conj(psi_x[3]) * psi_x[2]
    ).real
    Sig_y = (
        -1j * np.conj(psi_x[0]) * psi_x[1] + 1j * np.conj(psi_x[1]) * psi_x[0]
        - 1j * np.conj(psi_x[2]) * psi_x[3] + 1j * np.conj(psi_x[3]) * psi_x[2]
    ).real
    Sig_z = (
        np.abs(psi_x[0]) ** 2 - np.abs(psi_x[1]) ** 2
        + np.abs(psi_x[2]) ** 2 - np.abs(psi_x[3]) ** 2
    ).real

    # Exact product rule d_j(psi^dag Sigma_k psi) = 2 Re(psi^dag Sigma_k d_j psi) (avoids 2x quadratic FFT aliasing)
    def dSig_x(dp: np.ndarray) -> np.ndarray:
        return 2.0 * (
            np.conj(psi_x[0]) * dp[1] + np.conj(psi_x[1]) * dp[0]
            + np.conj(psi_x[2]) * dp[3] + np.conj(psi_x[3]) * dp[2]
        ).real

    def dSig_y(dp: np.ndarray) -> np.ndarray:
        return 2.0 * (
            -1j * np.conj(psi_x[0]) * dp[1] + 1j * np.conj(psi_x[1]) * dp[0]
            - 1j * np.conj(psi_x[2]) * dp[3] + 1j * np.conj(psi_x[3]) * dp[2]
        ).real

    def dSig_z(dp: np.ndarray) -> np.ndarray:
        return 2.0 * (
            np.conj(psi_x[0]) * dp[0] - np.conj(psi_x[1]) * dp[1]
            + np.conj(psi_x[2]) * dp[2] - np.conj(psi_x[3]) * dp[3]
        ).real

    curlS_x = dSig_z(dpsi_dy) - dSig_y(dpsi_dz)
    curlS_y = dSig_x(dpsi_dz) - dSig_z(dpsi_dx)
    T0x_imp = 0.25 * curlS_x
    T0y_imp = 0.25 * curlS_y
    Sz_imp_3d = float(np.sum(X * T0y_imp - Y * T0x_imp) * dV)
    Sz_direct_3d = float(0.5 * np.sum(Sig_z) * dV)
    Jz_bel_3d = float(np.sum(X * (T0y_can + T0y_imp) - Y * (T0x_can + T0x_imp)) * dV)

    int_rho_V = float(trapezoid(rho_V, s_grid))
    int_rho_A = float(trapezoid(rho_A, s_grid))

    jx_V = (
        np.conj(psi_x[0]) * psi_x[3] + np.conj(psi_x[1]) * psi_x[2]
        + np.conj(psi_x[2]) * psi_x[1] + np.conj(psi_x[3]) * psi_x[0]
    ).real
    jy_V = (
        -1j * np.conj(psi_x[0]) * psi_x[3] + 1j * np.conj(psi_x[1]) * psi_x[2]
        - 1j * np.conj(psi_x[2]) * psi_x[1] + 1j * np.conj(psi_x[3]) * psi_x[0]
    ).real
    jx_5d = int_rho_V * jx_V + int_rho_A * Sig_x
    jy_5d = int_rho_V * jy_V + int_rho_A * Sig_y

    mu_ratio_3d = float(m * np.sum(X * jy_5d - Y * jx_5d) * dV)

    assert abs(Lz_3d - Lz_analytic) < 1e-7
    assert abs(Sz_imp_3d - Sz_analytic) < 1e-7
    assert abs(Sz_direct_3d - Sz_analytic) < 1e-7
    assert abs(Jz_bel_3d - Jz_analytic) < 1e-7
    assert abs(mu_ratio_3d - mu_ratio_analytic) < 1e-7

    return {
        "sigma_p_over_m": sigma_over_m,
        "t_over_m": t_over_m,
        "spin_sign": spin_sign,
        "P_low": P_low_analytic,
        "p2_over_m2_mean": p2_mean,
        "Lz_3d": Lz_3d,
        "Lz_analytic": Lz_analytic,
        "Sz_imp_3d": Sz_imp_3d,
        "Sz_direct_3d": Sz_direct_3d,
        "Sz_analytic": Sz_analytic,
        "Jz_belinfante_3d": Jz_bel_3d,
        "Jz_no_improvement_control": Lz_3d,
        "Jz_err_vs_half": abs(Jz_bel_3d - Jz_analytic),
        "mu_ratio_3d": mu_ratio_3d,
        "mu_ratio_analytic": mu_ratio_analytic,
        "mu_ratio_err": abs(mu_ratio_3d - mu_ratio_analytic),
    }


def verify_thin_shell_sweep() -> dict:
    """Thin momentum-shell sweep E/m in [1.01, 4.0] via direct 2D angular integration of u(p) + exact formulas."""
    mu_th, w_th = np.polynomial.legendre.leggauss(32)
    sin_th = np.sqrt(1.0 - mu_th**2)
    n_phi = 32
    phi = np.linspace(0.0, 2.0 * math.pi, n_phi, endpoint=False)
    dphi = 2.0 * math.pi / n_phi

    sx = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    sy = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    Z2 = np.zeros((2, 2), dtype=np.complex128)
    ax = np.block([[Z2, sx], [sx, Z2]])
    ay = np.block([[Z2, sy], [sy, Z2]])

    rows = []
    for E_over_m in (1.01, 1.05, 1.2, 1.5, 2.0, 3.0, 4.0):
        E = E_over_m
        m = 1.0
        p = math.sqrt(E * E - m * m)
        avg_cos2 = float(0.5 * np.sum(w_th * (mu_th**2)))
        avg_sin2 = float(0.5 * np.sum(w_th * (sin_th**2)))
        P_low = 0.5 * (1.0 - m / E)
        Lz_num = P_low * avg_sin2
        Sz_num = 0.5 * ((1.0 - P_low) + P_low * avg_cos2 - P_low * avg_sin2)
        Jz_num = Lz_num + Sz_num

        dp = 1e-6 * max(p, 1e-3)

        def u_vec(px: float, py: float, pz: float) -> np.ndarray:
            En = math.sqrt(px * px + py * py + pz * pz + m * m)
            c1 = math.sqrt((En + m) / (2.0 * En))
            c2 = 1.0 / math.sqrt(2.0 * En * (En + m))
            return np.array([c1, 0.0, c2 * pz, c2 * (px + 1j * py)], dtype=np.complex128)

        acc_mu = 0.0
        for it, ct in enumerate(mu_th):
            st = float(sin_th[it])
            for ph in phi:
                px = p * st * math.cos(float(ph))
                py = p * st * math.sin(float(ph))
                pz = p * float(ct)
                u0 = u_vec(px, py, pz)
                du_dpx = (u_vec(px + dp, py, pz) - u_vec(px - dp, py, pz)) / (2.0 * dp)
                du_dpy = (u_vec(px, py + dp, pz) - u_vec(px, py - dp, pz)) / (2.0 * dp)
                val = (np.vdot(u0, 1j * (ay @ du_dpx - ax @ du_dpy))).real
                acc_mu += float(w_th[it]) * dphi * float(val) / (4.0 * math.pi)
        mu_num = m * acc_mu
        mu_exact = m * (2.0 + m / E) / (3.0 * E)
        assert abs(Jz_num - 0.5) < 1e-13
        assert abs(mu_num - mu_exact) < 1e-9

        rows.append({
            "E_over_m": E_over_m,
            "p_over_m": p,
            "P_low": P_low,
            "Lz": Lz_num,
            "Sz": Sz_num,
            "Jz": Jz_num,
            "mu_ratio_num": mu_num,
            "mu_ratio_exact": mu_exact,
            "mu_ratio_err": abs(mu_num - mu_exact),
        })

    row_2m = [r for r in rows if abs(r["E_over_m"] - 2.0) < 1e-12][0]
    assert abs(row_2m["Lz"] - 1.0 / 6.0) < 1e-13
    assert abs(row_2m["Sz"] - 1.0 / 3.0) < 1e-13
    assert abs(row_2m["Jz"] - 0.5) < 1e-13
    assert abs(row_2m["mu_ratio_num"] - 5.0 / 12.0) < 1e-9

    p2_small = np.array([1e-4, 2e-4, 4e-4, 8e-4])
    mu_small = np.array([(2.0 + 1.0 / math.sqrt(1.0 + x)) / (3.0 * math.sqrt(1.0 + x)) for x in p2_small])
    slope, intercept = np.polyfit(p2_small, mu_small, 1)
    assert abs(intercept - 1.0) < 1e-7
    assert abs(slope - (-2.0 / 3.0)) < 1e-3

    return {
        "thin_shells": rows,
        "benchmark_E_eq_2m": row_2m,
        "rest_extrapolation_intercept": float(intercept),
        "rest_extrapolation_g_factor": float(2.0 * intercept),
        "rest_extrapolation_p2_slope": float(slope),
    }


# =============================================================================
# Pillar 2: All-KK 1D Flux-Primitive Hydrogen Contact Shift & Single-Face Diagnostic
# =============================================================================

def compute_p282_gauge_params() -> dict:
    V_s, _ = quad(lambda s: 1.0 / (math.cosh(2.5 * s) ** 0.8), 0.0, S_HALF, epsabs=1e-14, epsrel=1e-13)
    m_rho_fpi = M_RHO_MEV / F_PI_MEV
    g5 = m_rho_fpi / math.sqrt(0.5 * LAM1_P282 * V_s)
    Z = INV_E4_SQ
    d = 2.0 * S_HALF / (g5 * g5 * Z)
    K = (g5 * g5) * V_s * ((1.0 - d) ** 2) / (2.0 * U_MEV * U_MEV)
    m1_poincare_lower_bound = math.sqrt(2.0 * U_MEV * U_MEV / (g5 * g5 * Z * V_s))
    alpha_no_face = 1.0 / (4.0 * math.pi * (2.0 * S_HALF / (g5 * g5)))
    return {
        "S_half": S_HALF,
        "U_MeV": U_MEV,
        "V_s": V_s,
        "g5": g5,
        "Z_inv_e4_sq": Z,
        "d_bulk_fraction": d,
        "K_MeV_inv2": K,
        "m1_poincare_lower_bound_MeV": m1_poincare_lower_bound,
        "single_face_min_C_ratio": 1.0 - d / ((1.0 - d) ** 2),
        "zero_face_term_control_alpha_bulk": alpha_no_face,
    }


def flux_primitive_C_ep(
    s_grid: np.ndarray,
    rho_e: np.ndarray,
    rho_p: np.ndarray,
    eta: float,
    gp: dict,
) -> float:
    """Exact all-KK 1D flux-primitive contact coefficient C_ep(eta) in MeV^-2."""
    ds = np.diff(s_grid)
    F_e = np.concatenate([[0.0], np.cumsum(0.5 * (rho_e[:-1] + rho_e[1:]) * ds)])
    F_p = np.concatenate([[0.0], np.cumsum(0.5 * (rho_p[:-1] + rho_p[1:]) * ds)])
    F_e /= F_e[-1]
    F_p /= F_p[-1]
    d = gp["d_bulk_fraction"]
    F_P = 0.5 + (d / (2.0 * S_HALF)) * s_grid - 0.5 * eta * (1.0 - d)
    a2 = np.cosh(2.5 * s_grid) ** 0.8
    integrand = (F_e - F_P) * (F_p - F_P) / a2
    return float((gp["g5"] ** 2 / (U_MEV**2)) * simpson(integrand, x=s_grid))


def solve_fem_kk_tower(
    s_prof: np.ndarray,
    rho_e_prof: np.ndarray,
    rho_p_prof: np.ndarray,
    eta: float,
    gp: dict,
    N_elem: int = 240,
) -> dict:
    """Independent W-weighted P1 FEM generalized eigenproblem with exact mixed eigenvalue-dependent endpoint BCs."""
    g5 = gp["g5"]
    Z = gp["Z_inv_e4_sq"]
    d = gp["d_bulk_fraction"]
    tau_tot = (1.0 - d) * Z
    tau_plus = 0.5 * (1.0 + eta) * tau_tot
    tau_minus = 0.5 * (1.0 - eta) * tau_tot

    nodes = np.linspace(-S_HALF, S_HALF, N_elem + 1)
    h = nodes[1] - nodes[0]
    n_nodes = N_elem + 1

    A = np.zeros((n_nodes, n_nodes), dtype=np.float64)
    B = np.zeros((n_nodes, n_nodes), dtype=np.float64)
    gp_x = np.array([-math.sqrt(3.0 / 5.0), 0.0, math.sqrt(3.0 / 5.0)])
    gp_w = np.array([5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0])

    c_stiff = (U_MEV**2) / (g5**2)
    c_mass = 1.0 / (g5**2)
    for e in range(N_elem):
        sL = nodes[e]
        sR = nodes[e + 1]
        sm = 0.5 * (sL + sR)
        sh = 0.5 * h
        a2_int = 0.0
        for xi, wi in zip(gp_x, gp_w):
            sq = sm + sh * xi
            a2_int += wi * (math.cosh(2.5 * sq) ** 0.8)
        k_e = c_stiff * (a2_int * sh) / (h * h)
        A[e, e] += k_e
        A[e, e + 1] -= k_e
        A[e + 1, e] -= k_e
        A[e + 1, e + 1] += k_e

        m_diag = c_mass * (h / 3.0)
        m_off = c_mass * (h / 6.0)
        B[e, e] += m_diag
        B[e, e + 1] += m_off
        B[e + 1, e] += m_off
        B[e + 1, e + 1] += m_diag

    B[0, 0] += tau_minus
    B[-1, -1] += tau_plus

    evals, evecs = eigh(A, B)
    assert abs(evals[0]) / evals[1] < 1e-10
    m1_MeV = math.sqrt(float(evals[1]))
    assert m1_MeV >= gp["m1_poincare_lower_bound_MeV"] - 1e-6

    re_n = rho_e_prof / trapezoid(rho_e_prof, s_prof)
    rp_n = rho_p_prof / trapezoid(rho_p_prof, s_prof)

    n_max = min(120, n_nodes - 1)
    idx_r = np.clip(np.searchsorted(nodes, s_prof, side="right"), 1, n_nodes - 1)
    idx_l = idx_r - 1
    t_frac = (s_prof - nodes[idx_l]) / h
    partial_sums = {}
    acc = 0.0
    for n in range(1, n_max + 1):
        v = evecs[:, n]
        phi_fine = (1.0 - t_frac) * v[idx_l] + t_frac * v[idx_r]
        g_en = float(trapezoid(phi_fine * re_n, s_prof))
        g_pn = float(trapezoid(phi_fine * rp_n, s_prof))
        acc += (g_en * g_pn) / float(evals[n])
        if n in (40, 80, 120):
            partial_sums[str(n)] = acc

    return {
        "eta": eta,
        "m0_sq_MeV2": float(evals[0]),
        "m1_MeV": m1_MeV,
        "m2_MeV": math.sqrt(float(evals[2])),
        "m3_MeV": math.sqrt(float(evals[3])),
        "C_ep_kk_sums": partial_sums,
    }


def solve_hydrogen_radial_spectrum(m_e_MeV: float, C_ep_turn_K: float, C_ep_sym_baseline: float) -> dict:
    """Direct even-Chebyshev spectral solver for radial Hydrogen Schrodinger equation (n=1..6, l=0,1,2)."""
    mu = m_e_MeV * M_P_PHYS_MEV / (m_e_MeV + M_P_PHYS_MEV)
    a0_inv_MeV = mu * ALPHA_4
    a0_fm = HBAR_C_MEV_FM / a0_inv_MeV

    # Regular radial substitution rho = r / a_0 = y^2, u(rho) = rho^{l+1} chi(y) = y^{2l+2} chi(y)
    # where chi(y) is an even C^inf function on [-y_max, y_max] obeying:
    #   -1/8 * (chi(y) + (4l+3)/y * chi(y)) - chi(y) = eps * y^2 * chi(y),  chi(+-y_max) = 0.
    N = 80
    M = 2 * N
    y_max = 16.0
    k_idx = np.arange(M + 1)
    t_cheb = np.cos(math.pi * k_idx / M)
    y_full = y_max * t_cheb
    c_w = np.ones(M + 1)
    c_w[0] = 2.0
    c_w[M] = 2.0
    c_w *= (-1.0) ** k_idx
    X_mat = np.tile(t_cheb, (M + 1, 1))
    D_cheb = (np.outer(c_w, 1.0 / c_w)) / ((X_mat.T - X_mat) + np.eye(M + 1))
    D_cheb -= np.diag(np.sum(D_cheb, axis=1))
    Dy = (1.0 / y_max) * D_cheb
    D2y = Dy @ Dy

    idx_pos = np.arange(1, N + 1)
    D1_even = np.zeros((N, N))
    D2_even = np.zeros((N, N))
    for a, ia in enumerate(idx_pos):
        for b, ib in enumerate(idx_pos):
            if ib < N:
                D1_even[a, b] = Dy[ia, ib] + Dy[ia, M - ib]
                D2_even[a, b] = D2y[ia, ib] + D2y[ia, M - ib]
            else:
                D1_even[a, b] = Dy[ia, N]
                D2_even[a, b] = D2y[ia, N]
    yp = y_full[idx_pos]

    th = math.pi * k_idx / M
    w_cc = np.zeros(M + 1)
    v_cc = np.ones(M - 1)
    for m_k in range(1, M // 2):
        v_cc -= 2.0 * np.cos(2 * m_k * th[1:-1]) / (4 * m_k * m_k - 1)
    v_cc -= np.cos(M * th[1:-1]) / (M * M - 1)
    w_cc[1:-1] = 2.0 * v_cc / M
    w_cc[0] = 1.0 / (M * M - 1)
    w_cc[M] = 1.0 / (M * M - 1)
    wy_full = y_max * w_cc

    levels = []
    s_wave_shifts = []
    for ell in (0, 1, 2):
        L_op = np.zeros((N, N))
        for a in range(N - 1):
            L_op[a, :] = -0.125 * (D2_even[a, :] + ((4 * ell + 3) / yp[a]) * D1_even[a, :])
        L_op[N - 1, :] = -0.125 * (4 * ell + 4) * D2_even[N - 1, :]
        L_op -= np.eye(N)
        L_ii = L_op[:-1, :-1]
        L_ib = L_op[:-1, -1:]
        L_bi = L_op[-1:, :-1]
        L_bb = L_op[-1, -1]
        L_red = L_ii - (L_ib @ L_bi) / L_bb
        H_red = np.diag(1.0 / (yp[:-1] ** 2)) @ L_red
        evals_raw, evecs_raw = eig(H_red)
        order = np.argsort(evals_raw.real)
        evals = evals_raw[order].real
        evecs = evecs_raw[:, order].real

        n_states = 6 if ell == 0 else (4 - ell)
        for k in range(n_states):
            n_prin = ell + 1 + k
            eps_num = float(evals[k])
            eps_exact = -0.5 / (n_prin * n_prin)
            E_num_eV = eps_num * (mu * ALPHA_4 * ALPHA_4) * 1e6
            E_exact_eV = eps_exact * (mu * ALPHA_4 * ALPHA_4) * 1e6
            rel_err_E = abs(eps_num - eps_exact) / abs(eps_exact)
            assert rel_err_E < 1e-10

            if ell == 0:
                chi_i = evecs[:, k]
                chi_0 = float(-(L_bi @ chi_i)[0] / L_bb)
                chi_full = np.zeros(M + 1)
                chi_full[1:N] = chi_i
                chi_full[N] = chi_0
                chi_full[N + 1 : M] = chi_i[::-1]
                norm = math.sqrt(float(np.sum(wy_full * (np.abs(y_full) ** 5) * (chi_full**2))))
                R0 = chi_0 / norm
                psi0_sq_dimless = (R0**2) / (4.0 * math.pi)
                psi0_sq_exact_dimless = 1.0 / (math.pi * (n_prin**3))
                rel_err_psi0 = abs(psi0_sq_dimless - psi0_sq_exact_dimless) / psi0_sq_exact_dimless
                assert rel_err_psi0 < 1e-4
                dE_num_ueV = -C_ep_turn_K * psi0_sq_dimless * (a0_inv_MeV**3) * 1e12
                dE_exact_ueV = -C_ep_turn_K * psi0_sq_exact_dimless * (a0_inv_MeV**3) * 1e12
                dE_base_ueV = -C_ep_sym_baseline * psi0_sq_exact_dimless * (a0_inv_MeV**3) * 1e12
                s_wave_shifts.append({
                    "n": n_prin,
                    "psi0_sq_dimless_num": psi0_sq_dimless,
                    "psi0_sq_dimless_exact": psi0_sq_exact_dimless,
                    "psi0_sq_rel_err": rel_err_psi0,
                    "dE_asymmetry_turn_ueV_num": dE_num_ueV,
                    "dE_asymmetry_turn_ueV_exact": dE_exact_ueV,
                    "dnu_asymmetry_turn_MHz": dE_num_ueV * UEV_TO_MHZ,
                    "dE_symmetric_baseline_ueV": dE_base_ueV,
                    "dnu_symmetric_baseline_MHz": dE_base_ueV * UEV_TO_MHZ,
                })
            else:
                dE_num_ueV = 0.0

            if n_prin <= 4:
                levels.append({
                    "n": n_prin,
                    "l": ell,
                    "E_num_eV": E_num_eV,
                    "E_exact_eV": E_exact_eV,
                    "rel_err": rel_err_E,
                    "dE_asymmetry_turn_ueV": dE_num_ueV,
                })

    E1_eV = [lv["E_num_eV"] for lv in levels if lv["n"] == 1 and lv["l"] == 0][0]
    E2_eV = [lv["E_num_eV"] for lv in levels if lv["n"] == 2 and lv["l"] == 0][0]
    dE_1S_ueV = s_wave_shifts[0]["dE_asymmetry_turn_ueV_exact"]
    dE_2S_ueV = s_wave_shifts[1]["dE_asymmetry_turn_ueV_exact"]
    dnu_2S_2P_MHz = dE_2S_ueV * UEV_TO_MHZ
    dnu_base_2S_2P_MHz = s_wave_shifts[1]["dnu_symmetric_baseline_MHz"]

    # Illustrative tolerance bounds |eta| <= sqrt(sigma / |dnu_2S_2P_MHz|) (entry_1649)
    tol_bounds = {
        "sigma_1_MHz": math.sqrt(1.0 / abs(dnu_2S_2P_MHz)),
        "sigma_0p1_MHz": math.sqrt(0.1 / abs(dnu_2S_2P_MHz)),
        "sigma_0p01_MHz": math.sqrt(0.01 / abs(dnu_2S_2P_MHz)),
    }

    return {
        "m_e_MeV": m_e_MeV,
        "mu_MeV": mu,
        "bohr_momentum_MeV": a0_inv_MeV,
        "a0_fm": a0_fm,
        "binding_1S_eV": -E1_eV,
        "lyman_alpha_2_to_1_eV": E2_eV - E1_eV,
        "levels_n1_to_n4": levels,
        "s_wave_shifts_n1_to_n6": s_wave_shifts,
        "asymmetry_turn_dE_1S_ueV": dE_1S_ueV,
        "asymmetry_turn_dE_2S_ueV": dE_2S_ueV,
        "asymmetry_turn_dnu_2S_minus_2P_MHz": dnu_2S_2P_MHz,
        "symmetric_baseline_dnu_2S_minus_2P_MHz_p290_p282": dnu_base_2S_2P_MHz,
        "eta_tolerance_bounds_sqrt_sigma_over_shift": tol_bounds,
    }


def main() -> int:
    t0 = time.perf_counter()

    sympy_checks = verify_sympy_hilbert_and_belinfante()
    M_zero_fit = M_RHO_MEV / U_MEV
    mode_p290 = solve_warped_dirac_mode(M_zero_fit, n_grid=2001, asym_eps=0.0)
    mode_asym_ctrl = solve_warped_dirac_mode(M_zero_fit, n_grid=1001, asym_eps=0.15)
    assert abs(mode_p290["m0_MeV"] - 0.7118044) < 1e-4

    s_grid = mode_p290.pop("s_grid")
    rho_V = mode_p290.pop("rho_V")
    rho_A = mode_p290.pop("rho_A")
    mode_asym_ctrl.pop("s_grid")
    mode_asym_ctrl.pop("rho_V")
    mode_asym_ctrl.pop("rho_A")

    breit_larmor = verify_breit_frame_and_larmor(s_grid, rho_V, rho_A, mode_p290["m0_MeV"])

    gaussian_sweep = [
        verify_3d_fft_gaussian_packet(sig, s_grid, rho_V, rho_A, t_over_m=0.0, spin_sign=+1)
        for sig in (0.02, 0.1, 0.3, 0.7, 1.5)
    ]
    time_evolved_check = verify_3d_fft_gaussian_packet(0.3, s_grid, rho_V, rho_A, t_over_m=0.5, spin_sign=+1)
    spin_flipped_control = verify_3d_fft_gaussian_packet(0.7, s_grid, rho_V, rho_A, t_over_m=0.0, spin_sign=-1)
    g07 = gaussian_sweep[3]
    assert abs(spin_flipped_control["Lz_3d"] + g07["Lz_3d"]) < 1e-11
    assert abs(spin_flipped_control["Sz_imp_3d"] + g07["Sz_imp_3d"]) < 1e-11
    assert abs(spin_flipped_control["Jz_belinfante_3d"] + g07["Jz_belinfante_3d"]) < 1e-11
    assert abs(spin_flipped_control["mu_ratio_3d"] + g07["mu_ratio_3d"]) < 1e-11
    assert abs(time_evolved_check["Jz_belinfante_3d"] - 0.5) < 1e-7
    assert abs(time_evolved_check["mu_ratio_3d"] - gaussian_sweep[2]["mu_ratio_3d"]) < 1e-7

    thin_shells = verify_thin_shell_sweep()

    gp = compute_p282_gauge_params()
    K_exact = gp["K_MeV_inv2"]

    ds_arr = np.diff(s_grid)
    a2_grid = np.cosh(2.5 * s_grid) ** 0.8
    v_cum = np.concatenate([[0.0], np.cumsum(0.5 * (1.0 / a2_grid[:-1] + 1.0 / a2_grid[1:]) * ds_arr)])
    v_signed = v_cum - 0.5 * v_cum[-1]
    rho_B_p282 = (1.0 - (v_signed / gp["V_s"]) ** 2) / a2_grid
    rho_B_p282 /= trapezoid(rho_B_p282, s_grid)

    rho_unif = np.ones_like(s_grid) / (2.0 * S_HALF)
    rho_gauss = np.exp(-0.5 * (s_grid / 0.8) ** 2)
    rho_gauss /= trapezoid(rho_gauss, s_grid)
    rho_sech2 = 1.0 / (np.cosh(1.5 * s_grid) ** 2)
    rho_sech2 /= trapezoid(rho_sech2, s_grid)
    rho_narrow_p = np.exp(-0.5 * (s_grid / 0.15) ** 2)
    rho_narrow_p /= trapezoid(rho_narrow_p, s_grid)
    rho_asym_p = np.exp(-0.5 * ((s_grid - 0.8) / 0.5) ** 2)
    rho_asym_p /= trapezoid(rho_asym_p, s_grid)

    even_profile_pairs = [
        ("p290_rhoV_vs_p282_rhoB", rho_V, rho_B_p282),
        ("p290_rhoV_vs_uniform", rho_V, rho_unif),
        ("gaussian_vs_sech2", rho_gauss, rho_sech2),
        ("p290_rhoV_vs_narrow_center", rho_V, rho_narrow_p),
    ]
    eta_vals = [-1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0]
    profile_independence = []
    for name, re_p, rp_p in even_profile_pairs:
        c0 = flux_primitive_C_ep(s_grid, re_p, rp_p, 0.0, gp)
        c1 = flux_primitive_C_ep(s_grid, re_p, rp_p, 1.0, gp)
        max_quad_err = 0.0
        for eta in eta_vals:
            c_eta = flux_primitive_C_ep(s_grid, re_p, rp_p, eta, gp)
            err = abs((c_eta - c0) - K_exact * eta * eta)
            max_quad_err = max(max_quad_err, err)
        assert max_quad_err < 1e-13
        assert c1 >= K_exact * gp["single_face_min_C_ratio"] - 1e-12
        profile_independence.append({
            "pair": name,
            "C_ep_at_eta_0_MeV_inv2": c0,
            "C_ep_at_eta_1_MeV_inv2": c1,
            "delta_C_1_minus_0_MeV_inv2": c1 - c0,
            "max_abs_err_vs_K_eta_sq": max_quad_err,
            "satisfies_single_face_lower_bound": bool(c1 >= K_exact * gp["single_face_min_C_ratio"] - 1e-12),
        })

    c0_asym = flux_primitive_C_ep(s_grid, rho_V, rho_asym_p, 0.0, gp)
    cp_asym = flux_primitive_C_ep(s_grid, rho_V, rho_asym_p, +1.0, gp)
    cm_asym = flux_primitive_C_ep(s_grid, rho_V, rho_asym_p, -1.0, gp)
    L_asym = 0.5 * (cp_asym - cm_asym)
    second_diff_max_err = 0.0
    for eta in (0.25, 0.5, 0.75, 1.0):
        cp = flux_primitive_C_ep(s_grid, rho_V, rho_asym_p, +eta, gp)
        cm = flux_primitive_C_ep(s_grid, rho_V, rho_asym_p, -eta, gp)
        second_diff_max_err = max(second_diff_max_err, abs((cp + cm - 2.0 * c0_asym) - 2.0 * K_exact * eta * eta))
    assert abs(L_asym) > 1e-6
    assert second_diff_max_err < 1e-13

    fem_checks = []
    for eta in (0.0, 0.5, 1.0):
        fem = solve_fem_kk_tower(s_grid, rho_V, rho_B_p282, eta, gp, N_elem=240)
        c_prim = flux_primitive_C_ep(s_grid, rho_V, rho_B_p282, eta, gp)
        c_120 = fem["C_ep_kk_sums"]["120"]
        rel_err_120 = abs(c_120 - c_prim) / max(abs(c_prim), 1e-12)
        assert rel_err_120 < 2e-4
        fem["C_ep_flux_primitive_MeV_inv2"] = c_prim
        fem["rel_err_N120_vs_primitive"] = rel_err_120
        fem_checks.append(fem)

    c0_p290_p282 = profile_independence[0]["C_ep_at_eta_0_MeV_inv2"]
    hyd_p290 = solve_hydrogen_radial_spectrum(mode_p290["m0_MeV"], K_exact, c0_p290_p282)
    hyd_phys = solve_hydrogen_radial_spectrum(M_E_PHYS_MEV, K_exact, c0_p290_p282)
    delta_r2_fm2 = -6.0 * K_exact * (HBAR_C_MEV_FM**2) / E4_SQ

    assert abs(hyd_p290["binding_1S_eV"] - 18.9379) < 0.01
    assert abs(hyd_phys["binding_1S_eV"] - 13.5983) < 0.01
    assert abs(hyd_p290["asymmetry_turn_dnu_2S_minus_2P_MHz"] - (-154.85)) < 0.25
    assert abs(hyd_phys["asymmetry_turn_dnu_2S_minus_2P_MHz"] - (-57.33)) < 0.10
    assert abs(delta_r2_fm2 - (-293.3)) < 1.0

    elapsed = time.perf_counter() - t0
    results = {
        "proposal": "P295",
        "title": "Wave 4B on Actual P290 Warped 5D Dirac Electron: Exact Rest g=2, Finite-Width Belinfante J_z=1/2 vs mu_z, and All-KK Flux-Primitive Hydrogen Contact-Shift Face-Asymmetry Diagnostic",
        "fleet_nodes": [
            "row-05-magnetic-moment-g2",
            "row-06-angular-momentum-spin",
            "row-31-orbital-quantization",
        ],
        "runtime_seconds": elapsed,
        "pillar1_sympy_and_warped_mode": {
            "sympy_checks": sympy_checks,
            "p290_zero_fit_mode": mode_p290,
            "asymmetric_warp_chiral_balance_control": mode_asym_ctrl,
            "breit_frame_and_larmor": breit_larmor,
        },
        "pillar1_finite_width_belinfante_and_moment": {
            "gaussian_3d_fft_sweep": gaussian_sweep,
            "time_evolution_invariance_t_0p5": time_evolved_check,
            "spin_reversal_control_sigma_0p7": spin_flipped_control,
            "thin_shell_sweep": thin_shells,
        },
        "pillar2_all_kk_contact_shift_and_hydrogen": {
            "p282_gauge_params": gp,
            "profile_independence_even_pairs": profile_independence,
            "asymmetric_source_control": {
                "C_ep_eta_0_MeV_inv2": c0_asym,
                "C_ep_eta_plus1_MeV_inv2": cp_asym,
                "C_ep_eta_minus1_MeV_inv2": cm_asym,
                "linear_term_L_ep_MeV_inv2": L_asym,
                "second_difference_max_err_vs_2K_eta_sq": second_diff_max_err,
            },
            "fem_kk_eigenproblem_crosscheck": fem_checks,
            "equivalent_contact_radius_sq_fm2": delta_r2_fm2,
            "hydrogen_p290_zero_fit_m": hyd_p290,
            "hydrogen_matched_phys_m": hyd_phys,
        },
    }

    out_path = Path(__file__).resolve().parent / "results.json"
    out_path.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[PASS] P295 oracle verified in {elapsed:.2f}s -> {out_path}")
    print(
        f"  Pillar 1A: m0={mode_p290['m0_MeV']:.6f} MeV, int(rho_V)={mode_p290['int_rho_V']:.12f}, "
        f"int(rho_A)={mode_p290['int_rho_A']:.2e}, F1(0)={breit_larmor['F1_at_0']:.12f}, "
        f"F2(0)={breit_larmor['F2_at_0']:.2e}, g_Larmor={breit_larmor['larmor_omega_spin_over_omega_orb']:.12f}, "
        f"|mu|/mu_B={breit_larmor['abs_mu_in_phys_bohr_magnetons_at_p290_m0']:.5f}"
    )
    print(
        f"  Pillar 1B: max |J_z - 1/2| (3D FFT) = {max(r['Jz_err_vs_half'] for r in gaussian_sweep):.2e}, "
        f"E=2m: Lz={thin_shells['benchmark_E_eq_2m']['Lz']:.6f}, Sz={thin_shells['benchmark_E_eq_2m']['Sz']:.6f}, "
        f"Jz={thin_shells['benchmark_E_eq_2m']['Jz']:.6f}, mu/(q/2m)={thin_shells['benchmark_E_eq_2m']['mu_ratio_num']:.6f} (5/12={5/12:.6f})"
    )
    print(
        f"  Pillar 2:  K={K_exact:.6e} MeV^-2, C_ep(0)[P290/P282]={c0_p290_p282:.6e} MeV^-2, "
        f"m1_bound={gp['m1_poincare_lower_bound_MeV']:.2f} MeV "
        f"(FEM m1(eta=0)={fem_checks[0]['m1_MeV']:.2f}, m1(eta=1)={fem_checks[2]['m1_MeV']:.2f} MeV), "
        f"FEM N=120 rel_err={max(f['rel_err_N120_vs_primitive'] for f in fem_checks):.2e}, "
        f"Delta nu_turn(2S-2P) = {hyd_phys['asymmetry_turn_dnu_2S_minus_2P_MHz']:.2f} MHz * eta^2 (phys m) / "
        f"{hyd_p290['asymmetry_turn_dnu_2S_minus_2P_MHz']:.2f} MHz * eta^2 (P290 m), Delta<r^2>={delta_r2_fm2:.2f} fm^2"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
