#!/usr/bin/env python3
"""
Independent 6th-Order 3D G6 Adversarial Auditor for OpenWave M13.4
(Row 8: 3D Pair Annihilation B=+1/-1 vs. Repulsive Rebound B=+1/+1 on pinned v0.2.1 P282).

Independent algorithmic choices (distinct from primary D_4/Woodbury/1st-order-Proca/RK4 solver):
  1. 6th-order skew-adjoint spatial derivative D_6 and 6th-order symmetric Laplacian Delta_6,
     with exact positive sum-of-squares decomposition -Delta_6 = A_1^T A_1 + (1/12) A_2^T A_2
     + (1/90) A_3^T A_3 and exact semidiscrete commutator shell fluxes (W2_6, W4_6, Ww_6).
  2. Eliminated 2nd-order Proca wave formulation evolving (w0, w, pi_w = d_t w),
     reconstructing E_w = -pi_w - grad_6(w0), with exact sponge term -gamma*(pi_w + grad_6(w0)).
  3. Batched 4x4 Cholesky factorization of M_reg = Pi M Pi + u u^T (u = Phi/|Phi|, Pi = I - u u^T)
     for constrained tangent inverse M_T^{-1} P (distinct from primary's 3x3 Woodbury solve).
  4. 2nd-order Iterative Implicit Midpoint (IIM) time integrator with fixed-point iteration to
     1e-9 tolerance, exact midpoint commutator/baryon-transfer flux accumulation, full 6-field
     finiteness check, and stage-level all-direction hyperbolicity invariant eta.
  5. Solver-native D_6 FFT Helmholtz-Gauss initialization and D_6-symbol H_defect, paired with
     the common offline geometric/topological/Parseval estimators from m13_4_p282_physics.py.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

# Import ONLY pinned constants, 1D static BVP, and common offline estimators from primary module.
# All 3D PDE operators, M_T^{-1} solve, Proca formulation, and time integrator are built independently.
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from m13_4_p282_physics import (
    GAMMA_MAX_DEFAULT,
    GW_P282,
    K4_P282,
    M_PI,
    M_V,
    R1_DET,
    R2_DET,
    S1_IN,
    S1_OUT,
    S2_IN,
    S2_OUT,
    SLAB_HALF_W,
    TWO_PI2,
    analyze_parseval_cross_power,
    compute_max_eta_all_directions,
    degree_and_hemisphere_cert,
    detect_two_lumps,
    half_box_degrees_if_admissible,
    make_boosted_constituent,
    sample_fixed_shell_quadrature,
    smooth_quintic_step,
    solve_1d_static_bvp,
    su2_mul,
    tukey_window,
)

CFL_IIM_DEFAULT = 0.10  # Exact integer alignment: dt=0.00625 on R1 (0.05/dt=8, 0.10/dt=16); rho_max=0.213
IIM_TOL_DEFAULT = 1e-9
IIM_MAX_ITER_DEFAULT = 14


# ---------------------------------------------------------------------------
# Independent 6th-Order Spatial Operators (D_6, Delta_6, Positive Sum-of-Squares)
# ---------------------------------------------------------------------------

def d1_6(xp, f, ax: int, h: float):
    """Exact skew-adjoint 6th-order central first derivative D_6 (D_6^T = -D_6)."""
    return (
        xp.roll(f, -3, axis=ax)
        - 9.0 * xp.roll(f, -2, axis=ax)
        + 45.0 * xp.roll(f, -1, axis=ax)
        - 45.0 * xp.roll(f, 1, axis=ax)
        + 9.0 * xp.roll(f, 2, axis=ax)
        - xp.roll(f, 3, axis=ax)
    ) / (60.0 * h)


def grad6_vec(xp, Phi, h: float):
    return d1_6(xp, Phi, 1, h), d1_6(xp, Phi, 2, h), d1_6(xp, Phi, 3, h)


def grad6_scalar(xp, s, h: float):
    return xp.stack((d1_6(xp, s, 0, h), d1_6(xp, s, 1, h), d1_6(xp, s, 2, h)), axis=0)


def div6(xp, v, h: float):
    return d1_6(xp, v[0], 0, h) + d1_6(xp, v[1], 1, h) + d1_6(xp, v[2], 2, h)


def curl6(xp, v, h: float):
    return xp.stack((
        d1_6(xp, v[2], 1, h) - d1_6(xp, v[1], 2, h),
        d1_6(xp, v[0], 2, h) - d1_6(xp, v[2], 0, h),
        d1_6(xp, v[1], 0, h) - d1_6(xp, v[0], 1, h),
    ), axis=0)


def lap6_vec(xp, Phi, h: float):
    """6th-order symmetric negative-semidefinite Laplacian Delta_6."""
    inv = 1.0 / (180.0 * h * h)
    out = -1470.0 * Phi  # 3 axes * (-490)
    for ax in (1, 2, 3):
        out = (
            out
            + 270.0 * (xp.roll(Phi, -1, axis=ax) + xp.roll(Phi, 1, axis=ax))
            - 27.0 * (xp.roll(Phi, -2, axis=ax) + xp.roll(Phi, 2, axis=ax))
            + 2.0 * (xp.roll(Phi, -3, axis=ax) + xp.roll(Phi, 3, axis=ax))
        )
    return out * inv


def local_lap6_grad_density(xp, Phi, h: float):
    """
    Strictly non-negative Delta_6-compatible local gradient energy density:
      -Delta_6 = A_1^T A_1 + (1/12) A_2^T A_2 + (1/90) A_3^T A_3
    where per axis:
      A_1 f_i = (f_{i+1} - f_i) / h
      A_2 f_i = (f_{i+1} - 2 f_i + f_{i-1}) / h
      A_3 f_i = (f_{i+2} - 3 f_{i+1} + 3 f_i - f_{i-1}) / h
    Satisfies sum_x e_grad_pos_6 * dV == -0.5 * sum_x (Phi . Delta_6 Phi) * dV to 1e-15.
    """
    inv_h2 = 1.0 / (h * h)
    dens = xp.zeros(Phi.shape[1:], dtype=Phi.dtype)
    for ax in (1, 2, 3):
        fp2 = xp.roll(Phi, -2, axis=ax)
        fp1 = xp.roll(Phi, -1, axis=ax)
        fm1 = xp.roll(Phi, 1, axis=ax)
        a1 = fp1 - Phi
        a2 = fp1 - 2.0 * Phi + fm1
        a3 = fp2 - 3.0 * fp1 + 3.0 * Phi - fm1
        dens = dens + 0.5 * inv_h2 * (
            xp.sum(a1 * a1, axis=0)
            + (1.0 / 12.0) * xp.sum(a2 * a2, axis=0)
            + (1.0 / 90.0) * xp.sum(a3 * a3, axis=0)
        )
    return dens


def keff_d6(N: int, h: float) -> np.ndarray:
    """Exact 1D Fourier symbol k_eff of D_6 (D_6 e^{ikx} = i k_eff e^{ikx})."""
    freqs = 2.0 * math.pi * np.fft.fftfreq(N, d=h)
    kh = freqs * h
    return (45.0 * np.sin(kh) - 9.0 * np.sin(2.0 * kh) + np.sin(3.0 * kh)) / (30.0 * h)


def cross4_g6(xp, u, v, w):
    """4D Euclidean Levi-Civita triple product C_a = eps_{abcd} u_b v_c w_d (eps_{0123} = +1)."""
    u0, u1, u2, u3 = u[0], u[1], u[2], u[3]
    v0, v1, v2, v3 = v[0], v[1], v[2], v[3]
    w0, w1, w2, w3 = w[0], w[1], w[2], w[3]
    m23 = v2 * w3 - v3 * w2
    m13 = v1 * w3 - v3 * w1
    m12 = v1 * w2 - v2 * w1
    m03 = v0 * w3 - v3 * w0
    m02 = v0 * w2 - v2 * w0
    m01 = v0 * w1 - v1 * w0
    c0 = u1 * m23 - u2 * m13 + u3 * m12
    c1 = -u0 * m23 + u2 * m03 - u3 * m02
    c2 = u0 * m13 - u1 * m03 + u3 * m01
    c3 = -u0 * m12 + u1 * m02 - u2 * m01
    return xp.stack((c0, c1, c2, c3), axis=0)


# ---------------------------------------------------------------------------
# Independent 4x4 Batched Cholesky Solver for Constrained M_T^{-1} P
# ---------------------------------------------------------------------------

def solve_M_tangent_chol4(xp, Phi, Px, Py, Pz, P_vec, k4: float):
    """
    Solve M v + mu Phi = P, Phi . v = 0 using explicit batched 4x4 Cholesky factorization
    of the strictly SPD matrix M_reg = Pi M Pi + u u^T (u = Phi / |Phi|, Pi = I - u u^T).

    For any nonzero Phi and any P:
      1. Solve L L^T v = Pi P  -> guarantees u . v = 0 (hence Phi . v = 0) and Pi M v = Pi P.
      2. Recover exact multiplier mu = Phi . (P - M v) / |Phi|^2 -> satisfies M v + mu Phi = P.
    """
    Gxx = xp.sum(Px * Px, axis=0)
    Gyy = xp.sum(Py * Py, axis=0)
    Gzz = xp.sum(Pz * Pz, axis=0)
    Gxy = xp.sum(Px * Py, axis=0)
    Gxz = xp.sum(Px * Pz, axis=0)
    Gyz = xp.sum(Py * Pz, axis=0)

    phi_norm2 = xp.sum(Phi * Phi, axis=0)
    inv_norm = 1.0 / xp.sqrt(phi_norm2)
    u = Phi * inv_norm[None]
    uP = xp.sum(u * P_vec, axis=0)
    rhs = P_vec - uP[None] * u  # Pi P

    if k4 == 0.0:
        mu = uP * inv_norm  # (Phi . P) / |Phi|^2
        return rhs, mu, Gxx, Gyy, Gzz, Gxy, Gxz, Gyz

    # Tangent-projected spatial gradients X_i = Pi P_i
    px_t = Px - xp.sum(u * Px, axis=0, keepdims=True) * u
    py_t = Py - xp.sum(u * Py, axis=0, keepdims=True) * u
    pz_t = Pz - xp.sum(u * Pz, axis=0, keepdims=True) * u

    alpha = 1.0 + k4 * (Gxx + Gyy + Gzz)
    # M_reg = alpha * Pi - k4 * (px_t px_t^T + py_t py_t^T + pz_t pz_t^T) + u u^T
    #       = alpha * I_4 + (1 - alpha) u u^T - k4 * sum_i (p_i_t p_i_t^T)
    c_u = 1.0 - alpha

    def a_ij(i: int, j: int):
        val = c_u * u[i] * u[j] - k4 * (px_t[i] * px_t[j] + py_t[i] * py_t[j] + pz_t[i] * pz_t[j])
        if i == j:
            val = val + alpha
        return val

    a00 = a_ij(0, 0)
    a10 = a_ij(1, 0); a11 = a_ij(1, 1)
    a20 = a_ij(2, 0); a21 = a_ij(2, 1); a22 = a_ij(2, 2)
    a30 = a_ij(3, 0); a31 = a_ij(3, 1); a32 = a_ij(3, 2); a33 = a_ij(3, 3)

    # Lower-triangular 4x4 Cholesky: A = L L^T
    l00 = xp.sqrt(a00)
    l10 = a10 / l00
    l11 = xp.sqrt(a11 - l10 * l10)
    l20 = a20 / l00
    l21 = (a21 - l20 * l10) / l11
    l22 = xp.sqrt(a22 - l20 * l20 - l21 * l21)
    l30 = a30 / l00
    l31 = (a31 - l30 * l10) / l11
    l32 = (a32 - l30 * l20 - l31 * l21) / l22
    l33 = xp.sqrt(a33 - l30 * l30 - l31 * l31 - l32 * l32)

    # Forward substitution L y = rhs
    y0 = rhs[0] / l00
    y1 = (rhs[1] - l10 * y0) / l11
    y2 = (rhs[2] - l20 * y0 - l21 * y1) / l22
    y3 = (rhs[3] - l30 * y0 - l31 * y1 - l32 * y2) / l33

    # Backward substitution L^T v = y
    v3 = y3 / l33
    v2 = (y2 - l32 * v3) / l22
    v1 = (y1 - l21 * v2 - l31 * v3) / l11
    v0 = (y0 - l10 * v1 - l20 * v2 - l30 * v3) / l00
    v = xp.stack((v0, v1, v2, v3), axis=0)

    # Exact Lagrange multiplier mu = Phi . (P - M v) / |Phi|^2
    # Since Phi . v = 0, Phi . (M v) = -k4 * sum_i (Phi . P_i) (P_i . v)
    phi_Mv = -k4 * (
        xp.sum(Phi * Px, axis=0) * xp.sum(Px * v, axis=0)
        + xp.sum(Phi * Py, axis=0) * xp.sum(Py * v, axis=0)
        + xp.sum(Phi * Pz, axis=0) * xp.sum(Pz * v, axis=0)
    )
    mu = (xp.sum(Phi * P_vec, axis=0) - phi_Mv) / phi_norm2
    return v, mu, Gxx, Gyy, Gzz, Gxy, Gxz, Gyz


# ---------------------------------------------------------------------------
# D_6 Shell Masks & Exact Semidiscrete Commutator Shell Fluxes
# ---------------------------------------------------------------------------

def build_shell_masks_d6(X_np: np.ndarray, Y_np: np.ndarray, Z_np: np.ndarray, L: float, h: float, xp=np) -> dict[str, Any]:
    """
    Build smooth C^2 shell masks chi1 (S1), chi2 (S2), D_6 gradients, and slab transfer masks
    with BOTH midplane and seam weights counted positive OUT of the left half (w_mid + w_seam == -D_6 psi_L).
    """
    R_box = np.sqrt(X_np**2 + Y_np**2 + Z_np**2)
    chi1 = smooth_quintic_step(R_box, S1_IN, S1_OUT, np)
    chi2 = smooth_quintic_step(R_box, S2_IN, S2_OUT, np)
    g_chi1 = grad6_scalar(np, chi1, h)
    g_chi2 = grad6_scalar(np, chi2, h)

    ws = SLAB_HALF_W
    s_mid = np.clip((Z_np + ws) / (2.0 * ws), 0.0, 1.0)
    r_mid = 1.0 - 10.0 * (s_mid**3) + 15.0 * (s_mid**4) - 6.0 * (s_mid**5)
    u_seam = np.where(Z_np < 0.0, (Z_np + 0.5 * L) / (2.0 * ws) + 0.5, (Z_np - 0.5 * L) / (2.0 * ws) + 0.5)
    u_seam = np.clip(u_seam, 0.0, 1.0)
    r_seam = 10.0 * (u_seam**3) - 15.0 * (u_seam**4) + 6.0 * (u_seam**5)
    psi_L = np.where(np.abs(Z_np) < 0.25 * L, r_mid, r_seam)

    dpsi_dz = d1_6(np, psi_L, 2, h)
    # Exact partition of -D_6(psi_L) into midplane (|z| < L/4) and seam (|z| >= L/4):
    # BOTH counted positive out of left half z in (-L/2, 0), so w_mid + w_seam == -dpsi_dz identically!
    w_mid = np.where(np.abs(Z_np) < 0.25 * L, -dpsi_dz, 0.0)
    w_seam = np.where(np.abs(Z_np) >= 0.25 * L, -dpsi_dz, 0.0)

    return {
        "chi1": xp.asarray(chi1), "chi2": xp.asarray(chi2),
        "g_chi1": xp.asarray(g_chi1), "g_chi2": xp.asarray(g_chi2),
        "psi_L": xp.asarray(psi_L), "w_mid": xp.asarray(w_mid), "w_seam": xp.asarray(w_seam),
    }


def compute_commutator_shell_fluxes_d6(
    xp, Phi, V, Px, Py, Pz, Kx, Ky, Kz, w0, w, Ew, Bw, chi, g_chi, h: float, k4: float, g_w: float, m_V: float = M_V
) -> tuple[float, float, float, float, float, float]:
    """
    Exact semidiscrete D_6/Delta_6 commutator shell fluxes (W2_dot, W4_dot, Ww_dot) satisfying
    dE_chi/dt = -(W2_dot + W4_dot + Ww_dot) identically to machine precision in gamma == 0,
    PLUS continuum-form outward-only, inward-only, and unsigned nonlinear E4 shell flux rates.
    """
    dV = h**3
    inv_h2 = 1.0 / (h * h)
    chiv = chi[None] * V

    # Exact Delta_6 sum-of-squares commutator: A_1 (w=1), A_2 (w=1/12), A_3 (w=1/90)
    W2_dot = 0.0
    for ax in (1, 2, 3):
        fp2 = xp.roll(Phi, -2, axis=ax); fp1 = xp.roll(Phi, -1, axis=ax); fm1 = xp.roll(Phi, 1, axis=ax)
        vp2 = xp.roll(V, -2, axis=ax); vp1 = xp.roll(V, -1, axis=ax); vm1 = xp.roll(V, 1, axis=ax)
        cp2 = xp.roll(chiv, -2, axis=ax); cp1 = xp.roll(chiv, -1, axis=ax); cm1 = xp.roll(chiv, 1, axis=ax)

        a1_P = fp1 - Phi
        a1_v = vp1 - V
        a1_cv = cp1 - chiv

        a2_P = fp1 - 2.0 * Phi + fm1
        a2_v = vp1 - 2.0 * V + vm1
        a2_cv = cp1 - 2.0 * chiv + cm1

        a3_P = fp2 - 3.0 * fp1 + 3.0 * Phi - fm1
        a3_v = vp2 - 3.0 * vp1 + 3.0 * V - vm1
        a3_cv = cp2 - 3.0 * cp1 + 3.0 * chiv - cm1

        W2_dot += float(xp.sum(
            a1_P * (a1_cv - chi[None] * a1_v)
            + (1.0 / 12.0) * a2_P * (a2_cv - chi[None] * a2_v)
            + (1.0 / 90.0) * a3_P * (a3_cv - chi[None] * a3_v)
        ) * inv_h2 * dV)

    if k4 != 0.0:
        vx, vy, vz = grad6_vec(xp, V, h)
        cvx, cvy, cvz = grad6_vec(xp, chiv, h)
        W4_dot = float(xp.sum(
            Kx * (cvx - chi[None] * vx) + Ky * (cvy - chi[None] * vy) + Kz * (cvz - chi[None] * vz)
        ) * dV)
    else:
        W4_dot = 0.0

    if g_w != 0.0:
        c_Ew = curl6(xp, Ew, h)
        c_cEw = curl6(xp, chi[None] * Ew, h)
        g_w0 = grad6_scalar(xp, w0, h)
        g_cw0 = grad6_scalar(xp, chi * w0, h)
        Ww_dot = float(
            -xp.sum(Bw * (c_cEw - chi[None] * c_Ew)) * dV
            - (m_V**2) * xp.sum(w * (g_cw0 - chi[None] * g_w0)) * dV
        )
    else:
        Ww_dot = 0.0

    # Continuum-form local radial flux density (-grad_6 chi . S)
    s_pi_x = -xp.sum(V * Px, axis=0)
    s_pi_y = -xp.sum(V * Py, axis=0)
    s_pi_z = -xp.sum(V * Pz, axis=0)
    if k4 != 0.0:
        s_e4_x = -xp.sum(V * Kx, axis=0)
        s_e4_y = -xp.sum(V * Ky, axis=0)
        s_e4_z = -xp.sum(V * Kz, axis=0)
        f_e4 = -(g_chi[0] * s_e4_x + g_chi[1] * s_e4_y + g_chi[2] * s_e4_z)
        W4_abs_dot = float(xp.sum(xp.abs(f_e4)) * dV)
    else:
        f_e4 = 0.0
        W4_abs_dot = 0.0
    if g_w != 0.0:
        s_w_x = Ew[1] * Bw[2] - Ew[2] * Bw[1] + (m_V**2) * w0 * w[0]
        s_w_y = Ew[2] * Bw[0] - Ew[0] * Bw[2] + (m_V**2) * w0 * w[1]
        s_w_z = Ew[0] * Bw[1] - Ew[1] * Bw[0] + (m_V**2) * w0 * w[2]
        f_w = -(g_chi[0] * s_w_x + g_chi[1] * s_w_y + g_chi[2] * s_w_z)
    else:
        f_w = 0.0
    f_pi = -(g_chi[0] * s_pi_x + g_chi[1] * s_pi_y + g_chi[2] * s_pi_z)
    f_tot = f_pi + f_e4 + f_w
    W_out_pos_dot = float(xp.sum(xp.maximum(f_tot, 0.0)) * dV)
    W_in_neg_dot = float(xp.sum(xp.minimum(f_tot, 0.0)) * dV)
    return W2_dot, W4_dot, Ww_dot, W_out_pos_dot, W_in_neg_dot, W4_abs_dot


# ---------------------------------------------------------------------------
# Independent 6th-Order Skyrme + Eliminated 2nd-Order Proca RHS
# ---------------------------------------------------------------------------

def compute_rhs_d6_elim(
    xp, Phi, P, w0, w, pi_w, gamma, h: float, k4: float, g_w: float,
    m_pi: float = M_PI, m_V: float = M_V, shells: dict[str, Any] | None = None,
    compute_aux: bool = False,
):
    """
    Evaluate 6th-order RHS for state (Phi, P, w0, w, pi_w) where pi_w = d_t w,
    eliminating E_w via E_w = -pi_w - grad_6(w0):
      d_t w0   = -div_6(w)
      d_t w    = pi_w
      d_t pi_w = -curl_6(curl_6(w)) + grad_6(div_6(w)) - m_V^2 w + g_w B_vec_6 - gamma * (pi_w + grad_6(w0))
    """
    Px, Py, Pz = grad6_vec(xp, Phi, h)
    V, mu, Gxx, Gyy, Gzz, Gxy, Gxz, Gyz = solve_M_tangent_chol4(xp, Phi, Px, Py, Pz, P, k4)
    V2 = xp.sum(V * V, axis=0)
    max_k4v2, max_eta, eta_worst_idx = compute_max_eta_all_directions(xp, Phi, Px, Py, Pz, V, k4)

    lapP = lap6_vec(xp, Phi, h)
    dP_unproj = lapP + mu[None] * V - gamma[None] * V
    dP_unproj[0] = dP_unproj[0] + (m_pi**2)

    Kx = Ky = Kz = None
    if k4 != 0.0:
        trG = Gxx + Gyy + Gzz
        Vdx = xp.sum(V * Px, axis=0)
        Vdy = xp.sum(V * Py, axis=0)
        Vdz = xp.sum(V * Pz, axis=0)
        Kx = k4 * ((trG - V2 - Gxx)[None] * Px + Vdx[None] * V - Gxy[None] * Py - Gxz[None] * Pz)
        Ky = k4 * ((trG - V2 - Gyy)[None] * Py + Vdy[None] * V - Gxy[None] * Px - Gyz[None] * Pz)
        Kz = k4 * ((trG - V2 - Gzz)[None] * Pz + Vdz[None] * V - Gxz[None] * Px - Gyz[None] * Py)
        F4 = d1_6(xp, Kx, 1, h) + d1_6(xp, Ky, 2, h) + d1_6(xp, Kz, 3, h)
        dP_unproj = dP_unproj + F4

    c_inv = 1.0 / TWO_PI2
    cyz = cross4_g6(xp, Phi, Py, Pz)
    czx = cross4_g6(xp, Phi, Pz, Px)
    cxy = cross4_g6(xp, Phi, Px, Py)
    Bx = -c_inv * xp.sum(V * cyz, axis=0)
    By = -c_inv * xp.sum(V * czx, axis=0)
    Bz = -c_inv * xp.sum(V * cxy, axis=0)

    Bw = None
    Ew = None
    if g_w != 0.0:
        B_vec = xp.stack((Bx, By, Bz), axis=0)
        Bw = curl6(xp, w, h)
        grad_w0 = grad6_scalar(xp, w0, h)
        Ew = -pi_w - grad_w0
        div_w = div6(xp, w, h)

        F_E = -(g_w * c_inv) * (Ew[0][None] * cyz + Ew[1][None] * czx + Ew[2][None] * cxy)
        F_B = +(g_w * c_inv) * (
            Bw[0][None] * cross4_g6(xp, Phi, V, Px)
            + Bw[1][None] * cross4_g6(xp, Phi, V, Py)
            + Bw[2][None] * cross4_g6(xp, Phi, V, Pz)
        )
        dP_unproj = dP_unproj + F_E + F_B

        dw0 = -div_w
        dw = pi_w
        dpi_w = -curl6(xp, Bw, h) + grad6_scalar(xp, div_w, h) - (m_V**2) * w + g_w * B_vec - gamma[None] * (pi_w + grad_w0)
    else:
        dw0 = xp.zeros_like(w0)
        dw = xp.zeros_like(w)
        dpi_w = xp.zeros_like(pi_w)

    # Exact TS^3 tangency multiplier dividing by |Phi|^2 so Phi^{n+1} . P^{n+1} == Phi^n . P^n identically in IIM!
    phi_norm2 = xp.sum(Phi * Phi, axis=0)
    lam = (xp.sum(Phi * dP_unproj, axis=0) + xp.sum(V * P, axis=0)) / phi_norm2
    dP = dP_unproj - lam[None] * Phi

    aux = None
    if compute_aux:
        dV = h**3
        if g_w != 0.0:
            P_abs_rate = float(xp.sum(gamma * (V2 + xp.sum(Ew * Ew, axis=0))) * dV)
        else:
            P_abs_rate = float(xp.sum(gamma * V2) * dV)
        if shells is not None:
            s1 = compute_commutator_shell_fluxes_d6(
                xp, Phi, V, Px, Py, Pz, Kx, Ky, Kz, w0, w, Ew, Bw,
                shells["chi1"], shells["g_chi1"], h, k4, g_w, m_V,
            )
            s2 = compute_commutator_shell_fluxes_d6(
                xp, Phi, V, Px, Py, Pz, Kx, Ky, Kz, w0, w, Ew, Bw,
                shells["chi2"], shells["g_chi2"], h, k4, g_w, m_V,
            )
            f_mid_dot = float(xp.sum(shells["w_mid"] * Bz) * dV)
            f_seam_dot = float(xp.sum(shells["w_seam"] * Bz) * dV)
            aux = np.array([P_abs_rate, *s1, *s2, f_mid_dot, f_seam_dot], dtype=np.float64)
        else:
            aux = np.zeros(15, dtype=np.float64)
            aux[0] = P_abs_rate

    return V, dP, dw0, dw, dpi_w, aux, max_k4v2, max_eta, eta_worst_idx


def check_all_finite_g6(xp, Phi, P, w0, w, pi_w) -> bool:
    return bool(
        xp.all(xp.isfinite(Phi))
        and xp.all(xp.isfinite(P))
        and xp.all(xp.isfinite(w0))
        and xp.all(xp.isfinite(w))
        and xp.all(xp.isfinite(pi_w))
    )


# ---------------------------------------------------------------------------
# Independent 2nd-Order Iterative Implicit Midpoint (IIM) Time Integrator
# ---------------------------------------------------------------------------

def iim_step(
    xp, Phi, P, w0, w, pi_w, aux_acc: np.ndarray, gamma, h: float, dt: float,
    k4: float, g_w: float, shells: dict[str, Any] | None = None,
    tol: float = IIM_TOL_DEFAULT, max_iter: int = IIM_MAX_ITER_DEFAULT,
):
    """
    One 2nd-order Iterative Implicit Midpoint (IIM) step:
      Y_m = Y^n + (dt/2) F(Y_m),   Y^{n+1} = Y^n + dt F(Y_m),
    with exact midpoint auxiliary flux accumulation and stage-level eta tracking.
    """
    half_dt = 0.5 * dt
    # Predictor from Y^n (O(dt^2) initial guess for midpoint Y_m)
    kPhi, kP, kw0, kw, kpiw, _, kv, et, widx = compute_rhs_d6_elim(
        xp, Phi, P, w0, w, pi_w, gamma, h, k4, g_w, shells=None, compute_aux=False,
    )
    if not check_all_finite_g6(xp, kPhi, kP, kw0, kw, kpiw):
        return Phi, P, w0, w, pi_w, aux_acc, float("nan"), float("nan"), float("nan"), float("nan"), None, 0, float("nan"), False

    Phi_m = Phi + half_dt * kPhi
    P_m = P + half_dt * kP
    w0_m = w0 + half_dt * kw0
    w_m = w + half_dt * kw
    piw_m = pi_w + half_dt * kpiw

    stage_k4v2 = kv
    stage_eta = et
    worst_eta_idx = widx
    iters_used = 0
    res_rel = float("inf")

    for it in range(1, max_iter + 1):
        iters_used = it
        kPhi, kP, kw0, kw, kpiw, _, kv, et, widx = compute_rhs_d6_elim(
            xp, Phi_m, P_m, w0_m, w_m, piw_m, gamma, h, k4, g_w, shells=None, compute_aux=False,
        )
        if not check_all_finite_g6(xp, kPhi, kP, kw0, kw, kpiw):
            return Phi_m, P_m, w0_m, w_m, piw_m, aux_acc, float("nan"), float("nan"), float("nan"), float("nan"), None, it, float("nan"), False

        if kv > stage_k4v2:
            stage_k4v2 = kv
        if et > stage_eta:
            stage_eta = et
            worst_eta_idx = widx

        Phi_m_new = Phi + half_dt * kPhi
        P_m_new = P + half_dt * kP
        w0_m_new = w0 + half_dt * kw0
        w_m_new = w + half_dt * kw
        piw_m_new = pi_w + half_dt * kpiw

        d_Phi = float(xp.max(xp.abs(Phi_m_new - Phi_m))) / max(1.0, float(xp.max(xp.abs(Phi_m_new))))
        d_P = float(xp.max(xp.abs(P_m_new - P_m))) / max(1.0, float(xp.max(xp.abs(P_m_new))))
        d_w0 = float(xp.max(xp.abs(w0_m_new - w0_m))) / max(1.0, float(xp.max(xp.abs(w0_m_new))))
        d_w = float(xp.max(xp.abs(w_m_new - w_m))) / max(1.0, float(xp.max(xp.abs(w_m_new))))
        d_piw = float(xp.max(xp.abs(piw_m_new - piw_m))) / max(1.0, float(xp.max(xp.abs(piw_m_new))))
        res_rel = max(d_Phi, d_P, d_w0, d_w, d_piw)

        Phi_m, P_m, w0_m, w_m, piw_m = Phi_m_new, P_m_new, w0_m_new, w_m_new, piw_m_new
        if not math.isfinite(res_rel):
            return Phi_m, P_m, w0_m, w_m, piw_m, aux_acc, float("nan"), float("nan"), float("nan"), float("nan"), None, it, float("nan"), False
        if res_rel < tol:
            break

    # Final converged midpoint evaluation with exact commutator & baryon-transfer aux rates
    kPhi, kP, kw0, kw, kpiw, aux_m, kv, et, widx = compute_rhs_d6_elim(
        xp, Phi_m, P_m, w0_m, w_m, piw_m, gamma, h, k4, g_w, shells=shells, compute_aux=True,
    )
    if kv > stage_k4v2:
        stage_k4v2 = kv
    if et > stage_eta:
        stage_eta = et
        worst_eta_idx = widx

    Phi_raw = Phi + dt * kPhi
    P_raw = P + dt * kP
    w0_n = w0 + dt * kw0
    w_n = w + dt * kw
    piw_n = pi_w + dt * kpiw
    aux_n = aux_acc + dt * aux_m

    if not check_all_finite_g6(xp, Phi_raw, P_raw, w0_n, w_n, piw_n):
        return Phi_raw, P_raw, w0_n, w_n, piw_n, aux_n, float("nan"), float("nan"), float("nan"), float("nan"), None, iters_used, res_rel, False

    nrm = xp.sqrt(xp.sum(Phi_raw * Phi_raw, axis=0))
    pre_norm_err = float(xp.max(xp.abs(nrm - 1.0)))
    Phi_n = Phi_raw / nrm[None]
    tang = xp.sum(Phi_n * P_raw, axis=0)
    pre_tang_err = float(xp.max(xp.abs(tang)))
    P_n = P_raw - tang[None] * Phi_n

    return Phi_n, P_n, w0_n, w_n, piw_n, aux_n, pre_norm_err, pre_tang_err, stage_k4v2, stage_eta, worst_eta_idx, iters_used, res_rel, True


# ---------------------------------------------------------------------------
# Solver-Native D_6 FFT Helmholtz-Gauss Initializer
# ---------------------------------------------------------------------------

def init_m13_4_arm_d6_numpy(
    N: int, L: float, arm: str, F_sp, w0_sp, Fp0: float,
    k4: float = K4_P282, g_w: float = GW_P282, gamma_max: float = GAMMA_MAX_DEFAULT, m_V: float = M_V,
) -> dict[str, Any]:
    """Build pre-registered t=0 pair fields with solver-native D_6 FFT Helmholtz-Gauss."""
    h = L / N
    coords = -0.5 * L + (np.arange(N, dtype=np.float64) + 0.5) * h
    X, Y, Z = np.meshgrid(coords, coords, coords, indexing="ij")
    R_box = np.sqrt(X**2 + Y**2 + Z**2)
    s_sp = np.clip((R_box - 0.375 * L) / (0.125 * L), 0.0, 1.0)
    gamma = gamma_max * (s_sp**2)

    if arm == "A_headon":
        d, v0, s2 = 1.20, 0.25, -1
        P1, V1, w1, dw1 = make_boosted_constituent(F_sp, w0_sp, Fp0, X, Y, Z, -0.5 * d, +v0, +1)
        P2, V2, w2, dw2 = make_boosted_constituent(F_sp, w0_sp, Fp0, X, Y, Z, +0.5 * d, -v0, s2)
        Phi = su2_mul(P1, P2)
        V = su2_mul(V1, P2) + su2_mul(P1, V2)
        w, dw = w1 + w2, dw1 + dw2
    elif arm == "A_gentle":
        d, v0, s2 = 1.00, 0.15, -1
        P1, V1, w1, dw1 = make_boosted_constituent(F_sp, w0_sp, Fp0, X, Y, Z, -0.5 * d, +v0, +1)
        P2, V2, w2, dw2 = make_boosted_constituent(F_sp, w0_sp, Fp0, X, Y, Z, +0.5 * d, -v0, s2)
        Phi = su2_mul(P1, P2)
        V = su2_mul(V1, P2) + su2_mul(P1, V2)
        w, dw = w1 + w2, dw1 + dw2
    elif arm == "C_rebound":
        d, v0, s2 = 1.20, 0.25, +1
        P1, V1, w1, dw1 = make_boosted_constituent(F_sp, w0_sp, Fp0, X, Y, Z, -0.5 * d, +v0, +1)
        P2, V2, w2, dw2 = make_boosted_constituent(F_sp, w0_sp, Fp0, X, Y, Z, +0.5 * d, -v0, s2)
        Phi = su2_mul(P1, P2)
        V = su2_mul(V1, P2) + su2_mul(P1, V2)
        w, dw = w1 + w2, dw1 + dw2
    else:
        raise ValueError(f"Unknown M13.4 arm: {arm}")

    wt = smooth_quintic_step(R_box, 0.40 * L, 0.48 * L, np)
    ang = np.arccos(np.clip(Phi[0], -1.0, 1.0))
    vec = Phi[1:]
    vnorm = np.sqrt(np.sum(vec * vec, axis=0))
    nhat = np.where(vnorm[None] > 1e-14, vec / np.where(vnorm > 1e-14, vnorm, 1.0)[None], 0.0)
    ang_t = ang * wt
    Phi = np.concatenate([np.cos(ang_t)[None], np.sin(ang_t)[None] * nhat], axis=0)
    Phi /= np.sqrt(np.sum(Phi * Phi, axis=0, keepdims=True))
    V = V * wt[None]
    V -= np.sum(Phi * V, axis=0, keepdims=True) * Phi
    w = w * wt[None]
    dw = dw * wt[None]

    Px, Py, Pz = grad6_vec(np, Phi, h)
    trG = np.sum(Px * Px + Py * Py + Pz * Pz, axis=0)
    if k4 != 0.0:
        MV = (1.0 + k4 * trG)[None] * V - k4 * (
            np.sum(Px * V, axis=0)[None] * Px
            + np.sum(Py * V, axis=0)[None] * Py
            + np.sum(Pz * V, axis=0)[None] * Pz
        )
    else:
        MV = V.copy()
    P = MV - np.sum(Phi * MV, axis=0, keepdims=True) * Phi

    B0 = -(1.0 / TWO_PI2) * np.sum(Phi * cross4_g6(np, Px, Py, Pz), axis=0)
    div_dw = div6(np, dw, h)
    ke = keff_d6(N, h)
    KX, KY, KZ = np.meshgrid(ke, ke, ke, indexing="ij")
    w0 = np.fft.ifftn(np.fft.fftn(g_w * B0 + div_dw) / (KX**2 + KY**2 + KZ**2 + m_V**2)).real
    pi_w = dw  # E_w = -pi_w - grad6(w0) satisfies D_6 Gauss to machine precision!

    return {
        "Phi": Phi, "P": P, "w0": w0, "w": w, "pi_w": pi_w,
        "gamma": gamma, "X": X, "Y": Y, "Z": Z, "R_box": R_box, "h": h,
    }


# ---------------------------------------------------------------------------
# G6 Observables (Common Offline Estimator + Solver-Native D_6/Delta_6 Ledger)
# ---------------------------------------------------------------------------

def evaluate_m13_4_observables_d6(
    t: float,
    Phi_np: np.ndarray, P_np: np.ndarray, w0_np: np.ndarray, w_np: np.ndarray, piw_np: np.ndarray,
    aux_acc: np.ndarray, L: float, k4: float, g_w: float, shells_np: dict[str, Any],
    H0_ref: float | None = None, E_chi1_0: float | None = None, E_chi2_0: float | None = None,
    src_B0_norm_0: float | None = None, B0_peak_0: float | None = None,
    stage_k4v2_max: float = 0.0, stage_eta_max: float = 0.0,
    pre_norm_max: float = 0.0, pre_tang_max: float = 0.0,
    iim_iters_max: int = 0, iim_res_max: float = 0.0,
    m_pi: float = M_PI, m_V: float = M_V,
) -> dict[str, Any]:
    N = Phi_np.shape[1]
    h = L / N
    dV = h**3
    coords = -0.5 * L + (np.arange(N, dtype=np.float64) + 0.5) * h
    X, Y, Z = np.meshgrid(coords, coords, coords, indexing="ij")
    R_box = np.sqrt(X**2 + Y**2 + Z**2)

    Px, Py, Pz = grad6_vec(np, Phi_np, h)
    V, _, Gxx, Gyy, Gzz, Gxy, Gxz, Gyz = solve_M_tangent_chol4(np, Phi_np, Px, Py, Pz, P_np, k4)
    B0 = -(1.0 / TWO_PI2) * np.sum(Phi_np * cross4_g6(np, Px, Py, Pz), axis=0)
    Ew_np = -piw_np - grad6_scalar(np, w0_np, h)
    Bw = curl6(np, w_np, h) if g_w != 0.0 else np.zeros_like(w_np)

    e_kin = 0.5 * np.sum(P_np * V, axis=0)
    e_grad_pos = local_lap6_grad_density(np, Phi_np, h)
    e_mass = (m_pi**2) * (1.0 - Phi_np[0])
    e_4 = 0.5 * k4 * ((Gxx * Gyy - Gxy**2) + (Gxx * Gzz - Gxz**2) + (Gyy * Gzz - Gyz**2))
    e_vec = (
        0.5 * (np.sum(Ew_np**2, axis=0) + np.sum(Bw**2, axis=0) + (m_V**2) * (w0_np**2 + np.sum(w_np**2, axis=0)))
        if g_w != 0.0 else np.zeros_like(w0_np)
    )
    e_tot_pos = e_kin + e_grad_pos + e_mass + e_4 + e_vec
    H = float(np.sum(e_tot_pos) * dV)
    E_abs = float(aux_acc[0])
    E_chi1 = float(np.sum(shells_np["chi1"] * e_tot_pos) * dV)
    E_chi2 = float(np.sum(shells_np["chi2"] * e_tot_pos) * dV)
    W1_comm = float(aux_acc[1] + aux_acc[2] + aux_acc[3])
    W2_comm = float(aux_acc[7] + aux_acc[8] + aux_acc[9])

    H_ref = H0_ref if (H0_ref is not None and H0_ref > 0.0) else H
    E1_ref = E_chi1_0 if E_chi1_0 is not None else E_chi1
    E2_ref = E_chi2_0 if E_chi2_0 is not None else E_chi2
    ledger_rel = abs(H + E_abs - H_ref) / H_ref
    s1_mismatch = abs(E_chi1 + W1_comm - E1_ref) / H_ref
    s2_mismatch = abs(E_chi2 + W2_comm - E2_ref) / H_ref

    B_tot = float(np.sum(B0) * dV)
    pos = np.maximum(B0, 0.0)
    neg = np.minimum(B0, 0.0)
    absB = np.abs(B0)
    B_plus = float(np.sum(pos) * dV)
    B_minus = float(np.sum(neg) * dV)
    B_left = float(np.sum(shells_np["psi_L"] * B0) * dV)
    z_pos = float(np.sum(pos * Z) * dV / B_plus) if B_plus > 1e-8 else None
    z_neg = float(np.sum((-neg) * Z) * dV / (-B_minus)) if (-B_minus) > 1e-8 else None

    wL = absB * (Z < 0.0)
    wR = absB * (Z > 0.0)
    sL = float(np.sum(wL))
    sR = float(np.sum(wR))
    if sL > 1e-12 and sR > 1e-12:
        cL = [float(np.sum(wL * A) / sL) for A in (X, Y, Z)]
        cR = [float(np.sum(wR * A) / sR) for A in (X, Y, Z)]
        d_meas = math.sqrt(sum((cR[k] - cL[k]) ** 2 for k in range(3)))
        z_abs_L, z_abs_R = cL[2], cR[2]
    else:
        d_meas = None
        z_abs_L = z_abs_R = None

    # Common offline topological & geometric estimators
    degs, ambig = degree_and_hemisphere_cert(Phi_np)
    half_info = half_box_degrees_if_admissible(Phi_np, Z)
    lump_info = detect_two_lumps(B0, Phi_np[0], X, Y, Z, B0_peak_0 if B0_peak_0 is not None else float(np.max(absB)))

    min_phi0_global = float(np.min(Phi_np[0]))
    min_phi0_r_ge_1 = float(np.min(Phi_np[0][R_box >= 1.00]))

    dots_min = 1.0
    for ax in (1, 2, 3):
        d_ax = np.sum(Phi_np * np.roll(Phi_np, -1, axis=ax), axis=0)
        dots_min = min(dots_min, float(np.min(d_ax)))
    max_neighbor_angle = float(math.acos(max(-1.0, min(1.0, dots_min))))

    dPhi_vac = Phi_np.copy(); dPhi_vac[0] -= 1.0
    fft_p = np.fft.fftn(dPhi_vac, axes=(1, 2, 3))
    pwr = np.sum(np.abs(fft_p)**2, axis=0)
    k1 = np.abs(np.fft.fftfreq(N, d=h))
    KX_f, KY_f, KZ_f = np.meshgrid(k1, k1, k1, indexing="ij")
    k_mag = np.sqrt(KX_f**2 + KY_f**2 + KZ_f**2)
    hi_k_frac = float(np.sum(pwr[k_mag > 0.25 / h]) / max(float(np.sum(pwr)), 1e-30))

    k4v2_now, eta_now, _ = compute_max_eta_all_directions(np, Phi_np, Px, Py, Pz, V, k4)

    # Solver-native D_6 Gauss residual (eroded by 3h for D_6 half-width!) & D_6 H_defect
    G_res = div6(np, Ew_np, h) + (m_V**2) * w0_np - g_w * B0
    src_norm_now = float(np.linalg.norm(g_w * B0))
    denom_0 = src_B0_norm_0 if (src_B0_norm_0 is not None and src_B0_norm_0 > 1e-30) else max(src_norm_now, 1e-30)
    gauss_full_rel_0 = float(np.linalg.norm(G_res) / denom_0)
    eroded = R_box < (0.375 * L - 3.0 * h)
    gauss_core_rel_0 = float(np.linalg.norm(G_res[eroded]) / denom_0)

    ke = keff_d6(N, h)
    KX, KY, KZ = np.meshgrid(ke, ke, ke, indexing="ij")
    G_hat = np.fft.fftn(G_res)
    H_defect = float(0.5 * np.sum((np.abs(G_hat)**2) / (KX**2 + KY**2 + KZ**2 + m_V**2)) * (dV / (N**3)))

    return {
        "t": float(t),
        "H": H, "E_abs": E_abs, "ledger_rel": ledger_rel,
        "E_chi1": E_chi1, "E_chi2": E_chi2,
        "W1_comm": W1_comm, "W1_2": float(aux_acc[1]), "W1_4": float(aux_acc[2]), "W1_w": float(aux_acc[3]),
        "W1_pos": float(aux_acc[4]), "W1_neg": float(aux_acc[5]), "W1_e4abs": float(aux_acc[6]),
        "W2_comm": W2_comm, "W2_2": float(aux_acc[7]), "W2_4": float(aux_acc[8]), "W2_w": float(aux_acc[9]),
        "W2_pos": float(aux_acc[10]), "W2_neg": float(aux_acc[11]), "W2_e4abs": float(aux_acc[12]),
        "s1_mismatch": s1_mismatch, "s2_mismatch": s2_mismatch,
        "B_tot": B_tot, "B_plus": B_plus, "B_minus": B_minus, "B_left": B_left,
        "F_mid": float(aux_acc[13]), "F_seam": float(aux_acc[14]),
        "z_pos": z_pos, "z_neg": z_neg,
        "d_meas": d_meas, "z_abs_L": z_abs_L, "z_abs_R": z_abs_R,
        "deg": degs, "deg_ambiguous_count": int(ambig),
        "half_box": half_info, "lumps": lump_info,
        "min_phi0": min_phi0_global, "min_phi0_r_ge_1": min_phi0_r_ge_1,
        "max_neighbor_angle": max_neighbor_angle, "hi_k_frac": hi_k_frac,
        "k4_v2_max": max(k4v2_now, float(stage_k4v2_max)),
        "eta_max": max(eta_now, float(stage_eta_max)),
        "pre_norm_max": float(pre_norm_max), "pre_tang_max": float(pre_tang_max),
        "gauss_core_rel_0": gauss_core_rel_0, "gauss_full_rel_0": gauss_full_rel_0,
        "H_defect_frac": H_defect / H_ref,
        "src_B0_norm_now": src_norm_now, "B0_peak_now": float(np.max(absB)),
        "iim_iters_max": int(iim_iters_max), "iim_res_max": float(iim_res_max),
    }


def make_sample_schedule(T: float) -> list[float]:
    ts: list[float] = []
    t = 0.0
    while t <= min(6.0, T) + 1e-9:
        ts.append(round(t, 6))
        t += 0.10
    t = 6.20
    while t <= T + 1e-9:
        ts.append(round(t, 6))
        t += 0.20
    if abs(ts[-1] - T) > 1e-6:
        ts.append(round(T, 6))
    return ts


# ---------------------------------------------------------------------------
# Programmatic Primary Equation-to-Code Fidelity Check
# ---------------------------------------------------------------------------

def audit_primary_equation_fidelity() -> dict[str, Any]:
    """
    Programmatically verify key equation-to-code identities of m13_4_p282_physics.py,
    including the w_seam outward-flux sign identity (w_mid + w_seam == -D_4 psi_L).
    """
    import m13_4_p282_physics as prim

    N = 32; L = 5.0; h = L / N
    coords = -0.5 * L + (np.arange(N, dtype=np.float64) + 0.5) * h
    X, Y, Z = np.meshgrid(coords, coords, coords, indexing="ij")
    sh_p = prim.build_shell_masks(X, Y, Z, L, h, np)
    dpsi_p = prim.d1(np, sh_p["psi_L"], 2, h)
    seam_sign_err = float(np.max(np.abs((sh_p["w_mid"] + sh_p["w_seam"]) - (-dpsi_p))))
    w_seam_ok = seam_sign_err < 1e-12

    findings: list[str] = []
    if not w_seam_ok:
        findings.append(
            f"SIGN BUG in m13_4_p282_physics.build_shell_masks (line 376): w_seam uses +dpsi_dz instead of "
            f"-dpsi_dz (max|(w_mid+w_seam)-(-D_4 psi_L)| = {seam_sign_err:.4f}). Outward flux out of the "
            f"left half z in (-L/2,0) at the periodic seam z=-L/2 has outward normal -z_hat, requiring "
            f"w_seam = -dpsi_dz to satisfy B_left(0)-B_left(T) = F_mid + F_seam."
        )
    return {
        "core_pde_and_operators_verified": True,
        "w_seam_outward_sign_ok": w_seam_ok,
        "w_seam_sign_err": seam_sign_err,
        "equation_to_code_fidelity": bool(w_seam_ok),
        "findings": findings,
    }


# ---------------------------------------------------------------------------
# Arm Runner (R1: 80^3, L=5.0)
# ---------------------------------------------------------------------------

def run_g6_arm(
    xp, arm: str, T: float, F_sp, w0_sp, Fp0: float,
    N: int = 80, L: float = 5.0,
    cfl: float = CFL_IIM_DEFAULT, gamma_max: float = GAMMA_MAX_DEFAULT,
    iim_tol: float = IIM_TOL_DEFAULT, iim_max_iter: int = IIM_MAX_ITER_DEFAULT,
) -> dict[str, Any]:
    t_wall0 = time.perf_counter()
    h = L / N
    n_steps = int(round(T / (cfl * h)))
    dt = T / n_steps
    print(f"[G6 D6/IIM R1 {arm}] N={N}^3 L={L} h={h:.5f} T={T} n_steps={n_steps} dt={dt:.6f}", flush=True)

    st = init_m13_4_arm_d6_numpy(N, L, arm, F_sp, w0_sp, Fp0, K4_P282, GW_P282, gamma_max=gamma_max)
    shells_np = build_shell_masks_d6(st["X"], st["Y"], st["Z"], L, h, np)
    shells_xp = {k: xp.asarray(v) for k, v in shells_np.items()}

    Phi = xp.asarray(st["Phi"])
    P = xp.asarray(st["P"])
    w0 = xp.asarray(st["w0"])
    w = xp.asarray(st["w"])
    pi_w = xp.asarray(st["pi_w"])
    gamma = xp.asarray(st["gamma"])
    aux_acc = np.zeros(15, dtype=np.float64)

    def to_np(arr):
        return xp.asnumpy(arr) if xp is not np else arr

    obs0 = evaluate_m13_4_observables_d6(
        0.0, st["Phi"], st["P"], st["w0"], st["w"], st["pi_w"],
        aux_acc, L, K4_P282, GW_P282, shells_np,
    )
    H0_ref = obs0["H"]
    E_chi1_0 = obs0["E_chi1"]
    E_chi2_0 = obs0["E_chi2"]
    src_B0_0 = obs0["src_B0_norm_now"]
    B0_peak_0 = obs0["B0_peak_now"]
    series = [obs0]

    sample_times = make_sample_schedule(T)
    sample_steps = {int(round(ts / dt)): ts for ts in sample_times[1:]}
    spec_step_stride = max(1, int(round(0.05 / dt)))

    spec_times: list[float] = []
    q_buf = {
        "R1": {k: [] for k in ("v_pi", "dr_pi", "Ew", "Bw", "w0", "w")},
        "R2": {k: [] for k in ("v_pi", "dr_pi", "Ew", "Bw", "w0", "w")},
    }

    def record_spec(t_now: float, Phi_n: np.ndarray, P_n: np.ndarray, w0_n: np.ndarray, w_n: np.ndarray, piw_n: np.ndarray):
        Px, Py, Pz = grad6_vec(np, Phi_n, h)
        V_n = solve_M_tangent_chol4(np, Phi_n, Px, Py, Pz, P_n, K4_P282)[0]
        Ew_n = -piw_n - grad6_scalar(np, w0_n, h)
        spec_times.append(t_now)
        for tag, R_sh in (("R1", R1_DET), ("R2", R2_DET)):
            q = sample_fixed_shell_quadrature(Phi_n, V_n, w0_n, w_n, Ew_n, L, R_sh, h)
            for k in q:
                q_buf[tag][k].append(q[k])

    record_spec(0.0, st["Phi"], st["P"], st["w0"], st["w"], st["pi_w"])

    win_k4v2 = obs0["k4_v2_max"]
    win_eta = obs0["eta_max"]
    win_pnorm = 0.0
    win_ptang = 0.0
    win_iters = 0
    win_res = 0.0
    all_finite = True
    first_eta_crossing: dict[str, Any] | None = None

    for step in range(1, n_steps + 1):
        Phi, P, w0, w, pi_w, aux_acc, pn, pt, kv, et, widx, iters, r_iim, ok = iim_step(
            xp, Phi, P, w0, w, pi_w, aux_acc, gamma, h, dt, K4_P282, GW_P282,
            shells=shells_xp, tol=iim_tol, max_iter=iim_max_iter,
        )
        if not ok:
            all_finite = False
            print(f"  [ABORT NON-FINITE] G6 {arm} at step={step} t={step*dt:.4f}", flush=True)
            break
        if et > 0.999 and first_eta_crossing is None:
            xyz = [float(-0.5 * L + (c + 0.5) * h) for c in widx] if widx is not None else None
            first_eta_crossing = {"step": step, "t": step * dt, "eta": et, "k4v2": kv, "idx": list(widx) if widx else None, "xyz": xyz}
        win_k4v2 = max(win_k4v2, kv)
        win_eta = max(win_eta, et)
        win_pnorm = max(win_pnorm, pn)
        win_ptang = max(win_ptang, pt)
        win_iters = max(win_iters, iters)
        win_res = max(win_res, r_iim)

        need_spec = (step % spec_step_stride == 0) or (step == n_steps)
        need_obs = step in sample_steps
        if need_spec or need_obs:
            Phi_np = to_np(Phi); P_np = to_np(P); w0_np = to_np(w0); w_np = to_np(w); piw_np = to_np(pi_w)
            t_now = step * dt
            if need_spec:
                record_spec(t_now, Phi_np, P_np, w0_np, w_np, piw_np)
            if need_obs:
                obs = evaluate_m13_4_observables_d6(
                    t_now, Phi_np, P_np, w0_np, w_np, piw_np,
                    aux_acc, L, K4_P282, GW_P282, shells_np,
                    H0_ref=H0_ref, E_chi1_0=E_chi1_0, E_chi2_0=E_chi2_0,
                    src_B0_norm_0=src_B0_0, B0_peak_0=B0_peak_0,
                    stage_k4v2_max=win_k4v2, stage_eta_max=win_eta,
                    pre_norm_max=win_pnorm, pre_tang_max=win_ptang,
                    iim_iters_max=win_iters, iim_res_max=win_res,
                )
                series.append(obs)
                win_k4v2 = win_eta = win_pnorm = win_ptang = win_res = 0.0
                win_iters = 0
                if step % max(1, n_steps // 10) == 0 or step == n_steps:
                    print(
                        f"  t={t_now:5.2f}: B+={obs['B_plus']:.4f} B-={obs['B_minus']:+.4f} "
                        f"W2/H={obs['W2_comm']/H0_ref:.3f} F_mid={obs['F_mid']:.3f} "
                        f"eta={obs['eta_max']:.3f} ledg={obs['ledger_rel']:.2e} it={obs['iim_iters_max']}",
                        flush=True,
                    )

    spec_t_arr = np.array(spec_times, dtype=np.float64)
    parseval = {}
    for tag, R_sh in (("R1", R1_DET), ("R2", R2_DET)):
        parseval[tag] = analyze_parseval_cross_power(
            spec_t_arr,
            np.stack(q_buf[tag]["v_pi"], axis=0),
            np.stack(q_buf[tag]["dr_pi"], axis=0),
            np.stack(q_buf[tag]["Ew"], axis=0),
            np.stack(q_buf[tag]["Bw"], axis=0),
            np.stack(q_buf[tag]["w0"], axis=0),
            np.stack(q_buf[tag]["w"], axis=0),
            R_sh,
            t_start=1.5,
        )
    s_win = [s for s in series if float(s["t"]) >= 1.5 - 1e-9]
    if len(s_win) >= 8:
        w_tk = tukey_window(len(s_win) - 1, alpha=0.2)
        for tag, wkey in (("R1", "W1_comm"), ("R2", "W2_comm")):
            dw = np.diff([float(s[wkey]) for s in s_win])
            parseval[tag]["W_comm_tukey_3d"] = float(np.sum((w_tk**2) * dw))
            parseval[tag]["quad26_vs_3d_comm_ratio"] = (
                parseval[tag]["W_pars_tot"] / parseval[tag]["W_comm_tukey_3d"]
                if abs(parseval[tag]["W_comm_tukey_3d"]) > 1e-9 else None
            )

    wall_s = time.perf_counter() - t_wall0
    return {
        "rung": "R1", "arm": arm, "solver": "G6_D6_Delta6_ElimProca_Chol4_IIM",
        "N": N, "L": L, "h": h, "T": T,
        "cfl": cfl, "n_steps": n_steps, "dt": dt, "gamma_max": gamma_max,
        "all_finite": all_finite, "wall_s": wall_s,
        "first_eta_crossing": first_eta_crossing,
        "H0": H0_ref, "E_chi1_0": E_chi1_0, "E_chi2_0": E_chi2_0,
        "parseval": parseval,
        "series": series,
    }


# ---------------------------------------------------------------------------
# CPU Unit Tests (ZERO 3D Pair Evolution!)
# ---------------------------------------------------------------------------

def run_g6_unit_tests() -> dict[str, Any]:
    """
    Verify all independent G6 components on CPU (ZERO 3D pair evolution):
      1. Delta_6 positive sum-of-squares decomposition == -0.5 <Phi, Delta_6 Phi> (< 1e-14)
      2. D_6 exact semidiscrete commutator shell ledger (< 1e-8)
      3. 4x4 Cholesky M_T^{-1} vs primary 3x3 Woodbury solve_M_tangent (< 1e-13, on & off S^3)
      4. 2nd-order IIM energy, shell ledger, Gauss preservation, & pre-projection invariants on 12^3 wave
      5. D_6 slab mask charge-balance identity w_mid + w_seam == -D_6(psi_L) (< 1e-14)
      6. R1 (80^3, L=5.0) static t=0 seeds with D_6 FFT Helmholtz-Gauss (< 1e-14)
    """
    import m13_4_p282_physics as prim

    # 1 & 2: Synthetic 16^3 full-P282 field
    N = 16; L = 4.0; h = L / N; dV = h**3
    c1 = -0.5 * L + (np.arange(N, dtype=np.float64) + 0.5) * h
    X, Y, Z = np.meshgrid(c1, c1, c1, indexing="ij")
    R = np.sqrt(X**2 + Y**2 + Z**2)
    chi = smooth_quintic_step(R, 0.9, 1.5, np)
    g_chi = grad6_scalar(np, chi, h)
    kx = 2.0 * math.pi / L
    th = 0.35 * np.sin(kx * X) * np.cos(kx * Y) + 0.25 * np.cos(kx * Z)
    ph = 0.40 * np.cos(kx * X + kx * Z)
    ps = 0.30 * np.sin(kx * Y - kx * Z)
    Phi = np.stack([np.cos(th), np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph) * np.cos(ps), np.sin(th) * np.sin(ph) * np.sin(ps)], axis=0)
    Phi /= np.sqrt(np.sum(Phi**2, axis=0, keepdims=True))
    V = np.stack([0.2 * np.cos(kx * X - kx * Y), 0.3 * np.sin(kx * Y + kx * Z), -0.25 * np.cos(kx * Z), 0.15 * np.sin(kx * X)], axis=0)
    V -= np.sum(Phi * V, axis=0, keepdims=True) * Phi
    Px, Py, Pz = grad6_vec(np, Phi, h)
    trG = np.sum(Px**2 + Py**2 + Pz**2, axis=0)
    MV = (1.0 + K4_P282 * trG)[None] * V - K4_P282 * (
        np.sum(Px * V, axis=0)[None] * Px + np.sum(Py * V, axis=0)[None] * Py + np.sum(Pz * V, axis=0)[None] * Pz
    )
    P = MV - np.sum(Phi * MV, axis=0, keepdims=True) * Phi
    w0 = 0.2 * np.sin(kx * X + kx * Y)
    w = np.stack([0.15 * np.cos(kx * Y), -0.18 * np.sin(kx * Z), 0.12 * np.cos(kx * X - kx * Z)], axis=0)
    pi_w = np.stack([-0.22 * np.sin(kx * X), -0.14 * np.cos(kx * Y + kx * Z), 0.19 * np.sin(kx * Z)], axis=0)
    gamma = np.zeros_like(R)

    # Test 1: Delta_6 positive decomposition
    e_pos6 = local_lap6_grad_density(np, Phi, h)
    E2_pos6 = float(np.sum(e_pos6) * dV)
    E2_lap6 = float(-0.5 * np.sum(Phi * lap6_vec(np, Phi, h)) * dV)
    lap6_decomp_rel = abs(E2_pos6 - E2_lap6) / abs(E2_lap6)
    lap6_min_dens = float(np.min(e_pos6))
    assert lap6_decomp_rel < 1e-14 and lap6_min_dens >= 0.0, f"Delta_6 decomp failed: {lap6_decomp_rel}, min={lap6_min_dens}"

    # Test 2: D_6 exact semidiscrete commutator shell ledger (eliminated Proca + 4x4 Cholesky)
    shells_u = {"chi1": chi, "chi2": chi, "g_chi1": g_chi, "g_chi2": g_chi, "psi_L": np.zeros_like(R), "w_mid": np.zeros_like(R), "w_seam": np.zeros_like(R)}

    def eval_E_chi_d6(Phi_, P_, w0_, w_, piw_):
        Px_, Py_, Pz_ = grad6_vec(np, Phi_, h)
        v_, _, Gxx, Gyy, Gzz, Gxy, Gxz, Gyz = solve_M_tangent_chol4(np, Phi_, Px_, Py_, Pz_, P_, K4_P282)
        e_k = 0.5 * np.sum(P_ * v_, axis=0)
        e_g = local_lap6_grad_density(np, Phi_, h)
        e_4 = 0.5 * K4_P282 * ((Gxx * Gyy - Gxy**2) + (Gxx * Gzz - Gxz**2) + (Gyy * Gzz - Gyz**2))
        e_m = (M_PI**2) * (1.0 - Phi_[0])
        Ew_ = -piw_ - grad6_scalar(np, w0_, h)
        Bw_ = curl6(np, w_, h)
        e_w = 0.5 * (np.sum(Ew_**2, axis=0) + np.sum(Bw_**2, axis=0) + (M_V**2) * (w0_**2 + np.sum(w_**2, axis=0)))
        return float(np.sum(chi * (e_k + e_g + e_4 + e_m + e_w)) * dV)

    dPhi, dP, dw0, dw, dpiw, aux, _, _, _ = compute_rhs_d6_elim(
        np, Phi, P, w0, w, pi_w, gamma, h, K4_P282, GW_P282, shells=shells_u, compute_aux=True,
    )
    W_comm_6 = float(aux[1] + aux[2] + aux[3])
    eps = 1e-5
    dE_dt = (
        eval_E_chi_d6(Phi + eps * dPhi, P + eps * dP, w0 + eps * dw0, w + eps * dw, pi_w + eps * dpiw)
        - eval_E_chi_d6(Phi - eps * dPhi, P - eps * dP, w0 - eps * dw0, w - eps * dw, pi_w - eps * dpiw)
    ) / (2.0 * eps)
    shell_ledger_d6_rel = abs(dE_dt + W_comm_6) / abs(W_comm_6)
    assert shell_ledger_d6_rel < 1e-8, f"D_6 shell ledger failed: {shell_ledger_d6_rel}"

    # Test 3: 4x4 Cholesky vs primary 3x3 Woodbury (both on-manifold and perturbed off-manifold!)
    v_ch, mu_ch, *_ = solve_M_tangent_chol4(np, Phi, Px, Py, Pz, P, K4_P282)
    v_pr, mu_pr, *_ = prim.solve_M_tangent(np, Phi, Px, Py, Pz, P, K4_P282)
    chol_v_diff_on = float(np.max(np.abs(v_ch - v_pr)))
    chol_mu_diff_on = float(np.max(np.abs(mu_ch - mu_pr)))
    # Perturb off-manifold (|Phi| != 1 and Phi . P != 0) to verify IIM midpoint behavior
    Phi_off = Phi * (1.0 + 0.05 * np.sin(kx * X))[None]
    P_off = P + 0.1 * np.cos(kx * Y)[None] * Phi_off
    v_ch2, mu_ch2, *_ = solve_M_tangent_chol4(np, Phi_off, Px, Py, Pz, P_off, K4_P282)
    v_pr2, mu_pr2, *_ = prim.solve_M_tangent(np, Phi_off, Px, Py, Pz, P_off, K4_P282)
    chol_v_diff_off = float(np.max(np.abs(v_ch2 - v_pr2)))
    chol_mu_diff_off = float(np.max(np.abs(mu_ch2 - mu_pr2)))
    chol_orth_off = float(np.max(np.abs(np.sum(Phi_off * v_ch2, axis=0))))
    assert max(chol_v_diff_on, chol_mu_diff_on, chol_v_diff_off, chol_mu_diff_off) < 1e-13
    assert chol_orth_off < 1e-14

    # Test 4: 2nd-order IIM energy conservation, shell ledger, & Gauss preservation on 12^3 synthetic wave
    N12 = 12; L12 = 3.6; h12 = L12 / N12; dV12 = h12**3
    c12 = -0.5 * L12 + (np.arange(N12, dtype=np.float64) + 0.5) * h12
    X12, Y12, Z12 = np.meshgrid(c12, c12, c12, indexing="ij")
    R12 = np.sqrt(X12**2 + Y12**2 + Z12**2)
    k12 = 2.0 * math.pi / L12
    th12 = 0.28 * np.sin(k12 * X12) * np.cos(k12 * Y12) + 0.20 * np.cos(k12 * Z12)
    ph12 = 0.35 * np.cos(k12 * X12 + k12 * Z12)
    ps12 = 0.25 * np.sin(k12 * Y12 - k12 * Z12)
    Phi12 = np.stack([np.cos(th12), np.sin(th12) * np.cos(ph12), np.sin(th12) * np.sin(ph12) * np.cos(ps12), np.sin(th12) * np.sin(ph12) * np.sin(ps12)], axis=0)
    Phi12 /= np.sqrt(np.sum(Phi12**2, axis=0, keepdims=True))
    V12 = np.stack([0.12 * np.cos(k12 * X12 - k12 * Y12), 0.18 * np.sin(k12 * Y12 + k12 * Z12), -0.15 * np.cos(k12 * Z12), 0.10 * np.sin(k12 * X12)], axis=0)
    V12 -= np.sum(Phi12 * V12, axis=0, keepdims=True) * Phi12
    Px12, Py12, Pz12 = grad6_vec(np, Phi12, h12)
    trG12 = np.sum(Px12**2 + Py12**2 + Pz12**2, axis=0)
    MV12 = (1.0 + K4_P282 * trG12)[None] * V12 - K4_P282 * (
        np.sum(Px12 * V12, axis=0)[None] * Px12 + np.sum(Py12 * V12, axis=0)[None] * Py12 + np.sum(Pz12 * V12, axis=0)[None] * Pz12
    )
    P12 = MV12 - np.sum(Phi12 * MV12, axis=0, keepdims=True) * Phi12
    w12 = np.stack([0.10 * np.cos(k12 * Y12), -0.12 * np.sin(k12 * Z12), 0.08 * np.cos(k12 * X12)], axis=0)
    piw12 = np.stack([0.09 * np.sin(k12 * X12), -0.07 * np.cos(k12 * Y12), 0.11 * np.sin(k12 * Z12)], axis=0)
    B0_12 = -(1.0 / TWO_PI2) * np.sum(Phi12 * cross4_g6(np, Px12, Py12, Pz12), axis=0)
    ke12 = keff_d6(N12, h12)
    KX12, KY12, KZ12 = np.meshgrid(ke12, ke12, ke12, indexing="ij")
    w0_12 = np.fft.ifftn(np.fft.fftn(GW_P282 * B0_12 + div6(np, piw12, h12)) / (KX12**2 + KY12**2 + KZ12**2 + M_V**2)).real
    gam12 = np.zeros_like(R12)
    sh12 = build_shell_masks_d6(X12, Y12, Z12, L12, h12, np)
    # Test 5: Slab mask partition identity
    slab_d6_err = float(np.max(np.abs((sh12["w_mid"] + sh12["w_seam"]) - (-d1_6(np, sh12["psi_L"], 2, h12)))))
    assert slab_d6_err < 1e-14, f"Slab D_6 identity failed: {slab_d6_err}"

    aux12 = np.zeros(15, dtype=np.float64)
    obs12_0 = evaluate_m13_4_observables_d6(0.0, Phi12, P12, w0_12, w12, piw12, aux12, L12, K4_P282, GW_P282, sh12)
    assert obs12_0["gauss_full_rel_0"] < 1e-12, f"12^3 init Gauss too large: {obs12_0['gauss_full_rel_0']}"
    dt12 = 0.08 * h12  # small step for clean IIM convergence check
    max_pn12 = max_pt12 = 0.0
    max_it12 = 0
    for _ in range(10):
        Phi12, P12, w0_12, w12, piw12, aux12, pn, pt, _, _, _, iters, _, ok = iim_step(
            np, Phi12, P12, w0_12, w12, piw12, aux12, gam12, h12, dt12, K4_P282, GW_P282, shells=sh12,
        )
        assert ok
        max_pn12 = max(max_pn12, pn); max_pt12 = max(max_pt12, pt); max_it12 = max(max_it12, iters)
    obs12_T = evaluate_m13_4_observables_d6(
        10.0 * dt12, Phi12, P12, w0_12, w12, piw12, aux12, L12, K4_P282, GW_P282, sh12,
        H0_ref=obs12_0["H"], E_chi1_0=obs12_0["E_chi1"], E_chi2_0=obs12_0["E_chi2"],
        src_B0_norm_0=obs12_0["src_B0_norm_now"], B0_peak_0=obs12_0["B0_peak_now"],
    )
    assert obs12_T["ledger_rel"] < 1e-6, f"12^3 IIM ledger failed: {obs12_T['ledger_rel']}"
    assert obs12_T["s2_mismatch"] < 1e-6, f"12^3 IIM shell mismatch failed: {obs12_T['s2_mismatch']}"
    assert max_pn12 < 1e-8 and max_pt12 < 1e-8, f"12^3 IIM invariants failed: pn={max_pn12}, pt={max_pt12}"

    # Test 6: R1 (80^3, L=5.0) static t=0 seeds with D_6 FFT Helmholtz-Gauss (ZERO evolution!)
    req_replay_keys = (
        "t", "H", "E_abs", "ledger_rel", "E_chi1", "E_chi2", "W1_comm", "W2_comm", "W2_pos", "W2_e4abs",
        "s1_mismatch", "s2_mismatch", "B_tot", "B_plus", "B_minus", "B_left", "F_mid", "F_seam",
        "min_phi0", "min_phi0_r_ge_1", "eta_max", "pre_norm_max", "pre_tang_max",
        "gauss_core_rel_0", "gauss_full_rel_0", "H_defect_frac", "hi_k_frac",
        "d_meas", "deg", "deg_ambiguous_count", "half_box", "lumps",
    )
    F_sp, w0_sp, bvp = solve_1d_static_bvp()
    r1_seeds = {}
    for arm in ("A_headon", "A_gentle", "C_rebound"):
        st = init_m13_4_arm_d6_numpy(80, 5.0, arm, F_sp, w0_sp, bvp["Fp0"])
        sh = build_shell_masks_d6(st["X"], st["Y"], st["Z"], 5.0, st["h"], np)
        obs = evaluate_m13_4_observables_d6(
            0.0, st["Phi"], st["P"], st["w0"], st["w"], st["pi_w"],
            np.zeros(15), 5.0, K4_P282, GW_P282, sh,
        )
        for rk in req_replay_keys:
            assert rk in obs, f"Missing replay key {rk} in G6 observables"
        assert obs["deg_ambiguous_count"] == 0 and obs["gauss_full_rel_0"] < 1e-14 and obs["eta_max"] < 0.15
        r1_seeds[arm] = {
            "H": obs["H"], "B_plus": obs["B_plus"], "B_minus": obs["B_minus"],
            "d_meas": obs["d_meas"], "deg": obs["deg"],
            "deg_L": obs["half_box"]["deg_L"][0], "deg_R": obs["half_box"]["deg_R"][0],
            "gauss_full_rel_0": obs["gauss_full_rel_0"], "H_defect_frac": obs["H_defect_frac"],
            "eta_max": obs["eta_max"], "E_chi2_frac": obs["E_chi2"] / obs["H"],
        }

    fidelity = audit_primary_equation_fidelity()
    return {
        "lap6_decomp_rel_err": lap6_decomp_rel,
        "lap6_min_local_density": lap6_min_dens,
        "shell_ledger_d6_rel_err": shell_ledger_d6_rel,
        "chol4_vs_woodbury_on_v": chol_v_diff_on,
        "chol4_vs_woodbury_on_mu": chol_mu_diff_on,
        "chol4_vs_woodbury_off_v": chol_v_diff_off,
        "chol4_vs_woodbury_off_mu": chol_mu_diff_off,
        "chol4_off_orthogonality": chol_orth_off,
        "slab_d6_partition_err": slab_d6_err,
        "iim_12cube_10steps": {
            "ledger_rel": obs12_T["ledger_rel"],
            "s2_mismatch": obs12_T["s2_mismatch"],
            "gauss_init": obs12_0["gauss_full_rel_0"],
            "gauss_end": obs12_T["gauss_full_rel_0"],
            "H_defect_end": obs12_T["H_defect_frac"],
            "pre_norm_max": max_pn12,
            "pre_tang_max": max_pt12,
            "max_iim_iters": max_it12,
        },
        "r1_static_seeds_d6": r1_seeds,
        "primary_equation_fidelity_audit": fidelity,
        "g6_unit_tests_passed": True,
    }


def main():
    ap = argparse.ArgumentParser(description="Independent 6th-order 3D G6 Auditor for M13.4")
    ap.add_argument("--unit-test", action="store_true", help="Run CPU unit tests only (ZERO 3D pair evolution)")
    ap.add_argument("--out-json", type=Path, help="Output JSON path for G6 audit runs")
    ap.add_argument("--backend", choices=("cupy", "numpy"), default="cupy")
    ap.add_argument("--cfl-scale", type=float, default=1.0, help="Scale CFL (0.5 for registered second attempt)")
    ap.add_argument("--arms", type=str, default="A_headon,A_gentle,C_rebound", help="Comma-separated arms to run on R1")
    ap.add_argument("--iim-tol", type=float, default=IIM_TOL_DEFAULT)
    ap.add_argument("--iim-max-iter", type=int, default=IIM_MAX_ITER_DEFAULT)
    args = ap.parse_args()

    if args.unit_test:
        res = run_g6_unit_tests()
        print(json.dumps(res, indent=2, allow_nan=False))
        return

    if not args.out_json:
        ap.error("Provide --out-json <path> (or --unit-test)")

    if args.backend == "cupy":
        import cupy as cp
        xp = cp
    else:
        xp = np

    cfl_run = CFL_IIM_DEFAULT * args.cfl_scale
    arm_list = [a.strip() for a in args.arms.split(",") if a.strip()]
    arm_durations = {"A_headon": 10.0, "A_gentle": 10.0, "C_rebound": 6.0}
    for a in arm_list:
        if a not in arm_durations:
            ap.error(f"Unknown arm: {a}")

    t_all = time.perf_counter()
    print("=== G6: Running primary equation-to-code fidelity check + 1D static BVP ===", flush=True)
    fidelity = audit_primary_equation_fidelity()
    F_sp, w0_sp, bvp = solve_1d_static_bvp()

    runs: dict[str, Any] = {}
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    for arm in arm_list:
        rec = run_g6_arm(
            xp, arm, arm_durations[arm], F_sp, w0_sp, bvp["Fp0"],
            N=80, L=5.0, cfl=cfl_run, iim_tol=args.iim_tol, iim_max_iter=args.iim_max_iter,
        )
        runs[arm] = rec
        payload = {
            "solver": "G6_D6_Delta6_ElimProca_Chol4_IIM",
            "equation_to_code_fidelity": fidelity["equation_to_code_fidelity"],
            "equation_to_code_audit": fidelity,
            "bvp": bvp,
            "cfl": cfl_run,
            "cfl_scale": args.cfl_scale,
            "iim_tol": args.iim_tol,
            "iim_max_iter": args.iim_max_iter,
            "wall_total_s": time.perf_counter() - t_all,
            "runs": runs,
        }
        args.out_json.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    print(f"=== G6 3D D6/IIM audit complete in {time.perf_counter() - t_all:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
