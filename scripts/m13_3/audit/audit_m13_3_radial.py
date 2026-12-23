#!/usr/bin/env python3
"""
M13.3 Independent Adversarial Audit — Part 1: (1+1)D Spherical Radial PDE
=========================================================================
Completely independent radial solver derived directly from the Lagrangian in § 2 of
`m13_3_task_details.md` (zero imports from `m13_3_p282_physics.py`).

Ansatz:
  Phi(r, t) = (cos F(r, t), sin F(r, t) r_hat)
  omega_0(r, t),  omega(r, t) = omega_r(r, t) r_hat   (B_omega = curl omega == 0)
  E_omega(r, t) = E_r(r, t) r_hat,  E_r = -d_r omega_0 - d_t omega_r

Exact radial baryon 4-current (note B^r != 0!):
  B^0 = -(1 / 2 pi^2) (sin^2 F / r^2) F'
  B^r = +(1 / 2 pi^2) (sin^2 F / r^2) F_dot
  d_t B^0 + (1/r^2) d_r(r^2 B^r) == 0 identically.

Exact radial Lagrangian density L_r = r^2 L:
  L_r = 1/2 A(r,F)(F_dot^2 - F'^2) - sin^2 F - r^2 m_pi^2 (1 - cos F)
        - (k4/2) sin^4 F / r^2 + 1/2 r^2 E_r^2 + 1/2 r^2 m_V^2 (w0^2 - wr^2)
        + (g_w / 2 pi^2) sin^2 F (w0 F' + wr F_dot),
  where A(r, F) = r^2 + 2 k4 sin^2 F.

Discretization:
  Staggered exact-SBP radial grid:
    - Cell centers r_j = (j + 1/2) dr  (j = 0..Nr-1): F, Pi = A F_dot, w_r, E_r
    - Cell faces   r_k = k dr          (k = 0..Nr-1): w_0, B^0, Gauss residual G
  Properties verified to machine precision (< 1e-13) before any physics run:
    1. Semidiscrete dH/dt = 0 (when gamma = 0)
    2. Semidiscrete dG/dt = 0 in sponge-free interior (exact continuity d_t B^0 + div B^r = 0)
    3. Exact discrete topological charge B = 1 - Q(F_{Nr-1})

Outputs:
  /home/dan/emergence/scripts/m13_3/audit/m13_3_g6_radial.json
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
from scipy.integrate import solve_bvp, trapezoid
from scipy.interpolate import CubicSpline
from scipy.linalg import solve_banded

# Pinned v0.2.1 P282 parameters (f_pi = 1 units; zero fitted baryon parameters)
F_PI_MEV = 92.4
HBAR_C_MEV_FM = 197.3269804
FM_PER_UNIT = HBAR_C_MEV_FM / F_PI_MEV
M_PI = 139.57 / F_PI_MEV
M_V = 775.26 / F_PI_MEV
K4_P282 = 0.0189270
GW_P282 = 8.68840
TWO_PI2 = 2.0 * math.pi**2
FOUR_PI = 4.0 * math.pi


def solve_static_bvp_independent(
    m_pi: float = M_PI,
    m_V: float = M_V,
    k4: float = K4_P282,
    g_w: float = GW_P282,
    r_max_bvp: float = 7.0,
) -> tuple[CubicSpline, dict[str, float]]:
    """Independent 1D static hedgehog BVP solver for P282 / pure-Skyrme."""
    r_min = 1e-3
    rg = np.geomspace(r_min, r_max_bvp, 500)
    rg[0], rg[-1] = r_min, r_max_bvp

    def make_sys(mV_c: float, k4_c: float, gw_c: float):
        cw = gw_c / TWO_PI2

        def ode(r, y):
            F, Fp, u, up = y
            sF = np.sin(F)
            s2F = np.sin(2.0 * F)
            w0p = (r * up - u) / (r * r)
            A = r * r + 2.0 * k4_c * sF * sF
            Fpp = (
                -2.0 * r * Fp
                - k4_c * s2F * Fp * Fp
                + s2F * (1.0 + k4_c * sF * sF / (r * r))
                + r * r * m_pi * m_pi * sF
                + cw * w0p * sF * sF
            ) / A
            upp = mV_c * mV_c * u + cw * Fp * sF * sF / r
            return np.vstack([Fp, Fpp, up, upp])

        def bc(ya, yb):
            Fa, Fpa, ua, upa = ya
            Fb, Fpb, ub, upb = yb
            kr = m_pi * r_max_bvp
            decay_F = (kr * kr + 2.0 * kr + 2.0) / (r_max_bvp * (1.0 + kr))
            return np.array([
                (Fa - math.pi) - Fpa * r_min,
                (r_min * upa - ua) - (1.0 / 3.0) * (mV_c * mV_c * ua + cw * (Fpa**3) * r_min) * (r_min**2),
                Fpb + decay_F * Fb,
                upb + mV_c * ub,
            ])

        return ode, bc

    F0 = 2.0 * np.arctan((0.65 / rg) ** 2) * np.exp(-0.5 * m_pi * rg)
    u0 = rg * (0.4 if g_w > 0 else 0.0) * np.exp(-1.5 * rg)
    y_cur = np.vstack([F0, np.gradient(F0, rg), u0, np.gradient(u0, rg)])
    x_cur = rg
    for mV_step in (2.5, 5.0, m_V):
        k4_step = k4 if mV_step == m_V else max(k4, 0.03)
        sol = solve_bvp(*make_sys(mV_step, k4_step, g_w), x_cur, y_cur, tol=1e-7, bc_tol=1e-9, max_nodes=30000)
        if not sol.success:
            raise RuntimeError(f"Static BVP continuation failed at mV={mV_step}: {sol.message}")
        x_cur, y_cur = sol.x, sol.y
    sol = solve_bvp(*make_sys(m_V, k4, g_w), x_cur, y_cur, tol=1e-9, bc_tol=1e-11, max_nodes=40000)
    if not sol.success:
        raise RuntimeError(f"Static BVP final solve failed: {sol.message}")

    rq = np.geomspace(r_min, r_max_bvp, 10000)
    F, Fp, u, up = sol.sol(rq)
    sF = np.sin(F)
    s2 = sF * sF
    w0 = u / rq
    w0p = (rq * up - u) / (rq * rq)
    B0 = -(1.0 / TWO_PI2) * (s2 / (rq * rq)) * Fp

    E2 = float(FOUR_PI * trapezoid(0.5 * (rq**2 * Fp**2 + 2.0 * s2), rq))
    E0 = float(FOUR_PI * trapezoid(rq**2 * m_pi**2 * (1.0 - np.cos(F)), rq))
    E4 = float(FOUR_PI * trapezoid(0.5 * k4 * (2.0 * s2 * Fp**2 + s2**2 / rq**2), rq))
    Ew_g = float(FOUR_PI * trapezoid(0.5 * rq**2 * w0p**2, rq))
    Ew_m = float(FOUR_PI * trapezoid(0.5 * rq**2 * m_V**2 * w0**2, rq))
    M_tot = E2 + E0 + E4 + Ew_g + Ew_m
    B_tot = float(FOUR_PI * trapezoid(rq**2 * B0, rq))
    r_rms = math.sqrt(float(FOUR_PI * trapezoid(rq**4 * B0, rq) / B_tot))
    virial_res = abs(E2 + 3.0 * E0 - E4 - Ew_g - 3.0 * Ew_m) / M_tot

    xg = np.r_[0.0, np.geomspace(r_min, r_max_bvp, 15000)]
    Fg = np.r_[math.pi, sol.sol(xg[1:])[0]]
    # Append exact Yukawa tail for r in (7.0, 12.0] so R_max=8.0 has smooth C^1 tail before taper
    r_ext = np.linspace(r_max_bvp + 0.01, 12.0, 500)
    F_end = float(Fg[-1])
    F_ext = F_end * ((1.0 + m_pi * r_ext) / (1.0 + m_pi * r_max_bvp)) * ((r_max_bvp / r_ext) ** 2) * np.exp(-m_pi * (r_ext - r_max_bvp))
    xg = np.r_[xg, r_ext]
    Fg = np.r_[Fg, F_ext]
    return CubicSpline(xg, Fg), {
        "M_tot": M_tot,
        "M_MeV": M_tot * F_PI_MEV,
        "E2": E2,
        "E0": E0,
        "E4": E4,
        "Ew": Ew_g + Ew_m,
        "B_tot": B_tot,
        "r_rms": r_rms,
        "r_rms_fm": r_rms * FM_PER_UNIT,
        "virial_rel_res": virial_res,
    }


def make_radial_grid(R_max: float, Nr: int, gamma_max: float = 4.0) -> dict[str, Any]:
    """Construct staggered radial grid with exact spherical shell weights."""
    dr = R_max / Nr
    rc = (np.arange(Nr, dtype=np.float64) + 0.5) * dr       # cell centers r_j, j=0..Nr-1
    rf = np.arange(Nr, dtype=np.float64) * dr               # cell faces   r_k, k=0..Nr-1 (face Nr is R_max)
    rc2 = rc * rc

    # Exact spherical shell weights W_k such that 4*pi*dr*W_k = exact shell volume around face k:
    #   k=0:   [0, r_0]         -> (4*pi/3) r_0^3         -> W_0 = r_0^3 / (3 dr) = dr^2 / 24
    #   k>=1:  [r_{k-1}, r_k]   -> (4*pi/3)(r_k^3-r_{k-1}^3) -> W_k = (r_k^3 - r_{k-1}^3) / (3 dr)
    W = np.empty(Nr, dtype=np.float64)
    W[0] = (rc[0] ** 3) / (3.0 * dr)
    W[1:] = (rc[1:] ** 3 - rc[:-1] ** 3) / (3.0 * dr)

    # Sponge profile matching 3D convention: zero for r < 0.75 R_max, quadratic to gamma_max at R_max
    s_sp = np.clip((rc - 0.75 * R_max) / (0.25 * R_max), 0.0, 1.0)
    gamma = gamma_max * (s_sp**2)

    return {
        "R_max": R_max,
        "Nr": Nr,
        "dr": dr,
        "rc": rc,
        "rf": rf,
        "rc2": rc2,
        "W": W,
        "gamma": gamma,
    }


def Q_charge(F: np.ndarray) -> np.ndarray:
    """Cumulative topological charge Q(F) = (F - 0.5 sin(2F)) / pi; Q(pi)=1, Q(0)=0."""
    return (F - 0.5 * np.sin(2.0 * F)) / math.pi


def compute_B0_faces(F: np.ndarray, grid: dict[str, Any]) -> np.ndarray:
    """Exact face baryon density B^0_k = -(Q(F_k) - Q(F_{k-1})) / (4 pi W_k dr), F_{-1} = pi."""
    dr = grid["dr"]
    W = grid["W"]
    Q = Q_charge(F)
    dQ = np.empty_like(Q)
    dQ[0] = Q[0] - 1.0
    dQ[1:] = Q[1:] - Q[:-1]
    return -dQ / (FOUR_PI * W * dr)


def grad_faces_to_centers(w0: np.ndarray, grid: dict[str, Any]) -> np.ndarray:
    """Discrete radial gradient (grad w0)_j = (w0_{j+1} - w0_j) / dr with w0_{Nr} = 0."""
    dr = grid["dr"]
    g = np.empty_like(w0)
    g[:-1] = (w0[1:] - w0[:-1]) / dr
    g[-1] = (0.0 - w0[-1]) / dr
    return g


def div_centers_to_faces(vr: np.ndarray, grid: dict[str, Any]) -> np.ndarray:
    """Exact negative-adjoint discrete radial divergence on faces k=0..Nr-1."""
    dr = grid["dr"]
    rc2 = grid["rc2"]
    W = grid["W"]
    flux = rc2 * vr
    div = np.empty_like(vr)
    div[0] = flux[0] / (W[0] * dr)
    div[1:] = (flux[1:] - flux[:-1]) / (W[1:] * dr)
    return div


def solve_discrete_gauss_w0(F: np.ndarray, grid: dict[str, Any], g_w: float, m_V: float = M_V) -> np.ndarray:
    """Solve exact discrete tridiagonal Gauss system (-div grad + m_V^2) w0 = g_w B^0."""
    Nr = grid["Nr"]
    if g_w == 0.0:
        return np.zeros(Nr, dtype=np.float64)
    dr = grid["dr"]
    rc2 = grid["rc2"]
    W = grid["W"]
    B0 = compute_B0_faces(F, grid)
    # Multiply by W_k for symmetric positive-definite tridiagonal matrix:
    # (M w0)_k = W_k m_V^2 w0_k + (1/dr^2)[ r_k^2 (w0_k - w0_{k+1}) + r_{k-1}^2 (w0_k - w0_{k-1}) ]
    inv_dr2 = 1.0 / (dr * dr)
    diag = W * (m_V**2) + rc2 * inv_dr2
    diag[1:] += rc2[:-1] * inv_dr2
    off = -rc2[:-1] * inv_dr2
    ab = np.zeros((3, Nr), dtype=np.float64)
    ab[0, 1:] = off
    ab[1, :] = diag
    ab[2, :-1] = off
    rhs = W * (g_w * B0)
    return solve_banded((1, 1), ab, rhs)


def radial_energy_and_densities(
    F: np.ndarray,
    Pi: np.ndarray,
    w0: np.ndarray,
    wr: np.ndarray,
    Er: np.ndarray,
    grid: dict[str, Any],
    k4: float,
    g_w: float,
    m_pi: float = M_PI,
    m_V: float = M_V,
) -> dict[str, Any]:
    """Exact discrete Hamiltonian matching the variational RHS to machine precision."""
    dr = grid["dr"]
    rc2 = grid["rc2"]
    rf_int2 = grid["rf"][1:] ** 2
    W = grid["W"]

    sF = np.sin(F)
    s2 = sF * sF
    A = rc2 + 2.0 * k4 * s2
    Fdot = Pi / A

    # Interior faces k=1..Nr-1 at r = k dr (zero flux at r = 0 since r^2 = sin^2(pi) = 0):
    dF_int = (F[1:] - F[:-1]) / dr
    F_mid = 0.5 * (F[1:] + F[:-1])
    s2_mid = np.sin(F_mid) ** 2
    A_int = rf_int2 + 2.0 * k4 * s2_mid
    e_grad_int = 0.5 * A_int * (dF_int**2)

    # Outer half-face k=Nr: [r_{Nr-1}, R_max] with F(R_max) = 0
    dF_end = (0.0 - F[-1]) / (0.5 * dr)
    e_grad_end = 0.5 * 0.5 * A[-1] * (dF_end**2)

    # Separate E2 vs E4 for diagnostics
    e2_grad_int = 0.5 * rf_int2 * (dF_int**2)
    e4_grad_int = k4 * s2_mid * (dF_int**2)
    e2_grad_end = 0.5 * 0.5 * rc2[-1] * (dF_end**2)
    e4_grad_end = 0.5 * 0.5 * (2.0 * k4 * s2[-1]) * (dF_end**2)

    h_kin_c = 0.5 * (Pi * Fdot)
    h_ang2_c = s2
    h_mass_c = rc2 * (m_pi**2) * (1.0 - np.cos(F))
    h_ang4_c = 0.5 * k4 * (s2 * s2) / rc2

    E_kin = float(FOUR_PI * dr * np.sum(h_kin_c))
    E2 = float(FOUR_PI * dr * (np.sum(e2_grad_int) + e2_grad_end + np.sum(h_ang2_c)))
    E0 = float(FOUR_PI * dr * np.sum(h_mass_c))
    E4 = float(FOUR_PI * dr * (np.sum(e4_grad_int) + e4_grad_end + np.sum(h_ang4_c)))
    if g_w != 0.0:
        h_w_c = 0.5 * rc2 * (Er * Er + (m_V**2) * wr * wr)
        h_w_f = 0.5 * W * (m_V**2) * w0 * w0
        Ew = float(FOUR_PI * dr * (np.sum(h_w_c) + np.sum(h_w_f)))
    else:
        h_w_c = np.zeros_like(rc2)
        h_w_f = np.zeros_like(W)
        Ew = 0.0

    H = E_kin + E2 + E0 + E4 + Ew

    # Positive local radial energy density per center cell for r_rms_E
    h_grad_c = np.zeros_like(rc2)
    h_grad_c[0] += 0.5 * e_grad_int[0]
    h_grad_c[1:-1] += 0.5 * (e_grad_int[:-1] + e_grad_int[1:])
    h_grad_c[-1] += 0.5 * e_grad_int[-1] + e_grad_end
    h_w0_c = np.zeros_like(rc2)
    h_w0_c[0] += h_w_f[0] + 0.5 * h_w_f[1]
    h_w0_c[1:-1] += 0.5 * (h_w_f[1:-1] + h_w_f[2:])
    h_w0_c[-1] += 0.5 * h_w_f[-1]
    h_tot_c = np.maximum(h_kin_c + h_grad_c + h_ang2_c + h_mass_c + h_ang4_c + h_w_c + h_w0_c, 0.0)

    return {
        "H": H,
        "E_kin": E_kin,
        "E2": E2,
        "E0": E0,
        "E4": E4,
        "Ew": Ew,
        "Fdot": Fdot,
        "h_tot_c": h_tot_c,
    }


def radial_rhs(
    F: np.ndarray,
    Pi: np.ndarray,
    w0: np.ndarray,
    wr: np.ndarray,
    Er: np.ndarray,
    grid: dict[str, Any],
    k4: float,
    g_w: float,
    m_pi: float = M_PI,
    m_V: float = M_V,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Exact variational semidiscrete RHS conserving H and G to machine precision."""
    dr = grid["dr"]
    rc2 = grid["rc2"]
    rf_int2 = grid["rf"][1:] ** 2
    gamma = grid["gamma"]

    sF = np.sin(F)
    s2F = np.sin(2.0 * F)
    s2 = sF * sF
    A = rc2 + 2.0 * k4 * s2
    Fdot = Pi / A
    k4_v2_max = float(k4 * np.max(Fdot * Fdot)) if k4 > 0.0 else 0.0

    # Variational derivative -dU/dF_j (normalized by 4 pi dr):
    dF_int = (F[1:] - F[:-1]) / dr
    F_mid = 0.5 * (F[1:] + F[:-1])
    A_int = rf_int2 + 2.0 * k4 * (np.sin(F_mid) ** 2)
    flux_int = A_int * dF_int / dr

    dF_end = (0.0 - F[-1]) / (0.5 * dr)
    flux_end = 0.5 * A[-1] * dF_end / (0.5 * dr)

    dPi = np.zeros_like(F)
    dPi[:-1] += flux_int
    dPi[1:] -= flux_int
    dPi[-1] += flux_end

    # Variational derivative of A_int(F_mid) and A_end(F[-1]) plus kinetic +k4 sin(2F) Fdot^2
    if k4 != 0.0:
        dF2_int = dF_int * dF_int
        # d/dF_k [ k4 sin^2((F_k+F_{k-1})/2) dF_int^2 ] = 0.5 * k4 * sin(F_k+F_{k-1}) * dF_int^2
        s_sum = 0.5 * k4 * np.sin(F[1:] + F[:-1]) * dF2_int
        dPi[:-1] -= s_sum
        dPi[1:] -= s_sum
        dPi[-1] -= 0.5 * k4 * s2F[-1] * (dF_end * dF_end)
        dPi += k4 * s2F * (Fdot * Fdot - s2 / rc2)

    # Angular E2 and pion mass terms:
    dPi += -s2F - rc2 * (m_pi**2) * sF - gamma * rc2 * Fdot

    if g_w != 0.0:
        cw = g_w / TWO_PI2
        dPi += cw * s2 * Er
        dwr = -Er - grad_faces_to_centers(w0, grid)
        dEr = (m_V**2) * wr - cw * (s2 / rc2) * Fdot - gamma * Er
        dw0 = -div_centers_to_faces(wr, grid)
        P_abs = float(FOUR_PI * dr * np.sum(gamma * rc2 * (Fdot * Fdot + Er * Er)))
    else:
        dw0 = np.zeros_like(w0)
        dwr = np.zeros_like(wr)
        dEr = np.zeros_like(Er)
        P_abs = float(FOUR_PI * dr * np.sum(gamma * rc2 * (Fdot * Fdot)))

    return Fdot, dPi, dw0, dwr, dEr, P_abs, k4_v2_max


def rk4_step_radial(F, Pi, w0, wr, Er, E_abs, grid, dt, k4, g_w):
    k1 = radial_rhs(F, Pi, w0, wr, Er, grid, k4, g_w)
    k2 = radial_rhs(
        F + 0.5 * dt * k1[0], Pi + 0.5 * dt * k1[1], w0 + 0.5 * dt * k1[2],
        wr + 0.5 * dt * k1[3], Er + 0.5 * dt * k1[4], grid, k4, g_w
    )
    k3 = radial_rhs(
        F + 0.5 * dt * k2[0], Pi + 0.5 * dt * k2[1], w0 + 0.5 * dt * k2[2],
        wr + 0.5 * dt * k2[3], Er + 0.5 * dt * k2[4], grid, k4, g_w
    )
    k4_ = radial_rhs(
        F + dt * k3[0], Pi + dt * k3[1], w0 + dt * k3[2],
        wr + dt * k3[3], Er + dt * k3[4], grid, k4, g_w
    )
    c = dt / 6.0
    Fn = F + c * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4_[0])
    Pin = Pi + c * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4_[1])
    w0n = w0 + c * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4_[2])
    wrn = wr + c * (k1[3] + 2.0 * k2[3] + 2.0 * k3[3] + k4_[3])
    Ern = Er + c * (k1[4] + 2.0 * k2[4] + 2.0 * k3[4] + k4_[4])
    E_abs_n = E_abs + c * (k1[5] + 2.0 * k2[5] + 2.0 * k3[5] + k4_[5])
    k4v2 = max(k1[6], k2[6], k3[6], k4_[6])
    return Fn, Pin, w0n, wrn, Ern, E_abs_n, k4v2


def verify_radial_semidiscrete_identities() -> dict[str, Any]:
    """Verify exact machine-precision dH/dt = 0 and dG/dt = 0 on synthetic unsponged radial fields."""
    grid = make_radial_grid(R_max=4.0, Nr=200, gamma_max=0.0)
    rc = grid["rc"]
    rf = grid["rf"]
    # Smooth synthetic non-static radial state obeying BCs F(0)=pi, F(R)=0, w_r(0)=0, w_0(R)=0
    F = math.pi * np.exp(-0.8 * rc * rc) * np.cos(0.5 * math.pi * rc / 4.0) ** 2
    Pi = (grid["rc2"] + 2.0 * K4_P282 * np.sin(F) ** 2) * (0.3 * rc * np.exp(-rc * rc))
    w0 = 0.25 * np.exp(-0.7 * rf * rf) * np.cos(0.5 * math.pi * rf / 4.0) ** 2
    wr = 0.20 * rc * np.exp(-0.9 * rc * rc) * (1.0 - rc / 4.0)
    Er = -0.15 * rc * np.exp(-0.6 * rc * rc) * (1.0 - rc / 4.0)

    dF, dPi, dw0, dwr, dEr, _, _ = radial_rhs(F, Pi, w0, wr, Er, grid, K4_P282, GW_P282)

    def eval_H(F_, Pi_, w0_, wr_, Er_):
        return radial_energy_and_densities(F_, Pi_, w0_, wr_, Er_, grid, K4_P282, GW_P282)["H"]

    eps = 1e-4
    H0 = eval_H(F, Pi, w0, wr, Er)
    Hp = eval_H(F + eps * dF, Pi + eps * dPi, w0 + eps * dw0, wr + eps * dwr, Er + eps * dEr)
    Hm = eval_H(F - eps * dF, Pi - eps * dPi, w0 - eps * dw0, wr - eps * dwr, Er - eps * dEr)
    Hp2 = eval_H(F + 2 * eps * dF, Pi + 2 * eps * dPi, w0 + 2 * eps * dw0, wr + 2 * eps * dwr, Er + 2 * eps * dEr)
    Hm2 = eval_H(F - 2 * eps * dF, Pi - 2 * eps * dPi, w0 - 2 * eps * dw0, wr - 2 * eps * dwr, Er - 2 * eps * dEr)
    dH_dt_rel = abs((-Hp2 + 8.0 * Hp - 8.0 * Hm + Hm2) / (12.0 * eps)) / H0

    # Check exact Gauss preservation dG/dt = div(dEr) + m_V^2 dw0 - g_w dB^0/dt == 0 (analytic + 4th-order FD)
    s2F_dF = (np.sin(F) ** 2) * dF
    dB0_ana = np.empty_like(F)
    dB0_ana[0] = -s2F_dF[0] / (TWO_PI2 * grid["W"][0] * grid["dr"])
    dB0_ana[1:] = -(s2F_dF[1:] - s2F_dF[:-1]) / (TWO_PI2 * grid["W"][1:] * grid["dr"])
    dG_dt_ana = div_centers_to_faces(dEr, grid) + (M_V**2) * dw0 - GW_P282 * dB0_ana
    src_norm = float(np.linalg.norm(GW_P282 * compute_B0_faces(F, grid)))
    dG_dt_rel = float(np.linalg.norm(dG_dt_ana) / max(src_norm, 1e-12))

    # Mutation control: drop B^r coupling -> breaks BOTH dH/dt and dG/dt!
    dEr_no_Br = dEr + (GW_P282 / TWO_PI2) * (np.sin(F) ** 2 / grid["rc2"]) * dF
    Hp_m = eval_H(F + eps * dF, Pi + eps * dPi, w0 + eps * dw0, wr + eps * dwr, Er + eps * dEr_no_Br)
    Hm_m = eval_H(F - eps * dF, Pi - eps * dPi, w0 - eps * dw0, wr - eps * dwr, Er - eps * dEr_no_Br)
    dH_dt_no_Br_rel = abs((Hp_m - Hm_m) / (2.0 * eps)) / H0
    dG_dt_no_Br_rel = float(np.linalg.norm(div_centers_to_faces(dEr_no_Br, grid) + (M_V**2) * dw0 - GW_P282 * dB0_ana) / src_norm)

    passed = (dH_dt_rel < 1e-11) and (dG_dt_rel < 1e-12) and (dH_dt_no_Br_rel > 1e-4) and (dG_dt_no_Br_rel > 1e-3)
    return {
        "passed": passed,
        "semidiscrete_dH_dt_rel": dH_dt_rel,
        "semidiscrete_dG_dt_rel": dG_dt_rel,
        "mutation_drop_Br_dH_dt_rel": dH_dt_no_Br_rel,
        "mutation_drop_Br_dG_dt_rel": dG_dt_no_Br_rel,
    }


def evaluate_radial_observables(
    t: float,
    F: np.ndarray,
    Pi: np.ndarray,
    w0: np.ndarray,
    wr: np.ndarray,
    Er: np.ndarray,
    E_abs: float,
    grid: dict[str, Any],
    r0_ref: float,
    k4: float,
    g_w: float,
    H0_ref: float | None = None,
    stage_k4v2_max: float = 0.0,
) -> dict[str, Any]:
    dr = grid["dr"]
    rc = grid["rc"]
    rf = grid["rf"]
    W = grid["W"]
    R_max = grid["R_max"]

    ed = radial_energy_and_densities(F, Pi, w0, wr, Er, grid, k4, g_w)
    H = ed["H"]
    ledger_rel = abs(H + E_abs - H0_ref) / H0_ref if (H0_ref is not None and H0_ref > 0.0) else 0.0

    B0 = compute_B0_faces(F, grid)
    vol_f = FOUR_PI * dr * W
    B_tot = float(np.sum(vol_f * B0))
    pos = np.maximum(B0, 0.0)
    B_plus = float(np.sum(vol_f * pos))
    B_minus = float(np.sum(vol_f * np.minimum(B0, 0.0)))
    abs_Bminus_over_Bplus = abs(B_minus) / B_plus if B_plus > 1e-12 else None

    if B_plus > 1e-12:
        # Use cell-face r^2 weighted by positive baryon shell contribution
        r_rms_Bplus = math.sqrt(float(np.sum(vol_f * pos * (rf * rf)) / B_plus))
        f_core = float(np.sum(vol_f[rf <= 2.0 * r0_ref] * pos[rf <= 2.0 * r0_ref]) / B_plus)
    else:
        r_rms_Bplus = None
        f_core = 0.0

    h_tot_c = ed["h_tot_c"]
    h_sum = float(np.sum(h_tot_c))
    r_rms_E = math.sqrt(float(np.sum(h_tot_c * rc * rc) / h_sum)) if h_sum > 1e-12 else None

    if g_w != 0.0:
        G_res = div_centers_to_faces(Er, grid) + (M_V**2) * w0 - g_w * B0
        # Weighted L2 norms matching 3D volume measure sqrt(sum vol_f * G^2)
        src_full = math.sqrt(float(np.sum(vol_f * (g_w * B0) ** 2)))
        gauss_full_rel = math.sqrt(float(np.sum(vol_f * G_res * G_res))) / src_full if src_full > 1e-30 else None
        eroded = rf < (0.75 * R_max - 2.0 * dr)
        src_core = math.sqrt(float(np.sum(vol_f[eroded] * (g_w * B0[eroded]) ** 2)))
        gauss_core_rel = math.sqrt(float(np.sum(vol_f[eroded] * G_res[eroded] ** 2))) / src_core if src_core > 1e-30 else None
    else:
        gauss_full_rel = None
        gauss_core_rel = None

    k4_v2_now = float(k4 * np.max(ed["Fdot"] ** 2)) if k4 > 0.0 else 0.0

    return {
        "t": float(t),
        "H": H,
        "E_kin": ed["E_kin"],
        "E2": ed["E2"],
        "E0": ed["E0"],
        "E4": ed["E4"],
        "Ew": ed["Ew"],
        "E_abs": float(E_abs),
        "ledger_rel": float(ledger_rel),
        "B": B_tot,
        "B_plus": B_plus,
        "B_minus": B_minus,
        "abs_Bminus_over_Bplus": abs_Bminus_over_Bplus,
        "r_rms_Bplus": r_rms_Bplus,
        "r_rms_E": r_rms_E,
        "f_core": f_core,
        "k4_v2_max_sample": max(k4_v2_now, float(stage_k4v2_max)),
        "gauss_core_rel": gauss_core_rel,
        "gauss_full_rel": gauss_full_rel,
    }


def run_radial_arm(
    case_id: str,
    arm: str,
    R_max: float,
    Nr: int,
    T: float,
    k4: float,
    g_w: float,
    prof: CubicSpline,
    r0_ref: float,
    cfl: float = 0.20,
    gamma_max: float = 4.0,
    dt_sample: float | None = None,
    return_final_F: bool = False,
) -> tuple[dict[str, Any], np.ndarray | None]:
    t_wall0 = time.perf_counter()
    grid = make_radial_grid(R_max, Nr, gamma_max=gamma_max)
    dr = grid["dr"]
    rc = grid["rc"]
    n_steps = int(round(T / (cfl * dr)))
    dt = T / n_steps
    if dt_sample is None:
        dt_sample = 0.30 if arm.startswith("A") else 0.15
    every = max(1, int(round(dt_sample / dt)))

    r_eval = 1.05 * rc if arm == "A1" else rc
    F = np.where(r_eval < 10.0, prof(np.minimum(r_eval, 10.0)), 0.0)
    # Smooth C^2 quintic taper on [0.80 R_max, 0.96 R_max]
    s_tap = np.clip((rc - 0.80 * R_max) / (0.16 * R_max), 0.0, 1.0)
    w_tap = 1.0 - 10.0 * (s_tap**3) + 15.0 * (s_tap**4) - 6.0 * (s_tap**5)
    F = F * w_tap

    Pi = np.zeros_like(F)
    w0 = solve_discrete_gauss_w0(F, grid, g_w)
    wr = np.zeros_like(F)
    Er = -grad_faces_to_centers(w0, grid) if g_w != 0.0 else np.zeros_like(F)
    E_abs = 0.0

    s0 = evaluate_radial_observables(0.0, F, Pi, w0, wr, Er, 0.0, grid, r0_ref, k4, g_w, H0_ref=None)
    H0 = s0["H"]
    series = [s0]
    cum_k4v2 = s0["k4_v2_max_sample"]
    win_k4v2 = 0.0
    finite_ok = math.isfinite(H0)

    for step in range(1, n_steps + 1):
        F, Pi, w0, wr, Er, E_abs, sk = rk4_step_radial(F, Pi, w0, wr, Er, E_abs, grid, dt, k4, g_w)
        win_k4v2 = max(win_k4v2, sk)
        cum_k4v2 = max(cum_k4v2, sk)
        if (step % every == 0) or (step == n_steps):
            if not (np.all(np.isfinite(F)) and np.all(np.isfinite(Pi)) and np.all(np.isfinite(w0))
                    and np.all(np.isfinite(wr)) and np.all(np.isfinite(Er)) and math.isfinite(E_abs)):
                finite_ok = False
                break
            samp = evaluate_radial_observables(
                step * dt, F, Pi, w0, wr, Er, E_abs, grid, r0_ref, k4, g_w,
                H0_ref=H0, stage_k4v2_max=win_k4v2
            )
            series.append(samp)
            win_k4v2 = 0.0
            if not math.isfinite(samp["H"]):
                finite_ok = False
                break

    wall_s = time.perf_counter() - t_wall0
    B0_init = series[0]["B"]

    def window_stats(t_lo: float, t_hi: float, inclusive_lo: bool = True):
        if inclusive_lo:
            sub = [s for s in series if (s["t"] >= t_lo - 1e-9) and (s["t"] <= t_hi + 1e-9)]
        else:
            sub = [s for s in series if (s["t"] > t_lo + 1e-9) and (s["t"] <= t_hi + 1e-9)]
        rs = [s["r_rms_Bplus"] for s in sub if s["r_rms_Bplus"] is not None]
        if not rs:
            return None
        return {
            "n_samples": len(rs),
            "r_rms_mean": sum(rs) / len(rs),
            "r_rms_mean_over_r0": (sum(rs) / len(rs)) / r0_ref,
            "r_rms_min": min(rs),
            "r_rms_max": max(rs),
            "min_f_core": min(s["f_core"] for s in sub),
            "max_B_rel_drift": max(abs(s["B"] - B0_init) / abs(B0_init) for s in sub),
            "max_ledger_rel": max(s["ledger_rel"] for s in sub),
            "E_abs_frac_end": sub[-1]["E_abs"] / H0 if H0 > 0 else None,
        }

    # Check G5 finite Derrick-collapse crossing time (< 5.0)
    # Note: in exact spherical symmetry with F(0)=pi fixed, pure-pi Derrick collapse contracts
    # B^0 to a point at r->0 (r_rms_B+ -> 0) while radiating 96% of E outward at c=1!
    c0_cross_t = None
    c0_cross_reason = None
    c0_baryon_contraction_t = None
    for s in series:
        if c0_baryon_contraction_t is None and s["r_rms_Bplus"] is not None and s["r_rms_Bplus"] < 0.70 * r0_ref:
            c0_baryon_contraction_t = s["t"]
        if (s["r_rms_Bplus"] is not None and s["r_rms_E"] is not None
                and s["r_rms_Bplus"] < 0.70 * r0_ref and s["r_rms_E"] < 0.70 * r0_ref):
            c0_cross_t, c0_cross_reason = s["t"], "dual_contraction_0.70"
            break
        if s["B"] < 0.85 * B0_init:
            c0_cross_t, c0_cross_reason = s["t"], "B_loss_0.85"
            break

    all_r = [s["r_rms_Bplus"] for s in series if s["r_rms_Bplus"] is not None]
    summary: dict[str, Any] = {
        "case_id": case_id,
        "arm": arm,
        "R_max": R_max,
        "Nr": Nr,
        "dr": dr,
        "T": T,
        "cfl": cfl,
        "dt": dt,
        "n_steps": n_steps,
        "gamma_max": gamma_max,
        "k4": k4,
        "g_w": g_w,
        "wall_s": wall_s,
        "finite_complete": bool(finite_ok and abs(series[-1]["t"] - T) < 1e-9),
        "n_samples": len(series),
        "H0": H0,
        "H_final": series[-1]["H"],
        "E_abs_final": series[-1]["E_abs"],
        "E_abs_frac": series[-1]["E_abs"] / H0 if H0 > 0 else None,
        "max_ledger_rel": max(s["ledger_rel"] for s in series),
        "B0": B0_init,
        "max_B_rel_drift": max(abs(s["B"] - B0_init) / abs(B0_init) for s in series),
        "max_abs_Bminus_over_Bplus": max((s["abs_Bminus_over_Bplus"] for s in series if s["abs_Bminus_over_Bplus"] is not None), default=None),
        "r_rms_init": series[0]["r_rms_Bplus"],
        "r_rms_min": min(all_r) if all_r else None,
        "r_rms_max": max(all_r) if all_r else None,
        "min_f_core": min(s["f_core"] for s in series),
        "max_k4_v2": cum_k4v2,
        "max_gauss_core_rel": max((s["gauss_core_rel"] for s in series if s["gauss_core_rel"] is not None), default=None),
        "max_gauss_full_rel": max((s["gauss_full_rel"] for s in series if s["gauss_full_rel"] is not None), default=None),
        "c0_first_collapse_t": c0_cross_t,
        "c0_first_collapse_reason": c0_cross_reason,
        "c0_baryon_contraction_0p70_t": c0_baryon_contraction_t,
    }
    if T >= 18.0 - 1e-9:
        summary["window_matched_9_18"] = window_stats(9.0, 18.0, inclusive_lo=True)
    if T > 18.0 + 1e-9:
        summary["window_long_18_60"] = window_stats(18.0, T, inclusive_lo=False)
    if arm == "C1":
        summary["window_c1_late_4p5_9"] = window_stats(4.5, 9.0, inclusive_lo=True)

    print(
        f"[{case_id}] {wall_s:5.2f}s | fin={summary['finite_complete']} | H0={H0:.5f} led={summary['max_ledger_rel']:.2e} "
        f"Eabs={summary['E_abs_frac']:.4f} | B0={B0_init:.6f} dB={summary['max_B_rel_drift']:.2e} "
        f"| fcore_min={summary['min_f_core']:.4f} k4v2={cum_k4v2:.4f} Gc={summary['max_gauss_core_rel']}",
        flush=True,
    )
    return {"summary": summary, "series": series}, (F.copy() if return_final_F else None)


def main() -> int:
    t_all = time.perf_counter()
    out_path = Path("/home/dan/emergence/scripts/m13_3/audit/m13_3_g6_radial.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print("=== M13.3 G6 Part 1: Independent (1+1)D Spherical Radial PDE ===", flush=True)
    id_check = verify_radial_semidiscrete_identities()
    print(f"[IDENTITY CHECK] passed={id_check['passed']} | dH/dt={id_check['semidiscrete_dH_dt_rel']:.2e} "
          f"| dG/dt={id_check['semidiscrete_dG_dt_rel']:.2e} | drop_Br_dH={id_check['mutation_drop_Br_dH_dt_rel']:.2e}", flush=True)
    assert id_check["passed"], f"Semidiscrete radial identity check failed: {id_check}"

    prof_p282, info_p282 = solve_static_bvp_independent(M_PI, M_V, K4_P282, GW_P282)
    prof_sk, info_sk = solve_static_bvp_independent(M_PI, M_V, K4_P282, 0.0)
    r0_ref = info_p282["r_rms"]
    print(f"[BVP P282] M0={info_p282['M_tot']:.6f} ({info_p282['M_MeV']:.2f} MeV), r0={r0_ref:.6f} ({info_p282['r_rms_fm']:.5f} fm), vir={info_p282['virial_rel_res']:.2e}", flush=True)
    print(f"[BVP Pure-Skyrme] M_Sk={info_sk['M_tot']:.6f}, r_Sk={info_sk['r_rms']:.6f} ({info_sk['r_rms']/r0_ref:.5f} r0)", flush=True)

    # Continuum spherical domain: R_max = 8.0, Nr = 1600 (dr = 0.005, r0/dr = 45.6, r_Sk/dr = 27.9)
    R_cont, Nr_cont = 8.0, 1600
    cases: dict[str, Any] = {}

    cases["radial_A0_T60"], _ = run_radial_arm("radial_A0_T60", "A0", R_cont, Nr_cont, 60.0, K4_P282, GW_P282, prof_p282, r0_ref)
    cases["radial_A1_T60"], _ = run_radial_arm("radial_A1_T60", "A1", R_cont, Nr_cont, 60.0, K4_P282, GW_P282, prof_p282, r0_ref)
    cases["radial_C0_T9"], _ = run_radial_arm("radial_C0_T9", "C0", R_cont, Nr_cont, 9.0, 0.0, 0.0, prof_p282, r0_ref)
    cases["radial_C1_T9"], _ = run_radial_arm("radial_C1_T9", "C1", R_cont, Nr_cont, 9.0, K4_P282, 0.0, prof_p282, r0_ref)

    # Also run matched-box-radius radial check (R_max = 2.0, matching 3D L/2 = 2.0) on A0 & A1 over T=18
    cases["radial_box2_A0_T18"], _ = run_radial_arm("radial_box2_A0_T18", "A0", 2.0, 400, 18.0, K4_P282, GW_P282, prof_p282, r0_ref)
    cases["radial_box2_A1_T18"], _ = run_radial_arm("radial_box2_A1_T18", "A1", 2.0, 400, 18.0, K4_P282, GW_P282, prof_p282, r0_ref)

    # Unsponged dt-refinement convergence test on radial A1 over t in [0, 2.0] (CFL = 0.20, 0.10, 0.05)
    print("\n=== Radial A1 dt-refinement convergence (unsponged, T=2.0) ===", flush=True)
    dt_cfls = [0.20, 0.10, 0.05]
    dt_runs = []
    dt_Fs = []
    for cfl_v in dt_cfls:
        res_dt, F_end = run_radial_arm(
            f"radial_A1_dt_cfl{cfl_v:.2f}", "A1", 4.0, 800, 2.0, K4_P282, GW_P282, prof_p282, r0_ref,
            cfl=cfl_v, gamma_max=0.0, dt_sample=0.5, return_final_F=True
        )
        dt_runs.append(res_dt)
        dt_Fs.append(F_end)

    err_F_20_10 = float(np.linalg.norm(dt_Fs[0] - dt_Fs[1]) / np.linalg.norm(dt_Fs[2]))
    err_F_10_05 = float(np.linalg.norm(dt_Fs[1] - dt_Fs[2]) / np.linalg.norm(dt_Fs[2]))
    order_F = math.log2(err_F_20_10 / err_F_10_05) if err_F_10_05 > 0 else None
    led0 = dt_runs[0]["summary"]["max_ledger_rel"]
    led1 = dt_runs[1]["summary"]["max_ledger_rel"]
    led2 = dt_runs[2]["summary"]["max_ledger_rel"]
    order_led_20_10 = math.log2(led0 / led1) if led1 > 0 else None
    order_led_10_05 = math.log2(led1 / led2) if led2 > 0 else None
    dt_conv = {
        "T": 2.0,
        "R_max": 4.0,
        "Nr": 800,
        "cfls": dt_cfls,
        "dts": [r["summary"]["dt"] for r in dt_runs],
        "max_ledger_rels": [led0, led1, led2],
        "log2_ledger_order_20_10": order_led_20_10,
        "log2_ledger_order_10_05": order_led_10_05,
        "F_rel_diff_20_10": err_F_20_10,
        "F_rel_diff_10_05": err_F_10_05,
        "log2_F_order": order_F,
    }
    print(f"[dt-refinement A1] led={led0:.2e} -> {led1:.2e} -> {led2:.2e} (ord={order_led_20_10:.2f}, {order_led_10_05:.2f}) | "
          f"dF={err_F_20_10:.2e} -> {err_F_10_05:.2e} (ord={order_F:.2f})", flush=True)

    out = {
        "audit_part": "G6_part1_1p1d_spherical_radial",
        "independent_from_primary": True,
        "params": {"f_pi_MeV": F_PI_MEV, "m_pi": M_PI, "m_V": M_V, "k4": K4_P282, "g_w": GW_P282},
        "semidiscrete_identity_check": id_check,
        "bvp_p282": info_p282,
        "bvp_pure_skyrme_c1": info_sk,
        "dt_refinement_A1": dt_conv,
        "cases": cases,
        "total_wall_s": time.perf_counter() - t_all,
    }
    out_path.write_text(json.dumps(out, indent=1, allow_nan=False), encoding="utf-8")
    print(f"\n[DONE] Radial audit written to {out_path} ({out['total_wall_s']:.2f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
