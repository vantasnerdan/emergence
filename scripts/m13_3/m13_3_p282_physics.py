#!/usr/bin/env python3
"""
M13.3 Physics & Common Offline Estimator Module (v0.2.1 pinned P282 pi + E_4 + omega).

Implements the exact pre-registered specification of:
  openwave/xperiments/m13_emergence/research/tasks/m13_3_task_details.md (freeze 607e2f48)

Key features:
  - Backend-agnostic NumPy / CuPy operators (xp = np or cp)
  - Exact kinetic/mechanical momentum (Phi, P) Skyrme-Proca formulation using closed-form
    3x3 Woodbury + constrained tangent inverse M_T^-1 with +mu*v in dP/dt
  - Monitored Skyrme sufficient hyperbolicity diagnostic max(kappa4 * |v|^2) < 1.0
  - C^2 quintic box-radius vacuum taper in [0.80 L/2, 0.96 L/2] prior to B^0 and FFT Gauss
  - M-orthogonal translation projection + 0.5% kinetic energy scaling for mirror-asymmetric A3
  - Exact derivative-free periodic tetrahedral degree + open-hemisphere certificate
  - Exact pointwise non-negative Delta_4-compatible local gradient energy density for r_rms_E
  - Eroded 2h interior-core Gauss mask (r_box < 0.75 L/2 - 2h) and full-volume Gauss residual
  - Self-contained --unit-test suite (synthetic 12^3 ledger, Woodbury, O(h^4) F_B variation + mutations)
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
from scipy.integrate import solve_bvp, trapezoid
from scipy.interpolate import CubicSpline
from scipy.optimize import linprog

# Pinned v0.2.1 P282 GPU / P283 constants (f_pi = 1 units; zero fitted baryon parameters)
F_PI_MEV = 92.4
HBAR_C_MEV_FM = 197.3269804
FM_PER_UNIT = HBAR_C_MEV_FM / F_PI_MEV
M_PI = 139.57 / F_PI_MEV
M_V = 775.26 / F_PI_MEV
K4_P282 = 0.0189270
GW_P282 = 8.68840
TWO_PI2 = 2.0 * math.pi**2

CFL_DEFAULT = 0.20
GAMMA_MAX_DEFAULT = 4.0

# Conforming periodic 6-tetrahedra-per-cell triangulation matching B^0 sign convention
TETRA = np.array(
    [[0, 1, 3, 7], [0, 1, 5, 7], [0, 2, 3, 7], [0, 2, 6, 7], [0, 4, 5, 7], [0, 4, 6, 7]],
    dtype=np.int64,
)
ORIENT = np.array([-1, 1, 1, -1, -1, 1], dtype=np.int64)
DEGREE_TARGETS = [
    np.array(q, dtype=np.float64) / np.linalg.norm(q)
    for q in ([-0.31, 0.52, 0.43, -0.67], [0.12, -0.71, 0.55, 0.41], [-0.83, 0.11, -0.37, 0.40])
]


def solve_1d_static_bvp(
    m_pi: float = M_PI,
    m_V: float = M_V,
    k4: float = K4_P282,
    g_w: float = GW_P282,
) -> tuple[CubicSpline, dict[str, float]]:
    """Freshly solve the static 1D radial BVP (F(r), omega_0(r)) to tol=1e-9, bc_tol=1e-11."""
    rb_min, rb_max = 1e-3, 7.0
    rbm = np.geomspace(rb_min, rb_max, 400)
    rbm[0], rbm[-1] = rb_min, rb_max

    def make_ode_bc(mV_c: float, k4_c: float, gw_c: float):
        cc = gw_c / TWO_PI2

        def ode(r, y):
            F_, Fp_, u_, up_ = y
            sF_, s2F_ = np.sin(F_), np.sin(2.0 * F_)
            w0p_ = (r * up_ - u_) / (r**2)
            denom = r**2 + 2.0 * k4_c * (sF_**2)
            Fpp_ = (
                -2.0 * r * Fp_
                - k4_c * s2F_ * (Fp_**2)
                + s2F_ * (1.0 + k4_c * sF_**2 / r**2)
                + r**2 * m_pi**2 * sF_
                + cc * w0p_ * sF_**2
            ) / denom
            upp_ = (mV_c**2) * u_ + cc * Fp_ * (sF_**2) / r
            return np.vstack([Fp_, Fpp_, up_, upp_])

        def bc(ya, yb):
            Fa, Fpa, ua, upa = ya
            Fb, Fpb, ub, upb = yb
            bc_F0 = (Fa - math.pi) - Fpa * rb_min
            bc_u0 = (rb_min * upa - ua) - (1.0 / 3.0) * (mV_c**2 * ua + cc * (Fpa**3) * rb_min) * (rb_min**2)
            kr = m_pi * rb_max
            slope_F = (kr**2 + 2.0 * kr + 2.0) / (rb_max * (1.0 + kr))
            return np.array([bc_F0, bc_u0, Fpb + slope_F * Fb, upb + mV_c * ub])

        return ode, bc

    F_init = 2.0 * np.arctan((0.7 / rbm) ** 2) * np.exp(-0.5 * m_pi * rbm)
    u_init = rbm * (0.5 if g_w > 0 else 0.0) * np.exp(-1.5 * rbm)
    y_c = np.vstack([F_init, np.gradient(F_init, rbm), u_init, np.gradient(u_init, rbm)])
    x_c = rbm
    for mV_s in (2.5, 4.5, 6.5, m_V):
        k4_s = k4 if mV_s == m_V else max(k4, 0.03)
        sol = solve_bvp(*make_ode_bc(mV_s, k4_s, g_w), x_c, y_c, tol=1e-7, bc_tol=1e-9, max_nodes=30000)
        if not sol.success:
            raise RuntimeError(f"1D BVP continuation failed at mV={mV_s}: {sol.message}")
        x_c, y_c = sol.x, sol.y
    sol = solve_bvp(*make_ode_bc(m_V, k4, g_w), x_c, y_c, tol=1e-9, bc_tol=1e-11, max_nodes=40000)
    if not sol.success:
        raise RuntimeError(f"1D BVP final solve failed: {sol.message}")

    rq = np.geomspace(rb_min, rb_max, 8000)
    F, Fp, u, up = sol.sol(rq)
    sF = np.sin(F)
    s2 = sF**2
    w0 = u / rq
    w0p = (rq * up - u) / (rq**2)
    B0 = -(1.0 / TWO_PI2) * (s2 / rq**2) * Fp

    E2 = float(4.0 * math.pi * trapezoid(0.5 * (rq**2 * Fp**2 + 2.0 * s2), rq))
    E0 = float(4.0 * math.pi * trapezoid(rq**2 * m_pi**2 * (1.0 - np.cos(F)), rq))
    E4 = float(4.0 * math.pi * trapezoid(0.5 * k4 * (2.0 * s2 * Fp**2 + s2**2 / rq**2), rq))
    Ew_grad = float(4.0 * math.pi * trapezoid(0.5 * rq**2 * w0p**2, rq))
    Ew_mass = float(4.0 * math.pi * trapezoid(0.5 * rq**2 * m_V**2 * w0**2, rq))
    Ew_e = Ew_grad + Ew_mass
    M_tot = E2 + E0 + E4 + Ew_e
    B_tot = float(4.0 * math.pi * trapezoid(rq**2 * B0, rq))
    r_rms = math.sqrt(float(4.0 * math.pi * trapezoid(rq**4 * B0, rq) / B_tot))
    virial_res = abs(E2 + 3.0 * E0 - E4 - Ew_grad - 3.0 * Ew_mass) / M_tot

    xg = np.r_[0.0, np.geomspace(rb_min, rb_max, 12000)]
    Fg = np.r_[math.pi, sol.sol(xg[1:])[0]]
    spline = CubicSpline(xg, Fg)
    info = {
        "M_tot": M_tot,
        "M_MeV": M_tot * F_PI_MEV,
        "E2": E2,
        "E0": E0,
        "E4": E4,
        "Ew": Ew_e,
        "B_tot": B_tot,
        "r_rms": r_rms,
        "r_rms_fm": r_rms * FM_PER_UNIT,
        "virial_rel_res": virial_res,
    }
    return spline, info


# ---------------------------------------------------------------------------
# Backend-agnostic (NumPy / CuPy) 4th-order operators and Skyrme-Proca RHS
# ---------------------------------------------------------------------------

def d1(xp, f, ax: int, h: float):
    return (
        -xp.roll(f, -2, axis=ax) + 8.0 * xp.roll(f, -1, axis=ax)
        - 8.0 * xp.roll(f, 1, axis=ax) + xp.roll(f, 2, axis=ax)
    ) / (12.0 * h)


def lap4(xp, f, h: float):
    inv = 1.0 / (12.0 * h * h)
    out = -90.0 * f
    for ax in (0, 1, 2):
        out = out + 16.0 * (xp.roll(f, -1, axis=ax) + xp.roll(f, 1, axis=ax)) - (
            xp.roll(f, -2, axis=ax) + xp.roll(f, 2, axis=ax)
        )
    return out * inv


def grad4_vec(xp, Phi, h: float):
    """Return Px, Py, Pz for shape (4, N, N, N) using D_4 along spatial axes (1, 2, 3)."""
    Px = (
        -xp.roll(Phi, -2, axis=1) + 8.0 * xp.roll(Phi, -1, axis=1)
        - 8.0 * xp.roll(Phi, 1, axis=1) + xp.roll(Phi, 2, axis=1)
    ) / (12.0 * h)
    Py = (
        -xp.roll(Phi, -2, axis=2) + 8.0 * xp.roll(Phi, -1, axis=2)
        - 8.0 * xp.roll(Phi, 1, axis=2) + xp.roll(Phi, 2, axis=2)
    ) / (12.0 * h)
    Pz = (
        -xp.roll(Phi, -2, axis=3) + 8.0 * xp.roll(Phi, -1, axis=3)
        - 8.0 * xp.roll(Phi, 1, axis=3) + xp.roll(Phi, 2, axis=3)
    ) / (12.0 * h)
    return Px, Py, Pz


def lap4_vec(xp, Phi, h: float):
    inv = 1.0 / (12.0 * h * h)
    out = -90.0 * Phi
    for ax in (1, 2, 3):
        out = out + 16.0 * (xp.roll(Phi, -1, axis=ax) + xp.roll(Phi, 1, axis=ax)) - (
            xp.roll(Phi, -2, axis=ax) + xp.roll(Phi, 2, axis=ax)
        )
    return out * inv


def cross4(xp, u, v, w):
    """C_a = eps_{abcd} u_b v_c w_d for shape (4, ...)."""
    u0, u1, u2, u3 = u[0], u[1], u[2], u[3]
    v0, v1, v2, v3 = v[0], v[1], v[2], v[3]
    w0, w1, w2, w3 = w[0], w[1], w[2], w[3]
    c0 = u1 * (v2 * w3 - v3 * w2) - u2 * (v1 * w3 - v3 * w1) + u3 * (v1 * w2 - v2 * w1)
    c1 = -(u0 * (v2 * w3 - v3 * w2) - u2 * (v0 * w3 - v3 * w0) + u3 * (v0 * w2 - v2 * w0))
    c2 = u0 * (v1 * w3 - v3 * w1) - u1 * (v0 * w3 - v3 * w0) + u3 * (v0 * w1 - v1 * w0)
    c3 = -(u0 * (v1 * w2 - v2 * w1) - u1 * (v0 * w2 - v2 * w0) + u2 * (v0 * w1 - v1 * w0))
    return xp.stack((c0, c1, c2, c3), axis=0)


def curl4(xp, v, h: float):
    return xp.stack((
        d1(xp, v[2], 1, h) - d1(xp, v[1], 2, h),
        d1(xp, v[0], 2, h) - d1(xp, v[2], 0, h),
        d1(xp, v[1], 0, h) - d1(xp, v[0], 1, h),
    ), axis=0)


def div4(xp, v, h: float):
    return d1(xp, v[0], 0, h) + d1(xp, v[1], 1, h) + d1(xp, v[2], 2, h)


def grad4_scalar(xp, s, h: float):
    return xp.stack((d1(xp, s, 0, h), d1(xp, s, 1, h), d1(xp, s, 2, h)), axis=0)


def solve_M_tangent(xp, Phi, Px, Py, Pz, P_vec, k4: float):
    """
    Exact constrained tangent-space solve:
      M v + mu Phi = P_vec,   Phi . v = 0,
    where M = alpha I_4 - k4 A A^T, A = [Px, Py, Pz], alpha = 1 + k4 tr(G).
    Uses exact closed-form 3x3 Woodbury inverse on both P_vec and Phi.
    Returns (v, mu, Gxx, Gyy, Gzz, Gxy, Gxz, Gyz).
    """
    Gxx = xp.sum(Px * Px, axis=0)
    Gyy = xp.sum(Py * Py, axis=0)
    Gzz = xp.sum(Pz * Pz, axis=0)
    Gxy = xp.sum(Px * Py, axis=0)
    Gxz = xp.sum(Px * Pz, axis=0)
    Gyz = xp.sum(Py * Pz, axis=0)
    if k4 == 0.0:
        v = P_vec - xp.sum(Phi * P_vec, axis=0, keepdims=True) * Phi
        mu = xp.zeros_like(Phi[0])
        return v, mu, Gxx, Gyy, Gzz, Gxy, Gxz, Gyz

    alpha = 1.0 + k4 * (Gxx + Gyy + Gzz)
    s00 = alpha - k4 * Gxx
    s11 = alpha - k4 * Gyy
    s22 = alpha - k4 * Gzz
    s01 = -k4 * Gxy
    s02 = -k4 * Gxz
    s12 = -k4 * Gyz

    c00 = s11 * s22 - s12 * s12
    c01 = s02 * s12 - s01 * s22
    c02 = s01 * s12 - s02 * s11
    c11 = s00 * s22 - s02 * s02
    c12 = s01 * s02 - s00 * s12
    c22 = s00 * s11 - s01 * s01
    inv_det = 1.0 / (s00 * c00 + s01 * c01 + s02 * c02)

    def apply_Minv(rhs_vec):
        b0 = xp.sum(Px * rhs_vec, axis=0)
        b1 = xp.sum(Py * rhs_vec, axis=0)
        b2 = xp.sum(Pz * rhs_vec, axis=0)
        y0 = (c00 * b0 + c01 * b1 + c02 * b2) * inv_det
        y1 = (c01 * b0 + c11 * b1 + c12 * b2) * inv_det
        y2 = (c02 * b0 + c12 * b1 + c22 * b2) * inv_det
        return (rhs_vec + k4 * (y0[None] * Px + y1[None] * Py + y2[None] * Pz)) / alpha[None]

    v0 = apply_Minv(P_vec)
    u0 = apply_Minv(Phi)
    mu = xp.sum(Phi * v0, axis=0) / xp.sum(Phi * u0, axis=0)
    v = v0 - mu[None] * u0
    return v, mu, Gxx, Gyy, Gzz, Gxy, Gxz, Gyz


def compute_rhs(xp, Phi, P, w0, w, Ew, gamma, h: float, k4: float, g_w: float, m_pi: float = M_PI, m_V: float = M_V):
    """Evaluate exact RHS (dPhi, dP, dw0, dw, dEw, P_abs_rate, stage_k4_v2_max)."""
    Px, Py, Pz = grad4_vec(xp, Phi, h)
    V, mu, Gxx, Gyy, Gzz, Gxy, Gxz, Gyz = solve_M_tangent(xp, Phi, Px, Py, Pz, P, k4)
    V2 = xp.sum(V * V, axis=0)
    k4_v2_max = float(k4 * float(xp.max(V2))) if k4 > 0.0 else 0.0

    lapP = lap4_vec(xp, Phi, h)
    dP_unproj = lapP + mu[None] * V - gamma[None] * V
    dP_unproj[0] = dP_unproj[0] + (m_pi**2)

    if k4 != 0.0:
        trG = Gxx + Gyy + Gzz
        Vdx = xp.sum(V * Px, axis=0)
        Vdy = xp.sum(V * Py, axis=0)
        Vdz = xp.sum(V * Pz, axis=0)
        Kx = k4 * ((trG - V2 - Gxx)[None] * Px + Vdx[None] * V - Gxy[None] * Py - Gxz[None] * Pz)
        Ky = k4 * ((trG - V2 - Gyy)[None] * Py + Vdy[None] * V - Gxy[None] * Px - Gyz[None] * Pz)
        Kz = k4 * ((trG - V2 - Gzz)[None] * Pz + Vdz[None] * V - Gxz[None] * Px - Gyz[None] * Py)
        F4 = (
            (-xp.roll(Kx, -2, axis=1) + 8.0 * xp.roll(Kx, -1, axis=1) - 8.0 * xp.roll(Kx, 1, axis=1) + xp.roll(Kx, 2, axis=1))
            + (-xp.roll(Ky, -2, axis=2) + 8.0 * xp.roll(Ky, -1, axis=2) - 8.0 * xp.roll(Ky, 1, axis=2) + xp.roll(Ky, 2, axis=2))
            + (-xp.roll(Kz, -2, axis=3) + 8.0 * xp.roll(Kz, -1, axis=3) - 8.0 * xp.roll(Kz, 1, axis=3) + xp.roll(Kz, 2, axis=3))
        ) / (12.0 * h)
        dP_unproj = dP_unproj + F4

    if g_w != 0.0:
        c_inv = 1.0 / TWO_PI2
        # Electric force & baryon 3-current share cross4(Phi, Pj, Pk):
        cyz = cross4(xp, Phi, Py, Pz)
        czx = cross4(xp, Phi, Pz, Px)
        cxy = cross4(xp, Phi, Px, Py)
        # B^x = +(1/2pi^2) Phi . cross4(V, Py, Pz) = -(1/2pi^2) V . cross4(Phi, Py, Pz)
        Bx = -c_inv * xp.sum(V * cyz, axis=0)
        By = -c_inv * xp.sum(V * czx, axis=0)
        Bz = -c_inv * xp.sum(V * cxy, axis=0)
        B_vec = xp.stack((Bx, By, Bz), axis=0)

        Bw = curl4(xp, w, h)
        F_E = -(g_w * c_inv) * (Ew[0][None] * cyz + Ew[1][None] * czx + Ew[2][None] * cxy)
        F_B = +(g_w * c_inv) * (
            Bw[0][None] * cross4(xp, Phi, V, Px)
            + Bw[1][None] * cross4(xp, Phi, V, Py)
            + Bw[2][None] * cross4(xp, Phi, V, Pz)
        )
        dP_unproj = dP_unproj + F_E + F_B
        dw = -Ew - grad4_scalar(xp, w0, h)
        dEw = curl4(xp, Bw, h) + (m_V**2) * w - g_w * B_vec - gamma[None] * Ew
        dw0 = -div4(xp, w, h)
        P_abs_rate = float(xp.sum(gamma * (V2 + xp.sum(Ew * Ew, axis=0))) * (h**3))
    else:
        dw0 = xp.zeros_like(w0)
        dw = xp.zeros_like(w)
        dEw = xp.zeros_like(Ew)
        P_abs_rate = float(xp.sum(gamma * V2) * (h**3))

    lam = xp.sum(Phi * dP_unproj, axis=0) + xp.sum(V * P, axis=0)
    dP = dP_unproj - lam[None] * Phi
    return V, dP, dw0, dw, dEw, P_abs_rate, k4_v2_max


def rk4_step(xp, Phi, P, w0, w, Ew, E_abs: float, gamma, h: float, dt: float, k4: float, g_w: float):
    """One classical RK4 step with pre-projection defect measurement and stage hyperbolicity max."""
    k1_Phi, k1_P, k1_w0, k1_w, k1_Ew, p1, m1 = compute_rhs(xp, Phi, P, w0, w, Ew, gamma, h, k4, g_w)
    k2_Phi, k2_P, k2_w0, k2_w, k2_Ew, p2, m2 = compute_rhs(
        xp, Phi + 0.5 * dt * k1_Phi, P + 0.5 * dt * k1_P,
        w0 + 0.5 * dt * k1_w0, w + 0.5 * dt * k1_w, Ew + 0.5 * dt * k1_Ew, gamma, h, k4, g_w
    )
    k3_Phi, k3_P, k3_w0, k3_w, k3_Ew, p3, m3 = compute_rhs(
        xp, Phi + 0.5 * dt * k2_Phi, P + 0.5 * dt * k2_P,
        w0 + 0.5 * dt * k2_w0, w + 0.5 * dt * k2_w, Ew + 0.5 * dt * k2_Ew, gamma, h, k4, g_w
    )
    k4_Phi, k4_P, k4_w0, k4_w, k4_Ew, p4, m4 = compute_rhs(
        xp, Phi + dt * k3_Phi, P + dt * k3_P,
        w0 + dt * k3_w0, w + dt * k3_w, Ew + dt * k3_Ew, gamma, h, k4, g_w
    )

    c = dt / 6.0
    Phi_raw = Phi + c * (k1_Phi + 2.0 * k2_Phi + 2.0 * k3_Phi + k4_Phi)
    P_raw = P + c * (k1_P + 2.0 * k2_P + 2.0 * k3_P + k4_P)
    w0_n = w0 + c * (k1_w0 + 2.0 * k2_w0 + 2.0 * k3_w0 + k4_w0)
    w_n = w + c * (k1_w + 2.0 * k2_w + 2.0 * k3_w + k4_w)
    Ew_n = Ew + c * (k1_Ew + 2.0 * k2_Ew + 2.0 * k3_Ew + k4_Ew)
    E_abs_n = E_abs + c * (p1 + 2.0 * p2 + 2.0 * p3 + p4)

    nrm = xp.sqrt(xp.sum(Phi_raw * Phi_raw, axis=0))
    pre_norm_err = float(xp.max(xp.abs(nrm - 1.0)))
    Phi_n = Phi_raw / nrm[None]
    tang = xp.sum(Phi_n * P_raw, axis=0)
    pre_tang_err = float(xp.max(xp.abs(tang)))
    P_n = P_raw - tang[None] * Phi_n

    stage_k4v2_max = max(m1, m2, m3, m4)
    return Phi_n, P_n, w0_n, w_n, Ew_n, E_abs_n, pre_norm_err, pre_tang_err, stage_k4v2_max


# ---------------------------------------------------------------------------
# Initializers (pre-registered tapered A0-A3, C0, C1)
# ---------------------------------------------------------------------------

def init_arm_numpy(
    N: int,
    L: float,
    arm: str,
    k4: float,
    g_w: float,
    prof: CubicSpline,
    H_a0_ref: float | None = None,
    gamma_max: float = GAMMA_MAX_DEFAULT,
    m_pi: float = M_PI,
    m_V: float = M_V,
) -> dict[str, Any]:
    """Build exact pre-registered t=0 fields on CPU/NumPy (deterministic across backends)."""
    h = L / N
    dV = h**3
    coords = -0.5 * L + (np.arange(N, dtype=np.float64) + 0.5) * h
    X, Y, Z = np.meshgrid(coords, coords, coords, indexing="ij")
    R_box = np.sqrt(X**2 + Y**2 + Z**2)

    # Sponge profile (zero inside r < 0.75 L/2, saturates at gamma_max into cube corners r > L/2)
    s_sp = np.clip((R_box - 0.375 * L) / (0.125 * L), 0.0, 1.0)
    gamma = gamma_max * (s_sp**2)

    a, b, c = X, Y, Z
    if arm == "A1":
        a, b, c = 1.05 * X, 1.05 * Y, 1.05 * Z
    elif arm == "A2":
        a, b, c = math.exp(0.05) * X, math.exp(-0.05) * Y, Z
    elif arm == "A3":
        u, v, w_c = X - 0.018, Y + 0.026, Z - 0.013
        near = np.exp(-4.0 * (u * u + v * v + w_c * w_c))
        a = u + 0.05 * v + 0.04 * w_c + 0.06 * u * near
        b = v + 0.05 * w_c - 0.03 * u + 0.05 * (w_c * w_c) * near
        c = w_c + 0.04 * u + 0.05 * (u * v) * near
    elif arm not in ("A0", "C0", "C1"):
        raise ValueError(f"Unknown arm: {arm}")

    r = np.sqrt(a * a + b * b + c * c)
    F = np.where(r < 7.0, prof(np.minimum(r, 7.0)), 0.0)
    # Smooth C^2 quintic radial taper in box radius [0.80 L/2, 0.96 L/2] = [0.40 L, 0.48 L]
    s_tap = np.clip((R_box - 0.40 * L) / (0.08 * L), 0.0, 1.0)
    w_tap = 1.0 - 10.0 * (s_tap**3) + 15.0 * (s_tap**4) - 6.0 * (s_tap**5)
    F = F * w_tap

    Phi = np.stack([
        np.cos(F),
        np.sin(F) * a / np.maximum(r, 1e-12),
        np.sin(F) * b / np.maximum(r, 1e-12),
        np.sin(F) * c / np.maximum(r, 1e-12),
    ], axis=0)
    Phi /= np.sqrt(np.sum(Phi**2, axis=0, keepdims=True))

    Px, Py, Pz = grad4_vec(np, Phi, h)
    Gxx = np.sum(Px * Px, axis=0)
    Gyy = np.sum(Py * Py, axis=0)
    Gzz = np.sum(Pz * Pz, axis=0)
    trG = Gxx + Gyy + Gzz

    def apply_M(vec):
        if k4 == 0.0:
            return vec.copy()
        return (1.0 + k4 * trG)[None] * vec - k4 * (
            np.sum(Px * vec, axis=0)[None] * Px
            + np.sum(Py * vec, axis=0)[None] * Py
            + np.sum(Pz * vec, axis=0)[None] * Pz
        )

    V = np.zeros_like(Phi)
    init_meta: dict[str, float] = {"trans_overlap_max": 0.0, "init_k4_v2_max": 0.0}
    if arm == "A3":
        if H_a0_ref is None:
            raise ValueError("A3 requires H_a0_ref (same-grid A0 initial energy) for 0.5% kinetic scaling")
        e = np.exp(-((X - 0.10) ** 2 + (Y + 0.05) ** 2 + (Z - 0.08) ** 2) / 0.08)
        V[1] = 0.25 * e
        V[2] = -0.15 * e * (1.0 + 2.0 * X)
        V[3] = 0.35 * e * (2.0 * Y)
        V -= np.sum(V * Phi, axis=0, keepdims=True) * Phi
        T_modes = [P_i - np.sum(P_i * Phi, axis=0, keepdims=True) * Phi for P_i in (Px, Py, Pz)]
        MT = [apply_M(Ti) for Ti in T_modes]
        Gram = np.array([[float(np.sum(T_modes[i] * MT[j]) * dV) for j in range(3)] for i in range(3)])
        rhs_t = np.array([float(np.sum(V * MT[i]) * dV) for i in range(3)])
        coeffs = np.linalg.solve(Gram, rhs_t)
        V = V - coeffs[0] * T_modes[0] - coeffs[1] * T_modes[1] - coeffs[2] * T_modes[2]
        V -= np.sum(V * Phi, axis=0, keepdims=True) * Phi
        E_kin_raw = float(0.5 * np.sum(V * apply_M(V)) * dV)
        target_Ekin = 0.005 * H_a0_ref
        V *= math.sqrt(target_Ekin / E_kin_raw)
        init_k4_v2 = float(k4 * np.max(np.sum(V * V, axis=0)))
        if init_k4_v2 > 0.25:
            raise RuntimeError(f"A3 initial k4*max|v|^2 = {init_k4_v2:.4f} exceeds pre-registered 0.25 cap!")
        init_meta["trans_overlap_max"] = float(max(abs(float(np.sum(V * MT[i]) * dV)) for i in range(3)))
        init_meta["init_k4_v2_max"] = init_k4_v2

    MV = apply_M(V)
    P = MV - np.sum(Phi * MV, axis=0, keepdims=True) * Phi

    if g_w != 0.0:
        B0 = -(1.0 / TWO_PI2) * np.sum(Phi * cross4(np, Px, Py, Pz), axis=0)
        freqs = 2.0 * math.pi * np.fft.fftfreq(N, d=h)
        keff = (8.0 * np.sin(freqs * h) - np.sin(2.0 * freqs * h)) / (6.0 * h)
        KX, KY, KZ = np.meshgrid(keff, keff, keff, indexing="ij")
        w0 = np.fft.ifftn(np.fft.fftn(g_w * B0) / (KX**2 + KY**2 + KZ**2 + m_V**2)).real
        Ew = -grad4_scalar(np, w0, h)
        w = np.zeros((3, N, N, N), dtype=np.float64)
    else:
        w0 = np.zeros((N, N, N), dtype=np.float64)
        w = np.zeros((3, N, N, N), dtype=np.float64)
        Ew = np.zeros((3, N, N, N), dtype=np.float64)

    return {
        "Phi": Phi, "P": P, "w0": w0, "w": w, "Ew": Ew,
        "gamma": gamma, "X": X, "Y": Y, "Z": Z, "R_box": R_box,
        "h": h, "init_meta": init_meta,
    }


# ---------------------------------------------------------------------------
# Common Offline Estimator (shared by primary solver and G6 independent audit)
# ---------------------------------------------------------------------------

def _zero_in_convex_hull_4(verts_4x4: np.ndarray) -> bool:
    """Exact fallback LP check whether 0 lies in conv(v_0, v_1, v_2, v_3) in R^4."""
    # Find c >= 0, sum c = 1, V c = 0
    A_eq = np.vstack([verts_4x4, np.ones((1, 4))])
    b_eq = np.array([0.0, 0.0, 0.0, 0.0, 1.0])
    res = linprog(np.zeros(4), A_eq=A_eq, b_eq=b_eq, bounds=(0.0, 1.0), method="highs")
    return bool(res.success)


def degree_and_hemisphere_cert(Phi_np: np.ndarray) -> tuple[list[int], int]:
    """
    Exact conforming periodic 6-tetrahedra-per-cell degree on S^3 at 3 generic targets,
    plus open-hemisphere certificate flagging any tetrahedron whose hull contains 0.
    """
    N = Phi_np.shape[1]
    p0 = Phi_np[0]
    # Periodic cell neighbor index helper:
    # Fast cull for hemisphere certificate: if all 8 corners have Phi_0 > 0.25, then u=(1,0,0,0) certifies open hemisphere!
    non_triv = np.zeros((N, N, N), dtype=bool)
    for b in range(8):
        di, dj, dk = b & 1, (b >> 1) & 1, b >> 2
        p0_s = np.roll(np.roll(np.roll(p0, -di, axis=0), -dj, axis=1), -dk, axis=2)
        non_triv |= (p0_s <= 0.25)
    idx_nv = np.argwhere(non_triv)
    ambig = 0
    if len(idx_nv) > 0:
        for t in range(6):
            verts = TETRA[t]
            A = np.empty((len(idx_nv), 4, 4), dtype=np.float64)
            for m, c in enumerate(verts):
                di, dj, dk = c & 1, (c >> 1) & 1, c >> 2
                A[:, :, m] = Phi_np[:, (idx_nv[:, 0] + di) % N, (idx_nv[:, 1] + dj) % N, (idx_nv[:, 2] + dk) % N].T
            u = np.sum(A, axis=2)
            dots = np.einsum("na,nam->nm", u, A)
            bad = np.argwhere(np.min(dots, axis=1) <= 0.0)[:, 0]
            for bi in bad:
                if _zero_in_convex_hull_4(A[bi]):
                    ambig += 1

    degs: list[int] = []
    for q in DEGREE_TARGETS:
        q0_cut = max(float(q[0]), 0.0)
        cand = np.zeros((N, N, N), dtype=bool)
        for b in range(8):
            di, dj, dk = b & 1, (b >> 1) & 1, b >> 2
            p0_s = np.roll(np.roll(np.roll(p0, -di, axis=0), -dj, axis=1), -dk, axis=2)
            cand |= (p0_s <= q0_cut + 1e-12)
        idx = np.argwhere(cand)
        tot = 0
        if len(idx) > 0:
            for t in range(6):
                verts = TETRA[t]
                A = np.empty((len(idx), 4, 4), dtype=np.float64)
                for m, c in enumerate(verts):
                    di, dj, dk = c & 1, (c >> 1) & 1, c >> 2
                    A[:, :, m] = Phi_np[:, (idx[:, 0] + di) % N, (idx[:, 1] + dj) % N, (idx[:, 2] + dk) % N].T
                reach = np.einsum("a,nam->n", q, A)
                mr = reach > 0.0
                if not np.any(mr):
                    continue
                A = A[mr]
                D = np.linalg.det(A)
                md = np.abs(D) > 1e-300
                if not np.any(md):
                    continue
                A, D = A[md], D[md]
                x = np.linalg.solve(A, np.broadcast_to(q[:, None], (len(D), 4, 1)))[..., 0]
                ins = np.all(x >= 0.0, axis=1)
                if np.any(ins):
                    tot += int(ORIENT[t] * np.sum(np.where(D[ins] > 0.0, 1, -1)))
        degs.append(tot)
    return degs, ambig


def local_lap4_grad_density(Phi_np: np.ndarray, h: float) -> np.ndarray:
    """
    Strictly non-negative local Delta_4-compatible gradient energy density:
      e_2(x) = sum_{dir} 1/2 [ ((Phi_{i+1} - Phi_i)/h)^2 + ((Phi_{i+1} - 2 Phi_i + Phi_{i-1})/h)^2 / 12 ]
    Whose periodic sum equals -1/2 sum Phi . Delta_4 Phi identically to machine precision!
    """
    inv_h2 = 1.0 / (h * h)
    dens = np.zeros(Phi_np.shape[1:], dtype=np.float64)
    for ax in (1, 2, 3):
        fp = np.roll(Phi_np, -1, axis=ax)
        fm = np.roll(Phi_np, 1, axis=ax)
        dp = fp - Phi_np
        d2 = fp - 2.0 * Phi_np + fm
        dens += 0.5 * inv_h2 * (np.sum(dp * dp, axis=0) + (1.0 / 12.0) * np.sum(d2 * d2, axis=0))
    return dens


def evaluate_common_observables(
    t: float,
    Phi_np: np.ndarray,
    P_np: np.ndarray,
    w0_np: np.ndarray,
    w_np: np.ndarray,
    Ew_np: np.ndarray,
    E_abs: float,
    L: float,
    r0_ref: float,
    k4: float,
    g_w: float,
    H0_ref: float | None = None,
    stage_k4v2_max: float = 0.0,
    pre_norm_max: float = 0.0,
    pre_tang_max: float = 0.0,
    m_pi: float = M_PI,
    m_V: float = M_V,
) -> dict[str, Any]:
    """
    Common offline diagnostic estimator applied identically to primary and G6 audit snapshots.
    """
    N = Phi_np.shape[1]
    h = L / N
    dV = h**3
    coords = -0.5 * L + (np.arange(N, dtype=np.float64) + 0.5) * h
    X, Y, Z = np.meshgrid(coords, coords, coords, indexing="ij")
    R_box = np.sqrt(X**2 + Y**2 + Z**2)

    Px, Py, Pz = grad4_vec(np, Phi_np, h)
    V, _, Gxx, Gyy, Gzz, Gxy, Gxz, Gyz = solve_M_tangent(np, Phi_np, Px, Py, Pz, P_np, k4)
    B0 = -(1.0 / TWO_PI2) * np.sum(Phi_np * cross4(np, Px, Py, Pz), axis=0)

    e_kin = 0.5 * np.sum(P_np * V, axis=0)
    e_grad_pos = local_lap4_grad_density(Phi_np, h)
    lapP = lap4_vec(np, Phi_np, h)
    E2_lap = float(-0.5 * np.sum(Phi_np * lapP) * dV)
    E2_pos = float(np.sum(e_grad_pos) * dV)
    e_mass = (m_pi**2) * (1.0 - Phi_np[0])
    e_4 = 0.5 * k4 * ((Gxx * Gyy - Gxy**2) + (Gxx * Gzz - Gxz**2) + (Gyy * Gzz - Gyz**2))
    Bw = curl4(np, w_np, h) if g_w != 0.0 else np.zeros_like(w_np)
    e_vec = (
        0.5 * (np.sum(Ew_np**2, axis=0) + np.sum(Bw**2, axis=0) + (m_V**2) * (w0_np**2 + np.sum(w_np**2, axis=0)))
        if g_w != 0.0
        else np.zeros_like(w0_np)
    )

    E_kin = float(np.sum(e_kin) * dV)
    E0 = float(np.sum(e_mass) * dV)
    E4 = float(np.sum(e_4) * dV)
    Ew_e = float(np.sum(e_vec) * dV)
    H = E_kin + E2_lap + E0 + E4 + Ew_e
    ledger_rel = abs(H + E_abs - H0_ref) / H0_ref if (H0_ref is not None and H0_ref > 0.0) else 0.0

    B_tot = float(np.sum(B0) * dV)
    pos = np.maximum(B0, 0.0)
    B_plus = float(np.sum(pos) * dV)
    B_minus = float(np.sum(np.minimum(B0, 0.0)) * dV)
    abs_Bminus_over_Bplus = abs(B_minus) / B_plus if B_plus > 1e-12 else None

    if B_plus > 1e-12:
        sum_pos = float(np.sum(pos))
        xc = [float(np.sum(pos * S) / sum_pos) for S in (X, Y, Z)]
        rx, ry, rz = X - xc[0], Y - xc[1], Z - xc[2]
        r2_rel = rx * rx + ry * ry + rz * rz
        r_rms_Bplus = math.sqrt(float(np.sum(pos * r2_rel) / sum_pos))
        Q = np.array([[float(np.sum(pos * p * q_) / sum_pos) for q_ in (rx, ry, rz)] for p in (rx, ry, rz)])
        ev = np.linalg.eigvalsh(Q)
        axis_ratio = math.sqrt(float(ev[2] / max(ev[0], 1e-30)))
        core_mask = r2_rel <= (2.0 * r0_ref) ** 2
        f_core = float(np.sum(pos[core_mask]) / sum_pos)
        peak_idx = np.unravel_index(int(np.argmax(np.abs(B0))), B0.shape)
        r_peak = math.sqrt(float((X[peak_idx] - xc[0]) ** 2 + (Y[peak_idx] - xc[1]) ** 2 + (Z[peak_idx] - xc[2]) ** 2))
        x_c_norm = math.sqrt(xc[0] ** 2 + xc[1] ** 2 + xc[2] ** 2)
        h_pos = np.maximum(e_kin + e_grad_pos + e_mass + e_4 + e_vec, 0.0)
        h_pos_sum = float(np.sum(h_pos))
        r_rms_E = math.sqrt(float(np.sum(h_pos * r2_rel) / h_pos_sum)) if h_pos_sum > 1e-12 else None
    else:
        xc = [0.0, 0.0, 0.0]
        x_c_norm = 0.0
        r_rms_Bplus = None
        axis_ratio = None
        f_core = 0.0
        r_peak = None
        r_rms_E = None

    degs, ambig = degree_and_hemisphere_cert(Phi_np)
    k4_v2_now = float(k4 * np.max(np.sum(V * V, axis=0))) if k4 > 0.0 else 0.0

    if g_w != 0.0:
        G_res = div4(np, Ew_np, h) + (m_V**2) * w0_np - g_w * B0
        src_full = float(np.linalg.norm(g_w * B0))
        gauss_full_rel = float(np.linalg.norm(G_res) / src_full) if src_full > 1e-30 else None
        # Eroded 2h interior mask (strictly zero D_4 . (gamma E) contamination!)
        eroded = R_box < (0.375 * L - 2.0 * h)
        src_core = float(np.linalg.norm((g_w * B0)[eroded]))
        gauss_core_rel = float(np.linalg.norm(G_res[eroded]) / src_core) if src_core > 1e-30 else None
    else:
        gauss_full_rel = None
        gauss_core_rel = None

    return {
        "t": float(t),
        "H": H,
        "E_kin": E_kin,
        "E2": E2_lap,
        "E2_pos_rel_diff": abs(E2_pos - E2_lap) / max(abs(E2_lap), 1e-12),
        "E0": E0,
        "E4": E4,
        "Ew": Ew_e,
        "E_abs": float(E_abs),
        "ledger_rel": float(ledger_rel),
        "B": B_tot,
        "B_plus": B_plus,
        "B_minus": B_minus,
        "abs_Bminus_over_Bplus": abs_Bminus_over_Bplus,
        "deg": degs,
        "deg_ambiguous_count": int(ambig),
        "x_c": xc,
        "x_c_norm": float(x_c_norm),
        "r_rms_Bplus": r_rms_Bplus,
        "r_rms_E": r_rms_E,
        "r_rms_over_h": (r_rms_Bplus / h) if r_rms_Bplus is not None else None,
        "axis_ratio": axis_ratio,
        "f_core": f_core,
        "r_peak": r_peak,
        "min_phi0": float(np.min(Phi_np[0])),
        "k4_v2_max_sample": max(k4_v2_now, float(stage_k4v2_max)),
        "pre_norm_max": float(pre_norm_max),
        "pre_tang_max": float(pre_tang_max),
        "gauss_core_rel": gauss_core_rel,
        "gauss_full_rel": gauss_full_rel,
    }


# ---------------------------------------------------------------------------
# Pre-registered G2 Unit Tests (synthetic 12^3 ledger + O(h^4) F_B + mutations)
# ---------------------------------------------------------------------------

def run_unit_tests() -> dict[str, Any]:
    """Run G2 unit tests: exact Woodbury, Delta_4 pos energy identity, dH/dt=0, O(h^4) F_B + mutations."""
    N = 12
    L = 3.0
    h = L / N
    dV = h**3
    coords = np.linspace(0.0, L, N, endpoint=False)
    X, Y, Z = np.meshgrid(coords, coords, coords, indexing="ij")
    k = 2.0 * math.pi / L

    Phi = np.stack([
        np.sqrt(1.5 + 0.3 * np.cos(k * (X + Y - Z))),
        0.45 * np.sin(k * X + 0.3) * np.cos(k * Y - 0.2) + 0.2 * np.cos(k * Z),
        0.35 * np.cos(k * X - 0.5) * np.sin(k * Z + 0.4) - 0.15 * np.sin(k * Y),
        0.40 * np.sin(k * Y + 0.7) * np.sin(k * Z - 0.1) + 0.25 * np.cos(k * X),
    ], axis=0)
    Phi /= np.sqrt(np.sum(Phi**2, axis=0, keepdims=True))

    P_raw = np.stack([
        0.2 * np.sin(k * (X - Y) + 0.1),
        0.3 * np.cos(k * (Y + Z) - 0.4),
        -0.25 * np.sin(k * (Z - X) + 0.6),
        0.18 * np.cos(k * X + 2 * k * Y),
    ], axis=0)
    P = P_raw - np.sum(Phi * P_raw, axis=0, keepdims=True) * Phi
    w0 = 0.3 * np.sin(k * X + 0.2) + 0.2 * np.cos(k * (Y - Z))
    w = np.stack([0.25 * np.cos(k * Y + 0.3), -0.20 * np.sin(k * Z - 0.5), 0.15 * np.sin(k * (X + Y))], axis=0)
    Ew = np.stack([-0.22 * np.sin(k * (X - Z)), 0.19 * np.cos(k * (X + Y) + 0.2), 0.27 * np.sin(k * Y - 0.7)], axis=0)
    gamma0 = np.zeros((N, N, N), dtype=np.float64)

    # 1. Exact Delta_4 positive local gradient density identity
    E2_lap = float(-0.5 * np.sum(Phi * lap4_vec(np, Phi, h)) * dV)
    E2_pos = float(np.sum(local_lap4_grad_density(Phi, h)) * dV)
    delta4_pos_rel_err = abs(E2_pos - E2_lap) / abs(E2_lap)

    # 2. Exact Woodbury vs dense 4x4 constrained solve
    Px, Py, Pz = grad4_vec(np, Phi, h)
    V_wb, mu_wb, *_ = solve_M_tangent(np, Phi, Px, Py, Pz, P, K4_P282)
    max_wb_err = 0.0
    for i in range(N):
        for j in range(N):
            A = np.stack([Px[:, i, j, 0], Py[:, i, j, 0], Pz[:, i, j, 0]], axis=1)
            M = (1.0 + K4_P282 * np.sum(A**2)) * np.eye(4) - K4_P282 * (A @ A.T)
            phi_pt = Phi[:, i, j, 0]
            K_aug = np.zeros((5, 5))
            K_aug[:4, :4] = M
            K_aug[:4, 4] = phi_pt
            K_aug[4, :4] = phi_pt
            sol = np.linalg.solve(K_aug, np.r_[P[:, i, j, 0], 0.0])
            max_wb_err = max(max_wb_err, float(np.max(np.abs(V_wb[:, i, j, 0] - sol[:4]))))

    # 3. Exact unsponged semidiscrete dH/dt = 0 (4th-order Richardson FD)
    def eval_H(Phi_, P_, w0_, w_, Ew_):
        Px_, Py_, Pz_ = grad4_vec(np, Phi_, h)
        V_, _, Gxx_, Gyy_, Gzz_, Gxy_, Gxz_, Gyz_ = solve_M_tangent(np, Phi_, Px_, Py_, Pz_, P_, K4_P282)
        Bw_ = curl4(np, w_, h)
        return float((
            0.5 * np.sum(P_ * V_)
            - 0.5 * np.sum(Phi_ * lap4_vec(np, Phi_, h))
            + (M_PI**2) * np.sum(1.0 - Phi_[0])
            + 0.5 * K4_P282 * np.sum((Gxx_ * Gyy_ - Gxy_**2) + (Gxx_ * Gzz_ - Gxz_**2) + (Gyy_ * Gzz_ - Gyz_**2))
            + 0.5 * np.sum(Ew_**2 + Bw_**2 + (M_V**2) * (w0_**2 + np.sum(w_**2, axis=0)))
        ) * dV)

    dPhi, dP, dw0, dw, dEw, _, _ = compute_rhs(np, Phi, P, w0, w, Ew, gamma0, h, K4_P282, GW_P282)
    eps = 1e-4
    H0 = eval_H(Phi, P, w0, w, Ew)
    Hp = eval_H(Phi + eps * dPhi, P + eps * dP, w0 + eps * dw0, w + eps * dw, Ew + eps * dEw)
    Hm = eval_H(Phi - eps * dPhi, P - eps * dP, w0 - eps * dw0, w - eps * dw, Ew - eps * dEw)
    Hp2 = eval_H(Phi + 2 * eps * dPhi, P + 2 * eps * dP, w0 + 2 * eps * dw0, w + 2 * eps * dw, Ew + 2 * eps * dEw)
    Hm2 = eval_H(Phi - 2 * eps * dPhi, P - 2 * eps * dP, w0 - 2 * eps * dw0, w - 2 * eps * dw, Ew - 2 * eps * dEw)
    dH_dt_rel = abs((-Hp2 + 8.0 * Hp - 8.0 * Hm + Hm2) / (12.0 * eps)) / H0
    tang_phi_v = float(np.max(np.abs(np.sum(Phi * dPhi, axis=0))))
    tang_d_phi_p = float(np.max(np.abs(np.sum(dPhi * P + Phi * dP, axis=0))))

    # 4. O(h^4) magnetic-force F_B action variation + drop/sign-flip exposing mutations
    mag_errs: dict[str, float] = {}
    mag_drop_err = 0.0
    mag_flip_err = 0.0
    c_inv = 1.0 / TWO_PI2
    for Nm in (12, 24, 48):
        hm = L / Nm
        dVm = hm**3
        cm = np.linspace(0.0, L, Nm, endpoint=False)
        Xm, Ym, Zm = np.meshgrid(cm, cm, cm, indexing="ij")
        Phi_m = np.stack([
            np.sqrt(1.5 + 0.3 * np.cos(k * (Xm + Ym - Zm))),
            0.45 * np.sin(k * Xm + 0.3) * np.cos(k * Ym - 0.2),
            0.35 * np.cos(k * Xm - 0.5) * np.sin(k * Zm + 0.4),
            0.40 * np.sin(k * Ym + 0.7) * np.sin(k * Zm - 0.1),
        ], axis=0)
        V0m = np.stack([
            0.10 * np.sin(k * (Xm - Ym)),
            0.15 * np.cos(k * (Ym + Zm)),
            -0.12 * np.sin(k * (Zm - Xm)),
            0.09 * np.cos(k * Xm),
        ], axis=0)
        wm = np.stack([0.25 * np.cos(k * Ym + 0.3), -0.20 * np.sin(k * Zm - 0.5), 0.15 * np.sin(k * (Xm + Ym))], axis=0)
        eta_m = np.stack([
            0.30 * np.cos(k * Xm + 0.1),
            -0.20 * np.sin(k * Ym - 0.3),
            0.40 * np.cos(k * Zm + 0.5),
            -0.15 * np.sin(k * (Xm + Zm)),
        ], axis=0)

        def L_mag(Pc, Vc):
            Pxm, Pym, Pzm = grad4_vec(np, Pc, hm)
            Bxm = c_inv * np.sum(Pc * cross4(np, Vc, Pym, Pzm), axis=0)
            Bym = c_inv * np.sum(Pc * cross4(np, Vc, Pzm, Pxm), axis=0)
            Bzm = c_inv * np.sum(Pc * cross4(np, Vc, Pxm, Pym), axis=0)
            return float(GW_P282 * np.sum(wm[0] * Bxm + wm[1] * Bym + wm[2] * Bzm) * dVm)

        def eval_PV(t_, e_arg):
            bt, bpt = 1.0 - math.cos(t_), math.sin(t_)
            R_ = Phi_m + V0m * math.sin(t_) + e_arg * bt * eta_m
            Rp_ = V0m * math.cos(t_) + e_arg * bpt * eta_m
            nrm_ = np.sqrt(np.sum(R_ * R_, axis=0, keepdims=True))
            Ps = R_ / nrm_
            Vs = (Rp_ - np.sum(Ps * Rp_, axis=0, keepdims=True) * Ps) / nrm_
            return Ps, Vs, bt / nrm_

        Bwm = curl4(np, wm, hm)
        ts = np.linspace(0.0, 2.0 * math.pi, 32, endpoint=False)
        dtq = 2.0 * math.pi / 32.0
        dS_num, dS_ana = 0.0, 0.0
        ev = 1e-6
        for t_ in ts:
            Pp_, Vp_, _ = eval_PV(t_, +ev)
            Pm_, Vm_, _ = eval_PV(t_, -ev)
            dS_num += ((L_mag(Pp_, Vp_) - L_mag(Pm_, Vm_)) / (2.0 * ev)) * dtq
            Pt_, Vt_, sc = eval_PV(t_, 0.0)
            dPhi_ = sc * (eta_m - np.sum(Pt_ * eta_m, axis=0, keepdims=True) * Pt_)
            Pxm, Pym, Pzm = grad4_vec(np, Pt_, hm)
            FB = +(GW_P282 * c_inv) * (
                Bwm[0][None] * cross4(np, Pt_, Vt_, Pxm)
                + Bwm[1][None] * cross4(np, Pt_, Vt_, Pym)
                + Bwm[2][None] * cross4(np, Pt_, Vt_, Pzm)
            )
            dS_ana += float(np.sum(dPhi_ * FB) * dVm) * dtq
        mag_errs[str(Nm)] = abs(dS_num - dS_ana) / abs(dS_ana)
        if Nm == 48:
            mag_drop_err = abs(dS_num - 0.0) / abs(dS_ana)
            mag_flip_err = abs(dS_num - (-dS_ana)) / abs(dS_ana)

    mag_order_24_48 = math.log2(mag_errs["24"] / mag_errs["48"])
    passed = (
        delta4_pos_rel_err < 1e-14
        and max_wb_err < 1e-14
        and dH_dt_rel < 1e-11
        and tang_phi_v < 1e-15
        and tang_d_phi_p < 1e-14
        and mag_order_24_48 > 3.8
        and mag_drop_err > 0.99
        and mag_flip_err > 1.99
    )
    return {
        "passed": passed,
        "delta4_pos_energy_rel_err": delta4_pos_rel_err,
        "woodbury_vs_dense_max_err": max_wb_err,
        "semidiscrete_dH_dt_rel": dH_dt_rel,
        "tangency_Phi_dot_v": tang_phi_v,
        "tangency_d_Phi_dot_P": tang_d_phi_p,
        "mag_variation_rel_err": mag_errs,
        "mag_variation_order_24_48": mag_order_24_48,
        "mag_drop_mutation_rel_err": mag_drop_err,
        "mag_flip_mutation_rel_err": mag_flip_err,
    }


if __name__ == "__main__":
    res = run_unit_tests()
    print(json.dumps(res, indent=2, allow_nan=False))
    if not res["passed"]:
        raise SystemExit(1)
    print("[PASS] All M13.3 G2 physics unit tests passed!")
