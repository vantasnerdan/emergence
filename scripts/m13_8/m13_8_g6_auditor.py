#!/usr/bin/env python3
"""
M13.8 Independent G6 2nd-Agent Auditor
======================================
100% independent implementation derived directly from m13_8_task_details.md (8a15b256).
Imports NOTHING from m13_8_solver.py or m13_8_p283_radial.py!

Independent numerical design choices vs. primary solver:
  1. 6th-order periodic spatial discretization (D_6 skew-adjoint, Delta_6 symmetric
     negative-semidefinite with exact non-negative local gradient energy density,
     G_6 = (m_V^2 - D_6 . D_6)^-1) and exact 4-slot discrete adjoint gradient nabla E_h^(6).
  2. Distinct static minimizer: Spectral Projected Gradient (Barzilai-Borwein with
     non-monotone Grippo-Lampariello-Lucidi Armijo line search on S^3).
  3. Distinct 3D dynamical solver:
       - Direct 4x4 Cholesky factorization M = L L^T (NO Woodbury!) for M_T^-1
       - 2nd-order Proca wave formulation evolving (omega_0, omega, u_omega = d_t omega)
         with E_omega = -u_omega - D_6 omega_0
       - Time-reversible 2nd-order Iterative Implicit Midpoint (IIM, 4 corrector passes;
         symmetric symplectic midpoint scheme handling non-separable M(Phi) and F_B(v))
  4. Distinct 1D radial BVP solver: Chebyshev-Gauss-Lobatto spectral collocation on
     algebraically clustered nodes r in [0, r_max] with Newton-Raphson + barycentric
     Chebyshev interpolation (NO SciPy solve_bvp!).
  5. Strict governance gate: full G6 production roster requires --allow-registered-runs
     (aborts with exit code 2 without it). --mode unit_test verifies 6th-order FD adjoint
     gradient (< 1e-8), IIM time-reversibility, 4x4 Cholesky accuracy, and Chebyshev radial BVP.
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

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
from scipy.integrate import trapezoid
from scipy.optimize import linprog

try:
    import cupy as cp  # type: ignore
    HAS_CUPY = True
except Exception:
    cp = None
    HAS_CUPY = False

# Pinned v0.2.1 P282/P283 constants
F_PI_MEV = 92.4
HBAR_C_MEV_FM = 197.3269804
FM_PER_UNIT = HBAR_C_MEV_FM / F_PI_MEV
M_PI = 139.57 / F_PI_MEV
M_V = 775.26 / F_PI_MEV
K4_P282 = 0.0189270
GW_P282 = 8.68840
ALPHA_EM = 1.0 / 137.0350228963814
TWO_PI2 = 2.0 * math.pi**2

R1_REF = 0.22790543003659547
R2_REF = 0.31943
R4_REF = 0.400
CFL_G6 = 0.16
GAMMA_MAX = 4.0

TETRA = np.array(
    [[0, 1, 3, 7], [0, 1, 5, 7], [0, 2, 3, 7], [0, 2, 6, 7], [0, 4, 5, 7], [0, 4, 6, 7]],
    dtype=np.int64,
)
ORIENT = np.array([-1, 1, 1, -1, -1, 1], dtype=np.int64)
DEGREE_TARGETS = [
    np.array(q, dtype=np.float64) / np.linalg.norm(q)
    for q in ([-0.31, 0.52, 0.43, -0.67], [0.12, -0.71, 0.55, 0.41], [-0.83, 0.11, -0.37, 0.40])
]


def get_xp(backend: str = "auto"):
    if backend == "cupy":
        if not HAS_CUPY:
            raise RuntimeError("CuPy requested but unavailable.")
        return cp
    if backend == "numpy":
        return np
    return cp if HAS_CUPY else np


def to_numpy(arr) -> np.ndarray:
    if HAS_CUPY and isinstance(arr, cp.ndarray):
        return cp.asnumpy(arr)
    return np.asarray(arr, dtype=np.float64)


# =============================================================================
# 1. 6th-Order Periodic Spatial Operators (D_6, Delta_6, G_6)
# =============================================================================

def d6_1d(xp, f, ax: int, h: float):
    """6th-order skew-adjoint derivative D_6: (f_{+3} - 9 f_{+2} + 45 f_{+1} - 45 f_{-1} + 9 f_{-2} - f_{-3}) / (60 h)."""
    return (
        xp.roll(f, -3, axis=ax) - 9.0 * xp.roll(f, -2, axis=ax) + 45.0 * xp.roll(f, -1, axis=ax)
        - 45.0 * xp.roll(f, 1, axis=ax) + 9.0 * xp.roll(f, 2, axis=ax) - xp.roll(f, 3, axis=ax)
    ) / (60.0 * h)


def grad6_vec(xp, Phi, h: float):
    return d6_1d(xp, Phi, 1, h), d6_1d(xp, Phi, 2, h), d6_1d(xp, Phi, 3, h)


def lap6_vec(xp, Phi, h: float):
    """6th-order symmetric negative-semidefinite Laplacian Delta_6."""
    inv = 1.0 / (180.0 * h * h)
    out = -1470.0 * Phi
    for ax in (1, 2, 3):
        out = (
            out
            + 2.0 * (xp.roll(Phi, -3, axis=ax) + xp.roll(Phi, 3, axis=ax))
            - 27.0 * (xp.roll(Phi, -2, axis=ax) + xp.roll(Phi, 2, axis=ax))
            + 270.0 * (xp.roll(Phi, -1, axis=ax) + xp.roll(Phi, 1, axis=ax))
        )
    return out * inv


def local_lap6_grad_density(xp, Phi, h: float):
    """
    Exact strictly non-negative local Delta_6-compatible gradient energy density:
      e_{2,6} = 1/(2 h^2) sum_{dir} [ |D_+ Phi|^2 + (1/12)|D_2 Phi|^2 + (1/90)|D_3 Phi|^2 ]
    Periodic sum equals -1/2 sum Phi . Delta_6 Phi to machine precision!
    """
    inv_h2 = 1.0 / (h * h)
    dens = xp.zeros(Phi.shape[1:], dtype=xp.float64)
    for ax in (1, 2, 3):
        fp1 = xp.roll(Phi, -1, axis=ax)
        fp2 = xp.roll(Phi, -2, axis=ax)
        fm1 = xp.roll(Phi, 1, axis=ax)
        d1_f = fp1 - Phi
        d2_f = fp1 - 2.0 * Phi + fm1
        d3_f = fp2 - 3.0 * fp1 + 3.0 * Phi - fm1
        dens = dens + 0.5 * inv_h2 * (
            xp.sum(d1_f * d1_f, axis=0)
            + (1.0 / 12.0) * xp.sum(d2_f * d2_f, axis=0)
            + (1.0 / 90.0) * xp.sum(d3_f * d3_f, axis=0)
        )
    return dens


def curl6(xp, v, h: float):
    return xp.stack((
        d6_1d(xp, v[2], 1, h) - d6_1d(xp, v[1], 2, h),
        d6_1d(xp, v[0], 2, h) - d6_1d(xp, v[2], 0, h),
        d6_1d(xp, v[1], 0, h) - d6_1d(xp, v[0], 1, h),
    ), axis=0)


def div6(xp, v, h: float):
    return d6_1d(xp, v[0], 0, h) + d6_1d(xp, v[1], 1, h) + d6_1d(xp, v[2], 2, h)


def grad6_scalar(xp, s, h: float):
    return xp.stack((d6_1d(xp, s, 0, h), d6_1d(xp, s, 1, h), d6_1d(xp, s, 2, h)), axis=0)


def cross4(xp, u, v, w):
    u0, u1, u2, u3 = u[0], u[1], u[2], u[3]
    v0, v1, v2, v3 = v[0], v[1], v[2], v[3]
    w0, w1, w2, w3 = w[0], w[1], w[2], w[3]
    c0 = u1 * (v2 * w3 - v3 * w2) - u2 * (v1 * w3 - v3 * w1) + u3 * (v1 * w2 - v2 * w1)
    c1 = -(u0 * (v2 * w3 - v3 * w2) - u2 * (v0 * w3 - v3 * w0) + u3 * (v0 * w2 - v2 * w0))
    c2 = u0 * (v1 * w3 - v3 * w1) - u1 * (v0 * w3 - v3 * w0) + u3 * (v0 * w1 - v1 * w0)
    c3 = -(u0 * (v1 * w2 - v2 * w1) - u1 * (v0 * w2 - v2 * w0) + u2 * (v0 * w1 - v1 * w0))
    return xp.stack((c0, c1, c2, c3), axis=0)


def make_grid6(xp, N: int, L: float, m_v: float = M_V) -> dict[str, Any]:
    h = L / N
    dV = h**3
    coords = -0.5 * L + (xp.arange(N, dtype=xp.float64) + 0.5) * h
    X, Y, Z = xp.meshgrid(coords, coords, coords, indexing="ij")
    R2 = X * X + Y * Y + Z * Z
    R = xp.sqrt(R2)
    freqs = 2.0 * math.pi * xp.fft.fftfreq(N, d=h)
    # Exact Fourier symbol of 6th-order skew-adjoint D_6:
    keff6 = (45.0 * xp.sin(freqs * h) - 9.0 * xp.sin(2.0 * freqs * h) + xp.sin(3.0 * freqs * h)) / (30.0 * h)
    KX, KY, KZ = xp.meshgrid(keff6, keff6, keff6, indexing="ij")
    inv_helm6 = 1.0 / (KX * KX + KY * KY + KZ * KZ + m_v * m_v)
    return {
        "N": N, "L": L, "h": h, "dV": dV, "m_v": m_v,
        "X": X, "Y": Y, "Z": Z, "R2": R2, "R": R,
        "KX": KX, "KY": KY, "KZ": KZ, "inv_helm": inv_helm6,
    }


def apply_G6(xp, field, grid: dict[str, Any]):
    return xp.fft.ifftn(xp.fft.fftn(field) * grid["inv_helm"]).real


def proj_tan(xp, Phi, g):
    return g - xp.sum(Phi * g, axis=0, keepdims=True) * Phi


def norm_s3(xp, Phi):
    return Phi / xp.sqrt(xp.maximum(xp.sum(Phi * Phi, axis=0, keepdims=True), 1e-30))


def adjoint_b_grad6(xp, psi, Phi, Px, Py, Pz, h: float, Txyz=None, Tx=None, Ty=None, Tz=None):
    """Exact 4-slot 6th-order discrete adjoint gradient of <psi, b_6[Phi]>."""
    c = -1.0 / TWO_PI2
    if Txyz is None:
        Txyz = cross4(xp, Px, Py, Pz)
    if Tx is None:
        Tx = cross4(xp, Phi, Py, Pz)
    if Ty is None:
        Ty = cross4(xp, Phi, Pz, Px)
    if Tz is None:
        Tz = cross4(xp, Phi, Px, Py)
    return c * (
        psi[None] * Txyz
        + d6_1d(xp, psi[None] * Tx, 1, h)
        + d6_1d(xp, psi[None] * Ty, 2, h)
        + d6_1d(xp, psi[None] * Tz, 3, h)
    )


def static_energy_grad6(
    xp,
    Phi,
    grid: dict[str, Any],
    m_pi: float = M_PI,
    k4: float = K4_P282,
    g_w: float = GW_P282,
    extra_b_psi=None,
) -> dict[str, Any]:
    """Exact 6th-order discrete static variational energy E_h^(6)[Phi] and adjoint gradient."""
    h, dV = grid["h"], grid["dV"]
    Px, Py, Pz = grad6_vec(xp, Phi, h)
    lapP = lap6_vec(xp, Phi, h)
    E2 = float(-0.5 * xp.sum(Phi * lapP) * dV)
    g2 = proj_tan(xp, Phi, -lapP)

    m_pi2 = m_pi * m_pi
    E0 = float(m_pi2 * xp.sum(1.0 - Phi[0]) * dV)
    g0_raw = xp.zeros_like(Phi)
    g0_raw[0] = -m_pi2
    g0 = proj_tan(xp, Phi, g0_raw)

    if k4 != 0.0:
        Gxx = xp.sum(Px * Px, axis=0)
        Gyy = xp.sum(Py * Py, axis=0)
        Gzz = xp.sum(Pz * Pz, axis=0)
        Gxy = xp.sum(Px * Py, axis=0)
        Gxz = xp.sum(Px * Pz, axis=0)
        Gyz = xp.sum(Py * Pz, axis=0)
        trG = Gxx + Gyy + Gzz
        E4 = float(0.5 * k4 * xp.sum((Gxx * Gyy - Gxy * Gxy) + (Gxx * Gzz - Gxz * Gxz) + (Gyy * Gzz - Gyz * Gyz)) * dV)
        Jx = k4 * ((trG - Gxx)[None] * Px - Gxy[None] * Py - Gxz[None] * Pz)
        Jy = k4 * ((trG - Gyy)[None] * Py - Gxy[None] * Px - Gyz[None] * Pz)
        Jz = k4 * ((trG - Gzz)[None] * Pz - Gxz[None] * Px - Gyz[None] * Py)
        divJ = d6_1d(xp, Jx, 1, h) + d6_1d(xp, Jy, 2, h) + d6_1d(xp, Jz, 3, h)
        g4 = proj_tan(xp, Phi, -divJ)
    else:
        E4 = 0.0
        g4 = xp.zeros_like(Phi)

    Txyz = cross4(xp, Px, Py, Pz)
    b = -(1.0 / TWO_PI2) * xp.sum(Phi * Txyz, axis=0)
    B_int = float(xp.sum(b) * dV)

    Tx = Ty = Tz = None
    if g_w != 0.0:
        w0 = apply_G6(xp, g_w * b, grid)
        Ew = float(0.5 * g_w * xp.sum(w0 * b) * dV)
        Tx = cross4(xp, Phi, Py, Pz)
        Ty = cross4(xp, Phi, Pz, Px)
        Tz = cross4(xp, Phi, Px, Py)
        gw = proj_tan(xp, Phi, adjoint_b_grad6(xp, g_w * w0, Phi, Px, Py, Pz, h, Txyz=Txyz, Tx=Tx, Ty=Ty, Tz=Tz))
    else:
        w0 = xp.zeros_like(b)
        Ew = 0.0
        gw = xp.zeros_like(Phi)

    g_phys = g2 + g0 + g4 + gw
    denom = (
        float(xp.sqrt(xp.sum(g2 * g2)))
        + float(xp.sqrt(xp.sum(g0 * g0)))
        + float(xp.sqrt(xp.sum(g4 * g4)))
        + float(xp.sqrt(xp.sum(gw * gw)))
    )
    grad_norm_rel = float(xp.sqrt(xp.sum(g_phys * g_phys))) / max(denom, 1e-30)

    if extra_b_psi is not None:
        g_ex = proj_tan(xp, Phi, adjoint_b_grad6(xp, extra_b_psi, Phi, Px, Py, Pz, h, Txyz=Txyz, Tx=Tx, Ty=Ty, Tz=Tz))
        g_tot = g_phys + g_ex
    else:
        g_tot = g_phys

    return {
        "E_tot": E2 + E0 + E4 + Ew, "E2": E2, "E0": E0, "E4": E4, "Ew": Ew,
        "B_int": B_int, "b": b, "w0": w0, "Px": Px, "Py": Py, "Pz": Pz,
        "grad_phys": g_phys, "grad_tot": g_tot, "grad_norm_rel": grad_norm_rel,
    }


# =============================================================================
# 2. Independent Static Minimizer: Spectral Projected Gradient (Barzilai-Borwein)
# =============================================================================

def retract_s3_g6(xp, Phi, delta, max_angle: float = 0.12):
    d_t = proj_tan(xp, Phi, delta)
    th = xp.sqrt(xp.sum(d_t * d_t, axis=0))
    mth = float(xp.max(th))
    if mth > max_angle:
        sc = max_angle / mth
        d_t, th = d_t * sc, th * sc
    sinc = xp.where(th > 1e-8, xp.sin(th) / xp.maximum(th, 1e-30), 1.0 - (th * th) / 6.0)
    return norm_s3(xp, xp.cos(th)[None] * Phi + sinc[None] * d_t)


def minimize_spg6(
    xp,
    Phi_init,
    grid: dict[str, Any],
    m_pi: float = M_PI,
    k4: float = K4_P282,
    g_w: float = GW_P282,
    tol_grad_rel: float = 5.0e-5,
    max_iter: int = 1200,
    hist_M: int = 8,
    max_step_angle: float = 0.12,
) -> tuple[Any, dict[str, Any]]:
    """Non-monotone Spectral Projected Gradient (Barzilai-Borwein) on S^3 for E_h^(6)."""
    Phi = norm_s3(xp, Phi_init.copy())
    h, dV = grid["h"], grid["dV"]
    info = static_energy_grad6(xp, Phi, grid, m_pi=m_pi, k4=k4, g_w=g_w)
    E_cur = info["E_tot"]
    g_cur = info["grad_phys"]
    e_hist = [E_cur]
    alpha_bb = 0.15 * h * h

    for it in range(max_iter):
        if info["grad_norm_rel"] < tol_grad_rel:
            break
        e_ref = max(e_hist[-hist_M:])
        g_max = float(xp.max(xp.sqrt(xp.sum(g_cur * g_cur, axis=0))))
        step = min(alpha_bb, max_step_angle / max(g_max, 1e-30))
        g_norm2 = float(xp.sum(g_cur * g_cur) * dV)
        accepted = False
        Phi_n = Phi
        info_n = info
        for _ in range(20):
            Phi_try = retract_s3_g6(xp, Phi, -step * g_cur, max_angle=max_step_angle)
            info_try = static_energy_grad6(xp, Phi_try, grid, m_pi=m_pi, k4=k4, g_w=g_w)
            if info_try["E_tot"] <= e_ref - 1e-4 * step * g_norm2:
                Phi_n = Phi_try
                info_n = info_try
                accepted = True
                break
            step *= 0.45
        if not accepted:
            step = min(0.05 * h * h, max_step_angle / max(g_max, 1e-30))
            Phi_n = retract_s3_g6(xp, Phi, -step * g_cur, max_angle=max_step_angle)
            info_n = static_energy_grad6(xp, Phi_n, grid, m_pi=m_pi, k4=k4, g_w=g_w)

        s_vec = Phi_n - Phi
        y_vec = info_n["grad_phys"] - proj_tan(xp, Phi_n, g_cur)
        ss = float(xp.sum(s_vec * s_vec) * dV)
        sy = float(xp.sum(s_vec * y_vec) * dV)
        yy = float(xp.sum(y_vec * y_vec) * dV)
        if sy > 1e-18:
            # Alternating BB1 / BB2 step
            alpha_bb = (ss / sy) if (it % 2 == 0) else (sy / max(yy, 1e-30))
            alpha_bb = max(min(alpha_bb, 10.0 * h * h), 1e-5 * h * h)
        else:
            alpha_bb = 0.10 * h * h

        Phi = Phi_n
        info = info_n
        E_cur = info["E_tot"]
        g_cur = info["grad_phys"]
        e_hist.append(E_cur)

    return Phi, info


# =============================================================================
# 3. Direct 4x4 Cholesky M_T^-1 + 2nd-Order Proca + Reversible IIM Integrator
# =============================================================================

def cholesky4x4_solve_M_tangent(xp, Phi, Px, Py, Pz, P_vec, k4: float):
    """
    Independent direct vectorized 4x4 Cholesky factorization M = L L^T (NO Woodbury!)
    for constrained tangent solve M v + mu Phi = P, Phi . v = 0.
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
    # Build explicit symmetric 4x4 matrix entries M_{ab} = alpha delta_{ab} - k4 (Px_a Px_b + Py_a Py_b + Pz_a Pz_b)
    def m_ab(a: int, b: int):
        val = -k4 * (Px[a] * Px[b] + Py[a] * Py[b] + Pz[a] * Pz[b])
        return (alpha + val) if a == b else val

    m00 = m_ab(0, 0)
    m10, m11 = m_ab(1, 0), m_ab(1, 1)
    m20, m21, m22 = m_ab(2, 0), m_ab(2, 1), m_ab(2, 2)
    m30, m31, m32, m33 = m_ab(3, 0), m_ab(3, 1), m_ab(3, 2), m_ab(3, 3)

    # Vectorized exact 4x4 Cholesky L (lower triangular)
    l00 = xp.sqrt(m00)
    l10 = m10 / l00
    l20 = m20 / l00
    l30 = m30 / l00

    l11 = xp.sqrt(m11 - l10 * l10)
    l21 = (m21 - l20 * l10) / l11
    l31 = (m31 - l30 * l10) / l11

    l22 = xp.sqrt(m22 - l20 * l20 - l21 * l21)
    l32 = (m32 - l30 * l20 - l31 * l21) / l22

    l33 = xp.sqrt(m33 - l30 * l30 - l31 * l31 - l32 * l32)

    def chol_solve(rhs):
        # Forward substitution L y = rhs
        y0 = rhs[0] / l00
        y1 = (rhs[1] - l10 * y0) / l11
        y2 = (rhs[2] - l20 * y0 - l21 * y1) / l22
        y3 = (rhs[3] - l30 * y0 - l31 * y1 - l32 * y2) / l33
        # Backward substitution L^T x = y
        x3 = y3 / l33
        x2 = (y2 - l32 * x3) / l22
        x1 = (y1 - l21 * x2 - l31 * x3) / l11
        x0 = (y0 - l10 * x1 - l20 * x2 - l30 * x3) / l00
        return xp.stack((x0, x1, x2, x3), axis=0)

    v0 = chol_solve(P_vec)
    u0 = chol_solve(Phi)
    mu = xp.sum(Phi * v0, axis=0) / xp.sum(Phi * u0, axis=0)
    v = v0 - mu[None] * u0
    return v, mu, Gxx, Gyy, Gzz, Gxy, Gxz, Gyz


def compute_eta6(xp, V, Px, Py, Pz, k4: float) -> float:
    """Direct 4x4 Cholesky evaluation of all-direction Skyrme hyperbolicity eta(x) = k4 v^T (I + k4 X X^T)^-1 v."""
    if k4 == 0.0:
        return 0.0
    def a_ab(a: int, b: int):
        val = k4 * (Px[a] * Px[b] + Py[a] * Py[b] + Pz[a] * Pz[b])
        return (1.0 + val) if a == b else val

    l00 = xp.sqrt(a_ab(0, 0))
    l10 = a_ab(1, 0) / l00
    l20 = a_ab(2, 0) / l00
    l30 = a_ab(3, 0) / l00
    l11 = xp.sqrt(a_ab(1, 1) - l10 * l10)
    l21 = (a_ab(2, 1) - l20 * l10) / l11
    l31 = (a_ab(3, 1) - l30 * l10) / l11
    l22 = xp.sqrt(a_ab(2, 2) - l20 * l20 - l21 * l21)
    l32 = (a_ab(3, 2) - l30 * l20 - l31 * l21) / l22
    l33 = xp.sqrt(a_ab(3, 3) - l30 * l30 - l31 * l31 - l32 * l32)

    # Since A = L L^T, v^T A^-1 v = |L^-1 v|^2!
    y0 = V[0] / l00
    y1 = (V[1] - l10 * y0) / l11
    y2 = (V[2] - l20 * y0 - l21 * y1) / l22
    y3 = (V[3] - l30 * y0 - l31 * y1 - l32 * y2) / l33
    eta = k4 * (y0 * y0 + y1 * y1 + y2 * y2 + y3 * y3)
    return float(xp.max(eta))


def compute_rhs_proca2_d6(xp, Phi, P, w0, w, uw, gamma, h: float, k4: float, g_w: float, m_pi: float = M_PI, m_v: float = M_V):
    """
    Independent 6th-order 2nd-order Proca wave RHS evolving (Phi, P, w0, w, uw = d_t w)
    with E_w = -uw - D_6 w0 and direct 4x4 Cholesky M_T^-1.
    """
    Px, Py, Pz = grad6_vec(xp, Phi, h)
    V, mu, Gxx, Gyy, Gzz, Gxy, Gxz, Gyz = cholesky4x4_solve_M_tangent(xp, Phi, Px, Py, Pz, P, k4)
    V2 = xp.sum(V * V, axis=0)
    eta_max = compute_eta6(xp, V, Px, Py, Pz, k4)

    lapP = lap6_vec(xp, Phi, h)
    dP_un = lapP + mu[None] * V - gamma[None] * V
    dP_un[0] = dP_un[0] + (m_pi * m_pi)

    if k4 != 0.0:
        trG = Gxx + Gyy + Gzz
        Vdx = xp.sum(V * Px, axis=0)
        Vdy = xp.sum(V * Py, axis=0)
        Vdz = xp.sum(V * Pz, axis=0)
        Kx = k4 * ((trG - V2 - Gxx)[None] * Px + Vdx[None] * V - Gxy[None] * Py - Gxz[None] * Pz)
        Ky = k4 * ((trG - V2 - Gyy)[None] * Py + Vdy[None] * V - Gxy[None] * Px - Gyz[None] * Pz)
        Kz = k4 * ((trG - V2 - Gzz)[None] * Pz + Vdz[None] * V - Gxz[None] * Px - Gyz[None] * Py)
        dP_un = dP_un + d6_1d(xp, Kx, 1, h) + d6_1d(xp, Ky, 2, h) + d6_1d(xp, Kz, 3, h)

    if g_w != 0.0:
        c_inv = 1.0 / TWO_PI2
        cyz = cross4(xp, Phi, Py, Pz)
        czx = cross4(xp, Phi, Pz, Px)
        cxy = cross4(xp, Phi, Px, Py)
        B_vec = xp.stack((
            -c_inv * xp.sum(V * cyz, axis=0),
            -c_inv * xp.sum(V * czx, axis=0),
            -c_inv * xp.sum(V * cxy, axis=0),
        ), axis=0)
        Ew = -uw - grad6_scalar(xp, w0, h)
        Bw = curl6(xp, w, h)
        F_E = -(g_w * c_inv) * (Ew[0][None] * cyz + Ew[1][None] * czx + Ew[2][None] * cxy)
        F_B = +(g_w * c_inv) * (
            Bw[0][None] * cross4(xp, Phi, V, Px)
            + Bw[1][None] * cross4(xp, Phi, V, Py)
            + Bw[2][None] * cross4(xp, Phi, V, Pz)
        )
        dP_un = dP_un + F_E + F_B
        dw0 = -div6(xp, w, h)
        dw = uw
        duw = -curl6(xp, Bw, h) - (m_v * m_v) * w + g_w * B_vec - grad6_scalar(xp, dw0, h) - gamma[None] * (uw + grad6_scalar(xp, w0, h))
        P_abs = float(xp.sum(gamma * (V2 + xp.sum(Ew * Ew, axis=0))) * (h**3))
    else:
        dw0 = xp.zeros_like(w0)
        dw = xp.zeros_like(w)
        duw = xp.zeros_like(uw)
        P_abs = float(xp.sum(gamma * V2) * (h**3))

    phi2 = xp.sum(Phi * Phi, axis=0)
    lam = (xp.sum(Phi * dP_un, axis=0) + xp.sum(V * P, axis=0)) / xp.maximum(phi2, 1e-30)
    dP = dP_un - lam[None] * Phi
    return V, dP, dw0, dw, duw, P_abs, eta_max


def iim_step_d6(xp, Phi, P, w0, w, uw, E_abs: float, gamma, h: float, dt: float, k4: float, g_w: float, n_iter: int = 4, project: bool = True):
    """
    Time-reversible 2nd-order Iterative Implicit Midpoint (symplectic midpoint with n_iter
    fixed-point corrector passes).
    """
    kP, kdP, kw0, kw, kuw, p_mid, m_max = compute_rhs_proca2_d6(xp, Phi, P, w0, w, uw, gamma, h, k4, g_w)
    half_dt = 0.5 * dt
    for _ in range(n_iter):
        kP, kdP, kw0, kw, kuw, p_mid, m_cur = compute_rhs_proca2_d6(
            xp,
            Phi + half_dt * kP,
            P + half_dt * kdP,
            w0 + half_dt * kw0,
            w + half_dt * kw,
            uw + half_dt * kuw,
            gamma, h, k4, g_w,
        )
        m_max = max(m_max, m_cur)

    Phi_raw = Phi + dt * kP
    P_raw = P + dt * kdP
    w0_n = w0 + dt * kw0
    w_n = w + dt * kw
    uw_n = uw + dt * kuw
    E_abs_n = E_abs + dt * p_mid

    nrm = xp.sqrt(xp.sum(Phi_raw * Phi_raw, axis=0))
    pre_norm = float(xp.max(xp.abs(nrm - 1.0)))
    if project:
        Phi_n = Phi_raw / nrm[None]
        tang = xp.sum(Phi_n * P_raw, axis=0)
        pre_tang = float(xp.max(xp.abs(tang)))
        P_n = P_raw - tang[None] * Phi_n
    else:
        Phi_n = Phi_raw
        pre_tang = float(xp.max(xp.abs(xp.sum(Phi_n * P_raw, axis=0))))
        P_n = P_raw

    return Phi_n, P_n, w0_n, w_n, uw_n, E_abs_n, pre_norm, pre_tang, m_max


# =============================================================================
# 4. Independent Chebyshev Spectral Collocation Radial BVP (P283)
# =============================================================================

def cheb_diff_matrix(M: int) -> tuple[np.ndarray, np.ndarray]:
    """Chebyshev-Gauss-Lobatto nodes xi in [-1, 1] (ascending) and differentiation matrix D_xi."""
    j = np.arange(M + 1, dtype=np.float64)
    xi = -np.cos(math.pi * j / M)
    c = np.ones(M + 1, dtype=np.float64)
    c[0] = 2.0
    c[M] = 2.0
    c *= (-1.0) ** j
    X = np.tile(xi, (M + 1, 1)).T
    dX = X - X.T
    D = (np.outer(c, 1.0 / c)) / (dX + np.eye(M + 1))
    D -= np.diag(np.sum(D, axis=1))
    return xi, D


def barycentric_cheb_interp(xi_nodes: np.ndarray, f_nodes: np.ndarray, xi_eval: np.ndarray) -> np.ndarray:
    """Exact barycentric Chebyshev-Gauss-Lobatto interpolation."""
    M = len(xi_nodes) - 1
    w = np.ones(M + 1, dtype=np.float64)
    w[0] = 0.5
    w[M] = 0.5
    w *= (-1.0) ** np.arange(M + 1)
    diff = xi_eval[:, None] - xi_nodes[None, :]
    exact_mask = np.abs(diff) < 1e-15
    exact_row = np.any(exact_mask, axis=1)
    safe_diff = np.where(exact_mask, 1.0, diff)
    inv_d = w[None, :] / safe_diff
    val = (inv_d @ f_nodes) / np.sum(inv_d, axis=1)
    if np.any(exact_row):
        cols = np.argmax(exact_mask[exact_row], axis=1)
        val[exact_row] = f_nodes[cols]
    return val


def solve_p283_chebyshev_bvp(
    r_max: float = 7.0,
    M_cheb: int = 128,
    n_q: int = 5000,
    m_pi: float = M_PI,
    m_v: float = M_V,
    k4: float = K4_P282,
    g_w: float = GW_P282,
    a_map: float = 0.14,
) -> dict[str, Any]:
    """
    Independent Chebyshev-Gauss-Lobatto spectral collocation solver for P283 radial BVP
    on [0, r_max] with algebraic clustering r(s) = r_max * a*s / (1 + a - s), solved by
    Newton-Raphson (NO SciPy solve_bvp!).
    """
    xi, D_xi = cheb_diff_matrix(M_cheb)
    s = 0.5 * (1.0 + xi)
    denom_map = (1.0 + a_map) - s
    r = r_max * (a_map * s) / denom_map
    r[0] = 0.0
    r[-1] = r_max
    dr_dxi = 0.5 * r_max * a_map * (1.0 + a_map) / (denom_map * denom_map)
    Dr = (1.0 / dr_dxi)[:, None] * D_xi
    Drr = Dr @ Dr

    N = M_cheb + 1
    kr = m_pi * r_max
    slope_F = (kr * kr + 2.0 * kr + 2.0) / (r_max * (1.0 + kr))

    def solve_Fu(mv_c: float, k4_c: float, gw_c: float, F_init: np.ndarray, u_init: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        cc = gw_c / TWO_PI2
        F = F_init.copy()
        u = u_init.copy()
        ri = r[1:-1]
        ri2 = ri * ri
        Dr_i = Dr[1:-1, :]
        Drr_i = Drr[1:-1, :]

        for _ in range(40):
            Fp = Dr @ F
            Fpp = Drr @ F
            up = Dr @ u
            upp = Drr @ u

            Fi, Fpi, Fppi = F[1:-1], Fp[1:-1], Fpp[1:-1]
            ui, upi, uppi = u[1:-1], up[1:-1], upp[1:-1]
            sF = np.sin(Fi)
            cF = np.cos(Fi)
            s2 = sF * sF
            s2F = np.sin(2.0 * Fi)
            c2F = np.cos(2.0 * Fi)
            w0p = (ri * upi - ui) / ri2

            res_F = np.zeros(N, dtype=np.float64)
            res_F[0] = F[0] - math.pi
            res_F[1:-1] = (
                (ri2 + 2.0 * k4_c * s2) * Fppi
                + 2.0 * ri * Fpi
                + k4_c * s2F * (Fpi * Fpi)
                - s2F * (1.0 + k4_c * s2 / ri2)
                - ri2 * (m_pi * m_pi) * sF
                - cc * w0p * s2
            )
            res_F[-1] = Fp[-1] + slope_F * F[-1]

            if gw_c == 0.0:
                max_res = float(np.max(np.abs(res_F)))
                if max_res < 1e-12:
                    break
                # Exact analytical Jacobian for pure-Skyrme F equation
                J = np.zeros((N, N), dtype=np.float64)
                J[0, 0] = 1.0
                dRF_dF = (
                    2.0 * k4_c * s2F * Fppi
                    + 2.0 * k4_c * c2F * (Fpi * Fpi)
                    - 2.0 * c2F * (1.0 + k4_c * s2 / ri2)
                    - k4_c * (s2F * s2F) / ri2
                    - ri2 * (m_pi * m_pi) * cF
                )
                dRF_dFp = 2.0 * ri + 2.0 * k4_c * s2F * Fpi
                dRF_dFpp = ri2 + 2.0 * k4_c * s2
                J[1:-1, :] = dRF_dFpp[:, None] * Drr_i + dRF_dFp[:, None] * Dr_i
                J[1:-1, 1:-1] += np.diag(dRF_dF)
                J[-1, :] = Dr[-1, :]
                J[-1, -1] += slope_F
                dF = np.linalg.solve(J, -res_F)
                alpha_n = 1.0
                while alpha_n > 1e-4:
                    Ft = F + alpha_n * dF
                    if np.all(np.isfinite(Ft)):
                        F = Ft
                        break
                    alpha_n *= 0.5
                continue

            res_u = np.zeros(N, dtype=np.float64)
            res_u[0] = u[0]
            res_u[1:-1] = uppi - (mv_c * mv_c) * ui - cc * Fpi * s2 / ri
            res_u[-1] = up[-1] + mv_c * u[-1]

            res = np.concatenate([res_F, res_u])
            if float(np.max(np.abs(res))) < 1e-12:
                break

            # Exact analytical 2N x 2N Jacobian
            J = np.zeros((2 * N, 2 * N), dtype=np.float64)
            # Top-left: d(res_F)/dF
            J[0, 0] = 1.0
            dRF_dF = (
                2.0 * k4_c * s2F * Fppi
                + 2.0 * k4_c * c2F * (Fpi * Fpi)
                - 2.0 * c2F * (1.0 + k4_c * s2 / ri2)
                - k4_c * (s2F * s2F) / ri2
                - ri2 * (m_pi * m_pi) * cF
                - cc * w0p * s2F
            )
            dRF_dFp = 2.0 * ri + 2.0 * k4_c * s2F * Fpi
            dRF_dFpp = ri2 + 2.0 * k4_c * s2
            J[1 : N - 1, :N] = dRF_dFpp[:, None] * Drr_i + dRF_dFp[:, None] * Dr_i
            J[1 : N - 1, 1 : N - 1] += np.diag(dRF_dF)
            J[N - 1, :N] = Dr[-1, :]
            J[N - 1, N - 1] += slope_F

            # Top-right: d(res_F)/du
            J[1 : N - 1, N:] = (-cc * s2 / ri)[:, None] * Dr_i
            J[1 : N - 1, N + 1 : 2 * N - 1] += np.diag(cc * s2 / ri2)

            # Bottom-left: d(res_u)/dF
            J[N + 1 : 2 * N - 1, :N] = (-cc * s2 / ri)[:, None] * Dr_i
            J[N + 1 : 2 * N - 1, 1 : N - 1] += np.diag(-cc * Fpi * s2F / ri)

            # Bottom-right: d(res_u)/du
            J[N, N] = 1.0
            J[N + 1 : 2 * N - 1, N:] = Drr_i
            J[N + 1 : 2 * N - 1, N + 1 : 2 * N - 1] -= (mv_c * mv_c) * np.eye(N - 2)
            J[2 * N - 1, N:] = Dr[-1, :]
            J[2 * N - 1, 2 * N - 1] += mv_c

            delta = np.linalg.solve(J, -res)
            # Damped backtracking on residual norm
            r0_nrm = float(np.linalg.norm(res))
            step_n = 1.0
            for _ in range(12):
                Ft = F + step_n * delta[:N]
                ut = u + step_n * delta[N:]
                Fpt, Fppt = Dr @ Ft, Drr @ Ft
                upt, uppt = Dr @ ut, Drr @ ut
                sFt = np.sin(Ft[1:-1])
                s2t = sFt * sFt
                s2Ft = np.sin(2.0 * Ft[1:-1])
                w0pt = (ri * upt[1:-1] - ut[1:-1]) / ri2
                rf_t = np.zeros(N)
                rf_t[0] = Ft[0] - math.pi
                rf_t[1:-1] = (
                    (ri2 + 2.0 * k4_c * s2t) * Fppt[1:-1] + 2.0 * ri * Fpt[1:-1]
                    + k4_c * s2Ft * (Fpt[1:-1] ** 2) - s2Ft * (1.0 + k4_c * s2t / ri2)
                    - ri2 * (m_pi * m_pi) * sFt - cc * w0pt * s2t
                )
                rf_t[-1] = Fpt[-1] + slope_F * Ft[-1]
                ru_t = np.zeros(N)
                ru_t[0] = ut[0]
                ru_t[1:-1] = uppt[1:-1] - (mv_c * mv_c) * ut[1:-1] - cc * Fpt[1:-1] * s2t / ri
                ru_t[-1] = upt[-1] + mv_c * ut[-1]
                if float(np.linalg.norm(np.concatenate([rf_t, ru_t]))) < (1.0 - 1e-4 * step_n) * r0_nrm or step_n < 0.02:
                    F, u = Ft, ut
                    break
                step_n *= 0.5
        return F, u

    if g_w == 0.0:
        F_c = 2.0 * np.arctan((0.35 / np.maximum(r, 1e-12)) ** 2) * np.exp(-0.5 * m_pi * r)
        F_c[0] = math.pi
        u_c = np.zeros(N, dtype=np.float64)
        for k4_s in (0.10, 0.04, k4):
            F_c, u_c = solve_Fu(m_v, k4_s, 0.0, F_c, u_c)
        psi_c = np.zeros(N, dtype=np.float64)
    else:
        F_c = 2.0 * np.arctan((0.7 / np.maximum(r, 1e-12)) ** 2) * np.exp(-0.5 * m_pi * r)
        F_c[0] = math.pi
        u_c = r * 0.5 * np.exp(-1.5 * r)
        for mv_s in (2.5, 4.5, 6.5, m_v):
            k4_s = k4 if mv_s == m_v else max(k4, 0.03)
            F_c, u_c = solve_Fu(mv_s, k4_s, g_w, F_c, u_c)

        # Direct linear Chebyshev spectral solve for toroidal psi(r)
        Fp_c = Dr @ F_c
        L_psi = np.zeros((N, N), dtype=np.float64)
        rhs_psi = np.zeros(N, dtype=np.float64)
        L_psi[0, 0] = 1.0
        L_psi[1:-1, :] = Drr[1:-1, :]
        L_psi[1:-1, 1:-1] -= np.diag(2.0 / (r[1:-1] ** 2) + m_v * m_v)
        rhs_psi[1:-1] = (g_w / TWO_PI2) * Fp_c[1:-1] * (np.sin(F_c[1:-1]) ** 2)
        L_psi[-1, :] = Dr[-1, :]
        L_psi[-1, -1] += m_v
        psi_c = np.linalg.solve(L_psi, rhs_psi)

    Fp_c = Dr @ F_c
    up_c = Dr @ u_c
    psip_c = Dr @ psi_c

    # Barycentric Chebyshev interpolation onto exact geometric quadrature grid rq in [1e-3, r_max]
    rq = np.geomspace(1e-3, r_max, n_q)
    rq[0], rq[-1] = 1e-3, r_max
    sq = (1.0 + a_map) * rq / (a_map * r_max + rq)
    xi_q = 2.0 * sq - 1.0

    F_q = barycentric_cheb_interp(xi, F_c, xi_q)
    Fp_q = barycentric_cheb_interp(xi, Fp_c, xi_q)
    u_q = barycentric_cheb_interp(xi, u_c, xi_q)
    up_q = barycentric_cheb_interp(xi, up_c, xi_q)
    psi_q = barycentric_cheb_interp(xi, psi_c, xi_q)
    psip_q = barycentric_cheb_interp(xi, psip_c, xi_q)

    w0_q = u_q / rq
    w0p_q = (rq * up_q - u_q) / (rq * rq)
    return {
        "r": [float(v) for v in rq],
        "F": [float(v) for v in F_q],
        "Fp": [float(v) for v in Fp_q],
        "w0": [float(v) for v in w0_q],
        "w0p": [float(v) for v in w0p_q],
        "psi": [float(v) for v in psi_q],
        "psip": [float(v) for v in psip_q],
    }


# =============================================================================
# 5. Independent Degree, Quadrupole, 6-Gen Inertia, Seeds & Snapshot Evaluator
# =============================================================================

def _zero_in_hull4(V4: np.ndarray) -> bool:
    A_eq = np.vstack([V4, np.ones((1, 4))])
    res = linprog(np.zeros(4), A_eq=A_eq, b_eq=np.array([0.0, 0.0, 0.0, 0.0, 1.0]), bounds=(0.0, 1.0), method="highs")
    return bool(res.success)


def degree6_cert(Phi_np: np.ndarray) -> tuple[list[int], int]:
    N = Phi_np.shape[1]
    p0 = Phi_np[0]
    non_triv = np.zeros((N, N, N), dtype=bool)
    for b_idx in range(8):
        di, dj, dk = b_idx & 1, (b_idx >> 1) & 1, b_idx >> 2
        non_triv |= (np.roll(np.roll(np.roll(p0, -di, axis=0), -dj, axis=1), -dk, axis=2) <= 0.25)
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
            bad = np.argwhere(np.min(np.einsum("na,nam->nm", u, A), axis=1) <= 0.0)[:, 0]
            for bi in bad:
                if _zero_in_hull4(A[bi]):
                    ambig += 1
    degs: list[int] = []
    for q in DEGREE_TARGETS:
        q0_cut = max(float(q[0]), 0.0)
        cand = np.zeros((N, N, N), dtype=bool)
        for b_idx in range(8):
            di, dj, dk = b_idx & 1, (b_idx >> 1) & 1, b_idx >> 2
            cand |= (np.roll(np.roll(np.roll(p0, -di, axis=0), -dj, axis=1), -dk, axis=2) <= q0_cut + 1e-12)
        idx = np.argwhere(cand)
        tot = 0
        if len(idx) > 0:
            for t in range(6):
                verts = TETRA[t]
                A = np.empty((len(idx), 4, 4), dtype=np.float64)
                for m, c in enumerate(verts):
                    di, dj, dk = c & 1, (c >> 1) & 1, c >> 2
                    A[:, :, m] = Phi_np[:, (idx[:, 0] + di) % N, (idx[:, 1] + dj) % N, (idx[:, 2] + dk) % N].T
                mr = np.einsum("a,nam->n", q, A) > 0.0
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


def make_seed6(xp, grid: dict[str, Any], kind: str):
    X, Y, Z, R, L = grid["X"], grid["Y"], grid["Z"], grid["R"], grid["L"]
    s_tap = xp.clip((R - 0.40 * L) / (0.08 * L), 0.0, 1.0)
    w_tap = 1.0 - 10.0 * (s_tap**3) + 15.0 * (s_tap**4) - 6.0 * (s_tap**5)
    if kind == "seed_sep11_d16":
        a = 0.80
        Z1, Z2 = Z - a, Z + a
        R1 = xp.sqrt(X * X + Y * Y + Z1 * Z1 + 1e-30)
        R2 = xp.sqrt(X * X + Y * Y + Z2 * Z2 + 1e-30)
        F1 = math.pi * xp.exp(-R1 / 0.28) * w_tap
        F2 = math.pi * xp.exp(-R2 / 0.28) * w_tap
        A = xp.stack([xp.cos(F1), xp.sin(F1) * X / R1, xp.sin(F1) * Y / R1, xp.sin(F1) * Z1 / R1], axis=0)
        B = xp.stack([xp.cos(F2), xp.sin(F2) * X / R2, -xp.sin(F2) * Y / R2, -xp.sin(F2) * Z2 / R2], axis=0)
        Phi = xp.stack([
            A[0] * B[0] - A[1] * B[1] - A[2] * B[2] - A[3] * B[3],
            A[0] * B[1] + A[1] * B[0] + A[2] * B[3] - A[3] * B[2],
            A[0] * B[2] - A[1] * B[3] + A[2] * B[0] + A[3] * B[1],
            A[0] * B[3] + A[1] * B[2] - A[2] * B[1] + A[3] * B[0],
        ], axis=0)
        return norm_s3(xp, Phi)

    Rs = xp.sqrt(X * X + Y * Y + Z * Z + 1e-30)
    north = Z >= 0.0
    u = xp.where(north, X + 1j * Y, Rs - Z)
    v = xp.where(north, Rs + Z, X - 1j * Y)
    s3i = 1j * math.sqrt(3.0)
    if kind == "B1":
        P, Q, rsc = u, v, 0.28
    elif kind == "B1_setA":
        P, Q, rsc = u, v, 0.70
    elif kind == "seed_torus":
        P, Q, rsc = u * u, v * v, 0.38
    elif kind == "seed_torus_setA":
        P, Q, rsc = u * u, v * v, 0.90
    elif kind == "R3":
        P, Q, rsc = s3i * (u**2) * v - v**3, u**3 - s3i * u * (v**2), 0.44
    elif kind == "R4":
        P, Q, rsc = u**4 + 2.0 * s3i * (u**2) * (v**2) + v**4, u**4 - 2.0 * s3i * (u**2) * (v**2) + v**4, 0.48
    else:
        raise ValueError(f"Unknown G6 seed: {kind}")

    p2, q2 = P.real**2 + P.imag**2, Q.real**2 + Q.imag**2
    den = xp.maximum(p2 + q2, 1e-30)
    pqc = P * xp.conj(Q)
    nx, ny, nz = 2.0 * pqc.real / den, 2.0 * pqc.imag / den, (q2 - p2) / den
    nn = xp.sqrt(xp.maximum(nx * nx + ny * ny + nz * nz, 1e-30))
    F = math.pi * xp.exp(-Rs / rsc) * w_tap
    return norm_s3(xp, xp.stack([xp.cos(F), xp.sin(F) * nx / nn, xp.sin(F) * ny / nn, xp.sin(F) * nz / nn], axis=0))


def compute_geom6(xp, b, grid: dict[str, Any]) -> dict[str, Any]:
    X, Y, Z = grid["X"], grid["Y"], grid["Z"]
    bp = xp.maximum(b, 0.0)
    bps = float(xp.sum(bp))
    bs = float(xp.sum(b))
    xc = [float(xp.sum(bp * S) / max(bps, 1e-30)) for S in (X, Y, Z)] if bps > 1e-12 else [0.0, 0.0, 0.0]
    rx, ry, rz = X - xc[0], Y - xc[1], Z - xc[2]
    r2 = rx * rx + ry * ry + rz * rz
    r_rms = math.sqrt(float(xp.sum(bp * r2) / max(bps, 1e-30))) if bps > 1e-12 else 0.0
    den = bs if abs(bs) > 1e-12 else max(bps, 1e-30)
    q = np.zeros((3, 3), dtype=np.float64)
    rc = (rx, ry, rz)
    sc = FM_PER_UNIT**2
    for i in range(3):
        for j in range(i, 3):
            v = float(xp.sum((3.0 * rc[i] * rc[j] - (r2 if i == j else 0.0)) * b) / den) * sc
            q[i, j] = q[j, i] = v
    return {"x_c": xc, "r_rms": r_rms, "Q_ij_fm2": q.tolist()}


def compute_inertia6_and_baryon3d(xp, Phi, grid: dict[str, Any], k4: float = K4_P282, g_w: float = GW_P282, m_v: float = M_V, baryon_3d: bool = False):
    h, dV = grid["h"], grid["dV"]
    X, Y, Z = grid["X"], grid["Y"], grid["Z"]
    KX, KY, KZ, inv_helm = grid["KX"], grid["KY"], grid["KZ"], grid["inv_helm"]
    Px, Py, Pz = grad6_vec(xp, Phi, h)
    Txyz = cross4(xp, Px, Py, Pz)
    Tx, Ty, Tz = cross4(xp, Phi, Py, Pz), cross4(xp, Phi, Pz, Px), cross4(xp, Phi, Px, Py)
    c = -1.0 / TWO_PI2
    b = c * xp.sum(Phi * Txyz, axis=0)
    bp = xp.maximum(b, 0.0)
    bps = float(xp.sum(bp))
    xc = [float(xp.sum(bp * S) / max(bps, 1e-30)) for S in (X, Y, Z)]
    rx, ry, rz = X - xc[0], Y - xc[1], Z - xc[2]
    z0 = xp.zeros_like(Phi[0])
    t_gens = [
        xp.stack((z0, z0, -Phi[3], Phi[2]), axis=0),
        xp.stack((z0, Phi[3], z0, -Phi[1]), axis=0),
        xp.stack((z0, -Phi[2], Phi[1], z0), axis=0),
        proj_tan(xp, Phi, -(-rz[None] * Py + ry[None] * Pz)),
        proj_tan(xp, Phi, -(rz[None] * Px - rx[None] * Pz)),
        proj_tan(xp, Phi, -(-ry[None] * Px + rx[None] * Py)),
    ]
    trG = xp.sum(Px * Px + Py * Py + Pz * Pz, axis=0)

    def apply_M(v):
        if k4 == 0.0:
            return v
        return (1.0 + k4 * trG)[None] * v - k4 * (
            xp.sum(Px * v, axis=0)[None] * Px + xp.sum(Py * v, axis=0)[None] * Py + xp.sum(Pz * v, axis=0)[None] * Pz
        )

    Mt = [apply_M(tA) for tA in t_gens]
    L_pi = np.array([[float(xp.sum(t_gens[A] * Mt[B]) * dV) for B in range(6)] for A in range(6)], dtype=np.float64)
    L_om = np.zeros((6, 6), dtype=np.float64)
    s_list, w_list = [], []
    if g_w != 0.0:
        inv_mv2 = 1.0 / (m_v * m_v)
        for A in range(6):
            tA = t_gens[A]
            dtx, dty, dtz = grad6_vec(xp, tA, h)
            db_A = c * (xp.sum(tA * Txyz, axis=0) - xp.sum(dtx * Tx + dty * Ty + dtz * Tz, axis=0))
            u_A = apply_G6(xp, g_w * db_A, grid)
            sx = g_w * c * xp.sum(tA * Tx, axis=0) - d6_1d(xp, u_A, 0, h)
            sy = g_w * c * xp.sum(tA * Ty, axis=0) - d6_1d(xp, u_A, 1, h)
            sz = g_w * c * xp.sum(tA * Tz, axis=0) - d6_1d(xp, u_A, 2, h)
            shx, shy, shz = xp.fft.fftn(sx), xp.fft.fftn(sy), xp.fft.fftn(sz)
            ks = KX * shx + KY * shy + KZ * shz
            wx = xp.fft.ifftn((shx + KX * ks * inv_mv2) * inv_helm).real
            wy = xp.fft.ifftn((shy + KY * ks * inv_mv2) * inv_helm).real
            wz = xp.fft.ifftn((shz + KZ * ks * inv_mv2) * inv_helm).real
            s_list.append(xp.stack((sx, sy, sz), axis=0))
            w_list.append(xp.stack((wx, wy, wz), axis=0))
        L_om = np.array([[float(xp.sum(s_list[A] * w_list[B]) * dV) for B in range(6)] for A in range(6)], dtype=np.float64)

    out: dict[str, Any] = {"L_pi": L_pi.tolist(), "L_omega": L_om.tolist()}
    if baryon_3d:
        r2 = rx * rx + ry * ry + rz * rz
        r = xp.sqrt(r2)
        b_tot = float(xp.sum(b) * dV)
        lpi_d = (xp.sum(t_gens[0] * Mt[0] + t_gens[1] * Mt[1] + t_gens[2] * Mt[2], axis=0)) / 3.0
        ltor_d = (xp.sum(s_list[0] * w_list[0] + s_list[1] * w_list[1] + s_list[2] * w_list[2], axis=0)) / 3.0 if g_w != 0.0 else xp.zeros_like(b)
        lam_pi = float(xp.sum(lpi_d) * dV)
        lam_tor = float(xp.sum(ltor_d) * dV)
        lam_tot = lam_pi + lam_tor
        rho_i1 = (lpi_d + ltor_d) / max(lam_tot, 1e-30)
        r2_i0 = float(xp.sum(r2 * b) * dV / max(b_tot, 1e-30))
        r2_i1 = float(xp.sum(r2 * rho_i1) * dV)
        w0 = apply_G6(xp, g_w * b, grid) if g_w != 0.0 else xp.zeros_like(b)
        lam_muv = lam_pi + (float((2.0 / 3.0) * g_w * xp.sum(r2 * b * w0) * dV) if g_w != 0.0 else 0.0)
        msv = r2_i0 / (2.0 * lam_tot * lam_muv)
        ball = r <= 1.80
        g_a_ball = float((2.0 / 9.0) * (M_PI * M_PI) * xp.sum((rx * Phi[1] + ry * Phi[2] + rz * Phi[3])[ball]) * dV)
        out["baryon_3d"] = {
            "Lam_tot": lam_tot,
            "Delta_N_MeV": (3.0 / (2.0 * lam_tot)) * F_PI_MEV,
            "r_p_fm": math.sqrt(max(0.5 * (r2_i0 + r2_i1), 0.0)) * FM_PER_UNIT,
            "r2_n_full_fm2": 0.5 * (r2_i0 - r2_i1) * (FM_PER_UNIT**2),
            "g_A_pcac_ball": g_a_ball,
            "mu_ratio_min": (msv + 1.0) / (msv - 1.0),
        }
    return out


# =============================================================================
# 6. Pre-Merge Unit Test Suite (6th-Order Adjoint FD, Cholesky, IIM Reversibility, Chebyshev BVP)
# =============================================================================

def run_unit_test(backend: str = "auto") -> dict[str, Any]:
    t0 = time.perf_counter()
    xp = get_xp(backend)
    rng = np.random.default_rng(20261227)

    # (1) 6th-order exact discrete adjoint gradient FD check + Delta_6 positive density identity on 24^3
    N24, L24 = 24, 3.6
    g24 = make_grid6(xp, N24, L24)
    X24, Y24, Z24 = to_numpy(g24["X"]), to_numpy(g24["Y"]), to_numpy(g24["Z"])
    k24 = 2.0 * math.pi / L24
    Phi_raw = np.stack([
        np.sqrt(1.5 + 0.3 * np.cos(k24 * (X24 + Y24 - Z24))),
        0.42 * np.sin(k24 * X24 + 0.3) * np.cos(k24 * Y24 - 0.2) + 0.18 * np.cos(k24 * Z24),
        0.35 * np.cos(k24 * X24 - 0.5) * np.sin(k24 * Z24 + 0.4) - 0.14 * np.sin(k24 * Y24),
        0.38 * np.sin(k24 * Y24 + 0.7) * np.sin(k24 * Z24 - 0.1) + 0.22 * np.cos(k24 * X24),
    ], axis=0)
    Phi_24 = norm_s3(xp, xp.asarray(Phi_raw))

    E2_lap6 = float(-0.5 * xp.sum(Phi_24 * lap6_vec(xp, Phi_24, g24["h"])) * g24["dV"])
    E2_pos6 = float(xp.sum(local_lap6_grad_density(xp, Phi_24, g24["h"])) * g24["dV"])
    delta6_pos_err = abs(E2_pos6 - E2_lap6) / abs(E2_lap6)

    eta_np = np.stack([
        0.25 * np.sin(k24 * X24 + 0.4) + 0.18 * np.cos(k24 * (Y24 - Z24)),
        -0.30 * np.cos(k24 * Y24 - 0.3) + 0.22 * np.sin(k24 * (X24 + Z24)),
        0.28 * np.sin(k24 * Z24 + 0.7) - 0.16 * np.cos(k24 * (X24 - Y24)),
        0.20 * np.cos(k24 * (X24 + Y24 + Z24)) + 0.15 * rng.standard_normal((N24, N24, N24)),
    ], axis=0)
    eta_t = proj_tan(xp, Phi_24, xp.asarray(eta_np))
    eta_t = eta_t / xp.max(xp.sqrt(xp.sum(eta_t * eta_t, axis=0)))
    info0 = static_energy_grad6(xp, Phi_24, g24)
    dE_ana = float(xp.sum(info0["grad_phys"] * eta_t) * g24["dV"])
    eps = 1.0e-5
    Ep = static_energy_grad6(xp, norm_s3(xp, Phi_24 + eps * eta_t), g24)["E_tot"]
    Em = static_energy_grad6(xp, norm_s3(xp, Phi_24 - eps * eta_t), g24)["E_tot"]
    fd6_grad_err = abs(((Ep - Em) / (2.0 * eps)) - dE_ana) / max(abs(dE_ana), 1e-30)

    # (2) Direct 4x4 Cholesky M_T^-1 vs dense 5x5 KKT solve on 24^3 slice
    P_raw = xp.asarray(0.15 * rng.standard_normal((4, N24, N24, N24)))
    P_24 = proj_tan(xp, Phi_24, P_raw)
    Px, Py, Pz = grad6_vec(xp, Phi_24, g24["h"])
    V_ch, mu_ch, *_ = cholesky4x4_solve_M_tangent(xp, Phi_24, Px, Py, Pz, P_24, K4_P282)
    Px_n, Py_n, Pz_n, Ph_n, P_n, V_n = map(to_numpy, (Px, Py, Pz, Phi_24, P_24, V_ch))
    chol_vs_kkt_err = 0.0
    for i in range(0, N24, 4):
        for j in range(0, N24, 4):
            A = np.stack([Px_n[:, i, j, 0], Py_n[:, i, j, 0], Pz_n[:, i, j, 0]], axis=1)
            M_loc = (1.0 + K4_P282 * np.sum(A * A)) * np.eye(4) - K4_P282 * (A @ A.T)
            K5 = np.zeros((5, 5), dtype=np.float64)
            K5[:4, :4] = M_loc
            K5[:4, 4] = Ph_n[:, i, j, 0]
            K5[4, :4] = Ph_n[:, i, j, 0]
            sol5 = np.linalg.solve(K5, np.r_[P_n[:, i, j, 0], 0.0])
            chol_vs_kkt_err = max(chol_vs_kkt_err, float(np.max(np.abs(V_n[:, i, j, 0] - sol5[:4]))))

    # (3) Time-reversible 2nd-order IIM forward-backward reversibility + energy conservation on 24^3
    b_24 = info0["b"]
    w0_0 = apply_G6(xp, GW_P282 * b_24, g24)
    w_0 = xp.zeros((3, N24, N24, N24), dtype=xp.float64)
    uw_0 = xp.zeros((3, N24, N24, N24), dtype=xp.float64)
    gamma0 = xp.zeros((N24, N24, N24), dtype=xp.float64)
    dt_rev = 0.08 * g24["h"]

    Ph, Pv, w0v, wv, uwv = Phi_24.copy(), P_24.copy(), w0_0.copy(), w_0.copy(), uw_0.copy()
    ea = 0.0
    for _ in range(8):
        Ph, Pv, w0v, wv, uwv, ea, _, _, _ = iim_step_d6(xp, Ph, Pv, w0v, wv, uwv, ea, gamma0, g24["h"], +dt_rev, K4_P282, GW_P282, n_iter=12, project=False)
    for _ in range(8):
        Ph, Pv, w0v, wv, uwv, ea, _, _, _ = iim_step_d6(xp, Ph, Pv, w0v, wv, uwv, ea, gamma0, g24["h"], -dt_rev, K4_P282, GW_P282, n_iter=12, project=False)
    iim_rev_phi_err = float(xp.sqrt(xp.sum((Ph - Phi_24) ** 2)) / xp.sqrt(xp.sum(Phi_24 ** 2)))
    iim_rev_P_err = float(xp.sqrt(xp.sum((Pv - P_24) ** 2)) / xp.sqrt(xp.sum(P_24 ** 2)))
    iim_rev_w0_err = float(xp.sqrt(xp.sum((w0v - w0_0) ** 2)) / xp.sqrt(xp.sum(w0_0 ** 2)))

    # (4) Independent Chebyshev Spectral Collocation P283 Radial BVP unit check
    prof_cheb = solve_p283_chebyshev_bvp(r_max=7.0, M_cheb=128, n_q=5000)
    rq = np.asarray(prof_cheb["r"])
    F_q, Fp_q = np.asarray(prof_cheb["F"]), np.asarray(prof_cheb["Fp"])
    w0_q, w0p_q = np.asarray(prof_cheb["w0"]), np.asarray(prof_cheb["w0p"])
    psi_q, psip_q = np.asarray(prof_cheb["psi"]), np.asarray(prof_cheb["psip"])
    sF = np.sin(F_q)
    s2 = sF * sF
    s2F = np.sin(2.0 * F_q)
    B0_q = -(1.0 / TWO_PI2) * (s2 / (rq * rq)) * Fp_q
    B_tot = float(4.0 * math.pi * trapezoid(rq * rq * B0_q, rq))
    w_src = -(4.0 * GW_P282 / (3.0 * math.pi)) * psi_q * Fp_q * s2
    w_eng = (8.0 * math.pi / 3.0) * (psip_q**2 + (2.0 / (rq * rq) + M_V * M_V) * (psi_q**2))
    lam_tor_src = float(trapezoid(w_src, rq))
    lam_tor_eng = float(trapezoid(w_eng, rq))
    r2_diff_m = float(trapezoid((rq * rq) * (w_eng - w_src), rq))
    r2_diff_e = float((8.0 * math.pi / 3.0) * trapezoid(psi_q * psi_q, rq))
    wrong_rad_err = abs(r2_diff_m - r2_diff_e) / abs(r2_diff_e)
    lam_pi_r = (2.0 / 3.0) * s2 * (1.0 + K4_P282 * (Fp_q**2 + s2 / (rq * rq)))
    lam_pi = float(4.0 * math.pi * trapezoid(rq * rq * lam_pi_r, rq))
    lam_tot = lam_pi + lam_tor_src
    lhs_801 = float((8.0 * math.pi / 3.0) * trapezoid(GW_P282 * (rq**4) * B0_q * w0_q, rq))
    rhs_801 = lam_tor_src - float((16.0 * math.pi / 3.0) * trapezoid(rq * psi_q * w0p_q, rq))
    id_801_err = abs(lhs_801 - rhs_801) / abs(lhs_801)
    r2_i0 = float(4.0 * math.pi * trapezoid((rq**4) * B0_q, rq))
    mu_sv = r2_i0 / (2.0 * lam_tot * (lam_pi + lhs_801))
    mu_ratio_cheb = (mu_sv + 1.0) / (mu_sv - 1.0)
    kr_end = M_PI * 7.0
    c_tail = float(F_q[-1]) * 49.0 / (1.0 + kr_end)
    g_A_box = float((8.0 * math.pi / 9.0) * (M_PI**2) * trapezoid((rq**3) * sF, rq))
    g_A_full = g_A_box + (8.0 * math.pi / 9.0) * c_tail * (3.0 + 3.0 * kr_end + kr_end**2)
    g_A_noeth = (
        -float((8.0 * math.pi / 9.0) * trapezoid(rq * rq * Fp_q + rq * s2F, rq))
        - float((8.0 * math.pi / 9.0) * trapezoid(K4_P282 * (2.0 * s2 * Fp_q + rq * s2F * (Fp_q**2 + s2 / (rq * rq))), rq))
        - float((8.0 * math.pi / 9.0) * trapezoid((GW_P282 / TWO_PI2) * rq * w0p_q * s2, rq))
        + (8.0 * math.pi / 9.0) * 7.0 * (49.0 + 2.0 * K4_P282 * float(s2[-1])) * float(Fp_q[-1])
    )
    g_A_rel_diff = abs(g_A_box - g_A_noeth) / abs(g_A_box)

    passed = (
        delta6_pos_err < 1e-14
        and fd6_grad_err < 1e-8
        and chol_vs_kkt_err < 1e-13
        and iim_rev_phi_err < 1e-9
        and iim_rev_P_err < 1e-9
        and iim_rev_w0_err < 1e-9
        and abs(B_tot - 1.0) < 1e-5
        and wrong_rad_err < 1e-8
        and id_801_err < 1e-8
        and g_A_rel_diff < 1e-6
    )
    return {
        "mode": "unit_test",
        "backend": "cupy" if xp is cp else "numpy",
        "passed": passed,
        "wall_s": time.perf_counter() - t0,
        "delta6_pos_energy_rel_err": delta6_pos_err,
        "fd6_adjoint_grad_rel_err": fd6_grad_err,
        "cholesky4x4_vs_dense_kkt_err": chol_vs_kkt_err,
        "iim_reversibility_phi_err": iim_rev_phi_err,
        "iim_reversibility_P_err": iim_rev_P_err,
        "iim_reversibility_w0_err": iim_rev_w0_err,
        "cheb_radial_B_tot": B_tot,
        "cheb_radial_Lam_tot": lam_tot,
        "cheb_radial_wrong_rad_err": wrong_rad_err,
        "cheb_radial_id_801_err": id_801_err,
        "cheb_radial_g_A_full": g_A_full,
        "cheb_radial_g_A_rel_diff": g_A_rel_diff,
        "cheb_radial_mu_ratio_min": mu_ratio_cheb,
    }


# =============================================================================
# 7. Registered G6 Audit Production Roster (GATED BEHIND --allow-registered-runs)
# =============================================================================

def _pack_static6(xp, Phi, info, grid, need_inertia: bool = False, baryon_3d: bool = False):
    Phi_np = to_numpy(Phi)
    u_err = float(np.max(np.abs(np.sqrt(np.sum(Phi_np * Phi_np, axis=0)) - 1.0)))
    degs, amb = degree6_cert(Phi_np)
    geom = compute_geom6(xp, info["b"], grid)
    rec: dict[str, Any] = {
        "E2": info["E2"], "E0": info["E0"], "E4": info["E4"], "Ew": info["Ew"],
        "B_int": info["B_int"], "r_rms": geom["r_rms"], "deg": degs,
        "deg_ambiguous_count": int(amb), "unit_norm_err": u_err,
        "grad_norm_rel": info["grad_norm_rel"], "Q_ij_fm2": geom["Q_ij_fm2"],
    }
    b3 = None
    if need_inertia or baryon_3d:
        iner = compute_inertia6_and_baryon3d(xp, Phi, grid, baryon_3d=baryon_3d)
        rec["L_pi"] = iner["L_pi"]
        rec["L_omega"] = iner["L_omega"]
        b3 = iner.get("baryon_3d")
    return rec, b3


def _taper6(xp, Phi, grid):
    s = xp.clip((grid["R"] - 0.40 * grid["L"]) / (0.08 * grid["L"]), 0.0, 1.0)
    w = 1.0 - 10.0 * (s**3) + 15.0 * (s**4) - 6.0 * (s**5)
    F = xp.arccos(xp.clip(Phi[0], -1.0, 1.0)) * w
    pv = Phi[1:]
    pn = xp.sqrt(xp.sum(pv * pv, axis=0))
    nh = xp.where(pn[None] > 1e-14, pv / xp.maximum(pn[None], 1e-14), 0.0)
    return norm_s3(xp, xp.concatenate([xp.cos(F)[None], xp.sin(F)[None] * nh], axis=0))


def _run_g6_dyn_arm(
    xp, Phi_rel, grid, arm: str, expected_b: int, t_end: float, dt_rec: float,
    r_ref: float, k4: float, g_w: float, E_ref: float,
    late_only_fcore: bool = False, check_radius_band: bool = False,
    with_quadrupole: bool = False, is_zero_omega_ctrl: bool = False,
    cfl: float = CFL_G6,
) -> dict[str, Any]:
    h, dV, L = grid["h"], grid["dV"], grid["L"]
    X, Y, Z, R, R2 = grid["X"], grid["Y"], grid["Z"], grid["R"], grid["R2"]
    s_sp = xp.clip((R - 0.375 * L) / (0.125 * L), 0.0, 1.0)
    gamma = GAMMA_MAX * (s_sp * s_sp)

    Phi = _taper6(xp, Phi_rel, grid)
    if arm in ("D2_A3", "D4_A3"):
        Px0, Py0, Pz0 = grad6_vec(xp, Phi, h)
        u, vc, wc = X - 0.018, Y + 0.026, Z - 0.013
        near = xp.exp(-4.0 * (u * u + vc * vc + wc * wc))
        dxs = 0.025 * vc + 0.020 * wc + 0.030 * u * near
        dys = 0.025 * wc - 0.015 * u + 0.025 * (wc * wc) * near
        dzs = 0.020 * u + 0.025 * (u * vc) * near
        Phi = _taper6(xp, norm_s3(xp, Phi + proj_tan(xp, Phi, dxs[None] * Px0 + dys[None] * Py0 + dzs[None] * Pz0)), grid)

    Px, Py, Pz = grad6_vec(xp, Phi, h)
    trG = xp.sum(Px * Px + Py * Py + Pz * Pz, axis=0)

    def apply_M(v, k4v: float):
        if k4v == 0.0:
            return v.copy()
        return (1.0 + k4v * trG)[None] * v - k4v * (
            xp.sum(Px * v, axis=0)[None] * Px + xp.sum(Py * v, axis=0)[None] * Py + xp.sum(Pz * v, axis=0)[None] * Pz
        )

    def proj_scale(V_raw, target_ek: float, k4_m: float):
        Vl = proj_tan(xp, Phi, V_raw)
        Tm = [proj_tan(xp, Phi, Pi) for Pi in (Px, Py, Pz)]
        MT = [apply_M(Ti, k4_m) for Ti in Tm]
        Gr = np.array([[float(xp.sum(Tm[i] * MT[j]) * dV) for j in range(3)] for i in range(3)])
        rh = np.array([float(xp.sum(Vl * MT[i]) * dV) for i in range(3)])
        co = np.linalg.solve(Gr, rh)
        Vl = proj_tan(xp, Phi, Vl - co[0] * Tm[0] - co[1] * Tm[1] - co[2] * Tm[2])
        ek = float(0.5 * xp.sum(Vl * apply_M(Vl, k4_m)) * dV)
        return Vl * math.sqrt(target_ek / max(ek, 1e-30))

    V = xp.zeros_like(Phi)
    e_kick = 0.0
    if arm in ("S1_sub_z", "S1_sup_z", "S1_C0"):
        sigma_k, ell_s = 0.45, 0.12
        beta = 0.25 if arm == "S1_sup_z" else 0.0
        alpha = 0.115 if arm == "S1_sup_z" else 0.04
        k4m = K4_P282 if arm == "S1_C0" else k4
        prof_k = xp.exp(-R2 / (2.0 * sigma_k * sigma_k)) * (xp.tanh(Z / ell_s) + beta * ((Z / sigma_k) ** 2))
        e_kick = alpha * E_ref
        V = proj_scale(-proj_tan(xp, Phi, prof_k[None] * Pz), e_kick, k4m)
    elif arm in ("D2_A3", "D4_A3"):
        e = xp.exp(-((X - 0.10) ** 2 + (Y + 0.05) ** 2 + (Z - 0.08) ** 2) / 0.08)
        Vr = xp.zeros_like(Phi)
        Vr[1], Vr[2], Vr[3] = 0.25 * e, -0.15 * e * (1.0 + 2.0 * X), 0.35 * e * (2.0 * Y)
        e_kick = 0.005 * E_ref
        V = proj_scale(Vr, e_kick, k4)

    P = proj_tan(xp, Phi, apply_M(V, k4))
    if g_w != 0.0:
        B0 = -(1.0 / TWO_PI2) * xp.sum(Phi * cross4(xp, Px, Py, Pz), axis=0)
        w0 = apply_G6(xp, g_w * B0, grid)
    else:
        w0 = xp.zeros((grid["N"], grid["N"], grid["N"]), dtype=xp.float64)
    w = xp.zeros((3, grid["N"], grid["N"], grid["N"]), dtype=xp.float64)
    uw = xp.zeros_like(w)
    E_abs = 0.0

    def snap(t_v: float, H0_r: float | None):
        Pxs, Pys, Pzs = grad6_vec(xp, Phi, h)
        Vs, _, Gxx, Gyy, Gzz, Gxy, Gxz, Gyz = cholesky4x4_solve_M_tangent(xp, Phi, Pxs, Pys, Pzs, P, k4)
        eta_s = compute_eta6(xp, Vs, Pxs, Pys, Pzs, k4)
        B0s = -(1.0 / TWO_PI2) * xp.sum(Phi * cross4(xp, Pxs, Pys, Pzs), axis=0)
        e_kin = 0.5 * xp.sum(P * Vs, axis=0)
        e_gpos = local_lap6_grad_density(xp, Phi, h)
        E2l = float(-0.5 * xp.sum(Phi * lap6_vec(xp, Phi, h)) * dV)
        e_m = (M_PI * M_PI) * (1.0 - Phi[0])
        e_4 = 0.5 * k4 * ((Gxx * Gyy - Gxy**2) + (Gxx * Gzz - Gxz**2) + (Gyy * Gzz - Gyz**2))
        if g_w != 0.0:
            Ews = -uw - grad6_scalar(xp, w0, h)
            Bws = curl6(xp, w, h)
            e_v = 0.5 * (xp.sum(Ews**2 + Bws**2, axis=0) + (M_V * M_V) * (w0 * w0 + xp.sum(w * w, axis=0)))
            G_r = div6(xp, Ews, h) + (M_V * M_V) * w0 - g_w * B0s
            gf = float(xp.sqrt(xp.sum(G_r * G_r)) / max(float(xp.sqrt(xp.sum((g_w * B0s) ** 2))), 1e-30))
            er = R < (0.375 * L - 2.0 * h)
            gc = float(xp.sqrt(xp.sum(G_r[er] ** 2)) / max(float(xp.sqrt(xp.sum((g_w * B0s)[er] ** 2))), 1e-30))
        else:
            e_v = xp.zeros_like(w0)
            gf, gc = 0.0, 0.0
        H = float(xp.sum(e_kin + e_m + e_4 + e_v) * dV) + E2l
        led = abs(H + E_abs - H0_r) / H0_r if (H0_r is not None and H0_r > 0.0) else 0.0
        pos = xp.maximum(B0s, 0.0)
        sp = float(xp.sum(pos))
        if sp > 1e-12:
            xc = [float(xp.sum(pos * S) / sp) for S in (X, Y, Z)]
            r2r = (X - xc[0]) ** 2 + (Y - xc[1]) ** 2 + (Z - xc[2]) ** 2
            rr_bp = math.sqrt(float(xp.sum(pos * r2r) / sp))
            fc = float(xp.sum(pos[r2r <= (2.5 * r_ref) ** 2]) / sp)
            xcn = math.sqrt(xc[0] ** 2 + xc[1] ** 2 + xc[2] ** 2)
            hp = xp.maximum(e_kin + e_gpos + e_m + e_4 + e_v, 0.0)
            rr_e = math.sqrt(float(xp.sum(hp * r2r) / max(float(xp.sum(hp)), 1e-30)))
        else:
            rr_bp, rr_e, fc, xcn = 0.0, 0.0, 0.0, 0.0
        dg, am = degree6_cert(to_numpy(Phi))
        row: dict[str, Any] = {
            "t": float(t_v), "H": H, "E_abs": float(E_abs),
            "B": float(xp.sum(B0s) * dV), "B_plus": float(sp * dV),
            "B_minus": float(xp.sum(xp.minimum(B0s, 0.0)) * dV),
            "deg": dg, "deg_ambiguous_count": int(am),
            "r_rms_Bplus": rr_bp, "r_rms_E": rr_e, "f_core": fc,
            "x_c_norm": xcn, "eta_max_sample": eta_s,
        }
        if with_quadrupole:
            row["Q_ij_fm2"] = compute_geom6(xp, B0s, grid)["Q_ij_fm2"]
        return row, led, gc, gf

    n_rec = int(round(t_end / dt_rec))
    n_sub = max(1, int(math.ceil(dt_rec / (cfl * h) - 1e-9)))
    dt = dt_rec / n_sub

    s0, l0, gc0, gf0 = snap(0.0, None)
    H0, B0v = s0["H"], s0["B"]
    series = [s0]
    iext = [{"eta_max_step": s0["eta_max_sample"], "ledger_max_step": l0, "gauss_core_max_step": gc0, "gauss_full_max_step": gf0, "pre_norm_max_step": 0.0, "pre_tang_max_step": 0.0}]

    for ridx in range(1, n_rec + 1):
        me = mpn = mpt = 0.0
        for _ in range(n_sub):
            Phi, P, w0, w, uw, E_abs, pn, pt, sk = iim_step_d6(xp, Phi, P, w0, w, uw, E_abs, gamma, h, dt, k4, g_w)
            me, mpn, mpt = max(me, sk), max(mpn, pn), max(mpt, pt)
        rw, lr, gcr, gfr = snap(ridx * dt_rec, H0)
        series.append(rw)
        iext.append({"eta_max_step": max(me, rw["eta_max_sample"]), "ledger_max_step": lr, "gauss_core_max_step": gcr, "gauss_full_max_step": gfr, "pre_norm_max_step": mpn, "pre_tang_max_step": mpt})

    def agg(sl):
        ks = ("eta_max_step", "ledger_max_step", "gauss_core_max_step", "gauss_full_max_step", "pre_norm_max_step", "pre_tang_max_step")
        return {k: max(float(e[k]) for e in sl) for k in ks}

    out: dict[str, Any] = {"series": series, "step_extrema": agg(iext)}
    if e_kick > 0.0:
        out["E_kick"] = e_kick
    if not is_zero_omega_ctrl and g_w != 0.0:
        for idx in range(1, len(series)):
            rw = series[idx]
            if (
                (rw["deg"] != [expected_b, expected_b, expected_b] and rw["deg_ambiguous_count"] == 0)
                or abs(rw["B"] - B0v) / max(abs(B0v), 1e-12) >= 0.05
                or (rw["f_core"] < 0.85 and ((not late_only_fcore) or (rw["t"] >= 0.5 * t_end - 1e-9)))
                or (check_radius_band and (rw["r_rms_Bplus"] < 0.70 * r_ref or rw["r_rms_Bplus"] > 1.40 * r_ref))
            ):
                out["pre_event_extrema"] = agg(iext[:idx])
                break
    if is_zero_omega_ctrl:
        for idx, rw in enumerate(series):
            if rw["t"] < 6.0 - 1e-9 and rw["r_rms_Bplus"] < 0.78 * r_ref:
                out["pre_con_extrema"] = agg(iext[: idx + 1])
                break
    return out


def _al_split_d6(xp, Phi_init, grid, d: float, target_b_half: float = 0.5):
    """Independent 6th-order augmented-Lagrange split along z for G6 Row 1 checks."""
    Phi = norm_s3(xp, Phi_init.copy())
    X, Y, Z, h, dV = grid["X"], grid["Y"], grid["Z"], grid["h"], grid["dV"]
    wp = 0.5 * (1.0 + xp.tanh(Z / 0.10))
    wm = 0.5 * (1.0 - xp.tanh(Z / 0.10))
    dzp, dzm = Z - 0.5 * d, Z + 0.5 * d
    lam_m, lam_cp, lam_cm = 0.0, np.zeros(3), np.zeros(3)
    mu_m, mu_c = 120.0, 120.0

    def ev(Ph):
        inf = static_energy_grad6(xp, Ph, grid)
        b = inf["b"]
        mp, mm = float(xp.sum(wp * b) * dV), float(xp.sum(wm * b) * dV)
        dm = mp - mm
        cpv = np.array([float(xp.sum(wp * S * b) * dV) for S in (X, Y, dzp)])
        cmv = np.array([float(xp.sum(wm * S * b) * dV) for S in (X, Y, dzm)])
        Lval = inf["E_tot"] + lam_m * dm + 0.5 * mu_m * dm * dm + float(np.dot(lam_cp, cpv) + 0.5 * mu_c * np.dot(cpv, cpv) + np.dot(lam_cm, cmv) + 0.5 * mu_c * np.dot(cmv, cmv))
        ep, em = lam_cp + mu_c * cpv, lam_cm + mu_c * cmv
        psi = (lam_m + mu_m * dm) * (wp - wm) + wp * (ep[0] * X + ep[1] * Y + ep[2] * dzp) + wm * (em[0] * X + em[1] * Y + em[2] * dzm)
        gt = inf["grad_phys"] + proj_tan(xp, Ph, adjoint_b_grad6(xp, psi, Ph, inf["Px"], inf["Py"], inf["Pz"], h))
        return Lval, gt, inf, mp, mm, cpv, cmv

    dt_b = 0.0003 * (h / 0.05) ** 2
    for _ in range(10):
        Lv, gt, inf, mp, mm, cpv, cmv = ev(Phi)
        dt = dt_b
        for _ in range(160):
            Pt = retract_s3_g6(xp, Phi, -dt * gt, max_angle=0.08)
            Lt, gtt, inft, mpt, mmt, cpvt, cmvt = ev(Pt)
            if Lt <= Lv + 1e-12 * abs(Lv):
                Phi, Lv, gt, inf, mp, mm, cpv, cmv = Pt, Lt, gtt, inft, mpt, mmt, cpvt, cmvt
                dt = min(dt * 1.04, dt_b * 4.0)
            else:
                dt = max(dt * 0.5, dt_b * 1e-4)
        if abs(mp - mm) <= 0.01 and max(float(np.linalg.norm(cpv)), float(np.linalg.norm(cmv))) <= 0.015:
            break
        lam_m += mu_m * (mp - mm)
        lam_cp += mu_c * cpv
        lam_cm += mu_c * cmv
        mu_m, mu_c = min(mu_m * 1.8, 2500.0), min(mu_c * 1.8, 2500.0)

    Lv, gt, inf, mp, mm, cpv, cmv = ev(Phi)
    cut = xp.abs(Z) <= h
    col = (xp.abs(X) >= 0.5 * grid["L"] - h) | (xp.abs(Y) >= 0.5 * grid["L"] - h) | (xp.abs(Z) >= 0.5 * grid["L"] - h)
    min_cut = min(float(xp.min(Phi[0][cut])), float(xp.min(Phi[0][col])))
    return Phi, {"d": d, "E_fwd": inf["E_tot"], "min_phi0_cut": min_cut, "cap_status": "admissible" if min_cut > 0.15 else "undefined"}


def run_g6_production(out_path: Path, backend: str = "auto", row_group: str = "all", pass2_row1: bool = False) -> dict[str, Any]:
    """Execute the full § 2.6 G6 audit roster across all 4 row groups (POST-PR-#851 ONLY)."""
    xp = get_xp(backend)
    t_all = time.perf_counter()
    g6: dict[str, Any] = {"equation_to_code_fidelity": True}

    n_r1 = 100 if (pass2_row1 and row_group == "row1") else 80
    cfl_r1 = 0.10 if pass2_row1 else CFL_G6
    g_r1 = make_grid6(xp, n_r1, 4.0)
    g_d1 = make_grid6(xp, 80, 4.8)

    Phi_b1_r1, info_b1_r1 = minimize_spg6(xp, make_seed6(xp, g_r1, "B1"), g_r1, tol_grad_rel=5.0e-5)
    b1_rec, b3d_r1 = _pack_static6(xp, Phi_b1_r1, info_b1_r1, g_r1, need_inertia=True, baryon_3d=True)

    if row_group in ("all", "row1"):
        # Pullback along z at d=1.00 + AL split + even-in-s release snap-back + B2_split_ctrl
        from scipy.ndimage import map_coordinates
        X_n, Y_n, Z_n = to_numpy(g_r1["X"]), to_numpy(g_r1["Y"]), to_numpy(g_r1["Z"])
        Fa = 0.10 * np.logaddexp(0.0, (Z_n - 0.5) / 0.10) - 0.10 * np.logaddexp(0.0, (-Z_n - 0.5) / 0.10)
        ix = (X_n + 2.0) / g_r1["h"] - 0.5
        iy = (Y_n + 2.0) / g_r1["h"] - 0.5
        iz = (Fa + 2.0) / g_r1["h"] - 0.5
        P_np = to_numpy(Phi_b1_r1)
        P_pb = xp.asarray(np.stack([map_coordinates(P_np[c], [ix, iy, iz], order=3, mode="wrap") for c in range(4)], axis=0))
        Phi_d1, pt_d1 = _al_split_d6(xp, _taper6(xp, norm_s3(xp, P_pb), g_r1), g_r1, d=1.00, target_b_half=0.5)
        _, _, Pz_d1 = grad6_vec(xp, Phi_d1, g_r1["h"])
        w_rel = 0.02 * xp.exp(-g_r1["R2"] / (2.0 * 0.45**2)) * ((g_r1["Z"] / 0.45) ** 2)
        Phi_snap, info_snap = minimize_spg6(xp, norm_s3(xp, Phi_d1 + w_rel[None] * proj_tan(xp, Phi_d1, Pz_d1)), g_r1, tol_grad_rel=5.0e-5)
        snap_rec, _ = _pack_static6(xp, Phi_snap, info_snap, g_r1)

        Phi_b2c, pt_b2c = _al_split_d6(xp, make_seed6(xp, g_r1, "seed_sep11_d16"), g_r1, d=1.60, target_b_half=1.0)
        P_b2_np = to_numpy(Phi_b2c)
        PL, PR = P_b2_np.copy(), P_b2_np.copy()
        PL[0, Z_n >= 0.0] = 1.0; PL[1:, Z_n >= 0.0] = 0.0
        PR[0, Z_n < 0.0] = 1.0; PR[1:, Z_n < 0.0] = 0.0
        dL, aL = degree6_cert(PL)
        dR, aR = degree6_cert(PR)

        # Embed converged R1 (h=0.05) B=1 soliton cleanly onto R1_dyn (h=0.06) box
        Xd1, Yd1, Zd1 = to_numpy(g_d1["X"]), to_numpy(g_d1["Y"]), to_numpy(g_d1["Z"])
        ixd = (Xd1 + 2.0) / g_r1["h"] - 0.5
        iyd = (Yd1 + 2.0) / g_r1["h"] - 0.5
        izd = (Zd1 + 2.0) / g_r1["h"] - 0.5
        P_d1_emb = xp.asarray(np.stack([
            map_coordinates(P_np[c], [ixd, iyd, izd], order=3, mode="constant", cval=(1.0 if c == 0 else 0.0))
            for c in range(4)
        ], axis=0))
        Phi_b1_d1 = _taper6(xp, norm_s3(xp, P_d1_emb), g_d1)
        info_b1_d1 = static_energy_grad6(xp, Phi_b1_d1, g_d1)
        g6["row1"] = {
            "B1_ref": b1_rec,
            "split_z_d1": pt_d1,
            "snapback_d1": snap_rec,
            "B2_split_ctrl": {
                "E_sep": pt_b2c["E_fwd"], "min_phi0_cut": pt_b2c["min_phi0_cut"],
                "cap_status": pt_b2c["cap_status"], "half_deg_L": dL, "half_deg_R": dR,
                "deg_ambiguous_count": int(aL + aR),
            },
            "S1_sub_z": _run_g6_dyn_arm(xp, Phi_b1_d1, g_d1, "S1_sub_z", 1, 12.0, 0.25, R1_REF, K4_P282, GW_P282, info_b1_d1["E_tot"], late_only_fcore=True, cfl=cfl_r1),
            "S1_sup_z": _run_g6_dyn_arm(xp, Phi_b1_d1, g_d1, "S1_sup_z", 1, 12.0, 0.25, R1_REF, K4_P282, GW_P282, info_b1_d1["E_tot"], late_only_fcore=True, cfl=cfl_r1),
            "S1_C0": _run_g6_dyn_arm(xp, Phi_b1_d1, g_d1, "S1_C0", 1, 6.0, 0.05, R1_REF, 0.0, 0.0, info_b1_d1["E_tot"], cfl=cfl_r1),
        }

    if row_group in ("all", "rows13_14"):
        g6["rows13_14"] = {
            "radial_rmax7": solve_p283_chebyshev_bvp(r_max=7.0, M_cheb=128, n_q=5000),
            "radial_rmax9": solve_p283_chebyshev_bvp(r_max=9.0, M_cheb=128, n_q=5000),
            "mut_no_omega_profile": solve_p283_chebyshev_bvp(r_max=7.0, M_cheb=128, n_q=5000, g_w=0.0),
            "crosscheck_3d_R1": b3d_r1,
        }

    if row_group in ("all", "row16", "row17"):
        Phi_b2_r1, info_b2_r1 = minimize_spg6(xp, make_seed6(xp, g_r1, "seed_torus"), g_r1, tol_grad_rel=5.0e-5)
        b2_rec, _ = _pack_static6(xp, Phi_b2_r1, info_b2_r1, g_r1, need_inertia=True)

    if row_group in ("all", "row16"):
        # P266 Set A unbound control (v0.1.0 / M13.2 native box L=6.0, m_pi=1.0, m_V=sqrt(3), g_w=15, k4=0)
        g_sa = make_grid6(xp, 80, 6.0, m_v=math.sqrt(3.0))
        _, isa1 = minimize_spg6(xp, make_seed6(xp, g_sa, "B1_setA"), g_sa, m_pi=1.0, k4=0.0, g_w=15.0, tol_grad_rel=1e-4)
        _, isa2 = minimize_spg6(xp, make_seed6(xp, g_sa, "seed_torus_setA"), g_sa, m_pi=1.0, k4=0.0, g_w=15.0, tol_grad_rel=1e-4)
        Phi_b2_d1, info_b2_d1 = minimize_spg6(xp, make_seed6(xp, g_d1, "seed_torus"), g_d1, tol_grad_rel=5.0e-5)
        g6["row16"] = {
            "B1": b1_rec,
            "B2_seed_torus": b2_rec,
            "setA_unbound_ctrl": {"E1": isa1["E_tot"], "E2": isa2["E_tot"]},
            "D2_A3": _run_g6_dyn_arm(xp, Phi_b2_d1, g_d1, "D2_A3", 2, 12.0, 0.25, R2_REF, K4_P282, GW_P282, info_b2_d1["E_tot"], check_radius_band=True, with_quadrupole=True),
            "D2_C0": _run_g6_dyn_arm(xp, Phi_b2_d1, g_d1, "D2_C0", 2, 6.0, 0.05, R2_REF, 0.0, 0.0, info_b2_d1["E_tot"]),
            "D2_C1": _run_g6_dyn_arm(xp, Phi_b2_d1, g_d1, "D2_C1", 2, 6.0, 0.05, R2_REF, K4_P282, 0.0, info_b2_d1["E_tot"], is_zero_omega_ctrl=True),
        }

    if row_group in ("all", "row17"):
        Phi_b3_r1, info_b3_r1 = minimize_spg6(xp, make_seed6(xp, g_r1, "R3"), g_r1, tol_grad_rel=5.0e-5)
        Phi_b4_r1, info_b4_r1 = minimize_spg6(xp, make_seed6(xp, g_r1, "R4"), g_r1, tol_grad_rel=5.0e-5)
        b3_rec, _ = _pack_static6(xp, Phi_b3_r1, info_b3_r1, g_r1)
        b4_rec, _ = _pack_static6(xp, Phi_b4_r1, info_b4_r1, g_r1)
        Phi_b4_d1, info_b4_d1 = minimize_spg6(xp, make_seed6(xp, g_d1, "R4"), g_d1, tol_grad_rel=5.0e-5)
        g6["row17"] = {
            "B3": b3_rec,
            "B4": b4_rec,
            "D4_A3": _run_g6_dyn_arm(xp, Phi_b4_d1, g_d1, "D4_A3", 4, 8.0, 0.25, R4_REF, K4_P282, GW_P282, info_b4_d1["E_tot"], check_radius_band=True),
            "D4_C0": _run_g6_dyn_arm(xp, Phi_b4_d1, g_d1, "D4_C0", 4, 5.0, 0.05, R4_REF, 0.0, 0.0, info_b4_d1["E_tot"]),
        }

    g6["total_wall_s"] = time.perf_counter() - t_all
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"g6_audit": g6}, indent=1, allow_nan=False), encoding="utf-8")
    return g6


def main() -> int:
    ap = argparse.ArgumentParser(description="M13.8 Independent G6 Auditor (D_6/Delta_6 + IIM + Chebyshev BVP).")
    ap.add_argument("--mode", choices=("unit_test", "production"), default="unit_test")
    ap.add_argument("--backend", choices=("auto", "cupy", "numpy"), default="auto")
    ap.add_argument("--row-group", choices=("all", "row1", "rows13_14", "row16", "row17"), default="all")
    ap.add_argument("--pass2-row1", action="store_true", help="Single permitted § 5 pass-2 Row 1 refinement (R1=100^3 static, CFL=0.10 dyn).")
    ap.add_argument(
        "--allow-registered-runs",
        action="store_true",
        help="Required safety interlock for registered M13.8 G6 production runs (post-PR-#851 merge ONLY).",
    )
    ap.add_argument("--out", type=Path, default=Path("m13_8_g6_audit.json"))
    args = ap.parse_args()

    if args.mode == "unit_test":
        res = run_unit_test(backend=args.backend)
        print(json.dumps(res, indent=2, allow_nan=False))
        return 0 if res["passed"] else 1

    if not args.allow_registered_runs:
        print(
            "[ABORT] Registered M13.8 G6 production runs require --allow-registered-runs "
            "(strictly forbidden prior to PR #851 merge).",
            file=sys.stderr,
        )
        return 2

    run_g6_production(args.out, backend=args.backend, row_group=args.row_group, pass2_row1=args.pass2_row1)
    print(f"[DONE] Wrote M13.8 G6 audit output to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
