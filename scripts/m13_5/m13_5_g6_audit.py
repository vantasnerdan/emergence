#!/usr/bin/env python3
"""
M13.5 Independent 2nd-Agent 6th-Order G6 Auditor (3D Boosted P282 + P273 Cross-Check)
=====================================================================================

100% independent implementation derived directly from m13_5_task_details.md.
Imports NOTHING from m13_5_primary.py or m13_5_p273.py!

Independent numerical design choices vs. primary solver:
  1. 6th-order periodic spatial discretization (D_6 skew-adjoint, Delta_6 symmetric
     negative-semidefinite, G_6 = (m_V^2 - D_6 . D_6)^-1).
  2. Direct 4x4 Cholesky factorization M = L L^T (NO Woodbury!) for both M_T^-1 and
     exact all-direction Skyrme hyperbolicity eta(x) = k4 |L_A^-1 v_T|^2.
  3. Eliminated 2nd-order Proca wave formulation evolving (w0, w, uw = d_t w) with
     E_w = -uw - D_6 w0 (NO first-order E_w evolution!).
  4. Time-reversible 2nd-order Iterative Implicit Midpoint (IIM, 4 corrector passes,
     exact chord-midpoint tangency lam = (Phi . dP_un + V . P) / |Phi|^2 from M13.8)
     at pinned native dt = 0.005 (1600 steps for T = 8.0).
  5. Independent Chebyshev-Gauss-Lobatto spectral collocation radial BVP (NO SciPy solve_bvp!).
  6. Independent P273 Sector B cross-check via direct SVD of Darboux matrix D (NO eigh!)
     and composite 64-point Gauss-Legendre quadrature (NO scipy.integrate.quad!).
  7. STRICT ZERO-PEEKING HOLD-OUT INTERLOCK: blocks any |v| in (0.55, 0.65) unless
     --allow-registered-runs is explicitly supplied.

Single-thread BLAS, deterministic, strict RFC-8259 JSON (allow_nan=False).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
import math
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Any

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.optimize import linprog

try:
    import cupy as cp  # type: ignore
    HAS_CUPY = True
except Exception:
    cp = None
    HAS_CUPY = False

# Pinned v0.2.1 P282 & P273 constants
F_PI_MEV = 92.4
M_PI = 139.57 / F_PI_MEV
M_V = 775.26 / F_PI_MEV
K4_P282 = 0.0189270
GW_P282 = 8.68840
TWO_PI2 = 2.0 * math.pi**2
R0_REF = 0.22790543003659547
DT_REC = 0.20
DT_G6 = 0.005

P282_SLAB_D_OVER_W = 2.0 * 2.579842965214274
P272_SLAB_D_OVER_W = 5.0209
M_MESS_W = 2.8
G0_YUKAWA = 0.01
W_LAMBDA = 10.0

HELDOUT_V_LO = 0.55
HELDOUT_V_HI = 0.65

TETRA = np.array(
    [[0, 1, 3, 7], [0, 1, 5, 7], [0, 2, 3, 7], [0, 2, 6, 7], [0, 4, 5, 7], [0, 4, 6, 7]],
    dtype=np.int64,
)
ORIENT = np.array([-1, 1, 1, -1, -1, 1], dtype=np.int64)
DEGREE_TARGETS = [
    np.array(q, dtype=np.float64) / np.linalg.norm(q)
    for q in ([-0.31, 0.52, 0.43, -0.67], [0.12, -0.71, 0.55, 0.41], [-0.83, 0.11, -0.37, 0.40])
]

# 5 G6 calibration runs (all N=100, L=4.0, T=8.0, dt=0.005; NO held-out v=0.60!)
G6_CALIBRATION_ROSTER: list[tuple[str, int, float, float, float, float]] = [
    ("G6_R1_v00", 100, 4.0, 8.0, 0.00, 1.0),
    ("G6_R1_v50", 100, 4.0, 8.0, 0.50, 1.0),
    ("G6_R1_v70", 100, 4.0, 8.0, 0.70, 1.0),
    ("G6_R1_v50_mag_drop", 100, 4.0, 8.0, 0.50, 0.0),
    ("G6_R1_v50_mag_flip", 100, 4.0, 8.0, 0.50, -1.0),
]

# 4 G6 registered held-out v = 0.60 runs (LOCKED behind --allow-registered-runs!)
G6_REGISTERED_ROSTER: list[tuple[str, int, float, float, float, float]] = [
    ("G6_R1_v00", 100, 4.0, 8.0, 0.00, 1.0),
    ("G6_R1_v60", 100, 4.0, 8.0, 0.60, 1.0),
    ("G6_R1_v60_mag_drop", 100, 4.0, 8.0, 0.60, 0.0),
    ("G6_R1_v60_mag_flip", 100, 4.0, 8.0, 0.60, -1.0),
]


def enforce_heldout_interlock(v: float, allow_registered_runs: bool) -> None:
    if HELDOUT_V_LO < abs(float(v)) < HELDOUT_V_HI and not allow_registered_runs:
        print(
            f"[BLOCKED] G6 speed v={v:.4f} lies in held-out prospective band ({HELDOUT_V_LO}, {HELDOUT_V_HI}). "
            f"Pass --allow-registered-runs ONLY after OpenWave pre-registration PR merges!",
            file=sys.stderr,
        )
        raise SystemExit(2)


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


def free_gpu_pool() -> None:
    gc.collect()
    if HAS_CUPY:
        cp.get_default_memory_pool().free_all_blocks()
        cp.get_default_pinned_memory_pool().free_all_blocks()


# =============================================================================
# 1. 6th-Order Periodic Spatial Operators (D_6, Delta_6, G_6)
# =============================================================================

def d6_1d(xp, f, ax: int, h: float):
    """6th-order skew-adjoint derivative D_6."""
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


def proj_tan(xp, Phi, g):
    phi2 = xp.maximum(xp.sum(Phi * Phi, axis=0, keepdims=True), 1e-30)
    return g - (xp.sum(Phi * g, axis=0, keepdims=True) / phi2) * Phi


def make_grid6(xp, N: int, L: float, m_v: float = M_V) -> dict[str, Any]:
    h = L / N
    dV = h**3
    coords = -0.5 * L + (xp.arange(N, dtype=xp.float64) + 0.5) * h
    X, Y, Z = xp.meshgrid(coords, coords, coords, indexing="ij")
    freqs = 2.0 * math.pi * xp.fft.fftfreq(N, d=h)
    keff6 = (45.0 * xp.sin(freqs * h) - 9.0 * xp.sin(2.0 * freqs * h) + xp.sin(3.0 * freqs * h)) / (30.0 * h)
    KX, KY, KZ = xp.meshgrid(keff6, keff6, keff6, indexing="ij")
    inv_helm6 = 1.0 / (KX * KX + KY * KY + KZ * KZ + m_v * m_v)
    ang_x = (2.0 * math.pi / L) * X
    ang_y = (2.0 * math.pi / L) * Y
    ang_z = (2.0 * math.pi / L) * Z
    return {
        "N": int(N), "L": float(L), "h": float(h), "dV": float(dV), "m_v": float(m_v),
        "X": X, "Y": Y, "Z": Z, "inv_helm": inv_helm6,
        "cos_x": xp.cos(ang_x), "sin_x": xp.sin(ang_x),
        "cos_y": xp.cos(ang_y), "sin_y": xp.sin(ang_y),
        "cos_z": xp.cos(ang_z), "sin_z": xp.sin(ang_z),
    }


def apply_G6(xp, field, grid: dict[str, Any]):
    return xp.ascontiguousarray(xp.fft.ifftn(xp.fft.fftn(field) * grid["inv_helm"]).real)


# =============================================================================
# 2. Direct 4x4 Cholesky M_T^-1, Cholesky eta(x), 2nd-Order Proca & Reversible IIM
# =============================================================================

def cholesky4x4_solve_M_tangent(xp, Phi, Px, Py, Pz, P_vec, k4: float):
    """Direct vectorized 4x4 Cholesky factorization M = L L^T (NO Woodbury!) for M v + mu Phi = P, Phi.v = 0."""
    Gxx = xp.sum(Px * Px, axis=0)
    Gyy = xp.sum(Py * Py, axis=0)
    Gzz = xp.sum(Pz * Pz, axis=0)
    Gxy = xp.sum(Px * Py, axis=0)
    Gxz = xp.sum(Px * Pz, axis=0)
    Gyz = xp.sum(Py * Pz, axis=0)
    if k4 == 0.0:
        phi2 = xp.maximum(xp.sum(Phi * Phi, axis=0), 1e-30)
        v = P_vec - (xp.sum(Phi * P_vec, axis=0) / phi2)[None] * Phi
        mu = xp.zeros_like(Phi[0])
        return v, mu, Gxx, Gyy, Gzz, Gxy, Gxz, Gyz

    alpha = 1.0 + k4 * (Gxx + Gyy + Gzz)

    def m_ab(a: int, b: int):
        val = -k4 * (Px[a] * Px[b] + Py[a] * Py[b] + Pz[a] * Pz[b])
        return (alpha + val) if a == b else val

    l00 = xp.sqrt(m_ab(0, 0))
    l10 = m_ab(1, 0) / l00
    l20 = m_ab(2, 0) / l00
    l30 = m_ab(3, 0) / l00

    l11 = xp.sqrt(m_ab(1, 1) - l10 * l10)
    l21 = (m_ab(2, 1) - l20 * l10) / l11
    l31 = (m_ab(3, 1) - l30 * l10) / l11

    l22 = xp.sqrt(m_ab(2, 2) - l20 * l20 - l21 * l21)
    l32 = (m_ab(3, 2) - l30 * l20 - l31 * l21) / l22

    l33 = xp.sqrt(m_ab(3, 3) - l30 * l30 - l31 * l31 - l32 * l32)

    def chol_solve(rhs):
        y0 = rhs[0] / l00
        y1 = (rhs[1] - l10 * y0) / l11
        y2 = (rhs[2] - l20 * y0 - l21 * y1) / l22
        y3 = (rhs[3] - l30 * y0 - l31 * y1 - l32 * y2) / l33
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


def compute_eta6_cholesky(xp, Phi, V, Px, Py, Pz, k4: float) -> float:
    """Direct 4x4 Cholesky evaluation of eta(x) = k4 v_T^T (I_4 + k4 X X^T)^-1 v_T with tangent jets."""
    if k4 == 0.0:
        return 0.0
    inv_nrm = 1.0 / xp.sqrt(xp.maximum(xp.sum(Phi * Phi, axis=0), 1e-30))
    Phat = Phi * inv_nrm[None]
    X0 = Px * inv_nrm[None]
    X0 = X0 - xp.sum(Phat * X0, axis=0, keepdims=True) * Phat
    X1 = Py * inv_nrm[None]
    X1 = X1 - xp.sum(Phat * X1, axis=0, keepdims=True) * Phat
    X2 = Pz * inv_nrm[None]
    X2 = X2 - xp.sum(Phat * X2, axis=0, keepdims=True) * Phat
    VT = V - xp.sum(Phat * V, axis=0, keepdims=True) * Phat

    def a_ab(a: int, b: int):
        val = k4 * (X0[a] * X0[b] + X1[a] * X1[b] + X2[a] * X2[b])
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

    y0 = VT[0] / l00
    y1 = (VT[1] - l10 * y0) / l11
    y2 = (VT[2] - l20 * y0 - l21 * y1) / l22
    y3 = (VT[3] - l30 * y0 - l31 * y1 - l32 * y2) / l33
    eta = k4 * (y0 * y0 + y1 * y1 + y2 * y2 + y3 * y3)
    return float(xp.max(eta))


def compute_rhs_proca2_d6(
    xp,
    Phi,
    P,
    w0,
    w,
    uw,
    h: float,
    k4: float = K4_P282,
    g_w: float = GW_P282,
    m_pi: float = M_PI,
    m_v: float = M_V,
    mag_sign: float = 1.0,
    compute_step_diag: bool = False,
):
    """
    Independent 6th-order 2nd-order Proca wave RHS evolving (Phi, P, w0, w, uw = d_t w)
    with E_w = -uw - D_6 w0, direct 4x4 Cholesky M_T^-1, and exact chord-midpoint tangency
    lam = (Phi . dP_un + V . P) / |Phi|^2. Only F_B is multiplied by mag_sign.
    """
    Px, Py, Pz = grad6_vec(xp, Phi, h)
    V, mu, Gxx, Gyy, Gzz, Gxy, Gxz, Gyz = cholesky4x4_solve_M_tangent(xp, Phi, Px, Py, Pz, P, k4)
    V2 = xp.sum(V * V, axis=0)
    eta_max = compute_eta6_cholesky(xp, Phi, V, Px, Py, Pz, k4)

    lapP = lap6_vec(xp, Phi, h)
    dP_un = lapP + mu[None] * V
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

    Ew = None
    Bw = None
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
        dP_un = dP_un + F_E
        if mag_sign != 0.0:
            F_B = (mag_sign * g_w * c_inv) * (
                Bw[0][None] * cross4(xp, Phi, V, Px)
                + Bw[1][None] * cross4(xp, Phi, V, Py)
                + Bw[2][None] * cross4(xp, Phi, V, Pz)
            )
            dP_un = dP_un + F_B
        dw0 = -div6(xp, w, h)
        dw = uw
        duw = -curl6(xp, Bw, h) - (m_v * m_v) * w + g_w * B_vec - grad6_scalar(xp, dw0, h)
    else:
        dw0 = xp.zeros_like(w0)
        dw = xp.zeros_like(w)
        duw = xp.zeros_like(uw)

    phi2 = xp.maximum(xp.sum(Phi * Phi, axis=0), 1e-30)
    lam = (xp.sum(Phi * dP_un, axis=0) + xp.sum(V * P, axis=0)) / phi2
    dP = dP_un - lam[None] * Phi

    step_diag = None
    if compute_step_diag:
        dV = h**3
        e_kin = 0.5 * xp.sum(P * V, axis=0)
        e_grad = -0.5 * xp.sum(Phi * lapP, axis=0)
        e_mass = (m_pi * m_pi) * (1.0 - Phi[0])
        e_4 = 0.5 * k4 * ((Gxx * Gyy - Gxy * Gxy) + (Gxx * Gzz - Gxz * Gxz) + (Gyy * Gzz - Gyz * Gyz))
        if g_w != 0.0:
            e_vec = 0.5 * (
                xp.sum(Ew * Ew, axis=0) + xp.sum(Bw * Bw, axis=0)
                + (m_v * m_v) * (w0 * w0 + xp.sum(w * w, axis=0))
            )
            ExB_z = Ew[0] * Bw[1] - Ew[1] * Bw[0]
            Pz_val = float(xp.sum(-xp.sum(P * Pz, axis=0) + ExB_z + (m_v * m_v) * w0 * w[2]) * dV)
            B0 = -(1.0 / TWO_PI2) * xp.sum(Phi * cross4(xp, Px, Py, Pz), axis=0)
            G_res = div6(xp, Ew, h) + (m_v * m_v) * w0 - g_w * B0
            src_l2 = float(xp.sqrt(xp.sum((g_w * B0) ** 2)))
            gg = float(xp.sqrt(xp.sum(G_res * G_res)) / max(src_l2, 1e-30))
        else:
            e_vec = xp.zeros_like(w0)
            Pz_val = float(xp.sum(-xp.sum(P * Pz, axis=0)) * dV)
            gg = 0.0
        H_val = float(xp.sum(e_kin + e_grad + e_mass + e_4 + e_vec) * dV)
        step_diag = (H_val, Pz_val, gg)

    return V, dP, dw0, dw, duw, eta_max, step_diag


def iim_step_d6(
    xp,
    Phi,
    P,
    w0,
    w,
    uw,
    h: float,
    dt: float,
    k4: float = K4_P282,
    g_w: float = GW_P282,
    mag_sign: float = 1.0,
    n_iter: int = 4,
    project: bool = True,
    compute_step_diag: bool = True,
):
    """
    Time-reversible 2nd-order Iterative Implicit Midpoint (symplectic midpoint with n_iter
    fixed-point corrector passes and exact chord-midpoint tangency on S^3).
    """
    kP, kdP, kw0, kw, kuw, m_max, step_diag = compute_rhs_proca2_d6(
        xp, Phi, P, w0, w, uw, h, k4=k4, g_w=g_w, mag_sign=mag_sign, compute_step_diag=compute_step_diag
    )
    half_dt = 0.5 * dt
    for _ in range(n_iter):
        kP, kdP, kw0, kw, kuw, m_cur, _ = compute_rhs_proca2_d6(
            xp,
            Phi + half_dt * kP,
            P + half_dt * kdP,
            w0 + half_dt * kw0,
            w + half_dt * kw,
            uw + half_dt * kuw,
            h, k4=k4, g_w=g_w, mag_sign=mag_sign,
        )
        m_max = max(m_max, m_cur)

    Phi_raw = Phi + dt * kP
    P_raw = P + dt * kdP
    w0_n = w0 + dt * kw0
    w_n = w + dt * kw
    uw_n = uw + dt * kuw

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

    return Phi_n, P_n, w0_n, w_n, uw_n, pre_norm, pre_tang, m_max, step_diag


# =============================================================================
# 2b. Independent Fused CUDA RawKernel for 6th-Order D_6 / Cholesky / Proca-2 IIM
# =============================================================================

_CUDA_D6_SRC = r"""
#define IDX(ix, iy, iz, N, NN) ((ix)*(NN) + (iy)*(N) + (iz))

__device__ __forceinline__ int pwrap6(int i, int s, int N) {
    int r = i + s;
    if (r < 0) r += N;
    else if (r >= N) r -= N;
    return r;
}

__device__ __forceinline__ double d6_x(const double* f, int ix, int iy, int iz, int N, int NN, double inv60h) {
    return (f[IDX(pwrap6(ix,3,N),iy,iz,N,NN)] - 9.0*f[IDX(pwrap6(ix,2,N),iy,iz,N,NN)] + 45.0*f[IDX(pwrap6(ix,1,N),iy,iz,N,NN)]
            - 45.0*f[IDX(pwrap6(ix,-1,N),iy,iz,N,NN)] + 9.0*f[IDX(pwrap6(ix,-2,N),iy,iz,N,NN)] - f[IDX(pwrap6(ix,-3,N),iy,iz,N,NN)]) * inv60h;
}
__device__ __forceinline__ double d6_y(const double* f, int ix, int iy, int iz, int N, int NN, double inv60h) {
    return (f[IDX(ix,pwrap6(iy,3,N),iz,N,NN)] - 9.0*f[IDX(ix,pwrap6(iy,2,N),iz,N,NN)] + 45.0*f[IDX(ix,pwrap6(iy,1,N),iz,N,NN)]
            - 45.0*f[IDX(ix,pwrap6(iy,-1,N),iz,N,NN)] + 9.0*f[IDX(ix,pwrap6(iy,-2,N),iz,N,NN)] - f[IDX(ix,pwrap6(iy,-3,N),iz,N,NN)]) * inv60h;
}
__device__ __forceinline__ double d6_z(const double* f, int ix, int iy, int iz, int N, int NN, double inv60h) {
    return (f[IDX(ix,iy,pwrap6(iz,3,N),N,NN)] - 9.0*f[IDX(ix,iy,pwrap6(iz,2,N),N,NN)] + 45.0*f[IDX(ix,iy,pwrap6(iz,1,N),N,NN)]
            - 45.0*f[IDX(ix,iy,pwrap6(iz,-1,N),N,NN)] + 9.0*f[IDX(ix,iy,pwrap6(iz,-2,N),N,NN)] - f[IDX(ix,iy,pwrap6(iz,-3,N),N,NN)]) * inv60h;
}

__device__ __forceinline__ void cross4_d6(const double u[4], const double v[4], const double w[4], double out[4]) {
    double m23 = v[2]*w[3] - v[3]*w[2], m13 = v[1]*w[3] - v[3]*w[1], m12 = v[1]*w[2] - v[2]*w[1];
    double m03 = v[0]*w[3] - v[3]*w[0], m02 = v[0]*w[2] - v[2]*w[0], m01 = v[0]*w[1] - v[1]*w[0];
    out[0] =  (u[1]*m23 - u[2]*m13 + u[3]*m12);
    out[1] = -(u[0]*m23 - u[2]*m03 + u[3]*m02);
    out[2] =  (u[0]*m13 - u[1]*m03 + u[3]*m01);
    out[3] = -(u[0]*m12 - u[1]*m02 + u[2]*m01);
}

__device__ __forceinline__ void chol4_solve(
    double l00, double l10, double l11, double l20, double l21, double l22,
    double l30, double l31, double l32, double l33,
    const double rhs[4], double x[4]
) {
    double y0 = rhs[0] / l00;
    double y1 = (rhs[1] - l10*y0) / l11;
    double y2 = (rhs[2] - l20*y0 - l21*y1) / l22;
    double y3 = (rhs[3] - l30*y0 - l31*y1 - l32*y2) / l33;
    x[3] = y3 / l33;
    x[2] = (y2 - l32*x[3]) / l22;
    x[1] = (y1 - l21*x[2] - l31*x[3]) / l11;
    x[0] = (y0 - l10*x[1] - l20*x[2] - l30*x[3]) / l00;
}

extern "C" __global__ void g6_d6_pass1(
    int N, double h, double m_pi, double m_v, double k4, double g_w, double mag_sign, int do_diag,
    const double* __restrict__ Phi,
    const double* __restrict__ P,
    const double* __restrict__ w0,
    const double* __restrict__ w,
    const double* __restrict__ uw,
    double* __restrict__ V_out,
    double* __restrict__ dP_part,
    double* __restrict__ Kx_out,
    double* __restrict__ Ky_out,
    double* __restrict__ Kz_out,
    double* __restrict__ Bw_out,
    double* __restrict__ Bvec_out,
    double* __restrict__ dw0_out,
    double* __restrict__ dw_out,
    double* __restrict__ Ew_out,
    double* __restrict__ eta_out,
    double* __restrict__ diag_H,
    double* __restrict__ diag_Pz,
    double* __restrict__ diag_B0
) {
    int NN = N * N;
    int S = NN * N;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= S) return;
    int iz = idx % N;
    int t = idx / N;
    int iy = t % N;
    int ix = t / N;

    double inv60h = 1.0 / (60.0 * h);
    double inv180h2 = 1.0 / (180.0 * h * h);

    int ixm3=IDX(pwrap6(ix,-3,N),iy,iz,N,NN), ixm2=IDX(pwrap6(ix,-2,N),iy,iz,N,NN), ixm1=IDX(pwrap6(ix,-1,N),iy,iz,N,NN);
    int ixp1=IDX(pwrap6(ix,1,N),iy,iz,N,NN),  ixp2=IDX(pwrap6(ix,2,N),iy,iz,N,NN),  ixp3=IDX(pwrap6(ix,3,N),iy,iz,N,NN);
    int iym3=IDX(ix,pwrap6(iy,-3,N),iz,N,NN), iym2=IDX(ix,pwrap6(iy,-2,N),iz,N,NN), iym1=IDX(ix,pwrap6(iy,-1,N),iz,N,NN);
    int iyp1=IDX(ix,pwrap6(iy,1,N),iz,N,NN),  iyp2=IDX(ix,pwrap6(iy,2,N),iz,N,NN),  iyp3=IDX(ix,pwrap6(iy,3,N),iz,N,NN);
    int izm3=IDX(ix,iy,pwrap6(iz,-3,N),N,NN), izm2=IDX(ix,iy,pwrap6(iz,-2,N),N,NN), izm1=IDX(ix,iy,pwrap6(iz,-1,N),N,NN);
    int izp1=IDX(ix,iy,pwrap6(iz,1,N),N,NN),  izp2=IDX(ix,iy,pwrap6(iz,2,N),N,NN),  izp3=IDX(ix,iy,pwrap6(iz,3,N),N,NN);

    double ph[4], pv[4], px[4], py[4], pz[4], lap[4];
    for (int a = 0; a < 4; ++a) {
        const double* pa = Phi + a * S;
        double c = pa[idx];
        ph[a] = c;
        pv[a] = P[a * S + idx];
        double xm3=pa[ixm3], xm2=pa[ixm2], xm1=pa[ixm1], xp1=pa[ixp1], xp2=pa[ixp2], xp3=pa[ixp3];
        double ym3=pa[iym3], ym2=pa[iym2], ym1=pa[iym1], yp1=pa[iyp1], yp2=pa[iyp2], yp3=pa[iyp3];
        double zm3=pa[izm3], zm2=pa[izm2], zm1=pa[izm1], zp1=pa[izp1], zp2=pa[izp2], zp3=pa[izp3];
        px[a] = (xp3 - 9.0*xp2 + 45.0*xp1 - 45.0*xm1 + 9.0*xm2 - xm3) * inv60h;
        py[a] = (yp3 - 9.0*yp2 + 45.0*yp1 - 45.0*ym1 + 9.0*ym2 - ym3) * inv60h;
        pz[a] = (zp3 - 9.0*zp2 + 45.0*zp1 - 45.0*zm1 + 9.0*zm2 - zm3) * inv60h;
        lap[a] = (-1470.0*c
                  + 270.0*(xp1+xm1+yp1+ym1+zp1+zm1)
                  - 27.0*(xp2+xm2+yp2+ym2+zp2+zm2)
                  + 2.0*(xp3+xm3+yp3+ym3+zp3+zm3)) * inv180h2;
    }

    double Gxx=0, Gyy=0, Gzz=0, Gxy=0, Gxz=0, Gyz=0;
    for (int a = 0; a < 4; ++a) {
        Gxx += px[a]*px[a]; Gyy += py[a]*py[a]; Gzz += pz[a]*pz[a];
        Gxy += px[a]*py[a]; Gxz += px[a]*pz[a]; Gyz += py[a]*pz[a];
    }

    // Direct 4x4 Cholesky M = L L^T (NO Woodbury!)
    double V[4];
    double mu = 0.0;
    if (k4 == 0.0) {
        double phi2 = ph[0]*ph[0] + ph[1]*ph[1] + ph[2]*ph[2] + ph[3]*ph[3];
        if (phi2 < 1e-30) phi2 = 1e-30;
        double dp = (ph[0]*pv[0] + ph[1]*pv[1] + ph[2]*pv[2] + ph[3]*pv[3]) / phi2;
        for (int a = 0; a < 4; ++a) V[a] = pv[a] - dp * ph[a];
    } else {
        double alpha = 1.0 + k4*(Gxx + Gyy + Gzz);
        double m00 = alpha - k4*(px[0]*px[0] + py[0]*py[0] + pz[0]*pz[0]);
        double m10 = -k4*(px[1]*px[0] + py[1]*py[0] + pz[1]*pz[0]);
        double m11 = alpha - k4*(px[1]*px[1] + py[1]*py[1] + pz[1]*pz[1]);
        double m20 = -k4*(px[2]*px[0] + py[2]*py[0] + pz[2]*pz[0]);
        double m21 = -k4*(px[2]*px[1] + py[2]*py[1] + pz[2]*pz[1]);
        double m22 = alpha - k4*(px[2]*px[2] + py[2]*py[2] + pz[2]*pz[2]);
        double m30 = -k4*(px[3]*px[0] + py[3]*py[0] + pz[3]*pz[0]);
        double m31 = -k4*(px[3]*px[1] + py[3]*py[1] + pz[3]*pz[1]);
        double m32 = -k4*(px[3]*px[2] + py[3]*py[2] + pz[3]*pz[2]);
        double m33 = alpha - k4*(px[3]*px[3] + py[3]*py[3] + pz[3]*pz[3]);

        double l00 = sqrt(m00);
        double l10 = m10 / l00, l20 = m20 / l00, l30 = m30 / l00;
        double l11 = sqrt(m11 - l10*l10);
        double l21 = (m21 - l20*l10) / l11, l31 = (m31 - l30*l10) / l11;
        double l22 = sqrt(m22 - l20*l20 - l21*l21);
        double l32 = (m32 - l30*l20 - l31*l21) / l22;
        double l33 = sqrt(m33 - l30*l30 - l31*l31 - l32*l32);

        double v0[4], u0[4];
        chol4_solve(l00,l10,l11,l20,l21,l22,l30,l31,l32,l33, pv, v0);
        chol4_solve(l00,l10,l11,l20,l21,l22,l30,l31,l32,l33, ph, u0);
        double num = ph[0]*v0[0] + ph[1]*v0[1] + ph[2]*v0[2] + ph[3]*v0[3];
        double den = ph[0]*u0[0] + ph[1]*u0[1] + ph[2]*u0[2] + ph[3]*u0[3];
        mu = num / den;
        for (int a = 0; a < 4; ++a) V[a] = v0[a] - mu * u0[a];
    }
    for (int a = 0; a < 4; ++a) V_out[a*S + idx] = V[a];

    // Direct 4x4 Cholesky eta(x) = k4 |L_A^-1 v_T|^2
    double eta_val = 0.0;
    if (k4 != 0.0) {
        double phi2 = ph[0]*ph[0] + ph[1]*ph[1] + ph[2]*ph[2] + ph[3]*ph[3];
        if (phi2 < 1e-30) phi2 = 1e-30;
        double inv_n = rsqrt(phi2);
        double phat[4], X0[4], X1[4], X2[4], VT[4];
        for (int a = 0; a < 4; ++a) phat[a] = ph[a] * inv_n;
        double d0=0, d1=0, d2=0, dv=0;
        for (int a = 0; a < 4; ++a) {
            d0 += phat[a]*px[a]*inv_n; d1 += phat[a]*py[a]*inv_n;
            d2 += phat[a]*pz[a]*inv_n; dv += phat[a]*V[a];
        }
        for (int a = 0; a < 4; ++a) {
            X0[a] = px[a]*inv_n - d0*phat[a];
            X1[a] = py[a]*inv_n - d1*phat[a];
            X2[a] = pz[a]*inv_n - d2*phat[a];
            VT[a] = V[a] - dv*phat[a];
        }
        double a00 = 1.0 + k4*(X0[0]*X0[0] + X1[0]*X1[0] + X2[0]*X2[0]);
        double a10 = k4*(X0[1]*X0[0] + X1[1]*X1[0] + X2[1]*X2[0]);
        double a11 = 1.0 + k4*(X0[1]*X0[1] + X1[1]*X1[1] + X2[1]*X2[1]);
        double a20 = k4*(X0[2]*X0[0] + X1[2]*X1[0] + X2[2]*X2[0]);
        double a21 = k4*(X0[2]*X0[1] + X1[2]*X1[1] + X2[2]*X2[1]);
        double a22 = 1.0 + k4*(X0[2]*X0[2] + X1[2]*X1[2] + X2[2]*X2[2]);
        double a30 = k4*(X0[3]*X0[0] + X1[3]*X1[0] + X2[3]*X2[0]);
        double a31 = k4*(X0[3]*X0[1] + X1[3]*X1[1] + X2[3]*X2[1]);
        double a32 = k4*(X0[3]*X0[2] + X1[3]*X1[2] + X2[3]*X2[2]);
        double a33 = 1.0 + k4*(X0[3]*X0[3] + X1[3]*X1[3] + X2[3]*X2[3]);

        double l00 = sqrt(a00);
        double l10 = a10/l00, l20 = a20/l00, l30 = a30/l00;
        double l11 = sqrt(a11 - l10*l10);
        double l21 = (a21 - l20*l10)/l11, l31 = (a31 - l30*l10)/l11;
        double l22 = sqrt(a22 - l20*l20 - l21*l21);
        double l32 = (a32 - l30*l20 - l31*l21)/l22;
        double l33 = sqrt(a33 - l30*l30 - l31*l31 - l32*l32);

        double y0 = VT[0]/l00;
        double y1 = (VT[1] - l10*y0)/l11;
        double y2 = (VT[2] - l20*y0 - l21*y1)/l22;
        double y3 = (VT[3] - l30*y0 - l31*y1 - l32*y2)/l33;
        eta_val = k4*(y0*y0 + y1*y1 + y2*y2 + y3*y3);
    }
    eta_out[idx] = eta_val;

    double V2 = V[0]*V[0] + V[1]*V[1] + V[2]*V[2] + V[3]*V[3];
    if (k4 != 0.0) {
        double trG = Gxx + Gyy + Gzz;
        double Vdx=0, Vdy=0, Vdz=0;
        for (int a = 0; a < 4; ++a) { Vdx += V[a]*px[a]; Vdy += V[a]*py[a]; Vdz += V[a]*pz[a]; }
        double ax = trG - V2 - Gxx, ay = trG - V2 - Gyy, az = trG - V2 - Gzz;
        for (int a = 0; a < 4; ++a) {
            Kx_out[a*S + idx] = k4*(ax*px[a] + Vdx*V[a] - Gxy*py[a] - Gxz*pz[a]);
            Ky_out[a*S + idx] = k4*(ay*py[a] + Vdy*V[a] - Gxy*px[a] - Gyz*pz[a]);
            Kz_out[a*S + idx] = k4*(az*pz[a] + Vdz*V[a] - Gxz*px[a] - Gyz*py[a]);
        }
    }

    double dp_u[4];
    for (int a = 0; a < 4; ++a) dp_u[a] = lap[a] + mu*V[a];
    dp_u[0] += m_pi * m_pi;

    double Ewx = 0.0, Ewy = 0.0, Ewz = 0.0, Bwx = 0.0, Bwy = 0.0, Bwz = 0.0;
    if (g_w != 0.0) {
        const double* wx = w;
        const double* wy = w + S;
        const double* wz = w + 2*S;
        Ewx = -uw[idx]       - d6_x(w0, ix, iy, iz, N, NN, inv60h);
        Ewy = -uw[S + idx]   - d6_y(w0, ix, iy, iz, N, NN, inv60h);
        Ewz = -uw[2*S + idx] - d6_z(w0, ix, iy, iz, N, NN, inv60h);
        if (do_diag) {
            Ew_out[idx] = Ewx; Ew_out[S + idx] = Ewy; Ew_out[2*S + idx] = Ewz;
        }
        Bwx = d6_y(wz, ix, iy, iz, N, NN, inv60h) - d6_z(wy, ix, iy, iz, N, NN, inv60h);
        Bwy = d6_z(wx, ix, iy, iz, N, NN, inv60h) - d6_x(wz, ix, iy, iz, N, NN, inv60h);
        Bwz = d6_x(wy, ix, iy, iz, N, NN, inv60h) - d6_y(wx, ix, iy, iz, N, NN, inv60h);
        Bw_out[idx] = Bwx; Bw_out[S + idx] = Bwy; Bw_out[2*S + idx] = Bwz;

        dw0_out[idx] = -(d6_x(wx, ix, iy, iz, N, NN, inv60h) + d6_y(wy, ix, iy, iz, N, NN, inv60h) + d6_z(wz, ix, iy, iz, N, NN, inv60h));
        dw_out[idx] = uw[idx]; dw_out[S + idx] = uw[S + idx]; dw_out[2*S + idx] = uw[2*S + idx];

        double cyz[4], czx[4], cxy[4];
        cross4_d6(ph, py, pz, cyz);
        cross4_d6(ph, pz, px, czx);
        cross4_d6(ph, px, py, cxy);
        const double c_inv = 0.05066059182116889;
        double Bx=0, By=0, Bz=0;
        for (int a = 0; a < 4; ++a) {
            Bx -= c_inv * V[a] * cyz[a];
            By -= c_inv * V[a] * czx[a];
            Bz -= c_inv * V[a] * cxy[a];
        }
        Bvec_out[idx] = Bx; Bvec_out[S + idx] = By; Bvec_out[2*S + idx] = Bz;

        double facE = -g_w * c_inv;
        for (int a = 0; a < 4; ++a) dp_u[a] += facE * (Ewx*cyz[a] + Ewy*czx[a] + Ewz*cxy[a]);
        if (mag_sign != 0.0) {
            double cvx[4], cvy[4], cvz[4];
            cross4_d6(ph, V, px, cvx);
            cross4_d6(ph, V, py, cvy);
            cross4_d6(ph, V, pz, cvz);
            double facB = mag_sign * g_w * c_inv;
            for (int a = 0; a < 4; ++a) dp_u[a] += facB * (Bwx*cvx[a] + Bwy*cvy[a] + Bwz*cvz[a]);
        }
    } else {
        dw0_out[idx] = 0.0;
        dw_out[idx] = 0.0; dw_out[S + idx] = 0.0; dw_out[2*S + idx] = 0.0;
    }

    for (int a = 0; a < 4; ++a) dP_part[a*S + idx] = dp_u[a];

    if (do_diag) {
        double e_kin = 0.5*(pv[0]*V[0] + pv[1]*V[1] + pv[2]*V[2] + pv[3]*V[3]);
        double e_grad = -0.5*(ph[0]*lap[0] + ph[1]*lap[1] + ph[2]*lap[2] + ph[3]*lap[3]);
        double e_mass = (m_pi*m_pi)*(1.0 - ph[0]);
        double e_4 = 0.5*k4*((Gxx*Gyy - Gxy*Gxy) + (Gxx*Gzz - Gxz*Gxz) + (Gyy*Gzz - Gyz*Gyz));
        double e_vec = 0.0;
        double pz_d = -(pv[0]*pz[0] + pv[1]*pz[1] + pv[2]*pz[2] + pv[3]*pz[3]);
        double B0 = 0.0;
        if (g_w != 0.0) {
            double w0v = w0[idx];
            double wxv = w[idx], wyv = w[S + idx], wzv = w[2*S + idx];
            e_vec = 0.5*(Ewx*Ewx + Ewy*Ewy + Ewz*Ewz + Bwx*Bwx + Bwy*Bwy + Bwz*Bwz
                         + (m_v*m_v)*(w0v*w0v + wxv*wxv + wyv*wyv + wzv*wzv));
            pz_d += (Ewx*Bwy - Ewy*Bwx) + (m_v*m_v)*w0v*wzv;
            double cxyz[4];
            cross4_d6(px, py, pz, cxyz);
            const double c_inv = 0.05066059182116889;
            B0 = -c_inv*(ph[0]*cxyz[0] + ph[1]*cxyz[1] + ph[2]*cxyz[2] + ph[3]*cxyz[3]);
        }
        diag_H[idx] = e_kin + e_grad + e_mass + e_4 + e_vec;
        diag_Pz[idx] = pz_d;
        diag_B0[idx] = B0;
    }
}

extern "C" __global__ void g6_d6_pass2(
    int N, double h, double m_v, double k4, double g_w, int do_diag,
    const double* __restrict__ Phi,
    const double* __restrict__ P,
    const double* __restrict__ V,
    const double* __restrict__ dP_part,
    const double* __restrict__ Kx,
    const double* __restrict__ Ky,
    const double* __restrict__ Kz,
    const double* __restrict__ w0,
    const double* __restrict__ w,
    const double* __restrict__ Bw,
    const double* __restrict__ Bvec,
    const double* __restrict__ dw0,
    const double* __restrict__ Ew_in,
    const double* __restrict__ diag_B0,
    double* __restrict__ dP_out,
    double* __restrict__ duw_out,
    double* __restrict__ diag_B0sq,
    double* __restrict__ diag_Gsq
) {
    int NN = N * N;
    int S = NN * N;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= S) return;
    int iz = idx % N;
    int t = idx / N;
    int iy = t % N;
    int ix = t / N;
    double inv60h = 1.0 / (60.0 * h);

    double ph[4], dp_u[4];
    double phi2 = 0.0, num = 0.0;
    for (int a = 0; a < 4; ++a) {
        int off = a * S;
        double c = Phi[off + idx];
        ph[a] = c;
        phi2 += c * c;
        double u = dP_part[off + idx];
        if (k4 != 0.0) {
            u += d6_x(Kx + off, ix, iy, iz, N, NN, inv60h)
               + d6_y(Ky + off, ix, iy, iz, N, NN, inv60h)
               + d6_z(Kz + off, ix, iy, iz, N, NN, inv60h);
        }
        dp_u[a] = u;
        num += c * u + V[off + idx] * P[off + idx];
    }
    if (phi2 < 1e-30) phi2 = 1e-30;
    double lam = num / phi2;
    for (int a = 0; a < 4; ++a) dP_out[a*S + idx] = dp_u[a] - lam * ph[a];

    if (g_w != 0.0) {
        const double* Bwx = Bw;
        const double* Bwy = Bw + S;
        const double* Bwz = Bw + 2*S;
        double mv2 = m_v * m_v;
        duw_out[idx]       = -(d6_y(Bwz, ix, iy, iz, N, NN, inv60h) - d6_z(Bwy, ix, iy, iz, N, NN, inv60h)) - mv2*w[idx]       + g_w*Bvec[idx]       - d6_x(dw0, ix, iy, iz, N, NN, inv60h);
        duw_out[S + idx]   = -(d6_z(Bwx, ix, iy, iz, N, NN, inv60h) - d6_x(Bwz, ix, iy, iz, N, NN, inv60h)) - mv2*w[S + idx]   + g_w*Bvec[S + idx]   - d6_y(dw0, ix, iy, iz, N, NN, inv60h);
        duw_out[2*S + idx] = -(d6_x(Bwy, ix, iy, iz, N, NN, inv60h) - d6_y(Bwx, ix, iy, iz, N, NN, inv60h)) - mv2*w[2*S + idx] + g_w*Bvec[2*S + idx] - d6_z(dw0, ix, iy, iz, N, NN, inv60h);
        if (do_diag) {
            double divE = d6_x(Ew_in, ix, iy, iz, N, NN, inv60h)
                        + d6_y(Ew_in + S, ix, iy, iz, N, NN, inv60h)
                        + d6_z(Ew_in + 2*S, ix, iy, iz, N, NN, inv60h);
            double src = g_w * diag_B0[idx];
            double gres = divE + mv2*w0[idx] - src;
            diag_B0sq[idx] = src * src;
            diag_Gsq[idx] = gres * gres;
        }
    } else {
        duw_out[idx] = 0.0; duw_out[S + idx] = 0.0; duw_out[2*S + idx] = 0.0;
        if (do_diag) { diag_B0sq[idx] = 0.0; diag_Gsq[idx] = 0.0; }
    }
}
"""

_CUDA_D6_MOD = None


def _get_cuda_d6_kernels():
    global _CUDA_D6_MOD
    if _CUDA_D6_MOD is None:
        _CUDA_D6_MOD = cp.RawModule(code=_CUDA_D6_SRC)
    return _CUDA_D6_MOD.get_function("g6_d6_pass1"), _CUDA_D6_MOD.get_function("g6_d6_pass2")


class IIMCudaWorkspace:
    """Zero-allocation workspace for independent 6th-order Cholesky Proca-2 IIM steps."""
    def __init__(self, N: int):
        self.N = int(N)
        self.S = self.N ** 3
        self.k1, self.k2 = _get_cuda_d6_kernels()
        self.dP_part = cp.empty((4, N, N, N), dtype=cp.float64)
        self.Kx = cp.empty((4, N, N, N), dtype=cp.float64)
        self.Ky = cp.empty((4, N, N, N), dtype=cp.float64)
        self.Kz = cp.empty((4, N, N, N), dtype=cp.float64)
        self.Bw = cp.empty((3, N, N, N), dtype=cp.float64)
        self.Bvec = cp.empty((3, N, N, N), dtype=cp.float64)
        self.Ew_tmp = cp.empty((3, N, N, N), dtype=cp.float64)
        self.eta = cp.empty((N, N, N), dtype=cp.float64)
        self.diag_H = cp.empty((N, N, N), dtype=cp.float64)
        self.diag_Pz = cp.empty((N, N, N), dtype=cp.float64)
        self.diag_B0 = cp.empty((N, N, N), dtype=cp.float64)
        self.diag_B0sq = cp.empty((N, N, N), dtype=cp.float64)
        self.diag_Gsq = cp.empty((N, N, N), dtype=cp.float64)
        self.kP = cp.empty((4, N, N, N), dtype=cp.float64)
        self.kdP = cp.empty((4, N, N, N), dtype=cp.float64)
        self.kw0 = cp.empty((N, N, N), dtype=cp.float64)
        self.kw = cp.empty((3, N, N, N), dtype=cp.float64)
        self.kuw = cp.empty((3, N, N, N), dtype=cp.float64)
        self.m_Phi = cp.empty((4, N, N, N), dtype=cp.float64)
        self.m_P = cp.empty((4, N, N, N), dtype=cp.float64)
        self.m_w0 = cp.empty((N, N, N), dtype=cp.float64)
        self.m_w = cp.empty((3, N, N, N), dtype=cp.float64)
        self.m_uw = cp.empty((3, N, N, N), dtype=cp.float64)

    def eval_rhs(self, Phi, P, w0, w, uw, h: float, k4: float, g_w: float, mag_sign: float, do_diag: bool):
        Phi = cp.ascontiguousarray(Phi)
        P = cp.ascontiguousarray(P)
        w0 = cp.ascontiguousarray(w0)
        w = cp.ascontiguousarray(w)
        uw = cp.ascontiguousarray(uw)
        threads = 256
        blocks = (self.S + threads - 1) // threads
        self.k1(
            (blocks,), (threads,),
            (
                self.N, float(h), float(M_PI), float(M_V), float(k4), float(g_w), float(mag_sign), int(do_diag),
                Phi, P, w0, w, uw,
                self.kP, self.dP_part, self.Kx, self.Ky, self.Kz,
                self.Bw, self.Bvec, self.kw0, self.kw, self.Ew_tmp, self.eta,
                self.diag_H, self.diag_Pz, self.diag_B0,
            ),
        )
        self.k2(
            (blocks,), (threads,),
            (
                self.N, float(h), float(M_V), float(k4), float(g_w), int(do_diag),
                Phi, P, self.kP, self.dP_part, self.Kx, self.Ky, self.Kz,
                w0, w, self.Bw, self.Bvec, self.kw0, self.Ew_tmp, self.diag_B0,
                self.kdP, self.kuw, self.diag_B0sq, self.diag_Gsq,
            ),
        )
        eta_max = float(cp.max(self.eta))
        sdiag = None
        if do_diag:
            dV = h ** 3
            H_val = float(cp.sum(self.diag_H) * dV)
            Pz_val = float(cp.sum(self.diag_Pz) * dV)
            if g_w != 0.0:
                src_l2 = math.sqrt(max(float(cp.sum(self.diag_B0sq)), 0.0))
                g_l2 = math.sqrt(max(float(cp.sum(self.diag_Gsq)), 0.0))
                gg = g_l2 / max(src_l2, 1e-30)
            else:
                gg = 0.0
            sdiag = (H_val, Pz_val, gg)
        return eta_max, sdiag

    def step(self, Phi, P, w0, w, uw, h: float, dt: float, k4: float = K4_P282, g_w: float = GW_P282, mag_sign: float = 1.0, n_iter: int = 4, project: bool = True, compute_step_diag: bool = True):
        m_max, sdiag = self.eval_rhs(Phi, P, w0, w, uw, h, k4, g_w, mag_sign, compute_step_diag)
        hdt = 0.5 * dt
        for _ in range(n_iter):
            cp.add(Phi, hdt * self.kP, out=self.m_Phi)
            cp.add(P, hdt * self.kdP, out=self.m_P)
            cp.add(w0, hdt * self.kw0, out=self.m_w0)
            cp.add(w, hdt * self.kw, out=self.m_w)
            cp.add(uw, hdt * self.kuw, out=self.m_uw)
            m_cur, _ = self.eval_rhs(self.m_Phi, self.m_P, self.m_w0, self.m_w, self.m_uw, h, k4, g_w, mag_sign, False)
            if m_cur > m_max:
                m_max = m_cur

        Phi += dt * self.kP
        P += dt * self.kdP
        w0 += dt * self.kw0
        w += dt * self.kw
        uw += dt * self.kuw

        nrm = cp.sqrt(cp.sum(Phi * Phi, axis=0))
        pre_norm = float(cp.max(cp.abs(nrm - 1.0)))
        if project:
            Phi /= nrm[None]
            tang = cp.sum(Phi * P, axis=0)
            pre_tang = float(cp.max(cp.abs(tang)))
            P -= tang[None] * Phi
        else:
            pre_tang = float(cp.max(cp.abs(cp.sum(Phi * P, axis=0))))
        return Phi, P, w0, w, uw, pre_norm, pre_tang, m_max, sdiag


# =============================================================================
# 3. Independent Chebyshev Spectral Collocation Radial BVP (NO SciPy solve_bvp!)
# =============================================================================

def cheb_diff_matrix(M: int) -> tuple[np.ndarray, np.ndarray]:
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


def solve_p282_chebyshev_bvp(
    r_max: float = 7.0,
    M_cheb: int = 128,
    m_pi: float = M_PI,
    m_v: float = M_V,
    k4: float = K4_P282,
    g_w: float = GW_P282,
    a_map: float = 0.14,
) -> dict[str, Any]:
    """Independent Chebyshev-Gauss-Lobatto Newton-Raphson solver for P282 radial BVP."""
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

    def solve_Fu(mv_c: float, k4_c: float, gw_c: float, F_init: np.ndarray, u_init: np.ndarray):
        cc = gw_c / TWO_PI2
        F = F_init.copy()
        u = u_init.copy()
        ri = r[1:-1]
        ri2 = ri * ri
        Dr_i = Dr[1:-1, :]
        Drr_i = Drr[1:-1, :]
        max_res = 1e9

        for _ in range(45):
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

            res_u = np.zeros(N, dtype=np.float64)
            res_u[0] = u[0]
            res_u[1:-1] = uppi - (mv_c * mv_c) * ui - cc * Fpi * s2 / ri
            res_u[-1] = up[-1] + mv_c * u[-1]

            res = np.concatenate([res_F, res_u])
            max_res = float(np.max(np.abs(res)))
            if max_res < 1e-12:
                break

            J = np.zeros((2 * N, 2 * N), dtype=np.float64)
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
            J[1 : N - 1, N:] = (-cc * s2 / ri)[:, None] * Dr_i
            J[1 : N - 1, N + 1 : 2 * N - 1] += np.diag(cc * s2 / ri2)
            J[N + 1 : 2 * N - 1, :N] = (-cc * s2 / ri)[:, None] * Dr_i
            J[N + 1 : 2 * N - 1, 1 : N - 1] += np.diag(-cc * Fpi * s2F / ri)
            J[N, N] = 1.0
            J[N + 1 : 2 * N - 1, N:] = Drr_i
            J[N + 1 : 2 * N - 1, N + 1 : 2 * N - 1] -= (mv_c * mv_c) * np.eye(N - 2)
            J[2 * N - 1, N:] = Dr[-1, :]
            J[2 * N - 1, 2 * N - 1] += mv_c

            delta = np.linalg.solve(J, -res)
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
        return F, u, max_res

    F_c = 2.0 * np.arctan((0.7 / np.maximum(r, 1e-12)) ** 2) * np.exp(-0.5 * m_pi * r)
    F_c[0] = math.pi
    u_c = r * 0.5 * np.exp(-1.5 * r)
    max_res = 1e9
    for mv_s in (2.5, 4.5, 6.5, m_v):
        k4_s = k4 if mv_s == m_v else max(k4, 0.03)
        F_c, u_c, max_res = solve_Fu(mv_s, k4_s, g_w, F_c, u_c)

    Fp_c = Dr @ F_c
    up_c = Dr @ u_c
    # w0(r) = u(r)/r with exact limit w0(0) = u'(0)
    w0_c = np.empty_like(r)
    w0p_c = np.empty_like(r)
    w0_c[0] = up_c[0]
    w0p_c[0] = 0.0
    w0_c[1:] = u_c[1:] / r[1:]
    w0p_c[1:] = (r[1:] * up_c[1:] - u_c[1:]) / (r[1:] ** 2)

    # Interpolate via exact barycentric Chebyshev onto uniform dense lookup table (dr = 5e-4)
    n_tab = int(round(r_max / 5e-4))
    r_tab = np.linspace(0.0, r_max, n_tab + 1)
    # Invert r(s) = r_max * a*s / (1 + a - s) => s = (1 + a)*r / (a*r_max + r)
    s_tab = (1.0 + a_map) * r_tab / (a_map * r_max + r_tab)
    xi_tab = 2.0 * s_tab - 1.0
    F_tab = barycentric_cheb_interp(xi, F_c, xi_tab)
    Fp_tab = barycentric_cheb_interp(xi, Fp_c, xi_tab)
    w0_tab = barycentric_cheb_interp(xi, w0_c, xi_tab)
    w0p_tab = barycentric_cheb_interp(xi, w0p_c, xi_tab)

    return {
        "r_max": float(r_max),
        "dr": float(r_max / n_tab),
        "n_tab": int(n_tab),
        "F_tab": F_tab,
        "Fp_tab": Fp_tab,
        "w0_tab": w0_tab,
        "w0p_tab": w0p_tab,
        "F_end": float(F_tab[-1]),
        "w0_end": float(w0_tab[-1]),
        "cheb_max_res": float(max_res),
    }


def eval_radial_cheb_hermite(xp, R, bvp: dict[str, Any], m_pi: float = M_PI, m_v: float = M_V):
    r_max, dr, n_tab = bvp["r_max"], bvp["dr"], bvp["n_tab"]
    key = "gpu_tabs" if (HAS_CUPY and xp is cp) else "cpu_tabs"
    if key not in bvp:
        bvp[key] = (
            xp.asarray(bvp["F_tab"]),
            xp.asarray(bvp["Fp_tab"]),
            xp.asarray(bvp["w0_tab"]),
            xp.asarray(bvp["w0p_tab"]),
        )
    F_tab, Fp_tab, w0_tab, w0p_tab = bvp[key]

    inside = R < r_max
    R_cl = xp.clip(R, 0.0, r_max - 1e-12)
    s = R_cl / dr
    idx = xp.clip(xp.floor(s).astype(xp.int64), 0, n_tab - 1)
    t = s - idx
    t2 = t * t
    t3 = t2 * t
    h00 = 2.0 * t3 - 3.0 * t2 + 1.0
    h10 = t3 - 2.0 * t2 + t
    h01 = -2.0 * t3 + 3.0 * t2
    h11 = t3 - t2
    dh00 = (6.0 * t2 - 6.0 * t) / dr
    dh10 = 3.0 * t2 - 4.0 * t + 1.0
    dh01 = (-6.0 * t2 + 6.0 * t) / dr
    dh11 = 3.0 * t2 - 2.0 * t

    idx1 = idx + 1
    F_in = h00 * F_tab[idx] + h10 * dr * Fp_tab[idx] + h01 * F_tab[idx1] + h11 * dr * Fp_tab[idx1]
    Fp_in = dh00 * F_tab[idx] + dh10 * Fp_tab[idx] + dh01 * F_tab[idx1] + dh11 * Fp_tab[idx1]
    w0_in = h00 * w0_tab[idx] + h10 * dr * w0p_tab[idx] + h01 * w0_tab[idx1] + h11 * dr * w0p_tab[idx1]
    w0p_in = dh00 * w0_tab[idx] + dh10 * w0p_tab[idx] + dh01 * w0_tab[idx1] + dh11 * w0p_tab[idx1]

    R_out = xp.maximum(R, r_max)
    kr_end = m_pi * r_max
    kr = m_pi * R_out
    F_out = bvp["F_end"] * ((r_max / R_out) ** 2) * ((1.0 + kr) / (1.0 + kr_end)) * xp.exp(-m_pi * (R_out - r_max))
    Fp_out = -F_out * (kr * kr + 2.0 * kr + 2.0) / (R_out * (1.0 + kr))
    w0_out = bvp["w0_end"] * (r_max / R_out) * xp.exp(-m_v * (R_out - r_max))
    w0p_out = -w0_out * (m_v + 1.0 / R_out)

    return (
        xp.where(inside, F_in, F_out),
        xp.where(inside, Fp_in, Fp_out),
        xp.where(inside, w0_in, w0_out),
        xp.where(inside, w0p_in, w0p_out),
    )


def build_boosted_seed6_27img(xp, bvp: dict[str, Any], grid: dict[str, Any], v: float, k4: float = K4_P282, g_w: float = GW_P282):
    """27-image periodic boosted seed initialized natively with 6th-order D_6 & G_6."""
    N, L, h = grid["N"], grid["L"], grid["h"]
    X, Y, Z = grid["X"], grid["Y"], grid["Z"]
    gam = 1.0 / math.sqrt(1.0 - v * v)

    th_x = xp.zeros((N, N, N), dtype=xp.float64)
    th_y = xp.zeros((N, N, N), dtype=xp.float64)
    th_z = xp.zeros((N, N, N), dtype=xp.float64)
    dth_x_dz = xp.zeros((N, N, N), dtype=xp.float64)
    dth_y_dz = xp.zeros((N, N, N), dtype=xp.float64)
    dth_z_dz = xp.zeros((N, N, N), dtype=xp.float64)
    wz = xp.zeros((N, N, N), dtype=xp.float64)
    dwz_dz = xp.zeros((N, N, N), dtype=xp.float64)

    for nx in (-1, 0, 1):
        dx = X - (nx * L)
        dx2 = dx * dx
        for ny in (-1, 0, 1):
            dy = Y - (ny * L)
            dxy2 = dx2 + dy * dy
            for nz in (-1, 0, 1):
                dzp = gam * (Z - (nz * L))
                Rp2 = dxy2 + dzp * dzp
                Rp = xp.sqrt(xp.maximum(Rp2, 1e-30))
                F, Fp, w0_r, w0p_r = eval_radial_cheb_hermite(xp, Rp, bvp)
                q = F / Rp
                qp_over_R = (Fp - q) / xp.maximum(Rp2, 1e-30)

                th_x = th_x + q * dx
                th_y = th_y + q * dy
                th_z = th_z + q * dzp
                if v != 0.0:
                    dth_x_dz = dth_x_dz + gam * qp_over_R * dx * dzp
                    dth_y_dz = dth_y_dz + gam * qp_over_R * dy * dzp
                    dth_z_dz = dth_z_dz + gam * (q + qp_over_R * (dzp * dzp))
                    wz = wz + (gam * v) * w0_r
                    dwz_dz = dwz_dz + (gam * gam * v) * w0p_r * (dzp / Rp)

    Th2 = th_x * th_x + th_y * th_y + th_z * th_z
    Th = xp.sqrt(Th2)
    Th_safe = xp.where(Th > 1e-12, Th, 1.0)
    cosTh = xp.cos(Th)
    sinc = xp.where(Th > 1e-7, xp.sin(Th) / Th_safe, 1.0 - Th2 / 6.0 + (Th2 * Th2) / 120.0)
    Phi = xp.stack((cosTh, sinc * th_x, sinc * th_y, sinc * th_z), axis=0)
    Phi = Phi / xp.sqrt(xp.sum(Phi * Phi, axis=0, keepdims=True))

    if v != 0.0:
        dth_x_dt = -v * dth_x_dz
        dth_y_dt = -v * dth_y_dz
        dth_z_dt = -v * dth_z_dz
        th_dot_dth = th_x * dth_x_dt + th_y * dth_y_dt + th_z * dth_z_dt
        coeff = xp.where(Th > 1e-5, (cosTh - sinc) / xp.maximum(Th2, 1e-30), -1.0 / 3.0 + Th2 / 30.0)
        V = proj_tan(xp, Phi, xp.stack((
            -sinc * th_dot_dth,
            sinc * dth_x_dt + coeff * th_dot_dth * th_x,
            sinc * dth_y_dt + coeff * th_dot_dth * th_y,
            sinc * dth_z_dt + coeff * th_dot_dth * th_z,
        ), axis=0))
        dwz_dt = -v * dwz_dz
    else:
        V = xp.zeros_like(Phi)
        dwz_dt = xp.zeros((N, N, N), dtype=xp.float64)

    Px, Py, Pz = grad6_vec(xp, Phi, h)
    trG = xp.sum(Px * Px, axis=0) + xp.sum(Py * Py, axis=0) + xp.sum(Pz * Pz, axis=0)
    MV = (1.0 + k4 * trG)[None] * V - k4 * (
        xp.sum(Px * V, axis=0)[None] * Px
        + xp.sum(Py * V, axis=0)[None] * Py
        + xp.sum(Pz * V, axis=0)[None] * Pz
    )
    P = proj_tan(xp, Phi, MV)

    w = xp.zeros((3, N, N, N), dtype=xp.float64)
    w[2] = wz
    uw = xp.zeros((3, N, N, N), dtype=xp.float64)
    uw[2] = dwz_dt
    B0 = -(1.0 / TWO_PI2) * xp.sum(Phi * cross4(xp, Px, Py, Pz), axis=0)
    w0 = apply_G6(xp, g_w * B0 + d6_1d(xp, dwz_dt, 2, h), grid)
    return Phi, P, w0, w, uw


# =============================================================================
# 4. Degree Certificate & Snapshot Observables (6th-Order)
# =============================================================================

def _zero_in_convex_hull_4(verts_4x4: np.ndarray) -> bool:
    A_eq = np.vstack([verts_4x4, np.ones((1, 4))])
    b_eq = np.array([0.0, 0.0, 0.0, 0.0, 1.0])
    res = linprog(np.zeros(4), A_eq=A_eq, b_eq=b_eq, bounds=(0.0, 1.0), method="highs")
    return bool(res.success)


def degree_and_hemisphere_cert6(Phi_np: np.ndarray) -> tuple[list[int], int]:
    N = Phi_np.shape[1]
    p0 = Phi_np[0]
    non_triv = np.zeros((N, N, N), dtype=bool)
    for b_idx in range(8):
        di, dj, dk = b_idx & 1, (b_idx >> 1) & 1, b_idx >> 2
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
        for b_idx in range(8):
            di, dj, dk = b_idx & 1, (b_idx >> 1) & 1, b_idx >> 2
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


def eval_g6_snapshot(
    xp,
    t: float,
    Phi,
    P,
    w0,
    w,
    uw,
    grid: dict[str, Any],
    v_init: float,
    pre_norm_int: float,
    pre_tang_int: float,
    k4: float = K4_P282,
    g_w: float = GW_P282,
    m_pi: float = M_PI,
    m_v: float = M_V,
) -> dict[str, Any]:
    h, dV, L = grid["h"], grid["dV"], grid["L"]
    X, Y, Z = grid["X"], grid["Y"], grid["Z"]
    gam = 1.0 / math.sqrt(1.0 - v_init * v_init)

    Px, Py, Pz = grad6_vec(xp, Phi, h)
    V, _, Gxx, Gyy, Gzz, Gxy, Gxz, Gyz = cholesky4x4_solve_M_tangent(xp, Phi, Px, Py, Pz, P, k4)
    eta_now = compute_eta6_cholesky(xp, Phi, V, Px, Py, Pz, k4)
    B0 = -(1.0 / TWO_PI2) * xp.sum(Phi * cross4(xp, Px, Py, Pz), axis=0)

    e_kin = 0.5 * xp.sum(P * V, axis=0)
    e_grad = -0.5 * xp.sum(Phi * lap6_vec(xp, Phi, h), axis=0)
    e_mass = (m_pi * m_pi) * (1.0 - Phi[0])
    e_4 = 0.5 * k4 * ((Gxx * Gyy - Gxy * Gxy) + (Gxx * Gzz - Gxz * Gxz) + (Gyy * Gzz - Gyz * Gyz))
    Ew = -uw - grad6_scalar(xp, w0, h)
    Bw = curl6(xp, w, h)
    e_vec = 0.5 * (
        xp.sum(Ew * Ew, axis=0) + xp.sum(Bw * Bw, axis=0)
        + (m_v * m_v) * (w0 * w0 + xp.sum(w * w, axis=0))
    )
    H_tot = float(xp.sum(e_kin + e_grad + e_mass + e_4 + e_vec) * dV)
    ExB_z = Ew[0] * Bw[1] - Ew[1] * Bw[0]
    Pz_val = float(xp.sum(-xp.sum(P * Pz, axis=0) + ExB_z + (m_v * m_v) * w0 * w[2]) * dV)

    G_res = div6(xp, Ew, h) + (m_v * m_v) * w0 - g_w * B0
    src_l2 = float(xp.sqrt(xp.sum((g_w * B0) ** 2)))
    gauss_rel_global = float(xp.sqrt(xp.sum(G_res * G_res)) / max(src_l2, 1e-30))

    B_tot = float(xp.sum(B0) * dV)
    B_pos_arr = xp.maximum(B0, 0.0)
    B_neg_arr = xp.minimum(B0, 0.0)
    B_plus = float(xp.sum(B_pos_arr) * dV)
    B_minus = float(xp.sum(B_neg_arr) * dV)
    sum_bp = float(xp.sum(B_pos_arr))

    x_cm = (L / (2.0 * math.pi)) * math.atan2(
        float(xp.sum(B_pos_arr * grid["sin_x"])), float(xp.sum(B_pos_arr * grid["cos_x"]))
    )
    y_cm = (L / (2.0 * math.pi)) * math.atan2(
        float(xp.sum(B_pos_arr * grid["sin_y"])), float(xp.sum(B_pos_arr * grid["cos_y"]))
    )
    z_cm_per = (L / (2.0 * math.pi)) * math.atan2(
        float(xp.sum(B_pos_arr * grid["sin_z"])), float(xp.sum(B_pos_arr * grid["cos_z"]))
    )
    dx_rel = ((X - x_cm + 0.5 * L) % L) - 0.5 * L
    dy_rel = ((Y - y_cm + 0.5 * L) % L) - 0.5 * L
    dz_rel = ((Z - z_cm_per + 0.5 * L) % L) - 0.5 * L

    rx = math.sqrt(max(float(xp.sum(B_pos_arr * (dx_rel * dx_rel)) / sum_bp), 0.0))
    ry = math.sqrt(max(float(xp.sum(B_pos_arr * (dy_rel * dy_rel)) / sum_bp), 0.0))
    rz = math.sqrt(max(float(xp.sum(B_pos_arr * (dz_rel * dz_rel)) / sum_bp), 0.0))
    rz_over_rperp = 2.0 * rz / (rx + ry)
    r_ell2 = dx_rel * dx_rel + dy_rel * dy_rel + (gam * dz_rel) ** 2
    f_core_com = float(xp.sum(B_pos_arr[r_ell2 <= (2.0 * R0_REF) ** 2]) / sum_bp)

    degs, ambig = degree_and_hemisphere_cert6(to_numpy(Phi))
    return {
        "t": round(float(t), 8),
        "H_tot": float(H_tot),
        "Pz": float(Pz_val),
        "B_tot": float(B_tot),
        "B_plus": float(B_plus),
        "B_minus": float(B_minus),
        "deg": degs,
        "deg_ambiguous_count": int(ambig),
        "z_cm_per": float(z_cm_per),
        "rx": float(rx),
        "ry": float(ry),
        "rz": float(rz),
        "rz_over_rperp": float(rz_over_rperp),
        "f_core_com": float(f_core_com),
        "gauss_rel_global": float(gauss_rel_global),
        "eta_max": float(eta_now),
        "pre_norm_max": float(pre_norm_int),
        "pre_tang_max": float(pre_tang_int),
    }


# =============================================================================
# 5. Independent Sector B P273 Cross-Check (SVD + Gauss-Legendre Quadrature!)
# =============================================================================

def _gl_integrate(func, a: float, b: float, n_pts: int = 64) -> float:
    x_gl, w_gl = leggauss(n_pts)
    mid = 0.5 * (a + b)
    half = 0.5 * (b - a)
    t = mid + half * x_gl
    vals = np.array([func(float(ti)) for ti in t], dtype=np.float64)
    return float(half * np.dot(w_gl, vals))


def _gl_soft_shift_one_level(m_f: float, m_soft: float, g_Y: float, cutoff: str = "gaussian") -> float:
    """Independent composite 64-point Gauss-Legendre quadrature (NO scipy.integrate.quad!)."""
    if m_soft == 0.0:
        return 0.0

    def _inv_pow_diff(r: float, p: float) -> float:
        ef2 = r * r + m_f * m_f
        ratio = (m_soft * m_soft) / ef2
        return (ef2 ** (-0.5 * p)) * math.expm1(-0.5 * p * math.log1p(ratio))

    def integrand(r: float) -> float:
        if cutoff == "gaussian":
            f2 = math.exp(-2.0 * r * r)
            Hf = f2
            df2 = -4.0 * r * f2
        elif cutoff == "rational":
            u = 1.0 + r * r
            f2 = 1.0 / (u * u)
            Hf = (3.0 + r * r) / (3.0 * u**4)
            df2 = -4.0 * r / (u**3)
        else:
            raise ValueError(cutoff)
        d1 = _inv_pow_diff(r, 1.0)
        d3 = _inv_pow_diff(r, 3.0)
        d5 = _inv_pow_diff(r, 5.0)
        I0 = math.pi * (d1 - 0.5 * (m_f * m_f) * d3)
        P = (math.pi * (r**3) / 24.0) * (2.0 * d3 - (m_f * m_f) * d5)
        return (r * r) * Hf * I0 - df2 * P

    # Split [0, R_cut] around characteristic scales + map [R_cut, inf) via r = R_cut / t, t in (0, 1]
    pts = sorted({x for x in (m_f, m_soft, math.sqrt(m_f**2 + m_soft**2), 0.1, 1.0, 3.0, 8.0) if 1e-12 < x < 20.0})
    edges = [0.0] + pts + [20.0]
    val = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        val += _gl_integrate(integrand, a, b, n_pts=64)
    # Tail [20, inf) via t = 20 / r => dr = -20 / t^2 dt
    val += _gl_integrate(lambda t: integrand(20.0 / t) * (20.0 / (t * t)), 1e-9, 1.0, n_pts=64)
    return -(g_Y * g_Y) / (4.0 * math.pi**3) * val


def solve_kk_svd_independent(alpha: float = 3.5, L_half: float = 12.0, N: int = 600) -> dict[str, Any]:
    """Independent Darboux KK diagonalization via direct SVD of D (NO eigh!)."""
    h = (2.0 * L_half) / N
    y_primal = np.linspace(-L_half, L_half, N + 1)
    y_mid = 0.5 * (y_primal[:-1] + y_primal[1:])
    M_mid = alpha * np.tanh(y_mid)

    D = np.zeros((N, N + 1), dtype=np.float64)
    idx = np.arange(N)
    D[idx, idx] = -1.0 / h + 0.5 * M_mid
    D[idx, idx + 1] = 1.0 / h + 0.5 * M_mid

    U, s, Vt = np.linalg.svd(D, full_matrices=True)
    # Smallest singular values are at the end; Vt[-1] is the exact right null vector (zero mode!)
    # Compute direct Rayleigh quotients on H_- = D^T D and H_+ = D D^T to independently verify splitting
    Hm = D.T @ D
    Hp = D @ D.T

    # Right singular vectors ordered ascending by eigenvalue: Vt[-1], Vt[-2], Vt[-3], Vt[-4]
    u_vecs = [Vt[N - k] for k in range(4)]
    evals_m = [float(v @ (Hm @ v)) for v in u_vecs]
    # Left singular vectors for nonzero modes: U[:, N-1], U[:, N-2], U[:, N-3]
    evals_p = [float(U[:, N - 1 - k] @ (Hp @ U[:, N - 1 - k])) for k in range(3)]

    u_modes = []
    for k, vk in enumerate(u_vecs):
        uk = vk / math.sqrt(h)
        if k == 0 and uk[N // 2] < 0.0:
            uk = -uk
        u_modes.append(uk)

    ov000 = float(h * np.sum(u_modes[0] * (u_modes[0] ** 2)))
    rel_overlaps = [float(h * np.sum(u_modes[0] * (uk**2))) / ov000 for uk in u_modes]

    analytic_m = [2.0 * alpha * n - n * n for n in range(4)]
    max_analytic_err = max(abs(evals_m[i] - analytic_m[i]) for i in range(4))
    max_adjoint_split = max(abs(evals_m[i + 1] - evals_p[i]) for i in range(3))
    return {
        "N": int(N),
        "L_half": float(L_half),
        "evals_Hminus": evals_m,
        "evals_Hplus": evals_p,
        "analytic_Hminus": analytic_m,
        "zero_mode_eval": float(evals_m[0]),
        "max_analytic_err": float(max_analytic_err),
        "max_exact_adjoint_splitting": float(max_adjoint_split),
        "yukawa_overlaps_rel_to_y000": rel_overlaps,
    }


def evaluate_p273_g6_independent() -> dict[str, Any]:
    """Independent G6 Sector B P273 cross-check using direct SVD + Gauss-Legendre quadrature."""
    # Exact trigonometric Gauss-Legendre check of <u1|sech^2|u1> = 5/8 vs <v1|sech^2|v1> = 5/6
    # Under x = sin(phi), phi in [-pi/2, pi/2], (1-x^2)^(7/2 - 1) x^2 dx = cos^6(phi) sin^2(phi) dphi
    num_u1 = _gl_integrate(lambda p: (math.cos(p) ** 6) * (math.sin(p) ** 2), -0.5 * math.pi, 0.5 * math.pi, 32)
    den_u1 = _gl_integrate(lambda p: (math.cos(p) ** 4) * (math.sin(p) ** 2), -0.5 * math.pi, 0.5 * math.pi, 32)
    num_v1 = _gl_integrate(lambda p: math.cos(p) ** 6, -0.5 * math.pi, 0.5 * math.pi, 32)
    den_v1 = _gl_integrate(lambda p: math.cos(p) ** 4, -0.5 * math.pi, 0.5 * math.pi, 32)
    r_u1 = num_u1 / den_u1
    r_v1 = num_v1 / den_v1
    if abs(r_u1 - 5.0 / 8.0) > 1e-13 or abs(r_v1 - 5.0 / 6.0) > 1e-13:
        raise RuntimeError(f"G6 P273 opposite-chirality GL check failed: {r_u1}, {r_v1}")

    m_c = solve_kk_svd_independent(3.5, 12.0, 300)
    m_f = solve_kk_svd_independent(3.5, 12.0, 600)
    p_conv = math.log2(m_c["max_analytic_err"] / max(m_f["max_analytic_err"], 1e-16))

    kk_m = [1e-4] + [math.sqrt(ev) / W_LAMBDA for ev in m_f["evals_Hminus"][1:]]
    kk_g = [G0_YUKAWA * r for r in m_f["yukawa_overlaps_rel_to_y000"]]

    def _bench(d_over_w: float) -> dict[str, Any]:
        Md = M_MESS_W * d_over_w
        ms = math.exp(-Md)
        dc_g = [_gl_soft_shift_one_level(mf, ms, gy, "gaussian") for mf, gy in zip(kk_m, kk_g)]
        dc_r = [_gl_soft_shift_one_level(mf, ms, gy, "rational") for mf, gy in zip(kk_m, kk_g)]
        return {
            "d_over_w": float(d_over_w),
            "M_mess_w": float(M_MESS_W),
            "M_mess_d": float(Md),
            "m_soft_over_Lambda": float(ms),
            "kk_masses_over_Lambda": [float(x) for x in kk_m],
            "derived_kk_couplings": [float(x) for x in kk_g],
            "dc_gaussian_per_level": [float(x) for x in dc_g],
            "dc_rational_per_level": [float(x) for x in dc_r],
            "dc_gaussian_tot": float(sum(dc_g)),
            "dc_rational_tot": float(sum(dc_r)),
        }

    y_u1 = kk_g[1]
    y_v1_mis = y_u1 * (r_v1 / r_u1)
    dc_mut_opp = abs(1.0 - (y_v1_mis / y_u1) ** 2) * ((y_u1**2) / (6.0 * math.pi**2) * 0.5)
    dc_mut_thin = abs(sum(_gl_soft_shift_one_level(mf, math.exp(-1.0), gy, "gaussian") for mf, gy in zip(kk_m, kk_g)))
    dc_mut_soft_010 = abs(sum(_gl_soft_shift_one_level(mf, 0.10, gy, "gaussian") for mf, gy in zip(kk_m, kk_g)))

    return {
        "method": "direct_svd_and_64pt_gauss_legendre",
        "superspace_and_control": {
            "opposite_chirality_u1_sech2": "5/8",
            "opposite_chirality_v1_sech2": "5/6",
            "gl_u1_err": float(abs(r_u1 - 5.0 / 8.0)),
            "gl_v1_err": float(abs(r_v1 - 5.0 / 6.0)),
        },
        "compatible_adjoint_kk": {
            "p_conv": float(p_conv),
            "coarse": m_c,
            "fine": m_f,
        },
        "p282_slab_benchmark": _bench(P282_SLAB_D_OVER_W),
        "p272_slab_benchmark": _bench(P272_SLAB_D_OVER_W),
        "mutations": {
            "opposite_chirality_5_8_vs_5_6": float(dc_mut_opp),
            "thin_slab_Md1": float(dc_mut_thin),
            "non_bps_soft_mass_010L": float(dc_mut_soft_010),
        },
    }


# =============================================================================
# 6. G6 Equation-to-Code Self-Audit & Single-Run Driver
# =============================================================================

def run_g6_equation_to_code_audit(bvp: dict[str, Any], xp, n_iter: int = 4) -> dict[str, Any]:
    """Programmatic verification of 6th-order Cholesky M_T^-1, finite-pass IIM reversibility & Chebyshev BVP."""
    issues: list[str] = []
    if bvp["cheb_max_res"] >= 1e-11:
        issues.append(f"cheb_bvp_res_high({bvp['cheb_max_res']:.2e})")

    g24 = make_grid6(xp, 24, 3.6)
    h24 = g24["h"]
    Phi, P, w0, w, uw = build_boosted_seed6_27img(xp, bvp, g24, 0.50)
    Px, Py, Pz = grad6_vec(xp, Phi, h24)
    V_ch, mu_ch, *_ = cholesky4x4_solve_M_tangent(xp, Phi, Px, Py, Pz, P, K4_P282)

    # Verify Cholesky M_T^-1 vs direct dense 5x5 KKT solve at a core site
    c = 12
    ph = to_numpy(Phi)[:, c, c, c]
    px = to_numpy(Px)[:, c, c, c]
    py = to_numpy(Py)[:, c, c, c]
    pz = to_numpy(Pz)[:, c, c, c]
    pv = to_numpy(P)[:, c, c, c]
    trG = float(px @ px + py @ py + pz @ pz)
    M4 = (1.0 + K4_P282 * trG) * np.eye(4) - K4_P282 * (np.outer(px, px) + np.outer(py, py) + np.outer(pz, pz))
    KKT = np.zeros((5, 5), dtype=np.float64)
    KKT[:4, :4] = M4
    KKT[:4, 4] = ph
    KKT[4, :4] = ph
    sol5 = np.linalg.solve(KKT, np.concatenate([pv, [0.0]]))
    chol_err = float(np.linalg.norm(to_numpy(V_ch)[:, c, c, c] - sol5[:4]))
    if chol_err >= 1e-12:
        issues.append(f"cholesky_M_err({chol_err:.2e})")

    # Finite-pass (exact production n_iter) IIM forward/backward reversibility diagnostic (unprojected)
    Phi_f, P_f, w0_f, w_f, uw_f, pn_f, pt_f, _, _ = iim_step_d6(
        xp, Phi, P, w0, w, uw, h24, DT_G6, n_iter=n_iter, project=False, compute_step_diag=False
    )
    Phi_b, P_b, w0_b, w_b, uw_b, *_ = iim_step_d6(
        xp, Phi_f, P_f, w0_f, w_f, uw_f, h24, -DT_G6, n_iter=n_iter, project=False, compute_step_diag=False
    )
    rev_err = float(xp.max(xp.abs(Phi_b - Phi)))
    if rev_err >= 1e-7:
        issues.append(f"iim_reversibility_err({rev_err:.2e})")
    if pn_f >= 1e-7 or pt_f >= 1e-7:
        issues.append(f"iim_single_step_manifold_defect(pn={pn_f:.2e},pt={pt_f:.2e})")

    # Report null (NEVER 0.0!) when CUDA is unavailable; require actual CUDA check for GPU runs
    cuda_d6_err: float | None = None
    if HAS_CUPY and xp is cp:
        py_res = compute_rhs_proca2_d6(xp, Phi, P, w0, w, uw, h24, mag_sign=1.0, compute_step_diag=True)
        ws24 = IIMCudaWorkspace(24)
        eta_cu, sdiag_cu = ws24.eval_rhs(Phi, P, w0, w, uw, h24, K4_P282, GW_P282, 1.0, True)
        cuda_d6_err = max(
            float(cp.max(cp.abs(ws24.kP - py_res[0]))),
            float(cp.max(cp.abs(ws24.kdP - py_res[1]))),
            float(cp.max(cp.abs(ws24.kw0 - py_res[2]))),
            float(cp.max(cp.abs(ws24.kw - py_res[3]))),
            float(cp.max(cp.abs(ws24.kuw - py_res[4]))),
            abs(eta_cu - py_res[5]),
            abs(sdiag_cu[0] - py_res[6][0]) / max(abs(py_res[6][0]), 1.0),
            abs(sdiag_cu[1] - py_res[6][1]) / max(abs(py_res[6][0]), 1.0),
            abs(sdiag_cu[2] - py_res[6][2]),
        )
        del ws24
        if cuda_d6_err >= 1e-13:
            issues.append(f"cuda_vs_python_rhs_rel_err({cuda_d6_err:.2e})")

    free_gpu_pool()
    return {
        "equation_to_code_fidelity": len(issues) == 0,
        "issues": issues,
        "iim_n_iter": int(n_iter),
        "cheb_bvp_max_res": float(bvp["cheb_max_res"]),
        "cholesky_vs_kkt_err": float(chol_err),
        "iim_time_reversibility_err": float(rev_err),
        "iim_step_pre_norm": float(pn_f),
        "iim_step_pre_tang": float(pt_f),
        "cuda_checked": bool(cuda_d6_err is not None),
        "cuda_vs_python_rhs_rel_err": (float(cuda_d6_err) if cuda_d6_err is not None else None),
    }


def run_single_g6_arm(
    xp,
    bvp: dict[str, Any],
    label: str,
    N: int,
    L: float,
    T: float,
    v_init: float,
    mag_sign: float,
    dt: float = DT_G6,
    n_iter: int = 4,
    allow_registered_runs: bool = False,
) -> dict[str, Any]:
    enforce_heldout_interlock(v_init, allow_registered_runs)
    t0 = time.perf_counter()
    launch_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    attempt_id = str(uuid.uuid4())

    grid = make_grid6(xp, N, L)
    h = grid["h"]
    n_rec = int(round(T / DT_REC))
    n_sub = int(round(DT_REC / dt))
    if abs(n_sub * dt - DT_REC) > 1e-12:
        raise ValueError(f"{label}: dt={dt} does not evenly divide dt_rec={DT_REC}")

    Phi, P, w0, w, uw = build_boosted_seed6_27img(xp, bvp, grid, v_init)
    s0 = eval_g6_snapshot(xp, 0.0, Phi, P, w0, w, uw, grid, v_init, 0.0, 0.0)
    H0 = s0["H_tot"]
    Pz0 = s0["Pz"]
    B0 = s0["B_tot"]
    series = [s0]

    max_eta_step = s0["eta_max"]
    max_pn_step = 0.0
    max_pt_step = 0.0
    max_ledg_step = 0.0
    max_pz_step = 0.0
    max_gg_step = s0["gauss_rel_global"]
    nonfinite_at = None

    ws = IIMCudaWorkspace(N) if (HAS_CUPY and xp is cp) else None

    for rec_idx in range(1, n_rec + 1):
        int_pn = 0.0
        int_pt = 0.0
        for _ in range(n_sub):
            if ws is not None:
                Phi, P, w0, w, uw, pn, pt, m_eta, sdiag = ws.step(
                    Phi, P, w0, w, uw, h, dt, mag_sign=mag_sign, n_iter=n_iter, project=True, compute_step_diag=True
                )
            else:
                Phi, P, w0, w, uw, pn, pt, m_eta, sdiag = iim_step_d6(
                    xp, Phi, P, w0, w, uw, h, dt, mag_sign=mag_sign, n_iter=n_iter, project=True, compute_step_diag=True
                )
            max_eta_step = max(max_eta_step, m_eta)
            max_pn_step = max(max_pn_step, pn)
            max_pt_step = max(max_pt_step, pt)
            int_pn = max(int_pn, pn)
            int_pt = max(int_pt, pt)
            if sdiag is not None:
                H_s, Pz_s, gg_s = sdiag
                if not (math.isfinite(H_s) and math.isfinite(Pz_s) and math.isfinite(gg_s)):
                    nonfinite_at = round((rec_idx - 1) * DT_REC, 6)
                    break
                max_ledg_step = max(max_ledg_step, abs(H_s - H0) / H0)
                max_pz_step = max(max_pz_step, abs(Pz_s - Pz0) / H0)
                max_gg_step = max(max_gg_step, gg_s)
        if nonfinite_at is not None:
            break

        t_cur = round(rec_idx * DT_REC, 8)
        row = eval_g6_snapshot(xp, t_cur, Phi, P, w0, w, uw, grid, v_init, int_pn, int_pt)
        series.append(row)
        max_eta_step = max(max_eta_step, row["eta_max"])
        max_ledg_step = max(max_ledg_step, abs(row["H_tot"] - H0) / H0)
        max_pz_step = max(max_pz_step, abs(row["Pz"] - Pz0) / H0)
        max_gg_step = max(max_gg_step, row["gauss_rel_global"])

    z_unw = [series[0]["z_cm_per"]]
    for idx in range(1, len(series)):
        raw_dz = series[idx]["z_cm_per"] - series[idx - 1]["z_cm_per"]
        dz = ((raw_dz + 0.5 * L) % L) - 0.5 * L
        if dz <= -0.5 * L:
            dz += L
        z_unw.append(z_unw[-1] + dz)
    ts = np.array([s["t"] for s in series], dtype=np.float64)
    v_fit = float(np.polyfit(ts, np.array(z_unw, dtype=np.float64), 1)[0]) if len(series) >= 2 else None
    late_ratios = [s["rz_over_rperp"] for s in series if s["t"] >= 0.5 * T - 1e-9]
    late_aspect = float(np.mean(late_ratios)) if late_ratios else None
    mean_H = float(np.mean([s["H_tot"] for s in series])) if series else None
    mean_Pz = float(np.mean([s["Pz"] for s in series])) if series else None
    is_complete = bool(nonfinite_at is None and len(series) == n_rec + 1)
    wall_s = time.perf_counter() - t0

    rec = {
        "summary": {
            "complete": is_complete,
            "incomplete": not is_complete,
            "nonfinite_at": nonfinite_at,
            "launch_utc": launch_utc,
            "attempt_id": attempt_id,
            "N": int(N),
            "L": float(L),
            "T": float(T),
            "dt": float(dt),
            "n_iter": int(n_iter),
            "v_init": float(v_init),
            "mag_sign": float(mag_sign),
            "H0": float(H0),
            "B0": float(B0),
            "v_fit": v_fit,
            "late_aspect": late_aspect,
            "mean_H": mean_H,
            "mean_Pz": mean_Pz,
            "max_ledger_rel_step": float(max_ledg_step),
            "wall_s": float(wall_s),
        },
        "step_extrema": {
            "max_eta_step": float(max_eta_step),
            "max_pre_norm_step": float(max_pn_step),
            "max_pre_tang_step": float(max_pt_step),
            "max_ledger_rel_step": float(max_ledg_step),
            "max_Pz_rel_step": float(max_pz_step),
            "max_gauss_rel_step": float(max_gg_step),
        },
        "series": series,
    }
    inv_g = math.sqrt(1.0 - v_init * v_init)
    asp_str = f"{late_aspect:.5f} (err={100.0 * abs(late_aspect - inv_g) / inv_g:.3f}%)" if late_aspect is not None else "incomplete"
    vf_str = f"{v_fit:.5f}" if v_fit is not None else "null"
    print(
        f"[{label:19s}] N={N:3d} L={L:.1f} v={v_init:.2f} ms={mag_sign:+.0f} | "
        f"v_fit={vf_str} asp={asp_str} "
        f"eta={max_eta_step:.4f} ledg={max_ledg_step:.2e} Pz_d={max_pz_step:.2e} "
        f"gg={max_gg_step:.2e} pn={max_pn_step:.2e} ({wall_s:.1f}s)",
        flush=True,
    )
    del Phi, P, w0, w, uw, grid, ws
    free_gpu_pool()
    return rec


def main() -> int:
    ap = argparse.ArgumentParser(description="M13.5 Independent 6th-Order G6 Auditor.")
    ap.add_argument("--mode", choices=("unit_test", "calibration", "registered"), default="unit_test")
    ap.add_argument("--backend", choices=("auto", "cupy", "numpy"), default="auto")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--arms", nargs="*", help="Optional subset of G6 arm labels.")
    ap.add_argument("--n-iter", type=int, default=4, help="IIM fixed-point corrector passes (pinned to 4 in registered mode).")
    ap.add_argument(
        "--allow-registered-runs",
        action="store_true",
        help="Required to unlock --mode registered and any held-out prospective speed v in (0.55, 0.65) (NEVER set before PR merge!).",
    )
    args = ap.parse_args()

    # Enforce strict zero-peeking interlock BEFORE any BVP solve or GPU allocation
    if args.mode == "registered" and not args.allow_registered_runs:
        print(
            "[BLOCKED] --mode registered executes the held-out prospective v=0.60 G6 audit roster. "
            "Pass --allow-registered-runs ONLY after the OpenWave pre-registration PR merges!",
            file=sys.stderr,
        )
        raise SystemExit(2)
    if args.mode == "registered" and args.n_iter != 4:
        print(
            f"[BLOCKED] Registered G6 mode pins n_iter=4 (got --n-iter {args.n_iter}).",
            file=sys.stderr,
        )
        raise SystemExit(2)

    t_start = time.perf_counter()
    print("[G6 BVP] Solving independent Chebyshev spectral radial BVP (M=128, r_max=7.0)...", flush=True)
    bvp = solve_p282_chebyshev_bvp(r_max=7.0, M_cheb=128)
    print(f"[G6 BVP] max residual = {bvp['cheb_max_res']:.2e}", flush=True)

    xp = get_xp(args.backend)
    e2c = run_g6_equation_to_code_audit(bvp, xp, n_iter=args.n_iter)
    print(f"[G6 E2C] fidelity={e2c['equation_to_code_fidelity']} issues={e2c['issues']} rev={e2c['iim_time_reversibility_err']:.2e}", flush=True)

    if args.mode == "unit_test":
        p273_aud = evaluate_p273_g6_independent()
        out = {
            "equation_to_code_fidelity": e2c["equation_to_code_fidelity"],
            "equation_to_code_audit": e2c,
            "p273_audit": p273_aud,
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(json.dumps(e2c, indent=2, allow_nan=False))
        print(f"[G6 P273] P282 dc_g={p273_aud['p282_slab_benchmark']['dc_gaussian_tot']:.3e}, muts={p273_aud['mutations']}")
        return 0 if e2c["equation_to_code_fidelity"] else 1

    is_registered = args.mode == "registered"
    expected_mode = "registered" if is_registered else "calibration"
    roster = G6_REGISTERED_ROSTER if is_registered else G6_CALIBRATION_ROSTER

    if args.out.exists():
        payload = json.loads(args.out.read_text(encoding="utf-8"))
        existing_mode = payload.get("mode")
        if existing_mode != expected_mode:
            print(
                f"[BLOCKED] Output file {args.out} has mode={existing_mode!r}, refusing to mix with mode={expected_mode!r}!",
                file=sys.stderr,
            )
            raise SystemExit(2)
        payload.setdefault("runs", {})
        payload.setdefault("supplemental_repeats", {})
        payload.setdefault("aborted_attempts", {})
    else:
        payload = {
            "schema_version": "m13_5_v1",
            "task": "M13.5",
            "auditor": "G6_independent_D6_Cholesky_Proca2_IIM_Cheb_SVD_GL",
            "mode": expected_mode,
            "heldout_v_registered" if is_registered else "heldout_v_excluded": 0.60,
            "equation_to_code_fidelity": e2c["equation_to_code_fidelity"],
            "equation_to_code_audit": e2c,
            "runs": {},
            "supplemental_repeats": {},
            "aborted_attempts": {},
        }

    if "p273_audit" not in payload:
        print("[G6 P273] Running independent SVD + Gauss-Legendre P273 cross-check...", flush=True)
        payload["p273_audit"] = evaluate_p273_g6_independent()

    selected = set(args.arms) if args.arms else {row[0] for row in roster}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for label, N, L, T, v_init, mag_sign in roster:
        if label not in selected:
            continue
        rec = run_single_g6_arm(
            xp, bvp, label, N, L, T, v_init, mag_sign,
            dt=DT_G6, n_iter=args.n_iter, allow_registered_runs=args.allow_registered_runs,
        )
        # Enforce § 2 first-attempt retention: NEVER demote ANY returned registered record
        # (complete OR incomplete/nonfinite!) to aborted_attempts; repeats go strictly to supplemental_repeats!
        existing_rec = payload["runs"].get(label)
        if is_registered and isinstance(existing_rec, dict):
            payload["supplemental_repeats"].setdefault(label, []).append(rec)
            print(f"[FIRST-ATTEMPT RETAINED] {label} already recorded; archived repeat in supplemental_repeats.", flush=True)
        else:
            payload["runs"][label] = rec
        args.out.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    payload["total_wall_s"] = float(time.perf_counter() - t_start)
    args.out.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[DONE] Wrote M13.5 G6 audit output to {args.out} ({payload['total_wall_s']:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
