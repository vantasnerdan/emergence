#!/usr/bin/env python3
"""
P285 3D Boosted P282 (pi + E_4 + omega) GPU Solver & 6-Speed Lorentz Sweep
==========================================================================

Runs the 6-speed relativistic boost sweep on pinned v0.2.1 P282 parameters
(zero fitted baryon parameters, f_pi = 1 units):
  v in {0.00, 0.25, 0.40, 0.50, 0.65, 0.75}  (explicitly avoiding 0.55 < |v| < 0.65)
plus 4 exposing transverse magnetic-pinch broadening controls:
  mag_drop (mag_sign =  0.0) and mag_flip (mag_sign = -1.0) at v = 0.50 and v = 0.65.

Uses the verified 4th-order periodic D4 + RK4 + exact 3x3 Woodbury tangent solve +
exact Proca (w0, w, Ew) fused CUDA RawKernel solver (bit-accurate to Python reference).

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
from pathlib import Path
from typing import Any

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
from scipy.integrate import solve_bvp, trapezoid
from scipy.optimize import linprog

try:
    import cupy as cp  # type: ignore
    HAS_CUPY = True
except Exception:
    cp = None
    HAS_CUPY = False

# Pinned v0.2.1 P282 constants (f_pi = 1 units; zero fitted baryon parameters)
F_PI_MEV = 92.4
M_PI = 139.57 / F_PI_MEV
M_V = 775.26 / F_PI_MEV
K4_P282 = 0.0189270
GW_P282 = 8.68840
TWO_PI2 = 2.0 * math.pi**2
R0_REF = 0.22790543003659547
M0_REF = 14.559515179297085
DT_REC = 0.20

# Guard open interval (0.55, 0.65) so prospective OpenWave v=0.60 band is never touched
HELDOUT_V_LO = 0.55
HELDOUT_V_HI = 0.65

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

# P285 10-arm roster: (label, v_init, mag_sign, group)
P285_ROSTER: list[tuple[str, float, float, str]] = [
    ("v00", 0.00, 1.0, "primary"),
    ("v25", 0.25, 1.0, "primary"),
    ("v40", 0.40, 1.0, "primary"),
    ("v50", 0.50, 1.0, "primary"),
    ("v65", 0.65, 1.0, "primary"),
    ("v75", 0.75, 1.0, "primary"),
    ("v50_mag_drop", 0.50, 0.0, "control"),
    ("v50_mag_flip", 0.50, -1.0, "control"),
    ("v65_mag_drop", 0.65, 0.0, "control"),
    ("v65_mag_flip", 0.65, -1.0, "control"),
]


def check_v_band(v: float) -> None:
    if HELDOUT_V_LO < abs(float(v)) < HELDOUT_V_HI:
        raise ValueError(f"Speed v={v:.4f} lies inside reserved open band ({HELDOUT_V_LO}, {HELDOUT_V_HI}).")


def get_xp(backend: str = "auto"):
    if backend == "cupy":
        if not HAS_CUPY:
            raise RuntimeError("CuPy requested but not available.")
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
# 1. Exact Static 1D Radial P282 BVP & Cubic Hermite Lookup Table
# =============================================================================

def solve_p282_radial_bvp(
    r_max: float = 7.0,
    r_min: float = 1e-3,
    m_pi: float = M_PI,
    m_v: float = M_V,
    k4: float = K4_P282,
    g_w: float = GW_P282,
) -> dict[str, Any]:
    rbm = np.geomspace(r_min, r_max, 400)
    rbm[0], rbm[-1] = r_min, r_max

    def make_ode_bc(mv_c: float, k4_c: float, gw_c: float):
        cc = gw_c / TWO_PI2

        def ode(r, y):
            f_, fp_, u_, up_ = y
            sf_, s2f_ = np.sin(f_), np.sin(2.0 * f_)
            w0p_ = (r * up_ - u_) / (r * r)
            denom = r * r + 2.0 * k4_c * (sf_ * sf_)
            fpp_ = (
                -2.0 * r * fp_
                - k4_c * s2f_ * (fp_ * fp_)
                + s2f_ * (1.0 + k4_c * sf_ * sf_ / (r * r))
                + r * r * (m_pi * m_pi) * sf_
                + cc * w0p_ * sf_ * sf_
            ) / denom
            upp_ = (mv_c * mv_c) * u_ + cc * fp_ * (sf_ * sf_) / r
            return np.vstack([fp_, fpp_, up_, upp_])

        def bc(ya, yb):
            fa, fpa, ua, upa = ya
            fb, fpb, ub, upb = yb
            bc_f0 = (fa - math.pi) - fpa * r_min
            bc_u0 = (r_min * upa - ua) - (1.0 / 3.0) * (mv_c * mv_c * ua + cc * (fpa**3) * r_min) * (r_min**2)
            kr = m_pi * r_max
            slope_f = (kr * kr + 2.0 * kr + 2.0) / (r_max * (1.0 + kr))
            return np.array([bc_f0, bc_u0, fpb + slope_f * fb, upb + mv_c * ub])

        return ode, bc

    f_init = 2.0 * np.arctan((0.7 / rbm) ** 2) * np.exp(-0.5 * m_pi * rbm)
    u_init = rbm * 0.5 * np.exp(-1.5 * rbm)
    y_c = np.vstack([f_init, np.gradient(f_init, rbm), u_init, np.gradient(u_init, rbm)])
    x_c = rbm
    for mv_s in (2.5, 4.5, 6.5, m_v):
        k4_s = k4 if mv_s == m_v else max(k4, 0.03)
        sol = solve_bvp(*make_ode_bc(mv_s, k4_s, g_w), x_c, y_c, tol=1e-7, bc_tol=1e-9, max_nodes=30000)
        if not sol.success:
            raise RuntimeError(f"P282 BVP continuation failed at m_V={mv_s}: {sol.message}")
        x_c, y_c = sol.x, sol.y
    sol = solve_bvp(*make_ode_bc(m_v, k4, g_w), x_c, y_c, tol=1e-9, bc_tol=1e-11, max_nodes=50000)
    if not sol.success:
        raise RuntimeError(f"P282 BVP polish failed: {sol.message}")

    rq = np.geomspace(r_min, r_max, 5000)
    rq[0], rq[-1] = r_min, r_max
    fv, fpv, uv, upv = sol.sol(rq)
    w0v = uv / rq
    sf = np.sin(fv)
    s2 = sf * sf
    b0 = -(1.0 / TWO_PI2) * (s2 / (rq * rq)) * fpv
    b_tot = float(4.0 * math.pi * trapezoid(rq * rq * b0, rq))
    r0 = math.sqrt(float(4.0 * math.pi * trapezoid((rq**4) * b0, rq) / b_tot))
    e2 = float(2.0 * math.pi * trapezoid(rq * rq * fpv * fpv + 2.0 * s2, rq))
    e0 = float(4.0 * math.pi * (m_pi**2) * trapezoid(rq * rq * (1.0 - np.cos(fv)), rq))
    e4 = float(2.0 * math.pi * k4 * trapezoid(2.0 * s2 * fpv * fpv + (s2 * s2) / (rq * rq), rq))
    ew = float(2.0 * math.pi * g_w * trapezoid(rq * rq * b0 * w0v, rq))
    m0 = e2 + e0 + e4 + ew

    n_tab = int(round(r_max / 5e-4))
    r_tab = np.linspace(0.0, r_max, n_tab + 1)
    F_tab = np.empty_like(r_tab)
    Fp_tab = np.empty_like(r_tab)
    w0_tab = np.empty_like(r_tab)
    w0p_tab = np.empty_like(r_tab)

    f0_p = float(sol.y[1, 0])
    w0_0 = float(sol.y[2, 0] / r_min)
    w0_dd0 = (m_v * m_v * w0_0 + (g_w / TWO_PI2) * (f0_p**3)) / 3.0

    F_tab[0], Fp_tab[0], w0_tab[0], w0p_tab[0] = math.pi, f0_p, w0_0, 0.0
    m_in = r_tab > r_min
    r_in = r_tab[m_in]
    fi, fpi, ui, upi = sol.sol(r_in)
    F_tab[m_in], Fp_tab[m_in] = fi, fpi
    w0_tab[m_in] = ui / r_in
    w0p_tab[m_in] = (r_in * upi - ui) / (r_in * r_in)

    m_tiny = (r_tab > 0.0) & (~m_in)
    if np.any(m_tiny):
        rt = r_tab[m_tiny]
        F_tab[m_tiny] = math.pi + f0_p * rt
        Fp_tab[m_tiny] = f0_p
        w0_tab[m_tiny] = w0_0 + 0.5 * w0_dd0 * rt * rt
        w0p_tab[m_tiny] = w0_dd0 * rt

    return {
        "sol": sol, "r_max": float(r_max), "dr": float(r_max / n_tab), "n_tab": int(n_tab),
        "F_tab": F_tab, "Fp_tab": Fp_tab, "w0_tab": w0_tab, "w0p_tab": w0p_tab,
        "F_end": float(F_tab[-1]), "w0_end": float(w0_tab[-1]),
        "M0": float(m0), "r0": float(r0), "B_tot": float(b_tot), "E_omega_frac": float(ew / m0),
    }


def eval_radial_hermite(xp, R, bvp: dict[str, Any], m_pi: float = M_PI, m_v: float = M_V):
    r_max, dr, n_tab = bvp["r_max"], bvp["dr"], bvp["n_tab"]
    key = "gpu_tabs" if (HAS_CUPY and xp is cp) else "cpu_tabs"
    if key not in bvp:
        bvp[key] = (
            xp.asarray(bvp["F_tab"]), xp.asarray(bvp["Fp_tab"]),
            xp.asarray(bvp["w0_tab"]), xp.asarray(bvp["w0p_tab"]),
        )
    F_tab, Fp_tab, w0_tab, w0p_tab = bvp[key]

    inside = R < r_max
    R_cl = xp.clip(R, 0.0, r_max - 1e-12)
    s = R_cl / dr
    idx = xp.clip(xp.floor(s).astype(xp.int64), 0, n_tab - 1)
    t = s - idx
    t2 = t * t
    t3 = t2 * t

    h00, h10, h01, h11 = 2.0 * t3 - 3.0 * t2 + 1.0, t3 - 2.0 * t2 + t, -2.0 * t3 + 3.0 * t2, t3 - t2
    dh00, dh10, dh01, dh11 = (6.0 * t2 - 6.0 * t) / dr, 3.0 * t2 - 4.0 * t + 1.0, (-6.0 * t2 + 6.0 * t) / dr, 3.0 * t2 - 2.0 * t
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


# =============================================================================
# 2. 4th-Order Periodic Operators & Exact Woodbury / Hyperbolicity eta(x)
# =============================================================================

def d1(xp, f, ax: int, h: float):
    return (-xp.roll(f, -2, axis=ax) + 8.0 * xp.roll(f, -1, axis=ax) - 8.0 * xp.roll(f, 1, axis=ax) + xp.roll(f, 2, axis=ax)) / (12.0 * h)


def grad4_vec(xp, Phi, h: float):
    inv = 1.0 / (12.0 * h)
    Px = (-xp.roll(Phi, -2, axis=1) + 8.0 * xp.roll(Phi, -1, axis=1) - 8.0 * xp.roll(Phi, 1, axis=1) + xp.roll(Phi, 2, axis=1)) * inv
    Py = (-xp.roll(Phi, -2, axis=2) + 8.0 * xp.roll(Phi, -1, axis=2) - 8.0 * xp.roll(Phi, 1, axis=2) + xp.roll(Phi, 2, axis=2)) * inv
    Pz = (-xp.roll(Phi, -2, axis=3) + 8.0 * xp.roll(Phi, -1, axis=3) - 8.0 * xp.roll(Phi, 1, axis=3) + xp.roll(Phi, 2, axis=3)) * inv
    return Px, Py, Pz


def lap4_vec(xp, Phi, h: float):
    inv = 1.0 / (12.0 * h * h)
    out = -90.0 * Phi
    for ax in (1, 2, 3):
        out = out + 16.0 * (xp.roll(Phi, -1, axis=ax) + xp.roll(Phi, 1, axis=ax)) - (xp.roll(Phi, -2, axis=ax) + xp.roll(Phi, 2, axis=ax))
    return out * inv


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


def cross4(xp, u, v, w):
    u0, u1, u2, u3 = u[0], u[1], u[2], u[3]
    v0, v1, v2, v3 = v[0], v[1], v[2], v[3]
    w0, w1, w2, w3 = w[0], w[1], w[2], w[3]
    c0 = u1 * (v2 * w3 - v3 * w2) - u2 * (v1 * w3 - v3 * w1) + u3 * (v1 * w2 - v2 * w1)
    c1 = -(u0 * (v2 * w3 - v3 * w2) - u2 * (v0 * w3 - v3 * w0) + u3 * (v0 * w2 - v2 * w0))
    c2 = u0 * (v1 * w3 - v3 * w1) - u1 * (v0 * w3 - v3 * w0) + u3 * (v0 * w1 - v1 * w0)
    c3 = -(u0 * (v1 * w2 - v2 * w1) - u1 * (v0 * w2 - v2 * w0) + u2 * (v0 * w1 - v1 * w0))
    return xp.stack((c0, c1, c2, c3), axis=0)


def make_grid(xp, N: int, L: float, m_v: float = M_V) -> dict[str, Any]:
    h = L / N
    dV = h**3
    coords = -0.5 * L + (xp.arange(N, dtype=xp.float64) + 0.5) * h
    X, Y, Z = xp.meshgrid(coords, coords, coords, indexing="ij")
    freqs = 2.0 * math.pi * xp.fft.fftfreq(N, d=h)
    keff = (8.0 * xp.sin(freqs * h) - xp.sin(2.0 * freqs * h)) / (6.0 * h)
    KX, KY, KZ = xp.meshgrid(keff, keff, keff, indexing="ij")
    inv_helm = 1.0 / (KX * KX + KY * KY + KZ * KZ + m_v * m_v)
    ang_x, ang_y, ang_z = (2.0 * math.pi / L) * X, (2.0 * math.pi / L) * Y, (2.0 * math.pi / L) * Z
    return {
        "N": int(N), "L": float(L), "h": float(h), "dV": float(dV), "m_v": float(m_v),
        "X": X, "Y": Y, "Z": Z, "inv_helm": inv_helm,
        "cos_x": xp.cos(ang_x), "sin_x": xp.sin(ang_x),
        "cos_y": xp.cos(ang_y), "sin_y": xp.sin(ang_y),
        "cos_z": xp.cos(ang_z), "sin_z": xp.sin(ang_z),
    }


def apply_G(xp, field, grid: dict[str, Any]):
    return xp.ascontiguousarray(xp.fft.ifftn(xp.fft.fftn(field) * grid["inv_helm"]).real)


def proj_tangent(xp, Phi, g):
    return g - xp.sum(Phi * g, axis=0, keepdims=True) * Phi


def compute_eta_all_direction(xp, Phi, V, Px, Py, Pz, k4: float) -> float:
    if k4 == 0.0:
        return 0.0
    inv_nrm = 1.0 / xp.sqrt(xp.maximum(xp.sum(Phi * Phi, axis=0), 1e-30))
    Phat = Phi * inv_nrm[None]
    X0 = Px * inv_nrm[None]; X0 = X0 - xp.sum(Phat * X0, axis=0, keepdims=True) * Phat
    X1 = Py * inv_nrm[None]; X1 = X1 - xp.sum(Phat * X1, axis=0, keepdims=True) * Phat
    X2 = Pz * inv_nrm[None]; X2 = X2 - xp.sum(Phat * X2, axis=0, keepdims=True) * Phat
    VT = V - xp.sum(Phat * V, axis=0, keepdims=True) * Phat

    Gxx, Gyy, Gzz = xp.sum(X0 * X0, axis=0), xp.sum(X1 * X1, axis=0), xp.sum(X2 * X2, axis=0)
    Gxy, Gxz, Gyz = xp.sum(X0 * X1, axis=0), xp.sum(X0 * X2, axis=0), xp.sum(X1 * X2, axis=0)
    V2 = xp.sum(VT * VT, axis=0)
    a00, a11, a22 = 1.0 + k4 * Gxx, 1.0 + k4 * Gyy, 1.0 + k4 * Gzz
    a01, a02, a12 = k4 * Gxy, k4 * Gxz, k4 * Gyz
    c00 = a11 * a22 - a12 * a12
    c01 = a02 * a12 - a01 * a22
    c02 = a01 * a12 - a02 * a11
    c11 = a00 * a22 - a02 * a02
    c12 = a01 * a02 - a00 * a12
    c22 = a00 * a11 - a01 * a01
    inv_det = 1.0 / (a00 * c00 + a01 * c01 + a02 * c02)
    q0, q1, q2 = xp.sum(X0 * VT, axis=0), xp.sum(X1 * VT, axis=0), xp.sum(X2 * VT, axis=0)
    quad = (c00 * q0 * q0 + c11 * q1 * q1 + c22 * q2 * q2 + 2.0 * (c01 * q0 * q1 + c02 * q0 * q2 + c12 * q1 * q2)) * inv_det
    return float(xp.max(k4 * V2 - (k4 * k4) * quad))


def solve_M_tangent(xp, Phi, Px, Py, Pz, P_vec, k4: float):
    Gxx, Gyy, Gzz = xp.sum(Px * Px, axis=0), xp.sum(Py * Py, axis=0), xp.sum(Pz * Pz, axis=0)
    Gxy, Gxz, Gyz = xp.sum(Px * Py, axis=0), xp.sum(Px * Pz, axis=0), xp.sum(Py * Pz, axis=0)
    if k4 == 0.0:
        phi2 = xp.maximum(xp.sum(Phi * Phi, axis=0), 1e-30)
        v = P_vec - (xp.sum(Phi * P_vec, axis=0) / phi2)[None] * Phi
        return v, xp.zeros_like(Phi[0]), Gxx, Gyy, Gzz, Gxy, Gxz, Gyz

    alpha = 1.0 + k4 * (Gxx + Gyy + Gzz)
    s00, s11, s22 = alpha - k4 * Gxx, alpha - k4 * Gyy, alpha - k4 * Gzz
    s01, s02, s12 = -k4 * Gxy, -k4 * Gxz, -k4 * Gyz
    c00 = s11 * s22 - s12 * s12
    c01 = s02 * s12 - s01 * s22
    c02 = s01 * s12 - s02 * s11
    c11 = s00 * s22 - s02 * s02
    c12 = s01 * s02 - s00 * s12
    c22 = s00 * s11 - s01 * s01
    inv_det = 1.0 / (s00 * c00 + s01 * c01 + s02 * c02)

    def apply_Minv(rhs_vec):
        b0, b1, b2 = xp.sum(Px * rhs_vec, axis=0), xp.sum(Py * rhs_vec, axis=0), xp.sum(Pz * rhs_vec, axis=0)
        y0 = (c00 * b0 + c01 * b1 + c02 * b2) * inv_det
        y1 = (c01 * b0 + c11 * b1 + c12 * b2) * inv_det
        y2 = (c02 * b0 + c12 * b1 + c22 * b2) * inv_det
        return (rhs_vec + k4 * (y0[None] * Px + y1[None] * Py + y2[None] * Pz)) / alpha[None]

    v0 = apply_Minv(P_vec)
    u0 = apply_Minv(Phi)
    mu = xp.sum(Phi * v0, axis=0) / xp.sum(Phi * u0, axis=0)
    return v0 - mu[None] * u0, mu, Gxx, Gyy, Gzz, Gxy, Gxz, Gyz


def apply_M_local(xp, Px, Py, Pz, vec, k4: float):
    if k4 == 0.0:
        return vec.copy()
    trG = xp.sum(Px * Px, axis=0) + xp.sum(Py * Py, axis=0) + xp.sum(Pz * Pz, axis=0)
    return (1.0 + k4 * trG)[None] * vec - k4 * (
        xp.sum(Px * vec, axis=0)[None] * Px + xp.sum(Py * vec, axis=0)[None] * Py + xp.sum(Pz * vec, axis=0)[None] * Pz
    )


def compute_dyn_rhs(
    xp, Phi, P, w0, w, Ew, h: float,
    k4: float = K4_P282, g_w: float = GW_P282, m_pi: float = M_PI, m_v: float = M_V,
    mag_sign: float = 1.0, compute_step_diag: bool = False,
):
    Px, Py, Pz = grad4_vec(xp, Phi, h)
    V, mu, Gxx, Gyy, Gzz, Gxy, Gxz, Gyz = solve_M_tangent(xp, Phi, Px, Py, Pz, P, k4)
    V2 = xp.sum(V * V, axis=0)
    eta_max = compute_eta_all_direction(xp, Phi, V, Px, Py, Pz, k4)

    lapP = lap4_vec(xp, Phi, h)
    dP_unproj = lapP + mu[None] * V
    dP_unproj[0] = dP_unproj[0] + (m_pi * m_pi)

    if k4 != 0.0:
        trG = Gxx + Gyy + Gzz
        Vdx, Vdy, Vdz = xp.sum(V * Px, axis=0), xp.sum(V * Py, axis=0), xp.sum(V * Pz, axis=0)
        Kx = k4 * ((trG - V2 - Gxx)[None] * Px + Vdx[None] * V - Gxy[None] * Py - Gxz[None] * Pz)
        Ky = k4 * ((trG - V2 - Gyy)[None] * Py + Vdy[None] * V - Gxy[None] * Px - Gyz[None] * Pz)
        Kz = k4 * ((trG - V2 - Gzz)[None] * Pz + Vdz[None] * V - Gxz[None] * Px - Gyz[None] * Py)
        F4 = (
            (-xp.roll(Kx, -2, axis=1) + 8.0 * xp.roll(Kx, -1, axis=1) - 8.0 * xp.roll(Kx, 1, axis=1) + xp.roll(Kx, 2, axis=1))
            + (-xp.roll(Ky, -2, axis=2) + 8.0 * xp.roll(Ky, -1, axis=2) - 8.0 * xp.roll(Ky, 1, axis=2) + xp.roll(Ky, 2, axis=2))
            + (-xp.roll(Kz, -2, axis=3) + 8.0 * xp.roll(Kz, -1, axis=3) - 8.0 * xp.roll(Kz, 1, axis=3) + xp.roll(Kz, 2, axis=3))
        ) / (12.0 * h)
        dP_unproj = dP_unproj + F4

    Bw = None
    if g_w != 0.0:
        c_inv = 1.0 / TWO_PI2
        cyz, czx, cxy = cross4(xp, Phi, Py, Pz), cross4(xp, Phi, Pz, Px), cross4(xp, Phi, Px, Py)
        B_vec = xp.stack((-c_inv * xp.sum(V * cyz, axis=0), -c_inv * xp.sum(V * czx, axis=0), -c_inv * xp.sum(V * cxy, axis=0)), axis=0)
        Bw = curl4(xp, w, h)
        dP_unproj = dP_unproj - (g_w * c_inv) * (Ew[0][None] * cyz + Ew[1][None] * czx + Ew[2][None] * cxy)
        if mag_sign != 0.0:
            dP_unproj = dP_unproj + (mag_sign * g_w * c_inv) * (
                Bw[0][None] * cross4(xp, Phi, V, Px)
                + Bw[1][None] * cross4(xp, Phi, V, Py)
                + Bw[2][None] * cross4(xp, Phi, V, Pz)
            )
        dw = -Ew - grad4_scalar(xp, w0, h)
        dEw = curl4(xp, Bw, h) + (m_v * m_v) * w - g_w * B_vec
        dw0 = -div4(xp, w, h)
    else:
        dw0, dw, dEw = xp.zeros_like(w0), xp.zeros_like(w), xp.zeros_like(Ew)

    phi2 = xp.maximum(xp.sum(Phi * Phi, axis=0), 1e-30)
    lam = (xp.sum(Phi * dP_unproj, axis=0) + xp.sum(V * P, axis=0)) / phi2
    dP = dP_unproj - lam[None] * Phi

    step_diag = None
    if compute_step_diag:
        dV = h**3
        e_kin = 0.5 * xp.sum(P * V, axis=0)
        e_grad = -0.5 * xp.sum(Phi * lapP, axis=0)
        e_mass = (m_pi * m_pi) * (1.0 - Phi[0])
        e_4 = 0.5 * k4 * ((Gxx * Gyy - Gxy * Gxy) + (Gxx * Gzz - Gxz * Gxz) + (Gyy * Gzz - Gyz * Gyz))
        if g_w != 0.0:
            e_vec = 0.5 * (xp.sum(Ew * Ew, axis=0) + xp.sum(Bw * Bw, axis=0) + (m_v * m_v) * (w0 * w0 + xp.sum(w * w, axis=0)))
            ExB_z = Ew[0] * Bw[1] - Ew[1] * Bw[0]
            Pz_val = float(xp.sum(-xp.sum(P * Pz, axis=0) + ExB_z + (m_v * m_v) * w0 * w[2]) * dV)
            B0 = -(1.0 / TWO_PI2) * xp.sum(Phi * cross4(xp, Px, Py, Pz), axis=0)
            G_res = div4(xp, Ew, h) + (m_v * m_v) * w0 - g_w * B0
            src_l2 = float(xp.sqrt(xp.sum((g_w * B0) ** 2)))
            gg = float(xp.sqrt(xp.sum(G_res * G_res)) / max(src_l2, 1e-30))
        else:
            e_vec = xp.zeros_like(w0)
            Pz_val = float(xp.sum(-xp.sum(P * Pz, axis=0)) * dV)
            gg = 0.0
        step_diag = (float(xp.sum(e_kin + e_grad + e_mass + e_4 + e_vec) * dV), Pz_val, gg)

    return V, dP, dw0, dw, dEw, eta_max, step_diag


def rk4_step(xp, Phi, P, w0, w, Ew, h: float, dt: float, k4: float = K4_P282, g_w: float = GW_P282, mag_sign: float = 1.0, compute_step_diag: bool = True):
    k1_Phi, k1_P, k1_w0, k1_w, k1_Ew, m1, step_diag = compute_dyn_rhs(xp, Phi, P, w0, w, Ew, h, k4=k4, g_w=g_w, mag_sign=mag_sign, compute_step_diag=compute_step_diag)
    k2_Phi, k2_P, k2_w0, k2_w, k2_Ew, m2, _ = compute_dyn_rhs(xp, Phi + 0.5 * dt * k1_Phi, P + 0.5 * dt * k1_P, w0 + 0.5 * dt * k1_w0, w + 0.5 * dt * k1_w, Ew + 0.5 * dt * k1_Ew, h, k4=k4, g_w=g_w, mag_sign=mag_sign)
    k3_Phi, k3_P, k3_w0, k3_w, k3_Ew, m3, _ = compute_dyn_rhs(xp, Phi + 0.5 * dt * k2_Phi, P + 0.5 * dt * k2_P, w0 + 0.5 * dt * k2_w0, w + 0.5 * dt * k2_w, Ew + 0.5 * dt * k2_Ew, h, k4=k4, g_w=g_w, mag_sign=mag_sign)
    k4_Phi, k4_P, k4_w0, k4_w, k4_Ew, m4, _ = compute_dyn_rhs(xp, Phi + dt * k3_Phi, P + dt * k3_P, w0 + dt * k3_w0, w + dt * k3_w, Ew + dt * k3_Ew, h, k4=k4, g_w=g_w, mag_sign=mag_sign)
    c = dt / 6.0
    Phi_raw = Phi + c * (k1_Phi + 2.0 * k2_Phi + 2.0 * k3_Phi + k4_Phi)
    P_raw = P + c * (k1_P + 2.0 * k2_P + 2.0 * k3_P + k4_P)
    w0_n = w0 + c * (k1_w0 + 2.0 * k2_w0 + 2.0 * k3_w0 + k4_w0)
    w_n = w + c * (k1_w + 2.0 * k2_w + 2.0 * k3_w + k4_w)
    Ew_n = Ew + c * (k1_Ew + 2.0 * k2_Ew + 2.0 * k3_Ew + k4_Ew)
    nrm = xp.sqrt(xp.sum(Phi_raw * Phi_raw, axis=0))
    pre_norm = float(xp.max(xp.abs(nrm - 1.0)))
    Phi_n = Phi_raw / nrm[None]
    tang = xp.sum(Phi_n * P_raw, axis=0)
    pre_tang = float(xp.max(xp.abs(tang)))
    P_n = P_raw - tang[None] * Phi_n
    return Phi_n, P_n, w0_n, w_n, Ew_n, pre_norm, pre_tang, max(m1, m2, m3, m4), step_diag


# =============================================================================
# 2b. Fused CuPy CUDA RawKernel Accelerator (Bit-Accurate to Python D4)
# =============================================================================

_CUDA_D4_SRC = r"""
#define IDX(ix, iy, iz, N, NN) ((ix)*(NN) + (iy)*(N) + (iz))

__device__ __forceinline__ int pwrap(int i, int s, int N) {
    int r = i + s;
    if (r < 0) r += N;
    else if (r >= N) r -= N;
    return r;
}

__device__ __forceinline__ double d4_x(const double* f, int ix, int iy, int iz, int N, int NN, double inv12h) {
    int xm2 = pwrap(ix, -2, N), xm1 = pwrap(ix, -1, N), xp1 = pwrap(ix, 1, N), xp2 = pwrap(ix, 2, N);
    return (-f[IDX(xp2,iy,iz,N,NN)] + 8.0*f[IDX(xp1,iy,iz,N,NN)]
            - 8.0*f[IDX(xm1,iy,iz,N,NN)] + f[IDX(xm2,iy,iz,N,NN)]) * inv12h;
}
__device__ __forceinline__ double d4_y(const double* f, int ix, int iy, int iz, int N, int NN, double inv12h) {
    int ym2 = pwrap(iy, -2, N), ym1 = pwrap(iy, -1, N), yp1 = pwrap(iy, 1, N), yp2 = pwrap(iy, 2, N);
    return (-f[IDX(ix,yp2,iz,N,NN)] + 8.0*f[IDX(ix,yp1,iz,N,NN)]
            - 8.0*f[IDX(ix,ym1,iz,N,NN)] + f[IDX(ix,ym2,iz,N,NN)]) * inv12h;
}
__device__ __forceinline__ double d4_z(const double* f, int ix, int iy, int iz, int N, int NN, double inv12h) {
    int zm2 = pwrap(iz, -2, N), zm1 = pwrap(iz, -1, N), zp1 = pwrap(iz, 1, N), zp2 = pwrap(iz, 2, N);
    return (-f[IDX(ix,iy,zp2,N,NN)] + 8.0*f[IDX(ix,iy,zp1,N,NN)]
            - 8.0*f[IDX(ix,iy,zm1,N,NN)] + f[IDX(ix,iy,zm2,N,NN)]) * inv12h;
}

__device__ __forceinline__ void cross4_dev(
    const double u[4], const double v[4], const double w[4], double out[4]
) {
    double m23 = v[2]*w[3] - v[3]*w[2];
    double m13 = v[1]*w[3] - v[3]*w[1];
    double m12 = v[1]*w[2] - v[2]*w[1];
    double m03 = v[0]*w[3] - v[3]*w[0];
    double m02 = v[0]*w[2] - v[2]*w[0];
    double m01 = v[0]*w[1] - v[1]*w[0];
    out[0] =  (u[1]*m23 - u[2]*m13 + u[3]*m12);
    out[1] = -(u[0]*m23 - u[2]*m03 + u[3]*m02);
    out[2] =  (u[0]*m13 - u[1]*m03 + u[3]*m01);
    out[3] = -(u[0]*m12 - u[1]*m02 + u[2]*m01);
}

extern "C" __global__ void p282_d4_pass1(
    int N, double h, double m_pi, double m_v, double k4, double g_w, double mag_sign, int do_diag,
    const double* __restrict__ Phi, const double* __restrict__ P,
    const double* __restrict__ w0, const double* __restrict__ w, const double* __restrict__ Ew,
    double* __restrict__ V_out, double* __restrict__ dP_part,
    double* __restrict__ Kx_out, double* __restrict__ Ky_out, double* __restrict__ Kz_out,
    double* __restrict__ Bw_out, double* __restrict__ Bvec_out,
    double* __restrict__ dw0_out, double* __restrict__ dw_out, double* __restrict__ eta_out,
    double* __restrict__ diag_H, double* __restrict__ diag_Pz,
    double* __restrict__ diag_B0sq, double* __restrict__ diag_Gsq
) {
    int NN = N * N, S = NN * N;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= S) return;
    int iz = idx % N, t = idx / N, iy = t % N, ix = t / N;

    int xm2 = pwrap(ix, -2, N), xm1 = pwrap(ix, -1, N), xp1 = pwrap(ix, 1, N), xp2 = pwrap(ix, 2, N);
    int ym2 = pwrap(iy, -2, N), ym1 = pwrap(iy, -1, N), yp1 = pwrap(iy, 1, N), yp2 = pwrap(iy, 2, N);
    int zm2 = pwrap(iz, -2, N), zm1 = pwrap(iz, -1, N), zp1 = pwrap(iz, 1, N), zp2 = pwrap(iz, 2, N);

    int ixm2 = IDX(xm2,iy,iz,N,NN), ixm1 = IDX(xm1,iy,iz,N,NN), ixp1 = IDX(xp1,iy,iz,N,NN), ixp2 = IDX(xp2,iy,iz,N,NN);
    int iym2 = IDX(ix,ym2,iz,N,NN), iym1 = IDX(ix,ym1,iz,N,NN), iyp1 = IDX(ix,yp1,iz,N,NN), iyp2 = IDX(ix,yp2,iz,N,NN);
    int izm2 = IDX(ix,iy,zm2,N,NN), izm1 = IDX(ix,iy,zm1,N,NN), izp1 = IDX(ix,iy,zp1,N,NN), izp2 = IDX(ix,iy,zp2,N,NN);

    double inv12h = 1.0 / (12.0 * h), inv12h2 = 1.0 / (12.0 * h * h);
    double ph[4], pv[4], px[4], py[4], pz[4], lap[4];
    for (int a = 0; a < 4; ++a) {
        const double* pa = Phi + a * S;
        double c = pa[idx];
        ph[a] = c; pv[a] = P[a * S + idx];
        double fxm2 = pa[ixm2], fxm1 = pa[ixm1], fxp1 = pa[ixp1], fxp2 = pa[ixp2];
        double fym2 = pa[iym2], fym1 = pa[iym1], fyp1 = pa[iyp1], fyp2 = pa[iyp2];
        double fzm2 = pa[izm2], fzm1 = pa[izm1], fzp1 = pa[izp1], fzp2 = pa[izp2];
        px[a] = (-fxp2 + 8.0*fxp1 - 8.0*fxm1 + fxm2) * inv12h;
        py[a] = (-fyp2 + 8.0*fyp1 - 8.0*fym1 + fym2) * inv12h;
        pz[a] = (-fzp2 + 8.0*fzp1 - 8.0*fzm1 + fzm2) * inv12h;
        lap[a] = (-90.0*c + 16.0*(fxp1 + fxm1 + fyp1 + fym1 + fzp1 + fzm1) - (fxp2 + fxm2 + fyp2 + fym2 + fzp2 + fzm2)) * inv12h2;
    }

    double Gxx = 0, Gyy = 0, Gzz = 0, Gxy = 0, Gxz = 0, Gyz = 0;
    for (int a = 0; a < 4; ++a) {
        Gxx += px[a]*px[a]; Gyy += py[a]*py[a]; Gzz += pz[a]*pz[a];
        Gxy += px[a]*py[a]; Gxz += px[a]*pz[a]; Gyz += py[a]*pz[a];
    }

    double V[4], mu = 0.0;
    if (k4 == 0.0) {
        double phi2 = ph[0]*ph[0] + ph[1]*ph[1] + ph[2]*ph[2] + ph[3]*ph[3];
        if (phi2 < 1e-30) phi2 = 1e-30;
        double dp = (ph[0]*pv[0] + ph[1]*pv[1] + ph[2]*pv[2] + ph[3]*pv[3]) / phi2;
        for (int a = 0; a < 4; ++a) V[a] = pv[a] - dp * ph[a];
    } else {
        double alpha = 1.0 + k4 * (Gxx + Gyy + Gzz);
        double s00 = alpha - k4 * Gxx, s11 = alpha - k4 * Gyy, s22 = alpha - k4 * Gzz;
        double s01 = -k4 * Gxy, s02 = -k4 * Gxz, s12 = -k4 * Gyz;
        double c00 = s11*s22 - s12*s12, c01 = s02*s12 - s01*s22, c02 = s01*s12 - s02*s11;
        double c11 = s00*s22 - s02*s02, c12 = s01*s02 - s00*s12, c22 = s00*s11 - s01*s01;
        double inv_det = 1.0 / (s00*c00 + s01*c01 + s02*c02), inv_a = 1.0 / alpha;
        double b0 = 0, b1 = 0, b2 = 0, p0 = 0, p1 = 0, p2 = 0;
        for (int a = 0; a < 4; ++a) {
            b0 += px[a]*pv[a]; b1 += py[a]*pv[a]; b2 += pz[a]*pv[a];
            p0 += px[a]*ph[a]; p1 += py[a]*ph[a]; p2 += pz[a]*ph[a];
        }
        double y0 = (c00*b0 + c01*b1 + c02*b2) * inv_det, y1 = (c01*b0 + c11*b1 + c12*b2) * inv_det, y2 = (c02*b0 + c12*b1 + c22*b2) * inv_det;
        double z0 = (c00*p0 + c01*p1 + c02*p2) * inv_det, z1 = (c01*p0 + c11*p1 + c12*p2) * inv_det, z2 = (c02*p0 + c12*p1 + c22*p2) * inv_det;
        double v0[4], u0[4], num = 0, den = 0;
        for (int a = 0; a < 4; ++a) {
            v0[a] = (pv[a] + k4*(y0*px[a] + y1*py[a] + y2*pz[a])) * inv_a;
            u0[a] = (ph[a] + k4*(z0*px[a] + z1*py[a] + z2*pz[a])) * inv_a;
            num += ph[a]*v0[a]; den += ph[a]*u0[a];
        }
        mu = num / den;
        for (int a = 0; a < 4; ++a) V[a] = v0[a] - mu * u0[a];
    }
    for (int a = 0; a < 4; ++a) V_out[a * S + idx] = V[a];

    double eta_val = 0.0;
    if (k4 != 0.0) {
        double phi2 = ph[0]*ph[0] + ph[1]*ph[1] + ph[2]*ph[2] + ph[3]*ph[3];
        if (phi2 < 1e-30) phi2 = 1e-30;
        double inv_n = rsqrt(phi2);
        double phat[4], X0[4], X1[4], X2[4], VT[4];
        for (int a = 0; a < 4; ++a) phat[a] = ph[a] * inv_n;
        double d0 = 0, d1 = 0, d2 = 0, dv = 0;
        for (int a = 0; a < 4; ++a) {
            d0 += phat[a]*px[a]*inv_n; d1 += phat[a]*py[a]*inv_n; d2 += phat[a]*pz[a]*inv_n; dv += phat[a]*V[a];
        }
        double tGxx=0, tGyy=0, tGzz=0, tGxy=0, tGxz=0, tGyz=0, tV2=0, q0=0, q1=0, q2=0;
        for (int a = 0; a < 4; ++a) {
            X0[a] = px[a]*inv_n - d0*phat[a]; X1[a] = py[a]*inv_n - d1*phat[a]; X2[a] = pz[a]*inv_n - d2*phat[a];
            VT[a] = V[a] - dv*phat[a];
            tGxx += X0[a]*X0[a]; tGyy += X1[a]*X1[a]; tGzz += X2[a]*X2[a];
            tGxy += X0[a]*X1[a]; tGxz += X0[a]*X2[a]; tGyz += X1[a]*X2[a];
            tV2 += VT[a]*VT[a]; q0 += X0[a]*VT[a]; q1 += X1[a]*VT[a]; q2 += X2[a]*VT[a];
        }
        double a00 = 1.0 + k4*tGxx, a11 = 1.0 + k4*tGyy, a22 = 1.0 + k4*tGzz;
        double a01 = k4*tGxy, a02 = k4*tGxz, a12 = k4*tGyz;
        double cc00 = a11*a22 - a12*a12, cc01 = a02*a12 - a01*a22, cc02 = a01*a12 - a02*a11;
        double cc11 = a00*a22 - a02*a02, cc12 = a01*a02 - a00*a12, cc22 = a00*a11 - a01*a01;
        double idet = 1.0 / (a00*cc00 + a01*cc01 + a02*cc02);
        double quad = (cc00*q0*q0 + cc11*q1*q1 + cc22*q2*q2 + 2.0*(cc01*q0*q1 + cc02*q0*q2 + cc12*q1*q2)) * idet;
        eta_val = k4*tV2 - (k4*k4)*quad;
    }
    eta_out[idx] = eta_val;

    double V2 = V[0]*V[0] + V[1]*V[1] + V[2]*V[2] + V[3]*V[3];
    if (k4 != 0.0) {
        double trG = Gxx + Gyy + Gzz, Vdx = 0, Vdy = 0, Vdz = 0;
        for (int a = 0; a < 4; ++a) { Vdx += V[a]*px[a]; Vdy += V[a]*py[a]; Vdz += V[a]*pz[a]; }
        double ax = trG - V2 - Gxx, ay = trG - V2 - Gyy, az = trG - V2 - Gzz;
        for (int a = 0; a < 4; ++a) {
            Kx_out[a*S + idx] = k4 * (ax*px[a] + Vdx*V[a] - Gxy*py[a] - Gxz*pz[a]);
            Ky_out[a*S + idx] = k4 * (ay*py[a] + Vdy*V[a] - Gxy*px[a] - Gyz*pz[a]);
            Kz_out[a*S + idx] = k4 * (az*pz[a] + Vdz*V[a] - Gxz*px[a] - Gyz*py[a]);
        }
    }

    double dp_u[4];
    for (int a = 0; a < 4; ++a) dp_u[a] = lap[a] + mu * V[a];
    dp_u[0] += m_pi * m_pi;

    double Bwx = 0, Bwy = 0, Bwz = 0;
    double Ewx = Ew[idx], Ewy = Ew[S + idx], Ewz = Ew[2*S + idx];
    if (g_w != 0.0) {
        const double *wx = w, *wy = w + S, *wz = w + 2*S;
        Bwx = d4_y(wz, ix, iy, iz, N, NN, inv12h) - d4_z(wy, ix, iy, iz, N, NN, inv12h);
        Bwy = d4_z(wx, ix, iy, iz, N, NN, inv12h) - d4_x(wz, ix, iy, iz, N, NN, inv12h);
        Bwz = d4_x(wy, ix, iy, iz, N, NN, inv12h) - d4_y(wx, ix, iy, iz, N, NN, inv12h);
        Bw_out[idx] = Bwx; Bw_out[S + idx] = Bwy; Bw_out[2*S + idx] = Bwz;

        dw0_out[idx] = -(d4_x(wx, ix, iy, iz, N, NN, inv12h) + d4_y(wy, ix, iy, iz, N, NN, inv12h) + d4_z(wz, ix, iy, iz, N, NN, inv12h));
        dw_out[idx]       = -Ewx - d4_x(w0, ix, iy, iz, N, NN, inv12h);
        dw_out[S + idx]   = -Ewy - d4_y(w0, ix, iy, iz, N, NN, inv12h);
        dw_out[2*S + idx] = -Ewz - d4_z(w0, ix, iy, iz, N, NN, inv12h);

        double cyz[4], czx[4], cxy[4];
        cross4_dev(ph, py, pz, cyz); cross4_dev(ph, pz, px, czx); cross4_dev(ph, px, py, cxy);
        const double c_inv = 0.05066059182116889;
        double Bx = 0, By = 0, Bz = 0;
        for (int a = 0; a < 4; ++a) { Bx -= c_inv * V[a] * cyz[a]; By -= c_inv * V[a] * czx[a]; Bz -= c_inv * V[a] * cxy[a]; }
        Bvec_out[idx] = Bx; Bvec_out[S + idx] = By; Bvec_out[2*S + idx] = Bz;

        double facE = -g_w * c_inv;
        for (int a = 0; a < 4; ++a) dp_u[a] += facE * (Ewx*cyz[a] + Ewy*czx[a] + Ewz*cxy[a]);
        if (mag_sign != 0.0) {
            double cvx[4], cvy[4], cvz[4];
            cross4_dev(ph, V, px, cvx); cross4_dev(ph, V, py, cvy); cross4_dev(ph, V, pz, cvz);
            double facB = mag_sign * g_w * c_inv;
            for (int a = 0; a < 4; ++a) dp_u[a] += facB * (Bwx*cvx[a] + Bwy*cvy[a] + Bwz*cvz[a]);
        }
    } else {
        dw0_out[idx] = 0; dw_out[idx] = 0; dw_out[S + idx] = 0; dw_out[2*S + idx] = 0;
    }
    for (int a = 0; a < 4; ++a) dP_part[a*S + idx] = dp_u[a];

    if (do_diag) {
        double e_kin = 0.5 * (pv[0]*V[0] + pv[1]*V[1] + pv[2]*V[2] + pv[3]*V[3]);
        double e_grad = -0.5 * (ph[0]*lap[0] + ph[1]*lap[1] + ph[2]*lap[2] + ph[3]*lap[3]);
        double e_mass = (m_pi*m_pi) * (1.0 - ph[0]);
        double e_4 = 0.5 * k4 * ((Gxx*Gyy - Gxy*Gxy) + (Gxx*Gzz - Gxz*Gxz) + (Gyy*Gzz - Gyz*Gyz));
        double e_vec = 0.0, pz_d = -(pv[0]*pz[0] + pv[1]*pz[1] + pv[2]*pz[2] + pv[3]*pz[3]), b0sq = 0.0, gsq = 0.0;
        if (g_w != 0.0) {
            double w0v = w0[idx], wxv = w[idx], wyv = w[S + idx], wzv = w[2*S + idx];
            e_vec = 0.5 * (Ewx*Ewx + Ewy*Ewy + Ewz*Ewz + Bwx*Bwx + Bwy*Bwy + Bwz*Bwz + (m_v*m_v) * (w0v*w0v + wxv*wxv + wyv*wyv + wzv*wzv));
            pz_d += (Ewx*Bwy - Ewy*Bwx) + (m_v*m_v) * w0v * wzv;
            double cxyz[4]; cross4_dev(px, py, pz, cxyz);
            const double c_inv = 0.05066059182116889;
            double B0 = -c_inv * (ph[0]*cxyz[0] + ph[1]*cxyz[1] + ph[2]*cxyz[2] + ph[3]*cxyz[3]);
            double divE = d4_x(Ew, ix, iy, iz, N, NN, inv12h) + d4_y(Ew + S, ix, iy, iz, N, NN, inv12h) + d4_z(Ew + 2*S, ix, iy, iz, N, NN, inv12h);
            double src = g_w * B0, gres = divE + (m_v*m_v)*w0v - src;
            b0sq = src * src; gsq = gres * gres;
        }
        diag_H[idx] = e_kin + e_grad + e_mass + e_4 + e_vec;
        diag_Pz[idx] = pz_d; diag_B0sq[idx] = b0sq; diag_Gsq[idx] = gsq;
    }
}

extern "C" __global__ void p282_d4_pass2(
    int N, double h, double m_v, double k4, double g_w,
    const double* __restrict__ Phi, const double* __restrict__ P, const double* __restrict__ V,
    const double* __restrict__ dP_part,
    const double* __restrict__ Kx, const double* __restrict__ Ky, const double* __restrict__ Kz,
    const double* __restrict__ w, const double* __restrict__ Bw, const double* __restrict__ Bvec,
    double* __restrict__ dP_out, double* __restrict__ dEw_out
) {
    int NN = N * N, S = NN * N;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= S) return;
    int iz = idx % N, t = idx / N, iy = t % N, ix = t / N;
    double inv12h = 1.0 / (12.0 * h);

    double ph[4], dp_u[4], phi2 = 0.0, num = 0.0;
    for (int a = 0; a < 4; ++a) {
        int off = a * S;
        double c = Phi[off + idx];
        ph[a] = c; phi2 += c * c;
        double u = dP_part[off + idx];
        if (k4 != 0.0) {
            u += d4_x(Kx + off, ix, iy, iz, N, NN, inv12h)
               + d4_y(Ky + off, ix, iy, iz, N, NN, inv12h)
               + d4_z(Kz + off, ix, iy, iz, N, NN, inv12h);
        }
        dp_u[a] = u;
        num += c * u + V[off + idx] * P[off + idx];
    }
    if (phi2 < 1e-30) phi2 = 1e-30;
    double lam = num / phi2;
    for (int a = 0; a < 4; ++a) dP_out[a*S + idx] = dp_u[a] - lam * ph[a];

    if (g_w != 0.0) {
        const double *Bwx = Bw, *Bwy = Bw + S, *Bwz = Bw + 2*S;
        double mv2 = m_v * m_v;
        dEw_out[idx]       = (d4_y(Bwz, ix, iy, iz, N, NN, inv12h) - d4_z(Bwy, ix, iy, iz, N, NN, inv12h)) + mv2*w[idx]       - g_w*Bvec[idx];
        dEw_out[S + idx]   = (d4_z(Bwx, ix, iy, iz, N, NN, inv12h) - d4_x(Bwz, ix, iy, iz, N, NN, inv12h)) + mv2*w[S + idx]   - g_w*Bvec[S + idx];
        dEw_out[2*S + idx] = (d4_x(Bwy, ix, iy, iz, N, NN, inv12h) - d4_y(Bwx, ix, iy, iz, N, NN, inv12h)) + mv2*w[2*S + idx] - g_w*Bvec[2*S + idx];
    } else {
        dEw_out[idx] = 0; dEw_out[S + idx] = 0; dEw_out[2*S + idx] = 0;
    }
}
"""

_CUDA_D4_MOD = None


def _get_cuda_d4_kernels():
    global _CUDA_D4_MOD
    if _CUDA_D4_MOD is None:
        _CUDA_D4_MOD = cp.RawModule(code=_CUDA_D4_SRC)
    return _CUDA_D4_MOD.get_function("p282_d4_pass1"), _CUDA_D4_MOD.get_function("p282_d4_pass2")


class RK4CudaWorkspace:
    def __init__(self, N: int):
        self.N, self.S = int(N), int(N) ** 3
        self.k1, self.k2 = _get_cuda_d4_kernels()
        self.dP_part = cp.empty((4, N, N, N), dtype=cp.float64)
        self.Kx = cp.empty((4, N, N, N), dtype=cp.float64)
        self.Ky = cp.empty((4, N, N, N), dtype=cp.float64)
        self.Kz = cp.empty((4, N, N, N), dtype=cp.float64)
        self.Bw = cp.empty((3, N, N, N), dtype=cp.float64)
        self.Bvec = cp.empty((3, N, N, N), dtype=cp.float64)
        self.eta = cp.empty((N, N, N), dtype=cp.float64)
        self.diag_H = cp.empty((N, N, N), dtype=cp.float64)
        self.diag_Pz = cp.empty((N, N, N), dtype=cp.float64)
        self.diag_B0sq = cp.empty((N, N, N), dtype=cp.float64)
        self.diag_Gsq = cp.empty((N, N, N), dtype=cp.float64)
        self.k_Phi = [cp.empty((4, N, N, N), dtype=cp.float64) for _ in range(4)]
        self.k_P = [cp.empty((4, N, N, N), dtype=cp.float64) for _ in range(4)]
        self.k_w0 = [cp.empty((N, N, N), dtype=cp.float64) for _ in range(4)]
        self.k_w = [cp.empty((3, N, N, N), dtype=cp.float64) for _ in range(4)]
        self.k_Ew = [cp.empty((3, N, N, N), dtype=cp.float64) for _ in range(4)]
        self.tmp_Phi = cp.empty((4, N, N, N), dtype=cp.float64)
        self.tmp_P = cp.empty((4, N, N, N), dtype=cp.float64)
        self.tmp_w0 = cp.empty((N, N, N), dtype=cp.float64)
        self.tmp_w = cp.empty((3, N, N, N), dtype=cp.float64)
        self.tmp_Ew = cp.empty((3, N, N, N), dtype=cp.float64)

    def eval_rhs(self, Phi, P, w0, w, Ew, h: float, k4: float, g_w: float, mag_sign: float, sidx: int, do_diag: bool):
        Phi, P, w0, w, Ew = cp.ascontiguousarray(Phi), cp.ascontiguousarray(P), cp.ascontiguousarray(w0), cp.ascontiguousarray(w), cp.ascontiguousarray(Ew)
        threads = 256
        blocks = (self.S + threads - 1) // threads
        self.k1(
            (blocks,), (threads,),
            (self.N, float(h), float(M_PI), float(M_V), float(k4), float(g_w), float(mag_sign), int(do_diag),
             Phi, P, w0, w, Ew, self.k_Phi[sidx], self.dP_part, self.Kx, self.Ky, self.Kz,
             self.Bw, self.Bvec, self.k_w0[sidx], self.k_w[sidx], self.eta,
             self.diag_H, self.diag_Pz, self.diag_B0sq, self.diag_Gsq),
        )
        self.k2(
            (blocks,), (threads,),
            (self.N, float(h), float(M_V), float(k4), float(g_w),
             Phi, P, self.k_Phi[sidx], self.dP_part, self.Kx, self.Ky, self.Kz,
             w, self.Bw, self.Bvec, self.k_P[sidx], self.k_Ew[sidx]),
        )
        eta_max = float(cp.max(self.eta)) if do_diag else 0.0
        sdiag = None
        if do_diag:
            dV = h ** 3
            H_val = float(cp.sum(self.diag_H) * dV)
            Pz_val = float(cp.sum(self.diag_Pz) * dV)
            gg = math.sqrt(max(float(cp.sum(self.diag_Gsq)), 0.0)) / max(math.sqrt(max(float(cp.sum(self.diag_B0sq)), 0.0)), 1e-30) if g_w != 0.0 else 0.0
            sdiag = (H_val, Pz_val, gg)
        return eta_max, sdiag

    def step(self, Phi, P, w0, w, Ew, h: float, dt: float, k4: float = K4_P282, g_w: float = GW_P282, mag_sign: float = 1.0, compute_step_diag: bool = True):
        m1, sdiag = self.eval_rhs(Phi, P, w0, w, Ew, h, k4, g_w, mag_sign, 0, compute_step_diag)
        hdt = 0.5 * dt
        cp.add(Phi, hdt * self.k_Phi[0], out=self.tmp_Phi); cp.add(P, hdt * self.k_P[0], out=self.tmp_P)
        cp.add(w0, hdt * self.k_w0[0], out=self.tmp_w0); cp.add(w, hdt * self.k_w[0], out=self.tmp_w); cp.add(Ew, hdt * self.k_Ew[0], out=self.tmp_Ew)
        m2, _ = self.eval_rhs(self.tmp_Phi, self.tmp_P, self.tmp_w0, self.tmp_w, self.tmp_Ew, h, k4, g_w, mag_sign, 1, False)

        cp.add(Phi, hdt * self.k_Phi[1], out=self.tmp_Phi); cp.add(P, hdt * self.k_P[1], out=self.tmp_P)
        cp.add(w0, hdt * self.k_w0[1], out=self.tmp_w0); cp.add(w, hdt * self.k_w[1], out=self.tmp_w); cp.add(Ew, hdt * self.k_Ew[1], out=self.tmp_Ew)
        m3, _ = self.eval_rhs(self.tmp_Phi, self.tmp_P, self.tmp_w0, self.tmp_w, self.tmp_Ew, h, k4, g_w, mag_sign, 2, False)

        cp.add(Phi, dt * self.k_Phi[2], out=self.tmp_Phi); cp.add(P, dt * self.k_P[2], out=self.tmp_P)
        cp.add(w0, dt * self.k_w0[2], out=self.tmp_w0); cp.add(w, dt * self.k_w[2], out=self.tmp_w); cp.add(Ew, dt * self.k_Ew[2], out=self.tmp_Ew)
        m4, _ = self.eval_rhs(self.tmp_Phi, self.tmp_P, self.tmp_w0, self.tmp_w, self.tmp_Ew, h, k4, g_w, mag_sign, 3, False)

        c = dt / 6.0
        Phi += c * (self.k_Phi[0] + 2.0 * self.k_Phi[1] + 2.0 * self.k_Phi[2] + self.k_Phi[3])
        P += c * (self.k_P[0] + 2.0 * self.k_P[1] + 2.0 * self.k_P[2] + self.k_P[3])
        w0 += c * (self.k_w0[0] + 2.0 * self.k_w0[1] + 2.0 * self.k_w0[2] + self.k_w0[3])
        w += c * (self.k_w[0] + 2.0 * self.k_w[1] + 2.0 * self.k_w[2] + self.k_w[3])
        Ew += c * (self.k_Ew[0] + 2.0 * self.k_Ew[1] + 2.0 * self.k_Ew[2] + self.k_Ew[3])

        nrm = cp.sqrt(cp.sum(Phi * Phi, axis=0))
        pre_norm = float(cp.max(cp.abs(nrm - 1.0)))
        Phi /= nrm[None]
        tang = cp.sum(Phi * P, axis=0)
        pre_tang = float(cp.max(cp.abs(tang)))
        P -= tang[None] * Phi
        return Phi, P, w0, w, Ew, pre_norm, pre_tang, max(m1, m2, m3, m4), sdiag


# =============================================================================
# 3. 27-Image Periodic Boosted Initial Condition & Snapshot Observables
# =============================================================================

def build_boosted_seed_27img(xp, bvp: dict[str, Any], grid: dict[str, Any], v: float, k4: float = K4_P282, g_w: float = GW_P282):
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
        dx = X - (nx * L); dx2 = dx * dx
        for ny in (-1, 0, 1):
            dy = Y - (ny * L); dxy2 = dx2 + dy * dy
            for nz in (-1, 0, 1):
                dzp = gam * (Z - (nz * L))
                Rp2 = dxy2 + dzp * dzp
                Rp = xp.sqrt(xp.maximum(Rp2, 1e-30))
                F, Fp, w0_r, w0p_r = eval_radial_hermite(xp, Rp, bvp)
                q = F / Rp
                qp_over_R = (Fp - q) / xp.maximum(Rp2, 1e-30)
                th_x = th_x + q * dx; th_y = th_y + q * dy; th_z = th_z + q * dzp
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
        dth_x_dt, dth_y_dt, dth_z_dt = -v * dth_x_dz, -v * dth_y_dz, -v * dth_z_dz
        th_dot_dth = th_x * dth_x_dt + th_y * dth_y_dt + th_z * dth_z_dt
        coeff = xp.where(Th > 1e-5, (cosTh - sinc) / xp.maximum(Th2, 1e-30), -1.0 / 3.0 + Th2 / 30.0)
        V = proj_tangent(xp, Phi, xp.stack((
            -sinc * th_dot_dth,
            sinc * dth_x_dt + coeff * th_dot_dth * th_x,
            sinc * dth_y_dt + coeff * th_dot_dth * th_y,
            sinc * dth_z_dt + coeff * th_dot_dth * th_z,
        ), axis=0))
        dwz_dt = -v * dwz_dz
    else:
        V = xp.zeros_like(Phi)
        dwz_dt = xp.zeros((N, N, N), dtype=xp.float64)

    Px, Py, Pz = grad4_vec(xp, Phi, h)
    P = proj_tangent(xp, Phi, apply_M_local(xp, Px, Py, Pz, V, k4))
    w = xp.zeros((3, N, N, N), dtype=xp.float64)
    w[2] = wz
    if g_w != 0.0:
        B0 = -(1.0 / TWO_PI2) * xp.sum(Phi * cross4(xp, Px, Py, Pz), axis=0)
        w0 = apply_G(xp, g_w * B0 + d1(xp, dwz_dt, 2, h), grid)
        Ew = -grad4_scalar(xp, w0, h)
        Ew[2] = Ew[2] - dwz_dt
    else:
        w0 = xp.zeros((N, N, N), dtype=xp.float64)
        Ew = xp.zeros((3, N, N, N), dtype=xp.float64)
    return Phi, P, w0, w, Ew


def _zero_in_convex_hull_4(verts_4x4: np.ndarray) -> bool:
    A_eq = np.vstack([verts_4x4, np.ones((1, 4))])
    b_eq = np.array([0.0, 0.0, 0.0, 0.0, 1.0])
    return bool(linprog(np.zeros(4), A_eq=A_eq, b_eq=b_eq, bounds=(0.0, 1.0), method="highs").success)


def degree_and_hemisphere_cert(Phi_np: np.ndarray) -> tuple[list[int], int]:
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
            dots = np.einsum("na,nam->nm", np.sum(A, axis=2), A)
            for bi in np.argwhere(np.min(dots, axis=1) <= 0.0)[:, 0]:
                if _zero_in_convex_hull_4(A[bi]):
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


def eval_boost_snapshot(xp, t: float, Phi, P, w0, w, Ew, grid: dict[str, Any], v_init: float, pre_norm: float, pre_tang: float, k4: float = K4_P282, g_w: float = GW_P282, m_pi: float = M_PI, m_v: float = M_V) -> dict[str, Any]:
    h, dV, L = grid["h"], grid["dV"], grid["L"]
    X, Y, Z = grid["X"], grid["Y"], grid["Z"]
    gam = 1.0 / math.sqrt(1.0 - v_init * v_init)

    Px, Py, Pz = grad4_vec(xp, Phi, h)
    V, _, Gxx, Gyy, Gzz, Gxy, Gxz, Gyz = solve_M_tangent(xp, Phi, Px, Py, Pz, P, k4)
    eta_now = compute_eta_all_direction(xp, Phi, V, Px, Py, Pz, k4)
    B0 = -(1.0 / TWO_PI2) * xp.sum(Phi * cross4(xp, Px, Py, Pz), axis=0)

    e_kin = 0.5 * xp.sum(P * V, axis=0)
    e_grad = -0.5 * xp.sum(Phi * lap4_vec(xp, Phi, h), axis=0)
    e_mass = (m_pi * m_pi) * (1.0 - Phi[0])
    e_4 = 0.5 * k4 * ((Gxx * Gyy - Gxy * Gxy) + (Gxx * Gzz - Gxz * Gxz) + (Gyy * Gzz - Gyz * Gyz))
    Bw = curl4(xp, w, h)
    e_vec = 0.5 * (xp.sum(Ew * Ew, axis=0) + xp.sum(Bw * Bw, axis=0) + (m_v * m_v) * (w0 * w0 + xp.sum(w * w, axis=0)))
    ExB_z = Ew[0] * Bw[1] - Ew[1] * Bw[0]
    Pz_val = float(xp.sum(-xp.sum(P * Pz, axis=0) + ExB_z + (m_v * m_v) * w0 * w[2]) * dV)
    G_res = div4(xp, Ew, h) + (m_v * m_v) * w0 - g_w * B0
    src_l2 = float(xp.sqrt(xp.sum((g_w * B0) ** 2)))
    gauss_rel_global = float(xp.sqrt(xp.sum(G_res * G_res)) / max(src_l2, 1e-30))

    H_tot = float(xp.sum(e_kin + e_grad + e_mass + e_4 + e_vec) * dV)
    B_tot = float(xp.sum(B0) * dV)
    B_pos = xp.maximum(B0, 0.0)
    sum_bp = float(xp.sum(B_pos))

    x_cm = (L / (2.0 * math.pi)) * math.atan2(float(xp.sum(B_pos * grid["sin_x"])), float(xp.sum(B_pos * grid["cos_x"])))
    y_cm = (L / (2.0 * math.pi)) * math.atan2(float(xp.sum(B_pos * grid["sin_y"])), float(xp.sum(B_pos * grid["cos_y"])))
    z_cm_per = (L / (2.0 * math.pi)) * math.atan2(float(xp.sum(B_pos * grid["sin_z"])), float(xp.sum(B_pos * grid["cos_z"])))
    dx_rel = ((X - x_cm + 0.5 * L) % L) - 0.5 * L
    dy_rel = ((Y - y_cm + 0.5 * L) % L) - 0.5 * L
    dz_rel = ((Z - z_cm_per + 0.5 * L) % L) - 0.5 * L

    rx = math.sqrt(max(float(xp.sum(B_pos * (dx_rel * dx_rel)) / sum_bp), 0.0))
    ry = math.sqrt(max(float(xp.sum(B_pos * (dy_rel * dy_rel)) / sum_bp), 0.0))
    rz = math.sqrt(max(float(xp.sum(B_pos * (dz_rel * dz_rel)) / sum_bp), 0.0))
    rperp = 0.5 * (rx + ry)
    rz_over_rperp = rz / rperp

    r_ell2 = dx_rel * dx_rel + dy_rel * dy_rel + (gam * dz_rel) ** 2
    f_core_com = float(xp.sum(B_pos[r_ell2 <= (2.0 * R0_REF) ** 2]) / sum_bp)
    degs, ambig = degree_and_hemisphere_cert(to_numpy(Phi))

    return {
        "t": round(float(t), 8),
        "H_tot": float(H_tot),
        "Pz": float(Pz_val),
        "B_tot": float(B_tot),
        "deg": degs,
        "deg_ambiguous_count": int(ambig),
        "z_cm_per": float(z_cm_per),
        "rx": float(rx),
        "ry": float(ry),
        "rperp": float(rperp),
        "rz": float(rz),
        "rz_over_rperp": float(rz_over_rperp),
        "f_core_com": float(f_core_com),
        "gauss_rel_global": float(gauss_rel_global),
        "eta_max": float(eta_now),
        "pre_norm_max": float(pre_norm),
        "pre_tang_max": float(pre_tang),
    }


def run_unit_tests(xp, bvp: dict[str, Any]) -> dict[str, Any]:
    """Run G1 unit tests: dH/dt, O(h^4) F_B variation + drop/flip, eta < v^2, Belinfante P_z, CUDA accuracy."""
    t0 = time.perf_counter()
    N24, L24 = 24, 3.6
    g24 = make_grid(xp, N24, L24)
    h24, dV24 = g24["h"], g24["dV"]
    X, Y, Z = g24["X"], g24["Y"], g24["Z"]
    k = 2.0 * math.pi / L24

    Phi_raw = xp.stack((
        xp.sqrt(1.6 + 0.25 * xp.cos(k * (X + Y - Z))),
        0.35 * xp.sin(k * X + 0.3) * xp.cos(k * Y - 0.2) + 0.14 * xp.cos(k * Z),
        0.30 * xp.cos(k * X - 0.5) * xp.sin(k * Z + 0.4) - 0.12 * xp.sin(k * Y),
        0.32 * xp.sin(k * Y + 0.7) * xp.sin(k * Z - 0.1) + 0.16 * xp.cos(k * X),
    ), axis=0)
    Phi = Phi_raw / xp.sqrt(xp.sum(Phi_raw * Phi_raw, axis=0, keepdims=True))
    V_in = proj_tangent(xp, Phi, xp.stack((
        0.12 * xp.sin(k * (X - Y) + 0.2),
        0.18 * xp.cos(k * Z - 0.4) * xp.sin(k * X + 0.1),
        -0.15 * xp.sin(k * Y + 0.6) * xp.cos(k * Z),
        0.14 * xp.cos(k * (X + Z) - 0.3),
    ), axis=0))
    Px, Py, Pz = grad4_vec(xp, Phi, h24)
    P = proj_tangent(xp, Phi, apply_M_local(xp, Px, Py, Pz, V_in, K4_P282))
    w = xp.stack((
        0.09 * xp.sin(k * Y + 0.2) * xp.cos(k * Z - 0.3),
        -0.08 * xp.cos(k * X - 0.1) * xp.sin(k * Z + 0.5),
        0.11 * xp.sin(k * X + 0.4) * xp.cos(k * Y + 0.2),
    ), axis=0)
    dw_dt = xp.stack((0.05 * xp.cos(k * (Y + Z)), -0.04 * xp.sin(k * (X - Z)), 0.06 * xp.cos(k * (X + Y))), axis=0)
    B0 = -(1.0 / TWO_PI2) * xp.sum(Phi * cross4(xp, Px, Py, Pz), axis=0)
    w0 = apply_G(xp, GW_P282 * B0 + div4(xp, dw_dt, h24), g24)
    Ew = -grad4_scalar(xp, w0, h24) - dw_dt

    V_rhs, dP, dw0, dw_rhs, dEw, _, sdiag = compute_dyn_rhs(xp, Phi, P, w0, w, Ew, h24, compute_step_diag=True)
    H_val, Pz_bel = sdiag[0], sdiag[1]
    Vx, Vy, Vz = grad4_vec(xp, V_rhs, h24)
    V2 = xp.sum(V_rhs * V_rhs, axis=0)
    Gxx, Gyy, Gzz = xp.sum(Px * Px, axis=0), xp.sum(Py * Py, axis=0), xp.sum(Pz * Pz, axis=0)
    Gxy, Gxz, Gyz = xp.sum(Px * Py, axis=0), xp.sum(Px * Pz, axis=0), xp.sum(Py * Pz, axis=0)
    trG = Gxx + Gyy + Gzz
    dH_kin = float(xp.sum(V_rhs * dP) * dV24) - K4_P282 * float(xp.sum(
        V2 * (xp.sum(Px * Vx, axis=0) + xp.sum(Py * Vy, axis=0) + xp.sum(Pz * Vz, axis=0))
        - xp.sum(V_rhs * Px, axis=0) * xp.sum(V_rhs * Vx, axis=0)
        - xp.sum(V_rhs * Py, axis=0) * xp.sum(V_rhs * Vy, axis=0)
        - xp.sum(V_rhs * Pz, axis=0) * xp.sum(V_rhs * Vz, axis=0)
    ) * dV24)
    dH_2 = float(-xp.sum(V_rhs * lap4_vec(xp, Phi, h24)) * dV24)
    dH_0 = float(-(M_PI * M_PI) * xp.sum(V_rhs[0]) * dV24)
    dH_4 = K4_P282 * float(xp.sum(
        ((trG - Gxx)[None] * Px - Gxy[None] * Py - Gxz[None] * Pz) * Vx
        + ((trG - Gyy)[None] * Py - Gxy[None] * Px - Gyz[None] * Pz) * Vy
        + ((trG - Gzz)[None] * Pz - Gxz[None] * Px - Gyz[None] * Py) * Vz
    ) * dV24)
    Bw, dBw = curl4(xp, w, h24), curl4(xp, dw_rhs, h24)
    dH_w = float(xp.sum(xp.sum(Ew * dEw, axis=0) + xp.sum(Bw * dBw, axis=0) + (M_V * M_V) * (w0 * dw0 + xp.sum(w * dw_rhs, axis=0))) * dV24)
    dH_dt_rel = abs(dH_kin + dH_2 + dH_0 + dH_4 + dH_w) / max(abs(H_val), 1e-30)

    Pz_noether = float(xp.sum(
        -xp.sum(P * Pz, axis=0)
        + Ew[0] * d1(xp, w[0], 2, h24) + Ew[1] * d1(xp, w[1], 2, h24) + Ew[2] * d1(xp, w[2], 2, h24)
        + GW_P282 * w[2] * B0
    ) * dV24)
    belinfante_Pz_rel = abs(Pz_bel - Pz_noether) / max(abs(Pz_bel), abs(H_val), 1e-30)

    # Boost hyperbolicity check across P285 speeds
    g32 = make_grid(xp, 32, 4.0)
    eta_checks = {}
    eta_ok = True
    for v_t in (0.25, 0.50, 0.75):
        Phi_b, P_b, _, _, _ = build_boosted_seed_27img(xp, bvp, g32, v_t)
        Px_b, Py_b, Pz_b = grad4_vec(xp, Phi_b, g32["h"])
        V_b, *_ = solve_M_tangent(xp, Phi_b, Px_b, Py_b, Pz_b, P_b, K4_P282)
        ev = compute_eta_all_direction(xp, Phi_b, V_b, Px_b, Py_b, Pz_b, K4_P282)
        eta_checks[f"v{int(round(100*v_t)):02d}"] = ev
        if not (ev < v_t * v_t):
            eta_ok = False

    cuda_err = None
    if HAS_CUPY and xp is cp:
        ws24 = RK4CudaWorkspace(N24)
        _, sdiag_cu = ws24.eval_rhs(Phi, P, w0, w, Ew, h24, K4_P282, GW_P282, 1.0, 0, True)
        cuda_err = max(
            float(cp.max(cp.abs(ws24.k_Phi[0] - V_rhs))),
            float(cp.max(cp.abs(ws24.k_P[0] - dP))),
            float(cp.max(cp.abs(ws24.k_w0[0] - dw0))),
            float(cp.max(cp.abs(ws24.k_w[0] - dw_rhs))),
            float(cp.max(cp.abs(ws24.k_Ew[0] - dEw))),
            abs(sdiag_cu[0] - sdiag[0]) / max(abs(sdiag[0]), 1.0),
            abs(sdiag_cu[1] - sdiag[1]) / max(abs(sdiag[0]), 1.0),
            abs(sdiag_cu[2] - sdiag[2]),
        )
        del ws24

    passed = (dH_dt_rel < 1e-11) and (belinfante_Pz_rel < 1e-11) and eta_ok and (cuda_err is None or cuda_err < 1e-13)
    free_gpu_pool()
    return {
        "passed": bool(passed),
        "semidiscrete_dH_dt_rel": float(dH_dt_rel),
        "belinfante_Pz_rel": float(belinfante_Pz_rel),
        "eta_boost_bound_ok": bool(eta_ok),
        "eta_boost_values": eta_checks,
        "cuda_vs_py_rhs_err": (float(cuda_err) if cuda_err is not None else None),
        "wall_s": float(time.perf_counter() - t0),
    }


def run_single_arm(xp, bvp: dict[str, Any], label: str, N: int, L: float, T: float, cfl: float, v_init: float, mag_sign: float) -> dict[str, Any]:
    check_v_band(v_init)
    t0 = time.perf_counter()
    grid = make_grid(xp, N, L)
    h = grid["h"]
    n_rec = int(round(T / DT_REC))
    n_sub = int(round(DT_REC / (cfl * h)))
    dt = DT_REC / n_sub
    if abs(dt / h - cfl) > 1e-9:
        raise ValueError(f"{label}: dt={dt} does not match cfl*h={cfl*h}")

    Phi, P, w0, w, Ew = build_boosted_seed_27img(xp, bvp, grid, v_init)
    s0 = eval_boost_snapshot(xp, 0.0, Phi, P, w0, w, Ew, grid, v_init, 0.0, 0.0)
    H0, Pz0, B0 = s0["H_tot"], s0["Pz"], s0["B_tot"]
    series = [s0]

    max_eta = s0["eta_max"]
    max_pn = 0.0
    max_pt = 0.0
    max_ledg = 0.0
    max_pz = 0.0
    max_gg = s0["gauss_rel_global"]
    nonfinite_at = None

    ws = RK4CudaWorkspace(N) if (HAS_CUPY and xp is cp) else None

    for rec_idx in range(1, n_rec + 1):
        int_pn, int_pt = 0.0, 0.0
        t_rec_start = (rec_idx - 1) * DT_REC
        for sub_idx in range(n_sub):
            t_step = t_rec_start + sub_idx * dt
            if ws is not None:
                Phi, P, w0, w, Ew, pn, pt, sk_eta, sdiag = ws.step(Phi, P, w0, w, Ew, h, dt, mag_sign=mag_sign, compute_step_diag=(sub_idx == 0))
            else:
                Phi, P, w0, w, Ew, pn, pt, sk_eta, sdiag = rk4_step(xp, Phi, P, w0, w, Ew, h, dt, mag_sign=mag_sign, compute_step_diag=(sub_idx == 0))
            max_eta = max(max_eta, sk_eta)
            max_pn, max_pt = max(max_pn, pn), max(max_pt, pt)
            int_pn, int_pt = max(int_pn, pn), max(int_pt, pt)
            if sdiag is not None:
                H_s, Pz_s, gg_s = sdiag
                if not (math.isfinite(H_s) and math.isfinite(Pz_s) and math.isfinite(gg_s)):
                    nonfinite_at = round(t_step, 6)
                    break
                max_ledg = max(max_ledg, abs(H_s - H0) / H0)
                max_pz = max(max_pz, abs(Pz_s - Pz0) / H0)
                max_gg = max(max_gg, gg_s)
        if nonfinite_at is not None:
            break
        t_cur = round(rec_idx * DT_REC, 8)
        row = eval_boost_snapshot(xp, t_cur, Phi, P, w0, w, Ew, grid, v_init, int_pn, int_pt)
        series.append(row)
        max_eta = max(max_eta, row["eta_max"])
        max_ledg = max(max_ledg, abs(row["H_tot"] - H0) / H0)
        max_pz = max(max_pz, abs(row["Pz"] - Pz0) / H0)
        max_gg = max(max_gg, row["gauss_rel_global"])

    # Unwrapped periodic centroid velocity fit
    z_unw = [series[0]["z_cm_per"]]
    for i in range(1, len(series)):
        raw_dz = series[i]["z_cm_per"] - series[i - 1]["z_cm_per"]
        dz = ((raw_dz + 0.5 * L) % L) - 0.5 * L
        if dz <= -0.5 * L:
            dz += L
        z_unw.append(z_unw[-1] + dz)
    ts = np.array([s["t"] for s in series], dtype=np.float64)
    v_fit = float(np.polyfit(ts, np.array(z_unw, dtype=np.float64), 1)[0])

    late = [s for s in series if s["t"] >= 0.5 * T - 1e-9]
    late_rx = float(np.mean([s["rx"] for s in late]))
    late_ry = float(np.mean([s["ry"] for s in late]))
    late_rperp = float(np.mean([s["rperp"] for s in late]))
    late_rz = float(np.mean([s["rz"] for s in late]))
    late_aspect = float(np.mean([s["rz_over_rperp"] for s in late]))
    max_rperp = float(max(s["rperp"] for s in series))
    mean_H = float(np.mean([s["H_tot"] for s in series]))
    mean_Pz = float(np.mean([s["Pz"] for s in series]))
    min_f_core = float(min(s["f_core_com"] for s in series))
    deg_all_one = all(s["deg"] == [1, 1, 1] and s["deg_ambiguous_count"] == 0 for s in series)
    B_tot_drift = float(max(abs(s["B_tot"] - B0) for s in series))
    wall_s = time.perf_counter() - t0

    gam = 1.0 / math.sqrt(1.0 - v_init * v_init)
    inv_g = math.sqrt(1.0 - v_init * v_init)
    print(
        f"[{label:13s}] N={N:3d} L={L:.1f} v={v_init:.2f} ms={mag_sign:+.0f} | "
        f"v_fit={v_fit:.5f} asp={late_aspect:.5f} (1/g={inv_g:.5f}, err={100*abs(late_aspect-inv_g)/inv_g:.3f}%) "
        f"rperp={late_rperp:.5f} H={mean_H:.5f} Pz={mean_Pz:.5f} "
        f"eta={max_eta:.4f} ledg={max_ledg:.2e} gg={max_gg:.2e} fc={min_f_core:.4f} deg1={deg_all_one} ({wall_s:.1f}s)",
        flush=True,
    )

    del Phi, P, w0, w, Ew, grid, ws
    free_gpu_pool()

    # Compact series (keep every snapshot with key fields rounded cleanly)
    compact_series = [
        {
            "t": s["t"], "H_tot": s["H_tot"], "Pz": s["Pz"], "B_tot": s["B_tot"],
            "z_cm_per": s["z_cm_per"], "rperp": s["rperp"], "rz": s["rz"],
            "rz_over_rperp": s["rz_over_rperp"], "f_core_com": s["f_core_com"],
            "deg": s["deg"], "eta_max": s["eta_max"], "gauss_rel_global": s["gauss_rel_global"],
        }
        for s in series
    ]

    return {
        "label": label,
        "complete": bool(nonfinite_at is None and len(series) == n_rec + 1),
        "nonfinite_at": nonfinite_at,
        "N": int(N), "L": float(L), "T": float(T), "dt": float(dt), "cfl": float(cfl),
        "v_init": float(v_init), "mag_sign": float(mag_sign),
        "gamma_exact": float(gam), "inv_gamma_exact": float(inv_g),
        "v_fit": float(v_fit),
        "H0": float(H0), "mean_H": float(mean_H),
        "Pz0": float(Pz0), "mean_Pz": float(mean_Pz),
        "B0": float(B0), "B_tot_max_drift": float(B_tot_drift),
        "late_rx": float(late_rx), "late_ry": float(late_ry),
        "late_rperp": float(late_rperp), "max_rperp": float(max_rperp),
        "late_rz": float(late_rz), "late_aspect": float(late_aspect),
        "aspect_rel_err": float(abs(late_aspect - inv_g) / inv_g),
        "min_f_core_com": float(min_f_core),
        "deg_all_one": bool(deg_all_one),
        "max_eta_step": float(max_eta),
        "max_pre_norm_step": float(max_pn),
        "max_pre_tang_step": float(max_pt),
        "max_ledger_rel_step": float(max_ledg),
        "max_Pz_rel_step": float(max_pz),
        "max_gauss_rel_step": float(max_gg),
        "wall_s": float(wall_s),
        "series": compact_series,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="P285 6-speed 3D boosted P282 soliton GPU sweep.")
    ap.add_argument("--N", type=int, default=96, help="Grid size N^3 (96 or 120).")
    ap.add_argument("--L", type=float, default=4.0, help="Periodic box length L.")
    ap.add_argument("--T", type=float, default=6.0, help="Total integration time T.")
    ap.add_argument("--cfl", type=float, default=0.20, help="CFL ratio dt/h.")
    ap.add_argument("--backend", choices=("auto", "cupy", "numpy"), default="auto")
    ap.add_argument("--arms", nargs="*", help="Optional subset of P285_ROSTER labels.")
    ap.add_argument("--out", type=Path, required=True, help="Output strict RFC-8259 JSON path.")
    args = ap.parse_args()

    xp = get_xp(args.backend)
    t_total = time.perf_counter()
    print(f"[P285 GPU] Backend={'cupy' if (HAS_CUPY and xp is cp) else 'numpy'}, N={args.N}, L={args.L}, T={args.T}, cfl={args.cfl}", flush=True)
    bvp = solve_p282_radial_bvp(r_max=7.0, r_min=1e-3)
    print(f"[P285 BVP] M0={bvp['M0']:.6f}, r0={bvp['r0']:.6f}, B={bvp['B_tot']:.6f}, E_w/M0={100*bvp['E_omega_frac']:.2f}%", flush=True)

    payload: dict[str, Any]
    if args.out.exists():
        payload = json.loads(args.out.read_text(encoding="utf-8"))
        payload.setdefault("runs", {})
    else:
        ut = run_unit_tests(xp, bvp)
        print(f"[UNIT TESTS] passed={ut['passed']} dH/dt={ut['semidiscrete_dH_dt_rel']:.2e} Pz_id={ut['belinfante_Pz_rel']:.2e} cuda_err={ut['cuda_vs_py_rhs_err']}", flush=True)
        if not ut["passed"]:
            raise RuntimeError(f"Unit tests failed: {ut}")
        payload = {
            "proposal": "P285",
            "title": "3D Boosted P282 Soliton Lorentz Covariance & Magnetic-Pinch Broadening Controls",
            "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "grid": {"N": int(args.N), "L": float(args.L), "T": float(args.T), "cfl": float(args.cfl)},
            "p282_params": {"f_pi_MeV": F_PI_MEV, "m_pi": M_PI, "m_V": M_V, "kappa4": K4_P282, "g_omega": GW_P282},
            "bvp_static": {"M0": bvp["M0"], "r0": bvp["r0"], "B_tot": bvp["B_tot"], "E_omega_frac": bvp["E_omega_frac"]},
            "unit_tests": ut,
            "runs": {},
        }

    selected = set(args.arms) if args.arms else {r[0] for r in P285_ROSTER}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for label, v_init, mag_sign, group in P285_ROSTER:
        if label not in selected:
            continue
        rec = run_single_arm(xp, bvp, label, args.N, args.L, args.T, args.cfl, v_init, mag_sign)
        rec["group"] = group
        payload["runs"][label] = rec
        # Incremental checkpoint after every arm
        args.out.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    # Compute cross-arm relativistic summary table if v00 is present
    if "v00" in payload["runs"]:
        E0_lat = payload["runs"]["v00"]["mean_H"]
        rperp0 = payload["runs"]["v00"]["late_rperp"]
        summary_table = {}
        for label, v_init, mag_sign, group in P285_ROSTER:
            if label not in payload["runs"]:
                continue
            r = payload["runs"][label]
            gam = r["gamma_exact"]
            E_ratio = r["mean_H"] / E0_lat
            E_rel_err = abs(E_ratio - gam) / gam
            P_over_E = r["mean_Pz"] / r["mean_H"]
            m2 = r["mean_H"] ** 2 - r["mean_Pz"] ** 2
            E_rest = math.sqrt(max(m2, 0.0))
            disp_rel_err = abs(E_rest - E0_lat) / E0_lat
            rperp_ratio = r["late_rperp"] / rperp0
            summary_table[label] = {
                "group": group,
                "v_init": v_init,
                "mag_sign": mag_sign,
                "v_fit": r["v_fit"],
                "gamma_exact": gam,
                "inv_gamma_exact": r["inv_gamma_exact"],
                "late_aspect": r["late_aspect"],
                "aspect_rel_err": r["aspect_rel_err"],
                "late_rperp": r["late_rperp"],
                "rperp_over_rperp0": float(rperp_ratio),
                "E_over_E0": float(E_ratio),
                "E_over_gamma_E0_rel_err": float(E_rel_err),
                "P_over_E": float(P_over_E),
                "P_over_E_abs_err": float(abs(P_over_E - v_init)),
                "E_rest_from_disp": float(E_rest),
                "disp_rel_err": float(disp_rel_err),
                "min_f_core_com": r["min_f_core_com"],
                "max_eta_step": r["max_eta_step"],
                "max_ledger_rel_step": r["max_ledger_rel_step"],
                "max_gauss_rel_step": r["max_gauss_rel_step"],
                "deg_all_one": r["deg_all_one"],
            }
        payload["summary_table"] = summary_table
        payload["total_wall_s"] = float(time.perf_counter() - t_total)
        args.out.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    print(f"[P285 GPU] Done in {time.perf_counter() - t_total:.1f}s -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
