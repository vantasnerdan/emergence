#!/usr/bin/env python3
"""
M13.8 Primary 3D Solver (CuPy GPU + NumPy) — Pinned v0.2.1 P282 (pi + E_4 + omega)
===================================================================================

Implements the exact pre-registered 3D static variational & dynamical PDE specification of:
  openwave/xperiments/m13_emergence/research/tasks/m13_8_task_details.md (8a15b256)
matching the exact raw JSON schema of m13_8_replay.py.

Key capabilities:
  1. Exact discrete P282 static variational functional E_h[Phi] (D_4, Delta_4, G=(m_V^2 - D.D)^-1)
     with exact 4-slot discrete adjoint gradient nabla E_{omega,h}[Phi] projected onto T_Phi S^3.
  2. Hybrid Arrested-Newton + Riemannian L-BFGS static minimizer driving grad_norm_rel < 1e-4
     and unit_norm_err < 1e-10.
  3. Exact augmented-Lagrange Row 1 split barrier (z & (1,1,1)/sqrt(3), d in {0.60,0.80,1.00,1.20},
     forward & backward continuation, exact cofactor adjoint for m_pm and c_pm, vacuum-cap
     admissibility min_phi0_cut > 0.15, d=1.00 even-in-s release snap-back, and B2_split_ctrl).
  4. Exact 6-generator adiabatic inertia tensor L = L_pi + L_omega (sym_err < 1e-8), experimental
     quadrupole tensor Q_ij_fm2 (no extraneous 1/2), 3D gauged baryon observables (Lam_tot,
     Delta_N_MeV, r_p_fm, r2_n_full_fm2, inscribed-sphere r <= 1.80 g_A_pcac_ball, mu_ratio_min),
     and exact seeds (B=1, seed_torus, seed_sep11, R3, R3_asym, R4, R4_asym + oblique squeeze).
  5. Exact M13.3/M13.8 3D RK4 dynamical engine (exact Woodbury M_T^-1, per-stage all-direction
     Skyrme hyperbolicity invariant eta(x) <= 0.999, periodic 6-tetrahedra degree + open-hemisphere
     certificate, sponge gamma = 4 s^2 outside 0.75 L/2, eroded 2h interior Gauss, pre_event_extrema
     & pre_con_extrema, dt_rec = 0.25 for primary arms & 0.05 for C0/C1 controls with finite 0.0
     Gauss at g_omega = 0) + unsponged R2_dyn D2_A3 dt-halving.
  6. STRICT GOVERNANCE GATE: production runs require --allow-registered-runs (aborting with code 2
     otherwise). Pre-merge --mode unit_test runs ONLY fast synthetic 24^3/32^3 verification checks.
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
from scipy.optimize import linprog

try:
    import cupy as cp  # type: ignore
    HAS_CUPY = True
except Exception:
    cp = None
    HAS_CUPY = False

# Pinned v0.2.1 P282/P283 constants (f_pi = 1 units; zero fitted baryon parameters)
F_PI_MEV = 92.4
HBAR_C_MEV_FM = 197.3269804
FM_PER_UNIT = HBAR_C_MEV_FM / F_PI_MEV
M_PI = 139.57 / F_PI_MEV
M_V = 775.26 / F_PI_MEV
K4_P282 = 0.0189270
GW_P282 = 8.68840
TWO_PI2 = 2.0 * math.pi**2

R1_REF = 0.22790543003659547
R2_REF = 0.31943
R4_REF = 0.400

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


# =============================================================================
# 4th-order Periodic Operators & Exact 4-Slot Adjoint
# =============================================================================

def d1(xp, f, ax: int, h: float):
    return (
        -xp.roll(f, -2, axis=ax) + 8.0 * xp.roll(f, -1, axis=ax)
        - 8.0 * xp.roll(f, 1, axis=ax) + xp.roll(f, 2, axis=ax)
    ) / (12.0 * h)


def grad4_vec(xp, Phi, h: float):
    """D_4 along spatial axes (1, 2, 3) for shape (4, N, N, N)."""
    inv = 1.0 / (12.0 * h)
    Px = (-xp.roll(Phi, -2, axis=1) + 8.0 * xp.roll(Phi, -1, axis=1)
          - 8.0 * xp.roll(Phi, 1, axis=1) + xp.roll(Phi, 2, axis=1)) * inv
    Py = (-xp.roll(Phi, -2, axis=2) + 8.0 * xp.roll(Phi, -1, axis=2)
          - 8.0 * xp.roll(Phi, 1, axis=2) + xp.roll(Phi, 2, axis=2)) * inv
    Pz = (-xp.roll(Phi, -2, axis=3) + 8.0 * xp.roll(Phi, -1, axis=3)
          - 8.0 * xp.roll(Phi, 1, axis=3) + xp.roll(Phi, 2, axis=3)) * inv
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


def make_grid(xp, N: int, L: float, m_v: float = M_V) -> dict[str, Any]:
    h = L / N
    dV = h**3
    coords = -0.5 * L + (xp.arange(N, dtype=xp.float64) + 0.5) * h
    X, Y, Z = xp.meshgrid(coords, coords, coords, indexing="ij")
    R2 = X * X + Y * Y + Z * Z
    R = xp.sqrt(R2)
    freqs = 2.0 * math.pi * xp.fft.fftfreq(N, d=h)
    keff = (8.0 * xp.sin(freqs * h) - xp.sin(2.0 * freqs * h)) / (6.0 * h)
    KX, KY, KZ = xp.meshgrid(keff, keff, keff, indexing="ij")
    k2 = KX * KX + KY * KY + KZ * KZ
    inv_helm = 1.0 / (k2 + m_v * m_v)
    return {
        "N": N, "L": L, "h": h, "dV": dV, "m_v": m_v,
        "coords": coords, "X": X, "Y": Y, "Z": Z, "R2": R2, "R": R,
        "KX": KX, "KY": KY, "KZ": KZ, "k2": k2, "inv_helm": inv_helm,
    }


def apply_G(xp, field, grid: dict[str, Any]):
    """Apply G = (m_V^2 - D.D)^-1 exactly via FFT."""
    return xp.fft.ifftn(xp.fft.fftn(field) * grid["inv_helm"]).real


def adjoint_b_grad(xp, psi, Phi, Px, Py, Pz, h: float, Txyz=None, Tx=None, Ty=None, Tz=None):
    """
    EXACT 4-slot discrete adjoint gradient of <psi, b[Phi]> w.r.t. Phi:
      b = c * det(Phi, Px, Py, Pz),  c = -1 / (2 pi^2)
      nabla_Phi <psi, b> = c * [ psi * cross4(Px,Py,Pz) + D_x(psi*Tx) + D_y(psi*Ty) + D_z(psi*Tz) ]
    where Tx = cross4(Phi,Py,Pz), Ty = cross4(Phi,Pz,Px), Tz = cross4(Phi,Px,Py).
    """
    c = -1.0 / TWO_PI2
    if Txyz is None:
        Txyz = cross4(xp, Px, Py, Pz)
    if Tx is None:
        Tx = cross4(xp, Phi, Py, Pz)
    if Ty is None:
        Ty = cross4(xp, Phi, Pz, Px)
    if Tz is None:
        Tz = cross4(xp, Phi, Px, Py)
    inv = 1.0 / (12.0 * h)
    pTx = psi[None] * Tx
    pTy = psi[None] * Ty
    pTz = psi[None] * Tz
    dx_pTx = (-xp.roll(pTx, -2, axis=1) + 8.0 * xp.roll(pTx, -1, axis=1)
              - 8.0 * xp.roll(pTx, 1, axis=1) + xp.roll(pTx, 2, axis=1)) * inv
    dy_pTy = (-xp.roll(pTy, -2, axis=2) + 8.0 * xp.roll(pTy, -1, axis=2)
              - 8.0 * xp.roll(pTy, 1, axis=2) + xp.roll(pTy, 2, axis=2)) * inv
    dz_pTz = (-xp.roll(pTz, -2, axis=3) + 8.0 * xp.roll(pTz, -1, axis=3)
              - 8.0 * xp.roll(pTz, 1, axis=3) + xp.roll(pTz, 2, axis=3)) * inv
    return c * (psi[None] * Txyz + dx_pTx + dy_pTy + dz_pTz)


def proj_tangent(xp, Phi, g):
    return g - xp.sum(Phi * g, axis=0, keepdims=True) * Phi


def static_energy_and_grad(
    xp,
    Phi,
    grid: dict[str, Any],
    m_pi: float = M_PI,
    k4: float = K4_P282,
    g_w: float = GW_P282,
    extra_b_psi=None,
) -> dict[str, Any]:
    """
    Evaluate exact discrete static energy E_h[Phi] and its exact discrete projected gradient
    nabla_Phi E_h[Phi] on T_Phi S^3 (with optional extra scalar weight extra_b_psi on b for
    augmented-Lagrange constraints).
    """
    h = grid["h"]
    dV = grid["dV"]
    Px, Py, Pz = grad4_vec(xp, Phi, h)

    # E2 = -1/2 <Phi, Delta_4 Phi>, grad E2 = -Delta_4 Phi
    lapP = lap4_vec(xp, Phi, h)
    E2 = float(-0.5 * xp.sum(Phi * lapP) * dV)
    g2 = proj_tangent(xp, Phi, -lapP)

    # E0 = m_pi^2 <1 - Phi_0>, grad E0 = (-m_pi^2, 0, 0, 0)
    m_pi_sq = m_pi * m_pi
    E0 = float(m_pi_sq * xp.sum(1.0 - Phi[0]) * dV)
    g0_raw = xp.zeros_like(Phi)
    g0_raw[0] = -m_pi_sq
    g0 = proj_tangent(xp, Phi, g0_raw)

    # E4_h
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
        inv = 1.0 / (12.0 * h)
        divJ = (
            (-xp.roll(Jx, -2, axis=1) + 8.0 * xp.roll(Jx, -1, axis=1) - 8.0 * xp.roll(Jx, 1, axis=1) + xp.roll(Jx, 2, axis=1))
            + (-xp.roll(Jy, -2, axis=2) + 8.0 * xp.roll(Jy, -1, axis=2) - 8.0 * xp.roll(Jy, 1, axis=2) + xp.roll(Jy, 2, axis=2))
            + (-xp.roll(Jz, -2, axis=3) + 8.0 * xp.roll(Jz, -1, axis=3) - 8.0 * xp.roll(Jz, 1, axis=3) + xp.roll(Jz, 2, axis=3))
        ) * inv
        g4 = proj_tangent(xp, Phi, -divJ)
    else:
        E4 = 0.0
        g4 = xp.zeros_like(Phi)

    # Baryon density b = -det(Phi, Px, Py, Pz) / (2 pi^2)
    Txyz = cross4(xp, Px, Py, Pz)
    b = -(1.0 / TWO_PI2) * xp.sum(Phi * Txyz, axis=0)
    B_int = float(xp.sum(b) * dV)

    # E_omega = 1/2 g_w^2 <b, G b> = 1/2 g_w <w0, b>, grad E_w = adjoint_b_grad(g_w * w0)
    Tx = Ty = Tz = None
    if g_w != 0.0:
        w0 = apply_G(xp, g_w * b, grid)
        Ew = float(0.5 * g_w * xp.sum(w0 * b) * dV)
        Tx = cross4(xp, Phi, Py, Pz)
        Ty = cross4(xp, Phi, Pz, Px)
        Tz = cross4(xp, Phi, Px, Py)
        gw_raw = adjoint_b_grad(xp, g_w * w0, Phi, Px, Py, Pz, h, Txyz=Txyz, Tx=Tx, Ty=Ty, Tz=Tz)
        gw = proj_tangent(xp, Phi, gw_raw)
    else:
        w0 = xp.zeros_like(b)
        Ew = 0.0
        gw = xp.zeros_like(Phi)

    g_phys = g2 + g0 + g4 + gw
    norm_phys = float(xp.sqrt(xp.sum(g_phys * g_phys)))
    denom = (
        float(xp.sqrt(xp.sum(g2 * g2)))
        + float(xp.sqrt(xp.sum(g0 * g0)))
        + float(xp.sqrt(xp.sum(g4 * g4)))
        + float(xp.sqrt(xp.sum(gw * gw)))
    )
    grad_norm_rel = norm_phys / max(denom, 1e-30)

    if extra_b_psi is not None:
        g_ex_raw = adjoint_b_grad(xp, extra_b_psi, Phi, Px, Py, Pz, h, Txyz=Txyz, Tx=Tx, Ty=Ty, Tz=Tz)
        g_tot = g_phys + proj_tangent(xp, Phi, g_ex_raw)
    else:
        g_tot = g_phys

    return {
        "E_tot": E2 + E0 + E4 + Ew,
        "E2": E2, "E0": E0, "E4": E4, "Ew": Ew,
        "B_int": B_int,
        "b": b, "w0": w0,
        "Px": Px, "Py": Py, "Pz": Pz,
        "grad_phys": g_phys,
        "grad_tot": g_tot,
        "grad_norm_rel": grad_norm_rel,
        "denom_norm": denom,
    }


def normalize_phi(xp, Phi):
    nrm = xp.sqrt(xp.maximum(xp.sum(Phi * Phi, axis=0, keepdims=True), 1e-30))
    return Phi / nrm


def retract_s3(xp, Phi, delta, max_angle: float = 0.12):
    """
    Exact geodesic exponential-map retraction on S^3 with pointwise step cap max_angle (rad)
    to prevent accidental tunneling across the discrete topological barrier during line search.
    """
    d_t = proj_tangent(xp, Phi, delta)
    theta = xp.sqrt(xp.sum(d_t * d_t, axis=0))
    max_th = float(xp.max(theta))
    if max_th > max_angle:
        scale = max_angle / max_th
        d_t = d_t * scale
        theta = theta * scale
    sinc = xp.where(theta > 1e-8, xp.sin(theta) / xp.maximum(theta, 1e-30), 1.0 - (theta * theta) / 6.0)
    return normalize_phi(xp, xp.cos(theta)[None] * Phi + sinc[None] * d_t)


# =============================================================================
# Hybrid Arrested-Newton + Riemannian L-BFGS Static Minimizer
# =============================================================================

def minimize_static(
    xp,
    Phi_init,
    grid: dict[str, Any],
    m_pi: float = M_PI,
    k4: float = K4_P282,
    g_w: float = GW_P282,
    tol_grad_rel: float = 5.0e-5,
    max_an_steps: int = 800,
    max_lbfgs_steps: int = 600,
    lbfgs_m: int = 6,
    cfl_an: float = 0.25,
    max_step_angle: float = 0.12,
    verbose: bool = False,
) -> tuple[Any, dict[str, Any]]:
    """
    Minimize exact discrete E_h[Phi] on S^3 using topology-preserving Arrested-Newton warmup
    followed by trust-region Riemannian L-BFGS polish to reach grad_norm_rel < tol_grad_rel
    and unit_norm_err < 1e-10.
    """
    Phi = normalize_phi(xp, Phi_init.copy())
    h = grid["h"]
    # Second-order wave-like Arrested-Newton has CFL ~ h (not h^2)
    dt_base = cfl_an * h
    dt = dt_base
    V = xp.zeros_like(Phi)
    info = static_energy_and_grad(xp, Phi, grid, m_pi=m_pi, k4=k4, g_w=g_w)
    E_cur = info["E_tot"]
    g_cur = info["grad_phys"]

    # Phase 1: Arrested-Newton until grad_norm_rel < max(5e-3, tol_grad_rel)
    an_target = max(5.0e-3, tol_grad_rel)
    for _ in range(max_an_steps):
        if info["grad_norm_rel"] < an_target:
            break
        V = V - dt * g_cur
        if float(xp.sum(V * g_cur)) > 0.0:
            V = -dt * g_cur
        Phi_try = retract_s3(xp, Phi, dt * V, max_angle=max_step_angle)
        info_try = static_energy_and_grad(xp, Phi_try, grid, m_pi=m_pi, k4=k4, g_w=g_w)
        if info_try["E_tot"] <= E_cur + 1e-13 * abs(E_cur):
            Phi = Phi_try
            V = proj_tangent(xp, Phi, V)
            info = info_try
            E_cur = info["E_tot"]
            g_cur = info["grad_phys"]
            dt = min(dt * 1.03, dt_base * 2.5)
        else:
            V = xp.zeros_like(Phi)
            dt = max(dt * 0.5, dt_base * 1e-3)

    # Phase 2: Trust-region Riemannian L-BFGS on S^3
    s_hist: list[Any] = []
    y_hist: list[Any] = []
    rho_hist: list[float] = []
    dV = grid["dV"]

    for it in range(max_lbfgs_steps):
        if info["grad_norm_rel"] < tol_grad_rel:
            break
        q = g_cur.copy()
        alphas: list[float] = []
        k_len = len(s_hist)
        for i in range(k_len - 1, -1, -1):
            a = rho_hist[i] * float(xp.sum(s_hist[i] * q) * dV)
            alphas.append(a)
            q = q - a * y_hist[i]
        alphas.reverse()

        if k_len > 0:
            yy = float(xp.sum(y_hist[-1] * y_hist[-1]) * dV)
            sy = float(xp.sum(s_hist[-1] * y_hist[-1]) * dV)
            gamma_h = sy / max(yy, 1e-30)
        else:
            gamma_h = 0.20 * (h * h)
        r_dir = gamma_h * q
        for i in range(k_len):
            b = rho_hist[i] * float(xp.sum(y_hist[i] * r_dir) * dV)
            r_dir = r_dir + s_hist[i] * (alphas[i] - b)
        p_dir = -proj_tangent(xp, Phi, r_dir)

        dg = float(xp.sum(g_cur * p_dir) * dV)
        if dg >= 0.0:
            s_hist.clear()
            y_hist.clear()
            rho_hist.clear()
            p_dir = -g_cur
            dg = float(xp.sum(g_cur * p_dir) * dV)

        # Trust-region cap on p_dir so initial alpha=1 never jumps > max_step_angle on S^3
        p_max = float(xp.max(xp.sqrt(xp.sum(p_dir * p_dir, axis=0))))
        alpha_ls = min(1.0, max_step_angle / max(p_max, 1e-30))
        if k_len == 0:
            alpha_ls = min(alpha_ls, 0.25 * h * h)
        accepted = False
        Phi_new = Phi
        info_new = info
        for _ in range(25):
            Phi_try = retract_s3(xp, Phi, alpha_ls * p_dir, max_angle=max_step_angle)
            info_try = static_energy_and_grad(xp, Phi_try, grid, m_pi=m_pi, k4=k4, g_w=g_w)
            if info_try["E_tot"] <= E_cur + 1.0e-4 * alpha_ls * dg:
                Phi_new = Phi_try
                info_new = info_try
                accepted = True
                break
            alpha_ls *= 0.5

        if not accepted:
            if k_len > 0:
                s_hist.clear()
                y_hist.clear()
                rho_hist.clear()
                continue
            break

        s_new = proj_tangent(xp, Phi_new, Phi_new - Phi)
        g_old_tr = proj_tangent(xp, Phi_new, g_cur)
        y_new = info_new["grad_phys"] - g_old_tr
        sy = float(xp.sum(s_new * y_new) * dV)
        if sy > 1e-14 * float(xp.sqrt(xp.sum(s_new * s_new) * xp.sum(y_new * y_new)) * dV):
            for i in range(len(s_hist)):
                s_hist[i] = proj_tangent(xp, Phi_new, s_hist[i])
                y_hist[i] = proj_tangent(xp, Phi_new, y_hist[i])
            if len(s_hist) >= lbfgs_m:
                s_hist.pop(0)
                y_hist.pop(0)
                rho_hist.pop(0)
            s_hist.append(s_new)
            y_hist.append(y_new)
            rho_hist.append(1.0 / sy)

        Phi = Phi_new
        info = info_new
        E_cur = info["E_tot"]
        g_cur = info["grad_phys"]
        if verbose and (it % 50 == 0 or info["grad_norm_rel"] < tol_grad_rel):
            print(f"  [L-BFGS it={it:4d}] E={E_cur:.6f} B={info['B_int']:.5f} g_rel={info['grad_norm_rel']:.2e}", flush=True)

    return Phi, info


# =============================================================================
# Topological Degree & Hemisphere Certificate (Periodic 6-Tetrahedra)
# =============================================================================

def _zero_in_convex_hull_4(verts_4x4: np.ndarray) -> bool:
    A_eq = np.vstack([verts_4x4, np.ones((1, 4))])
    b_eq = np.array([0.0, 0.0, 0.0, 0.0, 1.0])
    res = linprog(np.zeros(4), A_eq=A_eq, b_eq=b_eq, bounds=(0.0, 1.0), method="highs")
    return bool(res.success)


def degree_and_hemisphere_cert(Phi_np: np.ndarray) -> tuple[list[int], int]:
    """Exact conforming periodic 6-tetrahedra-per-cell degree on S^3 at 3 generic targets."""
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


# =============================================================================
# Quadrupole Tensor (Experimental Convention), 6-Gen Inertia & 3D Gauged Baryon
# =============================================================================

def compute_centroid_rrms_quadrupole(xp, b, grid: dict[str, Any]) -> dict[str, Any]:
    """
    Compute baryon centroid x_c (using b_+), r_rms (using b_+), and 3x3 electric quadrupole
    tensor Q_ij_fm2 in the exact experimental convention (NO extraneous 1/2):
      Q_ij = int [3(x_i - x_{c,i})(x_j - x_{c,j}) - |x - x_c|^2 delta_ij] b d^3x / int b d^3x
    converted via (hbar c / f_pi)^2.
    """
    X, Y, Z, dV = grid["X"], grid["Y"], grid["Z"], grid["dV"]
    b_pos = xp.maximum(b, 0.0)
    bp_sum = float(xp.sum(b_pos))
    b_sum = float(xp.sum(b))
    if bp_sum > 1e-12:
        xc = [float(xp.sum(b_pos * S) / bp_sum) for S in (X, Y, Z)]
    else:
        xc = [0.0, 0.0, 0.0]
    rx, ry, rz = X - xc[0], Y - xc[1], Z - xc[2]
    r2 = rx * rx + ry * ry + rz * rz
    r_rms = math.sqrt(float(xp.sum(b_pos * r2) / max(bp_sum, 1e-30))) if bp_sum > 1e-12 else 0.0
    denom_b = b_sum if abs(b_sum) > 1e-12 else max(bp_sum, 1e-30)
    rc = (rx, ry, rz)
    q_mat = np.zeros((3, 3), dtype=np.float64)
    scale_fm2 = FM_PER_UNIT**2
    for i in range(3):
        for j in range(i, 3):
            integ = 3.0 * rc[i] * rc[j] - (r2 if i == j else 0.0)
            val = float(xp.sum(integ * b) / denom_b) * scale_fm2
            q_mat[i, j] = val
            q_mat[j, i] = val
    return {"x_c": xc, "r_rms": r_rms, "Q_ij_fm2": q_mat.tolist()}


def compute_inertia_6x6_and_3d_currents(
    xp,
    Phi,
    grid: dict[str, Any],
    m_pi: float = M_PI,
    m_v: float = M_V,
    k4: float = K4_P282,
    g_w: float = GW_P282,
    compute_baryon_3d: bool = False,
) -> dict[str, Any]:
    """
    Exact 6-generator adiabatic inertia tensor L = L_pi + L_omega (3 isorotation + 3 spatial
    rotation generators) using exact 4-slot db_A = Db[Phi].t_A, u_A = g_w G db_A,
    s_A = g_w j_A - D u_A, w_A = (I - D D./m_V^2) G s_A, L_{omega,AB} = <s_A, w_B>.
    Optionally returns 3D gauged baryon observables for Rows 13 & 14 cross-check.
    """
    h, dV = grid["h"], grid["dV"]
    X, Y, Z = grid["X"], grid["Y"], grid["Z"]
    KX, KY, KZ, inv_helm = grid["KX"], grid["KY"], grid["KZ"], grid["inv_helm"]

    Px, Py, Pz = grad4_vec(xp, Phi, h)
    Txyz = cross4(xp, Px, Py, Pz)
    Tx = cross4(xp, Phi, Py, Pz)
    Ty = cross4(xp, Phi, Pz, Px)
    Tz = cross4(xp, Phi, Px, Py)
    c = -1.0 / TWO_PI2
    b = c * xp.sum(Phi * Txyz, axis=0)
    b_pos = xp.maximum(b, 0.0)
    bp_sum = float(xp.sum(b_pos))
    xc = [float(xp.sum(b_pos * S) / max(bp_sum, 1e-30)) for S in (X, Y, Z)]
    rx, ry, rz = X - xc[0], Y - xc[1], Z - xc[2]

    # 6 tangent generators: 0..2 isorotation, 3..5 spatial rotation
    z0 = xp.zeros_like(Phi[0])
    t_gens = [
        xp.stack((z0, z0, -Phi[3], Phi[2]), axis=0),
        xp.stack((z0, Phi[3], z0, -Phi[1]), axis=0),
        xp.stack((z0, -Phi[2], Phi[1], z0), axis=0),
        proj_tangent(xp, Phi, -(-rz[None] * Py + ry[None] * Pz)),
        proj_tangent(xp, Phi, -(rz[None] * Px - rx[None] * Pz)),
        proj_tangent(xp, Phi, -(-ry[None] * Px + rx[None] * Py)),
    ]

    Gxx = xp.sum(Px * Px, axis=0)
    Gyy = xp.sum(Py * Py, axis=0)
    Gzz = xp.sum(Pz * Pz, axis=0)
    trG = Gxx + Gyy + Gzz

    def apply_M(v):
        if k4 == 0.0:
            return v
        return (1.0 + k4 * trG)[None] * v - k4 * (
            xp.sum(Px * v, axis=0)[None] * Px
            + xp.sum(Py * v, axis=0)[None] * Py
            + xp.sum(Pz * v, axis=0)[None] * Pz
        )

    Mt_gens = [apply_M(tA) for tA in t_gens]
    L_pi = np.zeros((6, 6), dtype=np.float64)
    for A in range(6):
        for B in range(6):
            L_pi[A, B] = float(xp.sum(t_gens[A] * Mt_gens[B]) * dV)

    L_omega = np.zeros((6, 6), dtype=np.float64)
    s_list = []
    w_list = []
    if g_w != 0.0:
        inv_mv2 = 1.0 / (m_v * m_v)
        for A in range(6):
            tA = t_gens[A]
            dtA_x, dtA_y, dtA_z = grad4_vec(xp, tA, h)
            # Exact 4-slot linearized baryon density db_A = Db[Phi] . t_A
            db_A = c * (
                xp.sum(tA * Txyz, axis=0)
                - xp.sum(dtA_x * Tx, axis=0)
                - xp.sum(dtA_y * Ty, axis=0)
                - xp.sum(dtA_z * Tz, axis=0)
            )
            u_A = apply_G(xp, g_w * db_A, grid)
            # Spatial baryon 3-current j_A = c * (t_A . T_i)
            jx = c * xp.sum(tA * Tx, axis=0)
            jy = c * xp.sum(tA * Ty, axis=0)
            jz = c * xp.sum(tA * Tz, axis=0)
            sx = g_w * jx - d1(xp, u_A, 0, h)
            sy = g_w * jy - d1(xp, u_A, 1, h)
            sz = g_w * jz - d1(xp, u_A, 2, h)
            s_vec = xp.stack((sx, sy, sz), axis=0)

            # w_A = (I - D D. / m_V^2) G s_A  <=>  hat_w = (hat_s + k (k . hat_s) / m_V^2) * inv_helm
            shx, shy, shz = xp.fft.fftn(sx), xp.fft.fftn(sy), xp.fft.fftn(sz)
            k_dot_s = KX * shx + KY * shy + KZ * shz
            wx = xp.fft.ifftn((shx + KX * k_dot_s * inv_mv2) * inv_helm).real
            wy = xp.fft.ifftn((shy + KY * k_dot_s * inv_mv2) * inv_helm).real
            wz = xp.fft.ifftn((shz + KZ * k_dot_s * inv_mv2) * inv_helm).real
            w_vec = xp.stack((wx, wy, wz), axis=0)
            s_list.append(s_vec)
            w_list.append(w_vec)

        for A in range(6):
            for B in range(6):
                L_omega[A, B] = float(xp.sum(s_list[A] * w_list[B]) * dV)

    L_tot = L_pi + L_omega
    sym_err = float(np.max(np.abs(L_tot - L_tot.T))) / max(float(np.max(np.abs(L_tot))), 1e-12)
    out: dict[str, Any] = {
        "L_pi": L_pi.tolist(),
        "L_omega": L_omega.tolist(),
        "sym_err": sym_err,
    }

    if compute_baryon_3d:
        r2 = rx * rx + ry * ry + rz * rz
        r = xp.sqrt(r2)
        b_tot = float(xp.sum(b) * dV)
        lam_pi_dens = (
            xp.sum(t_gens[0] * Mt_gens[0], axis=0)
            + xp.sum(t_gens[1] * Mt_gens[1], axis=0)
            + xp.sum(t_gens[2] * Mt_gens[2], axis=0)
        ) / 3.0
        if g_w != 0.0:
            lam_tor_dens = (
                xp.sum(s_list[0] * w_list[0], axis=0)
                + xp.sum(s_list[1] * w_list[1], axis=0)
                + xp.sum(s_list[2] * w_list[2], axis=0)
            ) / 3.0
            w0 = apply_G(xp, g_w * b, grid)
        else:
            lam_tor_dens = xp.zeros_like(b)
            w0 = xp.zeros_like(b)

        lam_pi = float(xp.sum(lam_pi_dens) * dV)
        lam_tor = float(xp.sum(lam_tor_dens) * dV)
        lam_tot = lam_pi + lam_tor
        rho_i1 = (lam_pi_dens + lam_tor_dens) / max(lam_tot, 1e-30)

        r2_i0 = float(xp.sum(r2 * b) * dV / max(b_tot, 1e-30))
        r2_i1 = float(xp.sum(r2 * rho_i1) * dV)
        r_p_fm = math.sqrt(max(0.5 * (r2_i0 + r2_i1), 0.0)) * FM_PER_UNIT
        r2_n_full_fm2 = 0.5 * (r2_i0 - r2_i1) * (FM_PER_UNIT**2)

        # Inscribed-sphere PCAC axial coupling on r <= 1.80 f_pi^-1:
        #   g_A^{PCAC,ball} = (2/9) m_pi^2 int_{r<=1.80} (r . phi_vec) d^3x = (8 pi/9) m_pi^2 int_0^{1.80} r^3 sin F dr
        ball = r <= 1.80
        r_dot_phi = rx * Phi[1] + ry * Phi[2] + rz * Phi[3]
        g_a_pcac_ball = float((2.0 / 9.0) * (m_pi * m_pi) * xp.sum(r_dot_phi[ball]) * dV)

        # Minimally gauged isovector magnetic moment (entry_801):
        #   Delta_Lam_{mu_V}^{min} = (2/3) int g_w r^2 b w0 d^3x = (8 pi/3) int g_w r^4 B^0 w0 dr
        dlam_muv_min = float((2.0 / 3.0) * g_w * xp.sum(r2 * b * w0) * dV) if g_w != 0.0 else 0.0
        lam_muv_min = lam_pi + dlam_muv_min
        mu_s_over_v = r2_i0 / (2.0 * lam_tot * lam_muv_min)
        mu_ratio_min = (mu_s_over_v + 1.0) / (mu_s_over_v - 1.0)
        delta_n_mev = (3.0 / (2.0 * lam_tot)) * F_PI_MEV

        out["baryon_3d"] = {
            "Lam_tot": lam_tot,
            "Lam_pi": lam_pi,
            "Lam_tor": lam_tor,
            "Delta_N_MeV": delta_n_mev,
            "r_p_fm": r_p_fm,
            "r2_n_full_fm2": r2_n_full_fm2,
            "g_A_pcac_ball": g_a_pcac_ball,
            "mu_ratio_min": mu_ratio_min,
        }
    return out


def pack_static_state(
    xp,
    Phi,
    info: dict[str, Any],
    grid: dict[str, Any],
    m_pi: float = M_PI,
    m_v: float = M_V,
    k4: float = K4_P282,
    g_w: float = GW_P282,
    need_inertia: bool = False,
    compute_baryon_3d: bool = False,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Build exact m13_8_replay.py static state record."""
    Phi_np = to_numpy(Phi)
    u_err = float(np.max(np.abs(np.sqrt(np.sum(Phi_np * Phi_np, axis=0)) - 1.0)))
    degs, ambig = degree_and_hemisphere_cert(Phi_np)
    geom = compute_centroid_rrms_quadrupole(xp, info["b"], grid)
    rec: dict[str, Any] = {
        "E2": info["E2"],
        "E0": info["E0"],
        "E4": info["E4"],
        "Ew": info["Ew"],
        "B_int": info["B_int"],
        "r_rms": geom["r_rms"],
        "deg": degs,
        "deg_ambiguous_count": int(ambig),
        "unit_norm_err": u_err,
        "grad_norm_rel": info["grad_norm_rel"],
        "Q_ij_fm2": geom["Q_ij_fm2"],
    }
    baryon_3d = None
    if need_inertia or compute_baryon_3d:
        iner = compute_inertia_6x6_and_3d_currents(
            xp, Phi, grid, m_pi=m_pi, m_v=m_v, k4=k4, g_w=g_w, compute_baryon_3d=compute_baryon_3d
        )
        rec["L_pi"] = iner["L_pi"]
        rec["L_omega"] = iner["L_omega"]
        baryon_3d = iner.get("baryon_3d")
    return rec, baryon_3d


# =============================================================================
# Exact Multi-Baryon Seeds (B=1, seed_torus, seed_sep11, R3, R3_asym, R4, R4_asym)
# =============================================================================

def quintic_collar(xp, R_box, L: float):
    """Smooth C^2 quintic vacuum taper on [0.80 L/2, 0.96 L/2] = [0.40 L, 0.48 L]."""
    s = xp.clip((R_box - 0.40 * L) / (0.08 * L), 0.0, 1.0)
    return 1.0 - 10.0 * (s**3) + 15.0 * (s**4) - 6.0 * (s**5)


def taper_phi_to_vacuum(xp, Phi, grid: dict[str, Any]):
    """Smoothly taper arbitrary Phi(x) to (1,0,0,0) on [0.40 L, 0.48 L] preserving exact S^3 norm."""
    w = quintic_collar(xp, grid["R"], grid["L"])
    p0 = xp.clip(Phi[0], -1.0, 1.0)
    F = xp.arccos(p0)
    Ft = F * w
    pvec = Phi[1:]
    pvec_nrm = xp.sqrt(xp.sum(pvec * pvec, axis=0))
    n_hat = xp.where(pvec_nrm[None] > 1e-14, pvec / xp.maximum(pvec_nrm[None], 1e-14), 0.0)
    out = xp.concatenate([xp.cos(Ft)[None], xp.sin(Ft)[None] * n_hat], axis=0)
    return normalize_phi(xp, out)


def _rational_map_seed(xp, grid: dict[str, Any], kind: str, r_scale: float):
    """Build smooth periodic S^3 rational-map seed with chart switching (zero South-pole overflow)."""
    X, Y, Z, L = grid["X"], grid["Y"], grid["Z"], grid["L"]
    if kind in ("R3_asym", "R4_asym"):
        # Exact frozen volume-preserving oblique squeeze (1.05 x, 0.96 y, z / 1.008)
        Xs, Ys, Zs = 1.05 * X, 0.96 * Y, Z / 1.008
    else:
        Xs, Ys, Zs = X, Y, Z

    Rs = xp.sqrt(Xs * Xs + Ys * Ys + Zs * Zs + 1e-30)
    # Homogeneous stereographic charts (u, v) with z = u / v:
    #   Zs >= 0: u = Xs + i Ys, v = Rs + Zs  (|v| >= Rs)
    #   Zs <  0: u = Rs - Zs,   v = Xs - i Ys (|u| >= Rs)
    north = Zs >= 0.0
    u = xp.where(north, Xs + 1j * Ys, Rs - Zs)
    v = xp.where(north, Rs + Zs, Xs - 1j * Ys)

    s3i = 1j * math.sqrt(3.0)
    if kind == "B1":
        P, Q = u, v
    elif kind == "seed_torus":
        P, Q = u * u, v * v
    elif kind == "R3":
        P = s3i * (u**2) * v - v**3
        Q = u**3 - s3i * u * (v**2)
    elif kind == "R3_asym":
        P = s3i * (u**2) * v + 0.08 * u * (v**2) - v**3
        Q = u**3 + 0.05 * (u**2) * v - s3i * u * (v**2)
    elif kind == "R4":
        P = u**4 + 2.0 * s3i * (u**2) * (v**2) + v**4
        Q = u**4 - 2.0 * s3i * (u**2) * (v**2) + v**4
    elif kind == "R4_asym":
        P = u**4 + 0.08 * (u**3) * v + 2.0 * s3i * (u**2) * (v**2) + 0.05 * u * (v**3) + v**4
        Q = u**4 - 2.0 * s3i * (u**2) * (v**2) - 0.06 * u * (v**3) + v**4
    else:
        raise ValueError(f"Unknown rational map seed: {kind}")

    p2 = (P.real * P.real) + (P.imag * P.imag)
    q2 = (Q.real * Q.real) + (Q.imag * Q.imag)
    denom = xp.maximum(p2 + q2, 1e-30)
    pq_conj = P * xp.conj(Q)
    nx = (2.0 * pq_conj.real) / denom
    ny = (2.0 * pq_conj.imag) / denom
    nz = (q2 - p2) / denom
    nn = xp.sqrt(xp.maximum(nx * nx + ny * ny + nz * nz, 1e-30))
    nx, ny, nz = nx / nn, ny / nn, nz / nn

    w_col = quintic_collar(xp, grid["R"], L)
    F = math.pi * xp.exp(-Rs / r_scale) * w_col
    Phi = xp.stack([xp.cos(F), xp.sin(F) * nx, xp.sin(F) * ny, xp.sin(F) * nz], axis=0)
    return normalize_phi(xp, Phi)


def quat_mul(xp, A, B):
    """SU(2) product U_A U_B in (phi_0, phi_1, phi_2, phi_3) representation."""
    a0, a1, a2, a3 = A[0], A[1], A[2], A[3]
    b0, b1, b2, b3 = B[0], B[1], B[2], B[3]
    return xp.stack([
        a0 * b0 - a1 * b1 - a2 * b2 - a3 * b3,
        a0 * b1 + a1 * b0 + a2 * b3 - a3 * b2,
        a0 * b2 - a1 * b3 + a2 * b0 + a3 * b1,
        a0 * b3 + a1 * b2 - a2 * b1 + a3 * b0,
    ], axis=0)


def make_seed(xp, grid: dict[str, Any], seed_name: str):
    """Create unconstrained initial S^3 seed for B=1..4."""
    if seed_name == "B1":
        return _rational_map_seed(xp, grid, "B1", r_scale=0.28)
    if seed_name == "seed_torus":
        return _rational_map_seed(xp, grid, "seed_torus", r_scale=0.38)
    if seed_name == "R3":
        return _rational_map_seed(xp, grid, "R3", r_scale=0.44)
    if seed_name == "R3_asym":
        return _rational_map_seed(xp, grid, "R3_asym", r_scale=0.44)
    if seed_name == "R4":
        return _rational_map_seed(xp, grid, "R4", r_scale=0.48)
    if seed_name == "R4_asym":
        return _rational_map_seed(xp, grid, "R4_asym", r_scale=0.48)
    if seed_name in ("seed_sep11", "seed_sep11_d16", "seed_sep11_d20"):
        d_sep = 0.70 if seed_name == "seed_sep11" else (1.60 if seed_name == "seed_sep11_d16" else 2.00)
        a_half = 0.5 * d_sep
        X, Y, Z, L = grid["X"], grid["Y"], grid["Z"], grid["L"]
        # Hedgehog 1 at +a_half e_z, Hedgehog 2 at -a_half e_z rotated by pi around x-axis (attractive channel!)
        Z1, Z2 = Z - a_half, Z + a_half
        R1 = xp.sqrt(X * X + Y * Y + Z1 * Z1 + 1e-30)
        R2 = xp.sqrt(X * X + Y * Y + Z2 * Z2 + 1e-30)
        w1 = quintic_collar(xp, R1, L)
        w2 = quintic_collar(xp, R2, L)
        F1 = math.pi * xp.exp(-R1 / 0.28) * w1
        F2 = math.pi * xp.exp(-R2 / 0.28) * w2
        U1 = xp.stack([xp.cos(F1), xp.sin(F1) * X / R1, xp.sin(F1) * Y / R1, xp.sin(F1) * Z1 / R1], axis=0)
        # Rotate U2 pion vector by pi around x-axis: (phi1, -phi2, -phi3) -> attractive channel!
        U2 = xp.stack([xp.cos(F2), xp.sin(F2) * X / R2, -xp.sin(F2) * Y / R2, -xp.sin(F2) * Z2 / R2], axis=0)
        Phi = quat_mul(xp, U1, U2)
        return taper_phi_to_vacuum(xp, normalize_phi(xp, Phi), grid)
    raise ValueError(f"Unknown seed_name: {seed_name}")


# =============================================================================
# Row 1: Exact Augmented-Lagrange Split Barrier, Release & B2_split_ctrl
# =============================================================================

def axis_unit_vector(axis_name: str) -> tuple[float, float, float]:
    if axis_name == "z":
        return (0.0, 0.0, 1.0)
    if axis_name == "diag":
        s = 1.0 / math.sqrt(3.0)
        return (s, s, s)
    raise ValueError(f"Unknown axis: {axis_name}")


def split_pullback_seed(xp, Phi_b1, grid: dict[str, Any], axis_name: str, d: float):
    """
    Explicit finite-energy candidate pullback on centered B=1 soliton along n_hat:
      x -> x - n_hat s + n_hat F_a(s), F_a(s) = p(s - a) - p(-s - a), p(u) = ell log(1 + exp(u/ell)),
      ell = 0.10, a = d/2, smoothly restored to vacuum at the periodic collar.
    Uses trilinear periodic interpolation on CPU/NumPy (fast, deterministic).
    """
    from scipy.ndimage import map_coordinates

    nx, ny, nz = axis_unit_vector(axis_name)
    N, L, h = grid["N"], grid["L"], grid["h"]
    X = to_numpy(grid["X"])
    Y = to_numpy(grid["Y"])
    Z = to_numpy(grid["Z"])
    s = nx * X + ny * Y + nz * Z
    a = 0.5 * d
    ell = 0.10
    # Numerically stable softplus: ell * log(1 + exp(u / ell))
    p_pos = ell * np.logaddexp(0.0, (s - a) / ell)
    p_neg = ell * np.logaddexp(0.0, (-s - a) / ell)
    Fa = p_pos - p_neg
    Xp = X + nx * (Fa - s)
    Yp = Y + ny * (Fa - s)
    Zp = Z + nz * (Fa - s)

    # Convert physical coords to grid index coords
    ix = (Xp + 0.5 * L) / h - 0.5
    iy = (Yp + 0.5 * L) / h - 0.5
    iz = (Zp + 0.5 * L) / h - 0.5
    Phi_np = to_numpy(Phi_b1)
    out = np.empty_like(Phi_np)
    for comp in range(4):
        out[comp] = map_coordinates(Phi_np[comp], [ix, iy, iz], order=3, mode="wrap")
    Phi_out = xp.asarray(out)
    return taper_phi_to_vacuum(xp, normalize_phi(xp, Phi_out), grid)


def eval_split_constraints(xp, b, grid: dict[str, Any], axis_name: str, d: float) -> dict[str, Any]:
    """Evaluate signed half-charges m_pm and centroids c_pm along axis n_hat at separation d."""
    nx, ny, nz = axis_unit_vector(axis_name)
    X, Y, Z, dV = grid["X"], grid["Y"], grid["Z"], grid["dV"]
    s = nx * X + ny * Y + nz * Z
    w_p = 0.5 * (1.0 + xp.tanh(s / 0.10))
    w_m = 0.5 * (1.0 - xp.tanh(s / 0.10))
    x_p = (0.5 * d * nx, 0.5 * d * ny, 0.5 * d * nz)
    x_m = (-0.5 * d * nx, -0.5 * d * ny, -0.5 * d * nz)
    m_p = float(xp.sum(w_p * b) * dV)
    m_m = float(xp.sum(w_m * b) * dV)
    c_p = [
        float(xp.sum(w_p * (X - x_p[0]) * b) * dV),
        float(xp.sum(w_p * (Y - x_p[1]) * b) * dV),
        float(xp.sum(w_p * (Z - x_p[2]) * b) * dV),
    ]
    c_m = [
        float(xp.sum(w_m * (X - x_m[0]) * b) * dV),
        float(xp.sum(w_m * (Y - x_m[1]) * b) * dV),
        float(xp.sum(w_m * (Z - x_m[2]) * b) * dV),
    ]
    return {
        "s": s, "w_p": w_p, "w_m": w_m, "x_p": x_p, "x_m": x_m,
        "m_p": m_p, "m_m": m_m, "c_p": c_p, "c_m": c_m,
    }


def minimize_augmented_lagrange_split(
    xp,
    Phi_init,
    grid: dict[str, Any],
    axis_name: str,
    d: float,
    target_b_half: float = 0.5,
    m_pi: float = M_PI,
    k4: float = K4_P282,
    g_w: float = GW_P282,
    max_outer: int = 10,
    inner_steps: int = 160,
) -> tuple[Any, dict[str, Any]]:
    """
    Minimize unbiased E_h[Phi] subject to m_+ - m_- = 0 and c_+ = c_- = 0 via
    exact augmented-Lagrange with exact 4-slot cofactor adjoint of b.
    """
    Phi = normalize_phi(xp, Phi_init.copy())
    X, Y, Z, h, dV = grid["X"], grid["Y"], grid["Z"], grid["h"], grid["dV"]
    nx, ny, nz = axis_unit_vector(axis_name)
    s = nx * X + ny * Y + nz * Z
    w_p = 0.5 * (1.0 + xp.tanh(s / 0.10))
    w_m = 0.5 * (1.0 - xp.tanh(s / 0.10))
    dxp, dyp, dzp = X - 0.5 * d * nx, Y - 0.5 * d * ny, Z - 0.5 * d * nz
    dxm, dym, dzm = X + 0.5 * d * nx, Y + 0.5 * d * ny, Z + 0.5 * d * nz

    lam_m = 0.0
    lam_cp = np.zeros(3, dtype=np.float64)
    lam_cm = np.zeros(3, dtype=np.float64)
    mu_m = 120.0
    mu_c = 120.0

    def al_eval(Phi_c):
        info0 = static_energy_and_grad(xp, Phi_c, grid, m_pi=m_pi, k4=k4, g_w=g_w)
        b = info0["b"]
        m_p = float(xp.sum(w_p * b) * dV)
        m_m = float(xp.sum(w_m * b) * dV)
        dm = m_p - m_m
        cp_v = np.array([float(xp.sum(w_p * D * b) * dV) for D in (dxp, dyp, dzp)], dtype=np.float64)
        cm_v = np.array([float(xp.sum(w_m * D * b) * dV) for D in (dxm, dym, dzm)], dtype=np.float64)
        L_val = (
            info0["E_tot"]
            + lam_m * dm + 0.5 * mu_m * (dm * dm)
            + float(np.dot(lam_cp, cp_v)) + 0.5 * mu_c * float(np.dot(cp_v, cp_v))
            + float(np.dot(lam_cm, cm_v)) + 0.5 * mu_c * float(np.dot(cm_v, cm_v))
        )
        eff_p = lam_cp + mu_c * cp_v
        eff_m = lam_cm + mu_c * cm_v
        psi_c = (
            (lam_m + mu_m * dm) * (w_p - w_m)
            + w_p * (eff_p[0] * dxp + eff_p[1] * dyp + eff_p[2] * dzp)
            + w_m * (eff_m[0] * dxm + eff_m[1] * dym + eff_m[2] * dzm)
        )
        g_c_raw = adjoint_b_grad(xp, psi_c, Phi_c, info0["Px"], info0["Py"], info0["Pz"], h)
        g_tot = info0["grad_phys"] + proj_tangent(xp, Phi_c, g_c_raw)
        return L_val, g_tot, info0, m_p, m_m, cp_v, cm_v

    dt_base = 0.12 * h
    for outer in range(max_outer):
        L_val, g_tot, info0, m_p, m_m, cp_v, cm_v = al_eval(Phi)
        V = xp.zeros_like(Phi)
        dt = dt_base
        for _ in range(inner_steps):
            V = V - dt * g_tot
            if float(xp.sum(V * g_tot)) > 0.0:
                V = -dt * g_tot
            Phi_try = retract_s3(xp, Phi, dt * V, max_angle=0.08)
            L_try, g_try, info_try, mp_t, mm_t, cp_t, cm_t = al_eval(Phi_try)
            if L_try <= L_val + 1e-12 * abs(L_val):
                Phi = Phi_try
                V = proj_tangent(xp, Phi, V)
                L_val, g_tot, info0, m_p, m_m, cp_v, cm_v = L_try, g_try, info_try, mp_t, mm_t, cp_t, cm_t
                dt = min(dt * 1.03, dt_base * 3.0)
            else:
                V = xp.zeros_like(Phi)
                dt = max(dt * 0.5, dt_base * 1e-4)

        dm = m_p - m_m
        c_err = max(float(np.linalg.norm(cp_v)), float(np.linalg.norm(cm_v)))
        if abs(dm) <= 0.008 and c_err <= 0.012:
            break
        lam_m += mu_m * dm
        lam_cp += mu_c * cp_v
        lam_cm += mu_c * cm_v
        mu_m = min(mu_m * 1.8, 2500.0)
        mu_c = min(mu_c * 1.8, 2500.0)

    # Final unbiased diagnostics
    L_val, g_tot, info0, m_p, m_m, cp_v, cm_v = al_eval(Phi)
    b = info0["b"]
    rp2 = dxp * dxp + dyp * dyp + dzp * dzp
    rm2 = dxm * dxm + dym * dym + dzm * dzm
    r_lobe2 = (0.4 * d) ** 2
    occ_p = float(xp.sum(b[rp2 <= r_lobe2]) * dV) / target_b_half
    occ_m = float(xp.sum(b[rm2 <= r_lobe2]) * dV) / target_b_half
    lobe_occupancy = min(occ_p, occ_m)

    # Vacuum-cap admissibility: midplane |s| <= h AND periodic closure collar max(|x|,|y|,|z|) >= L/2 - h
    L_box = grid["L"]
    cut_mask = xp.abs(s) <= h
    collar_mask = (xp.abs(X) >= 0.5 * L_box - h) | (xp.abs(Y) >= 0.5 * L_box - h) | (xp.abs(Z) >= 0.5 * L_box - h)
    min_phi0_mid = float(xp.min(Phi[0][cut_mask]))
    min_phi0_collar = float(xp.min(Phi[0][collar_mask]))
    min_phi0_cut = min(min_phi0_mid, min_phi0_collar)
    cap_status = "admissible" if min_phi0_cut > 0.15 else "undefined"

    Phi_np = to_numpy(Phi)
    degs, ambig = degree_and_hemisphere_cert(Phi_np)
    diag = {
        "d": float(d),
        "E_phys": info0["E_tot"],
        "m_plus": m_p,
        "m_minus": m_m,
        "centroid_err": max(float(np.linalg.norm(cp_v)), float(np.linalg.norm(cm_v))),
        "lobe_occupancy": lobe_occupancy,
        "min_phi0_cut": min_phi0_cut,
        "min_phi0_mid": min_phi0_mid,
        "min_phi0_collar": min_phi0_collar,
        "cap_status": cap_status,
        "deg": degs,
        "deg_ambiguous_count": int(ambig),
        "B_minus": float(xp.sum(xp.minimum(b, 0.0)) * dV),
    }
    return Phi, diag


def apply_d1_release_perturbation(xp, Phi, grid: dict[str, Any], axis_name: str, eps: float = 0.02, sigma_k: float = 0.45):
    """
    Frozen § 2.2 spatially non-uniform even-in-s perturbation at d = 1.00 release:
      Phi -> norm(Phi + 0.02 * exp(-r^2/(2 sigma_k^2)) * (s / sigma_k)^2 * Pi_T D_s Phi)
    Leaves the point-inversion sector (x, phi) -> (-x, -phi) beyond any rigid shift!
    """
    nx, ny, nz = axis_unit_vector(axis_name)
    X, Y, Z, R2, h = grid["X"], grid["Y"], grid["Z"], grid["R2"], grid["h"]
    s = nx * X + ny * Y + nz * Z
    Px, Py, Pz = grad4_vec(xp, Phi, h)
    Ds_Phi = nx * Px + ny * Py + nz * Pz
    Ds_T = proj_tangent(xp, Phi, Ds_Phi)
    weight = eps * xp.exp(-R2 / (2.0 * sigma_k * sigma_k)) * ((s / sigma_k) ** 2)
    return normalize_phi(xp, Phi + weight[None] * Ds_T)


def vacuum_cap_half_degrees(Phi_np: np.ndarray, grid_np_Z: np.ndarray) -> tuple[list[int], list[int], int]:
    """Vacuum-cap each half-space (z < 0 and z >= 0) to (1,0,0,0) and compute exact periodic degree."""
    Phi_L = Phi_np.copy()
    Phi_L[0, grid_np_Z >= 0.0] = 1.0
    Phi_L[1:, grid_np_Z >= 0.0] = 0.0
    deg_L, amb_L = degree_and_hemisphere_cert(Phi_L)

    Phi_R = Phi_np.copy()
    Phi_R[0, grid_np_Z < 0.0] = 1.0
    Phi_R[1:, grid_np_Z < 0.0] = 0.0
    deg_R, amb_R = degree_and_hemisphere_cert(Phi_R)
    return deg_L, deg_R, amb_L + amb_R


# =============================================================================
# Exact M13.3/M13.8 3D RK4 Dynamical Engine (with All-Direction eta(x))
# =============================================================================

def compute_eta_all_direction(xp, V, Px, Py, Pz, Gxx, Gyy, Gzz, Gxy, Gxz, Gyz, k4: float) -> float:
    """
    Exact all-direction Skyrme hyperbolicity invariant (frozen § 1):
      eta(x) = min_{b in R^3} (|b|^2 + k4 |v_T + X b|^2) = k4 v_T^T (I_4 + k4 X X^T)^-1 v_T
             = k4 |v_T|^2 - k4^2 (X^T v_T)^T (I_3 + k4 G)^-1 (X^T v_T)
    where X = [Px, Py, Pz], G = X^T X, computed in exact closed-form 3x3 Woodbury.
    """
    if k4 == 0.0:
        return 0.0
    V2 = xp.sum(V * V, axis=0)
    a00 = 1.0 + k4 * Gxx
    a11 = 1.0 + k4 * Gyy
    a22 = 1.0 + k4 * Gzz
    a01 = k4 * Gxy
    a02 = k4 * Gxz
    a12 = k4 * Gyz

    c00 = a11 * a22 - a12 * a12
    c01 = a02 * a12 - a01 * a22
    c02 = a01 * a12 - a02 * a11
    c11 = a00 * a22 - a02 * a02
    c12 = a01 * a02 - a00 * a12
    c22 = a00 * a11 - a01 * a01
    inv_det = 1.0 / (a00 * c00 + a01 * c01 + a02 * c02)

    q0 = xp.sum(Px * V, axis=0)
    q1 = xp.sum(Py * V, axis=0)
    q2 = xp.sum(Pz * V, axis=0)
    quad = (
        c00 * q0 * q0 + c11 * q1 * q1 + c22 * q2 * q2
        + 2.0 * (c01 * q0 * q1 + c02 * q0 * q2 + c12 * q1 * q2)
    ) * inv_det
    eta = k4 * V2 - (k4 * k4) * quad
    return float(xp.max(eta))


def solve_M_tangent(xp, Phi, Px, Py, Pz, P_vec, k4: float):
    """Exact closed-form 3x3 Woodbury constrained tangent solve M v + mu Phi = P, Phi.v = 0."""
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


def compute_dyn_rhs(xp, Phi, P, w0, w, Ew, gamma, h: float, k4: float, g_w: float, m_pi: float = M_PI, m_v: float = M_V):
    """Exact constrained kinetic/mechanical momentum (Phi, P, w0, w, Ew) Skyrme-Proca RHS."""
    Px, Py, Pz = grad4_vec(xp, Phi, h)
    V, mu, Gxx, Gyy, Gzz, Gxy, Gxz, Gyz = solve_M_tangent(xp, Phi, Px, Py, Pz, P, k4)
    V2 = xp.sum(V * V, axis=0)
    eta_max = compute_eta_all_direction(xp, V, Px, Py, Pz, Gxx, Gyy, Gzz, Gxy, Gxz, Gyz, k4)

    lapP = lap4_vec(xp, Phi, h)
    dP_unproj = lapP + mu[None] * V - gamma[None] * V
    dP_unproj[0] = dP_unproj[0] + (m_pi * m_pi)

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
        cyz = cross4(xp, Phi, Py, Pz)
        czx = cross4(xp, Phi, Pz, Px)
        cxy = cross4(xp, Phi, Px, Py)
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
        dEw = curl4(xp, Bw, h) + (m_v * m_v) * w - g_w * B_vec - gamma[None] * Ew
        dw0 = -div4(xp, w, h)
        P_abs_rate = float(xp.sum(gamma * (V2 + xp.sum(Ew * Ew, axis=0))) * (h**3))
    else:
        dw0 = xp.zeros_like(w0)
        dw = xp.zeros_like(w)
        dEw = xp.zeros_like(Ew)
        P_abs_rate = float(xp.sum(gamma * V2) * (h**3))

    lam = xp.sum(Phi * dP_unproj, axis=0) + xp.sum(V * P, axis=0)
    dP = dP_unproj - lam[None] * Phi
    return V, dP, dw0, dw, dEw, P_abs_rate, eta_max


def rk4_step(xp, Phi, P, w0, w, Ew, E_abs: float, gamma, h: float, dt: float, k4: float, g_w: float):
    """One classical RK4 step returning pre-projection defects and exact per-stage max eta(x)."""
    k1_Phi, k1_P, k1_w0, k1_w, k1_Ew, p1, m1 = compute_dyn_rhs(xp, Phi, P, w0, w, Ew, gamma, h, k4, g_w)
    k2_Phi, k2_P, k2_w0, k2_w, k2_Ew, p2, m2 = compute_dyn_rhs(
        xp, Phi + 0.5 * dt * k1_Phi, P + 0.5 * dt * k1_P,
        w0 + 0.5 * dt * k1_w0, w + 0.5 * dt * k1_w, Ew + 0.5 * dt * k1_Ew, gamma, h, k4, g_w,
    )
    k3_Phi, k3_P, k3_w0, k3_w, k3_Ew, p3, m3 = compute_dyn_rhs(
        xp, Phi + 0.5 * dt * k2_Phi, P + 0.5 * dt * k2_P,
        w0 + 0.5 * dt * k2_w0, w + 0.5 * dt * k2_w, Ew + 0.5 * dt * k2_Ew, gamma, h, k4, g_w,
    )
    k4_Phi, k4_P, k4_w0, k4_w, k4_Ew, p4, m4 = compute_dyn_rhs(
        xp, Phi + dt * k3_Phi, P + dt * k3_P,
        w0 + dt * k3_w0, w + dt * k3_w, Ew + dt * k3_Ew, gamma, h, k4, g_w,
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

    stage_eta_max = max(m1, m2, m3, m4)
    return Phi_n, P_n, w0_n, w_n, Ew_n, E_abs_n, pre_norm_err, pre_tang_err, stage_eta_max


def local_lap4_grad_density(xp, Phi, h: float):
    """Strictly non-negative local Delta_4-compatible gradient energy density."""
    inv_h2 = 1.0 / (h * h)
    dens = xp.zeros(Phi.shape[1:], dtype=xp.float64)
    for ax in (1, 2, 3):
        fp = xp.roll(Phi, -1, axis=ax)
        fm = xp.roll(Phi, 1, axis=ax)
        dp = fp - Phi
        d2 = fp - 2.0 * Phi + fm
        dens = dens + 0.5 * inv_h2 * (xp.sum(dp * dp, axis=0) + (1.0 / 12.0) * xp.sum(d2 * d2, axis=0))
    return dens


def eval_dyn_snapshot(
    xp,
    t: float,
    Phi,
    P,
    w0,
    w,
    Ew,
    E_abs: float,
    grid: dict[str, Any],
    r_ref: float,
    k4: float,
    g_w: float,
    H0_ref: float | None = None,
    with_quadrupole: bool = False,
    with_split_cuts: bool = False,
    m_pi: float = M_PI,
    m_v: float = M_V,
) -> tuple[dict[str, Any], float, float, float]:
    """Compute exact snapshot dict + (ledger_rel, gauss_core_rel, gauss_full_rel)."""
    h, dV, L = grid["h"], grid["dV"], grid["L"]
    X, Y, Z, R_box = grid["X"], grid["Y"], grid["Z"], grid["R"]

    Px, Py, Pz = grad4_vec(xp, Phi, h)
    V, _, Gxx, Gyy, Gzz, Gxy, Gxz, Gyz = solve_M_tangent(xp, Phi, Px, Py, Pz, P, k4)
    eta_now = compute_eta_all_direction(xp, V, Px, Py, Pz, Gxx, Gyy, Gzz, Gxy, Gxz, Gyz, k4)
    B0 = -(1.0 / TWO_PI2) * xp.sum(Phi * cross4(xp, Px, Py, Pz), axis=0)

    e_kin = 0.5 * xp.sum(P * V, axis=0)
    e_grad_pos = local_lap4_grad_density(xp, Phi, h)
    E2_lap = float(-0.5 * xp.sum(Phi * lap4_vec(xp, Phi, h)) * dV)
    e_mass = (m_pi * m_pi) * (1.0 - Phi[0])
    e_4 = 0.5 * k4 * ((Gxx * Gyy - Gxy * Gxy) + (Gxx * Gzz - Gxz * Gxz) + (Gyy * Gzz - Gyz * Gyz))
    if g_w != 0.0:
        Bw = curl4(xp, w, h)
        e_vec = 0.5 * (xp.sum(Ew * Ew, axis=0) + xp.sum(Bw * Bw, axis=0) + (m_v * m_v) * (w0 * w0 + xp.sum(w * w, axis=0)))
    else:
        e_vec = xp.zeros_like(w0)

    H = float(xp.sum(e_kin + e_mass + e_4 + e_vec) * dV) + E2_lap
    ledger_rel = abs(H + E_abs - H0_ref) / H0_ref if (H0_ref is not None and H0_ref > 0.0) else 0.0

    B_tot = float(xp.sum(B0) * dV)
    pos = xp.maximum(B0, 0.0)
    B_plus = float(xp.sum(pos) * dV)
    B_minus = float(xp.sum(xp.minimum(B0, 0.0)) * dV)
    sum_pos = float(xp.sum(pos))

    if sum_pos > 1e-12:
        xc = [float(xp.sum(pos * S) / sum_pos) for S in (X, Y, Z)]
        rx, ry, rz = X - xc[0], Y - xc[1], Z - xc[2]
        r2_rel = rx * rx + ry * ry + rz * rz
        r_rms_Bplus = math.sqrt(float(xp.sum(pos * r2_rel) / sum_pos))
        # Frozen § 2.6 core radius = 2.5 * r_B
        f_core = float(xp.sum(pos[r2_rel <= (2.5 * r_ref) ** 2]) / sum_pos)
        x_c_norm = math.sqrt(xc[0] ** 2 + xc[1] ** 2 + xc[2] ** 2)
        h_pos = xp.maximum(e_kin + e_grad_pos + e_mass + e_4 + e_vec, 0.0)
        h_sum = float(xp.sum(h_pos))
        r_rms_E = math.sqrt(float(xp.sum(h_pos * r2_rel) / h_sum)) if h_sum > 1e-12 else 0.0
    else:
        x_c_norm, r_rms_Bplus, r_rms_E, f_core = 0.0, 0.0, 0.0, 0.0

    Phi_np = to_numpy(Phi)
    degs, ambig = degree_and_hemisphere_cert(Phi_np)

    if g_w != 0.0:
        G_res = div4(xp, Ew, h) + (m_v * m_v) * w0 - g_w * B0
        src_full = float(xp.sqrt(xp.sum((g_w * B0) ** 2)))
        gauss_full_rel = float(xp.sqrt(xp.sum(G_res * G_res)) / max(src_full, 1e-30))
        eroded = R_box < (0.375 * L - 2.0 * h)
        src_core = float(xp.sqrt(xp.sum((g_w * B0)[eroded] ** 2)))
        gauss_core_rel = float(xp.sqrt(xp.sum(G_res[eroded] ** 2)) / max(src_core, 1e-30))
    else:
        # Exact finite 0.0 per § 2.6 for g_omega = 0 collapse controls
        gauss_full_rel = 0.0
        gauss_core_rel = 0.0

    row: dict[str, Any] = {
        "t": float(t),
        "H": H,
        "E_abs": float(E_abs),
        "B": B_tot,
        "B_plus": B_plus,
        "B_minus": B_minus,
        "deg": degs,
        "deg_ambiguous_count": int(ambig),
        "r_rms_Bplus": r_rms_Bplus,
        "r_rms_E": r_rms_E,
        "f_core": f_core,
        "x_c_norm": x_c_norm,
        "eta_max_sample": eta_now,
    }
    if with_quadrupole:
        geom = compute_centroid_rrms_quadrupole(xp, B0, grid)
        row["Q_ij_fm2"] = geom["Q_ij_fm2"]
    if with_split_cuts:
        mid = xp.abs(Z) <= h
        row["min_phi0_midplane"] = float(xp.min(Phi[0][mid]))
        row["B_half_L"] = float(xp.sum(B0[Z < 0.0]) * dV)
        row["B_half_R"] = float(xp.sum(B0[Z >= 0.0]) * dV)
    return row, ledger_rel, gauss_core_rel, gauss_full_rel


def build_dynamical_initial_state(
    xp,
    Phi_relaxed,
    grid: dict[str, Any],
    arm: str,
    k4: float,
    g_w: float,
    E_static_ref: float,
    gamma_max: float = GAMMA_MAX_DEFAULT,
) -> dict[str, Any]:
    """
    Build exact tapered + kicked dynamical initial state for all Row 1, Row 16, Row 17 arms.
    Verifies launch hyperbolicity bound max eta(0) <= 0.45 (S1_*) or <= 0.25 (D2/D4_A3).
    """
    h, dV, L = grid["h"], grid["dV"], grid["L"]
    X, Y, Z, R, R2 = grid["X"], grid["Y"], grid["Z"], grid["R"], grid["R2"]

    s_sp = xp.clip((R - 0.375 * L) / (0.125 * L), 0.0, 1.0)
    gamma = gamma_max * (s_sp * s_sp)

    Phi = taper_phi_to_vacuum(xp, Phi_relaxed, grid)

    # Optional spatial shear/skew for D2_A3 / D4_A3 before kick
    if arm in ("D2_A3", "D4_A3"):
        Px0, Py0, Pz0 = grad4_vec(xp, Phi, h)
        u, v_c, w_c = X - 0.018, Y + 0.026, Z - 0.013
        near = xp.exp(-4.0 * (u * u + v_c * v_c + w_c * w_c))
        dx_s = 0.025 * v_c + 0.020 * w_c + 0.030 * u * near
        dy_s = 0.025 * w_c - 0.015 * u + 0.025 * (w_c * w_c) * near
        dz_s = 0.020 * u + 0.025 * (u * v_c) * near
        dPhi_s = proj_tangent(xp, Phi, dx_s[None] * Px0 + dy_s[None] * Py0 + dz_s[None] * Pz0)
        Phi = taper_phi_to_vacuum(xp, normalize_phi(xp, Phi + dPhi_s), grid)

    Px, Py, Pz = grad4_vec(xp, Phi, h)
    Gxx = xp.sum(Px * Px, axis=0)
    Gyy = xp.sum(Py * Py, axis=0)
    Gzz = xp.sum(Pz * Pz, axis=0)
    Gxy = xp.sum(Px * Py, axis=0)
    Gxz = xp.sum(Px * Pz, axis=0)
    Gyz = xp.sum(Py * Pz, axis=0)
    trG = Gxx + Gyy + Gzz

    def apply_M_local(vec, k4_val: float):
        if k4_val == 0.0:
            return vec.copy()
        return (1.0 + k4_val * trG)[None] * vec - k4_val * (
            xp.sum(Px * vec, axis=0)[None] * Px
            + xp.sum(Py * vec, axis=0)[None] * Py
            + xp.sum(Pz * vec, axis=0)[None] * Pz
        )

    def project_m_orth_and_scale(V_raw, target_ekin: float, k4_for_M: float):
        V_loc = proj_tangent(xp, Phi, V_raw)
        T_modes = [proj_tangent(xp, Phi, Pi) for Pi in (Px, Py, Pz)]
        MT = [apply_M_local(Ti, k4_for_M) for Ti in T_modes]
        Gram = np.array([[float(xp.sum(T_modes[i] * MT[j]) * dV) for j in range(3)] for i in range(3)], dtype=np.float64)
        rhs_t = np.array([float(xp.sum(V_loc * MT[i]) * dV) for i in range(3)], dtype=np.float64)
        coeffs = np.linalg.solve(Gram, rhs_t)
        V_loc = V_loc - coeffs[0] * T_modes[0] - coeffs[1] * T_modes[1] - coeffs[2] * T_modes[2]
        V_loc = proj_tangent(xp, Phi, V_loc)
        ekin_raw = float(0.5 * xp.sum(V_loc * apply_M_local(V_loc, k4_for_M)) * dV)
        V_loc = V_loc * math.sqrt(target_ekin / max(ekin_raw, 1e-30))
        trans_ov = max(abs(float(xp.sum(V_loc * MT[i]) * dV)) for i in range(3))
        return V_loc, trans_ov

    V = xp.zeros_like(Phi)
    e_kick = 0.0
    trans_ov = 0.0

    if arm in ("S1_sub_z", "S1_sub_diag", "S1_sup_z", "S1_C0"):
        axis_name = "diag" if arm == "S1_sub_diag" else "z"
        nx, ny, nz = axis_unit_vector(axis_name)
        s = nx * X + ny * Y + nz * Z
        sigma_k, ell_s = 0.45, 0.12
        beta_asym = 0.25 if arm == "S1_sup_z" else 0.0
        alpha_kick = 0.115 if arm == "S1_sup_z" else 0.04
        # S1_C0 starts from the exact S1_sub_z (Phi, v) state before quenching k4=0, g_w=0
        k4_init_M = K4_P282 if arm == "S1_C0" else k4
        Ds_Phi = nx * Px + ny * Py + nz * Pz
        prof_k = xp.exp(-R2 / (2.0 * sigma_k * sigma_k)) * (xp.tanh(s / ell_s) + beta_asym * ((s / sigma_k) ** 2))
        V_raw = -proj_tangent(xp, Phi, prof_k[None] * Ds_Phi)
        e_kick = alpha_kick * E_static_ref
        V, trans_ov = project_m_orth_and_scale(V_raw, e_kick, k4_init_M)
        eta0 = compute_eta_all_direction(xp, V, Px, Py, Pz, Gxx, Gyy, Gzz, Gxy, Gxz, Gyz, k4_init_M)
        if arm != "S1_C0" and eta0 > 0.45:
            raise RuntimeError(f"{arm} launch eta0={eta0:.4f} exceeds frozen 0.45 cap!")
    elif arm in ("D2_A3", "D4_A3"):
        e = xp.exp(-((X - 0.10) ** 2 + (Y + 0.05) ** 2 + (Z - 0.08) ** 2) / 0.08)
        V_raw = xp.zeros_like(Phi)
        V_raw[1] = 0.25 * e
        V_raw[2] = -0.15 * e * (1.0 + 2.0 * X)
        V_raw[3] = 0.35 * e * (2.0 * Y)
        e_kick = 0.005 * E_static_ref
        V, trans_ov = project_m_orth_and_scale(V_raw, e_kick, k4)
        eta0 = compute_eta_all_direction(xp, V, Px, Py, Pz, Gxx, Gyy, Gzz, Gxy, Gxz, Gyz, k4)
        if eta0 > 0.25:
            raise RuntimeError(f"{arm} launch eta0={eta0:.4f} exceeds frozen 0.25 cap!")
    elif arm in ("D2_A0", "D2_C0", "D2_C1", "D4_C0"):
        eta0 = 0.0
    else:
        raise ValueError(f"Unknown dynamical arm: {arm}")

    MV = apply_M_local(V, k4)
    P = proj_tangent(xp, Phi, MV)

    if g_w != 0.0:
        B0 = -(1.0 / TWO_PI2) * xp.sum(Phi * cross4(xp, Px, Py, Pz), axis=0)
        w0 = apply_G(xp, g_w * B0, grid)
        Ew = -grad4_scalar(xp, w0, h)
        w = xp.zeros((3, grid["N"], grid["N"], grid["N"]), dtype=xp.float64)
    else:
        w0 = xp.zeros((grid["N"], grid["N"], grid["N"]), dtype=xp.float64)
        w = xp.zeros((3, grid["N"], grid["N"], grid["N"]), dtype=xp.float64)
        Ew = xp.zeros((3, grid["N"], grid["N"], grid["N"]), dtype=xp.float64)

    return {
        "Phi": Phi, "P": P, "w0": w0, "w": w, "Ew": Ew, "gamma": gamma,
        "V": V, "E_kick": e_kick, "eta0": eta0, "trans_overlap_max": trans_ov,
    }


def run_dynamical_arm(
    xp,
    Phi_relaxed,
    grid: dict[str, Any],
    arm: str,
    expected_b: int,
    t_end: float,
    dt_rec: float,
    r_ref: float,
    k4: float,
    g_w: float,
    E_static_ref: float,
    cfl: float = CFL_DEFAULT,
    gamma_max: float = GAMMA_MAX_DEFAULT,
    late_only_fcore: bool = False,
    check_radius_band: bool = False,
    with_quadrupole: bool = False,
    with_split_cuts: bool = False,
    is_zero_omega_ctrl: bool = False,
) -> dict[str, Any]:
    """Execute one 3D RK4 dynamical arm returning exact m13_8_replay.py JSON schema."""
    h = grid["h"]
    n_rec = int(round(t_end / dt_rec))
    n_sub = max(1, int(math.ceil(dt_rec / (cfl * h) - 1e-9)))
    dt = dt_rec / n_sub

    init = build_dynamical_initial_state(xp, Phi_relaxed, grid, arm, k4, g_w, E_static_ref, gamma_max=gamma_max)
    Phi, P, w0, w, Ew, gamma = init["Phi"], init["P"], init["w0"], init["w"], init["Ew"], init["gamma"]
    E_abs = 0.0

    s0, led0, gc0, gf0 = eval_dyn_snapshot(
        xp, 0.0, Phi, P, w0, w, Ew, 0.0, grid, r_ref, k4, g_w,
        H0_ref=None, with_quadrupole=with_quadrupole, with_split_cuts=with_split_cuts,
    )
    H0 = s0["H"]
    B0_val = s0["B"]
    series = [s0]

    # Per-interval extrema so we can reconstruct global, pre_event, and pre_con extrema exactly
    interval_ext: list[dict[str, float]] = [{
        "eta_max_step": s0["eta_max_sample"],
        "ledger_max_step": led0,
        "gauss_core_max_step": gc0,
        "gauss_full_max_step": gf0,
        "pre_norm_max_step": 0.0,
        "pre_tang_max_step": 0.0,
    }]

    for rec_idx in range(1, n_rec + 1):
        i_eta = 0.0
        i_pn = 0.0
        i_pt = 0.0
        for _ in range(n_sub):
            Phi, P, w0, w, Ew, E_abs, pn, pt, sk = rk4_step(xp, Phi, P, w0, w, Ew, E_abs, gamma, h, dt, k4, g_w)
            i_eta = max(i_eta, sk)
            i_pn = max(i_pn, pn)
            i_pt = max(i_pt, pt)
        t_cur = rec_idx * dt_rec
        row, led_r, gc_r, gf_r = eval_dyn_snapshot(
            xp, t_cur, Phi, P, w0, w, Ew, E_abs, grid, r_ref, k4, g_w,
            H0_ref=H0, with_quadrupole=with_quadrupole, with_split_cuts=with_split_cuts,
        )
        series.append(row)
        interval_ext.append({
            "eta_max_step": max(i_eta, row["eta_max_sample"]),
            "ledger_max_step": led_r,
            "gauss_core_max_step": gc_r,
            "gauss_full_max_step": gf_r,
            "pre_norm_max_step": i_pn,
            "pre_tang_max_step": i_pt,
        })

    def _agg_ext(ext_slice: list[dict[str, float]]) -> dict[str, float]:
        keys = ("eta_max_step", "ledger_max_step", "gauss_core_max_step", "gauss_full_max_step", "pre_norm_max_step", "pre_tang_max_step")
        return {k: max(float(e[k]) for e in ext_slice) for k in keys}

    out: dict[str, Any] = {
        "series": series,
        "step_extrema": _agg_ext(interval_ext),
        "dt": dt,
        "n_sub": n_sub,
    }
    if init["E_kick"] > 0.0:
        out["E_kick"] = init["E_kick"]

    # Detect § 2.6 primary-arm event index for pre_event_extrema
    if not is_zero_omega_ctrl and g_w != 0.0:
        ev_idx = None
        for idx in range(1, len(series)):
            row = series[idx]
            t_cur = row["t"]
            ev_deg = (row["deg"] != [expected_b, expected_b, expected_b]) and (row["deg_ambiguous_count"] == 0)
            ev_b = abs(row["B"] - B0_val) / max(abs(B0_val), 1e-12) >= 0.05
            ev_fc = row["f_core"] < 0.85 and ((not late_only_fcore) or (t_cur >= 0.5 * t_end - 1e-9))
            ev_rad = check_radius_band and (row["r_rms_Bplus"] < 0.70 * r_ref or row["r_rms_Bplus"] > 1.40 * r_ref)
            if ev_deg or ev_b or ev_fc or ev_rad:
                ev_idx = idx
                break
        if ev_idx is not None:
            out["pre_event_extrema"] = _agg_ext(interval_ext[:ev_idx])

    # Detect D2_C1 contraction index for pre_con_extrema (closed [0, t_con])
    if is_zero_omega_ctrl:
        con_idx = None
        for idx, row in enumerate(series):
            if row["t"] < 6.0 - 1e-9 and row["r_rms_Bplus"] < 0.78 * r_ref:
                con_idx = idx
                break
        if con_idx is not None:
            out["pre_con_extrema"] = _agg_ext(interval_ext[: con_idx + 1])

    return out


# =============================================================================
# Pre-Merge Fast Synthetic Unit Test Suite (24^3 / 32^3 ONLY)
# =============================================================================

def run_unit_tests(backend: str = "auto") -> dict[str, Any]:
    """
    Fast pre-merge unit tests on small synthetic 24^3 / 32^3 grids ONLY:
      (a) Central directional FD check of exact 4-slot discrete adjoint gradient nabla E_h[Phi]
          (re-solving omega_0 at each +/- eps) -> rel_err < 1e-8.
      (b) Central FD check of augmented-Lagrange m_pm & c_pm cofactor gradients -> rel_err < 1e-8.
      (c) 6x6 inertia symmetry < 1e-8 & exact analytic Q_ij quadrupole verification.
      (d) 10-step unsponged RK4 energy & Gauss convergence + exact all-direction eta(x) vs dense 4x4.
      (e) S1_sup_z kick formula (alpha_kick=0.115, beta_asym=0.25, M-orthogonality, eta0 <= 0.45),
          d=1.00 even-in-s release perturbation breaking point-inversion symmetry beyond rigid shift,
          exact degrees of all rational/sep11 seeds, and fast 24^3 static minimizer check.
    """
    t0 = time.perf_counter()
    xp = get_xp(backend)
    rng = np.random.default_rng(20261226)

    # --- (a) Central directional FD verification of nabla E_h[Phi] on 24^3 ---
    N24, L24 = 24, 3.6
    g24 = make_grid(xp, N24, L24)
    X24, Y24, Z24 = to_numpy(g24["X"]), to_numpy(g24["Y"]), to_numpy(g24["Z"])
    k24 = 2.0 * math.pi / L24
    Phi_raw = np.stack([
        np.sqrt(1.5 + 0.3 * np.cos(k24 * (X24 + Y24 - Z24))),
        0.42 * np.sin(k24 * X24 + 0.3) * np.cos(k24 * Y24 - 0.2) + 0.18 * np.cos(k24 * Z24),
        0.35 * np.cos(k24 * X24 - 0.5) * np.sin(k24 * Z24 + 0.4) - 0.14 * np.sin(k24 * Y24),
        0.38 * np.sin(k24 * Y24 + 0.7) * np.sin(k24 * Z24 - 0.1) + 0.22 * np.cos(k24 * X24),
    ], axis=0)
    Phi_24 = normalize_phi(xp, xp.asarray(Phi_raw))

    # Smooth random multi-mode direction (avoids white-noise inner-product cancellation in FD)
    eta_np = np.stack([
        0.25 * np.sin(k24 * X24 + 0.4) + 0.18 * np.cos(k24 * (Y24 - Z24)),
        -0.30 * np.cos(k24 * Y24 - 0.3) + 0.22 * np.sin(k24 * (X24 + Z24)),
        0.28 * np.sin(k24 * Z24 + 0.7) - 0.16 * np.cos(k24 * (X24 - Y24)),
        0.20 * np.cos(k24 * (X24 + Y24 + Z24)) + 0.15 * rng.standard_normal((N24, N24, N24)),
    ], axis=0)
    eta_t = proj_tangent(xp, Phi_24, xp.asarray(eta_np))
    eta_t = eta_t / xp.max(xp.sqrt(xp.sum(eta_t * eta_t, axis=0)))

    info_0 = static_energy_and_grad(xp, Phi_24, g24)
    dE_ana = float(xp.sum(info_0["grad_phys"] * eta_t) * g24["dV"])
    eps = 1.0e-5
    Phi_p = normalize_phi(xp, Phi_24 + eps * eta_t)
    Phi_m = normalize_phi(xp, Phi_24 - eps * eta_t)
    # Note: static_energy_and_grad re-solves w0 = g_w G b freshly at each +/- eps!
    Ep = static_energy_and_grad(xp, Phi_p, g24)["E_tot"]
    Em = static_energy_and_grad(xp, Phi_m, g24)["E_tot"]
    dE_fd = (Ep - Em) / (2.0 * eps)
    fd_grad_rel_err = abs(dE_fd - dE_ana) / max(abs(dE_ana), 1e-30)

    # --- (b) Central FD verification of augmented-Lagrange m_pm & c_pm cofactor gradients on 24^3 ---
    eps_al = 2.0e-6
    Phi_p_al = normalize_phi(xp, Phi_24 + eps_al * eta_t)
    Phi_m_al = normalize_phi(xp, Phi_24 - eps_al * eta_t)
    b_p_al = static_energy_and_grad(xp, Phi_p_al, g24)["b"]
    b_m_al = static_energy_and_grad(xp, Phi_m_al, g24)["b"]
    al_fd_errs: dict[str, float] = {}
    for axis_name in ("z", "diag"):
        d_test = 1.00
        c0 = eval_split_constraints(xp, info_0["b"], g24, axis_name, d_test)
        w_p, w_m, x_p, x_m = c0["w_p"], c0["w_m"], c0["x_p"], c0["x_m"]
        X, Y, Z = g24["X"], g24["Y"], g24["Z"]
        cp_p = eval_split_constraints(xp, b_p_al, g24, axis_name, d_test)
        cp_m = eval_split_constraints(xp, b_m_al, g24, axis_name, d_test)

        # Check m_+ - m_-
        psi_dm = w_p - w_m
        g_dm = proj_tangent(xp, Phi_24, adjoint_b_grad(xp, psi_dm, Phi_24, info_0["Px"], info_0["Py"], info_0["Pz"], g24["h"]))
        ana_dm = float(xp.sum(g_dm * eta_t) * g24["dV"])
        fd_dm = ((cp_p["m_p"] - cp_p["m_m"]) - (cp_m["m_p"] - cp_m["m_m"])) / (2.0 * eps_al)
        al_fd_errs[f"{axis_name}_dm"] = abs(fd_dm - ana_dm) / max(abs(ana_dm), 1e-12)

        # Check c_+ . v_rand and c_- . v_rand
        v_r = np.array([0.7, -0.4, 0.5], dtype=np.float64)
        psi_cp = w_p * (v_r[0] * (X - x_p[0]) + v_r[1] * (Y - x_p[1]) + v_r[2] * (Z - x_p[2]))
        g_cp = proj_tangent(xp, Phi_24, adjoint_b_grad(xp, psi_cp, Phi_24, info_0["Px"], info_0["Py"], info_0["Pz"], g24["h"]))
        ana_cp = float(xp.sum(g_cp * eta_t) * g24["dV"])
        fd_cp = (float(np.dot(v_r, cp_p["c_p"])) - float(np.dot(v_r, cp_m["c_p"]))) / (2.0 * eps_al)
        al_fd_errs[f"{axis_name}_c_plus"] = abs(fd_cp - ana_cp) / max(abs(ana_cp), 1e-12)

        psi_cm = w_m * (v_r[0] * (X - x_m[0]) + v_r[1] * (Y - x_m[1]) + v_r[2] * (Z - x_m[2]))
        g_cm = proj_tangent(xp, Phi_24, adjoint_b_grad(xp, psi_cm, Phi_24, info_0["Px"], info_0["Py"], info_0["Pz"], g24["h"]))
        ana_cm = float(xp.sum(g_cm * eta_t) * g24["dV"])
        fd_cm = (float(np.dot(v_r, cp_p["c_m"])) - float(np.dot(v_r, cp_m["c_m"]))) / (2.0 * eps_al)
        al_fd_errs[f"{axis_name}_c_minus"] = abs(fd_cm - ana_cm) / max(abs(ana_cm), 1e-12)

    max_al_fd_err = max(al_fd_errs.values())

    # --- (c) 6x6 inertia symmetry < 1e-8 & analytic Q_ij quadrupole check on 32^3 ---
    N32, L32 = 32, 4.0
    g32 = make_grid(xp, N32, L32)
    Phi_tor32 = make_seed(xp, g32, "seed_torus")
    iner32 = compute_inertia_6x6_and_3d_currents(xp, Phi_tor32, g32, compute_baryon_3d=False)
    l_sym_err = iner32["sym_err"]

    # Analytic Q_ij test: anisotropic Gaussian b(x,y,z) = exp(-(x^2+y^2)/(2 sx^2) - z^2/(2 sz^2))
    # Exact continuum moments: <x^2> = <y^2> = sx^2, <z^2> = sz^2 => Q_zz = 2(sz^2 - sx^2), Q_xx = Q_yy = -(sz^2 - sx^2)
    sx, sz = 0.35, 0.22
    b_aniso = xp.exp(-(g32["X"] ** 2 + g32["Y"] ** 2) / (2.0 * sx * sx) - (g32["Z"] ** 2) / (2.0 * sz * sz))
    q_res = compute_centroid_rrms_quadrupole(xp, b_aniso, g32)
    q_mat = np.asarray(q_res["Q_ij_fm2"], dtype=np.float64)
    q_zz_exact = 2.0 * (sz * sz - sx * sx) * (FM_PER_UNIT**2)
    q_xx_exact = -(sz * sz - sx * sx) * (FM_PER_UNIT**2)
    q_ana_err = max(
        abs(q_mat[2, 2] - q_zz_exact) / abs(q_zz_exact),
        abs(q_mat[0, 0] - q_xx_exact) / abs(q_xx_exact),
        abs(q_mat[1, 1] - q_xx_exact) / abs(q_xx_exact),
        float(np.max(np.abs(q_mat - np.diag(np.diag(q_mat))))) / abs(q_zz_exact),
    )

    # --- (d) 10-step unsponged RK4 energy & Gauss convergence + exact eta(x) vs dense 4x4 on 32^3 (L=1.6, h=0.05) ---
    g32_sol = make_grid(xp, 32, 1.6)
    Phi_b1_32 = make_seed(xp, g32_sol, "B1")
    Phi_b1_32_rel, info_b1_32 = minimize_static(xp, Phi_b1_32, g32_sol, tol_grad_rel=8.0e-5, max_an_steps=500, max_lbfgs_steps=300)
    st_b1_32 = build_dynamical_initial_state(
        xp, Phi_b1_32_rel, g32_sol, "S1_sup_z", K4_P282, GW_P282, info_b1_32["E_tot"], gamma_max=0.0
    )

    # Verify closed-form Woodbury eta(x) vs dense 4x4 (I + k4 X X^T)^-1 around core peak
    Px_s, Py_s, Pz_s = grad4_vec(xp, st_b1_32["Phi"], g32_sol["h"])
    V_s, _, Gxx_s, Gyy_s, Gzz_s, Gxy_s, Gxz_s, Gyz_s = solve_M_tangent(
        xp, st_b1_32["Phi"], Px_s, Py_s, Pz_s, st_b1_32["P"], K4_P282
    )
    eta_wb_max = compute_eta_all_direction(xp, V_s, Px_s, Py_s, Pz_s, Gxx_s, Gyy_s, Gzz_s, Gxy_s, Gxz_s, Gyz_s, K4_P282)
    Px_np, Py_np, Pz_np, V_np = to_numpy(Px_s), to_numpy(Py_s), to_numpy(Pz_s), to_numpy(V_s)
    eta_dense_arr = np.zeros((32, 32, 32), dtype=np.float64)
    for ii in range(8, 24):
        for jj in range(8, 24):
            for kk in range(8, 24):
                X_loc = np.stack([Px_np[:, ii, jj, kk], Py_np[:, ii, jj, kk], Pz_np[:, ii, jj, kk]], axis=1)
                v_loc = V_np[:, ii, jj, kk]
                M_eta = np.eye(4) + K4_P282 * (X_loc @ X_loc.T)
                eta_dense_arr[ii, jj, kk] = K4_P282 * float(v_loc @ np.linalg.solve(M_eta, v_loc))
    eta_dense_max = float(np.max(eta_dense_arr))
    eta_wb_vs_dense_err = abs(eta_wb_max - eta_dense_max) / max(abs(eta_dense_max), 1e-30)

    # 10-step unsponged RK4 dt vs dt/2 convergence
    dt_test = 0.15 * g32_sol["h"]
    gamma0 = xp.zeros((32, 32, 32), dtype=xp.float64)

    def _run_n_steps(n_st: int, dt_v: float):
        Ph, Pv, w0v, wv, Ewv = (
            st_b1_32["Phi"].copy(), st_b1_32["P"].copy(), st_b1_32["w0"].copy(),
            st_b1_32["w"].copy(), st_b1_32["Ew"].copy(),
        )
        s_init, _, _, _ = eval_dyn_snapshot(xp, 0.0, Ph, Pv, w0v, wv, Ewv, 0.0, g32_sol, R1_REF, K4_P282, GW_P282)
        H0_loc = s_init["H"]
        e_abs = 0.0
        for _ in range(n_st):
            Ph, Pv, w0v, wv, Ewv, e_abs, _, _, _ = rk4_step(xp, Ph, Pv, w0v, wv, Ewv, e_abs, gamma0, g32_sol["h"], dt_v, K4_P282, GW_P282)
        _, led_end, gc_end, gf_end = eval_dyn_snapshot(
            xp, n_st * dt_v, Ph, Pv, w0v, wv, Ewv, e_abs, g32_sol, R1_REF, K4_P282, GW_P282, H0_ref=H0_loc
        )
        return led_end, gc_end, gf_end

    led_dt, gc_dt, gf_dt = _run_n_steps(10, dt_test)
    led_dt2, gc_dt2, gf_dt2 = _run_n_steps(20, 0.5 * dt_test)
    rk4_order = math.log2(max(led_dt, 1e-30) / max(led_dt2, 1e-30)) if led_dt2 > 1e-14 else 4.0

    # --- (e) S1_sup_z kick checks, d=1.00 release point-inversion break, and seed degree checks ---
    V_sup = st_b1_32["V"]
    P_sup = st_b1_32["P"]
    ekin_sup = float(0.5 * xp.sum(P_sup * V_sup) * g32_sol["dV"])
    ekin_sup_target = 0.115 * info_b1_32["E_tot"]
    s1_sup_ekin_err = abs(ekin_sup - ekin_sup_target) / ekin_sup_target
    s1_sup_trans_ov = st_b1_32["trans_overlap_max"]
    s1_sup_eta0 = st_b1_32["eta0"]

    # Point-inversion symmetry check for d=1.00 release perturbation on symmetric B=1
    Phi_sym = make_seed(xp, g32_sol, "B1")
    Phi_sym_np = to_numpy(Phi_sym)

    def parity_defect(arr_np: np.ndarray) -> float:
        inv_arr = arr_np[:, ::-1, ::-1, ::-1].copy()
        inv_arr[1:] *= -1.0
        return float(np.linalg.norm(arr_np - inv_arr) / np.linalg.norm(arr_np))

    p_def_before = parity_defect(Phi_sym_np)
    Phi_pert = apply_d1_release_perturbation(xp, Phi_sym, g32_sol, "z", eps=0.02, sigma_k=0.45)
    Phi_pert_np = to_numpy(Phi_pert)
    p_def_after = parity_defect(Phi_pert_np)
    # Verify perturbation is NOT a rigid translation along z (orthogonal component to D_z Phi > 0)
    delta_phi = Phi_pert - Phi_sym
    _, _, Pz_sym = grad4_vec(xp, Phi_sym, g32_sol["h"])
    Pz_T = proj_tangent(xp, Phi_sym, Pz_sym)
    proj_coeff = float(xp.sum(delta_phi * Pz_T) / xp.sum(Pz_T * Pz_T))
    resid_non_shift = float(xp.sqrt(xp.sum((delta_phi - proj_coeff * Pz_T) ** 2)) / xp.sqrt(xp.sum(delta_phi ** 2)))

    # Seed degree checks on 32^3
    seed_degs: dict[str, Any] = {}
    for sname, exp_b in [
        ("B1", 1), ("seed_torus", 2), ("seed_sep11", 2),
        ("R3", 3), ("R3_asym", 3), ("R4", 4), ("R4_asym", 4),
    ]:
        Ps = make_seed(xp, g32, sname)
        dg, amb = degree_and_hemisphere_cert(to_numpy(Ps))
        seed_degs[sname] = {"deg": dg, "amb": amb, "ok": (dg == [exp_b, exp_b, exp_b] and amb == 0)}

    passed = (
        fd_grad_rel_err < 1e-8
        and max_al_fd_err < 1e-8
        and l_sym_err < 1e-8
        and q_ana_err < 1e-5
        and eta_wb_vs_dense_err < 1e-13
        and led_dt2 < 1e-6
        and rk4_order > 3.5
        and gc_dt < 1e-2
        and info_b1_32["grad_norm_rel"] < 1e-4
        and abs(info_b1_32["B_int"] - 1.0) < 0.05
        and s1_sup_ekin_err < 1e-12
        and s1_sup_trans_ov < 1e-12
        and s1_sup_eta0 <= 0.45
        and p_def_before < 1e-14
        and p_def_after > 1e-4
        and resid_non_shift > 0.20
        and all(v["ok"] for v in seed_degs.values())
    )

    return {
        "mode": "unit_test",
        "backend": "cupy" if xp is cp else "numpy",
        "passed": passed,
        "wall_s": time.perf_counter() - t0,
        "a_fd_grad_rel_err": fd_grad_rel_err,
        "b_al_cofactor_fd_errs": al_fd_errs,
        "b_max_al_fd_err": max_al_fd_err,
        "c_inertia_6x6_sym_err": l_sym_err,
        "c_quadrupole_analytic_rel_err": q_ana_err,
        "d_eta_woodbury_vs_dense_err": eta_wb_vs_dense_err,
        "d_rk4_10step_ledger_dt": led_dt,
        "d_rk4_20step_ledger_dt2": led_dt2,
        "d_rk4_order": rk4_order,
        "d_rk4_gauss_core_dt": gc_dt,
        "d_rk4_gauss_full_dt": gf_dt,
        "e_minimizer_32_grad_norm_rel": info_b1_32["grad_norm_rel"],
        "e_minimizer_32_B_int": info_b1_32["B_int"],
        "e_s1_sup_ekin_rel_err": s1_sup_ekin_err,
        "e_s1_sup_trans_overlap": s1_sup_trans_ov,
        "e_s1_sup_eta0": s1_sup_eta0,
        "e_release_parity_before": p_def_before,
        "e_release_parity_after": p_def_after,
        "e_release_non_rigid_fraction": resid_non_shift,
        "e_seed_degrees": seed_degs,
    }


# =============================================================================
# Registered M13.8 Production Orchestrator (GATED BEHIND --allow-registered-runs)
# =============================================================================

def run_production_suite(out_path: Path, backend: str = "auto", row_group: str = "all", pass2_row1: bool = False) -> dict[str, Any]:
    """Execute full registered M13.8 static & dynamical production suite (POST-PR-#851 ONLY)."""
    xp = get_xp(backend)
    t_all = time.perf_counter()
    results: dict[str, Any] = {}

    import gc

    def _free_gpu() -> None:
        gc.collect()
        if xp.__name__ == "cupy":
            xp.get_default_memory_pool().free_all_blocks()

    # Rung definitions matching frozen § 2.1 (with --pass2-row1 applying Row 1's single § 5 discretization refinement)
    static_rungs = {"R1": (80, 4.0), "R2": (120, 4.0), "R3": (120, 6.0)}
    row1_static_rungs = {"R1": (100, 4.0), "R2": (128, 4.0)} if pass2_row1 else {"R1": (80, 4.0), "R2": (120, 4.0)}
    row1_cfl = 0.10 if pass2_row1 else CFL_DEFAULT
    dyn_rungs = {"R1_dyn": (80, 4.8), "R2_dyn": (112, 4.8), "R3_dyn": (100, 6.0)}

    # Cache relaxed static fields on CPU + disk (ckpt_dir) to keep peak VRAM < 2 GB on 8 GB GPUs
    ckpt_dir = out_path.parent / "ckpt_m13_8"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    relaxed_static_cpu: dict[tuple[str, str], np.ndarray] = {}

    def _interp_to_grid(Phi_src_np: np.ndarray, g_src: dict[str, Any], g_dst: dict[str, Any]):
        from scipy.ndimage import map_coordinates
        Xd, Yd, Zd = to_numpy(g_dst["X"]), to_numpy(g_dst["Y"]), to_numpy(g_dst["Z"])
        Ls, hs = g_src["L"], g_src["h"]
        ix = (Xd + 0.5 * Ls) / hs - 0.5
        iy = (Yd + 0.5 * Ls) / hs - 0.5
        iz = (Zd + 0.5 * Ls) / hs - 0.5
        out = np.empty((4,) + Xd.shape, dtype=np.float64)
        for c in range(4):
            cval = 1.0 if c == 0 else 0.0
            out[c] = map_coordinates(Phi_src_np[c], [ix, iy, iz], order=3, mode="constant", cval=cval)
        return taper_phi_to_vacuum(xp, normalize_phi(xp, xp.asarray(out)), g_dst)

    def get_relaxed(rung_name: str, seed_name: str, N: int, L: float, k4: float = K4_P282, g_w: float = GW_P282, m_v: float = M_V):
        key = (rung_name, seed_name)
        npz_path = ckpt_dir / f"static_{rung_name}_{seed_name}.npz"
        grid = make_grid(xp, N, L, m_v=m_v)
        if key not in relaxed_static_cpu:
            if npz_path.exists():
                relaxed_static_cpu[key] = np.load(npz_path)["Phi"]
                print(f"[M13.8] Loaded cached {rung_name}/{seed_name} from {npz_path.name}", flush=True)
            elif seed_name == "B1" and grid["h"] > 0.052 and k4 == K4_P282 and g_w == GW_P282:
                Phi_ref_gpu, _ = get_relaxed("R1", "B1", 80, 4.0)
                Phi_ref_np = to_numpy(Phi_ref_gpu)
                del Phi_ref_gpu
                _free_gpu()
                g_src = make_grid(xp, 80, 4.0)
                Phi_emb = _interp_to_grid(Phi_ref_np, g_src, grid)
                del g_src
                Phi_np = to_numpy(Phi_emb)
                del Phi_emb
                _free_gpu()
                relaxed_static_cpu[key] = Phi_np
                np.savez_compressed(npz_path, Phi=Phi_np)
                print(f"[M13.8] Embedded {rung_name}/{seed_name} ({N}^3, L={L})", flush=True)
            else:
                t_r0 = time.perf_counter()
                Phi0 = make_seed(xp, grid, seed_name)
                Phi_r, inf_r = minimize_static(xp, Phi0, grid, k4=k4, g_w=g_w, tol_grad_rel=5.0e-5, max_lbfgs_steps=1500)
                Phi_np = to_numpy(Phi_r)
                e_tot_v, g_rel_v = float(inf_r["E_tot"]), float(inf_r["grad_norm_rel"])
                del Phi0, Phi_r, inf_r
                _free_gpu()
                relaxed_static_cpu[key] = Phi_np
                np.savez_compressed(npz_path, Phi=Phi_np)
                print(f"[M13.8] Relaxed {rung_name}/{seed_name} ({N}^3, L={L}): E={e_tot_v:.4f} grad={g_rel_v:.2e} ({time.perf_counter()-t_r0:.1f}s)", flush=True)
        Phi_gpu = xp.asarray(relaxed_static_cpu[key])
        inf_gpu = static_energy_and_grad(xp, Phi_gpu, grid, k4=k4, g_w=g_w)
        return Phi_gpu, inf_gpu

    def _save_partial(tag: str, obj: Any) -> None:
        p = out_path.parent / f"partial_{tag}.json"
        p.write_text(json.dumps(obj, indent=1, allow_nan=False), encoding="utf-8")
        print(f"[M13.8] Saved partial {p.name} ({time.perf_counter()-t_all:.1f}s elapsed)", flush=True)

    # Directional FD gradient check on a normalized perturbed B=1 field (per § 1, avoiding zero-gradient minimum)
    r1_n_fd, r1_l_fd = row1_static_rungs["R1"]
    g_r1 = make_grid(xp, r1_n_fd, r1_l_fd)
    Phi_b1_r1, _ = get_relaxed("R1_p2" if pass2_row1 else "R1", "B1", r1_n_fd, r1_l_fd)
    rng = np.random.default_rng(13801)
    d_pert = proj_tangent(xp, Phi_b1_r1, xp.asarray(rng.standard_normal(Phi_b1_r1.shape)))
    d_pert = d_pert / xp.maximum(xp.max(xp.abs(d_pert)), 1e-30)
    Phi_pert = normalize_phi(xp, Phi_b1_r1 + 0.05 * d_pert)
    info_pert = static_energy_and_grad(xp, Phi_pert, g_r1)
    eta_t = proj_tangent(xp, Phi_pert, xp.asarray(rng.standard_normal(Phi_pert.shape)))
    eta_t = eta_t / xp.sqrt(xp.sum(eta_t * eta_t) * g_r1["dV"])
    eps = 1e-6
    dE_ana = float(xp.sum(info_pert["grad_phys"] * eta_t) * g_r1["dV"])
    Ep = static_energy_and_grad(xp, normalize_phi(xp, Phi_pert + eps * eta_t), g_r1)["E_tot"]
    Em = static_energy_and_grad(xp, normalize_phi(xp, Phi_pert - eps * eta_t), g_r1)["E_tot"]
    fd_err = abs(((Ep - Em) / (2.0 * eps)) - dE_ana) / max(abs(dE_ana), 1e-30)
    del g_r1, Phi_b1_r1, d_pert, Phi_pert, info_pert, eta_t
    _free_gpu()
    print(f"[M13.8] Perturbed R1 B=1 FD gradient check: {fd_err:.2e}", flush=True)

    if row_group in ("all", "row1"):
        r1_static = {}
        for rung in ("R1", "R2"):
            N, L = row1_static_rungs[rung]
            grid = make_grid(xp, N, L)
            Phi_b1, info_b1 = get_relaxed(f"{rung}_p2" if pass2_row1 else rung, "B1", N, L)
            b1_rec, _ = pack_static_state(xp, Phi_b1, info_b1, grid)
            del info_b1
            _free_gpu()
            rung_out: dict[str, Any] = {"B1_ref": b1_rec}
            d_list = [0.60, 0.80, 1.00, 1.20]
            Phi_d1_z_np = None
            for axis in ("z", "diag"):
                fwd_pts = []
                Phi_c = None
                for d_val in d_list:
                    Phi_seed = split_pullback_seed(xp, Phi_b1, grid, axis, d_val) if Phi_c is None else Phi_c
                    Phi_c, dg = minimize_augmented_lagrange_split(xp, Phi_seed, grid, axis, d_val, target_b_half=0.5)
                    Phi_c_np = to_numpy(Phi_c)
                    fwd_pts.append((Phi_c_np, dg))
                    if axis == "z" and abs(d_val - 1.00) < 1e-6:
                        Phi_d1_z_np = Phi_c_np.copy()
                    print(f"[M13.8] Row1 {rung} split_{axis} d={d_val:.2f} fwd: E={dg['E_phys']:.4f} occ={dg['lobe_occupancy']:.3f}", flush=True)
                    _free_gpu()
                bwd_E = {}
                Phi_b = xp.asarray(fwd_pts[-1][0])
                for d_val in reversed(d_list):
                    Phi_b, dg_b = minimize_augmented_lagrange_split(xp, Phi_b, grid, axis, d_val, target_b_half=0.5)
                    bwd_E[d_val] = dg_b["E_phys"]
                    _free_gpu()
                del Phi_b, Phi_c
                _free_gpu()
                ladder = []
                for _, dg in fwd_pts:
                    ladder.append({
                        "d": dg["d"],
                        "E_fwd": dg["E_phys"],
                        "E_bwd": bwd_E[dg["d"]],
                        "m_plus": dg["m_plus"],
                        "m_minus": dg["m_minus"],
                        "centroid_err": dg["centroid_err"],
                        "lobe_occupancy": dg["lobe_occupancy"],
                        "min_phi0_cut": dg["min_phi0_cut"],
                        "cap_status": dg["cap_status"],
                        "deg": dg["deg"],
                        "deg_ambiguous_count": dg["deg_ambiguous_count"],
                    })
                rung_out[f"split_{axis}"] = ladder
            del Phi_b1
            _free_gpu()

            Phi_rel_init = apply_d1_release_perturbation(xp, xp.asarray(Phi_d1_z_np), grid, "z", eps=0.02, sigma_k=0.45)
            Phi_snap, info_snap = minimize_static(xp, Phi_rel_init, grid, tol_grad_rel=5.0e-5)
            snap_rec, _ = pack_static_state(xp, Phi_snap, info_snap, grid)
            rung_out["snapback_d1"] = snap_rec
            del Phi_rel_init, Phi_snap, info_snap
            _free_gpu()

            Phi_b2_sep = make_seed(xp, grid, "seed_sep11_d16")
            Phi_b2_ctrl, dg_ctrl = minimize_augmented_lagrange_split(xp, Phi_b2_sep, grid, "z", 1.60, target_b_half=1.0)
            deg_L, deg_R, amb_lr = vacuum_cap_half_degrees(to_numpy(Phi_b2_ctrl), to_numpy(grid["Z"]))
            rung_out["B2_split_ctrl"] = {
                "E_sep": dg_ctrl["E_phys"],
                "min_phi0_cut": dg_ctrl["min_phi0_cut"],
                "cap_status": dg_ctrl["cap_status"],
                "half_deg_L": deg_L,
                "half_deg_R": deg_R,
                "deg_ambiguous_count": int(amb_lr),
            }
            r1_static[rung] = rung_out
            del Phi_b2_sep, Phi_b2_ctrl, grid
            _free_gpu()
            print(f"[M13.8] Row1 static {rung} complete", flush=True)

        r1_dyn = {}
        for rung_d, arms in [
            ("R1_dyn", [("S1_sub_z", 12.0, 0.25, K4_P282, GW_P282, False),
                        ("S1_sub_diag", 12.0, 0.25, K4_P282, GW_P282, False),
                        ("S1_sup_z", 12.0, 0.25, K4_P282, GW_P282, True),
                        ("S1_C0", 6.0, 0.05, 0.0, 0.0, False)]),
            ("R2_dyn", [("S1_sub_z", 12.0, 0.25, K4_P282, GW_P282, False),
                        ("S1_sup_z", 12.0, 0.25, K4_P282, GW_P282, True),
                        ("S1_C0", 6.0, 0.05, 0.0, 0.0, False)]),
            ("R3_dyn", [("S1_sup_z", 12.0, 0.25, K4_P282, GW_P282, True)]),
        ]:
            Nd, Ld = dyn_rungs[rung_d]
            gd = make_grid(xp, Nd, Ld)
            Phi_b1_d, info_b1_d = get_relaxed(rung_d, "B1", Nd, Ld)
            e_ref_d = float(info_b1_d["E_tot"])
            del info_b1_d
            _free_gpu()
            for arm_n, te, dr, k4v, gwv, scuts in arms:
                t_a0 = time.perf_counter()
                r1_dyn[f"{rung_d}_{arm_n}"] = run_dynamical_arm(
                    xp, Phi_b1_d, gd, arm_n, expected_b=1, t_end=te, dt_rec=dr,
                    r_ref=R1_REF, k4=k4v, g_w=gwv, E_static_ref=e_ref_d,
                    cfl=row1_cfl, late_only_fcore=(gwv != 0.0), with_split_cuts=scuts,
                )
                _free_gpu()
                print(f"[M13.8] Row1 dyn {rung_d}_{arm_n} done ({time.perf_counter()-t_a0:.1f}s)", flush=True)
            del Phi_b1_d, gd
            _free_gpu()
        results["row1"] = {"fd_grad_rel_err": fd_err, "static": r1_static, "dynamical": r1_dyn}
        _save_partial("row1", results["row1"])

    if row_group in ("all", "rows13_14"):
        c3d = {}
        for rung in ("R1", "R2"):
            N, L = static_rungs[rung]
            grid = make_grid(xp, N, L)
            Phi_b1, info_b1 = get_relaxed(rung, "B1", N, L)
            _, b3d = pack_static_state(xp, Phi_b1, info_b1, grid, compute_baryon_3d=True)
            c3d[rung] = b3d
            del Phi_b1, info_b1, grid
            _free_gpu()
            print(f"[M13.8] Rows13_14 3D {rung}: {b3d}", flush=True)
        results["rows13_14_crosscheck_3d"] = c3d
        _save_partial("rows13_14_3d", c3d)

    if row_group in ("all", "row16"):
        r16_static: dict[str, Any] = {}
        for rung in ("R1", "R2", "R3"):
            N, L = static_rungs[rung]
            grid = make_grid(xp, N, L)
            Phi_b1, info_b1 = get_relaxed(rung, "B1", N, L)
            rec_b1, _ = pack_static_state(xp, Phi_b1, info_b1, grid, need_inertia=True)
            del Phi_b1, info_b1
            _free_gpu()
            Phi_b2t, info_b2t = get_relaxed(rung, "seed_torus", N, L)
            rec_b2t, _ = pack_static_state(xp, Phi_b2t, info_b2t, grid, need_inertia=True)
            del Phi_b2t, info_b2t
            _free_gpu()
            Phi_b2s, info_b2s = get_relaxed(rung, "seed_sep11", N, L)
            rec_b2s, _ = pack_static_state(xp, Phi_b2s, info_b2s, grid, need_inertia=True)
            del Phi_b2s, info_b2s
            _free_gpu()
            r16_static[rung] = {"B1": rec_b1, "B2_seed_torus": rec_b2t, "B2_seed_sep11": rec_b2s}
            if rung == "R3":
                Phi_sep20 = make_seed(xp, grid, "seed_sep11_d20")
                _, dg_sep20 = minimize_augmented_lagrange_split(xp, Phi_sep20, grid, "z", 2.00, target_b_half=1.0)
                r16_static["R3"]["B2_sep_ref_E"] = dg_sep20["E_phys"]
                del Phi_sep20
            del grid
            _free_gpu()
            print(f"[M13.8] Row16 static {rung} complete", flush=True)

        # Exposing static Set A unbound control (k4=0, m_V=sqrt(3), g_w=15, m_pi=1.0 on native L=6.0 box)
        g_seta = make_grid(xp, 80, 6.0, m_v=math.sqrt(3.0))
        Xsa, Ysa, Zsa = g_seta["X"], g_seta["Y"], g_seta["Z"]
        Rsa = xp.sqrt(Xsa * Xsa + Ysa * Ysa + Zsa * Zsa)
        rnsa = xp.maximum(Rsa, 1e-12)
        F1sa = math.pi * xp.exp(-((Rsa / 0.55) ** 1.2))
        Phi_sa1_0 = xp.stack([xp.cos(F1sa), xp.sin(F1sa) * Xsa / rnsa, xp.sin(F1sa) * Ysa / rnsa, xp.sin(F1sa) * Zsa / rnsa], axis=0)
        _, info_sa1 = minimize_static(xp, Phi_sa1_0, g_seta, m_pi=1.0, k4=0.0, g_w=15.0, tol_grad_rel=1e-4, cfl_an=0.05, max_step_angle=0.03, max_an_steps=1200, max_lbfgs_steps=800)
        ct_sa = Zsa / rnsa
        rho2_sa = xp.maximum(Xsa * Xsa + Ysa * Ysa, 1e-24)
        st2_sa = (Xsa * Xsa + Ysa * Ysa) / (rnsa * rnsa)
        den_sa = 1.0 + ct_sa * ct_sa
        nrho_sa = (2.0 * st2_sa) / den_sa
        F2sa = math.pi * xp.exp(-((Rsa / 0.85) ** 1.2))
        Phi_sa2_0 = normalize_phi(xp, xp.stack([xp.cos(F2sa), xp.sin(F2sa) * nrho_sa * (Xsa * Xsa - Ysa * Ysa) / rho2_sa, xp.sin(F2sa) * nrho_sa * (2.0 * Xsa * Ysa) / rho2_sa, xp.sin(F2sa) * (2.0 * ct_sa) / den_sa], axis=0))
        _, info_sa2 = minimize_static(xp, Phi_sa2_0, g_seta, m_pi=1.0, k4=0.0, g_w=15.0, tol_grad_rel=1e-4, cfl_an=0.04, max_step_angle=0.025, max_an_steps=1500, max_lbfgs_steps=1000)
        r16_static["setA_unbound_ctrl"] = {"E1": float(info_sa1["E_tot"]), "E2": float(info_sa2["E_tot"])}
        del g_seta, info_sa1, info_sa2, Phi_sa1_0, Phi_sa2_0
        _free_gpu()
        print(f"[M13.8] Row16 SetA ctrl: {r16_static['setA_unbound_ctrl']}", flush=True)

        r16_dyn: dict[str, Any] = {}
        for rung_d, arms in [
            ("R1_dyn", [("D2_A0", 12.0, 0.25, K4_P282, GW_P282, True, False),
                        ("D2_A3", 12.0, 0.25, K4_P282, GW_P282, True, False),
                        ("D2_C0", 6.0, 0.05, 0.0, 0.0, False, False),
                        ("D2_C1", 6.0, 0.05, K4_P282, 0.0, False, True)]),
            ("R2_dyn", [("D2_A0", 12.0, 0.25, K4_P282, GW_P282, True, False),
                        ("D2_A3", 12.0, 0.25, K4_P282, GW_P282, True, False),
                        ("D2_C0", 6.0, 0.05, 0.0, 0.0, False, False),
                        ("D2_C1", 6.0, 0.05, K4_P282, 0.0, False, True)]),
            ("R3_dyn", [("D2_A3", 12.0, 0.25, K4_P282, GW_P282, True, False)]),
        ]:
            Nd, Ld = dyn_rungs[rung_d]
            gd = make_grid(xp, Nd, Ld)
            Phi_b2_d, info_b2_d = get_relaxed(rung_d, "seed_torus", Nd, Ld)
            e_ref_d = float(info_b2_d["E_tot"])
            del info_b2_d
            _free_gpu()
            for arm_n, te, dr, k4v, gwv, wq, is_c1 in arms:
                t_a0 = time.perf_counter()
                r16_dyn[f"{rung_d}_{arm_n}"] = run_dynamical_arm(
                    xp, Phi_b2_d, gd, arm_n, expected_b=2, t_end=te, dt_rec=dr,
                    r_ref=R2_REF, k4=k4v, g_w=gwv, E_static_ref=e_ref_d,
                    check_radius_band=(gwv != 0.0), with_quadrupole=wq, is_zero_omega_ctrl=is_c1,
                )
                _free_gpu()
                print(f"[M13.8] Row16 dyn {rung_d}_{arm_n} done ({time.perf_counter()-t_a0:.1f}s)", flush=True)
            if rung_d == "R2_dyn":
                s_dt = run_dynamical_arm(
                    xp, Phi_b2_d, gd, "D2_A3", expected_b=2, t_end=2.0, dt_rec=0.5,
                    r_ref=R2_REF, k4=K4_P282, g_w=GW_P282, E_static_ref=e_ref_d,
                    cfl=CFL_DEFAULT, gamma_max=0.0,
                )["series"]
                _free_gpu()
                s_dt2 = run_dynamical_arm(
                    xp, Phi_b2_d, gd, "D2_A3", expected_b=2, t_end=2.0, dt_rec=0.5,
                    r_ref=R2_REF, k4=K4_P282, g_w=GW_P282, E_static_ref=e_ref_d,
                    cfl=0.5 * CFL_DEFAULT, gamma_max=0.0,
                )["series"]
                _free_gpu()
                r16_dyn["R2_dyn_D2_A3_dt2"] = {"series_dt": s_dt, "series_dt2": s_dt2}
                print("[M13.8] Row16 R2_dyn_D2_A3_dt2 done", flush=True)
            del Phi_b2_d, gd
            _free_gpu()
        results["row16"] = {"static": r16_static, "dynamical": r16_dyn}
        _save_partial("row16", results["row16"])

    if row_group in ("all", "row17"):
        r17_static: dict[str, Any] = {}
        for rung in ("R1", "R2", "R3"):
            N, L = static_rungs[rung]
            grid = make_grid(xp, N, L)
            r17_static[rung] = {}
            for key, sname in [("B3", "R3"), ("B3_seed_asym", "R3_asym"), ("B4", "R4"), ("B4_seed_asym", "R4_asym")]:
                Ph, inf = get_relaxed(rung, sname, N, L)
                r17_static[rung][key], _ = pack_static_state(xp, Ph, inf, grid)
                del Ph, inf
                _free_gpu()
            del grid
            _free_gpu()
            print(f"[M13.8] Row17 static {rung} complete", flush=True)
        r17_dyn: dict[str, Any] = {}
        for rung_d in ("R1_dyn", "R2_dyn"):
            Nd, Ld = dyn_rungs[rung_d]
            gd = make_grid(xp, Nd, Ld)
            Phi_b4_d, info_b4_d = get_relaxed(rung_d, "R4", Nd, Ld)
            e_ref_d = float(info_b4_d["E_tot"])
            del info_b4_d
            _free_gpu()
            t_a0 = time.perf_counter()
            r17_dyn[f"{rung_d}_D4_A3"] = run_dynamical_arm(
                xp, Phi_b4_d, gd, "D4_A3", expected_b=4, t_end=8.0, dt_rec=0.25,
                r_ref=R4_REF, k4=K4_P282, g_w=GW_P282, E_static_ref=e_ref_d,
                check_radius_band=True,
            )
            _free_gpu()
            print(f"[M13.8] Row17 dyn {rung_d}_D4_A3 done ({time.perf_counter()-t_a0:.1f}s)", flush=True)
            t_a0 = time.perf_counter()
            r17_dyn[f"{rung_d}_D4_C0"] = run_dynamical_arm(
                xp, Phi_b4_d, gd, "D4_C0", expected_b=4, t_end=5.0, dt_rec=0.05,
                r_ref=R4_REF, k4=0.0, g_w=0.0, E_static_ref=e_ref_d,
            )
            _free_gpu()
            print(f"[M13.8] Row17 dyn {rung_d}_D4_C0 done ({time.perf_counter()-t_a0:.1f}s)", flush=True)
            del Phi_b4_d, gd
            _free_gpu()
        results["row17"] = {"static": r17_static, "dynamical": r17_dyn}
        _save_partial("row17", results["row17"])

    results["total_wall_s"] = time.perf_counter() - t_all
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=1, allow_nan=False), encoding="utf-8")
    return results


def main() -> int:
    ap = argparse.ArgumentParser(description="M13.8 Primary 3D Solver (CuPy GPU + NumPy).")
    ap.add_argument("--mode", choices=("unit_test", "production"), default="unit_test")
    ap.add_argument("--backend", choices=("auto", "cupy", "numpy"), default="auto")
    ap.add_argument("--row-group", choices=("all", "row1", "rows13_14", "row16", "row17"), default="all")
    ap.add_argument("--pass2-row1", action="store_true", help="Apply Row 1's single § 5 discretization refinement (R1=100^3, R2=128^3, CFL=0.10).")
    ap.add_argument(
        "--allow-registered-runs",
        action="store_true",
        help="Required safety interlock for registered M13.8 production runs (post-PR-#851 merge ONLY).",
    )
    ap.add_argument("--out", type=Path, default=Path("m13_8_primary_3d.json"))
    args = ap.parse_args()

    if args.mode == "unit_test":
        res = run_unit_tests(backend=args.backend)
        print(json.dumps(res, indent=2, allow_nan=False))
        return 0 if res["passed"] else 1

    if not args.allow_registered_runs:
        print(
            "[ABORT] Registered M13.8 production runs require --allow-registered-runs "
            "(strictly forbidden prior to PR #851 merge).",
            file=sys.stderr,
        )
        return 2

    run_production_suite(args.out, backend=args.backend, row_group=args.row_group, pass2_row1=args.pass2_row1)
    print(f"[DONE] Wrote M13.8 primary production output to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
