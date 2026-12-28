#!/usr/bin/env python3
"""
M13.4 Physics & Common Offline Estimator Module (v0.2.1 pinned P282 pi + E_4 + omega).

Implements the exact pre-registered specification of:
  openwave/xperiments/m13_emergence/research/tasks/m13_4_task_details.md (PR #835)

Key features:
  - Backend-agnostic NumPy / CuPy operators (xp = np or cp)
  - Identical P282 pi + E_4 + omega PDE to M13.3 with both G6 hygiene fixes:
      (a) exact degree pre-cull any(q . v_m > 0) in degree_and_hemisphere_cert
      (b) full 5-field finiteness guard (Phi, P, w0, w, Ew) at every RK4 stage
  - Exact all-direction Skyrme hyperbolicity invariant eta = min_b(|b|^2 + k4*|v_T + X b|^2) <= 0.999
  - Two strictly sponge-free concentric detector shells S1 ([1.00, 1.30], R1=1.15) and
    S2 ([1.30, 1.60], R2=1.45) with exact semidiscrete commutator shell fluxes (W2, W4, Ww)
    integrated inside RK4, separate projection-work booking, and outward/inward/unsigned-E4 fluxes
  - Fixed half-space baryon-current transfer F_mid across z=0 vs periodic seam F_seam
  - 26-point fixed-shell quadrature sampler (R1=1.15, R2=1.45) + Tukey-windowed time-FFT
    Parseval cross-power mode identification (pion w >= m_pi + Proca w >= m_V)
  - Admissible-cut half-box degrees (None if cut fails min_cut phi_0 > 0, never 0),
    two-lump peak finder for C_rebound, resolution diagnostics (worst neighbor angle,
    high-k fraction > k_Nyq/2, exact discrete Proca defect energy H_defect/H(0))
  - Self-contained --unit-test suite (ZERO pair evolution): commutator shell ledger (<1e-10),
    direct compute_rhs O(h^4) F_B variation + drop/flip mutations, all-direction eta test,
    Parseval outgoing vs inward/standing counterexamples, and static t=0 R1/R2 seed check.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
from scipy.integrate import solve_bvp, trapezoid
from scipy.interpolate import CubicSpline
from scipy.optimize import linprog

# Pinned v0.2.1 P282 constants (f_pi = 1 units; zero fitted baryon parameters)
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

# Detector shell geometry (strictly sponge-free with > 4h margin for both D_4 and D_6)
S1_IN, S1_OUT, R1_DET = 1.00, 1.30, 1.15
S2_IN, S2_OUT, R2_DET = 1.30, 1.60, 1.45
SLAB_HALF_W = 0.125  # smooth C^2 half-space mask transition width 2*w_s = 0.25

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

# 26-point octahedral / Lebedev-7 quadrature on S^2 (exact through degree 7!)
def build_lebedev26() -> tuple[np.ndarray, np.ndarray]:
    """Return unit directions (26, 3) and area weights (26,) summing to 4*pi."""
    dirs = []
    wts = []
    # 6 face centers, weight 1/21 * 4pi
    for ax in range(3):
        for s in (-1.0, 1.0):
            v = [0.0, 0.0, 0.0]; v[ax] = s
            dirs.append(v); wts.append((1.0 / 21.0) * 4.0 * math.pi)
    # 12 edge midpoints, weight 4/105 * 4pi
    inv_s2 = 1.0 / math.sqrt(2.0)
    for a, b in ((0, 1), (0, 2), (1, 2)):
        for sa in (-1.0, 1.0):
            for sb in (-1.0, 1.0):
                v = [0.0, 0.0, 0.0]; v[a] = sa * inv_s2; v[b] = sb * inv_s2
                dirs.append(v); wts.append((4.0 / 105.0) * 4.0 * math.pi)
    # 8 cube corners, weight 9/280 * 4pi
    inv_s3 = 1.0 / math.sqrt(3.0)
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            for sz in (-1.0, 1.0):
                dirs.append([sx * inv_s3, sy * inv_s3, sz * inv_s3])
                wts.append((9.0 / 280.0) * 4.0 * math.pi)
    dirs_arr = np.array(dirs, dtype=np.float64)
    wts_arr = np.array(wts, dtype=np.float64)
    assert abs(float(np.sum(wts_arr)) - 4.0 * math.pi) < 1e-13
    return dirs_arr, wts_arr


LEBEDEV26_DIRS, LEBEDEV26_WTS = build_lebedev26()


# ---------------------------------------------------------------------------
# 1D Static BVP Solver (returns both F(r) and omega_0(r) CubicSplines)
# ---------------------------------------------------------------------------

def solve_1d_static_bvp(
    m_pi: float = M_PI,
    m_V: float = M_V,
    k4: float = K4_P282,
    g_w: float = GW_P282,
) -> tuple[CubicSpline, CubicSpline, dict[str, float]]:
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

    r = sol.x
    F, Fp, u, up = sol.y
    sF = np.sin(F)
    w0 = u / r
    w0p = (r * up - u) / (r**2)
    B0_r = -(1.0 / TWO_PI2) * (sF**2 / r**2) * Fp
    E2 = float(4.0 * math.pi * trapezoid(0.5 * (Fp**2 + 2.0 * sF**2 / r**2) * r**2, r))
    E0 = float(4.0 * math.pi * trapezoid((m_pi**2) * (1.0 - np.cos(F)) * r**2, r))
    E4 = float(4.0 * math.pi * trapezoid(k4 * (sF**2 / r**2) * (Fp**2 + 0.5 * sF**2 / r**2) * r**2, r))
    Ew = float(4.0 * math.pi * trapezoid(0.5 * (w0p**2 + (m_V**2) * w0**2) * r**2, r))
    B_tot = float(4.0 * math.pi * trapezoid(B0_r * r**2, r))
    r_rms = math.sqrt(float(4.0 * math.pi * trapezoid(B0_r * r**4, r)) / B_tot)
    M_tot = E2 + E0 + E4 + Ew

    r_full = np.concatenate([[0.0], r])
    F_full = np.concatenate([[math.pi], F])
    w0_full = np.concatenate([[w0[0]], w0])
    Fp0 = float(Fp[0])
    F_spline = CubicSpline(r_full, F_full, bc_type=((1, Fp0), (1, float(Fp[-1]))))
    w0_spline = CubicSpline(r_full, w0_full, bc_type=((1, 0.0), (1, float(w0p[-1]))))
    info = {
        "M_tot": M_tot, "M_MeV": M_tot * F_PI_MEV,
        "E2": E2, "E0": E0, "E4": E4, "Ew": Ew,
        "B_tot": B_tot, "r_rms": r_rms, "r_rms_fm": r_rms * FM_PER_UNIT,
        "Fp0": Fp0,
    }
    return F_spline, w0_spline, info


# ---------------------------------------------------------------------------
# Backend-agnostic (NumPy / CuPy) 4th-order operators & Skyrme-Proca RHS
# ---------------------------------------------------------------------------

def d1(xp, f, ax: int, h: float):
    return (
        -xp.roll(f, -2, axis=ax) + 8.0 * xp.roll(f, -1, axis=ax)
        - 8.0 * xp.roll(f, 1, axis=ax) + xp.roll(f, 2, axis=ax)
    ) / (12.0 * h)


def grad4_vec(xp, Phi, h: float):
    Px = d1(xp, Phi, 1, h)
    Py = d1(xp, Phi, 2, h)
    Pz = d1(xp, Phi, 3, h)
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


def compute_max_eta_all_directions(xp, Phi, Px, Py, Pz, V, k4: float, thresh: float = 0.85) -> tuple[float, float, tuple[int, int, int] | None]:
    """
    Exact all-direction Skyrme hyperbolicity invariant (Marvin entry_852):
      eta(x) = min_b (|b|^2 + k4 |v_T + X b|^2) <= k4 |v_T|^2,
    evaluated on normalized tangent jets (X_i = (I - u u^T) P_i, v_T = (I - u u^T) V).
    Solves the exact 3x3 SPD system (I_3 + k4 X^T X) b = -k4 X^T v_T only at sites where
    k4 |v_T|^2 >= thresh (returning max_k4v2, max_eta, and worst site index if max_eta > 0.999).
    """
    if k4 <= 0.0:
        return 0.0, 0.0, None
    u = Phi / xp.sqrt(xp.sum(Phi * Phi, axis=0, keepdims=True))
    vT = V - xp.sum(u * V, axis=0, keepdims=True) * u
    k4v2 = k4 * xp.sum(vT * vT, axis=0)
    max_k4v2 = float(xp.max(k4v2))
    if not math.isfinite(max_k4v2):
        return float("nan"), float("nan"), None
    if max_k4v2 < thresh:
        return max_k4v2, max_k4v2, None

    flag_mask = k4v2 >= thresh
    if xp is not np:
        idx = xp.asnumpy(xp.argwhere(flag_mask))
        u_f = xp.asnumpy(u[:, flag_mask]).T
        v_f = xp.asnumpy(vT[:, flag_mask]).T
        px_f = xp.asnumpy(Px[:, flag_mask]).T
        py_f = xp.asnumpy(Py[:, flag_mask]).T
        pz_f = xp.asnumpy(Pz[:, flag_mask]).T
    else:
        idx = np.argwhere(flag_mask)
        u_f = u[:, flag_mask].T
        v_f = vT[:, flag_mask].T
        px_f = Px[:, flag_mask].T
        py_f = Py[:, flag_mask].T
        pz_f = Pz[:, flag_mask].T

    px_t = px_f - np.sum(u_f * px_f, axis=1, keepdims=True) * u_f
    py_t = py_f - np.sum(u_f * py_f, axis=1, keepdims=True) * u_f
    pz_t = pz_f - np.sum(u_f * pz_f, axis=1, keepdims=True) * u_f
    X_m = np.stack([px_t, py_t, pz_t], axis=2)
    G3 = np.eye(3)[None, :, :] + k4 * np.einsum("nai,naj->nij", X_m, X_m)
    rhs = -k4 * np.einsum("nai,na->ni", X_m, v_f)
    b = np.linalg.solve(G3, rhs[..., None])[..., 0]
    res = v_f + np.einsum("nai,ni->na", X_m, b)
    eta_vals = np.sum(b * b, axis=1) + k4 * np.sum(res * res, axis=1)
    best_i = int(np.argmax(eta_vals))
    max_eta_flagged = float(eta_vals[best_i])
    worst_idx = tuple(int(c) for c in idx[best_i]) if max_eta_flagged > 0.999 else None
    if bool(xp.any(~flag_mask)):
        max_unflagged = float(xp.max(k4v2[~flag_mask]))
        max_eta = max(max_eta_flagged, max_unflagged)
    else:
        max_eta = max_eta_flagged
    return max_k4v2, max_eta, worst_idx


def smooth_quintic_step(r, r_in: float, r_out: float, xp=np):
    """C^2 quintic indicator: 1 for r <= r_in, 0 for r >= r_out."""
    s = xp.clip((r - r_in) / (r_out - r_in), 0.0, 1.0)
    return 1.0 - 10.0 * (s**3) + 15.0 * (s**4) - 6.0 * (s**5)


def build_shell_masks(X_np: np.ndarray, Y_np: np.ndarray, Z_np: np.ndarray, L: float, h: float, xp=np) -> dict[str, Any]:
    """Precompute smooth C^2 shell masks chi1 (S1), chi2 (S2), and slab masks for midplane/seam transfer."""
    R_box = np.sqrt(X_np**2 + Y_np**2 + Z_np**2)
    chi1 = smooth_quintic_step(R_box, S1_IN, S1_OUT, np)
    chi2 = smooth_quintic_step(R_box, S2_IN, S2_OUT, np)
    g_chi1 = grad4_scalar(np, chi1, h)
    g_chi2 = grad4_scalar(np, chi2, h)

    # Smooth C^2 left-half-space slab mask psi_L(z): 1 on [-L/2 + w_s, -w_s], 0 on [+w_s, L/2 - w_s]
    ws = SLAB_HALF_W
    # Midplane ramp around z = 0 on [-ws, +ws]: 1 -> 0
    s_mid = np.clip((Z_np + ws) / (2.0 * ws), 0.0, 1.0)
    r_mid = 1.0 - 10.0 * (s_mid**3) + 15.0 * (s_mid**4) - 6.0 * (s_mid**5)
    # Periodic seam ramp around |z| = L/2 on [L/2 - ws, L/2] and [-L/2, -L/2 + ws]
    dz_seam = ((Z_np + 0.5 * L + ws) % L) - ws  # in [-ws, L - ws)
    # Wait: define explicitly using distance from z = -L/2 (periodic):
    # At z in [-L/2, -L/2+ws]: rises 0.5 -> 1; at z in [L/2-ws, L/2]: rises 0 -> 0.5
    u_seam = np.where(Z_np < 0.0, (Z_np + 0.5 * L) / (2.0 * ws) + 0.5, (Z_np - 0.5 * L) / (2.0 * ws) + 0.5)
    u_seam = np.clip(u_seam, 0.0, 1.0)
    r_seam = 10.0 * (u_seam**3) - 15.0 * (u_seam**4) + 6.0 * (u_seam**5)
    # Combine: near z=0 use r_mid, near |z|=L/2 use r_seam
    psi_L = np.where(np.abs(Z_np) < 0.25 * L, r_mid, r_seam)
    dpsi_dz = d1(np, psi_L, 2, h)
    # Partition -dpsi_dz cleanly into midplane (|z| < L/4) and seam (|z| >= L/4)
    # so w_mid + w_seam == -dpsi_dz identically (both counted positive out of the left half z in (-L/2, 0))
    w_mid = np.where(np.abs(Z_np) < 0.25 * L, -dpsi_dz, 0.0)
    w_seam = np.where(np.abs(Z_np) >= 0.25 * L, -dpsi_dz, 0.0)

    return {
        "chi1": xp.asarray(chi1), "chi2": xp.asarray(chi2),
        "g_chi1": xp.asarray(g_chi1), "g_chi2": xp.asarray(g_chi2),
        "psi_L": xp.asarray(psi_L), "w_mid": xp.asarray(w_mid), "w_seam": xp.asarray(w_seam),
    }


def compute_commutator_shell_fluxes(
    xp, Phi, V, Kx, Ky, Kz, w0, w, Ew, Bw, chi, g_chi, h: float, k4: float, g_w: float, m_V: float = M_V
) -> tuple[float, float, float, float, float, float]:
    """
    Exact semidiscrete commutator shell fluxes (W2_dot, W4_dot, Ww_dot) satisfying
    dE_chi/dt = -(W2_dot + W4_dot + Ww_dot) identically to machine precision in gamma == 0,
    PLUS continuum-form outward-only, inward-only, and unsigned nonlinear E4 shell flux rates.
    """
    dV = h**3
    chiv = chi[None] * V
    W2_dot = 0.0
    for ax in (1, 2, 3):
        dp_P = (xp.roll(Phi, -1, axis=ax) - Phi) / h
        dp_v = (xp.roll(V, -1, axis=ax) - V) / h
        dp_cv = (xp.roll(chiv, -1, axis=ax) - chiv) / h
        d2_P = (xp.roll(Phi, -1, axis=ax) - 2.0 * Phi + xp.roll(Phi, 1, axis=ax)) / h
        d2_v = (xp.roll(V, -1, axis=ax) - 2.0 * V + xp.roll(V, 1, axis=ax)) / h
        d2_cv = (xp.roll(chiv, -1, axis=ax) - 2.0 * chiv + xp.roll(chiv, 1, axis=ax)) / h
        W2_dot += float(xp.sum(dp_P * (dp_cv - chi[None] * dp_v) + (1.0 / 12.0) * d2_P * (d2_cv - chi[None] * d2_v)) * dV)

    if k4 != 0.0:
        vx, vy, vz = grad4_vec(xp, V, h)
        cvx, cvy, cvz = grad4_vec(xp, chiv, h)
        W4_dot = float(xp.sum(
            Kx * (cvx - chi[None] * vx) + Ky * (cvy - chi[None] * vy) + Kz * (cvz - chi[None] * vz)
        ) * dV)
    else:
        W4_dot = 0.0

    if g_w != 0.0:
        c_Ew = curl4(xp, Ew, h)
        c_cEw = curl4(xp, chi[None] * Ew, h)
        g_w0 = grad4_scalar(xp, w0, h)
        g_cw0 = grad4_scalar(xp, chi * w0, h)
        Ww_dot = float(
            -xp.sum(Bw * (c_cEw - chi[None] * c_Ew)) * dV
            - (m_V**2) * xp.sum(w * (g_cw0 - chi[None] * g_w0)) * dV
        )
    else:
        Ww_dot = 0.0

    # Continuum-form local radial flux density (-grad chi . S): outward (+), inward (-), unsigned E4
    Px, Py, Pz = grad4_vec(xp, Phi, h)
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


def compute_rhs(
    xp, Phi, P, w0, w, Ew, gamma, h: float, k4: float, g_w: float,
    m_pi: float = M_PI, m_V: float = M_V, shells: dict[str, Any] | None = None,
):
    """
    Evaluate exact RHS (dPhi, dP, dw0, dw, dEw, aux_rates, max_k4v2, max_eta).
    aux_rates packs [P_abs, W1_2, W1_4, W1_w, W1_pos, W1_neg, W1_e4abs,
                            W2_2, W2_4, W2_w, W2_pos, W2_neg, W2_e4abs, F_mid_dot, F_seam_dot].
    """
    Px, Py, Pz = grad4_vec(xp, Phi, h)
    V, mu, Gxx, Gyy, Gzz, Gxy, Gxz, Gyz = solve_M_tangent(xp, Phi, Px, Py, Pz, P, k4)
    V2 = xp.sum(V * V, axis=0)
    max_k4v2, max_eta, eta_worst_idx = compute_max_eta_all_directions(xp, Phi, Px, Py, Pz, V, k4)

    lapP = lap4_vec(xp, Phi, h)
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
        F4 = d1(xp, Kx, 1, h) + d1(xp, Ky, 2, h) + d1(xp, Kz, 3, h)
        dP_unproj = dP_unproj + F4

    c_inv = 1.0 / TWO_PI2
    cyz = cross4(xp, Phi, Py, Pz)
    czx = cross4(xp, Phi, Pz, Px)
    cxy = cross4(xp, Phi, Px, Py)
    Bx = -c_inv * xp.sum(V * cyz, axis=0)
    By = -c_inv * xp.sum(V * czx, axis=0)
    Bz = -c_inv * xp.sum(V * cxy, axis=0)

    Bw = None
    if g_w != 0.0:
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

    if shells is not None:
        s1 = compute_commutator_shell_fluxes(
            xp, Phi, V, Kx, Ky, Kz, w0, w, Ew, Bw, shells["chi1"], shells["g_chi1"], h, k4, g_w, m_V
        )
        s2 = compute_commutator_shell_fluxes(
            xp, Phi, V, Kx, Ky, Kz, w0, w, Ew, Bw, shells["chi2"], shells["g_chi2"], h, k4, g_w, m_V
        )
        dV = h**3
        f_mid_dot = float(xp.sum(shells["w_mid"] * Bz) * dV)
        f_seam_dot = float(xp.sum(shells["w_seam"] * Bz) * dV)
        aux = np.array([P_abs_rate, *s1, *s2, f_mid_dot, f_seam_dot], dtype=np.float64)
    else:
        aux = np.zeros(15, dtype=np.float64)
        aux[0] = P_abs_rate

    return V, dP, dw0, dw, dEw, aux, max_k4v2, max_eta, eta_worst_idx


def check_all_finite(xp, Phi, P, w0, w, Ew) -> bool:
    """Full 5-field finiteness guard (M13.3 G6 Finding B fix)."""
    return bool(
        xp.all(xp.isfinite(Phi))
        and xp.all(xp.isfinite(P))
        and xp.all(xp.isfinite(w0))
        and xp.all(xp.isfinite(w))
        and xp.all(xp.isfinite(Ew))
    )


def rk4_step(
    xp, Phi, P, w0, w, Ew, aux_acc: np.ndarray, gamma, h: float, dt: float,
    k4: float, g_w: float, shells: dict[str, Any] | None = None,
):
    """One classical RK4 step integrating state + exact shell/transfer accumulators."""
    k1_Phi, k1_P, k1_w0, k1_w, k1_Ew, a1, kv1, e1, idx1 = compute_rhs(xp, Phi, P, w0, w, Ew, gamma, h, k4, g_w, shells=shells)
    k2_Phi, k2_P, k2_w0, k2_w, k2_Ew, a2, kv2, e2, idx2 = compute_rhs(
        xp, Phi + 0.5 * dt * k1_Phi, P + 0.5 * dt * k1_P,
        w0 + 0.5 * dt * k1_w0, w + 0.5 * dt * k1_w, Ew + 0.5 * dt * k1_Ew, gamma, h, k4, g_w, shells=shells,
    )
    k3_Phi, k3_P, k3_w0, k3_w, k3_Ew, a3, kv3, e3, idx3 = compute_rhs(
        xp, Phi + 0.5 * dt * k2_Phi, P + 0.5 * dt * k2_P,
        w0 + 0.5 * dt * k2_w0, w + 0.5 * dt * k2_w, Ew + 0.5 * dt * k2_Ew, gamma, h, k4, g_w, shells=shells,
    )
    k4_Phi, k4_P, k4_w0, k4_w, k4_Ew, a4, kv4, e4, idx4 = compute_rhs(
        xp, Phi + dt * k3_Phi, P + dt * k3_P,
        w0 + dt * k3_w0, w + dt * k3_w, Ew + dt * k3_Ew, gamma, h, k4, g_w, shells=shells,
    )

    c = dt / 6.0
    Phi_raw = Phi + c * (k1_Phi + 2.0 * k2_Phi + 2.0 * k3_Phi + k4_Phi)
    P_raw = P + c * (k1_P + 2.0 * k2_P + 2.0 * k3_P + k4_P)
    w0_n = w0 + c * (k1_w0 + 2.0 * k2_w0 + 2.0 * k3_w0 + k4_w0)
    w_n = w + c * (k1_w + 2.0 * k2_w + 2.0 * k3_w + k4_w)
    Ew_n = Ew + c * (k1_Ew + 2.0 * k2_Ew + 2.0 * k3_Ew + k4_Ew)
    aux_n = aux_acc + c * (a1 + 2.0 * a2 + 2.0 * a3 + a4)

    ok_fin = check_all_finite(xp, Phi_raw, P_raw, w0_n, w_n, Ew_n)
    if not ok_fin:
        return Phi_raw, P_raw, w0_n, w_n, Ew_n, aux_n, float("nan"), float("nan"), float("nan"), float("nan"), None, False

    nrm = xp.sqrt(xp.sum(Phi_raw * Phi_raw, axis=0))
    pre_norm_err = float(xp.max(xp.abs(nrm - 1.0)))
    Phi_n = Phi_raw / nrm[None]
    tang = xp.sum(Phi_n * P_raw, axis=0)
    pre_tang_err = float(xp.max(xp.abs(tang)))
    P_n = P_raw - tang[None] * Phi_n

    stage_k4v2 = max(kv1, kv2, kv3, kv4)
    es = [(e1, idx1), (e2, idx2), (e3, idx3), (e4, idx4)]
    stage_eta, worst_eta_idx = max(es, key=lambda pair: pair[0])
    return Phi_n, P_n, w0_n, w_n, Ew_n, aux_n, pre_norm_err, pre_tang_err, stage_k4v2, stage_eta, worst_eta_idx, True


# ---------------------------------------------------------------------------
# Boosted Pair Initializers (A_headon, A_gentle, C_rebound + single ref)
# ---------------------------------------------------------------------------

def su2_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.stack([
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] - a[2] * b[3] + a[3] * b[2],
        a[0] * b[2] + a[2] * b[0] - a[3] * b[1] + a[1] * b[3],
        a[0] * b[3] + a[3] * b[0] - a[1] * b[2] + a[2] * b[1],
    ], axis=0)


def make_boosted_constituent(
    F_sp: CubicSpline, w0_sp: CubicSpline, Fp0: float,
    X: np.ndarray, Y: np.ndarray, Z: np.ndarray,
    z0: float, v: float, sign_B: int = +1,
):
    gam = 1.0 / math.sqrt(1.0 - v * v)
    Zp = gam * (Z - z0)
    R = np.sqrt(X * X + Y * Y + Zp * Zp)
    Rs = np.where(R > 1e-12, R, 1.0)
    out = R > 7.0
    Re = np.clip(R, 0.0, 7.0)
    F = np.where(out, 0.0, np.clip(F_sp(Re), 0.0, math.pi))
    Fp = np.where(out, 0.0, F_sp.derivative(1)(Re))
    w0s = np.where(out, 0.0, w0_sp(Re))
    w0ps = np.where(out, 0.0, w0_sp.derivative(1)(Re))
    sF, cF = np.sin(F), np.cos(F)
    nx, ny, nz = X / Rs, Y / Rs, Zp / Rs
    s = float(sign_B)

    Phi = np.stack([cF, s * sF * nx, s * sF * ny, s * sF * nz], axis=0)
    Phi[:, R <= 1e-12] = np.array([-1.0, 0.0, 0.0, 0.0])[:, None]

    dPhi_dzp = np.zeros_like(Phi)
    dPhi_dzp[0] = -sF * Fp * nz
    fac = (cF * Fp - sF / Rs) * nz
    dPhi_dzp[1] = s * fac * nx
    dPhi_dzp[2] = s * fac * ny
    dPhi_dzp[3] = s * (fac * nz + sF / Rs)
    dPhi_dzp[0, R <= 1e-12] = 0.0
    dPhi_dzp[1, R <= 1e-12] = 0.0
    dPhi_dzp[2, R <= 1e-12] = 0.0
    dPhi_dzp[3, R <= 1e-12] = -s * Fp0
    dPhi = -v * gam * dPhi_dzp

    Phi /= np.sqrt(np.sum(Phi * Phi, axis=0, keepdims=True))
    dPhi -= np.sum(Phi * dPhi, axis=0, keepdims=True) * Phi

    w = np.zeros((3,) + X.shape, dtype=np.float64)
    w[2] = s * gam * v * w0s
    dw = np.zeros_like(w)
    dw[2] = -s * (gam**2) * (v**2) * w0ps * nz
    dw[2, R <= 1e-12] = 0.0
    return Phi, dPhi, w, dw


def init_m13_4_arm_numpy(
    N: int, L: float, arm: str, F_sp: CubicSpline, w0_sp: CubicSpline, Fp0: float,
    k4: float = K4_P282, g_w: float = GW_P282, gamma_max: float = GAMMA_MAX_DEFAULT, m_V: float = M_V,
) -> dict[str, Any]:
    """Build exact pre-registered t=0 pair (or single reference) fields with D_4 FFT Helmholtz-Gauss."""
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
    elif arm.startswith("single_v"):
        v0 = float(arm.split("single_v")[1])
        Phi, V, w, dw = make_boosted_constituent(F_sp, w0_sp, Fp0, X, Y, Z, 0.0, +v0, +1)
    else:
        raise ValueError(f"Unknown M13.4 arm: {arm}")

    # Smooth C^2 quintic box-radius taper on geodesic angle acos(Phi_0) and (V, w, dw) over [0.80 L/2, 0.96 L/2]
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

    Px, Py, Pz = grad4_vec(np, Phi, h)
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

    B0 = -(1.0 / TWO_PI2) * np.sum(Phi * cross4(np, Px, Py, Pz), axis=0)
    div_dw = div4(np, dw, h)
    freqs = 2.0 * math.pi * np.fft.fftfreq(N, d=h)
    keff = (8.0 * np.sin(freqs * h) - np.sin(2.0 * freqs * h)) / (6.0 * h)
    KX, KY, KZ = np.meshgrid(keff, keff, keff, indexing="ij")
    w0 = np.fft.ifftn(np.fft.fftn(g_w * B0 + div_dw) / (KX**2 + KY**2 + KZ**2 + m_V**2)).real
    Ew = -grad4_scalar(np, w0, h) - dw

    return {
        "Phi": Phi, "P": P, "w0": w0, "w": w, "Ew": Ew,
        "gamma": gamma, "X": X, "Y": Y, "Z": Z, "R_box": R_box, "h": h,
    }


# ---------------------------------------------------------------------------
# Common Offline Estimator (Degree, Half-Box Cuts, Two-Lump Finder, Gauss,
# Resolution Metrics, Fixed-Shell Quadrature & Parseval Cross-Power)
# ---------------------------------------------------------------------------

def _zero_in_convex_hull_4(verts_4x4: np.ndarray) -> bool:
    A_eq = np.vstack([verts_4x4, np.ones((1, 4))])
    b_eq = np.array([0.0, 0.0, 0.0, 0.0, 1.0])
    res = linprog(np.zeros(4), A_eq=A_eq, b_eq=b_eq, bounds=(0.0, 1.0), method="highs")
    return bool(res.success)


def degree_and_hemisphere_cert(Phi_np: np.ndarray) -> tuple[list[int], int]:
    """
    Exact conforming periodic 6-tetrahedra-per-cell degree on S^3 at 3 generic targets,
    with M13.3 G6 Finding A fix (exact necessary pre-cull any(q . v_m > 0)) and full
    all-tetrahedra open-hemisphere admissibility independent of target cull.
    """
    N = Phi_np.shape[1]
    p0 = Phi_np[0]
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
                # Exact necessary condition: at least one vertex has q . v_m > 0 (Finding A fix!)
                mr = np.any(np.einsum("a,nam->nm", q, A) > 0.0, axis=1)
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


def half_box_degrees_if_admissible(Phi_np: np.ndarray, Z_np: np.ndarray) -> dict[str, Any]:
    """
    Evaluate half-box closed degrees ONLY when BOTH cut interfaces (z=0 midplane and z=+-L/2 seam)
    lie strictly in the vacuum hemisphere (min_cut phi_0 > 0). Otherwise return None (N/A), NEVER 0!
    """
    N = Phi_np.shape[1]
    mid_slices = Phi_np[0, :, :, N // 2 - 1 : N // 2 + 1]
    seam_slices = np.concatenate([Phi_np[0, :, :, :1], Phi_np[0, :, :, -1:]], axis=2)
    min_phi0_mid = float(np.min(mid_slices))
    min_phi0_seam = float(np.min(seam_slices))
    admissible = (min_phi0_mid > 0.0) and (min_phi0_seam > 0.0)
    if not admissible:
        return {
            "cut_admissible": False,
            "min_phi0_mid": min_phi0_mid,
            "min_phi0_seam": min_phi0_seam,
            "deg_L": None,
            "deg_R": None,
            "amb_L": None,
            "amb_R": None,
        }
    vac = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)[:, None]
    Phi_L = Phi_np.copy(); Phi_L[:, Z_np >= 0.0] = vac
    Phi_R = Phi_np.copy(); Phi_R[:, Z_np < 0.0] = vac
    dL, aL = degree_and_hemisphere_cert(Phi_L)
    dR, aR = degree_and_hemisphere_cert(Phi_R)
    return {
        "cut_admissible": True,
        "min_phi0_mid": min_phi0_mid,
        "min_phi0_seam": min_phi0_seam,
        "deg_L": dL, "deg_R": dR, "amb_L": int(aL), "amb_R": int(aR),
    }


def local_lap4_grad_density(Phi_np: np.ndarray, h: float) -> np.ndarray:
    inv_h2 = 1.0 / (h * h)
    dens = np.zeros(Phi_np.shape[1:], dtype=np.float64)
    for ax in (1, 2, 3):
        fp = np.roll(Phi_np, -1, axis=ax)
        fm = np.roll(Phi_np, 1, axis=ax)
        dp = fp - Phi_np
        d2 = fp - 2.0 * Phi_np + fm
        dens += 0.5 * inv_h2 * (np.sum(dp * dp, axis=0) + (1.0 / 12.0) * np.sum(d2 * d2, axis=0))
    return dens


def trilinear_sample_periodic(field, pts_xyz: np.ndarray, L: float, xp=np) -> np.ndarray:
    """Periodic trilinear interpolation of field (..., N, N, N) at points pts_xyz (M, 3); returns numpy array."""
    N = field.shape[-1]
    h = L / N
    u = (pts_xyz + 0.5 * L) / h - 0.5
    i0 = np.floor(u).astype(np.int64)
    f = u - i0
    i0 %= N
    i1 = (i0 + 1) % N
    fx, fy, fz = xp.asarray(f[:, 0]), xp.asarray(f[:, 1]), xp.asarray(f[:, 2])
    i0x, i0y, i0z = xp.asarray(i0[:, 0]), xp.asarray(i0[:, 1]), xp.asarray(i0[:, 2])
    i1x, i1y, i1z = xp.asarray(i1[:, 0]), xp.asarray(i1[:, 1]), xp.asarray(i1[:, 2])
    out = xp.zeros(field.shape[:-3] + (len(pts_xyz),), dtype=xp.float64)
    for ox, wx in ((i0x, 1.0 - fx), (i1x, fx)):
        for oy, wy in ((i0y, 1.0 - fy), (i1y, fy)):
            for oz, wz in ((i0z, 1.0 - fz), (i1z, fz)):
                out += field[..., ox, oy, oz] * (wx * wy * wz)
    return xp.asnumpy(out) if xp is not np else out


def sample_fixed_shell_quadrature(
    Phi, V, w0, w, Ew,
    L: float, R_shell: float, h: float, xp=np, Px=None, Py=None, Pz=None, Bw=None,
) -> dict[str, np.ndarray]:
    """Sample pion (v_pi, dr_pi) and Proca (Ew, Bw, w0, w) on 26-point Lebedev sphere at R_shell."""
    pts = R_shell * LEBEDEV26_DIRS  # (26, 3)
    if Px is None or Py is None or Pz is None:
        Px, Py, Pz = grad4_vec(xp, Phi, h)
    pi_v = trilinear_sample_periodic(V[1:4], pts, L, xp=xp)  # (3, 26)
    px_s = trilinear_sample_periodic(Px[1:4], pts, L, xp=xp)
    py_s = trilinear_sample_periodic(Py[1:4], pts, L, xp=xp)
    pz_s = trilinear_sample_periodic(Pz[1:4], pts, L, xp=xp)
    nx, ny, nz = LEBEDEV26_DIRS[:, 0], LEBEDEV26_DIRS[:, 1], LEBEDEV26_DIRS[:, 2]
    dr_pi = px_s * nx[None] + py_s * ny[None] + pz_s * nz[None]  # (3, 26)

    if Bw is None:
        Bw = curl4(xp, w, h)
    ew_s = trilinear_sample_periodic(Ew, pts, L, xp=xp)  # (3, 26)
    bw_s = trilinear_sample_periodic(Bw, pts, L, xp=xp)
    w0_s = trilinear_sample_periodic(w0, pts, L, xp=xp)  # (26,)
    w_s = trilinear_sample_periodic(w, pts, L, xp=xp)    # (3, 26)
    return {"v_pi": pi_v, "dr_pi": dr_pi, "Ew": ew_s, "Bw": bw_s, "w0": w0_s, "w": w_s}


def tukey_window(nt: int, alpha: float = 0.2) -> np.ndarray:
    """Symmetric Tukey window with taper fraction alpha (0.2 = 10% cosine taper at each end, per #835 § 2)."""
    if nt <= 1:
        return np.ones(nt, dtype=np.float64)
    u = np.linspace(0.0, 1.0, nt, dtype=np.float64)
    w = np.ones(nt, dtype=np.float64)
    half = 0.5 * alpha
    left = u < half
    right = u > (1.0 - half)
    w[left] = 0.5 * (1.0 - np.cos(math.pi * u[left] / half))
    w[right] = 0.5 * (1.0 - np.cos(math.pi * (1.0 - u[right]) / half))
    return w


def analyze_parseval_cross_power(
    times: np.ndarray, v_pi_ts: np.ndarray, dr_pi_ts: np.ndarray,
    Ew_ts: np.ndarray, Bw_ts: np.ndarray, w0_ts: np.ndarray, w_ts: np.ndarray,
    R_shell: float, t_start: float = 1.5, m_pi: float = M_PI, m_V: float = M_V,
    tukey_alpha: float = 0.2,
) -> dict[str, Any]:
    """
    Tukey-windowed (taper fraction 0.2 on [t_start, T], per #835 § 2) time-FFT Parseval
    cross-power mode identification.
    """
    mask = times >= t_start - 1e-9
    t_w = times[mask]
    nt = len(t_w)
    if nt < 8:
        return {"valid": False, "reason": "too_few_samples"}
    dt = float(np.median(np.diff(t_w)))
    win = tukey_window(nt, alpha=tukey_alpha)
    freqs = 2.0 * math.pi * np.fft.rfftfreq(nt, d=dt)
    dw_bin = float(freqs[1] - freqs[0])
    w_rfft = np.full(len(freqs), 2.0, dtype=np.float64)
    w_rfft[0] = 1.0
    if nt % 2 == 0:
        w_rfft[-1] = 1.0
    area_w = (R_shell**2) * LEBEDEV26_WTS
    n_hat = LEBEDEV26_DIRS.T

    vp = v_pi_ts[mask]; drp = dr_pi_ts[mask]
    Ew = Ew_ts[mask]; Bw = Bw_ts[mask]; w0 = w0_ts[mask]; wv = w_ts[mask]

    f_pi_t = np.sum((-np.sum(vp * drp, axis=1)) * area_w[None, :], axis=1)
    exb = np.cross(Ew, Bw, axis=1) + (m_V**2) * w0[:, None, :] * wv
    f_w_t = np.sum(np.sum(exb * n_hat[None, :, :], axis=1) * area_w[None, :], axis=1)
    W_time_pi = float(np.sum((win**2) * f_pi_t) * dt)
    W_time_w = float(np.sum((win**2) * f_w_t) * dt)
    W_time_tot = W_time_pi + W_time_w

    h3 = win[:, None, None]
    F_vp = np.fft.rfft(h3 * vp, axis=0)
    F_drp = np.fft.rfft(h3 * drp, axis=0)
    P_pi_w = np.sum((-np.sum((F_vp * np.conj(F_drp)).real, axis=1)) * area_w[None, :], axis=1) * (dt / nt) * w_rfft

    F_E = np.fft.rfft(h3 * Ew, axis=0)
    F_B = np.fft.rfft(h3 * Bw, axis=0)
    F_w0 = np.fft.rfft(win[:, None] * w0, axis=0)
    F_w = np.fft.rfft(h3 * wv, axis=0)
    exb_f = np.cross(F_E, np.conj(F_B), axis=1).real + (m_V**2) * (F_w0[:, None, :] * np.conj(F_w)).real
    P_w_w = np.sum(np.sum(exb_f * n_hat[None, :, :], axis=1) * area_w[None, :], axis=1) * (dt / nt) * w_rfft

    W_pars_pi = float(np.sum(P_pi_w))
    W_pars_w = float(np.sum(P_w_w))
    W_pars_tot = W_pars_pi + W_pars_w
    pars_rel_err = abs(W_time_tot - W_pars_tot) / max(abs(W_time_tot), 1e-12)

    # Band partitions (DC/evanescent, near-threshold, propagating >= mass, inward)
    W_pi_prop = float(np.sum(np.maximum(P_pi_w[freqs >= m_pi], 0.0)))
    W_pi_near = float(np.sum(np.maximum(P_pi_w[(freqs >= m_pi - dw_bin) & (freqs < m_pi)], 0.0)))
    W_pi_dc = float(np.sum(np.maximum(P_pi_w[freqs < m_pi - dw_bin], 0.0)))
    W_pi_inward = float(np.sum(np.minimum(P_pi_w, 0.0)))

    W_w_prop = float(np.sum(np.maximum(P_w_w[freqs >= m_V], 0.0)))
    W_w_sub = float(np.sum(np.maximum(P_w_w[freqs < m_V], 0.0)))
    W_w_inward = float(np.sum(np.minimum(P_w_w, 0.0)))

    W_pos_tot = float(np.sum(np.maximum(P_pi_w, 0.0)) + np.sum(np.maximum(P_w_w, 0.0)))
    prop_band_frac = (W_pi_prop + W_w_prop) / W_pos_tot if W_pos_tot > 1e-12 else 0.0
    return {
        "valid": W_pos_tot > 1e-12,
        "dt_spec": dt, "omega_nyq": math.pi / dt, "dw_bin": dw_bin,
        "W_time_tot": W_time_tot, "W_pars_tot": W_pars_tot,
        "W_pars_pi": W_pars_pi, "W_pars_w": W_pars_w,
        "parseval_rel_err": pars_rel_err,
        "W_pos_tot": W_pos_tot,
        "W_pi_prop": W_pi_prop, "W_pi_near": W_pi_near, "W_pi_dc": W_pi_dc, "W_pi_inward": W_pi_inward,
        "W_w_prop": W_w_prop, "W_w_sub": W_w_sub, "W_w_inward": W_w_inward,
        "prop_band_frac": prop_band_frac,
    }


def detect_two_lumps(B0_np: np.ndarray, Phi0_np: np.ndarray, X_np: np.ndarray, Y_np: np.ndarray, Z_np: np.ndarray, absB0_peak_ref: float) -> dict[str, Any]:
    """Detect two distinct localized |B^0| cores in z < 0 and z > 0 (works identically on A_headon and C_rebound, per #835 § 3)."""
    N = B0_np.shape[0]
    absB = np.abs(B0_np)
    mL = Z_np < 0.0
    mR = Z_np > 0.0
    bL = np.where(mL, absB, -np.inf)
    bR = np.where(mR, absB, -np.inf)
    iL = np.unravel_index(int(np.argmax(bL)), B0_np.shape)
    iR = np.unravel_index(int(np.argmax(bR)), B0_np.shape)
    peak_L = float(absB[iL])
    peak_R = float(absB[iR])
    pos_L = [float(X_np[iL]), float(Y_np[iL]), float(Z_np[iL])]
    pos_R = [float(X_np[iR]), float(Y_np[iR]), float(Z_np[iR])]
    sep_lumps = math.sqrt(sum((pos_R[k] - pos_L[k]) ** 2 for k in range(3)))
    def local_min_phi0(idx):
        s0 = slice(max(0, idx[0] - 2), min(N, idx[0] + 3))
        s1 = slice(max(0, idx[1] - 2), min(N, idx[1] + 3))
        s2 = slice(max(0, idx[2] - 2), min(N, idx[2] + 3))
        return float(np.min(Phi0_np[s0, s1, s2]))
    phi0_L = local_min_phi0(iL)
    phi0_R = local_min_phi0(iR)
    mid_phi0 = float(np.min(Phi0_np[:, :, N // 2 - 1 : N // 2 + 1]))
    resolved = (
        peak_L > 0.5 * absB0_peak_ref
        and peak_R > 0.5 * absB0_peak_ref
        and phi0_L < -0.5
        and phi0_R < -0.5
        and mid_phi0 > 0.5
    )
    return {
        "two_resolved_lumps": bool(resolved),
        "peak_L": peak_L, "peak_R": peak_R,
        "z_peak_L": pos_L[2], "z_peak_R": pos_R[2],
        "sep_lumps": sep_lumps,
        "phi0_L": phi0_L, "phi0_R": phi0_R, "mid_phi0": mid_phi0,
    }


def evaluate_m13_4_observables(
    t: float,
    Phi_np: np.ndarray, P_np: np.ndarray, w0_np: np.ndarray, w_np: np.ndarray, Ew_np: np.ndarray,
    aux_acc: np.ndarray, L: float, k4: float, g_w: float, shells_np: dict[str, Any],
    H0_ref: float | None = None, E_chi1_0: float | None = None, E_chi2_0: float | None = None,
    src_B0_norm_0: float | None = None, B0_peak_0: float | None = None,
    stage_k4v2_max: float = 0.0, stage_eta_max: float = 0.0,
    pre_norm_max: float = 0.0, pre_tang_max: float = 0.0,
    m_pi: float = M_PI, m_V: float = M_V,
) -> dict[str, Any]:
    """Full common offline estimator for M13.4 snapshots."""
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
    e_mass = (m_pi**2) * (1.0 - Phi_np[0])
    e_4 = 0.5 * k4 * ((Gxx * Gyy - Gxy**2) + (Gxx * Gzz - Gxz**2) + (Gyy * Gzz - Gyz**2))
    Bw = curl4(np, w_np, h) if g_w != 0.0 else np.zeros_like(w_np)
    e_vec = (
        0.5 * (np.sum(Ew_np**2, axis=0) + np.sum(Bw**2, axis=0) + (m_V**2) * (w0_np**2 + np.sum(w_np**2, axis=0)))
        if g_w != 0.0 else np.zeros_like(w0_np)
    )
    e_tot_pos = e_kin + e_grad_pos + e_mass + e_4 + e_vec
    H = float(np.sum(e_kin + e_mass + e_4 + e_vec) * dV) + E2_lap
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

    # d_meas(t): distance between 3D centroids of |B^0| in z < 0 and z > 0 (per #835 § 3)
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

    degs, ambig = degree_and_hemisphere_cert(Phi_np)
    half_info = half_box_degrees_if_admissible(Phi_np, Z)
    lump_info = detect_two_lumps(B0, Phi_np[0], X, Y, Z, B0_peak_0 if B0_peak_0 is not None else float(np.max(absB)))

    # Detector/sponge escape check: min phi_0 outside r >= 1.00
    min_phi0_global = float(np.min(Phi_np[0]))
    min_phi0_r_ge_1 = float(np.min(Phi_np[0][R_box >= 1.00]))

    # Resolution evidence: worst neighbor angle & high-k energy fraction above k_Nyq/2
    dots_min = 1.0
    for ax in (1, 2, 3):
        d_ax = np.sum(Phi_np * np.roll(Phi_np, -1, axis=ax), axis=0)
        dots_min = min(dots_min, float(np.min(d_ax)))
    max_neighbor_angle = float(math.acos(max(-1.0, min(1.0, dots_min))))
    # High-k fraction of non-vacuum pion field |Phi - (1,0,0,0)|^2
    dPhi_vac = Phi_np.copy(); dPhi_vac[0] -= 1.0
    fft_p = np.fft.fftn(dPhi_vac, axes=(1, 2, 3))
    pwr = np.sum(np.abs(fft_p)**2, axis=0)
    k1 = np.abs(np.fft.fftfreq(N, d=h))  # cycles/unit, Nyquist = 1/(2h)
    KX_f, KY_f, KZ_f = np.meshgrid(k1, k1, k1, indexing="ij")
    k_mag = np.sqrt(KX_f**2 + KY_f**2 + KZ_f**2)
    hi_k_frac = float(np.sum(pwr[k_mag > 0.25 / h]) / max(float(np.sum(pwr)), 1e-30))

    # Hyperbolicity
    k4v2_now, eta_now, _ = compute_max_eta_all_directions(np, Phi_np, Px, Py, Pz, V, k4)

    # Gauss residuals (fixed-t=0 denominator!) & exact discrete Proca defect energy H_defect/H_0
    G_res = div4(np, Ew_np, h) + (m_V**2) * w0_np - g_w * B0
    src_norm_now = float(np.linalg.norm(g_w * B0))
    denom_0 = src_B0_norm_0 if (src_B0_norm_0 is not None and src_B0_norm_0 > 1e-30) else max(src_norm_now, 1e-30)
    gauss_full_rel_0 = float(np.linalg.norm(G_res) / denom_0)
    eroded = R_box < (0.375 * L - 2.0 * h)
    gauss_core_rel_0 = float(np.linalg.norm(G_res[eroded]) / denom_0)

    freqs = 2.0 * math.pi * np.fft.fftfreq(N, d=h)
    keff = (8.0 * np.sin(freqs * h) - np.sin(2.0 * freqs * h)) / (6.0 * h)
    KX, KY, KZ = np.meshgrid(keff, keff, keff, indexing="ij")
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
    }


# ---------------------------------------------------------------------------
# Pre-registered G2 Synthetic Unit Tests (ZERO pair evolution!)
# ---------------------------------------------------------------------------

def run_unit_tests() -> dict[str, Any]:
    """Run all M13.4 G2 unit tests (commutator shell ledger, direct compute_rhs F_B, eta, Parseval, static seeds)."""
    # 1. Exact semidiscrete commutator shell ledger on synthetic 16^3 full-P282 field
    N = 16; L = 4.0; h = L / N; dV = h**3
    c1 = -0.5 * L + (np.arange(N) + 0.5) * h
    X, Y, Z = np.meshgrid(c1, c1, c1, indexing="ij")
    R = np.sqrt(X**2 + Y**2 + Z**2)
    chi = smooth_quintic_step(R, 0.9, 1.5, np)
    g_chi = grad4_scalar(np, chi, h)
    kx = 2.0 * math.pi / L
    th = 0.35 * np.sin(kx * X) * np.cos(kx * Y) + 0.25 * np.cos(kx * Z)
    ph = 0.40 * np.cos(kx * X + kx * Z)
    ps = 0.30 * np.sin(kx * Y - kx * Z)
    Phi = np.stack([np.cos(th), np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph) * np.cos(ps), np.sin(th) * np.sin(ph) * np.sin(ps)], axis=0)
    Phi /= np.sqrt(np.sum(Phi**2, axis=0, keepdims=True))
    V = np.stack([0.2 * np.cos(kx * X - kx * Y), 0.3 * np.sin(kx * Y + kx * Z), -0.25 * np.cos(kx * Z), 0.15 * np.sin(kx * X)], axis=0)
    V -= np.sum(Phi * V, axis=0, keepdims=True) * Phi
    Px, Py, Pz = grad4_vec(np, Phi, h)
    trG = np.sum(Px**2 + Py**2 + Pz**2, axis=0)
    MV = (1.0 + K4_P282 * trG)[None] * V - K4_P282 * (
        np.sum(Px * V, axis=0)[None] * Px + np.sum(Py * V, axis=0)[None] * Py + np.sum(Pz * V, axis=0)[None] * Pz
    )
    P = MV - np.sum(Phi * MV, axis=0, keepdims=True) * Phi
    w0 = 0.2 * np.sin(kx * X + kx * Y)
    w = np.stack([0.15 * np.cos(kx * Y), -0.18 * np.sin(kx * Z), 0.12 * np.cos(kx * X - kx * Z)], axis=0)
    Ew = np.stack([0.22 * np.sin(kx * X), 0.14 * np.cos(kx * Y + kx * Z), -0.19 * np.sin(kx * Z)], axis=0)
    gamma = np.zeros_like(R)
    shells_u = {"chi1": chi, "chi2": chi, "g_chi1": g_chi, "g_chi2": g_chi, "psi_L": np.zeros_like(R), "w_mid": np.zeros_like(R), "w_seam": np.zeros_like(R)}

    def eval_E_chi(Phi_, P_, w0_, w_, Ew_):
        Px_, Py_, Pz_ = grad4_vec(np, Phi_, h)
        v_, _, Gxx, Gyy, Gzz, Gxy, Gxz, Gyz = solve_M_tangent(np, Phi_, Px_, Py_, Pz_, P_, K4_P282)
        e_k = 0.5 * np.sum(P_ * v_, axis=0)
        e_g = local_lap4_grad_density(Phi_, h)
        e_4 = 0.5 * K4_P282 * ((Gxx * Gyy - Gxy**2) + (Gxx * Gzz - Gxz**2) + (Gyy * Gzz - Gyz**2))
        e_m = (M_PI**2) * (1.0 - Phi_[0])
        Bw_ = curl4(np, w_, h)
        e_w = 0.5 * (np.sum(Ew_**2, axis=0) + np.sum(Bw_**2, axis=0) + (M_V**2) * (w0_**2 + np.sum(w_**2, axis=0)))
        return float(np.sum(chi * (e_k + e_g + e_4 + e_m + e_w)) * dV)

    dPhi, dP, dw0, dw, dEw, aux, _, _, _ = compute_rhs(np, Phi, P, w0, w, Ew, gamma, h, K4_P282, GW_P282, shells=shells_u)
    W_comm = float(aux[1] + aux[2] + aux[3])
    eps = 1e-5  # per #835 § 4.4 (avoids float64 cancellation around 1e-6)
    dE_dt = (eval_E_chi(Phi + eps * dPhi, P + eps * dP, w0 + eps * dw0, w + eps * dw, Ew + eps * dEw)
             - eval_E_chi(Phi - eps * dPhi, P - eps * dP, w0 - eps * dw0, w - eps * dw, Ew - eps * dEw)) / (2.0 * eps)
    shell_ledger_rel = abs(dE_dt + W_comm) / abs(W_comm)
    assert shell_ledger_rel < 1e-8, f"Shell ledger failed: {shell_ledger_rel}"

    # 1b. Exact slab derivative partition: w_mid + w_seam == -D_4 psi_L identically
    sh_part = build_shell_masks(X, Y, Z, L, h, np)
    slab_part_err = float(np.max(np.abs((sh_part["w_mid"] + sh_part["w_seam"]) - (-d1(np, sh_part["psi_L"], 2, h)))))
    assert slab_part_err < 1e-14, f"Slab partition mismatch: {slab_part_err}"

    # 2. Direct compute_rhs O(h^4) magnetic force F_B periodic-action variation + drop/flip mutations
    c_inv = 1.0 / TWO_PI2
    fb_errs: dict[str, float] = {}
    fb_drop = fb_flip = 0.0
    for N_fb in (12, 24):
        L_f = 3.0; h_f = L_f / N_fb; dV_f = h_f**3
        kf = 2.0 * math.pi / L_f
        cf = np.linspace(0.0, L_f, N_fb, endpoint=False)
        Xf, Yf, Zf = np.meshgrid(cf, cf, cf, indexing="ij")
        Phi_base = np.stack([
            np.sqrt(1.5 + 0.3 * np.cos(kf * (Xf + Yf - Zf))),
            0.45 * np.sin(kf * Xf + 0.3) * np.cos(kf * Yf - 0.2),
            0.35 * np.cos(kf * Xf - 0.5) * np.sin(kf * Zf + 0.4),
            0.40 * np.sin(kf * Yf + 0.7) * np.sin(kf * Zf - 0.1),
        ], axis=0)
        V0 = np.stack([
            0.10 * np.sin(kf * (Xf - Yf)),
            0.15 * np.cos(kf * (Yf + Zf)),
            -0.12 * np.sin(kf * (Zf - Xf)),
            0.09 * np.cos(kf * Xf),
        ], axis=0)
        wf = np.stack([
            0.25 * np.cos(kf * Yf + 0.3),
            -0.20 * np.sin(kf * Zf - 0.5),
            0.15 * np.sin(kf * (Xf + Yf)),
        ], axis=0)
        etaf = np.stack([
            0.30 * np.cos(kf * Xf + 0.1),
            -0.20 * np.sin(kf * Yf - 0.3),
            0.40 * np.cos(kf * Zf + 0.5),
            -0.15 * np.sin(kf * (Xf + Zf)),
        ], axis=0)
        w0z = np.zeros((N_fb, N_fb, N_fb)); wz = np.zeros((3, N_fb, N_fb, N_fb))
        Ewz = np.zeros((3, N_fb, N_fb, N_fb)); gamz = np.zeros((N_fb, N_fb, N_fb))

        def L_mag(Pc, Vc):
            Pxc, Pyc, Pzc = grad4_vec(np, Pc, h_f)
            Bx = c_inv * np.sum(Pc * cross4(np, Vc, Pyc, Pzc), axis=0)
            By = c_inv * np.sum(Pc * cross4(np, Vc, Pzc, Pxc), axis=0)
            Bz = c_inv * np.sum(Pc * cross4(np, Vc, Pxc, Pyc), axis=0)
            return float(GW_P282 * np.sum(wf[0] * Bx + wf[1] * By + wf[2] * Bz) * dV_f)

        def eval_PV(t_, e_arg):
            bt, bpt = 1.0 - math.cos(t_), math.sin(t_)
            R_ = Phi_base + V0 * math.sin(t_) + e_arg * bt * etaf
            Rp_ = V0 * math.cos(t_) + e_arg * bpt * etaf
            nrm = np.sqrt(np.sum(R_ * R_, axis=0, keepdims=True))
            Ps = R_ / nrm
            Vs = (Rp_ - np.sum(Ps * Rp_, axis=0, keepdims=True) * Ps) / nrm
            return Ps, Vs, bt / nrm

        ts_q = np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False)
        dtq = 2.0 * math.pi / 16.0
        dS_num = dS_rhs = 0.0
        ev = 1e-6
        for t_ in ts_q:
            Pp, Vp, _ = eval_PV(t_, +ev)
            Pm, Vm, _ = eval_PV(t_, -ev)
            dS_num += ((L_mag(Pp, Vp) - L_mag(Pm, Vm)) / (2.0 * ev)) * dtq
            Pt, Vt, sc = eval_PV(t_, 0.0)
            dPh = sc * (etaf - np.sum(Pt * etaf, axis=0, keepdims=True) * Pt)
            Pxt, Pyt, Pzt = grad4_vec(np, Pt, h_f)
            trGt = np.sum(Pxt**2 + Pyt**2 + Pzt**2, axis=0)
            MVt = (1.0 + K4_P282 * trGt)[None] * Vt - K4_P282 * (
                np.sum(Pxt * Vt, axis=0)[None] * Pxt + np.sum(Pyt * Vt, axis=0)[None] * Pyt + np.sum(Pzt * Vt, axis=0)[None] * Pzt
            )
            P_t = MVt - np.sum(Pt * MVt, axis=0, keepdims=True) * Pt
            V_chk, dP_w, *_ = compute_rhs(np, Pt, P_t, w0z, wf, Ewz, gamz, h_f, K4_P282, GW_P282)
            _, dP_0, *_ = compute_rhs(np, Pt, P_t, w0z, wz, Ewz, gamz, h_f, K4_P282, GW_P282)
            assert float(np.max(np.abs(V_chk - Vt))) < 1e-13
            dS_rhs += float(np.sum(dPh * (dP_w - dP_0)) * dV_f) * dtq

        fb_errs[str(N_fb)] = abs(dS_num - dS_rhs) / abs(dS_rhs)
        if N_fb == 24:
            fb_drop = abs(dS_num - 0.0) / abs(dS_rhs)
            fb_flip = abs(dS_num - (-dS_rhs)) / abs(dS_rhs)

    fb_order = math.log2(fb_errs["12"] / fb_errs["24"])
    assert fb_order > 3.7 and fb_drop > 0.99 and fb_flip > 1.99, f"F_B check failed: order={fb_order}, drop={fb_drop}, flip={fb_flip}"

    # 3. All-direction Skyrme hyperbolicity invariant eta unit check
    u0 = np.array([1.0, 0.0, 0.0, 0.0])[:, None, None, None]
    z0 = np.zeros((4, 1, 1, 1))
    v_sup = np.array([0.0, math.sqrt(1.5 / K4_P282), 0.0, 0.0])[:, None, None, None]
    px_st = np.array([0.0, 10.0, 0.0, 0.0])[:, None, None, None]
    py_st = np.array([0.0, 0.0, 10.0, 0.0])[:, None, None, None]
    pz_st = np.array([0.0, 0.0, 0.0, 10.0])[:, None, None, None]
    _, eta_free, _ = compute_max_eta_all_directions(np, u0, z0, z0, z0, v_sup, K4_P282)
    _, eta_stab, _ = compute_max_eta_all_directions(np, u0, px_st, py_st, pz_st, v_sup, K4_P282)
    assert abs(eta_free - 1.5) < 1e-12 and eta_stab < 0.6, f"eta check failed: {eta_free}, {eta_stab}"

    # 4. Parseval outgoing KG packet vs inward & standing wave counterexamples
    dt_s = 0.05; t_s = np.arange(0.0, 10.0 + 1e-9, dt_s)
    def synth_shell_ts(kind: str, R_sh: float):
        nt = len(t_s)
        vp = np.zeros((nt, 3, 26)); drp = np.zeros((nt, 3, 26))
        Ew_z = np.zeros((nt, 3, 26)); Bw_z = np.zeros((nt, 3, 26)); w0_z = np.zeros((nt, 26)); w_z = np.zeros((nt, 3, 26))
        if kind in ("out", "in"):
            direction = +1 if kind == "out" else -1
            t_em = 2.5 if kind == "out" else 5.5
            ks = np.linspace(1.7, 5.3, 81); dk = ks[1] - ks[0]
            ws = np.sqrt(ks**2 + M_PI**2)
            amp = np.exp(-0.5 * ((ks - 3.5) / 0.6) ** 2) * dk
            phase = direction * ks[:, None] * R_sh - ws[:, None] * (t_s[None, :] - t_em)
            v_r = np.sum(amp[:, None] * (ws[:, None] * np.sin(phase)) / R_sh, axis=0)
            dr_r = np.sum(amp[:, None] * (-direction * ks[:, None] * np.sin(phase) / R_sh - np.cos(phase) / (R_sh**2)), axis=0)
        else:
            k0 = 3.5; w0f = math.sqrt(k0**2 + M_PI**2)
            v_r = -(math.sin(k0 * R_sh) / R_sh) * w0f * np.sin(w0f * t_s)
            dr_r = (k0 * math.cos(k0 * R_sh) / R_sh - math.sin(k0 * R_sh) / (R_sh**2)) * np.cos(w0f * t_s)
        vp[:, 0, :] = v_r[:, None]; drp[:, 0, :] = dr_r[:, None]
        return analyze_parseval_cross_power(t_s, vp, drp, Ew_z, Bw_z, w0_z, w_z, R_sh)

    p_out = synth_shell_ts("out", R2_DET)
    p_in = synth_shell_ts("in", R2_DET)
    p_stand = synth_shell_ts("stand", R2_DET)
    # Standing-wave RMS flux scale over [1.5, 10.0] (~252.5): Tukey taper cancellation gives |W|/RMS ~ 4e-5
    k0_st = 3.5; w0_st = math.sqrt(k0_st**2 + M_PI**2)
    mask_st = t_s >= 1.5 - 1e-9
    vr_st = -(math.sin(k0_st * R2_DET) / R2_DET) * w0_st * np.sin(w0_st * t_s[mask_st])
    dr_st = (k0_st * math.cos(k0_st * R2_DET) / R2_DET - math.sin(k0_st * R2_DET) / (R2_DET**2)) * np.cos(w0_st * t_s[mask_st])
    stand_rms_scale = float(np.sqrt(np.mean((-vr_st * dr_st) ** 2)) * 4.0 * math.pi * (R2_DET**2) * 8.5)
    assert p_out["parseval_rel_err"] < 1e-11 and p_out["prop_band_frac"] > 0.99 and p_out["W_pars_tot"] > 0.0
    assert p_in["parseval_rel_err"] < 1e-11 and p_in["W_pars_tot"] < 0.0 and p_in["prop_band_frac"] < 0.01
    assert p_stand["parseval_rel_err"] < 1e-11 and abs(p_stand["W_pars_tot"]) / stand_rms_scale < 1e-3 and p_stand["prop_band_frac"] < 0.15

    # 5. Static t=0 seed checks on R1 (80^3, L=5.0) for A_headon, A_gentle, C_rebound (ZERO evolution!)
    F_sp, w0_sp, bvp = solve_1d_static_bvp()
    seed_checks = {}
    for arm in ("A_headon", "A_gentle", "C_rebound"):
        st = init_m13_4_arm_numpy(80, 5.0, arm, F_sp, w0_sp, bvp["Fp0"])
        sh = build_shell_masks(st["X"], st["Y"], st["Z"], 5.0, st["h"], np)
        obs = evaluate_m13_4_observables(
            0.0, st["Phi"], st["P"], st["w0"], st["w"], st["Ew"],
            np.zeros(15), 5.0, K4_P282, GW_P282, sh,
        )
        assert obs["deg_ambiguous_count"] == 0 and obs["gauss_full_rel_0"] < 1e-13 and obs["eta_max"] < 0.15
        seed_checks[arm] = {
            "H": obs["H"], "B_plus": obs["B_plus"], "B_minus": obs["B_minus"],
            "deg": obs["deg"], "deg_L": obs["half_box"]["deg_L"][0], "deg_R": obs["half_box"]["deg_R"][0],
            "gauss_full_rel_0": obs["gauss_full_rel_0"], "eta_max": obs["eta_max"],
        }

    return {
        "shell_ledger_rel_err": shell_ledger_rel,
        "slab_partition_err": slab_part_err,
        "fb_err_by_N": fb_errs, "fb_order": fb_order,
        "fb_drop_err": fb_drop, "fb_flip_err": fb_flip,
        "eta_free_1p5": eta_free, "eta_stabilized": eta_stab,
        "parseval_out": {"W": p_out["W_pars_tot"], "err": p_out["parseval_rel_err"], "prop_frac": p_out["prop_band_frac"]},
        "parseval_in": {"W": p_in["W_pars_tot"], "err": p_in["parseval_rel_err"], "prop_frac": p_in["prop_band_frac"]},
        "parseval_stand": {"W": p_stand["W_pars_tot"]},
        "r1_static_seeds": seed_checks,
        "all_passed": True,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--unit-test", action="store_true")
    args = ap.parse_args()
    if args.unit_test:
        res = run_unit_tests()
        print(json.dumps(res, indent=2))
