#!/usr/bin/env python3
"""
M13.7 Primary GPU/CPU Wave Solver (Rows 29 & 30 on pinned v0.2.1 P282, OpenWave PR #840).

Strictly held until OpenWave PR #840 merges (--unit-test runs ONLY synthetic 12^3 & static checks!).
Implements:
  - Part A1 (Row 29): Full (3+1)+1D 5D+face U(1) Maxwell waves from compact conserved electric-dipole
    pulses (A1_py, A1_pz on R1 48^3x33 and R2 64^3x49, L=14.0, T=7.0), with RK4-consistent P_int
    Gauss coupling, exact common on-grid receivers r1=1.75 / r2=3.50, and on-axis near-field diagnostic.
  - Part A2 (Row 29): High-res (1+1)+1D A2_face (Delta=10.810718) vs A2_bulk (Delta=0) on R1 256x65
    and R2 512x97 (L_x=32.0, T=24.0), pre-decimation M-projection q_0 & q_1, traveling right-half
    packet impedance & OLS centroid speed, multi-k photon dispersion, and massive EM KK shift.
  - Part B1 (Row 30): Full constrained nonlinear 3D P282 pi+E_4+omega pion waves (compact Delta_4,
    R1 48^3 & R2 64^3, L=12.0, T=24.0, dt=0.0125) at eps=0.04, 0.02 + mass mutations m_pi=0, 2*m_pi,
    plus solver-matched linear KG reference for O(eps^2) residual ratio r(eps/2)/r(eps).
  - Part B2 (Row 30): Zero-4D-mass emergent 5D Dirichlet KK witness (B2_warped vs B2_flat on
    R1 256x65 & R2 384x97, L_x=32.0, T=24.0), saving projected modes m=0..7, 9, 10.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.linalg import eigh

from m13_7_dipole_ref import (
    B_SUPP,
    GATE1,
    GATE2,
    R1_REC,
    R2_REC,
    R_TAP_IN,
    SIGMA_S,
    T_OFF,
    compute_continuum_dipole_reference,
    fp_env,
    parabolic_peak_time,
    smooth_quintic_taper,
    source_spatial_profile,
)

# Pinned v0.2.1 P282 constants (matching verify_p282.py and m13_3/m13_4)
R_UV = 10.0
S_HALF = 0.4 * math.asinh(math.sqrt(R_UV**5 - 1.0))   # 2.5798427481...
K0_BULK = 0.09426000018082394
KAPPA_5D = K0_BULK / (2.0 * S_HALF)                    # 0.01826855...
DELTA_FACE = 137.035999 / (4.0 * math.pi) - K0_BULK    # 10.810718...
M_PI_P282 = 139.57 / 92.4                              # 1.5104978355
M_V_P282 = 775.26 / 92.4                               # 8.3902597403
K4_P282 = 0.0189270
GW_P282 = 8.68840
TWO_PI2 = 2.0 * (math.pi**2)


# ---------------------------------------------------------------------------
# Spatial finite-difference operators (periodic 4th-order D_4 & compact Delta_4)
# ---------------------------------------------------------------------------

_D4_KERNEL_CACHE = None
_D4_KERNEL_SRC = r"""
extern "C" __global__
void d4_axis_f64(const double* __restrict__ f, double* __restrict__ out,
                 int N0, int N1, int N2, int N3, int ax, double inv12h) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long tot = (long long)N0 * N1 * N2 * N3;
    if (idx >= tot) return;
    int i3 = (int)(idx % N3);
    long long t = idx / N3;
    int i2 = (int)(t % N2);
    t /= N2;
    int i1 = (int)(t % N1);
    int i0 = (int)(t / N1);
    long long s0 = (long long)N1 * N2 * N3;
    long long s1 = (long long)N2 * N3;
    long long s2 = N3;
    int n = (ax == 0) ? N0 : ((ax == 1) ? N1 : N2);
    int i = (ax == 0) ? i0 : ((ax == 1) ? i1 : i2);
    long long st = (ax == 0) ? s0 : ((ax == 1) ? s1 : s2);
    long long base = idx - (long long)i * st;
    int ip2 = (i + 2 >= n) ? (i + 2 - n) : (i + 2);
    int ip1 = (i + 1 >= n) ? (i + 1 - n) : (i + 1);
    int im1 = (i - 1 < 0)  ? (i - 1 + n) : (i - 1);
    int im2 = (i - 2 < 0)  ? (i - 2 + n) : (i - 2);
    out[idx] = (-f[base + (long long)ip2 * st] + 8.0 * f[base + (long long)ip1 * st]
                - 8.0 * f[base + (long long)im1 * st] + f[base + (long long)im2 * st]) * inv12h;
}
"""


def d4_axis(xp, f, ax: int, h: float):
    global _D4_KERNEL_CACHE
    inv12h = 1.0 / (12.0 * h)
    if xp is not np and ax in (0, 1, 2) and f.ndim == 4 and f.dtype == np.float64 and f.flags.c_contiguous:
        if _D4_KERNEL_CACHE is None:
            _D4_KERNEL_CACHE = xp.RawKernel(_D4_KERNEL_SRC, "d4_axis_f64")
        out = xp.empty_like(f)
        tot = int(f.size)
        blk = 256
        grd = (tot + blk - 1) // blk
        _D4_KERNEL_CACHE((grd,), (blk,), (f, out, int(f.shape[0]), int(f.shape[1]), int(f.shape[2]), int(f.shape[3]), int(ax), float(inv12h)))
        return out
    if ax == 0:
        out = xp.empty_like(f)
        out[2:-2] = (-f[4:] + 8.0 * f[3:-1] - 8.0 * f[1:-3] + f[:-4]) * inv12h
        out[0] = (-f[2] + 8.0 * f[1] - 8.0 * f[-1] + f[-2]) * inv12h
        out[1] = (-f[3] + 8.0 * f[2] - 8.0 * f[0] + f[-1]) * inv12h
        out[-2] = (-f[0] + 8.0 * f[-1] - 8.0 * f[-3] + f[-4]) * inv12h
        out[-1] = (-f[1] + 8.0 * f[0] - 8.0 * f[-2] + f[-3]) * inv12h
        return out
    if ax == 1:
        out = xp.empty_like(f)
        out[:, 2:-2] = (-f[:, 4:] + 8.0 * f[:, 3:-1] - 8.0 * f[:, 1:-3] + f[:, :-4]) * inv12h
        out[:, 0] = (-f[:, 2] + 8.0 * f[:, 1] - 8.0 * f[:, -1] + f[:, -2]) * inv12h
        out[:, 1] = (-f[:, 3] + 8.0 * f[:, 2] - 8.0 * f[:, 0] + f[:, -1]) * inv12h
        out[:, -2] = (-f[:, 0] + 8.0 * f[:, -1] - 8.0 * f[:, -3] + f[:, -4]) * inv12h
        out[:, -1] = (-f[:, 1] + 8.0 * f[:, 0] - 8.0 * f[:, -2] + f[:, -3]) * inv12h
        return out
    if ax == 2:
        out = xp.empty_like(f)
        out[:, :, 2:-2] = (-f[:, :, 4:] + 8.0 * f[:, :, 3:-1] - 8.0 * f[:, :, 1:-3] + f[:, :, :-4]) * inv12h
        out[:, :, 0] = (-f[:, :, 2] + 8.0 * f[:, :, 1] - 8.0 * f[:, :, -1] + f[:, :, -2]) * inv12h
        out[:, :, 1] = (-f[:, :, 3] + 8.0 * f[:, :, 2] - 8.0 * f[:, :, 0] + f[:, :, -1]) * inv12h
        out[:, :, -2] = (-f[:, :, 0] + 8.0 * f[:, :, -1] - 8.0 * f[:, :, -3] + f[:, :, -4]) * inv12h
        out[:, :, -1] = (-f[:, :, 1] + 8.0 * f[:, :, 0] - 8.0 * f[:, :, -2] + f[:, :, -3]) * inv12h
        return out
    return (-xp.roll(f, -2, axis=ax) + 8.0 * xp.roll(f, -1, axis=ax)
            - 8.0 * xp.roll(f, 1, axis=ax) + xp.roll(f, 2, axis=ax)) * inv12h


def lap4_1d(xp, f, ax: int, h: float):
    return (-xp.roll(f, -2, axis=ax) + 16.0 * xp.roll(f, -1, axis=ax) - 30.0 * f
            + 16.0 * xp.roll(f, 1, axis=ax) - xp.roll(f, 2, axis=ax)) / (12.0 * h * h)


def lap4_3d(xp, f, h: float, axes=(1, 2, 3)):
    out = xp.zeros_like(f)
    for ax in axes:
        out += lap4_1d(xp, f, ax, h)
    return out


def curl4_3d(xp, A, h: float):
    """A shape (3, Nx, Ny, Nz, ...) -> A[c] has spatial axes (0, 1, 2) for (x, y, z)."""
    out = xp.empty_like(A)
    out[0] = d4_axis(xp, A[2], 1, h) - d4_axis(xp, A[1], 2, h)
    out[1] = d4_axis(xp, A[0], 2, h) - d4_axis(xp, A[2], 0, h)
    out[2] = d4_axis(xp, A[1], 0, h) - d4_axis(xp, A[0], 1, h)
    return out


def div4_3d(xp, V, h: float):
    """V shape (3, Nx, Ny, Nz, ...) -> V[c] has spatial axes (0, 1, 2) for (x, y, z)."""
    return d4_axis(xp, V[0], 0, h) + d4_axis(xp, V[1], 1, h) + d4_axis(xp, V[2], 2, h)


def grad4_scalar_3d(xp, f, h: float):
    return xp.stack([d4_axis(xp, f, 0, h), d4_axis(xp, f, 1, h), d4_axis(xp, f, 2, h)], axis=0)


# ---------------------------------------------------------------------------
# Static 1D s-grid operators & generalized M-eigenvectors (no preloading!)
# ---------------------------------------------------------------------------

def build_s_grid(N_s: int, delta_face: float, warped: bool = True) -> dict[str, Any]:
    s = np.linspace(-S_HALF, S_HALF, N_s + 1, dtype=np.float64)
    ds = float(s[1] - s[0])
    s_mid = 0.5 * (s[:-1] + s[1:])
    a2_mid = (np.cosh(2.5 * s_mid) ** 0.8) if warped else np.ones_like(s_mid)
    w_node = np.full(N_s + 1, ds, dtype=np.float64)
    w_node[0] = 0.5 * ds
    w_node[-1] = 0.5 * ds
    mu = KAPPA_5D * w_node
    mu[-1] += delta_face

    # Stiffness K_s on nodes: (K_s f)_n = [ -a2_{n+1/2}(f_{n+1}-f_n) + a2_{n-1/2}(f_n-f_{n-1}) ] / ds
    # Note: energy is 0.5 * kappa * ds * sum a2_mid * ((f_{n+1}-f_n)/ds)^2 = 0.5 * kappa * f^T K_s f
    K = np.zeros((N_s + 1, N_s + 1), dtype=np.float64)
    for n in range(N_s):
        w = KAPPA_5D * a2_mid[n] / ds
        K[n, n] += w; K[n + 1, n + 1] += w; K[n, n + 1] -= w; K[n + 1, n] -= w
    ev, vec = eigh(K, np.diag(mu))
    # Fix sign conventions deterministically (psi_0 > 0; psi_1(+S) > 0)
    psi0 = vec[:, 0].copy()
    if psi0[-1] < 0:
        psi0 = -psi0
    psi1 = vec[:, 1].copy()
    if psi1[-1] < 0:
        psi1 = -psi1
    return {
        "N_s": N_s, "s": s, "ds": ds, "s_mid": s_mid, "a2_mid": a2_mid,
        "w_node": w_node, "mu": mu, "ev": ev[:4].tolist(),
        "psi0": psi0, "psi1": psi1,
    }


def build_dirichlet_s_grid(N_s: int, warped: bool = True) -> dict[str, Any]:
    s = np.linspace(-S_HALF, S_HALF, N_s + 1, dtype=np.float64)
    ds = float(s[1] - s[0])
    s_mid = 0.5 * (s[:-1] + s[1:])
    a2_mid = (np.cosh(2.5 * s_mid) ** 0.8) if warped else np.ones_like(s_mid)
    # Interior nodes 1..N_s-1
    ni = N_s - 1
    K = np.zeros((ni, ni), dtype=np.float64)
    for i in range(ni):
        K[i, i] = (a2_mid[i] + a2_mid[i + 1]) / (ds * ds)
        if i + 1 < ni:
            K[i, i + 1] = -a2_mid[i + 1] / (ds * ds)
            K[i + 1, i] = -a2_mid[i + 1] / (ds * ds)
    ev, vec = eigh(K)
    psi1 = vec[:, 0].copy()
    if psi1[ni // 2] < 0:
        psi1 = -psi1
    psi1 /= math.sqrt(float(np.sum(psi1 * psi1) * ds))
    return {"N_s": N_s, "s": s, "ds": ds, "a2_mid": a2_mid, "ev": ev[:4].tolist(), "psi1_int": psi1}


# ---------------------------------------------------------------------------
# Part A1: Full (3+1)+1D 5D+face U(1) Maxwell Dipole Solver (RK4 + P_int Gauss)
# ---------------------------------------------------------------------------

def _a1_rhs_E(xp, A, As, E, g_src, pol_axis: int, t: float, h: float, ds: float, a2_mid, inv_mu):
    """Low-peak-memory semidiscrete Hamilton RHS for (dE/dt, dEs/dt, dP_int/dt, dW/dt)."""
    B = curl4_3d(xp, A, h)
    dE = curl4_3d(xp, B, h)
    del B
    dEs = xp.zeros_like(As)
    inv_ds = 1.0 / ds
    c_left = KAPPA_5D * inv_mu[None, None, None, :-1]
    c_right = KAPPA_5D * inv_mu[None, None, None, 1:]
    a2_b = a2_mid[None, None, None, :]
    for c in range(3):
        bs_c = d4_axis(xp, As, c, h)
        bs_c -= (A[c, ..., 1:] - A[c, ..., :-1]) * inv_ds
        dEs -= d4_axis(xp, bs_c, c, h)
        bs_c *= a2_b
        dE[c, ..., :-1] += c_left * bs_c
        dE[c, ..., 1:] -= c_right * bs_c
        del bs_c
    fp_t = float(fp_env(np.array([t]))[0])
    dP_int = fp_t * g_src
    if fp_t != 0.0:
        dE[pol_axis, ..., -1] -= dP_int * inv_mu[-1]
    dW = -float(xp.sum(dP_int * E[pol_axis, ..., -1]) * (h**3)) if fp_t != 0.0 else 0.0
    return dE, dEs, dP_int, dW


def a1_rhs(xp, A, As, E, Es, g_src, pol_axis: int, t: float, h: float, ds: float, a2_mid, mu, inv_mu):
    """Exact semidiscrete Hamilton equations for 5D+face U(1) Maxwell in A_0=0 gauge."""
    dE, dEs, dP_int, dW = _a1_rhs_E(xp, A, As, E, g_src, pol_axis, t, h, ds, a2_mid, inv_mu)
    return -E, -Es, dE, dEs, dP_int, dW


def a1_energy_and_gauss(xp, A, As, E, Es, P_int, pol_axis: int, h: float, ds: float, a2_mid, mu):
    dV = h**3
    curlA = curl4_3d(xp, A, h)
    H_nodes = 0.5 * float(xp.sum(mu[None, None, None, None, :] * (E * E + curlA * curlA)) * dV)
    del curlA
    a2_b = a2_mid[None, None, None, :]
    bs2_sum = float(xp.sum(a2_b * (Es * Es)))
    inv_ds = 1.0 / ds
    for c in range(3):
        bs_c = d4_axis(xp, As, c, h)
        bs_c -= (A[c, ..., 1:] - A[c, ..., :-1]) * inv_ds
        bs2_sum += float(xp.sum(a2_b * (bs_c * bs_c)))
        del bs_c
    H_links = 0.5 * KAPPA_5D * ds * bs2_sum * dV
    # Gauss G_n = mu_n div_h E_n + kappa*ds*D_s^-(a^2 E_s)_n + delta_{n,Ns} div_h P_int
    G = mu[None, None, None, :] * div4_3d(xp, E, h)
    a2Es = a2_b * Es
    G[..., :-1] += KAPPA_5D * a2Es
    G[..., 1:] -= KAPPA_5D * a2Es
    del a2Es
    divP = d4_axis(xp, P_int, pol_axis, h)
    G[..., -1] += divP
    g_norm = float(xp.sqrt(xp.sum(G * G) * dV))
    rho_norm = float(xp.sqrt(xp.sum(divP * divP) * dV))
    return H_nodes + H_links, g_norm, rho_norm


def run_a1_arm(xp, rung: str, pol: str, N: int, N_s: int, L: float, dt: float, T_end: float, ref_dip: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    pol_axis = 1 if pol == "py" else 2
    cross_axis = 2 if pol == "py" else 1
    b_co_axis = 2 if pol == "py" else 1
    b_sign = +1.0 if pol == "py" else -1.0  # E_y B_z > 0 -> +x; E_z (-B_y) > 0 -> +x

    h = L / N
    sg = build_s_grid(N_s, DELTA_FACE, warped=True)
    ds = sg["ds"]
    a2_mid = xp.asarray(sg["a2_mid"])
    mu = xp.asarray(sg["mu"])
    inv_mu = 1.0 / mu

    coords = -0.5 * L + np.arange(N, dtype=np.float64) * h
    X, Y, Z = np.meshgrid(coords, coords, coords, indexing="ij")
    R = np.sqrt(X**2 + Y**2 + Z**2)
    g_src = xp.asarray(source_spatial_profile(R))

    A = xp.zeros((3, N, N, N, N_s + 1), dtype=xp.float64)
    As = xp.zeros((N, N, N, N_s), dtype=xp.float64)
    E = xp.zeros_like(A)
    Es = xp.zeros_like(As)
    P_int = xp.zeros((N, N, N), dtype=xp.float64)
    W_J = 0.0

    ic = N // 2
    ir1 = ic + int(round(R1_REC / h))
    ir2 = ic + int(round(R2_REC / h))
    assert abs(coords[ir1] - R1_REC) < 1e-12 and abs(coords[ir2] - R2_REC) < 1e-12

    n_steps = int(round(T_end / dt))
    rec_stride = max(1, int(round(0.02 / dt)))
    times_rec = [0.0]
    r1_tr = {"E_co": [0.0], "E_cross": [0.0], "E_long": [0.0], "B_co": [0.0], "E_ax": [0.0]}
    r2_tr = {"E_co": [0.0], "E_cross": [0.0], "E_long": [0.0], "B_co": [0.0], "E_ax": [0.0], "S_x": [0.0], "S_mag": [0.0]}

    H_post_ref = None
    max_H_drift_post = 0.0
    max_g_norm = 0.0
    max_rho_norm = 0.0
    max_bdry_e_t5 = 0.0
    max_face_peak_e = 0.0
    all_finite = True

    accA = xp.empty_like(A)
    accAs = xp.empty_like(As)
    accE = xp.empty_like(E)
    accEs = xp.empty_like(Es)
    tmpA = xp.empty_like(A)
    tmpAs = xp.empty_like(As)
    tmpE = xp.empty_like(E)
    tmpEs = xp.empty_like(Es)
    c6 = dt / 6.0
    c3 = dt / 3.0
    ch = 0.5 * dt

    for step in range(1, n_steps + 1):
        t_now = (step - 1) * dt
        # Stage 1 (exact classical 4th-order RK4, accumulator form)
        kE, kEs, k1P, k1W = _a1_rhs_E(xp, A, As, E, g_src, pol_axis, t_now, h, ds, a2_mid, inv_mu)
        xp.multiply(E, -c6, out=accA); xp.multiply(Es, -c6, out=accAs)
        xp.multiply(kE, c6, out=accE); xp.multiply(kEs, c6, out=accEs)
        xp.multiply(E, -ch, out=tmpA); tmpA += A
        xp.multiply(Es, -ch, out=tmpAs); tmpAs += As
        xp.multiply(kE, ch, out=tmpE); tmpE += E
        xp.multiply(kEs, ch, out=tmpEs); tmpEs += Es
        del kE, kEs

        # Stage 2
        kE, kEs, k2P, k2W = _a1_rhs_E(xp, tmpA, tmpAs, tmpE, g_src, pol_axis, t_now + ch, h, ds, a2_mid, inv_mu)
        accA -= c3 * tmpE; accAs -= c3 * tmpEs
        accE += c3 * kE; accEs += c3 * kEs
        xp.multiply(tmpE, -ch, out=tmpA); tmpA += A
        xp.multiply(tmpEs, -ch, out=tmpAs); tmpAs += As
        xp.multiply(kE, ch, out=tmpE); tmpE += E
        xp.multiply(kEs, ch, out=tmpEs); tmpEs += Es
        del kE, kEs

        # Stage 3
        kE, kEs, k3P, k3W = _a1_rhs_E(xp, tmpA, tmpAs, tmpE, g_src, pol_axis, t_now + ch, h, ds, a2_mid, inv_mu)
        accA -= c3 * tmpE; accAs -= c3 * tmpEs
        accE += c3 * kE; accEs += c3 * kEs
        xp.multiply(tmpE, -dt, out=tmpA); tmpA += A
        xp.multiply(tmpEs, -dt, out=tmpAs); tmpAs += As
        xp.multiply(kE, dt, out=tmpE); tmpE += E
        xp.multiply(kEs, dt, out=tmpEs); tmpEs += Es
        del kE, kEs

        # Stage 4
        kE, kEs, k4P, k4W = _a1_rhs_E(xp, tmpA, tmpAs, tmpE, g_src, pol_axis, t_now + dt, h, ds, a2_mid, inv_mu)
        accA -= c6 * tmpE; accAs -= c6 * tmpEs
        accE += c6 * kE; accEs += c6 * kEs
        del kE, kEs

        A += accA; As += accAs; E += accE; Es += accEs
        P_int += c6 * (k1P + 2.0*k2P + 2.0*k3P + k4P)
        W_J += c6 * (k1W + 2.0*k2W + 2.0*k3W + k4W)

        t_cur = step * dt
        if step % rec_stride == 0 or step == n_steps:
            if not (bool(xp.all(xp.isfinite(E[..., -1]))) and bool(xp.all(xp.isfinite(A[..., -1])))):
                all_finite = False
                break
            times_rec.append(round(t_cur, 6))
            # Visible-face B_face = curl4_3d(A[..., -1])
            E_f = E[..., -1]
            B_f = curl4_3d(xp, A[..., -1], h)
            def _f(v): return float(v)
            # Equatorial +x receivers at (ir1, ic, ic) and (ir2, ic, ic)
            r1_tr["E_co"].append(_f(E_f[pol_axis, ir1, ic, ic]))
            r1_tr["E_cross"].append(_f(E_f[cross_axis, ir1, ic, ic]))
            r1_tr["E_long"].append(_f(E_f[0, ir1, ic, ic]))
            r1_tr["B_co"].append(b_sign * _f(B_f[b_co_axis, ir1, ic, ic]))
            # On-axis along dipole's own axis
            idx_ax1 = (ic, ir1, ic) if pol == "py" else (ic, ic, ir1)
            idx_ax2 = (ic, ir2, ic) if pol == "py" else (ic, ic, ir2)
            r1_tr["E_ax"].append(_f(E_f[pol_axis][idx_ax1]))

            e2 = [_f(E_f[c, ir2, ic, ic]) for c in range(3)]
            b2 = [_f(B_f[c, ir2, ic, ic]) for c in range(3)]
            S2 = [e2[1]*b2[2] - e2[2]*b2[1], e2[2]*b2[0] - e2[0]*b2[2], e2[0]*b2[1] - e2[1]*b2[0]]
            r2_tr["E_co"].append(e2[pol_axis])
            r2_tr["E_cross"].append(e2[cross_axis])
            r2_tr["E_long"].append(e2[0])
            r2_tr["B_co"].append(b_sign * b2[b_co_axis])
            r2_tr["E_ax"].append(_f(E_f[pol_axis][idx_ax2]))
            r2_tr["S_x"].append(S2[0])
            r2_tr["S_mag"].append(math.sqrt(sum(c*c for c in S2)))

            # Energy/Gauss & early boundary check every 0.10
            if step % (5 * rec_stride) == 0 or abs(t_cur - T_OFF) < 0.5 * dt or step == n_steps:
                H_now, g_n, rho_n = a1_energy_and_gauss(xp, A, As, E, Es, P_int, pol_axis, h, ds, a2_mid, mu)
                max_g_norm = max(max_g_norm, g_n)
                max_rho_norm = max(max_rho_norm, rho_n)
                if t_cur >= T_OFF - 1e-6:
                    if H_post_ref is None:
                        H_post_ref = H_now
                    max_H_drift_post = max(max_H_drift_post, abs(H_now - H_post_ref) / max(H_post_ref, 1e-30))
                # Face energy density on x = -L/2 plane (index 0) vs peak
                e_dens_f = 0.5 * (xp.sum(E_f * E_f, axis=0) + xp.sum(B_f * B_f, axis=0))
                max_face_peak_e = max(max_face_peak_e, float(xp.max(e_dens_f)))
                if t_cur <= 5.0 + 1e-6:
                    max_bdry_e_t5 = max(max_bdry_e_t5, float(xp.max(e_dens_f[0, :, :])))

    ts = np.array(times_rec, dtype=np.float64)
    def grms(arr, g):
        m = (ts >= g[0] - 1e-9) & (ts <= g[1] + 1e-9)
        a = np.asarray(arr, dtype=np.float64)[m]
        return float(np.sqrt(np.mean(a * a)))

    e1_rms = grms(r1_tr["E_co"], GATE1); b1_rms = grms(r1_tr["B_co"], GATE1)
    e2_rms = grms(r2_tr["E_co"], GATE2); b2_rms = grms(r2_tr["B_co"], GATE2)
    eb1 = e1_rms / max(b1_rms, 1e-30); eb2 = e2_rms / max(b2_rms, 1e-30)
    tp1, _ = parabolic_peak_time(ts, np.asarray(r1_tr["E_co"]), *GATE1)
    tp2, _ = parabolic_peak_time(ts, np.asarray(r2_tr["E_co"]), *GATE2)
    delay = tp2 - tp1
    i_pk2 = int(np.argmin(np.abs(ts - tp2)))
    poynt_align = r2_tr["S_x"][i_pk2] / max(r2_tr["S_mag"][i_pk2], 1e-30)

    out = {
        "rung": rung, "arm": f"A1_{pol}", "N": N, "N_s": N_s, "L": L, "dt": dt, "T": T_end,
        "all_finite": all_finite, "wall_s": time.perf_counter() - t0,
        "H_post_ref": H_post_ref, "W_J": W_J,
        "energy_drift_post": max_H_drift_post,
        "work_balance_rel": abs(H_post_ref - W_J) / max(H_post_ref, 1e-30) if H_post_ref else 1.0,
        "gauss_rel_max": max_g_norm / max(max_rho_norm, 1e-30),
        "early_bdry_frac_t5": max_bdry_e_t5 / max(max_face_peak_e, 1e-30),
        "cross_pol_ratio": max(grms(r1_tr["E_cross"], GATE1)/max(e1_rms,1e-30), grms(r2_tr["E_cross"], GATE2)/max(e2_rms,1e-30)),
        "long_leak_ratio": max(grms(r1_tr["E_long"], GATE1)/max(e1_rms,1e-30), grms(r2_tr["E_long"], GATE2)/max(e2_rms,1e-30)),
        "poynting_align": poynt_align,
        "E_over_B_r1": eb1, "E_over_B_r2": eb2,
        "imp_rel_err_r1": abs(eb1 - ref_dip["E_over_B_r1"]) / ref_dip["E_over_B_r1"],
        "imp_rel_err_r2": abs(eb2 - ref_dip["E_over_B_r2"]) / ref_dip["E_over_B_r2"],
        "t_peak_r1": tp1, "t_peak_r2": tp2, "peak_delay": delay,
        "delay_rel_err": abs(delay - ref_dip["peak_delay"]) / ref_dip["peak_delay"],
        "axial_over_eq_rms_r1": grms(r1_tr["E_ax"], GATE1) / max(e1_rms, 1e-30),
        "axial_over_eq_rms_r2": grms(r2_tr["E_ax"], GATE2) / max(e2_rms, 1e-30),
        "times_rec": times_rec, "r1_tr": r1_tr, "r2_tr": r2_tr,
    }
    print(f"[{rung} A1_{pol}] E/B=({eb1:.4f},{eb2:.4f}) delay={delay:.4f} (err={out['delay_rel_err']:.3%}) poynt={poynt_align:.6f} gauss={out['gauss_rel_max']:.2e} wall={out['wall_s']:.1f}s", flush=True)
    del A, As, E, Es, accA, accAs, accE, accEs, tmpA, tmpAs, tmpE, tmpEs
    if hasattr(xp, "get_default_memory_pool"):
        xp.get_default_memory_pool().free_all_blocks()
    return out


# ---------------------------------------------------------------------------
# Part A2: (1+1)+1D Multi-k Photon Dispersion & Massive EM KK Spectroscopy
# ---------------------------------------------------------------------------

def run_a2_arm(xp, rung: str, kind: str, Nx: int, N_s: int, Lx: float, dt: float, T_end: float) -> dict[str, Any]:
    t0 = time.perf_counter()
    delta_f = DELTA_FACE if kind == "face" else 0.0
    h = Lx / Nx
    sg = build_s_grid(N_s, delta_f, warped=True)
    ds = sg["ds"]
    a2_mid = xp.asarray(sg["a2_mid"])
    mu = xp.asarray(sg["mu"])
    inv_mu = 1.0 / mu
    psi0 = xp.asarray(sg["psi0"])
    psi1 = xp.asarray(sg["psi1"])

    x = -0.5 * Lx + np.arange(Nx, dtype=np.float64) * h
    gx_np = np.exp(-0.5 * (x / 0.30) ** 2) * smooth_quintic_taper(np.abs(x), 1.05, 1.40)
    gx = xp.asarray(gx_np)

    Ay = xp.zeros((Nx, N_s + 1), dtype=xp.float64)
    Ey = xp.zeros((Nx, N_s + 1), dtype=xp.float64)
    W_J = 0.0

    def rhs(A_, E_, t_):
        # curl(curl A)_y = -D_x(D_x A_y)
        dA = d4_axis(xp, A_, 0, h)
        ddA = d4_axis(xp, dA, 0, h)
        dE = -ddA
        Bs = -(A_[:, 1:] - A_[:, :-1]) / ds
        a2Bs = a2_mid[None, :] * Bs
        dE[:, :-1] += (KAPPA_5D * inv_mu[None, :-1]) * a2Bs
        dE[:, 1:] -= (KAPPA_5D * inv_mu[None, 1:]) * a2Bs
        fp_t = float(fp_env(np.array([t_]))[0])
        dW = 0.0
        if fp_t != 0.0:
            J = fp_t * gx
            dE[:, -1] -= J * inv_mu[-1]
            dW = -float(xp.sum(J * E_[:, -1]) * h)
        return -E_, dE, dW

    def energy(A_, E_):
        Bz = d4_axis(xp, A_, 0, h)
        Bs = -(A_[:, 1:] - A_[:, :-1]) / ds
        Hn = 0.5 * float(xp.sum(mu[None, :] * (E_ * E_ + Bz * Bz)) * h)
        Hl = 0.5 * KAPPA_5D * ds * float(xp.sum(a2_mid[None, :] * (Bs * Bs)) * h)
        return Hn + Hl

    n_steps = int(round(T_end / dt))
    spec_stride = max(1, int(round(0.05 / dt)))
    spec_times = [0.0]
    q0_modes = {str(m): {"re": [0.0], "im": [0.0]} for m in range(1, 9)}
    face_modes = {str(m): {"re": [0.0], "im": [0.0]} for m in range(1, 9)}
    q1_k0 = {"re": [0.0]}
    hid_k0 = {"re": [0.0]}

    # Packet diagnostics over right half x in (0, Lx/2) during t in [4.0, 11.0]
    right_mask = (x > 0.0) & (x < 0.5 * Lx)
    x_r = x[right_mask]
    pkt_ts = []; pkt_xc = []; pkt_e2_sum = 0.0; pkt_b2_sum = 0.0

    H_post_ref = None; max_drift = 0.0; all_finite = True
    def to_np(arr): return xp.asnumpy(arr) if xp is not np else arr

    for step in range(1, n_steps + 1):
        t_now = (step - 1) * dt
        k1A, k1E, k1W = rhs(Ay, Ey, t_now)
        k2A, k2E, k2W = rhs(Ay + 0.5*dt*k1A, Ey + 0.5*dt*k1E, t_now + 0.5*dt)
        k3A, k3E, k3W = rhs(Ay + 0.5*dt*k2A, Ey + 0.5*dt*k2E, t_now + 0.5*dt)
        k4A, k4E, k4W = rhs(Ay + dt*k3A, Ey + dt*k3E, t_now + dt)
        Ay += (dt / 6.0) * (k1A + 2.0*k2A + 2.0*k3A + k4A)
        Ey += (dt / 6.0) * (k1E + 2.0*k2E + 2.0*k3E + k4E)
        W_J += (dt / 6.0) * (k1W + 2.0*k2W + 2.0*k3W + k4W)

        t_cur = step * dt
        if step % spec_stride == 0 or step == n_steps:
            if not bool(xp.all(xp.isfinite(Ey))):
                all_finite = False; break
            spec_times.append(round(t_cur, 6))
            # Pre-decimation M-projection
            q0_E = to_np(xp.sum(Ey * (mu * psi0)[None, :], axis=1))
            q1_E = to_np(xp.sum(Ey * (mu * psi1)[None, :], axis=1))
            f_E = to_np(Ey[:, -1])
            h_E = to_np(Ey[:, 0])
            mean_E = to_np(xp.sum(Ey * mu[None, :], axis=1)) / float(np.sum(sg["mu"]))
            fft_q0 = np.fft.rfft(q0_E) / Nx
            fft_f = np.fft.rfft(f_E) / Nx
            for m in range(1, 9):
                q0_modes[str(m)]["re"].append(float(fft_q0[m].real))
                q0_modes[str(m)]["im"].append(float(fft_q0[m].imag))
                face_modes[str(m)]["re"].append(float(fft_f[m].real))
                face_modes[str(m)]["im"].append(float(fft_f[m].imag))
            q1_k0["re"].append(float(np.mean(q1_E)))
            hid_k0["re"].append(float(np.mean(h_E - mean_E)))

            if 4.0 - 1e-6 <= t_cur <= 11.0 + 1e-6:
                Bz = d4_axis(xp, Ay, 0, h)
                q0_B = to_np(xp.sum(Bz * (mu * psi0)[None, :], axis=1))
                qe_r = q0_E[right_mask]; qb_r = q0_B[right_mask]
                wt_e = qe_r * qe_r + qb_r * qb_r
                s_wt = float(np.sum(wt_e))
                if s_wt > 1e-30:
                    pkt_ts.append(t_cur)
                    pkt_xc.append(float(np.sum(x_r * wt_e) / s_wt))
                    pkt_e2_sum += float(np.sum(qe_r * qe_r))
                    pkt_b2_sum += float(np.sum(qb_r * qb_r))

            if abs(t_cur - T_OFF) < 0.5 * dt or (step % (20 * spec_stride) == 0) or step == n_steps:
                Hn = energy(Ay, Ey)
                if t_cur >= T_OFF - 1e-6:
                    if H_post_ref is None:
                        H_post_ref = Hn
                    max_drift = max(max_drift, abs(Hn - H_post_ref) / max(H_post_ref, 1e-30))

    pkt_speed = float(np.polyfit(np.asarray(pkt_ts), np.asarray(pkt_xc), 1)[0]) if len(pkt_ts) >= 2 else 0.0
    pkt_imp = math.sqrt(pkt_e2_sum / max(pkt_b2_sum, 1e-30))
    out = {
        "rung": rung, "arm": f"A2_{kind}", "Nx": Nx, "N_s": N_s, "Lx": Lx, "dt": dt, "T": T_end,
        "all_finite": all_finite, "wall_s": time.perf_counter() - t0,
        "static_ev": sg["ev"], "H_post_ref": H_post_ref, "W_J": W_J,
        "energy_drift_post": max_drift,
        "work_balance_rel": abs(H_post_ref - W_J) / max(H_post_ref, 1e-30) if H_post_ref else 1.0,
        "pkt_impedance": pkt_imp, "pkt_speed": pkt_speed,
        "spec_times": spec_times, "q0_modes": q0_modes, "face_modes": face_modes,
        "q1_k0": q1_k0, "hid_k0": hid_k0,
    }
    print(f"[{rung} A2_{kind}] imp={pkt_imp:.6f} v_pkt={pkt_speed:.6f} drift={max_drift:.2e} wall={out['wall_s']:.1f}s", flush=True)
    return out


# ---------------------------------------------------------------------------
# Part B2: Emergent 5D Dirichlet KK Mass-Gap Witness (ZERO 4D mass term!)
# ---------------------------------------------------------------------------

def run_b2_arm(xp, rung: str, kind: str, Nx: int, N_s: int, Lx: float, dt: float, T_end: float) -> dict[str, Any]:
    t0 = time.perf_counter()
    warped = (kind == "warped")
    h = Lx / Nx
    sg = build_dirichlet_s_grid(N_s, warped=warped)
    ds = sg["ds"]
    a2_mid = xp.asarray(sg["a2_mid"])  # length N_s
    psi1 = xp.asarray(sg["psi1_int"])  # length N_s - 1
    s_int = sg["s"][1:-1]

    x = -0.5 * Lx + np.arange(Nx, dtype=np.float64) * h
    A0_np = np.exp(-0.5 * (x[:, None] / 0.30) ** 2) * np.exp(-0.5 * (s_int[None, :] / 1.0) ** 2) * np.cos(math.pi * s_int[None, :] / (2.0 * S_HALF))
    A = xp.asarray(A0_np)
    V = xp.zeros_like(A)

    def rhs(A_, V_):
        # Delta_{4,x} A + D_s^-(a^2 D_s^+ A) with Dirichlet endpoints A_0 = A_{Ns} = 0
        acc = lap4_1d(xp, A_, 0, h)
        # fluxes across N_s links: f_0 = (A_1 - 0)/ds, ..., f_{Ns-1} = (0 - A_{Ns-1})/ds
        flux = xp.zeros((Nx, N_s), dtype=xp.float64)
        flux[:, 0] = a2_mid[0] * A_[:, 0] / ds
        flux[:, 1:-1] = a2_mid[1:-1][None, :] * (A_[:, 1:] - A_[:, :-1]) / ds
        flux[:, -1] = -a2_mid[-1] * A_[:, -1] / ds
        acc += (flux[:, 1:] - flux[:, :-1]) / ds
        return V_, acc

    def energy(A_, V_):
        lapA = lap4_1d(xp, A_, 0, h)
        Ek = 0.5 * float(xp.sum(V_ * V_) * h * ds)
        Ex = -0.5 * float(xp.sum(A_ * lapA) * h * ds)
        d0 = A_[:, 0] / ds; dN = -A_[:, -1] / ds; di = (A_[:, 1:] - A_[:, :-1]) / ds
        Es = 0.5 * float((xp.sum(a2_mid[0] * d0 * d0) + xp.sum(a2_mid[-1] * dN * dN) + xp.sum(a2_mid[1:-1][None, :] * di * di)) * h * ds)
        return Ek + Ex + Es

    H0 = energy(A, V)
    n_steps = int(round(T_end / dt))
    spec_stride = max(1, int(round(0.05 / dt)))
    save_ms = [0, 1, 2, 3, 4, 5, 6, 7, 9, 10]
    spec_times = []
    dir1_modes = {str(m): {"re": [], "im": []} for m in save_ms}
    def to_np(arr): return xp.asnumpy(arr) if xp is not np else arr

    def rec(t_c):
        spec_times.append(round(t_c, 6))
        proj = to_np(xp.sum(A * psi1[None, :], axis=1) * ds)
        ff = np.fft.rfft(proj) / Nx
        for m in save_ms:
            dir1_modes[str(m)]["re"].append(float(ff[m].real))
            dir1_modes[str(m)]["im"].append(float(ff[m].imag))

    rec(0.0)
    max_drift = 0.0; all_finite = True
    for step in range(1, n_steps + 1):
        k1A, k1V = rhs(A, V)
        k2A, k2V = rhs(A + 0.5*dt*k1A, V + 0.5*dt*k1V)
        k3A, k3V = rhs(A + 0.5*dt*k2A, V + 0.5*dt*k2V)
        k4A, k4V = rhs(A + dt*k3A, V + dt*k3V)
        A += (dt / 6.0) * (k1A + 2.0*k2A + 2.0*k3A + k4A)
        V += (dt / 6.0) * (k1V + 2.0*k2V + 2.0*k3V + k4V)
        if step % spec_stride == 0 or step == n_steps:
            if not bool(xp.all(xp.isfinite(A))):
                all_finite = False; break
            rec(step * dt)
            if step % (20 * spec_stride) == 0 or step == n_steps:
                max_drift = max(max_drift, abs(energy(A, V) - H0) / max(H0, 1e-30))

    out = {
        "rung": rung, "arm": f"B2_{kind}", "Nx": Nx, "N_s": N_s, "Lx": Lx, "dt": dt, "T": T_end,
        "all_finite": all_finite, "wall_s": time.perf_counter() - t0,
        "static_ev": sg["ev"], "H0": H0, "energy_drift": max_drift,
        "spec_times": spec_times, "dir1_modes": dir1_modes,
    }
    print(f"[{rung} B2_{kind}] static_lam1={sg['ev'][0]:.6f} drift={max_drift:.2e} wall={out['wall_s']:.1f}s", flush=True)
    return out


# ---------------------------------------------------------------------------
# Part B1: Full Constrained Nonlinear 3D P282 Pion KG + Solver-Matched Linear Ref
# ---------------------------------------------------------------------------

def run_b1_arm(xp, rung: str, name: str, N: int, L: float, dt: float, T_end: float, eps: float, m_pi: float, compute_lin_ref: bool = False) -> dict[str, Any]:
    # Import exact verified P282 3D PDE operators (compact Delta_4 + RK4 + eta + Helmholtz-Gauss)
    m13_4_dir = Path(__file__).resolve().parent.parent / "m13_4"
    if str(m13_4_dir) not in sys.path:
        sys.path.insert(0, str(m13_4_dir))
    import m13_4_p282_physics as p282

    t0 = time.perf_counter()
    h = L / N; dV = h**3
    c = -0.5 * L + np.arange(N, dtype=np.float64) * h
    X, Y, Z = np.meshgrid(c, c, c, indexing="ij")
    sig = 0.60
    th1 = eps * np.exp(-(X**2 + Y**2 + Z**2) / (2.0 * sig**2))
    th2 = 0.8 * eps * np.exp(-((X - 0.3)**2 + (Y + 0.2)**2 + (Z - 0.1)**2) / (2.0 * sig**2))
    th3 = 0.7 * eps * np.exp(-((X + 0.2)**2 + (Y - 0.3)**2 + (Z + 0.2)**2) / (2.0 * sig**2))
    tn = np.sqrt(th1**2 + th2**2 + th3**2)
    sc = np.where(tn > 1e-14, np.sin(tn) / np.maximum(tn, 1e-14), 1.0)
    Phi_np = np.stack([np.cos(tn), sc * th1, sc * th2, sc * th3], axis=0)
    P_np = np.zeros_like(Phi_np)
    w_np = np.zeros((3, N, N, N), dtype=np.float64)

    # Exact D_4 FFT Helmholtz-Gauss: (m_V^2 - D.D) w0(0) = g_w B^0(0), E_w(0) = -D w0(0)
    Px0, Py0, Pz0 = p282.grad4_vec(np, Phi_np, h)
    B0_0 = -(1.0 / TWO_PI2) * np.sum(Phi_np * p282.cross4(np, Px0, Py0, Pz0), axis=0)
    freqs = 2.0 * math.pi * np.fft.fftfreq(N, d=h)
    keff = (8.0 * np.sin(freqs * h) - np.sin(2.0 * freqs * h)) / (6.0 * h)
    KX, KY, KZ = np.meshgrid(keff, keff, keff, indexing="ij")
    denom_k = KX**2 + KY**2 + KZ**2 + M_V_P282**2
    w0_np = np.fft.ifftn(np.fft.fftn(GW_P282 * B0_0) / denom_k).real
    Ew_np = -p282.grad4_scalar(np, w0_np, h)
    src0_norm = float(np.linalg.norm(GW_P282 * B0_0))

    # Static t=0 E_4(0)/H(0)
    Gxx = np.sum(Px0*Px0, 0); Gyy = np.sum(Py0*Py0, 0); Gzz = np.sum(Pz0*Pz0, 0)
    Gxy = np.sum(Px0*Py0, 0); Gxz = np.sum(Px0*Pz0, 0); Gyz = np.sum(Py0*Pz0, 0)
    E4_0 = 0.5 * K4_P282 * float(np.sum((Gxx*Gyy - Gxy**2) + (Gxx*Gzz - Gxz**2) + (Gyy*Gzz - Gyz**2)) * dV)

    def eval_H_and_def(Phi_n, P_n, w0_n, w_n, Ew_n):
        Px, Py, Pz = p282.grad4_vec(np, Phi_n, h)
        V, _, gx, gy, gz, gxy, gxz, gyz = p282.solve_M_tangent(np, Phi_n, Px, Py, Pz, P_n, K4_P282)
        lapP = p282.lap4_vec(np, Phi_n, h)
        E_k = 0.5 * float(np.sum(P_n * V) * dV)
        E_2 = -0.5 * float(np.sum(Phi_n * lapP) * dV)
        E_m = (m_pi**2) * float(np.sum(1.0 - Phi_n[0]) * dV)
        E_4 = 0.5 * K4_P282 * float(np.sum((gx*gy - gxy**2) + (gx*gz - gxz**2) + (gy*gz - gyz**2)) * dV)
        Bw = p282.curl4(np, w_n, h)
        E_w = 0.5 * float(np.sum(Ew_n**2 + Bw**2) * dV + (M_V_P282**2) * np.sum(w0_n**2 + np.sum(w_n**2, 0)) * dV)
        B0 = -(1.0 / TWO_PI2) * np.sum(Phi_n * p282.cross4(np, Px, Py, Pz), axis=0)
        G_res = p282.div4(np, Ew_n, h) + (M_V_P282**2) * w0_n - GW_P282 * B0
        G_hat = np.fft.fftn(G_res)
        H_def = float(0.5 * np.sum((np.abs(G_hat)**2) / denom_k) * (dV / (N**3)))
        g_rel = float(np.linalg.norm(G_res) / max(src0_norm, 1e-30))
        return E_k + E_2 + E_m + E_4 + E_w, H_def, g_rel

    H0, Hdef0, _ = eval_H_and_def(Phi_np, P_np, w0_np, w_np, Ew_np)
    E4_frac_0 = E4_0 / H0

    Phi = xp.asarray(Phi_np); P = xp.asarray(P_np); w0 = xp.asarray(w0_np)
    w = xp.asarray(w_np); Ew = xp.asarray(Ew_np)
    gam = xp.zeros((N, N, N), dtype=xp.float64)
    aux = np.zeros(15, dtype=np.float64)

    # Optional solver-matched linear KG evolution on pi_1 / eps (identical Delta_4 & RK4 dt!)
    if compute_lin_ref:
        u_lin = xp.asarray(th1 / eps)
        v_lin = xp.zeros_like(u_lin)

    n_steps = int(round(T_end / dt))
    spec_stride = max(1, int(round(0.05 / dt)))
    spec_times = []
    pi1_modes = {str(m): {"re": [], "im": []} for m in range(8)}
    lin_modes = {str(m): {"re": [], "im": []} for m in range(8)} if compute_lin_ref else None
    def to_np(arr): return xp.asnumpy(arr) if xp is not np else arr

    def rec(t_c):
        spec_times.append(round(t_c, 6))
        # k_m = (2*pi*m/L, 0, 0) -> average over y, z then 1D rfft along x!
        p1_x = to_np(xp.mean(Phi[1], axis=(1, 2)))
        ff = np.fft.rfft(p1_x) / N
        for m in range(8):
            pi1_modes[str(m)]["re"].append(float(ff[m].real))
            pi1_modes[str(m)]["im"].append(float(ff[m].imag))
        if compute_lin_ref:
            l1_x = to_np(xp.mean(u_lin, axis=(1, 2)))
            ffl = np.fft.rfft(l1_x) / N
            for m in range(8):
                lin_modes[str(m)]["re"].append(float(ffl[m].real))
                lin_modes[str(m)]["im"].append(float(ffl[m].imag))

    rec(0.0)
    max_drift = 0.0; max_eta = 0.0; max_hdef = Hdef0 / H0; max_grel = 0.0; all_finite = True

    def b1_rk4_step(Phi_, P_, w0_, w_, Ew_):
        """Self-contained RK4 step forwarding exact m_pi and m_V to p282.compute_rhs across all 4 stages."""
        def _rhs(Ph, Pv, w0v, wv, Ewv):
            dPh, dPv, dw0v, dwv, dEwv, _, kv, et, _ = p282.compute_rhs(
                xp, Ph, Pv, w0v, wv, Ewv, gam, h, K4_P282, GW_P282, m_pi=m_pi, m_V=M_V_P282, shells=None,
            )
            return dPh, dPv, dw0v, dwv, dEwv, et

        k1 = _rhs(Phi_, P_, w0_, w_, Ew_)
        k2 = _rhs(Phi_ + 0.5*dt*k1[0], P_ + 0.5*dt*k1[1], w0_ + 0.5*dt*k1[2], w_ + 0.5*dt*k1[3], Ew_ + 0.5*dt*k1[4])
        k3 = _rhs(Phi_ + 0.5*dt*k2[0], P_ + 0.5*dt*k2[1], w0_ + 0.5*dt*k2[2], w_ + 0.5*dt*k2[3], Ew_ + 0.5*dt*k2[4])
        k4 = _rhs(Phi_ + dt*k3[0], P_ + dt*k3[1], w0_ + dt*k3[2], w_ + dt*k3[3], Ew_ + dt*k3[4])

        Phi_n = Phi_ + (dt / 6.0) * (k1[0] + 2.0*k2[0] + 2.0*k3[0] + k4[0])
        P_n = P_ + (dt / 6.0) * (k1[1] + 2.0*k2[1] + 2.0*k3[1] + k4[1])
        w0_n = w0_ + (dt / 6.0) * (k1[2] + 2.0*k2[2] + 2.0*k3[2] + k4[2])
        w_n = w_ + (dt / 6.0) * (k1[3] + 2.0*k2[3] + 2.0*k3[3] + k4[3])
        Ew_n = Ew_ + (dt / 6.0) * (k1[4] + 2.0*k2[4] + 2.0*k3[4] + k4[4])
        ok_n = all(bool(xp.all(xp.isfinite(a))) for a in (Phi_n, P_n, w0_n, w_n, Ew_n))
        if not ok_n:
            return Phi_n, P_n, w0_n, w_n, Ew_n, 0.0, False
        nrm = xp.sqrt(xp.sum(Phi_n * Phi_n, axis=0, keepdims=True))
        Phi_n = Phi_n / nrm
        P_n = P_n - xp.sum(Phi_n * P_n, axis=0, keepdims=True) * Phi_n
        return Phi_n, P_n, w0_n, w_n, Ew_n, max(k1[5], k2[5], k3[5], k4[5]), True

    for step in range(1, n_steps + 1):
        Phi, P, w0, w, Ew, et, ok = b1_rk4_step(Phi, P, w0, w, Ew)
        if not ok:
            all_finite = False; break
        max_eta = max(max_eta, et)
        if compute_lin_ref:
            def lrhs(u_, v_): return v_, lap4_3d(xp, u_, h, axes=(0, 1, 2)) - (m_pi**2) * u_
            k1u, k1v = lrhs(u_lin, v_lin)
            k2u, k2v = lrhs(u_lin + 0.5*dt*k1u, v_lin + 0.5*dt*k1v)
            k3u, k3v = lrhs(u_lin + 0.5*dt*k2u, v_lin + 0.5*dt*k2v)
            k4u, k4v = lrhs(u_lin + dt*k3u, v_lin + dt*k3v)
            u_lin += (dt / 6.0) * (k1u + 2.0*k2u + 2.0*k3u + k4u)
            v_lin += (dt / 6.0) * (k1v + 2.0*k2v + 2.0*k3v + k4v)

        if step % spec_stride == 0 or step == n_steps:
            rec(step * dt)
            if step % (20 * spec_stride) == 0 or step == n_steps:
                Hn, hdef, grel = eval_H_and_def(to_np(Phi), to_np(P), to_np(w0), to_np(w), to_np(Ew))
                max_drift = max(max_drift, abs(Hn - H0) / H0)
                max_hdef = max(max_hdef, hdef / H0)
                max_grel = max(max_grel, grel)

    lin_resid = None
    if compute_lin_ref:
        # Norms over all 8 recorded modes and all samples (#840 § 4.2)
        num2 = den2 = 0.0
        for m in range(8):
            pr = np.asarray(pi1_modes[str(m)]["re"]) / eps; pi_ = np.asarray(pi1_modes[str(m)]["im"]) / eps
            lr = np.asarray(lin_modes[str(m)]["re"]); li_ = np.asarray(lin_modes[str(m)]["im"])
            num2 += float(np.sum((pr - lr)**2 + (pi_ - li_)**2))
            den2 += float(np.sum(lr**2 + li_**2))
        lin_resid = math.sqrt(num2 / max(den2, 1e-30))

    out = {
        "rung": rung, "arm": name, "N": N, "L": L, "dt": dt, "T": T_end, "eps": eps, "m_pi": m_pi,
        "all_finite": all_finite, "wall_s": time.perf_counter() - t0,
        "H0": H0, "E4_frac_0": E4_frac_0, "energy_drift": max_drift,
        "eta_max": max_eta, "H_defect_max": max_hdef, "gauss_rel_diag_max": max_grel,
        "lin_resid_norm": lin_resid, "spec_times": spec_times, "pi1_modes": pi1_modes,
    }
    print(f"[{rung} {name}] E4/H={E4_frac_0:.2e} drift={max_drift:.2e} eta={max_eta:.2e} hdef={max_hdef:.2e} nl_res={lin_resid} wall={out['wall_s']:.1f}s", flush=True)
    return out


# ---------------------------------------------------------------------------
# Pre-freeze --unit-test (ZERO M13.7 production wave evolution!)
# ---------------------------------------------------------------------------

def run_unit_tests() -> dict[str, Any]:
    # 1. Exact 5D+face A1 discrete energy & machine-precision Gauss law on synthetic 12^3 x 9 grid
    N = 12; N_s = 8; L = 6.0; h = L / N; dt = 0.005
    sg = build_s_grid(N_s, DELTA_FACE, warped=True)
    ds = sg["ds"]; a2_mid = sg["a2_mid"]; mu = sg["mu"]; inv_mu = 1.0 / mu
    c = -0.5 * L + np.arange(N) * h
    X, Y, Z = np.meshgrid(c, c, c, indexing="ij")
    g_src = source_spatial_profile(np.sqrt(X**2 + Y**2 + Z**2))
    A = np.zeros((3, N, N, N, N_s + 1)); As = np.zeros((N, N, N, N_s))
    E = np.zeros_like(A); Es = np.zeros_like(As); P_int = np.zeros((N, N, N)); W_J = 0.0
    max_g = 0.0; max_rho = 0.0
    for step in range(20):
        t = step * dt + 0.2
        k1A, k1As, k1E, k1Es, k1P, k1W = a1_rhs(np, A, As, E, Es, g_src, 1, t, h, ds, a2_mid, mu, inv_mu)
        k2A, k2As, k2E, k2Es, k2P, k2W = a1_rhs(np, A+0.5*dt*k1A, As+0.5*dt*k1As, E+0.5*dt*k1E, Es+0.5*dt*k1Es, g_src, 1, t+0.5*dt, h, ds, a2_mid, mu, inv_mu)
        k3A, k3As, k3E, k3Es, k3P, k3W = a1_rhs(np, A+0.5*dt*k2A, As+0.5*dt*k2As, E+0.5*dt*k2E, Es+0.5*dt*k2Es, g_src, 1, t+0.5*dt, h, ds, a2_mid, mu, inv_mu)
        k4A, k4As, k4E, k4Es, k4P, k4W = a1_rhs(np, A+dt*k3A, As+dt*k3As, E+dt*k3E, Es+dt*k3Es, g_src, 1, t+dt, h, ds, a2_mid, mu, inv_mu)
        A += (dt/6)*(k1A+2*k2A+2*k3A+k4A); As += (dt/6)*(k1As+2*k2As+2*k3As+k4As)
        E += (dt/6)*(k1E+2*k2E+2*k3E+k4E); Es += (dt/6)*(k1Es+2*k2Es+2*k3Es+k4Es)
        P_int += (dt/6)*(k1P+2*k2P+2*k3P+k4P); W_J += (dt/6)*(k1W+2*k2W+2*k3W+k4W)
        Hn, gn, rn = a1_energy_and_gauss(np, A, As, E, Es, P_int, 1, h, ds, a2_mid, mu)
        max_g = max(max_g, gn); max_rho = max(max_rho, rn)
    work_err = abs(Hn - W_J) / max(Hn, 1e-30)
    gauss_rel = max_g / max(max_rho, 1e-30)
    assert gauss_rel < 1e-13 and work_err < 1e-6, f"A1 unit failed: gauss={gauss_rel}, work={work_err}"

    # 2. M-orthogonality of static s-grid eigenvectors
    ortho = abs(float(np.sum(sg["mu"] * sg["psi0"] * sg["psi1"])))
    assert ortho < 1e-14

    # 3. Continuum dipole reference self-check
    ref = compute_continuum_dipole_reference()
    assert abs(ref["E_over_B_r1"] - 0.964) < 0.002 and abs(ref["E_over_B_r2"] - 0.990) < 0.002
    assert abs(ref["peak_delay"] - 1.732) < 0.002 and ref["poynting_sign_r2_peak"] > 0.0

    # 4. Synthetic 16^3 B1 step check confirming m_pi forwarding (m_pi=0 vs 2*m_pi differ cleanly & conserve H)
    b1_u0 = run_b1_arm(np, "UNIT", "u_m0", 16, 6.0, 0.0125, 0.05, 0.02, 0.0, compute_lin_ref=True)
    b1_u2 = run_b1_arm(np, "UNIT", "u_m2", 16, 6.0, 0.0125, 0.05, 0.02, 2.0 * M_PI_P282, compute_lin_ref=False)
    assert b1_u0["all_finite"] and b1_u2["all_finite"]
    assert b1_u0["energy_drift"] < 1e-8 and b1_u2["energy_drift"] < 1e-7
    assert abs(b1_u0["pi1_modes"]["0"]["re"][-1] - b1_u2["pi1_modes"]["0"]["re"][-1]) > 1e-6

    return {
        "a1_12cube_gauss_rel": gauss_rel,
        "a1_12cube_work_rel": work_err,
        "s_grid_M_ortho": ortho,
        "b1_12cube_m0_drift": b1_u0["energy_drift"],
        "b1_12cube_m2_drift": b1_u2["energy_drift"],
        "continuum_dipole_ref": ref,
        "all_passed": True,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--unit-test", action="store_true")
    ap.add_argument("--out-dir", type=Path)
    ap.add_argument("--backend", choices=("cupy", "numpy"), default="cupy")
    args = ap.parse_args()
    if args.unit_test:
        print(json.dumps(run_unit_tests(), indent=2, allow_nan=False))
        return
    if not args.out_dir:
        ap.error("--out-dir required for execution")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    xp = __import__("cupy") if args.backend == "cupy" else np

    t_all = time.perf_counter()
    unit_res = run_unit_tests()
    (args.out_dir / "m13_7_unit_tests.json").write_text(json.dumps(unit_res, indent=2, allow_nan=False) + "\n")
    ref_dip = unit_res["continuum_dipole_ref"]

    runs: dict[str, Any] = {}
    def save_ckpt():
        (args.out_dir / "m13_7_results.json").write_text(
            json.dumps({"continuum_dipole_ref": ref_dip, "runs": runs}, indent=2, allow_nan=False) + "\n"
        )

    # Part A1 (Row 29: 3D+1D dipoles)
    for rung, N, Ns, dt in (("R1", 48, 32, 0.0040), ("R2", 64, 48, 0.0025)):
        for pol in ("py", "pz"):
            runs[f"{rung}_A1_{pol}"] = run_a1_arm(xp, rung, pol, N, Ns, 14.0, dt, 7.0, ref_dip)
            save_ckpt()

    # Part A2 (Row 29: 1D+1D multi-k & massive EM KK)
    for rung, Nx, Ns, dt in (("R1", 256, 64, 0.0020), ("R2", 512, 96, 0.00125)):
        for kind in ("face", "bulk"):
            runs[f"{rung}_A2_{kind}"] = run_a2_arm(xp, rung, kind, Nx, Ns, 32.0, dt, 24.0)
            save_ckpt()

    # Part B1 (Row 30: nonlinear 3D P282 pion KG + mutations)
    for rung, N in (("R1", 48), ("R2", 64)):
        runs[f"{rung}_B1_eps"] = run_b1_arm(xp, rung, "B1_eps", N, 12.0, 0.0125, 24.0, 0.04, M_PI_P282, compute_lin_ref=True)
        save_ckpt()
        runs[f"{rung}_B1_half"] = run_b1_arm(xp, rung, "B1_half", N, 12.0, 0.0125, 24.0, 0.02, M_PI_P282, compute_lin_ref=True)
        save_ckpt()
    runs["R1_B1_m0"] = run_b1_arm(xp, "R1", "B1_m0", 48, 12.0, 0.0125, 24.0, 0.02, 0.0, compute_lin_ref=False)
    save_ckpt()
    runs["R1_B1_m2"] = run_b1_arm(xp, "R1", "B1_m2", 48, 12.0, 0.0125, 24.0, 0.02, 2.0 * M_PI_P282, compute_lin_ref=False)
    save_ckpt()

    # Part B2 (Row 30: emergent 5D Dirichlet KK witness)
    for rung, Nx, Ns, dt in (("R1", 256, 64, 0.0020), ("R2", 384, 96, 0.00125)):
        for kind in ("warped", "flat"):
            runs[f"{rung}_B2_{kind}"] = run_b2_arm(xp, rung, kind, Nx, Ns, 32.0, dt, 24.0)
            save_ckpt()

    print(f"=== M13.7 primary GPU suite complete in {time.perf_counter() - t_all:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
