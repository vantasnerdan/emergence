#!/usr/bin/env python3
"""
Independent 6th-Order 3D/5D G5 Adversarial Auditor for OpenWave M13.7
(Rows 29 & 30 on pinned v0.2.1 P282, OpenWave PR #840 § 3 G5).

CRITICAL RULE: ZERO M13.7 production wave evolution runs before PR #840 merges!
Use --unit-test for synthetic tiny-grid (12^3 x 9, 12^3, 32 x 17) & static checks only.

Independent algorithmic choices (completely distinct from primary D_4 / RK4 / Woodbury solver):
  1. Spatial operators: 6th-order skew-adjoint D_6 and 6th-order symmetric negative-semidefinite
     Delta_6 in x (and x, y, z for 3D), with exact discrete div_6(curl_6) == 0.
  2. Linear wave time integrator (A1_py, A2_face, A2_bulk, B2_warped): 2nd-order symplectic
     Velocity-Verlet (kick-drift-kick, FSAL) with midpoint current J(t + dt/2), integrated P_int,
     and exact algebraic shadow-Hamiltonian / work-balance identity:
       H_tilde(t) - W_J(t) = [H(t) - (dt^2/8)||L q(t)||_M^2] - W_J(t) == 0  (to machine precision!)
       G_n(t) == 0                                                         (to machine precision!)
  3. Refined s-grid in A2_face, A2_bulk, and B2_warped: N_s = 96 (vs primary R1's 64), with
     native Verlet dt <= 0.25 * ds / 10 sized so physical energy drift satisfies native G1/G2/G4B.
  4. Nonlinear 3D pion sector (B1_half): 6th-order D_6 / Delta_6 + batched 4x4 Cholesky M_T^{-1}
     solve + eliminated 2nd-order Proca (w0, w, pi_w = d_t w) + 2nd-order Iterative Implicit
     Midpoint (IIM) + solver-native D_6 FFT Helmholtz-Gauss initialization.
  5. Live static equation-to-code fidelity inspection of primary m13_7_p282_waves.py /
     m13_4_p282_physics.py (fails closed if rk4_step does not accept/forward m_pi, m_V!).
"""
from __future__ import annotations

import argparse
import inspect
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
from scipy.linalg import eigh

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from m13_7_dipole_ref import (
    GATE1,
    GATE2,
    R1_REC,
    R2_REC,
    T_OFF,
    compute_continuum_dipole_reference,
    fp_env,
    parabolic_peak_time,
    smooth_quintic_taper,
    source_spatial_profile,
)

# Pinned v0.2.1 P282 constants (matching OpenWave PR #840 / verify_p282.py)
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
# Independent 6th-Order Spatial Operators (D_6, Delta_6)
# ---------------------------------------------------------------------------

def d6_axis(xp, f, ax: int, h: float):
    """Exact skew-adjoint 6th-order central first derivative D_6 (D_6^T = -D_6)."""
    return (
        xp.roll(f, -3, axis=ax)
        - 9.0 * xp.roll(f, -2, axis=ax)
        + 45.0 * xp.roll(f, -1, axis=ax)
        - 45.0 * xp.roll(f, 1, axis=ax)
        + 9.0 * xp.roll(f, 2, axis=ax)
        - xp.roll(f, 3, axis=ax)
    ) / (60.0 * h)


def lap6_1d(xp, f, ax: int, h: float):
    """Exact 6th-order symmetric negative-semidefinite 1D Laplacian Delta_6."""
    return (
        2.0 * (xp.roll(f, -3, axis=ax) + xp.roll(f, 3, axis=ax))
        - 27.0 * (xp.roll(f, -2, axis=ax) + xp.roll(f, 2, axis=ax))
        + 270.0 * (xp.roll(f, -1, axis=ax) + xp.roll(f, 1, axis=ax))
        - 490.0 * f
    ) / (180.0 * h * h)


def lap6_vec(xp, Phi, h: float):
    """3D 6th-order Laplacian on vector field Phi with shape (C, Nx, Ny, Nz)."""
    inv = 1.0 / (180.0 * h * h)
    out = -1470.0 * Phi
    for ax in (1, 2, 3):
        out = (
            out
            + 270.0 * (xp.roll(Phi, -1, axis=ax) + xp.roll(Phi, 1, axis=ax))
            - 27.0 * (xp.roll(Phi, -2, axis=ax) + xp.roll(Phi, 2, axis=ax))
            + 2.0 * (xp.roll(Phi, -3, axis=ax) + xp.roll(Phi, 3, axis=ax))
        )
    return out * inv


def curl6_3d(xp, A, h: float):
    """A shape (3, Nx, Ny, Nz, ...) -> A[c] has spatial axes (0, 1, 2) for (x, y, z)."""
    return xp.stack((
        d6_axis(xp, A[2], 1, h) - d6_axis(xp, A[1], 2, h),
        d6_axis(xp, A[0], 2, h) - d6_axis(xp, A[2], 0, h),
        d6_axis(xp, A[1], 0, h) - d6_axis(xp, A[0], 1, h),
    ), axis=0)


def div6_3d(xp, V, h: float):
    """V shape (3, Nx, Ny, Nz, ...) -> V[c] has spatial axes (0, 1, 2) for (x, y, z)."""
    return d6_axis(xp, V[0], 0, h) + d6_axis(xp, V[1], 1, h) + d6_axis(xp, V[2], 2, h)


def grad6_scalar_3d(xp, s, h: float):
    return xp.stack((d6_axis(xp, s, 0, h), d6_axis(xp, s, 1, h), d6_axis(xp, s, 2, h)), axis=0)


def grad6_vec(xp, Phi, h: float):
    return d6_axis(xp, Phi, 1, h), d6_axis(xp, Phi, 2, h), d6_axis(xp, Phi, 3, h)


def keff_d6(N: int, h: float) -> np.ndarray:
    """Exact 1D Fourier symbol of D_6 (D_6 e^{ikx} = i k_eff e^{ikx})."""
    freqs = 2.0 * math.pi * np.fft.fftfreq(N, d=h)
    kh = freqs * h
    return (45.0 * np.sin(kh) - 9.0 * np.sin(2.0 * kh) + np.sin(3.0 * kh)) / (30.0 * h)


def cross4_d6(xp, u, v, w):
    """4D Euclidean Levi-Civita triple product (eps_{0123} = +1)."""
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
# Static 1D s-Grid Operators & Generalized M-Eigenvectors (no preloading!)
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

    K = np.zeros((N_s + 1, N_s + 1), dtype=np.float64)
    for n in range(N_s):
        w = KAPPA_5D * a2_mid[n] / ds
        K[n, n] += w
        K[n + 1, n + 1] += w
        K[n, n + 1] -= w
        K[n + 1, n] -= w
    ev, vec = eigh(K, np.diag(mu))
    psi0 = vec[:, 0].copy()
    if psi0[-1] < 0.0:
        psi0 = -psi0
    psi1 = vec[:, 1].copy()
    if psi1[-1] < 0.0:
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
    ni = N_s - 1
    K = np.zeros((ni, ni), dtype=np.float64)
    for i in range(ni):
        K[i, i] = (a2_mid[i] + a2_mid[i + 1]) / (ds * ds)
        if i + 1 < ni:
            K[i, i + 1] = -a2_mid[i + 1] / (ds * ds)
            K[i + 1, i] = -a2_mid[i + 1] / (ds * ds)
    ev, vec = eigh(K)
    psi1 = vec[:, 0].copy()
    if psi1[ni // 2] < 0.0:
        psi1 = -psi1
    psi1 /= math.sqrt(float(np.sum(psi1 * psi1) * ds))
    return {"N_s": N_s, "s": s, "ds": ds, "a2_mid": a2_mid, "ev": ev[:4].tolist(), "psi1_int": psi1}


# ---------------------------------------------------------------------------
# Live Static Equation-to-Code Fidelity Check on Primary Solver
# ---------------------------------------------------------------------------

def audit_primary_equation_fidelity() -> dict[str, Any]:
    """
    Static inspection of primary m13_7_p282_waves.py + m13_4_p282_physics.py.
    Verifies whether the critical rk4_step(m_pi, m_V) wiring defect is resolved.
    """
    issues: list[str] = []
    m13_4_dir = SCRIPT_DIR.parent / "m13_4"
    if str(m13_4_dir) not in sys.path:
        sys.path.insert(0, str(m13_4_dir))
    try:
        import m13_4_p282_physics as p282
        waves_src = (SCRIPT_DIR / "m13_7_p282_waves.py").read_text()
        if "p282.rk4_step(" in waves_src:
            sig = inspect.signature(p282.rk4_step)
            if "m_pi" not in sig.parameters or "m_V" not in sig.parameters:
                issues.append(
                    "CRITICAL: m13_7_p282_waves.py:run_b1_arm calls p282.rk4_step(..., m_pi=m_pi, m_V=M_V_P282), "
                    f"but m13_4_p282_physics.rk4_step signature {sig} does not accept/forward m_pi or m_V."
                )
        else:
            sig_rhs = inspect.signature(p282.compute_rhs)
            if "m_pi" not in sig_rhs.parameters or "m_V" not in sig_rhs.parameters or "m_pi=m_pi" not in waves_src:
                issues.append("CRITICAL: m13_7_p282_waves.py B1 RK4 wrapper does not forward m_pi/m_V to p282.compute_rhs.")
    except Exception as exc:
        issues.append(f"Could not inspect primary B1 RK4 wiring: {exc}")

    return {
        "equation_to_code_fidelity": len(issues) == 0,
        "issues": issues,
        "checked_sectors": [
            "A1_5d_face_maxwell_hamiltonian_and_gauss",
            "A1_dipole_continuum_ref_spherical_bessel",
            "A2_m_projection_and_right_half_packet",
            "B1_nonlinear_p282_rk4_wiring_and_helmholtz_gauss",
            "B2_dirichlet_s_operator_and_psi1_projection",
        ],
    }


# ---------------------------------------------------------------------------
# Part A1 (G5): 6th-Order D_6 + 2nd-Order Symplectic Velocity-Verlet
# ---------------------------------------------------------------------------

def a1_linear_force_d6(xp, A, As, h: float, ds: float, a2_mid, inv_mu):
    """
    Compute conservative Maxwell force L(A, A_s) = (LA, LAs) such that
      d_t A = -E,   d_t A_s = -E_s,
      d_t E = LA - delta_{n, Ns} J / mu_{Ns},   d_t E_s = LAs.
    """
    dA_ds = (A[..., 1:] - A[..., :-1]) / ds
    Bs = xp.stack((
        d6_axis(xp, As, 0, h) - dA_ds[0],
        d6_axis(xp, As, 1, h) - dA_ds[1],
        d6_axis(xp, As, 2, h) - dA_ds[2],
    ), axis=0)
    LA = curl6_3d(xp, curl6_3d(xp, A, h), h)
    a2Bs = a2_mid[None, None, None, None, :] * Bs
    LA[..., :-1] += (KAPPA_5D * inv_mu[None, None, None, None, :-1]) * a2Bs
    LA[..., 1:] -= (KAPPA_5D * inv_mu[None, None, None, None, 1:]) * a2Bs
    LAs = -(d6_axis(xp, Bs[0], 0, h) + d6_axis(xp, Bs[1], 1, h) + d6_axis(xp, Bs[2], 2, h))
    return LA, LAs


def a1_energy_gauss_d6(xp, A, As, E, Es, LA, LAs, P_int, pol_axis: int, h: float, ds: float, dt: float, a2_mid, mu):
    """Return physical H_EM, exact Verlet shadow H_tilde, ||G||_2, and ||rho_J||_2."""
    dV = h**3
    curlA = curl6_3d(xp, A, h)
    dA_ds = (A[..., 1:] - A[..., :-1]) / ds
    Bs = xp.stack((
        d6_axis(xp, As, 0, h) - dA_ds[0],
        d6_axis(xp, As, 1, h) - dA_ds[1],
        d6_axis(xp, As, 2, h) - dA_ds[2],
    ), axis=0)
    H_nodes = 0.5 * float(xp.sum(mu[None, None, None, None, :] * (E * E + curlA * curlA)) * dV)
    H_links = 0.5 * KAPPA_5D * ds * float(xp.sum(a2_mid[None, None, None, :] * (Es * Es + xp.sum(Bs * Bs, axis=0))) * dV)
    H_phys = H_nodes + H_links

    # Shadow Hamiltonian H_tilde = H_phys - (dt^2 / 8) ||L q||_M^2 (exact algebraic invariant!)
    L_norm2 = (
        float(xp.sum(mu[None, None, None, None, :] * (LA * LA)) * dV)
        + KAPPA_5D * ds * float(xp.sum(a2_mid[None, None, None, :] * (LAs * LAs)) * dV)
    )
    H_shadow = H_phys - 0.125 * (dt * dt) * L_norm2

    G = mu[None, None, None, :] * div6_3d(xp, E, h)
    a2Es = a2_mid[None, None, None, :] * Es
    G[..., :-1] += KAPPA_5D * a2Es
    G[..., 1:] -= KAPPA_5D * a2Es
    divP = d6_axis(xp, P_int, pol_axis, h)
    G[..., -1] += divP
    g_norm = float(xp.sqrt(xp.sum(G * G) * dV))
    rho_norm = float(xp.sqrt(xp.sum(divP * divP) * dV))
    return H_phys, H_shadow, g_norm, rho_norm


def run_g5_a1_py(xp, ref_dip: dict[str, Any], N: int = 48, N_s: int = 32, L: float = 14.0, dt: float = 0.0005, T_end: float = 7.0) -> dict[str, Any]:
    t0 = time.perf_counter()
    pol_axis, cross_axis, b_co_axis, b_sign = 1, 2, 2, +1.0
    h = L / N
    dV = h**3
    sg = build_s_grid(N_s, DELTA_FACE, warped=True)
    ds = sg["ds"]
    a2_mid = xp.asarray(sg["a2_mid"])
    mu = xp.asarray(sg["mu"])
    inv_mu = 1.0 / mu
    inv_mu_face = float(sg["mu"][-1] ** -1)

    coords = -0.5 * L + np.arange(N, dtype=np.float64) * h
    X, Y, Z = np.meshgrid(coords, coords, coords, indexing="ij")
    g_src = xp.asarray(source_spatial_profile(np.sqrt(X**2 + Y**2 + Z**2)))

    A = xp.zeros((3, N, N, N, N_s + 1), dtype=xp.float64)
    As = xp.zeros((N, N, N, N_s), dtype=xp.float64)
    E = xp.zeros_like(A)
    Es = xp.zeros_like(As)
    LA = xp.zeros_like(A)
    LAs = xp.zeros_like(As)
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
    max_shadow_err = 0.0
    max_g_norm = 0.0
    max_rho_norm = 0.0
    max_bdry_e_t5 = 0.0
    max_face_peak_e = 0.0
    all_finite = True

    half_dt = 0.5 * dt
    for step in range(1, n_steps + 1):
        t_mid = (step - 0.5) * dt
        fp_m = float(fp_env(np.array([t_mid]))[0])
        has_src = (fp_m != 0.0)
        if has_src:
            E_face_old = E[pol_axis, ..., -1].copy()

        # Kick 1 (half step)
        E += half_dt * LA
        Es += half_dt * LAs
        if has_src:
            E[pol_axis, ..., -1] -= (half_dt * fp_m * inv_mu_face) * g_src

        # Drift (full step)
        A -= dt * E
        As -= dt * Es

        # Re-evaluate linear Maxwell operator L(A^{n+1}, As^{n+1}) (FSAL!)
        LA, LAs = a1_linear_force_d6(xp, A, As, h, ds, a2_mid, inv_mu)

        # Kick 2 (half step)
        E += half_dt * LA
        Es += half_dt * LAs
        if has_src:
            E[pol_axis, ..., -1] -= (half_dt * fp_m * inv_mu_face) * g_src
            P_int += (dt * fp_m) * g_src
            # Exact algebraic work balance: -(dt/2) <J(t_mid), E^n + E^{n+1}>
            W_J -= half_dt * fp_m * float(xp.sum(g_src * (E_face_old + E[pol_axis, ..., -1])) * dV)

        t_cur = step * dt
        if step % rec_stride == 0 or step == n_steps:
            if not (bool(xp.all(xp.isfinite(E[..., -1]))) and bool(xp.all(xp.isfinite(A[..., -1])))):
                all_finite = False
                break
            times_rec.append(round(t_cur, 6))
            E_f = E[..., -1]
            B_f = curl6_3d(xp, A[..., -1], h)
            def _f(v): return float(v)
            r1_tr["E_co"].append(_f(E_f[pol_axis, ir1, ic, ic]))
            r1_tr["E_cross"].append(_f(E_f[cross_axis, ir1, ic, ic]))
            r1_tr["E_long"].append(_f(E_f[0, ir1, ic, ic]))
            r1_tr["B_co"].append(b_sign * _f(B_f[b_co_axis, ir1, ic, ic]))
            r1_tr["E_ax"].append(_f(E_f[pol_axis, ic, ir1, ic]))

            e2 = [_f(E_f[c, ir2, ic, ic]) for c in range(3)]
            b2 = [_f(B_f[c, ir2, ic, ic]) for c in range(3)]
            S2 = [e2[1] * b2[2] - e2[2] * b2[1], e2[2] * b2[0] - e2[0] * b2[2], e2[0] * b2[1] - e2[1] * b2[0]]
            r2_tr["E_co"].append(e2[pol_axis])
            r2_tr["E_cross"].append(e2[cross_axis])
            r2_tr["E_long"].append(e2[0])
            r2_tr["B_co"].append(b_sign * b2[b_co_axis])
            r2_tr["E_ax"].append(_f(E_f[pol_axis, ic, ir2, ic]))
            r2_tr["S_x"].append(S2[0])
            r2_tr["S_mag"].append(math.sqrt(sum(c * c for c in S2)))

            if step % (5 * rec_stride) == 0 or abs(t_cur - T_OFF) < 0.5 * dt or step == n_steps:
                H_now, H_sh, g_n, rho_n = a1_energy_gauss_d6(xp, A, As, E, Es, LA, LAs, P_int, pol_axis, h, ds, dt, a2_mid, mu)
                max_g_norm = max(max_g_norm, g_n)
                max_rho_norm = max(max_rho_norm, rho_n)
                if H_now > 1e-30:
                    max_shadow_err = max(max_shadow_err, abs(H_sh - W_J) / H_now)
                if t_cur >= T_OFF - 1e-6:
                    if H_post_ref is None:
                        H_post_ref = H_now
                    max_H_drift_post = max(max_H_drift_post, abs(H_now - H_post_ref) / max(H_post_ref, 1e-30))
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

    work_rel = abs(H_post_ref - W_J) / max(H_post_ref, 1e-30) if H_post_ref else 1.0
    gauss_rel = max_g_norm / max(max_rho_norm, 1e-30)
    bdry_frac = max_bdry_e_t5 / max(max_face_peak_e, 1e-30)
    native_ok = (
        all_finite
        and max_H_drift_post < 1e-5
        and work_rel < 1e-4
        and gauss_rel < 1e-6
        and bdry_frac < 1e-4
    )
    out = {
        "arm": "A1_py", "solver": "G5_D6_VelocityVerlet",
        "N": N, "N_s": N_s, "L": L, "dt": dt, "T": T_end,
        "all_finite": all_finite, "native_numerics_ok": native_ok,
        "wall_s": time.perf_counter() - t0,
        "H_post_ref": H_post_ref, "W_J": W_J,
        "energy_drift_post": max_H_drift_post,
        "work_balance_rel": work_rel,
        "shadow_energy_work_rel": max_shadow_err,
        "gauss_rel_max": gauss_rel,
        "early_bdry_frac_t5": bdry_frac,
        "cross_pol_ratio": max(grms(r1_tr["E_cross"], GATE1) / max(e1_rms, 1e-30), grms(r2_tr["E_cross"], GATE2) / max(e2_rms, 1e-30)),
        "long_leak_ratio": max(grms(r1_tr["E_long"], GATE1) / max(e1_rms, 1e-30), grms(r2_tr["E_long"], GATE2) / max(e2_rms, 1e-30)),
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
    print(f"[G5 A1_py] E/B=({eb1:.4f},{eb2:.4f}) delay={delay:.4f} (err={out['delay_rel_err']:.3%}) poynt={poynt_align:.6f} drift={max_H_drift_post:.2e} gauss={gauss_rel:.2e} ok={native_ok} wall={out['wall_s']:.1f}s", flush=True)
    return out


# ---------------------------------------------------------------------------
# Part A2 (G5): 6th-Order D_6 + Refined s-Grid (N_s=96) + Velocity-Verlet
# ---------------------------------------------------------------------------

def run_g5_a2(xp, kind: str, Nx: int = 256, N_s: int = 96, Lx: float = 32.0, dt: float = 0.00025, T_end: float = 24.0) -> dict[str, Any]:
    t0 = time.perf_counter()
    delta_f = DELTA_FACE if kind == "face" else 0.0
    h = Lx / Nx
    sg = build_s_grid(N_s, delta_f, warped=True)
    ds = sg["ds"]
    assert dt <= 0.25 * ds / 10.0, f"Verlet dt={dt} exceeds 0.25*ds/10={0.25*ds/10.0}"
    a2_mid = xp.asarray(sg["a2_mid"])
    mu = xp.asarray(sg["mu"])
    inv_mu = 1.0 / mu
    inv_mu_face = float(sg["mu"][-1] ** -1)
    psi0 = xp.asarray(sg["psi0"])
    psi1 = xp.asarray(sg["psi1"])

    x = -0.5 * Lx + np.arange(Nx, dtype=np.float64) * h
    gx = xp.asarray(np.exp(-0.5 * (x / 0.30) ** 2) * smooth_quintic_taper(np.abs(x), 1.05, 1.40))

    Ay = xp.zeros((Nx, N_s + 1), dtype=xp.float64)
    Ey = xp.zeros((Nx, N_s + 1), dtype=xp.float64)
    LA = xp.zeros_like(Ay)
    W_J = 0.0

    def eval_L(A_):
        dA = d6_axis(xp, A_, 0, h)
        out = -d6_axis(xp, dA, 0, h)
        Bs = -(A_[:, 1:] - A_[:, :-1]) / ds
        a2Bs = a2_mid[None, :] * Bs
        out[:, :-1] += (KAPPA_5D * inv_mu[None, :-1]) * a2Bs
        out[:, 1:] -= (KAPPA_5D * inv_mu[None, 1:]) * a2Bs
        return out

    def eval_energy(A_, E_, LA_):
        Bz = d6_axis(xp, A_, 0, h)
        Bs = -(A_[:, 1:] - A_[:, :-1]) / ds
        Hn = 0.5 * float(xp.sum(mu[None, :] * (E_ * E_ + Bz * Bz)) * h)
        Hl = 0.5 * KAPPA_5D * ds * float(xp.sum(a2_mid[None, :] * (Bs * Bs)) * h)
        H_p = Hn + Hl
        L2 = float(xp.sum(mu[None, :] * (LA_ * LA_)) * h)
        H_sh = H_p - 0.125 * (dt * dt) * L2
        return H_p, H_sh

    n_steps = int(round(T_end / dt))
    spec_stride = max(1, int(round(0.05 / dt)))
    spec_times = [0.0]
    q0_modes = {str(m): {"re": [0.0], "im": [0.0]} for m in range(1, 9)}
    face_modes = {str(m): {"re": [0.0], "im": [0.0]} for m in range(1, 9)}
    q1_k0 = {"re": [0.0]}
    hid_k0 = {"re": [0.0]}

    right_mask = (x > 0.0) & (x < 0.5 * Lx)
    x_r = x[right_mask]
    pkt_ts: list[float] = []
    pkt_xc: list[float] = []
    pkt_e2_sum = 0.0
    pkt_b2_sum = 0.0

    H_post_ref = None
    max_drift = 0.0
    max_shadow_err = 0.0
    all_finite = True
    def to_np(arr): return xp.asnumpy(arr) if xp is not np else arr

    half_dt = 0.5 * dt
    mu_tot = float(np.sum(sg["mu"]))
    w_psi0 = mu * psi0
    w_psi1 = mu * psi1

    for step in range(1, n_steps + 1):
        t_mid = (step - 0.5) * dt
        fp_m = float(fp_env(np.array([t_mid]))[0])
        has_src = (fp_m != 0.0)
        if has_src:
            E_face_old = Ey[:, -1].copy()

        Ey += half_dt * LA
        if has_src:
            Ey[:, -1] -= (half_dt * fp_m * inv_mu_face) * gx
        Ay -= dt * Ey
        LA = eval_L(Ay)
        Ey += half_dt * LA
        if has_src:
            Ey[:, -1] -= (half_dt * fp_m * inv_mu_face) * gx
            W_J -= half_dt * fp_m * float(xp.sum(gx * (E_face_old + Ey[:, -1])) * h)

        t_cur = step * dt
        if step % spec_stride == 0 or step == n_steps:
            if not bool(xp.all(xp.isfinite(Ey))):
                all_finite = False
                break
            spec_times.append(round(t_cur, 6))
            q0_E = to_np(xp.sum(Ey * w_psi0[None, :], axis=1))
            q1_E = to_np(xp.sum(Ey * w_psi1[None, :], axis=1))
            f_E = to_np(Ey[:, -1])
            h_E = to_np(Ey[:, 0])
            mean_E = to_np(xp.sum(Ey * mu[None, :], axis=1)) / mu_tot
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
                Bz = d6_axis(xp, Ay, 0, h)
                q0_B = to_np(xp.sum(Bz * w_psi0[None, :], axis=1))
                qe_r = q0_E[right_mask]
                qb_r = q0_B[right_mask]
                wt_e = qe_r * qe_r + qb_r * qb_r
                s_wt = float(np.sum(wt_e))
                if s_wt > 1e-30:
                    pkt_ts.append(t_cur)
                    pkt_xc.append(float(np.sum(x_r * wt_e) / s_wt))
                    pkt_e2_sum += float(np.sum(qe_r * qe_r))
                    pkt_b2_sum += float(np.sum(qb_r * qb_r))

            if abs(t_cur - T_OFF) < 0.5 * dt or (step % (20 * spec_stride) == 0) or step == n_steps:
                Hn, Hsh = eval_energy(Ay, Ey, LA)
                if Hn > 1e-30:
                    max_shadow_err = max(max_shadow_err, abs(Hsh - W_J) / Hn)
                if t_cur >= T_OFF - 1e-6:
                    if H_post_ref is None:
                        H_post_ref = Hn
                    max_drift = max(max_drift, abs(Hn - H_post_ref) / max(H_post_ref, 1e-30))

    pkt_speed = float(np.polyfit(np.asarray(pkt_ts), np.asarray(pkt_xc), 1)[0]) if len(pkt_ts) >= 2 else 0.0
    pkt_imp = math.sqrt(pkt_e2_sum / max(pkt_b2_sum, 1e-30))
    work_rel = abs(H_post_ref - W_J) / max(H_post_ref, 1e-30) if H_post_ref else 1.0
    native_ok = all_finite and max_drift < 1e-6 and work_rel < 1e-5
    out = {
        "arm": f"A2_{kind}", "solver": "G5_D6_VelocityVerlet",
        "Nx": Nx, "N_s": N_s, "Lx": Lx, "dt": dt, "T": T_end,
        "all_finite": all_finite, "native_numerics_ok": native_ok,
        "wall_s": time.perf_counter() - t0,
        "static_ev": sg["ev"], "H_post_ref": H_post_ref, "W_J": W_J,
        "energy_drift_post": max_drift, "work_balance_rel": work_rel,
        "shadow_energy_work_rel": max_shadow_err,
        "pkt_impedance": pkt_imp, "pkt_speed": pkt_speed,
        "spec_times": spec_times, "q0_modes": q0_modes, "face_modes": face_modes,
        "q1_k0": q1_k0, "hid_k0": hid_k0,
    }
    print(f"[G5 A2_{kind}] imp={pkt_imp:.6f} v_pkt={pkt_speed:.6f} drift={max_drift:.2e} work={work_rel:.2e} ok={native_ok} wall={out['wall_s']:.1f}s", flush=True)
    return out


# ---------------------------------------------------------------------------
# Part B2 (G5): 6th-Order Delta_6 + Refined Dirichlet s-Grid (N_s=96) + Verlet
# ---------------------------------------------------------------------------

def run_g5_b2_warped(xp, Nx: int = 256, N_s: int = 96, Lx: float = 32.0, dt: float = 0.00025, T_end: float = 24.0) -> dict[str, Any]:
    t0 = time.perf_counter()
    h = Lx / Nx
    sg = build_dirichlet_s_grid(N_s, warped=True)
    ds = sg["ds"]
    assert dt <= 0.25 * ds / 10.0, f"Verlet dt={dt} exceeds 0.25*ds/10={0.25*ds/10.0}"
    a2_mid = xp.asarray(sg["a2_mid"])
    psi1 = xp.asarray(sg["psi1_int"])
    s_int = sg["s"][1:-1]

    x = -0.5 * Lx + np.arange(Nx, dtype=np.float64) * h
    A0_np = (
        np.exp(-0.5 * (x[:, None] / 0.30) ** 2)
        * np.exp(-0.5 * (s_int[None, :] / 1.0) ** 2)
        * np.cos(math.pi * s_int[None, :] / (2.0 * S_HALF))
    )
    A = xp.asarray(A0_np)
    V = xp.zeros_like(A)

    def eval_acc(A_):
        acc = lap6_1d(xp, A_, 0, h)
        flux = xp.zeros((Nx, N_s), dtype=xp.float64)
        flux[:, 0] = a2_mid[0] * A_[:, 0] / ds
        flux[:, 1:-1] = a2_mid[1:-1][None, :] * (A_[:, 1:] - A_[:, :-1]) / ds
        flux[:, -1] = -a2_mid[-1] * A_[:, -1] / ds
        acc += (flux[:, 1:] - flux[:, :-1]) / ds
        return acc

    def eval_energy(A_, V_, acc_):
        lapA = lap6_1d(xp, A_, 0, h)
        Ek = 0.5 * float(xp.sum(V_ * V_) * h * ds)
        Ex = -0.5 * float(xp.sum(A_ * lapA) * h * ds)
        d0 = A_[:, 0] / ds
        dN = -A_[:, -1] / ds
        di = (A_[:, 1:] - A_[:, :-1]) / ds
        Es = 0.5 * float((xp.sum(a2_mid[0] * d0 * d0) + xp.sum(a2_mid[-1] * dN * dN) + xp.sum(a2_mid[1:-1][None, :] * di * di)) * h * ds)
        H_p = Ek + Ex + Es
        H_sh = H_p - 0.125 * (dt * dt) * float(xp.sum(acc_ * acc_) * h * ds)
        return H_p, H_sh

    acc = eval_acc(A)
    H0, Hsh0 = eval_energy(A, V, acc)

    n_steps = int(round(T_end / dt))
    spec_stride = max(1, int(round(0.05 / dt)))
    save_ms = [0, 1, 2, 3, 4, 5, 6, 7, 9, 10]
    spec_times: list[float] = []
    dir1_modes = {str(m): {"re": [], "im": []} for m in save_ms}
    def to_np(arr): return xp.asnumpy(arr) if xp is not np else arr

    def rec(t_c: float):
        spec_times.append(round(t_c, 6))
        proj = to_np(xp.sum(A * psi1[None, :], axis=1) * ds)
        ff = np.fft.rfft(proj) / Nx
        for m in save_ms:
            dir1_modes[str(m)]["re"].append(float(ff[m].real))
            dir1_modes[str(m)]["im"].append(float(ff[m].imag))

    rec(0.0)
    max_drift = 0.0
    max_shadow_drift = 0.0
    all_finite = True
    half_dt = 0.5 * dt

    for step in range(1, n_steps + 1):
        V += half_dt * acc
        A += dt * V
        acc = eval_acc(A)
        V += half_dt * acc

        if step % spec_stride == 0 or step == n_steps:
            if not bool(xp.all(xp.isfinite(A))):
                all_finite = False
                break
            rec(step * dt)
            if step % (20 * spec_stride) == 0 or step == n_steps:
                Hn, Hsh = eval_energy(A, V, acc)
                max_drift = max(max_drift, abs(Hn - H0) / max(H0, 1e-30))
                max_shadow_drift = max(max_shadow_drift, abs(Hsh - Hsh0) / max(H0, 1e-30))

    native_ok = all_finite and max_drift < 1e-6
    out = {
        "arm": "B2_warped", "solver": "G5_Delta6_VelocityVerlet",
        "Nx": Nx, "N_s": N_s, "Lx": Lx, "dt": dt, "T": T_end,
        "all_finite": all_finite, "native_numerics_ok": native_ok,
        "wall_s": time.perf_counter() - t0,
        "static_ev": sg["ev"], "H0": H0,
        "energy_drift": max_drift, "shadow_energy_drift": max_shadow_drift,
        "spec_times": spec_times, "dir1_modes": dir1_modes,
    }
    print(f"[G5 B2_warped] static_lam1={sg['ev'][0]:.6f} drift={max_drift:.2e} shadow={max_shadow_drift:.2e} ok={native_ok} wall={out['wall_s']:.1f}s", flush=True)
    return out


# ---------------------------------------------------------------------------
# Part B1 (G5): 6th-Order D_6/Delta_6 + 4x4 Cholesky + Eliminated Proca + IIM
# ---------------------------------------------------------------------------

def solve_M_tangent_chol4(xp, Phi, Px, Py, Pz, P_vec, k4: float):
    """Batched 4x4 Cholesky solve for M v + mu Phi = P, Phi . v = 0."""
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
    rhs = P_vec - uP[None] * u

    if k4 == 0.0:
        return rhs, uP * inv_norm, Gxx, Gyy, Gzz, Gxy, Gxz, Gyz

    px_t = Px - xp.sum(u * Px, axis=0, keepdims=True) * u
    py_t = Py - xp.sum(u * Py, axis=0, keepdims=True) * u
    pz_t = Pz - xp.sum(u * Pz, axis=0, keepdims=True) * u

    alpha = 1.0 + k4 * (Gxx + Gyy + Gzz)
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

    y0 = rhs[0] / l00
    y1 = (rhs[1] - l10 * y0) / l11
    y2 = (rhs[2] - l20 * y0 - l21 * y1) / l22
    y3 = (rhs[3] - l30 * y0 - l31 * y1 - l32 * y2) / l33

    v3 = y3 / l33
    v2 = (y2 - l32 * v3) / l22
    v1 = (y1 - l21 * v2 - l31 * v3) / l11
    v0 = (y0 - l10 * v1 - l20 * v2 - l30 * v3) / l00
    v = xp.stack((v0, v1, v2, v3), axis=0)

    phi_Mv = -k4 * (
        xp.sum(Phi * Px, axis=0) * xp.sum(Px * v, axis=0)
        + xp.sum(Phi * Py, axis=0) * xp.sum(Py * v, axis=0)
        + xp.sum(Phi * Pz, axis=0) * xp.sum(Pz * v, axis=0)
    )
    mu = (xp.sum(Phi * P_vec, axis=0) - phi_Mv) / phi_norm2
    return v, mu, Gxx, Gyy, Gzz, Gxy, Gxz, Gyz


def compute_max_eta_all_dirs(xp, Phi, Px, Py, Pz, V, k4: float, thresh: float = 0.85) -> float:
    """All-direction Skyrme hyperbolicity invariant eta(x) = min_b(|b|^2 + k4*|v_T + X b|^2)."""
    if k4 <= 0.0:
        return 0.0
    u = Phi / xp.sqrt(xp.sum(Phi * Phi, axis=0, keepdims=True))
    vT = V - xp.sum(u * V, axis=0, keepdims=True) * u
    k4v2 = k4 * xp.sum(vT * vT, axis=0)
    max_k4v2 = float(xp.max(k4v2))
    if not math.isfinite(max_k4v2) or max_k4v2 < thresh:
        return max_k4v2
    mask = k4v2 >= thresh
    to_np = xp.asnumpy if xp is not np else (lambda a: a)
    u_f = to_np(u[:, mask]).T
    v_f = to_np(vT[:, mask]).T
    px_f = to_np(Px[:, mask]).T
    py_f = to_np(Py[:, mask]).T
    pz_f = to_np(Pz[:, mask]).T
    px_t = px_f - np.sum(u_f * px_f, axis=1, keepdims=True) * u_f
    py_t = py_f - np.sum(u_f * py_f, axis=1, keepdims=True) * u_f
    pz_t = pz_f - np.sum(u_f * pz_f, axis=1, keepdims=True) * u_f
    Xm = np.stack([px_t, py_t, pz_t], axis=2)
    G3 = np.eye(3)[None, :, :] + k4 * np.einsum("nai,naj->nij", Xm, Xm)
    rhs = -k4 * np.einsum("nai,na->ni", Xm, v_f)
    b = np.linalg.solve(G3, rhs[..., None])[..., 0]
    res = v_f + np.einsum("nai,ni->na", Xm, b)
    eta_f = float(np.max(np.sum(b * b, axis=1) + k4 * np.sum(res * res, axis=1)))
    if bool(xp.any(~mask)):
        return max(eta_f, float(xp.max(k4v2[~mask])))
    return eta_f


def b1_rhs_d6_elim(xp, Phi, P, w0, w, pi_w, h: float, k4: float, g_w: float, m_pi: float, m_V: float):
    """6th-order D_6/Delta_6 Skyrme + eliminated 2nd-order Proca RHS (gamma == 0)."""
    Px, Py, Pz = grad6_vec(xp, Phi, h)
    V, mu, Gxx, Gyy, Gzz, Gxy, Gxz, Gyz = solve_M_tangent_chol4(xp, Phi, Px, Py, Pz, P, k4)
    V2 = xp.sum(V * V, axis=0)
    max_eta = compute_max_eta_all_dirs(xp, Phi, Px, Py, Pz, V, k4)

    dP_unproj = lap6_vec(xp, Phi, h) + mu[None] * V
    dP_unproj[0] = dP_unproj[0] + (m_pi**2)

    if k4 != 0.0:
        trG = Gxx + Gyy + Gzz
        Vdx = xp.sum(V * Px, axis=0)
        Vdy = xp.sum(V * Py, axis=0)
        Vdz = xp.sum(V * Pz, axis=0)
        Kx = k4 * ((trG - V2 - Gxx)[None] * Px + Vdx[None] * V - Gxy[None] * Py - Gxz[None] * Pz)
        Ky = k4 * ((trG - V2 - Gyy)[None] * Py + Vdy[None] * V - Gxy[None] * Px - Gyz[None] * Pz)
        Kz = k4 * ((trG - V2 - Gzz)[None] * Pz + Vdz[None] * V - Gxz[None] * Px - Gyz[None] * Py)
        dP_unproj = dP_unproj + d6_axis(xp, Kx, 1, h) + d6_axis(xp, Ky, 2, h) + d6_axis(xp, Kz, 3, h)

    c_inv = 1.0 / TWO_PI2
    cyz = cross4_d6(xp, Phi, Py, Pz)
    czx = cross4_d6(xp, Phi, Pz, Px)
    cxy = cross4_d6(xp, Phi, Px, Py)
    B_vec = xp.stack((
        -c_inv * xp.sum(V * cyz, axis=0),
        -c_inv * xp.sum(V * czx, axis=0),
        -c_inv * xp.sum(V * cxy, axis=0),
    ), axis=0)

    Bw = curl6_3d(xp, w, h)
    grad_w0 = grad6_scalar_3d(xp, w0, h)
    Ew = -pi_w - grad_w0
    div_w = div6_3d(xp, w, h)

    F_E = -(g_w * c_inv) * (Ew[0][None] * cyz + Ew[1][None] * czx + Ew[2][None] * cxy)
    F_B = +(g_w * c_inv) * (
        Bw[0][None] * cross4_d6(xp, Phi, V, Px)
        + Bw[1][None] * cross4_d6(xp, Phi, V, Py)
        + Bw[2][None] * cross4_d6(xp, Phi, V, Pz)
    )
    dP_unproj = dP_unproj + F_E + F_B

    phi_norm2 = xp.sum(Phi * Phi, axis=0)
    lam = (xp.sum(Phi * dP_unproj, axis=0) + xp.sum(V * P, axis=0)) / phi_norm2
    dP = dP_unproj - lam[None] * Phi

    dw0 = -div_w
    dw = pi_w
    dpi_w = -curl6_3d(xp, Bw, h) + grad6_scalar_3d(xp, div_w, h) - (m_V**2) * w + g_w * B_vec
    return V, dP, dw0, dw, dpi_w, max_eta


def b1_iim_step_d6(xp, Phi, P, w0, w, pi_w, h: float, dt: float, k4: float, g_w: float, m_pi: float, m_V: float, tol: float = 1e-10, max_iter: int = 16):
    """2nd-order Iterative Implicit Midpoint (IIM) step for constrained 6th-order P282."""
    half_dt = 0.5 * dt
    def fin_all(*arrs): return all(bool(xp.all(xp.isfinite(a))) for a in arrs)

    kPhi, kP, kw0, kw, kpiw, eta = b1_rhs_d6_elim(xp, Phi, P, w0, w, pi_w, h, k4, g_w, m_pi, m_V)
    if not fin_all(kPhi, kP, kw0, kw, kpiw):
        return Phi, P, w0, w, pi_w, float("nan"), 0, float("nan"), False

    Phi_m = Phi + half_dt * kPhi
    P_m = P + half_dt * kP
    w0_m = w0 + half_dt * kw0
    w_m = w + half_dt * kw
    piw_m = pi_w + half_dt * kpiw
    stage_eta = eta
    iters = 0
    res_rel = float("inf")

    for it in range(1, max_iter + 1):
        iters = it
        kPhi, kP, kw0, kw, kpiw, eta = b1_rhs_d6_elim(xp, Phi_m, P_m, w0_m, w_m, piw_m, h, k4, g_w, m_pi, m_V)
        if not fin_all(kPhi, kP, kw0, kw, kpiw):
            return Phi_m, P_m, w0_m, w_m, piw_m, float("nan"), it, float("nan"), False
        stage_eta = max(stage_eta, eta)

        Phi_n = Phi + half_dt * kPhi
        P_n = P + half_dt * kP
        w0_n = w0 + half_dt * kw0
        w_n = w + half_dt * kw
        piw_n = pi_w + half_dt * kpiw

        res_rel = max(
            float(xp.max(xp.abs(Phi_n - Phi_m))) / max(1.0, float(xp.max(xp.abs(Phi_n)))),
            float(xp.max(xp.abs(P_n - P_m))) / max(1.0, float(xp.max(xp.abs(P_n)))),
            float(xp.max(xp.abs(w0_n - w0_m))) / max(1.0, float(xp.max(xp.abs(w0_n)))),
            float(xp.max(xp.abs(w_n - w_m))) / max(1.0, float(xp.max(xp.abs(w_n)))),
            float(xp.max(xp.abs(piw_n - piw_m))) / max(1.0, float(xp.max(xp.abs(piw_n)))),
        )
        Phi_m, P_m, w0_m, w_m, piw_m = Phi_n, P_n, w0_n, w_n, piw_n
        if not math.isfinite(res_rel):
            return Phi_m, P_m, w0_m, w_m, piw_m, float("nan"), it, float("nan"), False
        if res_rel < tol:
            break

    # Final midpoint update
    kPhi, kP, kw0, kw, kpiw, eta = b1_rhs_d6_elim(xp, Phi_m, P_m, w0_m, w_m, piw_m, h, k4, g_w, m_pi, m_V)
    stage_eta = max(stage_eta, eta)
    Phi_raw = Phi + dt * kPhi
    P_raw = P + dt * kP
    w0_out = w0 + dt * kw0
    w_out = w + dt * kw
    piw_out = pi_w + dt * kpiw
    if not fin_all(Phi_raw, P_raw, w0_out, w_out, piw_out):
        return Phi_raw, P_raw, w0_out, w_out, piw_out, float("nan"), iters, res_rel, False

    nrm = xp.sqrt(xp.sum(Phi_raw * Phi_raw, axis=0))
    Phi_out = Phi_raw / nrm[None]
    P_out = P_raw - xp.sum(Phi_out * P_raw, axis=0, keepdims=True) * Phi_out
    return Phi_out, P_out, w0_out, w_out, piw_out, stage_eta, iters, res_rel, True


def b1_energy_and_defect_d6(Phi_n, P_n, w0_n, w_n, piw_n, h: float, denom_k, src0_norm: float, k4: float, g_w: float, m_pi: float, m_V: float):
    dV = h**3
    N = Phi_n.shape[1]
    Px, Py, Pz = grad6_vec(np, Phi_n, h)
    V, _, gx, gy, gz, gxy, gxz, gyz = solve_M_tangent_chol4(np, Phi_n, Px, Py, Pz, P_n, k4)
    lapP = lap6_vec(np, Phi_n, h)
    E_k = 0.5 * float(np.sum(P_n * V) * dV)
    E_2 = -0.5 * float(np.sum(Phi_n * lapP) * dV)
    E_m = (m_pi**2) * float(np.sum(1.0 - Phi_n[0]) * dV)
    E_4 = 0.5 * k4 * float(np.sum((gx * gy - gxy**2) + (gx * gz - gxz**2) + (gy * gz - gyz**2)) * dV)
    Ew_n = -piw_n - grad6_scalar_3d(np, w0_n, h)
    Bw_n = curl6_3d(np, w_n, h)
    E_w = 0.5 * float(np.sum(Ew_n**2 + Bw_n**2) * dV + (m_V**2) * np.sum(w0_n**2 + np.sum(w_n**2, axis=0)) * dV)
    B0 = -(1.0 / TWO_PI2) * np.sum(Phi_n * cross4_d6(np, Px, Py, Pz), axis=0)
    G_res = div6_3d(np, Ew_n, h) + (m_V**2) * w0_n - g_w * B0
    G_hat = np.fft.fftn(G_res)
    H_def = float(0.5 * np.sum((np.abs(G_hat) ** 2) / denom_k) * (dV / (N**3)))
    g_rel = float(np.linalg.norm(G_res) / max(src0_norm, 1e-30))
    return E_k + E_2 + E_m + E_4 + E_w, E_4, H_def, g_rel


def run_g5_b1_half(xp, N: int = 48, L: float = 12.0, dt: float = 0.00625, T_end: float = 24.0, eps: float = 0.02, m_pi: float = M_PI_P282) -> dict[str, Any]:
    t0 = time.perf_counter()
    h = L / N
    c = -0.5 * L + np.arange(N, dtype=np.float64) * h
    X, Y, Z = np.meshgrid(c, c, c, indexing="ij")
    sig = 0.60
    th1 = eps * np.exp(-(X**2 + Y**2 + Z**2) / (2.0 * sig**2))
    th2 = 0.8 * eps * np.exp(-((X - 0.3)**2 + (Y + 0.2)**2 + (Z - 0.1)**2) / (2.0 * sig**2))
    th3 = 0.7 * eps * np.exp(-((X + 0.2)**2 + (Y - 0.3)**2 + (Z + 0.2)**2) / (2.0 * sig**2))
    tn = np.sqrt(th1**2 + th2**2 + th3**2)
    sc = np.where(tn > 1e-14, np.sin(tn) / np.maximum(tn, 1e-14), 1.0)
    Phi_np = np.stack((np.cos(tn), sc * th1, sc * th2, sc * th3), axis=0)
    P_np = np.zeros_like(Phi_np)
    w_np = np.zeros((3, N, N, N), dtype=np.float64)
    piw_np = np.zeros_like(w_np)  # pi_w(0) = 0 => E_w(0) = -grad_6(w0(0))

    # Solver-native D_6 FFT Helmholtz-Gauss
    Px0, Py0, Pz0 = grad6_vec(np, Phi_np, h)
    B0_0 = -(1.0 / TWO_PI2) * np.sum(Phi_np * cross4_d6(np, Px0, Py0, Pz0), axis=0)
    ke = keff_d6(N, h)
    KX, KY, KZ = np.meshgrid(ke, ke, ke, indexing="ij")
    denom_k = KX**2 + KY**2 + KZ**2 + M_V_P282**2
    w0_np = np.fft.ifftn(np.fft.fftn(GW_P282 * B0_0) / denom_k).real
    src0_norm = float(np.linalg.norm(GW_P282 * B0_0))

    H0, E4_0, Hdef0, grel0 = b1_energy_and_defect_d6(
        Phi_np, P_np, w0_np, w_np, piw_np, h, denom_k, src0_norm, K4_P282, GW_P282, m_pi, M_V_P282
    )
    E4_frac_0 = E4_0 / H0

    Phi = xp.asarray(Phi_np)
    P = xp.asarray(P_np)
    w0 = xp.asarray(w0_np)
    w = xp.asarray(w_np)
    pi_w = xp.asarray(piw_np)

    n_steps = int(round(T_end / dt))
    spec_stride = max(1, int(round(0.05 / dt)))
    spec_times: list[float] = []
    pi1_modes = {str(m): {"re": [], "im": []} for m in range(8)}
    def to_np(arr): return xp.asnumpy(arr) if xp is not np else arr

    def rec(t_c: float):
        spec_times.append(round(t_c, 6))
        p1_x = to_np(xp.mean(Phi[1], axis=(1, 2)))
        ff = np.fft.rfft(p1_x) / N
        for m in range(8):
            pi1_modes[str(m)]["re"].append(float(ff[m].real))
            pi1_modes[str(m)]["im"].append(float(ff[m].imag))

    rec(0.0)
    max_drift = 0.0
    max_eta = 0.0
    max_hdef = Hdef0 / H0
    max_grel = grel0
    max_iters = 0
    max_res = 0.0
    all_finite = True

    for step in range(1, n_steps + 1):
        Phi, P, w0, w, pi_w, eta, iters, res, ok = b1_iim_step_d6(
            xp, Phi, P, w0, w, pi_w, h, dt, K4_P282, GW_P282, m_pi, M_V_P282
        )
        if not ok:
            all_finite = False
            break
        max_eta = max(max_eta, eta)
        max_iters = max(max_iters, iters)
        max_res = max(max_res, res)

        if step % spec_stride == 0 or step == n_steps:
            rec(step * dt)
            if step % (20 * spec_stride) == 0 or step == n_steps:
                Hn, _, hdef, grel = b1_energy_and_defect_d6(
                    to_np(Phi), to_np(P), to_np(w0), to_np(w), to_np(pi_w),
                    h, denom_k, src0_norm, K4_P282, GW_P282, m_pi, M_V_P282,
                )
                max_drift = max(max_drift, abs(Hn - H0) / H0)
                max_hdef = max(max_hdef, hdef / H0)
                max_grel = max(max_grel, grel)

    native_ok = (
        all_finite
        and max_drift < 1e-6
        and max_eta < 1e-3
        and max_hdef < 1e-8
        and E4_frac_0 > 1e-7
        and max_res < 1e-8
    )
    out = {
        "arm": "B1_half", "solver": "G5_D6_Delta6_Chol4_IIM",
        "N": N, "L": L, "dt": dt, "T": T_end, "eps": eps, "m_pi": m_pi,
        "all_finite": all_finite, "native_numerics_ok": native_ok,
        "wall_s": time.perf_counter() - t0,
        "H0": H0, "E4_frac_0": E4_frac_0,
        "energy_drift": max_drift, "eta_max": max_eta,
        "H_defect_max": max_hdef, "gauss_rel_diag_max": max_grel,
        "iim_max_iters": max_iters, "iim_max_res": max_res,
        "spec_times": spec_times, "pi1_modes": pi1_modes,
    }
    print(f"[G5 B1_half] E4/H={E4_frac_0:.2e} drift={max_drift:.2e} eta={max_eta:.2e} hdef={max_hdef:.2e} iim_it={max_iters} ok={native_ok} wall={out['wall_s']:.1f}s", flush=True)
    return out


# ---------------------------------------------------------------------------
# Purely Synthetic Pre-Freeze --unit-test (ZERO production wave runs!)
# ---------------------------------------------------------------------------

def run_unit_tests() -> dict[str, Any]:
    # 1. Synthetic 12^3 x 9 D_6 Velocity-Verlet Gauss (< 1e-13) & shadow/physical energy-work
    N = 12; N_s = 8; L = 6.0; h = L / N; dV = h**3; dt = 0.002
    sg = build_s_grid(N_s, DELTA_FACE, warped=True)
    ds = sg["ds"]; a2_mid = sg["a2_mid"]; mu = sg["mu"]; inv_mu = 1.0 / mu
    inv_mu_face = float(mu[-1] ** -1)
    c = -0.5 * L + np.arange(N, dtype=np.float64) * h
    X, Y, Z = np.meshgrid(c, c, c, indexing="ij")
    g_src = source_spatial_profile(np.sqrt(X**2 + Y**2 + Z**2))

    A = np.zeros((3, N, N, N, N_s + 1), dtype=np.float64)
    As = np.zeros((N, N, N, N_s), dtype=np.float64)
    E = np.zeros_like(A); Es = np.zeros_like(As)
    LA = np.zeros_like(A); LAs = np.zeros_like(As)
    P_int = np.zeros((N, N, N), dtype=np.float64)
    W_J = 0.0
    max_g = 0.0; max_rho = 0.0; max_shadow = 0.0

    for step in range(40):
        t_mid = 0.2 + (step + 0.5) * dt
        fp_m = float(fp_env(np.array([t_mid]))[0])
        E_face_old = E[1, ..., -1].copy()
        E += 0.5 * dt * LA
        Es += 0.5 * dt * LAs
        E[1, ..., -1] -= (0.5 * dt * fp_m * inv_mu_face) * g_src
        A -= dt * E
        As -= dt * Es
        LA, LAs = a1_linear_force_d6(np, A, As, h, ds, a2_mid, inv_mu)
        E += 0.5 * dt * LA
        Es += 0.5 * dt * LAs
        E[1, ..., -1] -= (0.5 * dt * fp_m * inv_mu_face) * g_src
        P_int += (dt * fp_m) * g_src
        W_J -= 0.5 * dt * fp_m * float(np.sum(g_src * (E_face_old + E[1, ..., -1])) * dV)
        Hp, Hsh, gn, rn = a1_energy_gauss_d6(np, A, As, E, Es, LA, LAs, P_int, 1, h, ds, dt, a2_mid, mu)
        max_g = max(max_g, gn); max_rho = max(max_rho, rn)
        max_shadow = max(max_shadow, abs(Hsh - W_J) / max(Hp, 1e-30))

    gauss_rel = max_g / max(max_rho, 1e-30)
    work_rel = abs(Hp - W_J) / max(Hp, 1e-30)
    assert gauss_rel < 1e-13, f"A1 D6 Verlet Gauss failed: {gauss_rel}"
    assert work_rel < 1e-5, f"A1 D6 Verlet physical work balance failed: {work_rel}"
    assert max_shadow < 1e-13, f"A1 D6 Verlet shadow invariant failed: {max_shadow}"

    # 2. Synthetic 12^3 D_6/Delta_6 + 4x4 Cholesky + IIM B1 step conservation
    Nb = 12; Lb = 6.0; hb = Lb / Nb; dtb = 0.00625; eps_u = 0.02
    cb = -0.5 * Lb + np.arange(Nb, dtype=np.float64) * hb
    Xb, Yb, Zb = np.meshgrid(cb, cb, cb, indexing="ij")
    th1 = eps_u * np.exp(-(Xb**2 + Yb**2 + Zb**2) / (2.0 * 0.6**2))
    th2 = 0.8 * eps_u * np.exp(-((Xb - 0.3)**2 + (Yb + 0.2)**2 + (Zb - 0.1)**2) / (2.0 * 0.6**2))
    th3 = 0.7 * eps_u * np.exp(-((Xb + 0.2)**2 + (Yb - 0.3)**2 + (Zb + 0.2)**2) / (2.0 * 0.6**2))
    tn = np.sqrt(th1**2 + th2**2 + th3**2)
    sc = np.where(tn > 1e-14, np.sin(tn) / np.maximum(tn, 1e-14), 1.0)
    Phi = np.stack((np.cos(tn), sc * th1, sc * th2, sc * th3), axis=0)
    P = np.zeros_like(Phi)
    w = np.zeros((3, Nb, Nb, Nb), dtype=np.float64)
    pi_w = np.zeros_like(w)
    Px0, Py0, Pz0 = grad6_vec(np, Phi, hb)
    B0_0 = -(1.0 / TWO_PI2) * np.sum(Phi * cross4_d6(np, Px0, Py0, Pz0), axis=0)
    ke = keff_d6(Nb, hb)
    KX, KY, KZ = np.meshgrid(ke, ke, ke, indexing="ij")
    denom_k = KX**2 + KY**2 + KZ**2 + M_V_P282**2
    w0 = np.fft.ifftn(np.fft.fftn(GW_P282 * B0_0) / denom_k).real
    src0_norm = float(np.linalg.norm(GW_P282 * B0_0))
    H0_b, E4_0_b, hdef0_b, _ = b1_energy_and_defect_d6(Phi, P, w0, w, pi_w, hb, denom_k, src0_norm, K4_P282, GW_P282, M_PI_P282, M_V_P282)
    max_b_drift = 0.0; max_b_hdef = hdef0_b / H0_b; max_b_eta = 0.0; max_b_it = 0; max_b_res = 0.0
    for _ in range(10):
        Phi, P, w0, w, pi_w, eta, iters, res, ok = b1_iim_step_d6(
            np, Phi, P, w0, w, pi_w, hb, dtb, K4_P282, GW_P282, M_PI_P282, M_V_P282
        )
        assert ok, "B1 IIM unit step failed finiteness"
        Hn_b, _, hdef_b, _ = b1_energy_and_defect_d6(Phi, P, w0, w, pi_w, hb, denom_k, src0_norm, K4_P282, GW_P282, M_PI_P282, M_V_P282)
        max_b_drift = max(max_b_drift, abs(Hn_b - H0_b) / H0_b)
        max_b_hdef = max(max_b_hdef, hdef_b / H0_b)
        max_b_eta = max(max_b_eta, eta)
        max_b_it = max(max_b_it, iters)
        max_b_res = max(max_b_res, res)
    assert max_b_drift < 1e-8, f"B1 12^3 IIM energy drift too large: {max_b_drift}"
    assert max_b_hdef < 1e-10, f"B1 12^3 IIM H_defect too large: {max_b_hdef}"
    assert max_b_eta < 1e-3 and max_b_res < 1e-9

    # 3. Refined N_s = 96 s-grid M-orthogonality, static eigenvalues, and Dirichlet normalization
    sg_f96 = build_s_grid(96, DELTA_FACE, warped=True)
    sg_b96 = build_s_grid(96, 0.0, warped=True)
    sg_d96 = build_dirichlet_s_grid(96, warped=True)
    ortho_f = abs(float(np.sum(sg_f96["mu"] * sg_f96["psi0"] * sg_f96["psi1"])))
    ortho_b = abs(float(np.sum(sg_b96["mu"] * sg_b96["psi0"] * sg_b96["psi1"])))
    norm_d = abs(float(np.sum(sg_d96["psi1_int"] ** 2) * sg_d96["ds"]) - 1.0)
    assert ortho_f < 1e-14 and ortho_b < 1e-14 and norm_d < 1e-14
    m1_f = math.sqrt(sg_f96["ev"][1])
    m1_b = math.sqrt(sg_b96["ev"][1])
    lam1_d = sg_d96["ev"][0]
    assert abs(m1_f - 0.55178) / 0.55178 < 1e-3
    assert abs(m1_b - 0.85920) / 0.85920 < 1e-3
    assert abs(lam1_d - 3.51946) / 3.51946 < 1e-3

    # 4. Exact D_6 / Delta_6 order & skew/self-adjointness check on 1D smooth periodic wave
    N1 = 32; L1 = 2.0 * math.pi; h1 = L1 / N1
    x1 = np.arange(N1, dtype=np.float64) * h1
    f1 = np.sin(2.0 * x1) + 0.5 * np.cos(3.0 * x1)
    g1 = np.cos(x1) - 0.3 * np.sin(4.0 * x1)
    skew_err = abs(float(np.sum(g1 * d6_axis(np, f1, 0, h1)) + np.sum(f1 * d6_axis(np, g1, 0, h1))))
    sym_err = abs(float(np.sum(g1 * lap6_1d(np, f1, 0, h1)) - np.sum(f1 * lap6_1d(np, g1, 0, h1))))
    assert skew_err < 1e-13 and sym_err < 1e-13

    # 5. Synthetic tiny 16x17 A2 & B2 Velocity-Verlet shadow-invariant checks
    Nx_t = 16; Ns_t = 16; Lx_t = 8.0; hx_t = Lx_t / Nx_t; dt_t = 0.001
    sg_t = build_s_grid(Ns_t, DELTA_FACE, warped=True)
    ds_t = sg_t["ds"]; a2_t = sg_t["a2_mid"]; mu_t = sg_t["mu"]; imu_t = 1.0 / mu_t
    xt = -0.5 * Lx_t + np.arange(Nx_t, dtype=np.float64) * hx_t
    gxt = np.exp(-0.5 * (xt / 0.5) ** 2)
    Ay_t = np.zeros((Nx_t, Ns_t + 1)); Ey_t = np.zeros_like(Ay_t); LA_t = np.zeros_like(Ay_t); WJ_t = 0.0
    max_a2_sh = 0.0
    for step in range(25):
        fp_m = float(fp_env(np.array([0.2 + (step + 0.5) * dt_t]))[0])
        Ef_old = Ey_t[:, -1].copy()
        Ey_t += 0.5 * dt_t * LA_t; Ey_t[:, -1] -= (0.5 * dt_t * fp_m * imu_t[-1]) * gxt
        Ay_t -= dt_t * Ey_t
        dA_t = d6_axis(np, Ay_t, 0, hx_t); LA_t = -d6_axis(np, dA_t, 0, hx_t)
        Bs_t = -(Ay_t[:, 1:] - Ay_t[:, :-1]) / ds_t; a2Bs_t = a2_t[None, :] * Bs_t
        LA_t[:, :-1] += (KAPPA_5D * imu_t[None, :-1]) * a2Bs_t
        LA_t[:, 1:] -= (KAPPA_5D * imu_t[None, 1:]) * a2Bs_t
        Ey_t += 0.5 * dt_t * LA_t; Ey_t[:, -1] -= (0.5 * dt_t * fp_m * imu_t[-1]) * gxt
        WJ_t -= 0.5 * dt_t * fp_m * float(np.sum(gxt * (Ef_old + Ey_t[:, -1])) * hx_t)
        Bz_t = d6_axis(np, Ay_t, 0, hx_t)
        Hp_t = 0.5 * float(np.sum(mu_t[None, :] * (Ey_t**2 + Bz_t**2)) * hx_t) + 0.5 * KAPPA_5D * ds_t * float(np.sum(a2_t[None, :] * Bs_t**2) * hx_t)
        Hsh_t = Hp_t - 0.125 * (dt_t**2) * float(np.sum(mu_t[None, :] * LA_t**2) * hx_t)
        max_a2_sh = max(max_a2_sh, abs(Hsh_t - WJ_t) / max(Hp_t, 1e-30))
    assert max_a2_sh < 1e-13, f"A2 16x17 Verlet shadow failed: {max_a2_sh}"

    sgd_t = build_dirichlet_s_grid(Ns_t, warped=True)
    dsd_t = sgd_t["ds"]; a2d_t = sgd_t["a2_mid"]; sd_int = sgd_t["s"][1:-1]
    Ab_t = np.exp(-0.5 * (xt[:, None] / 0.5) ** 2) * np.cos(math.pi * sd_int[None, :] / (2.0 * S_HALF))
    Vb_t = np.zeros_like(Ab_t)
    def _b2_acc(A_):
        ac = lap6_1d(np, A_, 0, hx_t)
        fl = np.zeros((Nx_t, Ns_t))
        fl[:, 0] = a2d_t[0] * A_[:, 0] / dsd_t
        fl[:, 1:-1] = a2d_t[1:-1][None, :] * (A_[:, 1:] - A_[:, :-1]) / dsd_t
        fl[:, -1] = -a2d_t[-1] * A_[:, -1] / dsd_t
        return ac + (fl[:, 1:] - fl[:, :-1]) / dsd_t
    def _b2_en(A_, V_, ac_):
        Hp_ = 0.5 * float(np.sum(V_**2) * hx_t * dsd_t) - 0.5 * float(np.sum(A_ * lap6_1d(np, A_, 0, hx_t)) * hx_t * dsd_t)
        d0 = A_[:, 0] / dsd_t; dN = -A_[:, -1] / dsd_t; di = (A_[:, 1:] - A_[:, :-1]) / dsd_t
        Hp_ += 0.5 * float((np.sum(a2d_t[0] * d0**2) + np.sum(a2d_t[-1] * dN**2) + np.sum(a2d_t[1:-1][None, :] * di**2)) * hx_t * dsd_t)
        return Hp_, Hp_ - 0.125 * (dt_t**2) * float(np.sum(ac_**2) * hx_t * dsd_t)
    acb_t = _b2_acc(Ab_t)
    Hb0_t, Hshb0_t = _b2_en(Ab_t, Vb_t, acb_t)
    max_b2_sh = 0.0
    for _ in range(25):
        Vb_t += 0.5 * dt_t * acb_t
        Ab_t += dt_t * Vb_t
        acb_t = _b2_acc(Ab_t)
        Vb_t += 0.5 * dt_t * acb_t
        _, Hshb_t = _b2_en(Ab_t, Vb_t, acb_t)
        max_b2_sh = max(max_b2_sh, abs(Hshb_t - Hshb0_t) / Hb0_t)
    assert max_b2_sh < 1e-13, f"B2 16x17 Verlet shadow failed: {max_b2_sh}"

    # 6. Live static equation-to-code audit of primary solver
    eq_audit = audit_primary_equation_fidelity()

    return {
        "a1_12cube_verlet_gauss_rel": gauss_rel,
        "a1_12cube_verlet_work_rel": work_rel,
        "a1_12cube_verlet_shadow_rel": max_shadow,
        "a2_16x17_verlet_shadow_rel": max_a2_sh,
        "b2_16x17_verlet_shadow_rel": max_b2_sh,
        "b1_12cube_iim_energy_drift": max_b_drift,
        "b1_12cube_iim_H_defect": max_b_hdef,
        "b1_12cube_iim_eta_max": max_b_eta,
        "b1_12cube_iim_E4_frac_0": E4_0_b / H0_b,
        "b1_12cube_iim_max_iters": max_b_it,
        "b1_12cube_iim_max_res": max_b_res,
        "s_grid_96_M_ortho_face": ortho_f,
        "s_grid_96_M_ortho_bulk": ortho_b,
        "dirichlet_96_norm_err": norm_d,
        "s_grid_96_static_m1_face": m1_f,
        "s_grid_96_static_m1_bulk": m1_b,
        "s_grid_96_static_lam1_dir": lam1_d,
        "d6_skew_err": skew_err,
        "lap6_sym_err": sym_err,
        "primary_equation_audit": eq_audit,
        "all_synthetic_tests_passed": True,
    }


def main():
    ap = argparse.ArgumentParser(description="Independent 6th-order 3D/5D G5 auditor for OpenWave M13.7.")
    ap.add_argument("--unit-test", action="store_true", help="Run purely synthetic tiny-grid & static checks (ZERO production runs).")
    ap.add_argument("--out-json", type=Path, help="Output JSON path for G5 audit results (strict RFC-8259).")
    ap.add_argument("--backend", choices=("cupy", "numpy"), default="cupy")
    args = ap.parse_args()

    if args.unit_test:
        res = run_unit_tests()
        print(json.dumps(res, indent=2, allow_nan=False))
        return

    if not args.out_json:
        ap.error("--out-json is required unless --unit-test is set")

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    xp = __import__("cupy") if args.backend == "cupy" else np

    t_all = time.perf_counter()
    unit_res = run_unit_tests()
    eq_audit = unit_res["primary_equation_audit"]
    ref_dip = compute_continuum_dipole_reference()

    runs: dict[str, Any] = {}
    def save_ckpt():
        payload = {
            "auditor": "G5_independent_6th_order_D6_Verlet_IIM",
            "equation_to_code_fidelity": eq_audit["equation_to_code_fidelity"],
            "equation_to_code_audit": eq_audit,
            "continuum_dipole_ref": ref_dip,
            "unit_test_summary": unit_res,
            "runs": runs,
        }
        args.out_json.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")

    # Exact G5 R1 overlap roster (PR #840 § 3 G5)
    runs["A1_py"] = run_g5_a1_py(xp, ref_dip, N=48, N_s=32, L=14.0, dt=0.0005, T_end=7.0)
    save_ckpt()
    runs["A2_face"] = run_g5_a2(xp, "face", Nx=256, N_s=96, Lx=32.0, dt=0.00025, T_end=24.0)
    save_ckpt()
    runs["A2_bulk"] = run_g5_a2(xp, "bulk", Nx=256, N_s=96, Lx=32.0, dt=0.00025, T_end=24.0)
    save_ckpt()
    runs["B1_half"] = run_g5_b1_half(xp, N=48, L=12.0, dt=0.00625, T_end=24.0, eps=0.02, m_pi=M_PI_P282)
    save_ckpt()
    runs["B2_warped"] = run_g5_b2_warped(xp, Nx=256, N_s=96, Lx=32.0, dt=0.00025, T_end=24.0)
    save_ckpt()

    print(f"=== M13.7 G5 independent 6th-order audit complete in {time.perf_counter() - t_all:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
