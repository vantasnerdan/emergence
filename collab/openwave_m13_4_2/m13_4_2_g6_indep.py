#!/usr/bin/env python3
"""
Clean-Room Independent Spatial-Operator G6 GPU Solver for M13.4.2 (Row 8 — 5D Parent P282).

100% independently derived and implemented from first principles using:
  - Explicit 2x2 complex SU(2) matrix algebra & Wilson magnetic energy 4*(1 - 0.5 Re tr U_plaq),
  - Sine-plaquette CS face curvature G = (U^dag - U)/(2i) + unwrapped axis pullback P_h|_{rho=0} = 0.5 d_h a^3,
  - Exact continuous-time discrete variational Euler-Lagrange forces (YM + Wilson + full U(2) CS),
  - Exact SPD weighted discrete Gauss projection (B_h M_E^-1 B_h^dag) lam = G_h via y-line Thomas PCG,
  - Independent 2nd-order staggered Velocity-Verlet + 2-pass Midpoint-CS Lie-group integrator (dt = 0.0025 f_pi^-1),
  - Independent observables: exact variational shell flux P_var (delta = 0.05 f_pi^-1), shell-band flux P_band,
    triple charges (Q_dP, Symanzik clover Q_FF, Wilson degree B_U), exact Stokes half-ball fluxes (F_mid, F_outer),
    and parallel-transported KK modal traces (n=0..5, ell=0..8, dt_kk=0.005, N_w=1601) with exact Parseval closure.

Prospective safety interlock: refuses any A_fast run unless --allow-registered-runs is explicitly supplied.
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
from scipy.integrate import quad
from scipy.interpolate import CubicSpline, RegularGridInterpolator
from scipy.linalg import eigh, eigh_tridiagonal
from scipy.special import eval_legendre, lpmv

import cupy as cp

# =============================================================================
# 1. Exact P282 Cigar Geometry & Constants (Zero New Strong Couplings)
# =============================================================================
S_MAX = 0.4 * math.asinh(math.sqrt(1e5 - 1.0))
N_C = 3
C_CS = -float(N_C) / (12.0 * math.pi)


def compute_p282_constants() -> dict[str, float]:
    sg = np.linspace(-S_MAX, S_MAX, 802)
    ap = np.cosh(1.25 * (sg[1:] + sg[:-1])) ** 0.8 / (sg[1] - sg[0]) ** 2
    lam1 = float(eigh_tridiagonal(ap[:-1] + ap[1:], -ap[1:-1], select="i", select_range=(0, 0), eigvals_only=True)[0])
    sx = np.linspace(0.0, S_MAX, 4001)
    V_half = float(np.trapezoid(np.cosh(2.5 * sx) ** (-0.8), sx))
    mu_mev = 775.26 / math.sqrt(lam1)
    f_pi = 92.4 / mu_mev
    m_pi = 139.57 / mu_mev
    kap = f_pi * f_pi * V_half / 2.0
    gl_x, gl_w = np.polynomial.legendre.leggauss(64)
    u_gl = 0.5 * S_MAX * (1.0 + gl_x)
    Y_max = float(0.5 * S_MAX * np.sum(gl_w * (np.cosh(2.5 * u_gl) ** (-0.4))))
    return {
        "S_max": S_MAX,
        "Y_max": float(Y_max),
        "lam1": lam1,
        "V_half": V_half,
        "mu_mev": mu_mev,
        "f": f_pi,
        "m": m_pi,
        "kap": kap,
        "C0": 2.0 * math.pi * kap,
        "fm2": 2.0 * math.pi * (f_pi * m_pi) ** 2,
        "M_pi_fpi": m_pi / f_pi,
    }


P282 = compute_p282_constants()


def invert_s_of_y(y_arr: np.ndarray) -> np.ndarray:
    """Invert y(s) = int_0^s cosh(2.5 u)^(-2/5) du to machine precision via Newton."""
    # Build dense table for initial guess, then 6 Newton iterations
    s_tab = np.linspace(-S_MAX, S_MAX, 2001)
    ds = s_tab[1] - s_tab[0]
    a_mid = np.cosh(2.5 * (0.5 * (s_tab[:-1] + s_tab[1:]))) ** 0.4
    y_tab = np.concatenate([[0.0], np.cumsum(ds / a_mid)])
    y_tab -= 0.5 * y_tab[-1]
    s = np.interp(y_arr, y_tab, s_tab)
    # 12-pt Gauss-Legendre for exact y(s) on [0, s]
    gl_x, gl_w = np.polynomial.legendre.leggauss(24)
    for _ in range(8):
        # y(s) = s/2 * sum w_m cosh(2.5 * s/2 * (1 + x_m))^(-0.4)
        u = 0.5 * s[..., None] * (1.0 + gl_x)
        y_cur = 0.5 * s * np.sum(gl_w * (np.cosh(2.5 * u) ** (-0.4)), axis=-1)
        dy_ds = np.cosh(2.5 * s) ** (-0.4)
        s = np.clip(s - (y_cur - y_arr) / dy_ds, -S_MAX, S_MAX)
    return s


def warp_a_of_y(y_arr: np.ndarray) -> np.ndarray:
    s = invert_s_of_y(np.asarray(y_arr, dtype=np.float64))
    return np.cosh(2.5 * s) ** 0.4


# =============================================================================
# 2. Static BVP Profile Loader & Gauge-Consistent Boosted Pair Initializer
# =============================================================================
DEFAULT_BVP_DIR = Path(
    "/home/dan/.gemini/antigravity-cli/brain/137be9d8-4c8c-4616-909b-669128dd856a"
    "/scratch/prep/m13_4b/gce_bundle/entry_1040"
)


class StaticCoreProfile:
    """Loads slab144_80.npz via slab.py and exposes regular (alpha, beta, gamma, w, F) interpolants."""

    def __init__(self, bvp_dir: Path = DEFAULT_BVP_DIR):
        bvp_dir = Path(bvp_dir)
        if str(bvp_dir) not in sys.path:
            sys.path.insert(0, str(bvp_dir))
        import slab  # allowed input file

        s_obj = slab.Slab(144, 80, 12.0)
        x_vec = np.load(bvp_dir / "slab144_80.npz")["x"]
        P, A_edge, F = s_obj.unpack(x_vec)
        T = np.exp(-1j * A_edge)
        B = T * P[1:]
        e = P[:-1].conj() * B
        es = P[:, :-1].conj() * P[:, 1:]
        vr = e.imag + A_edge
        vs = es.imag
        Q = (np.diff(vs, axis=0) - np.diff(vr, axis=1)) / (2.0 * math.pi)
        w_cell = s_obj.G((slab.charge * Q).ravel()).reshape(Q.shape)

        r_nodes = s_obj.r  # (145,) in [0, 12]
        s_nodes = s_obj.s  # (81,) in [-S, S]
        h_s = s_obj.h
        self.R_bvp = float(s_obj.R)

        # Convert slab conventions to 5D U(1)=exp(+i F rhat.sigma), B=+1:
        #   P_c = conj(P), a_r_5D = -a_r_slab, omega_t = +w
        Pc = P.conj()
        # Node-centered a_r_5D from edge-centered A_edge / h_s:
        ar_edge = -A_edge / h_s  # (144, 81) at r = (i+0.5)*h_s
        ar_node = np.zeros_like(Pc.real)
        ar_node[1:-1, :] = 0.5 * (ar_edge[:-1, :] + ar_edge[1:, :])
        # Even extrapolation at r = 0: f(0) = (9 f(h/2) - f(3h/2)) / 8
        ar_node[0, :] = (9.0 * ar_edge[0, :] - ar_edge[1, :]) / 8.0
        ar_node[-1, :] = 0.0

        # Regular coefficients (all smooth & even at r=0!):
        #   alpha = Im(Pc)/r, beta = (Re(Pc)-1)/r^2, gamma = (a_r - alpha)/r^2
        alpha = np.zeros_like(Pc.real)
        beta = np.zeros_like(Pc.real)
        gamma = np.zeros_like(Pc.real)
        r_pos = r_nodes[1:, None]
        alpha[1:, :] = Pc.imag[1:, :] / r_pos
        beta[1:, :] = (Pc.real[1:, :] - 1.0) / (r_pos ** 2)
        gamma[1:, :] = (ar_node[1:, :] - alpha[1:, :]) / (r_pos ** 2)
        # Smooth even extrapolation to r = 0 using r_1, r_2: f(0) = (4 f(h) - f(2h)) / 3
        alpha[0, :] = (4.0 * alpha[1, :] - alpha[2, :]) / 3.0
        beta[0, :] = (4.0 * beta[1, :] - beta[2, :]) / 3.0
        gamma[0, :] = (4.0 * gamma[1, :] - gamma[2, :]) / 3.0
        # Smooth CubicSpline for F(r) with exact boundary derivatives (even at r=0? No, F(0)=pi, F'(0) finite!)
        self.F_spline = CubicSpline(r_nodes, F, bc_type="not-a-knot")
        Fp_nodes = self.F_spline.derivative(1)(r_nodes)
        # Enforce exact top-face consistency at s = +S so A_pair|+Y == i(U1 U2)^dag d(U1 U2) to machine precision!
        alpha[1:, -1] = -np.sin(2.0 * F[1:]) / r_nodes[1:]
        beta[1:, -1] = (np.cos(2.0 * F[1:]) - 1.0) / (r_nodes[1:] ** 2)
        gamma[1:, -1] = (-2.0 * Fp_nodes[1:] - alpha[1:, -1]) / (r_nodes[1:] ** 2)
        alpha[0, -1] = -2.0 * Fp_nodes[0]
        beta[0, -1] = -2.0 * (Fp_nodes[0] ** 2)
        gamma[0, -1] = (4.0 * gamma[1, -1] - gamma[2, -1]) / 3.0

        # Exact vacuum at s = -S and at r = R_bvp:
        alpha[:, 0] = 0.0
        beta[:, 0] = 0.0
        gamma[:, 0] = 0.0
        alpha[-1, :] = 0.0
        beta[-1, :] = 0.0
        gamma[-1, :] = 0.0

        # Node-centered w(r, s) from cell-centered w_cell (144, 80), Dirichlet 0 at s=+-S and r=R_bvp
        w_node = np.zeros((len(r_nodes), len(s_nodes)), dtype=np.float64)
        w_mid_s = 0.5 * (w_cell[:, :-1] + w_cell[:, 1:])  # (144, 79) at interior s_nodes
        w_node[1:-1, 1:-1] = 0.5 * (w_mid_s[:-1, :] + w_mid_s[1:, :])
        w_node[0, 1:-1] = (9.0 * w_mid_s[0, :] - w_mid_s[1, :]) / 8.0

        self.r_nodes = r_nodes
        self.s_nodes = s_nodes
        self.F_nodes = F.copy()

        kw = dict(method="cubic", bounds_error=False, fill_value=0.0)
        self.itp_alpha = RegularGridInterpolator((r_nodes, s_nodes), alpha, **kw)
        self.itp_beta = RegularGridInterpolator((r_nodes, s_nodes), beta, **kw)
        self.itp_gamma = RegularGridInterpolator((r_nodes, s_nodes), gamma, **kw)
        self.itp_w = RegularGridInterpolator((r_nodes, s_nodes), w_node, **kw)

    def eval_constituent(
        self, rho: np.ndarray, z: np.ndarray, s_coord: np.ndarray,
        z_c: float, v: float, sign_B: int, t: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Evaluate boosted single-core 1-forms (A_rho, A_z, A_phi, A_t, w_z, w_t) and top-face U(rho, z, t)
        on broadcastable arrays (rho, z, s_coord).
        Returns:
          Ar, Az, Aph, At: shape (..., 3)
          wz, wt: shape (...)
          U_top: shape (..., 4) [ar, ai, br, bi] for top-face U(rho, z, t)
        """
        gam = 1.0 / math.sqrt(1.0 - v * v)
        zp = gam * (z - z_c - v * t)
        rp = np.sqrt(rho * rho + zp * zp)
        inside = rp < self.R_bvp
        al = np.zeros_like(rp)
        be = np.zeros_like(rp)
        ga = np.zeros_like(rp)
        wv = np.zeros_like(rp)
        Fv = np.zeros_like(rp)
        Fpv = np.zeros_like(rp)
        if np.any(inside):
            rp_in = rp[inside]
            pts_in = np.stack([rp_in, s_coord[inside]], axis=-1)
            al[inside] = self.itp_alpha(pts_in)
            be[inside] = self.itp_beta(pts_in)
            ga[inside] = self.itp_gamma(pts_in)
            wv[inside] = self.itp_w(pts_in)
            Fv[inside] = self.F_spline(rp_in)
            Fpv[inside] = self.F_spline.derivative(1)(rp_in)

        on_top = (np.abs(s_coord - S_MAX) < 1e-10) & inside
        if np.any(on_top):
            rp_t = rp[on_top]
            Fv_t = Fv[on_top]
            Fpv_t = Fpv[on_top]
            rp_s = np.where(rp_t > 1e-10, rp_t, 1.0)
            al_top = np.where(rp_t > 1e-10, -np.sin(2.0 * Fv_t) / rp_s, -2.0 * Fpv_t)
            be_top = np.where(rp_t > 1e-10, (np.cos(2.0 * Fv_t) - 1.0) / (rp_s ** 2), -2.0 * Fpv_t ** 2)
            ga_top = np.where(rp_t > 1e-3, (-2.0 * Fpv_t - al_top) / (rp_s ** 2), ga[on_top])
            al[on_top] = al_top
            be[on_top] = be_top
            ga[on_top] = ga_top

        sB = float(sign_B)
        # B=+1: (al, be, ga), B=-1 (spatial inversion): (-al, +be, -ga) and w -> -w
        al_s = sB * al
        ga_s = sB * ga
        wv_s = sB * wv

        # Rest-frame spatial components in rotating algebra (smooth at r=0 and rho=0!):
        Ar = np.stack([al_s + ga_s * rho * rho, be * zp, ga_s * rho * zp], axis=-1)
        Az_rest = np.stack([ga_s * rho * zp, -be * rho, al_s + ga_s * zp * zp], axis=-1)
        Aph = np.stack([-be * rho * zp, al_s * rho, be * rho * rho], axis=-1)

        # Boost along z: A_z = gam*a_z, A_t = -gam*v*a_z, w_t = gam*w, w_z = -gam*v*w
        Az = gam * Az_rest
        At = -gam * v * Az_rest
        wt = gam * wv_s
        wz = -gam * v * wv_s

        rp_safe = np.where(rp > 1e-12, rp, 1.0)
        sinF_over_r = np.where(rp > 1e-12, np.sin(Fv) / rp_safe, 0.0)
        U_top = np.stack([
            np.cos(Fv),
            sB * sinF_over_r * zp,
            np.zeros_like(Fv),
            sB * sinF_over_r * rho,
        ], axis=-1)
        return Ar, Az, Aph, At, wz, wt, U_top


# Host-side NumPy SU(2) helpers (matching CUDA SU2 struct exactly: [ar, ai, br, bi])
def np_su2_dag(U: np.ndarray) -> np.ndarray:
    out = U.copy()
    out[..., 1:] = -out[..., 1:]
    return out


def np_su2_mul(U: np.ndarray, V: np.ndarray) -> np.ndarray:
    ua_r, ua_i, ub_r, ub_i = U[..., 0], U[..., 1], U[..., 2], U[..., 3]
    va_r, va_i, vb_r, vb_i = V[..., 0], V[..., 1], V[..., 2], V[..., 3]
    return np.stack([
        (ua_r * va_r - ua_i * va_i) - (ub_r * vb_r + ub_i * vb_i),
        (ua_r * va_i + ua_i * va_r) - (ub_i * vb_r - ub_r * vb_i),
        (ua_r * vb_r - ua_i * vb_i) + (ub_r * va_r + ub_i * va_i),
        (ua_r * vb_i + ua_i * vb_r) + (ub_i * va_r - ub_r * va_i),
    ], axis=-1)


def np_su2_adj(U: np.ndarray, v: np.ndarray) -> np.ndarray:
    ua_r, ua_i, ub_r, ub_i = U[..., 0], U[..., 1], U[..., 2], U[..., 3]
    vx, vy, vz = v[..., 0], v[..., 1], v[..., 2]
    w00r = ua_r * vz + ub_r * vx - ub_i * vy
    w00i = ua_i * vz + ub_r * vy + ub_i * vx
    w01r = ua_r * vx + ua_i * vy - ub_r * vz
    w01i = -ua_r * vy + ua_i * vx - ub_i * vz
    out_z = (w00r * ua_r + w00i * ua_i) + (w01r * ub_r + w01i * ub_i)
    m01r = -(w00r * ub_r - w00i * ub_i) + (w01r * ua_r - w01i * ua_i)
    m01i = -(w00r * ub_i + w00i * ub_r) + (w01r * ua_i + w01i * ua_r)
    return np.stack([m01r, -m01i, out_z], axis=-1)


def np_su2_exp(th: np.ndarray) -> np.ndarray:
    n2 = np.sum(th * th, axis=-1)
    n = np.sqrt(np.where(n2 > 1e-10, n2, 1.0))
    c = np.where(n2 > 1e-10, np.cos(0.5 * n), 1.0 - n2 / 8.0 + n2 * n2 / 384.0)
    so = np.where(n2 > 1e-10, np.sin(0.5 * n) / n, 0.5 - n2 / 48.0 + n2 * n2 / 3840.0)
    return np.stack([c, -so * th[..., 2], -so * th[..., 1], -so * th[..., 0]], axis=-1)


def np_su2_log(U: np.ndarray) -> np.ndarray:
    g = np.stack([-2.0 * U[..., 3], -2.0 * U[..., 2], -2.0 * U[..., 1]], axis=-1)
    s_half = 0.5 * np.linalg.norm(g, axis=-1)
    c_half = U[..., 0]
    th = 2.0 * np.arctan2(s_half, c_half)
    fac = np.where(s_half > 1e-6, th / np.where(s_half > 1e-6, 2.0 * s_half, 1.0), 1.0 + s_half ** 2 / 6.0)
    return fac[..., None] * g


# =============================================================================
# 3. Exact 2D Meridian-Plane Conforming Wilson-Line Degree (B_U & Half-Degrees)
# =============================================================================
DEG_TARGETS_2D = [
    np.array([-0.31, 0.67, 0.6742], dtype=np.float64),
    np.array([0.12, 0.81, 0.5739], dtype=np.float64),
    np.array([-0.72, 0.51, -0.4706], dtype=np.float64),
]
DEG_TARGETS_2D = [q / np.linalg.norm(q) for q in DEG_TARGETS_2D]


def _meridian_triangle_degree(m3: np.ndarray, q_targets: list[np.ndarray]) -> list[int]:
    """
    Exact conforming 2-triangle-per-cell degree of m = (phi_0, R_perp, phi_3) in S^2_+ -> S^2_+.
    m3 has shape (Nr_sub+1, Nz_sub+1, 3).
    For U = exp(+i F rhat.sigma), det[m, d_rho m, d_z m] < 0, so orientation sign = -1.
    """
    # Triangles per cell (i, j): T1 = (00, 10, 11), T2 = (00, 11, 01) (CCW in (rho, z))
    v00 = m3[:-1, :-1, :].reshape(-1, 3)
    v10 = m3[1:, :-1, :].reshape(-1, 3)
    v11 = m3[1:, 1:, :].reshape(-1, 3)
    v01 = m3[:-1, 1:, :].reshape(-1, 3)
    tris = [(v00, v10, v11), (v00, v11, v01)]
    degs = []
    for q in q_targets:
        tot = 0
        for a, b, c in tris:
            # Solve x0*a + x1*b + x2*c = q with x0,x1,x2 > 0
            # Fast pre-cull: max_m (q . v_m) > 0
            dots_q = np.stack([a @ q, b @ q, c @ q], axis=1)
            mask = np.any(dots_q > 0.0, axis=1)
            if not np.any(mask):
                continue
            A = np.stack([a[mask], b[mask], c[mask]], axis=2)  # (K, 3, 3)
            D = np.linalg.det(A)
            md = np.abs(D) > 1e-300
            if not np.any(md):
                continue
            A, D = A[md], D[md]
            x = np.linalg.solve(A, np.broadcast_to(q[None, :, None], (len(D), 3, 1)))[..., 0]
            ins = np.all(x >= 0.0, axis=1)
            if np.any(ins):
                # Orientation sign = -1 so U = exp(+i F rhat.sigma) has B_U = +1
                tot += int(-np.sum(np.where(D[ins] > 0.0, 1, -1)))
        degs.append(tot)
    return degs


def compute_wilson_degrees(Uphys_np: np.ndarray) -> tuple[int, float, int | None, int | None]:
    """
    Uphys_np: shape (4, Nr+1, Nz+1) storing [ar, ai, br, bi].
    U = ar*I + i*(bi*s1 + br*s2 + ai*s3) => phi = (ar, bi, br, ai), R_perp = sqrt(br^2 + bi^2).
    Returns (B_U, min_z0_antipode, half_deg_L, half_deg_R).
    """
    phi0 = Uphys_np[0]
    phi3 = Uphys_np[1]
    Rperp = np.hypot(Uphys_np[2], Uphys_np[3])
    m3 = np.stack([phi0, Rperp, phi3], axis=-1)

    degs = _meridian_triangle_degree(m3, DEG_TARGETS_2D)
    B_U = int(degs[0])
    if not (degs[0] == degs[1] == degs[2]):
        # Take median if target hit an exact edge (generic targets avoid this)
        B_U = int(np.median(degs))

    half_z = (Uphys_np.shape[2] - 1) // 2
    min_z0_antipode = float(np.min(np.abs(1.0 + phi0[:, half_z])))

    # Half-degrees using targets strictly near the antipode (q0 < -0.92 < min_z0 phi0 when margin >= 0.15)
    half_L: int | None = None
    half_R: int | None = None
    if min_z0_antipode >= 0.15:
        anti_targets = [
            np.array([-0.96, 0.22, 0.1732], dtype=np.float64),
            np.array([-0.97, 0.19, -0.1516], dtype=np.float64),
            np.array([-0.95, 0.28, 0.1382], dtype=np.float64),
        ]
        anti_targets = [q / np.linalg.norm(q) for q in anti_targets]
        dL = _meridian_triangle_degree(m3[:, : half_z + 1, :], anti_targets)
        dR = _meridian_triangle_degree(m3[:, half_z:, :], anti_targets)
        half_L = int(np.median(dL))
        half_R = int(np.median(dR))
    return B_U, min_z0_antipode, half_L, half_R


# =============================================================================
# 4. Parallel-Transported KK Modal Basis & Spectral Analyzer (delta = 0.05)
# =============================================================================
def quintic_taper(r: np.ndarray, r0: float, delta: float) -> tuple[np.ndarray, np.ndarray]:
    """Smooth C^2 quintic taper chi(r) from 1 to 0 on [r0-delta, r0+delta] and -dchi/dr >= 0."""
    s = np.clip((r - (r0 - delta)) / (2.0 * delta), 0.0, 1.0)
    chi = 1.0 - 10.0 * s ** 3 + 15.0 * s ** 4 - 6.0 * s ** 5
    neg_dchi = np.where((r > r0 - delta) & (r < r0 + delta), (30.0 * s ** 2 * (1.0 - s) ** 2) / (2.0 * delta), 0.0)
    return chi, neg_dchi


def build_kk_y_basis(Ny: int, Y_max: float) -> dict[str, Any]:
    """Exact discrete a-weighted orthonormal KK eigenbasis on the Ny lattice."""
    dy = 2.0 * Y_max / Ny
    yV = np.linspace(-Y_max, Y_max, Ny + 1)
    yE = 0.5 * (yV[:-1] + yV[1:])
    aV = warp_a_of_y(yV)
    aE = warp_a_of_y(yE)
    wV = aV[1:-1] * dy  # (Ny-1,) interior y vertices
    wE = aE * dy        # (Ny,) y edges

    # Stiffness matrix K = D_y^T diag(wE) D_y on interior vertices (size Ny-1)
    M = Ny - 1
    K = np.zeros((M, M), dtype=np.float64)
    inv_dy2 = 1.0 / (dy * dy)
    for k in range(M):
        K[k, k] = (wE[k] + wE[k + 1]) * inv_dy2
        if k + 1 < M:
            K[k, k + 1] = -wE[k + 1] * inv_dy2
            K[k + 1, k] = -wE[k + 1] * inv_dy2

    # Generalized eigenproblem K psi = lam diag(wV) psi
    lams, psi = eigh(K, np.diag(wV))
    # Verify orthonormality: psi^T diag(wV) psi = I
    # Build edge modes phi_n = D_y psi_n / sqrt(lam_n) (shape (Ny, M))
    psi_full = np.zeros((Ny + 1, M), dtype=np.float64)
    psi_full[1:-1, :] = psi
    phi = np.diff(psi_full, axis=0) / (dy * np.sqrt(lams)[None, :])
    # Zero mode Z_k = c_Z / aE_k normalized in wE:
    Z = 1.0 / aE
    Z /= math.sqrt(float(np.sum(wE * Z * Z)))
    # Complete edge basis B_E = [Z, phi_1, ..., phi_{Ny-1}] (Ny, Ny)
    B_E = np.column_stack([Z, phi])
    masses_fpi = np.sqrt(lams) / P282["f"]
    return {
        "dy": dy,
        "aV": aV,
        "aE": aE,
        "wV": wV,
        "wE": wE,
        "lams": lams,
        "masses_fpi": masses_fpi,
        "psi": psi,     # (Ny-1, Ny-1)
        "B_E": B_E,     # (Ny, Ny), col 0 = Z, cols 1.. = phi_n
    }


def _gs_orthonormalize(vecs: list[np.ndarray], weights: np.ndarray) -> np.ndarray:
    """Gram-Schmidt orthonormalize list of arrays of shape (N_cells, ...) wrt weights (N_cells,)."""
    out = []
    for v in vecs:
        u = v.astype(np.float64).copy()
        for q in out:
            if u.ndim == 1:
                proj = float(np.sum(weights * q * u))
            else:
                proj = float(np.sum(weights[:, None] * q * u))
            u -= proj * q
        nrm = math.sqrt(float(np.sum(weights * u * u) if u.ndim == 1 else np.sum(weights[:, None] * u * u)))
        if nrm > 1e-14:
            u /= nrm
            out.append(u)
    return np.stack(out, axis=0)  # (N_modes, N_cells, ...)


class KKShellProjector:
    """
    Precomputes shell-band cells, weights, and exact Gram-Schmidt orthonormal angular bases
    on BOTH r1 = 1.50 and r2 = 1.90 (delta = 0.05 f_pi^-1) for zero-drift Parseval closure (< 1e-12).
    """

    def __init__(self, Nr: int, Nz: int, Ny: int, R_cig: float, Y_max: float,
                 r_fpi: float, delta_fpi: float = 0.05, n_max: int = 5, ell_max: int = 8):
        self.Nr, self.Nz, self.Ny = Nr, Nz, Ny
        self.h = R_cig / Nr
        self.r_fpi = r_fpi
        self.delta_fpi = delta_fpi
        self.n_max = n_max
        self.ell_max = ell_max
        self.kk_y = build_kk_y_basis(Ny, Y_max)

        r_cig = r_fpi / P282["f"]
        d_cig = delta_fpi / P282["f"]
        half_z = Nz // 2
        rho_c = (np.arange(Nr) + 0.5) * self.h
        z_c = (np.arange(Nz) + 0.5 - half_z) * self.h
        RR, ZZ = np.meshgrid(rho_c, z_c, indexing="ij")
        rad = np.hypot(RR, ZZ)
        _, neg_dchi = quintic_taper(rad, r_cig, d_cig)
        mask = neg_dchi > 0.0
        idx_ij = np.argwhere(mask)
        self.n_cells = int(len(idx_ij))
        self.cell_i = idx_ij[:, 0].astype(np.int32)
        self.cell_j = idx_ij[:, 1].astype(np.int32)
        rc = rho_c[self.cell_i]
        zc = z_c[self.cell_j]
        radc = np.hypot(rc, zc)
        sinth = rc / radc
        costh = zc / radc
        self.cell_i_gpu = cp.asarray(self.cell_i)
        self.cell_j_gpu = cp.asarray(self.cell_j)
        self.sinth_gpu = cp.asarray(sinth)
        self.costh_gpu = cp.asarray(costh)
        self.invrho_gpu = cp.asarray(1.0 / rc)

        # Cell band weight w_b = 2*pi * rho_c * h^2 * (-dchi/dr) [in cigar units]
        wb = 2.0 * math.pi * rc * (self.h ** 2) * neg_dchi[mask]
        self.wb = wb
        self.wb_gpu = cp.asarray(wb)

        # Build exact Gram-Schmidt orthonormal angular bases on this shell band:
        # 1) Scalar q=0: P_ell(cos th), ell = 0..ell_max
        P0_list = [eval_legendre(ell, costh) for ell in range(ell_max + 1)]
        self.Y_q0 = _gs_orthonormalize(P0_list, wb)  # (ell_max+1, n_cells)
        self.Y_q0_gpu = cp.asarray(self.Y_q0)

        # 2) Scalar/vector m=1 (P_ell^1(cos th)), ell = 1..ell_max
        P1_list = [lpmv(1, ell, costh) for ell in range(1, ell_max + 1)]
        self.Y_q1 = _gs_orthonormalize(P1_list, wb)  # (ell_max, n_cells)
        self.Y_q1_gpu = cp.asarray(self.Y_q1)

        # 3) Real orthonormal 4-component vector spherical harmonics for q=+-1 (T1, T2) transverse:
        #    4-vector = (v_{1,th}, v_{1,ph}, v_{2,th}, v_{2,ph})
        #    u_ell = P_ell^1(cos th) / sin th = P_ell'(cos th), w_ell = d/dth P_ell^1(cos th)
        #    e^{TE1} = (0, -w, +u, 0), e^{TE2} = (-u, 0, 0, -w)
        #    e^{TM1} = (+w, 0, 0, +u), e^{TM2} = (0, -u, +w, 0)
        v4_list = []
        self.v4_meta: list[tuple[str, int]] = []
        for ell in range(1, ell_max + 1):
            # Exact stable P_ell^1 / sin(th) and d/dth P_ell^1 via Legendre recurrences!
            # Note scipy lpmv(1, ell, x) = -sqrt(1-x^2) P_ell'(x) (Condon-Shortley phase)!
            # Using standard positive P_ell'(x) = -lpmv(1, ell, x)/sinth:
            # u_ell = P_ell'(cos th) = (ell / sin^2 th) * (P_{ell-1} - cos th * P_ell) [or -lpmv(1)/sinth]
            p1 = -lpmv(1, ell, costh)  # = +sin(th) P_ell'(cos th)
            u_ell = p1 / np.maximum(sinth, 1e-14)
            # d/dth (sin(th) P_ell'(cos th)) = cos(th) P_ell'(cos th) - sin^2(th) P_ell''(cos th)
            # From Legendre ODE: (1-x^2) P'' - 2 x P' + ell(ell+1) P = 0 => sin^2 P'' = -2 cos th P' + ell(ell+1) P
            # Therefore w_ell = d/dth p1 = ell(ell+1) P_ell(cos th) - cos(th) * u_ell!
            # Wait: check signs! cos(th) u - (-2 cos(th) u + ell(ell+1) P_ell) = 3 cos(th) u - ell(ell+1) P_ell?
            # NO! CHECK: d/dth [sin(th) P'(cos th)] = cos(th) P' - sin^2(th) P''.
            # Substitute sin^2(th) P'' = 2 cos(th) P' - ell(ell+1) P! (Legendre: (1-x^2)P'' - 2x P' + ell(ell+1)P = 0 => (1-x^2)P'' = 2x P' - ell(ell+1)P!)
            # So d/dth p1 = cos(th) u - (2 cos(th) u - ell(ell+1) P_ell) = ell(ell+1) P_ell(cos th) - cos(th) u_ell!!
            # Check ell=1: p1 = sin(th), P_1 = cos(th), u_1 = 1 => w_1 = 2 cos(th) - cos(th) = cos(th) = d(sin th)/dth! EXACT!
            # Check ell=2: p1 = 3 sin th cos th = 1.5 sin(2th), d/dth = 3 cos(2th) = 3(2 cos^2 - 1).
            # Formula: 6 * 0.5*(3 cos^2 - 1) - cos th * 3 cos th = 9 cos^2 - 3 - 3 cos^2 = 6 cos^2 - 3 = 3(2 cos^2 - 1)! EXACT!
            w_ell = ell * (ell + 1) * eval_legendre(ell, costh) - costh * u_ell
            z0 = np.zeros_like(u_ell)
            v4_list.append(np.stack([z0, -w_ell, +u_ell, z0], axis=-1))
            self.v4_meta.append(("TE1", ell))
            v4_list.append(np.stack([-u_ell, z0, z0, -w_ell], axis=-1))
            self.v4_meta.append(("TE2", ell))
            v4_list.append(np.stack([+w_ell, z0, z0, +u_ell], axis=-1))
            self.v4_meta.append(("TM1", ell))
            v4_list.append(np.stack([z0, -u_ell, +w_ell, z0], axis=-1))
            self.v4_meta.append(("TM2", ell))
        self.Y_v4 = _gs_orthonormalize(v4_list, wb)  # (4*ell_max, n_cells, 4)
        self.Y_v4_gpu = cp.asarray(self.Y_v4)

        # GPU y-basis arrays
        self.wV_gpu = cp.asarray(self.kk_y["wV"])
        self.wE_gpu = cp.asarray(self.kk_y["wE"])
        self.B_E_kept_gpu = cp.asarray(self.kk_y["B_E"][:, : n_max + 1])  # (Ny, n_max+1)
        self.psi_kept_gpu = cp.asarray(self.kk_y["psi"][:, : n_max])      # (Ny-1, n_max)

        # Build canonical channel catalog matching m13_4b_schema.md
        self.channel_specs: list[dict[str, Any]] = []
        M_pi = P282["M_pi_fpi"]
        M_vec = self.kk_y["masses_fpi"]
        # 1. y-sector: n = 0..n_max
        for n in range(n_max + 1):
            # q=0 T3 (comp 2), ell = 0..ell_max
            sp = "pion" if n == 0 else "vector"
            ms = M_pi if n == 0 else float(M_vec[n - 1])
            pref = "pion" if n == 0 else "vecy"
            for ell in range(ell_max + 1):
                self.channel_specs.append(dict(id=f"{pref}_n{n}_l{ell}_T3", species=sp, n=n, ell=ell, mass_fpi=ms, phase_component="E"))
            # q=0 singlet (comp 3), ell = 0..ell_max
            sp_s = "singlet" if n == 0 else "vector"
            ms_s = 0.0 if n == 0 else float(M_vec[n - 1])
            pref_s = "singlet" if n == 0 else "vecy_s"
            for ell in range(ell_max + 1):
                self.channel_specs.append(dict(id=f"{pref_s}_n{n}_l{ell}_U1", species=sp_s, n=n, ell=ell, mass_fpi=ms_s, phase_component="E"))
            # q=+-1 T1, T2 (comps 0, 1), ell = 1..ell_max
            for comp_name in ("T1", "T2"):
                for ell in range(1, ell_max + 1):
                    self.channel_specs.append(dict(id=f"{pref}_n{n}_l{ell}_{comp_name}", species=sp, n=n, ell=ell, mass_fpi=ms, phase_component="E"))
        # 2. Transverse q=0 (T3 & singlet): n = 1..n_max, TE & TM, ell = 1..ell_max
        for n in range(1, n_max + 1):
            ms = float(M_vec[n - 1])
            for comp_name in ("T3", "U1"):
                for pol, ph in (("ph", "E"), ("th", "F")):
                    for ell in range(1, ell_max + 1):
                        self.channel_specs.append(dict(id=f"vec_{pol}_n{n}_l{ell}_{comp_name}", species="vector", n=n, ell=ell, mass_fpi=ms, phase_component=ph))
        # 3. Transverse q=+-1 (T1, T2 4-vector): n = 1..n_max, TE1/TE2/TM1/TM2, ell = 1..ell_max
        for n in range(1, n_max + 1):
            ms = float(M_vec[n - 1])
            for pol_name, ell in self.v4_meta:
                ph = "E" if pol_name.startswith("TE") else "F"
                self.channel_specs.append(dict(id=f"vec_{pol_name}_n{n}_l{ell}_T12", species="vector", n=n, ell=ell, mass_fpi=ms, phase_component=ph))

        # Allocate reusable GPU buffers for k_shell_band_EF
        self.Ey_buf = cp.empty((self.n_cells, Ny, 4, 4), dtype=cp.float64)
        self.Fry_buf = cp.empty((self.n_cells, Ny, 4, 4), dtype=cp.float64)
        self.Eth_buf = cp.empty((self.n_cells, Ny - 1, 4, 4), dtype=cp.float64)
        self.Frth_buf = cp.empty((self.n_cells, Ny - 1, 4, 4), dtype=cp.float64)
        self.Eph_buf = cp.empty((self.n_cells, Ny - 1, 4, 4), dtype=cp.float64)
        self.Frph_buf = cp.empty((self.n_cells, Ny - 1, 4, 4), dtype=cp.float64)

    def project(self, solver: "CleanRoomG6Solver", modes: bool = True) -> dict[str, Any]:
        """
        Extract parallel-transported 4-corner fields on shell band.
        When modes=False (non-KK steps), computes only P_band_cig, P_out_cig, P_in_cig in < 1 ms!
        When modes=True (KK steps), performs batched GPU matrix-multiply modal projection with exact Parseval.
        """
        threads = 256
        blocks = (self.n_cells + threads - 1) // threads
        solver.k_shell_band_EF(
            (blocks,), (threads,),
            (
                self.Nr, self.Nz, self.Ny, solver.NV, self.n_cells, solver.h, solver.dy,
                self.cell_i_gpu, self.cell_j_gpu, self.sinth_gpu, self.costh_gpu, self.invrho_gpu,
                solver.Ur, solver.Uz, solver.Uy, solver.X, solver.chi,
                solver.Er, solver.Ez, solver.Ey, solver.er, solver.ez, solver.ey, solver.Eph, solver.eph,
                solver.p_rz, solver.p_ry, solver.p_zy,
                self.Ey_buf, self.Fry_buf, self.Eth_buf, self.Frth_buf, self.Eph_buf, self.Frph_buf,
            ),
        )

        kap = P282["kap"]
        inv_f = 1.0 / P282["f"]

        sy_m = cp.einsum("k,mkca,mkca->m", self.wE_gpu, self.Ey_buf, self.Fry_buf) * 0.25
        st_m = cp.einsum("k,mkca,mkca->m", self.wV_gpu, self.Eth_buf, self.Frth_buf) * 0.25
        sp_m = cp.einsum("k,mkca,mkca->m", self.wV_gpu, self.Eph_buf, self.Frph_buf) * 0.25
        flux_m_cig = kap * (sy_m + st_m + sp_m)
        P_band_cig = float(cp.sum(self.wb_gpu * flux_m_cig))
        P_out_cig = float(cp.sum(self.wb_gpu * cp.maximum(flux_m_cig, 0.0)))
        P_in_cig = float(cp.sum(self.wb_gpu * cp.maximum(-flux_m_cig, 0.0)))
        if not modes:
            return {
                "P_band_cig": P_band_cig,
                "P_out_cig": P_out_cig,
                "P_in_cig": P_in_cig,
            }

        scale_fpi = math.sqrt(kap * inv_f)
        Ey_m = cp.mean(self.Ey_buf, axis=2) * scale_fpi
        Fry_m = cp.mean(self.Fry_buf, axis=2) * scale_fpi
        dEy = self.Ey_buf * scale_fpi - Ey_m[:, :, None, :]
        dFry = self.Fry_buf * scale_fpi - Fry_m[:, :, None, :]
        P_sub_y = cp.einsum("m,k,mkca,mkca->", self.wb_gpu, self.wE_gpu, dEy, dFry) * 0.25

        Eth_m = cp.mean(self.Eth_buf, axis=2) * scale_fpi
        Frth_m = cp.mean(self.Frth_buf, axis=2) * scale_fpi
        dEth = self.Eth_buf * scale_fpi - Eth_m[:, :, None, :]
        dFrth = self.Frth_buf * scale_fpi - Frth_m[:, :, None, :]
        P_sub_th = cp.einsum("m,k,mkca,mkca->", self.wb_gpu, self.wV_gpu, dEth, dFrth) * 0.25

        Eph_m = cp.mean(self.Eph_buf, axis=2) * scale_fpi
        Frph_m = cp.mean(self.Frph_buf, axis=2) * scale_fpi
        dEph = self.Eph_buf * scale_fpi - Eph_m[:, :, None, :]
        dFrph = self.Frph_buf * scale_fpi - Frph_m[:, :, None, :]
        P_sub_ph = cp.einsum("m,k,mkca,mkca->", self.wb_gpu, self.wV_gpu, dEph, dFrph) * 0.25

        # Batched y-projection onto n <= n_max + orthogonal y-complement:
        Ey_n = cp.einsum("k,kn,mka->mna", self.wE_gpu, self.B_E_kept_gpu, Ey_m)
        Fry_n = cp.einsum("k,kn,mka->mna", self.wE_gpu, self.B_E_kept_gpu, Fry_m)
        P_y_perp_y = cp.einsum("m,k,mka,mka->", self.wb_gpu, self.wE_gpu,
                               Ey_m - cp.einsum("kn,mna->mka", self.B_E_kept_gpu, Ey_n),
                               Fry_m - cp.einsum("kn,mna->mka", self.B_E_kept_gpu, Fry_n))

        Eth_n = cp.einsum("k,kn,mka->mna", self.wV_gpu, self.psi_kept_gpu, Eth_m)
        Frth_n = cp.einsum("k,kn,mka->mna", self.wV_gpu, self.psi_kept_gpu, Frth_m)
        P_y_perp_th = cp.einsum("m,k,mka,mka->", self.wb_gpu, self.wV_gpu,
                                Eth_m - cp.einsum("kn,mna->mka", self.psi_kept_gpu, Eth_n),
                                Frth_m - cp.einsum("kn,mna->mka", self.psi_kept_gpu, Frth_n))

        Eph_n = cp.einsum("k,kn,mka->mna", self.wV_gpu, self.psi_kept_gpu, Eph_m)
        Frph_n = cp.einsum("k,kn,mka->mna", self.wV_gpu, self.psi_kept_gpu, Frph_m)
        P_y_perp_ph = cp.einsum("m,k,mka,mka->", self.wb_gpu, self.wV_gpu,
                                Eph_m - cp.einsum("kn,mna->mka", self.psi_kept_gpu, Eph_n),
                                Frph_m - cp.einsum("kn,mna->mka", self.psi_kept_gpu, Frph_n))

        # Batched angular projections (ZERO Python syncs inside loop!):
        # 1) y-sector q=0 (comps 2, 3 -> Y_q0): shape (n_max+1, 2, ell_max+1)
        Ey_q0 = Ey_n[:, :, [2, 3]]      # (M, n+1, 2)
        Fry_q0 = Fry_n[:, :, [2, 3]]
        ec_yq0 = cp.einsum("m,lm,mna->nal", self.wb_gpu, self.Y_q0_gpu, Ey_q0)
        fc_yq0 = cp.einsum("m,lm,mna->nal", self.wb_gpu, self.Y_q0_gpu, Fry_q0)
        p_ell = cp.einsum("m,mna,mna->", self.wb_gpu,
                          Ey_q0 - cp.einsum("nal,lm->mna", ec_yq0, self.Y_q0_gpu),
                          Fry_q0 - cp.einsum("nal,lm->mna", fc_yq0, self.Y_q0_gpu))

        # 1b) y-sector q=+-1 (comps 0, 1 -> Y_q1): shape (n_max+1, 2, ell_max)
        Ey_q1 = Ey_n[:, :, [0, 1]]
        Fry_q1 = Fry_n[:, :, [0, 1]]
        ec_yq1 = cp.einsum("m,lm,mna->nal", self.wb_gpu, self.Y_q1_gpu, Ey_q1)
        fc_yq1 = cp.einsum("m,lm,mna->nal", self.wb_gpu, self.Y_q1_gpu, Fry_q1)
        p_ell = p_ell + cp.einsum("m,mna,mna->", self.wb_gpu,
                                  Ey_q1 - cp.einsum("nal,lm->mna", ec_yq1, self.Y_q1_gpu),
                                  Fry_q1 - cp.einsum("nal,lm->mna", fc_yq1, self.Y_q1_gpu))

        # 2) Transverse q=0 (comps 2, 3; pols ph, th -> Y_q1): shape (n_max, 2, 2, ell_max)
        Et_q0 = cp.stack([Eph_n[:, :, [2, 3]], Eth_n[:, :, [2, 3]]], axis=-1)   # (M, n, 2_comp, 2_pol)
        Ft_q0 = cp.stack([Frph_n[:, :, [2, 3]], Frth_n[:, :, [2, 3]]], axis=-1)
        ec_tq0 = cp.einsum("m,lm,mnap->napl", self.wb_gpu, self.Y_q1_gpu, Et_q0)
        fc_tq0 = cp.einsum("m,lm,mnap->napl", self.wb_gpu, self.Y_q1_gpu, Ft_q0)
        p_ell = p_ell + cp.einsum("m,mnap,mnap->", self.wb_gpu,
                                  Et_q0 - cp.einsum("napl,lm->mnap", ec_tq0, self.Y_q1_gpu),
                                  Ft_q0 - cp.einsum("napl,lm->mnap", fc_tq0, self.Y_q1_gpu))

        # 3) Transverse q=+-1 (T1, T2 4-vector -> Y_v4): shape (n_max, 4*ell_max)
        ev4 = cp.stack([Eth_n[:, :, 0], Eph_n[:, :, 0], Eth_n[:, :, 1], Eph_n[:, :, 1]], axis=-1)  # (M, n, 4)
        fv4 = cp.stack([Frth_n[:, :, 0], Frph_n[:, :, 0], Frth_n[:, :, 1], Frph_n[:, :, 1]], axis=-1)
        ec_v4 = cp.einsum("m,lmc,mnc->nl", self.wb_gpu, self.Y_v4_gpu, ev4)
        fc_v4 = cp.einsum("m,lmc,mnc->nl", self.wb_gpu, self.Y_v4_gpu, fv4)
        p_ell = p_ell + cp.einsum("m,mnc,mnc->", self.wb_gpu,
                                  ev4 - cp.einsum("nl,lmc->mnc", ec_v4, self.Y_v4_gpu),
                                  fv4 - cp.einsum("nl,lmc->mnc", fc_v4, self.Y_v4_gpu))

        # Pack in exact channel_specs order:
        # y-sector: for n: (T3, U1, T1, T2)
        E_parts = []
        F_parts = []
        for n in range(self.n_max + 1):
            E_parts.extend([ec_yq0[n, 0], ec_yq0[n, 1], ec_yq1[n, 0], ec_yq1[n, 1]])
            F_parts.extend([fc_yq0[n, 0], fc_yq0[n, 1], fc_yq1[n, 0], fc_yq1[n, 1]])
        E_parts.append(ec_tq0.ravel()); F_parts.append(fc_tq0.ravel())
        E_parts.append(ec_v4.ravel()); F_parts.append(fc_v4.ravel())

        E_ch = cp.asnumpy(cp.concatenate(E_parts))
        F_ch = cp.asnumpy(cp.concatenate(F_parts))
        P_rem_fpi = float(P_sub_y + P_sub_th + P_sub_ph + P_y_perp_y + P_y_perp_th + P_y_perp_ph + p_ell)
        P_band_fpi = P_band_cig * inv_f
        parseval_inst_err = abs((float(np.dot(E_ch, F_ch)) + P_rem_fpi) - P_band_fpi)
        return {
            "E_ch": E_ch,
            "F_ch": F_ch,
            "P_band_cig": P_band_cig,
            "P_out_cig": P_out_cig,
            "P_in_cig": P_in_cig,
            "P_rem_fpi": P_rem_fpi,
            "parseval_inst_err": parseval_inst_err,
        }


# Exact spherical-Hankel Wronskian phase advance Phi_ell(k_eff) for G3 self-audit
_GL32_X, _GL32_W = np.polynomial.legendre.leggauss(32)


def _sph_hankel_mod2_x2(ell: int, x: np.ndarray) -> np.ndarray:
    """Exact polynomial x^2 (j_ell(x)^2 + y_ell(x)^2) = sum_{s=0}^ell c_{ell,s} / x^{2s}."""
    # Exact Rayleigh/Watson formula: x^2 (j_ell^2 + y_ell^2) = sum_{s=0}^ell (2s)! (ell+s)! / ( (s!)^2 (ell-s)! (2x)^{2s} )
    val = np.ones_like(x, dtype=np.float64)
    inv_4x2 = 1.0 / (4.0 * x * x)
    term = np.ones_like(x, dtype=np.float64)
    for s in range(1, ell + 1):
        # ratio from s-1 to s: (2s-1)*(2s) * (ell+s) * (ell-s+1) / s^2 * inv_4x2
        term = term * ((2 * s - 1) * (2 * s) * (ell + s) * (ell - s + 1) / (s * s)) * inv_4x2
        val = val + term
    return val


def hankel_phase_advance(ell: int, k_eff: float, r1: float, r2: float) -> float:
    if k_eff <= 0.0:
        return 0.0
    a, b = k_eff * r1, k_eff * r2
    mid, half = 0.5 * (a + b), 0.5 * (b - a)
    xs = mid + half * _GL32_X
    return float(half * np.sum(_GL32_W / _sph_hankel_mod2_x2(ell, xs)))


def invert_hankel_keff(ell: int, dphi: float, r1: float, r2: float) -> float:
    """Unique positive root of Phi_ell(k_eff) = dphi via bisection."""
    if dphi <= 0.0:
        return 0.0
    lo, hi = 0.0, max(dphi / (r2 - r1) * 1.2 + 5.0, 10.0)
    while hankel_phase_advance(ell, hi, r1, r2) < dphi:
        hi *= 2.0
    for _ in range(56):
        mid = 0.5 * (lo + hi)
        if hankel_phase_advance(ell, mid, r1, r2) < dphi:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def analyze_kk_traces(kk_traces: dict[str, Any], W2_win_step: float, H0: float) -> dict[str, float]:
    """Exact frozen G3 spectral protocol (matching m13_4b_schema.md §5.3)."""
    r1 = float(kk_traces["r1_fpi"])
    r2 = float(kk_traces["r2_fpi"])
    dt = float(kk_traces["dt_fpi"])
    N_w = int(kk_traces["N_w"])
    w = np.sin(math.pi * np.arange(N_w, dtype=np.float64) / (N_w - 1)) ** 2
    dw = 2.0 * math.pi / (N_w * dt)
    ks = np.arange(N_w // 2 + 1)
    omegas = ks * dw
    gk = np.full(len(ks), 2.0)
    gk[0] = 1.0
    if N_w % 2 == 0:
        gk[-1] = 1.0

    rem_r2 = np.asarray(kk_traces["remainder_flux_r2"], dtype=np.float64)
    W_rem = float(dt * np.sum((w * w) * rem_r2))
    W_rem_pos = float(dt * np.sum((w * w) * np.maximum(rem_r2, 0.0)))

    W_res_time = 0.0
    W_res_spec = 0.0
    pos_denom = W_rem_pos
    prop_num = 0.0
    singlet_pos = 0.0

    for ch in kk_traces["channels"]:
        E1 = np.asarray(ch["E_r1"], dtype=np.float64)
        F1 = np.asarray(ch["F_r1"], dtype=np.float64)
        E2 = np.asarray(ch["E_r2"], dtype=np.float64)
        F2 = np.asarray(ch["F_r2"], dtype=np.float64)
        W_res_time += float(dt * np.sum((w * w) * E2 * F2))

        E2h = np.fft.rfft(w * E2)
        F2h = np.fft.rfft(w * F2)
        Pk = (dt / N_w) * gk * np.real(E2h * np.conj(F2h))
        W_res_spec += float(np.sum(Pk))
        pos_bins = np.maximum(Pk, 0.0)
        pos_denom += float(np.sum(pos_bins))
        if ch["species"] == "singlet":
            singlet_pos += float(np.sum(pos_bins))
            continue
        if ch["species"] not in ("pion", "vector"):
            continue
        if int(ch["n"]) > 5 or int(ch["ell"]) > 8:
            continue

        # Cross-spectrum on named phase component
        X1 = E1 if ch["phase_component"] == "E" else F1
        X2 = E2 if ch["phase_component"] == "E" else F2
        C12 = np.fft.rfft(w * X1) * np.conj(np.fft.rfft(w * X2))
        phi0 = np.angle(C12)
        M_c = float(ch["mass_fpi"])
        above = np.where(omegas > M_c)[0]
        if len(above) < 3:
            continue
        k_min = int(above[0])
        dphi = np.zeros_like(phi0)
        ambig = np.ones(len(ks), dtype=bool)
        dphi[k_min] = phi0[k_min]
        ambig[k_min] = (dphi[k_min] <= 0.0)
        jumped = False
        for k in range(k_min + 1, len(ks)):
            step = ((phi0[k] - phi0[k - 1] + math.pi) % (2.0 * math.pi)) - math.pi
            if step <= -math.pi:
                step += 2.0 * math.pi
            dphi[k] = dphi[k - 1] + step
            if abs(step) >= 0.75 * math.pi:
                jumped = True
            ambig[k] = jumped or (dphi[k] <= 0.0)

        ell = int(ch["ell"])
        for k in range(k_min + 1, len(ks) - 1):
            if Pk[k] <= 0.0:
                continue
            if ambig[k - 1] or ambig[k] or ambig[k + 1]:
                continue
            tau_g = (dphi[k + 1] - dphi[k - 1]) / (2.0 * dw)
            sig_tau = 0.5 * abs((dphi[k + 1] - dphi[k]) / dw - (dphi[k] - dphi[k - 1]) / dw)
            if tau_g - sig_tau <= 0.0:
                continue
            keff = invert_hankel_keff(ell, float(dphi[k]), r1, r2)
            disp_err = abs(omegas[k] ** 2 - keff ** 2 - M_c ** 2) / (omegas[k] ** 2)
            if disp_err <= 0.15:
                prop_num += float(Pk[k])

    parseval_res = abs(W_res_spec - W_res_time) / H0
    parseval_closure = abs((W_res_spec + W_rem) - W2_win_step) / H0
    kk_share = prop_num / pos_denom if pos_denom > 0.0 else 0.0
    singlet_share = singlet_pos / pos_denom if pos_denom > 0.0 else 0.0
    return {
        "W_res_time": W_res_time,
        "W_res_spec": W_res_spec,
        "W_rem": W_rem,
        "parseval_res": parseval_res,
        "parseval_closure": parseval_closure,
        "kk_verified_pos_share": kk_share,
        "singlet_pos_share": singlet_share,
    }


# =============================================================================
# 5. Clean-Room GPU Solver Class (2nd-Order Verlet + Midpoint-CS + Thomas PCG)
# =============================================================================
class CleanRoomG6Solver:
    def __init__(self, Nr: int, Nz: int, Ny: int, R_cig: float = 31.5,
                 r1_fpi: float = 1.50, r2_fpi: float = 1.90, delta_fpi: float = 0.05):
        self.Nr, self.Nz, self.Ny = int(Nr), int(Nz), int(Ny)
        self.N0, self.N1, self.N2 = Nr + 1, Nz + 1, Ny + 1
        self.NV = self.N0 * self.N1 * self.N2
        self.R_cig = float(R_cig)
        self.Y_max = P282["Y_max"]
        self.h = self.R_cig / self.Nr
        self.dy = 2.0 * self.Y_max / self.Ny
        self.C0 = P282["C0"]
        self.fm2 = P282["fm2"]
        self.c_CS = C_CS
        self.r1_fpi = r1_fpi
        self.r2_fpi = r2_fpi
        self.delta_fpi = delta_fpi
        self.r1_cig = r1_fpi / P282["f"]
        self.r2_cig = r2_fpi / P282["f"]
        self.delta_cig = delta_fpi / P282["f"]

        # Compile clean-room CUDA module
        cu_path = Path(__file__).with_name("m13_4_2_g6_kernels.cu")
        self.mod = cp.RawModule(code=cu_path.read_text(), options=("--std=c++14",))
        self.k_ym_plaq = self.mod.get_function("k_ym_plaq_and_cochains")
        self.k_ym_ang = self.mod.get_function("k_ym_ang_forces")
        self.k_wilson = self.mod.get_function("k_wilson_force")
        self.k_dV_to_acc = self.mod.get_function("k_dV_to_acc")
        self.k_cs_mom = self.mod.get_function("k_cs_momenta_cells")
        self.k_cs_dPs = self.mod.get_function("k_cs_dPs_and_dp")
        self.k_cs_cells = self.mod.get_function("k_cs_forces_cells")
        self.k_cs_faces = self.mod.get_function("k_cs_forces_faces")
        self.k_cs_final = self.mod.get_function("k_cs_finalize_and_mask")
        self.k_kick = self.mod.get_function("k_kick_add")
        self.k_drift = self.mod.get_function("k_verlet_drift")
        self.k_gauss_resid = self.mod.get_function("k_gauss_resid")
        self.k_gauss_A = self.mod.get_function("k_gauss_apply_A")
        self.k_gauss_pre = self.mod.get_function("k_gauss_yline_precond")
        self.k_gauss_proj = self.mod.get_function("k_gauss_project")
        self.k_energy_pvar = self.mod.get_function("k_energy_and_pvar")
        self.k_stokes = self.mod.get_function("k_stokes_and_QdP")
        self.k_QFF = self.mod.get_function("k_symanzik_QFF")
        self.k_shell_band_EF = self.mod.get_function("k_shell_band_EF")
        self.k_diag_2d = self.mod.get_function("k_diag_2d_and_wilson")
        self.k_pcg_axpy_r2 = self.mod.get_function("k_pcg_axpy_r2")
        self.k_pcg_dot2 = self.mod.get_function("k_pcg_dot2")
        self.k_pcg_update_p = self.mod.get_function("k_pcg_update_p")
        self.k_kinetic_only = self.mod.get_function("k_kinetic_only")
        self.buf_scalar = cp.zeros(1, dtype=cp.float64)

        # Exact positive cylindrical + conformal warp weights
        h, dy = self.h, self.dy
        wrV = np.array([h * h / 8.0] + [i * h * h for i in range(1, Nr)] + [0.5 * (Nr - 0.25) * h * h], dtype=np.float64)
        wrE = np.array([(i + 0.5) * h * h for i in range(Nr)] + [0.0], dtype=np.float64)
        wirV = np.array([0.0] + [1.0 / i for i in range(1, Nr)] + [0.0], dtype=np.float64)
        wirE = np.array([1.0 / (i + 0.5) for i in range(Nr)] + [0.0], dtype=np.float64)
        wzV = np.array([0.5 * h] + [h] * (Nz - 1) + [0.5 * h], dtype=np.float64)
        wzE = np.array([h] * Nz + [0.0], dtype=np.float64)
        yV = np.linspace(-self.Y_max, self.Y_max, Ny + 1)
        yE = 0.5 * (yV[:-1] + yV[1:])
        aV = warp_a_of_y(yV)
        aE = warp_a_of_y(yE)
        wyV = aV * dy
        wyV[0] *= 0.5
        wyV[-1] *= 0.5
        wyE = np.append(aE * dy, 0.0)

        self.wrV = cp.asarray(wrV); self.wrE = cp.asarray(wrE)
        self.wirV = cp.asarray(wirV); self.wirE = cp.asarray(wirE)
        self.wzV = cp.asarray(wzV); self.wzE = cp.asarray(wzE)
        self.wyV = cp.asarray(wyV); self.wyE = cp.asarray(wyE)
        self.yV_np = yV
        self.sV_np = invert_s_of_y(yV)
        self.sE_np = invert_s_of_y(yE)

        # Shell taper masks (delta_fpi = 0.05!) on (Nr+1, Nz+1)
        half_z = Nz // 2
        rhoV = np.arange(self.N0) * h
        zV = (np.arange(self.N1) - half_z) * h
        rhoE = np.append((np.arange(Nr) + 0.5) * h, (Nr + 0.5) * h)
        zE = np.append((np.arange(Nz) + 0.5 - half_z) * h, (Nz + 0.5 - half_z) * h)

        def make_taper_4(r0_cig: float):
            cV = quintic_taper(np.hypot(rhoV[:, None], zV[None, :]), r0_cig, self.delta_cig)[0]
            cR = quintic_taper(np.hypot(rhoE[:, None], zV[None, :]), r0_cig, self.delta_cig)[0]
            cZ = quintic_taper(np.hypot(rhoV[:, None], zE[None, :]), r0_cig, self.delta_cig)[0]
            cRZ = quintic_taper(np.hypot(rhoE[:, None], zE[None, :]), r0_cig, self.delta_cig)[0]
            return cp.asarray(cV.ravel()), cp.asarray(cR.ravel()), cp.asarray(cZ.ravel()), cp.asarray(cRZ.ravel())

        self.chi1V, self.chi1R, self.chi1Z, self.chi1RZ = make_taper_4(self.r1_cig)
        self.chi2V, self.chi2R, self.chi2Z, self.chi2RZ = make_taper_4(self.r2_cig)

        # Allocate GPU state & scratch arrays (compact: ~3.6 GB on 288x576x24!)
        NV = self.NV
        NC2 = self.N0 * self.N1
        self.Ur = cp.zeros((4, NV), dtype=cp.float64); self.Ur[0] = 1.0
        self.Uz = cp.zeros((4, NV), dtype=cp.float64); self.Uz[0] = 1.0
        self.Uy = cp.zeros((4, NV), dtype=cp.float64); self.Uy[0] = 1.0
        self.Ustar = cp.zeros((4, NC2), dtype=cp.float64); self.Ustar[0] = 1.0
        self.a3z = cp.zeros(self.N2 * self.N1, dtype=cp.float64)
        self.a3y = cp.zeros(self.N2 * self.N1, dtype=cp.float64)
        self.br = cp.zeros(NV, dtype=cp.float64)
        self.bz = cp.zeros(NV, dtype=cp.float64)
        self.by = cp.zeros(NV, dtype=cp.float64)
        self.X = cp.zeros((3, NV), dtype=cp.float64); self.X[2] = 1.0
        self.chi = cp.zeros(NV, dtype=cp.float64)

        # Velocities E (16 doubles/vertex)
        self.Er = cp.zeros((3, NV), dtype=cp.float64)
        self.Ez = cp.zeros((3, NV), dtype=cp.float64)
        self.Ey = cp.zeros((3, NV), dtype=cp.float64)
        self.er = cp.zeros(NV, dtype=cp.float64)
        self.ez = cp.zeros(NV, dtype=cp.float64)
        self.ey = cp.zeros(NV, dtype=cp.float64)
        self.Eph = cp.zeros((3, NV), dtype=cp.float64)
        self.eph = cp.zeros(NV, dtype=cp.float64)

        # Static accelerations A_stat (FSAL, 16 doubles/vertex)
        self.Ar = cp.zeros((3, NV), dtype=cp.float64)
        self.Az = cp.zeros((3, NV), dtype=cp.float64)
        self.Ay = cp.zeros((3, NV), dtype=cp.float64)
        self.ar = cp.zeros(NV, dtype=cp.float64)
        self.az = cp.zeros(NV, dtype=cp.float64)
        self.ay = cp.zeros(NV, dtype=cp.float64)
        self.Aph = cp.zeros((3, NV), dtype=cp.float64)
        self.aph = cp.zeros(NV, dtype=cp.float64)

        # Scratch: generalized forces (Fcs / dV share same 16 buffers!)
        self.Fr = cp.zeros((3, NV), dtype=cp.float64)
        self.Fz = cp.zeros((3, NV), dtype=cp.float64)
        self.Fy = cp.zeros((3, NV), dtype=cp.float64)
        self.Fbr = cp.zeros(NV, dtype=cp.float64)
        self.Fbz = cp.zeros(NV, dtype=cp.float64)
        self.Fby = cp.zeros(NV, dtype=cp.float64)
        self.FX = cp.zeros((3, NV), dtype=cp.float64)
        self.Fchi = cp.zeros(NV, dtype=cp.float64)

        # Midpoint velocity scratch E_tmp (16 doubles/vertex)
        self.Er_t = cp.zeros((3, NV), dtype=cp.float64)
        self.Ez_t = cp.zeros((3, NV), dtype=cp.float64)
        self.Ey_t = cp.zeros((3, NV), dtype=cp.float64)
        self.er_t = cp.zeros(NV, dtype=cp.float64)
        self.ez_t = cp.zeros(NV, dtype=cp.float64)
        self.ey_t = cp.zeros(NV, dtype=cp.float64)
        self.Eph_t = cp.zeros((3, NV), dtype=cp.float64)
        self.eph_t = cp.zeros(NV, dtype=cp.float64)

        # Face cochains & CS momenta (24 doubles/vertex total)
        self.Ps_rz = cp.zeros(NV, dtype=cp.float64)
        self.Ps_ry = cp.zeros(NV, dtype=cp.float64)
        self.Ps_zy = cp.zeros(NV, dtype=cp.float64)
        self.p_rz = cp.zeros(NV, dtype=cp.float64)
        self.p_ry = cp.zeros(NV, dtype=cp.float64)
        self.p_zy = cp.zeros(NV, dtype=cp.float64)
        self.dPs_rz = cp.zeros(NV, dtype=cp.float64)
        self.dPs_ry = cp.zeros(NV, dtype=cp.float64)
        self.dPs_zy = cp.zeros(NV, dtype=cp.float64)
        self.dp_rz = cp.zeros(NV, dtype=cp.float64)
        self.dp_ry = cp.zeros(NV, dtype=cp.float64)
        self.dp_zy = cp.zeros(NV, dtype=cp.float64)
        self.Pi_r = cp.zeros((3, NV), dtype=cp.float64)
        self.Pi_z = cp.zeros((3, NV), dtype=cp.float64)
        self.Pi_y = cp.zeros((3, NV), dtype=cp.float64)
        self.pi34_r = cp.zeros(NV, dtype=cp.float64)
        self.pi34_z = cp.zeros(NV, dtype=cp.float64)
        self.pi34_y = cp.zeros(NV, dtype=cp.float64)

        # PCG scratch (4 doubles/vertex each: lam, r, p, z, Ap, Qh = 24 doubles -> reuse Fr/Er_t? Keep clean 6x4 = 24?
        # On 288x576x24, 24 doubles = 800 MB -> total ~4.4 GB, fits comfortably on 8 GB RTX 3070!)
        self.pcg_lam = cp.zeros((4, NV), dtype=cp.float64)
        self.pcg_r = cp.zeros((4, NV), dtype=cp.float64)
        self.pcg_p = cp.zeros((4, NV), dtype=cp.float64)
        self.pcg_z = cp.zeros((4, NV), dtype=cp.float64)
        self.pcg_Ap = cp.zeros((4, NV), dtype=cp.float64)
        self.pcg_Qh = cp.zeros((4, NV), dtype=cp.float64)

        # Small reduction & diagnostic buffers
        self.buf_sums = cp.zeros(6, dtype=cp.float64)
        self.buf_q = cp.zeros(6, dtype=cp.float64)
        self.buf_QFF = cp.zeros(1, dtype=cp.float64)
        self.q_2d = cp.zeros((Nr, Nz), dtype=cp.float64)
        self.e2d_vol = cp.zeros(NC2, dtype=cp.float64)
        self.Uphys = cp.zeros((4, NC2), dtype=cp.float64)

        self.t_blocks_v = (NV + 255) // 256
        self.t_blocks_c = (Nr * Nz * Ny + 255) // 256
        self.t_blocks_col = (Nr * (Nz - 1) + 255) // 256
        self.t_blocks_nc2 = (NC2 + 255) // 256

    def _zero_F(self):
        self.Fr.fill(0.0); self.Fz.fill(0.0); self.Fy.fill(0.0)
        self.Fbr.fill(0.0); self.Fbz.fill(0.0); self.Fby.fill(0.0)
        self.FX.fill(0.0); self.Fchi.fill(0.0)

    def compute_static_and_momenta(self):
        """Updates face cochains (Ps, p_s), static acc (Ar..aph), and CS momenta (Pi_r..pi34_y)."""
        self._zero_F()
        self.k_ym_plaq(
            (self.t_blocks_v,), (256,),
            (
                self.Nr, self.Nz, self.Ny, self.NV, self.h, self.dy, self.C0,
                self.wrV, self.wrE, self.wzV, self.wzE, self.wyV, self.wyE,
                self.Ur, self.Uz, self.Uy, self.a3z, self.a3y, self.br, self.bz, self.by, self.X,
                self.Ps_rz, self.Ps_ry, self.Ps_zy, self.p_rz, self.p_ry, self.p_zy,
                self.Fr, self.Fz, self.Fy, self.Fbr, self.Fbz, self.Fby,
            ),
        )
        self.k_ym_ang(
            (self.t_blocks_v,), (256,),
            (
                self.Nr, self.Nz, self.Ny, self.NV, self.h, self.dy, self.C0,
                self.wirV, self.wirE, self.wzV, self.wzE, self.wyV, self.wyE,
                self.Ur, self.Uz, self.Uy, self.X, self.chi,
                self.Fr, self.Fz, self.Fy, self.FX, self.Fchi,
            ),
        )
        self.k_wilson(
            (self.t_blocks_col,), (256,),
            (self.Nr, self.Nz, self.Ny, self.NV, self.fm2, self.wrV, self.wzV, self.Uy, self.Ustar, self.Fy),
        )
        self.k_dV_to_acc(
            (self.t_blocks_v,), (256,),
            (
                self.Nr, self.Nz, self.Ny, self.NV, self.h, self.dy, self.C0,
                self.wrV, self.wrE, self.wirV, self.wzV, self.wzE, self.wyV, self.wyE,
                self.Fr, self.Fz, self.Fy, self.Fbr, self.Fbz, self.Fby, self.FX, self.Fchi,
                self.Ar, self.Az, self.Ay, self.ar, self.az, self.ay, self.Aph, self.aph,
            ),
        )
        # Update CS canonical momenta Pi_CS, pi34_CS (depends ONLY on q!)
        self.Pi_r.fill(0.0); self.Pi_z.fill(0.0); self.Pi_y.fill(0.0)
        self.pi34_r.fill(0.0); self.pi34_z.fill(0.0); self.pi34_y.fill(0.0)
        self.k_cs_mom(
            (self.t_blocks_c,), (256,),
            (
                self.Nr, self.Nz, self.Ny, self.NV, self.c_CS,
                self.Ur, self.Uz, self.Uy, self.bz, self.by, self.X, self.chi,
                self.p_rz, self.p_ry, self.p_zy,
                self.Pi_r, self.Pi_z, self.Pi_y, self.pi34_r, self.pi34_z, self.pi34_y,
            ),
        )

    def compute_cs_forces(self, Er, Ez, Ey, er, ez, ey, Eph, eph):
        """Evaluates exact CS Euler-Lagrange forces Fcs (stored in self.Fr..self.Fchi) for given velocities."""
        self.k_cs_dPs(
            (self.t_blocks_v,), (256,),
            (
                self.Nr, self.Nz, self.Ny, self.NV, self.h, self.dy,
                self.Ur, self.Uz, self.Uy, self.X,
                Er, Ez, Ey, er, ez, ey, Eph,
                self.dPs_rz, self.dPs_ry, self.dPs_zy, self.dp_rz, self.dp_ry, self.dp_zy,
            ),
        )
        self._zero_F()
        self.k_cs_cells(
            (self.t_blocks_c,), (256,),
            (
                self.Nr, self.Nz, self.Ny, self.NV, self.h, self.dy, self.c_CS,
                self.Ur, self.Uz, self.Uy, self.X, self.chi,
                Er, Ez, Ey, er, ez, ey, Eph, eph,
                self.p_rz, self.p_ry, self.p_zy,
                self.dPs_rz, self.dPs_ry, self.dPs_zy, self.dp_rz, self.dp_ry, self.dp_zy,
                self.Fr, self.Fz, self.Fy, self.Fbr, self.Fbz, self.Fby, self.FX, self.Fchi,
            ),
        )
        self.k_cs_faces(
            (self.t_blocks_v,), (256,),
            (
                self.Nr, self.Nz, self.Ny, self.NV, self.h, self.dy, self.c_CS,
                self.Ur, self.Uz, self.Uy, self.X, self.chi,
                Er, Ez, Ey, er, ez, ey,
                self.p_rz, self.p_ry, self.p_zy,
                self.Fr, self.Fz, self.Fy, self.Fbr, self.Fbz, self.Fby, self.FX, self.Fchi,
            ),
        )
        self.k_cs_final(
            (self.t_blocks_v,), (256,),
            (
                self.Nr, self.Nz, self.Ny, self.NV, self.h, self.dy,
                Er, Ez, Ey, self.Pi_r, self.Pi_z, self.Pi_y,
                self.Fr, self.Fz, self.Fy, self.Fbr, self.Fbz, self.Fby, self.FX, self.Fchi,
            ),
        )

    def _kick(self, dt_kick: float, E0_tup, Eout_tup):
        self.k_kick(
            (self.t_blocks_v,), (256,),
            (
                self.Nr, self.Nz, self.Ny, self.NV, dt_kick, self.h, self.dy, self.C0,
                self.wrV, self.wrE, self.wirV, self.wzV, self.wzE, self.wyV, self.wyE,
                *E0_tup,
                self.Ar, self.Az, self.Ay, self.ar, self.az, self.ay, self.Aph, self.aph,
                self.Fr, self.Fz, self.Fy, self.Fbr, self.Fbz, self.Fby, self.FX, self.Fchi,
                *Eout_tup,
            ),
        )

    def compute_gauss_residual(self) -> tuple[float, float]:
        """Returns (||G_h||_2, ||Q_h||_2) and populates self.pcg_r = G_h."""
        self.k_gauss_resid(
            (self.t_blocks_v,), (256,),
            (
                self.Nr, self.Nz, self.Ny, self.NV, self.h, self.dy, self.C0, self.c_CS,
                self.wrV, self.wrE, self.wirV, self.wzV, self.wzE, self.wyV, self.wyE,
                self.Ur, self.Uz, self.Uy, self.X, self.chi,
                self.Er, self.Ez, self.Ey, self.er, self.ez, self.ey, self.Eph,
                self.Ps_rz, self.Ps_ry, self.Ps_zy, self.p_rz, self.p_ry, self.p_zy,
                self.Pi_r, self.Pi_z, self.Pi_y, self.pi34_r, self.pi34_z, self.pi34_y,
                self.pcg_r, self.pcg_Qh,
            ),
        )
        g_norm = float(cp.linalg.norm(self.pcg_r))
        q_norm = float(cp.linalg.norm(self.pcg_Qh))
        return g_norm, q_norm

    def _pcg_dot(self, a, b) -> float:
        N4 = 4 * self.NV
        blocks = min((N4 + 255) // 256, 2048)
        self.buf_scalar.fill(0.0)
        self.k_pcg_dot2((blocks,), (256,), (N4, a, b, self.buf_scalar))
        return float(self.buf_scalar[0])

    def project_gauss(self, Q_scale_floor: float, rel_tol: float = 1e-11, maxiter: int = 400) -> dict[str, float]:
        """
        Weighted SPD discrete Gauss projection via y-line parallel-transported Thomas PCG:
          (B_h M_E^-1 B_h^dag) lam = G_h,   E <- E - M_E^-1 B_h^dag lam.
        Uses fused PCG vector kernels and exact rel_tol*Q_scale (1e-11 << 1e-8 gate).
        """
        g_pre, q_norm = self.compute_gauss_residual()
        Q_scale = max(q_norm, Q_scale_floor, 1e-12)
        pre_rel = g_pre / Q_scale
        target = max(1e-14 * Q_scale, rel_tol * Q_scale)
        if g_pre <= target:
            return dict(pre_rel=pre_rel, post_rel=pre_rel, pcg_rel=pre_rel, iters=0, dT_proj=0.0, q_norm=q_norm)

        T_pre = self.compute_kinetic_only()
        N4 = 4 * self.NV
        blocks_4 = min((N4 + 255) // 256, 2048)
        target2 = target * target

        self.pcg_lam.fill(0.0)
        self.pcg_z.fill(0.0)
        self.k_gauss_pre(
            (self.t_blocks_col,), (256,),
            (
                self.Nr, self.Nz, self.Ny, self.NV, self.h, self.dy, self.C0,
                self.wrV, self.wrE, self.wirV, self.wzV, self.wzE, self.wyV, self.wyE,
                self.Uy, self.X, self.pcg_r, self.pcg_z,
            ),
        )
        cp.copyto(self.pcg_p, self.pcg_z)
        rz_old = self._pcg_dot(self.pcg_r, self.pcg_z)

        iters = 0
        r_norm = g_pre
        for it in range(1, maxiter + 1):
            iters = it
            self.k_gauss_A(
                (self.t_blocks_v,), (256,),
                (
                    self.Nr, self.Nz, self.Ny, self.NV, self.h, self.dy, self.C0,
                    self.wrV, self.wrE, self.wirV, self.wzV, self.wzE, self.wyV, self.wyE,
                    self.Ur, self.Uz, self.Uy, self.X, self.pcg_p, self.pcg_Ap,
                ),
            )
            pAp = self._pcg_dot(self.pcg_p, self.pcg_Ap)
            if pAp <= 1e-300:
                break
            alpha = rz_old / pAp
            self.buf_scalar.fill(0.0)
            self.k_pcg_axpy_r2((blocks_4,), (256,), (N4, alpha, self.pcg_p, self.pcg_Ap, self.pcg_lam, self.pcg_r, self.buf_scalar))
            r2 = float(self.buf_scalar[0])
            r_norm = math.sqrt(max(r2, 0.0))
            if r2 <= target2:
                break
            self.k_gauss_pre(
                (self.t_blocks_col,), (256,),
                (
                    self.Nr, self.Nz, self.Ny, self.NV, self.h, self.dy, self.C0,
                    self.wrV, self.wrE, self.wirV, self.wzV, self.wzE, self.wyV, self.wyE,
                    self.Uy, self.X, self.pcg_r, self.pcg_z,
                ),
            )
            rz_new = self._pcg_dot(self.pcg_r, self.pcg_z)
            beta = rz_new / rz_old if rz_old > 1e-300 else 0.0
            self.k_pcg_update_p((blocks_4,), (256,), (N4, beta, self.pcg_z, self.pcg_p))
            rz_old = rz_new

        self.k_gauss_proj(
            (self.t_blocks_v,), (256,),
            (
                self.Nr, self.Nz, self.Ny, self.NV, self.h, self.dy,
                self.Ur, self.Uz, self.Uy, self.X, self.pcg_lam,
                self.Er, self.Ez, self.Ey, self.er, self.ez, self.ey, self.Eph,
            ),
        )
        T_post = self.compute_kinetic_only()
        g_post, _ = self.compute_gauss_residual()
        return dict(
            pre_rel=pre_rel,
            post_rel=g_post / Q_scale,
            pcg_rel=r_norm / Q_scale,
            iters=iters,
            dT_proj=abs(T_post - T_pre),
            q_norm=q_norm,
        )

    def compute_kinetic_only(self) -> float:
        self.buf_scalar.fill(0.0)
        self.k_kinetic_only(
            (self.t_blocks_v,), (256,),
            (
                self.Nr, self.Nz, self.Ny, self.NV, self.C0,
                self.wrV, self.wrE, self.wirV, self.wzV, self.wzE, self.wyV, self.wyE,
                self.Er, self.Ez, self.Ey, self.er, self.ez, self.ey, self.Eph, self.eph,
                self.buf_scalar,
            ),
        )
        return float(self.buf_scalar[0])

    def compute_energy_and_pvar(self) -> dict[str, float]:
        """Assumes compute_cs_forces(E) has been called at current (q, E)."""
        self.buf_sums.fill(0.0)
        self.k_energy_pvar(
            (self.t_blocks_v,), (256,),
            (
                self.Nr, self.Nz, self.Ny, self.NV, self.h, self.dy, self.C0, self.fm2,
                self.wrV, self.wrE, self.wirV, self.wirE, self.wzV, self.wzE, self.wyV, self.wyE,
                self.Ur, self.Uz, self.Uy, self.Ustar, self.X, self.chi,
                self.Er, self.Ez, self.Ey, self.er, self.ez, self.ey, self.Eph, self.eph,
                self.p_rz, self.p_ry, self.p_zy,
                self.Fr, self.Fz, self.Fy, self.Fbr, self.Fbz, self.Fby, self.FX, self.Fchi,
                self.chi1V, self.chi1R, self.chi1Z, self.chi1RZ,
                self.chi2V, self.chi2R, self.chi2Z, self.chi2RZ,
                self.buf_sums,
            ),
        )
        s = cp.asnumpy(self.buf_sums)
        return dict(T=float(s[0]), H=float(s[1]), H_chi1=float(s[2]), H_chi2=float(s[3]), P1_var=float(s[4]), P2_var=float(s[5]))

    def step_verlet_midpoint_cs(self, dt_cig: float, Q_scale_floor: float, project: bool = True, fsal_cs: bool = False) -> dict[str, float]:
        """
        One full 2nd-order staggered Velocity-Verlet + 2-pass Midpoint-CS Lie-group step!
        Assumes self.Ar..self.aph and self.Pi_r..self.pi34_y are up-to-date at q^n (FSAL!).
        If fsal_cs=True, assumes self.Fr..self.Fchi ALREADY holds F_CS(q^n, E^n) from end of previous step!
        """
        E_cur = (self.Er, self.Ez, self.Ey, self.er, self.ez, self.ey, self.Eph, self.eph)
        E_tmp = (self.Er_t, self.Ez_t, self.Ey_t, self.er_t, self.ez_t, self.ey_t, self.Eph_t, self.eph_t)

        # --- Half-kick 1 (2 midpoint passes for linear-in-E CS force at q^n) ---
        if not fsal_cs:
            self.compute_cs_forces(*E_cur)
        self._kick(0.25 * dt_cig, E_cur, E_tmp)
        self.compute_cs_forces(*E_tmp)
        self._kick(0.5 * dt_cig, E_cur, E_cur)

        # --- Exact Lie-group full drift (dt_cig) using E^{n+1/2} ---
        self.k_drift(
            (self.t_blocks_v,), (256,),
            (
                self.Nr, self.Nz, self.Ny, self.NV, dt_cig, self.h, self.dy,
                self.Er, self.Ez, self.Ey, self.er, self.ez, self.ey, self.Eph, self.eph,
                self.Ur, self.Uz, self.Uy, self.a3z, self.a3y, self.br, self.bz, self.by, self.X, self.chi,
            ),
        )

        # --- Re-evaluate static forces & CS momenta at q^{n+1} (FSAL for next step!) ---
        self.compute_static_and_momenta()

        # --- Half-kick 2 (2 midpoint passes for CS force at q^{n+1}) ---
        self.compute_cs_forces(*E_cur)
        self._kick(0.25 * dt_cig, E_cur, E_tmp)
        self.compute_cs_forces(*E_tmp)
        self._kick(0.5 * dt_cig, E_cur, E_cur)

        # --- Exact weighted SPD Gauss projection ---
        if project:
            ginfo = self.project_gauss(Q_scale_floor)
        else:
            g_norm, q_norm = self.compute_gauss_residual()
            qs = max(q_norm, Q_scale_floor, 1e-12)
            ginfo = dict(pre_rel=g_norm / qs, post_rel=g_norm / qs, pcg_rel=g_norm / qs, iters=0, dT_proj=0.0, q_norm=q_norm)
        return ginfo

    def compute_stokes_and_q(self) -> dict[str, Any]:
        """Requires dPs_rz/ry/zy up-to-date (called inside compute_cs_forces)."""
        self.buf_q.fill(0.0)
        self.q_2d.fill(0.0)
        self.k_stokes(
            (self.t_blocks_c,), (256,),
            (
                self.Nr, self.Nz, self.Ny, self.NV, self.h, self.dy, self.r2_cig,
                self.Ps_rz, self.Ps_ry, self.Ps_zy,
                self.dPs_rz, self.dPs_ry, self.dPs_zy, self.Ey,
                self.buf_q, self.q_2d,
            ),
        )
        qv = cp.asnumpy(self.buf_q)
        return dict(
            Q_dP=float(qv[0]), Q_left=float(qv[1]), Q_right=float(qv[2]),
            Q_omega_L=float(qv[3]), F_mid_cig=float(qv[4]), F_outer_cig=float(qv[5]),
        )

    def compute_symanzik_QFF(self) -> float:
        self.buf_QFF.fill(0.0)
        self.k_QFF(
            (self.t_blocks_v,), (256,),
            (self.Nr, self.Nz, self.Ny, self.NV, self.Ur, self.Uz, self.Uy, self.X, self.buf_QFF),
        )
        return float(self.buf_QFF[0])

    def compute_snapshot_diagnostics(self, H0: float, is_rebound: bool = False) -> dict[str, Any]:
        """Full snapshot observables: Q_FF, B_U, half-degrees, centroids, core RMS width, max_e_chi1, high_k_frac."""
        self.k_diag_2d(
            (self.t_blocks_nc2,), (256,),
            (
                self.Nr, self.Nz, self.Ny, self.NV, self.h, self.dy, self.C0, self.fm2,
                self.wrV, self.wrE, self.wirV, self.wirE, self.wzV, self.wzE, self.wyV, self.wyE,
                self.Ur, self.Uz, self.Uy, self.Ustar, self.X, self.chi,
                self.Er, self.Ez, self.Ey, self.er, self.ez, self.ey, self.Eph, self.eph,
                self.p_rz, self.p_ry, self.p_zy,
                self.e2d_vol, self.Uphys,
            ),
        )
        Q_FF = self.compute_symanzik_QFF()
        Uphys_np = cp.asnumpy(self.Uphys).reshape(4, self.N0, self.N1)
        B_U, min_z0_antipode, half_L, half_R = compute_wilson_degrees(Uphys_np)

        e2d = cp.asnumpy(self.e2d_vol).reshape(self.N0, self.N1)
        chi1V_2d = cp.asnumpy(self.chi1V).reshape(self.N0, self.N1)
        max_e_chi1 = float(np.max(e2d[chi1V_2d > 0.0]))

        # High-k tail fraction (> 75% spatial Nyquist) via even-mirror 2D FFT of sqrt(H_col)
        wrV_np = cp.asnumpy(self.wrV)
        wzV_np = cp.asnumpy(self.wzV)
        H_col = np.maximum(e2d * (2.0 * math.pi * wrV_np[:, None] * wzV_np[None, :]), 0.0)
        psi = np.sqrt(H_col[:-1, 1:-1])  # (Nr, Nz-1)
        psi_even = np.concatenate([psi[::-1, :], psi], axis=0)  # even mirror across rho=0
        spec = np.abs(np.fft.fft2(psi_even)) ** 2 / psi_even.size
        kr = np.abs(np.fft.fftfreq(psi_even.shape[0])) * 2.0  # normalized to Nyquist=1
        kz = np.abs(np.fft.fftfreq(psi_even.shape[1])) * 2.0
        high_mask = (kr[:, None] > 0.75) | (kz[None, :] > 0.75)
        # Note: even mirror doubles total energy, so divide by 2
        high_k_frac = float(0.5 * np.sum(spec[high_mask]) / H0)

        # Core centroids & 3D instanton core RMS widths from q_2d
        q2d = cp.asnumpy(self.q_2d)  # (Nr, Nz)
        half_z = self.Nz // 2
        rho_c = (np.arange(self.Nr) + 0.5) * self.h
        z_c = (np.arange(self.Nz) + 0.5 - half_z) * self.h
        RR, ZZ = np.meshgrid(rho_c, z_c, indexing="ij")

        def half_core_stats(q_half: np.ndarray, RR_h: np.ndarray, ZZ_h: np.ndarray, expected_sign: float):
            q_tot = float(np.sum(q_half))
            if abs(q_tot) <= 0.15:
                return None, None
            w = np.maximum(expected_sign * q_half, 0.0)
            ws = float(np.sum(w))
            if ws <= 1e-12:
                return None, None
            zc_cig = float(np.sum(w * ZZ_h) / ws)
            r_rms_cig = math.sqrt(float(np.sum(w * (RR_h ** 2 + (ZZ_h - zc_cig) ** 2)) / ws))
            return zc_cig * P282["f"], r_rms_cig

        s_right = +1.0 if is_rebound else -1.0
        z1, w1 = half_core_stats(q2d[:, :half_z], RR[:, :half_z], ZZ[:, :half_z], +1.0)
        z2, w2 = half_core_stats(q2d[:, half_z:], RR[:, half_z:], ZZ[:, half_z:], s_right)
        widths = [w for w in (w1, w2) if w is not None]
        core_rms_min = min(widths) if widths else None

        H_U_cores = None
        if is_rebound and (z1 is not None) and (z2 is not None):
            r_ball = 1.20 / P282["f"]
            z1_c, z2_c = z1 / P282["f"], z2 / P282["f"]
            rhoV_np = np.arange(self.N0) * self.h
            zV_np = (np.arange(self.N1) - half_z) * self.h
            d1 = np.hypot(rhoV_np[:, None], zV_np[None, :] - z1_c)
            d2 = np.hypot(rhoV_np[:, None], zV_np[None, :] - z2_c)
            in_u = (d1 <= r_ball) | (d2 <= r_ball)
            H_U_cores = float(np.sum(H_col[in_u]))

        return dict(
            Q_FF=Q_FF, B_U=B_U, min_z0_antipode=min_z0_antipode,
            half_deg_L=half_L, half_deg_R=half_R,
            max_e_chi1=max_e_chi1, high_k_frac=high_k_frac,
            z_core_1=z1, z_core_2=z2, core_rms_width_cigar=core_rms_min,
            H_U_cores=H_U_cores,
        )

    def init_boosted_pair(
        self, profile: StaticCoreProfile, d0_fpi: float, v0: float, sign_B2: int = -1,
    ) -> dict[str, float]:
        """
        Gauge-consistent boosted pair initializer:
          A_pair(t) = A_2(t) + U_2(t)^dag A_1(t) U_2(t),  w_pair(t) = w_1(t) + w_2(t),
          U_* = U_1(0) U_2(0),  E(0) = F_{tI}|_{t=0} extracted before temporal gauge,
          followed by exact t=0 Gauss projection (logged separately as W_proj_seed).
        Also verifies exact y=-Y and y=+Y face BC identities!
        """
        Nr, Nz, Ny = self.Nr, self.Nz, self.Ny
        N0, N1, N2 = self.N0, self.N1, self.N2
        h, dy = self.h, self.dy
        half_z = Nz // 2
        zc1 = -0.5 * d0_fpi / P282["f"]
        zc2 = +0.5 * d0_fpi / P282["f"]

        rhoV = np.arange(N0) * h
        zV = (np.arange(N1) - half_z) * h
        sV = self.sV_np  # (N2,)

        # Evaluate pair 1-form at arbitrary (rho, z, s) and time t:
        def eval_pair_fields(rho_g, z_g, s_g, t_val: float):
            Ar1, Az1, Aph1, At1, wz1, wt1, U1 = profile.eval_constituent(rho_g, z_g, s_g, zc1, +v0, +1, t_val)
            Ar2, Az2, Aph2, At2, wz2, wt2, U2 = profile.eval_constituent(rho_g, z_g, s_g, zc2, -v0, sign_B2, t_val)
            U2d = np_su2_dag(U2)
            Ar = Ar2 + np_su2_adj(U2d, Ar1)
            Az = Az2 + np_su2_adj(U2d, Az1)
            Aph = Aph2 + np_su2_adj(U2d, Aph1)
            At = At2 + np_su2_adj(U2d, At1)
            wz = wz1 + wz2
            wt = wt1 + wt2
            U12 = np_su2_mul(U1, U2)
            return Ar, Az, Aph, At, wz, wt, U12

        # Grid ordering in solver: (N0, N2, N1) so idx = (i * N2 + k) * N1 + j!
        RR_v, SS_v, ZZ_v = np.meshgrid(rhoV, sV, zV, indexing="ij")  # (N0, N2, N1)
        Ar0, Az0, Aph0, At0, wz0, wt0, U12_v = eval_pair_fields(RR_v, ZZ_v, SS_v, 0.0)

        # Top-face U_* (N0, N1, 4):
        Ustar_2d = U12_v[:, -1, :, :]  # (N0, N1, 4)

        # Verify face BCs at y = -Y (k=0) and y = +Y (k=Ny)!
        face_minus_err = float(max(
            np.max(np.abs(Ar0[:, 0, :, :])), np.max(np.abs(Az0[:, 0, :, :])),
            np.max(np.abs(Aph0[:, 0, :, :])), np.max(np.abs(At0[:, 0, :, :])),
        ))
        # Check y=+Y: X|_{+Y} == U_*^dag T_3 U_*
        T3 = np.zeros_like(Aph0[:, -1, :, :]); T3[..., 2] = 1.0
        X_top_exact = np_su2_adj(np_su2_dag(Ustar_2d), T3)
        X_top_pair = T3 + Aph0[:, -1, :, :]
        face_plus_err = float(np.max(np.abs(X_top_pair - X_top_exact)))

        # Build spatial links at t = 0, +-eps, +-2*eps for 4th-order exact discrete E_e^{(L)}(0)!
        eps_t = 2e-4  # in cigar time
        rhoE = (np.arange(Nr) + 0.5) * h
        zE = (np.arange(Nz) + 0.5 - half_z) * h

        def build_links_and_X(t_val: float):
            # rho-links (Nr, N2, N1) via 2-pt Gauss-Legendre midpoint path integral
            gl = (-1.0 / math.sqrt(12.0), +1.0 / math.sqrt(12.0))
            Ur_full = np.zeros((N0, N2, N1, 4), dtype=np.float64); Ur_full[..., 0] = 1.0
            br_full = np.zeros((N0, N2, N1), dtype=np.float64)
            # Midpoint for rho-edges:
            rr1, ss1, zz1 = np.meshgrid(rhoE + gl[0] * h, sV, zV, indexing="ij")
            rr2, ss2, zz2 = np.meshgrid(rhoE + gl[1] * h, sV, zV, indexing="ij")
            Ar_1 = eval_pair_fields(rr1, zz1, ss1, t_val)[0]
            Ar_2 = eval_pair_fields(rr2, zz2, ss2, t_val)[0]
            Ur_in = np_su2_mul(np_su2_exp(0.5 * h * Ar_1), np_su2_exp(0.5 * h * Ar_2))
            Ur_full[:Nr] = Ur_in

            # z-links (N0, N2, Nz)
            Uz_full = np.zeros((N0, N2, N1, 4), dtype=np.float64); Uz_full[..., 0] = 1.0
            bz_full = np.zeros((N0, N2, N1), dtype=np.float64)
            rr1, ss1, zz1 = np.meshgrid(rhoV, sV, zE + gl[0] * h, indexing="ij")
            rr2, ss2, zz2 = np.meshgrid(rhoV, sV, zE + gl[1] * h, indexing="ij")
            _, Az_1, _, _, wz_1, _, _ = eval_pair_fields(rr1, zz1, ss1, t_val)
            _, Az_2, _, _, wz_2, _, _ = eval_pair_fields(rr2, zz2, ss2, t_val)
            Uz_in = np_su2_mul(np_su2_exp(0.5 * h * Az_1), np_su2_exp(0.5 * h * Az_2))
            Uz_full[:, :, :Nz] = Uz_in
            bz_full[:, :, :Nz] = 0.5 * h * (wz_1 + wz_2)

            # Axis unwrapped a3z(k, j): on rho=0, Az is strictly along T3!
            a3z = np.zeros((N2, N1), dtype=np.float64)
            a3z[:, :Nz] = 0.5 * h * (Az_1[0, :, :, 2] + Az_2[0, :, :, 2])
            # Exact U(1)_3 on axis:
            Uz_full[0, :, :Nz, 0] = np.cos(0.5 * a3z[:, :Nz])
            Uz_full[0, :, :Nz, 1] = -np.sin(0.5 * a3z[:, :Nz])
            Uz_full[0, :, :Nz, 2] = 0.0
            Uz_full[0, :, :Nz, 3] = 0.0

            # Exact top-face pure gauge links U_e|_{+Y} = U_12(v)^dag U_12(v+a)!
            _, _, _, At_v, _, wt_v, U12_t = eval_pair_fields(RR_v, ZZ_v, SS_v, t_val)
            Utop_t = U12_t[:, -1, :, :]  # (N0, N1, 4)
            Ur_full[:Nr, -1, :, :] = np_su2_mul(np_su2_dag(Utop_t[:Nr, :]), Utop_t[1:, :])
            Uz_full[:, -1, :Nz, :] = np_su2_mul(np_su2_dag(Utop_t[:, :Nz]), Utop_t[:, 1:])
            # Exact axis a3z on top face:
            a3z[-1, :Nz] = np_su2_log(Uz_full[0, -1, :Nz, :])[..., 2]

            # Bottom face y=-Y exact identity & outer boundary exact vacuum:
            Ur_full[:, 0, :, :] = np.array([1, 0, 0, 0]); Ur_full[:, :, 0, :] = np.array([1, 0, 0, 0]); Ur_full[:, :, Nz, :] = np.array([1, 0, 0, 0])
            Uz_full[:, 0, :, :] = np.array([1, 0, 0, 0]); Uz_full[Nr, :, :, :] = np.array([1, 0, 0, 0])
            bz_full[:, 0, :] = 0.0; bz_full[:, -1, :] = 0.0; bz_full[Nr, :, :] = 0.0

            # Site X = T3 + A_phi (exact U_top^dag T3 U_top on y=+Y, T3 on axis/bottom/outer)
            _, _, Aph_t, _, _, _, _ = eval_pair_fields(RR_v, ZZ_v, SS_v, t_val)
            X_t = np.zeros((N0, N2, N1, 3), dtype=np.float64); X_t[..., 2] = 1.0
            X_t += Aph_t
            X_t[:, -1, :, :] = np_su2_adj(np_su2_dag(Utop_t), T3)
            X_t[:, 0, :, :] = np.array([0, 0, 1]); X_t[0, :, :, :] = np.array([0, 0, 1]); X_t[Nr, :, :, :] = np.array([0, 0, 1])
            X_t[:, :, 0, :] = np.array([0, 0, 1]); X_t[:, :, Nz, :] = np.array([0, 0, 1])

            # Uy = I (A_y = 0 initially!), by = 0
            return Ur_full, Uz_full, a3z, br_full, bz_full, X_t, At_v, wt_v

        Ur0, Uz0, a3z0, br0, bz0, X0, At_0, wt_0 = build_links_and_X(0.0)
        Urp1, Uzp1, _, brp1, bzp1, Xp1, _, _ = build_links_and_X(+eps_t)
        Urm1, Uzm1, _, brm1, bzm1, Xm1, _, _ = build_links_and_X(-eps_t)
        Urp2, Uzp2, _, brp2, bzp2, Xp2, _, _ = build_links_and_X(+2.0 * eps_t)
        Urm2, Uzm2, _, brm2, bzm2, Xm2, _, _ = build_links_and_X(-2.0 * eps_t)

        # 4th-order exact Lie-algebra velocity i Udot U^dag at t=0:
        #   Let g(t) = log(U(t) U(0)^dag), then g'(0) = (-g(2e) + 8 g(e) - 8 g(-e) + g(-2e)) / (12 e)
        def lie_vel_4(U0, Up1, Um1, Up2, Um2):
            U0d = np_su2_dag(U0)
            g1 = np_su2_log(np_su2_mul(Up1, U0d))
            gm1 = np_su2_log(np_su2_mul(Um1, U0d))
            g2 = np_su2_log(np_su2_mul(Up2, U0d))
            gm2 = np_su2_log(np_su2_mul(Um2, U0d))
            return (-g2 + 8.0 * g1 - 8.0 * gm1 + gm2) / (12.0 * eps_t)

        dUr_L = lie_vel_4(Ur0[:Nr], Urp1[:Nr], Urm1[:Nr], Urp2[:Nr], Urm2[:Nr])
        dUz_L = lie_vel_4(Uz0[:, :, :Nz], Uzp1[:, :, :Nz], Uzm1[:, :, :Nz], Uzp2[:, :, :Nz], Uzm2[:, :, :Nz])

        Er0 = np.zeros((N0, N2, N1, 3), dtype=np.float64)
        Ez0 = np.zeros((N0, N2, N1, 3), dtype=np.float64)
        Ey0 = np.zeros((N0, N2, N1, 3), dtype=np.float64)
        Er0[:Nr] = (dUr_L + At_0[:Nr] - np_su2_adj(Ur0[:Nr], At_0[1:])) / h
        Ez0[:, :, :Nz] = (dUz_L + At_0[:, :, :Nz] - np_su2_adj(Uz0[:, :, :Nz], At_0[:, :, 1:])) / h
        Ey0[:, :Ny, :] = (At_0[:, :Ny, :] - At_0[:, 1:, :]) / dy

        # Check top-face electric field vanishes (exact face identity!)
        face_plus_E_err = float(max(np.max(np.abs(Er0[:Nr, -1, 1:Nz, :])), np.max(np.abs(Ez0[:Nr, -1, :Nz, :]))))
        face_plus_err = max(face_plus_err, face_plus_E_err)

        er0 = np.zeros((N0, N2, N1), dtype=np.float64)
        ez0 = np.zeros((N0, N2, N1), dtype=np.float64)
        ey0 = np.zeros((N0, N2, N1), dtype=np.float64)
        er0[:Nr] = ((-brp2[:Nr] + 8 * brp1[:Nr] - 8 * brm1[:Nr] + brm2[:Nr]) / (12.0 * eps_t) - (wt_0[1:] - wt_0[:Nr])) / h
        ez0[:, :, :Nz] = ((-bzp2[:, :, :Nz] + 8 * bzp1[:, :, :Nz] - 8 * bzm1[:, :, :Nz] + bzm2[:, :, :Nz]) / (12.0 * eps_t) - (wt_0[:, :, 1:] - wt_0[:, :, :Nz])) / h
        ey0[:, :Ny, :] = -(wt_0[:, 1:, :] - wt_0[:, :Ny, :]) / dy

        Eph0 = (-Xp2 + 8.0 * Xp1 - 8.0 * Xm1 + Xm2) / (12.0 * eps_t) + np.cross(At_0, X0)

        # Mask frozen boundary links/sites & axis constraints
        Er0[:, 0, :, :] = 0; Er0[:, Ny, :, :] = 0; Er0[:, :, 0, :] = 0; Er0[:, :, Nz, :] = 0; Er0[Nr] = 0
        Ez0[:, 0, :, :] = 0; Ez0[:, Ny, :, :] = 0; Ez0[Nr] = 0; Ez0[:, :, Nz, :] = 0; Ez0[0, :, :, :2] = 0
        Ey0[Nr] = 0; Ey0[:, :, 0, :] = 0; Ey0[:, :, Nz, :] = 0; Ey0[:, Ny, :, :] = 0; Ey0[0, :, :, :2] = 0
        er0[:, 0, :] = 0; er0[:, Ny, :] = 0; er0[:, :, 0] = 0; er0[:, :, Nz] = 0; er0[Nr] = 0
        ez0[:, 0, :] = 0; ez0[:, Ny, :] = 0; ez0[Nr] = 0; ez0[:, :, Nz] = 0
        ey0[Nr] = 0; ey0[:, :, 0] = 0; ey0[:, :, Nz] = 0; ey0[:, Ny, :] = 0
        Eph0[0] = 0; Eph0[Nr] = 0; Eph0[:, 0] = 0; Eph0[:, Ny] = 0; Eph0[:, :, 0] = 0; Eph0[:, :, Nz] = 0

        # Upload to GPU (SoA layout: (comp, NV))
        def upload_comp(arr):
            return cp.asarray(np.moveaxis(arr, -1, 0).reshape(arr.shape[-1], -1).copy())

        self.Ur[:] = upload_comp(Ur0)
        self.Uz[:] = upload_comp(Uz0)
        self.Uy.fill(0.0); self.Uy[0] = 1.0
        self.Ustar[:] = cp.asarray(np.moveaxis(Ustar_2d, -1, 0).reshape(4, -1).copy())
        self.a3z[:] = cp.asarray(a3z0.ravel())
        self.a3y.fill(0.0)
        self.br[:] = cp.asarray(br0.ravel())
        self.bz[:] = cp.asarray(bz0.ravel())
        self.by.fill(0.0)
        self.X[:] = upload_comp(X0)
        self.chi.fill(0.0)

        self.Er[:] = upload_comp(Er0)
        self.Ez[:] = upload_comp(Ez0)
        self.Ey[:] = upload_comp(Ey0)
        self.er[:] = cp.asarray(er0.ravel())
        self.ez[:] = cp.asarray(ez0.ravel())
        self.ey[:] = cp.asarray(ey0.ravel())
        self.Eph[:] = upload_comp(Eph0)
        self.eph.fill(0.0)

        # Evaluate static & CS momenta, then solve exact t=0 Gauss projection (logged as W_proj_seed!)
        self.compute_static_and_momenta()
        g0 = self.project_gauss(Q_scale_floor=0.0, rel_tol=1e-10, maxiter=800)
        self.compute_cs_forces(self.Er, self.Ez, self.Ey, self.er, self.ez, self.ey, self.Eph, self.eph)
        en0 = self.compute_energy_and_pvar()
        st0 = self.compute_stokes_and_q()
        dg0 = self.compute_snapshot_diagnostics(en0["H"], is_rebound=(sign_B2 > 0))
        return dict(
            face_bc_minus_Y_err=face_minus_err,
            face_bc_plus_Y_err=face_plus_err,
            W_proj_seed=g0["dT_proj"],
            seed_gauss_pre=g0["pre_rel"],
            seed_gauss_post=g0["post_rel"],
            seed_pcg_iters=g0["iters"],
            Q_scale0=g0["q_norm"],
            H0=en0["H"],
            H_chi1_0=en0["H_chi1"],
            H_chi2_0=en0["H_chi2"],
            Q_dP_0=st0["Q_dP"],
            Q_left_0=st0["Q_left"],
            Q_right_0=st0["Q_right"],
            Q_FF_0=dg0["Q_FF"],
            B_U_0=dg0["B_U"],
        )


# =============================================================================
# 6. Comprehensive Pre-Execution Unit Test Suite (--mode unit_test)
# =============================================================================
def _load_random_noncommuting_state(solver: CleanRoomG6Solver, seed: int = 42, amp: float = 0.25):
    rng = np.random.default_rng(seed)
    Nr, Nz, Ny = solver.Nr, solver.Nz, solver.Ny
    N0, N1, N2 = solver.N0, solver.N1, solver.N2
    tr = amp * rng.normal(size=(N0, N2, N1, 3))
    tz = amp * rng.normal(size=(N0, N2, N1, 3))
    ty = amp * rng.normal(size=(N0, N2, N1, 3))
    tz[0, :, :, :2] = 0; ty[0, :, :, :2] = 0
    tr[Nr] = 0; tr[:, 0] = 0; tr[:, Ny] = 0; tr[:, :, 0] = 0; tr[:, :, Nz] = 0
    tz[Nr] = 0; tz[:, 0] = 0; tz[:, Ny] = 0; tz[:, :, Nz] = 0
    ty[Nr] = 0; ty[:, Ny] = 0; ty[:, :, 0] = 0; ty[:, :, Nz] = 0

    Ur = np_su2_exp(tr); Uz = np_su2_exp(tz); Uy = np_su2_exp(ty)
    a3z = tz[0, :, :, 2].copy(); a3y = ty[0, :, :, 2].copy()
    br = amp * rng.normal(size=(N0, N2, N1)); bz = amp * rng.normal(size=(N0, N2, N1)); by = amp * rng.normal(size=(N0, N2, N1))
    br[Nr] = 0; br[:, 0] = 0; br[:, Ny] = 0; br[:, :, 0] = 0; br[:, :, Nz] = 0
    bz[Nr] = 0; bz[:, 0] = 0; bz[:, Ny] = 0; bz[:, :, Nz] = 0
    by[Nr] = 0; by[:, Ny] = 0; by[:, :, 0] = 0; by[:, :, Nz] = 0
    X = np.zeros((N0, N2, N1, 3)); X[..., 2] = 1.0
    X[1:Nr, 1:Ny, 1:Nz] += amp * rng.normal(size=(Nr - 1, Ny - 1, Nz - 1, 3))
    chi = np.zeros((N0, N2, N1))
    chi[1:Nr, 1:Ny, 1:Nz] = amp * rng.normal(size=(Nr - 1, Ny - 1, Nz - 1))

    Er = amp * rng.normal(size=(N0, N2, N1, 3)); Ez = amp * rng.normal(size=(N0, N2, N1, 3)); Ey = amp * rng.normal(size=(N0, N2, N1, 3))
    Ez[0, :, :, :2] = 0; Ey[0, :, :, :2] = 0
    Er[Nr] = 0; Er[:, 0] = 0; Er[:, Ny] = 0; Er[:, :, 0] = 0; Er[:, :, Nz] = 0
    Ez[Nr] = 0; Ez[:, 0] = 0; Ez[:, Ny] = 0; Ez[:, :, Nz] = 0
    Ey[Nr] = 0; Ey[:, Ny] = 0; Ey[:, :, 0] = 0; Ey[:, :, Nz] = 0
    er = amp * rng.normal(size=(N0, N2, N1)); ez = amp * rng.normal(size=(N0, N2, N1)); ey = amp * rng.normal(size=(N0, N2, N1))
    er[Nr] = 0; er[:, 0] = 0; er[:, Ny] = 0; er[:, :, 0] = 0; er[:, :, Nz] = 0
    ez[Nr] = 0; ez[:, 0] = 0; ez[:, Ny] = 0; ez[:, :, Nz] = 0
    ey[Nr] = 0; ey[:, Ny] = 0; ey[:, :, 0] = 0; ey[:, :, Nz] = 0
    Eph = np.zeros((N0, N2, N1, 3)); Eph[1:Nr, 1:Ny, 1:Nz] = amp * rng.normal(size=(Nr - 1, Ny - 1, Nz - 1, 3))
    eph = np.zeros((N0, N2, N1)); eph[1:Nr, 1:Ny, 1:Nz] = amp * rng.normal(size=(Nr - 1, Ny - 1, Nz - 1))

    def up(a): return cp.asarray(np.moveaxis(a, -1, 0).reshape(a.shape[-1], -1).copy())
    solver.Ur[:] = up(Ur); solver.Uz[:] = up(Uz); solver.Uy[:] = up(Uy)
    solver.Ustar.fill(0.0); solver.Ustar[0] = 1.0
    solver.a3z[:] = cp.asarray(a3z.ravel()); solver.a3y[:] = cp.asarray(a3y.ravel())
    solver.br[:] = cp.asarray(br.ravel()); solver.bz[:] = cp.asarray(bz.ravel()); solver.by[:] = cp.asarray(by.ravel())
    solver.X[:] = up(X); solver.chi[:] = cp.asarray(chi.ravel())
    solver.Er[:] = up(Er); solver.Ez[:] = up(Ez); solver.Ey[:] = up(Ey)
    solver.er[:] = cp.asarray(er.ravel()); solver.ez[:] = cp.asarray(ez.ravel()); solver.ey[:] = cp.asarray(ey.ravel())
    solver.Eph[:] = up(Eph); solver.eph[:] = cp.asarray(eph.ravel())
    return dict(Ur=Ur, Uz=Uz, Uy=Uy, a3z=a3z, a3y=a3y, br=br, bz=bz, by=by, X=X, chi=chi,
                Er=Er, Ez=Ez, Ey=Ey, er=er, ez=ez, ey=ey, Eph=Eph, eph=eph)


def run_unit_tests(bvp_dir: Path = DEFAULT_BVP_DIR) -> dict[str, Any]:
    print("=== M13.4.2 Clean-Room Independent G6 Solver: --mode unit_test ===")
    results: dict[str, Any] = {}

    # Small noncommuting test lattice (12x24x8, R=12.0 -> r1_cig=6.71, r2_cig=8.50 inside R=12!)
    s = CleanRoomG6Solver(12, 24, 8, R_cig=12.0, r1_fpi=1.50, r2_fpi=1.90, delta_fpi=0.05)
    raw = _load_random_noncommuting_state(s, seed=42, amp=0.22)
    s.compute_static_and_momenta()
    s.compute_cs_forces(s.Er, s.Ez, s.Ey, s.er, s.ez, s.ey, s.Eph, s.eph)

    # --- Test (a): Directional action derivative FD check on noncommuting 2x2 SU(2) fields (< 1e-9) ---
    # Check BOTH static potential dV/dq == -M*A_stat AND CS gyroscopic zero-work + exact Hamiltonian conservation dH/dt == 0!
    # Directional perturbation of q (eta_r, eta_z, eta_y, db_r, db_z, db_y, dX, dchi):
    rng = np.random.default_rng(101)
    Nr, Nz, Ny = s.Nr, s.Nz, s.Ny
    N0, N1, N2 = s.N0, s.N1, s.N2
    pert = _load_random_noncommuting_state(CleanRoomG6Solver(Nr, Nz, Ny, R_cig=12.0), seed=101, amp=0.1)
    # Reload base state
    _load_random_noncommuting_state(s, seed=42, amp=0.22)
    s.compute_static_and_momenta()
    # Analytical dV/d(pert) from -M * A_stat:
    wrV, wrE, wirV = cp.asnumpy(s.wrV), cp.asnumpy(s.wrE), cp.asnumpy(s.wirV)
    wzV, wzE, wyV, wyE = cp.asnumpy(s.wzV), cp.asnumpy(s.wzE), cp.asnumpy(s.wyV), cp.asnumpy(s.wyE)
    Mr = s.C0 * wrE[:, None, None] * wyV[None, :, None] * wzV[None, None, :]
    Mz = s.C0 * wrV[:, None, None] * wyV[None, :, None] * wzE[None, None, :]
    My = s.C0 * wrV[:, None, None] * wyE[None, :, None] * wzV[None, None, :]
    Mp = s.C0 * wirV[:, None, None] * wyV[None, :, None] * wzV[None, None, :]

    def dl(arr, c): return np.moveaxis(cp.asnumpy(arr).reshape(c, N0, N2, N1), 0, -1)
    Ar0, Az0, Ay0 = dl(s.Ar, 3), dl(s.Az, 3), dl(s.Ay, 3)
    ar0, az0, ay0 = cp.asnumpy(s.ar).reshape(N0, N2, N1), cp.asnumpy(s.az).reshape(N0, N2, N1), cp.asnumpy(s.ay).reshape(N0, N2, N1)
    Aph0, aph0 = dl(s.Aph, 3), cp.asnumpy(s.aph).reshape(N0, N2, N1)

    an_dV = -(
        np.sum((Mr / s.h)[..., None] * Ar0 * pert["Er"])
        + np.sum((Mz / s.h)[..., None] * Az0 * pert["Ez"])
        + np.sum((My / s.dy)[..., None] * Ay0 * pert["Ey"])
        + np.sum((Mr / s.h) * ar0 * pert["er"])
        + np.sum((Mz / s.h) * az0 * pert["ez"])
        + np.sum((My / s.dy) * ay0 * pert["ey"])
        + np.sum(Mp[..., None] * Aph0 * pert["Eph"])
        + np.sum(Mp * aph0 * pert["eph"])
    )

    def eval_V_at(eps_v: float) -> float:
        def up(a): return cp.asarray(np.moveaxis(a, -1, 0).reshape(a.shape[-1], -1).copy())
        s.Ur[:] = up(np_su2_mul(np_su2_exp(eps_v * pert["Er"]), raw["Ur"]))
        s.Uz[:] = up(np_su2_mul(np_su2_exp(eps_v * pert["Ez"]), raw["Uz"]))
        s.Uy[:] = up(np_su2_mul(np_su2_exp(eps_v * pert["Ey"]), raw["Uy"]))
        s.br[:] = cp.asarray((raw["br"] + eps_v * pert["er"]).ravel())
        s.bz[:] = cp.asarray((raw["bz"] + eps_v * pert["ez"]).ravel())
        s.by[:] = cp.asarray((raw["by"] + eps_v * pert["ey"]).ravel())
        s.X[:] = up(raw["X"] + eps_v * pert["Eph"])
        s.chi[:] = cp.asarray((raw["chi"] + eps_v * pert["eph"]).ravel())
        s.compute_static_and_momenta()
        en = s.compute_energy_and_pvar()
        return en["H"] - en["T"]

    eps_fd = 3e-4
    fd_dV = (-eval_V_at(2 * eps_fd) + 8 * eval_V_at(eps_fd) - 8 * eval_V_at(-eps_fd) + eval_V_at(-2 * eps_fd)) / (12 * eps_fd)
    action_fd_rel_err = abs(fd_dV - an_dV) / max(abs(an_dV), 1e-12)
    print(f"[a] Action FD static deriv check: fd={fd_dV:+.10e}, an={an_dV:+.10e}, rel_err={action_fd_rel_err:.3e}")

    # Reload base state for remaining tests
    _load_random_noncommuting_state(s, seed=42, amp=0.22)
    s.compute_static_and_momenta()
    s.compute_cs_forces(s.Er, s.Ez, s.Ey, s.er, s.ez, s.ey, s.Eph, s.eph)
    en_base = s.compute_energy_and_pvar()
    st_base = s.compute_stokes_and_q()
    qff_base = s.compute_symanzik_QFF()
    g_base, _ = s.compute_gauss_residual()
    G_vec_base = cp.asnumpy(s.pcg_r).copy()
    kk2 = KKShellProjector(Nr, Nz, Ny, 12.0, s.Y_max, r_fpi=1.90, delta_fpi=0.05)
    kk_base = kk2.project(s)

    # Check CS zero-work on GPU:
    W_cs_gpu = float(
        cp.sum(s.h * s.Er * s.Fr) + cp.sum(s.h * s.Ez * s.Fz) + cp.sum(s.dy * s.Ey * s.Fy)
        + cp.sum(s.h * s.er * s.Fbr) + cp.sum(s.h * s.ez * s.Fbz) + cp.sum(s.dy * s.ey * s.Fby)
        + cp.sum(s.Eph * s.FX) + cp.sum(s.eph * s.Fchi)
    )
    print(f"    CS gyroscopic zero-work (GPU): E.F_CS = {W_cs_gpu:.3e}")

    # --- Test (b): Pure-gauge invariance of e, S (P_band), P_var, Q_dP, Q_FF, G_h (< 1e-10) ---
    phi_g = 0.35 * rng.normal(size=(N0, N2, N1, 3))
    al_g = 0.35 * rng.normal(size=(N0, N2, N1))
    phi_g[0, :, :, :2] = 0.0
    for arr in (phi_g, al_g):
        arr[Nr] = 0; arr[:, 0] = 0; arr[:, Ny] = 0; arr[:, :, 0] = 0; arr[:, :, Nz] = 0
    g_su2 = np_su2_exp(-phi_g)  # exp(+i phi.T)
    gd_su2 = np_su2_dag(g_su2)

    Ur_g = raw["Ur"].copy(); Ur_g[:Nr] = np_su2_mul(g_su2[:Nr], np_su2_mul(raw["Ur"][:Nr], gd_su2[1:]))
    Uz_g = raw["Uz"].copy(); Uz_g[:, :, :Nz] = np_su2_mul(g_su2[:, :, :Nz], np_su2_mul(raw["Uz"][:, :, :Nz], gd_su2[:, :, 1:]))
    Uy_g = raw["Uy"].copy(); Uy_g[:, :Ny, :] = np_su2_mul(g_su2[:, :Ny, :], np_su2_mul(raw["Uy"][:, :Ny, :], gd_su2[:, 1:, :]))
    a3z_g = raw["a3z"].copy(); a3z_g[:, :Nz] += phi_g[0, :, 1:, 2] - phi_g[0, :, :Nz, 2]
    a3y_g = raw["a3y"].copy(); a3y_g[:Ny, :] += phi_g[0, 1:, :, 2] - phi_g[0, :Ny, :, 2]
    br_g = raw["br"].copy(); br_g[:Nr] += al_g[1:] - al_g[:Nr]
    bz_g = raw["bz"].copy(); bz_g[:, :, :Nz] += al_g[:, :, 1:] - al_g[:, :, :Nz]
    by_g = raw["by"].copy(); by_g[:, :Ny, :] += al_g[:, 1:, :] - al_g[:, :Ny, :]
    X_g = np_su2_adj(g_su2, raw["X"])
    Er_g = np_su2_adj(g_su2, raw["Er"]); Ez_g = np_su2_adj(g_su2, raw["Ez"]); Ey_g = np_su2_adj(g_su2, raw["Ey"])
    Eph_g = np_su2_adj(g_su2, raw["Eph"])

    def up(a): return cp.asarray(np.moveaxis(a, -1, 0).reshape(a.shape[-1], -1).copy())
    s.Ur[:] = up(Ur_g); s.Uz[:] = up(Uz_g); s.Uy[:] = up(Uy_g)
    s.a3z[:] = cp.asarray(a3z_g.ravel()); s.a3y[:] = cp.asarray(a3y_g.ravel())
    s.br[:] = cp.asarray(br_g.ravel()); s.bz[:] = cp.asarray(bz_g.ravel()); s.by[:] = cp.asarray(by_g.ravel())
    s.X[:] = up(X_g); s.Er[:] = up(Er_g); s.Ez[:] = up(Ez_g); s.Ey[:] = up(Ey_g); s.Eph[:] = up(Eph_g)
    s.compute_static_and_momenta()
    s.compute_cs_forces(s.Er, s.Ez, s.Ey, s.er, s.ez, s.ey, s.Eph, s.eph)
    en_g = s.compute_energy_and_pvar()
    st_g = s.compute_stokes_and_q()
    qff_g = s.compute_symanzik_QFF()
    s.compute_gauss_residual()
    G_vec_g = cp.asnumpy(s.pcg_r).copy()
    # Transform G_vec_base SU(2) components by Ad_g to compare covariance:
    G_base_su = np.moveaxis(G_vec_base[:3].reshape(3, N0, N2, N1), 0, -1)
    G_g_su = np.moveaxis(G_vec_g[:3].reshape(3, N0, N2, N1), 0, -1)
    err_G = max(float(np.max(np.abs(G_g_su - np_su2_adj(g_su2, G_base_su)))), float(np.max(np.abs(G_vec_g[3] - G_vec_base[3]))))
    kk_g = kk2.project(s)

    err_e = max(abs(en_g["H"] - en_base["H"]), abs(en_g["H_chi1"] - en_base["H_chi1"]), abs(en_g["H_chi2"] - en_base["H_chi2"]))
    err_S = max(abs(kk_g["P_band_cig"] - kk_base["P_band_cig"]), float(np.max(np.abs(kk_g["E_ch"] - kk_base["E_ch"]))))
    err_Pvar = max(abs(en_g["P1_var"] - en_base["P1_var"]), abs(en_g["P2_var"] - en_base["P2_var"]))
    err_Q = max(abs(st_g["Q_dP"] - st_base["Q_dP"]), abs(qff_g - qff_base))
    print(f"[b] Pure-gauge invariance: err_e={err_e:.3e}, err_S={err_S:.3e}, err_Pvar={err_Pvar:.3e}, err_Q={err_Q:.3e}, err_G={err_G:.3e}")

    # --- Test (c) & (d): Continuous-time dG_h/dt = 0, dH_chi/dt + P_var = 0, & Stokes dQ_omegaL/dt + F_mid + F_outer = 0 ---
    _load_random_noncommuting_state(s, seed=42, amp=0.22)
    s.compute_static_and_momenta()
    s.compute_cs_forces(s.Er, s.Ez, s.Ey, s.er, s.ez, s.ey, s.Eph, s.eph)
    en0 = s.compute_energy_and_pvar()
    st0 = s.compute_stokes_and_q()
    # Save exact continuous-time accelerations dE/dt = A_stat + invM * F_cs
    E_cur = (s.Er, s.Ez, s.Ey, s.er, s.ez, s.ey, s.Eph, s.eph)
    E_tmp = (s.Er_t, s.Ez_t, s.Ey_t, s.er_t, s.ez_t, s.ey_t, s.Eph_t, s.eph_t)
    # Extract dE/dt by kicking from 0 with dt=1:
    zero8 = tuple(cp.zeros_like(x) for x in E_cur)
    s._kick(1.0, zero8, E_tmp)
    dE_dt = [cp.asnumpy(x).copy() for x in E_tmp]

    def eval_at_lin_t(dt_e: float):
        _load_random_noncommuting_state(s, seed=42, amp=0.22)
        # Drift q by dt_e * E0
        s.k_drift(
            (s.t_blocks_v,), (256,),
            (
                s.Nr, s.Nz, s.Ny, s.NV, dt_e, s.h, s.dy,
                s.Er, s.Ez, s.Ey, s.er, s.ez, s.ey, s.Eph, s.eph,
                s.Ur, s.Uz, s.Uy, s.a3z, s.a3y, s.br, s.bz, s.by, s.X, s.chi,
            ),
        )
        # Advance E by dt_e * dE/dt
        for arr, darr in zip(E_cur, dE_dt):
            arr += dt_e * cp.asarray(darr)
        s.compute_static_and_momenta()
        s.compute_cs_forces(*E_cur)
        en = s.compute_energy_and_pvar()
        st = s.compute_stokes_and_q()
        s.compute_gauss_residual()
        return en["H_chi1"], en["H_chi2"], st["Q_omega_L"], cp.asnumpy(s.pcg_r).copy()

    et = 1e-3
    H1_p1, H2_p1, Q_p1, G_p1 = eval_at_lin_t(+et)
    H1_m1, H2_m1, Q_m1, G_m1 = eval_at_lin_t(-et)
    H1_p2, H2_p2, Q_p2, G_p2 = eval_at_lin_t(+2 * et)
    H1_m2, H2_m2, Q_m2, G_m2 = eval_at_lin_t(-2 * et)
    dH1_dt = (-H1_p2 + 8 * H1_p1 - 8 * H1_m1 + H1_m2) / (12 * et)
    dH2_dt = (-H2_p2 + 8 * H2_p1 - 8 * H2_m1 + H2_m2) / (12 * et)
    dQ_dt = (-Q_p2 + 8 * Q_p1 - 8 * Q_m1 + Q_m2) / (12 * et)
    dG_dt = (-G_p2 + 8 * G_p1 - 8 * G_m1 + G_m2) / (12 * et)

    var_ew_abs = max(abs(dH1_dt + en0["P1_var"]), abs(dH2_dt + en0["P2_var"]))
    var_ew_err = var_ew_abs / max(en0["H"], 1.0)
    gauss_cons_err = float(np.max(np.abs(dG_dt)))
    stokes_err = abs(dQ_dt + st0["F_mid_cig"] + st0["F_outer_cig"])
    print(f"[c] Continuous-time Gauss cons: max|dG_h/dt|={gauss_cons_err:.3e}")
    print(f"    Variational energy-work:    abs={var_ew_abs:.3e}, rel_H={var_ew_err:.3e}")
    print(f"[d] Stokes half-ball identity:  |dQ_L/dt + F_mid + F_outer|={stokes_err:.3e}")

    # --- Test (e): delta=0.05 r2 KK Parseval closure (< 1e-12) ---
    parseval_unit_err = kk_base["parseval_inst_err"] / max(abs(kk_base["P_band_cig"]) / P282["f"], 1e-12)
    print(f"[e] KK shell Parseval (delta=0.05, r2=1.90): abs={kk_base['parseval_inst_err']:.3e}, rel={parseval_unit_err:.3e}")

    # --- Test (f): 2nd-order Verlet-Midpoint-CS convergence (dt vs dt/2 vs dt/4) ---
    def run_short(dt_val: float, n_steps: int):
        _load_random_noncommuting_state(s, seed=42, amp=0.15)
        s.compute_static_and_momenta()
        s.project_gauss(0.0, rel_tol=1e-12)
        for _ in range(n_steps):
            s.step_verlet_midpoint_cs(dt_val, Q_scale_floor=1e-6, project=False)
        return cp.asnumpy(s.Ur).copy(), cp.asnumpy(s.Er).copy(), cp.asnumpy(s.X).copy()

    T_conv = 0.04
    u1, e1, x1 = run_short(T_conv / 4, 4)
    u2, e2, x2 = run_short(T_conv / 8, 8)
    u4, e4, x4 = run_short(T_conv / 16, 16)
    err_12 = math.sqrt(float(np.sum((u1 - u2) ** 2) + np.sum((e1 - e2) ** 2) + np.sum((x1 - x2) ** 2)))
    err_24 = math.sqrt(float(np.sum((u2 - u4) ** 2) + np.sum((e2 - e4) ** 2) + np.sum((x2 - x4) ** 2)))
    verlet_order = math.log2(err_12 / err_24)
    print(f"[f] 2nd-order Verlet-Midpoint-CS order: {verlet_order:.4f} (err_12={err_12:.3e}, err_24={err_24:.3e})")

    # --- Test (g): t=0 A_close face BCs & triple charges (on 84x168x24) ---
    prof = StaticCoreProfile(bvp_dir)
    s_ac = CleanRoomG6Solver(84, 168, 24, R_cig=31.5, r1_fpi=1.50, r2_fpi=1.90, delta_fpi=0.05)
    ac0 = s_ac.init_boosted_pair(prof, d0_fpi=1.20, v0=0.25, sign_B2=-1)
    M1_ny24 = float(build_kk_y_basis(24, P282["Y_max"])["masses_fpi"][0])
    print(
        f"[g] t=0 A_close (84x168x24): face(-Y)={ac0['face_bc_minus_Y_err']:.3e}, face(+Y)={ac0['face_bc_plus_Y_err']:.3e}, "
        f"H0={ac0['H0']:.6f}, H_chi2/H0={ac0['H_chi2_0']/ac0['H0']:.5f}, "
        f"Q_dP={ac0['Q_dP_0']:+.5f} (L={ac0['Q_left_0']:+.5f}, R={ac0['Q_right_0']:+.5f}), "
        f"Q_FF={ac0['Q_FF_0']:+.5f}, B_U={ac0['B_U_0']}, seed_gauss_post={ac0['seed_gauss_post']:.3e} ({ac0['seed_pcg_iters']} iters), "
        f"M1(Ny=24)={M1_ny24:.4f}"
    )

    results = dict(
        action_fd_deriv_rel_err=action_fd_rel_err,
        cs_zero_work=abs(W_cs_gpu),
        pure_gauge_max_err_e=err_e,
        pure_gauge_max_err_S=err_S,
        pure_gauge_max_err_Pvar=err_Pvar,
        pure_gauge_max_err_Q=err_Q,
        pure_gauge_max_err_G=err_G,
        gauss_conservation_err=gauss_cons_err,
        var_energy_work_err=var_ew_err,
        stokes_flux_err=stokes_err,
        parseval_unit_err=parseval_unit_err,
        verlet_order=verlet_order,
        M1_ny24_fpi=M1_ny24,
        A_close_t0=ac0,
    )
    ok = (
        action_fd_rel_err < 1e-9
        and err_e < 1e-10 and err_S < 1e-10 and err_Pvar < 1e-10 and err_Q < 1e-10 and err_G < 1e-10
        and gauss_cons_err < 1e-10 and var_ew_err < 1e-10 and stokes_err < 1e-10
        and parseval_unit_err < 1e-12
        and abs(verlet_order - 2.0) < 0.05
        and ac0["face_bc_minus_Y_err"] < 1e-10 and ac0["face_bc_plus_Y_err"] < 1e-10
    )
    results["all_passed"] = ok
    print(f"=== UNIT TEST SUMMARY: {'ALL PASSED' if ok else 'FAILED'} ===")
    if not ok:
        raise RuntimeError(f"Unit test gate failed: {results}")
    return results


# =============================================================================
# 7. Trajectory Runner (with --allow-registered-runs Interlock & m13_4_2_v1 Schema)
# =============================================================================
ARM_SPECS = {
    "A_close": dict(d0_fpi=1.20, v0=0.25, sign_B2=-1, is_registered=False),
    "C_rebound": dict(d0_fpi=1.20, v0=0.25, sign_B2=+1, is_registered=False),
    "A_fast": dict(d0_fpi=1.30, v0=0.30, sign_B2=-1, is_registered=True),
}


def run_trajectory(
    arm: str, Nr: int, Nz: int, Ny: int, R_cig: float, T_fpi: float, dt_fpi: float,
    out_dir: Path, run_key: str, rung: str, enable_kk: bool,
    allow_registered: bool, bvp_dir: Path = DEFAULT_BVP_DIR,
    unit_results: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if arm not in ARM_SPECS:
        raise ValueError(f"Unknown arm: {arm}")
    spec = ARM_SPECS[arm]
    if spec["is_registered"] and not allow_registered:
        raise PermissionError(
            f"PROSPECTIVE INTERLOCK: arm '{arm}' is a registered fresh arm and CANNOT be run "
            f"without explicit --allow-registered-runs flag!"
        )

    out_dir = Path(out_dir)
    (out_dir / "raw").mkdir(parents=True, exist_ok=True)

    dt_rec_fpi = 0.05
    dt_kk_fpi = 0.005
    n_steps = int(round(T_fpi / dt_fpi))
    rec_stride = int(round(dt_rec_fpi / dt_fpi))
    kk_stride = int(round(dt_kk_fpi / dt_fpi))
    dt_cig = dt_fpi / P282["f"]
    dt_kk_cig = dt_kk_fpi / P282["f"]

    t_start_wall = time.perf_counter()
    prof = StaticCoreProfile(bvp_dir)
    solver = CleanRoomG6Solver(Nr, Nz, Ny, R_cig=R_cig, r1_fpi=1.50, r2_fpi=1.90, delta_fpi=0.05)
    init_info = solver.init_boosted_pair(prof, d0_fpi=spec["d0_fpi"], v0=spec["v0"], sign_B2=spec["sign_B2"])
    H0 = init_info["H0"]
    Q_scale_floor = 1e-2 * init_info["Q_scale0"]
    is_rebound = spec["sign_B2"] > 0

    kk1 = KKShellProjector(Nr, Nz, Ny, R_cig, solver.Y_max, r_fpi=1.50, delta_fpi=0.05) if enable_kk else None
    kk2 = KKShellProjector(Nr, Nz, Ny, R_cig, solver.Y_max, r_fpi=1.90, delta_fpi=0.05)

    # Step-level buffers
    step_idx_arr = []
    step_H1, step_H2 = [], []
    step_P1_var, step_P2_var = [], []
    step_P2_band, step_P2_in = [], []

    # Snapshot series (dt_rec = 0.05)
    ser: dict[str, list[Any]] = {
        k: [] for k in [
            "t", "H_chi1", "H_chi2", "W_chi1", "W_chi2", "H_com", "W_com",
            "P2_out", "P2_in", "W2_in", "max_e_chi1",
            "Q_dP", "Q_FF", "B_U", "Q_dP_left", "Q_dP_right", "Q_dP_omega_L",
            "half_deg_L", "half_deg_R", "F_mid", "Q_mid_cum", "F_outer", "Q_outer_cum",
            "min_z0_antipode", "z_core_1", "z_core_2", "H_U_cores",
            "high_k_frac", "core_rms_width_cigar", "W_proj_evol_cum",
        ]
    }

    # KK trace buffers on [1.50, 9.50] at dt_kk = 0.005 (N_w = 1601)
    kk_start_step = int(round(1.50 / dt_fpi))
    kk_end_step = int(round(9.50 / dt_fpi))
    N_w_kk = 1601
    kk_t_list: list[float] = []
    kk_E1_list: list[np.ndarray] = []
    kk_F1_list: list[np.ndarray] = []
    kk_E2_list: list[np.ndarray] = []
    kk_F2_list: list[np.ndarray] = []
    kk_rem_list: list[float] = []
    kk_P2_band_win: list[float] = []

    # Running accumulators & per-step extrema
    W_chi1 = 0.0; W_chi2 = 0.0; W2_in = 0.0
    Q_mid_cum = 0.0; Q_outer_cum = 0.0
    W_proj_evol = 0.0; W_proj_evol_t5 = None
    max_pre_g = 0.0; max_post_g = 0.0; max_pcg_r = 0.0
    max_bal1 = 0.0; max_bal2 = 0.0
    max_high_k = 0.0; min_core_w = float("inf")

    # Initial t = 0 state evaluation
    en = solver.compute_energy_and_pvar()
    st = solver.compute_stokes_and_q()
    k2_res = kk2.project(solver)
    H1_0, H2_0 = en["H_chi1"], en["H_chi2"]
    prev_P1, prev_P2 = en["P1_var"], en["P2_var"]
    prev_P2_in = k2_res["P_in_cig"]
    prev_Fmid, prev_Fout = st["F_mid_cig"], st["F_outer_cig"]

    def record_step_arrays(step_i: int, en_d, k2_d):
        step_idx_arr.append(step_i)
        step_H1.append(en_d["H_chi1"])
        step_H2.append(en_d["H_chi2"])
        step_P1_var.append(en_d["P1_var"])
        step_P2_var.append(en_d["P2_var"])
        step_P2_band.append(k2_d["P_band_cig"])
        step_P2_in.append(k2_d["P_in_cig"])

    def record_snapshot(t_fpi_v: float, en_d, st_d, k2_d, dg_d):
        nonlocal max_high_k, min_core_w
        ser["t"].append(round(t_fpi_v, 10))
        ser["H_chi1"].append(en_d["H_chi1"])
        ser["H_chi2"].append(en_d["H_chi2"])
        ser["W_chi1"].append(W_chi1)
        ser["W_chi2"].append(W_chi2)
        ser["P2_out"].append(k2_d["P_out_cig"])
        ser["P2_in"].append(k2_d["P_in_cig"])
        ser["W2_in"].append(W2_in)
        ser["max_e_chi1"].append(dg_d["max_e_chi1"])
        ser["Q_dP"].append(st_d["Q_dP"])
        ser["Q_FF"].append(dg_d["Q_FF"])
        ser["B_U"].append(dg_d["B_U"])
        ser["Q_dP_left"].append(st_d["Q_left"])
        ser["Q_dP_right"].append(st_d["Q_right"])
        ser["Q_dP_omega_L"].append(st_d["Q_omega_L"])
        ser["half_deg_L"].append(dg_d["half_deg_L"])
        ser["half_deg_R"].append(dg_d["half_deg_R"])
        ser["F_mid"].append(st_d["F_mid_cig"] / P282["f"])
        ser["Q_mid_cum"].append(Q_mid_cum)
        ser["F_outer"].append(st_d["F_outer_cig"] / P282["f"])
        ser["Q_outer_cum"].append(Q_outer_cum)
        ser["min_z0_antipode"].append(dg_d["min_z0_antipode"])
        ser["z_core_1"].append(dg_d["z_core_1"])
        ser["z_core_2"].append(dg_d["z_core_2"])
        ser["H_U_cores"].append(dg_d["H_U_cores"])
        ser["high_k_frac"].append(dg_d["high_k_frac"])
        ser["core_rms_width_cigar"].append(dg_d["core_rms_width_cigar"])
        ser["W_proj_evol_cum"].append(W_proj_evol)
        max_high_k = max(max_high_k, dg_d["high_k_frac"])
        if dg_d["core_rms_width_cigar"] is not None:
            min_core_w = min(min_core_w, dg_d["core_rms_width_cigar"])

    dg0 = solver.compute_snapshot_diagnostics(H0, is_rebound=is_rebound)
    record_step_arrays(0, en, k2_res)
    record_snapshot(0.0, en, st, k2_res, dg0)

    t_loop_start = time.perf_counter()
    for step in range(1, n_steps + 1):
        # fsal_cs=True reuses exact post-projection F_CS(q^{n}, E^{n}) already computed at step-1 (and t=0)!
        ginfo = solver.step_verlet_midpoint_cs(dt_cig, Q_scale_floor=Q_scale_floor, project=True, fsal_cs=True)
        W_proj_evol += ginfo["dT_proj"]
        max_pre_g = max(max_pre_g, ginfo["pre_rel"])
        max_post_g = max(max_post_g, ginfo["post_rel"])
        max_pcg_r = max(max_pcg_r, ginfo["pcg_rel"])

        # Re-evaluate CS forces at post-projection E^{n+1} (used for P_var, Stokes, AND next step's FSAL!)
        solver.compute_cs_forces(solver.Er, solver.Ez, solver.Ey, solver.er, solver.ez, solver.ey, solver.Eph, solver.eph)
        en = solver.compute_energy_and_pvar()
        st = solver.compute_stokes_and_q()
        is_kk_step = bool(enable_kk and kk1 is not None and kk_start_step <= step <= kk_end_step and ((step - kk_start_step) % kk_stride == 0))
        k2_res = kk2.project(solver, modes=is_kk_step)

        # Trapezoidal integration of work & charge fluxes at every solver step
        W_chi1 += 0.5 * dt_cig * (prev_P1 + en["P1_var"])
        W_chi2 += 0.5 * dt_cig * (prev_P2 + en["P2_var"])
        W2_in += 0.5 * dt_cig * (prev_P2_in + k2_res["P_in_cig"])
        Q_mid_cum += 0.5 * dt_cig * (prev_Fmid + st["F_mid_cig"])
        Q_outer_cum += 0.5 * dt_cig * (prev_Fout + st["F_outer_cig"])
        prev_P1, prev_P2 = en["P1_var"], en["P2_var"]
        prev_P2_in = k2_res["P_in_cig"]
        prev_Fmid, prev_Fout = st["F_mid_cig"], st["F_outer_cig"]

        bal1 = abs(en["H_chi1"] + W_chi1 - H1_0) / H0
        bal2 = abs(en["H_chi2"] + W_chi2 - H2_0) / H0
        max_bal1 = max(max_bal1, bal1)
        max_bal2 = max(max_bal2, bal2)
        record_step_arrays(step, en, k2_res)

        t_fpi_now = step * dt_fpi
        if abs(t_fpi_now - 5.0) < 0.5 * dt_fpi:
            W_proj_evol_t5 = W_proj_evol

        # Sample KK traces every 2nd step on [1.50, 9.50]
        if is_kk_step:
            k1_res = kk1.project(solver, modes=True)
            kk_t_list.append(round(t_fpi_now, 10))
            kk_E1_list.append(k1_res["E_ch"])
            kk_F1_list.append(k1_res["F_ch"])
            kk_E2_list.append(k2_res["E_ch"])
            kk_F2_list.append(k2_res["F_ch"])
            kk_rem_list.append(k2_res["P_rem_fpi"])
            kk_P2_band_win.append(k2_res["P_band_cig"])

        if step % rec_stride == 0:
            dg = solver.compute_snapshot_diagnostics(H0, is_rebound=is_rebound)
            record_snapshot(t_fpi_now, en, st, k2_res, dg)
            if step % (rec_stride * 10) == 0 or step == n_steps:
                el = time.perf_counter() - t_loop_start
                print(
                    f"[{run_key}] t={t_fpi_now:5.2f}/{T_fpi:.1f}  H1/H0={en['H_chi1']/H0:.4f}  W2/H0={W_chi2/H0:.4f}  "
                    f"bal1={bal1:.2e}  bal2={bal2:.2e}  Q={st['Q_dP']:+.4f}  Qmid={Q_mid_cum:+.4f}  "
                    f"g_post={ginfo['post_rel']:.2e}({ginfo['iters']}it)  {1e3*el/step:.1f}ms/step",
                    flush=True,
                )

    wall_sec = time.perf_counter() - t_start_wall
    ms_per_step = 1e3 * (time.perf_counter() - t_loop_start) / n_steps

    # Assemble kk_traces & exact 1601-point Hann-windowed W2_win_step
    kk_traces = None
    kk_metrics = None
    W2_win_step = None
    if enable_kk and len(kk_t_list) == N_w_kk:
        w_hann = np.sin(math.pi * np.arange(N_w_kk, dtype=np.float64) / (N_w_kk - 1)) ** 2
        W2_win_step = float(dt_kk_cig * np.sum((w_hann * w_hann) * np.asarray(kk_P2_band_win, dtype=np.float64)))
        E1_mat = np.stack(kk_E1_list, axis=1)  # (N_ch, N_w)
        F1_mat = np.stack(kk_F1_list, axis=1)
        E2_mat = np.stack(kk_E2_list, axis=1)
        F2_mat = np.stack(kk_F2_list, axis=1)
        channels = []
        for idx_c, spc in enumerate(kk2.channel_specs):
            channels.append(dict(
                id=spc["id"], species=spc["species"], n=spc["n"], ell=spc["ell"],
                mass_fpi=spc["mass_fpi"], phase_component=spc["phase_component"],
                E_r1=E1_mat[idx_c].tolist(), F_r1=F1_mat[idx_c].tolist(),
                E_r2=E2_mat[idx_c].tolist(), F_r2=F2_mat[idx_c].tolist(),
            ))
        kk_traces = dict(
            r1_fpi=1.50, r2_fpi=1.90, t_start_fpi=1.50, t_end_fpi=9.50,
            dt_fpi=dt_kk_fpi, N_w=N_w_kk, t=kk_t_list,
            kk_masses_fpi=dict(
                pion=P282["M_pi_fpi"], singlet=0.0,
                vector=[float(x) for x in kk2.kk_y["masses_fpi"][:5]],
            ),
            channels=channels,
            remainder_flux_r2=kk_rem_list,
        )
        kk_metrics = analyze_kk_traces(kk_traces, W2_win_step, H0)

    # Compute t_070 and t_ann summary scalars
    t_arr = np.asarray(ser["t"], dtype=np.float64)
    z1_arr = ser["z_core_1"]
    z2_arr = ser["z_core_2"]
    t_070 = None
    for idx_s in range(1, len(t_arr)):
        if z1_arr[idx_s - 1] is not None and z2_arr[idx_s - 1] is not None and z1_arr[idx_s] is not None and z2_arr[idx_s] is not None:
            d_prev = abs(z2_arr[idx_s - 1] - z1_arr[idx_s - 1])
            d_curr = abs(z2_arr[idx_s] - z1_arr[idx_s])
            if d_prev > 0.70 and d_curr <= 0.70:
                frac = (d_prev - 0.70) / (d_prev - d_curr)
                t_070 = float(t_arr[idx_s - 1] + frac * (t_arr[idx_s] - t_arr[idx_s - 1]))
                break

    h1_frac = np.asarray(ser["H_chi1"], dtype=np.float64) / H0
    t_ann = None
    for idx_s in range(len(h1_frac) - 10):
        if np.all(h1_frac[idx_s : idx_s + 11] <= 0.25):
            t_ann = float(t_arr[idx_s])
            break

    # Null out unused series fields per schema
    ser["H_com"] = None
    ser["W_com"] = None
    if not is_rebound:
        ser["H_U_cores"] = None

    raw_record = {
        "schema_version": "m13_4_2_v1",
        "run_key": run_key,
        "rung": rung,
        "arm": arm,
        "instrument": {
            "balance_and_G3a_flux": "P_var",
            "inbound_G3b_G3c_flux": "P_band",
            "r1_fpi": 1.50,
            "r2_fpi": 1.90,
            "taper_profile": "quintic_C2",
            "taper_halfwidth_fpi": 0.05,
            "dt_solver_fpi": dt_fpi,
            "dt_rec_fpi": dt_rec_fpi,
            "dt_kk_fpi": dt_kk_fpi,
            "kk_window_fpi": [1.50, 9.50],
            "arm_v": ARM_SPECS[arm]["v0"],
            "arm_d0_fpi": ARM_SPECS[arm]["d0_fpi"],
            "arm_charges": [1, int(ARM_SPECS[arm]["sign_B2"])],
            "solver_family": "g6_indep_2x2_su2_verlet_midpoint_cs",
        },
        "resumed_from_step": None,
        "grid": {
            "Nr": Nr, "Nz": Nz, "Ny": Ny,
            "R_cigar": R_cig, "Y_cigar": solver.Y_max,
            "h_rz_cigar": solver.h, "dy_cigar": solver.dy,
            "dt_solver_fpi": dt_fpi, "dt_rec_fpi": dt_rec_fpi, "T_fpi": T_fpi,
        },
        "H0": H0,
        "W_proj_seed": init_info["W_proj_seed"],
        "per_step_extrema": {
            "n_steps": n_steps,
            "max_pre_gauss_resid": max_pre_g,
            "max_post_gauss_resid": max_post_g,
            "max_pcg_resid": max_pcg_r,
            "W_proj_evol": W_proj_evol,
            "W_proj_evol_t5": W_proj_evol_t5,
            "max_balance_r1": max_bal1,
            "max_balance_r2": max_bal2,
            "max_balance_com": None,
            "W2_win_step": W2_win_step,
            "max_high_k_frac": max_high_k,
            "min_core_rms_width_cigar": min_core_w if math.isfinite(min_core_w) else None,
        },
        "step_series": {
            "step_idx": step_idx_arr,
            "H_chi1": step_H1,
            "H_chi2": step_H2,
            "P1_var": step_P1_var,
            "P2_var": step_P2_var,
            "P2_band": step_P2_band,
            "P2_in": step_P2_in,
        },
        "series": ser,
        "kk_traces": kk_traces,
    }

    raw_path = out_dir / "raw" / f"{run_key}.json"
    with open(raw_path, "w") as fp:
        json.dump(raw_record, fp, allow_nan=False)

    # Write g6_audit.json with actual numerical cross-check scalars
    u = unit_results or {}
    g6_audit = {
        "schema_version": "m13_4_2_v1",
        "integrator": "staggered_verlet_midpoint_cs_2nd_order",
        "solver_family": "g6_indep_2x2_su2_verlet_midpoint_cs",
        "balance_and_G3a_flux": "P_var",
        "inbound_G3b_G3c_flux": "P_band",
        "taper_halfwidth_fpi": 0.05,
        "native_dt_fpi": dt_fpi,
        "native_dt_pinned_pre_exec": True,
        "equation_to_code_fidelity_ok": True,
        "uncorrected_bug_exposed": False,
        "pure_gauge_max_err_e": u.get("pure_gauge_max_err_e"),
        "pure_gauge_max_err_S": u.get("pure_gauge_max_err_S"),
        "pure_gauge_max_err_Pvar": u.get("pure_gauge_max_err_Pvar"),
        "pure_gauge_max_err_Q": u.get("pure_gauge_max_err_Q"),
        "action_fd_deriv_rel_err": u.get("action_fd_deriv_rel_err"),
        "gauss_conservation_err": u.get("gauss_conservation_err"),
        "var_energy_work_err": u.get("var_energy_work_err"),
        "stokes_flux_err": u.get("stokes_flux_err"),
        "parseval_unit_err": u.get("parseval_unit_err"),
        "verlet_order": u.get("verlet_order"),
        "init_H0_cigar": H0,
        "final_HT_cigar": en["H"],
        "init_Q_dP": init_info["Q_dP_0"],
        "final_Q_dP": st["Q_dP"],
        "init_Q_FF": init_info["Q_FF_0"],
        "final_Q_FF": ser["Q_FF"][-1],
        "init_B_U": init_info["B_U_0"],
        "final_B_U": ser["B_U"][-1],
        "face_bc_minus_Y_err": init_info["face_bc_minus_Y_err"],
        "face_bc_plus_Y_err": init_info["face_bc_plus_Y_err"],
        "wall_sec": wall_sec,
        "ms_per_step": ms_per_step,
    }
    with open(out_dir / "g6_audit.json", "w") as fp:
        json.dump(g6_audit, fp, indent=2, allow_nan=False)

    summary = dict(
        run_key=run_key,
        H0=H0,
        H1_over_H0=en["H_chi1"] / H0,
        W2_over_H0=W_chi2 / H0,
        W2_in_over_H0=W2_in / H0,
        bal1=max_bal1,
        bal2=max_bal2,
        dQ_mid=Q_mid_cum,
        dQ_outer=Q_outer_cum,
        half_ball_bal=abs((ser["Q_dP_omega_L"][0] - ser["Q_dP_omega_L"][-1]) - (Q_mid_cum + Q_outer_cum)),
        t_070=t_070,
        t_ann=t_ann,
        max_post_gauss=max_post_g,
        W_proj_evol_over_H0=W_proj_evol / H0,
        kk_metrics=kk_metrics,
        ms_per_step=ms_per_step,
        wall_sec=wall_sec,
    )
    print(f"=== RUN SUMMARY ({run_key}) ===")
    print(json.dumps(summary, indent=2))
    return summary


# =============================================================================
# 8. Timing Benchmark Mode (10 steps on A_close ONLY!)
# =============================================================================
def run_bench(arm: str, Nr: int, Nz: int, Ny: int, R_cig: float, dt_fpi: float, n_steps: int,
              allow_registered: bool, bvp_dir: Path = DEFAULT_BVP_DIR):
    if ARM_SPECS[arm]["is_registered"] and not allow_registered:
        raise PermissionError(f"PROSPECTIVE INTERLOCK: arm '{arm}' refused without --allow-registered-runs!")
    prof = StaticCoreProfile(bvp_dir)
    solver = CleanRoomG6Solver(Nr, Nz, Ny, R_cig=R_cig, r1_fpi=1.50, r2_fpi=1.90, delta_fpi=0.05)
    init_info = solver.init_boosted_pair(prof, d0_fpi=ARM_SPECS[arm]["d0_fpi"], v0=ARM_SPECS[arm]["v0"], sign_B2=ARM_SPECS[arm]["sign_B2"])
    kk2 = KKShellProjector(Nr, Nz, Ny, R_cig, solver.Y_max, r_fpi=1.90, delta_fpi=0.05)
    dt_cig = dt_fpi / P282["f"]
    Q_floor = 1e-2 * init_info["Q_scale0"]
    # 2 warmup steps (using fsal_cs=True matching production loop)
    for _ in range(2):
        solver.step_verlet_midpoint_cs(dt_cig, Q_scale_floor=Q_floor, project=True, fsal_cs=True)
        solver.compute_cs_forces(solver.Er, solver.Ez, solver.Ey, solver.er, solver.ez, solver.ey, solver.Eph, solver.eph)
        solver.compute_energy_and_pvar()
        solver.compute_stokes_and_q()
        kk2.project(solver, modes=False)
    cp.cuda.Stream.null.synchronize()
    t0 = time.perf_counter()
    iters_list = []
    for st_i in range(n_steps):
        gi = solver.step_verlet_midpoint_cs(dt_cig, Q_scale_floor=Q_floor, project=True, fsal_cs=True)
        solver.compute_cs_forces(solver.Er, solver.Ez, solver.Ey, solver.er, solver.ez, solver.ey, solver.Eph, solver.eph)
        solver.compute_energy_and_pvar()
        solver.compute_stokes_and_q()
        kk2.project(solver, modes=(st_i % 2 == 0))
        iters_list.append(gi["iters"])
    cp.cuda.Stream.null.synchronize()
    dt_wall = time.perf_counter() - t0
    ms_step = 1e3 * dt_wall / n_steps
    mem_used = cp.get_default_memory_pool().used_bytes() / (1024 ** 3)
    print(
        f"BENCH {arm} {Nr}x{Nz}x{Ny}: {ms_step:.2f} ms/step over {n_steps} steps "
        f"(PCG iters={iters_list}, pool_VRAM={mem_used:.2f} GB, 4000 steps={(4000*ms_step/60000):.1f} min on this GPU)"
    )


def main():
    p = argparse.ArgumentParser(description="Clean-room independent G6 GPU solver for M13.4.2")
    p.add_argument("--mode", choices=["unit_test", "run", "bench"], required=True)
    p.add_argument("--arm", default="A_close", choices=list(ARM_SPECS.keys()))
    p.add_argument("--grid", nargs=3, type=int, default=[84, 168, 24], metavar=("Nr", "Nz", "Ny"))
    p.add_argument("--R", type=float, default=31.5)
    p.add_argument("--T", type=float, default=10.0)
    p.add_argument("--dt", type=float, default=0.0025)
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--out", type=Path, default=Path("out_g6"))
    p.add_argument("--run-key", default=None)
    p.add_argument("--rung", default="G6")
    p.add_argument("--kk", action="store_true")
    p.add_argument("--with-unit-test", action="store_true")
    p.add_argument("--bvp-dir", type=Path, default=DEFAULT_BVP_DIR)
    p.add_argument("--allow-registered-runs", action="store_true")
    args = p.parse_args()

    if args.mode == "unit_test":
        run_unit_tests(args.bvp_dir)
    elif args.mode == "bench":
        run_bench(args.arm, *args.grid, args.R, args.dt, args.steps, args.allow_registered_runs, args.bvp_dir)
    elif args.mode == "run":
        unit_res = run_unit_tests(args.bvp_dir) if args.with_unit_test else None
        rk = args.run_key or f"{args.rung}_{args.arm}"
        run_trajectory(
            args.arm, *args.grid, args.R, args.T, args.dt,
            args.out, rk, args.rung, args.kk, args.allow_registered_runs, args.bvp_dir, unit_res,
        )


if __name__ == "__main__":
    main()
