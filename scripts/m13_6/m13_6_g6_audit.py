#!/usr/bin/env python3
"""
M13.6 Independent 2nd-Agent 6th-Order G6 Auditor (2D Chebyshev BVP + 3D D_6/Cholesky/IIM)
==========================================================================================

100% clean-room independent implementation derived directly from m13_6_task_details.md.
Imports NOTHING from m13_6_primary.py!

Independent numerical design choices vs. primary solver:
  1. Stage 2D: Independent Chebyshev-Gauss-Lobatto Newton-Raphson radial reference
     (NO SciPy solve_bvp!) + global Chebyshev polynomial radial shape basis on mapped
     coordinate s in [0, 1] (NO cubic B-splines!) + global Gauss-Legendre quadrature +
     dense spectral Galerkin Helmholtz blocks (NO sparse splu!).
  2. Stage 3D: 6th-order periodic spatial discretization (D_6 skew-adjoint, Delta_6
     symmetric negative-semidefinite, G_6 = (m_V^2 - D_6 . D_6)^-1).
  3. Direct 4x4 Cholesky factorization M = L L^T (NO Woodbury!) for both M_T^-1 and
     exact all-direction Skyrme hyperbolicity eta(x) = k4 |L_A^-1 v_T|^2.
  4. Eliminated 2nd-order Proca wave formulation evolving (w0, w, uw = d_t w) with
     E_w = -uw - D_6 w0 and sponge damping +gamma E_w in d_t uw (NO first-order Ew!).
  5. Time-reversible 2nd-order Iterative Implicit Midpoint (IIM, 4 corrector passes,
     exact chord-midpoint tangency) at pinned native dt = 0.00625.
  6. STRICT ZERO-PEEKING HOLD-OUT INTERLOCK: blocks 0.75 <= Omega/m_pi <= 0.85 (exit code 2)
     unless --allow-registered-runs is explicitly supplied.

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
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np
from numpy.polynomial.chebyshev import Chebyshev
from numpy.polynomial.legendre import Legendre, leggauss
from scipy.interpolate import RectBivariateSpline
from scipy.linalg import cholesky, cho_factor, cho_solve, eigh, solve_triangular
from scipy.optimize import linprog, minimize

try:
    import cupy as cp  # type: ignore
    HAS_CUPY = True
except Exception:
    cp = None
    HAS_CUPY = False

# Pinned v0.2.1 P282 constants (f_pi = 1 units)
SCHEMA_VERSION = "m13_6_v1"
F_PI_MEV = 92.4
M_PI = 139.57 / F_PI_MEV
M_V = 775.26 / F_PI_MEV
MPI2 = M_PI * M_PI
MV2 = M_V * M_V
K4_P282 = 0.0189270
GW_P282 = 8.68840
TWO_PI2 = 2.0 * math.pi**2
DT_REC = 0.25
DT_G6 = 0.00625
G6_N_ITER = 4

HELDOUT_RATIO_LO = 0.75
HELDOUT_RATIO_HI = 0.85

TETRA = np.array(
    [[0, 1, 3, 7], [0, 1, 5, 7], [0, 2, 3, 7], [0, 2, 6, 7], [0, 4, 5, 7], [0, 4, 6, 7]],
    dtype=np.int64,
)
ORIENT = np.array([-1, 1, 1, -1, -1, 1], dtype=np.int64)
DEGREE_TARGETS = [
    np.array(q, dtype=np.float64) / np.linalg.norm(q)
    for q in ([-0.31, 0.52, 0.43, -0.67], [0.12, -0.71, 0.55, 0.41], [-0.83, 0.11, -0.37, 0.40])
]


def enforce_heldout_interlock(omega: float, allow_registered_runs: bool) -> None:
    ratio = abs(float(omega)) / M_PI
    if HELDOUT_RATIO_LO <= ratio <= HELDOUT_RATIO_HI and not allow_registered_runs:
        print(
            f"[BLOCKED] G6 frequency Omega={omega:.8f} (Omega/m_pi={ratio:.4f}) lies in held-out "
            f"prospective band [{HELDOUT_RATIO_LO}, {HELDOUT_RATIO_HI}]. "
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


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomically persist strict RFC-8259 JSON via tmp + fsync + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    data = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


# =============================================================================
# 1. Independent Chebyshev Spectral 1D Radial Reference & 2D Spectral P282 BVP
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


def solve_p282_cheb_radial(r_max: float = 6.5, M_cheb: int = 128, a_map: float = 0.14) -> dict[str, Any]:
    """Independent Chebyshev-Gauss-Lobatto Newton-Raphson solver for static P282 radial BVP."""
    xi, D_xi = cheb_diff_matrix(M_cheb)
    s = 0.5 * (1.0 + xi)
    denom_map = (1.0 + a_map) - s
    r = r_max * (a_map * s) / denom_map
    r[0], r[-1] = 0.0, r_max
    dr_dxi = 0.5 * r_max * a_map * (1.0 + a_map) / (denom_map * denom_map)
    Dr = (1.0 / dr_dxi)[:, None] * D_xi
    Drr = Dr @ Dr
    N = M_cheb + 1
    kr = M_PI * r_max
    slope_F = (kr * kr + 2.0 * kr + 2.0) / (r_max * (1.0 + kr))

    def solve_Fu(mv_c: float, k4_c: float, gw_c: float, F_init: np.ndarray, u_init: np.ndarray):
        cc = gw_c / TWO_PI2
        F, u = F_init.copy(), u_init.copy()
        ri = r[1:-1]
        ri2 = ri * ri
        Dr_i, Drr_i = Dr[1:-1, :], Drr[1:-1, :]
        max_res = 1e9
        for _ in range(45):
            Fp, Fpp = Dr @ F, Drr @ F
            up, upp = Dr @ u, Drr @ u
            Fi, Fpi, Fppi = F[1:-1], Fp[1:-1], Fpp[1:-1]
            ui, upi, uppi = u[1:-1], up[1:-1], upp[1:-1]
            sF, cF = np.sin(Fi), np.cos(Fi)
            s2 = sF * sF
            s2F, c2F = np.sin(2.0 * Fi), np.cos(2.0 * Fi)
            w0p = (ri * upi - ui) / ri2

            res_F = np.zeros(N)
            res_F[0] = F[0] - math.pi
            res_F[1:-1] = (
                (ri2 + 2.0 * k4_c * s2) * Fppi + 2.0 * ri * Fpi
                + k4_c * s2F * (Fpi * Fpi) - s2F * (1.0 + k4_c * s2 / ri2)
                - ri2 * MPI2 * sF - cc * w0p * s2
            )
            res_F[-1] = Fp[-1] + slope_F * F[-1]
            res_u = np.zeros(N)
            res_u[0] = u[0]
            res_u[1:-1] = uppi - (mv_c * mv_c) * ui - cc * Fpi * s2 / ri
            res_u[-1] = up[-1] + mv_c * u[-1]

            res = np.concatenate([res_F, res_u])
            max_res = float(np.max(np.abs(res)))
            if max_res < 1e-12:
                break

            J = np.zeros((2 * N, 2 * N))
            J[0, 0] = 1.0
            dRF_dF = (
                2.0 * k4_c * s2F * Fppi + 2.0 * k4_c * c2F * (Fpi * Fpi)
                - 2.0 * c2F * (1.0 + k4_c * s2 / ri2) - k4_c * (s2F * s2F) / ri2
                - ri2 * MPI2 * cF - cc * w0p * s2F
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
                Ft, ut = F + step_n * delta[:N], u + step_n * delta[N:]
                Fpt, Fppt = Dr @ Ft, Drr @ Ft
                upt, uppt = Dr @ ut, Drr @ ut
                sFt = np.sin(Ft[1:-1])
                s2t, s2Ft = sFt * sFt, np.sin(2.0 * Ft[1:-1])
                w0pt = (ri * upt[1:-1] - ut[1:-1]) / ri2
                rf_t = np.zeros(N)
                rf_t[0] = Ft[0] - math.pi
                rf_t[1:-1] = (
                    (ri2 + 2.0 * k4_c * s2t) * Fppt[1:-1] + 2.0 * ri * Fpt[1:-1]
                    + k4_c * s2Ft * (Fpt[1:-1] ** 2) - s2Ft * (1.0 + k4_c * s2t / ri2)
                    - ri2 * MPI2 * sFt - cc * w0pt * s2t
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

    F_c = 2.0 * np.arctan((0.7 / np.maximum(r, 1e-12)) ** 2) * np.exp(-0.5 * M_PI * r)
    F_c[0] = math.pi
    u_c = r * 0.5 * np.exp(-1.5 * r)
    max_res = 1e9
    for mv_s in (2.5, 4.5, 6.5, M_V):
        k4_s = K4_P282 if mv_s == M_V else max(K4_P282, 0.03)
        F_c, u_c, max_res = solve_Fu(mv_s, k4_s, GW_P282, F_c, u_c)
    Fp_c = Dr @ F_c
    return {
        "xi": xi, "F": F_c, "Fp": Fp_c, "r_max": float(r_max), "a_map": float(a_map),
        "f_end": float(F_c[-1]), "fp0": float(Fp_c[0]), "max_res": float(max_res),
    }


def eval_cheb_radial_F(ref: dict[str, Any], r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r_max, a_map = ref["r_max"], ref["a_map"]
    f = np.empty_like(r, dtype=np.float64)
    fp = np.empty_like(r, dtype=np.float64)
    m_in = r <= r_max
    if np.any(m_in):
        ri = r[m_in]
        si = (1.0 + a_map) * ri / (a_map * r_max + ri)
        xi_e = 2.0 * si - 1.0
        f[m_in] = barycentric_cheb_interp(ref["xi"], ref["F"], xi_e)
        fp[m_in] = barycentric_cheb_interp(ref["xi"], ref["Fp"], xi_e)
    if np.any(~m_in):
        ro = r[~m_in]
        kr_end = M_PI * r_max
        kr = M_PI * ro
        fo = ref["f_end"] * ((r_max / ro) ** 2) * ((1.0 + kr) / (1.0 + kr_end)) * np.exp(-M_PI * (ro - r_max))
        f[~m_in] = fo
        fp[~m_in] = -fo * (kr * kr + 2.0 * kr + 2.0) / (ro * (1.0 + kr))
    return f, fp


class SpectralAxialP282:
    """
    Independent 2D P282 non-rigid rotating soliton solver using global Chebyshev
    polynomial radial recombination basis + global Gauss-Legendre quadrature +
    dense spectral Galerkin Helmholtz solves (ZERO B-splines, ZERO SciPy solve_bvp!).
    """

    def __init__(
        self,
        K_rad: int = 34,
        degree: int = 4,
        radius: float = 11.0,
        nr_gl: int = 110,
        nang: int = 26,
        vector_l: int = 8,
        K_vec: int = 44,
        a_map: float = 0.08,
    ):
        self.radius = float(radius)
        self.a_map = float(a_map)
        self.ref = solve_p282_cheb_radial()

        # Global Gauss-Legendre radial quadrature on xi in (-1, 1) mapped via rational map
        xi_q, w_xi = leggauss(nr_gl)
        s_q = 0.5 * (1.0 + xi_q)
        den = (1.0 + a_map) - s_q
        self.r = radius * (a_map * s_q) / den
        dr_dxi = 0.5 * radius * a_map * (1.0 + a_map) / (den * den)
        self.wr = w_xi * dr_dxi
        self.xi_q = xi_q
        self.dxi_dr = 1.0 / dr_dxi

        self.mu, self.wmu = leggauss(nang)
        self.st = np.sqrt(1.0 - self.mu**2)
        self.rho = self.r[:, None] * self.st[None, :]
        self.r2 = self.r[:, None] ** 2
        self.weight = 2.0 * math.pi * (self.r**2 * self.wr)[:, None] * self.wmu[None, :]

        # Recombined Chebyshev radial basis satisfying phi'(0) = 0 (at xi=-1) and phi(R) = 0 (at xi=+1):
        #   phi_k(xi) = (T_k(xi) + (-1)^k k^2 T_1(xi) - (1 + (-1)^k k^2) T_0(xi)) / k^2, k = 2..K_rad
        n_b = K_rad - 1
        br_raw = np.empty((nr_gl, n_b), dtype=np.float64)
        dr_raw = np.empty((nr_gl, n_b), dtype=np.float64)
        br_0 = np.empty(n_b, dtype=np.float64)
        for idx, k in enumerate(range(2, K_rad + 1)):
            Tk = Chebyshev.basis(k)
            c1 = ((-1) ** k) * float(k * k)
            c0 = -(1.0 + c1)
            poly = (Tk + c1 * Chebyshev.basis(1) + c0 * Chebyshev.basis(0)) / float(k * k)
            br_raw[:, idx] = poly(xi_q)
            dr_raw[:, idx] = poly.deriv()(xi_q) * self.dxi_dr
            br_0[idx] = float(poly(-1.0))
        self.br_0 = br_0

        r_reg2 = 0.05
        self.br, self.dr, self.ang, self.at = [], [], [], []
        for l in range(0, degree + 1, 2):
            poly = Legendre.basis(l)
            self.ang.append(poly(self.mu))
            self.at.append(-self.st * poly.deriv()(self.mu))
            fac = (self.r**2 / (self.r**2 + r_reg2)) ** (l / 2)
            df = np.zeros_like(fac) if l == 0 else fac * l * r_reg2 / (self.r * (self.r**2 + r_reg2))
            self.br.append(br_raw * fac[:, None])
            self.dr.append(dr_raw * fac[:, None] + br_raw * df[:, None])
        self.br, self.dr = np.array(self.br), np.array(self.dr)
        self.ang, self.at = np.array(self.ang), np.array(self.at)
        self.shape = (2, len(self.ang), n_b)
        self.size = math.prod(self.shape)

        f_ref, fp_ref = eval_cheb_radial_F(self.ref, self.r)
        self.fp0 = self.ref["fp0"]
        self.t = np.tan(0.5 * f_ref)[:, None]
        self.tlog = (fp_ref / np.sin(f_ref))[:, None]
        self.h = np.exp(-((self.r[:, None] / 0.25) ** 4))
        self.hr = -4.0 * (self.r[:, None] ** 3) / (0.25**4) * self.h

        # Dense spectral Chebyshev Galerkin basis for vector Helmholtz solves (NO B-splines / splu!)
        # keep_origin=True (l=0): psi_k = T_k(xi) - 1, k = 1..K_vec
        # keep_origin=False (l>=1): psi_k = T_k(xi) - T_{k%2}(xi), k = 2..K_vec
        b_keep = np.empty((nr_gl, K_vec), dtype=np.float64)
        d_keep = np.empty((nr_gl, K_vec), dtype=np.float64)
        for idx, k in enumerate(range(1, K_vec + 1)):
            p = Chebyshev.basis(k) - Chebyshev.basis(0)
            b_keep[:, idx] = p(xi_q)
            d_keep[:, idx] = p.deriv()(xi_q) * self.dxi_dr

        b_zero = np.empty((nr_gl, K_vec - 1), dtype=np.float64)
        d_zero = np.empty((nr_gl, K_vec - 1), dtype=np.float64)
        for idx, k in enumerate(range(2, K_vec + 1)):
            p = Chebyshev.basis(k) - Chebyshev.basis(k % 2)
            b_zero[:, idx] = p(xi_q)
            d_zero[:, idx] = p.deriv()(xi_q) * self.dxi_dr

        self.electric, self.toroidal = [], []
        for l in range(0, vector_l + 1, 2):
            y = math.sqrt((2 * l + 1) / (4.0 * math.pi)) * Legendre.basis(l)(self.mu)
            yt = -math.sqrt((2 * l + 1) / (4.0 * math.pi)) * self.st * Legendre.basis(l).deriv()(self.mu)
            b_u, d_u = (b_keep, d_keep) if l == 0 else (b_zero, d_zero)
            self.electric.append(self._spec_block(l, y, yt, b_u, d_u))
        for l in range(1, vector_l + 2, 2):
            poly = Legendre.basis(l)
            fac = math.sqrt((2 * l + 1) / (4.0 * math.pi * l * (l + 1)))
            y = fac * self.st * poly.deriv()(self.mu)
            yt = fac * (self.mu * poly.deriv()(self.mu) - (1.0 - self.mu**2) * poly.deriv(2)(self.mu))
            self.toroidal.append(self._spec_block(l, y, yt, b_zero, d_zero))

    def _spec_block(self, l: int, y: np.ndarray, yt: np.ndarray, b: np.ndarray, d: np.ndarray):
        mat = d.T @ ((self.wr * self.r**2)[:, None] * d)
        mat += b.T @ ((self.wr * (l * (l + 1) + MV2 * self.r**2))[:, None] * b)
        mat = 0.5 * (mat + mat.T)
        cf = cho_factor(mat, lower=True)
        return b, d, y, yt, cf

    def coordinates(self, x: np.ndarray, om: float):
        c = x.reshape(self.shape)
        val = np.zeros((2, len(self.r), len(self.mu)), dtype=np.float64)
        dr = np.zeros_like(val)
        dt = np.zeros_like(val)
        for k in range(len(self.ang)):
            v = c[:, k] @ self.br[k].T
            vr = c[:, k] @ self.dr[k].T
            val += v[:, :, None] * self.ang[k][None, None, :]
            dr += vr[:, :, None] * self.ang[k][None, None, :]
            dt += v[:, :, None] * self.at[k][None, None, :]
        kap = math.sqrt(MPI2 - om * om)
        val[0] += ((M_PI - kap) * self.r + np.log1p(kap * self.r) - np.log1p(M_PI * self.r))[:, None]
        dr[0] += ((M_PI - kap) + kap / (1.0 + kap * self.r) - M_PI / (1.0 + M_PI * self.r))[:, None]
        return val, dr, dt

    def fields(self, val, dr, dt, mu=None):
        mu = self.mu if mu is None else np.asarray(mu)
        st = np.sqrt(np.maximum(1.0 - mu * mu, 0.0))
        ea, ec = np.exp(val[0]), np.exp(val[1])
        u = np.stack((ea * st, ec * mu), axis=-1)
        ur = u * np.moveaxis(dr, 0, -1)
        ut = np.stack((ea * (mu + st * dt[0]), ec * (-st + mu * dt[1])), axis=-1)
        norm = np.sum(u * u, axis=-1)
        nr = 2.0 * np.sum(u * ur, axis=-1)
        nt = 2.0 * np.sum(u * ut, axis=-1)
        mean = (2.0 * val[0] + val[1]) / 3.0
        meanr = (2.0 * dr[0] + dr[1]) / 3.0
        meant = (2.0 * dt[0] + dt[1]) / 3.0
        anisotropy = np.log(norm) - 2.0 * mean
        k = self.t * np.exp(-self.h * anisotropy)
        v = k[..., None] * u
        vr = k[..., None] * (ur + (self.tlog - self.hr * anisotropy - self.h * (nr / norm - 2.0 * meanr))[..., None] * u)
        vt = k[..., None] * (ut - self.h[..., None] * (nt / norm - 2.0 * meant)[..., None] * u)
        den = 1.0 + np.sum(v * v, axis=-1)
        inv_den = 1.0 / den
        q = np.concatenate(((2.0 * inv_den - 1.0)[..., None], (2.0 * inv_den)[..., None] * v), axis=-1)

        def deriv(dv):
            dd = 2.0 * np.sum(v * dv, axis=-1)
            inv_den2 = inv_den * inv_den
            return np.concatenate(
                ((-2.0 * dd * inv_den2)[..., None], (2.0 * inv_den)[..., None] * dv - (2.0 * dd * inv_den2)[..., None] * v),
                axis=-1,
            )

        return q, deriv(vr), deriv(vt)

    def vector_solve(self, source: np.ndarray, blocks, derivatives: bool = False):
        out = np.zeros_like(source)
        outr = np.zeros_like(source)
        outt = np.zeros_like(source)
        for b, d, y, yt, cf in blocks:
            rhs = b.T @ np.sum(self.weight * source * y[None, :], axis=1)
            coef = cho_solve(cf, rhs)
            out += (b @ coef)[:, None] * y[None, :]
            if derivatives:
                outr += (d @ coef)[:, None] * y[None, :]
                outt += (b @ coef)[:, None] * yt[None, :]
        return (out, outr, outt) if derivatives else out

    def evaluate(
        self, x: np.ndarray, om: float, gradient: bool = True,
        electric_sign: float = 1.0, tor_sign: float = 1.0, detail: bool = False,
        rotation_weight: float | None = None,
    ):
        om2 = om * om if rotation_weight is None else float(rotation_weight)
        val, dr, dt = self.coordinates(x, om)
        q, qr, qt = self.fields(val, dr, dt)
        p = q[..., 1]
        p2 = p * p
        inv_r2 = 1.0 / self.r2
        inv_rho2 = 1.0 / (self.rho * self.rho)
        Nr = np.sum(qr * qr, axis=-1)
        Nt = np.sum(qt * qt, axis=-1) * inv_r2
        Drt = np.sum(qr * qt, axis=-1) / self.r[:, None]
        Sg = Nr + Nt

        triple = np.sum(q * np.cross(qr, qt), axis=-1)
        bfac = 1.0 / (TWO_PI2 * self.r2 * self.st[None, :])
        baryon = p * triple * bfac
        w0 = self.vector_solve(GW_P282 * baryon, self.electric)
        tor = self.vector_solve(GW_P282 * self.rho * baryon, self.toroidal)

        e2 = 0.5 * np.sum(self.weight * (Sg + p2 * inv_rho2))
        em = MPI2 * np.sum(self.weight * (1.0 - q[..., 0]))
        e4 = 0.5 * K4_P282 * np.sum(self.weight * ((Nr * Nt - Drt * Drt) + p2 * inv_rho2 * Sg))
        ee = 0.5 * np.sum(self.weight * GW_P282 * baryon * w0)
        lp_e4 = np.sum(self.weight * p2 * (1.0 + K4_P282 * Sg))
        lt = np.sum(self.weight * GW_P282 * self.rho * baryon * tor)

        potential = e2 + em + e4 + electric_sign * ee
        inertia = lp_e4 + tor_sign * lt
        routh = potential - 0.5 * om2 * inertia

        grad = None
        if gradient:
            common = GW_P282 * (electric_sign * w0 - tor_sign * om2 * self.rho * tor)
            fac = self.weight * common * bfac
            gq = fac[..., None] * (p[..., None] * np.cross(qr, qt))
            gq[..., 1] += fac * triple
            gq[..., 0] -= MPI2 * self.weight
            gq[..., 1] += self.weight * p * (inv_rho2 * (1.0 + K4_P282 * Sg) - om2 * (1.0 + K4_P282 * Sg))
            c_qr = 1.0 + K4_P282 * (Nt + p2 * inv_rho2 - om2 * p2)
            c_qt = 1.0 + K4_P282 * (Nr + p2 * inv_rho2 - om2 * p2)
            gqr = self.weight[..., None] * (
                c_qr[..., None] * qr - (K4_P282 * Drt / self.r[:, None])[..., None] * qt
            ) + fac[..., None] * p[..., None] * np.cross(qt, q)
            gqt = self.weight[..., None] * (
                (c_qt * inv_r2)[..., None] * qt - (K4_P282 * Drt / self.r[:, None])[..., None] * qr
            ) + fac[..., None] * p[..., None] * np.cross(q, qr)

            local = []
            eps = 1e-24
            for group in range(3):
                target = (val, dr, dt)[group]
                part = np.empty_like(target)
                for j in range(2):
                    changed = target.astype(complex)
                    changed[j] += eps * 1j
                    args_f = [val, dr, dt]
                    args_f[group] = changed
                    dq, dqr, dqt = self.fields(*args_f)
                    part[j] = np.sum(gq * dq.imag + gqr * dqr.imag + gqt * dqt.imag, axis=-1) / eps
                local.append(part)
            gc_arr = np.empty(self.shape, dtype=np.float64)
            for k in range(len(self.ang)):
                gc_arr[:, k] = (
                    np.sum(local[0] * self.ang[k][None, None, :], axis=2) @ self.br[k]
                    + np.sum(local[1] * self.ang[k][None, None, :], axis=2) @ self.dr[k]
                    + np.sum(local[2] * self.at[k][None, None, :], axis=2) @ self.br[k]
                )
            grad = gc_arr.ravel()

        info = dict(
            Omega=float(om), E=float(potential + 0.5 * om * om * inertia), J=float(om * inertia),
            Routhian=float(routh), V=float(potential), Lambda_pi_e4=float(lp_e4),
            Lambda_tor=float(lt), Lambda=float(inertia), B=float(np.sum(self.weight * baryon)),
            gradient_inf=float(np.max(np.abs(grad))) if grad is not None else None,
        )
        if detail:
            info.update(q=q, qr=qr, qt=qt, baryon=baryon, w0=w0, tor=tor)
        return float(routh), grad, info

    def linearized_fields(self, x: np.ndarray, om: float):
        val, dr, dt = self.coordinates(x, om)
        eps = 1e-24
        derivatives = []
        for j in range(2):
            changed = val.astype(complex)
            changed[j] += 1j * eps
            derivatives.append(tuple(z.imag / eps for z in self.fields(changed, dr, dt)))
        basis = np.concatenate([(b[:, :, None] * y[None, None, :]).transpose(0, 2, 1) for b, y in zip(self.br, self.ang)], axis=2)
        baser = np.concatenate([(b[:, :, None] * y[None, None, :]).transpose(0, 2, 1) for b, y in zip(self.dr, self.ang)], axis=2)
        baset = np.concatenate([(b[:, :, None] * y[None, None, :]).transpose(0, 2, 1) for b, y in zip(self.br, self.at)], axis=2)
        j0, jr, jt = [], [], []
        for qa, qra, qta in derivatives:
            j0.append(qa[..., None] * basis[:, :, None, :])
            jr.append(qra[..., None] * basis[:, :, None, :] + qa[..., None] * baser[:, :, None, :])
            jt.append(qta[..., None] * basis[:, :, None, :] + qa[..., None] * baset[:, :, None, :])
        return tuple(np.concatenate(z, axis=-1).reshape(-1, self.size) for z in (j0, jr, jt))

    def solve(self, om: float, x: np.ndarray | None = None, tol: float = 1e-8):
        if x is None:
            x = np.zeros(self.size, dtype=np.float64)
        anchor = x.copy()
        j0, jr, jt = self.linearized_fields(anchor, om)
        w = np.repeat(self.weight.ravel(), 3)
        wr = np.repeat((self.weight / self.r2).ravel(), 3)
        free = j0.T @ (w[:, None] * j0) + jr.T @ (w[:, None] * jr) + jt.T @ (wr[:, None] * jt)
        jp = j0.reshape(len(self.r), len(self.mu), 3, self.size)[:, :, 1, :].reshape(-1, self.size)
        free += jp.T @ ((self.weight / (self.rho * self.rho)).ravel()[:, None] * jp)
        free_pre = free + 1e-8 * np.eye(self.size)
        scale = 1.0 / np.sqrt(np.diag(free_pre))
        chol = cholesky(free_pre * scale[:, None] * scale[None, :], lower=True)

        def physical(z):
            return anchor + scale * solve_triangular(chol.T, z, lower=False)

        def fun(z):
            value, grad, _ = self.evaluate(physical(z), om)
            return value, solve_triangular(chol, scale * grad, lower=True)

        opt = minimize(
            fun, np.zeros(self.size), jac=True, method="L-BFGS-B",
            options=dict(maxiter=400, ftol=1e-15, gtol=tol, maxls=40, maxcor=25),
        )
        solution = physical(opt.x)
        _, gradient, info = self.evaluate(solution, om)
        pgrad = float(np.linalg.norm(solve_triangular(chol, scale * gradient, lower=True)))
        info["preconditioned_gradient_norm"] = pgrad
        if pgrad >= 1e-5:
            raise RuntimeError(f"G6 Spectral 2D BVP did not converge at Omega={om:.6f}: pgrad={pgrad:.2e}")
        return solution, info

    def compute_hessian_audit(self, x: np.ndarray, om: float) -> dict[str, Any]:
        _, _, d = self.evaluate(x, om, gradient=False, detail=True)
        q, qr, qt = d["q"], d["qr"], d["qt"]
        f_ang = np.arccos(np.clip(q[..., 0], -1.0, 1.0))
        f_mean = np.sum(f_ang * self.wmu[None, :], axis=1) / 2.0
        ang_rms_F = float(math.sqrt(
            np.sum(self.weight * (f_ang - f_mean[:, None]) ** 2) / max(float(np.sum(self.weight * f_ang * f_ang)), 1e-30)
        ))
        jac_flat, _, _ = self.linearized_fields(x, om)
        jac = jac_flat.reshape(len(self.r), len(self.mu), 3, self.size)
        p2 = q[..., 1] ** 2
        inv_r2 = 1.0 / self.r2
        inv_rho2 = 1.0 / (self.rho * self.rho)
        trG = np.sum(qr * qr, axis=-1) + np.sum(qt * qt, axis=-1) * inv_r2 + p2 * inv_rho2
        w_iso = self.weight * (1.0 + K4_P282 * trG)
        metric = jac_flat.T @ (np.repeat(w_iso.ravel(), 3)[:, None] * jac_flat)
        if K4_P282 != 0.0:
            j_dot_qr = np.einsum("rma,rmak->rmk", qr, jac).reshape(-1, self.size)
            j_dot_qt = np.einsum("rma,rmak->rmk", qt, jac).reshape(-1, self.size)
            metric -= K4_P282 * (j_dot_qr.T @ (self.weight.ravel()[:, None] * j_dot_qr))
            metric -= K4_P282 * (j_dot_qt.T @ ((self.weight * inv_r2).ravel()[:, None] * j_dot_qt))
        metric = 0.5 * (metric + metric.T)

        h_fd = 1e-4
        hes = np.empty((self.size, self.size), dtype=np.float64)
        wrong = np.empty_like(hes)
        for j in range(self.size):
            xp_v, xm_v = x.copy(), x.copy()
            xp_v[j] += h_fd
            xm_v[j] -= h_fd
            hes[:, j] = (self.evaluate(xp_v, om, True)[1] - self.evaluate(xm_v, om, True)[1]) / (2.0 * h_fd)
            wrong[:, j] = (
                self.evaluate(xp_v, om, True, electric_sign=-1.0)[1]
                - self.evaluate(xm_v, om, True, electric_sign=-1.0)[1]
            ) / (2.0 * h_fd)

        scale = 1.0 / np.sqrt(np.diag(metric))
        mass = metric * scale[:, None] * scale[None, :]
        # Filter near-null outer-tail modes in mass metric if any have tiny eigenvalue
        evals_m, evecs_m = eigh(mass)
        keep = evals_m > 1e-10 * evals_m[-1]
        Q_sub = evecs_m[:, keep]
        mass_s = Q_sub.T @ mass @ Q_sub
        raw = hes * scale[:, None] * scale[None, :]
        herm_s = Q_sub.T @ (0.5 * (raw + raw.T)) @ Q_sub
        vals_R = eigh(herm_s, mass_s, eigvals_only=True, subset_by_index=[0, 5])

        g_V = self.evaluate(x, om, True, rotation_weight=0.0)[1]
        g_R = self.evaluate(x, om, True)[1]
        grad_lam = (g_V - g_R) * (2.0 / (om * om))
        fixed = hes + (om * om / d["Lambda"]) * np.outer(grad_lam, grad_lam)
        fixed_s = Q_sub.T @ (0.5 * (fixed + fixed.T) * scale[:, None] * scale[None, :]) @ Q_sub
        vals_J = eigh(fixed_s, mass_s, eigvals_only=True, subset_by_index=[0, 5])

        bad_s = Q_sub.T @ (0.5 * (wrong + wrong.T) * scale[:, None] * scale[None, :]) @ Q_sub
        wrong_min = float(eigh(bad_s, mass_s, eigvals_only=True, subset_by_index=[0, 0])[0])
        return {
            "ang_rms_F_frac": ang_rms_F,
            "hess_R_min": float(vals_R[0]),
            "hess_J_min": float(vals_J[0]),
            "hess_wrong_schur_min": wrong_min,
            "retained_modes": int(np.sum(keep)),
            "total_modes": int(self.size),
        }

    def export_profile_dict(self, x: np.ndarray, om: float) -> dict[str, Any]:
        _, _, d = self.evaluate(x, om, gradient=False, detail=True)
        a, ar, at = self.vector_solve(GW_P282 * self.rho * d["baryon"], self.toroidal, True)
        axis_mu = np.array([-1.0, 1.0])
        coeff = x.reshape(self.shape)
        axis_val = np.zeros((2, len(self.r), 2), dtype=np.float64)
        axis_dr = np.zeros_like(axis_val)
        for k in range(len(self.ang)):
            axis_val += (coeff[:, k] @ self.br[k].T)[:, :, None]
            axis_dr += (coeff[:, k] @ self.dr[k].T)[:, :, None]
        kap = math.sqrt(MPI2 - om * om)
        axis_val[0] += ((M_PI - kap) * self.r + np.log1p(kap * self.r) - np.log1p(M_PI * self.r))[:, None]
        axis_dr[0] += ((M_PI - kap) + kap / (1.0 + kap * self.r) - M_PI / (1.0 + M_PI * self.r))[:, None]
        aq, aqr, aqt = self.fields(axis_val, axis_dr, np.zeros_like(axis_val), axis_mu)

        val_0 = coeff[:, 0] @ self.br_0
        origin_mean = (2.0 * val_0[0] + val_0[1]) / 3.0
        origin_slopes = -self.fp0 * np.exp(val_0 - 2.0 * origin_mean)
        return {
            "r": self.r.copy(),
            "mu": self.mu.copy(),
            "sigma": d["q"][..., 0].copy(),
            "pi_rho": d["q"][..., 1].copy(),
            "pi_z": d["q"][..., 2].copy(),
            "axis_mu": axis_mu,
            "axis_q": aq,
            "axis_q_theta": aqt,
            "origin_pion_cartesian_slopes": origin_slopes,
            "Omega": float(om),
            "E": float(d["E"]),
            "J": float(d["J"]),
            "Lambda": float(d["Lambda"]),
        }


def _D_yuk(r: np.ndarray, m: float) -> np.ndarray:
    rs = np.maximum(r, 1e-12)
    return (1.0 + m * rs) * np.exp(-m * rs) / (rs * rs)


def _sstep(r: np.ndarray, r0: float, r1: float) -> np.ndarray:
    u = np.clip((r - r0) / (r1 - r0), 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


class G6ProfileEvaluator:
    def __init__(self, prof: dict[str, Any]):
        self.Omega = float(prof["Omega"])
        self.kappa = math.sqrt(MPI2 - self.Omega * self.Omega)
        r_open, mu_open = prof["r"], prof["mu"]
        nmu = len(mu_open)
        R2 = r_open[:, None]
        SIN2 = np.sqrt(np.maximum(1.0 - mu_open[None, :] ** 2, 0.0))
        pr_over_rho = prof["pi_rho"] / (R2 * SIN2)
        aq, aqt, amu = prof["axis_q"], prof["axis_q_theta"], prof["axis_mu"]

        def _pm(arr, cm, cp_):
            return np.concatenate([cm[:, None], arr, cp_[:, None]], axis=1)

        mu_aug = np.concatenate([[-1.0], mu_open, [1.0]])
        sig_m = _pm(prof["sigma"], aq[:, 0, 0], aq[:, 1, 0])
        pz_m = _pm(prof["pi_z"], aq[:, 0, 2], aq[:, 1, 2])
        prr_m = _pm(pr_over_rho, amu[0] * aqt[:, 0, 1] / r_open, amu[1] * aqt[:, 1, 1] / r_open)

        r_aug = np.concatenate([[0.0], r_open])
        slope_rho = float(prof["origin_pion_cartesian_slopes"][0])
        sig_full = np.concatenate([np.full((1, nmu + 2), -1.0), sig_m], axis=0)
        pz_full = np.concatenate([np.zeros((1, nmu + 2)), pz_m], axis=0)
        prr_full = np.concatenate([np.full((1, nmu + 2), slope_rho), prr_m], axis=0)

        self.spl_sig = RectBivariateSpline(r_aug, mu_aug, sig_full, kx=3, ky=3)
        self.spl_pz = RectBivariateSpline(r_aug, mu_aug, pz_full, kx=3, ky=3)
        self.spl_prr = RectBivariateSpline(r_aug, mu_aug, prr_full, kx=3, ky=3)
        self.r_max_tab = float(r_open[-1])

        idx_fit = np.argmin(np.abs(r_open - 4.0))
        rf = float(r_open[idx_fit])
        Dk_f = float(_D_yuk(np.array([rf]), self.kappa)[0])
        D1_f = float(_D_yuk(np.array([rf]), M_PI)[0])
        self.A_RHO = float(np.mean(pr_over_rho[idx_fit, :]) * rf / max(Dk_f, 1e-30))
        self.A_Z = float(np.sum(prof["pi_z"][idx_fit, :] * mu_open) / max(np.sum(mu_open * mu_open) * D1_f, 1e-30))

    def eval_cartesian(self, X: np.ndarray, Y: np.ndarray, Z: np.ndarray):
        R = np.sqrt(X * X + Y * Y + Z * Z)
        R_safe = np.where(R > 1e-12, R, 1.0)
        MU = np.clip(np.where(R > 1e-12, Z / R_safe, 1.0), -1.0, 1.0)

        prr = self.A_RHO * _D_yuk(R_safe, self.kappa) / R_safe
        pz = self.A_Z * MU * _D_yuk(R_safe, M_PI)
        pr_t = prr * np.sqrt(X * X + Y * Y)
        sig = np.sqrt(np.maximum(1.0 - pr_t * pr_t - pz * pz, 0.0))

        m_in = R < 7.0
        if np.any(m_in):
            Rm = np.minimum(R[m_in], self.r_max_tab)
            MUm = MU[m_in]
            sig_i = self.spl_sig.ev(Rm, MUm)
            pz_i = self.spl_pz.ev(Rm, MUm)
            prr_i = self.spl_prr.ev(Rm, MUm)
            wb = _sstep(R[m_in], 5.0, 7.0)
            prr[m_in] = (1.0 - wb) * prr_i + wb * prr[m_in]
            pz[m_in] = (1.0 - wb) * pz_i + wb * pz[m_in]
            sig[m_in] = (1.0 - wb) * sig_i + wb * sig[m_in]
        return sig, prr * X, prr * Y, pz


# =============================================================================
# 2. Independent 6th-Order Spatial Operators, Direct 4x4 Cholesky & Proca-2 IIM
# =============================================================================

def d6_1d(xp, f, ax: int, h: float):
    return (
        xp.roll(f, -3, axis=ax) - 9.0 * xp.roll(f, -2, axis=ax) + 45.0 * xp.roll(f, -1, axis=ax)
        - 45.0 * xp.roll(f, 1, axis=ax) + 9.0 * xp.roll(f, 2, axis=ax) - xp.roll(f, 3, axis=ax)
    ) / (60.0 * h)


def grad6_vec(xp, Phi, h: float):
    return d6_1d(xp, Phi, 1, h), d6_1d(xp, Phi, 2, h), d6_1d(xp, Phi, 3, h)


def lap6_vec(xp, Phi, h: float):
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

    freqs_r = 2.0 * math.pi * xp.fft.rfftfreq(N, d=h)
    keff6_r = (45.0 * xp.sin(freqs_r * h) - 9.0 * xp.sin(2.0 * freqs_r * h) + xp.sin(3.0 * freqs_r * h)) / (30.0 * h)
    KXr, KYr, KZr = xp.meshgrid(keff6, keff6, keff6_r, indexing="ij")
    inv_helm6_r = 1.0 / (KXr * KXr + KYr * KYr + KZr * KZr + m_v * m_v)
    w_rfft = xp.full((1, 1, N // 2 + 1), 2.0, dtype=xp.float64)
    w_rfft[0, 0, 0] = 1.0
    if N % 2 == 0:
        w_rfft[0, 0, -1] = 1.0
    hdef_weight_rfft = (0.5 * dV / (N**3)) * w_rfft * inv_helm6_r

    rho2 = X * X + Y * Y + 1e-30
    c2phi = (X * X - Y * Y) / rho2
    s2phi = (2.0 * X * Y) / rho2
    return {
        "N": int(N), "L": float(L), "h": float(h), "dV": float(dV), "m_v": float(m_v),
        "X": X, "Y": Y, "Z": Z, "KX": KX, "KY": KY, "KZ": KZ,
        "inv_helm": inv_helm6, "hdef_weight_rfft": hdef_weight_rfft,
        "c2phi": c2phi, "s2phi": s2phi,
    }


def apply_G6_scalar(xp, field, grid: dict[str, Any]):
    return xp.ascontiguousarray(xp.fft.ifftn(xp.fft.fftn(field) * grid["inv_helm"]).real)


def apply_proca6_vec_inv(xp, rhs_vec, grid: dict[str, Any]):
    kx, ky, kz = grid["KX"], grid["KY"], grid["KZ"]
    inv_h = grid["inv_helm"]
    mv2 = grid["m_v"] ** 2
    rx, ry, rz = xp.fft.fftn(rhs_vec[0]), xp.fft.fftn(rhs_vec[1]), xp.fft.fftn(rhs_vec[2])
    kdotr = (kx * rx + ky * ry + kz * rz) / mv2
    out = xp.empty_like(rhs_vec)
    out[0] = xp.fft.ifftn((rx + kx * kdotr) * inv_h).real
    out[1] = xp.fft.ifftn((ry + ky * kdotr) * inv_h).real
    out[2] = xp.fft.ifftn((rz + kz * kdotr) * inv_h).real
    return xp.ascontiguousarray(out)


def compute_h_defect6_rfft(xp, G_res, grid: dict[str, Any]) -> float:
    gh = xp.fft.rfftn(G_res)
    return float(xp.sum((gh.real * gh.real + gh.imag * gh.imag) * grid["hdef_weight_rfft"]))


def cholesky4x4_solve_M_tangent(xp, Phi, Px, Py, Pz, P_vec, k4: float):
    Gxx, Gyy, Gzz = xp.sum(Px * Px, axis=0), xp.sum(Py * Py, axis=0), xp.sum(Pz * Pz, axis=0)
    Gxy, Gxz, Gyz = xp.sum(Px * Py, axis=0), xp.sum(Px * Pz, axis=0), xp.sum(Py * Pz, axis=0)
    if k4 == 0.0:
        phi2 = xp.maximum(xp.sum(Phi * Phi, axis=0), 1e-30)
        v = P_vec - (xp.sum(Phi * P_vec, axis=0) / phi2)[None] * Phi
        return v, xp.zeros_like(Phi[0]), Gxx, Gyy, Gzz, Gxy, Gxz, Gyz

    alpha = 1.0 + k4 * (Gxx + Gyy + Gzz)

    def m_ab(a: int, b: int):
        val = -k4 * (Px[a] * Px[b] + Py[a] * Py[b] + Pz[a] * Pz[b])
        return (alpha + val) if a == b else val

    l00 = xp.sqrt(m_ab(0, 0))
    l10, l20, l30 = m_ab(1, 0) / l00, m_ab(2, 0) / l00, m_ab(3, 0) / l00
    l11 = xp.sqrt(m_ab(1, 1) - l10 * l10)
    l21, l31 = (m_ab(2, 1) - l20 * l10) / l11, (m_ab(3, 1) - l30 * l10) / l11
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

    v0, u0 = chol_solve(P_vec), chol_solve(Phi)
    mu = xp.sum(Phi * v0, axis=0) / xp.sum(Phi * u0, axis=0)
    return v0 - mu[None] * u0, mu, Gxx, Gyy, Gzz, Gxy, Gxz, Gyz


def compute_eta6_cholesky(xp, Phi, V, Px, Py, Pz, k4: float) -> float:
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
    l10, l20, l30 = a_ab(1, 0) / l00, a_ab(2, 0) / l00, a_ab(3, 0) / l00
    l11 = xp.sqrt(a_ab(1, 1) - l10 * l10)
    l21, l31 = (a_ab(2, 1) - l20 * l10) / l11, (a_ab(3, 1) - l30 * l10) / l11
    l22 = xp.sqrt(a_ab(2, 2) - l20 * l20 - l21 * l21)
    l32 = (a_ab(3, 2) - l30 * l20 - l31 * l21) / l22
    l33 = xp.sqrt(a_ab(3, 3) - l30 * l30 - l31 * l31 - l32 * l32)

    y0 = VT[0] / l00
    y1 = (VT[1] - l10 * y0) / l11
    y2 = (VT[2] - l20 * y0 - l21 * y1) / l22
    y3 = (VT[3] - l30 * y0 - l31 * y1 - l32 * y2) / l33
    return float(xp.max(k4 * (y0 * y0 + y1 * y1 + y2 * y2 + y3 * y3)))


def compute_rhs_proca2_d6(
    xp, Phi, P, w0, w, uw, gamma, h: float,
    k4: float = K4_P282, g_w: float = GW_P282, m_pi: float = M_PI, m_v: float = M_V,
    compute_step_diag: bool = False, grid: dict[str, Any] | None = None,
):
    Px, Py, Pz = grad6_vec(xp, Phi, h)
    V, mu, Gxx, Gyy, Gzz, Gxy, Gxz, Gyz = cholesky4x4_solve_M_tangent(xp, Phi, Px, Py, Pz, P, k4)
    V2 = xp.sum(V * V, axis=0)
    eta_max = compute_eta6_cholesky(xp, Phi, V, Px, Py, Pz, k4)

    lapP = lap6_vec(xp, Phi, h)
    dP_un = lapP + (mu - gamma)[None] * V
    dP_un[0] = dP_un[0] + (m_pi * m_pi)

    if k4 != 0.0:
        trG = Gxx + Gyy + Gzz
        Vdx, Vdy, Vdz = xp.sum(V * Px, axis=0), xp.sum(V * Py, axis=0), xp.sum(V * Pz, axis=0)
        Kx = k4 * ((trG - V2 - Gxx)[None] * Px + Vdx[None] * V - Gxy[None] * Py - Gxz[None] * Pz)
        Ky = k4 * ((trG - V2 - Gyy)[None] * Py + Vdy[None] * V - Gxy[None] * Px - Gyz[None] * Pz)
        Kz = k4 * ((trG - V2 - Gzz)[None] * Pz + Vdz[None] * V - Gxz[None] * Px - Gyz[None] * Py)
        dP_un = dP_un + d6_1d(xp, Kx, 1, h) + d6_1d(xp, Ky, 2, h) + d6_1d(xp, Kz, 3, h)

    dV = h**3
    Ew = -uw - grad6_scalar(xp, w0, h)
    Bw = curl6(xp, w, h)
    c_inv = 1.0 / TWO_PI2
    cyz, czx, cxy = cross4(xp, Phi, Py, Pz), cross4(xp, Phi, Pz, Px), cross4(xp, Phi, Px, Py)
    B_vec = xp.stack((
        -c_inv * xp.sum(V * cyz, axis=0),
        -c_inv * xp.sum(V * czx, axis=0),
        -c_inv * xp.sum(V * cxy, axis=0),
    ), axis=0)
    F_E = -(g_w * c_inv) * (Ew[0][None] * cyz + Ew[1][None] * czx + Ew[2][None] * cxy)
    F_B = (g_w * c_inv) * (
        Bw[0][None] * cross4(xp, Phi, V, Px)
        + Bw[1][None] * cross4(xp, Phi, V, Py)
        + Bw[2][None] * cross4(xp, Phi, V, Pz)
    )
    dP_un = dP_un + F_E + F_B
    dw0 = -div6(xp, w, h)
    dw = uw
    duw = -curl6(xp, Bw, h) - (m_v * m_v) * w + g_w * B_vec - grad6_scalar(xp, dw0, h) + gamma[None] * Ew
    p_abs = float(xp.sum(gamma * (V2 + xp.sum(Ew * Ew, axis=0))) * dV)

    phi2 = xp.maximum(xp.sum(Phi * Phi, axis=0), 1e-30)
    lam = (xp.sum(Phi * dP_un, axis=0) + xp.sum(V * P, axis=0)) / phi2
    dP = dP_un - lam[None] * Phi

    step_diag = None
    if compute_step_diag:
        e_kin = 0.5 * xp.sum(P * V, axis=0)
        e_grad = -0.5 * xp.sum(Phi * lapP, axis=0)
        e_mass = (m_pi * m_pi) * (1.0 - Phi[0])
        e_4 = 0.5 * k4 * ((Gxx * Gyy - Gxy * Gxy) + (Gxx * Gzz - Gxz * Gxz) + (Gyy * Gzz - Gyz * Gyz))
        e_vec = 0.5 * (
            xp.sum(Ew * Ew, axis=0) + xp.sum(Bw * Bw, axis=0)
            + (m_v * m_v) * (w0 * w0 + xp.sum(w * w, axis=0))
        )
        B0 = -c_inv * xp.sum(Phi * cross4(xp, Px, Py, Pz), axis=0)
        G_res = div6(xp, Ew, h) + (m_v * m_v) * w0 - g_w * B0
        g_l2 = math.sqrt(max(float(xp.sum(G_res * G_res) * dV), 0.0))
        h_def = compute_h_defect6_rfft(xp, G_res, grid) if grid is not None else 0.0
        H_val = float(xp.sum(e_kin + e_grad + e_mass + e_4 + e_vec) * dV)
        step_diag = (H_val, g_l2, h_def)

    return V, dP, dw0, dw, duw, p_abs, eta_max, step_diag


def iim_step_d6(
    xp, Phi, P, w0, w, uw, gamma, h: float, dt: float,
    n_iter: int = 4, project: bool = True, compute_step_diag: bool = True, grid: dict[str, Any] | None = None,
):
    kP, kdP, kw0, kw, kuw, p_mid, m_max, step_diag = compute_rhs_proca2_d6(
        xp, Phi, P, w0, w, uw, gamma, h, compute_step_diag=compute_step_diag, grid=grid
    )
    hdt = 0.5 * dt
    for _ in range(n_iter):
        kP, kdP, kw0, kw, kuw, p_mid, m_cur, _ = compute_rhs_proca2_d6(
            xp, Phi + hdt * kP, P + hdt * kdP, w0 + hdt * kw0, w + hdt * kw, uw + hdt * kuw, gamma, h
        )
        m_max = max(m_max, m_cur)
    Phi_raw, P_raw = Phi + dt * kP, P + dt * kdP
    w0_n, w_n, uw_n = w0 + dt * kw0, w + dt * kw, uw + dt * kuw
    dE_abs = dt * p_mid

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
    return Phi_n, P_n, w0_n, w_n, uw_n, dE_abs, pre_norm, pre_tang, m_max, step_diag


# =============================================================================
# 2b. Independent Fused CUDA RawKernel for 6th-Order D_6 / Cholesky / Proca-2 IIM
# =============================================================================

_CUDA_D6_ROT_SRC = r"""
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

extern "C" __global__ void g6_rot_d6_pass1(
    int N, double h, double m_pi, double m_v, double k4, double g_w, int has_sponge, int do_diag,
    const double* __restrict__ Phi,
    const double* __restrict__ P,
    const double* __restrict__ w0,
    const double* __restrict__ w,
    const double* __restrict__ uw,
    const double* __restrict__ gamma,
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
    double* __restrict__ pabs_out,
    double* __restrict__ diag_H,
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

    // Direct 4x4 Cholesky M = L L^T
    double V[4];
    double mu = 0.0;
    {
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

    // Direct 4x4 Cholesky eta(x)
    double eta_val = 0.0;
    {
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
    double trG = Gxx + Gyy + Gzz;
    double Vdx=0, Vdy=0, Vdz=0;
    for (int a = 0; a < 4; ++a) { Vdx += V[a]*px[a]; Vdy += V[a]*py[a]; Vdz += V[a]*pz[a]; }
    double ax = trG - V2 - Gxx, ay = trG - V2 - Gyy, az = trG - V2 - Gzz;
    for (int a = 0; a < 4; ++a) {
        Kx_out[a*S + idx] = k4*(ax*px[a] + Vdx*V[a] - Gxy*py[a] - Gxz*pz[a]);
        Ky_out[a*S + idx] = k4*(ay*py[a] + Vdy*V[a] - Gxy*px[a] - Gyz*pz[a]);
        Kz_out[a*S + idx] = k4*(az*pz[a] + Vdz*V[a] - Gxz*px[a] - Gyz*py[a]);
    }

    double gam_v = has_sponge ? gamma[idx] : 0.0;
    double dp_u[4];
    for (int a = 0; a < 4; ++a) dp_u[a] = lap[a] + (mu - gam_v)*V[a];
    dp_u[0] += m_pi * m_pi;

    const double* wx = w;
    const double* wy = w + S;
    const double* wz = w + 2*S;
    double Ewx = -uw[idx]       - d6_x(w0, ix, iy, iz, N, NN, inv60h);
    double Ewy = -uw[S + idx]   - d6_y(w0, ix, iy, iz, N, NN, inv60h);
    double Ewz = -uw[2*S + idx] - d6_z(w0, ix, iy, iz, N, NN, inv60h);
    if (do_diag || has_sponge) {
        Ew_out[idx] = Ewx; Ew_out[S + idx] = Ewy; Ew_out[2*S + idx] = Ewz;
    }
    if (has_sponge) pabs_out[idx] = gam_v * (V2 + Ewx*Ewx + Ewy*Ewy + Ewz*Ewz);

    double Bwx = d6_y(wz, ix, iy, iz, N, NN, inv60h) - d6_z(wy, ix, iy, iz, N, NN, inv60h);
    double Bwy = d6_z(wx, ix, iy, iz, N, NN, inv60h) - d6_x(wz, ix, iy, iz, N, NN, inv60h);
    double Bwz = d6_x(wy, ix, iy, iz, N, NN, inv60h) - d6_y(wx, ix, iy, iz, N, NN, inv60h);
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
    double cvx[4], cvy[4], cvz[4];
    cross4_d6(ph, V, px, cvx);
    cross4_d6(ph, V, py, cvy);
    cross4_d6(ph, V, pz, cvz);
    double facB = g_w * c_inv;
    for (int a = 0; a < 4; ++a) dp_u[a] += facB * (Bwx*cvx[a] + Bwy*cvy[a] + Bwz*cvz[a]);

    for (int a = 0; a < 4; ++a) dP_part[a*S + idx] = dp_u[a];

    if (do_diag) {
        double e_kin = 0.5*(pv[0]*V[0] + pv[1]*V[1] + pv[2]*V[2] + pv[3]*V[3]);
        double e_grad = -0.5*(ph[0]*lap[0] + ph[1]*lap[1] + ph[2]*lap[2] + ph[3]*lap[3]);
        double e_mass = (m_pi*m_pi)*(1.0 - ph[0]);
        double e_4 = 0.5*k4*((Gxx*Gyy - Gxy*Gxy) + (Gxx*Gzz - Gxz*Gxz) + (Gyy*Gzz - Gyz*Gyz));
        double w0v = w0[idx];
        double wxv = w[idx], wyv = w[S + idx], wzv = w[2*S + idx];
        double e_vec = 0.5*(Ewx*Ewx + Ewy*Ewy + Ewz*Ewz + Bwx*Bwx + Bwy*Bwy + Bwz*Bwz
                            + (m_v*m_v)*(w0v*w0v + wxv*wxv + wyv*wyv + wzv*wzv));
        double cxyz[4];
        cross4_d6(px, py, pz, cxyz);
        double B0 = -c_inv*(ph[0]*cxyz[0] + ph[1]*cxyz[1] + ph[2]*cxyz[2] + ph[3]*cxyz[3]);
        diag_H[idx] = e_kin + e_grad + e_mass + e_4 + e_vec;
        diag_B0[idx] = B0;
    }
}

extern "C" __global__ void g6_rot_d6_pass2(
    int N, double h, double m_v, double k4, double g_w, int has_sponge, int do_diag,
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
    const double* __restrict__ gamma,
    const double* __restrict__ diag_B0,
    double* __restrict__ dP_out,
    double* __restrict__ duw_out,
    double* __restrict__ diag_G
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
        u += d6_x(Kx + off, ix, iy, iz, N, NN, inv60h)
           + d6_y(Ky + off, ix, iy, iz, N, NN, inv60h)
           + d6_z(Kz + off, ix, iy, iz, N, NN, inv60h);
        dp_u[a] = u;
        num += c * u + V[off + idx] * P[off + idx];
    }
    if (phi2 < 1e-30) phi2 = 1e-30;
    double lam = num / phi2;
    for (int a = 0; a < 4; ++a) dP_out[a*S + idx] = dp_u[a] - lam * ph[a];

    const double* Bwx = Bw;
    const double* Bwy = Bw + S;
    const double* Bwz = Bw + 2*S;
    double mv2 = m_v * m_v;
    double gam_v = has_sponge ? gamma[idx] : 0.0;
    double Ewx = has_sponge ? Ew_in[idx] : 0.0;
    double Ewy = has_sponge ? Ew_in[S + idx] : 0.0;
    double Ewz = has_sponge ? Ew_in[2*S + idx] : 0.0;
    duw_out[idx]       = -(d6_y(Bwz, ix, iy, iz, N, NN, inv60h) - d6_z(Bwy, ix, iy, iz, N, NN, inv60h)) - mv2*w[idx]       + g_w*Bvec[idx]       - d6_x(dw0, ix, iy, iz, N, NN, inv60h) + gam_v*Ewx;
    duw_out[S + idx]   = -(d6_z(Bwx, ix, iy, iz, N, NN, inv60h) - d6_x(Bwz, ix, iy, iz, N, NN, inv60h)) - mv2*w[S + idx]   + g_w*Bvec[S + idx]   - d6_y(dw0, ix, iy, iz, N, NN, inv60h) + gam_v*Ewy;
    duw_out[2*S + idx] = -(d6_x(Bwy, ix, iy, iz, N, NN, inv60h) - d6_y(Bwx, ix, iy, iz, N, NN, inv60h)) - mv2*w[2*S + idx] + g_w*Bvec[2*S + idx] - d6_z(dw0, ix, iy, iz, N, NN, inv60h) + gam_v*Ewz;

    if (do_diag) {
        double divE = d6_x(Ew_in, ix, iy, iz, N, NN, inv60h)
                    + d6_y(Ew_in + S, ix, iy, iz, N, NN, inv60h)
                    + d6_z(Ew_in + 2*S, ix, iy, iz, N, NN, inv60h);
        diag_G[idx] = divE + mv2*w0[idx] - g_w * diag_B0[idx];
    }
}
extern "C" __global__ void g6_iim_mid_axpy(
    int n_tot, double hdt,
    const double* __restrict__ y,
    const double* __restrict__ k,
    double* __restrict__ ymid
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_tot) return;
    ymid[idx] = y[idx] + hdt * k[idx];
}

extern "C" __global__ void g6_iim_finish_scalar(
    int n_tot, double dt,
    double* __restrict__ y,
    const double* __restrict__ k
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_tot) return;
    y[idx] += dt * k[idx];
}

extern "C" __global__ void g6_iim_finish_s3(
    int S, double dt,
    double* __restrict__ Phi,
    double* __restrict__ P,
    const double* __restrict__ kP,
    const double* __restrict__ kdP,
    double* __restrict__ err_norm,
    double* __restrict__ err_tang
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= S) return;
    double ph[4], pv[4];
    double n2 = 0.0;
    for (int a = 0; a < 4; ++a) {
        int off = a * S + idx;
        ph[a] = Phi[off] + dt * kP[off];
        pv[a] = P[off] + dt * kdP[off];
        n2 += ph[a] * ph[a];
    }
    double nrm = sqrt(n2);
    err_norm[idx] = fabs(nrm - 1.0);
    double inv_n = 1.0 / nrm;
    double tang = 0.0;
    for (int a = 0; a < 4; ++a) {
        ph[a] *= inv_n;
        tang += ph[a] * pv[a];
    }
    err_tang[idx] = fabs(tang);
    for (int a = 0; a < 4; ++a) {
        int off = a * S + idx;
        Phi[off] = ph[a];
        P[off] = pv[a] - tang * ph[a];
    }
}
"""

_CUDA_D6_ROT_MOD = None


def _get_cuda_d6_rot_kernels():
    global _CUDA_D6_ROT_MOD
    if _CUDA_D6_ROT_MOD is None:
        _CUDA_D6_ROT_MOD = cp.RawModule(code=_CUDA_D6_ROT_SRC)
    return (
        _CUDA_D6_ROT_MOD.get_function("g6_rot_d6_pass1"),
        _CUDA_D6_ROT_MOD.get_function("g6_rot_d6_pass2"),
        _CUDA_D6_ROT_MOD.get_function("g6_iim_mid_axpy"),
        _CUDA_D6_ROT_MOD.get_function("g6_iim_finish_scalar"),
        _CUDA_D6_ROT_MOD.get_function("g6_iim_finish_s3"),
    )


class IIMRotCudaWorkspace:
    def __init__(self, N: int):
        self.N = int(N)
        self.S = self.N ** 3
        self.k1, self.k2, self.k_mid, self.k_fin_sc, self.k_fin_s3 = _get_cuda_d6_rot_kernels()
        self.dP_part = cp.empty((4, N, N, N), dtype=cp.float64)
        self.Kx = cp.empty((4, N, N, N), dtype=cp.float64)
        self.Ky = cp.empty((4, N, N, N), dtype=cp.float64)
        self.Kz = cp.empty((4, N, N, N), dtype=cp.float64)
        self.Bw = cp.empty((3, N, N, N), dtype=cp.float64)
        self.Bvec = cp.empty((3, N, N, N), dtype=cp.float64)
        self.Ew_tmp = cp.empty((3, N, N, N), dtype=cp.float64)
        self.eta = cp.empty((N, N, N), dtype=cp.float64)
        self.pabs = cp.empty((N, N, N), dtype=cp.float64)
        self.diag_H = cp.empty((N, N, N), dtype=cp.float64)
        self.diag_B0 = cp.empty((N, N, N), dtype=cp.float64)
        self.diag_G = cp.empty((N, N, N), dtype=cp.float64)
        self.err_norm = cp.empty((N, N, N), dtype=cp.float64)
        self.err_tang = cp.empty((N, N, N), dtype=cp.float64)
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

    def eval_rhs(self, Phi, P, w0, w, uw, gamma, h: float, has_sponge: bool, do_diag: bool, grid: dict[str, Any] | None = None):
        Phi = cp.ascontiguousarray(Phi)
        P = cp.ascontiguousarray(P)
        w0 = cp.ascontiguousarray(w0)
        w = cp.ascontiguousarray(w)
        uw = cp.ascontiguousarray(uw)
        gamma = cp.ascontiguousarray(gamma)
        threads = 256
        blocks = (self.S + threads - 1) // threads
        self.k1(
            (blocks,), (threads,),
            (
                self.N, float(h), float(M_PI), float(M_V), float(K4_P282), float(GW_P282),
                int(has_sponge), int(do_diag),
                Phi, P, w0, w, uw, gamma,
                self.kP, self.dP_part, self.Kx, self.Ky, self.Kz,
                self.Bw, self.Bvec, self.kw0, self.kw, self.Ew_tmp, self.eta, self.pabs,
                self.diag_H, self.diag_B0,
            ),
        )
        self.k2(
            (blocks,), (threads,),
            (
                self.N, float(h), float(M_V), float(K4_P282), float(GW_P282),
                int(has_sponge), int(do_diag),
                Phi, P, self.kP, self.dP_part, self.Kx, self.Ky, self.Kz,
                w0, w, self.Bw, self.Bvec, self.kw0, self.Ew_tmp, gamma, self.diag_B0,
                self.kdP, self.kuw, self.diag_G,
            ),
        )
        dV = h**3
        eta_max = float(cp.max(self.eta))
        p_abs = float(cp.sum(self.pabs) * dV) if has_sponge else 0.0
        sdiag = None
        if do_diag:
            H_val = float(cp.sum(self.diag_H) * dV)
            g_l2 = math.sqrt(max(float(cp.sum(self.diag_G * self.diag_G) * dV), 0.0))
            h_def = compute_h_defect6_rfft(cp, self.diag_G, grid) if grid is not None else 0.0
            sdiag = (H_val, g_l2, h_def)
        return p_abs, eta_max, sdiag

    def step(self, Phi, P, w0, w, uw, gamma, h: float, dt: float, has_sponge: bool, grid: dict[str, Any], n_iter: int = 4):
        p_mid, m_max, sdiag = self.eval_rhs(Phi, P, w0, w, uw, gamma, h, has_sponge, True, grid)
        hdt = 0.5 * dt
        threads = 256
        for _ in range(n_iter):
            for y, k, ym, mult in (
                (Phi, self.kP, self.m_Phi, 4), (P, self.kdP, self.m_P, 4),
                (w0, self.kw0, self.m_w0, 1), (w, self.kw, self.m_w, 3), (uw, self.kuw, self.m_uw, 3),
            ):
                nt = mult * self.S
                self.k_mid(((nt + threads - 1) // threads,), (threads,), (nt, hdt, y, k, ym))
            p_mid, m_cur, _ = self.eval_rhs(self.m_Phi, self.m_P, self.m_w0, self.m_w, self.m_uw, gamma, h, has_sponge, False)
            if m_cur > m_max:
                m_max = m_cur

        self.k_fin_s3(((self.S + threads - 1) // threads,), (threads,), (self.S, dt, Phi, P, self.kP, self.kdP, self.err_norm, self.err_tang))
        for y, k, mult in ((w0, self.kw0, 1), (w, self.kw, 3), (uw, self.kuw, 3)):
            nt = mult * self.S
            self.k_fin_sc(((nt + threads - 1) // threads,), (threads,), (nt, dt, y, k))
        dE_abs = dt * p_mid
        pre_norm = float(cp.max(self.err_norm))
        pre_tang = float(cp.max(self.err_tang))
        return Phi, P, w0, w, uw, dE_abs, pre_norm, pre_tang, m_max, sdiag


# =============================================================================
# 3. 3D Initialization, Degree, Snapshot, Self-Audit & G6 Runner
# =============================================================================

def init_g6_rot_3d(xp, ev: G6ProfileEvaluator, grid: dict[str, Any], gamma_max: float, delta_shear: float, tor_sign: float):
    N, L, h = grid["N"], grid["L"], grid["h"]
    c1 = -0.5 * L + (np.arange(N, dtype=np.float64) + 0.5) * h
    X, Y, Z = np.meshgrid(c1, c1, c1, indexing="ij")
    R = np.sqrt(X * X + Y * Y + Z * Z)
    r_in, r_out = 0.75 * 0.5 * L, 0.5 * L
    gamma_np = gamma_max * (np.clip((R - r_in) / (r_out - r_in), 0.0, 1.0) ** 2) if gamma_max > 0.0 else np.zeros_like(R)

    ex, ey = math.exp(+delta_shear), math.exp(-delta_shear)
    sig_s = np.ones((N, N, N), dtype=np.float64)
    px_s = np.zeros((N, N, N), dtype=np.float64)
    py_s = np.zeros((N, N, N), dtype=np.float64)
    pz_s = np.zeros((N, N, N), dtype=np.float64)
    for ix in (-1, 0, 1):
        Xs = ex * (X - ix * L)
        for iy in (-1, 0, 1):
            Ys = ey * (Y - iy * L)
            for iz in (-1, 0, 1):
                Zs = Z - iz * L
                si, pxi, pyi, pzi = ev.eval_cartesian(Xs, Ys, Zs)
                sig_s += (si - 1.0)
                px_s += pxi
                py_s += pyi
                pz_s += pzi

    Phi_np = np.stack([sig_s, px_s, py_s, pz_s], axis=0)
    Phi_np /= np.sqrt(np.sum(Phi_np * Phi_np, axis=0, keepdims=True))
    V_np = ev.Omega * np.stack([np.zeros_like(sig_s), Phi_np[2], -Phi_np[1], np.zeros_like(sig_s)], axis=0)

    Phi, V, gamma = xp.asarray(Phi_np), xp.asarray(V_np), xp.asarray(gamma_np)
    Px, Py, Pz = grad6_vec(xp, Phi, h)
    trG = xp.sum(Px * Px, axis=0) + xp.sum(Py * Py, axis=0) + xp.sum(Pz * Pz, axis=0)
    P_raw = (1.0 + K4_P282 * trG)[None] * V - K4_P282 * (
        xp.sum(Px * V, axis=0)[None] * Px + xp.sum(Py * V, axis=0)[None] * Py + xp.sum(Pz * V, axis=0)[None] * Pz
    )
    P = proj_tan(xp, Phi, P_raw)

    c_inv = 1.0 / TWO_PI2
    B0 = -c_inv * xp.sum(Phi * cross4(xp, Px, Py, Pz), axis=0)
    w0 = apply_G6_scalar(xp, GW_P282 * B0, grid)
    uw = xp.zeros((3, N, N, N), dtype=xp.float64)

    cyz, czx, cxy = cross4(xp, Phi, Py, Pz), cross4(xp, Phi, Pz, Px), cross4(xp, Phi, Px, Py)
    B_vec = xp.stack((
        -c_inv * xp.sum(V * cyz, axis=0),
        -c_inv * xp.sum(V * czx, axis=0),
        -c_inv * xp.sum(V * cxy, axis=0),
    ), axis=0)
    w = tor_sign * apply_proca6_vec_inv(xp, GW_P282 * B_vec, grid)
    return Phi, P, w0, w, uw, gamma


def _zero_in_hull(verts_4x4: np.ndarray) -> bool:
    A_eq = np.vstack([verts_4x4, np.ones((1, 4))])
    res = linprog(np.zeros(4), A_eq=A_eq, b_eq=np.array([0.0, 0.0, 0.0, 0.0, 1.0]), bounds=(0.0, 1.0), method="highs")
    return bool(res.success)


def degree_cert_g6(Phi_arr) -> tuple[list[int], int]:
    on_gpu = HAS_CUPY and isinstance(Phi_arr, cp.ndarray)
    xp_l = cp if on_gpu else np
    N = int(Phi_arr.shape[1])
    p0 = Phi_arr[0]

    def _gather(idx_xp):
        if len(idx_xp) == 0:
            return None
        i0, i1, i2 = idx_xp[:, 0], idx_xp[:, 1], idx_xp[:, 2]
        corners = xp_l.empty((len(idx_xp), 8, 4), dtype=xp_l.float64)
        for c in range(8):
            di, dj, dk = c & 1, (c >> 1) & 1, c >> 2
            corners[:, c, :] = Phi_arr[:, (i0 + di) % N, (i1 + dj) % N, (i2 + dk) % N].T
        return to_numpy(corners)

    non_triv = xp_l.zeros((N, N, N), dtype=bool)
    for b_idx in range(8):
        di, dj, dk = b_idx & 1, (b_idx >> 1) & 1, b_idx >> 2
        non_triv |= (xp_l.roll(xp_l.roll(xp_l.roll(p0, -di, axis=0), -dj, axis=1), -dk, axis=2) <= 0.25)
    corners_nv = _gather(xp_l.argwhere(non_triv))
    ambig = 0
    if corners_nv is not None:
        for t in range(6):
            A = np.transpose(corners_nv[:, TETRA[t], :], (0, 2, 1))
            dots = np.einsum("na,nam->nm", np.sum(A, axis=2), A)
            for bi in np.argwhere(np.min(dots, axis=1) <= 0.0)[:, 0]:
                if _zero_in_hull(A[bi]):
                    ambig += 1

    degs = []
    for q in DEGREE_TARGETS:
        q0_cut = max(float(q[0]), 0.0)
        cand = xp_l.zeros((N, N, N), dtype=bool)
        for b_idx in range(8):
            di, dj, dk = b_idx & 1, (b_idx >> 1) & 1, b_idx >> 2
            cand |= (xp_l.roll(xp_l.roll(xp_l.roll(p0, -di, axis=0), -dj, axis=1), -dk, axis=2) <= q0_cut + 1e-12)
        corners_c = _gather(xp_l.argwhere(cand))
        tot = 0
        if corners_c is not None:
            for t in range(6):
                A = np.transpose(corners_c[:, TETRA[t], :], (0, 2, 1))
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


def eval_g6_snapshot(
    xp, t: float, Phi, P, w0, w, uw, Phi0, E_abs: float, Omega_ref: float,
    grid: dict[str, Any], pre_norm_int: float, pre_tang_int: float,
    H0: float | None, src0_norm: float | None,
) -> tuple[dict[str, Any], float]:
    h, dV = grid["h"], grid["dV"]
    Px, Py, Pz = grad6_vec(xp, Phi, h)
    V, _, Gxx, Gyy, Gzz, Gxy, Gxz, Gyz = cholesky4x4_solve_M_tangent(xp, Phi, Px, Py, Pz, P, K4_P282)
    eta_now = compute_eta6_cholesky(xp, Phi, V, Px, Py, Pz, K4_P282)

    c_inv = 1.0 / TWO_PI2
    B0 = -c_inv * xp.sum(Phi * cross4(xp, Px, Py, Pz), axis=0)
    lapP = lap6_vec(xp, Phi, h)
    Ew = -uw - grad6_scalar(xp, w0, h)
    Bw = curl6(xp, w, h)

    e_kin = 0.5 * xp.sum(P * V, axis=0)
    e_grad = -0.5 * xp.sum(Phi * lapP, axis=0)
    e_mass = MPI2 * (1.0 - Phi[0])
    e_4 = 0.5 * K4_P282 * ((Gxx * Gyy - Gxy * Gxy) + (Gxx * Gzz - Gxz * Gxz) + (Gyy * Gzz - Gyz * Gyz))
    e_vec = 0.5 * (
        xp.sum(Ew * Ew, axis=0) + xp.sum(Bw * Bw, axis=0) + MV2 * (w0 * w0 + xp.sum(w * w, axis=0))
    )
    H_tot = float(xp.sum(e_kin + e_grad + e_mass + e_4 + e_vec) * dV)
    H0_eff = H_tot if H0 is None else H0

    TPhi = xp.stack((xp.zeros_like(Phi[0]), Phi[2], -Phi[1], xp.zeros_like(Phi[0])), axis=0)
    Q_pi_e4 = float(xp.sum(P * TPhi) * dV)
    cyz, czx, cxy = cross4(xp, Phi, Py, Pz), cross4(xp, Phi, Pz, Px), cross4(xp, Phi, Px, Py)
    j_iso = xp.stack((
        -c_inv * xp.sum(TPhi * cyz, axis=0),
        -c_inv * xp.sum(TPhi * czx, axis=0),
        -c_inv * xp.sum(TPhi * cxy, axis=0),
    ), axis=0)
    Q_tor = float(GW_P282 * xp.sum(w * j_iso) * dV)
    Q_tot = Q_pi_e4 + Q_tor
    R_routh = H_tot - Omega_ref * Q_tot
    B_tot = float(xp.sum(B0) * dV)

    C_re = float(xp.sum(Phi0[1] * Phi[1] + Phi0[2] * Phi[2]) * dV)
    C_im = float(xp.sum(Phi0[1] * Phi[2] - Phi0[2] * Phi[1]) * dV)
    phase = math.atan2(C_im, C_re)

    cp_v, sp_v = math.cos(phase), math.sin(phase)
    d0 = Phi[0] - Phi0[0]
    d1 = Phi[1] - (cp_v * Phi0[1] - sp_v * Phi0[2])
    d2 = Phi[2] - (sp_v * Phi0[1] + cp_v * Phi0[2])
    d3 = Phi[3] - Phi0[3]
    shape_l2 = math.sqrt(max(float(xp.sum(d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3) * dV), 0.0))

    pi_p2 = Phi[1] * Phi[1] + Phi[2] * Phi[2]
    p2_tot = float(xp.sum(pi_p2) * dV)
    m2_quad_norm = math.hypot(
        float(xp.sum(pi_p2 * grid["c2phi"]) * dV), float(xp.sum(pi_p2 * grid["s2phi"]) * dV)
    ) / max(p2_tot, 1e-12)

    G_res = div6(xp, Ew, h) + MV2 * w0 - GW_P282 * B0
    g_l2 = math.sqrt(max(float(xp.sum(G_res * G_res) * dV), 0.0))
    src_cur = math.sqrt(max(float(xp.sum((GW_P282 * B0) ** 2) * dV), 0.0))
    src0 = src_cur if src0_norm is None else src0_norm
    gauss_abs_rel0 = g_l2 / max(src0, 1e-30)
    H_defect_frac = compute_h_defect6_rfft(xp, G_res, grid) / max(H0_eff, 1e-30)

    degs, ambig = degree_cert_g6(Phi)
    row = {
        "t": round(float(t), 8),
        "H_tot": float(H_tot),
        "E_abs": float(E_abs),
        "Q_pi_e4": float(Q_pi_e4),
        "Q_tor": float(Q_tor),
        "Q_tot": float(Q_tot),
        "R_routh": float(R_routh),
        "B_tot": float(B_tot),
        "deg": degs,
        "deg_ambiguous_count": int(ambig),
        "C_re": float(C_re),
        "C_im": float(C_im),
        "phase": float(phase),
        "phase_unwrapped": float(phase),
        "phase_err": 0.0,
        "shape_l2": float(shape_l2),
        "m2_quad_norm": float(m2_quad_norm),
        "gauss_abs_rel0": float(gauss_abs_rel0),
        "H_defect_frac": float(H_defect_frac),
        "eta_max": float(eta_now),
        "pre_norm_max": float(pre_norm_int),
        "pre_tang_max": float(pre_tang_int),
    }
    return row, src0


def run_g6_self_audit(xp, n_iter: int = G6_N_ITER) -> dict[str, Any]:
    """Verify G6 D6/Cholesky/Proca-2 semidiscrete dH/dt, Cholesky-vs-KKT, finite-pass IIM reversibility & CUDA parity."""
    issues: list[str] = []
    N24, L24 = 24, 3.6
    g24 = make_grid6(xp, N24, L24)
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
    V_in = proj_tan(xp, Phi, xp.stack((
        0.12 * xp.sin(k * (X - Y) + 0.2),
        0.18 * xp.cos(k * Z - 0.4) * xp.sin(k * X + 0.1),
        -0.15 * xp.sin(k * Y + 0.6) * xp.cos(k * Z),
        0.14 * xp.cos(k * (X + Z) - 0.3),
    ), axis=0))
    Px, Py, Pz = grad6_vec(xp, Phi, h24)
    trG = xp.sum(Px * Px, axis=0) + xp.sum(Py * Py, axis=0) + xp.sum(Pz * Pz, axis=0)
    P = proj_tan(xp, Phi, (1.0 + K4_P282 * trG)[None] * V_in - K4_P282 * (
        xp.sum(Px * V_in, axis=0)[None] * Px + xp.sum(Py * V_in, axis=0)[None] * Py + xp.sum(Pz * V_in, axis=0)[None] * Pz
    ))
    w = xp.stack((0.08 * xp.sin(k * Y), -0.07 * xp.cos(k * X), 0.09 * xp.sin(k * Z)), axis=0)
    uw = xp.stack((0.04 * xp.cos(k * Z), -0.03 * xp.sin(k * X), 0.05 * xp.cos(k * Y)), axis=0)
    B0 = -(1.0 / TWO_PI2) * xp.sum(Phi * cross4(xp, Px, Py, Pz), axis=0)
    w0 = apply_G6_scalar(xp, GW_P282 * B0 + div6(xp, uw, h24), g24)
    gam0 = xp.zeros((N24, N24, N24), dtype=xp.float64)

    # Direct 4x4 Cholesky M_T^-1 vs dense 5x5 KKT solve check on sampled sites
    V_ch, *_ = cholesky4x4_solve_M_tangent(xp, Phi, Px, Py, Pz, P, K4_P282)
    Phi_np = to_numpy(Phi)
    Px_np, Py_np, Pz_np = to_numpy(Px), to_numpy(Py), to_numpy(Pz)
    P_np, V_ch_np = to_numpy(P), to_numpy(V_ch)
    chol_vs_kkt_err = 0.0
    for ii in range(0, N24, 6):
        for jj in range(0, N24, 6):
            for kk in range(0, N24, 6):
                ph_s = Phi_np[:, ii, jj, kk]
                px_s, py_s, pz_s = Px_np[:, ii, jj, kk], Py_np[:, ii, jj, kk], Pz_np[:, ii, jj, kk]
                p_s = P_np[:, ii, jj, kk]
                tr_s = float(np.dot(px_s, px_s) + np.dot(py_s, py_s) + np.dot(pz_s, pz_s))
                M_s = (1.0 + K4_P282 * tr_s) * np.eye(4) - K4_P282 * (
                    np.outer(px_s, px_s) + np.outer(py_s, py_s) + np.outer(pz_s, pz_s)
                )
                KKT = np.zeros((5, 5), dtype=np.float64)
                KKT[:4, :4] = M_s
                KKT[:4, 4] = ph_s
                KKT[4, :4] = ph_s
                sol_kkt = np.linalg.solve(KKT, np.concatenate([p_s, [0.0]]))[:4]
                chol_vs_kkt_err = max(chol_vs_kkt_err, float(np.max(np.abs(V_ch_np[:, ii, jj, kk] - sol_kkt))))
    if chol_vs_kkt_err >= 1e-12:
        issues.append(f"cholesky_vs_kkt_err={chol_vs_kkt_err:.2e}")

    V_r, dP_r, dw0_r, dw_r, duw_r, _, _, sdiag = compute_rhs_proca2_d6(
        xp, Phi, P, w0, w, uw, gam0, h24, compute_step_diag=True, grid=g24
    )
    H_val = sdiag[0]
    Vx, Vy, Vz = grad6_vec(xp, V_r, h24)
    V2 = xp.sum(V_r * V_r, axis=0)
    Gxx, Gyy, Gzz = xp.sum(Px * Px, axis=0), xp.sum(Py * Py, axis=0), xp.sum(Pz * Pz, axis=0)
    Gxy, Gxz, Gyz = xp.sum(Px * Py, axis=0), xp.sum(Px * Pz, axis=0), xp.sum(Py * Pz, axis=0)
    dH_kin = float(xp.sum(V_r * dP_r) * dV24) - K4_P282 * float(
        xp.sum(
            V2 * (xp.sum(Px * Vx, axis=0) + xp.sum(Py * Vy, axis=0) + xp.sum(Pz * Vz, axis=0))
            - xp.sum(V_r * Px, axis=0) * xp.sum(V_r * Vx, axis=0)
            - xp.sum(V_r * Py, axis=0) * xp.sum(V_r * Vy, axis=0)
            - xp.sum(V_r * Pz, axis=0) * xp.sum(V_r * Vz, axis=0)
        ) * dV24
    )
    dH_2 = float(-xp.sum(V_r * lap6_vec(xp, Phi, h24)) * dV24)
    dH_0 = float(-MPI2 * xp.sum(V_r[0]) * dV24)
    dH_4 = K4_P282 * float(
        xp.sum(
            ((trG - Gxx)[None] * Px - Gxy[None] * Py - Gxz[None] * Pz) * Vx
            + ((trG - Gyy)[None] * Py - Gxy[None] * Px - Gyz[None] * Pz) * Vy
            + ((trG - Gzz)[None] * Pz - Gxz[None] * Px - Gyz[None] * Py) * Vz
        ) * dV24
    )
    Ew = -uw - grad6_scalar(xp, w0, h24)
    dEw = -duw_r - grad6_scalar(xp, dw0_r, h24)
    Bw, dBw = curl6(xp, w, h24), curl6(xp, dw_r, h24)
    dH_w = float(xp.sum(xp.sum(Ew * dEw, axis=0) + xp.sum(Bw * dBw, axis=0) + MV2 * (w0 * dw0_r + xp.sum(w * dw_r, axis=0))) * dV24)
    dH_dt_rel = abs(dH_kin + dH_2 + dH_0 + dH_4 + dH_w) / max(abs(H_val), 1e-30)
    if dH_dt_rel >= 1e-11:
        issues.append(f"g6_semidiscrete_dH_dt_rel={dH_dt_rel:.2e}")

    # Finite-pass (exact production DT_G6 and n_iter) unprojected IIM reversibility diagnostic
    Ph1, P1, w01, w1, uw1, _, pn_f, pt_f, _, _ = iim_step_d6(
        xp, Phi, P, w0, w, uw, gam0, h24, DT_G6, n_iter=n_iter, project=False, compute_step_diag=False
    )
    Ph2, P2, w02, w2, uw2, *_ = iim_step_d6(
        xp, Ph1, P1, w01, w1, uw1, gam0, h24, -DT_G6, n_iter=n_iter, project=False, compute_step_diag=False
    )
    rev_err = max(
        float(xp.max(xp.abs(Ph2 - Phi))),
        float(xp.max(xp.abs(P2 - P))),
        float(xp.max(xp.abs(w02 - w0))),
        float(xp.max(xp.abs(w2 - w))),
        float(xp.max(xp.abs(uw2 - uw))),
    )
    if rev_err >= 1e-7:
        issues.append(f"g6_iim_reversibility={rev_err:.2e}")
    if pn_f >= 1e-7 or pt_f >= 1e-7:
        issues.append(f"g6_iim_step_manifold_defect(pn={pn_f:.2e},pt={pt_f:.2e})")

    # CUDA vs Python RHS parity (with non-zero sponge); emits null (NEVER 0.0!) on NumPy fallback
    cu_err: float | None = None
    if HAS_CUPY and xp is cp:
        gam_s = 0.5 * (1.0 + cp.cos(k * X))
        Vp, dPp, dw0p, dwp, duwp, pabsp, etap, sdiagp = compute_rhs_proca2_d6(
            cp, Phi, P, w0, w, uw, gam_s, h24, compute_step_diag=True, grid=g24
        )
        ws24 = IIMRotCudaWorkspace(N24)
        pabsc, etac, sdiagc = ws24.eval_rhs(Phi, P, w0, w, uw, gam_s, h24, True, True, g24)
        cu_err = max(
            float(cp.max(cp.abs(ws24.kP - Vp))),
            float(cp.max(cp.abs(ws24.kdP - dPp))),
            float(cp.max(cp.abs(ws24.kw0 - dw0p))),
            float(cp.max(cp.abs(ws24.kw - dwp))),
            float(cp.max(cp.abs(ws24.kuw - duwp))),
            abs(pabsc - pabsp) / max(abs(pabsp), 1.0),
            abs(etac - etap),
            abs(sdiagc[0] - sdiagp[0]) / max(abs(sdiagp[0]), 1.0),
            abs(sdiagc[1] - sdiagp[1]) / max(abs(sdiagp[1]), 1.0),
            abs(sdiagc[2] - sdiagp[2]) / max(abs(sdiagp[2]), 1e-12),
        )
        del ws24
        if cu_err >= 1e-13:
            issues.append(f"cuda_vs_python_rhs_rel_err={cu_err:.2e}")

    free_gpu_pool()
    return {
        "equation_to_code_fidelity": len(issues) == 0,
        "issues": issues,
        "iim_n_iter": int(n_iter),
        "iim_dt": float(DT_G6),
        "cholesky_vs_kkt_err": float(chol_vs_kkt_err),
        "g6_semidiscrete_dH_dt_rel": float(dH_dt_rel),
        "g6_iim_reversibility_err": float(rev_err),
        "iim_step_pre_norm": float(pn_f),
        "iim_step_pre_tang": float(pt_f),
        "cuda_checked": bool(cu_err is not None),
        "cuda_vs_python_rhs_rel_err": (float(cu_err) if cu_err is not None else None),
    }


def run_g6_stage_2d(omega_ratio: float, allow_registered_runs: bool) -> tuple[dict[str, Any], G6ProfileEvaluator]:
    omega_target = omega_ratio * M_PI
    enforce_heldout_interlock(omega_target, allow_registered_runs)
    t0 = time.perf_counter()

    spec = SpectralAxialP282(K_rad=34, degree=4, radius=11.0, nr_gl=110, nang=26, vector_l=8, K_vec=44, a_map=0.08)
    _, info0 = spec.solve(0.0)
    R_rigid = float(info0["V"] - 0.5 * (omega_target**2) * info0["Lambda"])
    x_t, info_t = spec.solve(omega_target)
    print(
        f"[G6 2D] Omega/m_pi={omega_ratio:.2f} | E={info_t['E']:.6f} J={info_t['J']:.6f} "
        f"Lam={info_t['Lambda']:.6f} B={info_t['B']:.10f} pgrad={info_t['preconditioned_gradient_norm']:.2e}",
        flush=True,
    )

    spec_f = SpectralAxialP282(K_rad=42, degree=6, radius=16.0, nr_gl=130, nang=30, vector_l=10, K_vec=52, a_map=0.06)
    _, info_f = spec_f.solve(omega_target)
    dE_rel = abs(info_f["E"] - info_t["E"]) / abs(info_f["E"])
    dJ_rel = abs(info_f["J"] - info_t["J"]) / abs(info_f["J"])
    print(f"[G6 2D FINE] R=16.0: E={info_f['E']:.6f} (dE_rel={dE_rel:.2e}), J={info_f['J']:.6f} (dJ_rel={dJ_rel:.2e})", flush=True)

    dh = spec.compute_hessian_audit(x_t, omega_target)
    print(
        f"[G6 2D HESS] ang_rms_F={dh['ang_rms_F_frac']*100:.2f}% | "
        f"H_R_min={dh['hess_R_min']:.5f}, H_J_min={dh['hess_J_min']:.5f}, wrong_schur={dh['hess_wrong_schur_min']:.3f}",
        flush=True,
    )
    ev = G6ProfileEvaluator(spec.export_profile_dict(x_t, omega_target))
    bvp_audit = {
        "Omega_ref": float(omega_target),
        "Omega_over_mpi": float(omega_ratio),
        "B_2d": float(info_t["B"]),
        "grad_norm": float(info_t["preconditioned_gradient_norm"]),
        "E": float(info_t["E"]),
        "J": float(info_t["J"]),
        "Lambda": float(info_t["Lambda"]),
        "Lambda_pi_e4": float(info_t["Lambda_pi_e4"]),
        "Lambda_tor": float(info_t["Lambda_tor"]),
        "E_static": float(info0["V"]),
        "Lambda_static": float(info0["Lambda"]),
        "R_omega": float(info_t["Routhian"]),
        "R_omega_rigid": float(R_rigid),
        "ang_rms_F_frac": float(dh["ang_rms_F_frac"]),
        "hess_R_min": float(dh["hess_R_min"]),
        "hess_J_min": float(dh["hess_J_min"]),
        "hess_wrong_schur_min": float(dh["hess_wrong_schur_min"]),
        "retained_modes": int(dh["retained_modes"]),
        "total_modes": int(dh["total_modes"]),
        "larger_reg_dE_rel": float(dE_rel),
        "larger_reg_dJ_rel": float(dJ_rel),
        "fine_E": float(info_f["E"]),
        "fine_J": float(info_f["J"]),
        "fine_B": float(info_f["B"]),
        "cheb_radial_max_res": float(spec.ref["max_res"]),
        "wall_s": float(time.perf_counter() - t0),
    }
    return bvp_audit, ev


def run_single_g6_arm(
    xp, ev: G6ProfileEvaluator, label: str, N: int, L: float, T: float,
    gamma_max: float, delta_shear: float, tor_sign: float,
    n_iter: int = G6_N_ITER, allow_registered_runs: bool = False,
    launch_utc: str | None = None, attempt_id: str | None = None,
) -> dict[str, Any]:
    omega_ref = ev.Omega
    enforce_heldout_interlock(omega_ref, allow_registered_runs)
    t0 = time.perf_counter()
    if launch_utc is None:
        launch_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    if attempt_id is None:
        attempt_id = str(uuid.uuid4())

    grid = make_grid6(xp, N, L)
    h = grid["h"]
    n_rec = int(round(T / DT_REC))
    n_sub = int(round(DT_REC / DT_G6))
    dt = DT_REC / n_sub
    assert abs(dt - DT_G6) < 1e-12

    Phi, P, w0, w, uw, gamma = init_g6_rot_3d(xp, ev, grid, gamma_max, delta_shear, tor_sign)
    Phi0 = Phi.copy()
    A0 = float(xp.sum(Phi0[1] * Phi0[1] + Phi0[2] * Phi0[2]) * grid["dV"])

    s0, src0_norm = eval_g6_snapshot(xp, 0.0, Phi, P, w0, w, uw, Phi0, 0.0, omega_ref, grid, 0.0, 0.0, None, None)
    H0, Q0, B0 = s0["H_tot"], s0["Q_tot"], s0["B_tot"]
    s0["phase_unwrapped"] = s0["phase"]
    s0["phase_err"] = s0["phase"]
    series = [s0]

    E_abs = 0.0
    ph_prev = s0["phase"]
    ph_unw = ph_prev

    max_eta_step = s0["eta_max"]
    max_pn_step = max_pt_step = max_ledg_step = 0.0
    max_g0_step = s0["gauss_abs_rel0"]
    max_hdef_step = s0["H_defect_frac"]
    nonfinite_at = None

    has_sponge = gamma_max > 0.0
    ws = IIMRotCudaWorkspace(N) if (HAS_CUPY and xp is cp) else None

    for rec_idx in range(1, n_rec + 1):
        int_pn = int_pt = 0.0
        t_rec_start = (rec_idx - 1) * DT_REC
        for sub_idx in range(n_sub):
            t_step_start = t_rec_start + sub_idx * dt
            E_abs_start = E_abs
            if ws is not None:
                Phi, P, w0, w, uw, dE_abs, pn, pt, sk_eta, sdiag = ws.step(
                    Phi, P, w0, w, uw, gamma, h, dt, has_sponge, grid, n_iter=n_iter
                )
            else:
                Phi, P, w0, w, uw, dE_abs, pn, pt, sk_eta, sdiag = iim_step_d6(
                    xp, Phi, P, w0, w, uw, gamma, h, dt, n_iter=n_iter, project=True, compute_step_diag=True, grid=grid
                )
            if not (math.isfinite(dE_abs) and math.isfinite(pn) and math.isfinite(pt) and math.isfinite(sk_eta)):
                nonfinite_at = round(t_step_start, 6)
                break
            E_abs += dE_abs
            max_eta_step = max(max_eta_step, sk_eta)
            max_pn_step = max(max_pn_step, pn)
            max_pt_step = max(max_pt_step, pt)
            int_pn = max(int_pn, pn)
            int_pt = max(int_pt, pt)
            if sdiag is not None:
                H_s, g_l2_s, hdef_s = sdiag
                if not (math.isfinite(H_s) and math.isfinite(g_l2_s) and math.isfinite(hdef_s)):
                    nonfinite_at = round(t_step_start, 6)
                    break
                max_ledg_step = max(max_ledg_step, abs(H_s + E_abs_start - H0) / H0)
                max_g0_step = max(max_g0_step, g_l2_s / max(src0_norm, 1e-30))
                max_hdef_step = max(max_hdef_step, hdef_s / H0)
        if nonfinite_at is not None:
            break

        t_cur = round(rec_idx * DT_REC, 8)
        row, _ = eval_g6_snapshot(
            xp, t_cur, Phi, P, w0, w, uw, Phi0, E_abs, omega_ref, grid, int_pn, int_pt, H0, src0_norm
        )
        if any(isinstance(v, float) and not math.isfinite(v) for v in row.values()):
            nonfinite_at = t_cur
            break
        dph = row["phase"] - ph_prev
        while dph > math.pi:
            dph -= 2.0 * math.pi
        while dph <= -math.pi:
            dph += 2.0 * math.pi
        ph_unw += dph
        ph_prev = row["phase"]
        row["phase_unwrapped"] = float(ph_unw)
        row["phase_err"] = float(ph_unw + omega_ref * t_cur)
        series.append(row)

        max_eta_step = max(max_eta_step, row["eta_max"])
        max_ledg_step = max(max_ledg_step, abs(row["H_tot"] + E_abs - H0) / H0)
        max_g0_step = max(max_g0_step, row["gauss_abs_rel0"])
        max_hdef_step = max(max_hdef_step, row["H_defect_frac"])

    if hasattr(xp, "cuda"):
        xp.cuda.Stream.null.synchronize()

    ts = np.array([s["t"] for s in series], dtype=np.float64)
    phs = np.array([s["phase_unwrapped"] for s in series], dtype=np.float64)
    om_fit = -float(np.polyfit(ts, phs, 1)[0]) if len(ts) >= 2 else None
    turns_obs = float(-phs[-1] / (2.0 * math.pi)) if len(phs) >= 1 else None
    cohs = [math.hypot(s["C_re"], s["C_im"]) / A0 for s in series]
    min_coh = float(min(cohs)) if cohs else None
    is_complete = bool(nonfinite_at is None and len(series) == n_rec + 1)
    wall_s = time.perf_counter() - t0

    rec = {
        "summary": {
            "complete": is_complete,
            "incomplete": not is_complete,
            "nonfinite_at": nonfinite_at,
            "launch_utc": launch_utc,
            "attempt_id": attempt_id,
            "Omega_ref": float(omega_ref),
            "N": int(N),
            "L": float(L),
            "T": float(T),
            "dt": float(dt),
            "n_iter": int(n_iter),
            "gamma_max": float(gamma_max),
            "delta_shear": float(delta_shear),
            "tor_sign": float(tor_sign),
            "A0": float(A0),
            "H0": float(H0),
            "Q0": float(Q0),
            "B0": float(B0),
            "Omega_fit": om_fit,
            "min_coherence": min_coh,
            "turns_observed": turns_obs,
            "max_ledger_rel_step": float(max_ledg_step),
            "wall_s": float(wall_s),
        },
        "step_extrema": {
            "max_eta_step": float(max_eta_step),
            "max_pre_norm_step": float(max_pn_step),
            "max_pre_tang_step": float(max_pt_step),
            "max_ledger_rel_step": float(max_ledg_step),
            "max_gauss_rel0_step": float(max_g0_step),
            "max_H_defect_frac_step": float(max_hdef_step),
        },
        "series": series,
    }
    om_str = f"{om_fit:.5f} (err={100.0 * abs(om_fit - omega_ref) / omega_ref:.2f}%)" if om_fit is not None else "null"
    turns_str = f"{turns_obs:.3f}" if turns_obs is not None else "null"
    coh_str = f"{min_coh:.4f}" if min_coh is not None else "null"
    abs_f = E_abs / H0
    m2_late = [s["m2_quad_norm"] for s in series if s["t"] >= 0.5 * T - 1e-9]
    m2_late_str = f"{float(np.mean(m2_late)):.4f}" if m2_late else "null"
    print(
        f"[{label:15s}] N={N:3d} L={L:.1f} T={T:.1f} | turns={turns_str} Om={om_str} "
        f"coh={coh_str} abs={abs_f:.2e} m2={s0['m2_quad_norm']:.4f}->{m2_late_str} "
        f"eta={max_eta_step:.4f} ledg={max_ledg_step:.2e} G0={max_g0_step:.3f} Hd={max_hdef_step:.2e} ({wall_s:.1f}s)",
        flush=True,
    )
    del Phi, P, w0, w, uw, gamma, Phi0, grid, ws
    free_gpu_pool()
    return rec


def get_g6_roster(mode: str) -> tuple[float, list[tuple[str, int, float, float, float, float, float]]]:
    if mode == "calibration":
        om_r, T_full = 0.70, 24.0
    else:
        om_r, T_full = 0.80, 22.0
    roster = [
        ("G6_R1_per", 96, 6.0, T_full, 0.0, 0.0, 1.0),
        ("G6_R1_spg", 96, 6.0, T_full, 2.0, 0.0, 1.0),
        ("G6_R1_shear005", 96, 6.0, T_full, 0.0, 0.05, 1.0),
        ("G6_R1_tor_rev", 96, 6.0, T_full, 0.0, 0.0, -1.0),
    ]
    return om_r, roster


def main() -> int:
    ap = argparse.ArgumentParser(description="M13.6 Clean-Room 6th-Order G6 Auditor.")
    ap.add_argument("--mode", choices=("self_audit", "calibration", "registered", "single"), default="self_audit")
    ap.add_argument("--backend", choices=("auto", "cupy", "numpy"), default="auto")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--arms", nargs="*")
    ap.add_argument("--omega-ratio", type=float, default=0.70)
    ap.add_argument("--n-iter", type=int, default=G6_N_ITER, help="IIM fixed-point passes (pinned to 4 in registered mode).")
    ap.add_argument("--allow-registered-runs", action="store_true")
    args = ap.parse_args()

    if args.mode == "registered" and not args.allow_registered_runs:
        print(
            "[BLOCKED] G6 --mode registered requires --allow-registered-runs (ONLY after OpenWave pre-registration PR merges!).",
            file=sys.stderr,
        )
        raise SystemExit(2)
    if args.mode == "registered" and args.n_iter != G6_N_ITER:
        print(
            f"[BLOCKED] Registered G6 mode pins n_iter={G6_N_ITER} (got --n-iter {args.n_iter}).",
            file=sys.stderr,
        )
        raise SystemExit(2)

    if args.mode in ("calibration", "registered"):
        omega_ratio, roster = get_g6_roster(args.mode)
    else:
        omega_ratio = args.omega_ratio
        roster = []

    enforce_heldout_interlock(omega_ratio * M_PI, args.allow_registered_runs)
    t_start = time.perf_counter()
    xp = get_xp(args.backend)

    e2c = run_g6_self_audit(xp, n_iter=args.n_iter)
    cu_str = f"{e2c['cuda_vs_python_rhs_rel_err']:.2e}" if e2c["cuda_vs_python_rhs_rel_err"] is not None else "null"
    print(
        f"[G6 SELF-AUDIT] fidelity={e2c['equation_to_code_fidelity']} dH/dt={e2c['g6_semidiscrete_dH_dt_rel']:.2e} "
        f"chol={e2c['cholesky_vs_kkt_err']:.2e} rev={e2c['g6_iim_reversibility_err']:.2e} "
        f"cu_err={cu_str} issues={e2c['issues']}",
        flush=True,
    )

    bvp_audit, ev = run_g6_stage_2d(omega_ratio, args.allow_registered_runs)

    if args.mode == "self_audit":
        payload = {
            "schema_version": SCHEMA_VERSION,
            "equation_to_code_fidelity": e2c["equation_to_code_fidelity"],
            "equation_to_code_audit": e2c,
            "bvp_2d_audit": bvp_audit,
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        return 0 if e2c["equation_to_code_fidelity"] else 1

    is_registered = args.mode == "registered"
    if args.out.exists():
        payload = json.loads(args.out.read_text(encoding="utf-8"))
        existing_mode = payload.get("mode")
        if existing_mode != args.mode:
            print(
                f"[BLOCKED] Output file {args.out} has mode={existing_mode!r}, refusing to mix with mode={args.mode!r}!",
                file=sys.stderr,
            )
            raise SystemExit(2)
        payload.setdefault("runs", {})
        payload.setdefault("supplemental_repeats", {})
        payload.setdefault("aborted_attempts", {})
        payload.setdefault("bvp_2d_audit", bvp_audit)
    else:
        payload = {
            "schema_version": SCHEMA_VERSION,
            "task": "M13.6",
            "auditor": "G6_independent_D6_Cholesky_Proca2_IIM_ChebSpectral",
            "mode": args.mode,
            "Omega_over_mpi": float(omega_ratio),
            "Omega_ref": float(omega_ratio * M_PI),
            "heldout_omega_over_mpi_registered" if is_registered else "heldout_omega_over_mpi_excluded": 0.80,
            "equation_to_code_fidelity": e2c["equation_to_code_fidelity"],
            "equation_to_code_audit": e2c,
            "bvp_2d_audit": bvp_audit,
            "runs": {},
            "supplemental_repeats": {},
            "aborted_attempts": {},
        }

    # Persist prechecks atomically BEFORE any arm launch (even if self-audit fails!)
    _atomic_write_json(args.out, payload)
    if not e2c["equation_to_code_fidelity"]:
        raise RuntimeError(f"G6 equation-to-code self-audit failed: {e2c}")

    selected = set(args.arms) if args.arms else {row[0] for row in roster}
    for label, N, L, T, gm, ds, ts in roster:
        if label not in selected:
            continue
        launch_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        attempt_id = str(uuid.uuid4())
        existing_rec = payload["runs"].get(label)
        is_first_registered = is_registered and not isinstance(existing_rec, dict)

        # Crash-safe pre-arm atomic checkpoint for first registered attempt
        if is_first_registered:
            payload["runs"][label] = {
                "summary": {
                    "complete": False,
                    "incomplete": True,
                    "nonfinite_at": None,
                    "launch_utc": launch_utc,
                    "attempt_id": attempt_id,
                    "Omega_ref": float(omega_ratio * M_PI),
                    "N": int(N),
                    "L": float(L),
                    "T": float(T),
                    "dt": float(DT_G6),
                    "n_iter": int(args.n_iter),
                    "gamma_max": float(gm),
                    "delta_shear": float(ds),
                    "tor_sign": float(ts),
                },
                "step_extrema": {},
                "series": [],
            }
            _atomic_write_json(args.out, payload)

        rec = run_single_g6_arm(
            xp, ev, label, N, L, T, gm, ds, ts,
            n_iter=args.n_iter, allow_registered_runs=args.allow_registered_runs,
            launch_utc=launch_utc, attempt_id=attempt_id,
        )
        # Unconditional § 2 first-attempt retention: finalize ONLY matching attempt_id;
        # NEVER overwrite or demote any existing registered record (complete OR incomplete)!
        cur_slot = payload["runs"].get(label)
        if is_registered:
            if is_first_registered and isinstance(cur_slot, dict) and cur_slot.get("summary", {}).get("attempt_id") == attempt_id:
                payload["runs"][label] = rec
            else:
                payload["supplemental_repeats"].setdefault(label, []).append(rec)
                print(f"[FIRST-ATTEMPT RETAINED] {label} already recorded in runs; archived repeat in supplemental_repeats.", flush=True)
        else:
            payload["runs"][label] = rec
        _atomic_write_json(args.out, payload)

    payload["total_wall_s"] = float(time.perf_counter() - t_start)
    _atomic_write_json(args.out, payload)
    print(f"[DONE] Wrote M13.6 G6 audit output to {args.out} ({payload['total_wall_s']:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
