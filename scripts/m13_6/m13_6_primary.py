#!/usr/bin/env python3
"""
M13.6 Primary 2D/3D Non-Rigid Sub-Pion Rotating Soliton Solver on P282 (pi + E_4 + omega)
==========================================================================================

Implements:
  - Stage 2D: P271 regular B-spline + even-Legendre axisymmetric non-rigid variational BVP
    on pinned v0.2.1 P282 (exact Skyrme E_4 static + kinetic inertia + electric/toroidal
    Proca Schurs), larger-regulator check (R = 10 -> 16), positive kinetic-metric Hessians
    H_{R_Omega} and H_J, and exposing wrong-electric-Schur-sign control.
  - Stage 3D: Smooth bicubic + matched dipole-Yukawa 27-image periodic initialization,
    exact discrete 4th-order Helmholtz-Gauss & Proca vector solves, fused CuPy CUDA
    RawKernel D_4/Delta_4 + Woodbury M_T^-1 + classical RK4 (CFL = 0.20), exact per-step
    extrema (including exact Parseval-rFFT H_defect at every step), exact canonical charge
    Q = Q_{pi+E4} + Q_tor, raw complex overlap (C_re, C_im), co-rotating shape_l2,
    m=2 quadrupole norm, spherical sponge E_abs, and exact conforming tetrahedral degree.
  - Pre-exec unit tests (G1): semidiscrete |dH/dt|/H < 1e-11, direct compute_rhs O(h^4)
    magnetic F_B variation + drop/flip mutations, 2D-to-3D consumer reconstruction,
    analytic sub-pion hyperbolicity bound eta <= k4 * Omega^2, and CUDA-vs-Python parity.

STRICT ZERO-PEEKING HOLD-OUT INTERLOCK:
  - Any frequency with 0.75 <= Omega / m_pi <= 0.85 is strictly blocked (exit code 2)
    unless --allow-registered-runs is explicitly supplied.
  - Calibration mode uses Omega_cal = 0.70 * m_pi = 1.05734848 f_pi (T = 24.0 -> 4.039 turns;
    dt2 to T = 6.0) and maps 2D branch at Omega/m_pi in {0.0, 0.30, 0.50, 0.70, 0.90}.

Pinned v0.2.1 P282 parameters (f_pi = 1 units; zero fitted baryon parameters):
  m_pi = 139.57 / 92.4 = 1.5104978354978353
  m_V  = 775.26 / 92.4 = 8.39025974025974
  kappa_4 = 0.0189270
  g_omega = 8.68840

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
from numpy.polynomial.legendre import Legendre, leggauss
from scipy.integrate import solve_bvp, trapezoid
from scipy.interpolate import BSpline, RectBivariateSpline
from scipy.linalg import cholesky, eigh, solve_triangular
from scipy.optimize import linprog, minimize
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import splu

try:
    import cupy as cp  # type: ignore
    HAS_CUPY = True
except Exception:
    cp = None
    HAS_CUPY = False

# Pinned v0.2.1 P282 constants (f_pi = 1 units)
SCHEMA_VERSION = "m13_6_v1"
F_PI_MEV = 92.4
M_PI = 139.57 / F_PI_MEV       # 1.5104978354978353
M_V = 775.26 / F_PI_MEV        # 8.39025974025974
MV2 = M_V * M_V
MPI2 = M_PI * M_PI
K4_P282 = 0.0189270
GW_P282 = 8.68840
TWO_PI2 = 2.0 * math.pi**2
DT_REC = 0.25

# Strict zero-peeking held-out band around Omega_ref = 0.80 * m_pi
HELDOUT_RATIO_LO = 0.75
HELDOUT_RATIO_HI = 0.85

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


def enforce_heldout_interlock(omega: float, allow_registered_runs: bool) -> None:
    ratio = abs(float(omega)) / M_PI
    if HELDOUT_RATIO_LO <= ratio <= HELDOUT_RATIO_HI and not allow_registered_runs:
        print(
            f"[BLOCKED] Frequency Omega={omega:.8f} (Omega/m_pi={ratio:.4f}) lies in the held-out "
            f"prospective band [{HELDOUT_RATIO_LO}, {HELDOUT_RATIO_HI}]. "
            f"Pass --allow-registered-runs ONLY after OpenWave pre-registration PR merges!",
            file=sys.stderr,
        )
        raise SystemExit(2)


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
# 1. Stage 2D: P271-on-P282 (pi + E_4 + omega) Axisymmetric Non-Rigid BVP
# =============================================================================

def solve_p282_radial_reference(r_max: float = 6.5, r_min: float = 1e-3) -> dict[str, Any]:
    """Static spherical P282 solution on [r_min, r_max] with exact C^1-matched Yukawa exterior."""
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
                + r * r * MPI2 * sf_
                + cc * w0p_ * sf_ * sf_
            ) / denom
            upp_ = (mv_c * mv_c) * u_ + cc * fp_ * (sf_ * sf_) / r
            return np.vstack([fp_, fpp_, up_, upp_])

        def bc(ya, yb):
            fa, fpa, ua, upa = ya
            fb, fpb, ub, upb = yb
            bc_f0 = (fa - math.pi) - fpa * r_min
            bc_u0 = (r_min * upa - ua) - (1.0 / 3.0) * (mv_c * mv_c * ua + cc * (fpa**3) * r_min) * (r_min**2)
            kr = M_PI * r_max
            slope_f = (kr * kr + 2.0 * kr + 2.0) / (r_max * (1.0 + kr))
            return np.array([bc_f0, bc_u0, fpb + slope_f * fb, upb + mv_c * ub])

        return ode, bc

    f_init = 2.0 * np.arctan((0.7 / rbm) ** 2) * np.exp(-0.5 * M_PI * rbm)
    u_init = rbm * 0.5 * np.exp(-1.5 * rbm)
    y_c = np.vstack([f_init, np.gradient(f_init, rbm), u_init, np.gradient(u_init, rbm)])
    x_c = rbm
    for mv_s in (2.5, 4.5, 6.5, M_V):
        k4_s = K4_P282 if mv_s == M_V else max(K4_P282, 0.03)
        sol = solve_bvp(*make_ode_bc(mv_s, k4_s, GW_P282), x_c, y_c, tol=1e-7, bc_tol=1e-9, max_nodes=30000)
        if not sol.success:
            raise RuntimeError(f"P282 radial reference failed at m_V={mv_s}: {sol.message}")
        x_c, y_c = sol.x, sol.y
    sol = solve_bvp(*make_ode_bc(M_V, K4_P282, GW_P282), x_c, y_c, tol=1e-9, bc_tol=1e-11, max_nodes=50000)
    if not sol.success:
        raise RuntimeError(f"P282 radial reference polish failed: {sol.message}")
    f_end = float(sol.sol(r_max)[0])
    fp0 = float(sol.sol(r_min)[1])
    return {"sol": sol, "r_min": float(r_min), "r_max": float(r_max), "f_end": f_end, "fp0": fp0}


def eval_radial_ref_F(ref: dict[str, Any], r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r_min, r_max, f_end, fp0 = ref["r_min"], ref["r_max"], ref["f_end"], ref["fp0"]
    f = np.empty_like(r, dtype=np.float64)
    fp = np.empty_like(r, dtype=np.float64)
    m_in = (r >= r_min) & (r <= r_max)
    m_lo = r < r_min
    m_hi = r > r_max
    if np.any(m_in):
        f[m_in], fp[m_in] = ref["sol"].sol(r[m_in])[:2]
    if np.any(m_lo):
        rt = r[m_lo]
        f[m_lo] = math.pi + fp0 * rt
        fp[m_lo] = fp0
    if np.any(m_hi):
        ro = r[m_hi]
        kr_end = M_PI * r_max
        kr = M_PI * ro
        fo = f_end * ((r_max / ro) ** 2) * ((1.0 + kr) / (1.0 + kr_end)) * np.exp(-M_PI * (ro - r_max))
        f[m_hi] = fo
        fp[m_hi] = -fo * (kr * kr + 2.0 * kr + 2.0) / (ro * (1.0 + kr))
    return f, fp


class AxialP282:
    """
    P271 tensor-product cubic radial B-spline / even-Legendre axisymmetric non-rigid
    rotating soliton solver extended to pinned v0.2.1 P282 (pi + E_4 + omega).
    """

    def __init__(
        self,
        intervals: int = 38,
        degree: int = 4,
        radius: float = 10.0,
        nang: int = 24,
        vector_l: int = 8,
        r_sinh: float = 0.14,
        gl_order: int = 7,
    ):
        self.spec = dict(
            intervals=intervals, degree=degree, radius=radius,
            angular_quadrature=nang, vector_l=vector_l, r_sinh=r_sinh, gl_order=gl_order,
        )
        self.radius = float(radius)
        self.degree = int(degree)
        self.ref = solve_p282_radial_reference()

        edges = r_sinh * np.sinh(np.linspace(0.0, math.asinh(self.radius / r_sinh), intervals + 1))
        edges[0] = 0.0
        edges[-1] = self.radius
        knots = np.r_[np.repeat(0.0, 4), edges[1:-1], np.repeat(self.radius, 4)]
        self.knots = knots
        spline = BSpline(knots, np.eye(len(knots) - 4), 3)

        x_gl, w_gl = leggauss(gl_order)
        self.r = np.concatenate([(a + b) / 2.0 + (b - a) * x_gl / 2.0 for a, b in zip(edges[:-1], edges[1:])])
        self.wr = np.concatenate([(b - a) * w_gl / 2.0 for a, b in zip(edges[:-1], edges[1:])])
        self.mu, self.wmu = leggauss(nang)
        self.st = np.sqrt(1.0 - self.mu**2)
        self.rho = self.r[:, None] * self.st[None, :]
        self.r2 = self.r[:, None] ** 2
        self.weight = 2.0 * math.pi * (self.r**2 * self.wr)[:, None] * self.wmu[None, :]

        self.rb = spline(self.r)
        self.rd = spline(self.r, 1)
        n = self.rb.shape[1]
        merge = np.zeros((n, n - 2), dtype=np.float64)
        merge[0, 0] = merge[1, 0] = 1.0
        for j in range(2, n - 1):
            merge[j, j - 1] = 1.0
        br, dr = self.rb @ merge, self.rd @ merge

        r_reg2 = 0.05
        self.br, self.dr, self.ang, self.at = [], [], [], []
        for l in range(0, degree + 1, 2):
            poly = Legendre.basis(l)
            self.ang.append(poly(self.mu))
            self.at.append(-self.st * poly.deriv()(self.mu))
            fac = (self.r**2 / (self.r**2 + r_reg2)) ** (l / 2)
            df = np.zeros_like(fac) if l == 0 else fac * l * r_reg2 / (self.r * (self.r**2 + r_reg2))
            self.br.append(br * fac[:, None])
            self.dr.append(dr * fac[:, None] + br * df[:, None])
        self.br, self.dr = np.array(self.br), np.array(self.dr)
        self.ang, self.at = np.array(self.ang), np.array(self.at)
        self.shape = (2, len(self.ang), br.shape[1])
        self.size = math.prod(self.shape)

        # Evaluate static reference safely on [0, radius] using exact C^1-matched Yukawa tail
        f_ref, fp_ref = eval_radial_ref_F(self.ref, self.r)
        self.fp0 = self.ref["fp0"]
        self.t = np.tan(0.5 * f_ref)[:, None]
        self.tlog = (fp_ref / np.sin(f_ref))[:, None]
        self.h = np.exp(-((self.r[:, None] / 0.25) ** 4))
        self.hr = -4.0 * (self.r[:, None] ** 3) / (0.25**4) * self.h

        self.electric, self.toroidal = [], []
        for l in range(0, vector_l + 1, 2):
            y = math.sqrt((2 * l + 1) / (4.0 * math.pi)) * Legendre.basis(l)(self.mu)
            yt = -math.sqrt((2 * l + 1) / (4.0 * math.pi)) * self.st * Legendre.basis(l).deriv()(self.mu)
            self.electric.append(self._vector_block(l, y, yt, l == 0))
        for l in range(1, vector_l + 2, 2):
            poly = Legendre.basis(l)
            fac = math.sqrt((2 * l + 1) / (4.0 * math.pi * l * (l + 1)))
            y = fac * self.st * poly.deriv()(self.mu)
            yt = fac * (self.mu * poly.deriv()(self.mu) - (1.0 - self.mu**2) * poly.deriv(2)(self.mu))
            self.toroidal.append(self._vector_block(l, y, yt, False))

    def _vector_block(self, l: int, y: np.ndarray, yt: np.ndarray, keep_origin: bool):
        start = 0 if keep_origin else 1
        b, d = self.rb[:, start:-1], self.rd[:, start:-1]
        mat = d.T @ ((self.wr * self.r**2)[:, None] * d)
        mat += b.T @ ((self.wr * (l * (l + 1) + MV2 * self.r**2))[:, None] * b)
        return b, d, y, yt, splu(csc_matrix(mat))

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
        for b, d, y, yt, lu in blocks:
            rhs = b.T @ np.sum(self.weight * source * y[None, :], axis=1)
            coef = lu.solve(rhs)
            out += (b @ coef)[:, None] * y[None, :]
            if derivatives:
                outr += (d @ coef)[:, None] * y[None, :]
                outt += (b @ coef)[:, None] * yt[None, :]
        return (out, outr, outt) if derivatives else out

    def evaluate(
        self,
        x: np.ndarray,
        om: float,
        gradient: bool = True,
        electric_sign: float = 1.0,
        tor_sign: float = 1.0,
        detail: bool = False,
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
            Omega=float(om),
            E=float(potential + 0.5 * om * om * inertia),
            J=float(om * inertia),
            Routhian=float(routh),
            V=float(potential),
            E2=float(e2),
            E0=float(em),
            E4=float(e4),
            E_elec=float(ee),
            Lambda_pi_e4=float(lp_e4),
            Lambda_tor=float(lt),
            Lambda=float(inertia),
            B=float(np.sum(self.weight * baryon)),
            gradient_inf=float(np.max(np.abs(grad))) if grad is not None else None,
        )
        if detail:
            info.update(q=q, qr=qr, qt=qt, baryon=baryon, w0=w0, tor=tor, val=val, dr=dr, dt=dt)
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
        # Regularize ONLY the preconditioner matrix so exponentially tiny outer-tail B-spline modes
        # at R = 16 do not produce huge initial L-BFGS trial steps (objective & gradient are untouched).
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
        info.update(
            iterations=int(opt.nit),
            evaluations=int(opt.nfev),
            preconditioned_gradient_norm=pgrad,
        )
        if pgrad >= 1e-5:
            raise RuntimeError(f"2D P282 BVP did not converge at Omega={om:.6f}: pgrad={pgrad:.2e}")
        return solution, info

    def compute_diagnostics_and_hessian(self, x: np.ndarray, om: float) -> dict[str, Any]:
        """Compute non-rigid deformation, kinetic-metric Hessians H_{R_Omega}, H_J, and wrong-Schur control."""
        _, _, d = self.evaluate(x, om, gradient=False, detail=True)
        q, qr, qt = d["q"], d["qr"], d["qt"]
        f_ang = np.arccos(np.clip(q[..., 0], -1.0, 1.0))
        f_mean = np.sum(f_ang * self.wmu[None, :], axis=1) / 2.0
        ang_rms_F = float(math.sqrt(
            np.sum(self.weight * (f_ang - f_mean[:, None]) ** 2) / max(float(np.sum(self.weight * f_ang * f_ang)), 1e-30)
        ))

        # Full P282 kinetic metric M_ij = int (d_i q)^T M(nabla q) (d_j q) d^3x
        jac_flat, _, _ = self.linearized_fields(x, om)
        jac = jac_flat.reshape(len(self.r), len(self.mu), 3, self.size)
        p2 = q[..., 1] ** 2
        inv_r2 = 1.0 / self.r2
        inv_rho2 = 1.0 / (self.rho * self.rho)
        Nr = np.sum(qr * qr, axis=-1)
        Nt = np.sum(qt * qt, axis=-1) * inv_r2
        trG = Nr + Nt + p2 * inv_rho2
        w_iso = self.weight * (1.0 + K4_P282 * trG)
        metric = jac_flat.T @ (np.repeat(w_iso.ravel(), 3)[:, None] * jac_flat)
        if K4_P282 != 0.0:
            j_dot_qr = np.einsum("rma,rmak->rmk", qr, jac).reshape(-1, self.size)
            j_dot_qt = np.einsum("rma,rmak->rmk", qt, jac).reshape(-1, self.size)
            metric -= K4_P282 * (j_dot_qr.T @ (self.weight.ravel()[:, None] * j_dot_qr))
            metric -= K4_P282 * (j_dot_qt.T @ ((self.weight * inv_r2).ravel()[:, None] * j_dot_qt))
        metric = 0.5 * (metric + metric.T)

        # Central finite difference of analytic first variation for H_{R_Omega} and wrong electric Schur
        h_fd = 1e-4
        hes = np.empty((self.size, self.size), dtype=np.float64)
        wrong = np.empty_like(hes)
        for j in range(self.size):
            xp_v, xm_v = x.copy(), x.copy()
            xp_v[j] += h_fd
            xm_v[j] -= h_fd
            gp = self.evaluate(xp_v, om, gradient=True)[1]
            gm = self.evaluate(xm_v, om, gradient=True)[1]
            hes[:, j] = (gp - gm) / (2.0 * h_fd)
            wp = self.evaluate(xp_v, om, gradient=True, electric_sign=-1.0)[1]
            wm = self.evaluate(xm_v, om, gradient=True, electric_sign=-1.0)[1]
            wrong[:, j] = (wp - wm) / (2.0 * h_fd)

        scale = 1.0 / np.sqrt(np.diag(metric))
        mass = metric * scale[:, None] * scale[None, :]
        raw = hes * scale[:, None] * scale[None, :]
        symdef = float(np.linalg.norm(raw - raw.T, 2))
        herm = 0.5 * (raw + raw.T)
        vals_R = eigh(herm, mass, eigvals_only=True, subset_by_index=[0, 5])

        # Fixed-J Hessian: H_J = H_{R_Omega} + (Omega^2 / Lambda) (grad Lambda)(grad Lambda)^T
        g_V = self.evaluate(x, om, gradient=True, rotation_weight=0.0)[1]
        g_R = self.evaluate(x, om, gradient=True)[1]
        grad_lam = (g_V - g_R) * (2.0 / (om * om))
        fixed = hes + (om * om / d["Lambda"]) * np.outer(grad_lam, grad_lam)
        vals_J = eigh(0.5 * (fixed + fixed.T) * scale[:, None] * scale[None, :], mass, eigvals_only=True, subset_by_index=[0, 5])

        bad = 0.5 * (wrong + wrong.T) * scale[:, None] * scale[None, :]
        wrong_min = float(eigh(bad, mass, eigvals_only=True, subset_by_index=[0, 0])[0])

        return {
            "ang_rms_F_frac": ang_rms_F,
            "hess_R_min": float(vals_R[0]),
            "hess_R_low6": [float(v) for v in vals_R],
            "hess_J_min": float(vals_J[0]),
            "hess_J_low6": [float(v) for v in vals_J],
            "hess_wrong_schur_min": wrong_min,
            "hess_symdef": symdef,
        }

    def export_profile_dict(self, x: np.ndarray, om: float) -> dict[str, Any]:
        """Build exact regular bicubic + matched dipole-Yukawa evaluator data in memory."""
        _, _, d = self.evaluate(x, om, gradient=False, detail=True)
        w, wr, wt = self.vector_solve(GW_P282 * d["baryon"], self.electric, True)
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

        axis_phit = np.zeros((len(self.r), 2), dtype=np.float64)
        for j, (b, bd, y, yt, lu) in enumerate(self.toroidal):
            cf = lu.solve(b.T @ np.sum(self.weight * GW_P282 * self.rho * d["baryon"] * y[None, :], axis=1))
            l = 2 * j + 1
            yat = math.sqrt((2 * l + 1) / (4.0 * math.pi * l * (l + 1))) * axis_mu * Legendre.basis(l).deriv()(axis_mu)
            axis_phit += om * (b @ cf)[:, None] * yat[None, :]

        origin_mean = (2.0 * coeff[0, 0, 0] + coeff[1, 0, 0]) / 3.0
        origin_slopes = -self.fp0 * np.exp(coeff[:, 0, 0] - 2.0 * origin_mean)
        return {
            "r": self.r.copy(),
            "mu": self.mu.copy(),
            "sigma": d["q"][..., 0].copy(),
            "pi_rho": d["q"][..., 1].copy(),
            "pi_z": d["q"][..., 2].copy(),
            "omega0": w.copy(),
            "omega_phi": (om * a).copy(),
            "axis_mu": axis_mu,
            "axis_q": aq,
            "axis_q_theta": aqt,
            "axis_omega_phi_theta": axis_phit,
            "origin_pion_cartesian_slopes": origin_slopes,
            "Omega": float(om),
            "E": float(d["E"]),
            "J": float(d["J"]),
            "Lambda": float(d["Lambda"]),
        }


def _D_yukawa(r: np.ndarray, m: float) -> np.ndarray:
    rs = np.maximum(r, 1e-12)
    return (1.0 + m * rs) * np.exp(-m * rs) / (rs * rs)


def _smoothstep(r: np.ndarray, r0: float, r1: float) -> np.ndarray:
    u = np.clip((r - r0) / (r1 - r0), 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


class AxialP282Evaluator:
    """Smooth regular bicubic + matched dipole-Yukawa evaluator for 2D-to-3D reconstruction."""

    def __init__(self, prof: dict[str, Any]):
        self.Omega = float(prof["Omega"])
        self.E_ref = float(prof["E"])
        self.J_ref = float(prof["J"])
        self.kappa = math.sqrt(MPI2 - self.Omega * self.Omega)

        r_open = prof["r"]
        mu_open = prof["mu"]
        nmu = len(mu_open)

        sigma = prof["sigma"]
        pi_rho = prof["pi_rho"]
        pi_z = prof["pi_z"]
        omega_phi = prof["omega_phi"]

        R2 = r_open[:, None]
        MU2 = mu_open[None, :]
        SIN2 = np.sqrt(np.maximum(1.0 - MU2 * MU2, 0.0))
        RHO2 = R2 * SIN2
        pr_over_rho = pi_rho / RHO2
        wp_over_rho = omega_phi / RHO2

        axis_q = prof["axis_q"]
        axis_q_th = prof["axis_q_theta"]
        axis_wp_th = prof["axis_omega_phi_theta"]
        axis_mu = prof["axis_mu"]

        def _pad_mu(arr_open, col_minus, col_plus):
            return np.concatenate([col_minus[:, None], arr_open, col_plus[:, None]], axis=1)

        mu_aug = np.concatenate([[-1.0], mu_open, [1.0]])
        sig_m = _pad_mu(sigma, axis_q[:, 0, 0], axis_q[:, 1, 0])
        pz_m = _pad_mu(pi_z, axis_q[:, 0, 2], axis_q[:, 1, 2])
        prr_m = _pad_mu(pr_over_rho, axis_mu[0] * axis_q_th[:, 0, 1] / r_open, axis_mu[1] * axis_q_th[:, 1, 1] / r_open)
        wpr_m = _pad_mu(wp_over_rho, axis_mu[0] * axis_wp_th[:, 0] / r_open, axis_mu[1] * axis_wp_th[:, 1] / r_open)

        slope_rho = float(prof["origin_pion_cartesian_slopes"][0])
        r_aug = np.concatenate([[0.0], r_open])
        r0_wpr = (r_open[1] ** 2 * wpr_m[0] - r_open[0] ** 2 * wpr_m[1]) / (r_open[1] ** 2 - r_open[0] ** 2)

        def _pad_r0(arr_m, row0):
            return np.concatenate([row0[None, :], arr_m], axis=0)

        sig_full = _pad_r0(sig_m, np.full(nmu + 2, -1.0))
        pz_full = _pad_r0(pz_m, np.zeros(nmu + 2))
        prr_full = _pad_r0(prr_m, np.full(nmu + 2, slope_rho))
        wpr_full = _pad_r0(wpr_m, r0_wpr)

        self.spl_sig = RectBivariateSpline(r_aug, mu_aug, sig_full, kx=3, ky=3)
        self.spl_pz = RectBivariateSpline(r_aug, mu_aug, pz_full, kx=3, ky=3)
        self.spl_prr = RectBivariateSpline(r_aug, mu_aug, prr_full, kx=3, ky=3)
        self.spl_wpr = RectBivariateSpline(r_aug, mu_aug, wpr_full, kx=3, ky=3)
        self.r_max_tab = float(r_open[-1])

        # Fit dipole Yukawa amplitudes directly on intermediate asymptotic band r in [3.5, 5.0]
        # (well outside core r0=0.23 and well inside regulator R=10.0)
        idx_fit = np.argmin(np.abs(r_open - 4.0))
        rf = float(r_open[idx_fit])
        Dk_f = float(_D_yukawa(np.array([rf]), self.kappa)[0])
        D1_f = float(_D_yukawa(np.array([rf]), M_PI)[0])
        self.A_RHO = float(np.mean(pr_over_rho[idx_fit, :]) * rf / max(Dk_f, 1e-30))
        # Fit pi_z ~ A_Z * mu * D_{m_pi}(r)
        self.A_Z = float(np.sum(pi_z[idx_fit, :] * mu_open) / max(np.sum(mu_open * mu_open) * D1_f, 1e-30))
        self.r_blend_lo = 5.0
        self.r_blend_hi = 7.0

    def eval_cartesian(self, X: np.ndarray, Y: np.ndarray, Z: np.ndarray):
        R = np.sqrt(X * X + Y * Y + Z * Z)
        R_safe = np.where(R > 1e-12, R, 1.0)
        MU = np.clip(np.where(R > 1e-12, Z / R_safe, 1.0), -1.0, 1.0)

        Dk = _D_yukawa(R_safe, self.kappa)
        D1 = _D_yukawa(R_safe, M_PI)
        prr = self.A_RHO * Dk / R_safe
        pz = self.A_Z * MU * D1
        pr_t = prr * np.sqrt(X * X + Y * Y)
        sig = np.sqrt(np.maximum(1.0 - pr_t * pr_t - pz * pz, 0.0))

        m_in = R < self.r_blend_hi
        if np.any(m_in):
            Rm = np.minimum(R[m_in], self.r_max_tab)
            MUm = MU[m_in]
            sig_i = self.spl_sig.ev(Rm, MUm)
            pz_i = self.spl_pz.ev(Rm, MUm)
            prr_i = self.spl_prr.ev(Rm, MUm)
            wb = _smoothstep(R[m_in], self.r_blend_lo, self.r_blend_hi)
            prr[m_in] = (1.0 - wb) * prr_i + wb * prr[m_in]
            pz[m_in] = (1.0 - wb) * pz_i + wb * pz[m_in]
            sig[m_in] = (1.0 - wb) * sig_i + wb * sig[m_in]

        px = prr * X
        py = prr * Y
        return sig, px, py, pz


# =============================================================================
# 2. 4th-Order Periodic Operators, Woodbury M_T^-1, eta(x), and Fused CUDA RK4
# =============================================================================

def d1(xp, f, ax: int, h: float):
    return (
        -xp.roll(f, -2, axis=ax) + 8.0 * xp.roll(f, -1, axis=ax)
        - 8.0 * xp.roll(f, 1, axis=ax) + xp.roll(f, 2, axis=ax)
    ) / (12.0 * h)


def grad4_vec(xp, Phi, h: float):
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


def proj_tangent(xp, Phi, g):
    return g - xp.sum(Phi * g, axis=0, keepdims=True) * Phi


def make_grid(xp, N: int, L: float, m_v: float = M_V) -> dict[str, Any]:
    h = L / N
    dV = h**3
    coords = -0.5 * L + (xp.arange(N, dtype=xp.float64) + 0.5) * h
    X, Y, Z = xp.meshgrid(coords, coords, coords, indexing="ij")
    freqs = 2.0 * math.pi * xp.fft.fftfreq(N, d=h)
    keff = (8.0 * xp.sin(freqs * h) - xp.sin(2.0 * freqs * h)) / (6.0 * h)
    KX, KY, KZ = xp.meshgrid(keff, keff, keff, indexing="ij")
    inv_helm = 1.0 / (KX * KX + KY * KY + KZ * KZ + m_v * m_v)

    # rfftn Parseval weights for fast exact per-step H_defect
    freqs_r = 2.0 * math.pi * xp.fft.rfftfreq(N, d=h)
    keff_r = (8.0 * xp.sin(freqs_r * h) - xp.sin(2.0 * freqs_r * h)) / (6.0 * h)
    KXr, KYr, KZr = xp.meshgrid(keff, keff, keff_r, indexing="ij")
    inv_helm_r = 1.0 / (KXr * KXr + KYr * KYr + KZr * KZr + m_v * m_v)
    w_rfft = xp.full((1, 1, N // 2 + 1), 2.0, dtype=xp.float64)
    w_rfft[0, 0, 0] = 1.0
    if N % 2 == 0:
        w_rfft[0, 0, -1] = 1.0
    hdef_weight_rfft = (0.5 * dV / (N**3)) * w_rfft * inv_helm_r

    rho2 = X * X + Y * Y + 1e-30
    c2phi = (X * X - Y * Y) / rho2
    s2phi = (2.0 * X * Y) / rho2

    return {
        "N": int(N), "L": float(L), "h": float(h), "dV": float(dV), "m_v": float(m_v),
        "X": X, "Y": Y, "Z": Z, "KX": KX, "KY": KY, "KZ": KZ,
        "inv_helm": inv_helm, "hdef_weight_rfft": hdef_weight_rfft,
        "c2phi": c2phi, "s2phi": s2phi,
    }


def apply_G_scalar(xp, field, grid: dict[str, Any]):
    return xp.ascontiguousarray(xp.fft.ifftn(xp.fft.fftn(field) * grid["inv_helm"]).real)


def apply_proca_vec_inv(xp, rhs_vec, grid: dict[str, Any]):
    """Exact discrete Proca inverse (curl4(curl4(w)) + m_V^2 w) = rhs_vec."""
    kx, ky, kz = grid["KX"], grid["KY"], grid["KZ"]
    inv_h = grid["inv_helm"]
    mv2 = grid["m_v"] ** 2
    rx = xp.fft.fftn(rhs_vec[0])
    ry = xp.fft.fftn(rhs_vec[1])
    rz = xp.fft.fftn(rhs_vec[2])
    kdotr = (kx * rx + ky * ry + kz * rz) / mv2
    out = xp.empty_like(rhs_vec)
    out[0] = xp.fft.ifftn((rx + kx * kdotr) * inv_h).real
    out[1] = xp.fft.ifftn((ry + ky * kdotr) * inv_h).real
    out[2] = xp.fft.ifftn((rz + kz * kdotr) * inv_h).real
    return xp.ascontiguousarray(out)


def compute_h_defect_rfft(xp, G_res, grid: dict[str, Any]) -> float:
    """Exact discrete H_defect = 0.5 * <G, (m_V^2 - D4.D4)^-1 G> via single rfftn Parseval sum."""
    gh = xp.fft.rfftn(G_res)
    mag2 = gh.real * gh.real + gh.imag * gh.imag
    return float(xp.sum(mag2 * grid["hdef_weight_rfft"]))


def compute_eta_all_direction(xp, Phi, V, Px, Py, Pz, k4: float) -> float:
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

    Gxx = xp.sum(X0 * X0, axis=0)
    Gyy = xp.sum(X1 * X1, axis=0)
    Gzz = xp.sum(X2 * X2, axis=0)
    Gxy = xp.sum(X0 * X1, axis=0)
    Gxz = xp.sum(X0 * X2, axis=0)
    Gyz = xp.sum(X1 * X2, axis=0)
    V2 = xp.sum(VT * VT, axis=0)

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

    q0 = xp.sum(X0 * VT, axis=0)
    q1 = xp.sum(X1 * VT, axis=0)
    q2 = xp.sum(X2 * VT, axis=0)
    quad = (
        c00 * q0 * q0 + c11 * q1 * q1 + c22 * q2 * q2
        + 2.0 * (c01 * q0 * q1 + c02 * q0 * q2 + c12 * q1 * q2)
    ) * inv_det
    eta = k4 * V2 - (k4 * k4) * quad
    return float(xp.max(eta))


def solve_M_tangent(xp, Phi, Px, Py, Pz, P_vec, k4: float):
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


def apply_M_local(xp, Px, Py, Pz, vec, k4: float):
    if k4 == 0.0:
        return vec.copy()
    trG = xp.sum(Px * Px, axis=0) + xp.sum(Py * Py, axis=0) + xp.sum(Pz * Pz, axis=0)
    return (1.0 + k4 * trG)[None] * vec - k4 * (
        xp.sum(Px * vec, axis=0)[None] * Px
        + xp.sum(Py * vec, axis=0)[None] * Py
        + xp.sum(Pz * vec, axis=0)[None] * Pz
    )


def compute_dyn_rhs(
    xp,
    Phi,
    P,
    w0,
    w,
    Ew,
    gamma,
    h: float,
    k4: float = K4_P282,
    g_w: float = GW_P282,
    m_pi: float = M_PI,
    m_v: float = M_V,
    mag_sign: float = 1.0,
    compute_step_diag: bool = False,
    grid: dict[str, Any] | None = None,
):
    """Exact 3D P282 (pi + E_4 + omega) RHS with optional spherical sponge gamma(r)."""
    Px, Py, Pz = grad4_vec(xp, Phi, h)
    V, mu, Gxx, Gyy, Gzz, Gxy, Gxz, Gyz = solve_M_tangent(xp, Phi, Px, Py, Pz, P, k4)
    V2 = xp.sum(V * V, axis=0)
    eta_max = compute_eta_all_direction(xp, Phi, V, Px, Py, Pz, k4)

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

    Bw = None
    dV = h**3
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
        Bw = curl4(xp, w, h)
        F_E = -(g_w * c_inv) * (Ew[0][None] * cyz + Ew[1][None] * czx + Ew[2][None] * cxy)
        dP_unproj = dP_unproj + F_E
        if mag_sign != 0.0:
            F_B = (mag_sign * g_w * c_inv) * (
                Bw[0][None] * cross4(xp, Phi, V, Px)
                + Bw[1][None] * cross4(xp, Phi, V, Py)
                + Bw[2][None] * cross4(xp, Phi, V, Pz)
            )
            dP_unproj = dP_unproj + F_B
        dw = -Ew - grad4_scalar(xp, w0, h)
        dEw = curl4(xp, Bw, h) + (m_v * m_v) * w - g_w * B_vec - gamma[None] * Ew
        dw0 = -div4(xp, w, h)
        p_abs = float(xp.sum(gamma * (V2 + xp.sum(Ew * Ew, axis=0))) * dV)
    else:
        dw0 = xp.zeros_like(w0)
        dw = xp.zeros_like(w)
        dEw = xp.zeros_like(Ew)
        p_abs = float(xp.sum(gamma * V2) * dV)

    phi2 = xp.maximum(xp.sum(Phi * Phi, axis=0), 1e-30)
    lam = (xp.sum(Phi * dP_unproj, axis=0) + xp.sum(V * P, axis=0)) / phi2
    dP = dP_unproj - lam[None] * Phi

    step_diag = None
    if compute_step_diag:
        e_kin = 0.5 * xp.sum(P * V, axis=0)
        e_grad = -0.5 * xp.sum(Phi * lapP, axis=0)
        e_mass = (m_pi * m_pi) * (1.0 - Phi[0])
        e_4 = 0.5 * k4 * ((Gxx * Gyy - Gxy * Gxy) + (Gxx * Gzz - Gxz * Gxz) + (Gyy * Gzz - Gyz * Gyz))
        if g_w != 0.0:
            e_vec = 0.5 * (
                xp.sum(Ew * Ew, axis=0) + xp.sum(Bw * Bw, axis=0)
                + (m_v * m_v) * (w0 * w0 + xp.sum(w * w, axis=0))
            )
            B0 = -(1.0 / TWO_PI2) * xp.sum(Phi * cross4(xp, Px, Py, Pz), axis=0)
            G_res = div4(xp, Ew, h) + (m_v * m_v) * w0 - g_w * B0
            g_l2 = math.sqrt(max(float(xp.sum(G_res * G_res) * dV), 0.0))
            h_def = compute_h_defect_rfft(xp, G_res, grid) if grid is not None else 0.0
        else:
            e_vec = xp.zeros_like(w0)
            g_l2 = 0.0
            h_def = 0.0
        H_val = float(xp.sum(e_kin + e_grad + e_mass + e_4 + e_vec) * dV)
        step_diag = (H_val, g_l2, h_def)

    return V, dP, dw0, dw, dEw, p_abs, eta_max, step_diag


def rk4_step(
    xp, Phi, P, w0, w, Ew, gamma, h: float, dt: float,
    k4: float = K4_P282, g_w: float = GW_P282, mag_sign: float = 1.0,
    compute_step_diag: bool = True, grid: dict[str, Any] | None = None,
):
    k1_Phi, k1_P, k1_w0, k1_w, k1_Ew, p1, m1, step_diag = compute_dyn_rhs(
        xp, Phi, P, w0, w, Ew, gamma, h, k4=k4, g_w=g_w, mag_sign=mag_sign,
        compute_step_diag=compute_step_diag, grid=grid,
    )
    k2_Phi, k2_P, k2_w0, k2_w, k2_Ew, p2, m2, _ = compute_dyn_rhs(
        xp, Phi + 0.5 * dt * k1_Phi, P + 0.5 * dt * k1_P,
        w0 + 0.5 * dt * k1_w0, w + 0.5 * dt * k1_w, Ew + 0.5 * dt * k1_Ew,
        gamma, h, k4=k4, g_w=g_w, mag_sign=mag_sign,
    )
    k3_Phi, k3_P, k3_w0, k3_w, k3_Ew, p3, m3, _ = compute_dyn_rhs(
        xp, Phi + 0.5 * dt * k2_Phi, P + 0.5 * dt * k2_P,
        w0 + 0.5 * dt * k2_w0, w + 0.5 * dt * k2_w, Ew + 0.5 * dt * k2_Ew,
        gamma, h, k4=k4, g_w=g_w, mag_sign=mag_sign,
    )
    k4_Phi, k4_P, k4_w0, k4_w, k4_Ew, p4, m4, _ = compute_dyn_rhs(
        xp, Phi + dt * k3_Phi, P + dt * k3_P,
        w0 + dt * k3_w0, w + dt * k3_w, Ew + dt * k3_Ew,
        gamma, h, k4=k4, g_w=g_w, mag_sign=mag_sign,
    )
    c = dt / 6.0
    Phi_raw = Phi + c * (k1_Phi + 2.0 * k2_Phi + 2.0 * k3_Phi + k4_Phi)
    P_raw = P + c * (k1_P + 2.0 * k2_P + 2.0 * k3_P + k4_P)
    w0_n = w0 + c * (k1_w0 + 2.0 * k2_w0 + 2.0 * k3_w0 + k4_w0)
    w_n = w + c * (k1_w + 2.0 * k2_w + 2.0 * k3_w + k4_w)
    Ew_n = Ew + c * (k1_Ew + 2.0 * k2_Ew + 2.0 * k3_Ew + k4_Ew)
    dE_abs = c * (p1 + 2.0 * p2 + 2.0 * p3 + p4)

    nrm = xp.sqrt(xp.sum(Phi_raw * Phi_raw, axis=0))
    pre_norm = float(xp.max(xp.abs(nrm - 1.0)))
    Phi_n = Phi_raw / nrm[None]
    tang = xp.sum(Phi_n * P_raw, axis=0)
    pre_tang = float(xp.max(xp.abs(tang)))
    P_n = P_raw - tang[None] * Phi_n
    return Phi_n, P_n, w0_n, w_n, Ew_n, dE_abs, pre_norm, pre_tang, max(m1, m2, m3, m4), step_diag


# =============================================================================
# 2b. Exact Fused CuPy CUDA RawKernel Accelerator (Memory-Lean Accumulator RK4)
# =============================================================================

_CUDA_D4_ROT_SRC = r"""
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

extern "C" __global__ void p282_rot_d4_pass1(
    int N, double h, double m_pi, double m_v, double k4, double g_w, double mag_sign, int has_sponge, int do_diag,
    const double* __restrict__ Phi,
    const double* __restrict__ P,
    const double* __restrict__ w0,
    const double* __restrict__ w,
    const double* __restrict__ Ew,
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
    double* __restrict__ eta_out,
    double* __restrict__ pabs_out,
    double* __restrict__ diag_H,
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

    int xm2 = pwrap(ix, -2, N), xm1 = pwrap(ix, -1, N), xp1 = pwrap(ix, 1, N), xp2 = pwrap(ix, 2, N);
    int ym2 = pwrap(iy, -2, N), ym1 = pwrap(iy, -1, N), yp1 = pwrap(iy, 1, N), yp2 = pwrap(iy, 2, N);
    int zm2 = pwrap(iz, -2, N), zm1 = pwrap(iz, -1, N), zp1 = pwrap(iz, 1, N), zp2 = pwrap(iz, 2, N);

    int ixm2 = IDX(xm2,iy,iz,N,NN), ixm1 = IDX(xm1,iy,iz,N,NN), ixp1 = IDX(xp1,iy,iz,N,NN), ixp2 = IDX(xp2,iy,iz,N,NN);
    int iym2 = IDX(ix,ym2,iz,N,NN), iym1 = IDX(ix,ym1,iz,N,NN), iyp1 = IDX(ix,yp1,iz,N,NN), iyp2 = IDX(ix,yp2,iz,N,NN);
    int izm2 = IDX(ix,iy,zm2,N,NN), izm1 = IDX(ix,iy,zm1,N,NN), izp1 = IDX(ix,iy,zp1,N,NN), izp2 = IDX(ix,iy,zp2,N,NN);

    double inv12h = 1.0 / (12.0 * h);
    double inv12h2 = 1.0 / (12.0 * h * h);

    double ph[4], pv[4], px[4], py[4], pz[4], lap[4];
    for (int a = 0; a < 4; ++a) {
        const double* pa = Phi + a * S;
        double c = pa[idx];
        ph[a] = c;
        pv[a] = P[a * S + idx];
        double fxm2 = pa[ixm2], fxm1 = pa[ixm1], fxp1 = pa[ixp1], fxp2 = pa[ixp2];
        double fym2 = pa[iym2], fym1 = pa[iym1], fyp1 = pa[iyp1], fyp2 = pa[iyp2];
        double fzm2 = pa[izm2], fzm1 = pa[izm1], fzp1 = pa[izp1], fzp2 = pa[izp2];
        px[a] = (-fxp2 + 8.0*fxp1 - 8.0*fxm1 + fxm2) * inv12h;
        py[a] = (-fyp2 + 8.0*fyp1 - 8.0*fym1 + fym2) * inv12h;
        pz[a] = (-fzp2 + 8.0*fzp1 - 8.0*fzm1 + fzm2) * inv12h;
        lap[a] = (-90.0*c
                  + 16.0*(fxp1 + fxm1 + fyp1 + fym1 + fzp1 + fzm1)
                  - (fxp2 + fxm2 + fyp2 + fym2 + fzp2 + fzm2)) * inv12h2;
    }

    double Gxx = 0.0, Gyy = 0.0, Gzz = 0.0, Gxy = 0.0, Gxz = 0.0, Gyz = 0.0;
    for (int a = 0; a < 4; ++a) {
        Gxx += px[a]*px[a]; Gyy += py[a]*py[a]; Gzz += pz[a]*pz[a];
        Gxy += px[a]*py[a]; Gxz += px[a]*pz[a]; Gyz += py[a]*pz[a];
    }

    double V[4];
    double mu = 0.0;
    if (k4 == 0.0) {
        double phi2 = ph[0]*ph[0] + ph[1]*ph[1] + ph[2]*ph[2] + ph[3]*ph[3];
        if (phi2 < 1e-30) phi2 = 1e-30;
        double dp = (ph[0]*pv[0] + ph[1]*pv[1] + ph[2]*pv[2] + ph[3]*pv[3]) / phi2;
        for (int a = 0; a < 4; ++a) V[a] = pv[a] - dp * ph[a];
    } else {
        double alpha = 1.0 + k4 * (Gxx + Gyy + Gzz);
        double s00 = alpha - k4 * Gxx, s11 = alpha - k4 * Gyy, s22 = alpha - k4 * Gzz;
        double s01 = -k4 * Gxy, s02 = -k4 * Gxz, s12 = -k4 * Gyz;
        double c00 = s11*s22 - s12*s12;
        double c01 = s02*s12 - s01*s22;
        double c02 = s01*s12 - s02*s11;
        double c11 = s00*s22 - s02*s02;
        double c12 = s01*s02 - s00*s12;
        double c22 = s00*s11 - s01*s01;
        double inv_det = 1.0 / (s00*c00 + s01*c01 + s02*c02);
        double inv_a = 1.0 / alpha;

        double b0 = 0.0, b1 = 0.0, b2 = 0.0, p0 = 0.0, p1 = 0.0, p2 = 0.0;
        for (int a = 0; a < 4; ++a) {
            b0 += px[a]*pv[a]; b1 += py[a]*pv[a]; b2 += pz[a]*pv[a];
            p0 += px[a]*ph[a]; p1 += py[a]*ph[a]; p2 += pz[a]*ph[a];
        }
        double y0 = (c00*b0 + c01*b1 + c02*b2) * inv_det;
        double y1 = (c01*b0 + c11*b1 + c12*b2) * inv_det;
        double y2 = (c02*b0 + c12*b1 + c22*b2) * inv_det;
        double z0 = (c00*p0 + c01*p1 + c02*p2) * inv_det;
        double z1 = (c01*p0 + c11*p1 + c12*p2) * inv_det;
        double z2 = (c02*p0 + c12*p1 + c22*p2) * inv_det;
        double v0[4], u0[4];
        double num = 0.0, den = 0.0;
        for (int a = 0; a < 4; ++a) {
            v0[a] = (pv[a] + k4*(y0*px[a] + y1*py[a] + y2*pz[a])) * inv_a;
            u0[a] = (ph[a] + k4*(z0*px[a] + z1*py[a] + z2*pz[a])) * inv_a;
            num += ph[a]*v0[a];
            den += ph[a]*u0[a];
        }
        mu = num / den;
        for (int a = 0; a < 4; ++a) V[a] = v0[a] - mu * u0[a];
    }

    for (int a = 0; a < 4; ++a) V_out[a * S + idx] = V[a];

    // Exact tangent-projected all-direction hyperbolicity invariant eta(x)
    double eta_val = 0.0;
    if (k4 != 0.0) {
        double phi2 = ph[0]*ph[0] + ph[1]*ph[1] + ph[2]*ph[2] + ph[3]*ph[3];
        if (phi2 < 1e-30) phi2 = 1e-30;
        double inv_n = rsqrt(phi2);
        double phat[4], X0[4], X1[4], X2[4], VT[4];
        for (int a = 0; a < 4; ++a) phat[a] = ph[a] * inv_n;
        double d0 = 0.0, d1 = 0.0, d2 = 0.0, dv = 0.0;
        for (int a = 0; a < 4; ++a) {
            d0 += phat[a]*px[a]*inv_n; d1 += phat[a]*py[a]*inv_n;
            d2 += phat[a]*pz[a]*inv_n; dv += phat[a]*V[a];
        }
        double tGxx=0, tGyy=0, tGzz=0, tGxy=0, tGxz=0, tGyz=0, tV2=0, q0=0, q1=0, q2=0;
        for (int a = 0; a < 4; ++a) {
            X0[a] = px[a]*inv_n - d0*phat[a];
            X1[a] = py[a]*inv_n - d1*phat[a];
            X2[a] = pz[a]*inv_n - d2*phat[a];
            VT[a] = V[a] - dv*phat[a];
            tGxx += X0[a]*X0[a]; tGyy += X1[a]*X1[a]; tGzz += X2[a]*X2[a];
            tGxy += X0[a]*X1[a]; tGxz += X0[a]*X2[a]; tGyz += X1[a]*X2[a];
            tV2 += VT[a]*VT[a];
            q0 += X0[a]*VT[a]; q1 += X1[a]*VT[a]; q2 += X2[a]*VT[a];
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
        double trG = Gxx + Gyy + Gzz;
        double Vdx = 0.0, Vdy = 0.0, Vdz = 0.0;
        for (int a = 0; a < 4; ++a) {
            Vdx += V[a]*px[a]; Vdy += V[a]*py[a]; Vdz += V[a]*pz[a];
        }
        double ax = trG - V2 - Gxx, ay = trG - V2 - Gyy, az = trG - V2 - Gzz;
        for (int a = 0; a < 4; ++a) {
            Kx_out[a*S + idx] = k4 * (ax*px[a] + Vdx*V[a] - Gxy*py[a] - Gxz*pz[a]);
            Ky_out[a*S + idx] = k4 * (ay*py[a] + Vdy*V[a] - Gxy*px[a] - Gyz*pz[a]);
            Kz_out[a*S + idx] = k4 * (az*pz[a] + Vdz*V[a] - Gxz*px[a] - Gyz*py[a]);
        }
    }

    double gam_v = has_sponge ? gamma[idx] : 0.0;
    double dp_u[4];
    for (int a = 0; a < 4; ++a) dp_u[a] = lap[a] + (mu - gam_v) * V[a];
    dp_u[0] += m_pi * m_pi;

    double Bwx = 0.0, Bwy = 0.0, Bwz = 0.0;
    double Ewx = Ew[idx], Ewy = Ew[S + idx], Ewz = Ew[2*S + idx];
    if (g_w != 0.0) {
        const double* wx = w;
        const double* wy = w + S;
        const double* wz = w + 2*S;
        Bwx = d4_y(wz, ix, iy, iz, N, NN, inv12h) - d4_z(wy, ix, iy, iz, N, NN, inv12h);
        Bwy = d4_z(wx, ix, iy, iz, N, NN, inv12h) - d4_x(wz, ix, iy, iz, N, NN, inv12h);
        Bwz = d4_x(wy, ix, iy, iz, N, NN, inv12h) - d4_y(wx, ix, iy, iz, N, NN, inv12h);
        Bw_out[idx] = Bwx; Bw_out[S + idx] = Bwy; Bw_out[2*S + idx] = Bwz;

        dw0_out[idx] = -(d4_x(wx, ix, iy, iz, N, NN, inv12h) + d4_y(wy, ix, iy, iz, N, NN, inv12h) + d4_z(wz, ix, iy, iz, N, NN, inv12h));
        dw_out[idx]       = -Ewx - d4_x(w0, ix, iy, iz, N, NN, inv12h);
        dw_out[S + idx]   = -Ewy - d4_y(w0, ix, iy, iz, N, NN, inv12h);
        dw_out[2*S + idx] = -Ewz - d4_z(w0, ix, iy, iz, N, NN, inv12h);

        double cyz[4], czx[4], cxy[4];
        cross4_dev(ph, py, pz, cyz);
        cross4_dev(ph, pz, px, czx);
        cross4_dev(ph, px, py, cxy);
        const double c_inv = 0.05066059182116889;
        double Bx = 0.0, By = 0.0, Bz = 0.0;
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
            cross4_dev(ph, V, px, cvx);
            cross4_dev(ph, V, py, cvy);
            cross4_dev(ph, V, pz, cvz);
            double facB = mag_sign * g_w * c_inv;
            for (int a = 0; a < 4; ++a) dp_u[a] += facB * (Bwx*cvx[a] + Bwy*cvy[a] + Bwz*cvz[a]);
        }
        if (has_sponge) pabs_out[idx] = gam_v * (V2 + Ewx*Ewx + Ewy*Ewy + Ewz*Ewz);
    } else {
        dw0_out[idx] = 0.0;
        dw_out[idx] = 0.0; dw_out[S + idx] = 0.0; dw_out[2*S + idx] = 0.0;
        if (has_sponge) pabs_out[idx] = gam_v * V2;
    }

    for (int a = 0; a < 4; ++a) dP_part[a*S + idx] = dp_u[a];

    if (do_diag) {
        double e_kin = 0.5 * (pv[0]*V[0] + pv[1]*V[1] + pv[2]*V[2] + pv[3]*V[3]);
        double e_grad = -0.5 * (ph[0]*lap[0] + ph[1]*lap[1] + ph[2]*lap[2] + ph[3]*lap[3]);
        double e_mass = (m_pi*m_pi) * (1.0 - ph[0]);
        double e_4 = 0.5 * k4 * ((Gxx*Gyy - Gxy*Gxy) + (Gxx*Gzz - Gxz*Gxz) + (Gyy*Gzz - Gyz*Gyz));
        double e_vec = 0.0;
        double gres = 0.0;
        if (g_w != 0.0) {
            double w0v = w0[idx];
            double wxv = w[idx], wyv = w[S + idx], wzv = w[2*S + idx];
            e_vec = 0.5 * (Ewx*Ewx + Ewy*Ewy + Ewz*Ewz + Bwx*Bwx + Bwy*Bwy + Bwz*Bwz
                           + (m_v*m_v) * (w0v*w0v + wxv*wxv + wyv*wyv + wzv*wzv));
            double cxyz[4];
            cross4_dev(px, py, pz, cxyz);
            const double c_inv = 0.05066059182116889;
            double B0 = -c_inv * (ph[0]*cxyz[0] + ph[1]*cxyz[1] + ph[2]*cxyz[2] + ph[3]*cxyz[3]);
            double divE = d4_x(Ew, ix, iy, iz, N, NN, inv12h)
                        + d4_y(Ew + S, ix, iy, iz, N, NN, inv12h)
                        + d4_z(Ew + 2*S, ix, iy, iz, N, NN, inv12h);
            gres = divE + (m_v*m_v)*w0v - g_w * B0;
        }
        diag_H[idx] = e_kin + e_grad + e_mass + e_4 + e_vec;
        diag_G[idx] = gres;
    }
}

extern "C" __global__ void p282_rot_d4_pass2(
    int N, double h, double m_v, double k4, double g_w, int has_sponge,
    const double* __restrict__ Phi,
    const double* __restrict__ P,
    const double* __restrict__ V,
    const double* __restrict__ dP_part,
    const double* __restrict__ Kx,
    const double* __restrict__ Ky,
    const double* __restrict__ Kz,
    const double* __restrict__ w,
    const double* __restrict__ Ew,
    const double* __restrict__ Bw,
    const double* __restrict__ Bvec,
    const double* __restrict__ gamma,
    double* __restrict__ dP_out,
    double* __restrict__ dEw_out
) {
    int NN = N * N;
    int S = NN * N;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= S) return;
    int iz = idx % N;
    int t = idx / N;
    int iy = t % N;
    int ix = t / N;
    double inv12h = 1.0 / (12.0 * h);

    double ph[4], dp_u[4];
    double phi2 = 0.0, num = 0.0;
    for (int a = 0; a < 4; ++a) {
        int off = a * S;
        double c = Phi[off + idx];
        ph[a] = c;
        phi2 += c * c;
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
        const double* Bwx = Bw;
        const double* Bwy = Bw + S;
        const double* Bwz = Bw + 2*S;
        double mv2 = m_v * m_v;
        double gam_v = has_sponge ? gamma[idx] : 0.0;
        dEw_out[idx]       = (d4_y(Bwz, ix, iy, iz, N, NN, inv12h) - d4_z(Bwy, ix, iy, iz, N, NN, inv12h)) + mv2*w[idx]       - g_w*Bvec[idx]       - gam_v*Ew[idx];
        dEw_out[S + idx]   = (d4_z(Bwx, ix, iy, iz, N, NN, inv12h) - d4_x(Bwz, ix, iy, iz, N, NN, inv12h)) + mv2*w[S + idx]   - g_w*Bvec[S + idx]   - gam_v*Ew[S + idx];
        dEw_out[2*S + idx] = (d4_x(Bwy, ix, iy, iz, N, NN, inv12h) - d4_y(Bwx, ix, iy, iz, N, NN, inv12h)) + mv2*w[2*S + idx] - g_w*Bvec[2*S + idx] - gam_v*Ew[2*S + idx];
    } else {
        dEw_out[idx] = 0.0; dEw_out[S + idx] = 0.0; dEw_out[2*S + idx] = 0.0;
    }
}
extern "C" __global__ void p282_rot_rk4_axpy_acc(
    int n_tot, double w_acc, double a_tmp, int init_acc,
    const double* __restrict__ y,
    const double* __restrict__ k,
    double* __restrict__ acc,
    double* __restrict__ tmp
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_tot) return;
    double kv = k[idx];
    if (init_acc) acc[idx] = w_acc * kv;
    else acc[idx] += w_acc * kv;
    if (a_tmp != 0.0) tmp[idx] = y[idx] + a_tmp * kv;
}

extern "C" __global__ void p282_rot_rk4_finish_scalar(
    int n_tot, double c,
    double* __restrict__ y,
    const double* __restrict__ acc
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_tot) return;
    y[idx] += c * acc[idx];
}

extern "C" __global__ void p282_rot_rk4_finish_s3(
    int S, double c,
    double* __restrict__ Phi,
    double* __restrict__ P,
    const double* __restrict__ acc_Phi,
    const double* __restrict__ acc_P,
    double* __restrict__ err_norm,
    double* __restrict__ err_tang
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= S) return;
    double ph[4], pv[4];
    double n2 = 0.0;
    for (int a = 0; a < 4; ++a) {
        int off = a * S + idx;
        ph[a] = Phi[off] + c * acc_Phi[off];
        pv[a] = P[off] + c * acc_P[off];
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

_CUDA_D4_ROT_MOD = None


def _get_cuda_d4_rot_kernels():
    global _CUDA_D4_ROT_MOD
    if _CUDA_D4_ROT_MOD is None:
        _CUDA_D4_ROT_MOD = cp.RawModule(code=_CUDA_D4_ROT_SRC)
    return (
        _CUDA_D4_ROT_MOD.get_function("p282_rot_d4_pass1"),
        _CUDA_D4_ROT_MOD.get_function("p282_rot_d4_pass2"),
        _CUDA_D4_ROT_MOD.get_function("p282_rot_rk4_axpy_acc"),
        _CUDA_D4_ROT_MOD.get_function("p282_rot_rk4_finish_scalar"),
        _CUDA_D4_ROT_MOD.get_function("p282_rot_rk4_finish_s3"),
    )


class RK4RotCudaWorkspace:
    """Memory-lean zero-allocation accumulator RK4 workspace for fused CUDA D4 steps."""

    def __init__(self, N: int):
        self.N = int(N)
        self.S = self.N ** 3
        self.k1, self.k2, self.k_axpy, self.k_fin_sc, self.k_fin_s3 = _get_cuda_d4_rot_kernels()
        self.dP_part = cp.empty((4, N, N, N), dtype=cp.float64)
        self.Kx = cp.empty((4, N, N, N), dtype=cp.float64)
        self.Ky = cp.empty((4, N, N, N), dtype=cp.float64)
        self.Kz = cp.empty((4, N, N, N), dtype=cp.float64)
        self.Bw = cp.empty((3, N, N, N), dtype=cp.float64)
        self.Bvec = cp.empty((3, N, N, N), dtype=cp.float64)
        self.eta = cp.empty((N, N, N), dtype=cp.float64)
        self.pabs = cp.empty((N, N, N), dtype=cp.float64)
        self.diag_H = cp.empty((N, N, N), dtype=cp.float64)
        self.diag_G = cp.empty((N, N, N), dtype=cp.float64)
        self.err_norm = cp.empty((N, N, N), dtype=cp.float64)
        self.err_tang = cp.empty((N, N, N), dtype=cp.float64)
        self.k_Phi = cp.empty((4, N, N, N), dtype=cp.float64)
        self.k_P = cp.empty((4, N, N, N), dtype=cp.float64)
        self.k_w0 = cp.empty((N, N, N), dtype=cp.float64)
        self.k_w = cp.empty((3, N, N, N), dtype=cp.float64)
        self.k_Ew = cp.empty((3, N, N, N), dtype=cp.float64)

        self.acc_Phi = cp.empty((4, N, N, N), dtype=cp.float64)
        self.acc_P = cp.empty((4, N, N, N), dtype=cp.float64)
        self.acc_w0 = cp.empty((N, N, N), dtype=cp.float64)
        self.acc_w = cp.empty((3, N, N, N), dtype=cp.float64)
        self.acc_Ew = cp.empty((3, N, N, N), dtype=cp.float64)

        self.tmp_Phi = cp.empty((4, N, N, N), dtype=cp.float64)
        self.tmp_P = cp.empty((4, N, N, N), dtype=cp.float64)
        self.tmp_w0 = cp.empty((N, N, N), dtype=cp.float64)
        self.tmp_w = cp.empty((3, N, N, N), dtype=cp.float64)
        self.tmp_Ew = cp.empty((3, N, N, N), dtype=cp.float64)

    def _axpy_stage(self, Phi, P, w0, w, Ew, w_acc: float, a_tmp: float, init_acc: int):
        threads = 256
        for y, k, acc, tmp, mult in (
            (Phi, self.k_Phi, self.acc_Phi, self.tmp_Phi, 4),
            (P, self.k_P, self.acc_P, self.tmp_P, 4),
            (w0, self.k_w0, self.acc_w0, self.tmp_w0, 1),
            (w, self.k_w, self.acc_w, self.tmp_w, 3),
            (Ew, self.k_Ew, self.acc_Ew, self.tmp_Ew, 3),
        ):
            nt = mult * self.S
            self.k_axpy(((nt + threads - 1) // threads,), (threads,), (nt, w_acc, a_tmp, init_acc, y, k, acc, tmp))

    def eval_rhs(
        self, Phi, P, w0, w, Ew, gamma, h: float, k4: float, g_w: float, mag_sign: float,
        has_sponge: bool, do_diag: bool, grid: dict[str, Any] | None = None,
    ):
        Phi = cp.ascontiguousarray(Phi)
        P = cp.ascontiguousarray(P)
        w0 = cp.ascontiguousarray(w0)
        w = cp.ascontiguousarray(w)
        Ew = cp.ascontiguousarray(Ew)
        gamma = cp.ascontiguousarray(gamma)
        threads = 256
        blocks = (self.S + threads - 1) // threads
        self.k1(
            (blocks,), (threads,),
            (
                self.N, float(h), float(M_PI), float(M_V), float(k4), float(g_w), float(mag_sign),
                int(has_sponge), int(do_diag),
                Phi, P, w0, w, Ew, gamma,
                self.k_Phi, self.dP_part, self.Kx, self.Ky, self.Kz,
                self.Bw, self.Bvec, self.k_w0, self.k_w, self.eta, self.pabs,
                self.diag_H, self.diag_G,
            ),
        )
        self.k2(
            (blocks,), (threads,),
            (
                self.N, float(h), float(M_V), float(k4), float(g_w), int(has_sponge),
                Phi, P, self.k_Phi, self.dP_part, self.Kx, self.Ky, self.Kz,
                w, Ew, self.Bw, self.Bvec, gamma,
                self.k_P, self.k_Ew,
            ),
        )
        dV = h**3
        eta_max = float(cp.max(self.eta))
        p_abs = float(cp.sum(self.pabs) * dV) if has_sponge else 0.0
        sdiag = None
        if do_diag:
            H_val = float(cp.sum(self.diag_H) * dV)
            if g_w != 0.0:
                g_l2 = math.sqrt(max(float(cp.sum(self.diag_G * self.diag_G) * dV), 0.0))
                h_def = compute_h_defect_rfft(cp, self.diag_G, grid) if grid is not None else 0.0
            else:
                g_l2 = 0.0
                h_def = 0.0
            sdiag = (H_val, g_l2, h_def)
        return p_abs, eta_max, sdiag

    def step(
        self, Phi, P, w0, w, Ew, gamma, h: float, dt: float,
        has_sponge: bool, grid: dict[str, Any],
        k4: float = K4_P282, g_w: float = GW_P282, mag_sign: float = 1.0, compute_step_diag: bool = True,
    ):
        hdt = 0.5 * dt
        p1, m1, sdiag = self.eval_rhs(Phi, P, w0, w, Ew, gamma, h, k4, g_w, mag_sign, has_sponge, compute_step_diag, grid)
        self._axpy_stage(Phi, P, w0, w, Ew, 1.0, hdt, 1)

        p2, m2, _ = self.eval_rhs(self.tmp_Phi, self.tmp_P, self.tmp_w0, self.tmp_w, self.tmp_Ew, gamma, h, k4, g_w, mag_sign, has_sponge, False)
        self._axpy_stage(Phi, P, w0, w, Ew, 2.0, hdt, 0)

        p3, m3, _ = self.eval_rhs(self.tmp_Phi, self.tmp_P, self.tmp_w0, self.tmp_w, self.tmp_Ew, gamma, h, k4, g_w, mag_sign, has_sponge, False)
        self._axpy_stage(Phi, P, w0, w, Ew, 2.0, dt, 0)

        p4, m4, _ = self.eval_rhs(self.tmp_Phi, self.tmp_P, self.tmp_w0, self.tmp_w, self.tmp_Ew, gamma, h, k4, g_w, mag_sign, has_sponge, False)
        self._axpy_stage(Phi, P, w0, w, Ew, 1.0, 0.0, 0)

        c = dt / 6.0
        threads = 256
        self.k_fin_s3(((self.S + threads - 1) // threads,), (threads,), (self.S, c, Phi, P, self.acc_Phi, self.acc_P, self.err_norm, self.err_tang))
        for y, acc, mult in ((w0, self.acc_w0, 1), (w, self.acc_w, 3), (Ew, self.acc_Ew, 3)):
            nt = mult * self.S
            self.k_fin_sc(((nt + threads - 1) // threads,), (threads,), (nt, c, y, acc))

        dE_abs = c * (p1 + 2.0 * p2 + 2.0 * p3 + p4)
        pre_norm = float(cp.max(self.err_norm))
        pre_tang = float(cp.max(self.err_tang))
        return Phi, P, w0, w, Ew, dE_abs, pre_norm, pre_tang, max(m1, m2, m3, m4), sdiag


# =============================================================================
# 3. 2D-to-3D Smooth Periodic Rotating Soliton Initialization & Observables
# =============================================================================

def init_rot_3d(
    xp,
    ev: AxialP282Evaluator,
    grid: dict[str, Any],
    gamma_max: float = 0.0,
    delta_shear: float = 0.0,
    tor_sign: float = 1.0,
    k4: float = K4_P282,
    g_w: float = GW_P282,
):
    """Build smooth 27-image periodic rotating P282 initial state with exact discrete Gauss & Proca."""
    N, L, h = grid["N"], grid["L"], grid["h"]
    c1 = -0.5 * L + (np.arange(N, dtype=np.float64) + 0.5) * h
    X, Y, Z = np.meshgrid(c1, c1, c1, indexing="ij")
    R = np.sqrt(X * X + Y * Y + Z * Z)

    r_in = 0.75 * 0.5 * L
    r_out = 0.5 * L
    if gamma_max > 0.0:
        s = np.clip((R - r_in) / (r_out - r_in), 0.0, 1.0)
        gamma_np = gamma_max * s * s
    else:
        gamma_np = np.zeros_like(R)

    ex = math.exp(+delta_shear)
    ey = math.exp(-delta_shear)

    # Sum 27 periodic lattice images smoothly in (sigma - 1, pi_x, pi_y, pi_z)
    sig_sum = np.ones((N, N, N), dtype=np.float64)
    px_sum = np.zeros((N, N, N), dtype=np.float64)
    py_sum = np.zeros((N, N, N), dtype=np.float64)
    pz_sum = np.zeros((N, N, N), dtype=np.float64)
    for ix in (-1, 0, 1):
        Xs = ex * (X - ix * L)
        for iy in (-1, 0, 1):
            Ys = ey * (Y - iy * L)
            for iz in (-1, 0, 1):
                Zs = Z - iz * L
                sig_i, px_i, py_i, pz_i = ev.eval_cartesian(Xs, Ys, Zs)
                sig_sum += (sig_i - 1.0)
                px_sum += px_i
                py_sum += py_i
                pz_sum += pz_i

    Phi_np = np.stack([sig_sum, px_sum, py_sum, pz_sum], axis=0)
    Phi_np /= np.sqrt(np.sum(Phi_np * Phi_np, axis=0, keepdims=True))

    # T_3 Phi = (0, +Phi_2, -Phi_1, 0) so Phi_1+iPhi_2 rotates as exp(-i Omega t)
    V_np = ev.Omega * np.stack([np.zeros_like(sig_sum), Phi_np[2], -Phi_np[1], np.zeros_like(sig_sum)], axis=0)

    Phi = xp.asarray(Phi_np)
    V = xp.asarray(V_np)
    gamma = xp.asarray(gamma_np)

    Px, Py, Pz = grad4_vec(xp, Phi, h)
    P = proj_tangent(xp, Phi, apply_M_local(xp, Px, Py, Pz, V, k4))

    c_inv = 1.0 / TWO_PI2
    B0 = -c_inv * xp.sum(Phi * cross4(xp, Px, Py, Pz), axis=0)
    w0 = apply_G_scalar(xp, g_w * B0, grid)
    Ew = -grad4_scalar(xp, w0, h)

    cyz = cross4(xp, Phi, Py, Pz)
    czx = cross4(xp, Phi, Pz, Px)
    cxy = cross4(xp, Phi, Px, Py)
    B_vec = xp.stack((
        -c_inv * xp.sum(V * cyz, axis=0),
        -c_inv * xp.sum(V * czx, axis=0),
        -c_inv * xp.sum(V * cxy, axis=0),
    ), axis=0)
    w = tor_sign * apply_proca_vec_inv(xp, g_w * B_vec, grid)
    return Phi, P, w0, w, Ew, gamma


def _zero_in_convex_hull_4(verts_4x4: np.ndarray) -> bool:
    A_eq = np.vstack([verts_4x4, np.ones((1, 4))])
    b_eq = np.array([0.0, 0.0, 0.0, 0.0, 1.0])
    res = linprog(np.zeros(4), A_eq=A_eq, b_eq=b_eq, bounds=(0.0, 1.0), method="highs")
    return bool(res.success)


def degree_and_hemisphere_cert(Phi_arr) -> tuple[list[int], int]:
    """Exact conforming periodic 6-tetrahedra-per-cell degree on S^3 (GPU-culled when CuPy)."""
    on_gpu = HAS_CUPY and isinstance(Phi_arr, cp.ndarray)
    xp_l = cp if on_gpu else np
    N = int(Phi_arr.shape[1])
    p0 = Phi_arr[0]

    def _gather_cells(idx_xp):
        if len(idx_xp) == 0:
            return None
        # Gather all 8 corners for candidate cells on GPU -> tiny CPU array (n_cand, 8, 4)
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
    corners_nv = _gather_cells(xp_l.argwhere(non_triv))
    ambig = 0
    if corners_nv is not None:
        for t in range(6):
            A = np.transpose(corners_nv[:, TETRA[t], :], (0, 2, 1))
            dots = np.einsum("na,nam->nm", np.sum(A, axis=2), A)
            for bi in np.argwhere(np.min(dots, axis=1) <= 0.0)[:, 0]:
                if _zero_in_convex_hull_4(A[bi]):
                    ambig += 1

    degs: list[int] = []
    for q in DEGREE_TARGETS:
        q0_cut = max(float(q[0]), 0.0)
        cand = xp_l.zeros((N, N, N), dtype=bool)
        for b_idx in range(8):
            di, dj, dk = b_idx & 1, (b_idx >> 1) & 1, b_idx >> 2
            cand |= (xp_l.roll(xp_l.roll(xp_l.roll(p0, -di, axis=0), -dj, axis=1), -dk, axis=2) <= q0_cut + 1e-12)
        corners_c = _gather_cells(xp_l.argwhere(cand))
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


def eval_rot_snapshot(
    xp, t: float, Phi, P, w0, w, Ew, Phi0, E_abs: float, Omega_ref: float,
    grid: dict[str, Any], pre_norm_int: float, pre_tang_int: float,
    H0: float | None, src0_norm: float | None,
    k4: float = K4_P282, g_w: float = GW_P282, m_pi: float = M_PI, m_v: float = M_V,
) -> tuple[dict[str, Any], float]:
    """Evaluate exact M13.6 snapshot observables matching m13_6_replay.py schema."""
    h, dV = grid["h"], grid["dV"]
    Px, Py, Pz = grad4_vec(xp, Phi, h)
    V, _, Gxx, Gyy, Gzz, Gxy, Gxz, Gyz = solve_M_tangent(xp, Phi, Px, Py, Pz, P, k4)
    eta_now = compute_eta_all_direction(xp, Phi, V, Px, Py, Pz, k4)

    c_inv = 1.0 / TWO_PI2
    B0 = -c_inv * xp.sum(Phi * cross4(xp, Px, Py, Pz), axis=0)
    lapP = lap4_vec(xp, Phi, h)
    Bw = curl4(xp, w, h)

    e_kin = 0.5 * xp.sum(P * V, axis=0)
    e_grad = -0.5 * xp.sum(Phi * lapP, axis=0)
    e_mass = (m_pi * m_pi) * (1.0 - Phi[0])
    e_4 = 0.5 * k4 * ((Gxx * Gyy - Gxy * Gxy) + (Gxx * Gzz - Gxz * Gxz) + (Gyy * Gzz - Gyz * Gyz))
    e_vec = 0.5 * (
        xp.sum(Ew * Ew, axis=0) + xp.sum(Bw * Bw, axis=0)
        + (m_v * m_v) * (w0 * w0 + xp.sum(w * w, axis=0))
    )
    H_tot = float(xp.sum(e_kin + e_grad + e_mass + e_4 + e_vec) * dV)
    H0_eff = H_tot if H0 is None else H0

    # Canonical isospin charge Q = Q_{pi+E4} + Q_tor with T_3 Phi = (0, +Phi_2, -Phi_1, 0)
    TPhi = xp.stack((xp.zeros_like(Phi[0]), Phi[2], -Phi[1], xp.zeros_like(Phi[0])), axis=0)
    Q_pi_e4 = float(xp.sum(P * TPhi) * dV)
    cyz = cross4(xp, Phi, Py, Pz)
    czx = cross4(xp, Phi, Pz, Px)
    cxy = cross4(xp, Phi, Px, Py)
    j_iso = xp.stack((
        -c_inv * xp.sum(TPhi * cyz, axis=0),
        -c_inv * xp.sum(TPhi * czx, axis=0),
        -c_inv * xp.sum(TPhi * cxy, axis=0),
    ), axis=0)
    Q_tor = float(g_w * xp.sum(w * j_iso) * dV)
    Q_tot = Q_pi_e4 + Q_tor
    R_routh = H_tot - Omega_ref * Q_tot
    B_tot = float(xp.sum(B0) * dV)

    # Direct complex overlap C(t) = int (Phi_1(0) - i Phi_2(0))(Phi_1(t) + i Phi_2(t)) d^3x
    C_re = float(xp.sum(Phi0[1] * Phi[1] + Phi0[2] * Phi[2]) * dV)
    C_im = float(xp.sum(Phi0[1] * Phi[2] - Phi0[2] * Phi[1]) * dV)
    phase = math.atan2(C_im, C_re)

    # Co-rotating shape residual relative to R(phase) Phi(0)
    cp_v, sp_v = math.cos(phase), math.sin(phase)
    d0 = Phi[0] - Phi0[0]
    d1 = Phi[1] - (cp_v * Phi0[1] - sp_v * Phi0[2])
    d2 = Phi[2] - (sp_v * Phi0[1] + cp_v * Phi0[2])
    d3 = Phi[3] - Phi0[3]
    shape_l2 = math.sqrt(max(float(xp.sum(d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3) * dV), 0.0))

    # Nonaxisymmetric m=2 quadrupole norm
    pi_p2 = Phi[1] * Phi[1] + Phi[2] * Phi[2]
    p2_tot = float(xp.sum(pi_p2) * dV)
    m2_re = float(xp.sum(pi_p2 * grid["c2phi"]) * dV)
    m2_im = float(xp.sum(pi_p2 * grid["s2phi"]) * dV)
    m2_quad_norm = math.hypot(m2_re, m2_im) / max(p2_tot, 1e-12)

    # Discrete Gauss residual & exact quadratic defect energy fraction
    G_res = div4(xp, Ew, h) + (m_v * m_v) * w0 - g_w * B0
    g_l2 = math.sqrt(max(float(xp.sum(G_res * G_res) * dV), 0.0))
    src_cur = math.sqrt(max(float(xp.sum((g_w * B0) ** 2) * dV), 0.0))
    src0 = src_cur if src0_norm is None else src0_norm
    gauss_abs_rel0 = g_l2 / max(src0, 1e-30)
    H_defect = compute_h_defect_rfft(xp, G_res, grid)
    H_defect_frac = H_defect / max(H0_eff, 1e-30)

    degs, ambig = degree_and_hemisphere_cert(Phi)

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
        "phase_unwrapped": float(phase),  # updated by caller
        "phase_err": 0.0,                 # updated by caller
        "shape_l2": float(shape_l2),
        "m2_quad_norm": float(m2_quad_norm),
        "gauss_abs_rel0": float(gauss_abs_rel0),
        "H_defect_frac": float(H_defect_frac),
        "eta_max": float(eta_now),
        "pre_norm_max": float(pre_norm_int),
        "pre_tang_max": float(pre_tang_int),
    }
    return row, src0


# =============================================================================
# 4. Pre-Execution Unit Tests (G1)
# =============================================================================

def run_unit_tests(ev: AxialP282Evaluator, omega_ref: float, backend: str = "auto") -> dict[str, Any]:
    """
    Execute all G1 pre-execution unit tests:
      1. Semidiscrete energy conservation |dH/dt| / H < 1e-11
      2. Direct compute_dyn_rhs O(h^4) magnetic F_B order >= 3.5 + drop (>0.50) & flip (>1.50)
      3. 2D-to-3D consumer reconstruction on R1 (96^3, L=6.0): |B_3d - 1| < 0.02 & init Gauss < 1e-12
      4. Analytic sub-pion hyperbolicity bound eta <= k4 * Omega^2 + Parseval H_defect parity
      5. Fused CUDA RawKernel vs Python RHS parity < 1e-13 (when CuPy active)
    """
    t0 = time.perf_counter()
    xp = get_xp(backend)

    # --- Test 1: Semidiscrete |dH/dt| / H < 1e-11 on 24^3 ---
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
    V_raw = xp.stack((
        0.12 * xp.sin(k * (X - Y) + 0.2),
        0.18 * xp.cos(k * Z - 0.4) * xp.sin(k * X + 0.1),
        -0.15 * xp.sin(k * Y + 0.6) * xp.cos(k * Z),
        0.14 * xp.cos(k * (X + Z) - 0.3),
    ), axis=0)
    V_in = proj_tangent(xp, Phi, V_raw)
    Px, Py, Pz = grad4_vec(xp, Phi, h24)
    P = proj_tangent(xp, Phi, apply_M_local(xp, Px, Py, Pz, V_in, K4_P282))
    w = xp.stack((
        0.09 * xp.sin(k * Y + 0.2) * xp.cos(k * Z - 0.3),
        -0.08 * xp.cos(k * X - 0.1) * xp.sin(k * Z + 0.5),
        0.11 * xp.sin(k * X + 0.4) * xp.cos(k * Y + 0.2),
    ), axis=0)
    dw_dt = xp.stack((
        0.05 * xp.cos(k * (Y + Z)),
        -0.04 * xp.sin(k * (X - Z)),
        0.06 * xp.cos(k * (X + Y)),
    ), axis=0)
    B0 = -(1.0 / TWO_PI2) * xp.sum(Phi * cross4(xp, Px, Py, Pz), axis=0)
    w0 = apply_G_scalar(xp, GW_P282 * B0 + div4(xp, dw_dt, h24), g24)
    Ew = -grad4_scalar(xp, w0, h24) - dw_dt
    gam0 = xp.zeros((N24, N24, N24), dtype=xp.float64)

    V_rhs, dP, dw0, dw_rhs, dEw, _, _, sdiag = compute_dyn_rhs(
        xp, Phi, P, w0, w, Ew, gam0, h24, k4=K4_P282, g_w=GW_P282, mag_sign=1.0,
        compute_step_diag=True, grid=g24,
    )
    H_val = sdiag[0]
    Vx, Vy, Vz = grad4_vec(xp, V_rhs, h24)
    V2 = xp.sum(V_rhs * V_rhs, axis=0)
    Gxx = xp.sum(Px * Px, axis=0)
    Gyy = xp.sum(Py * Py, axis=0)
    Gzz = xp.sum(Pz * Pz, axis=0)
    Gxy = xp.sum(Px * Py, axis=0)
    Gxz = xp.sum(Px * Pz, axis=0)
    Gyz = xp.sum(Py * Pz, axis=0)
    trG = Gxx + Gyy + Gzz

    dH_kin = float(xp.sum(V_rhs * dP) * dV24) - K4_P282 * float(
        xp.sum(
            V2 * (xp.sum(Px * Vx, axis=0) + xp.sum(Py * Vy, axis=0) + xp.sum(Pz * Vz, axis=0))
            - xp.sum(V_rhs * Px, axis=0) * xp.sum(V_rhs * Vx, axis=0)
            - xp.sum(V_rhs * Py, axis=0) * xp.sum(V_rhs * Vy, axis=0)
            - xp.sum(V_rhs * Pz, axis=0) * xp.sum(V_rhs * Vz, axis=0)
        ) * dV24
    )
    dH_2 = float(-xp.sum(V_rhs * lap4_vec(xp, Phi, h24)) * dV24)
    dH_0 = float(-MPI2 * xp.sum(V_rhs[0]) * dV24)
    dH_4 = K4_P282 * float(
        xp.sum(
            ((trG - Gxx)[None] * Px - Gxy[None] * Py - Gxz[None] * Pz) * Vx
            + ((trG - Gyy)[None] * Py - Gxy[None] * Px - Gyz[None] * Pz) * Vy
            + ((trG - Gzz)[None] * Pz - Gxz[None] * Px - Gyz[None] * Py) * Vz
        ) * dV24
    )
    Bw = curl4(xp, w, h24)
    dBw = curl4(xp, dw_rhs, h24)
    dH_w = float(
        xp.sum(
            xp.sum(Ew * dEw, axis=0) + xp.sum(Bw * dBw, axis=0)
            + MV2 * (w0 * dw0 + xp.sum(w * dw_rhs, axis=0))
        ) * dV24
    )
    dH_dt_rel = abs(dH_kin + dH_2 + dH_0 + dH_4 + dH_w) / max(abs(H_val), 1e-30)

    # Parseval rFFT H_defect parity check against full ifftn
    G_test = xp.sin(k * X + 0.1) * xp.cos(2.0 * k * Y - 0.3) + 0.5 * xp.cos(k * Z)
    hd_rfft = compute_h_defect_rfft(xp, G_test, g24)
    hd_full = 0.5 * float(xp.sum(G_test * apply_G_scalar(xp, G_test, g24)) * dV24)
    parseval_err = abs(hd_rfft - hd_full) / max(abs(hd_full), 1e-30)

    # Woodbury M_T^-1 vs exact dense 5x5 KKT solve check on sampled sites of 24^3
    V_wb, _, _, _, _, _, _, _ = solve_M_tangent(xp, Phi, Px, Py, Pz, P, K4_P282)
    Phi_np = to_numpy(Phi)
    Px_np, Py_np, Pz_np = to_numpy(Px), to_numpy(Py), to_numpy(Pz)
    P_np, V_wb_np = to_numpy(P), to_numpy(V_wb)
    woodbury_vs_dense_err = 0.0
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
                woodbury_vs_dense_err = max(woodbury_vs_dense_err, float(np.max(np.abs(V_wb_np[:, ii, jj, kk] - sol_kkt))))

    # --- Test 2: Direct compute_dyn_rhs O(h^4) magnetic F_B order + drop/flip mutations ---
    mag_errs: list[float] = []
    mut_drop_err = 0.0
    mut_flip_err = 0.0
    for N_m in (16, 32):
        L_m = 4.0
        g_m = make_grid(xp, N_m, L_m)
        hm = g_m["h"]
        Xm, Ym, Zm = g_m["X"], g_m["Y"], g_m["Z"]
        km = 2.0 * math.pi / L_m
        u0 = xp.full_like(Xm, 1.5)
        u1 = 0.35 * xp.sin(km * Xm + 0.2) * xp.cos(km * Ym)
        u2 = 0.30 * xp.cos(km * Ym - 0.3) * xp.sin(km * Zm)
        u3 = 0.28 * xp.sin(km * Zm + 0.5) * xp.cos(km * Xm)
        u_vec = xp.stack((u0, u1, u2, u3), axis=0)
        u_nrm = xp.sqrt(xp.sum(u_vec * u_vec, axis=0))
        Phi_m = u_vec / u_nrm[None]

        du_dx = xp.stack((
            xp.zeros_like(Xm),
            0.35 * km * xp.cos(km * Xm + 0.2) * xp.cos(km * Ym),
            xp.zeros_like(Xm),
            -0.28 * km * xp.sin(km * Zm + 0.5) * xp.sin(km * Xm),
        ), axis=0)
        du_dy = xp.stack((
            xp.zeros_like(Xm),
            -0.35 * km * xp.sin(km * Xm + 0.2) * xp.sin(km * Ym),
            -0.30 * km * xp.sin(km * Ym - 0.3) * xp.sin(km * Zm),
            xp.zeros_like(Xm),
        ), axis=0)
        du_dz = xp.stack((
            xp.zeros_like(Xm),
            xp.zeros_like(Xm),
            0.30 * km * xp.cos(km * Ym - 0.3) * xp.cos(km * Zm),
            0.28 * km * xp.cos(km * Zm + 0.5) * xp.cos(km * Xm),
        ), axis=0)
        Px_ex = proj_tangent(xp, Phi_m, du_dx / u_nrm[None])
        Py_ex = proj_tangent(xp, Phi_m, du_dy / u_nrm[None])
        Pz_ex = proj_tangent(xp, Phi_m, du_dz / u_nrm[None])

        Vm_raw = xp.stack((
            0.10 * xp.sin(km * (Xm + Ym)),
            0.20 * xp.cos(km * Zm - 0.2),
            -0.18 * xp.sin(km * Xm + 0.4),
            0.16 * xp.cos(km * Ym + 0.1),
        ), axis=0)
        Vm = proj_tangent(xp, Phi_m, Vm_raw)
        Px_fd, Py_fd, Pz_fd = grad4_vec(xp, Phi_m, hm)
        Pm = proj_tangent(xp, Phi_m, apply_M_local(xp, Px_fd, Py_fd, Pz_fd, Vm, K4_P282))

        wm = xp.stack((
            0.25 * xp.sin(km * Ym) * xp.cos(km * Zm),
            0.22 * xp.sin(km * Zm) * xp.cos(km * Xm),
            0.20 * xp.sin(km * Xm) * xp.cos(km * Ym),
        ), axis=0)
        Bw_ex = xp.stack((
            -0.20 * km * xp.sin(km * Xm) * xp.sin(km * Ym) - 0.22 * km * xp.cos(km * Zm) * xp.cos(km * Xm),
            -0.25 * km * xp.sin(km * Ym) * xp.sin(km * Zm) - 0.20 * km * xp.cos(km * Xm) * xp.cos(km * Ym),
            -0.22 * km * xp.sin(km * Zm) * xp.sin(km * Xm) - 0.25 * km * xp.cos(km * Ym) * xp.cos(km * Zm),
        ), axis=0)
        w0_z = xp.zeros_like(Xm)
        Ew_z = xp.zeros_like(wm)
        gam_m = xp.zeros_like(Xm)

        FB_ex = proj_tangent(
            xp, Phi_m,
            (GW_P282 / TWO_PI2) * (
                Bw_ex[0][None] * cross4(xp, Phi_m, Vm, Px_ex)
                + Bw_ex[1][None] * cross4(xp, Phi_m, Vm, Py_ex)
                + Bw_ex[2][None] * cross4(xp, Phi_m, Vm, Pz_ex)
            ),
        )
        fb_norm = float(xp.sqrt(xp.sum(FB_ex * FB_ex)))
        _, dP_0, *_ = compute_dyn_rhs(xp, Phi_m, Pm, w0_z, wm, Ew_z, gam_m, hm, k4=K4_P282, g_w=0.0, mag_sign=1.0)
        _, dP_p, *_ = compute_dyn_rhs(xp, Phi_m, Pm, w0_z, wm, Ew_z, gam_m, hm, k4=K4_P282, g_w=GW_P282, mag_sign=1.0)
        mag_errs.append(float(xp.sqrt(xp.sum(((dP_p - dP_0) - FB_ex) ** 2))) / fb_norm)
        if N_m == 32:
            _, dP_d, *_ = compute_dyn_rhs(xp, Phi_m, Pm, w0_z, wm, Ew_z, gam_m, hm, k4=K4_P282, g_w=GW_P282, mag_sign=0.0)
            _, dP_f, *_ = compute_dyn_rhs(xp, Phi_m, Pm, w0_z, wm, Ew_z, gam_m, hm, k4=K4_P282, g_w=GW_P282, mag_sign=-1.0)
            mut_drop_err = float(xp.sqrt(xp.sum(((dP_d - dP_0) - FB_ex) ** 2))) / fb_norm
            mut_flip_err = float(xp.sqrt(xp.sum(((dP_f - dP_0) - FB_ex) ** 2))) / fb_norm
    mag_variation_order = math.log2(mag_errs[0] / max(mag_errs[1], 1e-30))

    # --- Test 3 & 4: 2D-to-3D consumer reconstruction on R1 (96^3, L=6.0) + analytic eta <= k4 * Omega^2 ---
    g_c = make_grid(xp, 96, 6.0)
    Phi_c, P_c, w0_c, w_c, Ew_c, gam_c = init_rot_3d(xp, ev, g_c, gamma_max=0.0, delta_shear=0.0, tor_sign=1.0)
    row_c, _ = eval_rot_snapshot(
        xp, 0.0, Phi_c, P_c, w0_c, w_c, Ew_c, Phi_c, 0.0, omega_ref, g_c, 0.0, 0.0, None, None
    )
    consumer_B_err = abs(row_c["B_tot"] - 1.0)
    consumer_init_gauss = row_c["gauss_abs_rel0"]
    eta_analytic_bound = K4_P282 * (omega_ref ** 2)
    eta_subpion_bound_ok = bool(row_c["eta_max"] <= eta_analytic_bound + 1e-12 and row_c["eta_max"] < 0.1)

    # --- Test 5: CUDA RawKernel vs Python RHS parity (with non-zero sponge; null on NumPy fallback!) ---
    cuda_vs_py_err: float | None = None
    if HAS_CUPY and xp is cp:
        gam_s = 0.5 * (1.0 + cp.cos(k * X))
        V_p, dP_p, dw0_p, dw_p, dEw_p, pabs_p, eta_p, sdiag_p = compute_dyn_rhs(
            cp, Phi, P, w0, w, Ew, gam_s, h24, k4=K4_P282, g_w=GW_P282, mag_sign=1.0,
            compute_step_diag=True, grid=g24,
        )
        ws24 = RK4RotCudaWorkspace(N24)
        pabs_cu, eta_cu, sdiag_cu = ws24.eval_rhs(
            Phi, P, w0, w, Ew, gam_s, h24, K4_P282, GW_P282, 1.0, True, True, g24
        )
        cuda_vs_py_err = max(
            float(cp.max(cp.abs(ws24.k_Phi - V_p))),
            float(cp.max(cp.abs(ws24.k_P - dP_p))),
            float(cp.max(cp.abs(ws24.k_w0 - dw0_p))),
            float(cp.max(cp.abs(ws24.k_w - dw_p))),
            float(cp.max(cp.abs(ws24.k_Ew - dEw_p))),
            abs(pabs_cu - pabs_p) / max(abs(pabs_p), 1.0),
            abs(eta_cu - eta_p),
            abs(sdiag_cu[0] - sdiag_p[0]) / max(abs(sdiag_p[0]), 1.0),
            abs(sdiag_cu[1] - sdiag_p[1]) / max(abs(sdiag_p[1]), 1.0),
            abs(sdiag_cu[2] - sdiag_p[2]) / max(abs(sdiag_p[2]), 1e-12),
        )
        del ws24

    cuda_ok = True if cuda_vs_py_err is None else (cuda_vs_py_err < 1e-13)
    passed = (
        dH_dt_rel < 1e-11
        and mag_variation_order >= 3.5
        and mut_drop_err > 0.50
        and mut_flip_err > 1.50
        and consumer_B_err < 0.02
        and consumer_init_gauss < 1e-12
        and eta_subpion_bound_ok
        and woodbury_vs_dense_err < 1e-13
        and parseval_err < 1e-13
        and cuda_ok
    )

    out = {
        "passed": bool(passed),
        "semidiscrete_dH_dt_rel": float(dH_dt_rel),
        "mag_variation_order": float(mag_variation_order),
        "mag_err_16": float(mag_errs[0]),
        "mag_err_32": float(mag_errs[1]),
        "mag_drop_mut_err": float(mut_drop_err),
        "mag_flip_mut_err": float(mut_flip_err),
        "consumer_B_err": float(consumer_B_err),
        "consumer_init_gauss": float(consumer_init_gauss),
        "consumer_eta_max": float(row_c["eta_max"]),
        "eta_max_init": float(row_c["eta_max"]),
        "eta_analytic_bound": float(eta_analytic_bound),
        "kappa4_omega2_bound": float(eta_analytic_bound),
        "eta_subpion_bound_ok": bool(eta_subpion_bound_ok),
        "woodbury_vs_dense_err": float(woodbury_vs_dense_err),
        "parseval_hdef_err": float(parseval_err),
        "cuda_checked": bool(cuda_vs_py_err is not None),
        "cuda_vs_py_rhs_err": (float(cuda_vs_py_err) if cuda_vs_py_err is not None else None),
        "wall_s": float(time.perf_counter() - t0),
    }
    free_gpu_pool()
    return out


# =============================================================================
# 5. Stage 2D Full Driver & Single 3D Rotating Arm Driver
# =============================================================================

def run_stage_2d(omega_ratio: float, allow_registered_runs: bool) -> tuple[dict[str, Any], AxialP282Evaluator]:
    """Run Stage 2D P271-on-P282 branch mapping, convergence check (R=10->16), and Hessians."""
    omega_target = omega_ratio * M_PI
    enforce_heldout_interlock(omega_target, allow_registered_runs)
    t0 = time.perf_counter()

    solver = AxialP282(intervals=38, degree=4, radius=10.0, nang=24, vector_l=8, r_sinh=0.14, gl_order=7)
    x = np.zeros(solver.size, dtype=np.float64)

    # Branch mapping (strictly skipping held-out [0.75, 0.85] unless allow_registered_runs)
    branch_ratios = [0.0, 0.30, 0.50, 0.70, 0.90]
    if allow_registered_runs and all(abs(r - omega_ratio) > 1e-6 for r in branch_ratios):
        branch_ratios.append(omega_ratio)
        branch_ratios.sort()
    elif not allow_registered_runs and all(abs(r - omega_ratio) > 1e-6 for r in branch_ratios):
        branch_ratios.append(omega_ratio)
        branch_ratios.sort()

    branch_rows = []
    x_target = None
    info_target = None
    info_static = None
    for rr in branch_ratios:
        om_c = rr * M_PI
        if HELDOUT_RATIO_LO <= rr <= HELDOUT_RATIO_HI and not allow_registered_runs:
            continue
        x, info = solver.solve(om_c, x)
        branch_rows.append(info)
        if rr == 0.0:
            info_static = info
        if abs(rr - omega_ratio) < 1e-9:
            x_target = x.copy()
            info_target = info
        print(
            f"[2D BVP] Omega/m_pi={rr:.2f} (Omega={om_c:.6f}) | E={info['E']:.6f} J={info['J']:.6f} "
            f"Lam={info['Lambda']:.6f} (piE4={info['Lambda_pi_e4']:.6f}, tor={info['Lambda_tor']:.6f}) "
            f"B={info['B']:.10f} pgrad={info['preconditioned_gradient_norm']:.2e}",
            flush=True,
        )

    assert x_target is not None and info_target is not None and info_static is not None

    # Rigid-rotor Routhian at omega_target using the static (Omega=0) profile
    R_omega_rigid = float(info_static["V"] - 0.5 * (omega_target**2) * info_static["Lambda"])

    # Larger-regulator & finer-basis convergence check (R = 10 -> 16)
    print("[2D BVP] Running larger-regulator convergence check (R=16.0, intervals=50, degree=6)...", flush=True)
    fine = AxialP282(intervals=50, degree=6, radius=16.0, nang=30, vector_l=10, r_sinh=0.14, gl_order=7)
    _, info_fine = fine.solve(omega_target)
    dE_rel = abs(info_fine["E"] - info_target["E"]) / abs(info_fine["E"])
    dJ_rel = abs(info_fine["J"] - info_target["J"]) / abs(info_fine["J"])
    print(
        f"[2D FINE] R=16.0: E={info_fine['E']:.6f} (dE_rel={dE_rel:.2e}), "
        f"J={info_fine['J']:.6f} (dJ_rel={dJ_rel:.2e}), B={info_fine['B']:.10f}",
        flush=True,
    )

    # Full kinetic-metric Hessians H_{R_Omega}, H_J, and exposing wrong-electric-Schur control
    print("[2D HESS] Computing kinetic-metric Hessians H_{R_Omega}, H_J & wrong-electric-Schur control...", flush=True)
    diag_h = solver.compute_diagnostics_and_hessian(x_target, omega_target)
    print(
        f"[2D HESS] ang_rms_F={diag_h['ang_rms_F_frac']*100:.2f}% | "
        f"H_R_min={diag_h['hess_R_min']:.5f}, H_J_min={diag_h['hess_J_min']:.5f}, "
        f"wrong_schur_min={diag_h['hess_wrong_schur_min']:.3f}, symdef={diag_h['hess_symdef']:.2e}",
        flush=True,
    )

    prof = solver.export_profile_dict(x_target, omega_target)
    ev = AxialP282Evaluator(prof)

    bvp_2d = {
        "Omega_ref": float(omega_target),
        "Omega_over_mpi": float(omega_ratio),
        "B_2d": float(info_target["B"]),
        "grad_norm": float(info_target["preconditioned_gradient_norm"]),
        "E": float(info_target["E"]),
        "J": float(info_target["J"]),
        "Lambda": float(info_target["Lambda"]),
        "Lambda_pi_e4": float(info_target["Lambda_pi_e4"]),
        "Lambda_tor": float(info_target["Lambda_tor"]),
        "E_static": float(info_static["V"]),
        "Lambda_static": float(info_static["Lambda"]),
        "R_omega": float(info_target["Routhian"]),
        "R_omega_rigid": float(R_omega_rigid),
        "ang_rms_F_frac": float(diag_h["ang_rms_F_frac"]),
        "hess_R_min": float(diag_h["hess_R_min"]),
        "hess_R_low6": diag_h["hess_R_low6"],
        "hess_J_min": float(diag_h["hess_J_min"]),
        "hess_J_low6": diag_h["hess_J_low6"],
        "hess_wrong_schur_min": float(diag_h["hess_wrong_schur_min"]),
        "hess_symdef": float(diag_h["hess_symdef"]),
        "larger_reg_dE_rel": float(dE_rel),
        "larger_reg_dJ_rel": float(dJ_rel),
        "fine_E": float(info_fine["E"]),
        "fine_J": float(info_fine["J"]),
        "fine_B": float(info_fine["B"]),
        "A_RHO_fit": float(ev.A_RHO),
        "A_Z_fit": float(ev.A_Z),
        "branch": branch_rows,
        "wall_s": float(time.perf_counter() - t0),
    }
    return bvp_2d, ev


def run_single_rot_arm(
    xp,
    ev: AxialP282Evaluator,
    label: str,
    N: int,
    L: float,
    T: float,
    cfl: float,
    gamma_max: float,
    delta_shear: float,
    tor_sign: float,
    allow_registered_runs: bool = False,
    t_match_ledger: float = 5.5,
    launch_utc: str | None = None,
    attempt_id: str | None = None,
) -> dict[str, Any]:
    """Run one 3D rotating P282 arm and return exact m13_6_replay.py record."""
    omega_ref = ev.Omega
    enforce_heldout_interlock(omega_ref, allow_registered_runs)
    t0 = time.perf_counter()
    if launch_utc is None:
        launch_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    if attempt_id is None:
        attempt_id = str(uuid.uuid4())

    grid = make_grid(xp, N, L)
    h = grid["h"]
    n_rec = int(round(T / DT_REC))
    n_sub = int(round(DT_REC / (cfl * h)))
    dt = DT_REC / n_sub
    if abs(dt / h - cfl) > 1e-9:
        raise ValueError(f"{label}: dt={dt} does not match cfl={cfl}*h={cfl*h}")

    Phi, P, w0, w, Ew, gamma = init_rot_3d(
        xp, ev, grid, gamma_max=gamma_max, delta_shear=delta_shear, tor_sign=tor_sign
    )
    Phi0 = Phi.copy()
    A0 = float(xp.sum(Phi0[1] * Phi0[1] + Phi0[2] * Phi0[2]) * grid["dV"])

    s0, src0_norm = eval_rot_snapshot(
        xp, 0.0, Phi, P, w0, w, Ew, Phi0, 0.0, omega_ref, grid, 0.0, 0.0, None, None
    )
    H0 = s0["H_tot"]
    Q0 = s0["Q_tot"]
    B0 = s0["B_tot"]
    s0["phase_unwrapped"] = s0["phase"]
    s0["phase_err"] = s0["phase"]
    series = [s0]

    E_abs = 0.0
    ph_prev = s0["phase"]
    ph_unw = ph_prev

    max_eta_step = s0["eta_max"]
    max_pn_step = 0.0
    max_pt_step = 0.0
    max_ledg_step = 0.0
    max_ledg_step_t55 = 0.0
    max_g0_step = s0["gauss_abs_rel0"]
    max_hdef_step = s0["H_defect_frac"]
    nonfinite_at = None

    has_sponge = gamma_max > 0.0
    ws = RK4RotCudaWorkspace(N) if (HAS_CUPY and xp is cp) else None

    for rec_idx in range(1, n_rec + 1):
        int_pn = 0.0
        int_pt = 0.0
        t_rec_start = (rec_idx - 1) * DT_REC
        for sub_idx in range(n_sub):
            t_step_start = t_rec_start + sub_idx * dt
            E_abs_start = E_abs
            if ws is not None:
                Phi, P, w0, w, Ew, dE_abs, pn, pt, sk_eta, sdiag = ws.step(
                    Phi, P, w0, w, Ew, gamma, h, dt, has_sponge, grid, compute_step_diag=True
                )
            else:
                Phi, P, w0, w, Ew, dE_abs, pn, pt, sk_eta, sdiag = rk4_step(
                    xp, Phi, P, w0, w, Ew, gamma, h, dt, compute_step_diag=True, grid=grid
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
                ledg_s = abs(H_s + E_abs_start - H0) / H0
                max_ledg_step = max(max_ledg_step, ledg_s)
                if t_step_start <= t_match_ledger + 1e-9:
                    max_ledg_step_t55 = max(max_ledg_step_t55, ledg_s)
                max_g0_step = max(max_g0_step, g_l2_s / max(src0_norm, 1e-30))
                max_hdef_step = max(max_hdef_step, hdef_s / H0)
        if nonfinite_at is not None:
            break

        t_cur = round(rec_idx * DT_REC, 8)
        row, _ = eval_rot_snapshot(
            xp, t_cur, Phi, P, w0, w, Ew, Phi0, E_abs, omega_ref, grid, int_pn, int_pt, H0, src0_norm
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
        ledg_row = abs(row["H_tot"] + E_abs - H0) / H0
        max_ledg_step = max(max_ledg_step, ledg_row)
        if t_cur <= t_match_ledger + 1e-9:
            max_ledg_step_t55 = max(max_ledg_step_t55, ledg_row)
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
            "cfl": float(cfl),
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
            "max_ledger_rel_step_t55": float(max_ledg_step_t55),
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
        f"[{label:12s}] N={N:3d} L={L:.1f} T={T:.1f} | turns={turns_str} Om={om_str} "
        f"coh={coh_str} sh={max(s['shape_l2'] for s in series):.4f} Q0={Q0:.4f}(tor={s0['Q_tor']:.4f}) "
        f"abs={abs_f:.2e} m2={s0['m2_quad_norm']:.4f}->{m2_late_str} "
        f"eta={max_eta_step:.4f} ledg={max_ledg_step:.2e} G0={max_g0_step:.3f} Hd={max_hdef_step:.2e} ({wall_s:.1f}s)",
        flush=True,
    )
    del Phi, P, w0, w, Ew, gamma, Phi0, grid, ws
    free_gpu_pool()
    return rec


def get_roster(mode: str) -> tuple[float, list[tuple[str, int, float, float, float, float, float, float]]]:
    """Return (omega_ratio, roster) where roster rows are (label, N, L, T, cfl, gamma_max, delta_shear, tor_sign)."""
    if mode == "calibration":
        om_r = 0.70
        T_full = 24.0
        T_dt2 = 6.0
    else:
        om_r = 0.80
        T_full = 22.0
        T_dt2 = 5.5
    roster = [
        ("R1_per", 96, 6.0, T_full, 0.20, 0.0, 0.0, 1.0),
        ("R1_spg", 96, 6.0, T_full, 0.20, 2.0, 0.0, 1.0),
        ("R1_shear005", 96, 6.0, T_full, 0.20, 0.0, 0.05, 1.0),
        ("R1_tor_rev", 96, 6.0, T_full, 0.20, 0.0, 0.0, -1.0),
        ("R3_per", 128, 8.0, T_full, 0.20, 0.0, 0.0, 1.0),
        ("R2_per", 144, 6.0, T_full, 0.20, 0.0, 0.0, 1.0),
        ("R2_spg", 144, 6.0, T_full, 0.20, 2.0, 0.0, 1.0),
        ("R2_shear005", 144, 6.0, T_full, 0.20, 0.0, 0.05, 1.0),
        ("R2_dt2", 144, 6.0, T_dt2, 0.10, 0.0, 0.0, 1.0),
    ]
    return om_r, roster


def main() -> int:
    ap = argparse.ArgumentParser(description="M13.6 Primary 2D/3D Non-Rigid Rotating P282 Solver.")
    ap.add_argument("--mode", choices=("bvp2d_only", "unit_test", "calibration", "registered", "single"), default="unit_test")
    ap.add_argument("--backend", choices=("auto", "cupy", "numpy"), default="auto")
    ap.add_argument("--out", type=Path, required=True, help="Output strict RFC-8259 JSON path.")
    ap.add_argument("--arms", nargs="*", help="Optional subset of arm labels to run/merge.")
    ap.add_argument("--omega-ratio", type=float, default=0.70, help="Omega/m_pi for bvp2d_only/unit_test/single.")
    ap.add_argument("--N-single", type=int, default=96)
    ap.add_argument("--L-single", type=float, default=6.0)
    ap.add_argument("--T-single", type=float, default=24.0)
    ap.add_argument("--cfl-single", type=float, default=0.20)
    ap.add_argument("--gamma-single", type=float, default=0.0)
    ap.add_argument("--shear-single", type=float, default=0.0)
    ap.add_argument("--tor-sign-single", type=float, default=1.0)
    ap.add_argument(
        "--allow-registered-runs",
        action="store_true",
        help="Required to unlock held-out prospective band 0.75 <= Omega/m_pi <= 0.85 (NEVER set during calibration!).",
    )
    args = ap.parse_args()

    if args.mode == "registered" and not args.allow_registered_runs:
        print(
            "[BLOCKED] --mode registered requires --allow-registered-runs (ONLY after OpenWave pre-registration PR merges!).",
            file=sys.stderr,
        )
        raise SystemExit(2)

    if args.mode in ("calibration", "registered"):
        omega_ratio, roster = get_roster(args.mode)
    else:
        omega_ratio = args.omega_ratio
        roster = []

    enforce_heldout_interlock(omega_ratio * M_PI, args.allow_registered_runs)
    t_start = time.perf_counter()

    bvp_2d, ev = run_stage_2d(omega_ratio, args.allow_registered_runs)

    if args.mode == "bvp2d_only":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(bvp_2d, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        return 0

    if args.mode == "unit_test":
        ut = run_unit_tests(ev, omega_ratio * M_PI, backend=args.backend)
        payload = {"schema_version": SCHEMA_VERSION, "bvp_2d": bvp_2d, "unit_tests": ut}
        print(json.dumps(ut, indent=2, allow_nan=False))
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        return 0 if ut["passed"] else 1

    xp = get_xp(args.backend)

    if args.mode == "single":
        rec = run_single_rot_arm(
            xp, ev, f"single_om{int(round(100*omega_ratio)):02d}",
            args.N_single, args.L_single, args.T_single, args.cfl_single,
            args.gamma_single, args.shear_single, args.tor_sign_single,
            allow_registered_runs=args.allow_registered_runs,
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(rec, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        return 0

    # Full calibration or registered suite with strict mode isolation & first-attempt retention
    is_registered = args.mode == "registered"
    t_match_ledger = 5.5 if is_registered else 6.0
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
        payload.setdefault("bvp_2d", bvp_2d)
    else:
        payload = {
            "schema_version": SCHEMA_VERSION,
            "task": "M13.6",
            "solver_family": "primary_d4_rk4_woodbury_proca1",
            "mode": args.mode,
            "Omega_over_mpi": float(omega_ratio),
            "Omega_ref": float(omega_ratio * M_PI),
            "heldout_omega_over_mpi_registered" if is_registered else "heldout_omega_over_mpi_excluded": 0.80,
            "bvp_2d": bvp_2d,
            "runs": {},
            "supplemental_repeats": {},
            "aborted_attempts": {},
        }

    if "unit_tests" not in payload:
        print("[UNIT TESTS] Running G1 pre-execution unit tests...", flush=True)
        ut = run_unit_tests(ev, omega_ratio * M_PI, backend=args.backend)
        payload["unit_tests"] = ut
        cu_str = f"{ut['cuda_vs_py_rhs_err']:.2e}" if ut["cuda_vs_py_rhs_err"] is not None else "null"
        print(
            f"[UNIT TESTS] passed={ut['passed']} dH/dt={ut['semidiscrete_dH_dt_rel']:.2e} "
            f"F_B_ord={ut['mag_variation_order']:.3f} drop={ut['mag_drop_mut_err']:.4f} "
            f"flip={ut['mag_flip_mut_err']:.4f} B_err={ut['consumer_B_err']:.2e} "
            f"gauss0={ut['consumer_init_gauss']:.2e} eta={ut['consumer_eta_max']:.5f} "
            f"wb_err={ut['woodbury_vs_dense_err']:.2e} cu_err={cu_str}",
            flush=True,
        )
        # Persist precheck record atomically BEFORE raising on any unit-test failure
        _atomic_write_json(args.out, payload)
        if not ut["passed"]:
            raise RuntimeError(f"G1 unit tests failed: {ut}")

    selected = set(args.arms) if args.arms else {row[0] for row in roster}
    _atomic_write_json(args.out, payload)
    for label, N, L, T, cfl, gm, ds, ts in roster:
        if label not in selected:
            continue
        launch_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        attempt_id = str(uuid.uuid4())
        existing_rec = payload["runs"].get(label)
        is_first_registered = is_registered and not isinstance(existing_rec, dict)

        # Crash-safe pre-arm atomic checkpoint for first registered attempt:
        # persist incomplete placeholder BEFORE execution so any crash/interrupt is permanently logged!
        if is_first_registered:
            h_arm = float(L) / float(N)
            n_sub_arm = int(round(DT_REC / (cfl * h_arm)))
            dt_arm = DT_REC / n_sub_arm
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
                    "dt": float(dt_arm),
                    "cfl": float(cfl),
                    "gamma_max": float(gm),
                    "delta_shear": float(ds),
                    "tor_sign": float(ts),
                },
                "step_extrema": {},
                "series": [],
            }
            _atomic_write_json(args.out, payload)

        rec = run_single_rot_arm(
            xp, ev, label, N, L, T, cfl, gm, ds, ts,
            allow_registered_runs=args.allow_registered_runs,
            t_match_ledger=t_match_ledger,
            launch_utc=launch_utc,
            attempt_id=attempt_id,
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
    print(f"[DONE] Wrote M13.6 primary output to {args.out} ({payload['total_wall_s']:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
