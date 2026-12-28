#!/usr/bin/env python3
"""
P284 3D GPU Suite (RTX 3070 CuPy) — Literal 5D WZW 720-degree Rotation & Two-Core
Exchange Sign (-1)^(N_c B) on Converged 3D P282 Solitons vs Exposing Controls.

Implements:
  1. CUDA-vs-CPU FP64 kernel verification & SU(3)/SU(4) 5-form trace algebra self-checks.
  2. Unconstrained 3D relaxation of P282 solitons (kappa4 = 0.018927, g_omega = 8.6884,
     m_V = 8.39026, m_pi = 1.51050) via Spectral FFT Riemannian L-BFGS (Sobolev H^1
     preconditioned):
       - B = 1 hedgehog on N in {48, 64, 80} (L = 4.8)
       - B = 2 rational-map toroidal deuteron on N in {64, 80} (L = 4.8)
     Checking virial residual < 1e-3 and exact derivative-free tetrahedral Duffy
     solid-angle baryon degree B_tet = B_target +/- 1e-4.
  3. Literal 5D SU(3) WZW 5-form integral over D^2 x R^3 for spatial rotation (7a):
       - Grid convergence N = 48 -> 64 -> 80 (Q = 24) & quadrature check Q = 32
       - Independent 2nd homotopy filling (deformed q2-twisted cap, same class)
       - Independent 3rd homotopy filling ((1,3)-block cap, shifted by 2*pi*N_c*B)
       - Exposing controls: 4*pi double loop (+1), B=2 deuteron (+1), N_c=2 (+1),
         polar B=0 loop (0 -> +1), time-reversed loop (-Gamma), asymmetric deformed B=1 (-1).
  4. Literal 5D SU(4) WZW 5-form integral over D^2 x R^3 for two-core B=1+1 exchange (7b):
       - Grid convergence N = 64 -> 80 (Q = 24) & quadrature check Q = 32
       - Independent 2nd homotopy filling (altfill phi = 3*pi*tau)
       - Exposing controls: double exchange (+1), contractible backtrack (0 -> +1), N_c=2 (+1).

Conventions:
  - Unit-level WZW functional:
      Gamma_WZW = (-i / (240 pi^2)) int_{D^2 x R^3} Tr[(U^dag dU)^5]
                = (-i / (48 pi^2))  int_{D^2 x R^3} Tr[L_t Q_4(L_s, L_x, L_y, L_z)] d^5x
    yielding Gamma_WZW / pi = B (2*pi rotation) and B^2 (two-core exchange).
  - Color-weighted physical WZW action:
      S_WZW = N_c * Gamma_WZW  =>  exp(i N_c Gamma_WZW) = exp(i S_WZW) = (-1)^(N_c B).

Single-thread BLAS pinned, deterministic FP64, strict RFC-8259 JSON output.
"""

from __future__ import annotations

import os

for _blas_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ.setdefault(_blas_var, "1")

import argparse
import cmath
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# P282 (r_UV / r_0 = 10) Physical Constants
# ---------------------------------------------------------------------------
F_PI_MEV = 92.4
M_PI_MEV = 139.57
M_RHO_MEV = 775.26
M_PI_DIM = M_PI_MEV / F_PI_MEV      # 1.5104978355
M_V_DIM = M_RHO_MEV / F_PI_MEV      # 8.3902597403
KAPPA4_P282 = 0.0189270
G_OMEGA_P282 = 8.68840

L_7A = 4.8
R_IN_7A = 1.90
R_CUT_7A = 2.18

L_7B = 6.8
D_7B = 1.80
R_EFF_7B = 1.20
R_IN_7B = 0.90


def _neumaier_sum(arr: np.ndarray) -> float:
    s = 0.0
    c = 0.0
    for x in arr.flat:
        xf = float(x)
        t = s + xf
        if abs(s) >= abs(xf):
            c += (s - t) + xf
        else:
            c += (xf - t) + s
        s = t
    return s + c


def _smoothstep5(t: float) -> float:
    if t <= 0.0:
        return 0.0
    if t >= 1.0:
        return 1.0
    return t * t * t * (10.0 + t * (-15.0 + 6.0 * t))


def _make_panel_gl_nodes(a: float, b: float, n_gl: int) -> tuple[np.ndarray, np.ndarray]:
    x, w = np.polynomial.legendre.leggauss(n_gl)
    return 0.5 * (b - a) * x + 0.5 * (a + b), 0.5 * (b - a) * w


def _g_su3_cap(tau: float, sig: float, k_wind: int, filling: str = "std") -> np.ndarray:
    """Smooth SU(3) inner cap g(tau, sig) for sig in [0, 0.5].

    All three fillings satisfy g(tau, 0) = I_3 and conjugate U_0 = diag(u, 1) to the
    exact same boundary loop A(pi*k*tau) U_0 A(pi*k*tau)^dag at sig = 0.5:
      - 'std':             (2,3)-block cap with quintic smoothstep psi(sig).
      - 'altfill_deformed': Same homotopy class, sine-squared psi(sig) + non-zero q2 phase twist beta(sig).
      - 'altfill_13block': Shifted homotopy class via (1,3)-block cap; shifts Gamma_WZW/pi by -2*B.
    """
    th = 2.0 * math.pi * k_wind * tau
    if filling == "std":
        psi = 0.5 * math.pi * _smoothstep5(2.0 * sig)
        s_p, c_p = math.sin(psi), math.cos(psi)
        q0 = 1.0 - (s_p * s_p) * (1.0 - math.cos(th))
        q1 = s_p * c_p * (1.0 - math.cos(th))
        q3 = -s_p * math.sin(th)
        g = np.eye(3, dtype=np.complex128)
        g[1, 1] = q0 + 1j * q3
        g[1, 2] = 1j * q1
        g[2, 1] = 1j * q1
        g[2, 2] = q0 - 1j * q3
        return g
    if filling == "altfill_deformed":
        s_clamped = min(max(sig, 0.0), 0.5)
        psi = 0.5 * math.pi * (math.sin(math.pi * s_clamped) ** 2)
        beta = 0.75 * math.sin(2.0 * math.pi * s_clamped)
        s_p, c_p = math.sin(psi), math.cos(psi)
        q0 = 1.0 - (s_p * s_p) * (1.0 - math.cos(th))
        q1 = s_p * c_p * (1.0 - math.cos(th))
        q3 = -s_p * math.sin(th)
        eb = complex(math.cos(beta), math.sin(beta))
        g = np.eye(3, dtype=np.complex128)
        g[1, 1] = q0 + 1j * q3
        g[1, 2] = 1j * q1 * eb
        g[2, 1] = 1j * q1 * eb.conjugate()
        g[2, 2] = q0 - 1j * q3
        return g
    if filling == "altfill_13block":
        psi = 0.5 * math.pi * _smoothstep5(2.0 * sig)
        s_p, c_p = math.sin(psi), math.cos(psi)
        q0 = 1.0 - (s_p * s_p) * (1.0 - math.cos(th))
        q1 = s_p * c_p * (1.0 - math.cos(th))
        q3 = -s_p * math.sin(th)
        g = np.eye(3, dtype=np.complex128)
        g[0, 0] = q0 - 1j * q3
        g[0, 2] = 1j * q1
        g[2, 0] = 1j * q1
        g[2, 2] = q0 + 1j * q3
        return g
    raise ValueError(f"Unknown SU(3) cap filling: {filling}")


def _py_wzw_trace_nxn(mats: list[np.ndarray]) -> complex:
    Lt, Ls, Lx, Ly, Lz = mats
    W01 = Ls @ Lx - Lx @ Ls
    W02 = Ls @ Ly - Ly @ Ls
    W03 = Ls @ Lz - Lz @ Ls
    W12 = Lx @ Ly - Ly @ Lx
    W13 = Lx @ Lz - Lz @ Lx
    W23 = Ly @ Lz - Lz @ Ly
    Q4 = (W01 @ W23 + W23 @ W01) - (W02 @ W13 + W13 @ W02) + (W03 @ W12 + W12 @ W03)
    return complex(np.trace(Lt @ Q4))


def _py_su2_rel_log(p0: np.ndarray, p1: np.ndarray) -> np.ndarray:
    q0 = float(np.dot(p0, p1))
    q1 = float(p0[0] * p1[1] - p1[0] * p0[1] + (p0[2] * p1[3] - p0[3] * p1[2]))
    q2 = float(p0[0] * p1[2] - p1[0] * p0[2] + (p0[3] * p1[1] - p0[1] * p1[3]))
    q3 = float(p0[0] * p1[3] - p1[0] * p0[3] + (p0[1] * p1[2] - p0[2] * p1[1]))
    qv = math.sqrt(q1 * q1 + q2 * q2 + q3 * q3)
    if qv > 1e-14:
        f = math.atan2(qv, q0) / qv
        return np.array([q1 * f, q2 * f, q3 * f], dtype=np.float64)
    return np.array([q1, q2, q3], dtype=np.float64)


def _simplex_duffy_quad(n: int) -> tuple[np.ndarray, np.ndarray]:
    x, w = np.polynomial.legendre.leggauss(n)
    u = 0.5 * (x + 1.0)
    wu = 0.5 * w
    pts, wts = [], []
    for i in range(n):
        for j in range(n):
            for k in range(n):
                ui, vj, wk = u[i], u[j], u[k]
                l1 = ui
                l2 = (1.0 - ui) * vj
                l3 = (1.0 - ui) * (1.0 - vj) * wk
                l0 = 1.0 - l1 - l2 - l3
                pts.append((l0, l1, l2, l3))
                wts.append(wu[i] * wu[j] * wu[k] * ((1.0 - ui) ** 2) * (1.0 - vj))
    return np.asarray(pts, dtype=np.float64), np.asarray(wts, dtype=np.float64)


# ---------------------------------------------------------------------------
# CUDA Kernels (P282 Soliton Relaxation + Tetrahedral B_tet + 5D WZW)
# ---------------------------------------------------------------------------
_CUDA_P282_KERNELS_SRC = r'''
extern "C" {

__device__ __forceinline__ void cross4_dev(
    const double u[4], const double v[4], const double w[4], double out[4]
) {
    out[0] =  (u[1]*(v[2]*w[3] - v[3]*w[2]) - u[2]*(v[1]*w[3] - v[3]*w[1]) + u[3]*(v[1]*w[2] - v[2]*w[1]));
    out[1] = -(u[0]*(v[2]*w[3] - v[3]*w[2]) - u[2]*(v[0]*w[3] - v[3]*w[0]) + u[3]*(v[0]*w[2] - v[2]*w[0]));
    out[2] =  (u[0]*(v[1]*w[3] - v[3]*w[1]) - u[1]*(v[0]*w[3] - v[3]*w[0]) + u[3]*(v[0]*w[1] - v[1]*w[0]));
    out[3] = -(u[0]*(v[1]*w[2] - v[2]*w[1]) - u[1]*(v[0]*w[2] - v[2]*w[0]) + u[2]*(v[0]*w[1] - v[1]*w[0]));
}

__global__ void p282_pointwise_flux(
    const double* __restrict__ Phi,
    const double* __restrict__ Px_a, const double* __restrict__ Py_a, const double* __restrict__ Pz_a,
    int N3, double kappa4, double m_pi_sq,
    double* __restrict__ B0,
    double* __restrict__ Jx, double* __restrict__ Jy, double* __restrict__ Jz,
    double* __restrict__ e2_b, double* __restrict__ e0_b, double* __restrict__ e4_b
) {
    int gid = blockDim.x * blockIdx.x + threadIdx.x;
    if (gid >= N3) return;
    double P[4], Px[4], Py[4], Pz[4];
    for (int a = 0; a < 4; ++a) {
        P[a]  = Phi[a*N3 + gid];
        Px[a] = Px_a[a*N3 + gid];
        Py[a] = Py_a[a*N3 + gid];
        Pz[a] = Pz_a[a*N3 + gid];
    }
    double T[4];
    cross4_dev(Px, Py, Pz, T);
    B0[gid] = -(P[0]*T[0] + P[1]*T[1] + P[2]*T[2] + P[3]*T[3]) / (2.0 * 3.14159265358979323846 * 3.14159265358979323846);
    double Gxx = Px[0]*Px[0] + Px[1]*Px[1] + Px[2]*Px[2] + Px[3]*Px[3];
    double Gyy = Py[0]*Py[0] + Py[1]*Py[1] + Py[2]*Py[2] + Py[3]*Py[3];
    double Gzz = Pz[0]*Pz[0] + Pz[1]*Pz[1] + Pz[2]*Pz[2] + Pz[3]*Pz[3];
    double Gxy = Px[0]*Py[0] + Px[1]*Py[1] + Px[2]*Py[2] + Px[3]*Py[3];
    double Gxz = Px[0]*Pz[0] + Px[1]*Pz[1] + Px[2]*Pz[2] + Px[3]*Pz[3];
    double Gyz = Py[0]*Pz[0] + Py[1]*Pz[1] + Py[2]*Pz[2] + Py[3]*Pz[3];
    double trG = Gxx + Gyy + Gzz;
    for (int a = 0; a < 4; ++a) {
        Jx[a*N3 + gid] = kappa4 * ((trG - Gxx)*Px[a] - Gxy*Py[a] - Gxz*Pz[a]);
        Jy[a*N3 + gid] = kappa4 * ((trG - Gyy)*Py[a] - Gxy*Px[a] - Gyz*Pz[a]);
        Jz[a*N3 + gid] = kappa4 * ((trG - Gzz)*Pz[a] - Gxz*Px[a] - Gyz*Py[a]);
    }
    e2_b[gid] = 0.5 * trG;
    e0_b[gid] = m_pi_sq * (1.0 - P[0]);
    e4_b[gid] = 0.5 * kappa4 * ((Gxx*Gyy - Gxy*Gxy) + (Gxx*Gzz - Gxz*Gxz) + (Gyy*Gzz - Gyz*Gyz));
}

__global__ void p282_pointwise_force(
    const double* __restrict__ Phi,
    const double* __restrict__ Px_a, const double* __restrict__ Py_a, const double* __restrict__ Pz_a,
    const double* __restrict__ lapP, const double* __restrict__ F4_a,
    const double* __restrict__ Ex_a, const double* __restrict__ Ey_a, const double* __restrict__ Ez_a,
    const double* __restrict__ w0, const double* __restrict__ B0,
    int N3, double g_w, double m_pi_sq, double m_V_sq,
    double* __restrict__ force, double* __restrict__ ew_b, double* __restrict__ ewg_b, double* __restrict__ ewm_b
) {
    int gid = blockDim.x * blockIdx.x + threadIdx.x;
    if (gid >= N3) return;
    double P[4], Px[4], Py[4], Pz[4];
    for (int a = 0; a < 4; ++a) {
        P[a]  = Phi[a*N3 + gid];
        Px[a] = Px_a[a*N3 + gid];
        Py[a] = Py_a[a*N3 + gid];
        Pz[a] = Pz_a[a*N3 + gid];
    }
    double Ex = Ex_a[gid], Ey = Ey_a[gid], Ez = Ez_a[gid];
    double Tyz[4], Tzx[4], Txy[4];
    cross4_dev(P, Py, Pz, Tyz);
    cross4_dev(P, Pz, Px, Tzx);
    cross4_dev(P, Px, Py, Txy);
    double fac = -g_w / (2.0 * 3.14159265358979323846 * 3.14159265358979323846);
    double F[4];
    for (int a = 0; a < 4; ++a) {
        F[a] = lapP[a*N3 + gid] + F4_a[a*N3 + gid] + fac*(Ex*Tyz[a] + Ey*Tzx[a] + Ez*Txy[a]) + ((a == 0) ? m_pi_sq : 0.0);
    }
    double pf = P[0]*F[0] + P[1]*F[1] + P[2]*F[2] + P[3]*F[3];
    for (int a = 0; a < 4; ++a) force[a*N3 + gid] = F[a] - pf*P[a];
    double wv = w0[gid];
    ew_b[gid]  = 0.5 * g_w * wv * B0[gid];
    ewg_b[gid] = 0.5 * (Ex*Ex + Ey*Ey + Ez*Ez);
    ewm_b[gid] = 0.5 * m_V_sq * wv * wv;
}

__device__ double eval_tet_solid_angle(
    const double p0[4], const double p1[4], const double p2[4], const double p3[4],
    const double* __restrict__ qpts, const double* __restrict__ qwts, int nq
) {
    double m00 = p0[0], m01 = p0[1], m02 = p0[2], m03 = p0[3];
    double m10 = p1[0], m11 = p1[1], m12 = p1[2], m13 = p1[3];
    double m20 = p2[0], m21 = p2[1], m22 = p2[2], m23 = p2[3];
    double m30 = p3[0], m31 = p3[1], m32 = p3[2], m33 = p3[3];

    double s0 = m00*m11 - m10*m01, s1 = m00*m12 - m10*m02, s2 = m00*m13 - m10*m03;
    double s3 = m01*m12 - m11*m02, s4 = m01*m13 - m11*m03, s5 = m02*m13 - m12*m03;
    double c5 = m22*m33 - m32*m23, c4 = m21*m33 - m31*m23, c3 = m21*m32 - m31*m22;
    double c2 = m20*m33 - m30*m23, c1 = m20*m32 - m30*m22, c0 = m20*m31 - m30*m21;

    double det = s0*c5 - s1*c4 + s2*c3 + s3*c2 - s4*c1 + s5*c0;
    if (fabs(det) < 1e-22) return 0.0;

    double acc = 0.0;
    for (int q = 0; q < nq; ++q) {
        double l0 = qpts[4*q+0], l1 = qpts[4*q+1], l2 = qpts[4*q+2], l3 = qpts[4*q+3];
        double v0 = l0*m00 + l1*m10 + l2*m20 + l3*m30;
        double v1 = l0*m01 + l1*m11 + l2*m21 + l3*m31;
        double v2 = l0*m02 + l1*m12 + l2*m22 + l3*m32;
        double v3 = l0*m03 + l1*m13 + l2*m23 + l3*m33;
        double n2 = v0*v0 + v1*v1 + v2*v2 + v3*v3;
        acc += qwts[q] / (n2 * n2);
    }
    return det * acc;
}

__global__ void compute_b_tet_kernel(
    const double* __restrict__ Phi,
    const double* __restrict__ qpts_lo, const double* __restrict__ qwts_lo, const int nq_lo,
    const double* __restrict__ qpts_hi, const double* __restrict__ qwts_hi, const int nq_hi,
    const int N, double* __restrict__ out_cube
) {
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    int M = N - 1;
    if (idx >= M*M*M) return;
    int k = idx % M, tmp = idx / M, j = tmp % M, i = tmp / M;
    int N2 = N * N, N3 = N * N * N;

    double c[8][4];
    for (int di = 0; di < 2; ++di)
      for (int dj = 0; dj < 2; ++dj)
        for (int dk = 0; dk < 2; ++dk) {
            int cid = (di << 2) | (dj << 1) | dk;
            int g = (i + di)*N2 + (j + dj)*N + (k + dk);
            for (int a = 0; a < 4; ++a) c[cid][a] = Phi[a*N3 + g];
        }

    const int tets[6][4] = {{0,4,6,7},{0,5,4,7},{0,6,2,7},{0,2,3,7},{0,1,5,7},{0,3,1,7}};
    double sum_om = 0.0;
    for (int t = 0; t < 6; ++t) {
        const double* p0 = c[tets[t][0]];
        const double* p1 = c[tets[t][1]];
        const double* p2 = c[tets[t][2]];
        const double* p3 = c[tets[t][3]];
        double dmin = 1.0;
        const double* ps[4] = {p0, p1, p2, p3};
        for (int a = 0; a < 4; ++a)
          for (int b = a + 1; b < 4; ++b) {
              double dp = ps[a][0]*ps[b][0] + ps[a][1]*ps[b][1] + ps[a][2]*ps[b][2] + ps[a][3]*ps[b][3];
              if (dp < dmin) dmin = dp;
          }
        if (dmin > 0.96) sum_om += eval_tet_solid_angle(p0, p1, p2, p3, qpts_lo, qwts_lo, nq_lo);
        else             sum_om += eval_tet_solid_angle(p0, p1, p2, p3, qpts_hi, qwts_hi, nq_hi);
    }
    out_cube[idx] = sum_om;
}

}
'''

_CUDA_WZW_KERNELS_SRC = r'''
extern "C" {

struct c64 {
    double re;
    double im;
};

__device__ __forceinline__ c64 c_add(c64 a, c64 b) { return {a.re + b.re, a.im + b.im}; }
__device__ __forceinline__ c64 c_sub(c64 a, c64 b) { return {a.re - b.re, a.im - b.im}; }
__device__ __forceinline__ c64 c_mul(c64 a, c64 b) { return {a.re*b.re - a.im*b.im, a.re*b.im + a.im*b.re}; }
__device__ __forceinline__ c64 c_conj(c64 a) { return {a.re, -a.im}; }
__device__ __forceinline__ c64 c_scale(c64 a, double s) { return {a.re*s, a.im*s}; }

__device__ __forceinline__ int idx3(int i, int j, int k, int N) { return (i*N + j)*N + k; }

__device__ __forceinline__ double smoothstep5_dev(double t) {
    if (t <= 0.0) return 0.0;
    if (t >= 1.0) return 1.0;
    return t*t*t*(10.0 + t*(-15.0 + 6.0*t));
}

__device__ __forceinline__ void cr_weights(double t, double w[4]) {
    double t2 = t*t, t3 = t2*t;
    w[0] = -0.5*t + t2 - 0.5*t3;
    w[1] = 1.0 - 2.5*t2 + 1.5*t3;
    w[2] = 0.5*t + 2.0*t2 - 1.5*t3;
    w[3] = -0.5*t2 + 0.5*t3;
}

__device__ void sample_phi_tricubic(
    const double* __restrict__ Phi, int N, double L,
    double x, double y, double z, double r_in, double r_cut, double out[4]
) {
    double r = sqrt(x*x + y*y + z*z);
    if (r >= r_cut) { out[0]=1.0; out[1]=0.0; out[2]=0.0; out[3]=0.0; return; }
    double h = L / (double)N;
    double fx = (x + 0.5*L)/h - 0.5, fy = (y + 0.5*L)/h - 0.5, fz = (z + 0.5*L)/h - 0.5;
    int ix = (int)floor(fx), iy = (int)floor(fy), iz = (int)floor(fz);
    if (ix < 1 || ix >= N-2 || iy < 1 || iy >= N-2 || iz < 1 || iz >= N-2) {
        out[0]=1.0; out[1]=0.0; out[2]=0.0; out[3]=0.0; return;
    }
    double wx[4], wy[4], wz[4];
    cr_weights(fx - ix, wx); cr_weights(fy - iy, wy); cr_weights(fz - iz, wz);
    int N3 = N*N*N;
    double v[4] = {0.0, 0.0, 0.0, 0.0};
    for (int dx = -1; dx <= 2; ++dx)
      for (int dy = -1; dy <= 2; ++dy)
        for (int dz = -1; dz <= 2; ++dz) {
            double w = wx[dx+1]*wy[dy+1]*wz[dz+1];
            int g = idx3(ix+dx, iy+dy, iz+dz, N);
            v[0] += w*Phi[0*N3+g]; v[1] += w*Phi[1*N3+g]; v[2] += w*Phi[2*N3+g]; v[3] += w*Phi[3*N3+g];
        }
    double nrm = sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2] + v[3]*v[3]);
    if (nrm < 1e-15) { out[0]=1.0; out[1]=0.0; out[2]=0.0; out[3]=0.0; return; }
    v[0]/=nrm; v[1]/=nrm; v[2]/=nrm; v[3]/=nrm;
    if (r > r_in) {
        double s = 1.0 - smoothstep5_dev((r - r_in)/(r_cut - r_in));
        double vn = sqrt(v[1]*v[1] + v[2]*v[2] + v[3]*v[3]);
        double th = s * atan2(vn, v[0]);
        if (vn > 1e-15) {
            double fac = sin(th)/vn;
            out[0]=cos(th); out[1]=v[1]*fac; out[2]=v[2]*fac; out[3]=v[3]*fac;
        } else {
            out[0]=1.0; out[1]=0.0; out[2]=0.0; out[3]=0.0;
        }
    } else {
        out[0]=v[0]; out[1]=v[1]; out[2]=v[2]; out[3]=v[3];
    }
}

__device__ __forceinline__ void su2_rel_log(const double p0[4], const double p1[4], double xi[3]) {
    double q0 = p0[0]*p1[0] + p0[1]*p1[1] + p0[2]*p1[2] + p0[3]*p1[3];
    double q1 = p0[0]*p1[1] - p1[0]*p0[1] + (p0[2]*p1[3] - p0[3]*p1[2]);
    double q2 = p0[0]*p1[2] - p1[0]*p0[2] + (p0[3]*p1[1] - p0[1]*p1[3]);
    double q3 = p0[0]*p1[3] - p1[0]*p0[3] + (p0[1]*p1[2] - p0[2]*p1[1]);
    double qv = sqrt(q1*q1 + q2*q2 + q3*q3);
    if (qv > 1e-14) {
        double f = atan2(qv, q0) / qv;
        xi[0] = q1*f; xi[1] = q2*f; xi[2] = q3*f;
    } else {
        xi[0] = q1; xi[1] = q2; xi[2] = q3;
    }
}

__device__ void su2_geodesic_mc_spatial(
    const double* __restrict__ Phi, int N, int i, int j, int k, double h, int order,
    double Lvec[3][3]
) {
    int N3 = N*N*N;
    int gid = idx3(i, j, k, N);
    double p0[4] = {Phi[0*N3+gid], Phi[1*N3+gid], Phi[2*N3+gid], Phi[3*N3+gid]};
    if (order == 4) {
        double inv12h = 1.0 / (12.0 * h);
        const int offs[4] = {-2, -1, 1, 2};
        for (int ax = 0; ax < 3; ++ax) {
            double xi[4][3];
            for (int s = 0; s < 4; ++s) {
                int g = idx3(i+(ax==0?offs[s]:0), j+(ax==1?offs[s]:0), k+(ax==2?offs[s]:0), N);
                double ps[4] = {Phi[0*N3+g], Phi[1*N3+g], Phi[2*N3+g], Phi[3*N3+g]};
                su2_rel_log(p0, ps, xi[s]);
            }
            for (int c = 0; c < 3; ++c)
                Lvec[ax][c] = (-xi[3][c] + 8.0*xi[2][c] - 8.0*xi[1][c] + xi[0][c]) * inv12h;
        }
    } else {
        double inv60h = 1.0 / (60.0 * h);
        const int offs[6] = {-3, -2, -1, 1, 2, 3};
        for (int ax = 0; ax < 3; ++ax) {
            double xi[6][3];
            for (int s = 0; s < 6; ++s) {
                int g = idx3(i+(ax==0?offs[s]:0), j+(ax==1?offs[s]:0), k+(ax==2?offs[s]:0), N);
                double ps[4] = {Phi[0*N3+g], Phi[1*N3+g], Phi[2*N3+g], Phi[3*N3+g]};
                su2_rel_log(p0, ps, xi[s]);
            }
            for (int c = 0; c < 3; ++c)
                Lvec[ax][c] = (-xi[0][c] + 9.0*xi[1][c] - 45.0*xi[2][c] + 45.0*xi[3][c] - 9.0*xi[4][c] + xi[5][c]) * inv60h;
        }
    }
}

__device__ __forceinline__ void su2_vec_to_su3_mat(const double v[3], c64 M[9]) {
    M[0] = {0.0,  v[2]}; M[1] = { v[1], v[0]}; M[2] = {0.0, 0.0};
    M[3] = {-v[1], v[0]}; M[4] = {0.0, -v[2]}; M[5] = {0.0, 0.0};
    M[6] = {0.0,  0.0};  M[7] = { 0.0,  0.0};  M[8] = {0.0, 0.0};
}

__device__ __forceinline__ void phi_to_su3(const double p[4], c64 U[9]) {
    U[0] = {p[0],  p[3]}; U[1] = { p[2], p[1]}; U[2] = {0.0, 0.0};
    U[3] = {-p[2], p[1]}; U[4] = { p[0], -p[3]}; U[5] = {0.0, 0.0};
    U[6] = {0.0,   0.0};  U[7] = { 0.0,  0.0};  U[8] = {1.0, 0.0};
}

__device__ __forceinline__ void mm3(const c64 A[9], const c64 B[9], c64 C[9]) {
    for (int r = 0; r < 3; ++r)
      for (int c = 0; c < 3; ++c) {
        c64 s = {0.0, 0.0};
        for (int k = 0; k < 3; ++k) s = c_add(s, c_mul(A[3*r+k], B[3*k+c]));
        C[3*r+c] = s;
      }
}
__device__ __forceinline__ void comm3(const c64 A[9], const c64 B[9], c64 C[9]) {
    c64 AB[9], BA[9]; mm3(A, B, AB); mm3(B, A, BA);
    for (int i = 0; i < 9; ++i) C[i] = c_sub(AB[i], BA[i]);
}
__device__ __forceinline__ void dag3(const c64 A[9], c64 Ad[9]) {
    for (int r = 0; r < 3; ++r) for (int c = 0; c < 3; ++c) Ad[3*r+c] = c_conj(A[3*c+r]);
}
__device__ c64 wzw_trace3(const c64 Lt[9], const c64 Ls[9], const c64 Lx[9], const c64 Ly[9], const c64 Lz[9]) {
    c64 W01[9], W02[9], W03[9], W12[9], W13[9], W23[9];
    comm3(Ls, Lx, W01); comm3(Ls, Ly, W02); comm3(Ls, Lz, W03);
    comm3(Lx, Ly, W12); comm3(Lx, Lz, W13); comm3(Ly, Lz, W23);
    c64 P1[9], P2[9], P3[9], P4[9], P5[9], P6[9], Q4[9];
    mm3(W01, W23, P1); mm3(W23, W01, P2);
    mm3(W02, W13, P3); mm3(W13, W02, P4);
    mm3(W03, W12, P5); mm3(W12, W03, P6);
    for (int i = 0; i < 9; ++i)
        Q4[i] = c_add(c_sub(c_add(P1[i], P2[i]), c_add(P3[i], P4[i])), c_add(P5[i], P6[i]));
    c64 tr = {0.0, 0.0};
    for (int r = 0; r < 3; ++r) for (int k = 0; k < 3; ++k) tr = c_add(tr, c_mul(Lt[3*r+k], Q4[3*k+r]));
    return tr;
}

__global__ void deform_asym_kernel(
    const double* __restrict__ Phi_in, int N, double L, double delta, double r_in, double r_cut, double* __restrict__ Phi_out
) {
    int gid = blockDim.x*blockIdx.x + threadIdx.x; int N3 = N*N*N; if (gid >= N3) return;
    int k = gid%N, tmp = gid/N, j = tmp%N, i = tmp/N;
    double h = L / (double)N;
    double x = -0.5*L + (i+0.5)*h, y = -0.5*L + (j+0.5)*h, z = -0.5*L + (k+0.5)*h;
    double r = sqrt(x*x + y*y + z*z);
    double w = 1.0 - smoothstep5_dev((r - 0.7) / 1.1);
    double out[4];
    sample_phi_tricubic(Phi_in, N, L, x*exp(delta*w), y*exp(-delta*w), z, r_in, r_cut, out);
    for (int a = 0; a < 4; ++a) Phi_out[a*N3+gid] = out[a];
}

__global__ void compact_taper_kernel(
    const double* __restrict__ Phi_in, int N, double L, double r_in, double r_cut, double* __restrict__ Phi_out
) {
    int gid = blockDim.x*blockIdx.x + threadIdx.x; int N3 = N*N*N; if (gid >= N3) return;
    int k = gid%N, tmp = gid/N, j = tmp%N, i = tmp/N;
    double h = L / (double)N;
    double x = -0.5*L + (i+0.5)*h, y = -0.5*L + (j+0.5)*h, z = -0.5*L + (k+0.5)*h;
    double r = sqrt(x*x + y*y + z*z);
    double v0=Phi_in[0*N3+gid], v1=Phi_in[1*N3+gid], v2=Phi_in[2*N3+gid], v3=Phi_in[3*N3+gid];
    if (r >= r_cut) { Phi_out[0*N3+gid]=1; Phi_out[1*N3+gid]=0; Phi_out[2*N3+gid]=0; Phi_out[3*N3+gid]=0; return; }
    if (r > r_in) {
        double s = 1.0 - smoothstep5_dev((r - r_in)/(r_cut - r_in));
        double vn = sqrt(v1*v1 + v2*v2 + v3*v3);
        double th = s * atan2(vn, v0);
        if (vn > 1e-15) { double f=sin(th)/vn; v0=cos(th); v1*=f; v2*=f; v3*=f; }
        else { v0=1; v1=0; v2=0; v3=0; }
    }
    Phi_out[0*N3+gid]=v0; Phi_out[1*N3+gid]=v1; Phi_out[2*N3+gid]=v2; Phi_out[3*N3+gid]=v3;
}

__global__ void wzw_7a_cap_panel_kernel(
    const double* __restrict__ Phi0, int N, double h, int order, double dV,
    const double* __restrict__ g_re,  const double* __restrict__ g_im,
    const double* __restrict__ gt_re, const double* __restrict__ gt_im,
    const double* __restrict__ gs_re, const double* __restrict__ gs_im,
    const double* __restrict__ w_ts, int nq, double pref_im,
    double* __restrict__ out_re, double* __restrict__ out_im
) {
    int gid = blockDim.x*blockIdx.x + threadIdx.x; int N3 = N*N*N; if (gid >= N3) return;
    int k = gid%N, tmp = gid/N, j = tmp%N, i = tmp/N;
    int pad = (order == 4) ? 2 : 3;
    if (i < pad || i >= N-pad || j < pad || j >= N-pad || k < pad || k >= N-pad) {
        out_re[gid]=0.0; out_im[gid]=0.0; return;
    }

    double P[4] = {Phi0[0*N3+gid], Phi0[1*N3+gid], Phi0[2*N3+gid], Phi0[3*N3+gid]};
    double Lvec[3][3];
    su2_geodesic_mc_spatial(Phi0, N, i, j, k, h, order, Lvec);
    double gmag = 0.0;
    for (int a=0;a<3;++a) for (int c=0;c<3;++c) gmag += fabs(Lvec[a][c]);
    if (gmag < 1e-18) { out_re[gid]=0.0; out_im[gid]=0.0; return; }

    c64 U0[9], U0d[9], L0x[9], L0y[9], L0z[9];
    phi_to_su3(P, U0); dag3(U0, U0d);
    su2_vec_to_su3_mat(Lvec[0], L0x);
    su2_vec_to_su3_mat(Lvec[1], L0y);
    su2_vec_to_su3_mat(Lvec[2], L0z);

    double acc_re = 0.0, acc_im = 0.0;
    for (int q = 0; q < nq; ++q) {
        c64 g[9], gd[9], gt[9], gs[9], At[9], As[9], t1[9], t2[9], Lt[9], Ls[9];
        for (int m = 0; m < 9; ++m) {
            g[m]  = {g_re[q*9+m],  g_im[q*9+m]};
            gt[m] = {gt_re[q*9+m], gt_im[q*9+m]};
            gs[m] = {gs_re[q*9+m], gs_im[q*9+m]};
        }
        dag3(g, gd); mm3(gd, gt, At); mm3(gd, gs, As);
        mm3(U0d, At, t1); mm3(t1, U0, t2); for (int m=0;m<9;++m) Lt[m] = c_sub(t2[m], At[m]);
        mm3(U0d, As, t1); mm3(t1, U0, t2); for (int m=0;m<9;++m) Ls[m] = c_sub(t2[m], As[m]);
        c64 tr = wzw_trace3(Lt, Ls, L0x, L0y, L0z);
        double w = w_ts[q] * dV;
        acc_re += w * (-pref_im * tr.im);
        acc_im += w * ( pref_im * tr.re);
    }
    out_re[gid] = acc_re;
    out_im[gid] = acc_im;
}

__device__ __forceinline__ void qmul(const double a[4], const double b[4], double out[4]) {
    out[0] = a[0]*b[0] - a[1]*b[1] - a[2]*b[2] - a[3]*b[3];
    out[1] = a[0]*b[1] + a[1]*b[0] - (a[2]*b[3] - a[3]*b[2]);
    out[2] = a[0]*b[2] + a[2]*b[0] - (a[3]*b[1] - a[1]*b[3]);
    out[3] = a[0]*b[3] + a[3]*b[0] - (a[1]*b[2] - a[2]*b[1]);
}
__device__ __forceinline__ void qconj(const double a[4], double out[4]) {
    out[0]=a[0]; out[1]=-a[1]; out[2]=-a[2]; out[3]=-a[3];
}

__global__ void compute_qrel_tau_kernel(
    const double* __restrict__ Phi0, int N, double L, double r_in, double r_cut,
    double theta_rot, double alpha_iso,
    double* __restrict__ qrel_out,
    double* __restrict__ opq_buf,
    double* __restrict__ l2_buf
) {
    int gid = blockDim.x*blockIdx.x + threadIdx.x; int N3 = N*N*N; if (gid >= N3) return;
    int k = gid%N, tmp = gid/N, j = tmp%N, i = tmp/N;
    double h = L / (double)N;
    double x = -0.5*L + (i+0.5)*h, y = -0.5*L + (j+0.5)*h, z = -0.5*L + (k+0.5)*h;
    double p0[4] = {Phi0[0*N3+gid], Phi0[1*N3+gid], Phi0[2*N3+gid], Phi0[3*N3+gid]};
    double ct = cos(theta_rot), st = sin(theta_rot);
    double pr[4];
    sample_phi_tricubic(Phi0, N, L, x*ct + y*st, -x*st + y*ct, z, r_in, r_cut, pr);
    double A[4]  = {cos(alpha_iso), 0, 0,  sin(alpha_iso)};
    double Ad[4] = {cos(alpha_iso), 0, 0, -sin(alpha_iso)};
    double p0d[4], t1[4], t2[4], qr[4];
    qconj(p0, p0d);
    if (l2_buf != nullptr) {
        double p_iso[4]; qmul(A, p0, t1); qmul(t1, Ad, p_iso);
        double d0=pr[0]-p_iso[0], d1=pr[1]-p_iso[1], d2=pr[2]-p_iso[2], d3=pr[3]-p_iso[3];
        l2_buf[gid] = 2.0*(d0*d0 + d1*d1 + d2*d2 + d3*d3);
    }
    qmul(Ad, pr, t1); qmul(t1, A, t2); qmul(t2, p0d, qr);
    for (int a = 0; a < 4; ++a) qrel_out[a*N3+gid] = qr[a];
    if (opq_buf != nullptr) opq_buf[gid] = 1.0 + qr[0];
}

__device__ __forceinline__ void eval_collar_from_qrel(
    const double p0[4], const double qr[4], double alpha_iso, double s_sig, double out[4]
) {
    double qv = sqrt(qr[1]*qr[1] + qr[2]*qr[2] + qr[3]*qr[3]);
    double ang_s = s_sig * atan2(qv, qr[0]);
    double qs[4] = {1.0, 0.0, 0.0, 0.0};
    if (qv > 1e-14) { double f=sin(ang_s)/qv; qs[0]=cos(ang_s); qs[1]=qr[1]*f; qs[2]=qr[2]*f; qs[3]=qr[3]*f; }
    double C[4], t1[4];
    double A[4]  = {cos(alpha_iso), 0, 0,  sin(alpha_iso)};
    double Ad[4] = {cos(alpha_iso), 0, 0, -sin(alpha_iso)};
    qmul(qs, p0, C); qmul(A, C, t1); qmul(t1, Ad, out);
}

__global__ void wzw_7a_collar_tau_kernel(
    const double* __restrict__ Phi0,
    const double* __restrict__ qrel_c,
    const double* __restrict__ qrel_tm,
    const double* __restrict__ qrel_tp,
    int N, double h, int order, double inv_2eps, double sgn_t, double dV,
    double al_c, double al_tm, double al_tp,
    const double* __restrict__ s_c_arr,
    const double* __restrict__ s_m_arr,
    const double* __restrict__ s_p_arr,
    const double* __restrict__ w_arr,
    int ns, double pref_im,
    double* __restrict__ out_re, double* __restrict__ out_im
) {
    int gid = blockDim.x*blockIdx.x + threadIdx.x; int N3 = N*N*N; if (gid >= N3) return;
    int k = gid%N, tmp = gid/N, j = tmp%N, i = tmp/N;
    int pad = (order == 4) ? 2 : 3;
    if (i < pad || i >= N-pad || j < pad || j >= N-pad || k < pad || k >= N-pad) {
        out_re[gid]=0.0; out_im[gid]=0.0; return;
    }
    double p0[4], qrc[4], qrm[4], qrp[4];
    for (int a=0;a<4;++a) {
        p0[a]=Phi0[a*N3+gid]; qrc[a]=qrel_c[a*N3+gid]; qrm[a]=qrel_tm[a*N3+gid]; qrp[a]=qrel_tp[a*N3+gid];
    }
    double are = 0.0, aim = 0.0;
    const int offs4[4] = {-2,-1,1,2};
    const int offs6[6] = {-3,-2,-1,1,2,3};
    for (int q = 0; q < ns; ++q) {
        double sc = s_c_arr[q], sm = s_m_arr[q], sp = s_p_arr[q];
        double pc[4], ptm[4], ptp[4], psm[4], psp[4];
        eval_collar_from_qrel(p0, qrc, al_c, sc, pc);
        eval_collar_from_qrel(p0, qrm, al_tm, sc, ptm);
        eval_collar_from_qrel(p0, qrp, al_tp, sc, ptp);
        eval_collar_from_qrel(p0, qrc, al_c, sm, psm);
        eval_collar_from_qrel(p0, qrc, al_c, sp, psp);
        double xit[3], xis[3];
        double xi_tm[3], xi_tp[3], xi_sm[3], xi_sp[3];
        su2_rel_log(pc, ptm, xi_tm); su2_rel_log(pc, ptp, xi_tp);
        su2_rel_log(pc, psm, xi_sm); su2_rel_log(pc, psp, xi_sp);
        for (int c=0;c<3;++c) {
            xit[c] = sgn_t * (xi_tp[c] - xi_tm[c]) * inv_2eps;
            xis[c] = (xi_sp[c] - xi_sm[c]) * inv_2eps;
        }
        double Lvec[3][3];
        if (order == 4) {
            double inv12h = 1.0/(12.0*h);
            for (int ax=0;ax<3;++ax) {
                double xi[4][3];
                for (int s=0;s<4;++s) {
                    int g = idx3(i+(ax==0?offs4[s]:0), j+(ax==1?offs4[s]:0), k+(ax==2?offs4[s]:0), N);
                    double p0n[4], qrn[4], pn[4];
                    for(int a=0;a<4;++a){p0n[a]=Phi0[a*N3+g]; qrn[a]=qrel_c[a*N3+g];}
                    eval_collar_from_qrel(p0n, qrn, al_c, sc, pn);
                    su2_rel_log(pc, pn, xi[s]);
                }
                for(int c=0;c<3;++c) Lvec[ax][c]=(-xi[3][c]+8.0*xi[2][c]-8.0*xi[1][c]+xi[0][c])*inv12h;
            }
        } else {
            double inv60h = 1.0/(60.0*h);
            for (int ax=0;ax<3;++ax) {
                double xi[6][3];
                for (int s=0;s<6;++s) {
                    int g = idx3(i+(ax==0?offs6[s]:0), j+(ax==1?offs6[s]:0), k+(ax==2?offs6[s]:0), N);
                    double p0n[4], qrn[4], pn[4];
                    for(int a=0;a<4;++a){p0n[a]=Phi0[a*N3+g]; qrn[a]=qrel_c[a*N3+g];}
                    eval_collar_from_qrel(p0n, qrn, al_c, sc, pn);
                    su2_rel_log(pc, pn, xi[s]);
                }
                for(int c=0;c<3;++c) Lvec[ax][c]=(-xi[0][c]+9.0*xi[1][c]-45.0*xi[2][c]+45.0*xi[3][c]-9.0*xi[4][c]+xi[5][c])*inv60h;
            }
        }
        c64 Lt[9], Ls[9], Lx[9], Ly[9], Lz[9];
        su2_vec_to_su3_mat(xit, Lt); su2_vec_to_su3_mat(xis, Ls);
        su2_vec_to_su3_mat(Lvec[0], Lx); su2_vec_to_su3_mat(Lvec[1], Ly); su2_vec_to_su3_mat(Lvec[2], Lz);
        c64 tr = wzw_trace3(Lt, Ls, Lx, Ly, Lz);
        double w = w_arr[q] * dV;
        are += w * (-pref_im * tr.im);
        aim += w * ( pref_im * tr.re);
    }
    out_re[gid] = are;
    out_im[gid] = aim;
}

// --- 4x4 SU(4) Two-Core Exchange Helpers & Kernels ---
__device__ __forceinline__ void mm4(const c64 A[16], const c64 B[16], c64 C[16]) {
    for (int r = 0; r < 4; ++r)
      for (int c = 0; c < 4; ++c) {
        c64 s = {0.0, 0.0};
        for (int k = 0; k < 4; ++k) s = c_add(s, c_mul(A[4*r+k], B[4*k+c]));
        C[4*r+c] = s;
      }
}
__device__ __forceinline__ void comm4(const c64 A[16], const c64 B[16], c64 C[16]) {
    c64 AB[16], BA[16]; mm4(A, B, AB); mm4(B, A, BA);
    for (int i = 0; i < 16; ++i) C[i] = c_sub(AB[i], BA[i]);
}
__device__ __forceinline__ void dag4(const c64 A[16], c64 Ad[16]) {
    for (int r = 0; r < 4; ++r) for (int c = 0; c < 4; ++c) Ad[4*r+c] = c_conj(A[4*c+r]);
}
__device__ c64 wzw_trace4(const c64 Lt[16], const c64 Ls[16], const c64 Lx[16], const c64 Ly[16], const c64 Lz[16]) {
    c64 W01[16], W02[16], W03[16], W12[16], W13[16], W23[16];
    comm4(Ls, Lx, W01); comm4(Ls, Ly, W02); comm4(Ls, Lz, W03);
    comm4(Lx, Ly, W12); comm4(Lx, Lz, W13); comm4(Ly, Lz, W23);
    c64 P1[16], P2[16], P3[16], P4[16], P5[16], P6[16], Q4[16];
    mm4(W01, W23, P1); mm4(W23, W01, P2);
    mm4(W02, W13, P3); mm4(W13, W02, P4);
    mm4(W03, W12, P5); mm4(W12, W03, P6);
    for (int i = 0; i < 16; ++i)
        Q4[i] = c_add(c_sub(c_add(P1[i], P2[i]), c_add(P3[i], P4[i])), c_add(P5[i], P6[i]));
    c64 tr = {0.0, 0.0};
    for (int r = 0; r < 4; ++r) for (int k = 0; k < 4; ++k) tr = c_add(tr, c_mul(Lt[4*r+k], Q4[4*k+r]));
    return tr;
}

__device__ __forceinline__ void proj2(double nx, double ny, double nz, c64 P[4]) {
    P[0]={0.5*(1.0+nz), 0.0}; P[1]={0.5*nx, -0.5*ny}; P[2]={0.5*nx, 0.5*ny}; P[3]={0.5*(1.0-nz), 0.0};
}
__device__ __forceinline__ void build_su4_single(const c64 P[4], const double phi[4], c64 U[16]) {
    c64 D[4]={{phi[0]-1.0,phi[3]},{phi[2],phi[1]},{-phi[2],phi[1]},{phi[0]-1.0,-phi[3]}};
    for (int a=0;a<2;++a) for (int b=0;b<2;++b) for (int r=0;r<2;++r) for (int c=0;c<2;++c) {
        int row=2*a+r, col=2*b+c;
        c64 v = c_mul(P[2*a+b], D[2*r+c]);
        if (row==col) v.re += 1.0;
        U[4*row+col] = v;
    }
}
__device__ __forceinline__ void build_su4_ortho(const c64 P1[4], const double p1[4], const c64 P2[4], const double p2[4], c64 U[16]) {
    c64 U1[4]={{p1[0],p1[3]},{p1[2],p1[1]},{-p1[2],p1[1]},{p1[0],-p1[3]}};
    c64 U2[4]={{p2[0],p2[3]},{p2[2],p2[1]},{-p2[2],p2[1]},{p2[0],-p2[3]}};
    for (int a=0;a<2;++a) for (int b=0;b<2;++b) for (int r=0;r<2;++r) for (int c=0;c<2;++c)
        U[4*(2*a+r)+(2*b+c)] = c_add(c_mul(P1[2*a+b], U1[2*r+c]), c_mul(P2[2*a+b], U2[2*r+c]));
}
__device__ __forceinline__ void kron_add_su4(const c64 P1[4], const double v1[3], const c64 P2[4], const double v2[3], c64 L[16]) {
    c64 X1[4]={{0,v1[2]},{v1[1],v1[0]},{-v1[1],v1[0]},{0,-v1[2]}};
    c64 X2[4]={{0,v2[2]},{v2[1],v2[0]},{-v2[1],v2[0]},{0,-v2[2]}};
    for (int a=0;a<2;++a) for (int b=0;b<2;++b) for (int r=0;r<2;++r) for (int c=0;c<2;++c)
        L[4*(2*a+r)+(2*b+c)] = c_add(c_mul(P1[2*a+b], X1[2*r+c]), c_mul(P2[2*a+b], X2[2*r+c]));
}

__device__ __forceinline__ void lag6_weights(double t, double w[6]) {
    double tm2 = t + 2.0, tm1 = t + 1.0, t0 = t, tp1 = t - 1.0, tp2 = t - 2.0, tp3 = t - 3.0;
    w[0] = -(tm1*t0*tp1*tp2*tp3) / 120.0;
    w[1] =  (tm2*t0*tp1*tp2*tp3) / 24.0;
    w[2] = -(tm2*tm1*tp1*tp2*tp3) / 12.0;
    w[3] =  (tm2*tm1*t0*tp2*tp3) / 12.0;
    w[4] = -(tm2*tm1*t0*tp1*tp3) / 24.0;
    w[5] =  (tm2*tm1*t0*tp1*tp2) / 120.0;
}

__device__ void sample_phi_lag6(
    const double* __restrict__ Phi, int N, double L,
    double x, double y, double z, double r_in, double r_cut, double out[4]
) {
    double r = sqrt(x*x + y*y + z*z);
    if (r >= r_cut) { out[0]=1.0; out[1]=0.0; out[2]=0.0; out[3]=0.0; return; }
    double h = L / (double)N;
    double fx = (x + 0.5*L)/h - 0.5, fy = (y + 0.5*L)/h - 0.5, fz = (z + 0.5*L)/h - 0.5;
    int ix = (int)floor(fx), iy = (int)floor(fy), iz = (int)floor(fz);
    if (ix < 2 || ix >= N-3 || iy < 2 || iy >= N-3 || iz < 2 || iz >= N-3) {
        out[0]=1.0; out[1]=0.0; out[2]=0.0; out[3]=0.0; return;
    }
    double wx[6], wy[6], wz[6];
    lag6_weights(fx - ix, wx); lag6_weights(fy - iy, wy); lag6_weights(fz - iz, wz);
    int N3 = N*N*N;
    double v[4] = {0.0, 0.0, 0.0, 0.0};
    for (int dx = -2; dx <= 3; ++dx)
      for (int dy = -2; dy <= 3; ++dy)
        for (int dz = -2; dz <= 3; ++dz) {
            double w = wx[dx+2]*wy[dy+2]*wz[dz+2];
            int g = idx3(ix+dx, iy+dy, iz+dz, N);
            v[0] += w*Phi[0*N3+g]; v[1] += w*Phi[1*N3+g]; v[2] += w*Phi[2*N3+g]; v[3] += w*Phi[3*N3+g];
        }
    double nrm = sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2] + v[3]*v[3]);
    if (nrm < 1e-15) { out[0]=1.0; out[1]=0.0; out[2]=0.0; out[3]=0.0; return; }
    v[0]/=nrm; v[1]/=nrm; v[2]/=nrm; v[3]/=nrm;
    if (r > r_in) {
        double s = 1.0 - smoothstep5_dev((r - r_in)/(r_cut - r_in));
        double vn = sqrt(v[1]*v[1] + v[2]*v[2] + v[3]*v[3]);
        double th = s * atan2(vn, v[0]);
        if (vn > 1e-15) {
            double fac = sin(th)/vn;
            out[0]=cos(th); out[1]=v[1]*fac; out[2]=v[2]*fac; out[3]=v[3]*fac;
        } else {
            out[0]=1.0; out[1]=0.0; out[2]=0.0; out[3]=0.0;
        }
    } else {
        out[0]=v[0]; out[1]=v[1]; out[2]=v[2]; out[3]=v[3];
    }
}

__global__ void shift_core_7b_kernel(
    const double* __restrict__ Phi_src, int N_src, double L_src,
    int N_dst, double L_dst, double cx, double cy, double cz,
    double r_in, double r_cut, double* __restrict__ Phi_dst
) {
    int gid = blockDim.x*blockIdx.x + threadIdx.x; int N3 = N_dst*N_dst*N_dst; if (gid >= N3) return;
    int k = gid%N_dst, tmp = gid/N_dst, j = tmp%N_dst, i = tmp/N_dst;
    double h = L_dst / (double)N_dst;
    double x = -0.5*L_dst + (i+0.5)*h - cx, y = -0.5*L_dst + (j+0.5)*h - cy, z = -0.5*L_dst + (k+0.5)*h - cz;
    double out[4];
    sample_phi_lag6(Phi_src, N_src, L_src, x, y, z, r_in, r_cut, out);
    for (int a = 0; a < 4; ++a) Phi_dst[a*N3+gid] = out[a];
}

__device__ __forceinline__ void su2_mc_from_dphi(const double p[4], const double dp[4], double xvec[3]) {
    xvec[0] = p[0]*dp[1] - dp[0]*p[1] + (p[2]*dp[3] - p[3]*dp[2]);
    xvec[1] = p[0]*dp[2] - dp[0]*p[2] + (p[3]*dp[1] - p[1]*dp[3]);
    xvec[2] = p[0]*dp[3] - dp[0]*p[3] + (p[1]*dp[2] - p[2]*dp[1]);
}

__global__ void wzw_7b_ann1_tau_kernel(
    const double* __restrict__ Phi1, const double* __restrict__ Phi2,
    const double* __restrict__ dP1x, const double* __restrict__ dP1y, const double* __restrict__ dP1z,
    const double* __restrict__ dP2x, const double* __restrict__ dP2y, const double* __restrict__ dP2z,
    const double* __restrict__ Phi1_tm, const double* __restrict__ Phi1_tp,
    const double* __restrict__ Phi2_tm, const double* __restrict__ Phi2_tp,
    int N, double inv_2eps, double dV,
    const double* __restrict__ n1_c,  const double* __restrict__ n1_tm, const double* __restrict__ n1_tp,
    const double* __restrict__ n1_sm, const double* __restrict__ n1_sp,
    const double* __restrict__ n2_c,  const double* __restrict__ n2_tm, const double* __restrict__ n2_tp,
    const double* __restrict__ n2_sm, const double* __restrict__ n2_sp,
    const double* __restrict__ w_ts, int ns, double pref_im,
    double* __restrict__ out_re, double* __restrict__ out_im
) {
    int gid = blockDim.x*blockIdx.x + threadIdx.x; int N3 = N*N*N; if (gid >= N3) return;
    double p1c[4], p2c[4];
    for (int a=0;a<4;++a) { p1c[a]=Phi1[a*N3+gid]; p2c[a]=Phi2[a*N3+gid]; }
    bool act1 = (fabs(1.0-p1c[0]) > 1e-16) || (fabs(p1c[1])+fabs(p1c[2])+fabs(p1c[3]) > 1e-16);
    bool act2 = (fabs(1.0-p2c[0]) > 1e-16) || (fabs(p2c[1])+fabs(p2c[2])+fabs(p2c[3]) > 1e-16);
    if (!act1 && !act2) { out_re[gid]=0.0; out_im[gid]=0.0; return; }

    double X1[3][3] = {{0,0,0},{0,0,0},{0,0,0}};
    double X2[3][3] = {{0,0,0},{0,0,0},{0,0,0}};
    if (act1) {
        double dx[4], dy[4], dz[4];
        for (int a=0;a<4;++a) { dx[a]=dP1x[a*N3+gid]; dy[a]=dP1y[a*N3+gid]; dz[a]=dP1z[a*N3+gid]; }
        su2_mc_from_dphi(p1c, dx, X1[0]); su2_mc_from_dphi(p1c, dy, X1[1]); su2_mc_from_dphi(p1c, dz, X1[2]);
    }
    if (act2) {
        double dx[4], dy[4], dz[4];
        for (int a=0;a<4;++a) { dx[a]=dP2x[a*N3+gid]; dy[a]=dP2y[a*N3+gid]; dz[a]=dP2z[a*N3+gid]; }
        su2_mc_from_dphi(p2c, dx, X2[0]); su2_mc_from_dphi(p2c, dy, X2[1]); su2_mc_from_dphi(p2c, dz, X2[2]);
    }

    double p1_tm[4], p1_tp[4], p2_tm[4], p2_tp[4];
    for (int a=0;a<4;++a) {
        p1_tm[a]=Phi1_tm[a*N3+gid]; p1_tp[a]=Phi1_tp[a*N3+gid];
        p2_tm[a]=Phi2_tm[a*N3+gid]; p2_tp[a]=Phi2_tp[a*N3+gid];
    }

    double acc_re = 0.0, acc_im = 0.0;
    for (int q = 0; q < ns; ++q) {
        c64 P1c[4], P1tm[4], P1tp[4], P1sm[4], P1sp[4];
        c64 P2c[4], P2tm[4], P2tp[4], P2sm[4], P2sp[4];
        proj2(n1_c[3*q],  n1_c[3*q+1],  n1_c[3*q+2],  P1c);
        proj2(n1_tm[3*q], n1_tm[3*q+1], n1_tm[3*q+2], P1tm);
        proj2(n1_tp[3*q], n1_tp[3*q+1], n1_tp[3*q+2], P1tp);
        proj2(n1_sm[3*q], n1_sm[3*q+1], n1_sm[3*q+2], P1sm);
        proj2(n1_sp[3*q], n1_sp[3*q+1], n1_sp[3*q+2], P1sp);

        proj2(n2_c[3*q],  n2_c[3*q+1],  n2_c[3*q+2],  P2c);
        proj2(n2_tm[3*q], n2_tm[3*q+1], n2_tm[3*q+2], P2tm);
        proj2(n2_tp[3*q], n2_tp[3*q+1], n2_tp[3*q+2], P2tp);
        proj2(n2_sm[3*q], n2_sm[3*q+1], n2_sm[3*q+2], P2sm);
        proj2(n2_sp[3*q], n2_sp[3*q+1], n2_sp[3*q+2], P2sp);

        auto eval_U = [](const c64 Pa[4], const double pa[4], const c64 Pb[4], const double pb[4], c64 Uout[16]) {
            c64 Ua[16], Ub[16]; build_su4_single(Pa, pa, Ua); build_su4_single(Pb, pb, Ub); mm4(Ua, Ub, Uout);
        };

        c64 Uc[16], Ud[16], Utm[16], Utp[16], Usm[16], Usp[16], dUt[16], dUs[16], Lt[16], Ls[16], Lx[16], Ly[16], Lz[16];
        eval_U(P1c, p1c, P2c, p2c, Uc); dag4(Uc, Ud);
        eval_U(P1tm, p1_tm, P2tm, p2_tm, Utm); eval_U(P1tp, p1_tp, P2tp, p2_tp, Utp);
        eval_U(P1sm, p1c,   P2sm, p2c,   Usm); eval_U(P1sp, p1c,   P2sp, p2c,   Usp);
        for (int m=0;m<16;++m) {
            dUt[m] = c_scale(c_sub(Utp[m], Utm[m]), inv_2eps);
            dUs[m] = c_scale(c_sub(Usp[m], Usm[m]), inv_2eps);
        }
        mm4(Ud, dUt, Lt); mm4(Ud, dUs, Ls);
        kron_add_su4(P1c, X1[0], P2c, X2[0], Lx);
        kron_add_su4(P1c, X1[1], P2c, X2[1], Ly);
        kron_add_su4(P1c, X1[2], P2c, X2[2], Lz);

        c64 tr = wzw_trace4(Lt, Ls, Lx, Ly, Lz);
        double w = w_ts[q] * dV;
        acc_re += w * (-pref_im * tr.im);
        acc_im += w * ( pref_im * tr.re);
    }
    out_re[gid] = acc_re;
    out_im[gid] = acc_im;
}

__global__ void wzw_7b_ann2_node_kernel(
    const double* __restrict__ Phi1, const double* __restrict__ Phi2,
    const double* __restrict__ Phi1_tm, const double* __restrict__ Phi1_tp,
    const double* __restrict__ Phi2_tm, const double* __restrict__ Phi2_tp,
    const double* __restrict__ Phi1_sm, const double* __restrict__ Phi1_sp,
    const double* __restrict__ Phi2_sm, const double* __restrict__ Phi2_sp,
    int N, double h, int order, double inv_2eps, double dV, double w_ts,
    double n1x, double n1y, double n1z,
    double n1x_tm, double n1y_tm, double n1z_tm,
    double n1x_tp, double n1y_tp, double n1z_tp,
    double pref_im, double* __restrict__ out_re, double* __restrict__ out_im
) {
    int gid = blockDim.x*blockIdx.x + threadIdx.x; int N3 = N*N*N; if (gid >= N3) return;
    int k = gid%N, tmp = gid/N, j = tmp%N, i = tmp/N;
    int pad = (order == 4) ? 2 : 3;
    if (i < pad || i >= N-pad || j < pad || j >= N-pad || k < pad || k >= N-pad) {
        out_re[gid]=0.0; out_im[gid]=0.0; return;
    }
    double p1c[4], p2c[4];
    for (int a=0;a<4;++a) { p1c[a]=Phi1[a*N3+gid]; p2c[a]=Phi2[a*N3+gid]; }
    bool act1 = (fabs(1.0-p1c[0]) > 1e-16) || (fabs(p1c[1])+fabs(p1c[2])+fabs(p1c[3]) > 1e-16);
    bool act2 = (fabs(1.0-p2c[0]) > 1e-16) || (fabs(p2c[1])+fabs(p2c[2])+fabs(p2c[3]) > 1e-16);
    if (!act1 && !act2) { out_re[gid]=0.0; out_im[gid]=0.0; return; }

    double X1[3][3] = {{0,0,0},{0,0,0},{0,0,0}};
    double X2[3][3] = {{0,0,0},{0,0,0},{0,0,0}};
    if (act1) su2_geodesic_mc_spatial(Phi1, N, i, j, k, h, order, X1);
    if (act2) su2_geodesic_mc_spatial(Phi2, N, i, j, k, h, order, X2);

    c64 P1c[4], P2c[4], P1tm[4], P2tm[4], P1tp[4], P2tp[4];
    proj2(n1x, n1y, n1z, P1c);           proj2(-n1x, -n1y, -n1z, P2c);
    proj2(n1x_tm, n1y_tm, n1z_tm, P1tm); proj2(-n1x_tm, -n1y_tm, -n1z_tm, P2tm);
    proj2(n1x_tp, n1y_tp, n1z_tp, P1tp); proj2(-n1x_tp, -n1y_tp, -n1z_tp, P2tp);

    double p1tm[4], p1tp[4], p2tm[4], p2tp[4], p1sm[4], p1sp[4], p2sm[4], p2sp[4];
    for (int a=0;a<4;++a) {
        p1tm[a]=Phi1_tm[a*N3+gid]; p1tp[a]=Phi1_tp[a*N3+gid];
        p2tm[a]=Phi2_tm[a*N3+gid]; p2tp[a]=Phi2_tp[a*N3+gid];
        p1sm[a]=Phi1_sm[a*N3+gid]; p1sp[a]=Phi1_sp[a*N3+gid];
        p2sm[a]=Phi2_sm[a*N3+gid]; p2sp[a]=Phi2_sp[a*N3+gid];
    }

    c64 Uc[16], Ud[16], Utm[16], Utp[16], Usm[16], Usp[16], dUt[16], dUs[16], Lt[16], Ls[16], Lx[16], Ly[16], Lz[16];
    build_su4_ortho(P1c, p1c, P2c, p2c, Uc); dag4(Uc, Ud);
    build_su4_ortho(P1tm, p1tm, P2tm, p2tm, Utm); build_su4_ortho(P1tp, p1tp, P2tp, p2tp, Utp);
    build_su4_ortho(P1c,  p1sm, P2c,  p2sm, Usm); build_su4_ortho(P1c,  p1sp, P2c,  p2sp, Usp);
    for (int m=0;m<16;++m) {
        dUt[m] = c_scale(c_sub(Utp[m], Utm[m]), inv_2eps);
        dUs[m] = c_scale(c_sub(Usp[m], Usm[m]), inv_2eps);
    }
    mm4(Ud, dUt, Lt); mm4(Ud, dUs, Ls);
    kron_add_su4(P1c, X1[0], P2c, X2[0], Lx);
    kron_add_su4(P1c, X1[1], P2c, X2[1], Ly);
    kron_add_su4(P1c, X1[2], P2c, X2[2], Lz);

    c64 tr = wzw_trace4(Lt, Ls, Lx, Ly, Lz);
    double w = w_ts * dV;
    out_re[gid] = w * (-pref_im * tr.im);
    out_im[gid] = w * ( pref_im * tr.re);
}

}
'''


def run_self_checks(cp_mod, k_7a_cap) -> dict[str, Any]:
    rng = np.random.default_rng(20261228)

    def _rand_su(n: int) -> np.ndarray:
        A = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
        H = A - A.conj().T
        return H - (np.trace(H) / n) * np.eye(n)

    m3 = [_rand_su(3) for _ in range(5)]
    tr3 = _py_wzw_trace_nxn(m3)
    tr3_swap = _py_wzw_trace_nxn([m3[1], m3[0], m3[2], m3[3], m3[4]])
    su3_err = float(max(abs(tr3.real), abs(tr3 + tr3_swap)) / max(1.0, abs(tr3)))

    m4 = [_rand_su(4) for _ in range(5)]
    tr4 = _py_wzw_trace_nxn(m4)
    tr4_swap = _py_wzw_trace_nxn([m4[0], m4[2], m4[1], m4[3], m4[4]])
    su4_err = float(max(abs(tr4.real), abs(tr4 + tr4_swap)) / max(1.0, abs(tr4)))

    # Verify unitarity and identical boundary conjugation of all 3 SU(3) cap fillings
    bdy_max_err = 0.0
    u_test = np.array([[0.6 + 0.3j, 0.5 + 0.5477225575j, 0.0],
                       [-0.5 + 0.5477225575j, 0.6 - 0.3j, 0.0],
                       [0.0, 0.0, 1.0]], dtype=np.complex128)
    for tau in (0.13, 0.37, 0.71):
        g_ref = _g_su3_cap(tau, 0.5, 1, "std")
        u_ref = g_ref @ u_test @ g_ref.conj().T
        for fill in ("std", "altfill_deformed", "altfill_13block"):
            g0 = _g_su3_cap(tau, 0.0, 1, fill)
            gm = _g_su3_cap(tau, 0.27, 1, fill)
            g1 = _g_su3_cap(tau, 0.5, 1, fill)
            bdy_max_err = max(
                bdy_max_err,
                float(np.max(np.abs(g0 - np.eye(3)))),
                float(np.max(np.abs(gm.conj().T @ gm - np.eye(3)))),
                float(abs(np.linalg.det(gm) - 1.0)),
                float(np.max(np.abs(g1 @ u_test @ g1.conj().T - u_ref))),
            )

    # Direct CUDA vs pure-NumPy FP64 kernel equivalence on 10^3 grid
    N = 10
    L = 4.0
    h = L / N
    dV = h**3
    coords = np.linspace(-0.5 * L + 0.5 * h, 0.5 * L - 0.5 * h, N, dtype=np.float64)
    X, Y, Z = np.meshgrid(coords, coords, coords, indexing="ij")
    R = np.sqrt(X * X + Y * Y + Z * Z + 1e-12)
    F = math.pi * np.exp(-R / 0.7)
    Phi_np = np.stack([np.cos(F), np.sin(F) * X / R, np.sin(F) * Y / R, np.sin(F) * Z / R], axis=0)
    Phi_np /= np.sqrt(np.sum(Phi_np**2, axis=0, keepdims=True))

    tau, sig, eps_fd = 0.23, 0.31, 1e-4
    gc = _g_su3_cap(tau, sig, 1, "altfill_deformed")
    gt = (-_g_su3_cap(tau + 2 * eps_fd, sig, 1, "altfill_deformed") + 8 * _g_su3_cap(tau + eps_fd, sig, 1, "altfill_deformed") - 8 * _g_su3_cap(tau - eps_fd, sig, 1, "altfill_deformed") + _g_su3_cap(tau - 2 * eps_fd, sig, 1, "altfill_deformed")) / (12 * eps_fd)
    gs = (-_g_su3_cap(tau, sig + 2 * eps_fd, 1, "altfill_deformed") + 8 * _g_su3_cap(tau, sig + eps_fd, 1, "altfill_deformed") - 8 * _g_su3_cap(tau, sig - eps_fd, 1, "altfill_deformed") + _g_su3_cap(tau, sig - 2 * eps_fd, 1, "altfill_deformed")) / (12 * eps_fd)
    pref_im = -3.0 / (48.0 * math.pi**2)

    gd = gc.conj().T
    At, As = gd @ gt, gd @ gs
    offs = (-2, -1, 1, 2)
    wts = (1.0 / (12.0 * h), -8.0 / (12.0 * h), 8.0 / (12.0 * h), -1.0 / (12.0 * h))
    py_re = py_im = 0.0
    for i in range(2, N - 2):
        for j in range(2, N - 2):
            for k in range(2, N - 2):
                p0 = Phi_np[:, i, j, k]
                U0 = np.array([
                    [p0[0] + 1j * p0[3], p0[2] + 1j * p0[1], 0.0],
                    [-p0[2] + 1j * p0[1], p0[0] - 1j * p0[3], 0.0],
                    [0.0, 0.0, 1.0],
                ], dtype=np.complex128)
                U0d = U0.conj().T
                Lt = U0d @ At @ U0 - At
                Ls = U0d @ As @ U0 - As
                L_sp = []
                for ax in range(3):
                    lv = np.zeros(3, dtype=np.float64)
                    for o, w in zip(offs, wts):
                        pn = Phi_np[:, i + (o if ax == 0 else 0), j + (o if ax == 1 else 0), k + (o if ax == 2 else 0)]
                        lv += w * _py_su2_rel_log(p0, pn)
                    L_sp.append(np.array([
                        [1j * lv[2], lv[1] + 1j * lv[0], 0.0],
                        [-lv[1] + 1j * lv[0], -1j * lv[2], 0.0],
                        [0.0, 0.0, 0.0],
                    ], dtype=np.complex128))
                tr = _py_wzw_trace_nxn([Lt, Ls, L_sp[0], L_sp[1], L_sp[2]])
                py_re += dV * (-pref_im * tr.imag)
                py_im += dV * (pref_im * tr.real)

    N3 = N**3
    out_re = cp_mod.empty(N3, dtype=cp_mod.float64)
    out_im = cp_mod.empty(N3, dtype=cp_mod.float64)
    k_7a_cap(
        ((N3 + 255) // 256,), (256,),
        (
            cp_mod.asarray(Phi_np), N, h, 4, dV,
            cp_mod.asarray(gc.real.reshape(1, 9)), cp_mod.asarray(gc.imag.reshape(1, 9)),
            cp_mod.asarray(gt.real.reshape(1, 9)), cp_mod.asarray(gt.imag.reshape(1, 9)),
            cp_mod.asarray(gs.real.reshape(1, 9)), cp_mod.asarray(gs.imag.reshape(1, 9)),
            cp_mod.asarray([1.0], dtype=cp_mod.float64), 1, pref_im, out_re, out_im,
        ),
    )
    cu_re = float(cp_mod.sum(out_re))
    cu_im = float(cp_mod.sum(out_im))
    cuda_vs_py_err = float(math.hypot(cu_re - py_re, cu_im - py_im) / max(1.0, math.hypot(py_re, py_im)))
    passed = su3_err < 1e-12 and su4_err < 1e-12 and bdy_max_err < 1e-12 and cuda_vs_py_err < 1e-12
    assert passed, f"Self-check failed: su3={su3_err}, su4={su4_err}, bdy={bdy_max_err}, cu={cuda_vs_py_err}"
    return {
        "su3_trace_ident_err": su3_err,
        "su4_trace_ident_err": su4_err,
        "cap_fillings_unitarity_and_boundary_err": bdy_max_err,
        "cuda_vs_py_err": cuda_vs_py_err,
        "passed": True,
    }


def _summarize_phase(S_re: float, S_im: float, N_c: int, expected_sign: int) -> dict[str, Any]:
    phase = cmath.exp(complex(-S_im, S_re))
    gamma_re = S_re / float(N_c)
    gamma_im = S_im / float(N_c)
    return {
        "Gamma_WZW_unit_re": gamma_re,
        "Gamma_WZW_unit_im": gamma_im,
        "Gamma_WZW_unit_over_pi": gamma_re / math.pi,
        "S_WZW_re": S_re,
        "S_WZW_im": S_im,
        "S_WZW_over_pi": S_re / math.pi,
        "phase_re": float(phase.real),
        "phase_im": float(phase.imag),
        "expected_sign": int(expected_sign),
        "phase_err": float(abs(phase - complex(float(expected_sign), 0.0))),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="P284 RTX 3070 3D P282 Soliton + Literal 5D WZW Suite")
    ap.add_argument("--out", type=Path, default=Path("p284_gpu_results.json"))
    args = ap.parse_args()

    import cupy as cp

    t_total = time.perf_counter()
    dev = cp.cuda.Device(0)
    gpu_name = cp.cuda.runtime.getDeviceProperties(dev.id)["name"].decode("utf-8", errors="replace")
    print(f"=== P284 GPU Suite on {gpu_name} ===", flush=True)

    mod_p282 = cp.RawModule(code=_CUDA_P282_KERNELS_SRC)
    k_fl = mod_p282.get_function("p282_pointwise_flux")
    k_fo = mod_p282.get_function("p282_pointwise_force")
    k_btet = mod_p282.get_function("compute_b_tet_kernel")

    mod_wzw = cp.RawModule(code=_CUDA_WZW_KERNELS_SRC)
    k_deform = mod_wzw.get_function("deform_asym_kernel")
    k_taper = mod_wzw.get_function("compact_taper_kernel")
    k_7a_cap = mod_wzw.get_function("wzw_7a_cap_panel_kernel")
    k_qrel = mod_wzw.get_function("compute_qrel_tau_kernel")
    k_7a_col = mod_wzw.get_function("wzw_7a_collar_tau_kernel")
    k_shift_7b = mod_wzw.get_function("shift_core_7b_kernel")
    k_7b_ann1 = mod_wzw.get_function("wzw_7b_ann1_tau_kernel")
    k_7b_ann2 = mod_wzw.get_function("wzw_7b_ann2_node_kernel")

    sc = run_self_checks(cp, k_7a_cap)
    print(f"  [Self-Check] PASS su3={sc['su3_trace_ident_err']:.2e} su4={sc['su4_trace_ident_err']:.2e} "
          f"bdy={sc['cap_fillings_unitarity_and_boundary_err']:.2e} cuda_vs_py={sc['cuda_vs_py_err']:.2e}", flush=True)

    pts_lo, wts_lo = _simplex_duffy_quad(2)
    pts_hi, wts_hi = _simplex_duffy_quad(4)
    qpts_lo_g = cp.asarray(pts_lo.reshape(-1), dtype=cp.float64)
    qwts_lo_g = cp.asarray(wts_lo, dtype=cp.float64)
    qpts_hi_g = cp.asarray(pts_hi.reshape(-1), dtype=cp.float64)
    qwts_hi_g = cp.asarray(wts_hi, dtype=cp.float64)

    def calc_b_tet(Phi: cp.ndarray) -> float:
        N = int(Phi.shape[1])
        M = N - 1
        out = cp.empty(M * M * M, dtype=cp.float64)
        k_btet(((M**3 + 255) // 256,), (256,), (Phi, qpts_lo_g, qwts_lo_g, len(wts_lo), qpts_hi_g, qwts_hi_g, len(wts_hi), N, out))
        return -_neumaier_sum(cp.asnumpy(out)) / (2.0 * math.pi**2)

    def relax_p282(N: int, L: float, B_target: int, label: str) -> tuple[cp.ndarray, dict[str, Any]]:
        t0 = time.perf_counter()
        h = L / N
        dV = h**3
        N3 = N**3
        blk = (N3 + 255) // 256
        m_pi_sq = M_PI_DIM**2
        m_V_sq = M_V_DIM**2

        coords = cp.linspace(-0.5 * L + 0.5 * h, 0.5 * L - 0.5 * h, N, dtype=cp.float64)
        X, Y, Z = cp.meshgrid(coords, coords, coords, indexing="ij")
        R2 = X**2 + Y**2 + Z**2
        R = cp.sqrt(R2 + 1e-30)

        fx = 2.0 * math.pi * cp.fft.fftfreq(N, d=h)
        fz = 2.0 * math.pi * cp.fft.rfftfreq(N, d=h)
        KX, KY, KZ = cp.meshgrid(fx, fx, fz, indexing="ij")
        K2 = KX**2 + KY**2 + KZ**2
        KX_d, KY_d, KZ_d = KX.copy(), KY.copy(), KZ.copy()
        KX_d[N // 2, :, :] = 0.0
        KY_d[:, N // 2, :] = 0.0
        KZ_d[:, :, -1] = 0.0
        inv_helm = 1.0 / (K2 + m_V_sq)
        inv_sob = 1.0 / (12.0 + K2)

        if B_target == 1:
            F = math.pi * cp.exp(-R / 0.30)
            Phi = cp.stack([cp.cos(F), cp.sin(F) * X / R, cp.sin(F) * Y / R, cp.sin(F) * Z / R], axis=0)
        else:
            den = cp.maximum(R2 + Z**2, 1e-30)
            nx2, ny2, nz2 = (X**2 - Y**2) / den, (2.0 * X * Y) / den, (2.0 * R * Z) / den
            nm = cp.sqrt(cp.maximum(nx2**2 + ny2**2 + nz2**2, 1e-30))
            F = math.pi * cp.exp(-R / 0.38)
            Phi = cp.stack([cp.cos(F), cp.sin(F) * nx2 / nm, cp.sin(F) * ny2 / nm, cp.sin(F) * nz2 / nm], axis=0)
        Phi = cp.ascontiguousarray(Phi / cp.sqrt(cp.sum(Phi**2, axis=0, keepdims=True)))

        Px = cp.empty_like(Phi)
        Py = cp.empty_like(Phi)
        Pz = cp.empty_like(Phi)
        lapP = cp.empty_like(Phi)
        Jx = cp.empty_like(Phi)
        Jy = cp.empty_like(Phi)
        Jz = cp.empty_like(Phi)
        F4 = cp.empty_like(Phi)
        force = cp.empty_like(Phi)
        B0 = cp.empty((N, N, N), dtype=cp.float64)
        e2_b = cp.empty(N3, dtype=cp.float64)
        e0_b = cp.empty(N3, dtype=cp.float64)
        e4_b = cp.empty(N3, dtype=cp.float64)
        ew_b = cp.empty(N3, dtype=cp.float64)
        ewg_b = cp.empty(N3, dtype=cp.float64)
        ewm_b = cp.empty(N3, dtype=cp.float64)

        def eval_ef(P_in: cp.ndarray):
            Ph = cp.fft.rfftn(P_in, axes=(1, 2, 3))
            Px[:] = cp.fft.irfftn(1j * KX_d[None] * Ph, s=(N, N, N), axes=(1, 2, 3))
            Py[:] = cp.fft.irfftn(1j * KY_d[None] * Ph, s=(N, N, N), axes=(1, 2, 3))
            Pz[:] = cp.fft.irfftn(1j * KZ_d[None] * Ph, s=(N, N, N), axes=(1, 2, 3))
            lapP[:] = cp.fft.irfftn(-K2[None] * Ph, s=(N, N, N), axes=(1, 2, 3))
            k_fl((blk,), (256,), (P_in, Px, Py, Pz, N3, KAPPA4_P282, m_pi_sq, B0, Jx, Jy, Jz, e2_b, e0_b, e4_b))
            F4[:] = cp.fft.irfftn(
                1j * (
                    KX_d[None] * cp.fft.rfftn(Jx, axes=(1, 2, 3))
                    + KY_d[None] * cp.fft.rfftn(Jy, axes=(1, 2, 3))
                    + KZ_d[None] * cp.fft.rfftn(Jz, axes=(1, 2, 3))
                ),
                s=(N, N, N), axes=(1, 2, 3),
            )
            w0h = cp.fft.rfftn(G_OMEGA_P282 * B0) * inv_helm
            w0 = cp.fft.irfftn(w0h, s=(N, N, N))
            Ex = cp.fft.irfftn(-1j * KX_d * w0h, s=(N, N, N))
            Ey = cp.fft.irfftn(-1j * KY_d * w0h, s=(N, N, N))
            Ez = cp.fft.irfftn(-1j * KZ_d * w0h, s=(N, N, N))
            k_fo((blk,), (256,), (P_in, Px, Py, Pz, lapP, F4, Ex, Ey, Ez, w0, B0, N3, G_OMEGA_P282, m_pi_sq, m_V_sq, force, ew_b, ewg_b, ewm_b))
            E2 = float(cp.sum(e2_b)) * dV
            E0 = float(cp.sum(e0_b)) * dV
            E4 = float(cp.sum(e4_b)) * dV
            Ew = float(cp.sum(ew_b)) * dV
            Ewg = float(cp.sum(ewg_b)) * dV
            Ewm = float(cp.sum(ewm_b)) * dV
            Et = E2 + E0 + E4 + Ew
            Ew_vir = -(Ewg + 3.0 * Ewm)
            vir = (E2 - E4 + 3.0 * E0 + Ew_vir) / Et
            return Et, E2, E0, E4, Ew, Ew_vir, vir, float(cp.sum(B0)) * dV

        m_hist = 8
        s_list: list[cp.ndarray] = []
        y_list: list[cp.ndarray] = []
        rho_list: list[float] = []
        Et, E2, E0, E4, Ew, Ew_vir, vir, B_sp = eval_ef(Phi)
        g = -force.copy()
        for it in range(130):
            q = g.copy()
            alphas = []
            for s_k, y_k, r_k in reversed(list(zip(s_list, y_list, rho_list))):
                a_k = r_k * float(cp.sum(s_k * q))
                alphas.append(a_k)
                q = q - a_k * y_k
            r = cp.fft.irfftn(cp.fft.rfftn(q, axes=(1, 2, 3)) * inv_sob[None], s=(N, N, N), axes=(1, 2, 3))
            if s_list:
                sy = float(cp.sum(s_list[-1] * y_list[-1]))
                yHy = float(cp.sum(y_list[-1] * cp.fft.irfftn(cp.fft.rfftn(y_list[-1], axes=(1, 2, 3)) * inv_sob[None], s=(N, N, N), axes=(1, 2, 3))))
                if yHy > 1e-30:
                    r *= sy / yHy
            for (s_k, y_k, r_k), a_k in zip(zip(s_list, y_list, rho_list), reversed(alphas)):
                b_k = r_k * float(cp.sum(y_k * r))
                r = r + s_k * (a_k - b_k)
            p = -r
            p -= cp.sum(Phi * p, axis=0)[None] * Phi
            dg = float(cp.sum(g * p))
            if dg >= 0.0:
                s_list.clear()
                y_list.clear()
                rho_list.clear()
                p = -cp.fft.irfftn(cp.fft.rfftn(g, axes=(1, 2, 3)) * inv_sob[None], s=(N, N, N), axes=(1, 2, 3))
                p -= cp.sum(Phi * p, axis=0)[None] * Phi
                dg = float(cp.sum(g * p))
            step_sz = 1.0
            ok = False
            for _ in range(15):
                Pn = Phi + step_sz * p
                Pn /= cp.sqrt(cp.sum(Pn**2, axis=0, keepdims=True))
                En, E2n, E0n, E4n, Ewn, Ewvn, vn, Bn = eval_ef(Pn)
                if En <= Et + 1e-4 * step_sz * dg:
                    ok = True
                    break
                step_sz *= 0.45
            if not ok:
                s_list.clear()
                y_list.clear()
                rho_list.clear()
                continue
            gn = -force.copy()
            s_vec = Pn - Phi
            s_vec -= cp.sum(Pn * s_vec, axis=0)[None] * Pn
            g_tr = g - cp.sum(Pn * g, axis=0)[None] * Pn
            y_vec = gn - g_tr
            sy = float(cp.sum(s_vec * y_vec))
            if sy > 1e-18:
                if len(s_list) == m_hist:
                    s_list.pop(0)
                    y_list.pop(0)
                    rho_list.pop(0)
                s_list.append(s_vec)
                y_list.append(y_vec)
                rho_list.append(1.0 / sy)
            Phi, Et, E2, E0, E4, Ew, Ew_vir, vir, B_sp, g = Pn, En, E2n, E0n, E4n, Ewn, Ewvn, vn, Bn, gn
            if float(cp.max(cp.abs(g))) < 1e-4 and abs(vir) < 2e-4:
                break

        g_max = float(cp.max(cp.abs(g)))
        b_tet = calc_b_tet(Phi)
        Phi_tap = cp.empty_like(Phi)
        k_taper((blk,), (256,), (Phi, N, L, R_IN_7A, R_CUT_7A, Phi_tap))
        b_tet_tap = calc_b_tet(Phi_tap)
        elapsed = time.perf_counter() - t0
        print(
            f"  [Relax {label:7s}] N={N}^3 h={h:.4f} E={Et:.5f} ({Et*F_PI_MEV:.1f} MeV) "
            f"B_tet={b_tet:.7f} (tap={b_tet_tap:.7f}) vir={vir:+.2e} grad={g_max:.2e} ({elapsed:.2f}s)",
            flush=True,
        )
        return Phi_tap, {
            "B_target": B_target,
            "grid_N": N,
            "box_L": L,
            "h": h,
            "E_tot": Et,
            "M_cl_MeV": Et * F_PI_MEV,
            "E2": E2,
            "E4": E4,
            "E0": E0,
            "Ew": Ew,
            "Ew_vir": Ew_vir,
            "virial_residual": vir,
            "B_tet": b_tet,
            "B_tet_tapered": b_tet_tap,
            "B_spectral": B_sp,
            "max_grad": g_max,
            "iterations": it + 1,
            "wall_s": elapsed,
        }

    # 1. Relax 3D P282 solitons across N = 48, 64, 80 (B=1) and N = 64, 80 (B=2)
    Phi_48_B1, rel_48_B1 = relax_p282(48, L_7A, 1, "B1_N48")
    Phi_64_B1, rel_64_B1 = relax_p282(64, L_7A, 1, "B1_N64")
    Phi_80_B1, rel_80_B1 = relax_p282(80, L_7A, 1, "B1_N80")
    Phi_64_B2, rel_64_B2 = relax_p282(64, L_7A, 2, "B2_N64")
    Phi_80_B2, rel_80_B2 = relax_p282(80, L_7A, 2, "B2_N80")

    E_bind_MeV = (2.0 * rel_80_B1["E_tot"] - rel_80_B2["E_tot"]) * F_PI_MEV
    binding_frac = (2.0 * rel_80_B1["E_tot"] - rel_80_B2["E_tot"]) / (2.0 * rel_80_B1["E_tot"])
    print(f"  [Binding N=80] E_bind={E_bind_MeV:.2f} MeV ({100*binding_frac:.2f}%)", flush=True)

    # Polar B=0 control and asymmetric deformed B=1 soliton on N=80
    N_hi = 80
    h_hi = L_7A / N_hi
    c_hi = cp.linspace(-0.5 * L_7A + 0.5 * h_hi, 0.5 * L_7A - 0.5 * h_hi, N_hi, dtype=cp.float64)
    Xh, Yh, Zh = cp.meshgrid(c_hi, c_hi, c_hi, indexing="ij")
    Rh = cp.sqrt(Xh**2 + Yh**2 + Zh**2)
    R_soft = cp.sqrt(Rh**2 + 0.30**2)
    F_b0 = 1.15 * cp.exp(-((Rh / 0.45) ** 2))
    Phi_80_B0_raw = cp.stack([cp.cos(F_b0), cp.sin(F_b0) * Xh / R_soft, cp.sin(F_b0) * Yh / R_soft, cp.sin(F_b0) * Zh / R_soft], axis=0)
    Phi_80_B0_raw /= cp.sqrt(cp.sum(Phi_80_B0_raw**2, axis=0, keepdims=True))
    Phi_80_B0 = cp.empty_like(Phi_80_B0_raw)
    k_taper(((N_hi**3 + 255) // 256,), (256,), (cp.ascontiguousarray(Phi_80_B0_raw), N_hi, L_7A, R_IN_7A, R_CUT_7A, Phi_80_B0))
    b0_tet = calc_b_tet(Phi_80_B0)

    Phi_80_B1_asym = cp.empty_like(Phi_80_B1)
    k_deform(((N_hi**3 + 255) // 256,), (256,), (Phi_80_B1, N_hi, L_7A, 0.28, R_IN_7A, R_CUT_7A, Phi_80_B1_asym))
    asym_tet = calc_b_tet(Phi_80_B1_asym)
    print(f"  [Controls N=80] B0_polar B_tet={b0_tet:.3e} | B1_asym B_tet={asym_tet:.7f}", flush=True)

    # 2. Literal 5D SU(3) WZW Rotation Integrator (7a)
    def run_7a(
        run_id: str,
        Phi0: cp.ndarray,
        B_target: int,
        Q_tot: int,
        N_c: int,
        theta_tot: float,
        m_iso: int,
        expected_sign: int,
        *,
        filling: str = "std",
        reverse: bool = False,
        compute_asym_l2: bool = False,
        spatial_order: int = 4,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        N = int(Phi0.shape[1])
        h = L_7A / N
        dV = h**3
        N3 = N**3
        blk = (N3 + 255) // 256
        pref_im = -float(N_c) / (48.0 * math.pi**2)
        k_wind = int(round(m_iso * (theta_tot / (2.0 * math.pi))))

        n_pan_t, n_pan_s = 4, 4
        n_gl_t, n_gl_s = Q_tot // n_pan_t, Q_tot // n_pan_s
        eps_fd = 1e-4
        inv_2eps = 1.0 / (2.0 * eps_fd)

        panel_re: list[float] = []
        panel_im: list[float] = []
        out_re = cp.empty(N3, dtype=cp.float64)
        out_im = cp.empty(N3, dtype=cp.float64)

        # Zone 1: Inner SU(3) cap (sig in [0, 0.5])
        for pt in range(n_pan_t):
            t_nodes, t_wts = _make_panel_gl_nodes(pt / n_pan_t, (pt + 1) / n_pan_t, n_gl_t)
            for ps in range(2):
                s_nodes, s_wts = _make_panel_gl_nodes(ps * 0.25, (ps + 1) * 0.25, n_gl_s)
                nq = len(t_nodes) * len(s_nodes)
                g_re = np.empty((nq, 9), dtype=np.float64)
                g_im = np.empty((nq, 9), dtype=np.float64)
                gt_re = np.empty((nq, 9), dtype=np.float64)
                gt_im = np.empty((nq, 9), dtype=np.float64)
                gs_re = np.empty((nq, 9), dtype=np.float64)
                gs_im = np.empty((nq, 9), dtype=np.float64)
                w_ts = np.empty(nq, dtype=np.float64)
                idx = 0
                for it, tau_raw in enumerate(t_nodes):
                    tau = (1.0 - tau_raw) if reverse else tau_raw
                    sgn_t = -1.0 if reverse else 1.0
                    for isig, sig in enumerate(s_nodes):
                        gc = _g_su3_cap(tau, sig, k_wind, filling)
                        gt = sgn_t * (
                            -_g_su3_cap(tau + 2.0 * eps_fd, sig, k_wind, filling)
                            + 8.0 * _g_su3_cap(tau + eps_fd, sig, k_wind, filling)
                            - 8.0 * _g_su3_cap(tau - eps_fd, sig, k_wind, filling)
                            + _g_su3_cap(tau - 2.0 * eps_fd, sig, k_wind, filling)
                        ) / (12.0 * eps_fd)
                        gs = (
                            -_g_su3_cap(tau, sig + 2.0 * eps_fd, k_wind, filling)
                            + 8.0 * _g_su3_cap(tau, sig + eps_fd, k_wind, filling)
                            - 8.0 * _g_su3_cap(tau, sig - eps_fd, k_wind, filling)
                            + _g_su3_cap(tau, sig - 2.0 * eps_fd, k_wind, filling)
                        ) / (12.0 * eps_fd)
                        g_re[idx], g_im[idx] = gc.real.reshape(-1), gc.imag.reshape(-1)
                        gt_re[idx], gt_im[idx] = gt.real.reshape(-1), gt.imag.reshape(-1)
                        gs_re[idx], gs_im[idx] = gs.real.reshape(-1), gs.imag.reshape(-1)
                        w_ts[idx] = t_wts[it] * s_wts[isig]
                        idx += 1
                k_7a_cap(
                    (blk,), (256,),
                    (
                        Phi0, N, h, spatial_order, dV,
                        cp.asarray(g_re), cp.asarray(g_im),
                        cp.asarray(gt_re), cp.asarray(gt_im),
                        cp.asarray(gs_re), cp.asarray(gs_im),
                        cp.asarray(w_ts), nq, pref_im, out_re, out_im,
                    ),
                )
                panel_re.append(float(cp.sum(out_re)))
                panel_im.append(float(cp.sum(out_im)))

        # Zone 2: Outer SU(2) mismatch-geodesic collar (sig in [0.5, 1.0])
        qrel_c = cp.empty_like(Phi0)
        qrel_tm = cp.empty_like(Phi0)
        qrel_tp = cp.empty_like(Phi0)
        opq_buf = cp.empty(N3, dtype=cp.float64)
        l2_buf = cp.empty(N3, dtype=cp.float64)
        min_one_plus_qrel0 = 2.0
        max_l2_mismatch = 0.0

        for pt in range(n_pan_t):
            t_nodes, t_wts = _make_panel_gl_nodes(pt / n_pan_t, (pt + 1) / n_pan_t, n_gl_t)
            sig_panels = [_make_panel_gl_nodes(0.5 + ps * 0.25, 0.5 + (ps + 1) * 0.25, n_gl_s) for ps in range(2)]
            p_re_acc = [0.0, 0.0]
            p_im_acc = [0.0, 0.0]
            for it, tau_raw in enumerate(t_nodes):
                tau = (1.0 - tau_raw) if reverse else tau_raw
                sgn_t = -1.0 if reverse else 1.0
                th_c, al_c = theta_tot * tau, 0.5 * m_iso * theta_tot * tau
                th_tm, al_tm = theta_tot * (tau - eps_fd), 0.5 * m_iso * theta_tot * (tau - eps_fd)
                th_tp, al_tp = theta_tot * (tau + eps_fd), 0.5 * m_iso * theta_tot * (tau + eps_fd)

                k_qrel((blk,), (256,), (Phi0, N, L_7A, R_IN_7A, R_CUT_7A, th_c, al_c, qrel_c, opq_buf, l2_buf if compute_asym_l2 else 0))
                min_one_plus_qrel0 = min(min_one_plus_qrel0, float(cp.min(opq_buf)))
                if compute_asym_l2:
                    max_l2_mismatch = max(max_l2_mismatch, math.sqrt(float(cp.sum(l2_buf)) * dV))
                k_qrel((blk,), (256,), (Phi0, N, L_7A, R_IN_7A, R_CUT_7A, th_tm, al_tm, qrel_tm, 0, 0))
                k_qrel((blk,), (256,), (Phi0, N, L_7A, R_IN_7A, R_CUT_7A, th_tp, al_tp, qrel_tp, 0, 0))

                for ps in range(2):
                    s_nodes, s_wts = sig_panels[ps]
                    s_c = np.array([_smoothstep5(2.0 * (s - 0.5)) for s in s_nodes], dtype=np.float64)
                    s_m = np.array([_smoothstep5(2.0 * (s - eps_fd - 0.5)) for s in s_nodes], dtype=np.float64)
                    s_p = np.array([_smoothstep5(2.0 * (s + eps_fd - 0.5)) for s in s_nodes], dtype=np.float64)
                    w_a = (t_wts[it] * s_wts).astype(np.float64)
                    k_7a_col(
                        (blk,), (256,),
                        (
                            Phi0, qrel_c, qrel_tm, qrel_tp,
                            N, h, spatial_order, inv_2eps, sgn_t, dV,
                            al_c, al_tm, al_tp,
                            cp.asarray(s_c), cp.asarray(s_m), cp.asarray(s_p), cp.asarray(w_a),
                            len(s_nodes), pref_im, out_re, out_im,
                        ),
                    )
                    p_re_acc[ps] += float(cp.sum(out_re))
                    p_im_acc[ps] += float(cp.sum(out_im))
            for ps in range(2):
                panel_re.append(p_re_acc[ps])
                panel_im.append(p_im_acc[ps])

        S_re = _neumaier_sum(np.asarray(panel_re))
        S_im = _neumaier_sum(np.asarray(panel_im))
        elapsed = time.perf_counter() - t0
        summary = _summarize_phase(S_re, S_im, N_c, expected_sign)
        print(
            f"  [7a {run_id:27s}] Gamma/pi={summary['Gamma_WZW_unit_over_pi']:+.6f} "
            f"S/pi={summary['S_WZW_over_pi']:+.6f} exp(iS)={summary['phase_re']:+.5f}{summary['phase_im']:+.1e}j "
            f"(err={summary['phase_err']:.2e}, qmin={min_one_plus_qrel0:.3f}, {elapsed:.2f}s)",
            flush=True,
        )
        rec = {
            "N_c": N_c,
            "B_target": B_target,
            "theta_rad": theta_tot,
            "filling": filling,
            "reverse": reverse,
            "grid_N": N,
            "box_L": L_7A,
            "h": h,
            "spatial_order": spatial_order,
            "Q_tau": Q_tot,
            "Q_sigma": Q_tot,
            "min_one_plus_qrel0": min_one_plus_qrel0,
            **summary,
            "wall_s": elapsed,
        }
        if compute_asym_l2:
            rec["spatial_iso_l2_mismatch"] = max_l2_mismatch
        return rec

    rot_runs: dict[str, Any] = {}
    rot_specs = [
        ("rot_2pi_N48", Phi_48_B1, 1, 24, 3, 2.0 * math.pi, 1, -1, "std", False, False),
        ("rot_2pi_N64", Phi_64_B1, 1, 24, 3, 2.0 * math.pi, 1, -1, "std", False, False),
        ("rot_2pi_N80", Phi_80_B1, 1, 24, 3, 2.0 * math.pi, 1, -1, "std", False, False),
        ("rot_2pi_N80_Q32", Phi_80_B1, 1, 32, 3, 2.0 * math.pi, 1, -1, "std", False, False),
        ("rot_2pi_N80_altfill_deformed", Phi_80_B1, 1, 24, 3, 2.0 * math.pi, 1, -1, "altfill_deformed", False, False),
        ("rot_2pi_N80_altfill_13block", Phi_80_B1, 1, 24, 3, 2.0 * math.pi, 1, -1, "altfill_13block", False, False),
        ("rot_4pi_N80", Phi_80_B1, 1, 24, 3, 4.0 * math.pi, 1, +1, "std", False, False),
        ("rot_2pi_B2_N80", Phi_80_B2, 2, 24, 3, 2.0 * math.pi, 2, +1, "std", False, False),
        ("rot_2pi_Nc2_N80", Phi_80_B1, 1, 24, 2, 2.0 * math.pi, 1, +1, "std", False, False),
        ("rot_2pi_B0_polar_N80", Phi_80_B0, 0, 24, 3, 2.0 * math.pi, 1, +1, "std", False, False),
        ("rot_2pi_rev_N80", Phi_80_B1, 1, 24, 3, 2.0 * math.pi, 1, -1, "std", True, False),
        ("rot_2pi_asym_N80", Phi_80_B1_asym, 1, 24, 3, 2.0 * math.pi, 1, -1, "std", False, True),
    ]
    for rid, phi_in, bt, qt, nc, th, mi, esgn, fl, rv, asy in rot_specs:
        rot_runs[rid] = run_7a(rid, phi_in, bt, qt, nc, th, mi, esgn, filling=fl, reverse=rv, compute_asym_l2=asy)

    # 3. Literal 5D SU(4) Two-Core Exchange Integrator (7b)
    def _exch_angles(tau: float, kind: str) -> tuple[float, float]:
        if kind == "exch_1":
            return math.pi * tau, math.pi * tau
        if kind == "exch_2":
            return 2.0 * math.pi * tau, 2.0 * math.pi * tau
        if kind == "altfill":
            return math.pi * tau, 3.0 * math.pi * tau
        if kind == "backtrack":
            s = math.sin(math.pi * tau) ** 2
            return math.pi * s, math.pi * s
        raise ValueError(kind)

    def _n_vecs_ann1(tau: float, sig: float, kind: str):
        _, phi = _exch_angles(tau, kind)
        th = 0.5 * math.pi * (1.0 - _smoothstep5(2.0 * (sig - 0.5)))
        st, ct = math.sin(th), math.cos(th)
        cp_, sp_ = math.cos(phi), math.sin(phi)
        return (st * cp_, st * sp_, ct), (-st * cp_, -st * sp_, ct)

    def run_7b(
        run_id: str,
        Phi_src: cp.ndarray,
        N_dst: int,
        Q_tot: int,
        N_c: int,
        kind: str,
        expected_sign: int,
        spatial_order: int = 6,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        N_src = int(Phi_src.shape[1])
        h = L_7B / N_dst
        dV = h**3
        N3 = N_dst**3
        blk = (N3 + 255) // 256
        pref_im = -float(N_c) / (48.0 * math.pi**2)
        p_halo = spatial_order // 2
        assert 2.0 * (D_7B - R_EFF_7B) > 2.0 * p_halo * h
        assert 0.5 * L_7B - D_7B - R_EFF_7B > p_halo * h

        n_pan_t, n_pan_s = 4, 4
        n_gl_t, n_gl_s = Q_tot // n_pan_t, Q_tot // n_pan_s
        eps_fd = 1e-4
        inv_2eps = 1.0 / (2.0 * eps_fd)

        panel_re: list[float] = []
        panel_im: list[float] = []

        Phi1 = cp.empty((4, N_dst, N_dst, N_dst), dtype=cp.float64)
        Phi2 = cp.empty_like(Phi1)
        Phi1_tm = cp.empty_like(Phi1)
        Phi1_tp = cp.empty_like(Phi1)
        Phi2_tm = cp.empty_like(Phi1)
        Phi2_tp = cp.empty_like(Phi1)
        Phi1_sm = cp.empty_like(Phi1)
        Phi1_sp = cp.empty_like(Phi1)
        Phi2_sm = cp.empty_like(Phi1)
        Phi2_sp = cp.empty_like(Phi1)
        out_re = cp.empty(N3, dtype=cp.float64)
        out_im = cp.empty(N3, dtype=cp.float64)

        def shift_pair(ang: float, scale_d: float, dst1: cp.ndarray, dst2: cp.ndarray) -> None:
            cx, cy = scale_d * D_7B * math.cos(ang), scale_d * D_7B * math.sin(ang)
            k_shift_7b((blk,), (256,), (Phi_src, N_src, L_7A, N_dst, L_7B, cx, cy, 0.0, R_IN_7B, R_EFF_7B, dst1))
            k_shift_7b((blk,), (256,), (Phi_src, N_src, L_7A, N_dst, L_7B, -cx, -cy, 0.0, R_IN_7B, R_EFF_7B, dst2))

        fx7 = 2.0 * math.pi * cp.fft.fftfreq(N_dst, d=h)
        fz7 = 2.0 * math.pi * cp.fft.rfftfreq(N_dst, d=h)
        KX7, KY7, KZ7 = cp.meshgrid(fx7, fx7, fz7, indexing="ij")
        KX7[N_dst // 2, :, :] = 0.0
        KY7[:, N_dst // 2, :] = 0.0
        KZ7[:, :, -1] = 0.0

        def spectral_grad(P: cp.ndarray):
            Ph = cp.fft.rfftn(P, axes=(1, 2, 3))
            return (
                cp.ascontiguousarray(cp.fft.irfftn(1j * KX7[None] * Ph, s=(N_dst, N_dst, N_dst), axes=(1, 2, 3))),
                cp.ascontiguousarray(cp.fft.irfftn(1j * KY7[None] * Ph, s=(N_dst, N_dst, N_dst), axes=(1, 2, 3))),
                cp.ascontiguousarray(cp.fft.irfftn(1j * KZ7[None] * Ph, s=(N_dst, N_dst, N_dst), axes=(1, 2, 3))),
            )

        # Annulus I: sig in [0.5, 1.0]
        for pt in range(n_pan_t):
            t_nodes, t_wts = _make_panel_gl_nodes(pt / n_pan_t, (pt + 1) / n_pan_t, n_gl_t)
            sig_panels = [_make_panel_gl_nodes(0.5 + ps * 0.25, 0.5 + (ps + 1) * 0.25, n_gl_s) for ps in range(2)]
            p_re_acc = [0.0, 0.0]
            p_im_acc = [0.0, 0.0]
            for it, tau in enumerate(t_nodes):
                ang_c, _ = _exch_angles(tau, kind)
                ang_tm, _ = _exch_angles(tau - eps_fd, kind)
                ang_tp, _ = _exch_angles(tau + eps_fd, kind)
                shift_pair(ang_c, 1.0, Phi1, Phi2)
                dP1x, dP1y, dP1z = spectral_grad(Phi1)
                dP2x, dP2y, dP2z = spectral_grad(Phi2)
                shift_pair(ang_tm, 1.0, Phi1_tm, Phi2_tm)
                shift_pair(ang_tp, 1.0, Phi1_tp, Phi2_tp)
                for ps in range(2):
                    s_nodes, s_wts = sig_panels[ps]
                    ns = len(s_nodes)
                    n1_c = np.empty((ns, 3), dtype=np.float64)
                    n1_tm = np.empty((ns, 3), dtype=np.float64)
                    n1_tp = np.empty((ns, 3), dtype=np.float64)
                    n1_sm = np.empty((ns, 3), dtype=np.float64)
                    n1_sp = np.empty((ns, 3), dtype=np.float64)
                    n2_c = np.empty((ns, 3), dtype=np.float64)
                    n2_tm = np.empty((ns, 3), dtype=np.float64)
                    n2_tp = np.empty((ns, 3), dtype=np.float64)
                    n2_sm = np.empty((ns, 3), dtype=np.float64)
                    n2_sp = np.empty((ns, 3), dtype=np.float64)
                    w_arr = np.empty(ns, dtype=np.float64)
                    for q, sig in enumerate(s_nodes):
                        n1_c[q], n2_c[q] = _n_vecs_ann1(tau, sig, kind)
                        n1_tm[q], n2_tm[q] = _n_vecs_ann1(tau - eps_fd, sig, kind)
                        n1_tp[q], n2_tp[q] = _n_vecs_ann1(tau + eps_fd, sig, kind)
                        n1_sm[q], n2_sm[q] = _n_vecs_ann1(tau, sig - eps_fd, kind)
                        n1_sp[q], n2_sp[q] = _n_vecs_ann1(tau, sig + eps_fd, kind)
                        w_arr[q] = t_wts[it] * s_wts[q]
                    k_7b_ann1(
                        (blk,), (256,),
                        (
                            Phi1, Phi2, dP1x, dP1y, dP1z, dP2x, dP2y, dP2z,
                            Phi1_tm, Phi1_tp, Phi2_tm, Phi2_tp,
                            N_dst, inv_2eps, dV,
                            cp.asarray(n1_c), cp.asarray(n1_tm), cp.asarray(n1_tp), cp.asarray(n1_sm), cp.asarray(n1_sp),
                            cp.asarray(n2_c), cp.asarray(n2_tm), cp.asarray(n2_tp), cp.asarray(n2_sm), cp.asarray(n2_sp),
                            cp.asarray(w_arr), ns, pref_im, out_re, out_im,
                        ),
                    )
                    p_re_acc[ps] += float(cp.sum(out_re))
                    p_im_acc[ps] += float(cp.sum(out_im))
            for ps in range(2):
                panel_re.append(p_re_acc[ps])
                panel_im.append(p_im_acc[ps])

        # Annulus II: sig in [0.0, 0.5]
        n_gl_ann2_t = max(2, n_gl_t // 2)
        n_gl_ann2_s = max(2, n_gl_s // 2)
        for pt in range(n_pan_t):
            t_nodes, t_wts = _make_panel_gl_nodes(pt / n_pan_t, (pt + 1) / n_pan_t, n_gl_ann2_t)
            for ps in range(2):
                s_nodes, s_wts = _make_panel_gl_nodes(ps * 0.25, (ps + 1) * 0.25, n_gl_ann2_s)
                p_re = p_im = 0.0
                for it, tau in enumerate(t_nodes):
                    ang_c, phi_c = _exch_angles(tau, kind)
                    ang_tm, phi_tm = _exch_angles(tau - eps_fd, kind)
                    ang_tp, phi_tp = _exch_angles(tau + eps_fd, kind)
                    for isig, sig in enumerate(s_nodes):
                        sc = _smoothstep5(2.0 * sig)
                        sm = _smoothstep5(2.0 * (sig - eps_fd))
                        sp = _smoothstep5(2.0 * (sig + eps_fd))
                        shift_pair(ang_c, sc, Phi1, Phi2)
                        shift_pair(ang_tm, sc, Phi1_tm, Phi2_tm)
                        shift_pair(ang_tp, sc, Phi1_tp, Phi2_tp)
                        shift_pair(ang_c, sm, Phi1_sm, Phi2_sm)
                        shift_pair(ang_c, sp, Phi1_sp, Phi2_sp)
                        k_7b_ann2(
                            (blk,), (256,),
                            (
                                Phi1, Phi2, Phi1_tm, Phi1_tp, Phi2_tm, Phi2_tp,
                                Phi1_sm, Phi1_sp, Phi2_sm, Phi2_sp,
                                N_dst, h, spatial_order, inv_2eps, dV, t_wts[it] * s_wts[isig],
                                math.cos(phi_c), math.sin(phi_c), 0.0,
                                math.cos(phi_tm), math.sin(phi_tm), 0.0,
                                math.cos(phi_tp), math.sin(phi_tp), 0.0,
                                pref_im, out_re, out_im,
                            ),
                        )
                        p_re += float(cp.sum(out_re))
                        p_im += float(cp.sum(out_im))
                panel_re.append(p_re)
                panel_im.append(p_im)

        S_re = _neumaier_sum(np.asarray(panel_re))
        S_im = _neumaier_sum(np.asarray(panel_im))
        elapsed = time.perf_counter() - t0
        summary = _summarize_phase(S_re, S_im, N_c, expected_sign)
        print(
            f"  [7b {run_id:27s}] Gamma/pi={summary['Gamma_WZW_unit_over_pi']:+.6f} "
            f"S/pi={summary['S_WZW_over_pi']:+.6f} exp(iS)={summary['phase_re']:+.5f}{summary['phase_im']:+.1e}j "
            f"(err={summary['phase_err']:.2e}, {elapsed:.2f}s)",
            flush=True,
        )
        return {
            "N_c": N_c,
            "kind": kind,
            "grid_N": N_dst,
            "box_L": L_7B,
            "h": h,
            "d_sep": D_7B,
            "r_eff": R_EFF_7B,
            "spatial_order": spatial_order,
            "Q_tau": Q_tot,
            "Q_sigma": Q_tot,
            **summary,
            "wall_s": elapsed,
        }

    exch_runs: dict[str, Any] = {}
    exch_specs = [
        ("exch_1_N64", Phi_64_B1, 64, 24, 3, "exch_1", -1),
        ("exch_1_N80", Phi_80_B1, 80, 24, 3, "exch_1", -1),
        ("exch_1_N80_Q32", Phi_80_B1, 80, 32, 3, "exch_1", -1),
        ("exch_altfill_N80", Phi_80_B1, 80, 24, 3, "altfill", -1),
        ("exch_2_N80", Phi_80_B1, 80, 24, 3, "exch_2", +1),
        ("exch_backtrack_N80", Phi_80_B1, 80, 24, 3, "backtrack", +1),
        ("exch_Nc2_N80", Phi_80_B1, 80, 24, 2, "exch_1", +1),
    ]
    for rid, phi_s, nd, qt, nc, knd, esgn in exch_specs:
        exch_runs[rid] = run_7b(rid, phi_s, nd, qt, nc, knd, esgn)

    # Empirical O(h^p) convergence fit on 7a rot_2pi across N = 48, 64, 80
    hs = np.array([rot_runs[k]["h"] for k in ("rot_2pi_N48", "rot_2pi_N64", "rot_2pi_N80")], dtype=np.float64)
    errs = np.array([abs(abs(rot_runs[k]["Gamma_WZW_unit_over_pi"]) - 1.0) for k in ("rot_2pi_N48", "rot_2pi_N64", "rot_2pi_N80")], dtype=np.float64)
    p_fit, log_c = np.polyfit(np.log(hs), np.log(np.maximum(errs, 1e-15)), 1)
    p_48_64 = float(math.log(errs[0] / errs[1]) / math.log(hs[0] / hs[1])) if errs[1] > 0 else 0.0
    p_64_80 = float(math.log(errs[1] / errs[2]) / math.log(hs[1] / hs[2])) if errs[2] > 0 else 0.0

    total_wall = time.perf_counter() - t_total
    out_payload = {
        "proposal": "P284",
        "title": "Literal 5D WZW 720-degree Rotation & Two-Core Exchange Sign (-1)^(N_c B) on 3D P282 Solitons",
        "gpu_device": gpu_name,
        "wall_s": total_wall,
        "p282_params": {
            "f_pi_MeV": F_PI_MEV,
            "m_pi_MeV": M_PI_MEV,
            "m_rho_MeV": M_RHO_MEV,
            "m_pi_dim": M_PI_DIM,
            "m_V_dim": M_V_DIM,
            "kappa4": KAPPA4_P282,
            "g_omega": G_OMEGA_P282,
        },
        "self_checks": sc,
        "relaxations": {
            "B1_N48": rel_48_B1,
            "B1_N64": rel_64_B1,
            "B1_N80": rel_80_B1,
            "B2_N64": rel_64_B2,
            "B2_N80": rel_80_B2,
            "deuteron_binding_N80": {
                "E_bind_MeV": E_bind_MeV,
                "binding_fraction": binding_frac,
            },
            "B0_polar_N80_B_tet": b0_tet,
            "B1_asym_N80_B_tet": asym_tet,
        },
        "rotation_7a": rot_runs,
        "exchange_7b": exch_runs,
        "convergence_7a_rot_2pi": {
            "grids_N": [48, 64, 80],
            "h_values": hs.tolist(),
            "abs_err_Gamma_over_pi": errs.tolist(),
            "fitted_order_p": float(p_fit),
            "pairwise_order_48_64": p_48_64,
            "pairwise_order_64_80": p_64_80,
            "prefactor_C": float(math.exp(log_c)),
        },
    }
    args.out.write_text(json.dumps(out_payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"=== P284 GPU Suite COMPLETE in {total_wall:.2f}s | fitted O(h^{p_fit:.2f}) | wrote {args.out} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
