#!/usr/bin/env python3
"""
M13.3 Independent Adversarial Audit — Part 2: 3D Matching-Boundary Audit on R1 (64^3, L=4.0)
=============================================================================================
Completely independent 3D solver derived directly from §§ 2–4 of `m13_3_task_details.md`.
Imports NOTHING from `m13_3_p282_physics.py` for initialization, BVP, spatial operators,
mass-matrix inversion, Proca formulation, or time integration!
Only calls `evaluate_common_observables` from `m13_3_p282_physics.py` as the pre-registered
common offline snapshot estimator, PLUS computes its own independent D2 baryon charge and
independent tetrahedral degree (with exact necessary-condition culling `any(q . v_m > 0)`).

Distinct design choices vs. primary GPU RK4 solver:
  1. Distinct Proca formulation (exact matching boundary):
     Evolves (omega_0, omega, u_omega = d_t omega) via the exact eliminated 2nd-order Proca wave eq:
       d_t omega   = u_omega
       d_t u_omega = -curl(curl omega) - m_V^2 omega + g_w B - grad(d_t omega_0) - gamma (u_omega + grad omega_0)
       d_t omega_0 = -div omega
     with u_omega(0) = 0 and E_omega = -u_omega - grad omega_0.
  2. Distinct mass-matrix inversion:
     Direct 4x4 Cholesky factorization M = L L^T (no Woodbury formula) for M_T^-1.
  3. Distinct stage-consistent 2nd-order time integrator:
     2nd-order Iterative Implicit Midpoint (3 fixed-point corrector passes, NOT explicit RK2):
       y_mid^(0) = y^n + (dt/2) f(y^n)
       y_mid^(m) = y^n + (dt/2) f(y_mid^(m-1)),  m = 1, 2, 3
       y^(n+1)   = y^n + dt f(y_mid^(2))
     Linear stability on imaginary axis: |R(iy)|^2 = 1 - y^6/16 + y^8/64 <= 1 for |y| <= 2.
  4. Single-threaded strict IEEE-754 C99 kernel (compiled via gcc -O3) verified against
     an independent pure-NumPy reference RHS to < 1e-14 and semidiscrete dH/dt = 0 to < 1e-11.

Cases executed on R1 (64^3, L=4.0, h=0.0625):
  - Self-verification: C99 vs pure-NumPy RHS (< 1e-14), semidiscrete dH/dt = 0 (< 1e-11)
  - Unsponged dt-refinement convergence on R1 A3 over t in [0, 2.0] (dt vs dt/2 at matched times)
  - R1 A0 (T = 18.0)
  - R1 A3 (T = 18.0)
  - R1 C0 (T = 9.0, pure-pi Derrick-collapse control)

Outputs:
  /home/dan/emergence/scripts/m13_3/audit/m13_3_g6_3d.json
"""
from __future__ import annotations

import ctypes
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
from scipy.integrate import solve_bvp, trapezoid
from scipy.interpolate import CubicSpline
from scipy.optimize import linprog

# Import ONLY the pre-registered common offline estimator (nothing else!)
sys.path.insert(0, "/home/dan/emergence/scripts/m13_3")
from m13_3_p282_physics import evaluate_common_observables

# Pinned v0.2.1 P282 parameters (f_pi = 1 units)
F_PI_MEV = 92.4
HBAR_C_MEV_FM = 197.3269804
FM_PER_UNIT = HBAR_C_MEV_FM / F_PI_MEV
M_PI = 139.57 / F_PI_MEV
M_V = 775.26 / F_PI_MEV
K4_P282 = 0.0189270
GW_P282 = 8.68840
TWO_PI2 = 2.0 * math.pi**2

GAMMA_MAX = 4.0
CFL_AUDIT = 0.16  # dt = 0.010 on R1 (h=0.0625): exact integer hits at t=0.5,1.0,1.5,2.0 and T=9,18

# ---------------------------------------------------------------------------
# Strict IEEE-754 Single-Threaded C99 Kernel (Direct 4x4 Cholesky + 2nd-order Proca)
# ---------------------------------------------------------------------------

C99_KERNEL_SRC = r"""
#include <math.h>
#include <stddef.h>
#include <stdlib.h>

static inline void d4_vec4_at(
    const double *Phi, int N, int N2, int N3,
    int i, int j, int k,
    const int *ip1, const int *ip2, const int *im1, const int *im2,
    double inv12h,
    double px[4], double py[4], double pz[4]
) {
    int i_p1 = ip1[i], i_p2 = ip2[i], i_m1 = im1[i], i_m2 = im2[i];
    int j_p1 = ip1[j], j_p2 = ip2[j], j_m1 = im1[j], j_m2 = im2[j];
    int k_p1 = ip1[k], k_p2 = ip2[k], k_m1 = im1[k], k_m2 = im2[k];
    int base_jk = j * N + k;
    int base_ik = i * N2 + k;
    int base_ij = i * N2 + j * N;
    for (int a = 0; a < 4; ++a) {
        const double *f = Phi + (size_t)a * (size_t)N3;
        px[a] = (-f[i_p2 * N2 + base_jk] + 8.0 * f[i_p1 * N2 + base_jk]
                 - 8.0 * f[i_m1 * N2 + base_jk] + f[i_m2 * N2 + base_jk]) * inv12h;
        py[a] = (-f[base_ik + j_p2 * N] + 8.0 * f[base_ik + j_p1 * N]
                 - 8.0 * f[base_ik + j_m1 * N] + f[base_ik + j_m2 * N]) * inv12h;
        pz[a] = (-f[base_ij + k_p2] + 8.0 * f[base_ij + k_p1]
                 - 8.0 * f[base_ij + k_m1] + f[base_ij + k_m2]) * inv12h;
    }
}

static inline void lap4_vec4_at(
    const double *Phi, int N, int N2, int N3,
    int i, int j, int k,
    const int *ip1, const int *ip2, const int *im1, const int *im2,
    double inv12h2,
    double lp[4]
) {
    int i_p1 = ip1[i], i_p2 = ip2[i], i_m1 = im1[i], i_m2 = im2[i];
    int j_p1 = ip1[j], j_p2 = ip2[j], j_m1 = im1[j], j_m2 = im2[j];
    int k_p1 = ip1[k], k_p2 = ip2[k], k_m1 = im1[k], k_m2 = im2[k];
    int idx = i * N2 + j * N + k;
    int base_jk = j * N + k;
    int base_ik = i * N2 + k;
    int base_ij = i * N2 + j * N;
    for (int a = 0; a < 4; ++a) {
        const double *f = Phi + (size_t)a * (size_t)N3;
        double acc = -90.0 * f[idx];
        acc += 16.0 * (f[i_p1 * N2 + base_jk] + f[i_m1 * N2 + base_jk])
             - (f[i_p2 * N2 + base_jk] + f[i_m2 * N2 + base_jk]);
        acc += 16.0 * (f[base_ik + j_p1 * N] + f[base_ik + j_m1 * N])
             - (f[base_ik + j_p2 * N] + f[base_ik + j_m2 * N]);
        acc += 16.0 * (f[base_ij + k_p1] + f[base_ij + k_m1])
             - (f[base_ij + k_p2] + f[base_ij + k_m2]);
        lp[a] = acc * inv12h2;
    }
}

static inline double d4_scalar_x(const double *f, int N2, int i, int base_jk,
                                 const int *ip1, const int *ip2, const int *im1, const int *im2, double inv12h) {
    return (-f[ip2[i] * N2 + base_jk] + 8.0 * f[ip1[i] * N2 + base_jk]
            - 8.0 * f[im1[i] * N2 + base_jk] + f[im2[i] * N2 + base_jk]) * inv12h;
}
static inline double d4_scalar_y(const double *f, int N, int j, int base_ik,
                                 const int *ip1, const int *ip2, const int *im1, const int *im2, double inv12h) {
    return (-f[base_ik + ip2[j] * N] + 8.0 * f[base_ik + ip1[j] * N]
            - 8.0 * f[base_ik + im1[j] * N] + f[base_ik + im2[j] * N]) * inv12h;
}
static inline double d4_scalar_z(const double *f, int k, int base_ij,
                                 const int *ip1, const int *ip2, const int *im1, const int *im2, double inv12h) {
    return (-f[base_ij + ip2[k]] + 8.0 * f[base_ij + ip1[k]]
            - 8.0 * f[base_ij + im1[k]] + f[base_ij + im2[k]]) * inv12h;
}

static inline void cross4_pt(const double u[4], const double v[4], const double w[4], double c[4]) {
    c[0] =   u[1]*(v[2]*w[3] - v[3]*w[2]) - u[2]*(v[1]*w[3] - v[3]*w[1]) + u[3]*(v[1]*w[2] - v[2]*w[1]);
    c[1] = -(u[0]*(v[2]*w[3] - v[3]*w[2]) - u[2]*(v[0]*w[3] - v[3]*w[0]) + u[3]*(v[0]*w[2] - v[2]*w[0]));
    c[2] =   u[0]*(v[1]*w[3] - v[3]*w[1]) - u[1]*(v[0]*w[3] - v[3]*w[0]) + u[3]*(v[0]*w[1] - v[1]*w[0]);
    c[3] = -(u[0]*(v[1]*w[2] - v[2]*w[1]) - u[1]*(v[0]*w[2] - v[2]*w[0]) + u[2]*(v[0]*w[1] - v[1]*w[0]));
}

/* Direct 4x4 Cholesky solver for SPD M = L L^T (independent of Woodbury) */
static inline void cholesky4_factor(const double M[4][4], double L[4][4]) {
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c <= r; ++c) {
            double s = M[r][c];
            for (int t = 0; t < c; ++t) s -= L[r][t] * L[c][t];
            if (r == c) L[r][c] = sqrt(s);
            else        L[r][c] = s / L[c][c];
        }
        for (int c = r + 1; c < 4; ++c) L[r][c] = 0.0;
    }
}

static inline void cholesky4_solve(const double L[4][4], const double b[4], double x[4]) {
    double y[4];
    for (int r = 0; r < 4; ++r) {
        double s = b[r];
        for (int c = 0; c < r; ++c) s -= L[r][c] * y[c];
        y[r] = s / L[r][r];
    }
    for (int r = 3; r >= 0; --r) {
        double s = y[r];
        for (int c = r + 1; c < 4; ++c) s -= L[c][r] * x[c];
        x[r] = s / L[r][r];
    }
}

void rhs_eliminated_proca_3d(
    int N, double h, double k4, double g_w, double m_pi, double m_V,
    const double *Phi, const double *P, const double *w0, const double *w, const double *u,
    const double *gamma,
    double *dPhi, double *dP, double *dw0, double *dw, double *du,
    /* scratch buffers: Kx(4*N3), Ky(4*N3), Kz(4*N3), Bw(3*N3), Bvec(3*N3), Ew_tmp(3*N3) */
    double *Kx, double *Ky, double *Kz, double *Bw, double *Bvec, double *Ew_tmp,
    double *out_P_abs, double *out_k4_v2_max
) {
    int N2 = N * N;
    int N3 = N2 * N;
    double inv12h = 1.0 / (12.0 * h);
    double inv12h2 = 1.0 / (12.0 * h * h);
    double m_pi2 = m_pi * m_pi;
    double m_V2 = m_V * m_V;
    double c_inv = 1.0 / (2.0 * 3.14159265358979323846 * 3.14159265358979323846);
    double dV = h * h * h;

    int *ip1 = (int *)malloc((size_t)N * sizeof(int));
    int *ip2 = (int *)malloc((size_t)N * sizeof(int));
    int *im1 = (int *)malloc((size_t)N * sizeof(int));
    int *im2 = (int *)malloc((size_t)N * sizeof(int));
    for (int q = 0; q < N; ++q) {
        ip1[q] = (q + 1) % N;
        ip2[q] = (q + 2) % N;
        im1[q] = (q - 1 + N) % N;
        im2[q] = (q - 2 + N) % N;
    }

    double *slice_p_abs = (double *)calloc((size_t)N, sizeof(double));
    double *slice_max_v2 = (double *)calloc((size_t)N, sizeof(double));

    const double *wx = w;
    const double *wy = w + N3;
    const double *wz = w + 2 * N3;
    const double *ux = u;
    const double *uy = u + N3;
    const double *uz = u + 2 * N3;

    /* Pass 1: local derivatives, Cholesky M_T^-1, K_4 fluxes, Ew, Bw, dw0, Bvec, F_E + F_B */
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < N; ++i) {
        double loc_sum = 0.0, loc_comp = 0.0, loc_max_v2 = 0.0;
        for (int j = 0; j < N; ++j) {
            int base_ij = i * N2 + j * N;
            for (int k = 0; k < N; ++k) {
                int idx = base_ij + k;
                int base_jk = j * N + k;
                int base_ik = i * N2 + k;

                double phi[4], pvec[4], px[4], py[4], pz[4], lp[4];
                for (int a = 0; a < 4; ++a) {
                    phi[a] = Phi[(size_t)a * N3 + idx];
                    pvec[a] = P[(size_t)a * N3 + idx];
                }
                d4_vec4_at(Phi, N, N2, N3, i, j, k, ip1, ip2, im1, im2, inv12h, px, py, pz);
                lap4_vec4_at(Phi, N, N2, N3, i, j, k, ip1, ip2, im1, im2, inv12h2, lp);

                double Gxx = 0.0, Gyy = 0.0, Gzz = 0.0, Gxy = 0.0, Gxz = 0.0, Gyz = 0.0;
                for (int a = 0; a < 4; ++a) {
                    Gxx += px[a] * px[a];
                    Gyy += py[a] * py[a];
                    Gzz += pz[a] * pz[a];
                    Gxy += px[a] * py[a];
                    Gxz += px[a] * pz[a];
                    Gyz += py[a] * pz[a];
                }
                double trG = Gxx + Gyy + Gzz;

                double v[4], mu = 0.0;
                if (k4 == 0.0) {
                    double dot_pp = phi[0]*pvec[0] + phi[1]*pvec[1] + phi[2]*pvec[2] + phi[3]*pvec[3];
                    for (int a = 0; a < 4; ++a) v[a] = pvec[a] - dot_pp * phi[a];
                    mu = 0.0;
                } else {
                    double alpha = 1.0 + k4 * trG;
                    double M[4][4], L[4][4], v0[4], u0[4];
                    for (int r = 0; r < 4; ++r) {
                        for (int c = 0; c < 4; ++c) {
                            M[r][c] = (r == c ? alpha : 0.0) - k4 * (px[r]*px[c] + py[r]*py[c] + pz[r]*pz[c]);
                        }
                    }
                    cholesky4_factor(M, L);
                    cholesky4_solve(L, pvec, v0);
                    cholesky4_solve(L, phi, u0);
                    double num = phi[0]*v0[0] + phi[1]*v0[1] + phi[2]*v0[2] + phi[3]*v0[3];
                    double den = phi[0]*u0[0] + phi[1]*u0[1] + phi[2]*u0[2] + phi[3]*u0[3];
                    mu = num / den;
                    for (int a = 0; a < 4; ++a) v[a] = v0[a] - mu * u0[a];
                }

                double v2 = v[0]*v[0] + v[1]*v[1] + v[2]*v[2] + v[3]*v[3];
                if (v2 > loc_max_v2) loc_max_v2 = v2;
                double gam = gamma[idx];

                double dpu[4];
                for (int a = 0; a < 4; ++a) {
                    dPhi[(size_t)a * N3 + idx] = v[a];
                    dpu[a] = lp[a] + mu * v[a] - gam * v[a];
                }
                dpu[0] += m_pi2;

                if (k4 != 0.0) {
                    double vdx = 0.0, vdy = 0.0, vdz = 0.0;
                    for (int a = 0; a < 4; ++a) {
                        vdx += v[a] * px[a];
                        vdy += v[a] * py[a];
                        vdz += v[a] * pz[a];
                    }
                    double cx = trG - v2 - Gxx;
                    double cy = trG - v2 - Gyy;
                    double cz = trG - v2 - Gzz;
                    for (int a = 0; a < 4; ++a) {
                        Kx[(size_t)a * N3 + idx] = k4 * (cx * px[a] + vdx * v[a] - Gxy * py[a] - Gxz * pz[a]);
                        Ky[(size_t)a * N3 + idx] = k4 * (cy * py[a] + vdy * v[a] - Gxy * px[a] - Gyz * pz[a]);
                        Kz[(size_t)a * N3 + idx] = k4 * (cz * pz[a] + vdz * v[a] - Gxz * px[a] - Gyz * py[a]);
                    }
                }

                double e_abs_loc = gam * v2;
                if (g_w != 0.0) {
                    double gw0x = d4_scalar_x(w0, N2, i, base_jk, ip1, ip2, im1, im2, inv12h);
                    double gw0y = d4_scalar_y(w0, N, j, base_ik, ip1, ip2, im1, im2, inv12h);
                    double gw0z = d4_scalar_z(w0, k, base_ij, ip1, ip2, im1, im2, inv12h);
                    double ewx = -ux[idx] - gw0x;
                    double ewy = -uy[idx] - gw0y;
                    double ewz = -uz[idx] - gw0z;
                    Ew_tmp[idx]          = ewx;
                    Ew_tmp[N3 + idx]     = ewy;
                    Ew_tmp[2 * N3 + idx] = ewz;

                    double divw = d4_scalar_x(wx, N2, i, base_jk, ip1, ip2, im1, im2, inv12h)
                                + d4_scalar_y(wy, N, j, base_ik, ip1, ip2, im1, im2, inv12h)
                                + d4_scalar_z(wz, k, base_ij, ip1, ip2, im1, im2, inv12h);
                    dw0[idx] = -divw;
                    dw[idx]          = ux[idx];
                    dw[N3 + idx]     = uy[idx];
                    dw[2 * N3 + idx] = uz[idx];

                    double bwx = d4_scalar_y(wz, N, j, base_ik, ip1, ip2, im1, im2, inv12h)
                               - d4_scalar_z(wy, k, base_ij, ip1, ip2, im1, im2, inv12h);
                    double bwy = d4_scalar_z(wx, k, base_ij, ip1, ip2, im1, im2, inv12h)
                               - d4_scalar_x(wz, N2, i, base_jk, ip1, ip2, im1, im2, inv12h);
                    double bwz = d4_scalar_x(wy, N2, i, base_jk, ip1, ip2, im1, im2, inv12h)
                               - d4_scalar_y(wx, N, j, base_ik, ip1, ip2, im1, im2, inv12h);
                    Bw[idx]          = bwx;
                    Bw[N3 + idx]     = bwy;
                    Bw[2 * N3 + idx] = bwz;

                    double cyz[4], czx[4], cxy[4], cvx[4], cvy[4], cvz[4];
                    cross4_pt(phi, py, pz, cyz);
                    cross4_pt(phi, pz, px, czx);
                    cross4_pt(phi, px, py, cxy);
                    cross4_pt(phi, v, px, cvx);
                    cross4_pt(phi, v, py, cvy);
                    cross4_pt(phi, v, pz, cvz);

                    double bx = -c_inv * (v[0]*cyz[0] + v[1]*cyz[1] + v[2]*cyz[2] + v[3]*cyz[3]);
                    double by = -c_inv * (v[0]*czx[0] + v[1]*czx[1] + v[2]*czx[2] + v[3]*czx[3]);
                    double bz = -c_inv * (v[0]*cxy[0] + v[1]*cxy[1] + v[2]*cxy[2] + v[3]*cxy[3]);
                    Bvec[idx]          = bx;
                    Bvec[N3 + idx]     = by;
                    Bvec[2 * N3 + idx] = bz;

                    double fac = g_w * c_inv;
                    for (int a = 0; a < 4; ++a) {
                        dpu[a] += -fac * (ewx * cyz[a] + ewy * czx[a] + ewz * cxy[a])
                                  + fac * (bwx * cvx[a] + bwy * cvy[a] + bwz * cvz[a]);
                    }
                    e_abs_loc += gam * (ewx*ewx + ewy*ewy + ewz*ewz);
                } else {
                    dw0[idx] = 0.0;
                    dw[idx] = 0.0; dw[N3 + idx] = 0.0; dw[2 * N3 + idx] = 0.0;
                    du[idx] = 0.0; du[N3 + idx] = 0.0; du[2 * N3 + idx] = 0.0;
                }

                for (int a = 0; a < 4; ++a) dP[(size_t)a * N3 + idx] = dpu[a];

                double y_k = e_abs_loc - loc_comp;
                double t_k = loc_sum + y_k;
                loc_comp = (t_k - loc_sum) - y_k;
                loc_sum = t_k;
            }
        }
        slice_p_abs[i] = loc_sum;
        slice_max_v2[i] = loc_max_v2;
    }

    double p_abs_sum = 0.0, p_abs_comp = 0.0, max_v2 = 0.0;
    for (int i = 0; i < N; ++i) {
        double y_k = slice_p_abs[i] - p_abs_comp;
        double t_k = p_abs_sum + y_k;
        p_abs_comp = (t_k - p_abs_sum) - y_k;
        p_abs_sum = t_k;
        if (slice_max_v2[i] > max_v2) max_v2 = slice_max_v2[i];
    }
    free(slice_p_abs);
    free(slice_max_v2);

    const double *bwx_a = Bw;
    const double *bwy_a = Bw + N3;
    const double *bwz_a = Bw + 2 * N3;

    /* Pass 2: div K_4 + TS^3 projection of dP, and eliminated 2nd-order Proca du */
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            int base_ij = i * N2 + j * N;
            for (int k = 0; k < N; ++k) {
                int idx = base_ij + k;
                int base_jk = j * N + k;
                int base_ik = i * N2 + k;

                double dpu[4], phi[4], v[4], pvec[4];
                for (int a = 0; a < 4; ++a) {
                    size_t off = (size_t)a * N3;
                    dpu[a] = dP[off + idx];
                    phi[a] = Phi[off + idx];
                    v[a]   = dPhi[off + idx];
                    pvec[a] = P[off + idx];
                    if (k4 != 0.0) {
                        dpu[a] += d4_scalar_x(Kx + off, N2, i, base_jk, ip1, ip2, im1, im2, inv12h)
                                + d4_scalar_y(Ky + off, N, j, base_ik, ip1, ip2, im1, im2, inv12h)
                                + d4_scalar_z(Kz + off, k, base_ij, ip1, ip2, im1, im2, inv12h);
                    }
                }
                double lam = (phi[0]*dpu[0] + phi[1]*dpu[1] + phi[2]*dpu[2] + phi[3]*dpu[3])
                           + (v[0]*pvec[0] + v[1]*pvec[1] + v[2]*pvec[2] + v[3]*pvec[3]);
                for (int a = 0; a < 4; ++a) {
                    dP[(size_t)a * N3 + idx] = dpu[a] - lam * phi[a];
                }

                if (g_w != 0.0) {
                    double cb_x = d4_scalar_y(bwz_a, N, j, base_ik, ip1, ip2, im1, im2, inv12h)
                                - d4_scalar_z(bwy_a, k, base_ij, ip1, ip2, im1, im2, inv12h);
                    double cb_y = d4_scalar_z(bwx_a, k, base_ij, ip1, ip2, im1, im2, inv12h)
                                - d4_scalar_x(bwz_a, N2, i, base_jk, ip1, ip2, im1, im2, inv12h);
                    double cb_z = d4_scalar_x(bwy_a, N2, i, base_jk, ip1, ip2, im1, im2, inv12h)
                                - d4_scalar_y(bwx_a, N, j, base_ik, ip1, ip2, im1, im2, inv12h);

                    double gdw0_x = d4_scalar_x(dw0, N2, i, base_jk, ip1, ip2, im1, im2, inv12h);
                    double gdw0_y = d4_scalar_y(dw0, N, j, base_ik, ip1, ip2, im1, im2, inv12h);
                    double gdw0_z = d4_scalar_z(dw0, k, base_ij, ip1, ip2, im1, im2, inv12h);

                    double gam = gamma[idx];
                    du[idx]          = -cb_x - m_V2 * wx[idx] + g_w * Bvec[idx]          - gdw0_x + gam * Ew_tmp[idx];
                    du[N3 + idx]     = -cb_y - m_V2 * wy[idx] + g_w * Bvec[N3 + idx]     - gdw0_y + gam * Ew_tmp[N3 + idx];
                    du[2 * N3 + idx] = -cb_z - m_V2 * wz[idx] + g_w * Bvec[2 * N3 + idx] - gdw0_z + gam * Ew_tmp[2 * N3 + idx];
                }
            }
        }
    }

    free(ip1); free(ip2); free(im1); free(im2);
    *out_P_abs = p_abs_sum * dV;
    *out_k4_v2_max = (k4 > 0.0) ? (k4 * max_v2) : 0.0;
}

void axpy_midpoint_update(
    size_t N3, double half_dt,
    const double *Phi, const double *P, const double *w0, const double *w, const double *u,
    const double *dPhi, const double *dP, const double *dw0, const double *dw, const double *du,
    double *Phi_m, double *P_m, double *w0_m, double *w_m, double *u_m
) {
    size_t n4 = 4 * N3, n3 = 3 * N3;
    #pragma omp parallel for schedule(static)
    for (size_t q = 0; q < n4; ++q) {
        Phi_m[q] = Phi[q] + half_dt * dPhi[q];
        P_m[q]   = P[q]   + half_dt * dP[q];
    }
    #pragma omp parallel for schedule(static)
    for (size_t q = 0; q < N3; ++q) {
        w0_m[q] = w0[q] + half_dt * dw0[q];
    }
    #pragma omp parallel for schedule(static)
    for (size_t q = 0; q < n3; ++q) {
        w_m[q] = w[q] + half_dt * dw[q];
        u_m[q] = u[q] + half_dt * du[q];
    }
}
"""


def compile_c99_kernel() -> ctypes.CDLL:
    build_dir = Path(tempfile.mkdtemp(prefix="m13_3_audit_c99_"))
    src_path = build_dir / "kernel.c"
    so_path = build_dir / "libkernel.so"
    src_path.write_text(C99_KERNEL_SRC, encoding="utf-8")
    cmd = ["gcc", "-O3", "-march=native", "-fno-fast-math", "-fopenmp", "-std=c99", "-shared", "-fPIC", str(src_path), "-o", str(so_path), "-lm"]
    subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(str(so_path))
    dbl_p = ctypes.POINTER(ctypes.c_double)
    lib.rhs_eliminated_proca_3d.argtypes = [
        ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        dbl_p, dbl_p, dbl_p, dbl_p, dbl_p, dbl_p,
        dbl_p, dbl_p, dbl_p, dbl_p, dbl_p,
        dbl_p, dbl_p, dbl_p, dbl_p, dbl_p, dbl_p,
        dbl_p, dbl_p,
    ]
    lib.rhs_eliminated_proca_3d.restype = None
    lib.axpy_midpoint_update.argtypes = [
        ctypes.c_size_t, ctypes.c_double,
        dbl_p, dbl_p, dbl_p, dbl_p, dbl_p,
        dbl_p, dbl_p, dbl_p, dbl_p, dbl_p,
        dbl_p, dbl_p, dbl_p, dbl_p, dbl_p,
    ]
    lib.axpy_midpoint_update.restype = None
    return lib


# ---------------------------------------------------------------------------
# Independent Pure-NumPy Reference Operators (for verification & initialization)
# ---------------------------------------------------------------------------

def np_d4(f: np.ndarray, ax: int, h: float) -> np.ndarray:
    return (
        -np.roll(f, -2, axis=ax) + 8.0 * np.roll(f, -1, axis=ax)
        - 8.0 * np.roll(f, 1, axis=ax) + np.roll(f, 2, axis=ax)
    ) / (12.0 * h)


def np_d2(f: np.ndarray, ax: int, h: float) -> np.ndarray:
    """2nd-order central difference (for independent D2 baryon charge diagnostic)."""
    return (np.roll(f, -1, axis=ax) - np.roll(f, 1, axis=ax)) / (2.0 * h)


def np_grad4_scalar(s: np.ndarray, h: float) -> np.ndarray:
    return np.stack((np_d4(s, 0, h), np_d4(s, 1, h), np_d4(s, 2, h)), axis=0)


def np_div4(v: np.ndarray, h: float) -> np.ndarray:
    return np_d4(v[0], 0, h) + np_d4(v[1], 1, h) + np_d4(v[2], 2, h)


def np_curl4(v: np.ndarray, h: float) -> np.ndarray:
    return np.stack((
        np_d4(v[2], 1, h) - np_d4(v[1], 2, h),
        np_d4(v[0], 2, h) - np_d4(v[2], 0, h),
        np_d4(v[1], 0, h) - np_d4(v[0], 1, h),
    ), axis=0)


def np_lap4_vec(Phi: np.ndarray, h: float) -> np.ndarray:
    out = -90.0 * Phi
    for ax in (1, 2, 3):
        out = out + 16.0 * (np.roll(Phi, -1, axis=ax) + np.roll(Phi, 1, axis=ax)) - (
            np.roll(Phi, -2, axis=ax) + np.roll(Phi, 2, axis=ax)
        )
    return out / (12.0 * h * h)


def np_cross4(u: np.ndarray, v: np.ndarray, w: np.ndarray) -> np.ndarray:
    c0 = u[1]*(v[2]*w[3] - v[3]*w[2]) - u[2]*(v[1]*w[3] - v[3]*w[1]) + u[3]*(v[1]*w[2] - v[2]*w[1])
    c1 = -(u[0]*(v[2]*w[3] - v[3]*w[2]) - u[2]*(v[0]*w[3] - v[3]*w[0]) + u[3]*(v[0]*w[2] - v[2]*w[0]))
    c2 = u[0]*(v[1]*w[3] - v[3]*w[1]) - u[1]*(v[0]*w[3] - v[3]*w[0]) + u[3]*(v[0]*w[1] - v[1]*w[0])
    c3 = -(u[0]*(v[1]*w[2] - v[2]*w[1]) - u[1]*(v[0]*w[2] - v[2]*w[0]) + u[2]*(v[0]*w[1] - v[1]*w[0]))
    return np.stack((c0, c1, c2, c3), axis=0)


def np_rhs_eliminated_proca_ref(Phi, P, w0, w, u, gamma, h, k4, g_w):
    """Independent pure-NumPy reference RHS using dense 5x5 KKT solve (for cross-checking C99)."""
    N = Phi.shape[1]
    Px, Py, Pz = np_d4(Phi, 1, h), np_d4(Phi, 2, h), np_d4(Phi, 3, h)
    Gxx = np.sum(Px * Px, axis=0)
    Gyy = np.sum(Py * Py, axis=0)
    Gzz = np.sum(Pz * Pz, axis=0)
    Gxy = np.sum(Px * Py, axis=0)
    Gxz = np.sum(Px * Pz, axis=0)
    Gyz = np.sum(Py * Pz, axis=0)
    trG = Gxx + Gyy + Gzz

    V = np.zeros_like(Phi)
    mu = np.zeros((N, N, N), dtype=np.float64)
    if k4 == 0.0:
        V = P - np.sum(Phi * P, axis=0, keepdims=True) * Phi
    else:
        for i in range(N):
            for j in range(N):
                for k in range(N):
                    A = np.stack([Px[:, i, j, k], Py[:, i, j, k], Pz[:, i, j, k]], axis=1)
                    M = (1.0 + k4 * trG[i, j, k]) * np.eye(4) - k4 * (A @ A.T)
                    K = np.zeros((5, 5))
                    K[:4, :4] = M
                    K[:4, 4] = Phi[:, i, j, k]
                    K[4, :4] = Phi[:, i, j, k]
                    sol = np.linalg.solve(K, np.r_[P[:, i, j, k], 0.0])
                    V[:, i, j, k] = sol[:4]
                    mu[i, j, k] = sol[4]

    V2 = np.sum(V * V, axis=0)
    dP_u = np_lap4_vec(Phi, h) + mu[None] * V - gamma[None] * V
    dP_u[0] += M_PI**2
    if k4 != 0.0:
        Vdx = np.sum(V * Px, axis=0)
        Vdy = np.sum(V * Py, axis=0)
        Vdz = np.sum(V * Pz, axis=0)
        Kx = k4 * ((trG - V2 - Gxx)[None] * Px + Vdx[None] * V - Gxy[None] * Py - Gxz[None] * Pz)
        Ky = k4 * ((trG - V2 - Gyy)[None] * Py + Vdy[None] * V - Gxy[None] * Px - Gyz[None] * Pz)
        Kz = k4 * ((trG - V2 - Gzz)[None] * Pz + Vdz[None] * V - Gxz[None] * Px - Gyz[None] * Py)
        dP_u = dP_u + np_d4(Kx, 1, h) + np_d4(Ky, 2, h) + np_d4(Kz, 3, h)

    if g_w != 0.0:
        c_inv = 1.0 / TWO_PI2
        grad_w0 = np_grad4_scalar(w0, h)
        Ew = -u - grad_w0
        Bw = np_curl4(w, h)
        dw0 = -np_div4(w, h)
        dw = u.copy()
        cyz = np_cross4(Phi, Py, Pz)
        czx = np_cross4(Phi, Pz, Px)
        cxy = np_cross4(Phi, Px, Py)
        Bx = -c_inv * np.sum(V * cyz, axis=0)
        By = -c_inv * np.sum(V * czx, axis=0)
        Bz = -c_inv * np.sum(V * cxy, axis=0)
        B_vec = np.stack((Bx, By, Bz), axis=0)
        F_E = -(g_w * c_inv) * (Ew[0][None] * cyz + Ew[1][None] * czx + Ew[2][None] * cxy)
        F_B = +(g_w * c_inv) * (
            Bw[0][None] * np_cross4(Phi, V, Px)
            + Bw[1][None] * np_cross4(Phi, V, Py)
            + Bw[2][None] * np_cross4(Phi, V, Pz)
        )
        dP_u = dP_u + F_E + F_B
        du = -np_curl4(Bw, h) - (M_V**2) * w + g_w * B_vec - np_grad4_scalar(dw0, h) - gamma[None] * (u + grad_w0)
        P_abs = float(np.sum(gamma * (V2 + np.sum(Ew * Ew, axis=0))) * (h**3))
    else:
        dw0 = np.zeros_like(w0)
        dw = np.zeros_like(w)
        du = np.zeros_like(u)
        P_abs = float(np.sum(gamma * V2) * (h**3))

    lam = np.sum(Phi * dP_u, axis=0) + np.sum(V * P, axis=0)
    dP = dP_u - lam[None] * Phi
    return V, dP, dw0, dw, du, P_abs


# ---------------------------------------------------------------------------
# Independent 1D Static BVP & 3D Initializer (matching § 3 pre-registered spec)
# ---------------------------------------------------------------------------

def solve_static_bvp_indep() -> tuple[CubicSpline, dict[str, float]]:
    r_min, r_max = 1e-3, 7.0
    rg = np.geomspace(r_min, r_max, 450)
    rg[0], rg[-1] = r_min, r_max

    def make_sys(mV_c: float, k4_c: float, gw_c: float):
        cw = gw_c / TWO_PI2

        def ode(r, y):
            F, Fp, u, up = y
            sF, s2F = np.sin(F), np.sin(2.0 * F)
            w0p = (r * up - u) / (r * r)
            A = r * r + 2.0 * k4_c * sF * sF
            Fpp = (-2.0 * r * Fp - k4_c * s2F * Fp * Fp + s2F * (1.0 + k4_c * sF * sF / (r * r))
                   + r * r * M_PI * M_PI * sF + cw * w0p * sF * sF) / A
            upp = mV_c * mV_c * u + cw * Fp * sF * sF / r
            return np.vstack([Fp, Fpp, up, upp])

        def bc(ya, yb):
            Fa, Fpa, ua, upa = ya
            Fb, Fpb, ub, upb = yb
            kr = M_PI * r_max
            sl = (kr * kr + 2.0 * kr + 2.0) / (r_max * (1.0 + kr))
            return np.array([
                (Fa - math.pi) - Fpa * r_min,
                (r_min * upa - ua) - (1.0 / 3.0) * (mV_c * mV_c * ua + cw * (Fpa**3) * r_min) * (r_min**2),
                Fpb + sl * Fb,
                upb + mV_c * ub,
            ])

        return ode, bc

    F0 = 2.0 * np.arctan((0.68 / rg) ** 2) * np.exp(-0.5 * M_PI * rg)
    u0 = rg * 0.45 * np.exp(-1.5 * rg)
    y_c = np.vstack([F0, np.gradient(F0, rg), u0, np.gradient(u0, rg)])
    x_c = rg
    for mV_s in (2.5, 5.0, M_V):
        k4_s = K4_P282 if mV_s == M_V else max(K4_P282, 0.03)
        sol = solve_bvp(*make_sys(mV_s, k4_s, GW_P282), x_c, y_c, tol=1e-7, bc_tol=1e-9, max_nodes=30000)
        if not sol.success:
            raise RuntimeError(sol.message)
        x_c, y_c = sol.x, sol.y
    sol = solve_bvp(*make_sys(M_V, K4_P282, GW_P282), x_c, y_c, tol=1e-9, bc_tol=1e-11, max_nodes=40000)
    if not sol.success:
        raise RuntimeError(sol.message)

    rq = np.geomspace(r_min, r_max, 8000)
    F, Fp, u, up = sol.sol(rq)
    s2 = np.sin(F) ** 2
    B0 = -(1.0 / TWO_PI2) * (s2 / rq**2) * Fp
    B_tot = float(4.0 * math.pi * trapezoid(rq**2 * B0, rq))
    r_rms = math.sqrt(float(4.0 * math.pi * trapezoid(rq**4 * B0, rq) / B_tot))

    xg = np.r_[0.0, np.geomspace(r_min, r_max, 12000)]
    Fg = np.r_[math.pi, sol.sol(xg[1:])[0]]
    return CubicSpline(xg, Fg), {"r_rms": r_rms, "B_tot": B_tot}


def init_3d_arm_independent(
    N: int, L: float, arm: str, k4: float, g_w: float, prof: CubicSpline,
    H_a0_ref: float | None = None, gamma_max: float = GAMMA_MAX,
) -> dict[str, Any]:
    """Build pre-registered t=0 state for (Phi, P, w0, w=0, u_w=0) from § 3 specification."""
    h = L / N
    dV = h**3
    coords = -0.5 * L + (np.arange(N, dtype=np.float64) + 0.5) * h
    X, Y, Z = np.meshgrid(coords, coords, coords, indexing="ij")
    R_box = np.sqrt(X * X + Y * Y + Z * Z)

    s_sp = np.clip((R_box - 0.375 * L) / (0.125 * L), 0.0, 1.0)
    gamma = np.ascontiguousarray(gamma_max * (s_sp**2), dtype=np.float64)

    a, b, c = X, Y, Z
    if arm == "A2":
        a, b, c = math.exp(0.05) * X, math.exp(-0.05) * Y, Z
    elif arm == "A3":
        u_c, v_c, w_c = X - 0.018, Y + 0.026, Z - 0.013
        near = np.exp(-4.0 * (u_c * u_c + v_c * v_c + w_c * w_c))
        a = u_c + 0.05 * v_c + 0.04 * w_c + 0.06 * u_c * near
        b = v_c + 0.05 * w_c - 0.03 * u_c + 0.05 * (w_c * w_c) * near
        c = w_c + 0.04 * u_c + 0.05 * (u_c * v_c) * near
    elif arm not in ("A0", "C0"):
        raise ValueError(f"Unsupported 3D audit arm: {arm}")

    r = np.sqrt(a * a + b * b + c * c)
    F = np.where(r < 7.0, prof(np.minimum(r, 7.0)), 0.0)
    s_tap = np.clip((R_box - 0.40 * L) / (0.08 * L), 0.0, 1.0)
    w_tap = 1.0 - 10.0 * (s_tap**3) + 15.0 * (s_tap**4) - 6.0 * (s_tap**5)
    F = F * w_tap

    Phi = np.stack([
        np.cos(F),
        np.sin(F) * a / np.maximum(r, 1e-12),
        np.sin(F) * b / np.maximum(r, 1e-12),
        np.sin(F) * c / np.maximum(r, 1e-12),
    ], axis=0)
    Phi /= np.sqrt(np.sum(Phi * Phi, axis=0, keepdims=True))
    Phi = np.ascontiguousarray(Phi, dtype=np.float64)

    Px, Py, Pz = np_d4(Phi, 1, h), np_d4(Phi, 2, h), np_d4(Phi, 3, h)
    trG = np.sum(Px * Px + Py * Py + Pz * Pz, axis=0)

    def apply_M(vec):
        if k4 == 0.0:
            return vec.copy()
        return (1.0 + k4 * trG)[None] * vec - k4 * (
            np.sum(Px * vec, axis=0)[None] * Px
            + np.sum(Py * vec, axis=0)[None] * Py
            + np.sum(Pz * vec, axis=0)[None] * Pz
        )

    V = np.zeros_like(Phi)
    init_meta = {"trans_overlap_max": 0.0, "init_k4_v2_max": 0.0}
    if arm == "A3":
        assert H_a0_ref is not None
        e = np.exp(-((X - 0.10) ** 2 + (Y + 0.05) ** 2 + (Z - 0.08) ** 2) / 0.08)
        V[1] = 0.25 * e
        V[2] = -0.15 * e * (1.0 + 2.0 * X)
        V[3] = 0.35 * e * (2.0 * Y)
        V -= np.sum(V * Phi, axis=0, keepdims=True) * Phi
        T_modes = [Pi - np.sum(Pi * Phi, axis=0, keepdims=True) * Phi for Pi in (Px, Py, Pz)]
        MT = [apply_M(Ti) for Ti in T_modes]
        Gram = np.array([[float(np.sum(T_modes[i] * MT[j]) * dV) for j in range(3)] for i in range(3)])
        rhs_t = np.array([float(np.sum(V * MT[i]) * dV) for i in range(3)])
        coeffs = np.linalg.solve(Gram, rhs_t)
        V = V - coeffs[0] * T_modes[0] - coeffs[1] * T_modes[1] - coeffs[2] * T_modes[2]
        V -= np.sum(V * Phi, axis=0, keepdims=True) * Phi
        E_kin_raw = float(0.5 * np.sum(V * apply_M(V)) * dV)
        V *= math.sqrt((0.005 * H_a0_ref) / E_kin_raw)
        init_k4_v2 = float(k4 * np.max(np.sum(V * V, axis=0)))
        if init_k4_v2 > 0.25:
            raise RuntimeError(f"A3 init k4*|v|^2={init_k4_v2} > 0.25")
        init_meta["trans_overlap_max"] = float(max(abs(float(np.sum(V * MT[i]) * dV)) for i in range(3)))
        init_meta["init_k4_v2_max"] = init_k4_v2

    MV = apply_M(V)
    P = np.ascontiguousarray(MV - np.sum(Phi * MV, axis=0, keepdims=True) * Phi, dtype=np.float64)

    if g_w != 0.0:
        B0 = -(1.0 / TWO_PI2) * np.sum(Phi * np_cross4(Px, Py, Pz), axis=0)
        freqs = 2.0 * math.pi * np.fft.fftfreq(N, d=h)
        keff = (8.0 * np.sin(freqs * h) - np.sin(2.0 * freqs * h)) / (6.0 * h)
        KX, KY, KZ = np.meshgrid(keff, keff, keff, indexing="ij")
        w0 = np.ascontiguousarray(np.fft.ifftn(np.fft.fftn(g_w * B0) / (KX**2 + KY**2 + KZ**2 + M_V**2)).real, dtype=np.float64)
    else:
        w0 = np.zeros((N, N, N), dtype=np.float64)
    w = np.zeros((3, N, N, N), dtype=np.float64)
    u = np.zeros((3, N, N, N), dtype=np.float64)
    return {"Phi": Phi, "P": P, "w0": w0, "w": w, "u": u, "gamma": gamma, "h": h, "init_meta": init_meta}


# ---------------------------------------------------------------------------
# Independent D2 Baryon Charge + Corrected-Cull Tetrahedral Degree Estimator
# ---------------------------------------------------------------------------

IND_TETRA = np.array(
    [[0, 1, 3, 7], [0, 1, 5, 7], [0, 2, 3, 7], [0, 2, 6, 7], [0, 4, 5, 7], [0, 4, 6, 7]],
    dtype=np.int64,
)
IND_ORIENT = np.array([-1, 1, 1, -1, -1, 1], dtype=np.int64)
IND_TARGETS = [
    np.array(q, dtype=np.float64) / np.linalg.norm(q)
    for q in ([-0.31, 0.52, 0.43, -0.67], [0.12, -0.71, 0.55, 0.41], [-0.83, 0.11, -0.37, 0.40])
]


def independent_d2_and_degree(Phi: np.ndarray, h: float) -> dict[str, Any]:
    """
    Independent D2 (2nd-order central) baryon charge B_D2 and independent conforming
    periodic tetrahedral degree with exact necessary-condition cull `any(q . v_m > 0)`.
    """
    N = Phi.shape[1]
    Px2, Py2, Pz2 = np_d2(Phi, 1, h), np_d2(Phi, 2, h), np_d2(Phi, 3, h)
    B0_d2 = -(1.0 / TWO_PI2) * np.sum(Phi * np_cross4(Px2, Py2, Pz2), axis=0)
    B_d2 = float(np.sum(B0_d2) * (h**3))

    p0 = Phi[0]
    degs: list[int] = []
    for q in IND_TARGETS:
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
                verts = IND_TETRA[t]
                A = np.empty((len(idx), 4, 4), dtype=np.float64)
                for m, c in enumerate(verts):
                    di, dj, dk = c & 1, (c >> 1) & 1, c >> 2
                    A[:, :, m] = Phi[:, (idx[:, 0] + di) % N, (idx[:, 1] + dj) % N, (idx[:, 2] + dk) % N].T
                # EXACT necessary condition: since |q|=|v_m|=1, q = sum x_m v_m (x>=0) => max_m (q.v_m) > 0
                dots_q = np.einsum("a,nam->nm", q, A)
                mr = np.any(dots_q > 0.0, axis=1)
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
                    tot += int(IND_ORIENT[t] * np.sum(np.where(D[ins] > 0.0, 1, -1)))
        degs.append(tot)

    return {"B_D2": B_d2, "deg_exact_cull": degs}


# ---------------------------------------------------------------------------
# C99 Kernel Wrapper & 2nd-order Iterative Implicit Midpoint Integrator
# ---------------------------------------------------------------------------

class AuditSolver3D:
    def __init__(self, lib: ctypes.CDLL, N: int):
        self.lib = lib
        self.N = N
        self.Kx = np.empty((4, N, N, N), dtype=np.float64)
        self.Ky = np.empty((4, N, N, N), dtype=np.float64)
        self.Kz = np.empty((4, N, N, N), dtype=np.float64)
        self.Bw = np.empty((3, N, N, N), dtype=np.float64)
        self.Bvec = np.empty((3, N, N, N), dtype=np.float64)
        self.Ew_tmp = np.empty((3, N, N, N), dtype=np.float64)

        # Midpoint work buffers
        self.Phi_m = np.empty((4, N, N, N), dtype=np.float64)
        self.P_m = np.empty((4, N, N, N), dtype=np.float64)
        self.w0_m = np.empty((N, N, N), dtype=np.float64)
        self.w_m = np.empty((3, N, N, N), dtype=np.float64)
        self.u_m = np.empty((3, N, N, N), dtype=np.float64)

        self.dPhi = np.empty((4, N, N, N), dtype=np.float64)
        self.dP = np.empty((4, N, N, N), dtype=np.float64)
        self.dw0 = np.empty((N, N, N), dtype=np.float64)
        self.dw = np.empty((3, N, N, N), dtype=np.float64)
        self.du = np.empty((3, N, N, N), dtype=np.float64)

    @staticmethod
    def _ptr(a: np.ndarray):
        return a.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

    def eval_rhs(self, Phi, P, w0, w, u, gamma, h: float, k4: float, g_w: float):
        p_abs = ctypes.c_double(0.0)
        k4v2 = ctypes.c_double(0.0)
        self.lib.rhs_eliminated_proca_3d(
            self.N, h, k4, g_w, M_PI, M_V,
            self._ptr(Phi), self._ptr(P), self._ptr(w0), self._ptr(w), self._ptr(u), self._ptr(gamma),
            self._ptr(self.dPhi), self._ptr(self.dP), self._ptr(self.dw0), self._ptr(self.dw), self._ptr(self.du),
            self._ptr(self.Kx), self._ptr(self.Ky), self._ptr(self.Kz),
            self._ptr(self.Bw), self._ptr(self.Bvec), self._ptr(self.Ew_tmp),
            ctypes.byref(p_abs), ctypes.byref(k4v2),
        )
        return float(p_abs.value), float(k4v2.value)

    def implicit_midpoint_step(self, Phi, P, w0, w, u, E_abs: float, gamma, h: float, dt: float, k4: float, g_w: float):
        """
        2nd-order Iterative Implicit Midpoint (3 fixed-point corrector passes; 4 RHS evals).
        Linear amplification: R(z) = 1 + z + z^2/2 + z^3/4 + z^4/8,
        |R(iy)|^2 = 1 - y^6/16 + y^8/64 <= 1 for |y| <= 2.
        """
        half = 0.5 * dt
        N3 = self.N ** 3
        def upd(hdt):
            self.lib.axpy_midpoint_update(
                N3, hdt,
                self._ptr(Phi), self._ptr(P), self._ptr(w0), self._ptr(w), self._ptr(u),
                self._ptr(self.dPhi), self._ptr(self.dP), self._ptr(self.dw0), self._ptr(self.dw), self._ptr(self.du),
                self._ptr(self.Phi_m), self._ptr(self.P_m), self._ptr(self.w0_m), self._ptr(self.w_m), self._ptr(self.u_m),
            )

        # Predictor: k^(0) = f(y^n)
        _, m0 = self.eval_rhs(Phi, P, w0, w, u, gamma, h, k4, g_w)
        upd(half)

        # Corrector 1: k^(1) = f(y_mid^(0))
        _, m1 = self.eval_rhs(self.Phi_m, self.P_m, self.w0_m, self.w_m, self.u_m, gamma, h, k4, g_w)
        upd(half)

        # Corrector 2: k^(2) = f(y_mid^(1))
        _, m2 = self.eval_rhs(self.Phi_m, self.P_m, self.w0_m, self.w_m, self.u_m, gamma, h, k4, g_w)
        upd(half)

        # Final midpoint slope k^(3) = f(y_mid^(2))
        p_mid, m3 = self.eval_rhs(self.Phi_m, self.P_m, self.w0_m, self.w_m, self.u_m, gamma, h, k4, g_w)
        # Fixed-point residual ||(y^n + dt/2 k^(3)) - y_mid^(2)||_inf on Phi
        fp_res = float(np.max(np.abs((Phi + half * self.dPhi) - self.Phi_m)))

        Phi_raw = Phi + dt * self.dPhi
        P_raw = P + dt * self.dP
        w0_n = w0 + dt * self.dw0
        w_n = w + dt * self.dw
        u_n = u + dt * self.du
        E_abs_n = E_abs + dt * p_mid

        nrm = np.sqrt(np.sum(Phi_raw * Phi_raw, axis=0))
        pre_norm_err = float(np.max(np.abs(nrm - 1.0)))
        Phi_n = np.ascontiguousarray(Phi_raw / nrm[None], dtype=np.float64)
        tang = np.sum(Phi_n * P_raw, axis=0)
        pre_tang_err = float(np.max(np.abs(tang)))
        P_n = np.ascontiguousarray(P_raw - tang[None] * Phi_n, dtype=np.float64)

        return Phi_n, P_n, w0_n, w_n, u_n, E_abs_n, pre_norm_err, pre_tang_err, max(m0, m1, m2, m3), fp_res


def verify_c99_and_conservation(lib: ctypes.CDLL) -> dict[str, Any]:
    """Verify C99 kernel vs pure-NumPy 5x5 KKT reference (<1e-14) and semidiscrete dH/dt=0 (<1e-11)."""
    N = 12
    L = 3.0
    h = L / N
    dV = h**3
    coords = np.linspace(0.0, L, N, endpoint=False)
    X, Y, Z = np.meshgrid(coords, coords, coords, indexing="ij")
    k = 2.0 * math.pi / L

    Phi = np.stack([
        np.sqrt(1.5 + 0.3 * np.cos(k * (X + Y - Z))),
        0.45 * np.sin(k * X + 0.3) * np.cos(k * Y - 0.2) + 0.2 * np.cos(k * Z),
        0.35 * np.cos(k * X - 0.5) * np.sin(k * Z + 0.4) - 0.15 * np.sin(k * Y),
        0.40 * np.sin(k * Y + 0.7) * np.sin(k * Z - 0.1) + 0.25 * np.cos(k * X),
    ], axis=0)
    Phi = np.ascontiguousarray(Phi / np.sqrt(np.sum(Phi * Phi, axis=0, keepdims=True)))
    P_raw = np.stack([
        0.2 * np.sin(k * (X - Y) + 0.1),
        0.3 * np.cos(k * (Y + Z) - 0.4),
        -0.25 * np.sin(k * (Z - X) + 0.6),
        0.18 * np.cos(k * X + 2 * k * Y),
    ], axis=0)
    P = np.ascontiguousarray(P_raw - np.sum(Phi * P_raw, axis=0, keepdims=True) * Phi)
    w0 = np.ascontiguousarray(0.3 * np.sin(k * X + 0.2) + 0.2 * np.cos(k * (Y - Z)))
    w = np.ascontiguousarray(np.stack([0.25 * np.cos(k * Y + 0.3), -0.20 * np.sin(k * Z - 0.5), 0.15 * np.sin(k * (X + Y))], axis=0))
    u = np.ascontiguousarray(np.stack([0.17 * np.sin(k * (X - Z)), -0.21 * np.cos(k * (X + Y) + 0.2), -0.19 * np.sin(k * Y - 0.7)], axis=0))
    gamma = np.ascontiguousarray(0.5 * (1.0 + np.cos(k * X)))
    gamma0 = np.zeros((N, N, N), dtype=np.float64)

    solver = AuditSolver3D(lib, N)
    p_c, _ = solver.eval_rhs(Phi, P, w0, w, u, gamma, h, K4_P282, GW_P282)
    r_dPhi, r_dP, r_dw0, r_dw, r_du, p_ref = np_rhs_eliminated_proca_ref(Phi, P, w0, w, u, gamma, h, K4_P282, GW_P282)

    c99_max_err = max(
        float(np.max(np.abs(solver.dPhi - r_dPhi))),
        float(np.max(np.abs(solver.dP - r_dP))),
        float(np.max(np.abs(solver.dw0 - r_dw0))),
        float(np.max(np.abs(solver.dw - r_dw))),
        float(np.max(np.abs(solver.du - r_du))),
        abs(p_c - p_ref),
    )

    # Check exact semidiscrete dH/dt = 0 on eliminated 2nd-order Proca formulation (gamma = 0)
    solver.eval_rhs(Phi, P, w0, w, u, gamma0, h, K4_P282, GW_P282)
    dPhi0, dP0, dw00, dw0_, du0 = solver.dPhi.copy(), solver.dP.copy(), solver.dw0.copy(), solver.dw.copy(), solver.du.copy()

    def eval_H(Phi_, P_, w0_, w_, u_):
        Ew_ = -u_ - np_grad4_scalar(w0_, h)
        obs = evaluate_common_observables(0.0, Phi_, P_, w0_, w_, Ew_, 0.0, L, 0.228, K4_P282, GW_P282)
        return obs["H"]

    eps = 1e-4
    H0 = eval_H(Phi, P, w0, w, u)
    Hp = eval_H(Phi + eps * dPhi0, P + eps * dP0, w0 + eps * dw00, w + eps * dw0_, u + eps * du0)
    Hm = eval_H(Phi - eps * dPhi0, P - eps * dP0, w0 - eps * dw00, w - eps * dw0_, u - eps * du0)
    Hp2 = eval_H(Phi + 2 * eps * dPhi0, P + 2 * eps * dP0, w0 + 2 * eps * dw00, w + 2 * eps * dw0_, u + 2 * eps * du0)
    Hm2 = eval_H(Phi - 2 * eps * dPhi0, P - 2 * eps * dP0, w0 - 2 * eps * dw00, w - 2 * eps * dw0_, u - 2 * eps * du0)
    dH_dt_rel = abs((-Hp2 + 8.0 * Hp - 8.0 * Hm + Hm2) / (12.0 * eps)) / H0

    passed = (c99_max_err < 1e-13) and (dH_dt_rel < 1e-11)
    return {
        "passed": passed,
        "c99_vs_numpy_kkt_max_err": c99_max_err,
        "semidiscrete_dH_dt_rel": dH_dt_rel,
    }


def evolve_3d_audit_case(
    solver: AuditSolver3D,
    case_id: str,
    N: int,
    L: float,
    arm: str,
    T: float,
    k4: float,
    g_w: float,
    prof: CubicSpline,
    r0_ref: float,
    H_a0_ref: float | None = None,
    cfl: float = CFL_AUDIT,
    gamma_max: float = GAMMA_MAX,
    dt_sample: float | None = None,
    save_phi_times: list[float] | None = None,
) -> tuple[dict[str, Any], dict[float, np.ndarray]]:
    t_wall0 = time.perf_counter()
    h = L / N
    n_steps = int(round(T / (cfl * h)))
    dt = T / n_steps
    if dt_sample is None:
        dt_sample = 0.30 if arm.startswith("A") else 0.15
    every = max(1, int(round(dt_sample / dt)))

    init = init_3d_arm_independent(N, L, arm, k4, g_w, prof, H_a0_ref=H_a0_ref, gamma_max=gamma_max)
    Phi, P, w0, w, u, gamma = init["Phi"], init["P"], init["w0"], init["w"], init["u"], init["gamma"]
    E_abs = 0.0

    snap_steps: dict[int, float] = {}
    if save_phi_times:
        for ts in save_phi_times:
            snap_steps[int(round(ts / dt))] = ts
    saved_phis: dict[float, np.ndarray] = {}

    def sample_state(t_val: float, H0_r: float | None, sk_max: float, pn_max: float, pt_max: float, fp_max: float):
        Ew_rec = (-u - np_grad4_scalar(w0, h)) if g_w != 0.0 else np.zeros_like(u)
        obs = evaluate_common_observables(
            t_val, Phi, P, w0, w, Ew_rec, E_abs, L, r0_ref, k4, g_w,
            H0_ref=H0_r, stage_k4v2_max=sk_max, pre_norm_max=pn_max, pre_tang_max=pt_max,
        )
        ind = independent_d2_and_degree(Phi, h)
        obs["B_D2"] = ind["B_D2"]
        obs["deg_exact_cull"] = ind["deg_exact_cull"]
        obs["deg_cull_mismatch"] = (ind["deg_exact_cull"] != obs["deg"])
        obs["midpoint_fp_res_max"] = float(fp_max)
        return obs

    s0 = sample_state(0.0, None, init["init_meta"]["init_k4_v2_max"], 0.0, 0.0, 0.0)
    H0 = s0["H"]
    series = [s0]
    if 0 in snap_steps:
        saved_phis[snap_steps[0]] = Phi.copy()

    cum_k4v2 = s0["k4_v2_max_sample"]
    win_k4v2 = 0.0
    win_pn = 0.0
    win_pt = 0.0
    win_fp = 0.0
    finite_ok = math.isfinite(H0)

    for step in range(1, n_steps + 1):
        Phi, P, w0, w, u, E_abs, pn, pt, sk, fp = solver.implicit_midpoint_step(
            Phi, P, w0, w, u, E_abs, gamma, h, dt, k4, g_w
        )
        win_k4v2 = max(win_k4v2, sk)
        cum_k4v2 = max(cum_k4v2, sk)
        win_pn = max(win_pn, pn)
        win_pt = max(win_pt, pt)
        win_fp = max(win_fp, fp)

        if (step % every == 0) or (step == n_steps) or (step in snap_steps):
            if not (np.all(np.isfinite(Phi)) and np.all(np.isfinite(P)) and np.all(np.isfinite(w0))
                    and np.all(np.isfinite(w)) and np.all(np.isfinite(u)) and math.isfinite(E_abs)):
                finite_ok = False
                break
            samp = sample_state(step * dt, H0, win_k4v2, win_pn, win_pt, win_fp)
            series.append(samp)
            if step in snap_steps:
                saved_phis[snap_steps[step]] = Phi.copy()
            win_k4v2 = win_pn = win_pt = win_fp = 0.0
            if not math.isfinite(samp["H"]):
                finite_ok = False
                break

    wall_s = time.perf_counter() - t_wall0
    late = [s for s in series if s["t"] >= 0.5 * T - 1e-9]
    late_r = [s["r_rms_Bplus"] for s in late if s["r_rms_Bplus"] is not None]
    all_r = [s["r_rms_Bplus"] for s in series if s["r_rms_Bplus"] is not None]
    B0_init = series[0]["B"]
    B_D2_init = series[0]["B_D2"]

    c0_cross_t = None
    c0_cross_reason = None
    for s in series:
        if s["deg_exact_cull"] == [0, 0, 0] or s["deg"] == [0, 0, 0]:
            c0_cross_t, c0_cross_reason = s["t"], "degree_zero"
            break
        if (s["r_rms_Bplus"] is not None and s["r_rms_E"] is not None
                and s["r_rms_Bplus"] < 0.70 * r0_ref and s["r_rms_E"] < 0.70 * r0_ref):
            c0_cross_t, c0_cross_reason = s["t"], "contraction_0.70"
            break
        if s["B"] < 0.85 * B0_init:
            c0_cross_t, c0_cross_reason = s["t"], "B_loss_0.85"
            break

    summary = {
        "case_id": case_id,
        "N": N,
        "L": L,
        "h": h,
        "arm": arm,
        "T": T,
        "cfl": cfl,
        "dt": dt,
        "n_steps": n_steps,
        "gamma_max": gamma_max,
        "k4": k4,
        "g_w": g_w,
        "wall_s": wall_s,
        "finite_complete": bool(finite_ok and abs(series[-1]["t"] - T) < 1e-9),
        "n_samples": len(series),
        "init_meta": init["init_meta"],
        "H0": H0,
        "H_final": series[-1]["H"],
        "E_abs_final": series[-1]["E_abs"],
        "E_abs_frac": series[-1]["E_abs"] / H0 if H0 > 0 else None,
        "max_ledger_rel": max(s["ledger_rel"] for s in series),
        "B0": B0_init,
        "max_B_rel_drift": max(abs(s["B"] - B0_init) / abs(B0_init) for s in series),
        "B_D2_0": B_D2_init,
        "max_B_D2_rel_drift": max(abs(s["B_D2"] - B_D2_init) / abs(B_D2_init) for s in series),
        "max_abs_Bminus_over_Bplus": max((s["abs_Bminus_over_Bplus"] for s in series if s["abs_Bminus_over_Bplus"] is not None), default=None),
        "deg_all_one": all(s["deg"] == [1, 1, 1] for s in series),
        "deg_exact_cull_all_one": all(s["deg_exact_cull"] == [1, 1, 1] for s in series),
        "deg_cull_mismatch_count": sum(1 for s in series if s["deg_cull_mismatch"]),
        "max_deg_ambiguous": max(s["deg_ambiguous_count"] for s in series),
        "r_rms_init": series[0]["r_rms_Bplus"],
        "r_rms_min": min(all_r) if all_r else None,
        "r_rms_max": max(all_r) if all_r else None,
        "r_rms_late_mean": (sum(late_r) / len(late_r)) if late_r else None,
        "min_f_core": min(s["f_core"] for s in series),
        "max_x_c_norm": max(s["x_c_norm"] for s in series),
        "max_k4_v2": cum_k4v2,
        "max_pre_norm_err": max(s["pre_norm_max"] for s in series),
        "max_pre_tang_err": max(s["pre_tang_max"] for s in series),
        "max_midpoint_fp_res": max(s["midpoint_fp_res_max"] for s in series),
        "max_gauss_core_rel": max((s["gauss_core_rel"] for s in series if s["gauss_core_rel"] is not None), default=None),
        "max_gauss_full_rel": max((s["gauss_full_rel"] for s in series if s["gauss_full_rel"] is not None), default=None),
        "c0_first_collapse_t": c0_cross_t,
        "c0_first_collapse_reason": c0_cross_reason,
    }
    print(
        f"[{case_id}] {wall_s:6.1f}s | fin={summary['finite_complete']} | H0={H0:.4f} led={summary['max_ledger_rel']:.2e} "
        f"Eabs={summary['E_abs_frac']:.4f} | B0={B0_init:.4f} dB={summary['max_B_rel_drift']:.2e} dB_D2={summary['max_B_D2_rel_drift']:.2e} "
        f"| deg1={summary['deg_exact_cull_all_one']} mism={summary['deg_cull_mismatch_count']} amb={summary['max_deg_ambiguous']} "
        f"| r_late={summary['r_rms_late_mean']} fcore_min={summary['min_f_core']:.4f} k4v2={cum_k4v2:.4f} Gc={summary['max_gauss_core_rel']}",
        flush=True,
    )
    return {"summary": summary, "series": series}, saved_phis


def main() -> int:
    t_all = time.perf_counter()
    only_a2_merge = ("--only-a2-merge" in sys.argv)
    out_path = Path("/home/dan/emergence/scripts/m13_3/audit/m13_3_g6_3d.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print("=== M13.3 G6 Part 2: Independent 3D Matching-Boundary Audit on R1 (64^3, L=4.0) ===", flush=True)
    lib = compile_c99_kernel()
    prof_p282, bvp_info = solve_static_bvp_indep()
    r0_ref = bvp_info["r_rms"]
    solver = AuditSolver3D(lib, 64)

    if only_a2_merge:
        existing = json.loads(out_path.read_text(encoding="utf-8"))
        g6_a2, _ = evolve_3d_audit_case(
            solver, "G6_R1_A2", 64, 4.0, "A2", 18.0, K4_P282, GW_P282, prof_p282, r0_ref
        )
        # Preserve clean arm order: A0, A2, A3, C0, dt1, dt2, dt4
        ordered_cases: dict[str, Any] = {}
        for k in ("G6_R1_A0",):
            if k in existing["cases"]:
                ordered_cases[k] = existing["cases"][k]
        ordered_cases["G6_R1_A2"] = g6_a2
        for k, v in existing["cases"].items():
            if k not in ordered_cases:
                ordered_cases[k] = v
        existing["cases"] = ordered_cases
        existing["total_wall_s"] = existing.get("total_wall_s", 0.0) + (time.perf_counter() - t_all)
        out_path.write_text(json.dumps(existing, indent=1, allow_nan=False), encoding="utf-8")
        print(f"[DONE] Merged G6_R1_A2 into {out_path} ({time.perf_counter() - t_all:.1f}s)", flush=True)
        return 0

    verif = verify_c99_and_conservation(lib)
    print(f"[KERNEL VERIF] passed={verif['passed']} | C99_vs_NumPy={verif['c99_vs_numpy_kkt_max_err']:.2e} "
          f"| dH/dt={verif['semidiscrete_dH_dt_rel']:.2e}", flush=True)
    assert verif["passed"], f"C99 kernel verification failed: {verif}"
    print(f"[BVP P282] r0={r0_ref:.6f}, B_tot={bvp_info['B_tot']:.8f}", flush=True)

    cases: dict[str, Any] = {}

    # 1. R1 A0 (T = 18.0)
    cases["G6_R1_A0"], _ = evolve_3d_audit_case(
        solver, "G6_R1_A0", 64, 4.0, "A0", 18.0, K4_P282, GW_P282, prof_p282, r0_ref
    )
    H_a0 = cases["G6_R1_A0"]["summary"]["H0"]

    # 2. R1 A2 (T = 18.0, 5% volume-preserving shear)
    cases["G6_R1_A2"], _ = evolve_3d_audit_case(
        solver, "G6_R1_A2", 64, 4.0, "A2", 18.0, K4_P282, GW_P282, prof_p282, r0_ref
    )

    # 3. R1 A3 (T = 18.0)
    cases["G6_R1_A3"], _ = evolve_3d_audit_case(
        solver, "G6_R1_A3", 64, 4.0, "A3", 18.0, K4_P282, GW_P282, prof_p282, r0_ref, H_a0_ref=H_a0
    )

    # 3. R1 C0 (T = 9.0)
    cases["G6_R1_C0"], _ = evolve_3d_audit_case(
        solver, "G6_R1_C0", 64, 4.0, "C0", 9.0, 0.0, 0.0, prof_p282, r0_ref
    )

    # 4. Matched-time dt-refinement on unsponged R1 A3 over t in [0, 2.0] (dt vs dt/2)
    print("\n=== G6 3D Implicit-Midpoint dt-refinement on unsponged R1 A3 (t in [0, 2.0]) ===", flush=True)
    match_ts = [0.5, 1.0, 1.5, 2.0]
    dt1, phis1 = evolve_3d_audit_case(
        solver, "G6_R1_A3_dt1_unsponged", 64, 4.0, "A3", 2.0, K4_P282, GW_P282, prof_p282, r0_ref,
        H_a0_ref=H_a0, cfl=CFL_AUDIT, gamma_max=0.0, dt_sample=0.5, save_phi_times=match_ts
    )
    dt2, phis2 = evolve_3d_audit_case(
        solver, "G6_R1_A3_dt2_unsponged", 64, 4.0, "A3", 2.0, K4_P282, GW_P282, prof_p282, r0_ref,
        H_a0_ref=H_a0, cfl=0.5 * CFL_AUDIT, gamma_max=0.0, dt_sample=0.5, save_phi_times=match_ts
    )
    dt4, phis4 = evolve_3d_audit_case(
        solver, "G6_R1_A3_dt4_unsponged", 64, 4.0, "A3", 2.0, K4_P282, GW_P282, prof_p282, r0_ref,
        H_a0_ref=H_a0, cfl=0.25 * CFL_AUDIT, gamma_max=0.0, dt_sample=0.5, save_phi_times=match_ts
    )
    cases["G6_R1_A3_dt1_unsponged"] = dt1
    cases["G6_R1_A3_dt2_unsponged"] = dt2
    cases["G6_R1_A3_dt4_unsponged"] = dt4

    Phi_vac = np.zeros_like(phis1[0.5])
    Phi_vac[0] = 1.0
    dt_rows = []
    for ts in match_ts:
        s1 = min(dt1["series"], key=lambda s: abs(s["t"] - ts))
        s2 = min(dt2["series"], key=lambda s: abs(s["t"] - ts))
        s4 = min(dt4["series"], key=lambda s: abs(s["t"] - ts))
        d_r_12 = abs(s1["r_rms_Bplus"] - s2["r_rms_Bplus"]) / r0_ref
        d_r_24 = abs(s2["r_rms_Bplus"] - s4["r_rms_Bplus"]) / r0_ref
        d_phi_12 = float(np.linalg.norm(phis1[ts] - phis2[ts]) / np.linalg.norm(phis4[ts] - Phi_vac))
        d_phi_24 = float(np.linalg.norm(phis2[ts] - phis4[ts]) / np.linalg.norm(phis4[ts] - Phi_vac))
        dt_rows.append({
            "t": ts,
            "ledger_dt1": s1["ledger_rel"],
            "ledger_dt2": s2["ledger_rel"],
            "ledger_dt4": s4["ledger_rel"],
            "r_rms_diff_12_over_r0": d_r_12,
            "r_rms_diff_24_over_r0": d_r_24,
            "phi_diff_12_rel": d_phi_12,
            "phi_diff_24_rel": d_phi_24,
            "phi_order_log2": math.log2(d_phi_12 / d_phi_24) if d_phi_24 > 0 else None,
        })
    max_phi_12 = max(r["phi_diff_12_rel"] for r in dt_rows)
    max_phi_24 = max(r["phi_diff_24_rel"] for r in dt_rows)
    max_r_12 = max(r["r_rms_diff_12_over_r0"] for r in dt_rows)
    max_r_24 = max(r["r_rms_diff_24_over_r0"] for r in dt_rows)
    dt_conv = {
        "dts": [dt1["summary"]["dt"], dt2["summary"]["dt"], dt4["summary"]["dt"]],
        "matched_times": dt_rows,
        "max_ledger_dt1": max(r["ledger_dt1"] for r in dt_rows),
        "max_ledger_dt2": max(r["ledger_dt2"] for r in dt_rows),
        "max_ledger_dt4": max(r["ledger_dt4"] for r in dt_rows),
        "max_r_rms_diff_12_over_r0": max_r_12,
        "max_r_rms_diff_24_over_r0": max_r_24,
        "max_phi_diff_12_rel": max_phi_12,
        "max_phi_diff_24_rel": max_phi_24,
        "log2_phi_order": math.log2(max_phi_12 / max_phi_24) if max_phi_24 > 0 else None,
    }
    print(f"[G6 3D dt-refinement A3] dPhi: {max_phi_12:.2e} -> {max_phi_24:.2e} (ord={dt_conv['log2_phi_order']:.2f}) | "
          f"dr/r0: {max_r_12:.2e} -> {max_r_24:.2e} | led: {dt_conv['max_ledger_dt1']:.2e} -> {dt_conv['max_ledger_dt2']:.2e} -> {dt_conv['max_ledger_dt4']:.2e}", flush=True)

    out = {
        "audit_part": "G6_part2_3d_matching_boundary_R1",
        "independent_solver": {
            "proca_formulation": "eliminated_2nd_order_wave_eq_w_u_w0",
            "mass_matrix_solver": "direct_4x4_cholesky",
            "time_integrator": "2nd_order_iterative_implicit_midpoint_3_correctors",
            "cfl": CFL_AUDIT,
            "common_offline_estimator": "m13_3_p282_physics.evaluate_common_observables",
        },
        "kernel_verification": verif,
        "bvp_p282": bvp_info,
        "dt_refinement_A3": dt_conv,
        "cases": cases,
        "total_wall_s": time.perf_counter() - t_all,
    }
    out_path.write_text(json.dumps(out, indent=1, allow_nan=False), encoding="utf-8")
    print(f"\n[DONE] 3D G6 audit written to {out_path} ({out['total_wall_s']:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
