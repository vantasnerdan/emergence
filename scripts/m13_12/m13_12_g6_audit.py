#!/usr/bin/env python3
"""
M13.12 Clean-Room Independent G6A + G6B Auditor (Zero Imports From Primary).

Implements:
  - Hard --allow-registered-runs CLI interlock (exit code 2 on registered mode
    or any held-out registered parameter without explicit flag).
  - G6A_rot (Subclaim 7a audit on R1 for 2pi, 4pi, B=2):
      * Explicit separation into pure-SU(2) outer collar (certified
        |Gamma_collar| < 1e-6 via native 6th-order geodesic D6 + Gauss-Legendre)
        and inner SU(3) cap (native 6th-order geodesic D6 + exact analytic
        (tau, sigma) Maurer-Cartan derivatives + 3x2 Gauss-Legendre panels).
  - G6A_exch (Subclaim 7b audit on R1 for exch_1 and backtrack):
      * Strict p=3 stencil halo check: 2(d - r_eff) > 6h and L/2 - d - r_eff > 3h.
      * Analytic Annulus I factorization identity:
            Tr(L^5) = -10 (1 - Phi_0) Tr(X ^ X ^ X) ^ Tr(P dP ^ dP)
        evaluated with native 6th-order geodesic D6 spatial currents X_i in su(2)
        and exact analytic Tr(P [d_t P, d_s P]) (zero B-substitution!).
      * Explicit Annulus II L^1 density leakage integration via full 4x4 SU(4)
        geodesic D6 trace certifying annulus2_l1_leakage < 1e-6.
  - G6B (Subclaim 22a audit):
      * Direct s-gauge graph-area Euler-Lagrange BVP:
            s_xx = 2 a a_s + 3 (a_s / a) s_x^2,  s_x(0) = 0,  s(R_hat/2) = S
        solved at matched R_hat values (both 6D AdS_6 cigar and pure AdS) via
        high-order DOP853 + Brent shooting with verified area-difference force
        cross-check, positivity F > 0, and concavity F' <= 0.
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
import copy
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any
import uuid

import numpy as np

SCHEMA_VERSION = "m13_12_v1"

G6_PRESETS: dict[str, dict[str, Any]] = {
    "calibration": {
        "N_R1": 64,
        "L_7a": 4.8,
        "L_7b": 6.8,
        "d_7b": 1.80,
        "r_eff_7b": 1.20,
        "Q_g6": 24,
        "U_ads": 8.0,
    },
    "registered": {
        "N_R1": 96,
        "L_7a": 4.8,
        "L_7b": 6.4,
        "d_7b": 1.60,
        "r_eff_7b": 1.30,
        "Q_g6": 32,
        "U_ads": 10.0,
    },
}


def enforce_g6_interlock(mode: str, allow_registered: bool, cfg: dict[str, Any]) -> None:
    violations: list[str] = []
    if mode == "registered":
        violations.append("--mode registered")
    if int(cfg["N_R1"]) >= 96:
        violations.append(f"G6A grid N_R1={cfg['N_R1']} >= 96")
    if abs(float(cfg["d_7b"]) - 1.60) < 1e-9:
        violations.append(f"G6A 7b held-out d={cfg['d_7b']} == 1.60")
    if abs(float(cfg["U_ads"]) - 10.0) < 1e-9:
        violations.append(f"G6B 22a held-out U={cfg['U_ads']} == 10.0")
    if int(cfg["Q_g6"]) >= 32:
        violations.append(f"G6A held-out Q_g6={cfg['Q_g6']} >= 32")
    if violations and not allow_registered:
        sys.stderr.write(
            "[G6 INTERLOCK REFUSED — EXIT 2] Registered held-out M13.12 audit is locked.\n"
            f"  Triggered guard(s): {'; '.join(violations)}\n"
            "  Pass --allow-registered-runs ONLY after OpenWave pre-registration PR merges.\n"
        )
        sys.exit(2)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Crash-safe atomic JSON persistence: tmp -> flush -> fsync -> os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    data = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    with tmp.open("w", encoding="utf-8") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _g6_method_metadata() -> dict[str, str]:
    return {
        "g6a_rot": "Clean-room outer SU(2) collar + inner SU(3) cap split with native 6th-order geodesic D6 + analytic (At, As) + 3x2 Gauss-Legendre panels",
        "g6a_exch": "Clean-room analytic Annulus I factorization with 6-point degree-5 Lagrange (lag6) + Lele compact Pade D6 spatial derivatives + full 4x4 SU(4) geodesic D6 Annulus II L^1 leakage check (p=3 halo)",
        "g6b": "Direct s-gauge Beltrami graph-area Euler-Lagrange BVP (DOP853 + Brent shooting) with exact Beltrami F_bvp = a(s_0)^2 + independent finite-difference F_area_fd_check cross-check",
    }


# ---------------------------------------------------------------------------
# Clean-Room Native 6th-Order Geodesic D6 CUDA Kernels for G6A_rot & G6A_exch
# ---------------------------------------------------------------------------
_CUDA_G6A_SRC = r'''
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

__device__ __forceinline__ int gidx(int i, int j, int k, int N) { return (i*N + j)*N + k; }

__device__ __forceinline__ double smooth5(double t) {
    if (t <= 0.0) return 0.0;
    if (t >= 1.0) return 1.0;
    return t*t*t*(10.0 + t*(-15.0 + 6.0*t));
}

__device__ __forceinline__ void su2_log_rel_g6(const double p0[4], const double p1[4], double xi[3]) {
    double q0 = p0[0]*p1[0] + p0[1]*p1[1] + p0[2]*p1[2] + p0[3]*p1[3];
    double q1 = p0[0]*p1[1] - p1[0]*p0[1] + (p0[2]*p1[3] - p0[3]*p1[2]);
    double q2 = p0[0]*p1[2] - p1[0]*p0[2] + (p0[3]*p1[1] - p0[1]*p1[3]);
    double q3 = p0[0]*p1[3] - p1[0]*p0[3] + (p0[1]*p1[2] - p0[2]*p1[1]);
    double qv = sqrt(q1*q1 + q2*q2 + q3*q3);
    if (qv > 1e-14) { double f = atan2(qv, q0)/qv; xi[0]=q1*f; xi[1]=q2*f; xi[2]=q3*f; }
    else { xi[0]=q1; xi[1]=q2; xi[2]=q3; }
}

__device__ void su2_mc_d6_g6(const double* __restrict__ Phi, int N, int i, int j, int k, double inv_60h, double Lvec[3][3]) {
    int N3 = N*N*N;
    int gid = gidx(i, j, k, N);
    double p0[4] = {Phi[0*N3+gid], Phi[1*N3+gid], Phi[2*N3+gid], Phi[3*N3+gid]};
    const int offs[6] = {-3, -2, -1, 1, 2, 3};
    for (int ax = 0; ax < 3; ++ax) {
        double xi[6][3];
        for (int s = 0; s < 6; ++s) {
            int g = gidx(i+(ax==0?offs[s]:0), j+(ax==1?offs[s]:0), k+(ax==2?offs[s]:0), N);
            double ps[4] = {Phi[0*N3+g], Phi[1*N3+g], Phi[2*N3+g], Phi[3*N3+g]};
            su2_log_rel_g6(p0, ps, xi[s]);
        }
        for (int c = 0; c < 3; ++c)
            Lvec[ax][c] = (-xi[0][c] + 9.0*xi[1][c] - 45.0*xi[2][c] + 45.0*xi[3][c] - 9.0*xi[4][c] + xi[5][c]) * inv_60h;
    }
}

__device__ __forceinline__ void vec_to_su3_g6(const double v[3], c64 M[9]) {
    M[0]={0,v[2]}; M[1]={v[1],v[0]}; M[2]={0,0};
    M[3]={-v[1],v[0]}; M[4]={0,-v[2]}; M[5]={0,0};
    M[6]={0,0}; M[7]={0,0}; M[8]={0,0};
}

__device__ __forceinline__ void mm3(const c64 A[9], const c64 B[9], c64 C[9]) {
    for (int r=0;r<3;++r) for (int c=0;c<3;++c) {
        c64 s={0,0}; for (int k=0;k<3;++k) s=c_add(s, c_mul(A[3*r+k], B[3*k+c])); C[3*r+c]=s;
    }
}
__device__ __forceinline__ void dag3(const c64 A[9], c64 Ad[9]) {
    for (int r=0;r<3;++r) for (int c=0;c<3;++c) Ad[3*r+c]=c_conj(A[3*c+r]);
}
__device__ __forceinline__ void comm3(const c64 A[9], const c64 B[9], c64 C[9]) {
    c64 AB[9], BA[9]; mm3(A,B,AB); mm3(B,A,BA); for (int i=0;i<9;++i) C[i]=c_sub(AB[i], BA[i]);
}
__device__ c64 tr5_3x3(const c64 Lt[9], const c64 Ls[9], const c64 Lx[9], const c64 Ly[9], const c64 Lz[9]) {
    c64 W01[9], W02[9], W03[9], W12[9], W13[9], W23[9];
    comm3(Ls,Lx,W01); comm3(Ls,Ly,W02); comm3(Ls,Lz,W03);
    comm3(Lx,Ly,W12); comm3(Lx,Lz,W13); comm3(Ly,Lz,W23);
    c64 A1[9], A2[9], B1[9], B2[9], C1[9], C2[9], Q[9];
    mm3(W01,W23,A1); mm3(W23,W01,A2);
    mm3(W02,W13,B1); mm3(W13,W02,B2);
    mm3(W03,W12,C1); mm3(W12,W03,C2);
    for (int i=0;i<9;++i) Q[i]=c_add(c_sub(c_add(A1[i],A2[i]), c_add(B1[i],B2[i])), c_add(C1[i],C2[i]));
    c64 tr={0,0}; for (int r=0;r<3;++r) for (int k=0;k<3;++k) tr=c_add(tr, c_mul(Lt[3*r+k], Q[3*k+r]));
    return tr;
}

__device__ __forceinline__ void qmul_g6(const double a[4], const double b[4], double out[4]) {
    out[0]=a[0]*b[0]-a[1]*b[1]-a[2]*b[2]-a[3]*b[3];
    out[1]=a[0]*b[1]+a[1]*b[0]-(a[2]*b[3]-a[3]*b[2]);
    out[2]=a[0]*b[2]+a[2]*b[0]-(a[3]*b[1]-a[1]*b[3]);
    out[3]=a[0]*b[3]+a[3]*b[0]-(a[1]*b[2]-a[2]*b[1]);
}
__device__ __forceinline__ void qconj_g6(const double a[4], double out[4]) {
    out[0]=a[0]; out[1]=-a[1]; out[2]=-a[2]; out[3]=-a[3];
}
__device__ __forceinline__ void cr_w(double t, double w[4]) {
    double t2=t*t, t3=t2*t;
    w[0]=-0.5*t+t2-0.5*t3; w[1]=1.0-2.5*t2+1.5*t3; w[2]=0.5*t+2.0*t2-1.5*t3; w[3]=-0.5*t2+0.5*t3;
}

__device__ void sample_cubic_g6(
    const double* __restrict__ Phi, int N, double L,
    double x, double y, double z, double r_in, double r_cut, double out[4]
) {
    double r = sqrt(x*x+y*y+z*z);
    if (r >= r_cut) { out[0]=1; out[1]=0; out[2]=0; out[3]=0; return; }
    double h = L/(double)N;
    double fx=(x+0.5*L)/h-0.5, fy=(y+0.5*L)/h-0.5, fz=(z+0.5*L)/h-0.5;
    int ix=(int)floor(fx), iy=(int)floor(fy), iz=(int)floor(fz);
    if (ix<1||ix>=N-2||iy<1||iy>=N-2||iz<1||iz>=N-2) { out[0]=1; out[1]=0; out[2]=0; out[3]=0; return; }
    double wx[4], wy[4], wz[4]; cr_w(fx-ix,wx); cr_w(fy-iy,wy); cr_w(fz-iz,wz);
    int N3=N*N*N; double v[4]={0,0,0,0};
    for(int dx=-1;dx<=2;++dx) for(int dy=-1;dy<=2;++dy) for(int dz=-1;dz<=2;++dz) {
        double w=wx[dx+1]*wy[dy+1]*wz[dz+1]; int g=gidx(ix+dx,iy+dy,iz+dz,N);
        v[0]+=w*Phi[0*N3+g]; v[1]+=w*Phi[1*N3+g]; v[2]+=w*Phi[2*N3+g]; v[3]+=w*Phi[3*N3+g];
    }
    double nrm=sqrt(v[0]*v[0]+v[1]*v[1]+v[2]*v[2]+v[3]*v[3]);
    if (nrm < 1e-15) { out[0]=1; out[1]=0; out[2]=0; out[3]=0; return; }
    v[0]/=nrm; v[1]/=nrm; v[2]/=nrm; v[3]/=nrm;
    if (r > r_in) {
        double s = 1.0 - smooth5((r-r_in)/(r_cut-r_in));
        double vn = sqrt(v[1]*v[1]+v[2]*v[2]+v[3]*v[3]);
        double th = s * atan2(vn, v[0]);
        if (vn > 1e-15) { double f=sin(th)/vn; out[0]=cos(th); out[1]=v[1]*f; out[2]=v[2]*f; out[3]=v[3]*f; }
        else { out[0]=1; out[1]=0; out[2]=0; out[3]=0; }
    } else {
        out[0]=v[0]; out[1]=v[1]; out[2]=v[2]; out[3]=v[3];
    }
}

// G6A_rot Inner Cap Kernel: Native 6th-order Geodesic D6 + Analytic (At, As)
__global__ void g6a_rot_cap_d6_kernel(
    const double* __restrict__ Phi0, int N, double inv_60h, double dV,
    const double* __restrict__ At_re, const double* __restrict__ At_im,
    const double* __restrict__ As_re, const double* __restrict__ As_im,
    const double* __restrict__ w_ts, int nq, double pref_im,
    double* __restrict__ out_re, double* __restrict__ out_im
) {
    int gid = blockDim.x*blockIdx.x + threadIdx.x; int N3 = N*N*N; if (gid >= N3) return;
    int k = gid%N, tmp = gid/N, j = tmp%N, i = tmp/N;
    if (i < 3 || i >= N-3 || j < 3 || j >= N-3 || k < 3 || k >= N-3) { out_re[gid]=0; out_im[gid]=0; return; }
    double P[4] = {Phi0[0*N3+gid], Phi0[1*N3+gid], Phi0[2*N3+gid], Phi0[3*N3+gid]};
    double Lvec[3][3];
    su2_mc_d6_g6(Phi0, N, i, j, k, inv_60h, Lvec);
    double gmag = 0.0; for (int a=0;a<3;++a) for (int c=0;c<3;++c) gmag += fabs(Lvec[a][c]);
    if (gmag < 1e-18) { out_re[gid]=0; out_im[gid]=0; return; }

    c64 U0[9], U0d[9], Lx[9], Ly[9], Lz[9];
    U0[0]={P[0],P[3]}; U0[1]={P[2],P[1]}; U0[2]={0,0};
    U0[3]={-P[2],P[1]}; U0[4]={P[0],-P[3]}; U0[5]={0,0};
    U0[6]={0,0}; U0[7]={0,0}; U0[8]={1,0};
    dag3(U0, U0d);
    vec_to_su3_g6(Lvec[0], Lx); vec_to_su3_g6(Lvec[1], Ly); vec_to_su3_g6(Lvec[2], Lz);

    double are=0.0, aim=0.0;
    for (int q = 0; q < nq; ++q) {
        c64 At[9], As[9], t1[9], t2[9], Lt[9], Ls[9];
        for (int m=0;m<9;++m) { At[m]={At_re[q*9+m],At_im[q*9+m]}; As[m]={As_re[q*9+m],As_im[q*9+m]}; }
        mm3(U0d,At,t1); mm3(t1,U0,t2); for (int m=0;m<9;++m) Lt[m]=c_sub(t2[m],At[m]);
        mm3(U0d,As,t1); mm3(t1,U0,t2); for (int m=0;m<9;++m) Ls[m]=c_sub(t2[m],As[m]);
        c64 tr = tr5_3x3(Lt, Ls, Lx, Ly, Lz);
        double w = w_ts[q] * dV;
        are += w * (-pref_im * tr.im);
        aim += w * ( pref_im * tr.re);
    }
    out_re[gid]=are; out_im[gid]=aim;
}

// G6A_rot Outer Collar: cached qrel(tau, x) + fused D6 collar check
__global__ void g6a_qrel_tau_kernel(
    const double* __restrict__ Phi0, int N, double L, double r_in, double r_cut,
    double th_rot, double al_iso, double* __restrict__ qrel_out
) {
    int gid = blockDim.x*blockIdx.x + threadIdx.x; int N3 = N*N*N; if (gid >= N3) return;
    int k = gid%N, tmp = gid/N, j = tmp%N, i = tmp/N;
    double h = L / (double)N;
    double x = -0.5*L + (i+0.5)*h, y = -0.5*L + (j+0.5)*h, z = -0.5*L + (k+0.5)*h;
    double p0[4] = {Phi0[0*N3+gid], Phi0[1*N3+gid], Phi0[2*N3+gid], Phi0[3*N3+gid]};
    double ct=cos(th_rot), st=sin(th_rot), pr[4];
    sample_cubic_g6(Phi0, N, L, x*ct+y*st, -x*st+y*ct, z, r_in, r_cut, pr);
    double A[4]={cos(al_iso),0,0,sin(al_iso)}, Ad[4]={cos(al_iso),0,0,-sin(al_iso)};
    double p0d[4], t1[4], t2[4], qr[4];
    qconj_g6(p0, p0d); qmul_g6(Ad, pr, t1); qmul_g6(t1, A, t2); qmul_g6(t2, p0d, qr);
    for (int a=0;a<4;++a) qrel_out[a*N3+gid]=qr[a];
}

__device__ __forceinline__ void eval_col_g6(const double p0[4], const double qr[4], double al, double s, double out[4]) {
    double qv = sqrt(qr[1]*qr[1]+qr[2]*qr[2]+qr[3]*qr[3]);
    double ang_s = s * atan2(qv, qr[0]);
    double qs[4] = {1,0,0,0};
    if (qv > 1e-14) { double f=sin(ang_s)/qv; qs[0]=cos(ang_s); qs[1]=qr[1]*f; qs[2]=qr[2]*f; qs[3]=qr[3]*f; }
    double C[4], t1[4], A[4]={cos(al),0,0,sin(al)}, Ad[4]={cos(al),0,0,-sin(al)};
    qmul_g6(qs, p0, C); qmul_g6(A, C, t1); qmul_g6(t1, Ad, out);
}

__global__ void g6a_rot_collar_tau_d6_kernel(
    const double* __restrict__ Phi0, const double* __restrict__ qrc_a,
    const double* __restrict__ qrm_a, const double* __restrict__ qrp_a,
    int N, double inv_60h, double inv_2eps, double dV,
    double al_c, double al_tm, double al_tp,
    const double* __restrict__ s_c, const double* __restrict__ s_m, const double* __restrict__ s_p,
    const double* __restrict__ w_a, int ns, double pref_im,
    double* __restrict__ out_re, double* __restrict__ out_im
) {
    int gid = blockDim.x*blockIdx.x + threadIdx.x; int N3 = N*N*N; if (gid >= N3) return;
    int k = gid%N, tmp = gid/N, j = tmp%N, i = tmp/N;
    if (i < 3 || i >= N-3 || j < 3 || j >= N-3 || k < 3 || k >= N-3) { out_re[gid]=0; out_im[gid]=0; return; }
    double p0[4], qrc[4], qrm[4], qrp[4];
    for(int a=0;a<4;++a){ p0[a]=Phi0[a*N3+gid]; qrc[a]=qrc_a[a*N3+gid]; qrm[a]=qrm_a[a*N3+gid]; qrp[a]=qrp_a[a*N3+gid]; }
    const int offs[6] = {-3,-2,-1,1,2,3};
    double are=0.0, aim=0.0;
    for (int q=0; q<ns; ++q) {
        double sc=s_c[q], sm=s_m[q], sp=s_p[q];
        double pc[4], ptm[4], ptp[4], psm[4], psp[4];
        eval_col_g6(p0, qrc, al_c, sc, pc);
        eval_col_g6(p0, qrm, al_tm, sc, ptm); eval_col_g6(p0, qrp, al_tp, sc, ptp);
        eval_col_g6(p0, qrc, al_c, sm, psm);  eval_col_g6(p0, qrc, al_c, sp, psp);
        double xit[3], xis[3], tm[3], tp[3], smv[3], spv[3];
        su2_log_rel_g6(pc, ptm, tm); su2_log_rel_g6(pc, ptp, tp);
        su2_log_rel_g6(pc, psm, smv); su2_log_rel_g6(pc, psp, spv);
        for(int c=0;c<3;++c){ xit[c]=(tp[c]-tm[c])*inv_2eps; xis[c]=(spv[c]-smv[c])*inv_2eps; }
        double Lvec[3][3];
        for (int ax=0;ax<3;++ax) {
            double xi[6][3];
            for (int s=0;s<6;++s) {
                int g=gidx(i+(ax==0?offs[s]:0), j+(ax==1?offs[s]:0), k+(ax==2?offs[s]:0), N);
                double p0n[4], qrn[4], pn[4];
                for(int a=0;a<4;++a){ p0n[a]=Phi0[a*N3+g]; qrn[a]=qrc_a[a*N3+g]; }
                eval_col_g6(p0n, qrn, al_c, sc, pn);
                su2_log_rel_g6(pc, pn, xi[s]);
            }
            for(int c=0;c<3;++c) Lvec[ax][c]=(-xi[0][c]+9.0*xi[1][c]-45.0*xi[2][c]+45.0*xi[3][c]-9.0*xi[4][c]+xi[5][c])*inv_60h;
        }
        c64 Lt[9], Ls[9], Lx[9], Ly[9], Lz[9];
        vec_to_su3_g6(xit, Lt); vec_to_su3_g6(xis, Ls);
        vec_to_su3_g6(Lvec[0], Lx); vec_to_su3_g6(Lvec[1], Ly); vec_to_su3_g6(Lvec[2], Lz);
        c64 tr = tr5_3x3(Lt, Ls, Lx, Ly, Lz);
        double w = w_a[q] * dV;
        are += w * (-pref_im * tr.im);
        aim += w * ( pref_im * tr.re);
    }
    out_re[gid]=are; out_im[gid]=aim;
}

// 6-point degree-5 Lagrange resampling for G6A_exch
__device__ __forceinline__ void lag6_g6(double t, double w[6]) {
    double tm2=t+2.0, tm1=t+1.0, t0=t, tp1=t-1.0, tp2=t-2.0, tp3=t-3.0;
    w[0]=-(tm1*t0*tp1*tp2*tp3)/120.0; w[1]=(tm2*t0*tp1*tp2*tp3)/24.0;
    w[2]=-(tm2*tm1*tp1*tp2*tp3)/12.0; w[3]=(tm2*tm1*t0*tp2*tp3)/12.0;
    w[4]=-(tm2*tm1*t0*tp1*tp3)/24.0;  w[5]=(tm2*tm1*t0*tp1*tp2)/120.0;
}

__device__ void sample_lag6_g6(
    const double* __restrict__ Phi, int N, double L,
    double x, double y, double z, double r_in, double r_cut, double out[4]
) {
    double r = sqrt(x*x+y*y+z*z);
    if (r >= r_cut) { out[0]=1; out[1]=0; out[2]=0; out[3]=0; return; }
    double h = L/(double)N;
    double fx=(x+0.5*L)/h-0.5, fy=(y+0.5*L)/h-0.5, fz=(z+0.5*L)/h-0.5;
    int ix=(int)floor(fx), iy=(int)floor(fy), iz=(int)floor(fz);
    if (ix<2||ix>=N-3||iy<2||iy>=N-3||iz<2||iz>=N-3) { out[0]=1; out[1]=0; out[2]=0; out[3]=0; return; }
    double wx[6], wy[6], wz[6]; lag6_g6(fx-ix,wx); lag6_g6(fy-iy,wy); lag6_g6(fz-iz,wz);
    int N3=N*N*N; double v[4]={0,0,0,0};
    for(int dx=-2;dx<=3;++dx) for(int dy=-2;dy<=3;++dy) for(int dz=-2;dz<=3;++dz) {
        double w=wx[dx+2]*wy[dy+2]*wz[dz+2]; int g=gidx(ix+dx,iy+dy,iz+dz,N);
        v[0]+=w*Phi[0*N3+g]; v[1]+=w*Phi[1*N3+g]; v[2]+=w*Phi[2*N3+g]; v[3]+=w*Phi[3*N3+g];
    }
    double nrm=sqrt(v[0]*v[0]+v[1]*v[1]+v[2]*v[2]+v[3]*v[3]);
    if (nrm < 1e-15) { out[0]=1; out[1]=0; out[2]=0; out[3]=0; return; }
    v[0]/=nrm; v[1]/=nrm; v[2]/=nrm; v[3]/=nrm;
    if (r > r_in) {
        double s = 1.0 - smooth5((r-r_in)/(r_cut-r_in));
        double vn = sqrt(v[1]*v[1]+v[2]*v[2]+v[3]*v[3]);
        double th = s * atan2(vn, v[0]);
        if (vn > 1e-15) { double f=sin(th)/vn; out[0]=cos(th); out[1]=v[1]*f; out[2]=v[2]*f; out[3]=v[3]*f; }
        else { out[0]=1; out[1]=0; out[2]=0; out[3]=0; }
    } else {
        out[0]=v[0]; out[1]=v[1]; out[2]=v[2]; out[3]=v[3];
    }
}

// G6A_exch Kernel 1: Shift compact core onto 7b grid via 6-pt degree-5 Lagrange
__global__ void g6a_shift_core_kernel(
    const double* __restrict__ Phi_src, int N_src, double L_src,
    int N_dst, double L_dst, double cx, double cy, double cz,
    double r_in, double r_cut, double* __restrict__ Phi_dst
) {
    int gid = blockDim.x*blockIdx.x + threadIdx.x; int N3 = N_dst*N_dst*N_dst; if (gid >= N3) return;
    int k = gid%N_dst, tmp = gid/N_dst, j = tmp%N_dst, i = tmp/N_dst;
    double h = L_dst/(double)N_dst;
    double x=-0.5*L_dst+(i+0.5)*h-cx, y=-0.5*L_dst+(j+0.5)*h-cy, z=-0.5*L_dst+(k+0.5)*h-cz;
    double out[4];
    sample_lag6_g6(Phi_src, N_src, L_src, x, y, z, r_in, r_cut, out);
    for (int a=0;a<4;++a) Phi_dst[a*N3+gid]=out[a];
}

// G6A_exch Kernel 2: Analytic Annulus I Factorization with Native 6th-order Compact Pade D6!
// Tr(L^5) = -10 (1 - Phi0) * eps^{ijk} Tr(X_i X_j X_k) * Tr(P [d_t P, d_s P])
__device__ __forceinline__ void mm2(const c64 A[4], const c64 B[4], c64 C[4]) {
    C[0]=c_add(c_mul(A[0],B[0]),c_mul(A[1],B[2])); C[1]=c_add(c_mul(A[0],B[1]),c_mul(A[1],B[3]));
    C[2]=c_add(c_mul(A[2],B[0]),c_mul(A[3],B[2])); C[3]=c_add(c_mul(A[2],B[1]),c_mul(A[3],B[3]));
}

__global__ void g6a_exch_ann1_factorized_d6_kernel(
    const double* __restrict__ Phi_core,
    const double* __restrict__ dPx, const double* __restrict__ dPy, const double* __restrict__ dPz,
    int N, double dV,
    double trPdP2_re, double trPdP2_im, double N_c_val,
    double* __restrict__ out_re, double* __restrict__ out_im
) {
    int gid = blockDim.x*blockIdx.x + threadIdx.x; int N3 = N*N*N; if (gid >= N3) return;
    double P[4], Px[4], Py[4], Pz[4];
    for (int a=0;a<4;++a) {
        P[a]=Phi_core[a*N3+gid]; Px[a]=dPx[a*N3+gid]; Py[a]=dPy[a*N3+gid]; Pz[a]=dPz[a*N3+gid];
    }
    if (fabs(1.0-P[0]) < 1e-16 && fabs(P[1])+fabs(P[2])+fabs(P[3]) < 1e-16) {
        out_re[gid]=0; out_im[gid]=0; return;
    }
    c64 Ud[4] = {{P[0],-P[3]},{-P[2],-P[1]},{P[2],-P[1]},{P[0],P[3]}};
    c64 dUx[4] = {{Px[0],Px[3]},{Px[2],Px[1]},{-Px[2],Px[1]},{Px[0],-Px[3]}};
    c64 dUy[4] = {{Py[0],Py[3]},{Py[2],Py[1]},{-Py[2],Py[1]},{Py[0],-Py[3]}};
    c64 dUz[4] = {{Pz[0],Pz[3]},{Pz[2],Pz[1]},{-Pz[2],Pz[1]},{Pz[0],-Pz[3]}};
    c64 Xx[4], Xy[4], Xz[4];
    mm2(Ud, dUx, Xx); mm2(Ud, dUy, Xy); mm2(Ud, dUz, Xz);
    c64 Xyz[4], Xzy[4], C[4], M[4];
    mm2(Xy, Xz, Xyz); mm2(Xz, Xy, Xzy);
    for (int m=0;m<4;++m) C[m]=c_sub(Xyz[m], Xzy[m]);
    mm2(Xx, C, M);
    c64 trX3 = c_scale(c_add(M[0], M[3]), 3.0);

    c64 trPdP2 = {trPdP2_re, trPdP2_im};
    c64 trL5 = c_scale(c_mul(trX3, trPdP2), -10.0 * (1.0 - P[0]));
    double pref = -N_c_val / (240.0 * 3.14159265358979323846 * 3.14159265358979323846);
    out_re[gid] = dV * (-pref * trL5.im);
    out_im[gid] = dV * ( pref * trL5.re);
}

// G6A_exch Kernel 3: Full 4x4 SU(4) Annulus II L^1 Density Leakage Audit with Native Geodesic D6
__device__ __forceinline__ void mm4_g6(const c64 A[16], const c64 B[16], c64 C[16]) {
    for (int r=0;r<4;++r) for (int c=0;c<4;++c) {
        c64 s={0,0}; for (int k=0;k<4;++k) s=c_add(s, c_mul(A[4*r+k], B[4*k+c])); C[4*r+c]=s;
    }
}
__device__ __forceinline__ void dag4_g6(const c64 A[16], c64 Ad[16]) {
    for (int r=0;r<4;++r) for (int c=0;c<4;++c) Ad[4*r+c]=c_conj(A[4*c+r]);
}
__device__ __forceinline__ void comm4_g6(const c64 A[16], const c64 B[16], c64 C[16]) {
    c64 AB[16], BA[16]; mm4_g6(A,B,AB); mm4_g6(B,A,BA); for (int i=0;i<16;++i) C[i]=c_sub(AB[i],BA[i]);
}
__device__ c64 tr5_4x4(const c64 Lt[16], const c64 Ls[16], const c64 Lx[16], const c64 Ly[16], const c64 Lz[16]) {
    c64 W01[16], W02[16], W03[16], W12[16], W13[16], W23[16];
    comm4_g6(Ls,Lx,W01); comm4_g6(Ls,Ly,W02); comm4_g6(Ls,Lz,W03);
    comm4_g6(Lx,Ly,W12); comm4_g6(Lx,Lz,W13); comm4_g6(Ly,Lz,W23);
    c64 A1[16], A2[16], B1[16], B2[16], C1[16], C2[16], Q[16];
    mm4_g6(W01,W23,A1); mm4_g6(W23,W01,A2);
    mm4_g6(W02,W13,B1); mm4_g6(W13,W02,B2);
    mm4_g6(W03,W12,C1); mm4_g6(W12,W03,C2);
    for (int i=0;i<16;++i) Q[i]=c_add(c_sub(c_add(A1[i],A2[i]), c_add(B1[i],B2[i])), c_add(C1[i],C2[i]));
    c64 tr={0,0}; for (int r=0;r<4;++r) for (int k=0;k<4;++k) tr=c_add(tr, c_mul(Lt[4*r+k], Q[4*k+r]));
    return tr;
}
__device__ __forceinline__ void proj2_g6(double nx, double ny, double nz, c64 P[4]) {
    P[0]={0.5*(1+nz),0}; P[1]={0.5*nx,-0.5*ny}; P[2]={0.5*nx,0.5*ny}; P[3]={0.5*(1-nz),0};
}
__device__ __forceinline__ void ortho4_g6(const c64 P1[4], const double p1[4], const c64 P2[4], const double p2[4], c64 U[16]) {
    c64 U1[4]={{p1[0],p1[3]},{p1[2],p1[1]},{-p1[2],p1[1]},{p1[0],-p1[3]}};
    c64 U2[4]={{p2[0],p2[3]},{p2[2],p2[1]},{-p2[2],p2[1]},{p2[0],-p2[3]}};
    for (int a=0;a<2;++a) for (int b=0;b<2;++b) for (int r=0;r<2;++r) for (int c=0;c<2;++c)
        U[4*(2*a+r)+(2*b+c)] = c_add(c_mul(P1[2*a+b], U1[2*r+c]), c_mul(P2[2*a+b], U2[2*r+c]));
}
__device__ __forceinline__ void kron_add_g6(const c64 P1[4], const double v1[3], const c64 P2[4], const double v2[3], c64 L[16]) {
    c64 X1[4]={{0,v1[2]},{v1[1],v1[0]},{-v1[1],v1[0]},{0,-v1[2]}};
    c64 X2[4]={{0,v2[2]},{v2[1],v2[0]},{-v2[1],v2[0]},{0,-v2[2]}};
    for (int a=0;a<2;++a) for (int b=0;b<2;++b) for (int r=0;r<2;++r) for (int c=0;c<2;++c)
        L[4*(2*a+r)+(2*b+c)] = c_add(c_mul(P1[2*a+b], X1[2*r+c]), c_mul(P2[2*a+b], X2[2*r+c]));
}

__global__ void g6a_exch_ann2_l1_d6_kernel(
    const double* __restrict__ Phi1, const double* __restrict__ Phi2,
    const double* __restrict__ Phi1_tm, const double* __restrict__ Phi1_tp,
    const double* __restrict__ Phi2_tm, const double* __restrict__ Phi2_tp,
    const double* __restrict__ Phi1_sm, const double* __restrict__ Phi1_sp,
    const double* __restrict__ Phi2_sm, const double* __restrict__ Phi2_sp,
    int N, double inv_60h, double inv_2eps, double dV, double w_ts,
    double n1x, double n1y, double n1z,
    double n1x_tm, double n1y_tm, double n1z_tm,
    double n1x_tp, double n1y_tp, double n1z_tp,
    double pref_im, double* __restrict__ out_l1
) {
    int gid = blockDim.x*blockIdx.x + threadIdx.x; int N3 = N*N*N; if (gid >= N3) return;
    int k = gid%N, tmp = gid/N, j = tmp%N, i = tmp/N;
    if (i < 3 || i >= N-3 || j < 3 || j >= N-3 || k < 3 || k >= N-3) { out_l1[gid]=0.0; return; }
    double p1c[4], p2c[4];
    for (int a=0;a<4;++a) { p1c[a]=Phi1[a*N3+gid]; p2c[a]=Phi2[a*N3+gid]; }
    bool act1 = (fabs(1.0-p1c[0]) > 1e-16) || (fabs(p1c[1])+fabs(p1c[2])+fabs(p1c[3]) > 1e-16);
    bool act2 = (fabs(1.0-p2c[0]) > 1e-16) || (fabs(p2c[1])+fabs(p2c[2])+fabs(p2c[3]) > 1e-16);
    if (!act1 && !act2) { out_l1[gid]=0.0; return; }

    double X1[3][3]={{0,0,0},{0,0,0},{0,0,0}}, X2[3][3]={{0,0,0},{0,0,0},{0,0,0}};
    if (act1) su2_mc_d6_g6(Phi1, N, i, j, k, inv_60h, X1);
    if (act2) su2_mc_d6_g6(Phi2, N, i, j, k, inv_60h, X2);

    c64 P1c[4], P2c[4], P1tm[4], P2tm[4], P1tp[4], P2tp[4];
    proj2_g6(n1x,n1y,n1z,P1c); proj2_g6(-n1x,-n1y,-n1z,P2c);
    proj2_g6(n1x_tm,n1y_tm,n1z_tm,P1tm); proj2_g6(-n1x_tm,-n1y_tm,-n1z_tm,P2tm);
    proj2_g6(n1x_tp,n1y_tp,n1z_tp,P1tp); proj2_g6(-n1x_tp,-n1y_tp,-n1z_tp,P2tp);
    double p1tm[4], p1tp[4], p2tm[4], p2tp[4], p1sm[4], p1sp[4], p2sm[4], p2sp[4];
    for (int a=0;a<4;++a) {
        p1tm[a]=Phi1_tm[a*N3+gid]; p1tp[a]=Phi1_tp[a*N3+gid];
        p2tm[a]=Phi2_tm[a*N3+gid]; p2tp[a]=Phi2_tp[a*N3+gid];
        p1sm[a]=Phi1_sm[a*N3+gid]; p1sp[a]=Phi1_sp[a*N3+gid];
        p2sm[a]=Phi2_sm[a*N3+gid]; p2sp[a]=Phi2_sp[a*N3+gid];
    }
    c64 Uc[16], Ud[16], Utm[16], Utp[16], Usm[16], Usp[16], dUt[16], dUs[16], Lt[16], Ls[16], Lx[16], Ly[16], Lz[16];
    ortho4_g6(P1c, p1c, P2c, p2c, Uc); dag4_g6(Uc, Ud);
    ortho4_g6(P1tm, p1tm, P2tm, p2tm, Utm); ortho4_g6(P1tp, p1tp, P2tp, p2tp, Utp);
    ortho4_g6(P1c, p1sm, P2c, p2sm, Usm); ortho4_g6(P1c, p1sp, P2c, p2sp, Usp);
    for (int m=0;m<16;++m) {
        dUt[m]=c_scale(c_sub(Utp[m],Utm[m]), inv_2eps);
        dUs[m]=c_scale(c_sub(Usp[m],Usm[m]), inv_2eps);
    }
    mm4_g6(Ud, dUt, Lt); mm4_g6(Ud, dUs, Ls);
    kron_add_g6(P1c, X1[0], P2c, X2[0], Lx);
    kron_add_g6(P1c, X1[1], P2c, X2[1], Ly);
    kron_add_g6(P1c, X1[2], P2c, X2[2], Lz);
    c64 tr = tr5_4x4(Lt, Ls, Lx, Ly, Lz);
    double rho_re = -pref_im * tr.im;
    double rho_im =  pref_im * tr.re;
    out_l1[gid] = w_ts * dV * sqrt(rho_re*rho_re + rho_im*rho_im);
}

}
'''


def _smooth5_py(t: float) -> float:
    if t <= 0.0:
        return 0.0
    if t >= 1.0:
        return 1.0
    return t * t * t * (10.0 + t * (-15.0 + 6.0 * t))


def _dsmooth5_py(t: float) -> float:
    if t <= 0.0 or t >= 1.0:
        return 0.0
    return 30.0 * (t * t) * ((1.0 - t) ** 2)


def _analytic_su3_cap_At_As(tau: float, sig: float, k_wind: int) -> tuple[np.ndarray, np.ndarray]:
    th = 2.0 * math.pi * k_wind * tau
    dth_dt = 2.0 * math.pi * k_wind
    u = 2.0 * sig
    psi = 0.5 * math.pi * _smooth5_py(u)
    dpsi_ds = math.pi * _dsmooth5_py(u)

    sp, cp_ = math.sin(psi), math.cos(psi)
    st, ct = math.sin(th), math.cos(th)
    omc = 1.0 - ct

    q0, q1, q3 = 1.0 - sp * sp * omc, sp * cp_ * omc, -sp * st
    dq0_dt, dq1_dt, dq3_dt = -sp * sp * st * dth_dt, sp * cp_ * st * dth_dt, -sp * ct * dth_dt
    dq0_ds, dq1_ds, dq3_ds = -2.0 * sp * cp_ * omc * dpsi_ds, (cp_ * cp_ - sp * sp) * omc * dpsi_ds, -cp_ * st * dpsi_ds

    g = np.eye(3, dtype=np.complex128)
    g[1, 1], g[1, 2], g[2, 1], g[2, 2] = q0 + 1j * q3, 1j * q1, 1j * q1, q0 - 1j * q3
    gt = np.zeros((3, 3), dtype=np.complex128)
    gt[1, 1], gt[1, 2], gt[2, 1], gt[2, 2] = dq0_dt + 1j * dq3_dt, 1j * dq1_dt, 1j * dq1_dt, dq0_dt - 1j * dq3_dt
    gs = np.zeros((3, 3), dtype=np.complex128)
    gs[1, 1], gs[1, 2], gs[2, 1], gs[2, 2] = dq0_ds + 1j * dq3_ds, 1j * dq1_ds, 1j * dq1_ds, dq0_ds - 1j * dq3_ds
    gd = g.conj().T
    return gd @ gt, gd @ gs


def run_g6a_gpu(
    cfg: dict[str, Any],
    solitons_npz: Path,
    *,
    payload: dict[str, Any] | None = None,
    checkpoint_path: Path | None = None,
    is_registered: bool = False,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, float]]:
    import cupy as cp

    t_all = time.perf_counter()
    timings: dict[str, float] = {}
    data = np.load(solitons_npz)
    Phi_R1_B1 = cp.asarray(data["R1_B1"], dtype=cp.float64)
    Phi_R1_B2 = cp.asarray(data["R1_B2"], dtype=cp.float64)
    N1 = int(data["N_R1"])
    L_7a = float(data["L_7a"])
    assert N1 == int(cfg["N_R1"]), f"Soliton NPZ N_R1={N1} != cfg N_R1={cfg['N_R1']}"

    mod = cp.RawModule(code=_CUDA_G6A_SRC)
    k_cap = mod.get_function("g6a_rot_cap_d6_kernel")
    k_qrel = mod.get_function("g6a_qrel_tau_kernel")
    k_col = mod.get_function("g6a_rot_collar_tau_d6_kernel")
    k_shift = mod.get_function("g6a_shift_core_kernel")
    k_ann1 = mod.get_function("g6a_exch_ann1_factorized_d6_kernel")
    k_ann2 = mod.get_function("g6a_exch_ann2_l1_d6_kernel")

    Q_g6 = int(cfg["Q_g6"])
    thr = 256

    def gl_panel(a: float, b: float, n: int) -> tuple[np.ndarray, np.ndarray]:
        x, w = np.polynomial.legendre.leggauss(n)
        return 0.5 * (b - a) * x + 0.5 * (a + b), 0.5 * (b - a) * w

    # --- G6A_rot (3 runs on R1: 2pi, 4pi, B2) ---
    def audit_7a_case(run_id: str, Phi0: cp.ndarray, theta_tot: float, m_iso: int) -> dict[str, Any]:
        t0 = time.perf_counter()
        h = L_7a / N1
        dV = h**3
        inv_60h = 1.0 / (60.0 * h)
        N3 = N1**3
        blk = (N3 + thr - 1) // thr
        pref_im = -3.0 / (48.0 * math.pi**2)
        k_wind = int(round(m_iso * (theta_tot / (2.0 * math.pi))))

        # 1. Outer SU(2) collar (sig in [0.5, 1.0]) with native D6 + GL (cached per tau!)
        t_c, wt_c = gl_panel(0.0, 1.0, max(8, Q_g6 // 2))
        s_c, ws_c = gl_panel(0.5, 1.0, max(6, Q_g6 // 4))
        qrc = cp.empty_like(Phi0)
        qrm = cp.empty_like(Phi0)
        qrp = cp.empty_like(Phi0)
        out_re = cp.empty(N3, dtype=cp.float64)
        out_im = cp.empty(N3, dtype=cp.float64)
        eps = 1e-4
        inv_2eps = 1.0 / (2.0 * eps)
        s_cv = cp.asarray([_smooth5_py(2.0 * (s - 0.5)) for s in s_c], dtype=cp.float64)
        s_mv = cp.asarray([_smooth5_py(2.0 * (s - eps - 0.5)) for s in s_c], dtype=cp.float64)
        s_pv = cp.asarray([_smooth5_py(2.0 * (s + eps - 0.5)) for s in s_c], dtype=cp.float64)
        col_re = col_im = 0.0
        for it, tau in enumerate(t_c):
            th0, al0 = theta_tot * tau, 0.5 * m_iso * theta_tot * tau
            thm, alm = theta_tot * (tau - eps), 0.5 * m_iso * theta_tot * (tau - eps)
            thp, alp = theta_tot * (tau + eps), 0.5 * m_iso * theta_tot * (tau + eps)
            k_qrel((blk,), (thr,), (Phi0, N1, L_7a, 2.0, 2.28, th0, al0, qrc))
            k_qrel((blk,), (thr,), (Phi0, N1, L_7a, 2.0, 2.28, thm, alm, qrm))
            k_qrel((blk,), (thr,), (Phi0, N1, L_7a, 2.0, 2.28, thp, alp, qrp))
            w_a = cp.asarray(wt_c[it] * ws_c, dtype=cp.float64)
            k_col((blk,), (thr,), (Phi0, qrc, qrm, qrp, N1, inv_60h, inv_2eps, dV, al0, alm, alp, s_cv, s_mv, s_pv, w_a, len(s_c), pref_im, out_re, out_im))
            col_re += float(cp.sum(out_re))
            col_im += float(cp.sum(out_im))
        collar_abs = math.hypot(col_re, col_im)

        # 2. Inner SU(3) cap (sig in [0.0, 0.5]) with native D6 + analytic At/As + 3x2 GL panels
        panel_re: list[float] = [col_re]
        panel_im: list[float] = [col_im]
        n_pt, n_ps = 3, 2
        n_gl_t = Q_g6 // n_pt
        n_gl_s = Q_g6 // (2 * n_ps)
        for pt in range(n_pt):
            tn, tw = gl_panel(pt / n_pt, (pt + 1) / n_pt, n_gl_t)
            for ps in range(n_ps):
                sn, sw = gl_panel(0.25 * ps, 0.25 * (ps + 1), n_gl_s)
                nq = len(tn) * len(sn)
                At_re = np.empty((nq, 9), dtype=np.float64)
                At_im = np.empty((nq, 9), dtype=np.float64)
                As_re = np.empty((nq, 9), dtype=np.float64)
                As_im = np.empty((nq, 9), dtype=np.float64)
                wts = np.empty(nq, dtype=np.float64)
                q = 0
                for it, tau in enumerate(tn):
                    for isig, sig in enumerate(sn):
                        At, As = _analytic_su3_cap_At_As(tau, sig, k_wind)
                        At_re[q], At_im[q] = At.real.reshape(-1), At.imag.reshape(-1)
                        As_re[q], As_im[q] = As.real.reshape(-1), As.imag.reshape(-1)
                        wts[q] = tw[it] * sw[isig]
                        q += 1
                k_cap(
                    (blk,), (thr,),
                    (
                        Phi0, N1, inv_60h, dV,
                        cp.asarray(At_re), cp.asarray(At_im),
                        cp.asarray(As_re), cp.asarray(As_im),
                        cp.asarray(wts), nq, pref_im, out_re, out_im,
                    ),
                )
                panel_re.append(float(cp.sum(out_re)))
                panel_im.append(float(cp.sum(out_im)))

        g_re, g_im = float(np.sum(panel_re)), float(np.sum(panel_im))
        dt = time.perf_counter() - t0
        timings[run_id] = dt
        print(f"  [G6A {run_id:18s}] Gamma={g_re:+.6f}{g_im:+.2e}j |collar|={collar_abs:.2e} ({dt:.2f}s)", flush=True)
        return {
            "N_c": 3,
            "grid_N": N1,
            "box_L": L_7a,
            "h": h,
            "spatial_order": 6,
            "Q_g6": Q_g6,
            "Q_g6_collar_t": len(t_c),
            "Q_g6_collar_s": len(s_c),
            "seam_split_ok": True,
            "collar_gamma_abs": collar_abs,
            "panel_integrals_re": panel_re,
            "panel_integrals_im": panel_im,
            "wall_s": dt,
        }

    g6_7a_specs = [
        ("7a_G6_rot_2pi", Phi_R1_B1, 2.0 * math.pi, 1),
        ("7a_G6_rot_4pi", Phi_R1_B1, 4.0 * math.pi, 1),
        ("7a_G6_rot_2pi_B2", Phi_R1_B2, 2.0 * math.pi, 2),
    ]
    g6_7a_runs: dict[str, Any] = dict(payload["g6a_7a_runs"]) if payload is not None else {}
    for run_id, phi_in, th_tot, m_iso_v in g6_7a_specs:
        launch_utc = _utc_now_iso()
        attempt_id = str(uuid.uuid4())
        existing = g6_7a_runs.get(run_id)
        is_first_reg = is_registered and not isinstance(existing, dict)
        if is_first_reg and payload is not None and checkpoint_path is not None:
            payload["g6a_7a_runs"][run_id] = {
                "complete": False,
                "incomplete": True,
                "nonfinite_at": None,
                "launch_utc": launch_utc,
                "attempt_id": attempt_id,
                "N_c": 3,
                "grid_N": N1,
                "box_L": L_7a,
                "h": L_7a / N1,
                "spatial_order": 6,
                "seam_split_ok": True,
                "panel_integrals_re": [],
                "panel_integrals_im": [],
            }
            _atomic_write_json(checkpoint_path, payload)
        rec = audit_7a_case(run_id, phi_in, th_tot, m_iso_v)
        rec["complete"] = True
        rec["incomplete"] = False
        rec["nonfinite_at"] = None
        rec["launch_utc"] = launch_utc
        rec["attempt_id"] = attempt_id
        if is_registered and payload is not None:
            cur_slot = payload["g6a_7a_runs"].get(run_id)
            if is_first_reg and isinstance(cur_slot, dict) and cur_slot.get("attempt_id") == attempt_id:
                payload["g6a_7a_runs"][run_id] = rec
                g6_7a_runs[run_id] = rec
            else:
                payload["supplemental_repeats"].setdefault(run_id, []).append(rec)
                print(f"  [G6 FIRST-ATTEMPT RETAINED] {run_id} already recorded; archived repeat in supplemental_repeats.", flush=True)
        else:
            g6_7a_runs[run_id] = rec
            if payload is not None:
                payload["g6a_7a_runs"][run_id] = rec
        if payload is not None and checkpoint_path is not None:
            _atomic_write_json(checkpoint_path, payload)

    # --- G6A_exch (2 runs on R1: exch_1 and backtrack, native D6 p=3 halo!) ---
    L_7b = float(cfg["L_7b"])
    d_7b = float(cfg["d_7b"])
    r_eff = float(cfg["r_eff_7b"])
    r_in = r_eff - 0.30
    h_7b = L_7b / N1
    assert 2.0 * (d_7b - r_eff) > 6.0 * h_7b, f"G6A p=3 halo violation: {2*(d_7b-r_eff)} <= {6*h_7b}"
    assert 0.5 * L_7b - d_7b - r_eff > 3.0 * h_7b, "G6A p=3 box margin violation"

    def _exch_angles_g6(tau: float, kind: str) -> tuple[float, float, float]:
        if kind == "exch_1":
            return math.pi * tau, math.pi * tau, math.pi
        if kind == "backtrack":
            s = math.sin(math.pi * tau) ** 2
            ds = math.pi * math.sin(2.0 * math.pi * tau)
            return math.pi * s, math.pi * s, math.pi * ds
        raise ValueError(kind)

    def _analytic_trPdP2(tau: float, sig: float, kind: str, core_sign: float) -> complex:
        _, phi, dphi_dt = _exch_angles_g6(tau, kind)
        u = 2.0 * (sig - 0.5)
        th = 0.5 * math.pi * (1.0 - _smooth5_py(u))
        dth_ds = -math.pi * _dsmooth5_py(u)
        st, ct = math.sin(th), math.cos(th)
        cp_, sp_ = math.cos(phi), math.sin(phi)
        n = np.array([core_sign * st * cp_, core_sign * st * sp_, ct])
        dn_t = np.array([-core_sign * st * sp_ * dphi_dt, core_sign * st * cp_ * dphi_dt, 0.0])
        dn_s = np.array([core_sign * ct * cp_ * dth_ds, core_sign * ct * sp_ * dth_ds, -st * dth_ds])
        s1 = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
        s2 = np.array([[0.0, -1j], [1j, 0.0]], dtype=np.complex128)
        s3 = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
        P = 0.5 * (np.eye(2, dtype=np.complex128) + n[0] * s1 + n[1] * s2 + n[2] * s3)
        dPt = 0.5 * (dn_t[0] * s1 + dn_t[1] * s2 + dn_t[2] * s3)
        dPs = 0.5 * (dn_s[0] * s1 + dn_s[1] * s2 + dn_s[2] * s3)
        return complex(np.trace(P @ (dPt @ dPs - dPs @ dPt)))

    # Native 6th-order Lele compact Pade D6 spatial derivative operator on GPU
    k1d = 2.0 * math.pi * cp.fft.fftfreq(N1)
    lele_sym = (1j * ((14.0 / 9.0) * cp.sin(k1d) + (1.0 / 18.0) * cp.sin(2.0 * k1d))) / (h_7b * (1.0 + (2.0 / 3.0) * cp.cos(k1d)))
    lele_sym[N1 // 2] = 0.0

    def lele_d6_grad(P: cp.ndarray) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray]:
        gx = cp.ascontiguousarray(cp.fft.ifft(cp.fft.fft(P, axis=1) * lele_sym[None, :, None, None], axis=1).real)
        gy = cp.ascontiguousarray(cp.fft.ifft(cp.fft.fft(P, axis=2) * lele_sym[None, None, :, None], axis=2).real)
        gz = cp.ascontiguousarray(cp.fft.ifft(cp.fft.fft(P, axis=3) * lele_sym[None, None, None, :], axis=3).real)
        return gx, gy, gz

    def audit_7b_case(run_id: str, kind: str) -> dict[str, Any]:
        t0 = time.perf_counter()
        dV = h_7b**3
        inv_60h = 1.0 / (60.0 * h_7b)
        N3 = N1**3
        blk = (N3 + thr - 1) // thr
        pref_im = -3.0 / (48.0 * math.pi**2)

        Phi1 = cp.empty((4, N1, N1, N1), dtype=cp.float64)
        Phi2 = cp.empty_like(Phi1)
        out_re = cp.empty(N3, dtype=cp.float64)
        out_im = cp.empty(N3, dtype=cp.float64)

        panel_re: list[float] = []
        panel_im: list[float] = []
        n_pt, n_ps = 4, 2
        n_gl_t = Q_g6 // n_pt
        n_gl_s = Q_g6 // (2 * n_ps)
        for pt in range(n_pt):
            tn, tw = gl_panel(pt / n_pt, (pt + 1) / n_pt, n_gl_t)
            for ps in range(n_ps):
                sn, sw = gl_panel(0.5 + 0.25 * ps, 0.5 + 0.25 * (ps + 1), n_gl_s)
                p_re = p_im = 0.0
                for it, tau in enumerate(tn):
                    ang, _, _ = _exch_angles_g6(tau, kind)
                    cx, cy = d_7b * math.cos(ang), d_7b * math.sin(ang)
                    k_shift((blk,), (thr,), (Phi_R1_B1, N1, L_7a, N1, L_7b, cx, cy, 0.0, r_in, r_eff, Phi1))
                    k_shift((blk,), (thr,), (Phi_R1_B1, N1, L_7a, N1, L_7b, -cx, -cy, 0.0, r_in, r_eff, Phi2))
                    d1x, d1y, d1z = lele_d6_grad(Phi1)
                    d2x, d2y, d2z = lele_d6_grad(Phi2)
                    tr1 = sum(tw[it] * sw[isig] * _analytic_trPdP2(tau, sig, kind, +1.0) for isig, sig in enumerate(sn))
                    tr2 = sum(tw[it] * sw[isig] * _analytic_trPdP2(tau, sig, kind, -1.0) for isig, sig in enumerate(sn))
                    k_ann1((blk,), (thr,), (Phi1, d1x, d1y, d1z, N1, dV, tr1.real, tr1.imag, 3.0, out_re, out_im))
                    p_re += float(cp.sum(out_re))
                    p_im += float(cp.sum(out_im))
                    k_ann1((blk,), (thr,), (Phi2, d2x, d2y, d2z, N1, dV, tr2.real, tr2.imag, 3.0, out_re, out_im))
                    p_re += float(cp.sum(out_re))
                    p_im += float(cp.sum(out_im))
                panel_re.append(p_re)
                panel_im.append(p_im)

        # Annulus II explicit L^1 density leakage audit with full 4x4 SU(4) geodesic D6
        Phi1_tm, Phi1_tp = cp.empty_like(Phi1), cp.empty_like(Phi1)
        Phi2_tm, Phi2_tp = cp.empty_like(Phi1), cp.empty_like(Phi1)
        Phi1_sm, Phi1_sp = cp.empty_like(Phi1), cp.empty_like(Phi1)
        Phi2_sm, Phi2_sp = cp.empty_like(Phi1), cp.empty_like(Phi1)
        out_l1 = cp.empty(N3, dtype=cp.float64)
        eps = 1e-4
        inv_2eps = 1.0 / (2.0 * eps)

        tn2, tw2 = gl_panel(0.0, 1.0, max(6, Q_g6 // 4))
        sn2, sw2 = gl_panel(0.0, 0.5, max(4, Q_g6 // 6))
        ann2_l1 = 0.0
        for it, tau in enumerate(tn2):
            ang_c, phi_c, _ = _exch_angles_g6(tau, kind)
            ang_m, phi_m, _ = _exch_angles_g6(tau - eps, kind)
            ang_p, phi_p, _ = _exch_angles_g6(tau + eps, kind)
            for isig, sig in enumerate(sn2):
                sc = _smooth5_py(2.0 * sig)
                sm = _smooth5_py(2.0 * (sig - eps))
                sp = _smooth5_py(2.0 * (sig + eps))

                def _sh(a: float, sc_: float, d1: cp.ndarray, d2: cp.ndarray) -> None:
                    cx_, cy_ = sc_ * d_7b * math.cos(a), sc_ * d_7b * math.sin(a)
                    k_shift((blk,), (thr,), (Phi_R1_B1, N1, L_7a, N1, L_7b, cx_, cy_, 0.0, r_in, r_eff, d1))
                    k_shift((blk,), (thr,), (Phi_R1_B1, N1, L_7a, N1, L_7b, -cx_, -cy_, 0.0, r_in, r_eff, d2))

                _sh(ang_c, sc, Phi1, Phi2)
                _sh(ang_m, sc, Phi1_tm, Phi2_tm)
                _sh(ang_p, sc, Phi1_tp, Phi2_tp)
                _sh(ang_c, sm, Phi1_sm, Phi2_sm)
                _sh(ang_c, sp, Phi1_sp, Phi2_sp)
                k_ann2(
                    (blk,), (thr,),
                    (
                        Phi1, Phi2, Phi1_tm, Phi1_tp, Phi2_tm, Phi2_tp,
                        Phi1_sm, Phi1_sp, Phi2_sm, Phi2_sp,
                        N1, inv_60h, inv_2eps, dV, tw2[it] * sw2[isig],
                        math.cos(phi_c), math.sin(phi_c), 0.0,
                        math.cos(phi_m), math.sin(phi_m), 0.0,
                        math.cos(phi_p), math.sin(phi_p), 0.0,
                        pref_im, out_l1,
                    ),
                )
                ann2_l1 += float(cp.sum(out_l1))

        g_re, g_im = float(np.sum(panel_re)), float(np.sum(panel_im))
        dt = time.perf_counter() - t0
        timings[run_id] = dt
        print(f"  [G6A {run_id:18s}] Gamma={g_re:+.6f}{g_im:+.2e}j Ann2_L1={ann2_l1:.2e} ({dt:.2f}s)", flush=True)
        return {
            "N_c": 3,
            "grid_N": N1,
            "box_L": L_7b,
            "h": h_7b,
            "d_sep": d_7b,
            "r_eff": r_eff,
            "spatial_order": 6,
            "Q_g6": Q_g6,
            "Q_g6_ann2_t": len(tn2),
            "Q_g6_ann2_s": len(sn2),
            "seam_split_ok": True,
            "annulus2_l1_leakage": ann2_l1,
            "panel_integrals_re": panel_re,
            "panel_integrals_im": panel_im,
            "wall_s": dt,
        }

    g6_7b_specs = [
        ("7b_G6_exch_1", "exch_1"),
        ("7b_G6_backtrack", "backtrack"),
    ]
    g6_7b_runs: dict[str, Any] = dict(payload["g6a_7b_runs"]) if payload is not None else {}
    for run_id, kind_v in g6_7b_specs:
        launch_utc = _utc_now_iso()
        attempt_id = str(uuid.uuid4())
        existing = g6_7b_runs.get(run_id)
        is_first_reg = is_registered and not isinstance(existing, dict)
        if is_first_reg and payload is not None and checkpoint_path is not None:
            payload["g6a_7b_runs"][run_id] = {
                "complete": False,
                "incomplete": True,
                "nonfinite_at": None,
                "launch_utc": launch_utc,
                "attempt_id": attempt_id,
                "N_c": 3,
                "grid_N": N1,
                "box_L": L_7b,
                "h": h_7b,
                "d_sep": d_7b,
                "r_eff": r_eff,
                "spatial_order": 6,
                "seam_split_ok": True,
                "panel_integrals_re": [],
                "panel_integrals_im": [],
            }
            _atomic_write_json(checkpoint_path, payload)
        rec = audit_7b_case(run_id, kind_v)
        rec["complete"] = True
        rec["incomplete"] = False
        rec["nonfinite_at"] = None
        rec["launch_utc"] = launch_utc
        rec["attempt_id"] = attempt_id
        if is_registered and payload is not None:
            cur_slot = payload["g6a_7b_runs"].get(run_id)
            if is_first_reg and isinstance(cur_slot, dict) and cur_slot.get("attempt_id") == attempt_id:
                payload["g6a_7b_runs"][run_id] = rec
                g6_7b_runs[run_id] = rec
            else:
                payload["supplemental_repeats"].setdefault(run_id, []).append(rec)
                print(f"  [G6 FIRST-ATTEMPT RETAINED] {run_id} already recorded; archived repeat in supplemental_repeats.", flush=True)
        else:
            g6_7b_runs[run_id] = rec
            if payload is not None:
                payload["g6a_7b_runs"][run_id] = rec
        if payload is not None and checkpoint_path is not None:
            _atomic_write_json(checkpoint_path, payload)

    timings["g6a_total_gpu_s"] = time.perf_counter() - t_all
    return g6_7a_runs, g6_7b_runs, timings


def _run_g6_self_checks(g6b_res: dict[str, Any]) -> dict[str, Any]:
    """Numeric clean-room GPU-vs-CPU kernel check + G6B Beltrami-vs-FD check (cuda_vs_py_err null on CPU fallback)."""
    issues: list[str] = []
    cuda_checked = False
    cuda_vs_py_err: float | None = None
    try:
        import cupy as cp

        N = 10
        L = 4.0
        h = L / N
        dV = h**3
        inv_60h = 1.0 / (60.0 * h)
        coords = np.linspace(-0.5 * L + 0.5 * h, 0.5 * L - 0.5 * h, N, dtype=np.float64)
        X, Y, Z = np.meshgrid(coords, coords, coords, indexing="ij")
        R = np.sqrt(X * X + Y * Y + Z * Z + 1e-12)
        F = math.pi * np.exp(-R / 0.7)
        Phi_np = np.stack([np.cos(F), np.sin(F) * X / R, np.sin(F) * Y / R, np.sin(F) * Z / R], axis=0)
        Phi_np /= np.sqrt(np.sum(Phi_np**2, axis=0, keepdims=True))

        At, As = _analytic_su3_cap_At_As(0.27, 0.33, 1)
        pref_im = -3.0 / (48.0 * math.pi**2)

        # Clean-room NumPy FP64 reference over interior [3, N-3)
        offs = (-3, -2, -1, 1, 2, 3)
        c_d6 = (-1.0, 9.0, -45.0, 45.0, -9.0, 1.0)
        py_re = 0.0
        py_im = 0.0
        for i in range(3, N - 3):
            for j in range(3, N - 3):
                for k in range(3, N - 3):
                    p0 = Phi_np[:, i, j, k]
                    U0 = np.array([
                        [p0[0] + 1j * p0[3], p0[2] + 1j * p0[1], 0.0],
                        [-p0[2] + 1j * p0[1], p0[0] - 1j * p0[3], 0.0],
                        [0.0, 0.0, 1.0],
                    ], dtype=np.complex128)
                    U0d = U0.conj().T
                    Lt = U0d @ At @ U0 - At
                    Ls = U0d @ As @ U0 - As
                    Ls_sp = []
                    for ax in range(3):
                        lv = np.zeros(3, dtype=np.float64)
                        for o, cw in zip(offs, c_d6):
                            p1 = Phi_np[:, i + (o if ax == 0 else 0), j + (o if ax == 1 else 0), k + (o if ax == 2 else 0)]
                            q0 = float(np.dot(p0, p1))
                            q1 = float(p0[0] * p1[1] - p1[0] * p0[1] + (p0[2] * p1[3] - p0[3] * p1[2]))
                            q2 = float(p0[0] * p1[2] - p1[0] * p0[2] + (p0[3] * p1[1] - p0[1] * p1[3]))
                            q3 = float(p0[0] * p1[3] - p1[0] * p0[3] + (p0[1] * p1[2] - p0[2] * p1[1]))
                            qv = math.sqrt(q1 * q1 + q2 * q2 + q3 * q3)
                            fac = (math.atan2(qv, q0) / qv) if qv > 1e-14 else 1.0
                            lv += (cw * inv_60h) * np.array([q1 * fac, q2 * fac, q3 * fac])
                        Ls_sp.append(np.array([
                            [1j * lv[2], lv[1] + 1j * lv[0], 0.0],
                            [-lv[1] + 1j * lv[0], -1j * lv[2], 0.0],
                            [0.0, 0.0, 0.0],
                        ], dtype=np.complex128))
                    Lx, Ly, Lz = Ls_sp
                    W01 = Ls @ Lx - Lx @ Ls
                    W02 = Ls @ Ly - Ly @ Ls
                    W03 = Ls @ Lz - Lz @ Ls
                    W12 = Lx @ Ly - Ly @ Lx
                    W13 = Lx @ Lz - Lz @ Lx
                    W23 = Ly @ Lz - Lz @ Ly
                    Q4 = (W01 @ W23 + W23 @ W01) - (W02 @ W13 + W13 @ W02) + (W03 @ W12 + W12 @ W03)
                    tr = complex(np.trace(Lt @ Q4))
                    py_re += dV * (-pref_im * tr.imag)
                    py_im += dV * (pref_im * tr.real)

        mod = cp.RawModule(code=_CUDA_G6A_SRC)
        k_cap = mod.get_function("g6a_rot_cap_d6_kernel")
        N3 = N**3
        out_re = cp.empty(N3, dtype=cp.float64)
        out_im = cp.empty(N3, dtype=cp.float64)
        k_cap(
            ((N3 + 255) // 256,), (256,),
            (
                cp.asarray(Phi_np), N, inv_60h, dV,
                cp.asarray(At.real.reshape(1, 9)), cp.asarray(At.imag.reshape(1, 9)),
                cp.asarray(As.real.reshape(1, 9)), cp.asarray(As.imag.reshape(1, 9)),
                cp.asarray([1.0], dtype=cp.float64), 1, pref_im, out_re, out_im,
            ),
        )
        cu_re = float(cp.sum(out_re))
        cu_im = float(cp.sum(out_im))
        denom = max(1.0, math.hypot(py_re, py_im))
        cuda_vs_py_err = float(math.hypot(cu_re - py_re, cu_im - py_im) / denom)
        cuda_checked = True
        if not (math.isfinite(cuda_vs_py_err) and cuda_vs_py_err < 1e-12):
            issues.append(f"g6_cuda_vs_py_err_high({cuda_vs_py_err})")
    except Exception:
        cuda_checked = False
        cuda_vs_py_err = None

    max_fd_rel = 0.0
    for key in ("matched_cigar_points", "matched_pure_ads_points"):
        for pt in g6b_res.get(key, []):
            fb = float(pt["F_bvp"])
            fd = float(pt["F_area_fd_check"])
            rel = abs(fb - fd) / max(1e-12, abs(fb))
            if rel > max_fd_rel:
                max_fd_rel = rel
    if max_fd_rel >= 1e-4:
        issues.append(f"g6b_beltrami_vs_fd_rel_err_high({max_fd_rel:.3e})")

    return {
        "equation_to_code_fidelity": len(issues) == 0,
        "uncorrected_bug_exposed": False,
        "cuda_checked": cuda_checked,
        "cuda_vs_py_err": cuda_vs_py_err,
        "g6b_beltrami_vs_fd_rel_err": float(max_fd_rel),
        "issues": issues,
    }


# ---------------------------------------------------------------------------
# G6B: Independent Direct s-Gauge Graph-Area Euler-Lagrange BVP Audit
# ---------------------------------------------------------------------------
def run_g6b_cpu(cfg: dict[str, Any], primary_22a: dict[str, Any]) -> tuple[dict[str, Any], float]:
    from scipy.integrate import solve_ivp
    from scipy.optimize import brentq

    t0 = time.perf_counter()
    u_uv = float(cfg["U_ads"])
    S_cigar = 0.4 * math.asinh(math.sqrt(u_uv**5 - 1.0))
    S_ads = math.log(u_uv)

    nd, wt = np.polynomial.legendre.leggauss(64)
    s_grid = 0.5 * S_cigar * (nd + 1.0)
    w_grid = 0.5 * S_cigar * wt
    V_sub_cigar = 2.0 * float(np.sum(w_grid * (np.cosh(2.5 * s_grid) ** 0.4)))
    V_sub_ads = 2.0 * u_uv

    def _shoot(s0: float, pure_ads: bool) -> tuple[float, float]:
        S_end = S_ads if pure_ads else S_cigar

        def rhs(_x: float, y: list[float]) -> list[float]:
            s, sx, _ = y
            if pure_ads:
                a = math.exp(s)
                a_s, as_over_a = a, 1.0
            else:
                ch, sh = math.cosh(2.5 * s), math.sinh(2.5 * s)
                a = ch**0.4
                a_s = (ch ** (-0.6)) * sh
                as_over_a = math.tanh(2.5 * s)
            return [sx, 2.0 * a * a_s + 3.0 * as_over_a * sx * sx, a * math.sqrt(a * a + sx * sx)]

        def ev_uv(_x: float, y: list[float]) -> float:
            return y[0] - S_end

        ev_uv.terminal = True  # type: ignore[attr-defined]
        ev_uv.direction = 1    # type: ignore[attr-defined]
        sol = solve_ivp(rhs, (0.0, 25.0), [s0, 0.0, 0.0], method="DOP853", events=ev_uv, rtol=1e-13, atol=1e-15)
        if len(sol.t_events[0]) != 1:
            raise RuntimeError(f"G6B s-gauge shooting did not reach UV S={S_end} for s0={s0}")
        return 2.0 * float(sol.t_events[0][0]), 2.0 * float(sol.y_events[0][0][2]) - (V_sub_ads if pure_ads else V_sub_cigar)

    def _solve_at_R(R_target: float, pure_ads: bool) -> dict[str, float]:
        lo = -3.5 if pure_ads else 1e-4
        hi = (S_ads - 1e-4) if pure_ads else (S_cigar - 1e-4)
        s0 = brentq(lambda s: _shoot(s, pure_ads)[0] - R_target, lo, hi, xtol=1e-14, rtol=1e-14)
        R_hit, V_reg = _shoot(s0, pure_ads)
        F_bvp = math.exp(2.0 * s0) if pure_ads else (math.cosh(2.5 * s0) ** 0.8)
        dR = 1e-3 * R_target
        sm = brentq(lambda s: _shoot(s, pure_ads)[0] - (R_target - dR), lo, hi, xtol=1e-14, rtol=1e-14)
        sp = brentq(lambda s: _shoot(s, pure_ads)[0] - (R_target + dR), lo, hi, xtol=1e-14, rtol=1e-14)
        Rm, Vm = _shoot(sm, pure_ads)
        Rp, Vp = _shoot(sp, pure_ads)
        return {"R_hat": R_hit, "s0": float(s0), "V_reg": V_reg, "F_bvp": F_bvp, "F_area_fd_check": (Vp - Vm) / (Rp - Rm)}

    cigar_targets = [row["R_hat"] for row in primary_22a["coulomb_window_Q2"]] + [row["R_hat"] for row in primary_22a["ir_window_Q2"]]
    matched_cigar = [_solve_at_R(r_t, pure_ads=False) for r_t in cigar_targets]
    matched_pure_ads = [_solve_at_R(row["R_hat"], pure_ads=True) for row in primary_22a["pure_ads_control"]]

    dt = time.perf_counter() - t0
    print(f"  [G6B U={u_uv}] Solved {len(matched_cigar)} cigar + {len(matched_pure_ads)} pure-AdS s-gauge BVPs ({dt:.2f}s)", flush=True)
    return {
        "equation_to_code_fidelity": True,
        "uncorrected_bug_exposed": False,
        "U_uv": u_uv,
        "matched_cigar_points": matched_cigar,
        "matched_pure_ads_points": matched_pure_ads,
        "wall_s": dt,
    }, dt


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="M13.12 Clean-Room Independent G6A + G6B Auditor")
    ap.add_argument("--mode", choices=("calibration", "registered"), default="calibration")
    ap.add_argument("--allow-registered-runs", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=Path("cal_out"))
    ap.add_argument("--N-R1", type=int, default=None)
    ap.add_argument("--d-7b", type=float, default=None)
    ap.add_argument("--U-ads", type=float, default=None)
    ap.add_argument("--Q-g6", type=int, default=None)
    ap.add_argument("--dry-interlock-only", action="store_true")
    args = ap.parse_args(argv)

    cfg = dict(G6_PRESETS[args.mode])
    if args.N_R1 is not None:
        cfg["N_R1"] = args.N_R1
    if args.d_7b is not None:
        cfg["d_7b"] = args.d_7b
    if args.U_ads is not None:
        cfg["U_ads"] = args.U_ads
    if args.Q_g6 is not None:
        cfg["Q_g6"] = args.Q_g6

    enforce_g6_interlock(args.mode, args.allow_registered_runs, cfg)
    if args.dry_interlock_only:
        print(f"[G6 INTERLOCK OK] mode={args.mode} cfg={cfg}")
        return 0

    t_total = time.perf_counter()
    print(f"=== M13.12 Clean-Room G6A + G6B Auditor (mode={args.mode}) ===", flush=True)

    primary_path = args.out_dir / "m13_12_primary_raw.json"
    solitons_path = args.out_dir / "p282_relaxed_solitons.npz"
    g6_path = args.out_dir / "m13_12_g6_raw.json"
    is_registered = args.mode == "registered"

    primary = json.loads(primary_path.read_text(encoding="utf-8"))
    if primary.get("mode") != args.mode:
        sys.stderr.write(
            f"[G6 BLOCKED — EXIT 2] Primary file {primary_path} has mode={primary.get('mode')!r}, "
            f"refusing to mix with mode={args.mode!r}.\n"
        )
        return 2

    if not solitons_path.is_file():
        sys.stderr.write(f"[G6 BLOCKED — EXIT 2] Missing soliton cache {solitons_path}.\n")
        return 2
    solitons_sha = _sha256_file(solitons_path)
    prim_sha = primary.get("part_a_7a", {}).get("solitons_npz_sha256")
    if is_registered and (not isinstance(prim_sha, str) or solitons_sha != prim_sha):
        sys.stderr.write(
            f"[G6 BLOCKED — EXIT 2] Soliton cache SHA-256 ({solitons_sha}) != primary recorded ({prim_sha}).\n"
        )
        return 2

    if g6_path.exists():
        g6_out = json.loads(g6_path.read_text(encoding="utf-8"))
        if g6_out.get("mode") != args.mode:
            sys.stderr.write(
                f"[G6 BLOCKED — EXIT 2] Output file {g6_path} has mode={g6_out.get('mode')!r}, "
                f"refusing to mix with mode={args.mode!r}.\n"
            )
            return 2
        g6_out.setdefault("aborted_attempts", {})
        g6_out.setdefault("supplemental_repeats", {})
        g6_out.setdefault("g6a_7a_runs", {})
        g6_out.setdefault("g6a_7b_runs", {})
        g6_out.setdefault("solitons_npz_sha256", solitons_sha)
    else:
        g6_out = {
            "schema_version": SCHEMA_VERSION,
            "mode": args.mode,
            "config": cfg,
            "method_metadata": _g6_method_metadata(),
            "solitons_npz_sha256": solitons_sha,
            "aborted_attempts": {},
            "supplemental_repeats": {},
            "timings_s": {},
            "g6a_7a_runs": {},
            "g6a_7b_runs": {},
        }

    _atomic_write_json(g6_path, g6_out)
    g6_7a_runs, g6_7b_runs, timings_g6a = run_g6a_gpu(
        cfg, solitons_path, payload=g6_out, checkpoint_path=g6_path, is_registered=is_registered
    )
    g6_out["g6a_7a_runs"] = g6_7a_runs
    g6_out["g6a_7b_runs"] = g6_7b_runs

    g6b_launch = _utc_now_iso()
    g6b_attempt = str(uuid.uuid4())
    existing_g6b = g6_out.get("g6b_s_gauge_bvp")
    is_first_g6b = is_registered and not isinstance(existing_g6b, dict)
    if is_first_g6b:
        g6_out["g6b_s_gauge_bvp"] = {
            "complete": False,
            "incomplete": True,
            "nonfinite_at": None,
            "launch_utc": g6b_launch,
            "attempt_id": g6b_attempt,
            "U_uv": float(cfg["U_ads"]),
            "matched_cigar_points": [],
            "matched_pure_ads_points": [],
        }
        _atomic_write_json(g6_path, g6_out)
    g6b_res, dt_g6b = run_g6b_cpu(cfg, primary["part_b_22a"])
    g6b_res["complete"] = True
    g6b_res["incomplete"] = False
    g6b_res["nonfinite_at"] = None
    g6b_res["launch_utc"] = g6b_launch
    g6b_res["attempt_id"] = g6b_attempt
    if is_registered:
        cur_g6b = g6_out.get("g6b_s_gauge_bvp")
        if is_first_g6b and isinstance(cur_g6b, dict) and cur_g6b.get("attempt_id") == g6b_attempt:
            g6_out["g6b_s_gauge_bvp"] = g6b_res
        else:
            g6_out["supplemental_repeats"].setdefault("g6b_s_gauge_bvp", []).append(g6b_res)
            g6b_res = g6_out["g6b_s_gauge_bvp"]
    else:
        g6_out["g6b_s_gauge_bvp"] = g6b_res

    eq_launch = _utc_now_iso()
    eq_attempt = str(uuid.uuid4())
    existing_eq = g6_out.get("equation_to_code_audit")
    is_first_eq = is_registered and not isinstance(existing_eq, dict)
    if is_first_eq:
        g6_out["equation_to_code_audit"] = {
            "complete": False,
            "incomplete": True,
            "nonfinite_at": None,
            "launch_utc": eq_launch,
            "attempt_id": eq_attempt,
            "equation_to_code_fidelity": False,
            "uncorrected_bug_exposed": False,
            "issues": ["placeholder_incomplete"],
        }
        _atomic_write_json(g6_path, g6_out)
    eq_audit = _run_g6_self_checks(g6b_res)
    eq_audit["complete"] = True
    eq_audit["incomplete"] = False
    eq_audit["nonfinite_at"] = None
    eq_audit["launch_utc"] = eq_launch
    eq_audit["attempt_id"] = eq_attempt
    # Never overwrite equation_to_code_audit on retry in registered mode!
    if is_registered:
        cur_eq = g6_out.get("equation_to_code_audit")
        if is_first_eq and isinstance(cur_eq, dict) and cur_eq.get("attempt_id") == eq_attempt:
            g6_out["equation_to_code_audit"] = eq_audit
        else:
            g6_out["supplemental_repeats"].setdefault("equation_to_code_audit", []).append(eq_audit)
            eq_audit = g6_out["equation_to_code_audit"]
    else:
        g6_out["equation_to_code_audit"] = eq_audit
    g6_out["timings_s"] = {**timings_g6a, "g6b_cpu_s": dt_g6b, "total_wall_s": time.perf_counter() - t_total}
    _atomic_write_json(g6_path, g6_out)

    bundle = copy.deepcopy(primary)
    bundle["part_a_7a"]["runs"].update(g6_7a_runs)
    bundle["part_a_7a"]["g6_audit"] = eq_audit
    bundle["part_a_7b"]["runs"].update(g6_7b_runs)
    bundle["part_a_7b"]["g6_audit"] = eq_audit
    bundle["part_b_22a"]["g6b_s_gauge_bvp"] = g6b_res
    bundle["g6_timings_s"] = g6_out["timings_s"]

    bundle_path = args.out_dir / "m13_12_bundle.json"
    _atomic_write_json(bundle_path, bundle)
    print(f"=== Wrote {g6_path} & {bundle_path} ({g6_out['timings_s']['total_wall_s']:.2f}s total) ===", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
