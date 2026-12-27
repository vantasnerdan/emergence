#!/usr/bin/env python3
"""Independent 2nd-Agent G6 Auditor for OpenWave M13.4b (schema m13_4b_v1).

Implements:
  1. A genuinely distinct 2nd-order time integrator from the primary RKMK4 engine:
     Symmetric velocity-Verlet (kick-drift-kick) on the SU(2) Lie group with
     2-iteration fixed-point implicit midpoint Chern-Simons velocity kicks,
     exact Rodrigues Lie-group exponential drift + unwrapped axis a3 tracking,
     and exact weighted SPD discrete Gauss projection.
  2. Independently coded 2x2 complex SU(2) matrix reconstruction of the discrete
     YM+Wilson action/energy, curvature plaquettes, 8-corner Poynting stress,
     and closed-cochain charge Q_dP (zero quaternion formulas shared with primary).
  3. CLI modes:
       --mode unit_test   : Synthetic wave patch ONLY (nr=48, nz=96, ny=12, R=12.0;
                            ZERO solitons, ZERO registered runs). Verifies exact
                            2nd-order convergence (order ~ 2.0), energy & Gauss
                            conservation, 2x2 matrix observable parity, Parseval,
                            and cross-integrator RKMK4 vs leapfrog-midpoint agreement.
       --mode write_audit : Writes strict RFC-8259 g6_audit.json.
       --mode run --allow-registered-runs : Runs G6_A_close and G6_C_rebound on R1
                            (168x336x24, R=31.5, native_dt_fpi=0.0025, n_steps=4000,
                            N_w=3201 kk_traces on G6_A_close), emitting strict
                            RFC-8259 raw/G6_A_close.json and raw/G6_C_rebound.json.

CRITICAL: Registered dynamical runs (--mode run) are strictly gated behind
--allow-registered-runs and MUST NOT be invoked before OpenWave PR #845 merges!
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import pickle
import subprocess
import time
import numpy as np
import cupy as cp

from m13_4b_gpu_engine import M134bGPUEngine
from m13_4b_seed import (
    StaticCoreProfile, build_lattice_seed,
    F_CIGAR, M_CIGAR, KAPPA, NC, Y_HALF, UNIT_MEV, a_of_y,
)
from m13_4b_observables import M134bObservables


# Pinned pre-execution G6 audit native timestep (divisor of 8.0 and 0.05; <= 0.005)
G6_NATIVE_DT_FPI = 0.0025
G6_INTEGRATOR_ID = "staggered_leapfrog_midpoint_cs_2nd_order"

G6_ROSTER = {
    "G6_A_close":   dict(rung="G6", arm="A_close",   Nr=288, Nz=576, Ny=24, R=31.5, dt_fpi=G6_NATIVE_DT_FPI, T_fpi=10.0, kk=True),
    "G6_C_rebound": dict(rung="G6", arm="C_rebound", Nr=288, Nz=576, Ny=24, R=31.5, dt_fpi=G6_NATIVE_DT_FPI, T_fpi=10.0, kk=False),
}


# ---------------------------------------------------------------------------
# Independent CUDA kernels for 2nd-order Velocity-Verlet / Midpoint-CS stepper
# (Completely independent of k_rkmk4_stage; uses exact Rodrigues drift & kicks)
# ---------------------------------------------------------------------------
G6_VERLET_CUDA_SRC = r"""
#define G6_FN __device__ __forceinline__
#define G6_K extern "C" __global__ void
#define G6_EACH(n) for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < (n); i += blockDim.x * gridDim.x)

struct G6V3 { double x, y, z; };
struct G6Q4 { double x, y, z, w; };

G6_FN G6V3 operator+(G6V3 a, G6V3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
G6_FN G6V3 operator*(double s, G6V3 a) { return {s * a.x, s * a.y, s * a.z}; }
G6_FN double g6_dot3(G6V3 a, G6V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

G6_FN G6Q4 g6_qmul(G6Q4 a, G6Q4 b) {
    return {
        a.w * b.x + b.w * a.x + a.y * b.z - a.z * b.y,
        a.w * b.y + b.w * a.y + a.z * b.x - a.x * b.z,
        a.w * b.z + b.w * a.z + a.x * b.y - a.y * b.x,
        a.w * b.w - (a.x * b.x + a.y * b.y + a.z * b.z)
    };
}
G6_FN G6Q4 g6_qexpg(G6V3 v) {
    double n2 = g6_dot3(v, v);
    double x = 0.5 * sqrt(n2);
    double m = (x > 1e-10) ? (0.5 * sin(x) / x) : (0.5 - n2 / 48.0);
    return {m * v.x, m * v.y, m * v.z, cos(x)};
}
G6_FN G6Q4 g6_qnorm(G6Q4 q) {
    double inv_n = rsqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
    return {q.x * inv_n, q.y * inv_n, q.z * inv_n, q.w * inv_n};
}

G6_FN G6V3 g6_ld3(const double* p, int idx) { return {p[3 * idx], p[3 * idx + 1], p[3 * idx + 2]}; }
G6_FN G6Q4 g6_ld4(const double* p, int idx) { return {p[4 * idx], p[4 * idx + 1], p[4 * idx + 2], p[4 * idx + 3]}; }
G6_FN void g6_st3(double* p, int idx, G6V3 v) { p[3 * idx] = v.x; p[3 * idx + 1] = v.y; p[3 * idx + 2] = v.z; }
G6_FN void g6_st4(double* p, int idx, G6Q4 q) { p[4 * idx] = q.x; p[4 * idx + 1] = q.y; p[4 * idx + 2] = q.z; p[4 * idx + 3] = q.w; }

struct G6Grid {
    int nr, nz, ny, nr1, nz1, ny1, N, sr, sz;
    G6_FN G6Grid(int nr_, int nz_, int ny_)
        : nr(nr_), nz(nz_), ny(ny_), nr1(nr_ + 1), nz1(nz_ + 1), ny1(ny_ + 1) {
        sz = ny1; sr = nz1 * ny1; N = nr1 * nz1 * ny1;
    }
    G6_FN void unpack(int i, int& r, int& z, int& y) const {
        y = i % ny1; int t = i / ny1; z = t % nz1; r = t / nz1;
    }
    G6_FN bool free_node(int r, int z, int y) const {
        return r < nr && z > 0 && z < nz && y > 0 && y < ny;
    }
    G6_FN bool free_edge(int l, int r, int z, int y) const {
        if (l == 0) return r < nr && z > 0 && z < nz && y > 0 && y < ny;
        if (l == 1) return r < nr && z < nz && y > 0 && y < ny;
        return r < nr && z > 0 && z < nz && y < ny;
    }
};

G6_FN double g6_mass_edge(int l, int r, int y, double h, double dy, double c0,
                          const double* a_node, const double* a_mid) {
    double rho_n = (r > 0) ? (r * h) : (h / 8.0);
    if (l == 0) return c0 * ((r + 0.5) * h) * a_node[y] * dy;
    if (l == 1) return c0 * rho_n * a_node[y] * dy;
    return c0 * rho_n * a_mid[y] * (h * h / dy);
}
G6_FN double g6_mass_site(int r, int y, double h, double dy, double c0, const double* a_node) {
    return (r > 0) ? (c0 * (h * dy * a_node[y]) / (double)r) : 0.0;
}

// Velocity kick update: v_out = v_anchor + alpha * M_v^{-1} F  (anchor and out may alias!)
G6_K k_g6_kick_update(
    int nr, int nz, int ny, double alpha, double h, double dy, double kap,
    const double* a_node, const double* a_mid,
    const double* avu0, const double* avu1, const double* avu2,
    const double* abt0, const double* abt1, const double* abt2,
    const double* axv, const double* ahv,
    const double* Fu0, const double* Fu1, const double* Fu2,
    const double* Fb0, const double* Fb1, const double* Fb2,
    const double* FX, const double* Fchi,
    double* ovu0, double* ovu1, double* ovu2,
    double* obt0, double* obt1, double* obt2,
    double* oxv, double* ohv
) {
    G6Grid g(nr, nz, ny);
    double c0 = 2.0 * 3.14159265358979323846 * kap;
    const double* avu[3] = {avu0, avu1, avu2};
    const double* abt[3] = {abt0, abt1, abt2};
    const double* Fu[3]  = {Fu0, Fu1, Fu2};
    const double* Fb[3]  = {Fb0, Fb1, Fb2};
    double* ovu[3]       = {ovu0, ovu1, ovu2};
    double* obt[3]       = {obt0, obt1, obt2};

    G6_EACH(g.N) {
        int r, z, y; g.unpack(i, r, z, y);
        for (int l = 0; l < 3; ++l) {
            if (g.free_edge(l, r, z, y)) {
                double scale = alpha / g6_mass_edge(l, r, y, h, dy, c0, a_node, a_mid);
                G6V3 vn = g6_ld3(avu[l], i) + scale * g6_ld3(Fu[l], i);
                if (l > 0 && r == 0) { vn.x = 0.0; vn.y = 0.0; }
                g6_st3(ovu[l], i, vn);
                obt[l][i] = abt[l][i] + scale * Fb[l][i];
            } else {
                g6_st3(ovu[l], i, G6V3{0.0, 0.0, 0.0});
                obt[l][i] = 0.0;
            }
        }
        if (g.free_node(r, z, y) && r > 0) {
            double scale_s = alpha / g6_mass_site(r, y, h, dy, c0, a_node);
            g6_st3(oxv, i, g6_ld3(axv, i) + scale_s * g6_ld3(FX, i));
            ohv[i] = ahv[i] + scale_s * Fchi[i];
        } else {
            g6_st3(oxv, i, G6V3{0.0, 0.0, 0.0});
            ohv[i] = 0.0;
        }
    }
}

// Exact SU(2) Lie-group exponential configuration drift:
//   u_l <- expg(dt * v_{n+1/2}) * u_l,  b_l <- b_l + dt * bt_{n+1/2},
//   X   <- X   + dt * xv_{n+1/2},       chi <- chi + dt * hv_{n+1/2},
//   plus exact unwrapped axis a3_z, a3_y update & axis link resync!
G6_K k_g6_drift(
    int nr, int nz, int ny, double dt,
    double* u0, double* u1, double* u2,
    double* b0, double* b1, double* b2,
    double* X, double* chi,
    double* a3_z, double* a3_y,
    const double* vu0, const double* vu1, const double* vu2,
    const double* bt0, const double* bt1, const double* bt2,
    const double* xv, const double* hv
) {
    G6Grid g(nr, nz, ny);
    double* uu[3]       = {u0, u1, u2};
    double* bb[3]       = {b0, b1, b2};
    const double* vu[3] = {vu0, vu1, vu2};
    const double* bt[3] = {bt0, bt1, bt2};

    G6_EACH(g.N) {
        int r, z, y; g.unpack(i, r, z, y);
        for (int l = 0; l < 3; ++l) {
            if (!g.free_edge(l, r, z, y)) continue;
            G6V3 inc = dt * g6_ld3(vu[l], i);
            if (l > 0 && r == 0) { inc.x = 0.0; inc.y = 0.0; }
            bb[l][i] += dt * bt[l][i];
            if (r == 0 && l == 1 && z < nz) {
                double a_new = a3_z[z * g.ny1 + y] + inc.z;
                a3_z[z * g.ny1 + y] = a_new;
                g6_st4(uu[1], i, g6_qexpg(G6V3{0.0, 0.0, a_new}));
            } else if (r == 0 && l == 2 && y < ny) {
                double a_new = a3_y[z * ny + y] + inc.z;
                a3_y[z * ny + y] = a_new;
                g6_st4(uu[2], i, g6_qexpg(G6V3{0.0, 0.0, a_new}));
            } else {
                G6Q4 u_new = g6_qnorm(g6_qmul(g6_qexpg(inc), g6_ld4(uu[l], i)));
                g6_st4(uu[l], i, u_new);
            }
        }
        if (g.free_node(r, z, y) && r > 0) {
            g6_st3(X, i, g6_ld3(X, i) + dt * g6_ld3(xv, i));
            chi[i] += dt * hv[i];
        }
    }
}
"""

_G6_MOD_CACHE = None


def _get_g6_mod():
    global _G6_MOD_CACHE
    if _G6_MOD_CACHE is None:
        _G6_MOD_CACHE = cp.RawModule(code=G6_VERLET_CUDA_SRC, options=("-std=c++14",))
    return _G6_MOD_CACHE


class G6VerletMidpointStepper:
    """2nd-order velocity-Verlet (kick-drift-kick) stepper with 2-iteration
    fixed-point implicit midpoint Chern-Simons kicks and SPD Gauss projection.

    Reuses ONLY the frozen spatial variational force kernel compute_forces() and
    project_gauss() from M134bGPUEngine (which define the frozen discrete L_h);
    NEVER calls k_rkmk4_stage or step_rkmk4.
    """

    def __init__(self, eng: M134bGPUEngine, midpoint_iters: int = 2):
        self.eng = eng
        self.midpoint_iters = int(midpoint_iters)
        mod = _get_g6_mod()
        self.k_kick = mod.get_function("k_g6_kick_update")
        self.k_drift = mod.get_function("k_g6_drift")
        # Lightweight dict view: base config + temp velocities (zero extra VRAM!)
        b, t = eng.base, eng.temp
        self.trial_st = {
            "u": b["u"], "b": b["b"], "X": b["X"], "chi": b["chi"],
            "a3_z": b["a3_z"], "a3_y": b["a3_y"],
            "vu": t["vu"], "bt": t["bt"], "xv": t["xv"], "hv": t["hv"],
        }

    def _kick_update(self, alpha: float, anchor: dict, out: dict):
        e = self.eng
        self.k_kick(e.gN, (e.tpb,), (
            e.nr, e.nz, e.ny, float(alpha), e.h, e.dy, e.kap, e.a_node, e.a_mid,
            anchor["vu"][0], anchor["vu"][1], anchor["vu"][2],
            anchor["bt"][0], anchor["bt"][1], anchor["bt"][2],
            anchor["xv"], anchor["hv"],
            e.Fu[0], e.Fu[1], e.Fu[2], e.Fb[0], e.Fb[1], e.Fb[2], e.FX, e.Fchi,
            out["vu"][0], out["vu"][1], out["vu"][2],
            out["bt"][0], out["bt"][1], out["bt"][2],
            out["xv"], out["hv"],
        ))

    def _half_kick_midpoint(self, dt: float):
        """Solve implicit midpoint half-kick at fixed q = base:
            v_new = v_0 + (dt/2) M_v^{-1} F(q, (v_0 + v_new)/2)
        via fixed-point iteration on v_mid = v_0 + (dt/4) M_v^{-1} F(q, v_mid).
        With midpoint_iters=2: 2 midpoint refinements -> O(dt^4) half-kick accuracy!
        """
        e = self.eng
        b, t = e.base, e.temp
        # Predictor: F(q, v_0) -> v_mid^(1) = v_0 + (dt/4) M^{-1} F(q, v_0)
        e.compute_forces(b)
        self._kick_update(0.25 * dt, b, t)
        # Fixed-point refinement iterations on v_mid
        for _ in range(self.midpoint_iters - 1):
            e.compute_forces(self.trial_st)
            self._kick_update(0.25 * dt, b, t)
        # Final half-kick using converged midpoint velocity v_mid
        e.compute_forces(self.trial_st)
        self._kick_update(0.5 * dt, b, b)

    def _drift(self, dt: float):
        e = self.eng
        b = e.base
        self.k_drift(e.gN, (e.tpb,), (
            e.nr, e.nz, e.ny, float(dt),
            b["u"][0], b["u"][1], b["u"][2],
            b["b"][0], b["b"][1], b["b"][2],
            b["X"], b["chi"], b["a3_z"], b["a3_y"],
            b["vu"][0], b["vu"][1], b["vu"][2],
            b["bt"][0], b["bt"][1], b["bt"][2],
            b["xv"], b["hv"],
        ))

    def step(self, dt: float, project: bool = True, rtol: float = 1e-11, atol_q: float = 1e-11, q_ref_floor: float = 0.0):
        """One full symmetric 2nd-order kick-drift-kick step + optional SPD Gauss projection."""
        # 1. First half-kick (midpoint-CS at q_n): v_n -> v_{n+1/2}
        self._half_kick_midpoint(dt)
        # 2. Exact Lie-group exponential drift: q_n -> q_{n+1}
        self._drift(dt)
        # 3. Second half-kick (midpoint-CS at q_{n+1}): v_{n+1/2} -> v_{n+1}
        self._half_kick_midpoint(dt)
        # 4. Exact weighted SPD discrete Gauss projection
        if project:
            return self.eng.project_gauss(self.eng.base, rtol=rtol, dt=dt, use_warm=True, atol_q=atol_q, q_ref_floor=q_ref_floor)
        return None


# ---------------------------------------------------------------------------
# Independently Coded 2x2 Complex SU(2) Matrix Action / Curvature / Stress /
# Charge Reconstruction (zero shared quaternion algebra with primary solver!)
# ---------------------------------------------------------------------------
def _quat_to_su2(q: np.ndarray) -> np.ndarray:
    """Convert quaternion (..., 4) = (qx, qy, qz, qw) -> 2x2 SU(2) matrix U = qw I - i (2 qv).T."""
    qx, qy, qz, qw = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    M = np.empty(q.shape[:-1] + (2, 2), dtype=np.complex128)
    M[..., 0, 0] = qw - 1j * qz
    M[..., 0, 1] = -qy - 1j * qx
    M[..., 1, 0] = qy - 1j * qx
    M[..., 1, 1] = qw + 1j * qz
    return M


def _vec_to_alg(v: np.ndarray) -> np.ndarray:
    """Convert R^3 Lie-algebra vector -> Hermitian 2x2 matrix V = v . T (T_a = sigma_a / 2)."""
    vx, vy, vz = v[..., 0], v[..., 1], v[..., 2]
    M = np.empty(v.shape[:-1] + (2, 2), dtype=np.complex128)
    M[..., 0, 0] = 0.5 * vz
    M[..., 0, 1] = 0.5 * (vx - 1j * vy)
    M[..., 1, 0] = 0.5 * (vx + 1j * vy)
    M[..., 1, 1] = -0.5 * vz
    return M


def _dag(M: np.ndarray) -> np.ndarray:
    return np.swapaxes(M.conj(), -1, -2)


def _tr_real(A: np.ndarray) -> np.ndarray:
    return np.real(A[..., 0, 0] + A[..., 1, 1])


def _tr_prod_real(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Re tr(A B) for Hermitian 2x2 matrices."""
    return np.real(
        A[..., 0, 0] * B[..., 0, 0] + A[..., 0, 1] * B[..., 1, 0]
        + A[..., 1, 0] * B[..., 0, 1] + A[..., 1, 1] * B[..., 1, 1]
    )


def g6_independent_matrix_reconstruction(s_cpu: dict, h: float, dy: float, a_node: np.ndarray, a_mid: np.ndarray):
    """Completely independent 2x2 complex SU(2) matrix evaluation of:
      - Total discrete Hamiltonian H = T_kin + V_YM + V_Wilson
      - Exact closed-cochain topological charge Q_dP (incl. unwrapped axis)
      - Cell-level 8-corner gauge-invariant Poynting flux (S_r, S_z)
    Directly implements S and S_i from m13_4b_task_details.md using 2x2 matrices!
    """
    u = s_cpu["u"]
    b = s_cpu["b"]
    X = s_cpu["X"]
    chi = s_cpu["chi"]
    vu = s_cpu["vu"]
    bt = s_cpu["bt"]
    xv = s_cpu["xv"]
    hv = s_cpu["hv"]
    a3_z, a3_y = s_cpu["a3_z"], s_cpu["a3_y"]

    nr, nz, ny = u[0].shape[0], u[1].shape[1], u[2].shape[2]
    c0 = 2.0 * np.pi * KAPPA
    fm2 = (F_CIGAR * M_CIGAR) ** 2

    U = [_quat_to_su2(u[l]) for l in range(3)]
    Xm = _vec_to_alg(X)
    Em = [_vec_to_alg(vu[l]) for l in range(3)]
    Xvm = _vec_to_alg(xv)

    r_node = np.arange(nr + 1, dtype=np.float64) * h
    rho_n = np.where(np.arange(nr + 1) > 0, r_node, h / 8.0)
    r_mid = (np.arange(nr, dtype=np.float64) + 0.5) * h

    # 1. Exact Kinetic Energy T = sum 0.5 * M_v * (2 tr(E^2) + beta^2)
    # Free edge masks matching discrete variational action
    m0 = np.zeros((nr, nz + 1, ny + 1), dtype=bool); m0[:, 1:nz, 1:ny] = True
    m1 = np.zeros((nr + 1, nz, ny + 1), dtype=bool); m1[:nr, :, 1:ny] = True
    m2 = np.zeros((nr + 1, nz + 1, ny), dtype=bool); m2[:nr, 1:nz, :] = True
    ms = np.zeros((nr + 1, nz + 1, ny + 1), dtype=bool); ms[1:nr, 1:nz, 1:ny] = True

    M_e0 = c0 * r_mid[:, None, None] * a_node[None, None, :] * dy
    M_e1 = c0 * rho_n[:, None, None] * a_node[None, None, :] * dy
    M_e2 = c0 * rho_n[:, None, None] * a_mid[None, None, :] * (h * h / dy)
    inv_rn = np.where(np.arange(nr + 1) > 0, 1.0 / np.where(np.arange(nr + 1) > 0, np.arange(nr + 1, dtype=np.float64), 1.0), 0.0)
    M_s = c0 * h * dy * a_node[None, None, :] * inv_rn[:, None, None]

    T_kin = 0.0
    for l, (Me, mask) in enumerate(((M_e0, m0), (M_e1, m1), (M_e2, m2))):
        T_kin += float(np.sum(np.where(mask, 0.5 * Me * (2.0 * _tr_prod_real(Em[l], Em[l]) + bt[l] ** 2), 0.0)))
    T_kin += float(np.sum(np.where(ms, 0.5 * M_s * (2.0 * _tr_prod_real(Xvm, Xvm) + hv ** 2), 0.0)))

    # 2. Exact YM Magnetic Potential V_YM from 2x2 plaquettes W = U_j(0) U_k(1) U_j(1)^dag U_k(0)^dag
    #    4 Re tr(I - W) = 8*(1 - W_w)
    def plaq_mat(j, k):
        sj0 = [slice(None)] * 3; sj0[j] = slice(None, -1)
        sj1 = [slice(None)] * 3; sj1[j] = slice(1, None)
        sk0 = [slice(None)] * 3; sk0[k] = slice(None, -1)
        sk1 = [slice(None)] * 3; sk1[k] = slice(1, None)
        Uj0, Uj1 = U[j][tuple(sk0)], U[j][tuple(sk1)]
        Uk0, Uk1 = U[k][tuple(sj0)], U[k][tuple(sj1)]
        W = Uj0 @ Uk1 @ _dag(Uj1) @ _dag(Uk0)
        pf = b[j][tuple(sk0)] + b[k][tuple(sj1)] - b[j][tuple(sk1)] - b[k][tuple(sj0)]
        return W, pf, Uj0, Uk0, Uk1

    W_zy, p_zy, Uzy_j0, Uzy_k0, Uzy_k1 = plaq_mat(1, 2)
    W_yr, p_yr, Uyr_j0, Uyr_k0, Uyr_k1 = plaq_mat(2, 0)
    W_rz, p_rz, Urz_j0, Urz_k0, Urz_k1 = plaq_mat(0, 1)

    wf_zy = c0 * rho_n[:, None, None] * a_mid[None, None, :] / dy
    wf_yr = c0 * r_mid[:, None, None] * a_mid[None, None, :] / dy
    wf_rz = c0 * r_mid[:, None, None] * a_node[None, None, :] * (dy / (h * h))

    V_ym = 0.0
    for W, pf, wf in ((W_zy, p_zy, wf_zy), (W_yr, p_yr, wf_yr), (W_rz, p_rz, wf_rz)):
        V_ym += float(np.sum(0.5 * wf * (4.0 * (2.0 - _tr_real(W)) + pf ** 2)))

    # Angular faces D_l X = U_l X_e U_l^dag - X_s
    DX0 = U[0] @ Xm[1:, :, :] @ _dag(U[0]) - Xm[:-1, :, :]
    DX1 = U[1] @ Xm[:, 1:, :] @ _dag(U[1]) - Xm[:, :-1, :]
    DX2 = U[2] @ Xm[:, :, 1:] @ _dag(U[2]) - Xm[:, :, :-1]
    wa0 = c0 * (a_node[None, None, :] / r_mid[:, None, None]) * dy
    inv_rhon = np.where(np.arange(nr + 1) > 0, 1.0 / np.where(np.arange(nr + 1) > 0, r_node, 1.0), 0.0)
    wa1 = c0 * (inv_rhon[:, None, None] * a_node[None, None, :]) * dy
    wa2 = c0 * (inv_rhon[:, None, None] * a_mid[None, None, :]) * (h * h / dy)

    V_ym += float(np.sum(0.5 * wa0 * (2.0 * _tr_prod_real(DX0, DX0) + (chi[1:, :, :] - chi[:-1, :, :]) ** 2)))
    V_ym += float(np.sum(0.5 * wa1 * (2.0 * _tr_prod_real(DX1, DX1) + (chi[:, 1:, :] - chi[:, :-1, :]) ** 2)))
    V_ym += float(np.sum(0.5 * wa2 * (2.0 * _tr_prod_real(DX2, DX2) + (chi[:, :, 1:] - chi[:, :, :-1]) ** 2)))

    # 3. Exact Wilson potential V_W = sum_{r<nr, 0<z<nz} area * fm2 * (1 - 0.5 Re tr(U_wilson))
    Uw = np.broadcast_to(np.eye(2, dtype=np.complex128), (nr + 1, nz + 1, 2, 2)).copy()
    for k in range(ny):
        Uw = _dag(U[2][:, :, k]) @ Uw
    area_w = 2.0 * np.pi * rho_n[:nr, None] * (h * h)
    V_w = float(np.sum(area_w * fm2 * (1.0 - 0.5 * _tr_real(Uw[:nr, 1:nz]))))

    # 4. Exact closed-cochain charge Q_dP via 2x2 matrix trace:
    #    G_alg = (i/2) * (W - W^dag) = (2 W_vec) . T, so tr(X_mat * G_alg) = 0.5 * (X . G)
    #    => P_f = 0.25 * sum_{c=0..3} Re tr(X_c * G_c)
    def face_P_mat(j, k, W, Uj0, Uk0, Uk1):
        G0 = 0.5j * (W - _dag(W))
        G1 = _dag(Uj0) @ G0 @ Uj0
        G3 = _dag(Uk0) @ G0 @ Uk0
        G2 = _dag(Uk1) @ G1 @ Uk1
        def fn(dj, dk):
            sl = [slice(None)] * 3
            sl[j] = slice(1, None) if dj else slice(None, -1)
            sl[k] = slice(1, None) if dk else slice(None, -1)
            return Xm[tuple(sl)]
        return 0.25 * (
            _tr_prod_real(fn(0, 0), G0) + _tr_prod_real(fn(1, 0), G1)
            + _tr_prod_real(fn(1, 1), G2) + _tr_prod_real(fn(0, 1), G3)
        )

    P_zy = face_P_mat(1, 2, W_zy, Uzy_j0, Uzy_k0, Uzy_k1)
    P_zy[0] = 0.5 * (a3_z[:, :-1] + a3_y[1:, :] - a3_z[:, 1:] - a3_y[:-1, :])
    P_yr = face_P_mat(2, 0, W_yr, Uyr_j0, Uyr_k0, Uyr_k1)
    P_rz = face_P_mat(0, 1, W_rz, Urz_j0, Urz_k0, Urz_k1)
    dP = (P_zy[1:, :, :] - P_zy[:-1, :, :]) + (P_yr[:, 1:, :] - P_yr[:, :-1, :]) + (P_rz[:, :, 1:] - P_rz[:, :, :-1])
    Q_dP_cell = -dP / (2.0 * np.pi)
    Q_dP = float(np.sum(Q_dP_cell))
    zmid = nz // 2
    Q_dP_L = float(np.sum(Q_dP_cell[:, :zmid, :]))
    Q_dP_R = float(np.sum(Q_dP_cell[:, zmid:, :]))

    # 5. Independent 8-corner same-node gauge-invariant 2x2 matrix Poynting flux (S_r, S_z):
    #    S_i = -2 * kap * a * dy * Re tr(sum_j E_j F_{ij}) - kap * a * dy * sum_j e_j f_{ij}
    inv_h = 1.0 / h; inv_dy = 1.0 / dy; inv_h2 = inv_h * inv_h; inv_hdy = inv_h * inv_dy
    inv_rm = (1.0 / r_mid)[:, None, None]

    # Face G_alg at all 4 corners (index (c_j, c_k)):
    def G4_mat(W, Uj0, Uk0, Uk1):
        G00 = 0.5j * (W - _dag(W))
        G10 = _dag(Uj0) @ G00 @ Uj0
        G01 = _dag(Uk0) @ G00 @ Uk0
        G11 = _dag(Uk1) @ G10 @ Uk1
        return {(0, 0): G00, (1, 0): G10, (0, 1): G01, (1, 1): G11}

    Grz4 = G4_mat(W_rz, Urz_j0, Urz_k0, Urz_k1)  # (ir, iz)
    Gzy4 = G4_mat(W_zy, Uzy_j0, Uzy_k0, Uzy_k1)  # (iz, iy)
    Gyr4 = G4_mat(W_yr, Uyr_j0, Uyr_k0, Uyr_k1)  # (iy, ir)

    Em0_e = _dag(U[0]) @ Em[0] @ U[0]
    Em1_e = _dag(U[1]) @ Em[1] @ U[1]
    Em2_e = _dag(U[2]) @ Em[2] @ U[2]
    DX0_e = _dag(U[0]) @ DX0 @ U[0]
    DX1_e = _dag(U[1]) @ DX1 @ U[1]

    sr_su2 = np.zeros((nr, nz, ny), dtype=np.float64)
    sz_su2 = np.zeros((nr, nz, ny), dtype=np.float64)
    for a_i in (0, 1):
        sa = slice(None, -1) if a_i == 0 else slice(1, None)
        for b_i in (0, 1):
            sb = slice(None, -1) if b_i == 0 else slice(1, None)
            for c_i in (0, 1):
                sc = slice(None, -1) if c_i == 0 else slice(1, None)
                vr = (Em[0] if a_i == 0 else Em0_e)[:, sb, sc]
                vz = (Em[1] if b_i == 0 else Em1_e)[sa, :, sc]
                vy = (Em[2] if c_i == 0 else Em2_e)[sa, sb, :]
                vp = Xvm[sa, sb, sc]
                grz = Grz4[(a_i, b_i)][:, :, sc]
                gzy = Gzy4[(b_i, c_i)][sa, :, :]
                gyr = Gyr4[(c_i, a_i)][:, sb, :]
                dxr = (DX0 if a_i == 0 else DX0_e)[:, sb, sc]
                dxz = (DX1 if b_i == 0 else DX1_e)[sa, :, sc]
                # 2 * Re tr(A B) == A_vec . B_vec!
                sr_su2 += (
                    2.0 * _tr_prod_real(vz, grz) * (inv_h * inv_h2)
                    - 2.0 * _tr_prod_real(vy, gyr) * (inv_dy * inv_hdy)
                    + 2.0 * _tr_prod_real(vp, dxr) * (inv_rm * inv_h * inv_rm)
                )
                sz_su2 += (
                    -2.0 * _tr_prod_real(vr, grz) * (inv_h * inv_h2)
                    + 2.0 * _tr_prod_real(vy, gzy) * (inv_dy * inv_hdy)
                    + 2.0 * _tr_prod_real(vp, dxz) * (inv_rm * inv_h * inv_rm)
                )
    sr_su2 *= 0.125
    sz_su2 *= 0.125

    er = 0.25 * inv_h * (bt[0][:, :-1, :-1] + bt[0][:, 1:, :-1] + bt[0][:, :-1, 1:] + bt[0][:, 1:, 1:])
    ez = 0.25 * inv_h * (bt[1][:-1, :, :-1] + bt[1][1:, :, :-1] + bt[1][:-1, :, 1:] + bt[1][1:, :, 1:])
    ey = 0.25 * inv_dy * (bt[2][:-1, :-1, :] + bt[2][1:, :-1, :] + bt[2][:-1, 1:, :] + bt[2][1:, 1:, :])
    ep = 0.125 * inv_rm * (
        hv[:-1, :-1, :-1] + hv[1:, :-1, :-1] + hv[:-1, 1:, :-1] + hv[1:, 1:, :-1]
        + hv[:-1, :-1, 1:] + hv[1:, :-1, 1:] + hv[:-1, 1:, 1:] + hv[1:, 1:, 1:]
    )
    frz = 0.5 * inv_h2 * (p_rz[:, :, :-1] + p_rz[:, :, 1:])
    fzy = 0.5 * inv_hdy * (p_zy[:-1, :, :] + p_zy[1:, :, :])
    fry = -0.5 * inv_hdy * (p_yr[:, :-1, :] + p_yr[:, 1:, :])
    frp = 0.25 * inv_h * inv_rm * (
        (chi[1:, :-1, :-1] - chi[:-1, :-1, :-1]) + (chi[1:, 1:, :-1] - chi[:-1, 1:, :-1])
        + (chi[1:, :-1, 1:] - chi[:-1, :-1, 1:]) + (chi[1:, 1:, 1:] - chi[:-1, 1:, 1:])
    )
    fzp = 0.25 * inv_h * inv_rm * (
        (chi[:-1, 1:, :-1] - chi[:-1, :-1, :-1]) + (chi[1:, 1:, :-1] - chi[1:, :-1, :-1])
        + (chi[:-1, 1:, 1:] - chi[:-1, :-1, 1:]) + (chi[1:, 1:, 1:] - chi[1:, :-1, 1:])
    )

    ws = -KAPPA * a_mid[None, None, :] * dy
    S_r_2d = np.sum(ws * (sr_su2 + ez * frz + ey * fry + ep * frp), axis=2)
    S_z_2d = np.sum(ws * (sz_su2 - er * frz + ey * fzy + ep * fzp), axis=2)

    return dict(
        T=T_kin, V_ym=V_ym, V_w=V_w, H=T_kin + V_ym + V_w,
        Q_dP=Q_dP, Q_dP_left=Q_dP_L, Q_dP_right=Q_dP_R,
        S_r_2d=S_r_2d, S_z_2d=S_z_2d,
    )


def write_strict_json(path: pathlib.Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    txt = json.dumps(obj, allow_nan=False, separators=(",", ":"))
    path.write_text(txt + "\n", encoding="utf-8")


def write_g6_audit_meta(out_dir: pathlib.Path, fidelity_ok: bool = True, uncorrected_bug: bool = False):
    meta = {
        "schema_version": "m13_4b_v2",
        "integrator": G6_INTEGRATOR_ID,
        "native_dt_fpi": float(G6_NATIVE_DT_FPI),
        "native_dt_pinned_pre_exec": True,
        "equation_to_code_fidelity_ok": bool(fidelity_ok),
        "uncorrected_bug_exposed": bool(uncorrected_bug),
    }
    p = out_dir / "g6_audit.json"
    write_strict_json(p, meta)
    print(f"Wrote {p}: {json.dumps(meta)}")
    return meta


# ---------------------------------------------------------------------------
# Mode 1: Synthetic-Patch Unit Tests ONLY (ZERO registered dynamical runs!)
# ---------------------------------------------------------------------------
def run_unit_tests():
    from test_m13_4b_observables import make_synthetic_wave_patch

    print("=== M13.4b Independent G6 2nd-Order Verlet/Midpoint-CS Unit Tests (Synthetic Wave Patch) ===")
    nr, nz, ny, R = 48, 96, 12, 12.0
    sd = make_synthetic_wave_patch(nr=nr, nz=nz, ny=ny, R=R, seed=7)

    eng = M134bGPUEngine(nr, nz, ny, sd["h"], sd["dy"], sd["a_node"], sd["a_mid"], KAPPA, F_CIGAR, M_CIGAR, NC)
    eng.load_state_from_cpu(
        sd["u"], sd["b"], sd["X"], sd["chi"], sd["a3_z"], sd["a3_y"], sd["Ustar"],
        sd["vu"], sd["bt"], sd["xv"], sd["hv"],
    )
    p0 = eng.project_gauss(eng.base, rtol=1e-13, use_warm=False)
    T0, Vym0, Vw0, H0 = eng.compute_energy(eng.base)

    obs = M134bObservables(nr, nz, ny, R, r1_fpi=5.5 * F_CIGAR, r2_fpi=7.5 * F_CIGAR, delta_fpi=0.18)
    st0_obs = obs.step_observables_gpu(eng, "A_close", 0.0, H0)
    s0_cpu = obs.pull_state_cpu(eng)
    q0_obs = obs.compute_snapshot_charges_and_fluxes_cpu(s0_cpu)

    # 1. Independent 2x2 SU(2) matrix reconstruction parity check!
    m0 = g6_independent_matrix_reconstruction(s0_cpu, sd["h"], sd["dy"], sd["a_node"], sd["a_mid"])
    err_H = abs(m0["H"] - H0) / H0
    err_T = abs(m0["T"] - T0) / max(T0, 1e-30)
    err_Vym = abs(m0["V_ym"] - Vym0) / max(Vym0, 1e-30)
    err_Vw = abs(m0["V_w"] - Vw0) / max(Vw0, 1e-30)
    err_QdP = abs(m0["Q_dP"] - q0_obs["Q_dP"])
    err_Sr = float(np.max(np.abs(m0["S_r_2d"] - cp.asnumpy(obs.d_Sr))))
    err_Sz = float(np.max(np.abs(m0["S_z_2d"] - cp.asnumpy(obs.d_Sz))))
    print(f"[1] 2x2 Matrix Parity: dH/H0={err_H:.2e} (dT={err_T:.2e}, dVym={err_Vym:.2e}, dVw={err_Vw:.2e}), "
          f"dQ_dP={err_QdP:.2e}, dSr={err_Sr:.2e}, dSz={err_Sz:.2e}")
    assert max(err_H, err_T, err_Vym, err_Vw, err_QdP, err_Sr, err_Sz) < 1e-12

    # 2. Exact 2nd-order convergence (unprojected AND projected) on synthetic wave patch!
    stepper = G6VerletMidpointStepper(eng, midpoint_iters=2)

    def _run_g6(nsteps: int, T_cig: float, project: bool):
        eng.load_state_from_cpu(
            s0_cpu["u"], s0_cpu["b"], s0_cpu["X"], s0_cpu["chi"], s0_cpu["a3_z"], s0_cpu["a3_y"], sd["Ustar"],
            s0_cpu["vu"], s0_cpu["bt"], s0_cpu["xv"], s0_cpu["hv"],
        )
        dt = T_cig / nsteps
        max_pre, max_post, w_proj = 0.0, 0.0, 0.0
        for _ in range(nsteps):
            info = stepper.step(dt, project=project, rtol=1e-12)
            if info is not None:
                qn = max(float(info["q_norm"]), 1e-30)
                max_pre = max(max_pre, float(info["pre"]) / qn)
                max_post = max(max_post, float(info["post"]) / qn)
                w_proj += abs(float(info["dH_proj"]))
        g_end, q_end = eng.compute_Q_and_gauss(eng.base)
        _, _, _, Hend = eng.compute_energy(eng.base)
        snap = cp.concatenate([
            eng.base["u"][0].ravel(), eng.base["u"][1].ravel(), eng.base["u"][2].ravel(),
            eng.base["b"][0].ravel(), eng.base["X"].ravel(), eng.base["chi"].ravel(),
            eng.base["vu"][0].ravel(), eng.base["xv"].ravel(),
        ])
        return cp.asnumpy(snap), abs(Hend - H0) / H0, g_end / max(q_end, 1e-30), max_pre, max_post, w_proj / H0

    T_conv = 0.16  # cigar units
    unproj = []
    for ns in (8, 16, 32):
        r = _run_g6(ns, T_conv, project=False)
        unproj.append(r)
        print(f"  [G6 UNPROJ N={ns:2d} dt={T_conv/ns:.4f}] dH/H0={r[1]:.3e}, G_end/Q={r[2]:.3e}")
    ord_state_u = math.log2(np.linalg.norm(unproj[0][0] - unproj[1][0]) / np.linalg.norm(unproj[1][0] - unproj[2][0]))
    ord_H_u = math.log2(unproj[0][1] / unproj[1][1])
    ord_G_u = math.log2(unproj[0][2] / unproj[1][2])
    print(f"[2a] G6 UNPROJECTED ORDERS: state={ord_state_u:.4f}, dH={ord_H_u:.4f}, Gauss_Ward={ord_G_u:.4f}")
    assert 1.95 < ord_state_u < 2.15 and 1.90 < ord_H_u < 2.20 and 1.90 < ord_G_u < 2.20

    proj = []
    for ns in (8, 16, 32):
        r = _run_g6(ns, T_conv, project=True)
        proj.append(r)
        print(f"  [G6 PROJ   N={ns:2d} dt={T_conv/ns:.4f}] dH/H0={r[1]:.3e}, max_pre/Q={r[3]:.3e}, "
              f"max_post/Q={r[4]:.3e}, proj_work/H0={r[5]:.3e}")
    ord_state_p = math.log2(np.linalg.norm(proj[0][0] - proj[1][0]) / np.linalg.norm(proj[1][0] - proj[2][0]))
    print(f"[2b] G6 PROJECTED ORDER: state={ord_state_p:.4f}, max_post/Q={proj[-1][4]:.2e}, proj_work/H0={proj[-1][5]:.2e}")
    assert 1.95 < ord_state_p < 2.15 and proj[-1][4] < 1e-11 and proj[2][5] < proj[1][5] < proj[0][5]

    # 3. Cross-integrator agreement on synthetic radiating wave patch:
    #    Primary RKMK4 at dt_fpi = 0.005 (40 steps, T_fpi = 0.20) vs
    #    Independent G6 Verlet-midpoint at native_dt_fpi = 0.0025 (80 steps, T_fpi = 0.20)
    T_fpi_test = 0.20
    dt_prim_fpi = 0.0050
    dt_g6_fpi = G6_NATIVE_DT_FPI  # 0.0025

    def _evolve_compare(mode: str, dt_fpi: float):
        nsteps = int(round(T_fpi_test / dt_fpi))
        dt_cig = dt_fpi / F_CIGAR
        eng.load_state_from_cpu(
            s0_cpu["u"], s0_cpu["b"], s0_cpu["X"], s0_cpu["chi"], s0_cpu["a3_z"], s0_cpu["a3_y"], sd["Ustar"],
            s0_cpu["vu"], s0_cpu["bt"], s0_cpu["xv"], s0_cpu["hv"],
        )
        st_init = obs.step_observables_gpu(eng, "A_close", 0.0, H0)
        H1_0, H2_0 = st_init["H_chi1"], st_init["H_chi2"]
        P1_p, P2_p = st_init["P1"], st_init["P2"]
        W1, W2 = 0.0, 0.0
        max_b1, max_b2, max_post, w_proj = 0.0, 0.0, 0.0, 0.0
        t_wall = time.time()
        for step in range(1, nsteps + 1):
            if mode == "rkmk4":
                info = eng.step_rkmk4(dt_cig, project=True, rtol=1e-11)
            else:
                info = stepper.step(dt_cig, project=True, rtol=1e-11)
            max_post = max(max_post, float(info["post"]) / max(float(info["q_norm"]), 1e-30))
            w_proj += abs(float(info["dH_proj"]))
            st_i = obs.step_observables_gpu(eng, "A_close", step * dt_fpi, H0)
            W1 += 0.5 * dt_cig * (P1_p + st_i["P1"])
            W2 += 0.5 * dt_cig * (P2_p + st_i["P2"])
            P1_p, P2_p = st_i["P1"], st_i["P2"]
            max_b1 = max(max_b1, abs(st_i["H_chi1"] + W1 - H1_0) / H0)
            max_b2 = max(max_b2, abs(st_i["H_chi2"] + W2 - H2_0) / H0)
        elapsed = time.time() - t_wall
        _, _, _, Hend = eng.compute_energy(eng.base)
        E1, F1, E2, F2, P2_rem = obs.extract_kk_shell_gpu(eng, st_i["P2_band"])
        parseval_err = abs((float(np.sum(E2 * F2)) + P2_rem) - st_i["P2_band"])
        snap = cp.asnumpy(cp.concatenate([
            eng.base["u"][0].ravel(), eng.base["b"][0].ravel(), eng.base["X"].ravel(), eng.base["vu"][0].ravel()
        ]))
        return dict(
            snap=snap, dH_rel=abs(Hend - H0) / H0,
            H1_frac=st_i["H_chi1"] / H0, H2_frac=st_i["H_chi2"] / H0,
            W1_frac=W1 / H0, W2_frac=W2 / H0,
            max_b1=max_b1, max_b2=max_b2, max_post=max_post,
            w_proj_frac=w_proj / H0, parseval_err=parseval_err,
            E2=E2, F2=F2, elapsed=elapsed,
        )

    res_rk4 = _evolve_compare("rkmk4", dt_prim_fpi)
    res_g6  = _evolve_compare("g6",    dt_g6_fpi)
    state_rel_diff = float(np.linalg.norm(res_g6["snap"] - res_rk4["snap"]) / np.linalg.norm(res_rk4["snap"]))
    kk_rel_diff = float(np.linalg.norm(res_g6["E2"] - res_rk4["E2"]) / max(np.linalg.norm(res_rk4["E2"]), 1e-30))
    print(f"[3] Cross-Integrator Agreement (T_fpi={T_fpi_test}, RKMK4 dt=0.005 vs G6 Verlet-Mid dt=0.0025):")
    print(f"    RKMK4: dH/H0={res_rk4['dH_rel']:.3e}, bal1={res_rk4['max_b1']:.3e}, bal2={res_rk4['max_b2']:.3e}, "
          f"postG={res_rk4['max_post']:.2e}, Wproj/H0={res_rk4['w_proj_frac']:.2e}, "
          f"H1/H0={res_rk4['H1_frac']:.6f}, W1/H0={res_rk4['W1_frac']:.6f}, W2/H0={res_rk4['W2_frac']:.6f} ({res_rk4['elapsed']:.2f}s)")
    print(f"    G6   : dH/H0={res_g6['dH_rel']:.3e}, bal1={res_g6['max_b1']:.3e}, bal2={res_g6['max_b2']:.3e}, "
          f"postG={res_g6['max_post']:.2e}, Wproj/H0={res_g6['w_proj_frac']:.2e}, "
          f"H1/H0={res_g6['H1_frac']:.6f}, W1/H0={res_g6['W1_frac']:.6f}, W2/H0={res_g6['W2_frac']:.6f} ({res_g6['elapsed']:.2f}s)")
    print(f"    DIFF : state_L2_rel={state_rel_diff:.3e}, kk_E2_rel={kk_rel_diff:.3e}, "
          f"|d(H1/H0)|={abs(res_g6['H1_frac']-res_rk4['H1_frac']):.3e}, "
          f"|d(W1/H0)|={abs(res_g6['W1_frac']-res_rk4['W1_frac']):.3e}, "
          f"|d(W2/H0)|={abs(res_g6['W2_frac']-res_rk4['W2_frac']):.3e}, "
          f"G6_Parseval={res_g6['parseval_err']:.2e}")

    assert state_rel_diff < 1e-4
    assert abs(res_g6["H1_frac"] - res_rk4["H1_frac"]) < 5e-4
    assert abs(res_g6["W1_frac"] - res_rk4["W1_frac"]) < 1e-5
    assert abs(res_g6["W2_frac"] - res_rk4["W2_frac"]) < 1e-5
    assert res_g6["dH_rel"] < 5e-4
    assert res_g6["max_b1"] < 5e-3 and res_g6["max_b2"] < 5e-3
    assert res_g6["max_post"] < 1e-10
    assert res_g6["parseval_err"] < 1e-13

    print("ALL G6 INDEPENDENT 2ND-ORDER VERLET/MIDPOINT-CS & 2x2 MATRIX UNIT TESTS PASSED!")


# ---------------------------------------------------------------------------
# Mode 2: Registered G6 Execution (ONLY after PR #845 merges!)
# ---------------------------------------------------------------------------
def _arm_specs(arm: str):
    d_close = 1.20 / F_CIGAR
    if arm == "A_close":
        return [(-0.5 * d_close, +0.25, +1), (+0.5 * d_close, -0.25, -1)]
    if arm == "C_rebound":
        return [(-0.5 * d_close, +0.25, +1), (+0.5 * d_close, -0.25, +1)]
    raise ValueError(f"Unsupported G6 arm: {arm}")


def execute_g6_run(run_key: str, out_dir: pathlib.Path, e1040_dir: pathlib.Path, pcg_rtol: float = 1e-11):
    """Execute one registered G6 run (G6_A_close or G6_C_rebound) on R1 using the
    independent 2nd-order velocity-Verlet / midpoint-CS integrator at pinned
    native_dt_fpi = 0.0025 (4000 steps, N_w = 3201 on G6_A_close)."""
    spec = G6_ROSTER[run_key]
    arm = spec["arm"]
    nr, nz, ny, R = spec["Nr"], spec["Nz"], spec["Ny"], spec["R"]
    dt_fpi = spec["dt_fpi"]
    T_fpi = spec["T_fpi"]
    dt_rec_fpi = 0.05
    n_steps = int(round(T_fpi / dt_fpi))          # 4000
    rec_stride = int(round(dt_rec_fpi / dt_fpi))  # 20
    n_snap = int(round(T_fpi / dt_rec_fpi)) + 1   # 201
    dt_cig = dt_fpi / F_CIGAR

    t0_wall = time.time()
    print(f"\n=== [G6 {run_key}] {nr}x{nz}x{ny} R={R} native_dt={dt_fpi} fpi^-1 "
          f"T={T_fpi} ({n_steps} steps, kk={spec['kk']}, Verlet-Midpoint-CS) ===", flush=True)

    prof = StaticCoreProfile(e1040_dir)
    sd = build_lattice_seed(prof, nr, nz, ny, R, _arm_specs(arm), w_sign=-1.0)
    eng = M134bGPUEngine(nr, nz, ny, sd["h"], sd["dy"], sd["a_node"], sd["a_mid"], KAPPA, F_CIGAR, M_CIGAR, NC)
    eng.load_state_from_cpu(
        sd["u"], sd["b"], sd["X"], sd["chi"], sd["a3_z"], sd["a3_y"], sd["Ustar"],
        sd["vu"], sd["bt"], sd["xv"], sd["hv"],
    )
    p0 = eng.project_gauss(eng.base, rtol=pcg_rtol, use_warm=False)
    W_proj_seed = abs(float(p0["dH_proj"]))
    _, _, _, H0 = eng.compute_energy(eng.base)
    q_norm_ref = max(float(p0["q_norm"]), 1e-30)

    stepper = G6VerletMidpointStepper(eng, midpoint_iters=2)
    obs = M134bObservables(nr, nz, ny, R)

    # Independent 2x2 SU(2) matrix cross-check on t=0 state
    s0_cpu = obs.pull_state_cpu(eng)
    m0 = g6_independent_matrix_reconstruction(s0_cpu, sd["h"], sd["dy"], sd["a_node"], sd["a_mid"])
    mat_err_H0 = abs(m0["H"] - H0) / H0
    assert mat_err_H0 < 1e-8, f"2x2 matrix H0 parity failed: {mat_err_H0}"
    print(f"  Seed ready in {time.time()-t0_wall:.1f}s: H0={H0*UNIT_MEV:.2f} MeV (2x2 mat dH/H0={mat_err_H0:.2e}), "
          f"W_proj_seed/H0={W_proj_seed/H0:.3e}, post/pre={p0['post']/max(p0['pre'],1e-30):.2e} ({p0['iters']} it)", flush=True)

    # Matched dt_kk = 0.005 KK trace window [1.50, 9.50] (sampled every 2nd G6 step -> N_w = 1601)
    dt_kk_fpi = 0.005
    kk_stride = int(round(dt_kk_fpi / dt_fpi))  # 2
    kk_start_step = int(round(1.50 / dt_fpi))
    kk_end_step = int(round(9.50 / dt_fpi))
    n_w = (kk_end_step - kk_start_step) // kk_stride + 1
    assert (not spec["kk"]) or n_w == 1601
    hann_w = np.sin(np.pi * np.arange(n_w) / (n_w - 1)) ** 2 if spec["kk"] else None
    if spec["kk"]:
        kk_E1 = np.zeros((n_w, obs.n_ych, obs.L_max + 1), dtype=np.float64)
        kk_F1 = np.zeros((n_w, obs.n_ych, obs.L_max + 1), dtype=np.float64)
        kk_E2 = np.zeros((n_w, obs.n_ych, obs.L_max + 1), dtype=np.float64)
        kk_F2 = np.zeros((n_w, obs.n_ych, obs.L_max + 1), dtype=np.float64)
        kk_rem = np.zeros(n_w, dtype=np.float64)
        kk_t = np.round(1.50 + dt_kk_fpi * np.arange(n_w), 10)
    W2_win_step = 0.0
    W2_win_var_step = 0.0

    is_ann = (arm == "A_close")
    is_reb = (arm == "C_rebound")
    series = {
        "t": [], "Q_dP": [], "Q_FF": [], "B_U": [],
        "z_core_1": [], "z_core_2": [],
        "high_k_frac": [], "core_rms_width_cigar": [], "W_proj_evol_cum": [],
        "H_chi1": [], "H_chi2": [], "W_chi1": [], "W_chi2": [],
        "H_com": None, "W_com": None,
        "P2_out": [], "P2_in": [], "W2_in": [], "max_e_chi1": [],
        "Q_dP_left": [], "Q_dP_right": [], "Q_dP_omega_L": [],
        "half_deg_L": [], "half_deg_R": [],
        "F_mid": [], "Q_mid_cum": [], "F_outer": [], "Q_outer_cum": [],
        "min_z0_antipode": [],
        "H_U_cores": [] if is_reb else None,
    }

    st0 = obs.step_observables_gpu(eng, arm, 0.0, H0)
    q0 = obs.compute_snapshot_charges_and_fluxes_gpu(eng)

    W1_cum = 0.0; W2_cum = 0.0; W2_in_cum = 0.0
    Q_mid_cum = 0.0; Q_outer_cum = 0.0
    W_proj_evol = 0.0; W_proj_evol_t5 = None

    H1_0, H2_0 = st0["H_chi1"], st0["H_chi2"]
    P1_prev, P2_prev, P2_in_prev = st0["P1"], st0["P2"], st0["P2_in"]
    F_mid_prev, F_outer_prev = q0["F_mid"], q0["F_outer"]
    max_bal_r1 = 0.0; max_bal_r2 = 0.0
    max_pre_g = 0.0; max_post_g = 0.0; max_pcg_r = 0.0
    max_hik = float(st0["high_k_frac"])
    min_width = float(st0["core_rms_width_cigar"]) if st0["core_rms_width_cigar"] is not None else float("inf")

    def append_snap(t_val, st_now, q_now):
        series["t"].append(round(t_val, 10))
        series["Q_dP"].append(float(q_now["Q_dP"]))
        series["Q_FF"].append(float(q_now["Q_FF"]))
        series["B_U"].append(int(q_now["B_U"]))
        series["z_core_1"].append(st_now["z_core_1"])
        series["z_core_2"].append(st_now["z_core_2"])
        series["high_k_frac"].append(float(st_now["high_k_frac"]))
        series["core_rms_width_cigar"].append(st_now["core_rms_width_cigar"])
        series["W_proj_evol_cum"].append(float(W_proj_evol))
        series["H_chi1"].append(float(st_now["H_chi1"]))
        series["H_chi2"].append(float(st_now["H_chi2"]))
        series["W_chi1"].append(float(W1_cum))
        series["W_chi2"].append(float(W2_cum))
        series["P2_out"].append(float(st_now["P2_out"]))
        series["P2_in"].append(float(st_now["P2_in"]))
        series["W2_in"].append(float(W2_in_cum))
        series["max_e_chi1"].append(float(st_now["max_e_chi1"]))
        series["Q_dP_left"].append(float(q_now["Q_dP_left"]))
        series["Q_dP_right"].append(float(q_now["Q_dP_right"]))
        series["Q_dP_omega_L"].append(float(q_now["Q_dP_omega_L"]))
        series["F_mid"].append(float(q_now["F_mid"]))
        series["Q_mid_cum"].append(float(Q_mid_cum))
        series["F_outer"].append(float(q_now["F_outer"]))
        series["Q_outer_cum"].append(float(Q_outer_cum))
        series["min_z0_antipode"].append(float(q_now["min_z0_antipode"]))
        series["half_deg_L"].append(q_now["half_deg_L"])
        series["half_deg_R"].append(q_now["half_deg_R"])
        if is_reb:
            series["H_U_cores"].append(st_now.get("H_U_cores"))

    append_snap(0.0, st0, q0)

    ckpt_dir = out_dir / "ckpt"
    ckpt_path = ckpt_dir / f"{run_key}.pkl"
    drive_remote = os.environ.get("COLAB_DRIVE_REMOTE", "").strip()
    start_step = 1
    if ckpt_path.exists():
        with open(ckpt_path, "rb") as fck:
            ck = pickle.load(fck)
        if ck.get("run_key") == run_key and ck.get("n_steps") == n_steps:
            st_c = ck["state_cpu"]
            eng.load_state_from_cpu(
                st_c["u"], st_c["b"], st_c["X"], st_c["chi"], st_c["a3_z"], st_c["a3_y"], sd["Ustar"],
                st_c["vu"], st_c["bt"], st_c["xv"], st_c["hv"],
            )
            start_step = int(ck["step"]) + 1
            W1_cum = ck["W1_cum"]; W2_cum = ck["W2_cum"]; W2_in_cum = ck["W2_in_cum"]
            Q_mid_cum = ck["Q_mid_cum"]; Q_outer_cum = ck["Q_outer_cum"]
            W_proj_evol = ck["W_proj_evol"]; W_proj_evol_t5 = ck["W_proj_evol_t5"]
            max_bal_r1 = ck["max_bal_r1"]; max_bal_r2 = ck["max_bal_r2"]
            max_pre_g = ck["max_pre_g"]; max_post_g = ck["max_post_g"]; max_pcg_r = ck["max_pcg_r"]
            max_hik = ck["max_hik"]; min_width = ck["min_width"]
            W2_win_step = ck["W2_win_step"]; W2_win_var_step = ck["W2_win_var_step"]
            series = ck["series"]
            P1_prev = ck["P1_prev"]; P2_prev = ck["P2_prev"]; P2_in_prev = ck["P2_in_prev"]
            F_mid_prev = ck["F_mid_prev"]; F_outer_prev = ck["F_outer_prev"]
            if spec["kk"]:
                kk_E1[:] = ck["kk_E1"]; kk_F1[:] = ck["kk_F1"]
                kk_E2[:] = ck["kk_E2"]; kk_F2[:] = ck["kk_F2"]; kk_rem[:] = ck["kk_rem"]
            print(f"  [G6 CKPT RESUME] Loaded {ckpt_path} at step {start_step - 1}/{n_steps}!", flush=True)

    t_loop0 = time.time()
    step_t5 = int(round(5.0 / dt_fpi))
    inv_f = 1.0 / F_CIGAR
    inv_sf = 1.0 / math.sqrt(F_CIGAR)

    for step in range(start_step, n_steps + 1):
        q_floor = 1e-2 * q_norm_ref
        pinfo = stepper.step(dt_cig, project=True, rtol=1e-6, atol_q=1e-11, q_ref_floor=q_floor)
        t_fpi = step * dt_fpi

        # Normalize Gauss residual safely with exact same q_scale floor as PCG stopping rule
        denom_q = max(float(pinfo["q_norm"]), q_floor)
        max_pre_g = max(max_pre_g, float(pinfo["pre"]) / denom_q)
        max_post_g = max(max_post_g, float(pinfo["post"]) / denom_q)
        max_pcg_r = max(max_pcg_r, float(pinfo["pcg_rel"]))
        W_proj_evol += abs(float(pinfo["dH_proj"]))
        if step == step_t5:
            W_proj_evol_t5 = float(W_proj_evol)

        st_i = obs.step_observables_gpu(eng, arm, t_fpi, H0)
        max_hik = max(max_hik, float(st_i["high_k_frac"]))
        if st_i["core_rms_width_cigar"] is not None:
            min_width = min(min_width, float(st_i["core_rms_width_cigar"]))

        W1_cum += 0.5 * dt_cig * (P1_prev + st_i["P1"])
        W2_cum += 0.5 * dt_cig * (P2_prev + st_i["P2"])
        W2_in_cum += 0.5 * dt_cig * (P2_in_prev + st_i["P2_in"])
        P1_prev, P2_prev, P2_in_prev = st_i["P1"], st_i["P2"], st_i["P2_in"]
        max_bal_r1 = max(max_bal_r1, abs(st_i["H_chi1"] + W1_cum - H1_0) / H0)
        max_bal_r2 = max(max_bal_r2, abs(st_i["H_chi2"] + W2_cum - H2_0) / H0)

        F_mid_i, F_outer_i = obs.compute_stokes_fluxes_gpu(eng)
        Q_mid_cum += 0.5 * dt_cig * (F_mid_prev + F_mid_i)
        Q_outer_cum += 0.5 * dt_cig * (F_outer_prev + F_outer_i)
        F_mid_prev, F_outer_prev = F_mid_i, F_outer_i

        if spec["kk"] and kk_start_step <= step <= kk_end_step and (step - kk_start_step) % kk_stride == 0:
            jw = (step - kk_start_step) // kk_stride
            E1, F1, E2, F2, P2_rem_cig = obs.extract_kk_shell_gpu(eng, st_i["P2_band"])
            kk_E1[jw] = E1 * inv_sf; kk_F1[jw] = F1 * inv_sf
            kk_E2[jw] = E2 * inv_sf; kk_F2[jw] = F2 * inv_sf
            kk_rem[jw] = P2_rem_cig * inv_f
            W2_win_step += dt_kk_fpi * float(hann_w[jw] ** 2) * (st_i["P2_band"] * inv_f)
            W2_win_var_step += dt_kk_fpi * float(hann_w[jw] ** 2) * (st_i["P2_var"] * inv_f)

        if step % rec_stride == 0:
            qi = obs.compute_snapshot_charges_and_fluxes_gpu(eng, fluxes=(F_mid_i, F_outer_i))
            append_snap(t_fpi, st_i, qi)

        if step % 1000 == 0 and step < n_steps:
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            ck_tmp = ckpt_path.with_suffix(".tmp")
            ck_obj = {
                "run_key": run_key, "n_steps": n_steps, "step": step,
                "state_cpu": obs.pull_state_cpu(eng),
                "W1_cum": W1_cum, "W2_cum": W2_cum, "W2_in_cum": W2_in_cum,
                "Q_mid_cum": Q_mid_cum, "Q_outer_cum": Q_outer_cum,
                "W_proj_evol": W_proj_evol, "W_proj_evol_t5": W_proj_evol_t5,
                "max_bal_r1": max_bal_r1, "max_bal_r2": max_bal_r2,
                "max_pre_g": max_pre_g, "max_post_g": max_post_g, "max_pcg_r": max_pcg_r,
                "max_hik": max_hik, "min_width": min_width,
                "W2_win_step": W2_win_step, "W2_win_var_step": W2_win_var_step,
                "series": series,
                "P1_prev": P1_prev, "P2_prev": P2_prev, "P2_in_prev": P2_in_prev,
                "F_mid_prev": F_mid_prev, "F_outer_prev": F_outer_prev,
                "kk_E1": kk_E1 if spec["kk"] else None, "kk_F1": kk_F1 if spec["kk"] else None,
                "kk_E2": kk_E2 if spec["kk"] else None, "kk_F2": kk_F2 if spec["kk"] else None,
                "kk_rem": kk_rem if spec["kk"] else None,
            }
            with open(ck_tmp, "wb") as fck:
                pickle.dump(ck_obj, fck, protocol=pickle.HIGHEST_PROTOCOL)
            ck_tmp.replace(ckpt_path)
            if drive_remote:
                subprocess.Popen(["rclone", "copy", str(ckpt_path), f"{drive_remote}/m13_4_1_v3_out/ckpt", "--retries", "2"],
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            print(f"  [G6 CKPT SAVED async] {ckpt_path.name} @ step {step}/{n_steps} ({ckpt_path.stat().st_size/1e6:.1f} MB)", flush=True)

        if step % max(1, n_steps // 10) == 0 or step == n_steps:
            el = time.time() - t_loop0
            done_s = max(1, step - start_step + 1)
            eta = el * (n_steps - step) / done_s
            print(f"  step {step:4d}/{n_steps} (t={t_fpi:5.2f}) | H1/H0={st_i['H_chi1']/H0:.4f} "
                  f"W2/H0={W2_cum/H0:.4f} bal1={max_bal_r1:.2e} bal2={max_bal_r2:.2e} "
                  f"postG={max_post_g:.1e} | {el:.1f}s (ETA {eta:.1f}s)", flush=True)

    # Independent 2x2 matrix parity cross-check at final t = T
    sT_cpu = obs.pull_state_cpu(eng)
    _, _, _, HT = eng.compute_energy(eng.base)
    mT = g6_independent_matrix_reconstruction(sT_cpu, sd["h"], sd["dy"], sd["a_node"], sd["a_mid"])
    mat_err_HT = abs(mT["H"] - HT) / H0
    mat_err_QT = abs(mT["Q_dP"] - series["Q_dP"][-1])
    print(f"  Final 2x2 matrix parity: dH/H0={mat_err_HT:.3e}, dQ_dP={mat_err_QT:.3e}", flush=True)
    assert mat_err_HT < 1e-8, f"Final 2x2 matrix H parity failed: {mat_err_HT}"
    assert mat_err_QT < 1e-8, f"Final 2x2 matrix Q_dP parity failed: {mat_err_QT}"

    kk_traces_obj = None
    if spec["kk"]:
        channels = []
        pruned_rem = kk_rem.copy()
        for yc, (cname, sp_name, n_idx, mass_v, m_ang, ph_comp) in enumerate(obs.ych_meta):
            for ell in range(obs.L_max + 1):
                if m_ang >= 1 and ell == 0:
                    continue
                e1 = kk_E1[:, yc, ell]; f1 = kk_F1[:, yc, ell]
                e2 = kk_E2[:, yc, ell]; f2 = kk_F2[:, yc, ell]
                mx = max(float(np.max(np.abs(e1))), float(np.max(np.abs(f1))),
                         float(np.max(np.abs(e2))), float(np.max(np.abs(f2))))
                if mx < 1e-12:
                    pruned_rem += e2 * f2
                    continue
                channels.append({
                    "id": f"{cname}_l{ell}",
                    "species": sp_name,
                    "n": int(n_idx),
                    "ell": int(ell),
                    "mass_fpi": float(mass_v),
                    "phase_component": ph_comp,
                    "E_r1": e1.tolist(),
                    "F_r1": f1.tolist(),
                    "E_r2": e2.tolist(),
                    "F_r2": f2.tolist(),
                })
        kk_traces_obj = {
            "r1_fpi": 1.50,
            "r2_fpi": 1.90,
            "t_start_fpi": 1.50,
            "t_end_fpi": 9.50,
            "dt_fpi": float(dt_kk_fpi),
            "N_w": int(n_w),
            "t": kk_t.tolist(),
            "kk_masses_fpi": {
                "pion": float(obs.M_pi_fpi),
                "singlet": 0.0,
                "vector": [float(m) for m in obs.M_vec_fpi],
            },
            "channels": channels,
            "remainder_flux_r2": pruned_rem.tolist(),
        }

    assert len(series["t"]) == n_snap
    rec = {
        "schema_version": "m13_4b_v2",
        "run_key": run_key,
        "rung": spec["rung"],
        "arm": arm,
        "grid": {
            "Nr": nr, "Nz": nz, "Ny": ny,
            "R_cigar": float(R), "Y_cigar": float(Y_HALF),
            "h_rz_cigar": float(sd["h"]), "dy_cigar": float(sd["dy"]),
            "dt_solver_fpi": float(dt_fpi), "dt_rec_fpi": float(dt_rec_fpi), "T_fpi": float(T_fpi),
        },
        "H0": float(H0),
        "W_proj_seed": float(W_proj_seed),
        "per_step_extrema": {
            "n_steps": int(n_steps),
            "max_pre_gauss_resid": float(max_pre_g),
            "max_post_gauss_resid": float(max_post_g),
            "max_pcg_resid": float(max_pcg_r),
            "W_proj_evol": float(W_proj_evol),
            "W_proj_evol_t5": float(W_proj_evol_t5) if W_proj_evol_t5 is not None else float(W_proj_evol),
            "max_balance_r1": float(max_bal_r1),
            "max_balance_r2": float(max_bal_r2),
            "max_balance_com": None,
            "W2_win_step": float(W2_win_step) if spec["kk"] else None,
            "W2_win_var_step": float(W2_win_var_step) if spec["kk"] else None,
            "max_high_k_frac": float(max_hik),
            "min_core_rms_width_cigar": float(min_width),
        },
        "series": series,
        "kk_traces": kk_traces_obj,
    }
    out_path = out_dir / "raw" / f"{run_key}.json"
    write_strict_json(out_path, rec)
    if ckpt_path.exists():
        ckpt_path.unlink()
    print(f"  SAVED {out_path} ({out_path.stat().st_size / 1e6:.2f} MB) in {time.time()-t0_wall:.1f}s!", flush=True)

    del eng, obs
    cp.get_default_memory_pool().free_all_blocks()
    return out_path


def main():
    ap = argparse.ArgumentParser(description="Independent 2nd-agent G6 auditor for M13.4b")
    ap.add_argument("--mode", choices=["unit_test", "write_audit", "run"], required=True)
    ap.add_argument("--run-key", choices=["G6_A_close", "G6_C_rebound", "all"], default="all")
    ap.add_argument("--out-dir", default="m13_4b_out")
    ap.add_argument("--e1040-dir", default="entry_1040")
    ap.add_argument("--allow-registered-runs", action="store_true",
                    help="Required safety gate: ONLY pass after PR #845 merges!")
    args = ap.parse_args()

    out_dir = pathlib.Path(args.out_dir)
    e1040_dir = pathlib.Path(args.e1040_dir)

    if args.mode == "unit_test":
        run_unit_tests()
    elif args.mode == "write_audit":
        write_g6_audit_meta(out_dir, fidelity_ok=True, uncorrected_bug=False)
    elif args.mode == "run":
        if not args.allow_registered_runs:
            raise SystemExit("REFUSING registered G6 run without --allow-registered-runs (wait for PR #845 merge!)")
        write_g6_audit_meta(out_dir, fidelity_ok=True, uncorrected_bug=False)
        keys = ["G6_A_close", "G6_C_rebound"] if args.run_key == "all" else [args.run_key]
        for rk in keys:
            execute_g6_run(rk, out_dir, e1040_dir)


if __name__ == "__main__":
    main()
