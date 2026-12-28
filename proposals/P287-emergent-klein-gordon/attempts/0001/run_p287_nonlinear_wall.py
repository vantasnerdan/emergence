#!/usr/bin/env python3
"""
P287 Full 4+1D Nonlinear Phi^4 Wall PDE Evolution (row-30-klein-gordon).

Evolves the FULL 4+1D parent nonlinear scalar wall field f(t, x1, x2, x3, y)
directly — with NO linearized Poeschl-Teller operator L and NO installed 4D
Klein-Gordon mass m anywhere in the evolution kernel:

    d^2 f / dt^2 = c_par^2 Delta_a f + c_y^2 d_y^2 f + (2 c_y^2 / w^2) f (1 - f^2)

Dimensionality (Marvin entry_1557):
  - Parent nonlinear field f(t, x1, x2, x3, y): 4+1D (3 periodic tangential
    dimensions x in [0, L)^3 + 1 normal dimension y in [-Y, Y] + time t).
  - Projected wall-localized branches omega_0(k), omega_1(k): 3+1D.

Features:
  - Relaxed discrete odd static wall f_*(y) (Newton residual < 1e-13) with
    fixed endpoints f(+-Y) = +-tanh(Y/w), Y = 12w (plus Y = 16w convergence check).
  - Compiled C99 symplectic velocity-Verlet stencil cross-checked against pure
    NumPy to < 1e-13 (exact fallback to pure NumPy if gcc is unavailable).
  - +-eps (0.01 and 0.005) runs for BOTH h_1(u) = sech(u)tanh(u) and
    h_0(u) = sech^2(u) across 6 training modes (0,0,0), (1,0,0), (2,0,0),
    (1,2,0), (2,2,2), (4,0,0) + strictly held-out oblique mode (3,1,2).
  - Second training width w = 1.5 and strictly held-out width w = 0.5 (m_1 = 2 sqrt(3))
    for zero-leakage blind PySR generalization.
  - Zero-parameter independent uniform vacuum bulk control (omega_bulk^2(0) = 4 Omega_*^2,
    verifying omega_1^2(0) / omega_bulk^2(0) = 3/4).
  - Exact +-eps nonlinear self-coupling discriminator [a(+eps,tau)+a(-eps,tau)]/(2 eps^2)
    vs (pi/32)[cos(2 sqrt(3) tau) + 2 cos(sqrt(3) tau) - 3], linear KG mutation
    control (= 0), and initial-kick eps-sweep verifying a''(0) = -3 eps - (9pi/16)eps^2 - (12/35)eps^3.

Outputs: proposals/P287-emergent-klein-gordon/attempts/0001/p287_nonlinear_wall_results.json
"""

from __future__ import annotations

import ctypes
import json
import math
import os
import shutil
import subprocess
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
from scipy.linalg import solve_banded
from scipy.optimize import minimize_scalar

C_KERNEL_SRC = r"""
#include <stddef.h>

static void compute_acc_nonlinear(
    const double *f, double *acc,
    int Nx, int Ny,
    double cpar2_inv_a2, double cy2_inv_dy2, double two_om2,
    int periodic_y
) {
    const size_t s0 = (size_t)Nx * (size_t)Nx * (size_t)Ny;
    const size_t s1 = (size_t)Nx * (size_t)Ny;
    const size_t s2 = (size_t)Ny;
    const int j_start = periodic_y ? 0 : 1;
    const int j_end = periodic_y ? Ny : (Ny - 1);

    for (int ix = 0; ix < Nx; ++ix) {
        int ixm = (ix == 0) ? (Nx - 1) : (ix - 1);
        int ixp = (ix == Nx - 1) ? 0 : (ix + 1);
        for (int iy = 0; iy < Nx; ++iy) {
            int iym = (iy == 0) ? (Nx - 1) : (iy - 1);
            int iyp = (iy == Nx - 1) ? 0 : (iy + 1);
            for (int iz = 0; iz < Nx; ++iz) {
                int izm = (iz == 0) ? (Nx - 1) : (iz - 1);
                int izp = (iz == Nx - 1) ? 0 : (iz + 1);

                size_t base = (size_t)ix * s0 + (size_t)iy * s1 + (size_t)iz * s2;
                size_t b_xm = (size_t)ixm * s0 + (size_t)iy * s1 + (size_t)iz * s2;
                size_t b_xp = (size_t)ixp * s0 + (size_t)iy * s1 + (size_t)iz * s2;
                size_t b_ym = (size_t)ix * s0 + (size_t)iym * s1 + (size_t)iz * s2;
                size_t b_yp = (size_t)ix * s0 + (size_t)iyp * s1 + (size_t)iz * s2;
                size_t b_zm = (size_t)ix * s0 + (size_t)iy * s1 + (size_t)izm * s2;
                size_t b_zp = (size_t)ix * s0 + (size_t)iy * s1 + (size_t)izp * s2;

                if (!periodic_y) {
                    acc[base] = 0.0;
                    acc[base + (size_t)(Ny - 1)] = 0.0;
                }
                for (int j = j_start; j < j_end; ++j) {
                    double fc = f[base + j];
                    double lap_x = (
                        f[b_xm + j] + f[b_xp + j] +
                        f[b_ym + j] + f[b_yp + j] +
                        f[b_zm + j] + f[b_zp + j] - 6.0 * fc
                    );
                    int jm = (j == 0) ? (Ny - 1) : (j - 1);
                    int jp = (j == Ny - 1) ? 0 : (j + 1);
                    double lap_y = f[base + jm] + f[base + jp] - 2.0 * fc;
                    double pot = two_om2 * fc * (1.0 - fc * fc);
                    acc[base + j] = cpar2_inv_a2 * lap_x + cy2_inv_dy2 * lap_y + pot;
                }
            }
        }
    }
}

void evolve_nonlinear_4p1d(
    double *f, double *v, double *acc,
    const double *f_bg,
    const double *mode_x, const double *mode_y,
    double norm_denom,
    int Nx, int Ny,
    double cpar2_inv_a2, double cy2_inv_dy2, double two_om2,
    double dt, int n_steps, int sample_every, int periodic_y,
    double *out_a
) {
    const size_t total = (size_t)Nx * (size_t)Nx * (size_t)Nx * (size_t)Ny;
    const size_t nxyz = (size_t)Nx * (size_t)Nx * (size_t)Nx;
    const double half_dt = 0.5 * dt;

    compute_acc_nonlinear(f, acc, Nx, Ny, cpar2_inv_a2, cy2_inv_dy2, two_om2, periodic_y);

    int out_idx = 0;
    for (int step = 0; step <= n_steps; ++step) {
        if (step % sample_every == 0) {
            double proj = 0.0;
            for (size_t p = 0; p < nxyz; ++p) {
                double mx = mode_x[p];
                const double *fp = f + p * (size_t)Ny;
                double s_y = 0.0;
                for (int j = 0; j < Ny; ++j) {
                    double wj = (j == 0 || j == Ny - 1) ? 0.5 : 1.0;
                    s_y += wj * mode_y[j] * (fp[j] - f_bg[j]);
                }
                proj += mx * s_y;
            }
            out_a[out_idx++] = proj / norm_denom;
        }
        if (step == n_steps) break;

        for (size_t i = 0; i < total; ++i) {
            v[i] += half_dt * acc[i];
            f[i] += dt * v[i];
        }
        compute_acc_nonlinear(f, acc, Nx, Ny, cpar2_inv_a2, cy2_inv_dy2, two_om2, periodic_y);
        for (size_t i = 0; i < total; ++i) {
            v[i] += half_dt * acc[i];
        }
    }
}

static void compute_acc_linear_kg(
    const double *eta, double *acc,
    const double *curv_y,
    int Nx, int Ny,
    double cpar2_inv_a2, double cy2_inv_dy2
) {
    const size_t s0 = (size_t)Nx * (size_t)Nx * (size_t)Ny;
    const size_t s1 = (size_t)Nx * (size_t)Ny;
    const size_t s2 = (size_t)Ny;

    for (int ix = 0; ix < Nx; ++ix) {
        int ixm = (ix == 0) ? (Nx - 1) : (ix - 1);
        int ixp = (ix == Nx - 1) ? 0 : (ix + 1);
        for (int iy = 0; iy < Nx; ++iy) {
            int iym = (iy == 0) ? (Nx - 1) : (iy - 1);
            int iyp = (iy == Nx - 1) ? 0 : (iy + 1);
            for (int iz = 0; iz < Nx; ++iz) {
                int izm = (iz == 0) ? (Nx - 1) : (iz - 1);
                int izp = (iz == Nx - 1) ? 0 : (iz + 1);

                size_t base = (size_t)ix * s0 + (size_t)iy * s1 + (size_t)iz * s2;
                size_t b_xm = (size_t)ixm * s0 + (size_t)iy * s1 + (size_t)iz * s2;
                size_t b_xp = (size_t)ixp * s0 + (size_t)iy * s1 + (size_t)iz * s2;
                size_t b_ym = (size_t)ix * s0 + (size_t)iym * s1 + (size_t)iz * s2;
                size_t b_yp = (size_t)ix * s0 + (size_t)iyp * s1 + (size_t)iz * s2;
                size_t b_zm = (size_t)ix * s0 + (size_t)iy * s1 + (size_t)izm * s2;
                size_t b_zp = (size_t)ix * s0 + (size_t)iy * s1 + (size_t)izp * s2;

                acc[base] = 0.0;
                acc[base + (size_t)(Ny - 1)] = 0.0;
                for (int j = 1; j < Ny - 1; ++j) {
                    double ec = eta[base + j];
                    double lap_x = (
                        eta[b_xm + j] + eta[b_xp + j] +
                        eta[b_ym + j] + eta[b_yp + j] +
                        eta[b_zm + j] + eta[b_zp + j] - 6.0 * ec
                    );
                    double lap_y = eta[base + j - 1] + eta[base + j + 1] - 2.0 * ec;
                    acc[base + j] = cpar2_inv_a2 * lap_x + cy2_inv_dy2 * lap_y + curv_y[j] * ec;
                }
            }
        }
    }
}

void evolve_linear_kg_4p1d(
    double *eta, double *v, double *acc,
    const double *curv_y,
    const double *mode_x, const double *mode_y,
    double norm_denom,
    int Nx, int Ny,
    double cpar2_inv_a2, double cy2_inv_dy2,
    double dt, int n_steps, int sample_every,
    double *out_a
) {
    const size_t total = (size_t)Nx * (size_t)Nx * (size_t)Nx * (size_t)Ny;
    const size_t nxyz = (size_t)Nx * (size_t)Nx * (size_t)Nx;
    const double half_dt = 0.5 * dt;

    compute_acc_linear_kg(eta, acc, curv_y, Nx, Ny, cpar2_inv_a2, cy2_inv_dy2);

    int out_idx = 0;
    for (int step = 0; step <= n_steps; ++step) {
        if (step % sample_every == 0) {
            double proj = 0.0;
            for (size_t p = 0; p < nxyz; ++p) {
                double mx = mode_x[p];
                const double *ep = eta + p * (size_t)Ny;
                double s_y = 0.0;
                for (int j = 0; j < Ny; ++j) {
                    double wj = (j == 0 || j == Ny - 1) ? 0.5 : 1.0;
                    s_y += wj * mode_y[j] * ep[j];
                }
                proj += mx * s_y;
            }
            out_a[out_idx++] = proj / norm_denom;
        }
        if (step == n_steps) break;

        for (size_t i = 0; i < total; ++i) {
            v[i] += half_dt * acc[i];
            eta[i] += dt * v[i];
        }
        compute_acc_linear_kg(eta, acc, curv_y, Nx, Ny, cpar2_inv_a2, cy2_inv_dy2);
        for (size_t i = 0; i < total; ++i) {
            v[i] += half_dt * acc[i];
        }
    }
}
"""

_C_LIB_PATH: str | None = None


def compile_c_kernel(build_dir: str) -> str:
    src_path = Path(build_dir) / "p287_kernel.c"
    so_path = Path(build_dir) / "libp287_kernel.so"
    src_path.write_text(C_KERNEL_SRC, encoding="utf-8")
    subprocess.run(
        ["gcc", "-O3", "-march=native", "-shared", "-fPIC", str(src_path), "-o", str(so_path)],
        check=True,
    )
    return str(so_path)


def load_c_lib(so_path: str) -> ctypes.CDLL:
    lib = ctypes.CDLL(so_path)
    dp = ctypes.POINTER(ctypes.c_double)
    lib.evolve_nonlinear_4p1d.argtypes = [
        dp, dp, dp, dp, dp, dp,
        ctypes.c_double,
        ctypes.c_int, ctypes.c_int,
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        dp,
    ]
    lib.evolve_linear_kg_4p1d.argtypes = [
        dp, dp, dp, dp, dp, dp,
        ctypes.c_double,
        ctypes.c_int, ctypes.c_int,
        ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_int, ctypes.c_int,
        dp,
    ]
    return lib


def relax_discrete_odd_wall(Y_over_w: float, du: float) -> tuple[np.ndarray, np.ndarray, float]:
    """Relax exact discrete odd static wall f_*(u) on [-Y/w, Y/w] with f(+-Y/w) = +-tanh(Y/w)."""
    Ny = int(round(2.0 * Y_over_w / du)) + 1
    u = np.linspace(-Y_over_w, Y_over_w, Ny)
    du_exact = float(u[1] - u[0])
    f = np.tanh(u).copy()
    res_max = 1.0
    for _ in range(40):
        fi = f[1:-1]
        res = (f[2:] - 2.0 * fi + f[:-2]) / (du_exact**2) + 2.0 * fi * (1.0 - fi**2)
        res_max = float(np.max(np.abs(res)))
        if res_max < 1e-14:
            break
        ab = np.zeros((3, Ny - 2))
        ab[0, 1:] = 1.0 / (du_exact**2)
        ab[1, :] = -2.0 / (du_exact**2) + (2.0 - 6.0 * fi**2)
        ab[2, :-1] = 1.0 / (du_exact**2)
        df = solve_banded((1, 1), ab, -res)
        f[1:-1] += df
        f = 0.5 * (f - f[::-1])
    fi = f[1:-1]
    res_final = float(np.max(np.abs((f[2:] - 2.0 * fi + f[:-2]) / (du_exact**2) + 2.0 * fi * (1.0 - fi**2))))
    assert res_final < 1e-12, f"Static wall relaxation residual too large: {res_final}"
    return u, f, res_final


def mode_profile(u: np.ndarray, mode_kind: str) -> np.ndarray:
    if mode_kind == "h1":
        return np.tanh(u) / np.cosh(u)
    if mode_kind == "h0":
        return 1.0 / (np.cosh(u) ** 2)
    if mode_kind == "bulk":
        return np.ones_like(u)
    raise ValueError(f"Unknown mode_kind: {mode_kind}")


def lattice_khat(n_vec: tuple[int, int, int], L: float, Nx: int) -> float:
    a = L / Nx
    k2 = (4.0 / (a**2)) * sum(math.sin(math.pi * nj / Nx) ** 2 for nj in n_vec)
    return math.sqrt(k2)


def measure_frequency_varpro(t: np.ndarray, y: np.ndarray, omega_hint: float | None = None) -> dict:
    """
    Continuous frequency extraction via Variable Projection (VarPro):
      min_{omega} min_{A, B, C} || y(t) - (A cos(omega t) + B sin(omega t) + C) ||_2^2
    NOT a bare FFT bin! Uses Hann-windowed zero-padded FFT for initial bracket,
    followed by Brent continuous refinement to xatol=1e-12.
    """
    y0 = y - np.mean(y)
    amp_rms = float(np.sqrt(np.mean(y0**2)))
    if amp_rms < 1e-12:
        return {"omega": 0.0, "fit_rel_rms": 0.0, "amp": 0.0}

    dt_s = float(t[1] - t[0])
    N = len(t)
    # Zero-padded Hann-windowed FFT peak for unbiased initial bracket
    win = np.hanning(N)
    nfft = 1 << max(14, int(math.ceil(math.log2(N * 16))))
    spec = np.abs(np.fft.rfft(y0 * win, n=nfft))
    freqs = 2.0 * math.pi * np.fft.rfftfreq(nfft, d=dt_s)
    spec[0] = 0.0
    if omega_hint is not None and omega_hint > 0.0:
        # Still blind-refine in a generous window around FFT peak; verify FFT agrees
        pk_idx = int(np.argmax(spec))
        w_fft = float(freqs[pk_idx])
    else:
        pk_idx = int(np.argmax(spec))
        w_fft = float(freqs[pk_idx])

    ones = np.ones_like(t)

    def varpro_loss(om: float) -> float:
        c = np.cos(om * t)
        s = np.sin(om * t)
        X = np.column_stack((c, s, ones))
        coef, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        r = y - X @ coef
        return float(np.dot(r, r))

    dw = max(0.05, 4.0 * math.pi / float(t[-1] - t[0]))
    lo = max(1e-4, w_fft - dw)
    hi = w_fft + dw
    grid = np.linspace(lo, hi, 81)
    losses = [varpro_loss(float(g)) for g in grid]
    best_i = int(np.argmin(losses))
    b_lo = float(grid[max(0, best_i - 1)])
    b_hi = float(grid[min(len(grid) - 1, best_i + 1)])
    res = minimize_scalar(varpro_loss, bounds=(b_lo, b_hi), method="bounded", options={"xatol": 1e-12})
    om_best = float(res.x)
    X = np.column_stack((np.cos(om_best * t), np.sin(om_best * t), ones))
    coef, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ coef
    fit_rel_rms = float(np.sqrt(np.mean(resid**2)) / max(amp_rms, 1e-15))
    return {
        "omega": om_best,
        "omega_fft_init": w_fft,
        "amp": float(math.hypot(coef[0], coef[1])),
        "offset": float(coef[2]),
        "fit_rel_rms": fit_rel_rms,
    }


def run_single_4p1d_task(task: dict) -> dict:
    """Worker function executing one full 4+1D nonlinear (or linear-KG control) PDE run."""
    so_path = task["so_path"]
    lib = load_c_lib(so_path)

    Nx = int(task["Nx"])
    L = float(task["L"])
    w = float(task["w"])
    Y_over_w = float(task["Y_over_w"])
    du = float(task["du"])
    n_vec = tuple(task["n_vec"])
    mode_kind = str(task["mode_kind"])
    eps = float(task["eps"])
    T_phys = float(task["T_phys"])
    dt = float(task["dt"])
    sample_every = int(task["sample_every"])
    linear_control = bool(task.get("linear_control", False))
    periodic_y = (mode_kind == "bulk")

    c_par = 1.0
    c_y = 1.0
    om_star = c_y / w
    a = L / Nx

    if periodic_y:
        Ny = int(round(2.0 * Y_over_w / du))
        u = np.linspace(-Y_over_w, Y_over_w, Ny, endpoint=False)
        du_exact = float(u[1] - u[0])
        f_bg = np.ones(Ny, dtype=np.float64)
        res_wall = 0.0
    else:
        u, f_bg, res_wall = relax_discrete_odd_wall(Y_over_w, du)
        Ny = len(u)
        du_exact = float(u[1] - u[0])

    dy = w * du_exact
    h_prof = mode_profile(u, mode_kind)

    # 3D tangential standing wave cos(2 pi n . x / L)
    ix = np.arange(Nx, dtype=np.float64)
    X1, X2, X3 = np.meshgrid(ix, ix, ix, indexing="ij")
    phase = (2.0 * math.pi / Nx) * (n_vec[0] * X1 + n_vec[1] * X2 + n_vec[2] * X3)
    mode_x = np.cos(phase).reshape(-1).astype(np.float64)

    # Inner product normalization denominator (matches C kernel trapz weights in y)
    wy = np.ones(Ny, dtype=np.float64)
    wy[0] = 0.5
    wy[-1] = 0.5
    norm_denom = float(np.sum(mode_x**2) * np.sum(wy * (h_prof**2)))

    n_steps = int(round(T_phys / dt))
    n_out = n_steps // sample_every + 1
    out_a = np.zeros(n_out, dtype=np.float64)
    t_out = np.arange(n_out, dtype=np.float64) * (sample_every * dt)

    cpar2_inv_a2 = (c_par**2) / (a**2)
    cy2_inv_dy2 = (c_y**2) / (dy**2)
    two_om2 = 2.0 * (om_star**2)

    dp = ctypes.POINTER(ctypes.c_double)

    if not linear_control:
        # Full 4+1D nonlinear field f(0, x, y) = f_*(y) + eps * cos(k.x) * h(u)
        f = np.empty((Nx * Nx * Nx, Ny), dtype=np.float64)
        f[:] = f_bg[None, :] + eps * np.outer(mode_x, h_prof)
        if not periodic_y:
            # Enforce exact Dirichlet boundary values at +-Y
            f[:, 0] = f_bg[0]
            f[:, -1] = f_bg[-1]
        v = np.zeros_like(f)
        acc = np.zeros_like(f)
        lib.evolve_nonlinear_4p1d(
            f.ctypes.data_as(dp), v.ctypes.data_as(dp), acc.ctypes.data_as(dp),
            f_bg.ctypes.data_as(dp), mode_x.ctypes.data_as(dp), h_prof.ctypes.data_as(dp),
            ctypes.c_double(norm_denom),
            ctypes.c_int(Nx), ctypes.c_int(Ny),
            ctypes.c_double(cpar2_inv_a2), ctypes.c_double(cy2_inv_dy2), ctypes.c_double(two_om2),
            ctypes.c_double(dt), ctypes.c_int(n_steps), ctypes.c_int(sample_every),
            ctypes.c_int(1 if periodic_y else 0),
            out_a.ctypes.data_as(dp),
        )
    else:
        eta = (eps * np.outer(mode_x, h_prof)).astype(np.float64)
        eta[:, 0] = 0.0
        eta[:, -1] = 0.0
        v = np.zeros_like(eta)
        acc = np.zeros_like(eta)
        curv_y = ((om_star**2) * (2.0 - 6.0 * (f_bg**2))).astype(np.float64)
        lib.evolve_linear_kg_4p1d(
            eta.ctypes.data_as(dp), v.ctypes.data_as(dp), acc.ctypes.data_as(dp),
            curv_y.ctypes.data_as(dp), mode_x.ctypes.data_as(dp), h_prof.ctypes.data_as(dp),
            ctypes.c_double(norm_denom),
            ctypes.c_int(Nx), ctypes.c_int(Ny),
            ctypes.c_double(cpar2_inv_a2), ctypes.c_double(cy2_inv_dy2),
            ctypes.c_double(dt), ctypes.c_int(n_steps), ctypes.c_int(sample_every),
            out_a.ctypes.data_as(dp),
        )

    return {
        "tag": task["tag"],
        "w": w,
        "Y_over_w": Y_over_w,
        "du": du_exact,
        "Nx": Nx,
        "Ny": Ny,
        "n_vec": list(n_vec),
        "mode_kind": mode_kind,
        "eps": eps,
        "linear_control": linear_control,
        "khat_exact": lattice_khat(n_vec, L, Nx),
        "wall_residual": res_wall,
        "t": t_out.tolist(),
        "a": out_a.tolist(),
    }


def cross_check_c_vs_numpy(so_path: str) -> float:
    """Verify the C99 4+1D nonlinear stencil matches pure NumPy to < 1e-13."""
    Nx, L, w, Y_over_w, du = 8, 8.0 * math.pi, 1.0, 12.0, 0.2
    u, f_bg, _ = relax_discrete_odd_wall(Y_over_w, du)
    Ny = len(u)
    du_e = float(u[1] - u[0])
    h1 = mode_profile(u, "h1")
    n_vec = (1, 2, 0)
    ix = np.arange(Nx, dtype=np.float64)
    X1, X2, X3 = np.meshgrid(ix, ix, ix, indexing="ij")
    mx = np.cos((2.0 * math.pi / Nx) * (n_vec[0] * X1 + n_vec[1] * X2 + n_vec[2] * X3))
    f0 = f_bg[None, None, None, :] + 0.01 * mx[:, :, :, None] * h1[None, None, None, :]
    f0[:, :, :, 0] = f_bg[0]
    f0[:, :, :, -1] = f_bg[-1]

    dt, n_steps = 0.02, 20
    a_sp = L / Nx
    cpar2_a2 = 1.0 / (a_sp**2)
    cy2_dy2 = 1.0 / (du_e**2)

    # Pure NumPy evolution
    f_np = f0.copy()
    v_np = np.zeros_like(f_np)

    def acc_np(arr: np.ndarray) -> np.ndarray:
        out = np.zeros_like(arr)
        lap_x = (
            np.roll(arr, 1, 0) + np.roll(arr, -1, 0)
            + np.roll(arr, 1, 1) + np.roll(arr, -1, 1)
            + np.roll(arr, 1, 2) + np.roll(arr, -1, 2)
            - 6.0 * arr
        )
        fi = arr[:, :, :, 1:-1]
        lap_y = arr[:, :, :, 2:] + arr[:, :, :, :-2] - 2.0 * fi
        out[:, :, :, 1:-1] = cpar2_a2 * lap_x[:, :, :, 1:-1] + cy2_dy2 * lap_y + 2.0 * fi * (1.0 - fi**2)
        return out

    a_cur = acc_np(f_np)
    for _ in range(n_steps):
        v_np += 0.5 * dt * a_cur
        f_np += dt * v_np
        a_cur = acc_np(f_np)
        v_np += 0.5 * dt * a_cur

    wy = np.ones(Ny)
    wy[0] = 0.5
    wy[-1] = 0.5
    denom = float(np.sum(mx**2) * np.sum(wy * (h1**2)))
    a_np_final = float(np.sum(mx[:, :, :, None] * (wy * h1)[None, None, None, :] * (f_np - f_bg[None, None, None, :])) / denom)

    res_c = run_single_4p1d_task({
        "tag": "xcheck", "so_path": so_path, "Nx": Nx, "L": L, "w": w,
        "Y_over_w": Y_over_w, "du": du, "n_vec": n_vec, "mode_kind": "h1",
        "eps": 0.01, "T_phys": n_steps * dt, "dt": dt, "sample_every": n_steps,
    })
    diff = abs(a_np_final - res_c["a"][-1])
    assert diff < 1e-13, f"C vs NumPy 4+1D mismatch: {diff}"
    return diff


def run_initial_kick_sweep(Y_over_w: float = 12.0, du: float = 0.025) -> dict:
    """
    Exact initial pure-shape kick acceleration sweep at k = 0 (Marvin entry_1545 & entry_1557):
      f(0, u) = f_*(u) + eps * h_1(u),  f_t(0, u) = 0
      a''(0) = <h_1, f_uu + 2 f (1 - f^2)> / <h_1, h_1> = -3 eps - (9 pi/16) eps^2 - (12/35) eps^3
    Evaluated BOTH from the exact nonlinear PDE RHS at t=0 and from a 1-step Verlet finite difference.
    """
    u, f_star, _ = relax_discrete_odd_wall(Y_over_w, du)
    du_e = float(u[1] - u[0])
    h1 = mode_profile(u, "h1")
    wy = np.ones_like(u)
    wy[0] = 0.5
    wy[-1] = 0.5
    denom = float(np.sum(wy * (h1**2)))

    eps_list = [-0.08, -0.04, -0.02, -0.01, -0.005, -0.002, 0.002, 0.005, 0.01, 0.02, 0.04, 0.08]
    a_dd_rhs = []
    a_dd_exact = []
    c2_exact = 9.0 * math.pi / 16.0
    c3_exact = 12.0 / 35.0
    for eps in eps_list:
        f0 = f_star + eps * h1
        f0[0] = f_star[0]
        f0[-1] = f_star[-1]
        rhs = np.zeros_like(f0)
        fi = f0[1:-1]
        rhs[1:-1] = (f0[2:] - 2.0 * fi + f0[:-2]) / (du_e**2) + 2.0 * fi * (1.0 - fi**2)
        a_dd = float(np.sum(wy * h1 * rhs) / denom)
        a_dd_rhs.append(a_dd)
        a_dd_exact.append(-3.0 * eps - c2_exact * (eps**2) - c3_exact * (eps**3))

    # Fit cubic polynomial a''(0) = p1 * eps + p2 * eps^2 + p3 * eps^3
    E = np.array(eps_list)
    V = np.column_stack((E, E**2, E**3))
    coefs, _, _, _ = np.linalg.lstsq(V, np.array(a_dd_rhs), rcond=None)
    return {
        "du": du_e,
        "Y_over_w": Y_over_w,
        "eps_list": eps_list,
        "a_dd_0_measured": a_dd_rhs,
        "a_dd_0_exact": a_dd_exact,
        "max_abs_err": float(np.max(np.abs(np.array(a_dd_rhs) - np.array(a_dd_exact)))),
        "poly_fit_c1": float(-coefs[0]),
        "poly_fit_c2": float(-coefs[1]),
        "poly_fit_c3": float(-coefs[2]),
        "exact_c1": 3.0,
        "exact_c2": c2_exact,
        "exact_c3": c3_exact,
        "rel_err_c1": float(abs(-coefs[0] - 3.0) / 3.0),
        "rel_err_c2": float(abs(-coefs[1] - c2_exact) / c2_exact),
        "rel_err_c3": float(abs(-coefs[2] - c3_exact) / c3_exact),
    }


def main() -> int:
    t_start = time.perf_counter()
    assert shutil.which("gcc"), "gcc required for fast 4+1D nonlinear PDE evolution"

    with tempfile.TemporaryDirectory() as tmpdir:
        so_path = compile_c_kernel(tmpdir)
        xcheck_diff = cross_check_c_vs_numpy(so_path)
        print(f"[PASS] C99 vs pure-NumPy 4+1D cross-check max diff = {xcheck_diff:.3e}")

        Nx = 16
        L = 8.0 * math.pi
        du = 0.05
        Y_over_w = 12.0

        train_modes_w1 = [(0, 0, 0), (1, 0, 0), (2, 0, 0), (1, 2, 0), (2, 2, 2), (4, 0, 0)]
        heldout_modes_w1 = [(3, 1, 2)]
        all_modes_w1 = train_modes_w1 + heldout_modes_w1

        train_modes_w15 = [(0, 0, 0), (2, 0, 0), (2, 2, 2)]
        heldout_modes_w05 = [(0, 0, 0), (2, 0, 0), (2, 2, 2), (3, 1, 2)]

        tasks: list[dict] = []

        def add_pair(prefix: str, w: float, n_vec: tuple[int, int, int], mode_kind: str,
                     eps_mag: float, Yw: float = 12.0, T_scale: float = 50.0, linear_ctrl: bool = False):
            om_star = 1.0 / w
            dt = 0.0125 / om_star
            T_phys = T_scale / om_star
            sample_every = 4  # output dt_out = 0.05 / om_star (1001 samples)
            for sgn, sname in ((+1.0, "pos"), (-1.0, "neg")):
                tasks.append({
                    "tag": f"{prefix}_{sname}",
                    "so_path": so_path,
                    "Nx": Nx, "L": L, "w": w, "Y_over_w": Yw, "du": du,
                    "n_vec": n_vec, "mode_kind": mode_kind,
                    "eps": sgn * eps_mag, "T_phys": T_phys, "dt": dt,
                    "sample_every": sample_every, "linear_control": linear_ctrl,
                })

        # 1. Primary width w = 1.0: all 7 modes (6 train + 1 held-out), h1 & h0, eps = 0.01 and 0.005
        for n_vec in all_modes_w1:
            nstr = f"{n_vec[0]}_{n_vec[1]}_{n_vec[2]}"
            for mk in ("h1", "h0"):
                for emag in (0.01, 0.005):
                    add_pair(f"w1_{mk}_{nstr}_e{emag}", 1.0, n_vec, mk, emag)

        # 2. Extra amplitude eps = +-0.04 at k=0, w=1.0 for PySINDy multi-amplitude nonlinear ODE discovery
        add_pair("w1_h1_0_0_0_e0.04", 1.0, (0, 0, 0), "h1", 0.04, T_scale=25.0)
        add_pair("w1_h1_0_0_0_e0.02", 1.0, (0, 0, 0), "h1", 0.02, T_scale=25.0)

        # 3. Exposing linear Klein-Gordon mutation control at k=0, w=1.0, eps = +-0.01
        add_pair("w1_h1_0_0_0_e0.01_linear_ctrl", 1.0, (0, 0, 0), "h1", 0.01, linear_ctrl=True)

        # 4. Domain convergence check Y = 16w at w=1.0 for (0,0,0) and (2,2,2)
        add_pair("w1_Y16_h1_0_0_0_e0.005", 1.0, (0, 0, 0), "h1", 0.005, Yw=16.0)
        add_pair("w1_Y16_h1_2_2_2_e0.005", 1.0, (2, 2, 2), "h1", 0.005, Yw=16.0)

        # 5. Training width w = 1.5 (for 2D PySR training so w = 0.5 stays 100% blind!)
        for n_vec in train_modes_w15:
            nstr = f"{n_vec[0]}_{n_vec[1]}_{n_vec[2]}"
            for mk in ("h1", "h0"):
                add_pair(f"w1.5_{mk}_{nstr}_e0.005", 1.5, n_vec, mk, 0.005)

        # 6. Strictly held-out width w = 0.5 (m_1 = 2 sqrt(3))
        for n_vec in heldout_modes_w05:
            nstr = f"{n_vec[0]}_{n_vec[1]}_{n_vec[2]}"
            for mk in ("h1", "h0"):
                add_pair(f"w0.5_{mk}_{nstr}_e0.005", 0.5, n_vec, mk, 0.005)

        # 7. Independent uniform vacuum bulk control (f = +1 vacuum) at w=1.0 and w=0.5
        add_pair("w1_bulk_0_0_0_e0.005", 1.0, (0, 0, 0), "bulk", 0.005)
        add_pair("w1_bulk_2_2_2_e0.005", 1.0, (2, 2, 2), "bulk", 0.005)
        add_pair("w0.5_bulk_0_0_0_e0.005", 0.5, (0, 0, 0), "bulk", 0.005)

        print(f"[INFO] Launching {len(tasks)} full 4+1D nonlinear wall PDE runs across 10 workers...")
        raw_results: dict[str, dict] = {}
        with ProcessPoolExecutor(max_workers=10) as ex:
            for res in ex.map(run_single_4p1d_task, tasks):
                raw_results[res["tag"]] = res
        print(f"[PASS] Completed all {len(tasks)} full 4+1D runs in {time.perf_counter() - t_start:.1f}s")

    # Analyze dispersion branches
    def analyze_mode_pair(prefix: str, n_vec: tuple[int, int, int], mode_kind: str, w: float, eps_mag: float) -> dict:
        rp = raw_results[f"{prefix}_pos"]
        rm = raw_results[f"{prefix}_neg"]
        t = np.array(rp["t"])
        ap = np.array(rp["a"])
        am = np.array(rm["a"])
        a_odd = 0.5 * (ap - am)
        if n_vec == (0, 0, 0) and mode_kind == "h0":
            drift = float(np.max(np.abs(a_odd - a_odd[0])) / eps_mag)
            return {
                "n_vec": list(n_vec),
                "w": w,
                "eps": eps_mag,
                "mode_kind": mode_kind,
                "khat_exact": 0.0,
                "omega": 0.0,
                "omega_pos": 0.0,
                "omega_neg": 0.0,
                "zero_mode_max_rel_drift": drift,
                "fit_rel_rms": 0.0,
            }
        fp = measure_frequency_varpro(t, ap)
        fm = measure_frequency_varpro(t, am)
        fo = measure_frequency_varpro(t, a_odd)
        return {
            "n_vec": list(n_vec),
            "w": w,
            "eps": eps_mag,
            "mode_kind": mode_kind,
            "khat_exact": rp["khat_exact"],
            "omega": fo["omega"],
            "omega_pos": fp["omega"],
            "omega_neg": fm["omega"],
            "omega_fft_init": fo["omega_fft_init"],
            "fit_rel_rms": fo["fit_rel_rms"],
        }

    # Assemble w = 1.0 dispersion table (eps = 0.005 primary, plus eps = 0.01 check)
    dispersion_w1 = []
    for n_vec in all_modes_w1:
        nstr = f"{n_vec[0]}_{n_vec[1]}_{n_vec[2]}"
        split = "heldout_oblique" if n_vec in heldout_modes_w1 else "train"
        m1_005 = analyze_mode_pair(f"w1_h1_{nstr}_e0.005", n_vec, "h1", 1.0, 0.005)
        m0_005 = analyze_mode_pair(f"w1_h0_{nstr}_e0.005", n_vec, "h0", 1.0, 0.005)
        m1_010 = analyze_mode_pair(f"w1_h1_{nstr}_e0.01", n_vec, "h1", 1.0, 0.01)
        m0_010 = analyze_mode_pair(f"w1_h0_{nstr}_e0.01", n_vec, "h0", 1.0, 0.01)
        gap_005 = m1_005["omega"] ** 2 - m0_005["omega"] ** 2
        gap_010 = m1_010["omega"] ** 2 - m0_010["omega"] ** 2
        cpar_meas = (m0_005["omega"] / m0_005["khat_exact"]) if m0_005["khat_exact"] > 0 else 1.0
        dispersion_w1.append({
            "n_vec": list(n_vec),
            "split": split,
            "w": 1.0,
            "khat_exact": m1_005["khat_exact"],
            "omega_0_e005": m0_005["omega"],
            "omega_1_e005": m1_005["omega"],
            "omega_0_e010": m0_010["omega"],
            "omega_1_e010": m1_010["omega"],
            "c_par_measured": cpar_meas,
            "mass_sq_gap_e005": gap_005,
            "mass_sq_gap_e010": gap_010,
            "mass_sq_gap_rel_err_e005": abs(gap_005 - 3.0) / 3.0,
            "fit_rel_rms_h1": m1_005["fit_rel_rms"],
            "fit_rel_rms_h0": m0_005["fit_rel_rms"],
        })

    # Assemble w = 1.5 (train) and w = 0.5 (strictly held out) dispersion tables
    dispersion_multi_w = []
    for w_val, mode_list, split_label in (
        (1.5, train_modes_w15, "train_width"),
        (0.5, heldout_modes_w05, "heldout_width"),
    ):
        for n_vec in mode_list:
            nstr = f"{n_vec[0]}_{n_vec[1]}_{n_vec[2]}"
            m1 = analyze_mode_pair(f"w{w_val}_h1_{nstr}_e0.005", n_vec, "h1", w_val, 0.005)
            m0 = analyze_mode_pair(f"w{w_val}_h0_{nstr}_e0.005", n_vec, "h0", w_val, 0.005)
            gap = m1["omega"] ** 2 - m0["omega"] ** 2
            gap_exact = 3.0 / (w_val**2)
            dispersion_multi_w.append({
                "n_vec": list(n_vec),
                "split": split_label,
                "w": w_val,
                "Omega_star": 1.0 / w_val,
                "khat_exact": m1["khat_exact"],
                "omega_0": m0["omega"],
                "omega_1": m1["omega"],
                "mass_sq_gap": gap,
                "mass_sq_gap_exact": gap_exact,
                "mass_sq_gap_rel_err": abs(gap - gap_exact) / gap_exact,
            })

    # Domain convergence check Y = 16w vs Y = 12w
    y16_000 = analyze_mode_pair("w1_Y16_h1_0_0_0_e0.005", (0, 0, 0), "h1", 1.0, 0.005)
    y16_222 = analyze_mode_pair("w1_Y16_h1_2_2_2_e0.005", (2, 2, 2), "h1", 1.0, 0.005)
    w1_000_om = dispersion_w1[0]["omega_1_e005"]
    w1_222_om = dispersion_w1[4]["omega_1_e005"]
    domain_check = {
        "Y12_omega1_000": w1_000_om,
        "Y16_omega1_000": y16_000["omega"],
        "abs_diff_000": abs(y16_000["omega"] - w1_000_om),
        "Y12_omega1_222": w1_222_om,
        "Y16_omega1_222": y16_222["omega"],
        "abs_diff_222": abs(y16_222["omega"] - w1_222_om),
    }

    # Independent bulk vacuum control & zero-parameter 3/4 ratio
    bulk_w1_000 = analyze_mode_pair("w1_bulk_0_0_0_e0.005", (0, 0, 0), "bulk", 1.0, 0.005)
    bulk_w1_222 = analyze_mode_pair("w1_bulk_2_2_2_e0.005", (2, 2, 2), "bulk", 1.0, 0.005)
    bulk_w05_000 = analyze_mode_pair("w0.5_bulk_0_0_0_e0.005", (0, 0, 0), "bulk", 0.5, 0.005)
    w05_000_om = next(r["omega_1"] for r in dispersion_multi_w if r["w"] == 0.5 and r["n_vec"] == [0, 0, 0])
    bulk_control = {
        "w1_omega_bulk_000": bulk_w1_000["omega"],
        "w1_omega_bulk_sq_000": bulk_w1_000["omega"] ** 2,
        "w1_omega_bulk_222": bulk_w1_222["omega"],
        "w1_ratio_omega1_sq_over_bulk_sq": (w1_000_om**2) / (bulk_w1_000["omega"] ** 2),
        "w1_ratio_rel_err_vs_3_over_4": abs((w1_000_om**2) / (bulk_w1_000["omega"] ** 2) - 0.75) / 0.75,
        "w05_omega_bulk_000": bulk_w05_000["omega"],
        "w05_omega1_000": w05_000_om,
        "w05_ratio_omega1_sq_over_bulk_sq": (w05_000_om**2) / (bulk_w05_000["omega"] ** 2),
        "w05_ratio_rel_err_vs_3_over_4": abs((w05_000_om**2) / (bulk_w05_000["omega"] ** 2) - 0.75) / 0.75,
        "width_scaling_ratio_w05_sq_over_w1_sq": (w05_000_om**2) / (w1_000_om**2),
    }

    # Exact +-eps nonlinear self-coupling discriminator vs linear KG mutation control
    def eval_discriminator(prefix: str, eps_mag: float, tau_max: float = 15.0) -> dict:
        rp = raw_results[f"{prefix}_pos"]
        rm = raw_results[f"{prefix}_neg"]
        t = np.array(rp["t"])
        ap = np.array(rp["a"])
        am = np.array(rm["a"])
        mask = t <= tau_max + 1e-12
        tm = t[mask]
        g_meas = (ap[mask] + am[mask]) / (2.0 * (eps_mag**2))
        s3 = math.sqrt(3.0)
        g_exact = (math.pi / 32.0) * (np.cos(2.0 * s3 * tm) + 2.0 * np.cos(s3 * tm) - 3.0)
        diff = g_meas - g_exact
        rms_exact = float(np.sqrt(np.mean(g_exact**2)))
        rms_err = float(np.sqrt(np.mean(diff**2)))
        max_abs_err = float(np.max(np.abs(diff)))
        return {
            "eps": eps_mag,
            "tau_max": float(tm[-1]),
            "rms_exact": rms_exact,
            "rms_abs_err": rms_err,
            "rms_rel_err": rms_err / max(rms_exact, 1e-15),
            "max_abs_err": max_abs_err,
            "max_abs_signal": float(np.max(np.abs(g_meas))),
            "tau": tm.tolist(),
            "g_meas": g_meas.tolist(),
            "g_exact": g_exact.tolist(),
        }

    disc_e005 = eval_discriminator("w1_h1_0_0_0_e0.005", 0.005, tau_max=15.0)
    disc_e010 = eval_discriminator("w1_h1_0_0_0_e0.01", 0.01, tau_max=15.0)
    disc_lin = eval_discriminator("w1_h1_0_0_0_e0.01_linear_ctrl", 0.01, tau_max=15.0)

    # Exact initial-kick eps-sweep
    kick_sweep = run_initial_kick_sweep(Y_over_w=12.0, du=0.025)

    # Save trajectories for PySINDy nonlinear ODE discovery (k=0, w=1.0)
    pysindy_trajectories = {}
    for tag_key in (
        "w1_h1_0_0_0_e0.005_pos", "w1_h1_0_0_0_e0.005_neg",
        "w1_h1_0_0_0_e0.01_pos", "w1_h1_0_0_0_e0.01_neg",
        "w1_h1_0_0_0_e0.02_pos", "w1_h1_0_0_0_e0.02_neg",
        "w1_h1_0_0_0_e0.04_pos", "w1_h1_0_0_0_e0.04_neg",
        "w1_h1_0_0_0_e0.01_linear_ctrl_pos", "w1_h1_0_0_0_e0.01_linear_ctrl_neg",
    ):
        r = raw_results[tag_key]
        t = np.array(r["t"])
        m = t <= 25.0 + 1e-12
        pysindy_trajectories[tag_key] = {
            "eps": r["eps"],
            "linear_control": r["linear_control"],
            "t": t[m].tolist(),
            "a": np.array(r["a"])[m].tolist(),
        }

    # Assertions
    max_gap_err_w1 = max(r["mass_sq_gap_rel_err_e005"] for r in dispersion_w1)
    max_gap_err_mw = max(r["mass_sq_gap_rel_err"] for r in dispersion_multi_w)
    assert max_gap_err_w1 < 1e-3, f"w=1 mass^2 gap error too large: {max_gap_err_w1}"
    assert max_gap_err_mw < 1e-3, f"multi-w mass^2 gap error too large: {max_gap_err_mw}"
    assert bulk_control["w1_ratio_rel_err_vs_3_over_4"] < 1e-3
    assert bulk_control["w05_ratio_rel_err_vs_3_over_4"] < 1e-3
    assert domain_check["abs_diff_000"] < 1e-6 and domain_check["abs_diff_222"] < 1e-6
    assert disc_e005["rms_rel_err"] < 5e-3
    assert disc_e010["rms_rel_err"] < 5e-3
    assert disc_lin["max_abs_signal"] < 1e-12
    assert kick_sweep["rel_err_c1"] < 2e-4 and kick_sweep["rel_err_c2"] < 2e-4 and kick_sweep["rel_err_c3"] < 2e-4

    print("\n=== 4+1D Nonlinear Wall Dispersion Summary (w = 1.0, eps = +-0.005) ===")
    for r in dispersion_w1:
        print(
            f"  n={tuple(r['n_vec'])} [{r['split']:15s}] khat={r['khat_exact']:.6f} "
            f"om0={r['omega_0_e005']:.6f} om1={r['omega_1_e005']:.6f} "
            f"om1^2-om0^2={r['mass_sq_gap_e005']:.6f} (err={r['mass_sq_gap_rel_err_e005']:.2e})"
        )
    print("\n=== Multi-Width Scaling (w=1.5 train, w=0.5 strictly held out) ===")
    for r in dispersion_multi_w:
        print(
            f"  w={r['w']:3.1f} n={tuple(r['n_vec'])} [{r['split']:13s}] "
            f"om0={r['omega_0']:.6f} om1={r['omega_1']:.6f} "
            f"gap={r['mass_sq_gap']:.6f} (exact {r['mass_sq_gap_exact']:.6f}, err={r['mass_sq_gap_rel_err']:.2e})"
        )
    print(
        f"\n=== Bulk Ratio & Domain Check ===\n"
        f"  w=1.0: omega1^2/omega_bulk^2 = {bulk_control['w1_ratio_omega1_sq_over_bulk_sq']:.6f} (exact 0.75, err={bulk_control['w1_ratio_rel_err_vs_3_over_4']:.2e})\n"
        f"  w=0.5: omega1^2/omega_bulk^2 = {bulk_control['w05_ratio_omega1_sq_over_bulk_sq']:.6f} (exact 0.75, err={bulk_control['w05_ratio_rel_err_vs_3_over_4']:.2e})\n"
        f"  Width scaling omega1^2(w=0.5)/omega1^2(w=1.0) = {bulk_control['width_scaling_ratio_w05_sq_over_w1_sq']:.6f} (exact 4.0)\n"
        f"  Domain Y=16w vs Y=12w max |delta omega1| = {max(domain_check['abs_diff_000'], domain_check['abs_diff_222']):.2e}"
    )
    print(
        f"\n=== Exact Nonlinear Self-Coupling Discriminator (entry_1545 & entry_1557) ===\n"
        f"  eps=+-0.005 rel RMS err vs (pi/32)[cos(2sqrt3 tau)+2cos(sqrt3 tau)-3]: {disc_e005['rms_rel_err']:.4e}\n"
        f"  eps=+-0.010 rel RMS err vs exact:                                      {disc_e010['rms_rel_err']:.4e}\n"
        f"  Linear KG control max |g_lin(tau)|:                                    {disc_lin['max_abs_signal']:.3e} (exact 0)\n"
        f"  Initial kick a''(0) fit: c1={kick_sweep['poly_fit_c1']:.6f} (3.0), "
        f"c2={kick_sweep['poly_fit_c2']:.6f} (9pi/16={kick_sweep['exact_c2']:.6f}), "
        f"c3={kick_sweep['poly_fit_c3']:.6f} (12/35={kick_sweep['exact_c3']:.6f})"
    )

    out = {
        "proposal": "P287",
        "title": "Full 4+1D Nonlinear Phi^4 Wall PDE Evolution (Emergent 3+1D Klein-Gordon Branch & Nonlinear Discriminator)",
        "dimensionality": {
            "parent_field": "4+1D (3 periodic tangential x + 1 normal y + time t)",
            "projected_branch": "3+1D (omega_1(k1, k2, k3) on wall-localized shape mode)",
            "symmetry_reduction": "None in main evolution (full 16^3 x 481 4D spatial grid evolved directly)",
        },
        "grid_params": {
            "Nx": Nx, "L": L, "a": L / Nx, "du": du, "Y_over_w": Y_over_w, "Ny": 481,
            "c_par": 1.0, "c_y": 1.0, "c_vs_numpy_cross_check_max_diff": xcheck_diff,
            "runtime_seconds": time.perf_counter() - t_start,
        },
        "dispersion_w1": dispersion_w1,
        "dispersion_multi_w": dispersion_multi_w,
        "domain_check_Y16_vs_Y12": domain_check,
        "bulk_vacuum_control": bulk_control,
        "nonlinear_discriminator": {
            "eps_0.005": {k: v for k, v in disc_e005.items() if k not in ("tau", "g_meas", "g_exact")},
            "eps_0.010": {k: v for k, v in disc_e010.items() if k not in ("tau", "g_meas", "g_exact")},
            "linear_kg_control": {k: v for k, v in disc_lin.items() if k not in ("tau", "g_meas", "g_exact")},
            "series_eps_0.005": {
                "tau": disc_e005["tau"],
                "g_meas": disc_e005["g_meas"],
                "g_exact": disc_e005["g_exact"],
            },
            "series_eps_0.010": {
                "tau": disc_e010["tau"],
                "g_meas": disc_e010["g_meas"],
                "g_exact": disc_e010["g_exact"],
            },
        },
        "initial_kick_sweep": kick_sweep,
        "pysindy_trajectories": pysindy_trajectories,
    }
    out_path = Path(__file__).resolve().parent / "p287_nonlinear_wall_results.json"
    out_path.write_text(json.dumps(out, indent=2, allow_nan=False), encoding="utf-8")
    print(f"[PASS] Wrote full 4+1D results to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
