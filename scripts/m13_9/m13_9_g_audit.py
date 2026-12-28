#!/usr/bin/env python3
"""
M13.9 Clean-Room Independent 2nd-Route G_audit Solver (pin v2)
(Rows 26, 27, 19, 28 on pinned v0.2.1 @ 5f409928a37a2bb99b100a798d293ae198895e66).

Independent 2nd numerical routes (zero shared solver code with primary):
- Row 26: Classical fixed-step RK4 GEM integrator (a = -grad Phi + 4 v x B_g)
          + independent log-spaced static potential + explicit chi_conformal.
- Row 27: Composite 64-point Gauss-Legendre quadrature (zero solve_ivp!) for light deflection
          and cancellation-free Shapiro delay + signed gravitational redshift.
- Row 19: Chebyshev-Gauss-Lobatto spectral collocation + damped Newton-Raphson BVP solver
          (zero scipy.integrate.solve_bvp!) for both P272 and P282 B_-=1 shadow solitons,
          archiving raw (r, F, Fp, u, up) + exact 10 MeV (0.010 GeV) control.
- Row 28: Analytic-derivative Newton-Raphson solver on u = 1 - c (zero brentq!)
          + exact implicit analytic derivative u'(z) = rho'(z)/(F_u - G_u) and
          w_eff(z) = -1 + (1+z) G_u u' / (3 G) (ZERO finite-difference stencil!).

Hardening:
- Single-thread BLAS pinned before NumPy import.
- Resolved-grid exit-2 CLI interlocks computing n_steps = round(20 / rk4_dt) and
  dt_eff = 20 / n_steps FIRST, blocking near-registered values such as dt = 0.000500001!
- Crash-safe atomic pre-arm placeholder checkpointing + strict resume role/pin/config
  isolation (exit 2 on mismatch) + unconditional § 2 first-attempt retention.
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
import json
import math
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from numpy.polynomial.legendre import leggauss

SCHEMA_VERSION = "m13_9_v3"
COMMIT_PIN = "5f409928a37a2bb99b100a798d293ae198895e66"
CHI_CONF = (12.0 / 10.0) / (420.0 ** 2)
GM_REF = 2.0e-6
B_IMP_REF = 1.0
M_FP_REF = 1.0e-8
S_MAX_REF = 1000.0
OMEGA_M0 = 0.315
REDSHIFTS = [0.0, 0.5, 1.0, 2.0, 5.0, 10.0]
GEM_T = 20.0

P272_SOLITON = {"m_pi": 139.57 / 92.4, "mV": 8.41, "g_w": 7.84510, "kappa4": 0.0173318}
P282_SOLITON = {"m_pi": 139.57 / 92.4, "mV": 775.26 / 92.4, "g_w": 8.68835, "kappa4": 0.0189271}

AUDIT_CONFIG: dict[str, dict[str, Any]] = {
    "calibration": {"rk4_dt": 1.25e-3, "gl_order": 48, "cheb_M": 68, "bvp_out_N": 450},
    "registered": {"rk4_dt": 0.5e-3, "gl_order": 64, "cheb_M": 80, "bvp_out_N": 650},
}
PLACEHOLDER_ALLOWED_KEYS = {"attempt_id", "launch_utc", "finish_utc", "complete", "incomplete"}


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    data = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    with tmp.open("w", encoding="utf-8") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _configs_equal(a: Any, b: dict[str, Any]) -> bool:
    if not isinstance(a, dict) or set(a.keys()) != set(b.keys()):
        return False
    for k, bv in b.items():
        av = a.get(k)
        if isinstance(bv, float):
            if not isinstance(av, (int, float)) or isinstance(av, bool):
                return False
            if abs(float(av) - bv) > 1e-12 * max(abs(float(av)), abs(bv), 1e-30):
                return False
        elif av != bv:
            return False
    return True


def resolve_and_enforce_interlock(mode: str, allow_registered: bool, cfg: dict[str, Any]) -> dict[str, Any]:
    """Resolve effective discrete RK4 grid FIRST, then refuse ANY registered resolved grid (exit 2)."""
    dt_req = float(cfg["rk4_dt"])
    if not (math.isfinite(dt_req) and dt_req > 0.0):
        sys.stderr.write("[CONFIG ERROR — EXIT 2] rk4_dt must be finite and positive.\n")
        sys.exit(2)
    n_steps = int(round(GEM_T / dt_req))
    if n_steps < 1:
        sys.stderr.write("[CONFIG ERROR — EXIT 2] Resolved rk4_n_steps < 1.\n")
        sys.exit(2)
    dt_eff = GEM_T / n_steps

    resolved = dict(cfg)
    resolved["rk4_n_steps"] = n_steps
    resolved["rk4_dt_eff"] = dt_eff

    violations: list[str] = []
    if mode == "registered":
        violations.append("--mode registered")
    if n_steps == 40000 or abs(dt_eff - 0.5e-3) <= 1e-12:
        violations.append(f"resolved rk4 grid (n_steps={n_steps}, dt_eff={dt_eff:g}) matches registered (40000, 5e-4)")
    if int(resolved["gl_order"]) == 64:
        violations.append("gl_order=64 == registered 64")
    if int(resolved["cheb_M"]) == 80:
        violations.append("cheb_M=80 == registered 80")
    if int(resolved["bvp_out_N"]) == 650:
        violations.append("bvp_out_N=650 == registered 650")

    if violations and not allow_registered:
        sys.stderr.write(
            "[INTERLOCK REFUSED — EXIT 2] Held-out registered M13.9 G_audit parameters are locked.\n"
            f"  Triggered guard(s): {'; '.join(violations)}\n"
            "  Pass --allow-registered-runs ONLY after the M13.9 pre-registration PR merges.\n"
        )
        sys.exit(2)
    return resolved


def _audit_row26(cfg: dict[str, Any]) -> dict[str, Any]:
    n_steps = int(cfg["rk4_n_steps"])
    dt = float(cfg["rk4_dt_eff"])
    w = 4.0
    vx, vy = 1.0, 0.0
    stride = max(1, n_steps // 200)
    ts, vxs, vys = [0.0], [vx], [vy]
    for step in range(1, n_steps + 1):
        k1x, k1y = w * vy, -w * vx
        k2x, k2y = w * (vy + 0.5 * dt * k1y), -w * (vx + 0.5 * dt * k1x)
        k3x, k3y = w * (vy + 0.5 * dt * k2y), -w * (vx + 0.5 * dt * k2x)
        k4x, k4y = w * (vy + dt * k3y), -w * (vx + dt * k3x)
        vx += (dt / 6.0) * (k1x + 2.0 * k2x + 2.0 * k3x + k4x)
        vy += (dt / 6.0) * (k1y + 2.0 * k2y + 2.0 * k3y + k4y)
        if step % stride == 0 or step == n_steps:
            ts.append(step * dt)
            vxs.append(vx)
            vys.append(vy)

    r_stat = np.array([12.0, 36.0, 120.0, 360.0, 950.0], dtype=np.float64)
    phi_stat = -(GM_REF / r_stat) * (1.0 + (4.0 / 3.0) * CHI_CONF * np.exp(-M_FP_REF * r_stat)) / (1.0 + (4.0 / 3.0) * CHI_CONF)
    return {
        "chi_conformal": CHI_CONF,
        "gem_trace": {
            "solver_method": "RK4",
            "rk4_n_steps": int(n_steps),
            "rk4_dt_eff": float(dt),
            "B0": 1.0,
            "t": ts,
            "vx": vxs,
            "vy": vys,
        },
        "static_r": r_stat.tolist(),
        "static_Phi": phi_stat.tolist(),
    }


def _audit_row27(cfg: dict[str, Any]) -> dict[str, Any]:
    chi_val, GM, b_imp, m_fp, S_max = CHI_CONF, GM_REF, B_IMP_REF, M_FP_REF, S_MAX_REF
    c_phi = GM / (1.0 + (4.0 / 3.0) * chi_val)
    w_phi = (4.0 / 3.0) * chi_val
    w_psi = (2.0 / 3.0) * chi_val

    def phi_psi(r: float) -> tuple[float, float]:
        em = math.exp(-m_fp * r)
        return -c_phi * (1.0 + w_phi * em) / r, -c_phi * (1.0 + w_psi * em) / r

    def n_of_r(r: float) -> float:
        ph, ps = phi_psi(r)
        return math.sqrt((1.0 - 2.0 * ps) / (1.0 + 2.0 * ph))

    r_min = b_imp
    for _ in range(25):
        f_v = r_min * n_of_r(r_min) - b_imp
        eps = 1e-7 * r_min
        df_v = ((r_min + eps) * n_of_r(r_min + eps) - (r_min - eps) * n_of_r(r_min - eps)) / (2.0 * eps)
        step = f_v / df_v
        r_min -= step
        if abs(step) < 1e-15:
            break

    ph0, ps0 = phi_psi(r_min)
    A0, B0 = 1.0 + 2.0 * ph0, 1.0 - 2.0 * ps0
    em0 = math.exp(-m_fp * r_min)

    def n2_diff_over_dr(r: float, dr: float) -> float:
        ph, ps = phi_psi(r)
        A = 1.0 + 2.0 * ph
        expm_ratio = em0 * math.expm1(-m_fp * dr) / dr if dr > 0.0 else -m_fp * em0
        dphi_dr = -c_phi * (w_phi * expm_ratio / r - (1.0 + w_phi * em0) / (r * r_min))
        dpsi_dr = -c_phi * (w_psi * expm_ratio / r - (1.0 + w_psi * em0) / (r * r_min))
        return (-2.0 * dpsi_dr * A0 - 2.0 * B0 * dphi_dr) / (A * A0)

    xq, wq = leggauss(int(cfg["gl_order"]))

    th_grid = np.linspace(0.0, 0.5 * math.pi, 61)
    phi_cum = [0.0]
    acc = 0.0
    for i in range(len(th_grid) - 1):
        a, b = float(th_grid[i]), float(th_grid[i + 1])
        mid, half = 0.5 * (a + b), 0.5 * (b - a)
        seg = 0.0
        for xi, wi in zip(xq, wq):
            th = mid + half * float(xi)
            if th < 1e-14:
                val = b_imp / r_min
            else:
                st, ct = math.sin(th), math.cos(th)
                r = r_min / st
                dr = r_min * (ct * ct) / (st * (1.0 + st))
                n2_over_c2 = n2_diff_over_dr(r, dr) * (r_min / (st * (1.0 + st)))
                val = b_imp / math.sqrt(b_imp * b_imp + (r_min * r_min) * n2_over_c2)
            seg += float(wi) * val
        acc += half * seg
        phi_cum.append(acc)

    s_grid = np.linspace(0.0, S_max, 61)
    dt_cum = [0.0]
    acc_s = 0.0
    for i in range(len(s_grid) - 1):
        a, b = float(s_grid[i]), float(s_grid[i + 1])
        ua, ub = math.asinh(a / r_min), math.asinh(b / r_min)
        umid, uhalf = 0.5 * (ua + ub), 0.5 * (ub - ua)
        seg = 0.0
        for xi, wi in zip(xq, wq):
            u = umid + uhalf * float(xi)
            s = r_min * math.sinh(u)
            ds_du = r_min * math.cosh(u)
            r = math.hypot(r_min, s)
            dr = (s * s) / (r + r_min)
            ph, ps = phi_psi(r)
            n2 = (1.0 - 2.0 * ps) / (1.0 + 2.0 * ph)
            n2_over_s2 = n2_diff_over_dr(r, dr) / (r + r_min)
            val = (n2 / math.sqrt(n2 + (r_min * r_min) * n2_over_s2) - 1.0) * ds_du
            seg += float(wi) * val
        acc_s += uhalf * seg
        dt_cum.append(acc_s)

    phi_r1, _ = phi_psi(10.0 * b_imp)
    phi_r2, _ = phi_psi(1000.0 * b_imp)
    return {
        "solver_method": "gauss_legendre",
        "gl_order": int(cfg["gl_order"]),
        "chi": chi_val,
        "GM": GM,
        "b_imp": b_imp,
        "m_fp": m_fp,
        "r_min": r_min,
        "S_max": S_max,
        "theta_grid": th_grid.tolist(),
        "phi_cumulative": phi_cum,
        "shapiro_s_grid": s_grid.tolist(),
        "shapiro_dt_cumulative": dt_cum,
        "Phi_r1": phi_r1,
        "Phi_r2": phi_r2,
    }


def _cheb_diff_matrix(M: int) -> tuple[np.ndarray, np.ndarray]:
    k = np.arange(M + 1, dtype=np.float64)
    x = -np.cos(math.pi * k / M)
    c = np.ones(M + 1, dtype=np.float64)
    c[0] = 2.0
    c[-1] = 2.0
    c *= ((-1.0) ** k)
    X = np.tile(x, (M + 1, 1)).T
    dX = X - X.T
    D = (np.outer(c, 1.0 / c)) / (dX + np.eye(M + 1))
    D -= np.diag(np.sum(D, axis=1))
    return x, D


def _barycentric_cheb_eval(x_nodes: np.ndarray, f_nodes: np.ndarray, x_eval: np.ndarray) -> np.ndarray:
    M = len(x_nodes) - 1
    w = np.ones(M + 1, dtype=np.float64)
    w[0] = 0.5
    w[-1] = 0.5
    w *= ((-1.0) ** np.arange(M + 1))
    out = np.empty_like(x_eval, dtype=np.float64)
    for idx, xv in enumerate(x_eval):
        diff = xv - x_nodes
        j_hit = int(np.argmin(np.abs(diff)))
        if abs(diff[j_hit]) < 1e-14:
            out[idx] = f_nodes[j_hit]
        else:
            terms = w / diff
            out[idx] = float(np.dot(terms, f_nodes) / np.sum(terms))
    return out


def _solve_soliton_chebyshev(params: dict[str, float], M_cheb: int, N_out: int) -> dict[str, Any]:
    m_pi, mV, g_w, kappa4 = params["m_pi"], params["mV"], params["g_w"], params["kappa4"]
    r_min, R_max = 1.0e-3, 7.0
    c_coup = g_w / (2.0 * math.pi ** 2)
    x_c, D_x = _cheb_diff_matrix(M_cheb)
    L = R_max - r_min
    t_c = 0.5 * (x_c + 1.0)
    r_c = r_min + L * (0.06 * t_c + 0.94 * (t_c ** 3))
    dr_dx = 0.5 * L * (0.06 + 2.82 * (t_c ** 2))
    D_r = (1.0 / dr_dx)[:, None] * D_x
    D2_r = D_r @ D_r
    n = M_cheb + 1

    def solve_stage(mV_c: float, k4_c: float, state: np.ndarray) -> np.ndarray:
        kr = m_pi * R_max
        slope_F = (kr * kr + 2.0 * kr + 2.0) / (R_max * (1.0 + kr))

        def residual(z: np.ndarray) -> np.ndarray:
            F = z[:n]
            u = z[n:]
            Fp = D_r @ F
            Fpp = D2_r @ F
            up = D_r @ u
            upp = D2_r @ u
            sF = np.sin(F)
            s2F = np.sin(2.0 * F)
            w0p = (r_c * up - u) / (r_c * r_c)

            res_F = (
                (r_c * r_c + 2.0 * k4_c * sF * sF) * Fpp
                + 2.0 * r_c * Fp
                + k4_c * s2F * (Fp * Fp)
                - s2F * (1.0 + k4_c * (sF * sF) / (r_c * r_c))
                - (r_c * r_c) * (m_pi * m_pi) * sF
                - c_coup * w0p * (sF * sF)
            )
            res_u = upp - (mV_c * mV_c) * u - c_coup * Fp * (sF * sF) / r_c

            res_F[0] = (F[0] - math.pi) - Fp[0] * r_min
            res_F[-1] = Fp[-1] + slope_F * F[-1]
            res_u[0] = (r_min * up[0] - u[0]) - (1.0 / 3.0) * (mV_c * mV_c * u[0] + c_coup * (Fp[0] ** 3) * r_min) * (r_min * r_min)
            res_u[-1] = up[-1] + mV_c * u[-1]
            return np.concatenate([res_F, res_u])

        z = state.copy()
        for _ in range(30):
            r0 = residual(z)
            nr0 = float(np.linalg.norm(r0, ord=np.inf))
            if nr0 < 1e-11:
                break
            J = np.zeros((2 * n, 2 * n), dtype=np.float64)
            for j in range(2 * n):
                eps = 1e-7 * max(1.0, abs(z[j]))
                zp = z.copy()
                zp[j] += eps
                J[:, j] = (residual(zp) - r0) / eps
            dz = np.linalg.solve(J, -r0)
            alpha = 1.0
            while alpha > 1e-4:
                zn = z + alpha * dz
                if float(np.linalg.norm(residual(zn), ord=np.inf)) < nr0:
                    z = zn
                    break
                alpha *= 0.5
            else:
                z = z + alpha * dz
        final_res = float(np.linalg.norm(residual(z), ord=np.inf))
        if final_res > 1e-8:
            raise RuntimeError(f"Chebyshev soliton Newton failed to converge (res={final_res:.2e})")
        return z

    F_init = 2.0 * np.arctan((0.8 / r_c) ** 2) * np.exp(-0.5 * m_pi * r_c)
    u_init = r_c * 0.6 * np.exp(-1.5 * r_c)
    state = np.concatenate([F_init, u_init])
    for mV_s in (2.5, 4.5, 6.5, mV):
        k4_s = kappa4 if mV_s == mV else max(kappa4, 0.04)
        state = solve_stage(mV_s, k4_s, state)

    F_c = state[:n]
    u_c = state[n:]
    Fp_c = D_r @ F_c
    up_c = D_r @ u_c

    t_out = np.linspace(0.0, 1.0, N_out)
    x_out = 2.0 * t_out - 1.0
    r_out = r_min + L * (0.06 * t_out + 0.94 * (t_out ** 3))
    F_out = _barycentric_cheb_eval(x_c, F_c, x_out)
    Fp_out = _barycentric_cheb_eval(x_c, Fp_c, x_out)
    u_out = _barycentric_cheb_eval(x_c, u_c, x_out)
    up_out = _barycentric_cheb_eval(x_c, up_c, x_out)

    return {
        "cheb_M": int(M_cheb),
        "N_grid": int(N_out),
        "m_pi": m_pi,
        "mV": mV,
        "g_w": g_w,
        "kappa4": kappa4,
        "r": r_out.tolist(),
        "F": F_out.tolist(),
        "Fp": Fp_out.tolist(),
        "u": u_out.tolist(),
        "up": up_out.tolist(),
    }


def _audit_row19(cfg: dict[str, Any]) -> dict[str, Any]:
    M_c, N_o = int(cfg["cheb_M"]), int(cfg["bvp_out_N"])
    return {
        "p272": _solve_soliton_chebyshev(P272_SOLITON, M_c, N_o),
        "p282": _solve_soliton_chebyshev(P282_SOLITON, M_c, N_o),
        "mutation_light_fpi_GeV": 0.01,
    }


def _audit_row28() -> dict[str, Any]:
    """Analytic-derivative Newton-Raphson solver + exact implicit u'(z) = rho'(z)/(F_u - G_u) (ZERO FD!)."""
    eps = CHI_CONF
    r_val = (3.0 * eps - 1.0) / (3.0 * (1.0 - eps))
    ODE0 = 1.0 - OMEGA_M0

    def bf_b(u: float) -> tuple[float, float]:
        c = 1.0 - u
        num = u + eps * (2.0 - 3.0 * u)
        den = eps * c * (1.0 - eps)
        val = num / den
        dval = (1.0 - 3.0 * eps) / den + num / (eps * c * c * (1.0 - eps))
        return val, dval

    def bg_b(u: float) -> tuple[float, float]:
        c = 1.0 - u
        val = 3.0 * (c + r_val * c * c)
        dval = -3.0 * (1.0 + 2.0 * r_val * c)
        return val, dval

    u0 = 1.0e-5
    for _ in range(40):
        bf, dbf = bf_b(u0)
        bg, dbg = bg_b(u0)
        f = bg - ODE0 * bf
        df = dbg - ODE0 * dbf
        step = f / df
        u0 = max(1e-14, min(1.0 - 1e-8, u0 - step))
        if abs(step) < 1e-15 * max(1e-15, abs(u0)):
            break
    B_val = 3.0 / bf_b(u0)[0]

    def solve_u_nr(z: float) -> float:
        rho_z = 3.0 * OMEGA_M0 * ((1.0 + z) ** 3)
        u = min(0.5, max(1e-10, eps * rho_z / B_val))
        for _ in range(50):
            bf, dbf = bf_b(u)
            bg, dbg = bg_b(u)
            f = B_val * (bf - bg) - rho_z
            df = B_val * (dbf - dbg)
            step = f / df
            u = max(1e-15, min(1.0 - 1e-9, u - step))
            if abs(step) < 1e-15 * max(1e-15, abs(u)):
                break
        return u

    us = [solve_u_nr(z) for z in REDSHIFTS]
    u_primes: list[float] = []
    for z, u_v in zip(REDSHIFTS, us):
        _, dbf = bf_b(u_v)
        _, dbg = bg_b(u_v)
        rho_prime = 9.0 * OMEGA_M0 * ((1.0 + z) ** 2)
        u_primes.append(rho_prime / (B_val * (dbf - dbg)))

    return {
        "eps_alpha2": eps,
        "r_beta2_over_beta1": r_val,
        "B_val": B_val,
        "Omega_m0": OMEGA_M0,
        "c_GW_over_c": 1.0,
        "bare_beta_034": [0.0, 0.0, 0.0],
        "derivative_method": "implicit_analytic",
        "z_grid": list(REDSHIFTS),
        "u_grid": us,
        "u_prime_analytic": u_primes,
    }


def _execute_row_with_checkpoint(
    doc: dict[str, Any],
    out_path: Path,
    row_key: str,
    compute_fn,
    *,
    recover_hw: bool,
    recovery_reason: str,
) -> None:
    runs = doc["runs"]
    existing = runs.get(row_key)
    if isinstance(existing, dict):
        if existing.get("complete") is True:
            t0 = _utc_now()
            payload = compute_fn()
            doc["supplemental_repeats"].setdefault(row_key, []).append(
                {"attempt_id": str(uuid.uuid4()), "launch_utc": t0, "finish_utc": _utc_now(), "complete": True, "incomplete": False, **payload}
            )
            _atomic_write_json(out_path, doc)
            return
        is_pure_placeholder = existing.get("complete") is False and set(existing.keys()).issubset(PLACEHOLDER_ALLOWED_KEYS)
        if recover_hw and is_pure_placeholder:
            doc["aborted_attempts"].setdefault(row_key, []).append(
                {
                    "attempt_id": existing.get("attempt_id"),
                    "launch_utc": existing.get("launch_utc"),
                    "aborted_utc": _utc_now(),
                    "complete": False,
                    "incomplete": True,
                    "hardware_interruption_recovery": True,
                    "recovery_reason": recovery_reason,
                }
            )
            runs.pop(row_key, None)
            _atomic_write_json(out_path, doc)
        else:
            t0 = _utc_now()
            payload = compute_fn()
            doc["supplemental_repeats"].setdefault(row_key, []).append(
                {"attempt_id": str(uuid.uuid4()), "launch_utc": t0, "finish_utc": _utc_now(), "complete": True, "incomplete": False, **payload}
            )
            _atomic_write_json(out_path, doc)
            return

    att_id = str(uuid.uuid4())
    t_launch = _utc_now()
    runs[row_key] = {"attempt_id": att_id, "launch_utc": t_launch, "finish_utc": None, "complete": False, "incomplete": True}
    _atomic_write_json(out_path, doc)

    payload = compute_fn()
    runs[row_key] = {"attempt_id": att_id, "launch_utc": t_launch, "finish_utc": _utc_now(), "complete": True, "incomplete": False, **payload}
    _atomic_write_json(out_path, doc)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="M13.9 Clean-Room Independent G_audit Solver")
    ap.add_argument("--mode", choices=("calibration", "registered"), default="calibration")
    ap.add_argument("--allow-registered-runs", action="store_true", help="Explicit interlock override required for registered rungs")
    ap.add_argument("--out", type=Path, required=True, help="Output raw JSON path")
    ap.add_argument("--rk4-dt", type=float, default=None)
    ap.add_argument("--gl-order", type=int, default=None)
    ap.add_argument("--cheb-m", type=int, default=None)
    ap.add_argument("--bvp-out-n", type=int, default=None)
    ap.add_argument("--recover-hardware-interruption", action="store_true")
    ap.add_argument("--recovery-reason", type=str, default="evidenced_hardware_interruption")
    args = ap.parse_args(argv)

    cfg = dict(AUDIT_CONFIG[args.mode])
    if args.rk4_dt is not None:
        cfg["rk4_dt"] = args.rk4_dt
    if args.gl_order is not None:
        cfg["gl_order"] = args.gl_order
    if args.cheb_m is not None:
        cfg["cheb_M"] = args.cheb_m
    if args.bvp_out_n is not None:
        cfg["bvp_out_N"] = args.bvp_out_n

    cfg = resolve_and_enforce_interlock(args.mode, args.allow_registered_runs, cfg)

    if args.out.is_file():
        doc = json.loads(args.out.read_text(encoding="utf-8"))
        em = doc.get("metadata", {}) if isinstance(doc, dict) else {}
        mismatch = (
            not isinstance(doc, dict)
            or doc.get("schema_version") != SCHEMA_VERSION
            or em.get("task") != "M13.9"
            or em.get("role") != "g_audit"
            or em.get("mode") != args.mode
            or em.get("commit_pin") != COMMIT_PIN
            or not _configs_equal(em.get("audit_config"), cfg)
        )
        if mismatch:
            sys.stderr.write(
                f"[RESUME ISOLATION — EXIT 2] Refusing to resume incompatible output file {args.out} "
                f"(role={em.get('role')!r}, mode={em.get('mode')!r}, pin={em.get('commit_pin')!r}).\n"
            )
            return 2
        doc.setdefault("aborted_attempts", {})
        doc.setdefault("supplemental_repeats", {})
        doc.setdefault("runs", {})
    else:
        doc = {
            "schema_version": SCHEMA_VERSION,
            "metadata": {
                "task": "M13.9",
                "role": "g_audit",
                "mode": args.mode,
                "commit_pin": COMMIT_PIN,
                "attempt_id": str(uuid.uuid4()),
                "launch_utc": _utc_now(),
                "finish_utc": None,
                "complete": False,
                "audit_config": cfg,
            },
            "aborted_attempts": {},
            "supplemental_repeats": {},
            "runs": {},
        }
        _atomic_write_json(args.out, doc)

    for rk, fn in (
        ("row26", lambda: _audit_row26(cfg)),
        ("row27", lambda: _audit_row27(cfg)),
        ("row19", lambda: _audit_row19(cfg)),
        ("row28", _audit_row28),
    ):
        _execute_row_with_checkpoint(
            doc,
            args.out,
            rk,
            fn,
            recover_hw=args.recover_hardware_interruption,
            recovery_reason=args.recovery_reason,
        )

    doc["metadata"]["finish_utc"] = _utc_now()
    doc["metadata"]["complete"] = all(
        isinstance(doc["runs"].get(rk), dict) and doc["runs"][rk].get("complete") is True
        for rk in ("row26", "row27", "row19", "row28")
    )
    _atomic_write_json(args.out, doc)
    print(f"[M13.9 g_audit/{args.mode}] Wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
