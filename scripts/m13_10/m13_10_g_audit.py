#!/usr/bin/env python3
"""
M13.10 Clean-Room Independent 2nd-Route G_audit Solver
(Rows 2, 5, 6, 20, 23, 31 on pinned v0.2.1 @ 5f409928a37a2bb99b100a798d293ae198895e66).

Independent 2nd numerical routes (zero shared solver code with primary):
- Row 2:  Log-space Newton-Raphson Kaplan solver (zero brentq!).
- Row 5:  Fixed-step RK4 Larmor integrator + independent 3D dipole radii.
- Row 6:  1D generalized Gauss-Laguerre spherical integration of (4 pi / 3) int r^3 (-S_z') dr
          (zero 3D Cartesian grid!).
- Rows 20 & 23: Chebyshev-Gauss-Lobatto spectral weak-form Galerkin SL solver with
          Clenshaw-Curtis weights on BOTH P282 mixed-BC AND P259 Z=sech^4 (zero FD!).
- Row 31: Bidirectional outward+inward 4th-order Numerov shooting solver matched at
          classical turning points (zero matrix eigensolve!).

Hardening:
- Single-thread BLAS pinned before NumPy/SciPy import.
- Crossed-slot exit-2 CLI interlocks refusing --mode registered and ANY registered
  audit grid/order/step value without --allow-registered-runs.
- Crash-safe atomic pre-arm placeholder checkpointing + strict mode isolation +
  unconditional § 2 first-attempt retention.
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
from scipy.linalg import eigh
from scipy.optimize import brentq
from scipy.special import roots_genlaguerre

SCHEMA_VERSION = "m13_10_v3"
COMMIT_PIN = "5f409928a37a2bb99b100a798d293ae198895e66"
M_E_MEV = 0.51099895
ALPHA_WALL_INV = 137.0350228963814
ALPHA_WALL = 1.0 / ALPHA_WALL_INV
RY_EV = 0.5 * (M_E_MEV * 1.0e6) * (ALPHA_WALL ** 2)
HBAR_C_MEV_FM = 197.3269804
A0_FM = HBAR_C_MEV_FM / (M_E_MEV * ALPHA_WALL)
F_PI_MEV = 92.4
D_OVER_W_P272 = 5.020945798348426
MV_OVER_FPI_P272 = 8.41
M1_D_P272 = 1.7479103105827778
INV_D_P272_MEV = ((MV_OVER_FPI_P272 * F_PI_MEV) / M1_D_P272) / D_OVER_W_P272
LARMOR_T = 10.0
HYD_R_MAX = 45.0
ALL_ROWS = ("row2", "row5", "row6", "row20", "row23", "row31")

AUDIT_CONFIG: dict[str, dict[str, Any]] = {
    "calibration": {"rk4_dt": 1.25e-3, "lag_n": 32, "cheb_p282": 100, "cheb_p259": 240, "numerov_h": 0.025},
    "registered": {"rk4_dt": 0.5e-3, "lag_n": 48, "cheb_p282": 130, "cheb_p259": 300, "numerov_h": 0.015},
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
    """Resolve effective discrete RK4, even Chebyshev P259, and Numerov grids FIRST, then refuse ANY held-out grid (exit 2)."""
    dt_req = float(cfg["rk4_dt"])
    h_req = float(cfg["numerov_h"])
    if not (math.isfinite(dt_req) and dt_req > 0.0 and math.isfinite(h_req) and h_req > 0.0):
        sys.stderr.write("[CONFIG ERROR — EXIT 2] rk4_dt and numerov_h must be finite and positive.\n")
        sys.exit(2)
    rk4_n_steps = int(round(LARMOR_T / dt_req))
    numerov_N = int(round(HYD_R_MAX / h_req))
    if rk4_n_steps < 1 or numerov_N < 20:
        sys.stderr.write("[CONFIG ERROR — EXIT 2] Resolved rk4_n_steps or numerov_N out of range.\n")
        sys.exit(2)
    rk4_dt_eff = LARMOR_T / rk4_n_steps
    numerov_h_eff = HYD_R_MAX / numerov_N

    lag_n = int(cfg["lag_n"])
    cheb_p282 = int(cfg["cheb_p282"])
    cheb_p259_req = int(cfg["cheb_p259"])
    if lag_n < 4 or cheb_p282 < 10 or cheb_p259_req < 10:
        sys.stderr.write("[CONFIG ERROR — EXIT 2] lag_n/cheb orders out of range.\n")
        sys.exit(2)
    # _audit_p259_chebyshev forces even M (M + 1 if odd)! Resolve BEFORE guard!
    cheb_p259_eff = cheb_p259_req + (cheb_p259_req % 2)

    resolved: dict[str, Any] = {
        "rk4_dt": dt_req,
        "rk4_n_steps": rk4_n_steps,
        "rk4_dt_eff": rk4_dt_eff,
        "lag_n": lag_n,
        "cheb_p282": cheb_p282,
        "cheb_p259": cheb_p259_eff,
        "numerov_h": h_req,
        "numerov_N": numerov_N,
        "numerov_h_eff": numerov_h_eff,
    }

    violations: list[str] = []
    if mode == "registered":
        violations.append("--mode registered")
    if rk4_n_steps == 20000 or abs(rk4_dt_eff - 0.5e-3) <= 1e-12:
        violations.append(f"resolved rk4 grid (n_steps={rk4_n_steps}, dt_eff={rk4_dt_eff:g}) matches registered (20000, 5e-4)")
    if lag_n == 48:
        violations.append("lag_n=48 == registered 48")
    if cheb_p282 == 130:
        violations.append("cheb_p282=130 == registered 130")
    if cheb_p259_eff == 300:
        violations.append(f"resolved cheb_p259={cheb_p259_eff} (req={cheb_p259_req}) == registered 300")
    if numerov_N == 3000 or abs(numerov_h_eff - 0.015) <= 1e-12:
        violations.append(f"resolved numerov grid (N={numerov_N}, h_eff={numerov_h_eff:g}) matches registered (3000, 0.015)")

    if violations and not allow_registered:
        sys.stderr.write(
            "[INTERLOCK REFUSED — EXIT 2] Held-out registered M13.10 G_audit parameters are locked.\n"
            f"  Triggered guard(s): {'; '.join(violations)}\n"
            "  Pass --allow-registered-runs ONLY after the M13.10 pre-registration PR merges.\n"
        )
        sys.exit(2)
    return resolved


def _cheb_lobatto_and_cc(M: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    k = np.arange(M + 1, dtype=np.float64)
    theta = math.pi * k / M
    x = -np.cos(theta)
    c = np.ones(M + 1, dtype=np.float64)
    c[0] = 2.0
    c[-1] = 2.0
    c *= ((-1.0) ** k)
    X = np.tile(x, (M + 1, 1)).T
    dX = X - X.T
    D = (np.outer(c, 1.0 / c)) / (dX + np.eye(M + 1))
    D -= np.diag(np.sum(D, axis=1))

    w = np.zeros(M + 1, dtype=np.float64)
    ii = np.arange(1, M)
    v = np.ones(M - 1, dtype=np.float64)
    if M % 2 == 0:
        w[0] = 1.0 / (M * M - 1.0)
        w[-1] = w[0]
        for j in range(1, M // 2):
            v -= 2.0 * np.cos(2.0 * j * theta[ii]) / (4.0 * j * j - 1.0)
        v -= np.cos(M * theta[ii]) / (M * M - 1.0)
    else:
        w[0] = 1.0 / (M * M)
        w[-1] = w[0]
        for j in range(1, (M + 1) // 2):
            v -= 2.0 * np.cos(2.0 * j * theta[ii]) / (4.0 * j * j - 1.0)
    w[ii] = 2.0 * v / M
    return x, D, w


def _p282_spectral_meta(M: int) -> dict[str, float]:
    S = 0.4 * math.asinh(math.sqrt(10.0 ** 5 - 1.0))
    x, D_x, w_cc = _cheb_lobatto_and_cc(M)
    s = S * x
    D_s = D_x / S
    w_s = S * w_cc
    a2 = np.cosh(2.5 * s) ** 0.8
    K = D_s.T @ ((w_s * a2)[:, None] * D_s)
    Ki = K[1:-1, 1:-1]
    wi = w_s[1:-1]
    inv_sw = 1.0 / np.sqrt(wi)
    H = (inv_sw[:, None] * Ki) * inv_sw[None, :]
    ev = eigh(H, eigvals_only=True, subset_by_index=[0, 2])
    lam1 = float(ev[0])
    lam2 = float(ev[1])
    m_a1_over_m_rho = math.sqrt(lam2 / lam1)
    v_tot = 0.5 * float(np.dot(w_s, 1.0 / a2))
    m_rho_fpi = 775.26 / 92.4
    g5 = m_rho_fpi / math.sqrt(0.5 * lam1 * v_tot)
    inv_e4_sq = 137.035999 / (4.0 * math.pi)
    bulk_inv_e2 = 2.0 * S / (g5 * g5)
    face_delta = inv_e4_sq - bulk_inv_e2
    mu_MeV = 775.26 / math.sqrt(lam1)
    return {
        "S": S,
        "lam1": lam1,
        "lam2": lam2,
        "m_a1_over_m_rho": m_a1_over_m_rho,
        "bulk_inv_e2": bulk_inv_e2,
        "face_delta_inv_e2": face_delta,
        "mu_MeV": mu_MeV,
        "inv_d_MeV": mu_MeV / (2.0 * S),
    }


def _audit_row2(p282_meta: dict[str, float], cheb_p282: int) -> dict[str, Any]:
    def solve_nr(inv_d: float, m_V: float) -> dict[str, Any]:
        log_tgt = math.log(M_E_MEV / inv_d)
        z = max(1.5, -log_tgt + math.log(2.0 * max(1.0, -log_tgt)))
        for _ in range(40):
            f = math.log(z) - math.log(math.sinh(z)) - log_tgt
            df = 1.0 / z - 1.0 / math.tanh(z)
            step = f / df
            z -= step
            if abs(step) < 1e-15 * max(1.0, abs(z)):
                break
        return {"solver_method": "log_newton", "inv_d_MeV": inv_d, "z_e": z, "M_e_MeV": (z / math.tanh(z)) * inv_d, "m_V_MeV": m_V}

    inv_d_272 = INV_D_P272_MEV
    mV_272 = MV_OVER_FPI_P272 * F_PI_MEV
    p282_rec = solve_nr(p282_meta["inv_d_MeV"], 775.26)
    p282_rec["cheb_p282"] = int(cheb_p282)
    return {
        "p272": solve_nr(inv_d_272, mV_272),
        "p282": p282_rec,
        "p282_S": p282_meta["S"],
        "p282_lam1": p282_meta["lam1"],
        "p282_m_a1_over_m_rho": p282_meta["m_a1_over_m_rho"],
        "p272_mV_pred_MeV": mV_272,
    }


def _audit_row5(cfg: dict[str, Any]) -> dict[str, Any]:
    g_1loop = 2.0 * (1.0 + ALPHA_WALL / (2.0 * math.pi))
    n_steps = int(cfg["rk4_n_steps"])
    dt = float(cfg["rk4_dt_eff"])
    B_vec = np.array([0.0, 0.0, 1.0])
    S = np.array([0.5, 0.0, 0.0])
    stride = max(1, n_steps // 200)
    ts, sxs, sys_, szs = [0.0], [S[0]], [S[1]], [S[2]]
    for st in range(1, n_steps + 1):
        k1 = g_1loop * np.cross(S, B_vec)
        k2 = g_1loop * np.cross(S + 0.5 * dt * k1, B_vec)
        k3 = g_1loop * np.cross(S + 0.5 * dt * k2, B_vec)
        k4 = g_1loop * np.cross(S + dt * k3, B_vec)
        S = S + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        if st % stride == 0 or st == n_steps:
            ts.append(st * dt)
            sxs.append(float(S[0]))
            sys_.append(float(S[1]))
            szs.append(float(S[2]))

    rs = [3.0, 6.0, 12.0, 24.0]
    bmags = [0.5 * g_1loop / (rv ** 3) for rv in rs]
    return {
        "larmor_trace": {
            "solver_method": "RK4",
            "rk4_n_steps": n_steps,
            "rk4_dt_eff": dt,
            "t": ts,
            "Sx": sxs,
            "Sy": sys_,
            "Sz": szs,
        },
        "dipole_r": rs,
        "dipole_Bmag": bmags,
    }


def _audit_row6(cfg: dict[str, Any]) -> dict[str, Any]:
    lag_n = int(cfg["lag_n"])
    u_nodes, w_nodes = roots_genlaguerre(lag_n, 0.5)
    out: dict[str, Any] = {"solver_method": "gauss_laguerre", "lag_n": lag_n}
    for sig in (1.0, 2.0, 4.0):
        r = sig * np.sqrt(u_nodes)
        integrand = (
            (4.0 * math.pi / 3.0)
            * (r ** 3)
            * (r / (sig * sig))
            * ((math.pi * sig * sig) ** (-1.5))
            * (sig * sig / (2.0 * r))
            / np.sqrt(u_nodes)
        )
        out[f"sigma_{sig:.1f}"] = float(np.dot(w_nodes, integrand))
    return out


def _audit_p282_chebyshev(M: int, p282_meta: dict[str, float], n_modes: int = 60) -> dict[str, Any]:
    S = p282_meta["S"]
    delta_ratio = p282_meta["face_delta_inv_e2"] / p282_meta["bulk_inv_e2"]
    c_face = 2.0 * S * delta_ratio
    x, D_x, w_cc = _cheb_lobatto_and_cc(M)
    s = S * x
    D_s = D_x / S
    w_s = S * w_cc
    a2 = np.cosh(2.5 * s) ** 0.8

    K = D_s.T @ ((w_s * a2)[:, None] * D_s)
    M_diag = w_s.copy()
    M_diag[-1] += c_face
    inv_sw = 1.0 / np.sqrt(M_diag)
    H = (inv_sw[:, None] * K) * inv_sw[None, :]
    ev, vec = eigh(H, subset_by_index=[0, min(n_modes - 1, M)])
    psi = inv_sw[:, None] * vec
    psi0_S2 = float(psi[-1, 0] ** 2)
    masses, weights = [], []
    for k in range(1, len(ev)):
        if ev[k] <= 0.0:
            continue
        ck = float((psi[-1, k] ** 2) / psi0_S2)
        if ck > 1e-14:
            masses.append(math.sqrt(float(ev[k])))
            weights.append(ck)
    return {
        "solver_method": "chebyshev_lobatto_galerkin",
        "cheb_M": int(M),
        "n_modes_computed": int(len(ev)),
        "psi0_S2": psi0_S2,
        "kk_masses": masses,
        "kk_weights": weights,
    }


def _audit_p259_chebyshev(M: int, n_modes: int = 80) -> dict[str, Any]:
    if M % 2 != 0:
        M += 1
    L = 12.0
    x, D_x, w_cc = _cheb_lobatto_and_cc(M)
    y = L * x
    D_y = D_x / L
    w_y = L * w_cc
    V_pt = 4.0 - 6.0 / (np.cosh(y) ** 2)
    K_full = D_y.T @ (w_y[:, None] * D_y) + np.diag(w_y * V_pt)
    Ki = K_full[1:-1, 1:-1]
    wi = w_y[1:-1]
    inv_sw = 1.0 / np.sqrt(wi)
    H = (inv_sw[:, None] * Ki) * inv_sw[None, :]
    ev, vec = eigh(H, subset_by_index=[0, min(n_modes - 1, M - 2)])
    u = inv_sw[:, None] * vec
    c_idx = M // 2 - 1
    u0_sq_0 = float(u[c_idx, 0] ** 2)
    u1_sq_0 = float(u[c_idx, 1] ** 2)
    m1_odd_sq = float(ev[1])
    masses, weights = [], []
    for k in range(1, len(ev)):
        if ev[k] <= 0.0:
            continue
        ck = float((u[c_idx, k] ** 2) / u0_sq_0)
        if ck > 1e-12:
            masses.append(math.sqrt(float(ev[k])))
            weights.append(ck)
    return {
        "solver_method": "chebyshev_lobatto_galerkin",
        "cheb_M": int(M),
        "n_modes_computed": int(len(ev)),
        "u0_sq_0": u0_sq_0,
        "m1_odd_eval": m1_odd_sq,
        "m1_odd_u1_sq_0": u1_sq_0,
        "kk_masses": masses,
        "kk_weights": weights,
    }


def _audit_row31_numerov(cfg: dict[str, Any], p259_kk: dict[str, Any], p282_kk: dict[str, Any], p282_meta: dict[str, float]) -> dict[str, Any]:
    N = int(cfg["numerov_N"])
    h = float(cfg["numerov_h_eff"])
    r = np.arange(0, N + 1, dtype=np.float64) * h
    h2_12 = (h * h) / 12.0

    def mismatch(E_Ha: float, l_ang: int, m_idx: int) -> float:
        g = np.empty(N + 1, dtype=np.float64)
        g[0] = 0.0
        g[1:] = l_ang * (l_ang + 1) / (r[1:] ** 2) - 2.0 / r[1:] - 2.0 * E_Ha
        f = 1.0 - h2_12 * g

        def u_small(rv: float) -> float:
            c1 = -1.0 / (l_ang + 1.0)
            c2 = (1.0 - E_Ha * (l_ang + 1.0)) / ((l_ang + 1.0) * (2.0 * l_ang + 3.0))
            return (rv ** (l_ang + 1)) * (1.0 + c1 * rv + c2 * rv * rv)

        u_out = np.zeros(m_idx + 1, dtype=np.float64)
        u_out[0] = 0.0
        u_out[1] = u_small(r[1])
        u_out[2] = u_small(r[2])
        for k in range(2, m_idx):
            u_out[k + 1] = ((12.0 - 10.0 * f[k]) * u_out[k] - f[k - 1] * u_out[k - 1]) / f[k + 1]

        u_in = np.zeros(N + 1, dtype=np.float64)
        u_in[N] = 0.0
        u_in[N - 1] = 1.0e-12
        for k in range(N - 1, m_idx, -1):
            u_in[k - 1] = ((12.0 - 10.0 * f[k]) * u_in[k] - f[k + 1] * u_in[k + 1]) / f[k - 1]
            if abs(u_in[k - 1]) > 1e6:
                u_in[k - 1 : N + 1] *= 1e-6

        u_out_m = u_out[m_idx]
        u_in_m = u_in[m_idx]
        if abs(u_out_m) < 1e-30 or abs(u_in_m) < 1e-30:
            return 1.0
        u_left = u_out[m_idx - 1] / u_out_m
        u_right = u_in[m_idx + 1] / u_in_m
        return float(f[m_idx - 1] * u_left + f[m_idx + 1] * u_right - (12.0 - 10.0 * f[m_idx]))

    levels: dict[str, Any] = {"solver_method": "numerov_shooting", "numerov_N": N, "numerov_h_eff": h}
    for l_ang, lbl in ((0, "s"), (1, "p"), (2, "d")):
        for idx in range(3 - l_ang):
            n_p = idx + l_ang + 1
            E_ex = -0.5 / (n_p * n_p)
            r_match = min(2.0 * n_p * n_p, 20.0)
            m_idx = max(10, min(N - 10, int(round(r_match / h))))
            E_root = float(brentq(lambda E: mismatch(E, l_ang, m_idx), E_ex * 1.04, E_ex * 0.96, xtol=1e-14, rtol=1e-13))
            levels[f"{n_p}{lbl}"] = E_root * 2.0 * RY_EV
    # Compute independent finite-wall 1s shifts from G_audit's OWN Chebyshev KK arrays and lengths!
    w_259_fm = HBAR_C_MEV_FM / ((MV_OVER_FPI_P272 * F_PI_MEV) / M1_D_P272)
    w_259_over_a0 = w_259_fm / A0_FM
    shift_259 = sum(-8.0 * RY_EV * ck / ((2.0 + mk / w_259_over_a0) ** 2) for mk, ck in zip(p259_kk["kk_masses"], p259_kk["kk_weights"]))
    w_282_fm = HBAR_C_MEV_FM / p282_meta["mu_MeV"]
    w_282_over_a0 = w_282_fm / A0_FM
    shift_282 = sum(-8.0 * RY_EV * ck / ((2.0 + mk / w_282_over_a0) ** 2) for mk, ck in zip(p282_kk["kk_masses"], p282_kk["kk_weights"]))
    levels["w_259_fm"] = w_259_fm
    levels["w_282_fm"] = w_282_fm
    levels["p282_mu_MeV"] = p282_meta["mu_MeV"]
    levels["finite_wall_1s_shift_p259_eV"] = shift_259
    levels["finite_wall_1s_shift_p282_eV"] = shift_282
    return levels


def _prearm_all_rows(doc: dict[str, Any], out_path: Path) -> dict[str, str]:
    """Pre-arm ALL planned target rows atomically BEFORE any shared computation starts; return invocation-local map."""
    t_launch = str(doc["metadata"]["launch_utc"])
    prearms: dict[str, str] = {}
    for rk in ALL_ROWS:
        att_id = str(uuid.uuid4())
        doc["runs"][rk] = {"attempt_id": att_id, "launch_utc": t_launch, "finish_utc": None, "complete": False, "incomplete": True}
        prearms[rk] = att_id
    doc["metadata"]["prearmed_rows"] = list(ALL_ROWS)
    _atomic_write_json(out_path, doc)
    return prearms


def _execute_row_with_checkpoint(
    doc: dict[str, Any],
    out_path: Path,
    row_key: str,
    compute_fn,
    *,
    recover_hw: bool,
    recovery_reason: str,
    is_resume: bool | None = None,
    fresh_prearms: dict[str, str] | None = None,
) -> None:
    runs = doc.setdefault("runs", {})
    doc.setdefault("aborted_attempts", {})
    doc.setdefault("supplemental_repeats", {})
    meta = doc.get("metadata", {})
    valid_reason = isinstance(recovery_reason, str) and len(recovery_reason.strip()) >= 4

    existing = runs.get(row_key)
    if (
        is_resume is not True
        and isinstance(fresh_prearms, dict)
        and isinstance(existing, dict)
        and existing.get("complete") is False
        and fresh_prearms.get(row_key) == existing.get("attempt_id")
    ):
        att_id = str(existing["attempt_id"])
        t_launch = str(existing["launch_utc"])
        payload = compute_fn()
        runs[row_key] = {"attempt_id": att_id, "launch_utc": t_launch, "finish_utc": _utc_now(), "complete": True, "incomplete": False, **payload}
        _atomic_write_json(out_path, doc)
        return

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
        if recover_hw and valid_reason and is_pure_placeholder:
            t_abort = _utc_now()
            doc["aborted_attempts"].setdefault(row_key, []).append(
                {
                    "attempt_id": existing.get("attempt_id"),
                    "launch_utc": existing.get("launch_utc"),
                    "aborted_utc": t_abort,
                    "complete": False,
                    "incomplete": True,
                    "hardware_interruption_recovery": True,
                    "recovery_reason": recovery_reason.strip(),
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
    else:
        resumed = (
            is_resume is True
            or (is_resume is None and (
                meta.get("resumed_from_existing") is True
                or (fresh_prearms is None and out_path.is_file())
            ))
        )
        if resumed:
            prior_launch = str(meta.get("launch_utc") or _utc_now())
            if recover_hw and valid_reason:
                t_abort = _utc_now()
                doc["aborted_attempts"].setdefault(row_key, []).append(
                    {
                        "attempt_id": str(uuid.uuid4()),
                        "launch_utc": prior_launch,
                        "aborted_utc": t_abort,
                        "complete": False,
                        "incomplete": True,
                        "hardware_interruption_recovery": True,
                        "recovery_reason": recovery_reason.strip(),
                    }
                )
                _atomic_write_json(out_path, doc)
            else:
                runs[row_key] = {
                    "attempt_id": str(uuid.uuid4()),
                    "launch_utc": prior_launch,
                    "finish_utc": None,
                    "complete": False,
                    "incomplete": True,
                }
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
    ap = argparse.ArgumentParser(description="M13.10 Clean-Room Independent G_audit Solver")
    ap.add_argument("--mode", choices=("calibration", "registered"), default="calibration")
    ap.add_argument("--allow-registered-runs", action="store_true", help="Explicit interlock override required for registered rungs")
    ap.add_argument("--out", type=Path, required=True, help="Output raw JSON path")
    ap.add_argument("--rk4-dt", type=float, default=None)
    ap.add_argument("--lag-n", type=int, default=None)
    ap.add_argument("--cheb-p282", type=int, default=None)
    ap.add_argument("--cheb-p259", type=int, default=None)
    ap.add_argument("--numerov-h", type=float, default=None)
    ap.add_argument("--recover-hardware-interruption", action="store_true")
    ap.add_argument("--recovery-reason", type=str, default="evidenced_hardware_interruption")
    args = ap.parse_args(argv)

    cfg = dict(AUDIT_CONFIG[args.mode])
    if args.rk4_dt is not None:
        cfg["rk4_dt"] = args.rk4_dt
    if args.lag_n is not None:
        cfg["lag_n"] = args.lag_n
    if args.cheb_p282 is not None:
        cfg["cheb_p282"] = args.cheb_p282
    if args.cheb_p259 is not None:
        cfg["cheb_p259"] = args.cheb_p259
    if args.numerov_h is not None:
        cfg["numerov_h"] = args.numerov_h

    cfg = resolve_and_enforce_interlock(args.mode, args.allow_registered_runs, cfg)

    if args.recover_hardware_interruption and len(args.recovery_reason.strip()) < 4:
        sys.stderr.write("[CONFIG ERROR — EXIT 2] --recovery-reason must be a non-empty explanation (>= 4 chars).\n")
        return 2

    is_resume = args.out.is_file()
    fresh_prearms: dict[str, str] | None = None
    if is_resume:
        doc = json.loads(args.out.read_text(encoding="utf-8"))
        em = doc.get("metadata", {}) if isinstance(doc, dict) else {}
        mismatch = (
            not isinstance(doc, dict)
            or doc.get("schema_version") != SCHEMA_VERSION
            or em.get("task") != "M13.10"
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
        doc["metadata"]["resumed_from_existing"] = True
        doc.setdefault("aborted_attempts", {})
        doc.setdefault("supplemental_repeats", {})
        doc.setdefault("runs", {})
    else:
        doc = {
            "schema_version": SCHEMA_VERSION,
            "metadata": {
                "task": "M13.10",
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
        # Pre-arm ALL target rows atomically BEFORE any shared Chebyshev computation starts!
        fresh_prearms = _prearm_all_rows(doc, args.out)

    p282_meta_box: dict[str, dict[str, float]] = {}

    def _get_p282_meta() -> dict[str, float]:
        if "m" not in p282_meta_box:
            p282_meta_box["m"] = _p282_spectral_meta(int(cfg["cheb_p282"]))
        return p282_meta_box["m"]

    kk_pair: dict[str, Any] = {}

    def _ensure_kk() -> None:
        if not kk_pair:
            kk_pair["p282"] = _audit_p282_chebyshev(int(cfg["cheb_p282"]), _get_p282_meta())
            kk_pair["p259"] = _audit_p259_chebyshev(int(cfg["cheb_p259"]))

    def _get_r20() -> dict[str, Any]:
        _ensure_kk()
        pm = _get_p282_meta()
        return {
            "p282_bulk_inv_e2": pm["bulk_inv_e2"],
            "p282_face_delta_inv_e2": pm["face_delta_inv_e2"],
            "p282": kk_pair["p282"],
            "p259": kk_pair["p259"],
        }

    def _get_r23() -> dict[str, Any]:
        _ensure_kk()
        return {"p282": kk_pair["p282"], "p259": kk_pair["p259"]}

    def _get_r31() -> dict[str, Any]:
        _ensure_kk()
        return _audit_row31_numerov(cfg, kk_pair["p259"], kk_pair["p282"], _get_p282_meta())

    for rk, fn in (
        ("row2", lambda: _audit_row2(_get_p282_meta(), int(cfg["cheb_p282"]))),
        ("row5", lambda: _audit_row5(cfg)),
        ("row6", lambda: _audit_row6(cfg)),
        ("row20", _get_r20),
        ("row23", _get_r23),
        ("row31", _get_r31),
    ):
        _execute_row_with_checkpoint(
            doc,
            args.out,
            rk,
            fn,
            recover_hw=args.recover_hardware_interruption,
            recovery_reason=args.recovery_reason,
            is_resume=is_resume,
            fresh_prearms=fresh_prearms,
        )

    doc["metadata"]["finish_utc"] = _utc_now()
    doc["metadata"]["complete"] = all(
        isinstance(doc["runs"].get(rk), dict) and doc["runs"][rk].get("complete") is True
        for rk in ALL_ROWS
    )
    _atomic_write_json(args.out, doc)
    print(f"[M13.10 g_audit/{args.mode}] Wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
