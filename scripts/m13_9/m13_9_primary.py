#!/usr/bin/env python3
"""
M13.9 Primary Pure-CPU Solver (pin v2)
(Rows 26, 27, 19, 28 on pinned v0.2.1 @ 5f409928a37a2bb99b100a798d293ae198895e66).

Implements:
- Row 26: Visible-face bimetric mixing chi=b/a, 4x4 ADM double-coupling Hessian,
          6D Lorentz saddle det, decoupled 1-loop counterterm Vandermonde check,
          static weak-field 1/r potential, DOP853 GEM precession (R1/R2, a = -grad Phi + 4 v x B_g)
          + exact reciprocal-ratio (420.0) & positive g=+2.0 mutations.
- Row 27: Cancellation-free DOP853 null-geodesic light deflection, Shapiro delay,
          and signed gravitational redshift (R1: 61 pts, R2: 81 pts) + exposing vDVZ (chi=1e6) mutation.
- Row 19: Radial B_-=1 shadow-soliton BVP (scipy.integrate.solve_bvp) on both P272
          and P282 parameters across R1/R2 meshes, archiving raw (r, F, Fp, u, up) for
          exact raw energy & Derrick reconstruction + exact 10 MeV (0.010 GeV) control.
- Row 28: Shared c_dS=1 zero-bare-Lambda Hassan-Rosen FLRW history in u=1-c (R1/R2)
          via brentq + exact beta_1-only branch (q0 = -1 + 3*Om/(2*(2-Om)), c0^2 > 1)
          + off-shell detuned r=-0.6 sign test & fixed-r missing-c^2 control at z=10.

Hardening:
- Single-thread BLAS pinned before NumPy/SciPy import.
- Crossed-slot exit-2 CLI interlocks refusing --mode registered and ANY registered
  mesh/tolerance value in EITHER slot without --allow-registered-runs.
- Crash-safe atomic pre-arm placeholder checkpointing (tmp -> flush -> fsync -> os.replace)
  + strict resume identity/config verification (exit 2 on mismatch) + unconditional § 2
  first-attempt retention (supplemental_repeats & metadata-only aborted_attempts).
- Live Lean 4.37.1 axiom verification via `lake env lean Emergence.lean` (never hardcoded).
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
import re
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy.integrate import solve_bvp, solve_ivp
from scipy.optimize import brentq

SCHEMA_VERSION = "m13_9_v3"
COMMIT_PIN = "5f409928a37a2bb99b100a798d293ae198895e66"
CHI_CONF = (12.0 / 10.0) / (420.0 ** 2)
GM_REF = 2.0e-6
B_IMP_REF = 1.0
M_FP_REF = 1.0e-8
S_MAX_REF = 1000.0
OMEGA_M0 = 0.315
REDSHIFTS = [0.0, 0.5, 1.0, 2.0, 5.0, 10.0]

P272_SOLITON = {"m_pi": 139.57 / 92.4, "mV": 8.41, "g_w": 7.84510, "kappa4": 0.0173318}
P282_SOLITON = {"m_pi": 139.57 / 92.4, "mV": 775.26 / 92.4, "g_w": 8.68835, "kappa4": 0.0189271}

HELD_OUT_BVP_N = {400, 800}
HELD_OUT_ODE_RTOL = (1e-10, 1e-13)
HELD_OUT_COSMO_XTOL = (1e-11, 1e-15)
HELD_OUT_COSMO_DZ = (1e-4, 1e-5)
COSMO_RTOL_FLOOR = 1e-15
COSMO_CENTRAL_BRENT_XTOL = 1e-20
COSMO_MISSING_C2_BRENT_XTOL = 1e-20

RUNG_CONFIG: dict[str, dict[str, Any]] = {
    "calibration": {
        "ode_rtol": [1e-9, 1e-12],
        "ode_atol": [1e-12, 1e-14],
        "bvp_N": [300, 600],
        "cosmo_xtol": [1e-10, 1e-13],
        "cosmo_dz": [2e-4, 2e-5],
    },
    "registered": {
        "ode_rtol": [1e-10, 1e-13],
        "ode_atol": [1e-13, 1e-15],
        "bvp_N": [400, 800],
        "cosmo_xtol": [1e-11, 1e-15],
        "cosmo_dz": [1e-4, 1e-5],
    },
}

REQUIRED_LEAN_THEOREMS = (
    "Emergence.InducedTetradGravity.so13_first_order_invariance",
    "Emergence.InducedTetradGravity.so13_second_order_invariance",
    "Emergence.InducedTetradGravity.double_coupled_breaks_lapse_linearity",
    "Emergence.Pack3GravityDMCosmo.cassini_gamma_cleared",
    "Emergence.Pack3GravityDMCosmo.hr_self_accel_higuchi_stable",
)
STANDARD_LEAN_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}
PLACEHOLDER_ALLOWED_KEYS = {
    "attempt_id",
    "launch_utc",
    "finish_utc",
    "complete",
    "incomplete",
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Crash-safe atomic JSON write: tmp -> flush -> fsync -> os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    data = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    with tmp.open("w", encoding="utf-8") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _matches_any_float(val: float, targets: tuple[float, ...], rel_tol: float = 1e-9) -> bool:
    return any(abs(val - t) <= rel_tol * max(abs(t), 1e-30) for t in targets)


def _configs_equal(a: Any, b: dict[str, Any]) -> bool:
    if not isinstance(a, dict) or set(a.keys()) != set(b.keys()):
        return False
    for k, bv in b.items():
        av = a.get(k)
        if isinstance(bv, list):
            if not isinstance(av, list) or len(av) != len(bv):
                return False
            for x, y in zip(av, bv):
                if abs(float(x) - float(y)) > 1e-12 * max(abs(float(x)), abs(float(y)), 1e-30):
                    return False
        elif av != bv:
            return False
    return True


def resolve_cosmo_tolerances(xtol_raw: float) -> dict[str, float]:
    """Single source of truth resolving requested cosmo_xtol -> effective Brent tolerances."""
    req = float(xtol_raw)
    if not (math.isfinite(req) and req > 0.0):
        sys.stderr.write(f"[CONFIG ERROR — EXIT 2] cosmo_xtol must be finite and positive (got {xtol_raw!r}).\n")
        sys.exit(2)
    eff_rtol = max(req, COSMO_RTOL_FLOOR)
    return {
        "requested": req,
        "central_brent_xtol": COSMO_CENTRAL_BRENT_XTOL,
        "central_brent_rtol": eff_rtol,
        "missing_c2_brent_xtol": COSMO_MISSING_C2_BRENT_XTOL,
        "missing_c2_brent_rtol": eff_rtol,
    }


def enforce_registered_interlock(mode: str, allow_registered: bool, cfg: dict[str, Any]) -> None:
    """Crossed-slot & resolved-floor exit-2 CLI interlock refusing registered mode or held-out values in EITHER slot."""
    violations: list[str] = []
    if mode == "registered":
        violations.append("--mode registered")
    for idx, n_val in enumerate(cfg["bvp_N"]):
        if int(n_val) in HELD_OUT_BVP_N:
            violations.append(f"bvp_N[{idx}]={n_val} in held-out {sorted(HELD_OUT_BVP_N)}")
    for idx, rt in enumerate(cfg["ode_rtol"]):
        if _matches_any_float(float(rt), HELD_OUT_ODE_RTOL):
            violations.append(f"ode_rtol[{idx}]={rt:g} in held-out {HELD_OUT_ODE_RTOL}")
    for idx, xt in enumerate(cfg["cosmo_xtol"]):
        res_tol = resolve_cosmo_tolerances(float(xt))
        if res_tol["requested"] < COSMO_RTOL_FLOOR:
            violations.append(
                f"cosmo_xtol[{idx}]={res_tol['requested']:g} < floor {COSMO_RTOL_FLOOR:g} "
                f"(resolves to protected central_brent_rtol={res_tol['central_brent_rtol']:g})"
            )
        if _matches_any_float(res_tol["requested"], HELD_OUT_COSMO_XTOL) or _matches_any_float(
            res_tol["central_brent_rtol"], HELD_OUT_COSMO_XTOL
        ):
            violations.append(
                f"cosmo_xtol[{idx}]={res_tol['requested']:g} (resolved rtol={res_tol['central_brent_rtol']:g}) "
                f"in held-out {HELD_OUT_COSMO_XTOL}"
            )
    for idx, dz in enumerate(cfg["cosmo_dz"]):
        if _matches_any_float(float(dz), HELD_OUT_COSMO_DZ):
            violations.append(f"cosmo_dz[{idx}]={dz:g} in held-out {HELD_OUT_COSMO_DZ}")

    if violations and not allow_registered:
        sys.stderr.write(
            "[INTERLOCK REFUSED — EXIT 2] Held-out registered M13.9 parameters are locked.\n"
            f"  Triggered guard(s): {'; '.join(violations)}\n"
            "  Pass --allow-registered-runs ONLY after the M13.9 pre-registration PR merges.\n"
        )
        sys.exit(2)


def _collect_lean_receipt(repo_root: Path | None) -> dict[str, Any]:
    """Execute live Lean 4.37.1 axiom check against formal/Emergence.lean (never hardcoded)."""
    if repo_root is None:
        cand = Path(__file__).resolve().parents[2]
        repo_root = cand if (cand / "formal" / "Emergence.lean").is_file() else Path.cwd()
    formal_dir = repo_root / "formal"
    tc_path = formal_dir / "lean-toolchain"
    lean_toolchain = tc_path.read_text(encoding="utf-8").strip() if tc_path.is_file() else None
    receipt: dict[str, Any] = {
        "commit": COMMIT_PIN,
        "lean_toolchain": lean_toolchain,
        "verified_live": False,
        "returncode": None,
        "zero_custom_axioms": False,
        "verified_theorems": [],
        "theorem_axioms": {},
        "scope_note": (
            "Lean 4.37.1 modules Emergence.InducedTetradGravity and Emergence.Pack3GravityDMCosmo "
            "machine-check the algebraic SO(1,3) invariance, 3+1 ADM lapse nonlinearity, Cassini "
            "gamma-window, and de Sitter Higuchi stability inequalities; they do not formalize the "
            "numerical DOP853/BVP/FLRW ODE solutions, which M13.9 verifies numerically."
        ),
    }
    if not (formal_dir / "Emergence.lean").is_file():
        receipt["error"] = f"formal_dir_not_found:{formal_dir}"
        return receipt
    try:
        proc = subprocess.run(
            ["lake", "env", "lean", "Emergence.lean"],
            cwd=str(formal_dir),
            capture_output=True,
            text=True,
            timeout=180,
        )
    except Exception as exc:
        receipt["error"] = f"lake_exec_error:{type(exc).__name__}:{exc}"
        return receipt
    receipt["returncode"] = int(proc.returncode)
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    ax_re = re.compile(r"'([^']+)'\s+depends on axioms:\s*\[([^\]]*)\]")
    found: dict[str, list[str]] = {}
    for m in ax_re.finditer(combined):
        tname = m.group(1).strip()
        axs = [a.strip() for a in m.group(2).split(",") if a.strip()]
        if tname in REQUIRED_LEAN_THEOREMS:
            found[tname] = axs
    receipt["theorem_axioms"] = found
    verified_list = [
        t for t in REQUIRED_LEAN_THEOREMS
        if t in found and len(found[t]) > 0 and set(found[t]).issubset(STANDARD_LEAN_AXIOMS)
    ]
    receipt["verified_theorems"] = verified_list
    receipt["verified_live"] = (proc.returncode == 0)
    receipt["zero_custom_axioms"] = (
        proc.returncode == 0
        and lean_toolchain == "leanprover/lean4:v4.37.1"
        and len(verified_list) == len(REQUIRED_LEAN_THEOREMS)
    )
    return receipt


def _solve_gem_dop853(g_gem: float, B0: float, rtol: float, atol: float, n_pts: int = 201, T: float = 20.0) -> dict[str, Any]:
    # Metric ds^2 = -(1+2 Phi) dt^2 + 8 (A_g . dx) dt + (1-2 Psi) dx^2 => a = -grad Phi + g_GEM v x B_g
    t_eval = np.linspace(0.0, T, n_pts)
    sol = solve_ivp(
        lambda t, y: [g_gem * B0 * y[1], -g_gem * B0 * y[0]],
        (0.0, T),
        [1.0, 0.0],
        method="DOP853",
        t_eval=t_eval,
        rtol=rtol,
        atol=atol,
    )
    if not sol.success:
        raise RuntimeError(f"GEM DOP853 failed: {sol.message}")
    return {
        "solver_method": "DOP853",
        "rtol": float(rtol),
        "atol": float(atol),
        "B0": B0,
        "t": sol.t.tolist(),
        "vx": sol.y[0].tolist(),
        "vy": sol.y[1].tolist(),
    }


def _compute_row26(cfg: dict[str, Any]) -> dict[str, Any]:
    a, b, N, M = 1.0, 1.0, 1.0, 1.0
    s = a * a + b * b
    A, B, C = s * a * a, s * b * b, (a * b) ** 2
    F = math.sqrt(A * N * N + B * M * M)
    H4 = np.diag([s * A * B * M * M / (F ** 3), -s * C / F, -s * C / F, -s * C / F])

    H6 = 2.0 * np.diag([1.0, 1.0, 1.0, -1.0, -1.0, -1.0])
    det_H6 = float(np.linalg.det(H6))

    lams = np.array([0.5, 1.0, 1.5, 2.0, 2.5], dtype=np.float64)
    binom = np.array([1.0, 4.0, 6.0, 4.0, 1.0], dtype=np.float64)
    V = np.vstack([binom[n] * (lams ** n) for n in range(5)]).T
    rhs = 1.3 + 2.7 * (lams ** 4)
    db = np.linalg.solve(V, rhs)
    db_123 = [0.0 if abs(float(x)) < 1e-14 else float(x) for x in db[1:4]]

    r_stat = np.array([10.0, 30.0, 100.0, 300.0, 1000.0], dtype=np.float64)
    phi_stat = -(GM_REF / r_stat) * (1.0 + (4.0 / 3.0) * CHI_CONF * np.exp(-M_FP_REF * r_stat)) / (1.0 + (4.0 / 3.0) * CHI_CONF)

    rt1, rt2 = cfg["ode_rtol"]
    at1, at2 = cfg["ode_atol"]
    return {
        "disclosures": {"supplied_gravity_action_disclosed": True, "G_N_supplied_not_derived": True},
        "CR_plus_conformal": 10.0,
        "CR_minus_mirror": 12.0,
        "Lambda_minus_over_Lambda_plus": 1.0 / 420.0,
        "adm_hessian_4x4_unit": H4.tolist(),
        "lorentz_H6_det_unit": det_H6,
        "decoupled_delta_beta_123": db_123,
        "static_r": r_stat.tolist(),
        "static_Phi": phi_stat.tolist(),
        "gem_R1": _solve_gem_dop853(4.0, 1.0, rt1, at1, n_pts=101, T=20.0),
        "gem_R2": _solve_gem_dop853(4.0, 1.0, rt2, at2, n_pts=201, T=20.0),
        "mutation_inverted_Lambda_ratio": 420.0,
        "mutation_gem_g2": _solve_gem_dop853(2.0, 1.0, rt2, at2, n_pts=101, T=20.0),
    }


def _solve_optics_dop853(chi_val: float, rtol: float, atol: float, n_pts: int = 81) -> dict[str, Any]:
    GM, b_imp, m_fp, S_max = GM_REF, B_IMP_REF, M_FP_REF, S_MAX_REF
    c_phi = GM / (1.0 + (4.0 / 3.0) * chi_val)
    w_phi = (4.0 / 3.0) * chi_val
    w_psi = (2.0 / 3.0) * chi_val

    def phi_psi(r: float) -> tuple[float, float]:
        em = math.exp(-m_fp * r)
        return -c_phi * (1.0 + w_phi * em) / r, -c_phi * (1.0 + w_psi * em) / r

    def n_of_r(r: float) -> float:
        ph, ps = phi_psi(r)
        return math.sqrt((1.0 - 2.0 * ps) / (1.0 + 2.0 * ph))

    r_min = float(brentq(lambda r: r * n_of_r(r) - b_imp, 0.8 * b_imp, 1.2 * b_imp, xtol=1e-15, rtol=1e-15))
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

    def rhs_theta(theta: float, _y: np.ndarray) -> list[float]:
        if theta < 1e-14:
            return [b_imp / r_min]
        st = math.sin(theta)
        ct = math.cos(theta)
        r = r_min / st
        dr = r_min * (ct * ct) / (st * (1.0 + st))
        n2_over_c2 = n2_diff_over_dr(r, dr) * (r_min / (st * (1.0 + st)))
        denom = b_imp * b_imp + (r_min * r_min) * n2_over_c2
        return [b_imp / math.sqrt(denom)]

    th_eval = np.linspace(0.0, 0.5 * math.pi, n_pts)
    sol_th = solve_ivp(rhs_theta, (0.0, 0.5 * math.pi), [0.0], method="DOP853", t_eval=th_eval, rtol=rtol, atol=atol)
    if not sol_th.success:
        raise RuntimeError(f"Optics theta ODE failed: {sol_th.message}")

    def rhs_shapiro(s: float, _y: np.ndarray) -> list[float]:
        r = math.hypot(r_min, s)
        dr = (s * s) / (r + r_min)
        ph, ps = phi_psi(r)
        n2 = (1.0 - 2.0 * ps) / (1.0 + 2.0 * ph)
        n2_over_s2 = n2_diff_over_dr(r, dr) / (r + r_min)
        denom_over_s2 = n2 + (r_min * r_min) * n2_over_s2
        dt_ds = n2 / math.sqrt(denom_over_s2)
        return [dt_ds - 1.0]

    s_eval = np.linspace(0.0, S_max, n_pts)
    sol_sh = solve_ivp(rhs_shapiro, (0.0, S_max), [0.0], method="DOP853", t_eval=s_eval, rtol=rtol, atol=atol)
    if not sol_sh.success:
        raise RuntimeError(f"Optics Shapiro ODE failed: {sol_sh.message}")

    phi_r1, _ = phi_psi(10.0 * b_imp)
    phi_r2, _ = phi_psi(1000.0 * b_imp)
    return {
        "solver_method": "DOP853",
        "rtol": float(rtol),
        "atol": float(atol),
        "chi": chi_val,
        "GM": GM,
        "b_imp": b_imp,
        "m_fp": m_fp,
        "r_min": r_min,
        "S_max": S_max,
        "theta_grid": sol_th.t.tolist(),
        "phi_cumulative": sol_th.y[0].tolist(),
        "shapiro_s_grid": sol_sh.t.tolist(),
        "shapiro_dt_cumulative": sol_sh.y[0].tolist(),
        "Phi_r1": phi_r1,
        "Phi_r2": phi_r2,
    }


def _compute_row27(cfg: dict[str, Any]) -> dict[str, Any]:
    rt1, rt2 = cfg["ode_rtol"]
    at1, at2 = cfg["ode_atol"]
    return {
        "disclosures": {"supplied_bimetric_exterior_disclosed": True},
        "optics_R1": _solve_optics_dop853(CHI_CONF, rt1, at1, n_pts=61),
        "optics_R2": _solve_optics_dop853(CHI_CONF, rt2, at2, n_pts=81),
        "mutation_vdvz": _solve_optics_dop853(1.0e6, rt2, at2, n_pts=61),
    }


def _solve_soliton_bvp(params: dict[str, float], N_out: int) -> dict[str, Any]:
    m_pi, mV, g_w, kappa4 = params["m_pi"], params["mV"], params["g_w"], params["kappa4"]
    r_min, R_max = 1.0e-3, 7.0
    c_coup = g_w / (2.0 * math.pi ** 2)
    r_mesh = np.geomspace(r_min, R_max, N_out)
    r_mesh[0], r_mesh[-1] = r_min, R_max

    def make_ode_bc(mV_c: float, k4_c: float):
        def ode(r: np.ndarray, y: np.ndarray) -> np.ndarray:
            F, Fp, u, up = y
            sF = np.sin(F)
            s2F = np.sin(2.0 * F)
            w0p = (r * up - u) / (r * r)
            denom = r * r + 2.0 * k4_c * (sF * sF)
            Fpp = (
                -2.0 * r * Fp
                - k4_c * s2F * (Fp * Fp)
                + s2F * (1.0 + k4_c * (sF * sF) / (r * r))
                + (r * r) * (m_pi * m_pi) * sF
                + c_coup * w0p * (sF * sF)
            ) / denom
            upp = (mV_c * mV_c) * u + c_coup * Fp * (sF * sF) / r
            return np.vstack([Fp, Fpp, up, upp])

        def bc(ya: np.ndarray, yb: np.ndarray) -> np.ndarray:
            Fa, Fpa, ua, upa = ya
            Fb, Fpb, ub, upb = yb
            bc_F0 = (Fa - math.pi) - Fpa * r_min
            bc_u0 = (r_min * upa - ua) - (1.0 / 3.0) * (mV_c * mV_c * ua + c_coup * (Fpa ** 3) * r_min) * (r_min * r_min)
            kr = m_pi * R_max
            slope_F = (kr * kr + 2.0 * kr + 2.0) / (R_max * (1.0 + kr))
            return np.array([bc_F0, bc_u0, Fpb + slope_F * Fb, upb + mV_c * ub])

        return ode, bc

    F0 = 2.0 * np.arctan((0.8 / r_mesh) ** 2) * np.exp(-0.5 * m_pi * r_mesh)
    u0 = r_mesh * 0.6 * np.exp(-1.5 * r_mesh)
    y_c = np.vstack([F0, np.gradient(F0, r_mesh), u0, np.gradient(u0, r_mesh)])
    x_c = r_mesh
    for mV_s in (2.5, 4.5, 6.5, mV):
        k4_s = kappa4 if mV_s == mV else max(kappa4, 0.04)
        sol = solve_bvp(*make_ode_bc(mV_s, k4_s), x_c, y_c, tol=1e-7, bc_tol=1e-9, max_nodes=30000)
        if not sol.success:
            raise RuntimeError(f"Soliton BVP homotopy failed at mV={mV_s}: {sol.message}")
        x_c, y_c = sol.x, sol.y
    sol = solve_bvp(*make_ode_bc(mV, kappa4), x_c, y_c, tol=1e-8, bc_tol=1e-10, max_nodes=50000)
    if not sol.success:
        raise RuntimeError(f"Soliton BVP polish failed: {sol.message}")

    t = np.linspace(0.0, 1.0, N_out)
    r = r_min + (R_max - r_min) * (0.04 * t + 0.96 * (t ** 3))
    F, Fp, u, up = sol.sol(r)
    return {
        "N_grid": int(N_out),
        "m_pi": m_pi,
        "mV": mV,
        "g_w": g_w,
        "kappa4": kappa4,
        "r": r.tolist(),
        "F": F.tolist(),
        "Fp": Fp.tolist(),
        "u": u.tolist(),
        "up": up.tolist(),
    }


def _compute_row19(cfg: dict[str, Any]) -> dict[str, Any]:
    n1, n2 = int(cfg["bvp_N"][0]), int(cfg["bvp_N"][1])
    return {
        "disclosures": {
            "linear_f_matter_repulsion_disclosed": True,
            "relic_abundance_derived": False,
            "halo_profile_derived": False,
        },
        "Q_EM_shadow": 0,
        "p272_R1": _solve_soliton_bvp(P272_SOLITON, n1),
        "p272_R2": _solve_soliton_bvp(P272_SOLITON, n2),
        "p282_R1": _solve_soliton_bvp(P282_SOLITON, n1),
        "p282_R2": _solve_soliton_bvp(P282_SOLITON, n2),
        "mutation_light_fpi_GeV": 0.01,
    }


def _solve_hr_cosmo(xtol: float, dz: float) -> dict[str, Any]:
    eps = CHI_CONF
    r_val = (3.0 * eps - 1.0) / (3.0 * (1.0 - eps))
    ODE0 = 1.0 - OMEGA_M0

    def bf_over_B_u(u: float) -> float:
        c = 1.0 - u
        return (u + eps * (2.0 - 3.0 * u)) / (eps * c * (1.0 - eps))

    def bg_over_B_u(u: float) -> float:
        c = 1.0 - u
        return 3.0 * (c + r_val * c * c)

    tol_spec = resolve_cosmo_tolerances(xtol)
    xt_b = tol_spec["central_brent_xtol"]
    rt_b = tol_spec["central_brent_rtol"]
    u0 = float(brentq(lambda u: bg_over_B_u(u) / bf_over_B_u(u) - ODE0, 1e-12, 1.0 - 1e-6, xtol=xt_b, rtol=rt_b))
    B_val = 3.0 / bf_over_B_u(u0)

    def solve_u(z: float) -> float:
        rho_z = 3.0 * OMEGA_M0 * ((1.0 + z) ** 3)
        return float(brentq(lambda u: B_val * (bf_over_B_u(u) - bg_over_B_u(u)) - rho_z, 1e-15, 1.0 - 1e-8, xtol=xt_b, rtol=rt_b))

    return {
        "eps_alpha2": eps,
        "r_beta2_over_beta1": r_val,
        "B_val": B_val,
        "Omega_m0": OMEGA_M0,
        "c_GW_over_c": 1.0,
        "bare_beta_034": [0.0, 0.0, 0.0],
        "brent_xtol": xt_b,
        "brent_rtol": rt_b,
        "dz": dz,
        "z_grid": list(REDSHIFTS),
        "u_grid": [solve_u(z) for z in REDSHIFTS],
        "u_grid_plus_dz": [solve_u(z + dz) for z in REDSHIFTS],
        "u_grid_minus_dz": [solve_u(z - dz) for z in REDSHIFTS],
    }


def _compute_row28(cfg: dict[str, Any]) -> dict[str, Any]:
    xt1, xt2 = cfg["cosmo_xtol"]
    dz1, dz2 = cfg["cosmo_dz"]
    c1 = _solve_hr_cosmo(xt1, dz1)
    c2 = _solve_hr_cosmo(xt2, dz2)

    # Exact beta_1-only (r=0) branch: y = Om(1+z)^3 + (1-Om)/y => w_DE(0) = -2/(2-Om), q0 = -1 + 3*Om/(2*(2-Om)), c0^2 = (1-Om)/(3*eps) > 1
    w_b1 = -2.0 / (2.0 - OMEGA_M0)
    q_b1 = -1.0 + 3.0 * OMEGA_M0 / (2.0 * (2.0 - OMEGA_M0))
    c0_sq_b1 = (1.0 - OMEGA_M0) / (3.0 * CHI_CONF)
    c0_b1 = math.sqrt(c0_sq_b1)
    B_b1 = 3.0 * CHI_CONF * c0_b1

    # Missing-c^2 control away from c = 1 (at z = 10) holding the SAME tuned r and B fixed:
    # Correct: B*(bf(u) - bg(u)) = rho(10); Missing c^2: B*(bf(u)/(1-u)^2 - bg(u)) = rho(10)
    eps = CHI_CONF
    r_fixed = c2["r_beta2_over_beta1"]
    B_fixed = c2["B_val"]
    z_ctrl = 10.0
    rho_ctrl = 3.0 * OMEGA_M0 * ((1.0 + z_ctrl) ** 3)

    def bf_u(u: float) -> float:
        c = 1.0 - u
        return (u + eps * (2.0 - 3.0 * u)) / (eps * c * (1.0 - eps))

    def bg_u(u: float) -> float:
        c = 1.0 - u
        return 3.0 * (c + r_fixed * c * c)

    mc2_tol = resolve_cosmo_tolerances(xt2)
    u10_noc2 = float(
        brentq(
            lambda u: B_fixed * (bf_u(u) / ((1.0 - u) ** 2) - bg_u(u)) - rho_ctrl,
            1e-15,
            1.0 - 1e-8,
            xtol=mc2_tol["missing_c2_brent_xtol"],
            rtol=mc2_tol["missing_c2_brent_rtol"],
        )
    )

    return {
        "disclosures": {
            "r_tuning_disclosed": True,
            "flrw_perturbation_health_open_disclosed": True,
            "coupled_f_dm_distinct_branch_disclosed": True,
            "c_GW_unity_supplied_disclosed": True,
        },
        "cosmo_R1": c1,
        "cosmo_R2": c2,
        "beta1_only_crosscheck": {
            "w_DE_0": w_b1,
            "q0": q_b1,
            "c0_sq": c0_sq_b1,
            "c0": c0_b1,
            "B_beta1": B_b1,
        },
        "mutation_detuned_r": -0.6,
        "mutation_missing_c2_z10": {
            "z": z_ctrl,
            "r_fixed": r_fixed,
            "B_fixed": B_fixed,
            "brent_xtol": mc2_tol["missing_c2_brent_xtol"],
            "brent_rtol": mc2_tol["missing_c2_brent_rtol"],
            "u_exact": c2["u_grid"][-1],
            "u_missing_c2": u10_noc2,
        },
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
    """Crash-safe pre-arm placeholder & unconditional § 2 first-attempt retention."""
    runs = doc["runs"]
    existing = runs.get(row_key)

    if isinstance(existing, dict):
        if existing.get("complete") is True:
            t0 = _utc_now()
            payload = compute_fn()
            entry = {
                "attempt_id": str(uuid.uuid4()),
                "launch_utc": t0,
                "finish_utc": _utc_now(),
                "complete": True,
                "incomplete": False,
                **payload,
            }
            doc["supplemental_repeats"].setdefault(row_key, []).append(entry)
            _atomic_write_json(out_path, doc)
            return
        is_pure_placeholder = (
            existing.get("complete") is False
            and set(existing.keys()).issubset(PLACEHOLDER_ALLOWED_KEYS)
        )
        if recover_hw and is_pure_placeholder:
            stub = {
                "attempt_id": existing.get("attempt_id"),
                "launch_utc": existing.get("launch_utc"),
                "aborted_utc": _utc_now(),
                "complete": False,
                "incomplete": True,
                "hardware_interruption_recovery": True,
                "recovery_reason": recovery_reason,
            }
            doc["aborted_attempts"].setdefault(row_key, []).append(stub)
            runs.pop(row_key, None)
            _atomic_write_json(out_path, doc)
        else:
            t0 = _utc_now()
            payload = compute_fn()
            entry = {
                "attempt_id": str(uuid.uuid4()),
                "launch_utc": t0,
                "finish_utc": _utc_now(),
                "complete": True,
                "incomplete": False,
                **payload,
            }
            doc["supplemental_repeats"].setdefault(row_key, []).append(entry)
            _atomic_write_json(out_path, doc)
            return

    att_id = str(uuid.uuid4())
    t_launch = _utc_now()
    runs[row_key] = {
        "attempt_id": att_id,
        "launch_utc": t_launch,
        "finish_utc": None,
        "complete": False,
        "incomplete": True,
    }
    _atomic_write_json(out_path, doc)

    payload = compute_fn()
    runs[row_key] = {
        "attempt_id": att_id,
        "launch_utc": t_launch,
        "finish_utc": _utc_now(),
        "complete": True,
        "incomplete": False,
        **payload,
    }
    _atomic_write_json(out_path, doc)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="M13.9 Primary Pure-CPU Solver")
    ap.add_argument("--mode", choices=("calibration", "registered"), default="calibration")
    ap.add_argument("--allow-registered-runs", action="store_true", help="Explicit interlock override required for registered rungs")
    ap.add_argument("--out", type=Path, required=True, help="Output raw JSON path")
    ap.add_argument("--repo-root", type=Path, default=None, help="Path to emergence repo root for live Lean 4.37.1 check")
    ap.add_argument("--bvp-n1", type=int, default=None)
    ap.add_argument("--bvp-n2", type=int, default=None)
    ap.add_argument("--ode-rtol1", type=float, default=None)
    ap.add_argument("--ode-rtol2", type=float, default=None)
    ap.add_argument("--cosmo-xtol1", type=float, default=None)
    ap.add_argument("--cosmo-xtol2", type=float, default=None)
    ap.add_argument("--cosmo-dz1", type=float, default=None)
    ap.add_argument("--cosmo-dz2", type=float, default=None)
    ap.add_argument("--recover-hardware-interruption", action="store_true", help="Archive pure incomplete pre-arm stub into aborted_attempts")
    ap.add_argument("--recovery-reason", type=str, default="evidenced_hardware_interruption")
    args = ap.parse_args(argv)

    cfg = {k: list(v) for k, v in RUNG_CONFIG[args.mode].items()}
    if args.bvp_n1 is not None:
        cfg["bvp_N"][0] = args.bvp_n1
    if args.bvp_n2 is not None:
        cfg["bvp_N"][1] = args.bvp_n2
    if args.ode_rtol1 is not None:
        cfg["ode_rtol"][0] = args.ode_rtol1
    if args.ode_rtol2 is not None:
        cfg["ode_rtol"][1] = args.ode_rtol2
    if args.cosmo_xtol1 is not None:
        cfg["cosmo_xtol"][0] = args.cosmo_xtol1
    if args.cosmo_xtol2 is not None:
        cfg["cosmo_xtol"][1] = args.cosmo_xtol2
    if args.cosmo_dz1 is not None:
        cfg["cosmo_dz"][0] = args.cosmo_dz1
    if args.cosmo_dz2 is not None:
        cfg["cosmo_dz"][1] = args.cosmo_dz2

    enforce_registered_interlock(args.mode, args.allow_registered_runs, cfg)

    if args.out.is_file():
        doc = json.loads(args.out.read_text(encoding="utf-8"))
        em = doc.get("metadata", {}) if isinstance(doc, dict) else {}
        mismatch = (
            not isinstance(doc, dict)
            or doc.get("schema_version") != SCHEMA_VERSION
            or em.get("task") != "M13.9"
            or em.get("role") != "primary"
            or em.get("mode") != args.mode
            or em.get("commit_pin") != COMMIT_PIN
            or not _configs_equal(em.get("rungs"), cfg)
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
        if "lean_receipt" not in doc:
            doc["lean_receipt"] = _collect_lean_receipt(args.repo_root)
    else:
        doc = {
            "schema_version": SCHEMA_VERSION,
            "metadata": {
                "task": "M13.9",
                "role": "primary",
                "mode": args.mode,
                "commit_pin": COMMIT_PIN,
                "attempt_id": str(uuid.uuid4()),
                "launch_utc": _utc_now(),
                "finish_utc": None,
                "complete": False,
                "rungs": cfg,
            },
            "lean_receipt": _collect_lean_receipt(args.repo_root),
            "aborted_attempts": {},
            "supplemental_repeats": {},
            "runs": {},
        }
        _atomic_write_json(args.out, doc)

    for rk, fn in (
        ("row26", lambda: _compute_row26(cfg)),
        ("row27", lambda: _compute_row27(cfg)),
        ("row19", lambda: _compute_row19(cfg)),
        ("row28", lambda: _compute_row28(cfg)),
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
    print(f"[M13.9 primary/{args.mode}] Wrote {args.out} (lean_live={doc['lean_receipt']['verified_live']}, zero_custom_axioms={doc['lean_receipt']['zero_custom_axioms']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
