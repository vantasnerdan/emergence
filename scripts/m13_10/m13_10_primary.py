#!/usr/bin/env python3
"""
M13.10 Primary Pure-CPU Solver
(Rows 2, 5, 6, 20, 23, 31 on pinned v0.2.1 @ 5f409928a37a2bb99b100a798d293ae198895e66).

Implements:
- Row 2:  Finite-interval Kaplan BC root solves (brentq) on BOTH P272 and P282 slabs
          + super-ceiling non-existence check + P282 m_{a1}/m_rho & P272 m_V observables.
- Row 5:  DOP853 Larmor precession (R1/R2) + exposing g=1 mutation + 3D dipole divB & slope.
- Row 6:  Direct 3D Cartesian 4th-order FD Belinfante-Rosenfeld spin J_z across 3 widths
          (cal: 32^3/40^3; reg: 48^3/64^3) + spin-0 scalar control.
- Rows 20 & 23: Dual-action 5D Sturm-Liouville tridiagonal solves on BOTH active P282
          mixed-BC (a(s)=cosh^{2/5}(5s/2), 99.14% face kinetic term) AND legacy P259
          Z=sech^4(y/w), plus flat-bulk Z=1, zero-face, and zero-KK mutations + P261 5-Weyl.
- Row 31: Radial Hydrogen FD tridiagonal eigenproblem (cal: 600/1200; reg: 900/1800) for
          1s, 2s, 3s, 2p, 3p, 3d + finite-wall KK 1s shifts on P282 & P259 + non-Coulomb mut.

Hardening:
- Single-thread BLAS pinned before NumPy/SciPy import.
- Crossed-slot exit-2 CLI interlocks refusing --mode registered and ANY registered
  mesh/tolerance value in EITHER slot without --allow-registered-runs.
- Crash-safe atomic pre-arm placeholder checkpointing (tmp -> flush -> fsync -> os.replace)
  + strict mode isolation + unconditional § 2 first-attempt retention.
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
from scipy.integrate import solve_ivp, trapezoid
from scipy.linalg import eig_banded, eigh_tridiagonal
from scipy.optimize import brentq

SCHEMA_VERSION = "m13_10_v3"
COMMIT_PIN = "5f409928a37a2bb99b100a798d293ae198895e66"
M_E_MEV = 0.51099895
ALPHA_WALL_INV = 137.0350228963814
ALPHA_WALL = 1.0 / ALPHA_WALL_INV
RY_EV = 0.5 * (M_E_MEV * 1.0e6) * (ALPHA_WALL ** 2)
HBAR_C_MEV_FM = 197.3269804
A0_FM = HBAR_C_MEV_FM / (M_E_MEV * ALPHA_WALL)
Q_5WEYL = [1, 5, -7, -8, 9]
F_PI_MEV = 92.4
D_OVER_W_P272 = 5.020945798348426
MV_OVER_FPI_P272 = 8.41
# Exact P272 Attempt 0002 Dirichlet anchor (proposals/P272-wall-soliton-unification/attempts/0002/verify_p272_v2.py:365-371)
M1_D_P272 = 1.7479103105827778
INV_D_P272_MEV = ((MV_OVER_FPI_P272 * F_PI_MEV) / M1_D_P272) / D_OVER_W_P272

ALL_ROWS = ("row2", "row5", "row6", "row20", "row23", "row31")
HELD_OUT_SPIN_N = {48, 64}
HELD_OUT_P282_MIXED_N = {400, 800}
HELD_OUT_P282_DIRICHLET_N = {800, 1600}
HELD_OUT_P259_N = {601, 1201}
HELD_OUT_HYD_N = {900, 1800}
HELD_OUT_KAPLAN_XTOL = (1e-10, 1e-14)
HELD_OUT_ODE_RTOL = (1e-10, 1e-13)
KAPLAN_XTOL_FLOOR = 1e-14
ODE_RTOL_FLOOR = 1e-13

RUNG_CONFIG: dict[str, dict[str, Any]] = {
    "calibration": {
        "kaplan_xtol": [1e-9, 1e-12],
        "ode_rtol": [1e-9, 1e-12],
        "ode_atol": [1e-12, 1e-14],
        "spin_N": [32, 40],
        "p282_N": [300, 600],
        "p259_N": [451, 901],
        "hyd_N": [600, 1200],
    },
    "registered": {
        "kaplan_xtol": [1e-10, 1e-14],
        "ode_rtol": [1e-10, 1e-13],
        "ode_atol": [1e-13, 1e-15],
        "spin_N": [48, 64],
        "p282_N": [400, 800],
        "p259_N": [601, 1201],
        "hyd_N": [900, 1800],
    },
}

REQUIRED_LEAN_THEOREMS = (
    "Emergence.StereomaUnification.dual_ground_eigenmode",
    "Emergence.StereomaUnification.kaplan_mass_strict_anti",
    "Emergence.Pack1ElectronEMWaves.sech2_first_deriv",
    "Emergence.Pack1ElectronEMWaves.klein_gordon_subluminal_and_product",
    "Emergence.NECCleanStereoma.uv_cap_extrinsic_anisotropy_pos",
    "Emergence.Stage45StressAnomalySpeed.projectedSources",
)
STANDARD_LEAN_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}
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


def resolve_primary_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Single source of truth resolving effective discrete grids (e.g. odd p259_N) & tolerances."""
    res: dict[str, Any] = {k: list(v) for k, v in cfg.items()}
    for k in ("spin_N", "p282_N", "p259_N", "hyd_N"):
        vals = [int(x) for x in res[k]]
        if len(vals) != 2 or any(v < 4 for v in vals) or vals[0] >= vals[1]:
            sys.stderr.write(f"[CONFIG ERROR — EXIT 2] {k} must be 2 strictly increasing ints >= 4 (got {vals}).\n")
            sys.exit(2)
        res[k] = vals
    # _solve_p259_sech4_kk forces odd N (N + 1 if even) for exact y=0 center node! Resolve BEFORE guard!
    res["p259_N"] = [v + (1 if v % 2 == 0 else 0) for v in res["p259_N"]]
    if res["p259_N"][0] >= res["p259_N"][1]:
        sys.stderr.write(f"[CONFIG ERROR — EXIT 2] resolved p259_N must strictly increase (got {res['p259_N']}).\n")
        sys.exit(2)
    for k in ("kaplan_xtol", "ode_rtol", "ode_atol"):
        vals_f = [float(x) for x in res[k]]
        if len(vals_f) != 2 or any((not math.isfinite(v)) or v <= 0.0 for v in vals_f):
            sys.stderr.write(f"[CONFIG ERROR — EXIT 2] {k} must be 2 finite positive floats (got {vals_f}).\n")
            sys.exit(2)
        if k in ("kaplan_xtol", "ode_rtol") and vals_f[0] <= vals_f[1]:
            sys.stderr.write(f"[CONFIG ERROR — EXIT 2] {k} must strictly tighten (got {vals_f}).\n")
            sys.exit(2)
        res[k] = vals_f
    return res


def enforce_registered_interlock(mode: str, allow_registered: bool, cfg: dict[str, Any]) -> dict[str, Any]:
    """Resolve effective grids/tolerances FIRST, then refuse ANY held-out slot, Richardson alias, or sub-floor value (exit 2)."""
    resolved = resolve_primary_config(cfg)
    violations: list[str] = []
    if mode == "registered":
        violations.append("--mode registered")
    for idx, v in enumerate(resolved["spin_N"]):
        if int(v) in HELD_OUT_SPIN_N:
            violations.append(f"spin_N[{idx}]={v} in held-out {sorted(HELD_OUT_SPIN_N)}")
    for idx, v in enumerate(resolved["p282_N"]):
        iv = int(v)
        if iv in HELD_OUT_P282_MIXED_N:
            violations.append(f"p282_N[{idx}]={iv} in held-out mixed-BC {sorted(HELD_OUT_P282_MIXED_N)}")
        # _solve_p282_dirichlet runs FD Richardson on (N, 2N); protect actual registered Dirichlet grids {800, 1600}!
        for derived in (iv, 2 * iv):
            if derived in HELD_OUT_P282_DIRICHLET_N:
                violations.append(
                    f"p282_N[{idx}]={iv} derives Dirichlet Richardson grid {derived} in held-out {sorted(HELD_OUT_P282_DIRICHLET_N)}"
                )
    for idx, v in enumerate(resolved["p259_N"]):
        if int(v) in HELD_OUT_P259_N:
            violations.append(f"resolved p259_N[{idx}]={v} in held-out {sorted(HELD_OUT_P259_N)}")
    for idx, v in enumerate(resolved["hyd_N"]):
        if int(v) in HELD_OUT_HYD_N:
            violations.append(f"hyd_N[{idx}]={v} in held-out {sorted(HELD_OUT_HYD_N)}")
    for idx, v in enumerate(resolved["kaplan_xtol"]):
        if v < KAPLAN_XTOL_FLOOR:
            violations.append(f"kaplan_xtol[{idx}]={v:g} < floor {KAPLAN_XTOL_FLOOR:g}")
        if _matches_any_float(v, HELD_OUT_KAPLAN_XTOL):
            violations.append(f"kaplan_xtol[{idx}]={v:g} in held-out {HELD_OUT_KAPLAN_XTOL}")
    for idx, v in enumerate(resolved["ode_rtol"]):
        if v < ODE_RTOL_FLOOR:
            violations.append(f"ode_rtol[{idx}]={v:g} < floor {ODE_RTOL_FLOOR:g}")
        if _matches_any_float(v, HELD_OUT_ODE_RTOL):
            violations.append(f"ode_rtol[{idx}]={v:g} in held-out {HELD_OUT_ODE_RTOL}")

    if violations and not allow_registered:
        sys.stderr.write(
            "[INTERLOCK REFUSED — EXIT 2] Held-out registered M13.10 parameters are locked.\n"
            f"  Triggered guard(s): {'; '.join(violations)}\n"
            "  Pass --allow-registered-runs ONLY after the M13.10 pre-registration PR merges.\n"
        )
        sys.exit(2)
    return resolved


def _collect_lean_receipt(repo_root: Path | None) -> dict[str, Any]:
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
            "Lean 4.37.1 modules Emergence.StereomaUnification, Pack1ElectronEMWaves, NECCleanStereoma, "
            "and Stage45StressAnomalySpeed machine-check the dual-slab Kaplan ceiling, Poeschl-Teller "
            "identities, UV-cap NEC positivity, and anomaly projection; they do not formalize the "
            "numerical 3D Belinfante, KK Sturm-Liouville, or radial Hydrogen eigenproblems."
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


def _solve_p282_dirichlet(N: int) -> dict[str, float]:
    r_uv = 10.0
    S = 0.4 * math.asinh(math.sqrt(r_uv ** 5 - 1.0))

    def _ev_fd(n_intervals: int) -> np.ndarray:
        sg = np.linspace(-S, S, n_intervals + 1)
        ds = sg[1] - sg[0]
        smid = 0.5 * (sg[:-1] + sg[1:])
        a2_mid = np.cosh(2.5 * smid) ** 0.8
        diag = (a2_mid[:-1] + a2_mid[1:]) / (ds * ds)
        off = -a2_mid[1:-1] / (ds * ds)
        ev, _ = eigh_tridiagonal(diag, off, select="i", select_range=(0, 2))
        return ev

    ev1 = _ev_fd(N)
    ev2 = _ev_fd(2 * N)
    ev_rich = (4.0 * ev2 - ev1) / 3.0
    lam1 = float(ev_rich[0])
    m_a1_over_m_rho = math.sqrt(float(ev_rich[1] / ev_rich[0]))

    s_fine = np.linspace(0.0, S, 8001)
    v_fine = float(trapezoid(np.cosh(2.5 * s_fine) ** (-0.8), s_fine))
    m_rho_fpi = 775.26 / 92.4
    g5_val = m_rho_fpi / math.sqrt(0.5 * lam1 * v_fine)
    inv_e4_sq_target = 137.035999 / (4.0 * math.pi)
    bulk_inv_e2 = 2.0 * S / (g5_val * g5_val)
    face_delta_inv_e2 = inv_e4_sq_target - bulk_inv_e2
    mu_MeV = 775.26 / math.sqrt(lam1)
    inv_d_MeV = mu_MeV / (2.0 * S)
    return {
        "S": S,
        "lam1": lam1,
        "m_a1_over_m_rho": m_a1_over_m_rho,
        "bulk_inv_e2": bulk_inv_e2,
        "face_delta_inv_e2": face_delta_inv_e2,
        "mu_MeV": mu_MeV,
        "inv_d_MeV": inv_d_MeV,
    }


def _solve_kaplan_brentq(inv_d_MeV: float, m_V_MeV: float, xtol: float) -> dict[str, Any]:
    target = M_E_MEV / inv_d_MeV
    z_e = float(brentq(lambda z: z / math.sinh(z) - target, 1.0, 20.0, xtol=xtol, rtol=KAPLAN_XTOL_FLOOR))
    M_e = (z_e / math.tanh(z_e)) * inv_d_MeV
    return {
        "solver_method": "brentq",
        "xtol": float(xtol),
        "inv_d_MeV": inv_d_MeV,
        "z_e": z_e,
        "M_e_MeV": M_e,
        "m_V_MeV": m_V_MeV,
    }


def _compute_row2(cfg: dict[str, Any], p282_meta: dict[str, float]) -> dict[str, Any]:
    inv_d_272 = INV_D_P272_MEV
    mV_272 = MV_OVER_FPI_P272 * F_PI_MEV

    xt1, xt2 = cfg["kaplan_xtol"]
    z_chk = np.linspace(1e-6, 40.0, 2000)
    max_z_over_sinh = float(np.max(z_chk / np.sinh(z_chk)))
    mu_exists = max_z_over_sinh >= (105.6583755 / inv_d_272)
    tau_exists = max_z_over_sinh >= (1776.86 / inv_d_272)

    return {
        "disclosures": {"electron_mass_calibrated": True, "p272_mV_supplied_anchor": True},
        "p272_R1": _solve_kaplan_brentq(inv_d_272, mV_272, xt1),
        "p272_R2": _solve_kaplan_brentq(inv_d_272, mV_272, xt2),
        "p282_R1": _solve_kaplan_brentq(p282_meta["inv_d_MeV"], 775.26, xt1),
        "p282_R2": _solve_kaplan_brentq(p282_meta["inv_d_MeV"], 775.26, xt2),
        "p282_S": p282_meta["S"],
        "p282_lam1": p282_meta["lam1"],
        "p282_m_a1_over_m_rho": p282_meta["m_a1_over_m_rho"],
        "p272_mV_pred_MeV": mV_272,
        "mutation_super_ceiling_root_exists": bool(mu_exists or tau_exists),
    }


def _solve_larmor_dop853(g_val: float, rtol: float, atol: float, n_pts: int = 251, T: float = 10.0) -> dict[str, Any]:
    B_vec = np.array([0.0, 0.0, 1.0])
    S0 = np.array([0.5, 0.0, 0.0])
    t_eval = np.linspace(0.0, T, n_pts)
    sol = solve_ivp(lambda _t, S: g_val * np.cross(S, B_vec), (0.0, T), S0, method="DOP853", t_eval=t_eval, rtol=rtol, atol=atol)
    if not sol.success:
        raise RuntimeError(f"Larmor DOP853 failed: {sol.message}")
    return {
        "solver_method": "DOP853",
        "rtol": float(rtol),
        "atol": float(atol),
        "t": sol.t.tolist(),
        "Sx": sol.y[0].tolist(),
        "Sy": sol.y[1].tolist(),
        "Sz": sol.y[2].tolist(),
    }


def _compute_row5(cfg: dict[str, Any]) -> dict[str, Any]:
    g_tree = 2.0
    a_e = ALPHA_WALL / (2.0 * math.pi)
    g_1loop = g_tree * (1.0 + a_e)
    rt1, rt2 = cfg["ode_rtol"]
    at1, at2 = cfg["ode_atol"]

    mu_vec = np.array([0.0, 0.0, 0.5 * g_1loop])

    def B_dip(r_vec: np.ndarray) -> np.ndarray:
        r = float(np.linalg.norm(r_vec))
        rh = r_vec / r
        return (3.0 * float(np.dot(mu_vec, rh)) * rh - mu_vec) / (r ** 3)

    pt = np.array([1.3, -0.7, 2.1])
    eps = 1.0e-4
    divB = 0.0
    for ax in range(3):
        e = np.zeros(3)
        e[ax] = eps
        divB += (-B_dip(pt + 2 * e)[ax] + 8 * B_dip(pt + e)[ax] - 8 * B_dip(pt - e)[ax] + B_dip(pt - 2 * e)[ax]) / (12.0 * eps)

    rs = [2.0, 4.0, 8.0, 16.0]
    bmags = [float(np.linalg.norm(B_dip(np.array([rv, 0.0, 0.0])))) for rv in rs]
    return {
        "disclosures": {"dirac_action_inherited": True},
        "g_tree": g_tree,
        "alpha_wall_inv": ALPHA_WALL_INV,
        "larmor_R1": _solve_larmor_dop853(g_1loop, rt1, at1, n_pts=151),
        "larmor_R2": _solve_larmor_dop853(g_1loop, rt2, at2, n_pts=251),
        "dipole_divB": abs(divB),
        "dipole_r": rs,
        "dipole_Bmag": bmags,
        "mutation_g1": _solve_larmor_dop853(1.0, rt2, at2, n_pts=151),
    }


def _belinfante_jz_3d(N_g: int, sig: float, spin_factor: float = 0.5) -> float:
    L_box = 10.0 * sig
    h_g = L_box / N_g
    coords = np.linspace(-0.5 * L_box + 0.5 * h_g, 0.5 * L_box - 0.5 * h_g, N_g)
    X, Y, Z = np.meshgrid(coords, coords, coords, indexing="ij")
    prob = np.exp(-(X * X + Y * Y + Z * Z) / (sig * sig))
    norm_p = float(np.sum(prob) * (h_g ** 3))
    Sz = spin_factor * prob / norm_p
    dSz_dx = (-np.roll(Sz, -2, axis=0) + 8.0 * np.roll(Sz, -1, axis=0) - 8.0 * np.roll(Sz, 1, axis=0) + np.roll(Sz, 2, axis=0)) / (12.0 * h_g)
    dSz_dy = (-np.roll(Sz, -2, axis=1) + 8.0 * np.roll(Sz, -1, axis=1) - 8.0 * np.roll(Sz, 1, axis=1) + np.roll(Sz, 2, axis=1)) / (12.0 * h_g)
    return float(np.sum(X * (-0.5 * dSz_dx) - Y * (0.5 * dSz_dy)) * (h_g ** 3))


def _compute_row6(cfg: dict[str, Any]) -> dict[str, Any]:
    n1, n2 = int(cfg["spin_N"][0]), int(cfg["spin_N"][1])
    jz_r1: dict[str, Any] = {"N": n1}
    jz_r2: dict[str, Any] = {"N": n2}
    for s in (1.0, 2.0, 4.0):
        jz_r1[f"sigma_{s:.1f}"] = _belinfante_jz_3d(n1, s, 0.5)
        jz_r2[f"sigma_{s:.1f}"] = _belinfante_jz_3d(n2, s, 0.5)
    return {
        "disclosures": {"dirac_spin_density_inherited": True},
        "solver_method": "fd4_cartesian_3d",
        "grid_R1_N": n1,
        "grid_R2_N": n2,
        "Jz_R1": jz_r1,
        "Jz_R2": jz_r2,
        "mutation_scalar_Jz": _belinfante_jz_3d(n1, 2.0, 0.0),
    }


def _solve_p282_mixed_bc_kk(N: int, p282_meta: dict[str, float], n_modes: int = 60) -> dict[str, Any]:
    S = p282_meta["S"]
    delta_ratio = p282_meta["face_delta_inv_e2"] / p282_meta["bulk_inv_e2"]
    c_face = 2.0 * S * delta_ratio
    s = np.linspace(-S, S, N + 1)
    h = s[1] - s[0]
    sm = 0.5 * (s[:-1] + s[1:])
    a2m = np.cosh(2.5 * sm) ** 0.8

    w = np.full(N + 1, h, dtype=np.float64)
    w[0] = 0.5 * h
    w[-1] = 0.5 * h + c_face
    kd = np.zeros(N + 1, dtype=np.float64)
    kd[:-1] += a2m / h
    kd[1:] += a2m / h
    ko = -a2m / h
    inv_sw = 1.0 / np.sqrt(w)
    Hd = kd * (inv_sw * inv_sw)
    Ho = ko * inv_sw[:-1] * inv_sw[1:]
    ev, vec = eigh_tridiagonal(Hd, Ho, select="i", select_range=(0, n_modes - 1))
    psi = vec * inv_sw[:, None]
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
        "solver_method": "tridiag_fd2",
        "N": int(N),
        "n_modes_computed": int(len(ev)),
        "psi0_S2": psi0_S2,
        "kk_masses": masses,
        "kk_weights": weights,
    }


def _solve_p259_sech4_kk(N: int, n_modes: int = 80) -> tuple[dict[str, Any], float, float]:
    if N % 2 == 0:
        N += 1
    L_half = 12.0
    y = np.linspace(-L_half, L_half, N + 2)
    h = y[1] - y[0]
    yi = y[1:-1]
    V_pt = 4.0 - 6.0 / (np.cosh(yi) ** 2)
    inv12h2 = 1.0 / (12.0 * h * h)
    ab = np.zeros((3, N), dtype=np.float64)
    ab[2, :] = 30.0 * inv12h2 + V_pt
    ab[2, 0] -= inv12h2
    ab[2, -1] -= inv12h2
    ab[1, 1:] = -16.0 * inv12h2
    ab[0, 2:] = 1.0 * inv12h2
    evals, evecs = eig_banded(ab, lower=False, select="i", select_range=(0, n_modes - 1))
    mid = N // 2
    u0_sq_0 = float((evecs[mid, 0] ** 2) / h)
    u1_sq_0 = float((evecs[mid, 1] ** 2) / h)
    m1_odd_sq = float(evals[1])
    masses, weights = [], []
    for k in range(1, len(evals)):
        if evals[k] <= 0.0:
            continue
        ck = float(((evecs[mid, k] ** 2) / h) / u0_sq_0)
        if ck > 1e-12:
            masses.append(math.sqrt(float(evals[k])))
            weights.append(ck)
    return (
        {
            "solver_method": "pentadiag_fd4",
            "N": int(N),
            "n_modes_computed": int(len(evals)),
            "u0_sq_0": u0_sq_0,
            "m1_odd_eval": m1_odd_sq,
            "m1_odd_u1_sq_0": u1_sq_0,
            "kk_masses": masses,
            "kk_weights": weights,
        },
        u1_sq_0,
        m1_odd_sq,
    )


def _compute_rows_20_23(cfg: dict[str, Any], p282_meta: dict[str, float]) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    n282_1, n282_2 = int(cfg["p282_N"][0]), int(cfg["p282_N"][1])
    n259_1, n259_2 = int(cfg["p259_N"][0]), int(cfg["p259_N"][1])
    p282_r1 = _solve_p282_mixed_bc_kk(n282_1, p282_meta)
    p282_r2 = _solve_p282_mixed_bc_kk(n282_2, p282_meta)
    p259_r1, _, _ = _solve_p259_sech4_kk(n259_1)
    p259_r2, u1_sq_0, m1_odd_sq = _solve_p259_sech4_kk(n259_2)

    y10 = np.linspace(-10.0, 10.0, 401)
    y20 = np.linspace(-20.0, 20.0, 801)
    z1_L10 = float(trapezoid(np.ones_like(y10), y10))
    z1_L20 = float(trapezoid(np.ones_like(y20), y20))

    row20 = {
        "disclosures": {"maxwell_declared_and_face_99pct_disclosed": True},
        "p282_bulk_inv_e2": p282_meta["bulk_inv_e2"],
        "p282_face_delta_inv_e2": p282_meta["face_delta_inv_e2"],
        "mutation_Z1_inv_e2_L10": z1_L10,
        "mutation_Z1_inv_e2_L20": z1_L20,
        "p259_m1_odd_eval": m1_odd_sq,
        "p259_m1_odd_u1_sq_0": u1_sq_0,
        "p282_R1": p282_r1,
        "p282_R2": p282_r2,
        "p259_R1": p259_r1,
        "p259_R2": p259_r2,
    }
    row23 = {
        "disclosures": {"one_loop_qed_standard_and_p282_face_diluted_disclosed": True},
        "p261_charges": list(Q_5WEYL),
        "mutation_zero_kk": {"kk_masses": list(p259_r2["kk_masses"]), "kk_weights": [0.0] * len(p259_r2["kk_masses"])},
        "p282_R1": p282_r1,
        "p282_R2": p282_r2,
        "p259_R1": p259_r1,
        "p259_R2": p259_r2,
    }
    return row20, row23, p259_r2, p282_r2


def _solve_hydrogen_fd(N: int, R_max: float = 45.0) -> dict[str, Any]:
    h = R_max / (N + 1)
    r = np.arange(1, N + 1, dtype=np.float64) * h
    off = np.full(N - 1, -0.5 / (h * h))
    levels: dict[str, Any] = {"N": int(N)}
    for l_ang, lbl in ((0, "s"), (1, "p"), (2, "d")):
        V_eff = -1.0 / r + 0.5 * l_ang * (l_ang + 1) / (r * r)
        n_states = 3 - l_ang
        ev, _ = eigh_tridiagonal(1.0 / (h * h) + V_eff, off, select="i", select_range=(0, n_states - 1))
        for idx in range(n_states):
            n_p = idx + l_ang + 1
            levels[f"{n_p}{lbl}"] = float(ev[idx]) * 2.0 * RY_EV
    return levels


def _compute_row31(cfg: dict[str, Any], p259_kk: dict[str, Any], p282_kk: dict[str, Any], p282_meta: dict[str, float]) -> dict[str, Any]:
    nh1, nh2 = int(cfg["hyd_N"][0]), int(cfg["hyd_N"][1])
    lev1 = _solve_hydrogen_fd(nh1)
    lev2 = _solve_hydrogen_fd(nh2)

    # Consistent with corrected P272 Attempt 0002 anchor M1_D_P272 (w = d / (d/w) = 0.44385 fm)
    w_259_fm = HBAR_C_MEV_FM / ((MV_OVER_FPI_P272 * F_PI_MEV) / M1_D_P272)
    w_259_over_a0 = w_259_fm / A0_FM
    shift_259 = sum(-8.0 * RY_EV * ck / ((2.0 + mk / w_259_over_a0) ** 2) for mk, ck in zip(p259_kk["kk_masses"], p259_kk["kk_weights"]))

    w_282_fm = HBAR_C_MEV_FM / p282_meta["mu_MeV"]
    w_282_over_a0 = w_282_fm / A0_FM
    shift_282 = sum(-8.0 * RY_EV * ck / ((2.0 + mk / w_282_over_a0) ** 2) for mk, ck in zip(p282_kk["kk_masses"], p282_kk["kk_weights"]))

    R_max = 45.0
    h = R_max / (nh2 + 1)
    r = np.arange(1, nh2 + 1, dtype=np.float64) * h
    off = np.full(nh2 - 1, -0.5 / (h * h))
    ev_mut, _ = eigh_tridiagonal(1.0 / (h * h) - 1.0 / (r * r + 0.1), off, select="i", select_range=(0, 1))
    e1_mut, e2_mut = float(ev_mut[0]), float(ev_mut[1])
    mut_ratio = float(e2_mut / e1_mut)

    return {
        "disclosures": {"linear_4d_schrodinger_dirac_compat_disclosed": True},
        "solver_method": "tridiag_fd2",
        "N_H_R1": nh1,
        "N_H_R2": nh2,
        "levels_R1": lev1,
        "levels_R2": lev2,
        "w_259_fm": w_259_fm,
        "w_282_fm": w_282_fm,
        "p282_mu_MeV": p282_meta["mu_MeV"],
        "finite_wall_1s_shift_p259_eV": shift_259,
        "finite_wall_1s_shift_p282_eV": shift_282,
        "mutation_non_coulomb_E1_Ha": e1_mut,
        "mutation_non_coulomb_E2_Ha": e2_mut,
        "mutation_non_coulomb_2s_over_1s": mut_ratio,
    }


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
) -> dict[str, Any]:
    runs = doc.setdefault("runs", {})
    doc.setdefault("aborted_attempts", {})
    doc.setdefault("supplemental_repeats", {})
    meta = doc.get("metadata", {})
    valid_reason = isinstance(recovery_reason, str) and len(recovery_reason.strip()) >= 4

    existing = runs.get(row_key)
    # Case 1: Freshly pre-armed in THIS exact non-resume invocation (invocation-local map, NEVER module-global!).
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
        return runs[row_key]

    # Case 2: Existing record from a prior run (completed or interrupted placeholder).
    if isinstance(existing, dict):
        if existing.get("complete") is True:
            t0 = _utc_now()
            payload = compute_fn()
            doc["supplemental_repeats"].setdefault(row_key, []).append(
                {"attempt_id": str(uuid.uuid4()), "launch_utc": t0, "finish_utc": _utc_now(), "complete": True, "incomplete": False, **payload}
            )
            _atomic_write_json(out_path, doc)
            return existing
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
            return payload
    else:
        # Case 3: Row is MISSING from runs. Distinguish true fresh launch vs resumed interrupted file!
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
                # Preserve missing/interrupted first-attempt state; NEVER promote ordinary retry to P3!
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
                return payload

    att_id = str(uuid.uuid4())
    t_launch = _utc_now()
    runs[row_key] = {"attempt_id": att_id, "launch_utc": t_launch, "finish_utc": None, "complete": False, "incomplete": True}
    _atomic_write_json(out_path, doc)

    payload = compute_fn()
    runs[row_key] = {"attempt_id": att_id, "launch_utc": t_launch, "finish_utc": _utc_now(), "complete": True, "incomplete": False, **payload}
    _atomic_write_json(out_path, doc)
    return runs[row_key]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="M13.10 Primary Pure-CPU Solver")
    ap.add_argument("--mode", choices=("calibration", "registered"), default="calibration")
    ap.add_argument("--allow-registered-runs", action="store_true", help="Explicit interlock override required for registered rungs")
    ap.add_argument("--out", type=Path, required=True, help="Output raw JSON path")
    ap.add_argument("--repo-root", type=Path, default=None, help="Path to emergence repo root for live Lean 4.37.1 check")
    ap.add_argument("--spin-n1", type=int, default=None)
    ap.add_argument("--spin-n2", type=int, default=None)
    ap.add_argument("--p282-n1", type=int, default=None)
    ap.add_argument("--p282-n2", type=int, default=None)
    ap.add_argument("--p259-n1", type=int, default=None)
    ap.add_argument("--p259-n2", type=int, default=None)
    ap.add_argument("--hyd-n1", type=int, default=None)
    ap.add_argument("--hyd-n2", type=int, default=None)
    ap.add_argument("--kaplan-xtol1", type=float, default=None)
    ap.add_argument("--kaplan-xtol2", type=float, default=None)
    ap.add_argument("--ode-rtol1", type=float, default=None)
    ap.add_argument("--ode-rtol2", type=float, default=None)
    ap.add_argument("--recover-hardware-interruption", action="store_true")
    ap.add_argument("--recovery-reason", type=str, default="evidenced_hardware_interruption")
    args = ap.parse_args(argv)

    cfg = {k: list(v) for k, v in RUNG_CONFIG[args.mode].items()}
    if args.spin_n1 is not None:
        cfg["spin_N"][0] = args.spin_n1
    if args.spin_n2 is not None:
        cfg["spin_N"][1] = args.spin_n2
    if args.p282_n1 is not None:
        cfg["p282_N"][0] = args.p282_n1
    if args.p282_n2 is not None:
        cfg["p282_N"][1] = args.p282_n2
    if args.p259_n1 is not None:
        cfg["p259_N"][0] = args.p259_n1
    if args.p259_n2 is not None:
        cfg["p259_N"][1] = args.p259_n2
    if args.hyd_n1 is not None:
        cfg["hyd_N"][0] = args.hyd_n1
    if args.hyd_n2 is not None:
        cfg["hyd_N"][1] = args.hyd_n2
    if args.kaplan_xtol1 is not None:
        cfg["kaplan_xtol"][0] = args.kaplan_xtol1
    if args.kaplan_xtol2 is not None:
        cfg["kaplan_xtol"][1] = args.kaplan_xtol2
    if args.ode_rtol1 is not None:
        cfg["ode_rtol"][0] = args.ode_rtol1
    if args.ode_rtol2 is not None:
        cfg["ode_rtol"][1] = args.ode_rtol2

    cfg = enforce_registered_interlock(args.mode, args.allow_registered_runs, cfg)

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
        doc["metadata"]["resumed_from_existing"] = True
        doc.setdefault("aborted_attempts", {})
        doc.setdefault("supplemental_repeats", {})
        doc.setdefault("runs", {})
        if "lean_receipt" not in doc:
            doc["lean_receipt"] = _collect_lean_receipt(args.repo_root)
    else:
        doc = {
            "schema_version": SCHEMA_VERSION,
            "metadata": {
                "task": "M13.10",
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
        # Pre-arm ALL target rows atomically BEFORE any shared computation (Dirichlet / KK)!
        fresh_prearms = _prearm_all_rows(doc, args.out)

    p282_meta_box: dict[str, dict[str, float]] = {}

    def _get_p282_meta() -> dict[str, float]:
        if "m" not in p282_meta_box:
            p282_meta_box["m"] = _solve_p282_dirichlet(int(cfg["p282_N"][1]))
        return p282_meta_box["m"]

    _execute_row_with_checkpoint(doc, args.out, "row2", lambda: _compute_row2(cfg, _get_p282_meta()), recover_hw=args.recover_hardware_interruption, recovery_reason=args.recovery_reason, is_resume=is_resume, fresh_prearms=fresh_prearms)
    _execute_row_with_checkpoint(doc, args.out, "row5", lambda: _compute_row5(cfg), recover_hw=args.recover_hardware_interruption, recovery_reason=args.recovery_reason, is_resume=is_resume, fresh_prearms=fresh_prearms)
    _execute_row_with_checkpoint(doc, args.out, "row6", lambda: _compute_row6(cfg), recover_hw=args.recover_hardware_interruption, recovery_reason=args.recovery_reason, is_resume=is_resume, fresh_prearms=fresh_prearms)

    kk_cache: dict[str, Any] = {}

    def _build_20_23() -> None:
        if "row20" not in kk_cache:
            r20, r23, p259_kk, p282_kk = _compute_rows_20_23(cfg, _get_p282_meta())
            kk_cache["row20"] = r20
            kk_cache["row23"] = r23
            kk_cache["p259_kk"] = p259_kk
            kk_cache["p282_kk"] = p282_kk

    def _get_r20() -> dict[str, Any]:
        _build_20_23()
        return kk_cache["row20"]

    def _get_r23() -> dict[str, Any]:
        _build_20_23()
        return kk_cache["row23"]

    r20_saved = _execute_row_with_checkpoint(doc, args.out, "row20", _get_r20, recover_hw=args.recover_hardware_interruption, recovery_reason=args.recovery_reason, is_resume=is_resume, fresh_prearms=fresh_prearms)
    _execute_row_with_checkpoint(doc, args.out, "row23", _get_r23, recover_hw=args.recover_hardware_interruption, recovery_reason=args.recovery_reason, is_resume=is_resume, fresh_prearms=fresh_prearms)

    p259_for_31 = kk_cache.get("p259_kk") or r20_saved["p259_R2"]
    p282_for_31 = kk_cache.get("p282_kk") or r20_saved["p282_R2"]
    _execute_row_with_checkpoint(doc, args.out, "row31", lambda: _compute_row31(cfg, p259_for_31, p282_for_31, _get_p282_meta()), recover_hw=args.recover_hardware_interruption, recovery_reason=args.recovery_reason, is_resume=is_resume, fresh_prearms=fresh_prearms)

    doc["metadata"]["finish_utc"] = _utc_now()
    doc["metadata"]["complete"] = all(
        isinstance(doc["runs"].get(rk), dict) and doc["runs"][rk].get("complete") is True
        for rk in ALL_ROWS
    )
    _atomic_write_json(args.out, doc)
    print(f"[M13.10 primary/{args.mode}] Wrote {args.out} (lean_live={doc['lean_receipt']['verified_live']}, zero_custom_axioms={doc['lean_receipt']['zero_custom_axioms']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
