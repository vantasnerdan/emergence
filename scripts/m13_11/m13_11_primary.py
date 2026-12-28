#!/usr/bin/env python3
"""
M13.11 Primary Pure-CPU Solver
(Rows 11, 9, 10 on pinned v0.2.1 @ 5f409928a37a2bb99b100a798d293ae198895e66).

Implements:
- Row 11: Real-space 2D grid evaluation of magnetized T^2/Z_2 Landau zero modes & Yukawa
          matrices (cal: Ng=24, 40; reg: Ng=32, 48, 64):
          (a) Three negative T^2 discriminators ((+3,-3,0), (+3,+3,-6) single-k, free 6-Higgs);
          (b) P281 (4,5,-9) k=4 1-param T* calibration & grid convergence + inverted (k=0, k=4) control;
          (c) P283 exhaustive 48-tuple AKO bundle count + Q=(5,0,0,+) vs R1=(6,0,1/2,-,4), R2=(7,0,1/2,-,4)
              across Re(tau) in {0, 0.15, 0.25, 0.35};
          (d) P278 smooth coincident-center collapse control.
- Row 9:  Smooth-overlap neutral neutrinos on H(y)=sech^2(y) (cal: N=2001/4001; reg: N=2801/5601)
          via brentq + coincident-center control.
- Row 10: Real-time 3-flavor DOP853 PMNS Schrödinger oscillation ODE across atmospheric & solar
          baselines (201 uniform samples; cal: rtol=2e-9/5e-12; reg: rtol=1e-9/1e-12) + Delta m^2=0 control.

Hardening:
- Single-thread BLAS pinned before NumPy/SciPy import.
- Crossed-slot exit-2 CLI interlocks refusing --mode registered and ANY registered
  mesh/tolerance value in ANY slot without --allow-registered-runs.
- Crash-safe atomic pre-arm placeholder checkpointing + strict mode isolation +
  unconditional § 2 first-attempt retention.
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
from scipy.optimize import brentq

SCHEMA_VERSION = "m13_11_v3"
COMMIT_PIN = "5f409928a37a2bb99b100a798d293ae198895e66"
PMNS_CONV = 2.53386538
DM21_SQ = 7.42e-5
DM31_SQ = 2.515e-3
M_MU_OVER_M_E_PDG = 206.76828
M_E_OVER_M_TAU_PDG = 0.51099895 / 1776.86
M_MU_OVER_M_TAU_PDG = 105.6583755 / 1776.86
EXPECTED_TAU_RE = [0.0, 0.15, 0.25, 0.35]
ALL_ROWS = ("row11", "row9", "row10")

HELD_OUT_NG = {32, 48, 64}
HELD_OUT_NU_N = {2801, 5601}
HELD_OUT_ODE_RTOL = (1e-9, 1e-12)
ODE_RTOL_FLOOR = 1e-12

RUNG_CONFIG: dict[str, dict[str, Any]] = {
    "calibration": {
        "ng_rungs": [24, 40],
        "n_max_p281": 12,
        "n_max_p283": 10,
        "nu_N": [2001, 4001],
        "ode_rtol": [2e-9, 5e-12],
        "ode_atol": [1e-12, 1e-14],
    },
    "registered": {
        "ng_rungs": [32, 48, 64],
        "n_max_p281": 12,
        "n_max_p283": 12,
        "nu_N": [2801, 5601],
        "ode_rtol": [1e-9, 1e-12],
        "ode_atol": [1e-12, 1e-14],
    },
}

REQUIRED_LEAN_THEOREMS = (
    "Emergence.ZeroFitPredictions.t2_z2_even_generation_counts",
    "Emergence.FlavorAlignmentAndCurrents.jarlskog_diagonal_phase_cancellation",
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
    """Single source of truth validating and resolving primary grids & tolerances before guarding."""
    res: dict[str, Any] = {k: (list(v) if isinstance(v, list) else v) for k, v in cfg.items()}
    ngs = [int(x) for x in res["ng_rungs"]]
    if len(ngs) < 2 or any(ng < 8 for ng in ngs) or any(ngs[i] >= ngs[i + 1] for i in range(len(ngs) - 1)):
        sys.stderr.write(f"[CONFIG ERROR — EXIT 2] ng_rungs must be >= 2 strictly increasing ints >= 8 (got {ngs}).\n")
        sys.exit(2)
    res["ng_rungs"] = ngs
    res["n_max_p281"] = int(res["n_max_p281"])
    res["n_max_p283"] = int(res["n_max_p283"])
    if res["n_max_p281"] < 4 or res["n_max_p283"] < 4:
        sys.stderr.write("[CONFIG ERROR — EXIT 2] n_max_p281 and n_max_p283 must be >= 4.\n")
        sys.exit(2)
    nu_ns = [int(x) for x in res["nu_N"]]
    if len(nu_ns) != 2 or any(n < 101 for n in nu_ns) or nu_ns[0] >= nu_ns[1]:
        sys.stderr.write(f"[CONFIG ERROR — EXIT 2] nu_N must be 2 strictly increasing ints >= 101 (got {nu_ns}).\n")
        sys.exit(2)
    res["nu_N"] = nu_ns
    for k in ("ode_rtol", "ode_atol"):
        vals = [float(x) for x in res[k]]
        if len(vals) != 2 or any((not math.isfinite(v)) or v <= 0.0 for v in vals):
            sys.stderr.write(f"[CONFIG ERROR — EXIT 2] {k} must be 2 finite positive floats (got {vals}).\n")
            sys.exit(2)
        if k == "ode_rtol" and vals[0] <= vals[1]:
            sys.stderr.write(f"[CONFIG ERROR — EXIT 2] ode_rtol must strictly tighten (got {vals}).\n")
            sys.exit(2)
        res[k] = vals
    return res


def enforce_registered_interlock(mode: str, allow_registered: bool, cfg: dict[str, Any]) -> dict[str, Any]:
    """Resolve effective config FIRST, then refuse ANY held-out slot or sub-floor value (exit 2)."""
    resolved = resolve_primary_config(cfg)
    violations: list[str] = []
    if mode == "registered":
        violations.append("--mode registered")
    for idx, ng in enumerate(resolved["ng_rungs"]):
        if int(ng) in HELD_OUT_NG:
            violations.append(f"ng_rungs[{idx}]={ng} in held-out {sorted(HELD_OUT_NG)}")
    if int(resolved["n_max_p283"]) == 12:
        violations.append("n_max_p283=12 == registered 12")
    for idx, nn in enumerate(resolved["nu_N"]):
        if int(nn) in HELD_OUT_NU_N:
            violations.append(f"nu_N[{idx}]={nn} in held-out {sorted(HELD_OUT_NU_N)}")
    for idx, rt in enumerate(resolved["ode_rtol"]):
        if rt < ODE_RTOL_FLOOR:
            violations.append(f"ode_rtol[{idx}]={rt:g} < floor {ODE_RTOL_FLOOR:g}")
        if _matches_any_float(rt, HELD_OUT_ODE_RTOL):
            violations.append(f"ode_rtol[{idx}]={rt:g} in held-out {HELD_OUT_ODE_RTOL}")

    if violations and not allow_registered:
        sys.stderr.write(
            "[INTERLOCK REFUSED — EXIT 2] Held-out registered M13.11 parameters are locked.\n"
            f"  Triggered guard(s): {'; '.join(violations)}\n"
            "  Pass --allow-registered-runs ONLY after the M13.11 pre-registration PR merges.\n"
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
            "Lean 4.37.1 modules Emergence.ZeroFitPredictions and Emergence.FlavorAlignmentAndCurrents "
            "machine-check the T^2/Z_2 generation-count identities and diagonal-phase Jarlskog cancellation "
            "(J_CP = 0 for single-Higgs factorized phases); they do not formalize the numerical 2D torus "
            "quadrature, smooth-overlap brentq, or 3-flavor DOP853 PMNS ODE solutions."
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


def _mat_to_dict(M: np.ndarray) -> dict[str, list[list[float]]]:
    return {"re": M.real.tolist(), "im": M.imag.tolist()}


def _make_torus_grid(Ng: int) -> tuple[np.ndarray, np.ndarray]:
    xs = np.linspace(0.0, 1.0, Ng, endpoint=False)
    ys = np.linspace(0.0, 1.0, Ng, endpoint=False)
    return np.meshgrid(xs, ys, indexing="ij")


def _wf_twisted(j: int, M: int, tau: complex, alpha: float, beta: float, Xg: np.ndarray, Yg: np.ndarray, n_max: int) -> np.ndarray:
    im_t, re_t = tau.imag, tau.real
    val = np.zeros_like(Xg, dtype=np.complex128)
    for n in range(-n_max, n_max + 1):
        q = n + (j + alpha) / M
        ph_b = 1.0 if beta == 0.0 else ((-1.0) ** n)
        val += ph_b * np.exp(-math.pi * M * im_t * ((q + Yg) ** 2) + 1j * math.pi * M * (re_t * ((q + Yg) ** 2) + Xg * (2.0 * q + Yg)))
    return ((2.0 * M * im_t) ** 0.25) * val


def _z2_basis(M: int, tau: complex, alpha: float, beta: float, parity: int, Xg: np.ndarray, Yg: np.ndarray, n_max: int) -> list[np.ndarray]:
    two_a = int(round(2.0 * alpha))
    sb = 1.0 if beta == 0.0 else -1.0
    vis: set[int] = set()
    modes: list[np.ndarray] = []
    for j in range(M):
        if j in vis:
            continue
        if j == 0 and two_a == 0:
            vis.add(0)
            if parity == 1:
                modes.append(_wf_twisted(0, M, tau, alpha, beta, Xg, Yg, n_max))
        else:
            jp = (M - j - two_a) % M
            if jp == j:
                vis.add(j)
                if (sb > 0 and parity == 1) or (sb < 0 and parity == -1):
                    modes.append(_wf_twisted(j, M, tau, alpha, beta, Xg, Yg, n_max))
            else:
                vis.add(j)
                vis.add(jp)
                p1 = _wf_twisted(j, M, tau, alpha, beta, Xg, Yg, n_max)
                p2 = _wf_twisted(jp, M, tau, alpha, beta, Xg, Yg, n_max)
                modes.append((p1 + (parity * sb) * p2) / math.sqrt(2.0))
    return modes


def _compute_row11(cfg: dict[str, Any]) -> dict[str, Any]:
    ng_rungs = [int(x) for x in cfg["ng_rungs"]]
    ng_fine = ng_rungs[-1]
    nm81 = int(cfg["n_max_p281"])
    nm83 = int(cfg["n_max_p283"])

    Xg_f, Yg_f = _make_torus_grid(ng_fine)
    tau_disc = 0.2 + 1.4j

    m3 = [_wf_twisted(j, 3, tau_disc, 0.0, 0.0, Xg_f, Yg_f, nm81) for j in range(3)]
    m6 = [_wf_twisted(k, 6, tau_disc, 0.0, 0.0, Xg_f, Yg_f, nm81) for k in range(6)]
    Y_3m3 = np.array([[np.mean(m3[i] * np.conj(m3[j])) for j in range(3)] for i in range(3)], dtype=np.complex128)
    Y_336_k0 = np.array([[np.mean(m3[i] * m3[j] * np.conj(m6[0])) for j in range(3)] for i in range(3)], dtype=np.complex128)
    sym_pairs = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]
    M_iso = np.zeros((6, 6), dtype=np.complex128)
    for r_i, (i, j) in enumerate(sym_pairs):
        for k in range(6):
            M_iso[r_i, k] = np.mean(m3[i] * m3[j] * np.conj(m6[k]))

    def eval_459_Y(tau: complex, Ng: int, k_idx: int) -> np.ndarray:
        Xg, Yg = _make_torus_grid(Ng)
        b4 = _z2_basis(4, tau, 0.0, 0.0, 1, Xg, Yg, nm81)
        b5 = _z2_basis(5, tau, 0.0, 0.0, 1, Xg, Yg, nm81)
        b9 = _z2_basis(9, tau, 0.0, 0.0, 1, Xg, Yg, nm81)
        return np.array([[np.mean(b4[i] * b5[j] * np.conj(b9[k_idx])) for j in range(3)] for i in range(3)], dtype=np.complex128)

    def res_r1(T: float) -> float:
        Y4 = eval_459_Y(1j * T, ng_fine, 4)
        sv = np.sort(np.linalg.svd(Y4, compute_uv=False))
        return float(sv[1] / sv[0] - M_MU_OVER_M_E_PDG)

    T_star = float(brentq(res_r1, 1.15, 1.35, xtol=1e-12, rtol=1e-12))

    r11: dict[str, Any] = {
        "disclosures": {
            "discrete_search_gt30_disclosed": True,
            "single_higgs_jcp_zero_disclosed": True,
            "p278_fitted_compat_disclosed": True,
        },
        "solver_method": "torus_grid_2d",
        "ng_rungs": list(ng_rungs),
        "n_max_p281": nm81,
        "n_max_p283": nm83,
        "T_star": T_star,
        "disc1_Y_3m30": _mat_to_dict(Y_3m3),
        "disc2_Y_336_k0": _mat_to_dict(Y_336_k0),
        "disc3_M_iso_6x6": _mat_to_dict(M_iso),
    }
    for ng in ng_rungs:
        r11[f"p281_Y4_Tstar_Ng{ng}"] = _mat_to_dict(eval_459_Y(1j * T_star, ng, 4))
    r11[f"p281_Y0_Tstar_Ng{ng_fine}"] = _mat_to_dict(eval_459_Y(1j * T_star, ng_fine, 0))
    # 0-parameter algebraic modulus benchmark tau = i * sqrt(3/2)
    r11[f"p281_Y4_tau_alg_Ng{ng_fine}"] = _mat_to_dict(eval_459_Y(1j * math.sqrt(1.5), ng_fine, 4))

    Xg_c, Yg_c = _make_torus_grid(ng_rungs[0])
    ako_table = []
    for M in range(3, 9):
        for a in (0.0, 0.5):
            for b in (0.0, 0.5):
                for eta in (+1, -1):
                    n_m = len(_z2_basis(M, 1.35j, a, b, eta, Xg_c, Yg_c, 6))
                    ako_table.append({"M": M, "alpha": a, "beta": b, "eta": eta, "n_modes": n_m})
    r11["ako_bundle_counts_M3_to_M8"] = ako_table

    # Multi-grid P283 alignment convergence check at coarse grid Ng = ng_rungs[0]
    bQ_c = _z2_basis(5, 1.35j, 0.0, 0.0, 1, Xg_c, Yg_c, nm83)
    bR1_c = _z2_basis(6, 1.35j, 0.0, 0.5, -1, Xg_c, Yg_c, nm83)
    bH1_c = _z2_basis(11, 1.35j, 0.0, 0.5, -1, Xg_c, Yg_c, nm83)
    bR2_c = _z2_basis(7, 1.35j, 0.0, 0.5, -1, Xg_c, Yg_c, nm83)
    bH2_c = _z2_basis(12, 1.35j, 0.0, 0.5, -1, Xg_c, Yg_c, nm83)
    r11[f"p283_Y1_Re_0p00_Ng{ng_rungs[0]}"] = _mat_to_dict(np.array([[np.mean(bQ_c[i] * bR1_c[j] * np.conj(bH1_c[4])) for j in range(3)] for i in range(3)], dtype=np.complex128))
    r11[f"p283_Y2_Re_0p00_Ng{ng_rungs[0]}"] = _mat_to_dict(np.array([[np.mean(bQ_c[i] * bR2_c[j] * np.conj(bH2_c[4])) for j in range(3)] for i in range(3)], dtype=np.complex128))

    for tr in EXPECTED_TAU_RE:
        tau = complex(tr, 1.35)
        tag = f"Re_{tr:.2f}".replace(".", "p")
        bQ = _z2_basis(5, tau, 0.0, 0.0, 1, Xg_f, Yg_f, nm83)
        bR1 = _z2_basis(6, tau, 0.0, 0.5, -1, Xg_f, Yg_f, nm83)
        bH1 = _z2_basis(11, tau, 0.0, 0.5, -1, Xg_f, Yg_f, nm83)
        bR2 = _z2_basis(7, tau, 0.0, 0.5, -1, Xg_f, Yg_f, nm83)
        bH2 = _z2_basis(12, tau, 0.0, 0.5, -1, Xg_f, Yg_f, nm83)
        Y1 = np.array([[np.mean(bQ[i] * bR1[j] * np.conj(bH1[4])) for j in range(3)] for i in range(3)], dtype=np.complex128)
        Y2 = np.array([[np.mean(bQ[i] * bR2[j] * np.conj(bH2[4])) for j in range(3)] for i in range(3)], dtype=np.complex128)
        r11[f"p283_Y1_{tag}"] = _mat_to_dict(Y1)
        r11[f"p283_Y2_{tag}"] = _mat_to_dict(Y2)

    # P278 fitted 3-lepton smooth-overlap comparator vs coincident s=0 control through the SAME production mapping!
    y_c = np.linspace(-10.0, 10.0, 2001)
    _, _, ov_tau = _eval_smooth_overlap_pair(y_c, 0.0, 2.0)
    s_mu = float(brentq(lambda s: _eval_smooth_overlap_pair(y_c, s, 2.0)[2] / ov_tau - M_MU_OVER_M_TAU_PDG, 0.5, 8.0, xtol=1e-13, rtol=1e-13))
    s_e = float(brentq(lambda s: _eval_smooth_overlap_pair(y_c, s, 2.0)[2] / ov_tau - M_E_OVER_M_TAU_PDG, 1.0, 12.0, xtol=1e-13, rtol=1e-13))
    _, _, ov_mu = _eval_smooth_overlap_pair(y_c, s_mu, 2.0)
    _, _, ov_e = _eval_smooth_overlap_pair(y_c, s_e, 2.0)
    _, _, ov_coinc_mu = _eval_smooth_overlap_pair(y_c, 0.0, 2.0)
    _, _, ov_coinc_e = _eval_smooth_overlap_pair(y_c, 0.0, 2.0)
    r11["p278_lepton_comparator"] = {
        "fitted_compat_only": True,
        "s_tau_over_w": 0.0,
        "s_mu_over_w": s_mu,
        "s_e_over_w": s_e,
        "ov_abs_tau": ov_tau,
        "ov_abs_mu": ov_mu,
        "ov_abs_e": ov_e,
        "displaced_mu_over_tau": ov_mu / ov_tau,
        "displaced_e_over_tau": ov_e / ov_tau,
        "coincident_mu_over_tau": ov_coinc_mu / ov_tau,
        "coincident_e_over_tau": ov_coinc_e / ov_tau,
    }
    r11["p278_mutation_coincident_ratio"] = ov_coinc_e / ov_tau
    return r11


def _eval_smooth_overlap_pair(y: np.ndarray, sep: float, mu: float = 2.0) -> tuple[np.ndarray, np.ndarray, float]:
    """Single production smooth-overlap mapping used for BOTH displaced (sep>0) and coincident (sep=0) modes."""
    H = 1.0 / (np.cosh(y) ** 2)
    raw_L = np.exp(-0.5 * mu * ((y + 0.5 * sep) ** 2))
    raw_N = np.exp(-0.5 * mu * ((y - 0.5 * sep) ** 2))
    fL = raw_L / math.sqrt(float(trapezoid(raw_L * raw_L, y)))
    fN = raw_N / math.sqrt(float(trapezoid(raw_N * raw_N, y)))
    ov = float(trapezoid(H * fL * fN, y))
    return fL, fN, ov


def _solve_smooth_nu(N: int) -> dict[str, Any]:
    y = np.linspace(-14.0, 14.0, N)
    mu = 2.0
    fL0, fN0, ov0 = _eval_smooth_overlap_pair(y, 0.0, mu)
    m1_eV = 0.001
    m3_eV = math.sqrt(m1_eV * m1_eV + DM31_SQ)
    target = m3_eV / 1.77686e9

    def ov_ratio(sep: float) -> float:
        return _eval_smooth_overlap_pair(y, sep, mu)[2] / ov0

    s_nu3 = float(brentq(lambda s: ov_ratio(s) - target, 4.0, 12.0, xtol=1e-13, rtol=1e-13))
    fL, fN, ov_s = _eval_smooth_overlap_pair(y, s_nu3, mu)
    return {
        "solver_method": "brentq_trapezoid",
        "N": int(N),
        "y_grid": y.tolist(),
        "fL": fL.tolist(),
        "fN": fN.tolist(),
        "s_nu3_over_w": s_nu3,
        "ov_abs_0": ov0,
        "ov_abs_s": ov_s,
        "mu": mu,
        "m1_eV": m1_eV,
    }


def _compute_row9(cfg: dict[str, Any]) -> dict[str, Any]:
    n1, n2 = int(cfg["nu_N"][0]), int(cfg["nu_N"][1])
    nu_r1 = _solve_smooth_nu(n1)
    nu_r2 = _solve_smooth_nu(n2)
    y = np.linspace(-14.0, 14.0, n2)
    fL0, fN0, ov_coinc = _eval_smooth_overlap_pair(y, 0.0, 2.0)
    return {
        "disclosures": {"neutrino_scale_fitted_compat": True},
        "Q_EM_neutrinos": 0,
        "nu_R1": nu_r1,
        "nu_R2": nu_r2,
        "coincident_control": {
            "solver_method": "brentq_trapezoid",
            "N": int(n2),
            "s_over_w": 0.0,
            "mu": 2.0,
            "y_grid": y.tolist(),
            "fL": fL0.tolist(),
            "fN": fN0.tolist(),
            "ov_abs": ov_coinc,
        },
        "mutation_coincident_overlap_ratio": ov_coinc / nu_r2["ov_abs_0"],
    }


def _make_nufit_U() -> tuple[np.ndarray, float]:
    th12, th23, th13, dcp = map(math.radians, (33.41, 49.1, 8.54, 197.0))
    c12, s12 = math.cos(th12), math.sin(th12)
    c23, s23 = math.cos(th23), math.sin(th23)
    c13, s13 = math.cos(th13), math.sin(th13)
    eid = complex(math.cos(dcp), math.sin(dcp))
    emid = complex(math.cos(-dcp), math.sin(-dcp))
    U = np.array([
        [c12 * c13, s12 * c13, s13 * emid],
        [-s12 * c23 - c12 * s23 * s13 * eid, c12 * c23 - s12 * s23 * s13 * eid, s23 * c13],
        [s12 * s23 - c12 * c23 * s13 * eid, -c12 * s23 - s12 * c23 * s13 * eid, c23 * c13],
    ], dtype=np.complex128)
    j_ex = c12 * s12 * c23 * s23 * (c13 ** 2) * s13 * math.sin(dcp)
    return U, j_ex


def _evolve_pmns_dop853(H: np.ndarray, psi0: np.ndarray, x_max: float, rtol: float, atol: float, n_pts: int = 201) -> dict[str, Any]:
    def rhs(_x: float, y_r: np.ndarray) -> np.ndarray:
        psi = y_r[:3] + 1j * y_r[3:]
        dpsi = -1j * (H @ psi)
        return np.concatenate([dpsi.real, dpsi.imag])

    y0 = np.concatenate([psi0.real, psi0.imag])
    t_eval = np.linspace(0.0, x_max, n_pts)
    sol = solve_ivp(rhs, (0.0, x_max), y0, method="DOP853", t_eval=t_eval, rtol=rtol, atol=atol)
    if not sol.success:
        raise RuntimeError(f"PMNS DOP853 failed: {sol.message}")
    psi = sol.y[:3, :] + 1j * sol.y[3:, :]
    probs = np.abs(psi) ** 2
    return {
        "solver_method": "DOP853",
        "rtol": float(rtol),
        "atol": float(atol),
        "L_over_E": sol.t.tolist(),
        "P_e": probs[0].tolist(),
        "P_mu": probs[1].tolist(),
        "P_tau": probs[2].tolist(),
    }


def _compute_row10(cfg: dict[str, Any]) -> dict[str, Any]:
    U, j_ex = _make_nufit_U()
    H_phys = PMNS_CONV * (U @ np.diag([0.0, DM21_SQ, DM31_SQ]) @ U.conj().T)
    H_zero = np.zeros((3, 3), dtype=np.complex128)
    psi_mu = np.array([0.0, 1.0, 0.0], dtype=np.complex128)
    psi_e = np.array([1.0, 0.0, 0.0], dtype=np.complex128)
    LE_atm = math.pi / (PMNS_CONV * DM31_SQ)
    LE_sol = math.pi / (PMNS_CONV * DM21_SQ)
    rt1, rt2 = cfg["ode_rtol"]
    at1, at2 = cfg["ode_atol"]

    return {
        "disclosures": {"pmns_angles_supplied_nufit": True},
        "U_pmns": _mat_to_dict(U),
        "J_cp_analytic": j_ex,
        "atm_R1": _evolve_pmns_dop853(H_phys, psi_mu, LE_atm, rt1, at1),
        "atm_R2": _evolve_pmns_dop853(H_phys, psi_mu, LE_atm, rt2, at2),
        "sol_R1": _evolve_pmns_dop853(H_phys, psi_e, LE_sol, rt1, at1),
        "sol_R2": _evolve_pmns_dop853(H_phys, psi_e, LE_sol, rt2, at2),
        "mutation_degenerate_atm": _evolve_pmns_dop853(H_zero, psi_mu, LE_atm, rt2, at2),
    }


def _prearm_all_rows(doc: dict[str, Any], out_path: Path) -> dict[str, str]:
    """Pre-arm ALL planned target rows atomically BEFORE any computation starts; return invocation-local map."""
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
    ap = argparse.ArgumentParser(description="M13.11 Primary Pure-CPU Solver")
    ap.add_argument("--mode", choices=("calibration", "registered"), default="calibration")
    ap.add_argument("--allow-registered-runs", action="store_true", help="Explicit interlock override required for registered rungs")
    ap.add_argument("--out", type=Path, required=True, help="Output raw JSON path")
    ap.add_argument("--repo-root", type=Path, default=None, help="Path to emergence repo root for live Lean 4.37.1 check")
    ap.add_argument("--ng-rungs", type=str, default=None, help="Comma-separated Ng grid list")
    ap.add_argument("--n-max-p283", type=int, default=None)
    ap.add_argument("--nu-n1", type=int, default=None)
    ap.add_argument("--nu-n2", type=int, default=None)
    ap.add_argument("--ode-rtol1", type=float, default=None)
    ap.add_argument("--ode-rtol2", type=float, default=None)
    ap.add_argument("--recover-hardware-interruption", action="store_true")
    ap.add_argument("--recovery-reason", type=str, default="evidenced_hardware_interruption")
    args = ap.parse_args(argv)

    cfg = {k: (list(v) if isinstance(v, list) else v) for k, v in RUNG_CONFIG[args.mode].items()}
    if args.ng_rungs is not None:
        cfg["ng_rungs"] = [int(x.strip()) for x in args.ng_rungs.split(",") if x.strip()]
    if args.n_max_p283 is not None:
        cfg["n_max_p283"] = args.n_max_p283
    if args.nu_n1 is not None:
        cfg["nu_N"][0] = args.nu_n1
    if args.nu_n2 is not None:
        cfg["nu_N"][1] = args.nu_n2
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
            or em.get("task") != "M13.11"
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
                "task": "M13.11",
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
        fresh_prearms = _prearm_all_rows(doc, args.out)

    for rk, fn in (
        ("row11", lambda: _compute_row11(cfg)),
        ("row9", lambda: _compute_row9(cfg)),
        ("row10", lambda: _compute_row10(cfg)),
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
    print(f"[M13.11 primary/{args.mode}] Wrote {args.out} (lean_live={doc['lean_receipt']['verified_live']}, zero_custom_axioms={doc['lean_receipt']['zero_custom_axioms']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
