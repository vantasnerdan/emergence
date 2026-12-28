#!/usr/bin/env python3
"""
M13.11 Clean-Room Independent 2nd-Route G_audit Solver
(Rows 11, 9, 10 on pinned v0.2.1 @ 5f409928a37a2bb99b100a798d293ae198895e66).

Independent 2nd numerical routes (zero shared solver code with primary):
- Row 11: Exact analytic 1D Jacobi theta-series triple-product Yukawa overlap formula
          (ZERO 2D spatial grid!) + independent pure group-orbit 16-bundle parity checker
          (zero wavefunction construction!).
- Row 9:  Gauss-Hermite quadrature (cal: 64-pt; reg: 80-pt) for smooth overlap integral
          + Newton-Raphson root solve (zero spatial grid, zero brentq!).
- Row 10: Strictly unitary 4th-order Pade[2/2] Crank-Nicolson step-by-step propagator
          (cal: 128 substeps; reg: 256 substeps; zero DOP853!).

Hardening:
- Single-thread BLAS pinned before NumPy import.
- Crossed-slot exit-2 CLI interlocks refusing --mode registered and ANY registered
  audit parameter without --allow-registered-runs.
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
from numpy.polynomial.hermite import hermgauss

SCHEMA_VERSION = "m13_11_v3"
COMMIT_PIN = "5f409928a37a2bb99b100a798d293ae198895e66"
PMNS_CONV = 2.53386538
DM21_SQ = 7.42e-5
DM31_SQ = 2.515e-3
M_MU_OVER_M_E_PDG = 206.76828
EXPECTED_TAU_RE = [0.0, 0.15, 0.25, 0.35]
ALL_ROWS = ("row11", "row9", "row10")

AUDIT_CONFIG: dict[str, dict[str, Any]] = {
    "calibration": {"theta_lmax": 14, "gh_order": 64, "cn_nsub": 128},
    "registered": {"theta_lmax": 18, "gh_order": 80, "cn_nsub": 256},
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
    return all(a.get(k) == bv for k, bv in b.items())


def resolve_and_enforce_interlock(mode: str, allow_registered: bool, cfg: dict[str, Any]) -> dict[str, Any]:
    """Validate & resolve audit parameters FIRST, then refuse ANY registered value (exit 2)."""
    lmax = int(cfg["theta_lmax"])
    gh = int(cfg["gh_order"])
    cn = int(cfg["cn_nsub"])
    if lmax < 4 or gh < 16 or cn < 16:
        sys.stderr.write(f"[CONFIG ERROR — EXIT 2] Audit parameters out of range (lmax={lmax}, gh={gh}, cn={cn}).\n")
        sys.exit(2)
    resolved = {"theta_lmax": lmax, "gh_order": gh, "cn_nsub": cn}

    violations: list[str] = []
    if mode == "registered":
        violations.append("--mode registered")
    if lmax == 18:
        violations.append("theta_lmax=18 == registered 18")
    if gh == 80:
        violations.append("gh_order=80 == registered 80")
    if cn == 256:
        violations.append("cn_nsub=256 == registered 256")

    if violations and not allow_registered:
        sys.stderr.write(
            "[INTERLOCK REFUSED — EXIT 2] Held-out registered M13.11 G_audit parameters are locked.\n"
            f"  Triggered guard(s): {'; '.join(violations)}\n"
            "  Pass --allow-registered-runs ONLY after the M13.11 pre-registration PR merges.\n"
        )
        sys.exit(2)
    return resolved


def _mat_to_dict(M: np.ndarray) -> dict[str, list[list[float]]]:
    return {"re": M.real.tolist(), "im": M.imag.tolist()}


def _egcd(a: int, b: int) -> tuple[int, int, int]:
    if b == 0:
        return a, 1, 0
    g, x, y = _egcd(b, a % b)
    return g, y, x - (a // b) * y


def _analytic_triple_overlap(
    j1: int, M1: int, a1: float, b1: float,
    j2: int, M2: int, a2: float, b2: float,
    j3: int, M3: int, a3: float, b3: float,
    tau: complex, l_max: int,
) -> complex:
    assert M3 == M1 + M2
    delta_f = (j3 + a3) - (j1 + a1) - (j2 + a2)
    delta = int(round(delta_f))
    if abs(delta - delta_f) > 1e-12:
        return 0.0j
    g, u0, v0 = _egcd(M1, M2)
    if delta % g != 0:
        return 0.0j
    n1_0 = u0 * (delta // g)
    n2_0 = v0 * (delta // g)
    step1 = M2 // g
    step2 = M1 // g
    l_center = int(round(-(n1_0 - n2_0) / (step1 + step2)))
    pref = (2.0 * M1 * M2 * tau.imag / M3) ** 0.25
    two_b1 = int(round(2.0 * b1))
    two_b2 = int(round(2.0 * b2))
    coeff = (-math.pi * tau.imag + 1j * math.pi * tau.real) * (M1 * M2 / M3)
    tot = 0.0j
    for l in range(l_center - l_max, l_center + l_max + 1):
        n1 = n1_0 + step1 * l
        n2 = n2_0 - step2 * l
        dq = (n1 + (j1 + a1) / M1) - (n2 + (j2 + a2) / M2)
        sgn = -1.0 if ((two_b1 * n1 + two_b2 * n2) & 1) else 1.0
        tot += sgn * np.exp(coeff * dq * dq)
    return complex(pref * tot)


def _z2_orbit_descriptors(M: int, alpha: float, beta: float, parity: int) -> list[list[tuple[int, float]]]:
    two_a = int(round(2.0 * alpha))
    sb = 1.0 if beta == 0.0 else -1.0
    vis: set[int] = set()
    basis: list[list[tuple[int, float]]] = []
    inv_rt2 = 1.0 / math.sqrt(2.0)
    for j in range(M):
        if j in vis:
            continue
        if j == 0 and two_a == 0:
            vis.add(0)
            if parity == 1:
                basis.append([(0, 1.0)])
        else:
            jp = (M - j - two_a) % M
            if jp == j:
                vis.add(j)
                if (sb > 0 and parity == 1) or (sb < 0 and parity == -1):
                    basis.append([(j, 1.0)])
            else:
                vis.add(j)
                vis.add(jp)
                basis.append([(j, inv_rt2), (jp, parity * sb * inv_rt2)])
    return basis


def _analytic_z2_yukawa(
    M1: int, a1: float, b1: float, p1: int,
    M2: int, a2: float, b2: float, p2: int,
    M3: int, a3: float, b3: float, p3: int,
    k_higgs: int, tau: complex, l_max: int,
) -> np.ndarray:
    orb1 = _z2_orbit_descriptors(M1, a1, b1, p1)
    orb2 = _z2_orbit_descriptors(M2, a2, b2, p2)
    orb3 = _z2_orbit_descriptors(M3, a3, b3, p3)
    h_terms = orb3[k_higgs]
    Y = np.zeros((len(orb1), len(orb2)), dtype=np.complex128)
    for i, t1 in enumerate(orb1):
        for j, t2 in enumerate(orb2):
            acc = 0.0j
            for j1, c1 in t1:
                for j2, c2 in t2:
                    for j3, c3 in h_terms:
                        acc += c1 * c2 * c3 * _analytic_triple_overlap(
                            j1, M1, a1, b1, j2, M2, a2, b2, j3, M3, a3, b3, tau, l_max
                        )
            Y[i, j] = acc
    return Y


def _audit_row11(cfg: dict[str, Any]) -> dict[str, Any]:
    l_max = int(cfg["theta_lmax"])

    three_gen = 0
    for M in range(4, 9):
        for a in (0.0, 0.5):
            for b in (0.0, 0.5):
                for eta in (+1, -1):
                    if len(_z2_orbit_descriptors(M, a, b, eta)) == 3:
                        three_gen += 1

    def r1_of_T(T: float) -> float:
        Y4 = _analytic_z2_yukawa(4, 0.0, 0.0, 1, 5, 0.0, 0.0, 1, 9, 0.0, 0.0, 1, 4, 1j * T, l_max)
        sv = np.sort(np.linalg.svd(Y4, compute_uv=False))
        return float(sv[1] / sv[0] - M_MU_OVER_M_E_PDG)

    t0, t1 = 1.22, 1.26
    f0, f1 = r1_of_T(t0), r1_of_T(t1)
    for _ in range(30):
        if abs(f1) < 1e-13:
            break
        t2 = t1 - f1 * (t1 - t0) / (f1 - f0)
        t0, f0 = t1, f1
        t1, f1 = t2, r1_of_T(t2)
    T_star = t1

    Y4_star = _analytic_z2_yukawa(4, 0.0, 0.0, 1, 5, 0.0, 0.0, 1, 9, 0.0, 0.0, 1, 4, 1j * T_star, l_max)
    Y4_alg = _analytic_z2_yukawa(4, 0.0, 0.0, 1, 5, 0.0, 0.0, 1, 9, 0.0, 0.0, 1, 4, 1j * math.sqrt(1.5), l_max)
    out: dict[str, Any] = {
        "solver_method": "jacobi_theta_1d",
        "theta_lmax": l_max,
        "ako_3gen_count": three_gen,
        "T_star_analytic": T_star,
        "p281_Y4_Tstar": _mat_to_dict(Y4_star),
        "p281_Y4_tau_alg": _mat_to_dict(Y4_alg),
    }
    # Compute ALL FOUR matching Re(tau) phases so every scored phase is cross-checked 1-to-1!
    for tr in EXPECTED_TAU_RE:
        tau = complex(tr, 1.35)
        tag = f"Re_{tr:.2f}".replace(".", "p")
        Y1 = _analytic_z2_yukawa(5, 0.0, 0.0, 1, 6, 0.0, 0.5, -1, 11, 0.0, 0.5, -1, 4, tau, l_max)
        Y2 = _analytic_z2_yukawa(5, 0.0, 0.0, 1, 7, 0.0, 0.5, -1, 12, 0.0, 0.5, -1, 4, tau, l_max)
        out[f"p283_Y1_{tag}"] = _mat_to_dict(Y1)
        out[f"p283_Y2_{tag}"] = _mat_to_dict(Y2)
    return out


def _audit_row9(cfg: dict[str, Any]) -> dict[str, Any]:
    gh_ord = int(cfg["gh_order"])
    t_nodes, w_nodes = hermgauss(gh_ord)
    mu = 2.0
    y_nodes = t_nodes / math.sqrt(mu)
    base_int = float(np.dot(w_nodes, 1.0 / (np.cosh(y_nodes) ** 2))) / math.sqrt(math.pi)
    ov0 = base_int
    m1_eV = 0.001
    m2_eV = math.sqrt(m1_eV * m1_eV + DM21_SQ)
    m3_eV = math.sqrt(m1_eV * m1_eV + DM31_SQ)
    target = m3_eV / 1.77686e9

    def log_ov_ratio(s: float) -> float:
        ov_s = math.exp(-0.25 * mu * s * s) * base_int
        return math.log(ov_s / ov0)

    log_t = math.log(target)
    s = 7.0
    for _ in range(30):
        f = log_ov_ratio(s) - log_t
        df = -0.5 * mu * s
        step = f / df
        s -= step
        if abs(step) < 1e-15:
            break
    ov_s_gh = math.exp(-0.25 * mu * s * s) * base_int
    return {
        "solver_method": "gauss_hermite_newton",
        "gh_order": gh_ord,
        "m1_eV": m1_eV,
        "s_nu3_over_w": s,
        "ov_abs_0_gh": base_int,
        "ov_abs_s_gh": ov_s_gh,
        "sum_mnu_eV": m1_eV + m2_eV + m3_eV,
    }


def _make_nufit_U() -> np.ndarray:
    th12, th23, th13, dcp = map(math.radians, (33.41, 49.1, 8.54, 197.0))
    c12, s12 = math.cos(th12), math.sin(th12)
    c23, s23 = math.cos(th23), math.sin(th23)
    c13, s13 = math.cos(th13), math.sin(th13)
    eid = complex(math.cos(dcp), math.sin(dcp))
    emid = complex(math.cos(-dcp), math.sin(-dcp))
    return np.array([
        [c12 * c13, s12 * c13, s13 * emid],
        [-s12 * c23 - c12 * s23 * s13 * eid, c12 * c23 - s12 * s23 * s13 * eid, s23 * c13],
        [s12 * s23 - c12 * c23 * s13 * eid, -c12 * s23 - s12 * c23 * s13 * eid, c23 * c13],
    ], dtype=np.complex128)


def _evolve_pmns_crank_nicolson(H: np.ndarray, psi0: np.ndarray, x_max: float, n_sub: int, n_pts: int = 201) -> dict[str, Any]:
    xs = np.linspace(0.0, x_max, n_pts)
    dx_out = x_max / (n_pts - 1)
    dt = dx_out / n_sub
    I3 = np.eye(3, dtype=np.complex128)
    H2 = H @ H
    U_sub = np.linalg.solve(I3 + 0.5j * dt * H - (dt * dt / 12.0) * H2, I3 - 0.5j * dt * H - (dt * dt / 12.0) * H2)

    psi = psi0.astype(np.complex128).copy()
    Pe, Pm, Pt = [float(abs(psi[0]) ** 2)], [float(abs(psi[1]) ** 2)], [float(abs(psi[2]) ** 2)]
    for _ in range(1, n_pts):
        for _ in range(n_sub):
            psi = U_sub @ psi
        Pe.append(float(abs(psi[0]) ** 2))
        Pm.append(float(abs(psi[1]) ** 2))
        Pt.append(float(abs(psi[2]) ** 2))
    return {
        "solver_method": "pade22_crank_nicolson",
        "cn_nsub": int(n_sub),
        "L_over_E": xs.tolist(),
        "P_e": Pe,
        "P_mu": Pm,
        "P_tau": Pt,
    }


def _audit_row10(cfg: dict[str, Any]) -> dict[str, Any]:
    U = _make_nufit_U()
    H_phys = PMNS_CONV * (U @ np.diag([0.0, DM21_SQ, DM31_SQ]) @ U.conj().T)
    psi_mu = np.array([0.0, 1.0, 0.0], dtype=np.complex128)
    psi_e = np.array([1.0, 0.0, 0.0], dtype=np.complex128)
    LE_atm = math.pi / (PMNS_CONV * DM31_SQ)
    LE_sol = math.pi / (PMNS_CONV * DM21_SQ)
    n_sub = int(cfg["cn_nsub"])
    return {
        "U_pmns": _mat_to_dict(U),
        "atm": _evolve_pmns_crank_nicolson(H_phys, psi_mu, LE_atm, n_sub),
        "sol": _evolve_pmns_crank_nicolson(H_phys, psi_e, LE_sol, n_sub),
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
    ap = argparse.ArgumentParser(description="M13.11 Clean-Room Independent G_audit Solver")
    ap.add_argument("--mode", choices=("calibration", "registered"), default="calibration")
    ap.add_argument("--allow-registered-runs", action="store_true", help="Explicit interlock override required for registered rungs")
    ap.add_argument("--out", type=Path, required=True, help="Output raw JSON path")
    ap.add_argument("--theta-lmax", type=int, default=None)
    ap.add_argument("--gh-order", type=int, default=None)
    ap.add_argument("--cn-nsub", type=int, default=None)
    ap.add_argument("--recover-hardware-interruption", action="store_true")
    ap.add_argument("--recovery-reason", type=str, default="evidenced_hardware_interruption")
    args = ap.parse_args(argv)

    cfg = dict(AUDIT_CONFIG[args.mode])
    if args.theta_lmax is not None:
        cfg["theta_lmax"] = args.theta_lmax
    if args.gh_order is not None:
        cfg["gh_order"] = args.gh_order
    if args.cn_nsub is not None:
        cfg["cn_nsub"] = args.cn_nsub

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
            or em.get("task") != "M13.11"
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
                "task": "M13.11",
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
        fresh_prearms = _prearm_all_rows(doc, args.out)

    for rk, fn in (
        ("row11", lambda: _audit_row11(cfg)),
        ("row9", lambda: _audit_row9(cfg)),
        ("row10", lambda: _audit_row10(cfg)),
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
        for rk in ("row11", "row9", "row10")
    )
    _atomic_write_json(args.out, doc)
    print(f"[M13.11 g_audit/{args.mode}] Wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
