#!/usr/bin/env python3
"""
M13.9 Hardened Standalone Raw-Series Replay & Exposing Mutation Suite (pin v2)
(Rows 26, 27, 19, 28 on pinned v0.2.1 @ 5f409928: P274/0002, P275/0001-0002, P282).

Hardened gold-standard verifier closing all D17 pre-audit findings (entry_1427-1429):
- Stdlib + NumPy ONLY (zero SciPy dependency); single-thread BLAS pinned before NumPy import.
- Strict RFC-8259 JSON parser rejecting NaN/Infinity AND duplicate keys via object_pairs_hook;
  clean error reporting on malformed JSON, bad gzip, zlib/EOF/OSError (zero raw tracebacks).
- Overflow-safe to_exact_int (abs <= 10**18) and finite-safe numeric/division/exp/polyfit guards
  (zero ZeroDivisionError, OverflowError, or NaN in strict_json_dumps).
- Exact binding of BOTH primary rungs AND resolved audit_config (rk4_n_steps, rk4_dt_eff,
  gl_order, cheb_M, bvp_out_N) + native per-rung grids (rejecting R2 copied into R1 across
  all four rows). Toy fixture spec strictly confined to _fixture_toy_spec_ctx().
- P1-first per-row precedence even on malformed/missing g_audit, receipt, or summary load errors
  (missing/incomplete primary Row 19 ALWAYS routes to P1, never masked by global P2!), plus
  clean partial-interruption distinction so completed sibling rows stay scored independently.
- Literal `null` / missing summary rejected -> P2; verifies lean_ok, receipt_ok, lean_errors,
  receipt_errors, p2_reasons, archive_binding, and scale-aware 1e-10 scalars per row.
- Row 26: signed attraction (Phi < 0) separated as physical predicate; explicit audit chi;
  positive g=+2.0 mutation; exact reciprocal chi identity (420.0); t in [0,20], B0=1, r in [10,1000].
- Row 27: pinned (GM, b, m_FP, S_max, r_min*n(r_min)=b, phi_cum[0]=0, dt_cum[0]=0, vDVZ chi=1e6),
  metric-recomputed Phi(10b) & Phi(1000b) catching swapped Phi, and signed z_grav parity.
- Row 19: raw (r, F, Fp, u, up) reconstruction of B, E2, E0, E4, Ew_kin, Ew_mass, M, r_rms,
  and Derrick on BOTH R1 and R2; exact 10 MeV (0.010 GeV) control on BOTH tags and BOTH primary
  and G_audit with shared-side parity (> 1.0 cm^2/g).
- Row 28: exact beta_1-only q0 = -1 + 3*Om/(2*(2-Om)) + independent c0^2 > 1 branch; B normalization
  at z=0, branch monotonicity, ALL z & z+-dz residuals on BOTH R1 and R2; independent implicit
  analytic derivative u'=rho'/(F_u-G_u) on G_audit; off-shell r=-0.6 sign test & fixed-r missing-c^2
  control at z=10.
- 100% purely synthetic/disjoint --run-fixtures suite (50 targeted fixtures; ZERO real registered
  or physical HR subproblems evaluated).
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
from contextlib import contextmanager, redirect_stdout
import copy
from datetime import datetime, timezone
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import re
import sys
import tempfile
import time
from typing import Any, Iterator
import zlib

import numpy as np

SCHEMA_VERSION = "m13_9_v3"
VERDICT_P1 = "INCONCLUSIVE — NUMERICS"
VERDICT_P2 = "AUDIT CONFLICT — UNRESOLVED"
VERDICT_P3 = "PASSES ON P274/P275 BENCHMARK (SUPPLIED-ACTION SCOPE)"
VERDICT_P4 = "HONEST NEGATIVE / GATE MISS"

V021_COMMIT = "5f409928a37a2bb99b100a798d293ae198895e66"
ALL_ROWS = ("row26", "row27", "row19", "row28")
ROW_NUM = {"row26": 26, "row27": 27, "row19": 19, "row28": 28}

CHI_CONF_REF = (12.0 / 10.0) / (420.0 ** 2)
LAM_RATIO_REF = 1.0 / 420.0
P266_LOS_PROXY = 8.625e-6
CASSINI_2SIGMA = 2.3e-5
GM_OVER_B_REF = 2.0e-6
B_IMP_REF = 1.0
M_FP_REF = 1.0e-8
S_MAX_REF = 1000.0
OMEGA_M0_REF = 0.315
EXPECTED_REDSHIFTS = [0.0, 0.5, 1.0, 2.0, 5.0, 10.0]
EXPECTED_FPI_SCAN = [0.2, 0.5, 1.0, 2.0, 5.0]
EXACT_LIGHT_FPI_GEV = 0.01
FM2_TO_CM2 = 1.0e-26
GEV_TO_G = 1.78266192e-24
HBAR_C_GEV_FM = 0.1973269804

P272_SOLITON_REF = {"m_pi": 139.57 / 92.4, "mV": 8.41, "g_w": 7.84510, "kappa4": 0.0173318}
P282_SOLITON_REF = {"m_pi": 139.57 / 92.4, "mV": 775.26 / 92.4, "g_w": 8.68835, "kappa4": 0.0189271}
SOLITON_REF_BY_TAG = {"p272": P272_SOLITON_REF, "p282": P282_SOLITON_REF}

MODE_RUNGS: dict[str, dict[str, Any]] = {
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

MODE_AUDIT_CONFIG: dict[str, dict[str, Any]] = {
    "calibration": {"rk4_dt": 1.25e-3, "rk4_n_steps": 16000, "rk4_dt_eff": 1.25e-3, "gl_order": 48, "cheb_M": 68, "bvp_out_N": 450},
    "registered": {"rk4_dt": 0.5e-3, "rk4_n_steps": 40000, "rk4_dt_eff": 0.5e-3, "gl_order": 64, "cheb_M": 80, "bvp_out_N": 650},
}

GEM_N_R1 = 101
GEM_N_R2 = 201
OPTICS_N_R1 = 61
OPTICS_N_R2 = 81
GEM_T_END = 20.0

REQUIRED_LEAN_THEOREMS = (
    "Emergence.InducedTetradGravity.so13_first_order_invariance",
    "Emergence.InducedTetradGravity.so13_second_order_invariance",
    "Emergence.InducedTetradGravity.double_coupled_breaks_lapse_linearity",
    "Emergence.Pack3GravityDMCosmo.cassini_gamma_cleared",
    "Emergence.Pack3GravityDMCosmo.hr_self_accel_higuchi_stable",
)
STANDARD_LEAN_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}

HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[1-5][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$")
ISO8601_UTC_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|\+00:00)$")
ABORTED_ALLOWED_KEYS = {
    "attempt_id",
    "launch_utc",
    "aborted_utc",
    "complete",
    "incomplete",
    "hardware_interruption_recovery",
    "recovery_reason",
}
_MISSING_SUMMARY = object()

# Active spec table (modified ONLY inside _fixture_toy_spec_ctx() during --run-fixtures!)
_ACTIVE_SPEC: dict[str, Any] = {
    "chi_conf": CHI_CONF_REF,
    "lam_ratio": LAM_RATIO_REF,
    "omega_m0": OMEGA_M0_REF,
    "mode_rungs": MODE_RUNGS,
    "mode_audit_config": MODE_AUDIT_CONFIG,
    "gem_n_r1": GEM_N_R1,
    "gem_n_r2": GEM_N_R2,
    "optics_n_r1": OPTICS_N_R1,
    "optics_n_r2": OPTICS_N_R2,
    "soliton_ref": SOLITON_REF_BY_TAG,
}


@contextmanager
def _fixture_toy_spec_ctx(
    *,
    chi_conf: float = 5.0e-6,
    omega_m0: float = 0.28,
    dz_pair: tuple[float, float] = (5e-4, 3e-4),
    bvp_n_pair: tuple[int, int] = (240, 320),
    audit_bvp_n: int = 280,
    p282_m_pi: float | None = None,
) -> Iterator[None]:
    """Confine toy/disjoint fixture parameters strictly to run_fixtures(); NEVER active in production."""
    saved = copy.deepcopy(_ACTIVE_SPEC)
    toy_rungs = copy.deepcopy(MODE_RUNGS)
    toy_rungs["calibration"]["cosmo_dz"] = [dz_pair[0], dz_pair[1]]
    toy_rungs["calibration"]["bvp_N"] = [bvp_n_pair[0], bvp_n_pair[1]]
    toy_aud = copy.deepcopy(MODE_AUDIT_CONFIG)
    toy_aud["calibration"]["bvp_out_N"] = audit_bvp_n
    toy_sol = copy.deepcopy(SOLITON_REF_BY_TAG)
    if p282_m_pi is not None:
        toy_sol["p282"]["m_pi"] = float(p282_m_pi)
    _ACTIVE_SPEC["chi_conf"] = chi_conf
    _ACTIVE_SPEC["lam_ratio"] = math.sqrt(chi_conf / (12.0 / 10.0))
    _ACTIVE_SPEC["omega_m0"] = omega_m0
    _ACTIVE_SPEC["mode_rungs"] = toy_rungs
    _ACTIVE_SPEC["mode_audit_config"] = toy_aud
    _ACTIVE_SPEC["soliton_ref"] = toy_sol
    try:
        yield
    finally:
        _ACTIVE_SPEC.clear()
        _ACTIVE_SPEC.update(saved)


# ---------------------------------------------------------------------------
# Strict RFC-8259 JSON, Numeric Safety & Single-Read File Utilities
# ---------------------------------------------------------------------------
def _reject_nonfinite_constant(token: str) -> Any:
    raise ValueError(f"Non-RFC-8259 JSON constant rejected: {token}")


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"Duplicate JSON key rejected: {k!r}")
        out[k] = v
    return out


def strict_json_loads(text: str) -> Any:
    return json.loads(
        text,
        parse_constant=_reject_nonfinite_constant,
        object_pairs_hook=_reject_duplicate_keys,
    )


def strict_json_dumps(obj: Any) -> str:
    return json.dumps(obj, indent=2, sort_keys=True, allow_nan=False)


def is_finite_num(x: Any) -> bool:
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return False
    try:
        xf = float(x)
    except (OverflowError, ValueError, TypeError):
        return False
    return math.isfinite(xf)


def to_exact_int(v: Any) -> int | None:
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v if abs(v) <= 10**18 else None
    if isinstance(v, float):
        if math.isfinite(v) and abs(v) <= 1e18 and abs(v - round(v)) <= 1e-12:
            return int(round(v))
    return None


def safe_float(x: Any) -> float | None:
    return float(x) if is_finite_num(x) else None


def safe_div(a: float, b: float) -> float | None:
    if not (math.isfinite(a) and math.isfinite(b)) or abs(b) <= 1e-300:
        return None
    try:
        r = a / b
    except (ZeroDivisionError, OverflowError):
        return None
    return r if math.isfinite(r) else None


def safe_linfit_slope(x: np.ndarray, y: np.ndarray) -> float | None:
    if len(x) < 2 or len(x) != len(y):
        return None
    if not (bool(np.all(np.isfinite(x))) and bool(np.all(np.isfinite(y)))):
        return None
    dx = x - float(np.mean(x))
    dy = y - float(np.mean(y))
    denom = float(np.dot(dx, dx))
    if not math.isfinite(denom) or denom <= 1e-300:
        return None
    return safe_div(float(np.dot(dx, dy)), denom)


def _trapz(y: np.ndarray, x: np.ndarray) -> float | None:
    if len(y) < 2 or len(y) != len(x):
        return None
    val = float(np.sum(0.5 * (y[1:] + y[:-1]) * (x[1:] - x[:-1])))
    return val if math.isfinite(val) else None


def as_finite_array(x: Any, min_len: int = 2) -> np.ndarray | None:
    if not isinstance(x, list) or len(x) < min_len:
        return None
    vals: list[float] = []
    for v in x:
        fv = safe_float(v)
        if fv is None:
            return None
        vals.append(fv)
    arr = np.asarray(vals, dtype=np.float64)
    return arr if bool(np.all(np.isfinite(arr))) else None


def is_valid_uuid(val: Any) -> bool:
    return isinstance(val, str) and bool(UUID_RE.match(val.lower()))


def parse_utc_iso8601(ts: Any) -> datetime | None:
    if not isinstance(ts, str) or not ISO8601_UTC_RE.match(ts.strip()):
        return None
    s = ts.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        return None
    if dt.tzinfo is None or dt.utcoffset() != timezone.utc.utcoffset(None):
        return None
    return dt.astimezone(timezone.utc)


def read_json_single_pass(path: Path) -> tuple[Any, bytes, bytes]:
    raw_bytes = path.read_bytes()
    if path.suffix == ".gz" or raw_bytes[:2] == b"\x1f\x8b":
        dec_bytes = gzip.decompress(raw_bytes)
    else:
        dec_bytes = raw_bytes
    obj = strict_json_loads(dec_bytes.decode("utf-8"))
    return obj, raw_bytes, dec_bytes


def resolve_archive_file(base_dir: Path, stem: str) -> Path:
    for cand in (base_dir / f"{stem}.json.gz", base_dir / f"{stem}.json"):
        if cand.is_file():
            return cand
    return base_dir / f"{stem}.json"


# ---------------------------------------------------------------------------
# Provenance, Config Binding, Lean 4, Receipt & Summary Verification
# ---------------------------------------------------------------------------
def _config_matches(actual: Any, expected: dict[str, Any]) -> bool:
    if not isinstance(actual, dict) or set(actual.keys()) != set(expected.keys()):
        return False
    for k, exp_v in expected.items():
        act_v = actual.get(k)
        if isinstance(exp_v, list):
            if not isinstance(act_v, list) or len(act_v) != len(exp_v):
                return False
            for a, e in zip(act_v, exp_v):
                af, ef = safe_float(a), safe_float(e)
                if af is None or ef is None:
                    return False
                if abs(af - ef) > 1e-9 * max(abs(af), abs(ef), 1e-30):
                    return False
        elif isinstance(exp_v, int) and not isinstance(exp_v, bool):
            if to_exact_int(act_v) != exp_v:
                return False
        elif isinstance(exp_v, float):
            af = safe_float(act_v)
            if af is None or abs(af - exp_v) > 1e-9 * max(abs(af), abs(exp_v), 1e-30):
                return False
        elif act_v != exp_v:
            return False
    return True


def validate_doc_provenance(
    doc: Any,
    expected_role: str,
    expected_mode: str,
    prereg_merge_utc: str | None = None,
) -> tuple[list[str], dict[str, list[str]]]:
    """
    Validate top-level metadata, exact resolved config, per-row attempt UUID/UTC,
    metadata-only aborted_attempts & chronological supplemental_repeats.
    Distinguishes a valid pre-armed partial interruption (metadata.complete=False,
    finish_utc=None, at least one incomplete/missing row) from shared corruption so
    already-completed sibling rows remain scored independently.
    """
    shared_errs: list[str] = []
    per_row_errs: dict[str, list[str]] = {rk: [] for rk in ALL_ROWS}

    if not isinstance(doc, dict):
        return [f"{expected_role}_not_dict"], per_row_errs
    if doc.get("schema_version") != SCHEMA_VERSION:
        shared_errs.append(f"{expected_role}_schema_version_mismatch")

    meta = doc.get("metadata")
    if not isinstance(meta, dict):
        return shared_errs + [f"{expected_role}_missing_metadata"], per_row_errs
    if meta.get("task") != "M13.9":
        shared_errs.append(f"{expected_role}_task_mismatch")
    if meta.get("role") != expected_role:
        shared_errs.append(f"{expected_role}_role_mismatch")
    if meta.get("mode") != expected_mode:
        shared_errs.append(f"{expected_role}_mode_mismatch")
    if meta.get("commit_pin") != V021_COMMIT:
        shared_errs.append(f"{expected_role}_v021_commit_mismatch")
    if not is_valid_uuid(meta.get("attempt_id")):
        shared_errs.append(f"{expected_role}_invalid_metadata_uuid")

    t_launch = parse_utc_iso8601(meta.get("launch_utc"))
    if t_launch is None:
        shared_errs.append(f"{expected_role}_invalid_launch_utc")

    t_merge: datetime | None = None
    if prereg_merge_utc is not None:
        t_merge = parse_utc_iso8601(prereg_merge_utc)
        if t_merge is None:
            shared_errs.append(f"{expected_role}_invalid_prereg_merge_utc")
        elif t_launch is not None and t_launch < t_merge:
            shared_errs.append(f"{expected_role}_launched_before_prereg_merge")

    if expected_role == "primary":
        if not _config_matches(meta.get("rungs"), _ACTIVE_SPEC["mode_rungs"][expected_mode]):
            shared_errs.append(f"{expected_role}_rungs_mismatch_{expected_mode}")
    elif expected_role == "g_audit":
        if not _config_matches(meta.get("audit_config"), _ACTIVE_SPEC["mode_audit_config"][expected_mode]):
            shared_errs.append(f"{expected_role}_audit_config_mismatch_{expected_mode}")

    runs = doc.get("runs")
    scored_dts: dict[str, datetime] = {}
    any_incomplete_or_missing = False
    if not isinstance(runs, dict):
        shared_errs.append(f"{expected_role}_missing_runs_map")
        any_incomplete_or_missing = True
    else:
        for rk in ALL_ROWS:
            rec = runs.get(rk)
            if not isinstance(rec, dict):
                per_row_errs[rk].append(f"{expected_role}_missing_run:{rk}")
                any_incomplete_or_missing = True
                continue
            if not is_valid_uuid(rec.get("attempt_id")):
                per_row_errs[rk].append(f"{expected_role}_invalid_uuid:{rk}")
            if rec.get("complete") is not True or rec.get("incomplete") is not False:
                per_row_errs[rk].append(f"{expected_role}_incomplete_run:{rk}")
                any_incomplete_or_missing = True
                continue
            rl = parse_utc_iso8601(rec.get("launch_utc"))
            rf = parse_utc_iso8601(rec.get("finish_utc"))
            if rl is None or rf is None:
                per_row_errs[rk].append(f"{expected_role}_invalid_run_utc:{rk}")
            else:
                scored_dts[rk] = rl
                if rl > rf:
                    per_row_errs[rk].append(f"{expected_role}_run_launch_after_finish:{rk}")
                if t_merge is not None and rl < t_merge:
                    per_row_errs[rk].append(f"{expected_role}_run_before_prereg_merge:{rk}")

    # Distinguish valid pre-armed partial interruption from corrupt metadata
    meta_complete = meta.get("complete")
    t_finish = parse_utc_iso8601(meta.get("finish_utc"))
    if meta_complete is True:
        if t_finish is None:
            shared_errs.append(f"{expected_role}_invalid_finish_utc")
        elif t_launch is not None and t_launch > t_finish:
            shared_errs.append(f"{expected_role}_launch_after_finish")
    elif meta_complete is False:
        if not any_incomplete_or_missing:
            shared_errs.append(f"{expected_role}_metadata_incomplete_with_all_rows_complete")
        elif meta.get("finish_utc") is not None:
            if t_finish is None:
                shared_errs.append(f"{expected_role}_invalid_finish_utc")
            elif t_launch is not None and t_launch > t_finish:
                shared_errs.append(f"{expected_role}_launch_after_finish")
    else:
        shared_errs.append(f"{expected_role}_metadata_complete_not_bool")

    aborted = doc.get("aborted_attempts")
    if aborted is not None:
        if not isinstance(aborted, dict):
            shared_errs.append(f"{expected_role}_aborted_attempts_not_dict")
        else:
            for label, entries in aborted.items():
                target_list = per_row_errs[label] if label in per_row_errs else shared_errs
                if not isinstance(entries, list):
                    target_list.append(f"{expected_role}_aborted_not_list:{label}")
                    continue
                for idx, ent in enumerate(entries):
                    if not isinstance(ent, dict):
                        target_list.append(f"{expected_role}_aborted_entry_not_dict:{label}[{idx}]")
                        continue
                    extra = set(ent.keys()) - ABORTED_ALLOWED_KEYS
                    if extra:
                        target_list.append(f"{expected_role}_aborted_disallowed_keys:{label}[{idx}]({sorted(extra)})")
                    if ent.get("hardware_interruption_recovery") is not True or ent.get("complete") is not False:
                        target_list.append(f"{expected_role}_aborted_not_hw_recovery:{label}[{idx}]")
                    if not is_valid_uuid(ent.get("attempt_id")):
                        target_list.append(f"{expected_role}_aborted_invalid_uuid:{label}[{idx}]")
                    if parse_utc_iso8601(ent.get("launch_utc")) is None:
                        target_list.append(f"{expected_role}_aborted_invalid_launch_utc:{label}[{idx}]")
                    if "aborted_utc" in ent and parse_utc_iso8601(ent.get("aborted_utc")) is None:
                        target_list.append(f"{expected_role}_aborted_invalid_aborted_utc:{label}[{idx}]")

    repeats = doc.get("supplemental_repeats")
    if repeats is not None:
        if not isinstance(repeats, dict):
            shared_errs.append(f"{expected_role}_supplemental_repeats_not_dict")
        else:
            for label, entries in repeats.items():
                if label not in per_row_errs:
                    continue
                if not isinstance(entries, list):
                    per_row_errs[label].append(f"{expected_role}_repeats_not_list:{label}")
                    continue
                scored_dt = scored_dts.get(label)
                for idx, ent in enumerate(entries):
                    if not isinstance(ent, dict):
                        per_row_errs[label].append(f"{expected_role}_repeat_not_dict:{label}[{idx}]")
                        continue
                    if not is_valid_uuid(ent.get("attempt_id")):
                        per_row_errs[label].append(f"{expected_role}_repeat_invalid_uuid:{label}[{idx}]")
                    rep_dt = parse_utc_iso8601(ent.get("launch_utc"))
                    if rep_dt is None:
                        per_row_errs[label].append(f"{expected_role}_repeat_invalid_launch_utc:{label}[{idx}]")
                    elif scored_dt is not None and rep_dt <= scored_dt:
                        per_row_errs[label].append(f"{expected_role}_repeat_not_after_scored:{label}[{idx}]")

    return shared_errs, per_row_errs


def verify_lean_receipt(doc: Any) -> tuple[bool, list[str]]:
    errs: list[str] = []
    if not isinstance(doc, dict) or not isinstance(doc.get("lean_receipt"), dict):
        return False, ["missing_lean_receipt"]
    lr = doc["lean_receipt"]
    if lr.get("commit") != V021_COMMIT:
        errs.append("lean_commit_mismatch")
    if lr.get("lean_toolchain") != "leanprover/lean4:v4.37.1":
        errs.append("lean_toolchain_mismatch")
    if lr.get("verified_live") is not True:
        errs.append("lean_not_verified_live")
    if to_exact_int(lr.get("returncode")) != 0:
        errs.append(f"lean_nonzero_returncode({lr.get('returncode')})")
    if lr.get("zero_custom_axioms") is not True:
        errs.append("lean_zero_custom_axioms_false")
    tax = lr.get("theorem_axioms")
    if not isinstance(tax, dict):
        errs.append("lean_missing_theorem_axioms")
    else:
        for req in REQUIRED_LEAN_THEOREMS:
            axs = tax.get(req)
            if not isinstance(axs, list) or len(axs) == 0 or not all(isinstance(a, str) for a in axs):
                errs.append(f"lean_missing_theorem:{req}")
            elif not set(axs).issubset(STANDARD_LEAN_AXIOMS):
                errs.append(f"lean_forbidden_axiom:{req}({sorted(set(axs) - STANDARD_LEAN_AXIOMS)})")
    return len(errs) == 0, errs


def verify_receipt_single_read(
    receipt: Any,
    *,
    expected_pin: str | None,
    primary_slot_name: str,
    audit_slot_name: str,
    primary_hashes: tuple[str, str] | None,
    audit_hashes: tuple[str, str] | None,
) -> tuple[bool, list[str], str | None]:
    errs: list[str] = []
    if not isinstance(expected_pin, str) or not HEX40_RE.match(expected_pin):
        errs.append("expected_pin_missing_or_invalid_40hex")
    if not isinstance(receipt, dict):
        return False, errs + ["receipt_not_dict"], None

    archive_commit = receipt.get("archive_commit")
    verified_archive_commit: str | None = None
    if not isinstance(archive_commit, str) or not HEX40_RE.match(archive_commit):
        errs.append("receipt_invalid_40hex_archive_commit")
    else:
        verified_archive_commit = archive_commit

    solver_pin = receipt.get("solver_pin")
    if not isinstance(solver_pin, str) or not HEX40_RE.match(solver_pin):
        errs.append("receipt_invalid_40hex_solver_pin")
    elif isinstance(expected_pin, str) and HEX40_RE.match(expected_pin) and solver_pin != expected_pin:
        errs.append(f"receipt_solver_pin_mismatch({solver_pin}!={expected_pin})")

    if receipt.get("v021_commit") != V021_COMMIT:
        errs.append("receipt_v021_commit_mismatch")

    fmap = receipt.get("files")
    if not isinstance(fmap, dict):
        return False, errs + ["receipt_missing_files_map"], verified_archive_commit

    def _find_slot(slot_name: str, role_prefix: str) -> tuple[str | None, Any]:
        if slot_name in fmap:
            return slot_name, fmap[slot_name]
        for k, v in fmap.items():
            if isinstance(k, str) and (
                k == f"{role_prefix}.json"
                or k == f"{role_prefix}.json.gz"
                or k.endswith(f"/{role_prefix}.json")
                or k.endswith(f"/{role_prefix}.json.gz")
            ):
                return k, v
        return None, None

    for role_lbl, slot_name, role_prefix, hashes in (
        ("primary", primary_slot_name, "m13_9_primary_raw", primary_hashes),
        ("g_audit", audit_slot_name, "m13_9_g_audit_raw", audit_hashes),
    ):
        rk_key, spec = _find_slot(slot_name, role_prefix)
        if rk_key is None or not isinstance(spec, dict):
            errs.append(f"receipt_missing_slot:{role_lbl}")
            continue
        if hashes is None:
            errs.append(f"receipt_unloaded_payload:{role_lbl}")
            continue
        raw_sha, dec_sha = hashes
        exp_raw = spec.get("sha256")
        exp_dec = spec.get("decompressed_sha256")
        if not (isinstance(exp_raw, str) and HEX64_RE.match(exp_raw)):
            errs.append(f"receipt_bad_sha256:{role_lbl}")
        elif raw_sha != exp_raw:
            errs.append(f"receipt_raw_sha_mismatch:{role_lbl}")
        if not (isinstance(exp_dec, str) and HEX64_RE.match(exp_dec)):
            errs.append(f"receipt_bad_decompressed_sha256:{role_lbl}")
        elif dec_sha != exp_dec:
            errs.append(f"receipt_decompressed_sha_mismatch:{role_lbl}")

    return len(errs) == 0, errs, verified_archive_commit


def _values_match_scale_aware(actual: Any, claimed: Any, rel_tol: float = 1e-10, zero_tol: float = 1e-30) -> bool:
    if isinstance(actual, bool) or isinstance(claimed, bool):
        return actual is claimed
    if is_finite_num(actual) and is_finite_num(claimed):
        a, b = float(actual), float(claimed)
        scale = max(abs(a), abs(b))
        tol = zero_tol if scale <= zero_tol else rel_tol * scale
        return abs(a - b) <= tol
    if isinstance(actual, list) and isinstance(claimed, list):
        return len(actual) == len(claimed) and all(_values_match_scale_aware(x, y, rel_tol, zero_tol) for x, y in zip(actual, claimed))
    if isinstance(actual, dict) and isinstance(claimed, dict):
        return set(actual.keys()) == set(claimed.keys()) and all(_values_match_scale_aware(actual[k], claimed[k], rel_tol, zero_tol) for k in actual)
    return actual == claimed


def verify_summary_payload(summary: Any, base_res: dict[str, Any]) -> tuple[list[str], dict[str, list[str]]]:
    """Scale-aware 1e-10 relative summary verification (rejecting literal null & checking lean/receipt/p2_reasons)."""
    shared_errs: list[str] = []
    per_row_errs: dict[str, list[str]] = {rk: [] for rk in ALL_ROWS}

    if not isinstance(summary, dict):
        return ["summary_not_dict_or_null"], per_row_errs
    if summary.get("schema_version") != SCHEMA_VERSION:
        shared_errs.append("summary_schema_version_mismatch")
    if summary.get("mode") != base_res["mode"]:
        shared_errs.append("summary_mode_mismatch")
    if summary.get("v021_commit") != V021_COMMIT:
        shared_errs.append("summary_v021_commit_mismatch")
    if summary.get("archive_binding") != base_res["archive_binding"]:
        shared_errs.append("summary_archive_binding_mismatch")
    if summary.get("receipt_ok") is not base_res["receipt_ok"]:
        shared_errs.append("summary_receipt_ok_mismatch")
    if summary.get("lean_ok") is not base_res["lean_ok"]:
        shared_errs.append("summary_lean_ok_mismatch")
    if summary.get("receipt_errors") != base_res["receipt_errors"]:
        shared_errs.append("summary_receipt_errors_mismatch")
    if summary.get("lean_errors") != base_res["lean_errors"]:
        shared_errs.append("summary_lean_errors_mismatch")

    s_rows = summary.get("rows")
    if not isinstance(s_rows, dict):
        shared_errs.append("summary_missing_rows")
        return shared_errs, per_row_errs

    for rk in ALL_ROWS:
        sr = s_rows.get(rk)
        br = base_res["rows"][rk]
        if not isinstance(sr, dict):
            per_row_errs[rk].append(f"summary_row_missing:{rk}")
            continue
        if sr.get("verdict") != br["verdict"]:
            per_row_errs[rk].append(f"summary_verdict_mismatch:{rk}")
        if to_exact_int(sr.get("priority")) != br["priority"]:
            per_row_errs[rk].append(f"summary_priority_mismatch:{rk}")
        for fk in ("primary_integrity_ok", "audit_ok", "physical_pass"):
            if sr.get(fk) is not br[fk]:
                per_row_errs[rk].append(f"summary_flag_mismatch:{rk}.{fk}")
        if sr.get("gates") != br["gates"]:
            per_row_errs[rk].append(f"summary_gates_mismatch:{rk}")
        if sr.get("p1_reasons") != br["p1_reasons"] or sr.get("p2_reasons") != br["p2_reasons"] or sr.get("p4_reasons") != br["p4_reasons"]:
            per_row_errs[rk].append(f"summary_reasons_mismatch:{rk}")
        sr_sc = sr.get("scalars")
        if not isinstance(sr_sc, dict):
            per_row_errs[rk].append(f"summary_scalars_not_dict:{rk}")
        else:
            if set(sr_sc.keys()) != set(br["scalars"].keys()):
                per_row_errs[rk].append(f"summary_scalar_keys_mismatch:{rk}")
            else:
                for sk, sv in br["scalars"].items():
                    if not _values_match_scale_aware(sv, sr_sc[sk], rel_tol=1e-10, zero_tol=1e-30):
                        per_row_errs[rk].append(f"summary_scalar_mismatch:{rk}.{sk}")
                        break

    return shared_errs, per_row_errs


# ---------------------------------------------------------------------------
# Row Physics Recomputations (100% Pure NumPy + Stdlib, Overflow/Zero-Div Safe)
# ---------------------------------------------------------------------------
def _route_verdict(row: int, p1: list[str], p2: list[str], p4: list[str], scalars: dict[str, Any]) -> dict[str, Any]:
    primary_ok = len(p1) == 0
    audit_ok = len(p2) == 0
    physical_ok = primary_ok and len(p4) == 0
    if not primary_ok:
        prio, verd = 1, VERDICT_P1
    elif not audit_ok:
        prio, verd = 2, VERDICT_P2
    elif not physical_ok:
        prio, verd = 4, VERDICT_P4
    else:
        prio, verd = 3, VERDICT_P3
    return {
        "row": row,
        "priority": prio,
        "verdict": verd,
        "primary_integrity_ok": primary_ok,
        "audit_ok": audit_ok,
        "physical_pass": physical_ok,
        "gates": {"primary": primary_ok, "audit": audit_ok, "physical": physical_ok},
        "p1_reasons": p1,
        "p2_reasons": p2,
        "p4_reasons": p4,
        "scalars": scalars,
    }


def _fit_gem_omega_and_speed_drift(
    trace: Any,
    *,
    expected_len: int | None = None,
    expected_method: str | None = None,
    expected_rtol: float | None = None,
    expected_atol: float | None = None,
    expected_rk4_n_steps: int | None = None,
    expected_rk4_dt_eff: float | None = None,
) -> tuple[bool, float, float, str]:
    if not isinstance(trace, dict):
        return False, 0.0, 0.0, "missing_gem_trace"
    if expected_method is not None and trace.get("solver_method") != expected_method:
        return False, 0.0, 0.0, f"gem_solver_method_mismatch(expected={expected_method})"
    if expected_rtol is not None:
        rt_v = safe_float(trace.get("rtol"))
        if rt_v is None or abs(rt_v - expected_rtol) > 1e-12 * abs(expected_rtol):
            return False, 0.0, 0.0, f"gem_rtol_mismatch(expected={expected_rtol:g})"
    if expected_atol is not None:
        at_v = safe_float(trace.get("atol"))
        if at_v is None or abs(at_v - expected_atol) > 1e-12 * abs(expected_atol):
            return False, 0.0, 0.0, f"gem_atol_mismatch(expected={expected_atol:g})"
    if expected_rk4_n_steps is not None and to_exact_int(trace.get("rk4_n_steps")) != expected_rk4_n_steps:
        return False, 0.0, 0.0, f"gem_rk4_n_steps_mismatch(expected={expected_rk4_n_steps})"
    if expected_rk4_dt_eff is not None:
        dt_v = safe_float(trace.get("rk4_dt_eff"))
        if dt_v is None or abs(dt_v - expected_rk4_dt_eff) > 1e-12 * abs(expected_rk4_dt_eff):
            return False, 0.0, 0.0, f"gem_rk4_dt_eff_mismatch(expected={expected_rk4_dt_eff:g})"
    ts = as_finite_array(trace.get("t"), min_len=21)
    vx = as_finite_array(trace.get("vx"), min_len=21)
    vy = as_finite_array(trace.get("vy"), min_len=21)
    B0 = safe_float(trace.get("B0"))
    if ts is None or vx is None or vy is None or B0 is None or abs(B0 - 1.0) > 1e-12:
        return False, 0.0, 0.0, "bad_gem_arrays_or_B0"
    if not (len(ts) == len(vx) == len(vy)):
        return False, 0.0, 0.0, "gem_len_mismatch"
    if expected_len is not None and len(ts) != expected_len:
        return False, 0.0, 0.0, f"gem_len_expected_{expected_len}_got_{len(ts)}"
    if not bool(np.all(np.diff(ts) > 0.0)):
        return False, 0.0, 0.0, "gem_nonmonotonic_t"
    if abs(float(ts[0])) > 1e-12 or abs(float(ts[-1]) - GEM_T_END) > 1e-9:
        return False, 0.0, 0.0, "gem_t_window_mismatch"
    speed = np.hypot(vx, vy)
    if not bool(np.all(np.isfinite(speed))):
        return False, 0.0, 0.0, "gem_nonfinite_speed"
    v0 = float(speed[0])
    if v0 <= 1e-12:
        return False, 0.0, 0.0, "gem_zero_speed"
    speed_drift = safe_div(float(np.max(np.abs(speed - v0))), v0)
    if speed_drift is None:
        return False, 0.0, 0.0, "gem_drift_overflow"
    ang = np.unwrap(np.arctan2(-vy, vx))
    omega_fit = safe_linfit_slope(ts, ang)
    if omega_fit is None:
        return False, 0.0, 0.0, "gem_slope_fail"
    g_val = safe_div(omega_fit, B0)
    if g_val is None:
        return False, 0.0, 0.0, "gem_div_B0_fail"
    return True, g_val, speed_drift, "ok"


def _check_static_potential(r_raw: Any, phi_raw: Any, *, require_exact_endpoints: bool) -> tuple[bool, float | None, bool, str]:
    r_arr = as_finite_array(r_raw, min_len=4)
    phi_arr = as_finite_array(phi_raw, min_len=4)
    if r_arr is None or phi_arr is None or len(r_arr) != len(phi_arr):
        return False, None, False, "bad_static_potential_arrays"
    if not (bool(np.all(r_arr > 0.0)) and bool(np.all(np.diff(r_arr) > 0.0))):
        return False, None, False, "static_r_nonmonotonic"
    if require_exact_endpoints:
        if abs(float(r_arr[0]) - 10.0) > 1e-9 or abs(float(r_arr[-1]) - 1000.0) > 1e-9:
            return False, None, False, "static_r_support_mismatch"
    else:
        if float(r_arr[0]) < 10.0 - 1e-9 or float(r_arr[-1]) > 1000.0 + 1e-9 or float(r_arr[-1]) / float(r_arr[0]) < 20.0:
            return False, None, False, "audit_static_r_support_mismatch"
    if bool(np.all(phi_arr < 0.0)):
        attractive = True
    elif bool(np.all(phi_arr > 0.0)):
        attractive = False
    else:
        return False, None, False, "static_Phi_zero_or_mixed_sign"
    slope = safe_linfit_slope(np.log(r_arr), np.log(np.abs(phi_arr)))
    if slope is None:
        return False, None, False, "static_potential_slope_fail"
    return True, slope, attractive, "ok"


def _evaluate_row26(sec: Any, aud: Any, p1_init: list[str], p2_init: list[str], mode: str) -> dict[str, Any]:
    p1 = list(p1_init)
    p2 = list(p2_init)
    p4: list[str] = []
    scalars: dict[str, Any] = {}
    chi_ref = float(_ACTIVE_SPEC["chi_conf"])
    lam_ref = float(_ACTIVE_SPEC["lam_ratio"])
    mode_rungs = _ACTIVE_SPEC["mode_rungs"][mode]
    mode_aud = _ACTIVE_SPEC["mode_audit_config"][mode]
    rt1_exp, rt2_exp = float(mode_rungs["ode_rtol"][0]), float(mode_rungs["ode_rtol"][1])
    at1_exp, at2_exp = float(mode_rungs["ode_atol"][0]), float(mode_rungs["ode_atol"][1])

    if not isinstance(sec, dict):
        return _route_verdict(26, p1 + ["missing_row26"], p2, [], {})

    disc = sec.get("disclosures")
    if not (isinstance(disc, dict) and disc.get("supplied_gravity_action_disclosed") is True and disc.get("G_N_supplied_not_derived") is True):
        p1.append("missing_row26_disclosures")

    cr_p = safe_float(sec.get("CR_plus_conformal"))
    cr_m = safe_float(sec.get("CR_minus_mirror"))
    lam_ratio = safe_float(sec.get("Lambda_minus_over_Lambda_plus"))
    chi_conf: float | None = None
    if cr_p is None or cr_m is None or lam_ratio is None or cr_p <= 0.0 or cr_m <= 0.0 or lam_ratio <= 0.0 or abs(lam_ratio) > 1e100:
        p1.append("bad_mixing_inputs")
    else:
        q = safe_div(cr_m, cr_p)
        chi_c = q * (lam_ratio * lam_ratio) if q is not None else None
        if chi_c is None or not math.isfinite(chi_c):
            p1.append("mixing_overflow")
        else:
            chi_conf = chi_c
            scalars["chi_conformal"] = chi_conf

    H4_raw = sec.get("adm_hessian_4x4_unit")
    if not (isinstance(H4_raw, list) and len(H4_raw) == 4 and all(isinstance(r, list) and len(r) == 4 and all(is_finite_num(v) for v in r) for r in H4_raw)):
        p1.append("bad_adm_hessian_4x4")
    else:
        H4 = np.asarray(H4_raw, dtype=np.float64)
        try:
            rank_H4 = int(np.linalg.matrix_rank(H4))
            det_H4 = float(np.linalg.det(H4))
        except np.linalg.LinAlgError:
            rank_H4, det_H4 = 0, float("nan")
        if not math.isfinite(det_H4):
            p1.append("adm_hessian_nonfinite_det")
        else:
            scalars["adm_rank"] = rank_H4
            scalars["adm_det"] = det_H4
            if rank_H4 != 4 or abs(det_H4 - (-1.0)) > 1e-12:
                p1.append(f"adm_hessian_fail(rank={rank_H4},det={det_H4:.3e})")

    det_H6 = safe_float(sec.get("lorentz_H6_det_unit"))
    dbetas = sec.get("decoupled_delta_beta_123")
    if det_H6 is None or abs(det_H6) < 1e-12:
        p1.append("lorentz_H6_degenerate")
    if not (isinstance(dbetas, list) and len(dbetas) == 3 and all(is_finite_num(v) and abs(float(v)) <= 1e-14 for v in dbetas)):
        p1.append("decoupled_delta_beta_123_nonzero")

    ok_stat, pot_slope, pot_attr, msg_stat = _check_static_potential(sec.get("static_r"), sec.get("static_Phi"), require_exact_endpoints=True)
    if not ok_stat or pot_slope is None:
        p1.append(msg_stat)
    else:
        scalars["static_potential_slope"] = pot_slope
        scalars["static_potential_attractive"] = pot_attr

    ok1, g1, drift1, msg1 = _fit_gem_omega_and_speed_drift(
        sec.get("gem_R1"),
        expected_len=int(_ACTIVE_SPEC["gem_n_r1"]),
        expected_method="DOP853",
        expected_rtol=rt1_exp,
        expected_atol=at1_exp,
    )
    ok2, g2, drift2, msg2 = _fit_gem_omega_and_speed_drift(
        sec.get("gem_R2"),
        expected_len=int(_ACTIVE_SPEC["gem_n_r2"]),
        expected_method="DOP853",
        expected_rtol=rt2_exp,
        expected_atol=at2_exp,
    )
    if not ok1:
        p1.append(f"gem_R1:{msg1}")
    if not ok2:
        p1.append(f"gem_R2:{msg2}")
    if ok1 and ok2:
        scalars["gem_factor_R1"] = g1
        scalars["gem_factor_R2"] = g2
        scalars["gem_speed_drift_R2"] = drift2
        if abs(g2 - g1) > 1e-6:
            p1.append(f"gem_refinement_fail({abs(g2 - g1):.3e})")
        if drift1 > 1e-8 or drift2 > 1e-11 or drift2 > drift1 + 1e-13:
            p1.append(f"gem_speed_drift_fail(R1={drift1:.3e},R2={drift2:.3e})")

    # Exact reciprocal cutoff ratio identity (not arbitrary 350!): mut_inv_ratio == 1 / lam_ratio
    mut_inv_ratio = safe_float(sec.get("mutation_inverted_Lambda_ratio"))
    if mut_inv_ratio is None or cr_p is None or cr_m is None or lam_ratio is None or chi_conf is None or cr_p <= 0.0 or cr_m <= 0.0 or abs(mut_inv_ratio) > 1e100:
        p1.append("missing_inverted_ratio_mutation")
    else:
        expected_inv = safe_div(1.0, lam_ref)
        if expected_inv is None or abs(mut_inv_ratio - expected_inv) > 1e-9 * abs(expected_inv):
            p1.append(f"inverted_ratio_not_exact_reciprocal({mut_inv_ratio}!={expected_inv})")
        else:
            chi_mut = (cr_m / cr_p) * (mut_inv_ratio * mut_inv_ratio)
            chi_recip = (cr_p / cr_m) * (mut_inv_ratio * mut_inv_ratio)
            if not (math.isfinite(chi_mut) and math.isfinite(chi_recip)):
                p1.append("inverted_ratio_mutation_overflow")
            else:
                scalars["chi_mutation_inverted"] = chi_mut
                scalars["chi_reciprocal_exact"] = chi_recip
                if chi_mut <= 1e5 or abs(chi_recip * chi_conf - 1.0) > 1e-9:
                    p1.append(f"inverted_ratio_mutation_failed_to_expose({chi_mut:.3e})")

    # Require positive g = +2.0 on mutation_gem_g2 (rejects g = -2.0!)
    okm, gm, _, msgm = _fit_gem_omega_and_speed_drift(
        sec.get("mutation_gem_g2"),
        expected_len=int(_ACTIVE_SPEC["gem_n_r1"]),
        expected_method="DOP853",
        expected_rtol=rt2_exp,
        expected_atol=at2_exp,
    )
    if not okm:
        p1.append(f"mutation_gem_g2:{msgm}")
    else:
        scalars["gem_mutation_g2"] = gm
        if not (gm > 0.0 and abs(gm - 2.0) <= 1e-4):
            p1.append(f"gem_g2_mutation_not_positive_2({gm:.5f})")

    def phys_preds(chi_v: float | None, slope_v: float | None, attr_v: bool | None, gem_v: float | None) -> dict[str, bool]:
        return {
            "chi_conformal_window": bool(chi_v is not None and abs(chi_v - chi_ref) <= 1e-11 and chi_v < P266_LOS_PROXY),
            "newton_attractive_potential": bool(attr_v is True),
            "newton_1_over_r_slope": bool(slope_v is not None and abs(slope_v + 1.0) <= 1e-4),
            "gem_factor_4": bool(gem_v is not None and abs(gem_v - 4.0) <= 1e-5),
        }

    p_preds = phys_preds(chi_conf, pot_slope, pot_attr if ok_stat else None, g2 if ok2 else None)
    for pk, pv in p_preds.items():
        if not pv:
            p4.append(f"{pk}_miss")

    if not isinstance(aud, dict):
        p2.append("missing_row26_g_audit")
    else:
        oka, ga, drifta, msga = _fit_gem_omega_and_speed_drift(
            aud.get("gem_trace"),
            expected_method="RK4",
            expected_rk4_n_steps=int(mode_aud["rk4_n_steps"]),
            expected_rk4_dt_eff=float(mode_aud["rk4_dt_eff"]),
        )
        ok_sa, slope_a, attr_a, msg_sa = _check_static_potential(aud.get("static_r"), aud.get("static_Phi"), require_exact_endpoints=False)
        chi_a_f = safe_float(aud.get("chi_conformal"))
        if chi_a_f is None:
            p2.append("row26_audit_missing_chi_conformal")
        if not oka:
            p2.append(f"row26_audit_gem_invalid({msga})")
        elif drifta > 1e-11:
            p2.append(f"row26_audit_drift_fail({drifta:.3e})")
        if not ok_sa or slope_a is None:
            p2.append(f"row26_audit_static_invalid({msg_sa})")
        if chi_a_f is not None and oka and drifta <= 1e-11 and ok_sa and slope_a is not None:
            scalars["audit_chi_conformal"] = chi_a_f
            scalars["audit_gem_factor"] = ga
            scalars["audit_static_slope"] = slope_a
            scalars["audit_static_attractive"] = attr_a
            if chi_conf is not None and abs(chi_a_f - chi_conf) > 1e-11:
                p2.append(f"row26_audit_chi_disagree({abs(chi_a_f - chi_conf):.3e})")
            if ok2 and abs(ga - g2) > 1e-5:
                p2.append(f"row26_audit_gem_disagree({abs(ga - g2):.3e})")
            if pot_slope is not None and abs(slope_a - pot_slope) > 1e-5:
                p2.append(f"row26_audit_slope_disagree({abs(slope_a - pot_slope):.3e})")
            a_preds = phys_preds(chi_a_f, slope_a, attr_a, ga)
            for pk in p_preds:
                if a_preds[pk] != p_preds[pk]:
                    p2.append(f"row26_audit_opposite_side:{pk}")

    return _route_verdict(26, p1, p2, p4, scalars)


def _metric_phi_psi(r: float, chi_f: float, GM_f: float, m_fp: float) -> tuple[float, float] | None:
    if r <= 0.0 or chi_f < 0.0 or GM_f <= 0.0 or m_fp < 0.0:
        return None
    arg = -m_fp * r
    if arg < -700.0:
        em = 0.0
    else:
        em = math.exp(arg)
    c_phi = safe_div(GM_f, 1.0 + (4.0 / 3.0) * chi_f)
    if c_phi is None:
        return None
    ph = -c_phi * (1.0 + (4.0 / 3.0) * chi_f * em) / r
    ps = -c_phi * (1.0 + (2.0 / 3.0) * chi_f * em) / r
    if not (math.isfinite(ph) and math.isfinite(ps)):
        return None
    return ph, ps


def _recompute_optics_from_raw(
    rec: Any,
    *,
    expected_len: int | None = None,
    expected_chi: float | None = None,
    expected_method: str | None = None,
    expected_rtol: float | None = None,
    expected_atol: float | None = None,
    expected_gl_order: int | None = None,
) -> tuple[bool, dict[str, float], str]:
    if not isinstance(rec, dict):
        return False, {}, "missing_optics_record"
    if expected_method is not None and rec.get("solver_method") != expected_method:
        return False, {}, f"optics_solver_method_mismatch(expected={expected_method})"
    if expected_rtol is not None:
        rt_v = safe_float(rec.get("rtol"))
        if rt_v is None or abs(rt_v - expected_rtol) > 1e-12 * abs(expected_rtol):
            return False, {}, f"optics_rtol_mismatch(expected={expected_rtol:g})"
    if expected_atol is not None:
        at_v = safe_float(rec.get("atol"))
        if at_v is None or abs(at_v - expected_atol) > 1e-12 * abs(expected_atol):
            return False, {}, f"optics_atol_mismatch(expected={expected_atol:g})"
    if expected_gl_order is not None and to_exact_int(rec.get("gl_order")) != expected_gl_order:
        return False, {}, f"optics_gl_order_mismatch(expected={expected_gl_order})"
    chi_f = safe_float(rec.get("chi"))
    GM_f = safe_float(rec.get("GM"))
    b_f = safe_float(rec.get("b_imp"))
    m_fp = safe_float(rec.get("m_fp"))
    rmin_f = safe_float(rec.get("r_min"))
    Smax_f = safe_float(rec.get("S_max"))
    p1_f = safe_float(rec.get("Phi_r1"))
    p2_f = safe_float(rec.get("Phi_r2"))
    th = as_finite_array(rec.get("theta_grid"), min_len=21)
    phi_cum = as_finite_array(rec.get("phi_cumulative"), min_len=21)
    s_grid = as_finite_array(rec.get("shapiro_s_grid"), min_len=21)
    dt_cum = as_finite_array(rec.get("shapiro_dt_cumulative"), min_len=21)
    if any(v is None for v in (chi_f, GM_f, b_f, m_fp, rmin_f, Smax_f, p1_f, p2_f)):
        return False, {}, "nonfinite_optics_scalars"
    assert chi_f is not None and GM_f is not None and b_f is not None and m_fp is not None and rmin_f is not None and Smax_f is not None and p1_f is not None and p2_f is not None
    if th is None or phi_cum is None or s_grid is None or dt_cum is None:
        return False, {}, "bad_optics_arrays"
    if len(th) != len(phi_cum) or len(s_grid) != len(dt_cum):
        return False, {}, "optics_len_mismatch"
    if expected_len is not None and (len(th) != expected_len or len(s_grid) != expected_len):
        return False, {}, f"optics_expected_len_{expected_len}"
    if not (bool(np.all(np.diff(th) > 0.0)) and bool(np.all(np.diff(s_grid) > 0.0))):
        return False, {}, "optics_nonmonotonic_grid"
    if abs(float(th[0])) > 1e-12 or abs(float(s_grid[0])) > 1e-12:
        return False, {}, "optics_nonzero_grid_start"
    if abs(float(phi_cum[0])) > 1e-12 or abs(float(dt_cum[0])) > 1e-12:
        return False, {}, "optics_nonzero_cumulative_start"
    if abs(float(th[-1]) - 0.5 * math.pi) > 1e-6 or abs(float(s_grid[-1]) - Smax_f) > 1e-6:
        return False, {}, "optics_endpoint_mismatch"
    if GM_f <= 0.0 or b_f <= 0.0 or rmin_f <= 0.0 or Smax_f <= 0.0 or chi_f < 0.0 or m_fp < 0.0:
        return False, {}, "nonpositive_optics_scale"
    if abs(GM_f - GM_OVER_B_REF) > 1e-12 or abs(b_f - B_IMP_REF) > 1e-12 or abs(m_fp - M_FP_REF) > 1e-14 or abs(Smax_f - S_MAX_REF) > 1e-9:
        return False, {}, "optics_anchor_mismatch"
    if expected_chi is not None:
        chi_tol = 1e-9 * abs(expected_chi) if expected_chi != 0.0 else 1e-15
        if abs(chi_f - expected_chi) > chi_tol:
            return False, {}, f"optics_chi_mismatch({chi_f}!={expected_chi})"

    # Verify exact turning-point equation r_min * n(r_min) == b_imp
    mp0 = _metric_phi_psi(rmin_f, chi_f, GM_f, m_fp)
    if mp0 is None or 1.0 + 2.0 * mp0[0] <= 0.0 or 1.0 - 2.0 * mp0[1] <= 0.0:
        return False, {}, "optics_rmin_metric_invalid"
    n_rmin = math.sqrt((1.0 - 2.0 * mp0[1]) / (1.0 + 2.0 * mp0[0]))
    if abs(rmin_f * n_rmin - b_f) > 1e-11:
        return False, {}, f"optics_rmin_turning_point_mismatch({abs(rmin_f * n_rmin - b_f):.2e})"

    # Recompute exact metric potentials Phi(10b), Phi(1000b) directly from pinned formula (catches swapped Phi!)
    mp_r1 = _metric_phi_psi(10.0 * b_f, chi_f, GM_f, m_fp)
    mp_r2 = _metric_phi_psi(1000.0 * b_f, chi_f, GM_f, m_fp)
    if mp_r1 is None or mp_r2 is None:
        return False, {}, "optics_redshift_metric_invalid"
    phi_10b_exact, phi_1000b_exact = mp_r1[0], mp_r2[0]
    if abs(p1_f - phi_10b_exact) > 1e-11 * abs(phi_10b_exact) or abs(p2_f - phi_1000b_exact) > 1e-11 * abs(phi_1000b_exact):
        return False, {}, "optics_Phi_r1_r2_metric_mismatch"

    delta_theta = 2.0 * float(phi_cum[-1]) - math.pi
    gr_pred = safe_div(4.0 * GM_f, b_f)
    if gr_pred is None or gr_pred <= 0.0:
        return False, {}, "bad_gr_pred"
    rel_diff_gr = safe_div(delta_theta - gr_pred, gr_pred)
    gamma_eff = safe_div(1.0 + (2.0 / 3.0) * chi_f, 1.0 + (4.0 / 3.0) * chi_f)
    if rel_diff_gr is None or gamma_eff is None:
        return False, {}, "optics_ratio_fail"
    dt_excess = 2.0 * float(dt_cum[-1])
    R_end = math.hypot(rmin_f, Smax_f)
    log_arg = safe_div(Smax_f + R_end, rmin_f)
    end_term = safe_div(R_end - rmin_f, Smax_f)
    if log_arg is None or log_arg <= 0.0 or end_term is None:
        return False, {}, "bad_shapiro_log_arg"
    shapiro_1pn = 2.0 * (1.0 + gamma_eff) * GM_f * (math.log(log_arg) + end_term)
    shapiro_rel_err = safe_div(abs(dt_excess - shapiro_1pn), abs(shapiro_1pn))
    if shapiro_rel_err is None:
        return False, {}, "shapiro_zero_1pn"

    if 1.0 + 2.0 * p1_f <= 0.0 or 1.0 + 2.0 * p2_f <= 0.0 or abs(p2_f - p1_f) <= 1e-20:
        return False, {}, "bad_redshift_potentials"
    z_ratio = safe_div(1.0 + 2.0 * p2_f, 1.0 + 2.0 * p1_f)
    if z_ratio is None or z_ratio <= 0.0:
        return False, {}, "bad_redshift_ratio"
    z_exact = math.sqrt(z_ratio) - 1.0
    z_1pn = p2_f - p1_f
    redshift_rel_err = safe_div(abs(z_exact - z_1pn), abs(z_1pn))
    if redshift_rel_err is None:
        return False, {}, "redshift_zero_1pn"

    return True, {
        "chi": chi_f,
        "delta_theta": delta_theta,
        "rel_diff_gr": rel_diff_gr,
        "gamma_eff": gamma_eff,
        "gamma_minus_1": gamma_eff - 1.0,
        "shapiro_excess": dt_excess,
        "shapiro_rel_err": shapiro_rel_err,
        "z_grav": z_exact,
        "redshift_rel_err": redshift_rel_err,
    }, "ok"


def _evaluate_row27(sec: Any, aud: Any, p1_init: list[str], p2_init: list[str], mode: str) -> dict[str, Any]:
    p1 = list(p1_init)
    p2 = list(p2_init)
    p4: list[str] = []
    scalars: dict[str, Any] = {}
    chi_ref = float(_ACTIVE_SPEC["chi_conf"])
    mode_rungs = _ACTIVE_SPEC["mode_rungs"][mode]
    mode_aud = _ACTIVE_SPEC["mode_audit_config"][mode]
    rt1_exp, rt2_exp = float(mode_rungs["ode_rtol"][0]), float(mode_rungs["ode_rtol"][1])
    at1_exp, at2_exp = float(mode_rungs["ode_atol"][0]), float(mode_rungs["ode_atol"][1])

    if not isinstance(sec, dict):
        return _route_verdict(27, p1 + ["missing_row27"], p2, [], {})

    disc = sec.get("disclosures")
    if not (isinstance(disc, dict) and disc.get("supplied_bimetric_exterior_disclosed") is True):
        p1.append("missing_row27_disclosures")

    ok1, d1, m1 = _recompute_optics_from_raw(
        sec.get("optics_R1"),
        expected_len=int(_ACTIVE_SPEC["optics_n_r1"]),
        expected_chi=chi_ref,
        expected_method="DOP853",
        expected_rtol=rt1_exp,
        expected_atol=at1_exp,
    )
    ok2, d2, m2 = _recompute_optics_from_raw(
        sec.get("optics_R2"),
        expected_len=int(_ACTIVE_SPEC["optics_n_r2"]),
        expected_chi=chi_ref,
        expected_method="DOP853",
        expected_rtol=rt2_exp,
        expected_atol=at2_exp,
    )
    if not ok1:
        p1.append(f"optics_R1:{m1}")
    if not ok2:
        p1.append(f"optics_R2:{m2}")
    if ok1 and ok2:
        if abs(d1["chi"] - d2["chi"]) > 1e-9 * abs(chi_ref):
            p1.append("optics_R1_R2_chi_mismatch")
        scalars.update({f"R2_{k}": v for k, v in d2.items()})
        dth_ref = safe_div(abs(d2["delta_theta"] - d1["delta_theta"]), abs(d2["delta_theta"]))
        sh_ref = safe_div(abs(d2["shapiro_excess"] - d1["shapiro_excess"]), abs(d2["shapiro_excess"]))
        if dth_ref is None or sh_ref is None:
            p1.append("optics_refinement_zero_denom")
        else:
            scalars["refinement_delta_theta_rel"] = dth_ref
            scalars["refinement_shapiro_rel"] = sh_ref
            if dth_ref > 1e-7:
                p1.append(f"optics_theta_refinement_fail({dth_ref:.3e})")
            if sh_ref > 1e-6:
                p1.append(f"optics_shapiro_refinement_fail({sh_ref:.3e})")

    # Control MUST be at chi == 1e6 (rejects nominal chi!)
    okm, dm, mm = _recompute_optics_from_raw(
        sec.get("mutation_vdvz"),
        expected_len=int(_ACTIVE_SPEC["optics_n_r1"]),
        expected_chi=1.0e6,
        expected_method="DOP853",
        expected_rtol=rt2_exp,
        expected_atol=at2_exp,
    )
    if not okm:
        p1.append(f"mutation_vdvz:{mm}")
    else:
        scalars["mutation_vdvz_rel_diff_gr"] = dm["rel_diff_gr"]
        if not (-0.252 <= dm["rel_diff_gr"] <= -0.248):
            p1.append(f"vdvz_mutation_failed_to_expose({dm['rel_diff_gr']:.5f})")

    def phys_preds(d: dict[str, float]) -> dict[str, bool]:
        return {
            "light_deflection_gr": abs(d["rel_diff_gr"]) <= 1e-5,
            "cassini_gamma": abs(d["gamma_minus_1"]) <= CASSINI_2SIGMA,
            "shapiro_1pn": d["shapiro_rel_err"] <= 1e-4,
            "redshift_1pn_signed": d["z_grav"] > 0.0 and d["redshift_rel_err"] <= 1e-5,
        }

    p_preds: dict[str, bool] | None = None
    if ok2:
        p_preds = phys_preds(d2)
        for pk, pv in p_preds.items():
            if not pv:
                p4.append(f"{pk}_miss")

    oka, da, ma = _recompute_optics_from_raw(
        aud,
        expected_chi=chi_ref,
        expected_method="gauss_legendre",
        expected_gl_order=int(mode_aud["gl_order"]),
    )
    if not oka:
        p2.append(f"row27_audit_invalid:{ma}")
    elif ok2 and p_preds is not None:
        scalars["audit_delta_theta"] = da["delta_theta"]
        scalars["audit_shapiro_excess"] = da["shapiro_excess"]
        scalars["audit_z_grav"] = da["z_grav"]
        if abs(da["chi"] - d2["chi"]) > 1e-9 * abs(chi_ref):
            p2.append("row27_audit_chi_mismatch")
        rel_th = safe_div(abs(da["delta_theta"] - d2["delta_theta"]), abs(d2["delta_theta"]))
        rel_sh = safe_div(abs(da["shapiro_excess"] - d2["shapiro_excess"]), abs(d2["shapiro_excess"]))
        rel_z = safe_div(abs(da["z_grav"] - d2["z_grav"]), abs(d2["z_grav"]))
        if rel_th is None or rel_th > 1e-6:
            p2.append(f"row27_audit_theta_disagree({rel_th})")
        if rel_sh is None or rel_sh > 1e-6:
            p2.append(f"row27_audit_shapiro_disagree({rel_sh})")
        if rel_z is None or rel_z > 1e-6:
            p2.append(f"row27_audit_redshift_disagree({rel_z})")
        a_preds = phys_preds(da)
        for pk in p_preds:
            if a_preds[pk] != p_preds[pk]:
                p2.append(f"row27_audit_opposite_side:{pk}")

    return _route_verdict(27, p1, p2, p4, scalars)


def _check_dm_bvp_from_raw_fields(
    rec: Any,
    tag: str,
    *,
    expected_N: int,
    expected_cheb_M: int | None = None,
) -> tuple[bool, float, float, float, float, str]:
    """Recompute B, E2, E0, E4, Ew_kin, Ew_mass, M, r_rms, Derrick strictly from raw (r, F, Fp, u, up)."""
    if not isinstance(rec, dict):
        return False, 0.0, 0.0, 0.0, 0.0, "missing_bvp"
    if to_exact_int(rec.get("N_grid")) != expected_N:
        return False, 0.0, 0.0, 0.0, 0.0, f"bvp_N_grid_mismatch(expected={expected_N})"
    if expected_cheb_M is not None and to_exact_int(rec.get("cheb_M")) != expected_cheb_M:
        return False, 0.0, 0.0, 0.0, 0.0, f"bvp_cheb_M_mismatch(expected={expected_cheb_M})"

    ref_p = _ACTIVE_SPEC["soliton_ref"][tag]
    m_pi = safe_float(rec.get("m_pi"))
    mV = safe_float(rec.get("mV"))
    g_w = safe_float(rec.get("g_w"))
    kappa4 = safe_float(rec.get("kappa4"))
    if any(v is None or v <= 0.0 for v in (m_pi, mV, g_w, kappa4)):
        return False, 0.0, 0.0, 0.0, 0.0, "bad_bvp_model_params"
    assert m_pi is not None and mV is not None and g_w is not None and kappa4 is not None
    for pname, val, exp in (("m_pi", m_pi, ref_p["m_pi"]), ("mV", mV, ref_p["mV"]), ("g_w", g_w, ref_p["g_w"]), ("kappa4", kappa4, ref_p["kappa4"])):
        if abs(val - exp) > 1e-9 * max(abs(exp), 1.0):
            return False, 0.0, 0.0, 0.0, 0.0, f"bvp_param_mismatch_{pname}"

    r = as_finite_array(rec.get("r"), min_len=expected_N)
    F = as_finite_array(rec.get("F"), min_len=expected_N)
    Fp = as_finite_array(rec.get("Fp"), min_len=expected_N)
    u = as_finite_array(rec.get("u"), min_len=expected_N)
    up = as_finite_array(rec.get("up"), min_len=expected_N)
    if r is None or F is None or Fp is None or u is None or up is None:
        return False, 0.0, 0.0, 0.0, 0.0, "bad_bvp_raw_field_arrays"
    if not (len(r) == len(F) == len(Fp) == len(u) == len(up) == expected_N):
        return False, 0.0, 0.0, 0.0, 0.0, "bvp_len_mismatch"
    if not (bool(np.all(r > 0.0)) and bool(np.all(np.diff(r) > 0.0))):
        return False, 0.0, 0.0, 0.0, 0.0, "bvp_r_nonmonotonic"

    # Cross-check stored Fp and up against numerical gradients of F and u (rejects fabricated derivatives!)
    Fp_num = np.gradient(F, r, edge_order=2)
    up_num = np.gradient(u, r, edge_order=2)
    if not (bool(np.all(np.isfinite(Fp_num))) and bool(np.all(np.isfinite(up_num)))):
        return False, 0.0, 0.0, 0.0, 0.0, "bvp_nonfinite_gradient"

    sF = np.sin(F)
    b_dens = -(2.0 / math.pi) * Fp * (sF * sF)
    b_dens_num = -(2.0 / math.pi) * Fp_num * (sF * sF)
    B_tot = _trapz(b_dens, r)
    B_num = _trapz(b_dens_num, r)
    if B_tot is None or B_num is None or B_tot <= 0.1:
        return False, 0.0, 0.0, 0.0, 0.0, "zero_baryon_number"
    if abs(B_tot - B_num) > 2e-3:
        return False, 0.0, 0.0, 0.0, 0.0, f"bvp_Fp_inconsistent_with_F({abs(B_tot - B_num):.3e})"

    r2_int = _trapz((r ** 2) * b_dens, r)
    r2_avg = safe_div(r2_int, B_tot) if r2_int is not None else None
    if r2_avg is None or r2_avg <= 0.0:
        return False, 0.0, 0.0, 0.0, 0.0, "nonpositive_r2"
    r_rms = math.sqrt(r2_avg)

    w0 = u / r
    w0p = (r * up - u) / (r * r)
    w0p_num = (r * up_num - u) / (r * r)
    dV = 4.0 * math.pi * (r * r)
    e2_d = dV * 0.5 * (Fp * Fp + 2.0 * (sF * sF) / (r * r))
    e0_d = dV * (m_pi * m_pi) * (1.0 - np.cos(F))
    e4_d = 0.5 * kappa4 * 4.0 * math.pi * (2.0 * (Fp * Fp) * (sF * sF) + (sF ** 4) / (r * r))
    ew_kin_d = dV * 0.5 * (w0p * w0p)
    ew_kin_signed_res_d = dV * 0.5 * ((w0p - w0p_num) ** 2)
    fp_signed_res_d = dV * 0.5 * ((Fp - Fp_num) ** 2)
    ew_mass_d = dV * 0.5 * (mV * mV) * (w0 * w0)

    E2 = _trapz(e2_d, r)
    E0 = _trapz(e0_d, r)
    E4 = _trapz(e4_d, r)
    Ew_kin = _trapz(ew_kin_d, r)
    Ew_kin_signed_res = _trapz(ew_kin_signed_res_d, r)
    Fp_signed_res = _trapz(fp_signed_res_d, r)
    Ew_mass = _trapz(ew_mass_d, r)
    if any(v is None for v in (E2, E0, E4, Ew_kin, Ew_kin_signed_res, Fp_signed_res, Ew_mass)):
        return False, 0.0, 0.0, 0.0, 0.0, "nonfinite_energy_integral"
    assert E2 is not None and E0 is not None and E4 is not None and Ew_kin is not None and Ew_kin_signed_res is not None and Fp_signed_res is not None and Ew_mass is not None

    M_tot = E2 + E0 + E4 + Ew_kin + Ew_mass
    if not math.isfinite(M_tot) or M_tot <= 0.0:
        return False, 0.0, 0.0, 0.0, 0.0, "nonpositive_mass"
    # True SIGNED L^2 derivative residuals (catches sign-flip attacks like up -> 2*u/r - up!)
    w0p_rel_res = safe_div(Ew_kin_signed_res, max(Ew_kin, 1e-12))
    fp_rel_res = safe_div(Fp_signed_res, max(E2, 1e-12))
    if w0p_rel_res is None or w0p_rel_res > 2e-3 or safe_div(Ew_kin_signed_res, M_tot) is None or (Ew_kin_signed_res / M_tot) > 2e-3:
        return False, 0.0, 0.0, 0.0, 0.0, f"bvp_up_signed_residual_fail({w0p_rel_res})"
    if fp_rel_res is None or fp_rel_res > 2e-3:
        return False, 0.0, 0.0, 0.0, 0.0, f"bvp_Fp_signed_residual_fail({fp_rel_res})"

    # Also reject tampered optional cached Ew scalars if caller archived them
    for ck, cval in (("Ew_kin_abs", Ew_kin), ("Ew_mass_abs", Ew_mass)):
        if ck in rec:
            cv = safe_float(rec[ck])
            if cv is None or abs(cv - cval) > 1e-6 * max(abs(cval), 1.0):
                return False, 0.0, 0.0, 0.0, 0.0, f"bvp_cached_{ck}_tampered"

    derrick_err = safe_div(abs(E2 + 3.0 * E0 - E4 - Ew_kin - 3.0 * Ew_mass), M_tot)
    if derrick_err is None:
        return False, 0.0, 0.0, 0.0, 0.0, "derrick_overflow"
    return True, B_tot, M_tot, r_rms, derrick_err, "ok"


def _sigma_over_m_cm2_g(M_dimless: float, r_rms_dimless: float, f_pi_GeV: float) -> float | None:
    if M_dimless <= 0.0 or r_rms_dimless <= 0.0 or f_pi_GeV <= 0.0:
        return None
    M_GeV = M_dimless * f_pi_GeV
    r_fm = safe_div(r_rms_dimless * HBAR_C_GEV_FM, f_pi_GeV)
    if r_fm is None:
        return None
    sigma_cm2 = 4.0 * math.pi * (r_fm * r_fm) * FM2_TO_CM2
    return safe_div(sigma_cm2, M_GeV * GEV_TO_G)


def _evaluate_row19(sec: Any, aud: Any, p1_init: list[str], p2_init: list[str], mode: str) -> dict[str, Any]:
    p1 = list(p1_init)
    p2 = list(p2_init)
    p4: list[str] = []
    scalars: dict[str, Any] = {}

    if not isinstance(sec, dict):
        return _route_verdict(19, p1 + ["missing_row19"], p2, [], {})

    disc = sec.get("disclosures")
    if not (
        isinstance(disc, dict)
        and disc.get("linear_f_matter_repulsion_disclosed") is True
        and disc.get("relic_abundance_derived") is False
        and disc.get("halo_profile_derived") is False
    ):
        p1.append("missing_row19_disclosures")

    if to_exact_int(sec.get("Q_EM_shadow")) != 0:
        p1.append("shadow_Q_EM_nonzero")

    mut_f = safe_float(sec.get("mutation_light_fpi_GeV"))
    if mut_f is None or abs(mut_f - EXACT_LIGHT_FPI_GEV) > 1e-12:
        p1.append(f"mutation_light_fpi_not_exact_10MeV({sec.get('mutation_light_fpi_GeV')})")

    n1_exp, n2_exp = [int(x) for x in _ACTIVE_SPEC["mode_rungs"][mode]["bvp_N"]]
    aud_cfg = _ACTIVE_SPEC["mode_audit_config"][mode]
    aud_cheb_M = int(aud_cfg["cheb_M"])
    aud_N_out = int(aud_cfg["bvp_out_N"])

    bvp_res: dict[str, tuple[float, float]] = {}
    for tag in ("p272", "p282"):
        ok1, B1, M1, r1, d1, msg1 = _check_dm_bvp_from_raw_fields(sec.get(f"{tag}_R1"), tag, expected_N=n1_exp)
        ok2, B2, M2, r2, d2, msg2 = _check_dm_bvp_from_raw_fields(sec.get(f"{tag}_R2"), tag, expected_N=n2_exp)
        if not ok1:
            p1.append(f"{tag}_R1:{msg1}")
        if not ok2:
            p1.append(f"{tag}_R2:{msg2}")
        if ok1 and ok2:
            scalars[f"{tag}_R1_B"] = B1
            scalars[f"{tag}_R1_derrick_err"] = d1
            scalars[f"{tag}_R2_B"] = B2
            scalars[f"{tag}_R2_M_over_fpi"] = M2
            scalars[f"{tag}_R2_r_rms_fpi"] = r2
            scalars[f"{tag}_R2_derrick_err"] = d2
            bvp_res[tag] = (M2, r2)
            rel_M = safe_div(abs(M2 - M1), abs(M2))
            rel_r = safe_div(abs(r2 - r1), abs(r2))
            if rel_M is None or rel_r is None or rel_M > 1e-4 or rel_r > 1e-4:
                p1.append(f"{tag}_bvp_refinement_fail")
            if abs(B1 - 1.0) > 1e-4 or d1 > 1e-5:
                p1.append(f"{tag}_R1_bvp_integrity_fail(B={B1:.6f},derrick={d1:.2e})")
            if abs(B2 - 1.0) > 1e-4 or d2 > 1e-5:
                p1.append(f"{tag}_R2_bvp_integrity_fail(B={B2:.6f},derrick={d2:.2e})")

    p_preds_by_tag: dict[str, dict[str, bool]] = {}
    p_light_exposed_by_tag: dict[str, bool] = {}
    if "p282" in bvp_res and "p272" in bvp_res:
        for tag in ("p272", "p282"):
            M_d, r_d = bvp_res[tag]
            vals_opt = [_sigma_over_m_cm2_g(M_d, r_d, f) for f in EXPECTED_FPI_SCAN]
            if any(v is None or v <= 0.0 for v in vals_opt):
                p1.append(f"{tag}_sigma_over_m_fail")
                continue
            vals = [float(v) for v in vals_opt if v is not None]
            slope = safe_linfit_slope(np.log(EXPECTED_FPI_SCAN), np.log(vals))
            if slope is None:
                p1.append(f"{tag}_scaling_slope_nan")
                continue
            scalars[f"{tag}_sigma_m_1GeV"] = vals[2]
            scalars[f"{tag}_scaling_slope"] = slope
            if abs(slope + 3.0) > 1e-6:
                p1.append(f"{tag}_scaling_slope_fail({slope:.6f})")
            p_preds_by_tag[tag] = {f"bullet_f{f}": (v < 1.0) for f, v in zip(EXPECTED_FPI_SCAN, vals)}
            if not all(p_preds_by_tag[tag].values()):
                p4.append(f"{tag}_bullet_cluster_miss")
            mut_sig = _sigma_over_m_cm2_g(M_d, r_d, EXACT_LIGHT_FPI_GEV)
            if mut_sig is None:
                p1.append(f"{tag}_light_mutation_overflow")
            else:
                scalars[f"{tag}_mut_light_sigma_m"] = mut_sig
                p_light_exposed_by_tag[tag] = (mut_sig > 1.0)
                if mut_sig <= 1.0:
                    p1.append(f"{tag}_light_mutation_failed_to_expose({mut_sig:.4f})")

    if not isinstance(aud, dict):
        p2.append("missing_row19_g_audit")
    else:
        aud_mut_f = safe_float(aud.get("mutation_light_fpi_GeV"))
        if aud_mut_f is None or abs(aud_mut_f - EXACT_LIGHT_FPI_GEV) > 1e-12:
            p2.append("row19_audit_missing_exact_10MeV_control")
        for tag in ("p272", "p282"):
            oka, Ba, Ma, ra, da, msga = _check_dm_bvp_from_raw_fields(aud.get(tag), tag, expected_N=aud_N_out, expected_cheb_M=aud_cheb_M)
            if not oka:
                p2.append(f"row19_audit_{tag}_invalid:{msga}")
            elif abs(Ba - 1.0) > 1e-4 or da > 1e-5:
                p2.append(f"row19_audit_{tag}_integrity_fail")
            elif tag in bvp_res:
                M_d, r_d = bvp_res[tag]
                scalars[f"audit_{tag}_M_over_fpi"] = Ma
                scalars[f"audit_{tag}_r_rms_fpi"] = ra
                rel_Ma = safe_div(abs(Ma - M_d), abs(M_d))
                rel_ra = safe_div(abs(ra - r_d), abs(r_d))
                if rel_Ma is None or rel_ra is None or rel_Ma > 1e-3 or rel_ra > 1e-3:
                    p2.append(f"row19_audit_{tag}_disagree")
                # Shared-side parity on ALL Bullet-Cluster scan points AND exact 10 MeV exposing control!
                if tag in p_preds_by_tag:
                    a_preds: dict[str, bool] = {}
                    for f in EXPECTED_FPI_SCAN:
                        sv = _sigma_over_m_cm2_g(Ma, ra, f)
                        a_preds[f"bullet_f{f}"] = (sv is not None and sv < 1.0)
                    for pk in p_preds_by_tag[tag]:
                        if a_preds[pk] != p_preds_by_tag[tag][pk]:
                            p2.append(f"row19_audit_{tag}_opposite_side:{pk}")
                a_mut_sig = _sigma_over_m_cm2_g(Ma, ra, EXACT_LIGHT_FPI_GEV)
                if a_mut_sig is None:
                    p2.append(f"row19_audit_{tag}_light_mut_invalid")
                else:
                    scalars[f"audit_{tag}_mut_light_sigma_m"] = a_mut_sig
                    a_exposed = (a_mut_sig > 1.0)
                    if not a_exposed:
                        p2.append(f"row19_audit_{tag}_10MeV_not_exposed({a_mut_sig:.5f})")
                    if tag in p_light_exposed_by_tag and a_exposed != p_light_exposed_by_tag[tag]:
                        p2.append(f"row19_audit_{tag}_opposite_side:10MeV_control")

    return _route_verdict(19, p1, p2, p4, scalars)


def _recompute_hr_history_fd(rec: Any, *, expected_dz: float) -> tuple[bool, dict[str, Any], str]:
    """Recompute Friedmann residuals at ALL z AND z+-dz, B normalization at z=0, monotonicity & w_eff."""
    if not isinstance(rec, dict):
        return False, {}, "missing_cosmo_record"
    bare = rec.get("bare_beta_034")
    if not (isinstance(bare, list) and len(bare) == 3 and all(is_finite_num(v) and abs(float(v)) == 0.0 for v in bare)):
        return False, {}, "nonzero_bare_lambda"
    eps_f = safe_float(rec.get("eps_alpha2"))
    r_f = safe_float(rec.get("r_beta2_over_beta1"))
    B_f = safe_float(rec.get("B_val"))
    Om0_f = safe_float(rec.get("Omega_m0"))
    c_gw = safe_float(rec.get("c_GW_over_c"))
    dz_f = safe_float(rec.get("dz"))
    if any(v is None for v in (eps_f, r_f, B_f, Om0_f, c_gw, dz_f)):
        return False, {}, "nonfinite_cosmo_params"
    assert eps_f is not None and r_f is not None and B_f is not None and Om0_f is not None and c_gw is not None and dz_f is not None
    if not (0.0 < eps_f < 1.0 and B_f > 0.0 and 0.0 < Om0_f < 1.0 and dz_f > 0.0):
        return False, {}, "bad_cosmo_param_ranges"
    om_ref = float(_ACTIVE_SPEC["omega_m0"])
    if abs(Om0_f - om_ref) > 1e-12:
        return False, {}, "cosmo_omega_m0_mismatch"
    if abs(dz_f - expected_dz) > 1e-9 * max(abs(expected_dz), 1e-30):
        return False, {}, f"cosmo_dz_mismatch({dz_f}!={expected_dz})"

    zs = as_finite_array(rec.get("z_grid"), min_len=6)
    us = as_finite_array(rec.get("u_grid"), min_len=6)
    us_p = as_finite_array(rec.get("u_grid_plus_dz"), min_len=6)
    us_m = as_finite_array(rec.get("u_grid_minus_dz"), min_len=6)
    if zs is None or us is None or us_p is None or us_m is None:
        return False, {}, "bad_cosmo_arrays"
    if not (len(zs) == len(us) == len(us_p) == len(us_m) == len(EXPECTED_REDSHIFTS)):
        return False, {}, "cosmo_len_mismatch"
    if float(np.max(np.abs(zs - np.asarray(EXPECTED_REDSHIFTS)))) > 1e-9:
        return False, {}, "cosmo_z_grid_mismatch"
    if not (bool(np.all((us > 0.0) & (us < 1.0))) and bool(np.all((us_p > 0.0) & (us_p < 1.0))) and bool(np.all((us_m > 0.0) & (us_m < 1.0)))):
        return False, {}, "cosmo_u_out_of_range"
    # Branch monotonicity: u(z) strictly increasing with z, and u(z - dz) < u(z) < u(z + dz)
    if not bool(np.all(np.diff(us) > 0.0)):
        return False, {}, "cosmo_u_nonmonotonic_z"
    if not (bool(np.all(us_m < us)) and bool(np.all(us < us_p))):
        return False, {}, "cosmo_stencil_nonmonotonic"

    def bf_fn(u: float) -> float | None:
        c = 1.0 - u
        inv_c = safe_div(1.0, c)
        return safe_div(B_f * (inv_c + 3.0 * r_f), eps_f) if inv_c is not None else None

    def bg_fn(u: float) -> float | None:
        c = 1.0 - u
        val = 3.0 * B_f * (c + r_f * c * c)
        return val if math.isfinite(val) else None

    # Check B normalization at z = 0: Bf(u0) == 3 H_0^2 == 3.0
    Bf_0 = bf_fn(float(us[0]))
    if Bf_0 is None or abs(Bf_0 - 3.0) > 1e-9:
        return False, {}, f"cosmo_B_norm_z0_fail({Bf_0})"

    max_fried_res = 0.0
    max_stencil_res = 0.0
    max_chi_excess = -1.0
    w_effs: list[float] = []
    for z_v, u_v, up_v, um_v in zip(zs, us, us_p, us_m):
        for z_eval, u_eval, is_center in ((float(z_v), float(u_v), True), (float(z_v) + dz_f, float(up_v), False), (float(z_v) - dz_f, float(um_v), False)):
            rho_e = 3.0 * Om0_f * ((1.0 + z_eval) ** 3)
            Bf_e = bf_fn(u_eval)
            Bg_e = bg_fn(u_eval)
            if Bf_e is None or Bg_e is None or Bf_e <= 0.0 or Bg_e <= 0.0:
                return False, {}, "nonpositive_friedmann_term"
            rat = safe_div(rho_e + Bg_e, Bf_e)
            if rat is None:
                return False, {}, "friedmann_div_fail"
            res = abs(rat - 1.0)
            if is_center:
                max_fried_res = max(max_fried_res, res)
            else:
                max_stencil_res = max(max_stencil_res, res)
        Bg_z = bg_fn(float(u_v))
        Bg_p = bg_fn(float(up_v))
        Bg_m = bg_fn(float(um_v))
        assert Bg_z is not None and Bg_p is not None and Bg_m is not None
        c_z = 1.0 - float(u_v)
        max_chi_excess = max(max_chi_excess, eps_f * c_z * c_z - eps_f)
        dBg_dz = safe_div(Bg_p - Bg_m, 2.0 * dz_f)
        w_term = safe_div((1.0 + float(z_v)) * dBg_dz, 3.0 * Bg_z) if dBg_dz is not None else None
        if w_term is None:
            return False, {}, "w_eff_div_fail"
        w_effs.append(-1.0 + w_term)

    vac_mismatch = abs(3.0 * eps_f * (1.0 + r_f) - (1.0 + 3.0 * r_f))
    bg0 = bg_fn(0.0)
    if bg0 is None or bg0 <= 0.0:
        return False, {}, "nonpositive_H_dS_sq"
    H_dS_sq = bg0 / 3.0
    H_dS_over_H0 = math.sqrt(H_dS_sq)
    inv_eps = safe_div(1.0, eps_f)
    if inv_eps is None:
        return False, {}, "eps_inv_fail"
    m_FP_sq = B_f * (1.0 + inv_eps) * (1.0 + 2.0 * r_f)
    higuchi = safe_div(m_FP_sq, 2.0 * H_dS_sq)
    if higuchi is None:
        return False, {}, "higuchi_div_fail"
    w0 = w_effs[0]
    q0 = -1.0 + 1.5 * (Om0_f + (1.0 - Om0_f) * (1.0 + w0))
    return True, {
        "eps_alpha2": eps_f,
        "r_beta2_over_beta1": r_f,
        "B_val": B_f,
        "u_z10": float(us[-1]),
        "max_friedmann_res": max_fried_res,
        "max_stencil_res": max_stencil_res,
        "vac_mismatch_c1": vac_mismatch,
        "max_chi_excess": max_chi_excess,
        "H_dS_over_H0": H_dS_over_H0,
        "higuchi_ratio": higuchi,
        "w_eff_0": w0,
        "w_eff_all": w_effs,
        "q0": q0,
        "c_GW_over_c": c_gw,
    }, "ok"


def _recompute_hr_history_analytic(rec: Any) -> tuple[bool, dict[str, Any], str]:
    """Independent implicit analytic derivative verification for G_audit (ZERO finite-difference stencil!)."""
    if not isinstance(rec, dict):
        return False, {}, "missing_audit_cosmo"
    if rec.get("derivative_method") != "implicit_analytic":
        return False, {}, "audit_missing_implicit_analytic_method"
    bare = rec.get("bare_beta_034")
    if not (isinstance(bare, list) and len(bare) == 3 and all(is_finite_num(v) and abs(float(v)) == 0.0 for v in bare)):
        return False, {}, "nonzero_bare_lambda"
    eps_f = safe_float(rec.get("eps_alpha2"))
    r_f = safe_float(rec.get("r_beta2_over_beta1"))
    B_f = safe_float(rec.get("B_val"))
    Om0_f = safe_float(rec.get("Omega_m0"))
    c_gw = safe_float(rec.get("c_GW_over_c"))
    if any(v is None for v in (eps_f, r_f, B_f, Om0_f, c_gw)):
        return False, {}, "nonfinite_audit_cosmo_params"
    assert eps_f is not None and r_f is not None and B_f is not None and Om0_f is not None and c_gw is not None
    if not (0.0 < eps_f < 1.0 and B_f > 0.0 and 0.0 < Om0_f < 1.0):
        return False, {}, "bad_audit_cosmo_ranges"
    om_ref = float(_ACTIVE_SPEC["omega_m0"])
    if abs(Om0_f - om_ref) > 1e-12:
        return False, {}, "audit_omega_m0_mismatch"

    zs = as_finite_array(rec.get("z_grid"), min_len=6)
    us = as_finite_array(rec.get("u_grid"), min_len=6)
    ups = as_finite_array(rec.get("u_prime_analytic"), min_len=6)
    if zs is None or us is None or ups is None or not (len(zs) == len(us) == len(ups) == len(EXPECTED_REDSHIFTS)):
        return False, {}, "bad_audit_cosmo_arrays"
    if float(np.max(np.abs(zs - np.asarray(EXPECTED_REDSHIFTS)))) > 1e-9:
        return False, {}, "audit_cosmo_z_grid_mismatch"
    if not (bool(np.all((us > 0.0) & (us < 1.0))) and bool(np.all(np.diff(us) > 0.0))):
        return False, {}, "audit_cosmo_u_invalid"

    def bf_fn(u: float) -> float | None:
        c = 1.0 - u
        inv_c = safe_div(1.0, c)
        return safe_div(B_f * (inv_c + 3.0 * r_f), eps_f) if inv_c is not None else None

    def bg_fn(u: float) -> float | None:
        c = 1.0 - u
        val = 3.0 * B_f * (c + r_f * c * c)
        return val if math.isfinite(val) else None

    Bf_0 = bf_fn(float(us[0]))
    if Bf_0 is None or abs(Bf_0 - 3.0) > 1e-9:
        return False, {}, "audit_B_norm_z0_fail"

    max_fried_res = 0.0
    w_effs: list[float] = []
    for z_v, u_v, up_claimed in zip(zs, us, ups):
        rho_z = 3.0 * Om0_f * ((1.0 + float(z_v)) ** 3)
        Bf_z = bf_fn(float(u_v))
        Bg_z = bg_fn(float(u_v))
        if Bf_z is None or Bg_z is None or Bf_z <= 0.0 or Bg_z <= 0.0:
            return False, {}, "audit_nonpositive_friedmann"
        rat = safe_div(rho_z + Bg_z, Bf_z)
        if rat is None:
            return False, {}, "audit_friedmann_div_fail"
        max_fried_res = max(max_fried_res, abs(rat - 1.0))

        c_z = 1.0 - float(u_v)
        F_u = safe_div(B_f, eps_f * c_z * c_z)
        G_u = -3.0 * B_f * (1.0 + 2.0 * r_f * c_z)
        if F_u is None or not math.isfinite(G_u):
            return False, {}, "audit_deriv_overflow"
        up_exact = safe_div(9.0 * Om0_f * ((1.0 + float(z_v)) ** 2), F_u - G_u)
        if up_exact is None:
            return False, {}, "audit_u_prime_div_fail"
        if abs(float(up_claimed) - up_exact) > 1e-9 * max(abs(up_exact), 1e-12):
            return False, {}, "audit_u_prime_mismatch"
        w_term = safe_div((1.0 + float(z_v)) * G_u * up_exact, 3.0 * Bg_z)
        if w_term is None:
            return False, {}, "audit_w_eff_div_fail"
        w_effs.append(-1.0 + w_term)

    vac_mismatch = abs(3.0 * eps_f * (1.0 + r_f) - (1.0 + 3.0 * r_f))
    bg0 = bg_fn(0.0)
    if bg0 is None or bg0 <= 0.0:
        return False, {}, "audit_nonpositive_H_dS_sq"
    H_dS_sq = bg0 / 3.0
    inv_eps = safe_div(1.0, eps_f)
    if inv_eps is None:
        return False, {}, "audit_eps_inv_fail"
    higuchi = safe_div(B_f * (1.0 + inv_eps) * (1.0 + 2.0 * r_f), 2.0 * H_dS_sq)
    if higuchi is None:
        return False, {}, "audit_higuchi_fail"
    w0 = w_effs[0]
    q0 = -1.0 + 1.5 * (Om0_f + (1.0 - Om0_f) * (1.0 + w0))
    return True, {
        "eps_alpha2": eps_f,
        "max_friedmann_res": max_fried_res,
        "vac_mismatch_c1": vac_mismatch,
        "H_dS_over_H0": math.sqrt(H_dS_sq),
        "higuchi_ratio": higuchi,
        "w_eff_0": w0,
        "q0": q0,
        "c_GW_over_c": c_gw,
    }, "ok"


def _evaluate_row28(sec: Any, aud: Any, p1_init: list[str], p2_init: list[str], mode: str) -> dict[str, Any]:
    p1 = list(p1_init)
    p2 = list(p2_init)
    p4: list[str] = []
    scalars: dict[str, Any] = {}
    chi_ref = float(_ACTIVE_SPEC["chi_conf"])
    om_ref = float(_ACTIVE_SPEC["omega_m0"])

    if not isinstance(sec, dict):
        return _route_verdict(28, p1 + ["missing_row28"], p2, [], {})

    disc = sec.get("disclosures")
    if not (
        isinstance(disc, dict)
        and disc.get("r_tuning_disclosed") is True
        and disc.get("flrw_perturbation_health_open_disclosed") is True
        and disc.get("coupled_f_dm_distinct_branch_disclosed") is True
        and disc.get("c_GW_unity_supplied_disclosed") is True
    ):
        p1.append("missing_row28_disclosures")

    dz1_exp, dz2_exp = [float(x) for x in _ACTIVE_SPEC["mode_rungs"][mode]["cosmo_dz"]]
    ok1, d1, m1 = _recompute_hr_history_fd(sec.get("cosmo_R1"), expected_dz=dz1_exp)
    ok2, d2, m2 = _recompute_hr_history_fd(sec.get("cosmo_R2"), expected_dz=dz2_exp)
    if not ok1:
        p1.append(f"cosmo_R1:{m1}")
    if not ok2:
        p1.append(f"cosmo_R2:{m2}")
    if ok1 and ok2:
        scalars.update({k: v for k, v in d2.items() if k not in ("w_eff_all", "r_beta2_over_beta1", "B_val", "u_z10")})
        scalars["R1_max_friedmann_res"] = d1["max_friedmann_res"]
        scalars["R1_max_stencil_res"] = d1["max_stencil_res"]
        w_ref = max(abs(a - b) for a, b in zip(d1["w_eff_all"], d2["w_eff_all"]))
        scalars["refinement_w_eff_max"] = w_ref
        if w_ref > 1e-7:
            p1.append(f"cosmo_w_refinement_fail({w_ref:.3e})")
        # Enforce Friedmann & stencil residuals on BOTH R1 AND R2!
        if d1["max_friedmann_res"] > 1e-9 or d1["max_stencil_res"] > 1e-9:
            p1.append(f"cosmo_R1_friedmann_res_fail({max(d1['max_friedmann_res'], d1['max_stencil_res']):.3e})")
        if d2["max_friedmann_res"] > 1e-9 or d2["max_stencil_res"] > 1e-9:
            p1.append(f"cosmo_R2_friedmann_res_fail({max(d2['max_friedmann_res'], d2['max_stencil_res']):.3e})")
        if d1["vac_mismatch_c1"] > 1e-12 or d2["vac_mismatch_c1"] > 1e-12:
            p1.append(f"cosmo_c1_vacuum_mismatch({max(d1['vac_mismatch_c1'], d2['vac_mismatch_c1']):.3e})")
        if d1["max_chi_excess"] > 1e-15 or d2["max_chi_excess"] > 1e-15:
            p1.append(f"cosmo_chi_exceeds_eps({max(d1['max_chi_excess'], d2['max_chi_excess']):.3e})")
        # Bind supplied c_GW_over_c == 1.0 across BOTH R1 and R2 rungs!
        if abs(d1["c_GW_over_c"] - 1.0) > 1e-12 or abs(d2["c_GW_over_c"] - 1.0) > 1e-12:
            p1.append(f"cosmo_supplied_c_GW_mismatch(R1={d1['c_GW_over_c']},R2={d2['c_GW_over_c']})")
        if abs(d1["eps_alpha2"] - d2["eps_alpha2"]) > 1e-15:
            p1.append("cosmo_R1_R2_eps_mismatch")

    # Exact beta_1-only branch (algebraic check): w_DE(0) = -2/(2-Om), q0 = -1 + 3*Om/(2*(2-Om)), c0^2 = (1-Om)/(3*eps) > 1, c0 = sqrt(c0^2)
    b1_chk = sec.get("beta1_only_crosscheck")
    if not isinstance(b1_chk, dict):
        p1.append("missing_beta1_crosscheck")
    else:
        w_b1 = safe_float(b1_chk.get("w_DE_0"))
        q_b1 = safe_float(b1_chk.get("q0"))
        c0_sq = safe_float(b1_chk.get("c0_sq"))
        c0_v = safe_float(b1_chk.get("c0"))
        B_b1 = safe_float(b1_chk.get("B_beta1"))
        if any(v is None for v in (w_b1, q_b1, c0_sq, c0_v, B_b1)):
            p1.append("incomplete_beta1_crosscheck")
        else:
            assert w_b1 is not None and q_b1 is not None and c0_sq is not None and c0_v is not None and B_b1 is not None
            w_ex = -2.0 / (2.0 - om_ref)
            q_ex = -1.0 + 3.0 * om_ref / (2.0 * (2.0 - om_ref))
            c0_sq_ex = (1.0 - om_ref) / (3.0 * chi_ref)
            c0_ex = math.sqrt(c0_sq_ex)
            B_b1_ex = 3.0 * chi_ref * c0_ex
            scalars["beta1_q0"] = q_b1
            scalars["beta1_c0_sq"] = c0_sq
            scalars["beta1_c0"] = c0_v
            if (
                abs(w_b1 - w_ex) > 1e-6
                or abs(q_b1 - q_ex) > 1e-6
                or c0_sq <= 1.0
                or c0_v <= 1.0
                or abs(c0_sq - c0_sq_ex) > 1e-6 * c0_sq_ex
                or abs(c0_v - c0_ex) > 1e-6 * c0_ex
                or abs(B_b1 - B_b1_ex) > 1e-6 * B_b1_ex
            ):
                p1.append("beta1_crosscheck_mismatch")

    # Off-shell negative f-RHS sign test at c = 1 (r = -0.6 => 1 + 3r < 0 AND 1 + 2r < 0)
    r_mut = safe_float(sec.get("mutation_detuned_r"))
    if r_mut is None or (1.0 + 3.0 * r_mut) >= 0.0 or (1.0 + 2.0 * r_mut) >= 0.0:
        p1.append("detuned_r_offshell_sign_test_failed")

    # Fixed-r missing-c^2 control away from c = 1 (at z = 10)
    mc2 = sec.get("mutation_missing_c2_z10")
    if not isinstance(mc2, dict) or not ok2:
        p1.append("missing_c2_z10_control_missing")
    else:
        zc = safe_float(mc2.get("z"))
        rf_m = safe_float(mc2.get("r_fixed"))
        Bf_m = safe_float(mc2.get("B_fixed"))
        u_ex_m = safe_float(mc2.get("u_exact"))
        u_nc2 = safe_float(mc2.get("u_missing_c2"))
        if any(v is None for v in (zc, rf_m, Bf_m, u_ex_m, u_nc2)):
            p1.append("missing_c2_z10_nonfinite")
        else:
            assert zc is not None and rf_m is not None and Bf_m is not None and u_ex_m is not None and u_nc2 is not None
            if abs(zc - 10.0) > 1e-9 or abs(rf_m - d2["r_beta2_over_beta1"]) > 1e-12 or abs(Bf_m - d2["B_val"]) > 1e-9 * abs(d2["B_val"]):
                p1.append("missing_c2_z10_not_fixed_r_B")
            elif not (0.0 < u_nc2 < 1.0) or abs(u_ex_m - d2["u_z10"]) > 1e-9:
                p1.append("missing_c2_z10_bad_u")
            else:
                # Verify u_missing_c2 actually solves the missing-c^2 equation and diverges from u_exact by > 0.5%
                c_n = 1.0 - u_nc2
                bf_nc2 = safe_div(Bf_m * (1.0 / c_n + 3.0 * rf_m), d2["eps_alpha2"] * c_n * c_n)
                bg_nc2 = 3.0 * Bf_m * (c_n + rf_m * c_n * c_n)
                rho_10 = 3.0 * om_ref * ((1.0 + zc) ** 3)
                rat_nc2 = safe_div(rho_10 + bg_nc2, bf_nc2) if bf_nc2 is not None and bf_nc2 > 0.0 else None
                rel_shift = safe_div(abs(u_nc2 - u_ex_m), abs(u_ex_m))
                if rat_nc2 is None or abs(rat_nc2 - 1.0) > 1e-7 or rel_shift is None or rel_shift < 0.005:
                    p1.append(f"missing_c2_z10_control_failed(res={rat_nc2},shift={rel_shift})")
                else:
                    scalars["missing_c2_z10_rel_shift"] = rel_shift

    def phys_preds(d: dict[str, Any]) -> dict[str, bool]:
        return {
            "eps_matches_p274_chi": abs(d["eps_alpha2"] - chi_ref) <= 1e-11,
            "higuchi_ratio_above_30000": d["higuchi_ratio"] > 30000.0,
            "cosmic_acceleration_q0": d["q0"] < -0.5,
            "c_GW_unity": abs(d["c_GW_over_c"] - 1.0) <= 1e-12,
        }

    p_preds: dict[str, bool] | None = None
    if ok2:
        p_preds = phys_preds(d2)
        for pk, pv in p_preds.items():
            if not pv:
                p4.append(f"{pk}_miss")

    oka, da, ma = _recompute_hr_history_analytic(aud)
    if not oka:
        p2.append(f"row28_audit_invalid:{ma}")
    elif da["max_friedmann_res"] > 1e-9 or da["vac_mismatch_c1"] > 1e-12 or abs(da["c_GW_over_c"] - 1.0) > 1e-12:
        p2.append("row28_audit_integrity_fail")
    elif ok2 and p_preds is not None:
        scalars["audit_w_eff_0"] = da["w_eff_0"]
        scalars["audit_q0"] = da["q0"]
        scalars["audit_H_dS_over_H0"] = da["H_dS_over_H0"]
        if (
            abs(da["w_eff_0"] - d2["w_eff_0"]) > 1e-6
            or abs(da["q0"] - d2["q0"]) > 1e-6
            or abs(da["H_dS_over_H0"] - d2["H_dS_over_H0"]) > 1e-6
        ):
            p2.append("row28_audit_quantitative_disagree")
        a_preds = phys_preds(da)
        for pk in p_preds:
            if a_preds[pk] != p_preds[pk]:
                p2.append(f"row28_audit_opposite_side:{pk}")

    return _route_verdict(28, p1, p2, p4, scalars)


def evaluate_m13_9(
    primary: Any,
    audit: Any,
    *,
    mode: str = "registered",
    expected_pin: str | None = None,
    archive_binding: dict[str, Any] | None = None,
    receipt_ok: bool = True,
    receipt_errors: list[str] | None = None,
    audit_load_error: str | None = None,
    summary: Any = _MISSING_SUMMARY,
    summary_load_error: str | None = None,
    summary_required: bool = False,
    prereg_merge_utc: str | None = None,
) -> dict[str, Any]:
    p1_shared, p1_per_row = validate_doc_provenance(primary, "primary", mode, prereg_merge_utc)
    if audit_load_error is not None:
        p2_aud_shared = [f"g_audit_load_error:{audit_load_error}"]
        p2_aud_per_row = {rk: [] for rk in ALL_ROWS}
    elif audit is not None:
        p2_aud_shared, p2_aud_per_row = validate_doc_provenance(audit, "g_audit", mode, prereg_merge_utc)
    else:
        p2_aud_shared = ["missing_g_audit_document"]
        p2_aud_per_row = {rk: [] for rk in ALL_ROWS}

    lean_ok, lean_errs = verify_lean_receipt(primary)
    r_errs = list(receipt_errors or [])
    p2_global: list[str] = list(p2_aud_shared)
    if not receipt_ok:
        p2_global.extend(r_errs if r_errs else ["receipt_verification_failed"])
    if not lean_ok:
        p2_global.extend(lean_errs)

    p_runs = primary.get("runs") if isinstance(primary, dict) and isinstance(primary.get("runs"), dict) else {}
    a_runs = audit.get("runs") if isinstance(audit, dict) and isinstance(audit.get("runs"), dict) else {}

    rows = {
        "row26": _evaluate_row26(p_runs.get("row26"), a_runs.get("row26"), p1_shared + p1_per_row["row26"], p2_global + p2_aud_per_row["row26"], mode),
        "row27": _evaluate_row27(p_runs.get("row27"), a_runs.get("row27"), p1_shared + p1_per_row["row27"], p2_global + p2_aud_per_row["row27"], mode),
        "row19": _evaluate_row19(p_runs.get("row19"), a_runs.get("row19"), p1_shared + p1_per_row["row19"], p2_global + p2_aud_per_row["row19"], mode),
        "row28": _evaluate_row28(p_runs.get("row28"), a_runs.get("row28"), p1_shared + p1_per_row["row28"], p2_global + p2_aud_per_row["row28"], mode),
    }

    binding = archive_binding if archive_binding is not None else {
        "solver_pin": expected_pin,
        "archive_commit": None,
        "primary_decompressed_sha256": None,
        "g_audit_decompressed_sha256": None,
    }
    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "task": "M13.9",
        "mode": mode,
        "v021_commit": V021_COMMIT,
        "archive_binding": binding,
        "receipt_ok": bool(receipt_ok),
        "receipt_errors": r_errs,
        "lean_ok": bool(lean_ok),
        "lean_errors": lean_errs,
        "rows": rows,
    }

    if summary_load_error is not None:
        for rk in ALL_ROWS:
            res = report["rows"][rk]
            res["p2_reasons"].append(f"summary_load_error:{summary_load_error}")
            res["audit_ok"] = False
            res["gates"]["audit"] = False
            if res["priority"] != 1:
                res["priority"] = 2
                res["verdict"] = VERDICT_P2
    elif summary is not _MISSING_SUMMARY:
        s_shared, s_per_row = verify_summary_payload(summary, report)
        for rk in ALL_ROWS:
            errs_here = s_shared + s_per_row[rk]
            if errs_here:
                res = report["rows"][rk]
                res["p2_reasons"].extend(errs_here)
                res["audit_ok"] = False
                res["gates"]["audit"] = False
                if res["priority"] != 1:
                    res["priority"] = 2
                    res["verdict"] = VERDICT_P2
    elif summary_required:
        for rk in ALL_ROWS:
            res = report["rows"][rk]
            res["p2_reasons"].append("missing_required_summary_json")
            res["audit_ok"] = False
            res["gates"]["audit"] = False
            if res["priority"] != 1:
                res["priority"] = 2
                res["verdict"] = VERDICT_P2

    return report


# ---------------------------------------------------------------------------
# 100% Pure-Synthetic / Disjoint Fixture Suite (ZERO real physical HR/BVP runs!)
# ---------------------------------------------------------------------------
SYNTH_PIN = "1" * 40
SYNTH_ARCHIVE = "2" * 40


def _synth_uuid(idx: int) -> str:
    return f"12345678-1234-4123-8123-{idx:012d}"


def _bisect_pure(fn, a: float, b: float, tol: float = 1e-14, max_iter: int = 120) -> float:
    fa, fb = fn(a), fn(b)
    if fa == 0.0:
        return a
    if fb == 0.0:
        return b
    for _ in range(max_iter):
        m = 0.5 * (a + b)
        fm = fn(m)
        if abs(fm) < 1e-15 or abs(b - a) <= tol * max(1.0, abs(m)):
            return m
        if (fa > 0.0) == (fm > 0.0):
            a, fa = m, fm
        else:
            b, fb = m, fm
    return 0.5 * (a + b)


def _make_gem_trace(
    g_val: float,
    B0: float = 1.0,
    n: int = 101,
    T: float = 20.0,
    *,
    solver_method: str = "DOP853",
    rtol: float | None = None,
    atol: float | None = None,
    rk4_n_steps: int | None = None,
    rk4_dt_eff: float | None = None,
) -> dict[str, Any]:
    ts = np.linspace(0.0, T, n)
    ang = g_val * B0 * ts
    rec: dict[str, Any] = {"solver_method": solver_method, "B0": B0, "t": ts.tolist(), "vx": np.cos(ang).tolist(), "vy": (-np.sin(ang)).tolist()}
    if rtol is not None:
        rec["rtol"] = float(rtol)
    if atol is not None:
        rec["atol"] = float(atol)
    if rk4_n_steps is not None:
        rec["rk4_n_steps"] = int(rk4_n_steps)
    if rk4_dt_eff is not None:
        rec["rk4_dt_eff"] = float(rk4_dt_eff)
    return rec


def _make_optics_rec(
    chi: float,
    n_pts: int = 61,
    theta_bias: float = 0.0,
    shapiro_bias: float = 0.0,
    *,
    solver_method: str = "DOP853",
    rtol: float | None = None,
    atol: float | None = None,
    gl_order: int | None = None,
) -> dict[str, Any]:
    GM, b_imp, m_fp, S_max = GM_OVER_B_REF, B_IMP_REF, M_FP_REF, S_MAX_REF

    def n_of(r: float) -> float:
        mp = _metric_phi_psi(r, chi, GM, m_fp)
        assert mp is not None
        return math.sqrt((1.0 - 2.0 * mp[1]) / (1.0 + 2.0 * mp[0]))

    r_min = _bisect_pure(lambda r: r * n_of(r) - b_imp, 0.8 * b_imp, 1.2 * b_imp)
    gamma = (1.0 + (2.0 / 3.0) * chi) / (1.0 + (4.0 / 3.0) * chi)
    delta_theta = (2.0 * (1.0 + gamma) * GM / b_imp) * (1.0 + theta_bias)
    R_end = math.hypot(r_min, S_max)
    dt_exc = (2.0 * (1.0 + gamma) * GM * (math.log((S_max + R_end) / r_min) + (R_end - r_min) / S_max)) * (1.0 + shapiro_bias)
    th = np.linspace(0.0, 0.5 * math.pi, n_pts)
    phi_cum = ((math.pi + delta_theta) / 2.0) * (th / (0.5 * math.pi))
    s_grid = np.linspace(0.0, S_max, n_pts)
    dt_cum = (0.5 * dt_exc) * (s_grid / S_max)
    mp1 = _metric_phi_psi(10.0 * b_imp, chi, GM, m_fp)
    mp2 = _metric_phi_psi(1000.0 * b_imp, chi, GM, m_fp)
    assert mp1 is not None and mp2 is not None
    rec: dict[str, Any] = {
        "solver_method": solver_method,
        "chi": chi,
        "GM": GM,
        "b_imp": b_imp,
        "m_fp": m_fp,
        "r_min": r_min,
        "S_max": S_max,
        "theta_grid": th.tolist(),
        "phi_cumulative": phi_cum.tolist(),
        "shapiro_s_grid": s_grid.tolist(),
        "shapiro_dt_cumulative": dt_cum.tolist(),
        "Phi_r1": mp1[0],
        "Phi_r2": mp2[0],
    }
    if rtol is not None:
        rec["rtol"] = float(rtol)
    if atol is not None:
        rec["atol"] = float(atol)
    if gl_order is not None:
        rec["gl_order"] = int(gl_order)
    return rec


def _make_raw_bvp_toy(
    tag: str,
    N: int,
    *,
    lam: float = 0.40,
    u_amp_override: float | None = None,
    cheb_M: int | None = None,
) -> dict[str, Any]:
    """
    100% analytic closed-form toy (r, F, Fp, u, up) profile (ZERO BVP solve!):
    F(r) = pi * exp(-r/lam), u(r) = A * r * exp(-r/lam), choosing A analytically
    so the exact raw Derrick residual E2 + 3 E0 - E4 - Ew_kin - 3 Ew_mass == 0!
    """
    ref = _ACTIVE_SPEC["soliton_ref"][tag]
    m_pi, mV, g_w, kappa4 = ref["m_pi"], ref["mV"], ref["g_w"], ref["kappa4"]
    r_min, R_max = 1e-3, 12.0 * lam
    t = np.linspace(0.0, 1.0, N)
    r = r_min + (R_max - r_min) * (0.04 * t + 0.96 * (t ** 3))
    F = math.pi * np.exp(-r / lam)
    Fp = -(1.0 / lam) * F
    sF = np.sin(F)
    dV = 4.0 * math.pi * (r * r)
    E2 = _trapz(dV * 0.5 * (Fp * Fp + 2.0 * (sF * sF) / (r * r)), r)
    E0 = _trapz(dV * (m_pi * m_pi) * (1.0 - np.cos(F)), r)
    E4 = _trapz(0.5 * kappa4 * 4.0 * math.pi * (2.0 * (Fp * Fp) * (sF * sF) + (sF ** 4) / (r * r)), r)
    assert E2 is not None and E0 is not None and E4 is not None

    u_unit = r * np.exp(-r / lam)
    up_unit = (1.0 - r / lam) * np.exp(-r / lam)
    w0_u = u_unit / r
    w0p_u = (r * up_unit - u_unit) / (r * r)
    ek_u = _trapz(dV * 0.5 * (w0p_u * w0p_u), r)
    em_u = _trapz(dV * 0.5 * (mV * mV) * (w0_u * w0_u), r)
    assert ek_u is not None and em_u is not None

    if u_amp_override is not None:
        A = u_amp_override
    else:
        rhs_bal = max(1e-8, E2 + 3.0 * E0 - E4)
        A = math.sqrt(rhs_bal / (ek_u + 3.0 * em_u))
    rec: dict[str, Any] = {
        "N_grid": int(N),
        "m_pi": m_pi,
        "mV": mV,
        "g_w": g_w,
        "kappa4": kappa4,
        "r": r.tolist(),
        "F": F.tolist(),
        "Fp": Fp.tolist(),
        "u": (A * u_unit).tolist(),
        "up": (A * up_unit).tolist(),
    }
    if cheb_M is not None:
        rec["cheb_M"] = int(cheb_M)
    return rec


def _make_toy_cosmo(dz: float | None = None, *, analytic_audit: bool = False, u_pert: float = 0.0) -> tuple[dict[str, Any], float, float, float]:
    """Toy cosmology at strictly disjoint fixture parameters (eps=5e-6, Om0=0.28, dz=5e-4/3e-4)."""
    eps = float(_ACTIVE_SPEC["chi_conf"])
    Om0 = float(_ACTIVE_SPEC["omega_m0"])
    r_val = (3.0 * eps - 1.0) / (3.0 * (1.0 - eps))
    ODE0 = 1.0 - Om0

    def bf_over_B(u: float) -> float:
        c = 1.0 - u
        return (1.0 / c + 3.0 * r_val) / eps

    def bg_over_B(u: float) -> float:
        c = 1.0 - u
        return 3.0 * (c + r_val * c * c)

    u0 = _bisect_pure(lambda u: bg_over_B(u) / bf_over_B(u) - ODE0, 1e-12, 1.0 - 1e-6)
    B_val = 3.0 / bf_over_B(u0)

    def solve_u(z: float) -> float:
        rho_z = 3.0 * Om0 * ((1.0 + z) ** 3)
        return _bisect_pure(lambda u: B_val * (bf_over_B(u) - bg_over_B(u)) - rho_z, 1e-15, 1.0 - 1e-8)

    us = [solve_u(z) + u_pert for z in EXPECTED_REDSHIFTS]
    if analytic_audit:
        ups = []
        for z, u_v in zip(EXPECTED_REDSHIFTS, us):
            c_z = 1.0 - u_v
            F_u = B_val / (eps * c_z * c_z)
            G_u = -3.0 * B_val * (1.0 + 2.0 * r_val * c_z)
            ups.append(9.0 * Om0 * ((1.0 + z) ** 2) / (F_u - G_u))
        rec = {
            "eps_alpha2": eps,
            "r_beta2_over_beta1": r_val,
            "B_val": B_val,
            "Omega_m0": Om0,
            "c_GW_over_c": 1.0,
            "bare_beta_034": [0.0, 0.0, 0.0],
            "derivative_method": "implicit_analytic",
            "z_grid": list(EXPECTED_REDSHIFTS),
            "u_grid": us,
            "u_prime_analytic": ups,
        }
    else:
        assert dz is not None
        rec = {
            "eps_alpha2": eps,
            "r_beta2_over_beta1": r_val,
            "B_val": B_val,
            "Omega_m0": Om0,
            "c_GW_over_c": 1.0,
            "bare_beta_034": [0.0, 0.0, 0.0],
            "dz": dz,
            "z_grid": list(EXPECTED_REDSHIFTS),
            "u_grid": us,
            "u_grid_plus_dz": [solve_u(z + dz) + u_pert for z in EXPECTED_REDSHIFTS],
            "u_grid_minus_dz": [solve_u(z - dz) + u_pert for z in EXPECTED_REDSHIFTS],
        }
    # Fixed-r missing-c^2 root at z = 10
    rho10 = 3.0 * Om0 * (11.0 ** 3)
    u10_nc2 = _bisect_pure(lambda u: B_val * (bf_over_B(u) / ((1.0 - u) ** 2) - bg_over_B(u)) - rho10, 1e-15, 1.0 - 1e-8)
    return rec, r_val, B_val, u10_nc2


def _wrap_run(payload: dict[str, Any], idx: int) -> dict[str, Any]:
    return {
        "attempt_id": _synth_uuid(idx),
        "launch_utc": "2026-12-28T00:05:00.000000Z",
        "finish_utc": "2026-12-28T00:05:10.000000Z",
        "complete": True,
        "incomplete": False,
        **payload,
    }


def _make_clean_pair(mode: str = "calibration") -> tuple[dict[str, Any], dict[str, Any]]:
    chi_t = float(_ACTIVE_SPEC["chi_conf"])
    lam_t = float(_ACTIVE_SPEC["lam_ratio"])
    om_t = float(_ACTIVE_SPEC["omega_m0"])
    rungs = _ACTIVE_SPEC["mode_rungs"][mode]
    aud_cfg = _ACTIVE_SPEC["mode_audit_config"][mode]
    n1_bvp, n2_bvp = [int(x) for x in rungs["bvp_N"]]
    dz1, dz2 = [float(x) for x in rungs["cosmo_dz"]]

    r_stat = [10.0, 30.0, 100.0, 300.0, 1000.0]
    phi_stat = [-GM_OVER_B_REF / rv for rv in r_stat]
    r_stat_a = [12.0, 36.0, 120.0, 360.0, 950.0]
    phi_stat_a = [-GM_OVER_B_REF / rv for rv in r_stat_a]

    c1, r_f, B_f, u10_nc2 = _make_toy_cosmo(dz=dz1)
    c2, _, _, _ = _make_toy_cosmo(dz=dz2)
    ca, _, _, _ = _make_toy_cosmo(analytic_audit=True)
    c0_sq_b1 = (1.0 - om_t) / (3.0 * chi_t)
    B_b1 = 3.0 * chi_t * math.sqrt(c0_sq_b1)

    primary: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "metadata": {
            "task": "M13.9",
            "role": "primary",
            "mode": mode,
            "commit_pin": V021_COMMIT,
            "attempt_id": _synth_uuid(1),
            "launch_utc": "2026-12-28T00:05:00.000000Z",
            "finish_utc": "2026-12-28T00:05:20.000000Z",
            "complete": True,
            "rungs": copy.deepcopy(rungs),
        },
        "lean_receipt": {
            "commit": V021_COMMIT,
            "lean_toolchain": "leanprover/lean4:v4.37.1",
            "verified_live": True,
            "returncode": 0,
            "zero_custom_axioms": True,
            "verified_theorems": list(REQUIRED_LEAN_THEOREMS),
            "theorem_axioms": {t: ["propext", "Classical.choice", "Quot.sound"] for t in REQUIRED_LEAN_THEOREMS},
        },
        "aborted_attempts": {},
        "supplemental_repeats": {},
        "runs": {
            "row26": _wrap_run({
                "disclosures": {"supplied_gravity_action_disclosed": True, "G_N_supplied_not_derived": True},
                "CR_plus_conformal": 10.0,
                "CR_minus_mirror": 12.0,
                "Lambda_minus_over_Lambda_plus": lam_t,
                "adm_hessian_4x4_unit": [[1.0, 0.0, 0.0, 0.0], [0.0, -1.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.0], [0.0, 0.0, 0.0, -1.0]],
                "lorentz_H6_det_unit": -64.0,
                "decoupled_delta_beta_123": [0.0, 0.0, 0.0],
                "static_r": r_stat,
                "static_Phi": phi_stat,
                "gem_R1": _make_gem_trace(4.0, n=GEM_N_R1, rtol=rungs["ode_rtol"][0], atol=rungs["ode_atol"][0]),
                "gem_R2": _make_gem_trace(4.0, n=GEM_N_R2, rtol=rungs["ode_rtol"][1], atol=rungs["ode_atol"][1]),
                "mutation_inverted_Lambda_ratio": 1.0 / lam_t,
                "mutation_gem_g2": _make_gem_trace(2.0, n=GEM_N_R1, rtol=rungs["ode_rtol"][1], atol=rungs["ode_atol"][1]),
            }, 10),
            "row27": _wrap_run({
                "disclosures": {"supplied_bimetric_exterior_disclosed": True},
                "optics_R1": _make_optics_rec(chi_t, n_pts=OPTICS_N_R1, rtol=rungs["ode_rtol"][0], atol=rungs["ode_atol"][0]),
                "optics_R2": _make_optics_rec(chi_t, n_pts=OPTICS_N_R2, rtol=rungs["ode_rtol"][1], atol=rungs["ode_atol"][1]),
                "mutation_vdvz": _make_optics_rec(1.0e6, n_pts=OPTICS_N_R1, rtol=rungs["ode_rtol"][1], atol=rungs["ode_atol"][1]),
            }, 11),
            "row19": _wrap_run({
                "disclosures": {
                    "linear_f_matter_repulsion_disclosed": True,
                    "relic_abundance_derived": False,
                    "halo_profile_derived": False,
                },
                "Q_EM_shadow": 0,
                "p272_R1": _make_raw_bvp_toy("p272", n1_bvp, lam=0.40),
                "p272_R2": _make_raw_bvp_toy("p272", n2_bvp, lam=0.40),
                "p282_R1": _make_raw_bvp_toy("p282", n1_bvp, lam=0.42),
                "p282_R2": _make_raw_bvp_toy("p282", n2_bvp, lam=0.42),
                "mutation_light_fpi_GeV": EXACT_LIGHT_FPI_GEV,
            }, 12),
            "row28": _wrap_run({
                "disclosures": {
                    "r_tuning_disclosed": True,
                    "flrw_perturbation_health_open_disclosed": True,
                    "coupled_f_dm_distinct_branch_disclosed": True,
                    "c_GW_unity_supplied_disclosed": True,
                },
                "cosmo_R1": c1,
                "cosmo_R2": c2,
                "beta1_only_crosscheck": {
                    "w_DE_0": -2.0 / (2.0 - om_t),
                    "q0": -1.0 + 3.0 * om_t / (2.0 * (2.0 - om_t)),
                    "c0_sq": c0_sq_b1,
                    "c0": math.sqrt(c0_sq_b1),
                    "B_beta1": B_b1,
                },
                "mutation_detuned_r": -0.6,
                "mutation_missing_c2_z10": {
                    "z": 10.0,
                    "r_fixed": r_f,
                    "B_fixed": B_f,
                    "u_exact": c2["u_grid"][-1],
                    "u_missing_c2": u10_nc2,
                },
            }, 13),
        },
    }
    audit: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "metadata": {
            "task": "M13.9",
            "role": "g_audit",
            "mode": mode,
            "commit_pin": V021_COMMIT,
            "attempt_id": _synth_uuid(2),
            "launch_utc": "2026-12-28T00:05:01.000000Z",
            "finish_utc": "2026-12-28T00:05:22.000000Z",
            "complete": True,
            "audit_config": copy.deepcopy(aud_cfg),
        },
        "aborted_attempts": {},
        "supplemental_repeats": {},
        "runs": {
            "row26": _wrap_run({
                "chi_conformal": chi_t,
                "gem_trace": _make_gem_trace(
                    4.0, n=121, solver_method="RK4", rk4_n_steps=int(aud_cfg["rk4_n_steps"]), rk4_dt_eff=float(aud_cfg["rk4_dt_eff"])
                ),
                "static_r": r_stat_a,
                "static_Phi": phi_stat_a,
            }, 20),
            "row27": _wrap_run(_make_optics_rec(chi_t, n_pts=61, solver_method="gauss_legendre", gl_order=int(aud_cfg["gl_order"])), 21),
            "row19": _wrap_run({
                "p272": _make_raw_bvp_toy("p272", int(aud_cfg["bvp_out_N"]), lam=0.40, cheb_M=int(aud_cfg["cheb_M"])),
                "p282": _make_raw_bvp_toy("p282", int(aud_cfg["bvp_out_N"]), lam=0.42, cheb_M=int(aud_cfg["cheb_M"])),
                "mutation_light_fpi_GeV": EXACT_LIGHT_FPI_GEV,
            }, 22),
            "row28": _wrap_run(ca, 23),
        },
    }
    return primary, audit


def run_fixtures() -> int:
    t0 = time.perf_counter()
    passed = 0
    total = 0

    def check(name: str, cond: bool, detail: str = "") -> None:
        nonlocal passed, total
        total += 1
        if cond:
            passed += 1
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f" ({detail})" if detail else ""))

    with _fixture_toy_spec_ctx():
        p0, a0 = _make_clean_pair("calibration")

        # 01. Clean 4-row P3
        r1 = evaluate_m13_9(copy.deepcopy(p0), copy.deepcopy(a0), mode="calibration", expected_pin=SYNTH_PIN)
        check("01_clean_all_4_rows_p3", all(r1["rows"][k]["priority"] == 3 and r1["rows"][k]["gates"] == {"primary": True, "audit": True, "physical": True} for k in ALL_ROWS))

        # 02. Row 26 arbitrary 350.0 ratio rejected (must be exact reciprocal of lam_ratio!)
        p, a = copy.deepcopy(p0), copy.deepcopy(a0)
        p["runs"]["row26"]["mutation_inverted_Lambda_ratio"] = 350.0
        r = evaluate_m13_9(p, a, mode="calibration", expected_pin=SYNTH_PIN)
        check("02_row26_rejects_arbitrary_350_ratio_p1", r["rows"]["row26"]["priority"] == 1 and all(r["rows"][k]["priority"] == 3 for k in ("row27", "row19", "row28")))

        # 03. Row 26 negative g = -2.0 mutation rejected!
        p, a = copy.deepcopy(p0), copy.deepcopy(a0)
        rt2_c, at2_c = _ACTIVE_SPEC["mode_rungs"]["calibration"]["ode_rtol"][1], _ACTIVE_SPEC["mode_rungs"]["calibration"]["ode_atol"][1]
        p["runs"]["row26"]["mutation_gem_g2"] = _make_gem_trace(-2.0, n=GEM_N_R1, rtol=rt2_c, atol=at2_c)
        check("03_row26_rejects_negative_g_minus_2_p1", evaluate_m13_9(p, a, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row26"]["priority"] == 1)

        # 04. Row 26 missing audit chi_conformal -> P2 (never borrows primary chi!)
        p, a = copy.deepcopy(p0), copy.deepcopy(a0)
        a["runs"]["row26"].pop("chi_conformal")
        r = evaluate_m13_9(p, a, mode="calibration", expected_pin=SYNTH_PIN)
        check("04_row26_missing_audit_chi_p2_scoped", r["rows"]["row26"]["priority"] == 2 and all(r["rows"][k]["priority"] == 3 for k in ("row27", "row19", "row28")))

        # 05. Row 26 repulsive static Phi > 0 cleanly agreed -> P4 (physical predicate, not schema P1!)
        p, a = copy.deepcopy(p0), copy.deepcopy(a0)
        p["runs"]["row26"]["static_Phi"] = [-v for v in p["runs"]["row26"]["static_Phi"]]
        a["runs"]["row26"]["static_Phi"] = [-v for v in a["runs"]["row26"]["static_Phi"]]
        r = evaluate_m13_9(p, a, mode="calibration", expected_pin=SYNTH_PIN)
        check("05_row26_repulsive_phi_clean_negative_p4", r["rows"]["row26"]["priority"] == 4 and "newton_attractive_potential_miss" in r["rows"]["row26"]["p4_reasons"])

        # 06. Row 26 R2 copied into R1 rejected!
        p, a = copy.deepcopy(p0), copy.deepcopy(a0)
        p["runs"]["row26"]["gem_R1"] = copy.deepcopy(p["runs"]["row26"]["gem_R2"])
        check("06_row26_r2_copied_into_r1_p1", evaluate_m13_9(p, a, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row26"]["priority"] == 1)

        # 07. Row 26 ADM Hessian rank drop -> P1
        p, a = copy.deepcopy(p0), copy.deepcopy(a0)
        p["runs"]["row26"]["adm_hessian_4x4_unit"][0][0] = 0.0
        check("07_row26_adm_rank_drop_p1", evaluate_m13_9(p, a, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row26"]["priority"] == 1)

        # 08. Row 26 audit GEM disagree -> P2 scoped
        p, a = copy.deepcopy(p0), copy.deepcopy(a0)
        aud_cal = _ACTIVE_SPEC["mode_audit_config"]["calibration"]
        a["runs"]["row26"]["gem_trace"] = _make_gem_trace(
            4.0 + 2.0e-5, n=121, solver_method="RK4", rk4_n_steps=int(aud_cal["rk4_n_steps"]), rk4_dt_eff=float(aud_cal["rk4_dt_eff"])
        )
        r = evaluate_m13_9(p, a, mode="calibration", expected_pin=SYNTH_PIN)
        check("08_row26_audit_gem_disagree_p2", r["rows"]["row26"]["priority"] == 2 and r["rows"]["row27"]["priority"] == 3)

        # 09. Row 27 phi_cumulative[0] = 42 rejected -> P1!
        p, a = copy.deepcopy(p0), copy.deepcopy(a0)
        p["runs"]["row27"]["optics_R2"]["phi_cumulative"][0] = 42.0
        check("09_row27_phi_cum_0_42_rejected_p1", evaluate_m13_9(p, a, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row27"]["priority"] == 1)

        # 10. Row 27 swapped emitter/receiver Phi_r1 <-> Phi_r2 rejected -> P1!
        p, a = copy.deepcopy(p0), copy.deepcopy(a0)
        o2 = p["runs"]["row27"]["optics_R2"]
        o2["Phi_r1"], o2["Phi_r2"] = o2["Phi_r2"], o2["Phi_r1"]
        check("10_row27_swapped_Phi_r1_r2_rejected_p1", evaluate_m13_9(p, a, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row27"]["priority"] == 1)

        # 11. Row 27 vDVZ control with nominal chi (not 1e6) rejected -> P1!
        p, a = copy.deepcopy(p0), copy.deepcopy(a0)
        p["runs"]["row27"]["mutation_vdvz"] = _make_optics_rec(float(_ACTIVE_SPEC["chi_conf"]), n_pts=OPTICS_N_R1, rtol=rt2_c, atol=at2_c)
        check("11_row27_vdvz_nominal_chi_rejected_p1", evaluate_m13_9(p, a, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row27"]["priority"] == 1)

        # 12. Row 27 R2 copied into R1 rejected -> P1!
        p, a = copy.deepcopy(p0), copy.deepcopy(a0)
        p["runs"]["row27"]["optics_R1"] = copy.deepcopy(p["runs"]["row27"]["optics_R2"])
        check("12_row27_r2_copied_into_r1_p1", evaluate_m13_9(p, a, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row27"]["priority"] == 1)

        # 13. Row 27 audit boundary 1e-6 on deflection
        p, a1 = copy.deepcopy(p0), copy.deepcopy(a0)
        gl_cal = int(aud_cal["gl_order"])
        a1["runs"]["row27"] = _wrap_run(_make_optics_rec(float(_ACTIVE_SPEC["chi_conf"]), n_pts=61, theta_bias=0.95e-6, solver_method="gauss_legendre", gl_order=gl_cal), 21)
        a2 = copy.deepcopy(a0)
        a2["runs"]["row27"] = _wrap_run(_make_optics_rec(float(_ACTIVE_SPEC["chi_conf"]), n_pts=61, theta_bias=1.15e-6, solver_method="gauss_legendre", gl_order=gl_cal), 21)
        check(
            "13_row27_audit_boundary_1e-6",
            evaluate_m13_9(p, a1, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row27"]["priority"] == 3
            and evaluate_m13_9(p, a2, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row27"]["priority"] == 2,
        )

        # 14. Row 27 honest negative at FIXED spec chi (agreed light deflection miss -> P4!)
        p, a = copy.deepcopy(p0), copy.deepcopy(a0)
        chi_fix = float(_ACTIVE_SPEC["chi_conf"])
        rt1_c, at1_c = _ACTIVE_SPEC["mode_rungs"]["calibration"]["ode_rtol"][0], _ACTIVE_SPEC["mode_rungs"]["calibration"]["ode_atol"][0]
        p["runs"]["row27"]["optics_R1"] = _make_optics_rec(chi_fix, n_pts=OPTICS_N_R1, theta_bias=5.0e-5, rtol=rt1_c, atol=at1_c)
        p["runs"]["row27"]["optics_R2"] = _make_optics_rec(chi_fix, n_pts=OPTICS_N_R2, theta_bias=5.0e-5, rtol=rt2_c, atol=at2_c)
        a["runs"]["row27"] = _wrap_run(_make_optics_rec(chi_fix, n_pts=61, theta_bias=5.0e-5, solver_method="gauss_legendre", gl_order=gl_cal), 21)
        r = evaluate_m13_9(p, a, mode="calibration", expected_pin=SYNTH_PIN)
        check("14_row27_clean_deflection_negative_p4", r["rows"]["row27"]["priority"] == 4 and "light_deflection_gr_miss" in r["rows"]["row27"]["p4_reasons"])

        # 15. Row 19 moving 0.4 between Ew_kin and Ew_mass (cached or field-tampered) caught -> P1!
        p, a = copy.deepcopy(p0), copy.deepcopy(a0)
        p["runs"]["row19"]["p282_R2"]["Ew_kin_abs"] = 999.0
        p2, a2 = copy.deepcopy(p0), copy.deepcopy(a0)
        p2["runs"]["row19"]["p282_R2"]["u"] = [v * 1.15 for v in p2["runs"]["row19"]["p282_R2"]["u"]]
        p2["runs"]["row19"]["p282_R2"]["up"] = [v * 1.15 for v in p2["runs"]["row19"]["p282_R2"]["up"]]
        check(
            "15_row19_raw_energy_and_ew_shift_caught_p1",
            evaluate_m13_9(p, a, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row19"]["priority"] == 1
            and evaluate_m13_9(p2, a2, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row19"]["priority"] == 1,
        )

        # 16. Row 19 R2 copied into R1 caught -> P1!
        p, a = copy.deepcopy(p0), copy.deepcopy(a0)
        p["runs"]["row19"]["p282_R1"] = copy.deepcopy(p["runs"]["row19"]["p282_R2"])
        check("16_row19_r2_copied_into_r1_p1", evaluate_m13_9(p, a, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row19"]["priority"] == 1)

        # 17. Row 19 missing or non-10-MeV control rejected (primary -> P1, audit -> P2)
        p, a = copy.deepcopy(p0), copy.deepcopy(a0)
        p["runs"]["row19"]["mutation_light_fpi_GeV"] = 0.005
        p_ok, a_bad = copy.deepcopy(p0), copy.deepcopy(a0)
        a_bad["runs"]["row19"].pop("mutation_light_fpi_GeV")
        check(
            "17_row19_exact_10MeV_required_primary_and_audit",
            evaluate_m13_9(p, a, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row19"]["priority"] == 1
            and evaluate_m13_9(p_ok, a_bad, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row19"]["priority"] == 2,
        )

        # 18. Row 19 10-MeV control straddle (primary > 1.0 vs audit < 1.0 on 10 MeV!) -> P2!
        # Find lam_crit where sigma/m(10 MeV) == 1.0 for toy p282 profile so primary=1.00010, audit=0.99990
        def _sig10_of_lam(lv: float) -> float:
            rec = _make_raw_bvp_toy("p282", 280, lam=lv)
            ok_, _, M_, r_, _, _ = _check_dm_bvp_from_raw_fields(rec, "p282", expected_N=280)
            assert ok_
            sv = _sigma_over_m_cm2_g(M_, r_, EXACT_LIGHT_FPI_GEV)
            assert sv is not None
            return sv

        lam_c = _bisect_pure(lambda lv: _sig10_of_lam(lv) - 1.0, 15.0, 50.0, tol=1e-10)
        p, a = copy.deepcopy(p0), copy.deepcopy(a0)
        p["runs"]["row19"]["p282_R1"] = _make_raw_bvp_toy("p282", 240, lam=lam_c * 0.9999)
        p["runs"]["row19"]["p282_R2"] = _make_raw_bvp_toy("p282", 320, lam=lam_c * 0.9999)
        a["runs"]["row19"]["p282"] = _make_raw_bvp_toy("p282", 280, lam=lam_c * 1.0001, cheb_M=68)
        r_strad = evaluate_m13_9(p, a, mode="calibration", expected_pin=SYNTH_PIN)
        check(
            "18_row19_10MeV_primary_vs_audit_straddle_p2",
            r_strad["rows"]["row19"]["priority"] == 2 and any("10MeV" in s for s in r_strad["rows"]["row19"]["p2_reasons"]),
        )

        # 19. Row 19 missing disclosure -> P1
        p, a = copy.deepcopy(p0), copy.deepcopy(a0)
        p["runs"]["row19"]["disclosures"]["linear_f_matter_repulsion_disclosed"] = False
        check("19_row19_missing_disclosure_p1", evaluate_m13_9(p, a, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row19"]["priority"] == 1)

        # 20. Row 19 clean Bullet-Cluster miss -> P4 (uses lighter toy m_pi inside fixture context)
        with _fixture_toy_spec_ctx(p282_m_pi=0.0005):
            p, a = copy.deepcopy(p0), copy.deepcopy(a0)
            p["runs"]["row19"]["p282_R1"] = _make_raw_bvp_toy("p282", 240, lam=650.0)
            p["runs"]["row19"]["p282_R2"] = _make_raw_bvp_toy("p282", 320, lam=650.0)
            a["runs"]["row19"]["p282"] = _make_raw_bvp_toy("p282", 280, lam=650.0, cheb_M=68)
            r = evaluate_m13_9(p, a, mode="calibration", expected_pin=SYNTH_PIN)
            check("20_row19_clean_bullet_miss_p4", r["rows"]["row19"]["priority"] == 4 and "p282_bullet_cluster_miss" in r["rows"]["row19"]["p4_reasons"])

        # 21. Row 28 wrong (old) beta_1-only q0 = -1 + 3*Om/(2-Om) rejected -> P1!
        p, a = copy.deepcopy(p0), copy.deepcopy(a0)
        om_t = float(_ACTIVE_SPEC["omega_m0"])
        p["runs"]["row28"]["beta1_only_crosscheck"]["q0"] = -1.0 + 3.0 * om_t / (2.0 - om_t)
        check("21_row28_old_wrong_beta1_q0_rejected_p1", evaluate_m13_9(p, a, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row28"]["priority"] == 1)

        # 22. Row 28 R1 Friedmann residual tamper (0.33488) caught -> P1!
        p, a = copy.deepcopy(p0), copy.deepcopy(a0)
        p["runs"]["row28"]["cosmo_R1"]["u_grid"][3] *= 1.5
        check("22_row28_r1_friedmann_residual_caught_p1", evaluate_m13_9(p, a, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row28"]["priority"] == 1)

        # 23. Row 28 central-u stencil replacement (forcing w = -1) caught -> P1!
        p, a = copy.deepcopy(p0), copy.deepcopy(a0)
        u_mid = list(p["runs"]["row28"]["cosmo_R2"]["u_grid"])
        p["runs"]["row28"]["cosmo_R2"]["u_grid_plus_dz"] = [v + 1e-12 for v in u_mid]
        p["runs"]["row28"]["cosmo_R2"]["u_grid_minus_dz"] = [v - 1e-12 for v in u_mid]
        check("23_row28_central_stencil_replacement_caught_p1", evaluate_m13_9(p, a, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row28"]["priority"] == 1)

        # 24. Row 28 R2 copied into R1 caught -> P1!
        p, a = copy.deepcopy(p0), copy.deepcopy(a0)
        p["runs"]["row28"]["cosmo_R1"] = copy.deepcopy(p["runs"]["row28"]["cosmo_R2"])
        check("24_row28_r2_copied_into_r1_p1", evaluate_m13_9(p, a, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row28"]["priority"] == 1)

        # 25. Row 28 off-shell detuned r = -0.2 fails sign test -> P1!
        p, a = copy.deepcopy(p0), copy.deepcopy(a0)
        p["runs"]["row28"]["mutation_detuned_r"] = -0.2
        check("25_row28_detuned_r_sign_test_fail_p1", evaluate_m13_9(p, a, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row28"]["priority"] == 1)

        # 26. Row 28 fixed-r missing-c^2 control tampered -> P1!
        p, a = copy.deepcopy(p0), copy.deepcopy(a0)
        p["runs"]["row28"]["mutation_missing_c2_z10"]["u_missing_c2"] = p["runs"]["row28"]["mutation_missing_c2_z10"]["u_exact"]
        check("26_row28_missing_c2_z10_control_fail_p1", evaluate_m13_9(p, a, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row28"]["priority"] == 1)

        # 27. Row 28 G_audit analytic u_prime tampered -> P2!
        p, a = copy.deepcopy(p0), copy.deepcopy(a0)
        a["runs"]["row28"]["u_prime_analytic"][0] *= 1.05
        check("27_row28_audit_analytic_u_prime_tamper_p2", evaluate_m13_9(p, a, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row28"]["priority"] == 2)

        # 28. Row 28 nonzero bare Lambda -> P1
        p, a = copy.deepcopy(p0), copy.deepcopy(a0)
        p["runs"]["row28"]["cosmo_R2"]["bare_beta_034"] = [1e-4, 0.0, 0.0]
        check("28_row28_nonzero_bare_lambda_p1", evaluate_m13_9(p, a, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row28"]["priority"] == 1)

        # 29. Row 28 P1 + P2 precedence -> P1
        p, a = copy.deepcopy(p0), copy.deepcopy(a0)
        p["runs"]["row28"]["cosmo_R2"]["u_grid"][0] *= 1.2
        a["runs"].pop("row28")
        check("29_row28_p1_plus_p2_routes_p1", evaluate_m13_9(p, a, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row28"]["priority"] == 1)

        # 30. Per-row summary tamper strictly scoped to row27 (siblings stay P3!)
        clean_sum = evaluate_m13_9(copy.deepcopy(p0), copy.deepcopy(a0), mode="calibration", expected_pin=SYNTH_PIN)
        t_sum = copy.deepcopy(clean_sum)
        t_sum["rows"]["row27"]["scalars"]["R2_gamma_minus_1"] *= (1.0 + 1e-8)
        r = evaluate_m13_9(copy.deepcopy(p0), copy.deepcopy(a0), mode="calibration", expected_pin=SYNTH_PIN, summary=t_sum)
        check("30_summary_tamper_1e-10_strictly_per_row", r["rows"]["row27"]["priority"] == 2 and all(r["rows"][k]["priority"] == 3 for k in ("row26", "row19", "row28")))

        # 31. Summary lean_ok / receipt_ok / p2_reasons tamper caught -> P2!
        s_lean = copy.deepcopy(clean_sum)
        s_lean["lean_ok"] = False
        s_p2 = copy.deepcopy(clean_sum)
        s_p2["rows"]["row26"]["p2_reasons"] = ["spurious_reason"]
        r_sl = evaluate_m13_9(copy.deepcopy(p0), copy.deepcopy(a0), mode="calibration", expected_pin=SYNTH_PIN, summary=s_lean)
        r_sp = evaluate_m13_9(copy.deepcopy(p0), copy.deepcopy(a0), mode="calibration", expected_pin=SYNTH_PIN, summary=s_p2)
        check("31_summary_lean_ok_and_p2_reasons_tamper_caught", r_sl["rows"]["row26"]["priority"] == 2 and r_sp["rows"]["row26"]["priority"] == 2 and r_sp["rows"]["row27"]["priority"] == 3)

        # 32. Valid pre-armed partial interruption at Row 19 keeps completed Rows 26 & 27 scored P3!
        p, a = copy.deepcopy(p0), copy.deepcopy(a0)
        p["metadata"]["complete"] = False
        p["metadata"]["finish_utc"] = None
        p["runs"]["row19"] = {"attempt_id": _synth_uuid(55), "launch_utc": "2026-12-28T00:05:05.000000Z", "finish_utc": None, "complete": False, "incomplete": True}
        p["runs"].pop("row28")
        r_part = evaluate_m13_9(p, a, mode="calibration", expected_pin=SYNTH_PIN)
        check(
            "32_partial_interruption_keeps_completed_rows_p3",
            r_part["rows"]["row26"]["priority"] == 3
            and r_part["rows"]["row27"]["priority"] == 3
            and r_part["rows"]["row19"]["priority"] == 1
            and r_part["rows"]["row28"]["priority"] == 1,
        )

        # 33. Missing or calibration audit_config rejected in registered mode -> P2!
        p_reg, a_reg = copy.deepcopy(p0), copy.deepcopy(a0)
        a_reg["metadata"].pop("audit_config")
        r_ac = evaluate_m13_9(copy.deepcopy(p0), a_reg, mode="calibration", expected_pin=SYNTH_PIN)
        check("33_missing_audit_config_rejected_p2", all(r_ac["rows"][k]["priority"] == 2 for k in ALL_ROWS))

        # 34. Four-row independent verdict isolation (P1, P2, P4, P3)
        with _fixture_toy_spec_ctx(p282_m_pi=0.0005):
            p, a = copy.deepcopy(p0), copy.deepcopy(a0)
            p["runs"]["row26"]["gem_R2"]["vx"][0] = float("nan")
            a["runs"].pop("row27")
            p["runs"]["row19"]["p282_R1"] = _make_raw_bvp_toy("p282", 240, lam=650.0)
            p["runs"]["row19"]["p282_R2"] = _make_raw_bvp_toy("p282", 320, lam=650.0)
            a["runs"]["row19"]["p282"] = _make_raw_bvp_toy("p282", 280, lam=650.0, cheb_M=68)
            r = evaluate_m13_9(p, a, mode="calibration", expected_pin=SYNTH_PIN)
            check("34_four_row_independent_isolation", r["rows"]["row26"]["priority"] == 1 and r["rows"]["row27"]["priority"] == 2 and r["rows"]["row19"]["priority"] == 4 and r["rows"]["row28"]["priority"] == 3)

        # 35. Missing primary row sets affected row gates False
        p, a = copy.deepcopy(p0), copy.deepcopy(a0)
        p["runs"].pop("row27")
        r = evaluate_m13_9(p, a, mode="calibration", expected_pin=SYNTH_PIN)
        check("35_missing_primary_sets_gates_false", r["rows"]["row27"]["priority"] == 1 and r["rows"]["row27"]["gates"]["primary"] is False and r["rows"]["row27"]["gates"]["physical"] is False and r["rows"]["row26"]["priority"] == 3)

        # 36. Per-predicate opposite-side straddle on Row 28 -> P2
        p, a = copy.deepcopy(p0), copy.deepcopy(a0)
        with _fixture_toy_spec_ctx(chi_conf=1.0e-4):
            ca_strad, _, _, _ = _make_toy_cosmo(analytic_audit=True)
        a["runs"]["row28"] = _wrap_run(ca_strad, 23)
        r_36 = evaluate_m13_9(p, a, mode="calibration", expected_pin=SYNTH_PIN)
        check("36_per_predicate_opposite_side_p2", r_36["rows"]["row28"]["priority"] == 2 and any("opposite_side" in s for s in r_36["rows"]["row28"]["p2_reasons"]))

        # 37. Strict RFC-8259 duplicate key & NaN rejection
        dup_ok = nan_ok = False
        try:
            strict_json_loads('{"a": 1, "a": 2}')
        except ValueError:
            dup_ok = True
        try:
            strict_json_loads('{"a": NaN}')
        except ValueError:
            nan_ok = True
        check("37_rfc8259_dup_key_and_nan_rejected", dup_ok and nan_ok)

        # 38. Overflow-safe to_exact_int & is_finite_num on 10**310
        huge = 10**310
        check("38_overflow_safe_1e310_int", to_exact_int(huge) is None and to_exact_int(-huge) is None and is_finite_num(huge) is False and to_exact_int(42) == 42 and to_exact_int(True) is None)

        # 39. Hostile zero-denominator / constant-abscissa safety (zero crashes/NaNs!)
        p, a = copy.deepcopy(p0), copy.deepcopy(a0)
        p["runs"]["row26"]["CR_plus_conformal"] = 0.0
        p["runs"]["row26"]["static_r"] = [10.0, 10.0, 10.0, 10.0]
        p["runs"]["row27"]["optics_R2"]["b_imp"] = 0.0
        p["runs"]["row19"]["p282_R2"]["F"] = [0.0] * len(p["runs"]["row19"]["p282_R2"]["F"])
        p["runs"]["row28"]["cosmo_R2"]["u_grid"] = [1.0] * 6
        r_hostile = evaluate_m13_9(p, a, mode="calibration", expected_pin=SYNTH_PIN)
        check("39_hostile_zero_denom_no_crash_or_nan", all(r_hostile["rows"][k]["priority"] == 1 for k in ALL_ROWS) and len(strict_json_dumps(r_hostile)) > 50)

        # 40. Pre-merge launch_utc violation -> P1
        r = evaluate_m13_9(copy.deepcopy(p0), copy.deepcopy(a0), mode="calibration", expected_pin=SYNTH_PIN, prereg_merge_utc="2026-12-28T01:00:00Z")
        check("40_first_attempt_premerge_launch_p1", all(r["rows"][k]["priority"] == 1 for k in ALL_ROWS))

        # 41. UUID attempt_id enforced
        p, a = copy.deepcopy(p0), copy.deepcopy(a0)
        p["runs"]["row26"]["attempt_id"] = "not-a-uuid"
        a["runs"]["row27"]["attempt_id"] = "not-a-uuid"
        r = evaluate_m13_9(p, a, mode="calibration", expected_pin=SYNTH_PIN)
        check("41_uuid_attempt_id_enforced", r["rows"]["row26"]["priority"] == 1 and r["rows"]["row27"]["priority"] == 2 and r["rows"]["row28"]["priority"] == 3)

        # 42. Metadata-only aborted_attempts allowlist
        p_ok, a = copy.deepcopy(p0), copy.deepcopy(a0)
        p_ok["aborted_attempts"]["row26"] = [{
            "attempt_id": _synth_uuid(90),
            "launch_utc": "2026-12-28T00:04:00.000000Z",
            "aborted_utc": "2026-12-28T00:04:15.000000Z",
            "complete": False,
            "incomplete": True,
            "hardware_interruption_recovery": True,
            "recovery_reason": "power_loss",
        }]
        p_bad = copy.deepcopy(p_ok)
        p_bad["aborted_attempts"]["row26"][0]["gem_R1"] = {"vx": [1.0]}
        check(
            "42_aborted_attempts_metadata_allowlist",
            evaluate_m13_9(p_ok, a, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row26"]["priority"] == 3
            and evaluate_m13_9(p_bad, a, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row26"]["priority"] == 1,
        )

        # 43. Chronological supplemental_repeats
        p_ok, a = copy.deepcopy(p0), copy.deepcopy(a0)
        p_ok["supplemental_repeats"]["row28"] = [{"attempt_id": _synth_uuid(91), "launch_utc": "2026-12-28T00:06:00.000000Z"}]
        p_bad = copy.deepcopy(p0)
        p_bad["supplemental_repeats"]["row28"] = [{"attempt_id": _synth_uuid(92), "launch_utc": "2026-12-28T00:04:00.000000Z"}]
        check(
            "43_supplemental_repeats_chronological",
            evaluate_m13_9(p_ok, a, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row28"]["priority"] == 3
            and evaluate_m13_9(p_bad, a, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row28"]["priority"] == 1,
        )

        # 44. Lean 4 receipt verification
        p_ax, a = copy.deepcopy(p0), copy.deepcopy(a0)
        p_ax["lean_receipt"]["theorem_axioms"][REQUIRED_LEAN_THEOREMS[0]] = ["propext", "myCustomAxiom"]
        p_nl = copy.deepcopy(p0)
        p_nl["lean_receipt"]["verified_live"] = False
        check(
            "44_lean_receipt_custom_axiom_and_live_flag",
            evaluate_m13_9(p_ax, a, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row26"]["priority"] == 2
            and evaluate_m13_9(p_nl, a, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row26"]["priority"] == 2,
        )

        # 45-50. End-to-end CLI tests: gz receipt, substitution bypass, literal `null` summary,
        # P1-first over malformed g_audit & malformed receipt, archive_binding tamper, corrupt gz!
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            p_raw = strict_json_dumps(p0).encode("utf-8")
            a_raw = strict_json_dumps(a0).encode("utf-8")
            p_gz = gzip.compress(p_raw)
            a_gz = gzip.compress(a_raw)
            p_path = tdp / "m13_9_primary_raw.json.gz"
            a_path = tdp / "m13_9_g_audit_raw.json.gz"
            p_path.write_bytes(p_gz)
            a_path.write_bytes(a_gz)
            rec_obj = {
                "v021_commit": V021_COMMIT,
                "solver_pin": SYNTH_PIN,
                "archive_commit": SYNTH_ARCHIVE,
                "files": {
                    "m13_9_primary_raw.json.gz": {"sha256": hashlib.sha256(p_gz).hexdigest(), "decompressed_sha256": hashlib.sha256(p_raw).hexdigest()},
                    "m13_9_g_audit_raw.json.gz": {"sha256": hashlib.sha256(a_gz).hexdigest(), "decompressed_sha256": hashlib.sha256(a_raw).hexdigest()},
                },
            }
            rec_path = tdp / "receipt.json"
            rec_path.write_text(strict_json_dumps(rec_obj), encoding="utf-8")
            sum_path = tdp / "summary.json"

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc_w = main(["--data-dir", str(tdp), "--receipt-json", str(rec_path), "--expected-pin", SYNTH_PIN, "--mode", "calibration", "--write-summary", str(sum_path), "--json"])
            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc_r = main(["--data-dir", str(tdp), "--receipt-json", str(rec_path), "--expected-pin", SYNTH_PIN, "--summary-json", str(sum_path), "--mode", "calibration", "--json"])
            rep_r = strict_json_loads(buf2.getvalue())
            check("45_cli_gz_receipt_and_summary_clean_p3", rc_w == 0 and rc_r == 0 and rep_r["receipt_ok"] is True and all(rep_r["rows"][k]["priority"] == 3 for k in ALL_ROWS))

            # 46. Literal `null` summary rejected -> P2 (never scores 3333!)
            null_sum = tdp / "null_summary.json"
            null_sum.write_text("null\n", encoding="utf-8")
            buf_n = io.StringIO()
            with redirect_stdout(buf_n):
                main(["--data-dir", str(tdp), "--receipt-json", str(rec_path), "--expected-pin", SYNTH_PIN, "--summary-json", str(null_sum), "--mode", "calibration", "--json"])
            rep_n = strict_json_loads(buf_n.getvalue())
            check("46_cli_literal_null_summary_rejected_p2", all(rep_n["rows"][k]["priority"] == 2 for k in ALL_ROWS))

            # 47. P1-first per-row precedence over malformed g_audit AND malformed receipt!
            p_miss19 = copy.deepcopy(p0)
            p_miss19["runs"].pop("row19")
            p_miss19_path = tdp / "p_miss19.json"
            p_miss19_path.write_text(strict_json_dumps(p_miss19), encoding="utf-8")
            bad_aud_path = tdp / "bad_audit.json"
            bad_aud_path.write_text("{corrupt_audit", encoding="utf-8")
            bad_rec_path = tdp / "bad_receipt.json"
            bad_rec_path.write_text("{corrupt_receipt", encoding="utf-8")
            buf_p1 = io.StringIO()
            with redirect_stdout(buf_p1):
                main(["--primary-json", str(p_miss19_path), "--g-audit-json", str(bad_aud_path), "--receipt-json", str(bad_rec_path), "--expected-pin", SYNTH_PIN, "--mode", "calibration", "--json"])
            rep_p1 = strict_json_loads(buf_p1.getvalue())
            check(
                "47_p1_first_over_malformed_audit_and_receipt",
                rep_p1["rows"]["row19"]["priority"] == 1
                and rep_p1["rows"]["row26"]["priority"] == 2
                and rep_p1["rows"]["row27"]["priority"] == 2
                and rep_p1["rows"]["row28"]["priority"] == 2,
            )

            # 48. --primary-json substitution bypass caught -> P2
            evil_p = copy.deepcopy(p0)
            evil_p["runs"]["row26"]["lorentz_H6_det_unit"] = -65.0
            evil_path = tdp / "evil_primary.json"
            evil_path.write_text(strict_json_dumps(evil_p), encoding="utf-8")
            buf3 = io.StringIO()
            with redirect_stdout(buf3):
                main(["--data-dir", str(tdp), "--primary-json", str(evil_path), "--receipt-json", str(rec_path), "--expected-pin", SYNTH_PIN, "--summary-json", str(sum_path), "--mode", "calibration", "--json"])
            rep_sub = strict_json_loads(buf3.getvalue())
            check("48_primary_substitution_bypass_caught_p2", rep_sub["receipt_ok"] is False and all(rep_sub["rows"][k]["priority"] == 2 for k in ALL_ROWS))

            # 49. Omitting --receipt-json or --summary-json without --write-summary -> P2 + archive_binding tamper -> P2
            buf4 = io.StringIO()
            with redirect_stdout(buf4):
                main(["--data-dir", str(tdp), "--expected-pin", SYNTH_PIN, "--summary-json", str(sum_path), "--mode", "calibration", "--json"])
            rep_nr = strict_json_loads(buf4.getvalue())
            bad_sum = strict_json_loads(sum_path.read_text(encoding="utf-8"))
            bad_sum["archive_binding"]["archive_commit"] = "3" * 40
            bad_sum_path = tdp / "bad_summary.json"
            bad_sum_path.write_text(strict_json_dumps(bad_sum), encoding="utf-8")
            buf6 = io.StringIO()
            with redirect_stdout(buf6):
                main(["--data-dir", str(tdp), "--receipt-json", str(rec_path), "--expected-pin", SYNTH_PIN, "--summary-json", str(bad_sum_path), "--mode", "calibration", "--json"])
            rep_ab = strict_json_loads(buf6.getvalue())
            check("49_omitting_receipt_and_archive_binding_tamper_p2", all(rep_nr["rows"][k]["priority"] == 2 for k in ALL_ROWS) and all(rep_ab["rows"][k]["priority"] == 2 for k in ALL_ROWS))

            # 50. Corrupt gzip/zlib & malformed primary JSON handled cleanly (non-zero exit, valid JSON)
            bad_gz = tdp / "corrupt.json.gz"
            bad_gz.write_bytes(b"\x1f\x8b\x08\x00corrupt_zlib_stream")
            buf8 = io.StringIO()
            with redirect_stdout(buf8):
                rc_gz = main(["--primary-json", str(bad_gz), "--g-audit-json", str(a_path), "--receipt-json", str(rec_path), "--expected-pin", SYNTH_PIN, "--mode", "calibration", "--write-summary", str(tdp / "unused.json")])
            bad_js = tdp / "malformed.json"
            bad_js.write_text("{bad_json", encoding="utf-8")
            buf9 = io.StringIO()
            with redirect_stdout(buf9):
                rc_mj = main(["--primary-json", str(bad_js), "--g-audit-json", str(a_path), "--receipt-json", str(rec_path), "--expected-pin", SYNTH_PIN, "--mode", "calibration", "--write-summary", str(tdp / "unused2.json")])
            check("50_corrupt_gzip_and_malformed_primary_clean_exit", rc_gz != 0 and rc_mj != 0 and strict_json_loads(buf8.getvalue())["verdict"] == VERDICT_P1 and strict_json_loads(buf9.getvalue())["verdict"] == VERDICT_P1)

        # 51. Row 27 unmixed chi = 0.0 on R1/R2/audit rejected -> P1! (entry_1438 #2)
        p, a = copy.deepcopy(p0), copy.deepcopy(a0)
        p["runs"]["row27"]["optics_R1"] = _make_optics_rec(0.0, n_pts=OPTICS_N_R1, rtol=rt1_c, atol=at1_c)
        p["runs"]["row27"]["optics_R2"] = _make_optics_rec(0.0, n_pts=OPTICS_N_R2, rtol=rt2_c, atol=at2_c)
        a["runs"]["row27"] = _wrap_run(_make_optics_rec(0.0, n_pts=61, solver_method="gauss_legendre", gl_order=gl_cal), 21)
        r51 = evaluate_m13_9(p, a, mode="calibration", expected_pin=SYNTH_PIN)
        check("51_row27_unmixed_chi_zero_rejected_p1", r51["rows"]["row27"]["priority"] == 1 and all(r51["rows"][k]["priority"] == 3 for k in ("row26", "row19", "row28")))

        # 52. Row 27 wrong nominal chi = 9e-6 (spec 5e-6) on R1/R2/audit rejected -> P1! (entry_1438 #2)
        p, a = copy.deepcopy(p0), copy.deepcopy(a0)
        p["runs"]["row27"]["optics_R1"] = _make_optics_rec(9.0e-6, n_pts=OPTICS_N_R1, rtol=rt1_c, atol=at1_c)
        p["runs"]["row27"]["optics_R2"] = _make_optics_rec(9.0e-6, n_pts=OPTICS_N_R2, rtol=rt2_c, atol=at2_c)
        a["runs"]["row27"] = _wrap_run(_make_optics_rec(9.0e-6, n_pts=61, solver_method="gauss_legendre", gl_order=gl_cal), 21)
        r52 = evaluate_m13_9(p, a, mode="calibration", expected_pin=SYNTH_PIN)
        check("52_row27_wrong_nominal_chi_9e-6_rejected_p1", r52["rows"]["row27"]["priority"] == 1 and all(r52["rows"][k]["priority"] == 3 for k in ("row26", "row19", "row28")))

        # 53. Row 27 audit-only chi mismatch (primary at spec 5e-6, audit at 9e-6) -> P2 scoped! (entry_1438 #2)
        p, a = copy.deepcopy(p0), copy.deepcopy(a0)
        a["runs"]["row27"] = _wrap_run(_make_optics_rec(9.0e-6, n_pts=61, solver_method="gauss_legendre", gl_order=gl_cal), 21)
        r53 = evaluate_m13_9(p, a, mode="calibration", expected_pin=SYNTH_PIN)
        check("53_row27_audit_only_chi_mismatch_p2", r53["rows"]["row27"]["priority"] == 2 and all(r53["rows"][k]["priority"] == 3 for k in ("row26", "row19", "row28")))

        # 54. Row 19 signed derivative flip attack (p272_R1.up -> 2*u/r - up) caught -> P1! (entry_1440)
        p, a = copy.deepcopy(p0), copy.deepcopy(a0)
        rec_bvp = p["runs"]["row19"]["p272_R1"]
        r_arr = np.asarray(rec_bvp["r"], dtype=np.float64)
        u_arr = np.asarray(rec_bvp["u"], dtype=np.float64)
        up_arr = np.asarray(rec_bvp["up"], dtype=np.float64)
        rec_bvp["up"] = (2.0 * u_arr / r_arr - up_arr).tolist()
        r54 = evaluate_m13_9(p, a, mode="calibration", expected_pin=SYNTH_PIN)
        check("54_row19_signed_up_flip_2u_over_r_minus_up_caught_p1", r54["rows"]["row19"]["priority"] == 1 and all(r54["rows"][k]["priority"] == 3 for k in ("row26", "row27", "row28")))

        # 55. Row 28 single R1 c_GW_over_c = 0 AND beta1 c0 = 0 alongside c0^2 > 1 both rejected -> P1! (entry_1440)
        p_gw, a_gw = copy.deepcopy(p0), copy.deepcopy(a0)
        p_gw["runs"]["row28"]["cosmo_R1"]["c_GW_over_c"] = 0.0
        p_c0, a_c0 = copy.deepcopy(p0), copy.deepcopy(a0)
        p_c0["runs"]["row28"]["beta1_only_crosscheck"]["c0"] = 0.0
        r55a = evaluate_m13_9(p_gw, a_gw, mode="calibration", expected_pin=SYNTH_PIN)
        r55b = evaluate_m13_9(p_c0, a_c0, mode="calibration", expected_pin=SYNTH_PIN)
        check("55_row28_r1_c_gw_zero_and_c0_zero_rejected_p1", r55a["rows"]["row28"]["priority"] == 1 and r55b["rows"]["row28"]["priority"] == 1)

        # 56. Metadata-only relabel to registered on unchanged calibration payload rejected across ALL 4 rows! (entry_1440)
        p_rel, a_rel = copy.deepcopy(p0), copy.deepcopy(a0)
        p_rel["metadata"]["mode"] = "registered"
        p_rel["metadata"]["rungs"] = copy.deepcopy(_ACTIVE_SPEC["mode_rungs"]["registered"])
        a_rel["metadata"]["mode"] = "registered"
        a_rel["metadata"]["audit_config"] = copy.deepcopy(_ACTIVE_SPEC["mode_audit_config"]["registered"])
        r56 = evaluate_m13_9(p_rel, a_rel, mode="registered", expected_pin=SYNTH_PIN)
        check("56_metadata_only_relabel_to_registered_rejected_all_rows", all(r56["rows"][k]["priority"] == 1 for k in ALL_ROWS))

        # 57. Row 26/27 per-run audit rk4_n_steps / gl_order mismatch -> P2 scoped! (entry_1440)
        p_m1, a_m1 = copy.deepcopy(p0), copy.deepcopy(a0)
        a_m1["runs"]["row26"]["gem_trace"]["rk4_n_steps"] = 40000
        p_m2, a_m2 = copy.deepcopy(p0), copy.deepcopy(a0)
        a_m2["runs"]["row27"]["gl_order"] = 64
        r57a = evaluate_m13_9(p_m1, a_m1, mode="calibration", expected_pin=SYNTH_PIN)
        r57b = evaluate_m13_9(p_m2, a_m2, mode="calibration", expected_pin=SYNTH_PIN)
        check(
            "57_row26_27_audit_only_method_order_mismatch_p2",
            r57a["rows"]["row26"]["priority"] == 2
            and r57a["rows"]["row27"]["priority"] == 3
            and r57b["rows"]["row27"]["priority"] == 2
            and r57b["rows"]["row26"]["priority"] == 3,
        )

    dt = time.perf_counter() - t0
    print(f"\nM13.9 Fixtures: {passed}/{total} PASS ({dt:.3f} s)")
    return 0 if passed == total else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="M13.9 Hardened Standalone Raw-Series Replay Verifier")
    ap.add_argument("--run-fixtures", "--self-test", dest="run_fixtures", action="store_true", help="Run 100% synthetic/disjoint mutation fixture suite")
    ap.add_argument("--data-dir", type=Path, help="Archive directory containing m13_9_primary_raw.json[.gz] and m13_9_g_audit_raw.json[.gz]")
    ap.add_argument("--primary-json", type=Path, help="Primary solver raw JSON(.gz) bound directly to receipt slot")
    ap.add_argument("--g-audit-json", "--audit-json", dest="g_audit_json", type=Path, help="Independent G_audit raw JSON(.gz) bound directly to receipt slot")
    ap.add_argument("--receipt-json", type=Path, help="Required SHA-256 receipt JSON verifying decompressed bytes, archive_commit & solver_pin")
    ap.add_argument("--summary-json", type=Path, help="Required summary JSON to cross-check (required unless --write-summary is given)")
    ap.add_argument("--expected-pin", type=str, help="Mandatory 40-hex solver_pin SHA anchored to openwave-m13-9-pin-v3")
    ap.add_argument("--mode", choices=("registered", "calibration"), default="registered", help="Verification rung mode")
    ap.add_argument("--prereg-merge-utc", type=str, default=None, help="Optional ISO-8601 UTC pre-registration merge floor")
    ap.add_argument("--write-summary", type=Path, default=None, help="Write recomputed summary JSON")
    ap.add_argument("--json", action="store_true", help="Emit strict RFC-8259 JSON report")
    args = ap.parse_args(argv)

    if args.run_fixtures:
        return run_fixtures()
    if args.data_dir is None and args.primary_json is None:
        ap.error("Specify --data-dir or --primary-json (or --run-fixtures)")
    if not args.expected_pin:
        ap.error("--expected-pin <40-hex> is mandatory when replaying artifacts")

    prim_path = args.primary_json if args.primary_json is not None else resolve_archive_file(args.data_dir, "m13_9_primary_raw")
    aud_path = args.g_audit_json if args.g_audit_json is not None else (resolve_archive_file(args.data_dir, "m13_9_g_audit_raw") if args.data_dir is not None else None)

    def _try_load(p: Path) -> tuple[bool, Any, tuple[str, str] | None, str | None]:
        try:
            obj, raw_b, dec_b = read_json_single_pass(p)
            return True, obj, (hashlib.sha256(raw_b).hexdigest(), hashlib.sha256(dec_b).hexdigest()), None
        except (OSError, UnicodeDecodeError, ValueError, json.JSONDecodeError, gzip.BadGzipFile, zlib.error, EOFError) as exc:
            return False, None, None, str(exc)

    # Primary failure cannot evaluate primary -> emit P1 diagnostic and exit 1
    ok_p, primary, prim_hashes, p_err = _try_load(prim_path)
    if not ok_p:
        print(strict_json_dumps({"task": "M13.9", "error_source": "primary", "verdict": VERDICT_P1, "error": p_err}))
        return 1

    # On g_audit / receipt / summary load errors, NEVER early-return before evaluating primary (P1-first!)
    audit: Any = None
    aud_hashes: tuple[str, str] | None = None
    audit_load_error: str | None = None
    if aud_path is not None:
        if aud_path.is_file():
            ok_a, audit, aud_hashes, a_err = _try_load(aud_path)
            if not ok_a:
                audit_load_error = a_err
        else:
            audit_load_error = f"missing_file:{aud_path.name}"

    receipt_ok = False
    receipt_errors: list[str] = []
    verified_archive_commit: str | None = None
    if args.receipt_json is None:
        receipt_errors = ["missing_required_receipt_json"]
    else:
        ok_rc, receipt_obj, _, rc_err = _try_load(args.receipt_json)
        if not ok_rc:
            receipt_errors = [f"receipt_load_error:{rc_err}"]
        else:
            receipt_ok, receipt_errors, verified_archive_commit = verify_receipt_single_read(
                receipt_obj,
                expected_pin=args.expected_pin,
                primary_slot_name=prim_path.name,
                audit_slot_name=aud_path.name if aud_path is not None else "m13_9_g_audit_raw.json",
                primary_hashes=prim_hashes,
                audit_hashes=aud_hashes,
            )

    summary_obj: Any = _MISSING_SUMMARY
    summary_load_error: str | None = None
    if args.summary_json is not None:
        ok_s, s_val, _, s_err = _try_load(args.summary_json)
        if not ok_s:
            summary_load_error = s_err
        else:
            summary_obj = s_val

    archive_binding = {
        "solver_pin": args.expected_pin,
        "archive_commit": verified_archive_commit,
        "primary_decompressed_sha256": prim_hashes[1] if prim_hashes is not None else None,
        "g_audit_decompressed_sha256": aud_hashes[1] if aud_hashes is not None else None,
    }
    res = evaluate_m13_9(
        primary,
        audit,
        mode=args.mode,
        expected_pin=args.expected_pin,
        archive_binding=archive_binding,
        receipt_ok=receipt_ok,
        receipt_errors=receipt_errors,
        audit_load_error=audit_load_error,
        summary=summary_obj,
        summary_load_error=summary_load_error,
        summary_required=(args.write_summary is None and args.summary_json is None),
        prereg_merge_utc=args.prereg_merge_utc,
    )
    if args.write_summary is not None:
        args.write_summary.parent.mkdir(parents=True, exist_ok=True)
        args.write_summary.write_text(strict_json_dumps(res) + "\n", encoding="utf-8")
    if args.json:
        print(strict_json_dumps(res))
    else:
        for rk in ALL_ROWS:
            rv = res["rows"][rk]
            print(f"{rk}: P{rv['priority']} {rv['verdict']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
