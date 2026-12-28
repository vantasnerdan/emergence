#!/usr/bin/env python3
"""
M13.11 Hardened Standalone Raw-Series Replay & Exposing Mutation Suite (v2)
(Rows 11, 9, 10 on pinned v0.2.1 @ 5f409928: P281 B2, P283, P278).

Hardened gold-standard verifier:
- Stdlib + NumPy ONLY (zero SciPy dependency); single-thread BLAS pinned before NumPy import.
- Strict RFC-8259 JSON parser rejecting NaN/Infinity AND duplicate keys via object_pairs_hook;
  clean error reporting on malformed JSON, bad gzip, zlib/EOF/OSError (zero raw tracebacks).
- Overflow-safe to_exact_int (abs <= 10**18) and finite-safe numeric/division/exp/SVD guards
  (zero ZeroDivisionError, OverflowError, or NaN in strict_json_dumps).
- Exact primary `rungs` AND `audit_config` binding, plus per-run integration metadata binding
  across ALL 3 rows (catching metadata-header-only relabeling to registered; making no claim
  of cryptographically authenticating fabricated archives).
- Full raw-field verification on Row 9 (y domain, N, mu, m1_eV, unit norms, BOTH R1 & R2 ODE
  residuals, AND raw overlap ratio ov(s_nu3)/ov(0) == m3/m_tau), Row 10 (BOTH R1 & R2 prob
  conservation/exact-propagator checks, endpoints, explicit audit U_pmns & NuFIT 5.3 binding),
  and Row 11 (T_star vs T_star_analytic agreement, per-run grid/theta_lmax binding).
- Literal `null` / missing / tampered summary rejection (`lean_ok`, `receipt_ok`, `p2_reasons`,
  `archive_binding`, flags, gates, 1e-10 relative scalars), P1-first per-row routing even on
  malformed `g_audit`/receipt/summary loads, and valid pre-armed partial-interruption scoping.
- Single-read decompressed-byte SHA-256 receipt binding directly to parsed payloads, separating
  `archive_commit` from mandatory `--expected-pin <40-hex>` anchored to `openwave-m13-11-pin-v2`.
- 100% purely synthetic / disjoint `--run-fixtures` suite (`46/46` targeted fixtures; toy spec
  confined strictly to `_fixture_toy_spec_ctx()`, ZERO real registered solves).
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

SCHEMA_VERSION = "m13_11_v3"
VERDICT_P1 = "INCONCLUSIVE — NUMERICS"
VERDICT_P2 = "AUDIT CONFLICT — UNRESOLVED"
VERDICT_P3 = "PASSES ON P281/P283/P278 BENCHMARK (DISCRETE/COMPATIBILITY SCOPE LABELED)"
VERDICT_P4 = "HONEST NEGATIVE / GATE MISS"

V021_COMMIT = "5f409928a37a2bb99b100a798d293ae198895e66"
ALL_ROWS = ("row11", "row9", "row10")
ROW_NUM = {"row11": 11, "row9": 9, "row10": 10}

PMNS_CONV = 2.53386538
DM21_SQ_REF = 7.42e-5
DM31_SQ_REF = 2.515e-3
M_TAU_EV = 1.77686e9
M_E_OVER_M_TAU_PDG = 0.51099895 / 1776.86
M_MU_OVER_M_TAU_PDG = 105.6583755 / 1776.86
M1_EV_REF = 0.001
MU_NU_REF = 2.0
NU_Y_HALF = 14.0
M_MU_OVER_M_E_PDG = 206.76828
EXPECTED_TAU_RE = [0.0, 0.15, 0.25, 0.35]
OSC_N_PTS = 201
LE_ATM_REF = math.pi / (PMNS_CONV * DM31_SQ_REF)
LE_SOL_REF = math.pi / (PMNS_CONV * DM21_SQ_REF)

MODE_NG_RUNGS = {
    "calibration": (24, 40),
    "registered": (32, 48, 64),
}

MODE_RUNGS: dict[str, dict[str, Any]] = {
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

MODE_AUDIT_CONFIG: dict[str, dict[str, Any]] = {
    "calibration": {"theta_lmax": 14, "gh_order": 64, "cn_nsub": 128},
    "registered": {"theta_lmax": 18, "gh_order": 80, "cn_nsub": 256},
}

REQUIRED_LEAN_THEOREMS = (
    "Emergence.ZeroFitPredictions.t2_z2_even_generation_counts",
    "Emergence.FlavorAlignmentAndCurrents.jarlskog_diagonal_phase_cancellation",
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

_ACTIVE_SPEC: dict[str, Any] = {
    "mode_rungs": MODE_RUNGS,
    "mode_audit_config": MODE_AUDIT_CONFIG,
    "osc_n_pts": OSC_N_PTS,
    "m1_eV": M1_EV_REF,
}


@contextmanager
def _fixture_toy_spec_ctx(
    *,
    nu_n_pair: tuple[int, int] = (1201, 2401),
    osc_n_pts: int = 61,
    m1_eV: float = M1_EV_REF,
) -> Iterator[None]:
    """Confine toy fixture parameters strictly to run_fixtures(); NEVER active in production."""
    saved = copy.deepcopy(_ACTIVE_SPEC)
    toy_rungs = copy.deepcopy(MODE_RUNGS)
    toy_rungs["calibration"]["nu_N"] = [nu_n_pair[0], nu_n_pair[1]]
    _ACTIVE_SPEC["mode_rungs"] = toy_rungs
    _ACTIVE_SPEC["osc_n_pts"] = int(osc_n_pts)
    _ACTIVE_SPEC["m1_eV"] = float(m1_eV)
    try:
        yield
    finally:
        _ACTIVE_SPEC.clear()
        _ACTIVE_SPEC.update(saved)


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


def as_complex_matrix(obj: Any, shape: tuple[int, int]) -> np.ndarray | None:
    if not isinstance(obj, dict):
        return None
    re_raw, im_raw = obj.get("re"), obj.get("im")
    rows, cols = shape
    for mat in (re_raw, im_raw):
        if not (isinstance(mat, list) and len(mat) == rows):
            return None
        for row in mat:
            if not (isinstance(row, list) and len(row) == cols and all(is_finite_num(v) for v in row)):
                return None
    M = np.asarray(re_raw, dtype=np.float64) + 1j * np.asarray(im_raw, dtype=np.float64)
    return M if bool(np.all(np.isfinite(M.real)) and np.all(np.isfinite(M.imag))) else None


def mat_to_dict(M: np.ndarray) -> dict[str, list[list[float]]]:
    return {"re": M.real.tolist(), "im": M.imag.tolist()}


def _make_nufit_U_ref() -> tuple[np.ndarray, float]:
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


def _rungs_match(actual: Any, expected: dict[str, Any]) -> bool:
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
        else:
            if to_exact_int(act_v) != to_exact_int(exp_v):
                return False
    return True


def validate_doc_provenance(
    doc: Any,
    expected_role: str,
    expected_mode: str,
    prereg_merge_utc: str | None = None,
) -> tuple[list[str], dict[str, list[str]]]:
    shared_errs: list[str] = []
    per_row_errs: dict[str, list[str]] = {rk: [] for rk in ALL_ROWS}

    if not isinstance(doc, dict):
        return [f"{expected_role}_not_dict"], per_row_errs
    if doc.get("schema_version") != SCHEMA_VERSION:
        shared_errs.append(f"{expected_role}_schema_version_mismatch")

    meta = doc.get("metadata")
    if not isinstance(meta, dict):
        return shared_errs + [f"{expected_role}_missing_metadata"], per_row_errs
    if meta.get("task") != "M13.11":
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
        if not _rungs_match(meta.get("rungs"), _ACTIVE_SPEC["mode_rungs"][expected_mode]):
            shared_errs.append(f"{expected_role}_rungs_mismatch_{expected_mode}")
    elif expected_role == "g_audit":
        if not _rungs_match(meta.get("audit_config"), _ACTIVE_SPEC["mode_audit_config"][expected_mode]):
            shared_errs.append(f"{expected_role}_audit_config_mismatch_{expected_mode}")

    runs = doc.get("runs")
    scored_dts: dict[str, datetime] = {}
    has_incomplete_or_missing_row = False
    if not isinstance(runs, dict):
        shared_errs.append(f"{expected_role}_missing_runs_map")
    else:
        for rk in ALL_ROWS:
            rec = runs.get(rk)
            if not isinstance(rec, dict):
                has_incomplete_or_missing_row = True
                per_row_errs[rk].append(f"{expected_role}_missing_run:{rk}")
                continue
            if not is_valid_uuid(rec.get("attempt_id")):
                per_row_errs[rk].append(f"{expected_role}_invalid_uuid:{rk}")
            if rec.get("complete") is not True or rec.get("incomplete") is not False:
                has_incomplete_or_missing_row = True
                per_row_errs[rk].append(f"{expected_role}_incomplete_run:{rk}")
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

    meta_complete = meta.get("complete")
    meta_finish_raw = meta.get("finish_utc")
    if meta_complete is True:
        t_finish = parse_utc_iso8601(meta_finish_raw)
        if t_finish is None:
            shared_errs.append(f"{expected_role}_invalid_finish_utc")
        elif t_launch is not None and t_launch > t_finish:
            shared_errs.append(f"{expected_role}_launch_after_finish")
        elif has_incomplete_or_missing_row:
            shared_errs.append(f"{expected_role}_metadata_claims_complete_with_incomplete_rows")
    elif meta_complete is False and has_incomplete_or_missing_row:
        # Both mid-run crash (finish_utc is None) AND terminal partial finalization
        # (valid finish_utc >= launch_utc): scope partial failure locally to the affected row ONLY!
        if meta_finish_raw is not None:
            t_finish = parse_utc_iso8601(meta_finish_raw)
            if t_finish is None:
                shared_errs.append(f"{expected_role}_invalid_finish_utc")
            elif t_launch is not None and t_launch > t_finish:
                shared_errs.append(f"{expected_role}_launch_after_finish")
    else:
        shared_errs.append(f"{expected_role}_metadata_incomplete_or_inconsistent")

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
                scored_dt = scored_dts.get(label)
                prev_abort_dt: datetime | None = None
                for idx, ent in enumerate(entries):
                    if not isinstance(ent, dict):
                        target_list.append(f"{expected_role}_aborted_entry_not_dict:{label}[{idx}]")
                        continue
                    extra = set(ent.keys()) - ABORTED_ALLOWED_KEYS
                    if extra:
                        target_list.append(f"{expected_role}_aborted_disallowed_keys:{label}[{idx}]({sorted(extra)})")
                    if ent.get("hardware_interruption_recovery") is not True or ent.get("complete") is not False or ent.get("incomplete") is not True:
                        target_list.append(f"{expected_role}_aborted_not_hw_recovery:{label}[{idx}]")
                    reason = ent.get("recovery_reason")
                    if not isinstance(reason, str) or len(reason.strip()) < 4:
                        target_list.append(f"{expected_role}_aborted_missing_recovery_reason:{label}[{idx}]")
                    if not is_valid_uuid(ent.get("attempt_id")):
                        target_list.append(f"{expected_role}_aborted_invalid_uuid:{label}[{idx}]")
                    a_launch = parse_utc_iso8601(ent.get("launch_utc"))
                    a_abort = parse_utc_iso8601(ent.get("aborted_utc"))
                    if a_launch is None:
                        target_list.append(f"{expected_role}_aborted_invalid_launch_utc:{label}[{idx}]")
                    if a_abort is None:
                        target_list.append(f"{expected_role}_aborted_missing_or_invalid_aborted_utc:{label}[{idx}]")
                    if a_launch is not None and a_abort is not None:
                        if a_launch > a_abort:
                            target_list.append(f"{expected_role}_aborted_launch_after_aborted_utc:{label}[{idx}]")
                        if t_merge is not None and a_launch < t_merge:
                            target_list.append(f"{expected_role}_aborted_before_prereg_merge:{label}[{idx}]")
                        if prev_abort_dt is not None and a_launch < prev_abort_dt:
                            target_list.append(f"{expected_role}_aborted_nonchronological:{label}[{idx}]")
                        if scored_dt is not None and a_abort > scored_dt:
                            target_list.append(f"{expected_role}_aborted_after_scored_launch:{label}[{idx}]")
                        prev_abort_dt = a_abort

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
        ("primary", primary_slot_name, "m13_11_primary_raw", primary_hashes),
        ("g_audit", audit_slot_name, "m13_11_g_audit_raw", audit_hashes),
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
    if summary.get("lean_ok") is not base_res["lean_ok"]:
        shared_errs.append("summary_lean_ok_mismatch")
    if summary.get("receipt_ok") is not base_res["receipt_ok"]:
        shared_errs.append("summary_receipt_ok_mismatch")
    if summary.get("lean_errors") != base_res["lean_errors"]:
        shared_errs.append("summary_lean_errors_mismatch")
    if summary.get("receipt_errors") != base_res["receipt_errors"]:
        shared_errs.append("summary_receipt_errors_mismatch")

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


def _sanitize_scalars(scalars: dict[str, Any]) -> dict[str, Any]:
    """Ensure NO non-finite float ever enters JSON output (prevents strict_json_dumps ValueError on 1e308 inputs)."""
    clean: dict[str, Any] = {}
    for k, v in scalars.items():
        if isinstance(v, float):
            if math.isfinite(v):
                clean[k] = v
        elif isinstance(v, list):
            if all((not isinstance(x, float)) or math.isfinite(x) for x in v):
                clean[k] = v
        else:
            clean[k] = v
    return clean


def _route_verdict(row: int, p1: list[str], p2: list[str], p4: list[str], scalars: dict[str, Any]) -> dict[str, Any]:
    scalars = _sanitize_scalars(scalars)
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


def _svd_sorted_safe(Y: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    try:
        U, S, _ = np.linalg.svd(Y)
    except np.linalg.LinAlgError:
        return None
    if not (bool(np.all(np.isfinite(S))) and bool(np.all(np.isfinite(U.real))) and bool(np.all(np.isfinite(U.imag)))):
        return None
    idx = np.argsort(S)
    return U[:, idx], S[idx]


def _jarlskog(V: np.ndarray) -> float:
    return float(np.imag(V[0, 1] * V[1, 2] * np.conj(V[0, 2]) * np.conj(V[1, 1])))


def _ako_formula(M: int, alpha: float, beta: float, eta: int) -> int:
    c1 = 1 if alpha == 0.0 else 0
    c2 = (1 if beta == 0.0 else -1) * (1 if (M + int(round(2.0 * alpha))) % 2 == 0 else 0)
    return (M + eta * (c1 + c2)) // 2


def _evaluate_row11(sec: Any, aud: Any, p1_init: list[str], p2_init: list[str], mode: str) -> dict[str, Any]:
    p1, p2, p4 = list(p1_init), list(p2_init), []
    scalars: dict[str, Any] = {}
    if not isinstance(sec, dict):
        return _route_verdict(11, p1 + ["missing_row11"], p2, [], {})

    disc = sec.get("disclosures")
    if not (
        isinstance(disc, dict)
        and disc.get("discrete_search_gt30_disclosed") is True
        and disc.get("single_higgs_jcp_zero_disclosed") is True
        and disc.get("p278_fitted_compat_disclosed") is True
    ):
        p1.append("missing_row11_disclosures")

    rungs = _ACTIVE_SPEC["mode_rungs"][mode]
    aud_cfg = _ACTIVE_SPEC["mode_audit_config"][mode]
    ng_rungs = tuple(int(x) for x in rungs["ng_rungs"])
    if sec.get("solver_method") != "torus_grid_2d":
        p1.append("row11_solver_method_mismatch")
    act_ngs = sec.get("ng_rungs")
    if not (isinstance(act_ngs, list) and [to_exact_int(x) for x in act_ngs] == list(ng_rungs)):
        p1.append("row11_ng_rungs_mismatch")
    if to_exact_int(sec.get("n_max_p281")) != int(rungs["n_max_p281"]) or to_exact_int(sec.get("n_max_p283")) != int(rungs["n_max_p283"]):
        p1.append("row11_n_max_mismatch")

    T_star = safe_float(sec.get("T_star"))
    if T_star is None or not (1.15 <= T_star <= 1.35):
        p1.append(f"row11_bad_T_star({sec.get('T_star')})")
    else:
        scalars["T_star"] = T_star

    Y3m3 = as_complex_matrix(sec.get("disc1_Y_3m30"), (3, 3))
    Y336 = as_complex_matrix(sec.get("disc2_Y_336_k0"), (3, 3))
    Miso = as_complex_matrix(sec.get("disc3_M_iso_6x6"), (6, 6))
    if Y3m3 is None or Y336 is None or Miso is None:
        p1.append("missing_negative_discriminator_matrices")
    else:
        d1_err = float(np.max(np.abs(Y3m3 - np.eye(3))))
        svd336 = _svd_sorted_safe(Y336)
        svdiso = _svd_sorted_safe(Miso)
        if svd336 is None or svdiso is None or not math.isfinite(d1_err):
            p1.append("disc_svd_fail")
        else:
            sv336 = svd336[1]
            sv_iso = svdiso[1]
            d2_diff = float(min(abs(sv336[1] - sv336[0]), abs(sv336[2] - sv336[1])))
            d3_rank = int(np.sum(sv_iso > 1e-6))
            d3_smin = float(np.min(sv_iso))
            scalars["disc1_err"] = d1_err
            scalars["disc2_degen_diff"] = d2_diff
            scalars["disc3_rank"] = d3_rank
            if d1_err > 1e-12:
                p1.append(f"disc1_identity_fail({d1_err:.2e})")
            # Require nontrivial full-rank nonzero scale on disc2 (rejects zero/rank-deficient matrix!)
            if d2_diff > 1e-12 or float(sv336[0]) <= 1e-2 or float(sv336[2]) <= 0.5:
                p1.append(f"disc2_degeneracy_or_scale_fail(diff={d2_diff:.2e},s0={sv336[0]:.3e},s2={sv336[2]:.3e})")
            if d3_rank != 6 or d3_smin <= 0.1:
                p1.append(f"disc3_rank_fail(rank={d3_rank},smin={d3_smin:.3f})")

    ng_coarse, ng_fine = ng_rungs[0], ng_rungs[-1]
    r1_g: dict[int, float] = {}
    r2_g: dict[int, float] = {}
    U4_fine: np.ndarray | None = None
    for ng in ng_rungs:
        Ym = as_complex_matrix(sec.get(f"p281_Y4_Tstar_Ng{ng}"), (3, 3))
        if Ym is None:
            p1.append(f"missing_p281_Ng{ng}")
            continue
        svd_m = _svd_sorted_safe(Ym)
        if svd_m is None:
            p1.append(f"svd_fail_p281_Ng{ng}")
            continue
        U, S = svd_m
        rat1 = safe_div(float(S[1]), float(S[0]))
        rat2 = safe_div(float(S[2]), float(S[1]))
        if S[0] <= 0.0 or S[1] <= 0.0 or rat1 is None or rat2 is None:
            p1.append(f"singular_p281_Ng{ng}")
            continue
        r1_g[ng] = rat1
        r2_g[ng] = rat2
        if ng == ng_fine:
            U4_fine = U

    if ng_coarse in r1_g and ng_fine in r1_g:
        g_diff = max(abs(r1_g[ng_fine] - r1_g[ng_coarse]), abs(r2_g[ng_fine] - r2_g[ng_coarse]))
        scalars["p281_grid_conv"] = g_diff
        scalars["p281_r1_mu_e"] = r1_g[ng_fine]
        scalars["p281_r2_tau_mu"] = r2_g[ng_fine]
        if g_diff > 1e-8:
            p1.append(f"p281_grid_conv_fail({g_diff:.3e})")

    # 0-parameter algebraic modulus benchmark tau = i*sqrt(3/2)
    r1_alg_p: float | None = None
    r2_alg_p: float | None = None
    Y4_alg = as_complex_matrix(sec.get(f"p281_Y4_tau_alg_Ng{ng_fine}"), (3, 3))
    if Y4_alg is None:
        p1.append(f"missing_p281_tau_alg_Ng{ng_fine}")
    else:
        svd_alg = _svd_sorted_safe(Y4_alg)
        if svd_alg is None or svd_alg[1][0] <= 0.0 or svd_alg[1][1] <= 0.0:
            p1.append("svd_fail_p281_tau_alg")
        else:
            r1_alg_p = safe_div(float(svd_alg[1][1]), float(svd_alg[1][0]))
            r2_alg_p = safe_div(float(svd_alg[1][2]), float(svd_alg[1][1]))
            if r1_alg_p is None or r2_alg_p is None:
                p1.append("singular_p281_tau_alg")
            else:
                scalars["p281_alg_r1"] = r1_alg_p
                scalars["p281_alg_r2"] = r2_alg_p

    Y0_fine = as_complex_matrix(sec.get(f"p281_Y0_Tstar_Ng{ng_fine}"), (3, 3))
    if Y0_fine is None or U4_fine is None:
        p1.append("missing_p281_inverted_control")
    else:
        svd0 = _svd_sorted_safe(Y0_fine)
        if svd0 is None:
            p1.append("svd_fail_p281_inverted")
        else:
            V04 = np.abs(svd0[0].conj().T @ U4_fine)
            scalars["p281_inverted_V33"] = float(V04[2, 2])
            if float(V04[2, 2]) >= 1e-3:
                p1.append(f"p281_inverted_control_fail(V33={V04[2, 2]:.4f})")

    counts = sec.get("ako_bundle_counts_M3_to_M8")
    if not (isinstance(counts, list) and len(counts) == 48):
        p1.append("ako_48_tuple_list_invalid")
    else:
        seen = set()
        three_gen = 0
        for item in counts:
            if not isinstance(item, dict):
                p1.append("ako_entry_not_dict")
                break
            M = to_exact_int(item.get("M"))
            a = safe_float(item.get("alpha"))
            b = safe_float(item.get("beta"))
            eta = to_exact_int(item.get("eta"))
            n_act = to_exact_int(item.get("n_modes"))
            if not (M in range(3, 9) and a in (0.0, 0.5) and b in (0.0, 0.5) and eta in (-1, 1) and n_act is not None):
                p1.append("ako_entry_schema_fail")
                break
            assert M is not None and a is not None and b is not None and eta is not None
            key = (M, a, b, eta)
            if key in seen:
                p1.append("ako_duplicate_tuple")
                break
            seen.add(key)
            if n_act != _ako_formula(M, a, b, eta):
                p1.append(f"ako_formula_mismatch_{key}")
                break
            if n_act == 3 and 4 <= M <= 8:
                three_gen += 1
        scalars["ako_3gen_count"] = three_gen
        if len(seen) != 48 or three_gen != 16:
            p1.append(f"ako_3gen_count_fail({three_gen})")

    V_ref: np.ndarray | None = None
    p283_V_by_phase: dict[str, np.ndarray] = {}
    p283_J_by_phase: dict[str, float] = {}
    max_jcp = 0.0
    max_v_shift = 0.0
    for tr in EXPECTED_TAU_RE:
        tag = f"Re_{tr:.2f}".replace(".", "p")
        Y1 = as_complex_matrix(sec.get(f"p283_Y1_{tag}"), (3, 3))
        Y2 = as_complex_matrix(sec.get(f"p283_Y2_{tag}"), (3, 3))
        if Y1 is None or Y2 is None:
            p1.append(f"missing_p283_{tag}")
            continue
        s1, s2 = _svd_sorted_safe(Y1), _svd_sorted_safe(Y2)
        if s1 is None or s2 is None:
            p1.append(f"svd_fail_p283_{tag}")
            continue
        V = s1[0].conj().T @ s2[0]
        jcp = abs(_jarlskog(V))
        if not math.isfinite(jcp):
            p1.append(f"nonfinite_jcp_{tag}")
            continue
        V_abs = np.abs(V)
        p283_V_by_phase[tag] = V_abs
        p283_J_by_phase[tag] = jcp
        max_jcp = max(max_jcp, jcp)
        if tr == 0.0:
            V_ref = V_abs
        elif V_ref is not None:
            max_v_shift = max(max_v_shift, float(np.max(np.abs(V_abs - V_ref))))

    # Check multi-grid P283 alignment convergence (ng_coarse vs ng_fine at Re(tau)=0)
    Y1_c = as_complex_matrix(sec.get(f"p283_Y1_Re_0p00_Ng{ng_coarse}"), (3, 3))
    Y2_c = as_complex_matrix(sec.get(f"p283_Y2_Re_0p00_Ng{ng_coarse}"), (3, 3))
    if Y1_c is None or Y2_c is None:
        p1.append(f"missing_p283_coarse_Ng{ng_coarse}")
    elif V_ref is not None:
        sc1, sc2 = _svd_sorted_safe(Y1_c), _svd_sorted_safe(Y2_c)
        if sc1 is None or sc2 is None:
            p1.append("svd_fail_p283_coarse")
        else:
            Vc = np.abs(sc1[0].conj().T @ sc2[0])
            p283_gdiff = float(np.max(np.abs(Vc - V_ref)))
            scalars["p283_grid_conv"] = p283_gdiff
            if p283_gdiff > 1e-6:
                p1.append(f"p283_grid_conv_fail({p283_gdiff:.3e})")

    min_diag: float | None = None
    if V_ref is not None:
        min_diag = float(min(V_ref[0, 0], V_ref[1, 1], V_ref[2, 2]))
        scalars["p283_min_diag_V"] = min_diag
        scalars["p283_max_J_CP"] = max_jcp
        scalars["p283_max_V_shift_Re_tau"] = max_v_shift

    # Verify P278 fitted 3-lepton smooth-overlap comparator vs coincident s=0 control (bind s_tau=0 & exp(-mu*s^2/4)!)
    comp = sec.get("p278_lepton_comparator")
    if not (isinstance(comp, dict) and comp.get("fitted_compat_only") is True):
        p1.append("missing_p278_lepton_comparator")
    else:
        s_tau_c = safe_float(comp.get("s_tau_over_w"))
        s_mu_c = safe_float(comp.get("s_mu_over_w"))
        s_e_c = safe_float(comp.get("s_e_over_w"))
        ov_t = safe_float(comp.get("ov_abs_tau"))
        ov_m = safe_float(comp.get("ov_abs_mu"))
        ov_e = safe_float(comp.get("ov_abs_e"))
        d_mu = safe_float(comp.get("displaced_mu_over_tau"))
        d_e = safe_float(comp.get("displaced_e_over_tau"))
        c_mu = safe_float(comp.get("coincident_mu_over_tau"))
        c_e = safe_float(comp.get("coincident_e_over_tau"))
        if (
            s_tau_c is None
            or abs(s_tau_c) > 1e-12
            or any(v is None or v <= 0.0 for v in (s_mu_c, s_e_c, ov_t, ov_m, ov_e, d_mu, d_e, c_mu, c_e))
        ):
            p1.append("bad_p278_lepton_comparator_fields")
        else:
            assert s_mu_c is not None and s_e_c is not None and ov_t is not None and ov_m is not None and ov_e is not None
            assert d_mu is not None and d_e is not None and c_mu is not None and c_e is not None
            r_mu_act = ov_m / ov_t
            r_e_act = ov_e / ov_t
            r_mu_analytic = math.exp(-0.25 * MU_NU_REF * s_mu_c * s_mu_c)
            r_e_analytic = math.exp(-0.25 * MU_NU_REF * s_e_c * s_e_c)
            if (
                not (s_e_c > s_mu_c > 0.0)
                or abs(r_mu_act - M_MU_OVER_M_TAU_PDG) > 1e-4 * M_MU_OVER_M_TAU_PDG
                or abs(r_e_act - M_E_OVER_M_TAU_PDG) > 1e-4 * M_E_OVER_M_TAU_PDG
                or abs(r_mu_analytic - r_mu_act) > 1e-6 * r_mu_act
                or abs(r_e_analytic - r_e_act) > 1e-6 * r_e_act
                or abs(d_mu - r_mu_act) > 1e-10 * r_mu_act
                or abs(d_e - r_e_act) > 1e-10 * r_e_act
            ):
                p1.append("p278_lepton_displaced_ratio_or_separation_mismatch")
            if abs(c_mu - 1.0) > 1e-12 or abs(c_e - 1.0) > 1e-12:
                p1.append("p278_coincident_center_mut_fail")

    coinc = safe_float(sec.get("p278_mutation_coincident_ratio"))
    if coinc is None or abs(coinc - 1.0) > 1e-12:
        p1.append("p278_coincident_center_mut_fail")

    def phys_preds(r1_v: float | None, r2_v: float | None, mdiag: float | None, jcp_v: float | None, vsh_v: float | None) -> dict[str, bool]:
        return {
            "p281_calibration_r1": bool(r1_v is not None and abs(r1_v - M_MU_OVER_M_E_PDG) <= 1e-4),
            "p281_holdout_r2": bool(r2_v is not None and 17.0 <= r2_v <= 21.0),
            "p283_near_diagonal_alignment": bool(mdiag is not None and mdiag > 0.98),
            "p283_single_higgs_jcp_zero": bool(jcp_v is not None and jcp_v < 1e-11),
            "p283_V_abs_Re_tau_invariant": bool(vsh_v is not None and vsh_v < 1e-4),
        }

    p_preds: dict[str, bool] | None = None
    if ng_fine in r1_g and V_ref is not None:
        p_preds = phys_preds(r1_g[ng_fine], r2_g[ng_fine], min_diag, max_jcp, max_v_shift)
        for pk, pv in p_preds.items():
            if not pv:
                p4.append(f"{pk}_miss")

    if not isinstance(aud, dict):
        p2.append("missing_row11_g_audit")
    else:
        if aud.get("solver_method") != "jacobi_theta_1d" or to_exact_int(aud.get("theta_lmax")) != int(aud_cfg["theta_lmax"]):
            p2.append("row11_audit_method_or_theta_lmax_mismatch")
        T_aud = safe_float(aud.get("T_star_analytic"))
        if T_aud is None or not (1.15 <= T_aud <= 1.35):
            p2.append("row11_audit_bad_T_star")
        elif T_star is not None:
            scalars["audit_T_star"] = T_aud
            if abs(T_aud - T_star) > 1e-6:
                p2.append(f"row11_audit_T_star_disagree({abs(T_aud - T_star):.3e})")

        aud_ako = to_exact_int(aud.get("ako_3gen_count"))
        if aud_ako != 16:
            p2.append(f"row11_audit_ako_count_fail({aud.get('ako_3gen_count')})")

        Ya4 = as_complex_matrix(aud.get("p281_Y4_Tstar"), (3, 3))
        Ya4_alg = as_complex_matrix(aud.get("p281_Y4_tau_alg"), (3, 3))
        if Ya4 is None or Ya4_alg is None:
            p2.append("row11_audit_missing_p281_matrices")
        else:
            sa4 = _svd_sorted_safe(Ya4)
            sa4_alg = _svd_sorted_safe(Ya4_alg)
            if sa4 is None or sa4_alg is None or sa4[1][0] <= 0.0 or sa4_alg[1][0] <= 0.0:
                p2.append("row11_audit_svd_fail_p281")
            else:
                ar1 = safe_div(float(sa4[1][1]), float(sa4[1][0]))
                ar2 = safe_div(float(sa4[1][2]), float(sa4[1][1]))
                ar1_alg = safe_div(float(sa4_alg[1][1]), float(sa4_alg[1][0]))
                ar2_alg = safe_div(float(sa4_alg[1][2]), float(sa4_alg[1][1]))
                if any(v is None for v in (ar1, ar2, ar1_alg, ar2_alg)):
                    p2.append("row11_audit_singular_Y4")
                else:
                    assert ar1 is not None and ar2 is not None and ar1_alg is not None and ar2_alg is not None
                    scalars["audit_p281_r2"] = ar2
                    if ng_fine in r1_g and (abs(ar1 - r1_g[ng_fine]) > 1e-6 or abs(ar2 - r2_g[ng_fine]) > 1e-6):
                        p2.append("row11_audit_p281_ratio_disagree")
                    if r1_alg_p is not None and r2_alg_p is not None and (abs(ar1_alg - r1_alg_p) > 1e-6 or abs(ar2_alg - r2_alg_p) > 1e-6):
                        p2.append("row11_audit_p281_alg_disagree")

                    # Compare |V(tau_R)| AND J_CP(tau_R) at EVERY MATCHING PHASE in EXPECTED_TAU_RE before taking extrema!
                    aud_Va0: np.ndarray | None = None
                    aud_max_jcp = 0.0
                    aud_max_vsh = 0.0
                    all_phases_ok = True
                    for tr in EXPECTED_TAU_RE:
                        tag = f"Re_{tr:.2f}".replace(".", "p")
                        Ya1 = as_complex_matrix(aud.get(f"p283_Y1_{tag}"), (3, 3))
                        Ya2 = as_complex_matrix(aud.get(f"p283_Y2_{tag}"), (3, 3))
                        if Ya1 is None or Ya2 is None:
                            p2.append(f"row11_audit_missing_p283_{tag}")
                            all_phases_ok = False
                            continue
                        sa1, sa2 = _svd_sorted_safe(Ya1), _svd_sorted_safe(Ya2)
                        if sa1 is None or sa2 is None:
                            p2.append(f"row11_audit_svd_fail_p283_{tag}")
                            all_phases_ok = False
                            continue
                        Va = sa1[0].conj().T @ sa2[0]
                        Va_abs = np.abs(Va)
                        aj = abs(_jarlskog(Va))
                        if not math.isfinite(aj):
                            p2.append(f"row11_audit_nonfinite_jcp_{tag}")
                            all_phases_ok = False
                            continue
                        aud_max_jcp = max(aud_max_jcp, aj)
                        if tr == 0.0:
                            aud_Va0 = Va_abs
                        elif aud_Va0 is not None:
                            aud_max_vsh = max(aud_max_vsh, float(np.max(np.abs(Va_abs - aud_Va0))))
                        if tag in p283_V_by_phase:
                            if float(np.max(np.abs(Va_abs - p283_V_by_phase[tag]))) > 1e-6:
                                p2.append(f"row11_audit_p283_V_disagree_{tag}")
                        if tag in p283_J_by_phase:
                            if abs(aj - p283_J_by_phase[tag]) > 1e-11:
                                p2.append(f"row11_audit_jcp_disagree_{tag}")

                    if all_phases_ok and aud_Va0 is not None and ng_fine in r1_g and p_preds is not None:
                        amdiag = float(min(aud_Va0[0, 0], aud_Va0[1, 1], aud_Va0[2, 2]))
                        scalars["audit_p283_min_diag"] = amdiag
                        a_preds = phys_preds(ar1, ar2, amdiag, aud_max_jcp, aud_max_vsh)
                        for pk in p_preds:
                            if a_preds[pk] != p_preds[pk]:
                                p2.append(f"row11_audit_opposite_side:{pk}")

    return _route_verdict(11, p1, p2, p4, scalars)


def _check_smooth_nu(
    rec: Any,
    *,
    expected_N: int,
    expected_m1_eV: float,
) -> tuple[bool, float, float, float, float, float, float, str]:
    """Recompute ODE residual, unit norms, absolute overlaps ov0/ov_s, AND exact overlap ratio ov(s)/ov(0) == m3/m_tau."""
    if not isinstance(rec, dict):
        return False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, "missing_nu_rec"
    if rec.get("solver_method") != "brentq_trapezoid":
        return False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, "nu_solver_method_mismatch"
    if to_exact_int(rec.get("N")) != expected_N:
        return False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, f"nu_N_mismatch(expected={expected_N})"

    y = as_finite_array(rec.get("y_grid"), min_len=51)
    fL = as_finite_array(rec.get("fL"), min_len=51)
    fN = as_finite_array(rec.get("fN"), min_len=51)
    sf = safe_float(rec.get("s_nu3_over_w"))
    muf = safe_float(rec.get("mu"))
    m1f = safe_float(rec.get("m1_eV"))
    if y is None or fL is None or fN is None or not (len(y) == len(fL) == len(fN) == expected_N) or not bool(np.all(np.diff(y) > 0.0)):
        return False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, "bad_nu_arrays"
    if abs(float(y[0]) + NU_Y_HALF) > 1e-9 or abs(float(y[-1]) - NU_Y_HALF) > 1e-9:
        return False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, "nu_y_domain_mismatch"
    if sf is None or muf is None or m1f is None or sf <= 0.0 or muf <= 0.0 or m1f <= 0.0:
        return False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, "bad_nu_scalars"
    if abs(muf - MU_NU_REF) > 1e-12:
        return False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, f"nu_mu_mismatch({muf})"
    if abs(m1f - expected_m1_eV) > 1e-9 * abs(expected_m1_eV):
        return False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, f"nu_m1_mismatch({m1f}!={expected_m1_eV})"

    dfL = np.gradient(fL, y, edge_order=2)
    dfN = np.gradient(fN, y, edge_order=2)
    if not (bool(np.all(np.isfinite(dfL))) and bool(np.all(np.isfinite(dfN)))):
        return False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, "nonfinite_nu_grad"
    resL = float(np.max(np.abs(dfL + muf * (y + 0.5 * sf) * fL)))
    resN = float(np.max(np.abs(dfN + muf * (y - 0.5 * sf) * fN)))
    ode_res = max(resL, resN)
    if not math.isfinite(ode_res):
        return False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, "nonfinite_ode_res"

    y_clip = np.clip(y, -350.0, 350.0)
    H = 1.0 / (np.cosh(y_clip) ** 2)
    arg0 = np.clip(-0.5 * muf * y * y, -700.0, 0.0)
    f0 = np.exp(arg0)
    f0_sq = _trapz(f0 * f0, y)
    if f0_sq is None or f0_sq <= 0.0:
        return False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, "zero_f0_norm"
    f0 = f0 / math.sqrt(f0_sq)
    ov0 = _trapz(H * f0 * f0, y)
    nL_sq = _trapz(fL * fL, y)
    nN_sq = _trapz(fN * fN, y)
    ov_s = _trapz(H * fL * fN, y)
    if any(v is None or v <= 0.0 for v in (ov0, nL_sq, nN_sq, ov_s)):
        return False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, "zero_norm_or_overlap"
    assert ov0 is not None and nL_sq is not None and nN_sq is not None and ov_s is not None
    if abs(nL_sq - 1.0) > 1e-5 or abs(nN_sq - 1.0) > 1e-5:
        return False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, f"nu_unnormalized_modes({nL_sq:.6f},{nN_sq:.6f})"

    m2 = math.sqrt(m1f * m1f + DM21_SQ_REF)
    m3 = math.sqrt(m1f * m1f + DM31_SQ_REF)
    sum_m = m1f + m2 + m3
    target_ratio = m3 / M_TAU_EV
    actual_ratio = safe_div(ov_s, ov0)
    if actual_ratio is None:
        return False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, "nu_overlap_div_fail"
    ov_rel_err = abs(actual_ratio - target_ratio) / target_ratio
    if not math.isfinite(ov_rel_err):
        return False, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, "nu_overlap_nonfinite"
    return True, ode_res, sf, sum_m, ov_rel_err, ov0, ov_s, "ok"


def _evaluate_row9(sec: Any, aud: Any, p1_init: list[str], p2_init: list[str], mode: str) -> dict[str, Any]:
    p1, p2, p4 = list(p1_init), list(p2_init), []
    scalars: dict[str, Any] = {}
    if not isinstance(sec, dict):
        return _route_verdict(9, p1 + ["missing_row9"], p2, [], {})

    disc = sec.get("disclosures")
    if not (isinstance(disc, dict) and disc.get("neutrino_scale_fitted_compat") is True):
        p1.append("missing_row9_disclosure")
    if to_exact_int(sec.get("Q_EM_neutrinos")) != 0:
        p1.append("neutrino_Q_EM_nonzero")

    rungs = _ACTIVE_SPEC["mode_rungs"][mode]
    aud_cfg = _ACTIVE_SPEC["mode_audit_config"][mode]
    n1_e, n2_e = int(rungs["nu_N"][0]), int(rungs["nu_N"][1])
    m1_ref = float(_ACTIVE_SPEC["m1_eV"])

    ok1, res1, s1, sum1, ov1, _ov0_1, _ovs_1, m1 = _check_smooth_nu(sec.get("nu_R1"), expected_N=n1_e, expected_m1_eV=m1_ref)
    ok2, res2, s2, sum2, ov2, ov0_2, ovs_2, m2 = _check_smooth_nu(sec.get("nu_R2"), expected_N=n2_e, expected_m1_eV=m1_ref)
    if not ok1:
        p1.append(f"nu_R1:{m1}")
    if not ok2:
        p1.append(f"nu_R2:{m2}")
    if ok1 and ok2:
        scalars["ode_residual_R1"] = res1
        scalars["ode_residual_R2"] = res2
        scalars["overlap_rel_err_R2"] = ov2
        scalars["ov_abs_0_R2"] = ov0_2
        scalars["ov_abs_s_R2"] = ovs_2
        scalars["s_nu3_over_w_R2"] = s2
        scalars["sum_mnu_eV"] = sum2
        if abs(s2 - s1) > 1e-7:
            p1.append(f"nu_refinement_fail({abs(s2 - s1):.3e})")
        # Enforce ODE residual (O(h^2) monotonic refinement R1 <= 5e-4, R2 <= 1e-4, R2 < R1)
        # AND raw overlap equation on BOTH R1 AND R2!
        if res1 > 5e-4 or res2 > 1e-4 or res2 >= res1:
            p1.append(f"nu_ode_residual_fail(R1={res1:.3e},R2={res2:.3e})")
        if ov1 > 1e-4 or ov2 > 1e-4:
            p1.append(f"nu_overlap_equation_fail(R1={ov1:.3e},R2={ov2:.3e})")

    # Verify coincident s=0 control from its actual archived (y_grid, fL, fN) profiles (bind mu, uniform grid, ov_abs, & actual ratio to 1e-12!)
    cc = sec.get("coincident_control")
    c_ov_recomputed: float | None = None
    if not isinstance(cc, dict):
        p1.append("missing_row9_coincident_control")
    else:
        cy = as_finite_array(cc.get("y_grid"), min_len=51)
        cfL = as_finite_array(cc.get("fL"), min_len=51)
        cfN = as_finite_array(cc.get("fN"), min_len=51)
        cs = safe_float(cc.get("s_over_w"))
        c_mu = safe_float(cc.get("mu"))
        c_ov_arch = safe_float(cc.get("ov_abs"))
        exp_cy = np.linspace(-NU_Y_HALF, NU_Y_HALF, n2_e)
        if (
            cc.get("solver_method") != "brentq_trapezoid"
            or to_exact_int(cc.get("N")) != n2_e
            or cs is None or abs(cs) > 1e-12
            or c_mu is None or abs(c_mu - MU_NU_REF) > 1e-12
            or c_ov_arch is None or c_ov_arch <= 0.0
            or cy is None or cfL is None or cfN is None
            or not (len(cy) == len(cfL) == len(cfN) == n2_e)
            or float(np.max(np.abs(cy - exp_cy))) > 1e-9
        ):
            p1.append("bad_row9_coincident_control")
        else:
            c_nL = _trapz(cfL * cfL, cy)
            c_nN = _trapz(cfN * cfN, cy)
            c_H = 1.0 / (np.cosh(np.clip(cy, -350.0, 350.0)) ** 2)
            c_ov = _trapz(c_H * cfL * cfN, cy)
            if c_nL is None or c_nN is None or c_ov is None or abs(c_nL - 1.0) > 1e-5 or abs(c_nN - 1.0) > 1e-5 or c_ov <= 0.0:
                p1.append("row9_coincident_control_norm_fail")
            elif abs(c_ov_arch - c_ov) > 1e-12 * c_ov:
                p1.append("row9_coincident_control_ov_abs_mismatch")
            else:
                c_ov_recomputed = c_ov
                if ok2 and abs(c_ov / ov0_2 - 1.0) > 1e-12:
                    p1.append(f"row9_coincident_control_overlap_ratio_fail({abs(c_ov / ov0_2 - 1.0):.3e})")

    mut_c = safe_float(sec.get("mutation_coincident_overlap_ratio"))
    if mut_c is None or abs(mut_c - 1.0) > 1e-12:
        p1.append("nu_coincident_center_mut_fail")
    elif ok2 and c_ov_recomputed is not None and abs(mut_c - (c_ov_recomputed / ov0_2)) > 1e-12:
        p1.append("nu_coincident_center_ratio_mismatch")

    def phys_preds(sv: float, sm: float) -> dict[str, bool]:
        return {"s_nu3_O1": 5.0 <= sv <= 10.5, "sum_mnu_planck": sm < 0.12}

    p_preds: dict[str, bool] | None = None
    if ok2:
        p_preds = phys_preds(s2, sum2)
        for pk, pv in p_preds.items():
            if not pv:
                p4.append(f"{pk}_miss")

    if not isinstance(aud, dict):
        p2.append("row9_audit_invalid")
    else:
        if aud.get("solver_method") != "gauss_hermite_newton" or to_exact_int(aud.get("gh_order")) != int(aud_cfg["gh_order"]):
            p2.append("row9_audit_method_or_gh_order_mismatch")
        m1_a = safe_float(aud.get("m1_eV"))
        if m1_a is None or abs(m1_a - m1_ref) > 1e-9 * abs(m1_ref):
            p2.append("row9_audit_m1_mismatch")
        sa = safe_float(aud.get("s_nu3_over_w"))
        sma = safe_float(aud.get("sum_mnu_eV"))
        ov0_gh = safe_float(aud.get("ov_abs_0_gh"))
        ovs_gh = safe_float(aud.get("ov_abs_s_gh"))
        if sa is None or sma is None or ov0_gh is None or ovs_gh is None or ov0_gh <= 0.0 or ovs_gh <= 0.0:
            p2.append("row9_audit_nonfinite_or_missing_gh_overlaps")
        else:
            # Bind audit sum_mnu_eV to positive algebraic sum from m1_a and NuFIT splittings (rejects -7!)
            if m1_a is not None and m1_a > 0.0:
                exp_sum_a = m1_a + math.sqrt(m1_a * m1_a + DM21_SQ_REF) + math.sqrt(m1_a * m1_a + DM31_SQ_REF)
                if sma <= 0.0 or abs(sma - exp_sum_a) > 1e-9 * exp_sum_a:
                    p2.append(f"row9_audit_sum_mnu_algebraic_mismatch({sma}!={exp_sum_a})")
            if ok2 and p_preds is not None:
                scalars["audit_s_nu3_over_w"] = sa
                scalars["audit_ov_abs_0_gh"] = ov0_gh
                scalars["audit_ov_abs_s_gh"] = ovs_gh
                if abs(sa - s2) > 1e-6:
                    p2.append(f"row9_audit_disagree({abs(sa - s2):.3e})")
                # Score NONCANCELLED absolute Gauss-Hermite overlaps vs primary trapezoidal overlaps!
                if abs(ov0_gh - ov0_2) > 1e-5 * ov0_2 or abs(ovs_gh - ovs_2) > 1e-5 * ovs_2:
                    p2.append("row9_audit_noncancelled_gh_overlap_disagree")
                a_preds = phys_preds(sa, sma)
                for pk in p_preds:
                    if a_preds[pk] != p_preds[pk]:
                        p2.append(f"row9_audit_opposite_side:{pk}")

    return _route_verdict(9, p1, p2, p4, scalars)


def _check_pmns_trace(
    trace: Any,
    U: np.ndarray,
    psi0: np.ndarray,
    dm_sq: np.ndarray,
    *,
    expected_len: int,
    expected_x_end: float,
    expected_method: str,
    expected_rtol: float | None = None,
    expected_atol: float | None = None,
    expected_cn_nsub: int | None = None,
) -> tuple[bool, dict[str, Any], str]:
    if not isinstance(trace, dict):
        return False, {}, "missing_osc_trace"
    if trace.get("solver_method") != expected_method:
        return False, {}, f"osc_method_mismatch(expected={expected_method})"
    if expected_rtol is not None:
        rv = safe_float(trace.get("rtol"))
        if rv is None or abs(rv - expected_rtol) > 1e-12 * abs(expected_rtol):
            return False, {}, f"osc_rtol_mismatch(expected={expected_rtol:g})"
    if expected_atol is not None:
        av = safe_float(trace.get("atol"))
        if av is None or abs(av - expected_atol) > 1e-12 * abs(expected_atol):
            return False, {}, f"osc_atol_mismatch(expected={expected_atol:g})"
    if expected_cn_nsub is not None and to_exact_int(trace.get("cn_nsub")) != expected_cn_nsub:
        return False, {}, f"osc_cn_nsub_mismatch(expected={expected_cn_nsub})"

    xs = as_finite_array(trace.get("L_over_E"), min_len=21)
    Pe = as_finite_array(trace.get("P_e"), min_len=21)
    Pm = as_finite_array(trace.get("P_mu"), min_len=21)
    Pt = as_finite_array(trace.get("P_tau"), min_len=21)
    if xs is None or Pe is None or Pm is None or Pt is None or not (len(xs) == len(Pe) == len(Pm) == len(Pt) == expected_len):
        return False, {}, f"bad_osc_arrays(expected_len={expected_len})"
    if not bool(np.all(np.diff(xs) > 0.0)):
        return False, {}, "nonmonotonic_L_over_E"
    # Validate FULL UNIFORM GRID (not just endpoints — catches quadratic x = x_end * linspace(0,1,n)^2!)
    expected_grid = np.linspace(0.0, expected_x_end, expected_len)
    if float(np.max(np.abs(xs - expected_grid))) > 1e-6 * max(1.0, abs(expected_x_end)):
        return False, {}, "osc_nonuniform_or_endpoint_grid_mismatch"

    probs = np.vstack([Pe, Pm, Pt])
    max_sum_err = float(np.max(np.abs(np.sum(probs, axis=0) - 1.0)))
    with np.errstate(over="ignore", invalid="ignore"):
        c0 = U.conj().T @ psi0
        phases = np.exp(-1j * PMNS_CONV * np.outer(dm_sq, xs))
        psi_ex = U @ (phases * c0[:, None])
        probs_ex = np.abs(psi_ex) ** 2
        max_prop_err = float(np.max(np.abs(probs - probs_ex)))
    if not (math.isfinite(max_sum_err) and math.isfinite(max_prop_err)):
        return False, {}, "nonfinite_osc_err"
    return True, {
        "max_sum_err": max_sum_err,
        "max_prop_err": max_prop_err,
        "P_end": [float(Pe[-1]), float(Pm[-1]), float(Pt[-1])],
        "probs": probs,
    }, "ok"


def _evaluate_row10(sec: Any, aud: Any, p1_init: list[str], p2_init: list[str], mode: str) -> dict[str, Any]:
    p1, p2, p4 = list(p1_init), list(p2_init), []
    scalars: dict[str, Any] = {}
    if not isinstance(sec, dict):
        return _route_verdict(10, p1 + ["missing_row10"], p2, [], {})

    disc = sec.get("disclosures")
    if not (isinstance(disc, dict) and disc.get("pmns_angles_supplied_nufit") is True):
        p1.append("missing_row10_disclosure")

    rungs = _ACTIVE_SPEC["mode_rungs"][mode]
    aud_cfg = _ACTIVE_SPEC["mode_audit_config"][mode]
    rt1, rt2 = float(rungs["ode_rtol"][0]), float(rungs["ode_rtol"][1])
    at1, at2 = float(rungs["ode_atol"][0]), float(rungs["ode_atol"][1])
    osc_len = int(_ACTIVE_SPEC["osc_n_pts"])

    U = as_complex_matrix(sec.get("U_pmns"), (3, 3))
    if U is None:
        return _route_verdict(10, p1 + ["missing_U_pmns"], p2, [], {})

    # Guard derived matrix products against 1e308 overflow -> inf before storing into scalars!
    with np.errstate(over="ignore", invalid="ignore"):
        u_err = float(np.max(np.abs(U.conj().T @ U - np.eye(3))))
    if not math.isfinite(u_err):
        p1.append("pmns_unitarity_overflow")
    else:
        scalars["pmns_unitarity_err"] = u_err
        if u_err > 1e-13:
            p1.append(f"pmns_unitarity_fail({u_err:.2e})")

    U_ref, j_nufit_ref = _make_nufit_U_ref()
    with np.errstate(over="ignore", invalid="ignore"):
        u_diff = float(np.max(np.abs(U - U_ref)))
    if not math.isfinite(u_diff) or u_diff > 1e-12:
        p1.append("pmns_U_nufit_mismatch")

    with np.errstate(over="ignore", invalid="ignore"):
        j_cp = float(np.imag(U[0, 0] * U[1, 1] * np.conj(U[0, 1]) * np.conj(U[1, 0])))
    j_ref = safe_float(sec.get("J_cp_analytic"))
    if not math.isfinite(j_cp):
        p1.append("pmns_jarlskog_overflow")
    else:
        scalars["J_cp"] = j_cp
        if j_ref is None or abs(j_cp - j_ref) > 1e-13 or abs(j_cp - j_nufit_ref) > 1e-13:
            p1.append("pmns_jarlskog_identity_fail")

    dm_phys = np.array([0.0, DM21_SQ_REF, DM31_SQ_REF], dtype=np.float64)
    psi_mu = np.array([0.0, 1.0, 0.0], dtype=np.complex128)
    psi_e = np.array([1.0, 0.0, 0.0], dtype=np.complex128)

    r2_res: dict[str, dict[str, Any]] = {}
    for base_name, psi0, x_end in (("atm", psi_mu, LE_ATM_REF), ("sol", psi_e, LE_SOL_REF)):
        ok1, d1, m1 = _check_pmns_trace(
            sec.get(f"{base_name}_R1"), U, psi0, dm_phys,
            expected_len=osc_len, expected_x_end=x_end, expected_method="DOP853", expected_rtol=rt1, expected_atol=at1,
        )
        ok2, d2, m2 = _check_pmns_trace(
            sec.get(f"{base_name}_R2"), U, psi0, dm_phys,
            expected_len=osc_len, expected_x_end=x_end, expected_method="DOP853", expected_rtol=rt2, expected_atol=at2,
        )
        if not ok1:
            p1.append(f"{base_name}_R1:{m1}")
        if not ok2:
            p1.append(f"{base_name}_R2:{m2}")
        if ok1 and ok2:
            r2_res[base_name] = d2
            scalars[f"{base_name}_max_sum_err"] = d2["max_sum_err"]
            scalars[f"{base_name}_max_prop_err"] = d2["max_prop_err"]
            scalars[f"{base_name}_P_end"] = d2["P_end"]
            ref_diff = float(np.max(np.abs(d2["probs"] - d1["probs"])))
            if ref_diff > 1e-8:
                p1.append(f"{base_name}_refinement_fail({ref_diff:.3e})")
            if d1["max_sum_err"] > 1e-6 or d2["max_sum_err"] > 1e-10:
                p1.append(f"{base_name}_prob_conservation_fail(R1={d1['max_sum_err']:.3e},R2={d2['max_sum_err']:.3e})")
            if d1["max_prop_err"] > 1e-6 or d2["max_prop_err"] > 1e-9:
                p1.append(f"{base_name}_exact_prop_fail(R1={d1['max_prop_err']:.3e},R2={d2['max_prop_err']:.3e})")

    # Degenerate zero-splitting control MUST satisfy ALL 3 flavors (P_e=0, P_mu=1, P_tau=0), conservation, & propagator!
    okm, dm, mm = _check_pmns_trace(
        sec.get("mutation_degenerate_atm"), U, psi_mu, np.zeros(3),
        expected_len=osc_len, expected_x_end=LE_ATM_REF, expected_method="DOP853", expected_rtol=rt2, expected_atol=at2,
    )
    if not okm:
        p1.append(f"mutation_deg:{mm}")
    else:
        max_dev_e = float(np.max(np.abs(dm["probs"][0])))
        max_dev_mu = float(np.max(np.abs(dm["probs"][1] - 1.0)))
        max_dev_tau = float(np.max(np.abs(dm["probs"][2])))
        max_dev = max(max_dev_e, max_dev_mu, max_dev_tau)
        scalars["mutation_deg_max_dev"] = max_dev
        if max_dev > 1e-12 or dm["max_sum_err"] > 1e-10 or dm["max_prop_err"] > 1e-9:
            p1.append(f"degenerate_mutation_failed(dev={max_dev:.3e},sum={dm['max_sum_err']:.3e},prop={dm['max_prop_err']:.3e})")

    def phys_preds(res_map: dict[str, dict[str, Any]]) -> dict[str, bool]:
        if "atm" not in res_map or "sol" not in res_map:
            return {"atm_conversion_tau": False, "atm_disappearance_mu": False, "sol_disappearance_e": False}
        pa, ps = res_map["atm"]["P_end"], res_map["sol"]["P_end"]
        return {"atm_conversion_tau": pa[2] > 0.85, "atm_disappearance_mu": pa[1] < 0.05, "sol_disappearance_e": ps[0] < 0.25}

    p_preds: dict[str, bool] | None = None
    if len(r2_res) == 2:
        p_preds = phys_preds(r2_res)
        for pk, pv in p_preds.items():
            if not pv:
                p4.append(f"{pk}_miss")

    if not isinstance(aud, dict):
        p2.append("missing_row10_g_audit")
    else:
        U_aud = as_complex_matrix(aud.get("U_pmns"), (3, 3))
        if U_aud is None:
            p2.append("row10_audit_missing_U_pmns")
        elif float(np.max(np.abs(U_aud.conj().T @ U_aud - np.eye(3)))) > 1e-13 or float(np.max(np.abs(U_aud - U_ref))) > 1e-12:
            p2.append("row10_audit_U_pmns_invalid")
        else:
            a_res: dict[str, dict[str, Any]] = {}
            for base_name, psi0, x_end in (("atm", psi_mu, LE_ATM_REF), ("sol", psi_e, LE_SOL_REF)):
                oka, da, ma = _check_pmns_trace(
                    aud.get(base_name), U_aud, psi0, dm_phys,
                    expected_len=osc_len, expected_x_end=x_end, expected_method="pade22_crank_nicolson",
                    expected_cn_nsub=int(aud_cfg["cn_nsub"]),
                )
                if not oka or da["max_sum_err"] > 1e-10 or da["max_prop_err"] > 1e-9:
                    p2.append(f"row10_audit_{base_name}_invalid:{ma}")
                else:
                    a_res[base_name] = da
                    scalars[f"audit_{base_name}_max_prop_err"] = da["max_prop_err"]
                    if base_name in r2_res and da["probs"].shape == r2_res[base_name]["probs"].shape:
                        if float(np.max(np.abs(da["probs"] - r2_res[base_name]["probs"]))) > 1e-7:
                            p2.append(f"row10_audit_{base_name}_disagree")
            if len(a_res) == 2 and p_preds is not None:
                a_preds = phys_preds(a_res)
                for pk in p_preds:
                    if a_preds[pk] != p_preds[pk]:
                        p2.append(f"row10_audit_opposite_side:{pk}")

    return _route_verdict(10, p1, p2, p4, scalars)


def evaluate_m13_11(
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
        "row11": _evaluate_row11(p_runs.get("row11"), a_runs.get("row11"), p1_shared + p1_per_row["row11"], p2_global + p2_aud_per_row["row11"], mode),
        "row9": _evaluate_row9(p_runs.get("row9"), a_runs.get("row9"), p1_shared + p1_per_row["row9"], p2_global + p2_aud_per_row["row9"], mode),
        "row10": _evaluate_row10(p_runs.get("row10"), a_runs.get("row10"), p1_shared + p1_per_row["row10"], p2_global + p2_aud_per_row["row10"], mode),
    }

    binding = archive_binding if archive_binding is not None else {
        "solver_pin": expected_pin,
        "archive_commit": None,
        "primary_decompressed_sha256": None,
        "g_audit_decompressed_sha256": None,
    }
    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "task": "M13.11",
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
# 100% Pure-Synthetic / Disjoint Fixture Suite (ZERO real registered runs!)
# ---------------------------------------------------------------------------
SYNTH_PIN = "d" * 40
SYNTH_ARCHIVE = "e" * 40


def _synth_uuid(idx: int) -> str:
    return f"32345678-1234-4123-8123-{idx:012d}"


def _wrap_run(payload: dict[str, Any], idx: int) -> dict[str, Any]:
    return {
        "attempt_id": _synth_uuid(idx),
        "launch_utc": "2026-12-28T00:05:00.000000Z",
        "finish_utc": "2026-12-28T00:05:10.000000Z",
        "complete": True,
        "incomplete": False,
        **payload,
    }


def _make_osc_trace(
    U: np.ndarray,
    psi0: np.ndarray,
    dm_sq: np.ndarray,
    x_max: float,
    n: int = 61,
    *,
    solver_method: str = "DOP853",
    rtol: float | None = None,
    atol: float | None = None,
    cn_nsub: int | None = None,
) -> dict[str, Any]:
    xs = np.linspace(0.0, x_max, n)
    c0 = U.conj().T @ psi0
    phases = np.exp(-1j * PMNS_CONV * np.outer(dm_sq, xs))
    psi = U @ (phases * c0[:, None])
    probs = np.abs(psi) ** 2
    rec: dict[str, Any] = {
        "solver_method": solver_method,
        "L_over_E": xs.tolist(),
        "P_e": probs[0].tolist(),
        "P_mu": probs[1].tolist(),
        "P_tau": probs[2].tolist(),
    }
    if rtol is not None:
        rec["rtol"] = float(rtol)
    if atol is not None:
        rec["atol"] = float(atol)
    if cn_nsub is not None:
        rec["cn_nsub"] = int(cn_nsub)
    return rec


def _make_nu_rec(N: int = 1201, *, m1_eV: float | None = None, s_override: float | None = None) -> dict[str, Any]:
    """Closed-form exact Gaussian overlap: ov(s)/ov(0) = exp(-0.25*mu*s^2) == m3/m_tau."""
    m1_v = float(_ACTIVE_SPEC["m1_eV"]) if m1_eV is None else float(m1_eV)
    mu = MU_NU_REF
    m3_v = math.sqrt(m1_v * m1_v + DM31_SQ_REF)
    s_nu3 = s_override if s_override is not None else math.sqrt(-(4.0 / mu) * math.log(m3_v / M_TAU_EV))
    y = np.linspace(-NU_Y_HALF, NU_Y_HALF, N)
    H = 1.0 / (np.cosh(np.clip(y, -350.0, 350.0)) ** 2)
    f0 = np.exp(-0.5 * mu * (y ** 2))
    n0 = _trapz(f0 * f0, y)
    assert n0 is not None
    f0 /= math.sqrt(n0)
    ov0 = _trapz(H * f0 * f0, y)
    fL = np.exp(-0.5 * mu * ((y + 0.5 * s_nu3) ** 2))
    nL = _trapz(fL * fL, y)
    assert nL is not None
    fL /= math.sqrt(nL)
    fN = np.exp(-0.5 * mu * ((y - 0.5 * s_nu3) ** 2))
    nN = _trapz(fN * fN, y)
    assert nN is not None
    fN /= math.sqrt(nN)
    ov_s = _trapz(H * fL * fN, y)
    assert ov0 is not None and ov_s is not None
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
        "m1_eV": m1_v,
    }


def _make_clean_pair(mode: str = "calibration") -> tuple[dict[str, Any], dict[str, Any]]:
    rungs = _ACTIVE_SPEC["mode_rungs"][mode]
    aud_cfg = _ACTIVE_SPEC["mode_audit_config"][mode]
    m1_v = float(_ACTIVE_SPEC["m1_eV"])
    m2_v = math.sqrt(m1_v * m1_v + DM21_SQ_REF)
    m3_v = math.sqrt(m1_v * m1_v + DM31_SQ_REF)
    s_exact = math.sqrt(-(4.0 / MU_NU_REF) * math.log(m3_v / M_TAU_EV))
    osc_n = int(_ACTIVE_SPEC["osc_n_pts"])

    Y4_clean = np.diag([1.0, M_MU_OVER_M_E_PDG, M_MU_OVER_M_E_PDG * 19.1]).astype(np.complex128)
    Y4_alg = np.diag([1.0, 189.14, 189.14 * 18.45]).astype(np.complex128)
    P_inv = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.complex128)
    Y0_inv = P_inv @ np.diag([1.0, 10.0, 100.0])
    th12, th23 = 0.048, 0.146
    R12 = np.array([[math.cos(th12), math.sin(th12), 0.0], [-math.sin(th12), math.cos(th12), 0.0], [0.0, 0.0, 1.0]])
    R23 = np.array([[1.0, 0.0, 0.0], [0.0, math.cos(th23), math.sin(th23)], [0.0, -math.sin(th23), math.cos(th23)]])
    V_orth = (R12 @ R23).astype(np.complex128)
    S1 = np.diag([1.0, 168.0, 168.0 * 17.4])
    S2 = np.diag([1.0, 226.0, 226.0 * 20.4])

    ako_table = [
        {"M": M, "alpha": a, "beta": b, "eta": eta, "n_modes": _ako_formula(M, a, b, eta)}
        for M in range(3, 9) for a in (0.0, 0.5) for b in (0.0, 0.5) for eta in (+1, -1)
    ]

    ng_rungs = [int(x) for x in rungs["ng_rungs"]]
    r11: dict[str, Any] = {
        "disclosures": {
            "discrete_search_gt30_disclosed": True,
            "single_higgs_jcp_zero_disclosed": True,
            "p278_fitted_compat_disclosed": True,
        },
        "solver_method": "torus_grid_2d",
        "ng_rungs": list(ng_rungs),
        "n_max_p281": int(rungs["n_max_p281"]),
        "n_max_p283": int(rungs["n_max_p283"]),
        "T_star": 1.24297,
        "disc1_Y_3m30": mat_to_dict(np.eye(3, dtype=np.complex128)),
        "disc2_Y_336_k0": mat_to_dict(np.array([[1.3, 0.0, 0.0], [0.0, 0.0, 0.42], [0.0, 0.42, 0.0]], dtype=np.complex128)),
        "disc3_M_iso_6x6": mat_to_dict(np.eye(6, dtype=np.complex128) * 0.9),
        "ako_bundle_counts_M3_to_M8": ako_table,
        "p278_lepton_comparator": {
            "fitted_compat_only": True,
            "s_tau_over_w": 0.0,
            "s_mu_over_w": math.sqrt(-2.0 * math.log(M_MU_OVER_M_TAU_PDG)),
            "s_e_over_w": math.sqrt(-2.0 * math.log(M_E_OVER_M_TAU_PDG)),
            "ov_abs_tau": 0.72,
            "ov_abs_mu": 0.72 * M_MU_OVER_M_TAU_PDG,
            "ov_abs_e": 0.72 * M_E_OVER_M_TAU_PDG,
            "displaced_mu_over_tau": M_MU_OVER_M_TAU_PDG,
            "displaced_e_over_tau": M_E_OVER_M_TAU_PDG,
            "coincident_mu_over_tau": 1.0,
            "coincident_e_over_tau": 1.0,
        },
        "p278_mutation_coincident_ratio": 1.0,
    }
    for ng in ng_rungs:
        r11[f"p281_Y4_Tstar_Ng{ng}"] = mat_to_dict(Y4_clean)
    r11[f"p281_Y0_Tstar_Ng{ng_rungs[-1]}"] = mat_to_dict(Y0_inv)
    r11[f"p281_Y4_tau_alg_Ng{ng_rungs[-1]}"] = mat_to_dict(Y4_alg)
    r11[f"p283_Y1_Re_0p00_Ng{ng_rungs[0]}"] = mat_to_dict(S1.astype(np.complex128))
    r11[f"p283_Y2_Re_0p00_Ng{ng_rungs[0]}"] = mat_to_dict((V_orth @ S2).astype(np.complex128))

    aud_r11: dict[str, Any] = {
        "solver_method": "jacobi_theta_1d",
        "theta_lmax": int(aud_cfg["theta_lmax"]),
        "ako_3gen_count": 16,
        "T_star_analytic": 1.24297,
        "p281_Y4_Tstar": mat_to_dict(Y4_clean),
        "p281_Y4_tau_alg": mat_to_dict(Y4_alg),
    }
    for tr in EXPECTED_TAU_RE:
        tag = f"Re_{tr:.2f}".replace(".", "p")
        D_L = np.diag(np.exp(1j * tr * np.array([0.3, 1.1, 2.7])))
        D_R = np.diag(np.exp(1j * tr * np.array([0.5, -0.8, 1.4])))
        r11[f"p283_Y1_{tag}"] = mat_to_dict(D_L @ S1)
        r11[f"p283_Y2_{tag}"] = mat_to_dict(D_L @ V_orth @ S2 @ D_R)
        aud_r11[f"p283_Y1_{tag}"] = copy.deepcopy(r11[f"p283_Y1_{tag}"])
        aud_r11[f"p283_Y2_{tag}"] = copy.deepcopy(r11[f"p283_Y2_{tag}"])

    U, j_ex = _make_nufit_U_ref()
    dm_phys = np.array([0.0, DM21_SQ_REF, DM31_SQ_REF], dtype=np.float64)
    psi_mu = np.array([0.0, 1.0, 0.0], dtype=np.complex128)
    psi_e = np.array([1.0, 0.0, 0.0], dtype=np.complex128)
    rt1, rt2 = float(rungs["ode_rtol"][0]), float(rungs["ode_rtol"][1])
    at1, at2 = float(rungs["ode_atol"][0]), float(rungs["ode_atol"][1])
    nu1, nu2 = int(rungs["nu_N"][0]), int(rungs["nu_N"][1])
    nu_r1_rec = _make_nu_rec(N=nu1, m1_eV=m1_v)
    nu_r2_rec = _make_nu_rec(N=nu2, m1_eV=m1_v)
    y_c2 = np.linspace(-NU_Y_HALF, NU_Y_HALF, nu2)
    f0_c2 = np.exp(-0.5 * MU_NU_REF * (y_c2 ** 2))
    n0_c2 = _trapz(f0_c2 * f0_c2, y_c2)
    assert n0_c2 is not None
    f0_c2 /= math.sqrt(n0_c2)

    primary: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "metadata": {
            "task": "M13.11",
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
            "row11": _wrap_run(r11, 10),
            "row9": _wrap_run({
                "disclosures": {"neutrino_scale_fitted_compat": True},
                "Q_EM_neutrinos": 0,
                "nu_R1": nu_r1_rec,
                "nu_R2": nu_r2_rec,
                "coincident_control": {
                    "solver_method": "brentq_trapezoid",
                    "N": int(nu2),
                    "s_over_w": 0.0,
                    "mu": MU_NU_REF,
                    "y_grid": y_c2.tolist(),
                    "fL": f0_c2.tolist(),
                    "fN": f0_c2.tolist(),
                    "ov_abs": nu_r2_rec["ov_abs_0"],
                },
                "mutation_coincident_overlap_ratio": 1.0,
            }, 11),
            "row10": _wrap_run({
                "disclosures": {"pmns_angles_supplied_nufit": True},
                "U_pmns": mat_to_dict(U),
                "J_cp_analytic": j_ex,
                "atm_R1": _make_osc_trace(U, psi_mu, dm_phys, LE_ATM_REF, n=osc_n, rtol=rt1, atol=at1),
                "atm_R2": _make_osc_trace(U, psi_mu, dm_phys, LE_ATM_REF, n=osc_n, rtol=rt2, atol=at2),
                "sol_R1": _make_osc_trace(U, psi_e, dm_phys, LE_SOL_REF, n=osc_n, rtol=rt1, atol=at1),
                "sol_R2": _make_osc_trace(U, psi_e, dm_phys, LE_SOL_REF, n=osc_n, rtol=rt2, atol=at2),
                "mutation_degenerate_atm": _make_osc_trace(U, psi_mu, np.zeros(3), LE_ATM_REF, n=osc_n, rtol=rt2, atol=at2),
            }, 12),
        },
    }
    audit: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "metadata": {
            "task": "M13.11",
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
            "row11": _wrap_run(aud_r11, 20),
            "row9": _wrap_run({
                "solver_method": "gauss_hermite_newton",
                "gh_order": int(aud_cfg["gh_order"]),
                "m1_eV": m1_v,
                "s_nu3_over_w": s_exact,
                "ov_abs_0_gh": nu_r2_rec["ov_abs_0"],
                "ov_abs_s_gh": nu_r2_rec["ov_abs_s"],
                "sum_mnu_eV": m1_v + m2_v + m3_v,
            }, 21),
            "row10": _wrap_run({
                "U_pmns": mat_to_dict(U),
                "atm": _make_osc_trace(U, psi_mu, dm_phys, LE_ATM_REF, n=osc_n, solver_method="pade22_crank_nicolson", cn_nsub=int(aud_cfg["cn_nsub"])),
                "sol": _make_osc_trace(U, psi_e, dm_phys, LE_SOL_REF, n=osc_n, solver_method="pade22_crank_nicolson", cn_nsub=int(aud_cfg["cn_nsub"])),
            }, 22),
        },
    }
    return primary, audit


def run_fixtures() -> int:
    t0 = time.perf_counter()
    passed = 0
    total = 0

    def check(name: str, cond: bool) -> None:
        nonlocal passed, total
        total += 1
        if cond:
            passed += 1
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}")

    with _fixture_toy_spec_ctx():
        p0, a0 = _make_clean_pair("calibration")

        # 01. Clean all 3 rows P3
        r1 = evaluate_m13_11(copy.deepcopy(p0), copy.deepcopy(a0), mode="calibration", expected_pin=SYNTH_PIN)
        check("01_clean_all_3_rows_p3", all(r1["rows"][k]["priority"] == 3 and r1["rows"][k]["gates"] == {"primary": True, "audit": True, "physical": True} for k in ALL_ROWS))

        # 02. Row 11 disc2 degeneracy fail isolated -> P1
        p, a = copy.deepcopy(p0), copy.deepcopy(a0)
        p["runs"]["row11"]["disc2_Y_336_k0"]["re"][1][2] = 0.55
        r = evaluate_m13_11(p, a, mode="calibration", expected_pin=SYNTH_PIN)
        check("02_row11_disc2_degeneracy_fail_p1_isolated", r["rows"]["row11"]["priority"] == 1 and r["rows"]["row9"]["priority"] == 3 and r["rows"]["row10"]["priority"] == 3)

        # 03. Row 11 AKO formula tamper -> P1
        p, a = copy.deepcopy(p0), copy.deepcopy(a0)
        p["runs"]["row11"]["ako_bundle_counts_M3_to_M8"][0]["n_modes"] += 1
        check("03_row11_ako_formula_tamper_p1", evaluate_m13_11(p, a, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row11"]["priority"] == 1)

        # 04. Row 11 missing disclosure -> P1
        p, a = copy.deepcopy(p0), copy.deepcopy(a0)
        p["runs"]["row11"]["disclosures"]["discrete_search_gt30_disclosed"] = False
        check("04_row11_missing_discrete_disclosure_p1", evaluate_m13_11(p, a, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row11"]["priority"] == 1)

        # 05. Row 11 inverted control fail -> P1
        p, a = copy.deepcopy(p0), copy.deepcopy(a0)
        p["runs"]["row11"]["p281_Y0_Tstar_Ng40"] = copy.deepcopy(p["runs"]["row11"]["p281_Y4_Tstar_Ng40"])
        check("05_row11_inverted_ctrl_fail_p1", evaluate_m13_11(p, a, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row11"]["priority"] == 1)

        # 06. Row 11 audit boundary 1e-6 & T_star disagree -> P2
        p, a1 = copy.deepcopy(p0), copy.deepcopy(a0)
        a1["runs"]["row11"]["p281_Y4_Tstar"]["re"][2][2] = M_MU_OVER_M_E_PDG * (19.1 + 0.8e-6)
        a2 = copy.deepcopy(a0)
        a2["runs"]["row11"]["p281_Y4_Tstar"]["re"][2][2] = M_MU_OVER_M_E_PDG * (19.1 + 2.0e-6)
        a3 = copy.deepcopy(a0)
        a3["runs"]["row11"]["T_star_analytic"] += 1e-4
        check(
            "06_row11_audit_boundary_1e-6_and_T_star_disagree",
            evaluate_m13_11(p, a1, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row11"]["priority"] == 3
            and evaluate_m13_11(p, a2, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row11"]["priority"] == 2
            and evaluate_m13_11(p, a3, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row11"]["priority"] == 2,
        )

        # 07. Row 11 clean holdout miss -> P4
        p, a = copy.deepcopy(p0), copy.deepcopy(a0)
        for k in ("p281_Y4_Tstar_Ng24", "p281_Y4_Tstar_Ng40"):
            p["runs"]["row11"][k]["re"][2][2] = M_MU_OVER_M_E_PDG * 25.0
        a["runs"]["row11"]["p281_Y4_Tstar"]["re"][2][2] = M_MU_OVER_M_E_PDG * 25.0
        r = evaluate_m13_11(p, a, mode="calibration", expected_pin=SYNTH_PIN)
        check("07_row11_clean_holdout_miss_p4", r["rows"]["row11"]["priority"] == 4 and "p281_holdout_r2_miss" in r["rows"]["row11"]["p4_reasons"])

        # 08. Row 11 nonzero J_CP -> P4
        p, a = copy.deepcopy(p0), copy.deepcopy(a0)
        U_cp, _ = _make_nufit_U_ref()
        S2 = np.diag([1.0, 226.0, 226.0 * 20.4])
        p["runs"]["row11"]["p283_Y2_Re_0p25"] = mat_to_dict(U_cp @ S2)
        a["runs"]["row11"]["p283_Y2_Re_0p25"] = mat_to_dict(U_cp @ S2)
        r = evaluate_m13_11(p, a, mode="calibration", expected_pin=SYNTH_PIN)
        check("08_row11_nonzero_jcp_p4", r["rows"]["row11"]["priority"] == 4 and "p283_single_higgs_jcp_zero_miss" in r["rows"]["row11"]["p4_reasons"])

        # 09. Row 9 nonzero Q_EM -> P1
        p, a = copy.deepcopy(p0), copy.deepcopy(a0)
        p["runs"]["row9"]["Q_EM_neutrinos"] = -1
        check("09_row9_nonzero_charge_p1", evaluate_m13_11(p, a, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row9"]["priority"] == 1)

        # 10. Row 9 Planck sum miss -> P4 (changing toy spec m1_eV inside _fixture_toy_spec_ctx!)
        with _fixture_toy_spec_ctx(m1_eV=0.05):
            p_pl, a_pl = _make_clean_pair("calibration")
            r = evaluate_m13_11(p_pl, a_pl, mode="calibration", expected_pin=SYNTH_PIN)
            check("10_row9_planck_sum_miss_p4", r["rows"]["row9"]["priority"] == 4 and "sum_mnu_planck_miss" in r["rows"]["row9"]["p4_reasons"])

        # 11. Row 9 wrong raw overlap ratio (s_nu3 != root of ov(s)/ov(0) = m3/m_tau) caught -> P1!
        p, a = copy.deepcopy(p0), copy.deepcopy(a0)
        p["runs"]["row9"]["nu_R1"] = _make_nu_rec(N=1201, s_override=7.05)
        p["runs"]["row9"]["nu_R2"] = _make_nu_rec(N=2401, s_override=7.05)
        a["runs"]["row9"]["s_nu3_over_w"] = 7.05
        check("11_row9_wrong_raw_overlap_equation_caught_p1", evaluate_m13_11(p, a, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row9"]["priority"] == 1)

        # 12. Row 9 R1 ODE residual fail, R2 copied to R1, unnormalized mode, wrong m1_eV -> P1!
        p_r1 = copy.deepcopy(p0)
        p_r1["runs"]["row9"]["nu_R1"]["fL"][600] += 0.05
        p_cp = copy.deepcopy(p0)
        p_cp["runs"]["row9"]["nu_R1"] = copy.deepcopy(p_cp["runs"]["row9"]["nu_R2"])
        p_un = copy.deepcopy(p0)
        p_un["runs"]["row9"]["nu_R2"]["fL"] = [v * 1.1 for v in p_un["runs"]["row9"]["nu_R2"]["fL"]]
        p_m1 = copy.deepcopy(p0)
        p_m1["runs"]["row9"]["nu_R2"]["m1_eV"] = 0.002
        check(
            "12_row9_r1_ode_res_r2_copy_unnorm_wrong_m1_all_p1",
            all(evaluate_m13_11(px, copy.deepcopy(a0), mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row9"]["priority"] == 1 for px in (p_r1, p_cp, p_un, p_m1)),
        )

        # 13. Row 10 unitarity fail & wrong audit U_pmns -> P1 / P2
        p, a = copy.deepcopy(p0), copy.deepcopy(a0)
        p["runs"]["row10"]["U_pmns"]["re"][0][0] += 1e-6
        a_noU = copy.deepcopy(a0)
        a_noU["runs"]["row10"].pop("U_pmns")
        check(
            "13_row10_unitarity_p1_and_missing_audit_U_p2",
            evaluate_m13_11(p, a, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row10"]["priority"] == 1
            and evaluate_m13_11(copy.deepcopy(p0), a_noU, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row10"]["priority"] == 2,
        )

        # 14. Row 10 R1 prop error fail & degenerate mut fail -> P1
        p_deg = copy.deepcopy(p0)
        p_deg["runs"]["row10"]["mutation_degenerate_atm"] = copy.deepcopy(p_deg["runs"]["row10"]["atm_R2"])
        p_r1e = copy.deepcopy(p0)
        p_r1e["runs"]["row10"]["atm_R1"]["P_tau"][10] += 5e-6
        p_r1e["runs"]["row10"]["atm_R1"]["P_mu"][10] -= 5e-6
        check(
            "14_row10_r1_prop_err_and_deg_mut_fail_p1",
            evaluate_m13_11(p_deg, copy.deepcopy(a0), mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row10"]["priority"] == 1
            and evaluate_m13_11(p_r1e, copy.deepcopy(a0), mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row10"]["priority"] == 1,
        )

        # 15. Row 10 P1 + P2 routes P1
        p, a = copy.deepcopy(p0), copy.deepcopy(a0)
        p["runs"]["row10"]["atm_R2"]["P_tau"][-1] += 1e-4
        a["runs"].pop("row10")
        check("15_row10_p1_plus_p2_routes_p1", evaluate_m13_11(p, a, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row10"]["priority"] == 1)

        # 16. Scale-aware 1e-10 relative summary tamper strictly scoped to row9 (siblings stay P3!)
        clean_sum = evaluate_m13_11(copy.deepcopy(p0), copy.deepcopy(a0), mode="calibration", expected_pin=SYNTH_PIN)
        t_sum = copy.deepcopy(clean_sum)
        t_sum["rows"]["row9"]["scalars"]["ode_residual_R2"] *= (1.0 + 1e-8)
        r = evaluate_m13_11(copy.deepcopy(p0), copy.deepcopy(a0), mode="calibration", expected_pin=SYNTH_PIN, summary=t_sum)
        check("16_summary_tamper_1e-10_strictly_per_row", r["rows"]["row9"]["priority"] == 2 and r["rows"]["row11"]["priority"] == 3 and r["rows"]["row10"]["priority"] == 3)

        # 17. Summary lean_ok / p2_reasons tamper caught -> P2
        s_lean = copy.deepcopy(clean_sum)
        s_lean["lean_ok"] = False
        s_p2 = copy.deepcopy(clean_sum)
        s_p2["rows"]["row10"]["p2_reasons"] = ["spurious"]
        r_sl = evaluate_m13_11(copy.deepcopy(p0), copy.deepcopy(a0), mode="calibration", expected_pin=SYNTH_PIN, summary=s_lean)
        r_sp = evaluate_m13_11(copy.deepcopy(p0), copy.deepcopy(a0), mode="calibration", expected_pin=SYNTH_PIN, summary=s_p2)
        check("17_summary_lean_ok_and_p2_reasons_tamper_caught", r_sl["rows"]["row11"]["priority"] == 2 and r_sp["rows"]["row10"]["priority"] == 2 and r_sp["rows"]["row11"]["priority"] == 3)

        # 18. Three-row independent isolation (P4, P2, P1)
        p, a = copy.deepcopy(p0), copy.deepcopy(a0)
        for k in ("p281_Y4_Tstar_Ng24", "p281_Y4_Tstar_Ng40"):
            p["runs"]["row11"][k]["re"][2][2] = M_MU_OVER_M_E_PDG * 25.0
        a["runs"]["row11"]["p281_Y4_Tstar"]["re"][2][2] = M_MU_OVER_M_E_PDG * 25.0
        a["runs"]["row9"]["s_nu3_over_w"] += 1e-4
        p["runs"]["row10"]["U_pmns"]["re"][0][0] = float("nan")
        r = evaluate_m13_11(p, a, mode="calibration", expected_pin=SYNTH_PIN)
        check("18_three_row_independent_isolation", r["rows"]["row11"]["priority"] == 4 and r["rows"]["row9"]["priority"] == 2 and r["rows"]["row10"]["priority"] == 1)

        # 19. Missing primary row sets affected row gates False
        p, a = copy.deepcopy(p0), copy.deepcopy(a0)
        p["metadata"]["complete"] = False
        p["runs"].pop("row9")
        r = evaluate_m13_11(p, a, mode="calibration", expected_pin=SYNTH_PIN)
        check("19_missing_primary_sets_gates_false", r["rows"]["row9"]["priority"] == 1 and r["rows"]["row9"]["gates"]["primary"] is False and r["rows"]["row9"]["gates"]["physical"] is False and r["rows"]["row11"]["priority"] == 3)

        # 20. Valid pre-armed partial interruption keeps completed sibling rows P3!
        p, a = copy.deepcopy(p0), copy.deepcopy(a0)
        p["metadata"]["complete"] = False
        p["metadata"]["finish_utc"] = None
        p["runs"]["row9"] = {"attempt_id": _synth_uuid(55), "launch_utc": "2026-12-28T00:05:05.000000Z", "finish_utc": None, "complete": False, "incomplete": True}
        p["runs"].pop("row10")
        r_part = evaluate_m13_11(p, a, mode="calibration", expected_pin=SYNTH_PIN)
        check(
            "20_partial_interruption_keeps_completed_rows_p3",
            r_part["rows"]["row11"]["priority"] == 3 and r_part["rows"]["row9"]["priority"] == 1 and r_part["rows"]["row10"]["priority"] == 1,
        )

        # 21. Missing audit_config rejected -> P2
        a_bad = copy.deepcopy(a0)
        a_bad["metadata"].pop("audit_config")
        r_ac = evaluate_m13_11(copy.deepcopy(p0), a_bad, mode="calibration", expected_pin=SYNTH_PIN)
        check("21_missing_audit_config_rejected_p2", all(r_ac["rows"][k]["priority"] == 2 for k in ALL_ROWS))

        # 22. Metadata-header-only relabel to registered on unchanged calibration payload rejected across ALL 3 rows!
        p_rel, a_rel = copy.deepcopy(p0), copy.deepcopy(a0)
        p_rel["metadata"]["mode"] = "registered"
        p_rel["metadata"]["rungs"] = copy.deepcopy(MODE_RUNGS["registered"])
        a_rel["metadata"]["mode"] = "registered"
        a_rel["metadata"]["audit_config"] = copy.deepcopy(MODE_AUDIT_CONFIG["registered"])
        r_rel = evaluate_m13_11(p_rel, a_rel, mode="registered", expected_pin=SYNTH_PIN)
        check("22_metadata_only_relabel_to_registered_rejected_all_3_rows", all(r_rel["rows"][k]["priority"] == 1 for k in ALL_ROWS))

        # 23. Audit-only per-run metadata mismatches scoped cleanly per row -> P2!
        a_m11 = copy.deepcopy(a0)
        a_m11["runs"]["row11"]["theta_lmax"] = 18
        a_m9 = copy.deepcopy(a0)
        a_m9["runs"]["row9"]["gh_order"] = 80
        a_m10 = copy.deepcopy(a0)
        a_m10["runs"]["row10"]["atm"]["cn_nsub"] = 256
        check(
            "23_audit_per_run_metadata_mismatch_scoped_p2",
            evaluate_m13_11(copy.deepcopy(p0), a_m11, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row11"]["priority"] == 2
            and evaluate_m13_11(copy.deepcopy(p0), a_m9, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row9"]["priority"] == 2
            and evaluate_m13_11(copy.deepcopy(p0), a_m10, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row10"]["priority"] == 2
            and evaluate_m13_11(copy.deepcopy(p0), a_m10, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row11"]["priority"] == 3,
        )

        # 24. Per-predicate opposite-side straddle on Row 9 -> P2
        p, a = copy.deepcopy(p0), copy.deepcopy(a0)
        a["runs"]["row9"]["sum_mnu_eV"] = 0.15
        check("24_per_predicate_opposite_side_straddle_p2", evaluate_m13_11(p, a, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row9"]["priority"] == 2)

        # 25. Strict RFC-8259 duplicate key & -Infinity rejected
        dup_ok = inf_ok = False
        try:
            strict_json_loads('{"k": 1, "k": 2}')
        except ValueError:
            dup_ok = True
        try:
            strict_json_loads('{"k": -Infinity}')
        except ValueError:
            inf_ok = True
        check("25_rfc8259_dup_key_and_neginf_rejected", dup_ok and inf_ok)

        # 26. Overflow-safe to_exact_int & is_finite_num on 10**310
        huge = 10**310
        check("26_overflow_safe_1e310_int", to_exact_int(huge) is None and is_finite_num(huge) is False and to_exact_int(16) == 16 and to_exact_int(True) is None)

        # 27. Hostile zero-matrix / zero-norm / extreme-value safety (zero crashes/NaNs!)
        p, a = copy.deepcopy(p0), copy.deepcopy(a0)
        p["runs"]["row11"]["p281_Y4_Tstar_Ng40"] = mat_to_dict(np.zeros((3, 3), dtype=np.complex128))
        p["runs"]["row9"]["nu_R2"]["fL"] = [0.0] * len(p["runs"]["row9"]["nu_R2"]["fL"])
        p["runs"]["row10"]["atm_R2"]["L_over_E"] = [0.0] * len(p["runs"]["row10"]["atm_R2"]["L_over_E"])
        r_h = evaluate_m13_11(p, a, mode="calibration", expected_pin=SYNTH_PIN)
        check("27_hostile_singular_zero_norm_safe", all(r_h["rows"][k]["priority"] == 1 for k in ALL_ROWS) and len(strict_json_dumps(r_h)) > 50)

        # 28. Pre-merge launch_utc violation -> P1
        r = evaluate_m13_11(copy.deepcopy(p0), copy.deepcopy(a0), mode="calibration", expected_pin=SYNTH_PIN, prereg_merge_utc="2026-12-28T01:00:00Z")
        check("28_first_attempt_premerge_launch_p1", all(r["rows"][k]["priority"] == 1 for k in ALL_ROWS))

        # 29. UUID attempt_id enforced per row
        p, a = copy.deepcopy(p0), copy.deepcopy(a0)
        p["runs"]["row11"]["attempt_id"] = "bad"
        a["runs"]["row10"]["attempt_id"] = "bad"
        r = evaluate_m13_11(p, a, mode="calibration", expected_pin=SYNTH_PIN)
        check("29_uuid_attempt_id_enforced", r["rows"]["row11"]["priority"] == 1 and r["rows"]["row10"]["priority"] == 2 and r["rows"]["row9"]["priority"] == 3)

        # 30. Metadata-only aborted_attempts allowlist
        p_ok, a = copy.deepcopy(p0), copy.deepcopy(a0)
        p_ok["aborted_attempts"]["row11"] = [{
            "attempt_id": _synth_uuid(90),
            "launch_utc": "2026-12-28T00:04:00.000000Z",
            "aborted_utc": "2026-12-28T00:04:10.000000Z",
            "complete": False,
            "incomplete": True,
            "hardware_interruption_recovery": True,
            "recovery_reason": "host_reboot",
        }]
        p_bad = copy.deepcopy(p_ok)
        p_bad["aborted_attempts"]["row11"][0]["T_star"] = 1.24
        check(
            "30_aborted_attempts_metadata_allowlist",
            evaluate_m13_11(p_ok, a, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row11"]["priority"] == 3
            and evaluate_m13_11(p_bad, a, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row11"]["priority"] == 1,
        )

        # 31. Chronological supplemental_repeats
        p_ok, a = copy.deepcopy(p0), copy.deepcopy(a0)
        p_ok["supplemental_repeats"]["row10"] = [{"attempt_id": _synth_uuid(91), "launch_utc": "2026-12-28T00:06:00.000000Z"}]
        p_bad = copy.deepcopy(p0)
        p_bad["supplemental_repeats"]["row10"] = [{"attempt_id": _synth_uuid(92), "launch_utc": "2026-12-28T00:04:00.000000Z"}]
        check(
            "31_supplemental_repeats_chronological",
            evaluate_m13_11(p_ok, a, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row10"]["priority"] == 3
            and evaluate_m13_11(p_bad, a, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row10"]["priority"] == 1,
        )

        # 32. Lean 4 receipt verification
        p_ax, a = copy.deepcopy(p0), copy.deepcopy(a0)
        p_ax["lean_receipt"]["theorem_axioms"][REQUIRED_LEAN_THEOREMS[0]] = ["propext", "badAxiom"]
        p_nl = copy.deepcopy(p0)
        p_nl["lean_receipt"]["verified_live"] = False
        check(
            "32_lean_receipt_custom_axiom_and_live_flag",
            evaluate_m13_11(p_ax, a, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row11"]["priority"] == 2
            and evaluate_m13_11(p_nl, a, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row11"]["priority"] == 2,
        )

        # 33. Mode / rung mismatch rejection
        r_mm = evaluate_m13_11(copy.deepcopy(p0), copy.deepcopy(a0), mode="registered", expected_pin=SYNTH_PIN)
        check("33_mode_and_rung_mismatch_rejected", all(r_mm["rows"][k]["priority"] == 1 for k in ALL_ROWS))

        # 34. Incomplete first attempt -> P1 isolated (and complete=True with incomplete row caught!)
        p, a = copy.deepcopy(p0), copy.deepcopy(a0)
        p["metadata"]["complete"] = False
        p["runs"]["row10"]["complete"] = False
        p["runs"]["row10"]["incomplete"] = True
        r = evaluate_m13_11(p, a, mode="calibration", expected_pin=SYNTH_PIN)
        p_bog = copy.deepcopy(p)
        p_bog["metadata"]["complete"] = True
        r_bog = evaluate_m13_11(p_bog, a, mode="calibration", expected_pin=SYNTH_PIN)
        check("34_incomplete_first_attempt_p1", r["rows"]["row10"]["priority"] == 1 and r["rows"]["row11"]["priority"] == 3 and r_bog["rows"]["row11"]["priority"] == 1)

        # 35. Row 10 wrong endpoint L_over_E[-1] rejected -> P1
        p = copy.deepcopy(p0)
        p["runs"]["row10"]["atm_R2"]["L_over_E"][-1] *= 0.9
        check("35_row10_endpoint_mismatch_p1", evaluate_m13_11(p, copy.deepcopy(a0), mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row10"]["priority"] == 1)

        # 36. Row 9 audit-only m1_eV mismatch -> P2 scoped
        a_m1 = copy.deepcopy(a0)
        a_m1["runs"]["row9"]["m1_eV"] = 0.002
        r36 = evaluate_m13_11(copy.deepcopy(p0), a_m1, mode="calibration", expected_pin=SYNTH_PIN)
        check("36_row9_audit_m1_mismatch_p2_scoped", r36["rows"]["row9"]["priority"] == 2 and r36["rows"]["row11"]["priority"] == 3)

        # 37-46. End-to-end CLI tests (gz receipt, literal null summary, P1-first over malformed audit/receipt/summary, substitution bypass, archive_binding tamper, corrupt gz)
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            p_raw = strict_json_dumps(p0).encode("utf-8")
            a_raw = strict_json_dumps(a0).encode("utf-8")
            p_gz = gzip.compress(p_raw)
            a_gz = gzip.compress(a_raw)
            p_path = tdp / "m13_11_primary_raw.json.gz"
            a_path = tdp / "m13_11_g_audit_raw.json.gz"
            p_path.write_bytes(p_gz)
            a_path.write_bytes(a_gz)
            rec_obj = {
                "v021_commit": V021_COMMIT,
                "solver_pin": SYNTH_PIN,
                "archive_commit": SYNTH_ARCHIVE,
                "files": {
                    "m13_11_primary_raw.json.gz": {"sha256": hashlib.sha256(p_gz).hexdigest(), "decompressed_sha256": hashlib.sha256(p_raw).hexdigest()},
                    "m13_11_g_audit_raw.json.gz": {"sha256": hashlib.sha256(a_gz).hexdigest(), "decompressed_sha256": hashlib.sha256(a_raw).hexdigest()},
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
            check("37_cli_gz_receipt_and_summary_clean_p3", rc_w == 0 and rc_r == 0 and rep_r["receipt_ok"] is True and all(rep_r["rows"][k]["priority"] == 3 for k in ALL_ROWS))

            # 38. Literal `null` summary rejected -> P2!
            null_sum = tdp / "null_summary.json"
            null_sum.write_text("null\n", encoding="utf-8")
            buf_n = io.StringIO()
            with redirect_stdout(buf_n):
                main(["--data-dir", str(tdp), "--receipt-json", str(rec_path), "--expected-pin", SYNTH_PIN, "--summary-json", str(null_sum), "--mode", "calibration", "--json"])
            rep_null = strict_json_loads(buf_n.getvalue())
            check("38_cli_literal_null_summary_rejected_p2", all(rep_null["rows"][k]["priority"] == 2 for k in ALL_ROWS))

            # 39. P1-first over malformed g_audit & malformed receipt (missing row9 stays P1!)
            p_miss = copy.deepcopy(p0)
            p_miss["metadata"]["complete"] = False
            p_miss["runs"].pop("row9")
            p_miss_path = tdp / "p_miss.json"
            p_miss_path.write_text(strict_json_dumps(p_miss), encoding="utf-8")
            bad_aud = tdp / "bad_audit.json"
            bad_aud.write_text("{broken_audit", encoding="utf-8")
            bad_rec = tdp / "bad_receipt.json"
            bad_rec.write_text("{broken_receipt", encoding="utf-8")
            buf_p1 = io.StringIO()
            with redirect_stdout(buf_p1):
                main(["--primary-json", str(p_miss_path), "--g-audit-json", str(bad_aud), "--receipt-json", str(bad_rec), "--expected-pin", SYNTH_PIN, "--mode", "calibration", "--json"])
            rep_p1 = strict_json_loads(buf_p1.getvalue())
            check("39_p1_first_over_malformed_audit_and_receipt", rep_p1["rows"]["row9"]["priority"] == 1 and rep_p1["rows"]["row11"]["priority"] == 2 and rep_p1["rows"]["row10"]["priority"] == 2)

            # 40. --primary-json substitution bypass caught -> P2
            evil_p = copy.deepcopy(p0)
            evil_p["runs"]["row9"]["mutation_coincident_overlap_ratio"] = 1.0 + 1e-14
            evil_path = tdp / "evil_primary.json"
            evil_path.write_text(strict_json_dumps(evil_p), encoding="utf-8")
            buf3 = io.StringIO()
            with redirect_stdout(buf3):
                main(["--data-dir", str(tdp), "--primary-json", str(evil_path), "--receipt-json", str(rec_path), "--expected-pin", SYNTH_PIN, "--summary-json", str(sum_path), "--mode", "calibration", "--json"])
            rep_sub = strict_json_loads(buf3.getvalue())
            check("40_primary_substitution_bypass_caught_p2", rep_sub["receipt_ok"] is False and all(rep_sub["rows"][k]["priority"] == 2 for k in ALL_ROWS))

            # 41. Omitting --receipt-json or --summary-json without --write-summary -> P2
            buf4 = io.StringIO()
            with redirect_stdout(buf4):
                main(["--data-dir", str(tdp), "--expected-pin", SYNTH_PIN, "--summary-json", str(sum_path), "--mode", "calibration", "--json"])
            rep_nr = strict_json_loads(buf4.getvalue())
            buf5 = io.StringIO()
            with redirect_stdout(buf5):
                main(["--data-dir", str(tdp), "--receipt-json", str(rec_path), "--expected-pin", SYNTH_PIN, "--mode", "calibration", "--json"])
            rep_ns = strict_json_loads(buf5.getvalue())
            check("41_omitting_receipt_or_summary_demotes_p2", all(rep_nr["rows"][k]["priority"] == 2 for k in ALL_ROWS) and all(rep_ns["rows"][k]["priority"] == 2 for k in ALL_ROWS))

            # 42. archive_binding tamper caught -> P2
            bad_sum = strict_json_loads(sum_path.read_text(encoding="utf-8"))
            bad_sum["archive_binding"]["archive_commit"] = "f" * 40
            bad_sum_path = tdp / "bad_summary.json"
            bad_sum_path.write_text(strict_json_dumps(bad_sum), encoding="utf-8")
            buf6 = io.StringIO()
            with redirect_stdout(buf6):
                main(["--data-dir", str(tdp), "--receipt-json", str(rec_path), "--expected-pin", SYNTH_PIN, "--summary-json", str(bad_sum_path), "--mode", "calibration", "--json"])
            rep_ab = strict_json_loads(buf6.getvalue())
            check("42_archive_binding_tamper_caught_p2", all(rep_ab["rows"][k]["priority"] == 2 for k in ALL_ROWS))

            # 43. Wrong --expected-pin vs receipt solver_pin -> P2
            buf7 = io.StringIO()
            with redirect_stdout(buf7):
                main(["--data-dir", str(tdp), "--receipt-json", str(rec_path), "--expected-pin", "9" * 40, "--summary-json", str(sum_path), "--mode", "calibration", "--json"])
            rep_wp = strict_json_loads(buf7.getvalue())
            check("43_wrong_expected_pin_caught_p2", rep_wp["receipt_ok"] is False and all(rep_wp["rows"][k]["priority"] == 2 for k in ALL_ROWS))

            # 44. Corrupt gzip/zlib stream handled cleanly
            bad_gz = tdp / "corrupt.json.gz"
            bad_gz.write_bytes(b"\x1f\x8b\x08\x00broken_zlib")
            buf8 = io.StringIO()
            with redirect_stdout(buf8):
                rc_gz = main(["--primary-json", str(bad_gz), "--g-audit-json", str(a_path), "--receipt-json", str(rec_path), "--expected-pin", SYNTH_PIN, "--mode", "calibration", "--write-summary", str(tdp / "u1.json")])
            check("44_corrupt_gzip_clean_exit", rc_gz != 0 and strict_json_loads(buf8.getvalue())["verdict"] == VERDICT_P1)

            # 45. NaN JSON handled cleanly via CLI
            bad_js = tdp / "nan.json"
            bad_js.write_text('{"x": NaN}', encoding="utf-8")
            buf9 = io.StringIO()
            with redirect_stdout(buf9):
                rc_nan = main(["--primary-json", str(bad_js), "--g-audit-json", str(a_path), "--receipt-json", str(rec_path), "--expected-pin", SYNTH_PIN, "--mode", "calibration", "--write-summary", str(tdp / "u2.json")])
            check("45_nan_json_clean_exit", rc_nan != 0 and strict_json_loads(buf9.getvalue())["verdict"] == VERDICT_P1)

            # 46. Malformed summary preserves P1-first routing (missing row10 stays P1, others P2!)
            p_m10 = copy.deepcopy(p0)
            p_m10["metadata"]["complete"] = False
            p_m10["runs"].pop("row10")
            p_m10_path = tdp / "p_m10.json"
            p_m10_path.write_text(strict_json_dumps(p_m10), encoding="utf-8")
            bad_sum2 = tdp / "bad_sum2.json"
            bad_sum2.write_text("{broken_summary", encoding="utf-8")
            buf10 = io.StringIO()
            with redirect_stdout(buf10):
                main(["--primary-json", str(p_m10_path), "--g-audit-json", str(a_path), "--receipt-json", str(rec_path), "--expected-pin", SYNTH_PIN, "--summary-json", str(bad_sum2), "--mode", "calibration", "--json"])
            rep_s2 = strict_json_loads(buf10.getvalue())
            check("46_malformed_summary_preserves_p1_first", rep_s2["rows"]["row10"]["priority"] == 1 and rep_s2["rows"]["row11"]["priority"] == 2)

        # 47-55. Targeted Marvin D17 entries 1455, 1459, 1462 exposing fixtures!
        # 47. entry_1455(2): terminal partial finish (complete=False with non-null finish_utc) scoped locally on BOTH primary & audit!
        p_tp, a_tp = copy.deepcopy(p0), copy.deepcopy(a0)
        p_tp["metadata"]["complete"] = False
        p_tp["metadata"]["finish_utc"] = "2026-12-28T00:05:25.000000Z"
        p_tp["runs"]["row9"] = {"attempt_id": _synth_uuid(71), "launch_utc": "2026-12-28T00:05:02.000000Z", "finish_utc": None, "complete": False, "incomplete": True}
        r_tp_p = evaluate_m13_11(p_tp, copy.deepcopy(a0), mode="calibration", expected_pin=SYNTH_PIN)
        a_tp["metadata"]["complete"] = False
        a_tp["metadata"]["finish_utc"] = "2026-12-28T00:05:26.000000Z"
        a_tp["runs"]["row10"] = {"attempt_id": _synth_uuid(72), "launch_utc": "2026-12-28T00:05:03.000000Z", "finish_utc": None, "complete": False, "incomplete": True}
        r_tp_a = evaluate_m13_11(copy.deepcopy(p0), a_tp, mode="calibration", expected_pin=SYNTH_PIN)
        check(
            "47_entry1455_terminal_partial_finish_scoped_locally",
            r_tp_p["rows"]["row9"]["priority"] == 1 and r_tp_p["rows"]["row11"]["priority"] == 3 and r_tp_p["rows"]["row10"]["priority"] == 3
            and r_tp_a["rows"]["row10"]["priority"] == 2 and r_tp_a["rows"]["row11"]["priority"] == 3 and r_tp_a["rows"]["row9"]["priority"] == 3,
        )

        # 48. entry_1455(3): bare abort missing aborted_utc / incomplete / recovery_reason, or bad chronology rejected!
        p_bare = copy.deepcopy(p0)
        p_bare["aborted_attempts"]["row11"] = [{"attempt_id": _synth_uuid(73), "launch_utc": "2026-12-28T00:04:00.000000Z", "complete": False, "hardware_interruption_recovery": True}]
        p_chron = copy.deepcopy(p0)
        p_chron["aborted_attempts"]["row11"] = [{
            "attempt_id": _synth_uuid(74), "launch_utc": "2026-12-28T00:04:00.000000Z", "aborted_utc": "2026-12-28T00:09:00.000000Z",
            "complete": False, "incomplete": True, "hardware_interruption_recovery": True, "recovery_reason": "oom_kill",
        }]
        check(
            "48_entry1455_bare_abort_and_bad_chronology_rejected",
            evaluate_m13_11(p_bare, copy.deepcopy(a0), mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row11"]["priority"] == 1
            and evaluate_m13_11(p_chron, copy.deepcopy(a0), mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row11"]["priority"] == 1,
        )

        # 49. entry_1459: left-rotate toy audit p283_Y2_Re_0p25 by real 1-2 rotation 5e-5 rad -> caught P2!
        a_rot = copy.deepcopy(a0)
        Y2_25 = as_complex_matrix(a_rot["runs"]["row11"]["p283_Y2_Re_0p25"], (3, 3))
        assert Y2_25 is not None
        th = 5.0e-5
        R12_eps = np.array([[math.cos(th), math.sin(th), 0.0], [-math.sin(th), math.cos(th), 0.0], [0.0, 0.0, 1.0]], dtype=np.complex128)
        a_rot["runs"]["row11"]["p283_Y2_Re_0p25"] = mat_to_dict(R12_eps @ Y2_25)
        r49 = evaluate_m13_11(copy.deepcopy(p0), a_rot, mode="calibration", expected_pin=SYNTH_PIN)
        check("49_entry1459_audit_Re0p25_5e-5_rotation_caught_p2", r49["rows"]["row11"]["priority"] == 2 and r49["rows"]["row9"]["priority"] == 3)

        # 50. entry_1459: zero disc2_Y_336_k0 matrix fails nontrivial scale check -> P1!
        p_z2 = copy.deepcopy(p0)
        p_z2["runs"]["row11"]["disc2_Y_336_k0"] = mat_to_dict(np.zeros((3, 3), dtype=np.complex128))
        check("50_entry1459_zero_disc2_matrix_caught_p1", evaluate_m13_11(p_z2, copy.deepcopy(a0), mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row11"]["priority"] == 1)

        # 51. entry_1459: 0-param tau=i*sqrt(3/2) audit disagree (P2) & P283 coarse grid mismatch (P1) caught!
        a_alg = copy.deepcopy(a0)
        a_alg["runs"]["row11"]["p281_Y4_tau_alg"]["re"][2][2] *= 1.01
        p_cg = copy.deepcopy(p0)
        p_cg["runs"]["row11"]["p283_Y2_Re_0p00_Ng24"] = mat_to_dict(np.diag([1.0, 226.0, 226.0 * 20.4]).astype(np.complex128))
        check(
            "51_entry1459_tau_alg_and_p283_coarse_disagree_caught",
            evaluate_m13_11(copy.deepcopy(p0), a_alg, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row11"]["priority"] == 2
            and evaluate_m13_11(p_cg, copy.deepcopy(a0), mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row11"]["priority"] == 1,
        )

        # 52. entry_1462: Row 9 audit sum_mnu_eV=-7 AND noncancelled GH overlap mismatch caught -> P2!
        a_neg7 = copy.deepcopy(a0)
        a_neg7["runs"]["row9"]["sum_mnu_eV"] = -7.0
        a_gh = copy.deepcopy(a0)
        a_gh["runs"]["row9"]["ov_abs_0_gh"] *= 1.01
        check(
            "52_entry1462_row9_audit_sum_neg7_and_gh_abs_overlap_caught_p2",
            evaluate_m13_11(copy.deepcopy(p0), a_neg7, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row9"]["priority"] == 2
            and evaluate_m13_11(copy.deepcopy(p0), a_gh, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row9"]["priority"] == 2,
        )

        # 53. entry_1462: Row 10 degenerate trace P_e[:]=1 alongside P_mu=1 caught -> P1!
        p_pe1 = copy.deepcopy(p0)
        p_pe1["runs"]["row10"]["mutation_degenerate_atm"]["P_e"] = [1.0] * len(p_pe1["runs"]["row10"]["mutation_degenerate_atm"]["P_e"])
        check("53_entry1462_row10_degenerate_Pe1_alongside_Pmu1_caught_p1", evaluate_m13_11(p_pe1, copy.deepcopy(a0), mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row10"]["priority"] == 1)

        # 54. entry_1462: Row 10 quadratic L/E grid x = x_end * linspace(0,1,n)^2 with exact probs caught -> P1 & P2!
        U_ref, _ = _make_nufit_U_ref()
        dm_phys = np.array([0.0, DM21_SQ_REF, DM31_SQ_REF], dtype=np.float64)
        psi_e = np.array([1.0, 0.0, 0.0], dtype=np.complex128)
        osc_n = int(_ACTIVE_SPEC["osc_n_pts"])
        x_quad = LE_SOL_REF * (np.linspace(0.0, 1.0, osc_n) ** 2)
        c0_q = U_ref.conj().T @ psi_e
        probs_q = np.abs(U_ref @ (np.exp(-1j * PMNS_CONV * np.outer(dm_phys, x_quad)) * c0_q[:, None])) ** 2
        rungs_c = _ACTIVE_SPEC["mode_rungs"]["calibration"]
        aud_c = _ACTIVE_SPEC["mode_audit_config"]["calibration"]
        p_q, a_q = copy.deepcopy(p0), copy.deepcopy(a0)
        for key, rt_v, at_v in (("sol_R1", float(rungs_c["ode_rtol"][0]), float(rungs_c["ode_atol"][0])), ("sol_R2", float(rungs_c["ode_rtol"][1]), float(rungs_c["ode_atol"][1]))):
            p_q["runs"]["row10"][key] = {"solver_method": "DOP853", "rtol": rt_v, "atol": at_v, "L_over_E": x_quad.tolist(), "P_e": probs_q[0].tolist(), "P_mu": probs_q[1].tolist(), "P_tau": probs_q[2].tolist()}
        a_q["runs"]["row10"]["sol"] = {"solver_method": "pade22_crank_nicolson", "cn_nsub": int(aud_c["cn_nsub"]), "L_over_E": x_quad.tolist(), "P_e": probs_q[0].tolist(), "P_mu": probs_q[1].tolist(), "P_tau": probs_q[2].tolist()}
        check(
            "54_entry1462_row10_quadratic_solar_grid_caught_p1_and_p2",
            evaluate_m13_11(p_q, a_q, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row10"]["priority"] == 1
            and evaluate_m13_11(copy.deepcopy(p0), a_q, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row10"]["priority"] == 2,
        )

        # 55. entry_1462: finite U_pmns.re[0][0] = 1e308 routes cleanly to local P1 with JSON-safe output (zero ValueError!)
        p_308 = copy.deepcopy(p0)
        p_308["runs"]["row10"]["U_pmns"]["re"][0][0] = 1.0e308
        r55 = evaluate_m13_11(p_308, copy.deepcopy(a0), mode="calibration", expected_pin=SYNTH_PIN)
        js55 = strict_json_dumps(r55)
        check(
            "55_entry1462_row10_U_pmns_1e308_overflow_json_safe_p1",
            r55["rows"]["row10"]["priority"] == 1 and r55["rows"]["row11"]["priority"] == 3 and r55["rows"]["row9"]["priority"] == 3 and len(js55) > 50,
        )

        # 56. entry_1470: Row 9 coincident_control perturbed profile f*(1+1e-6*y^2) (ratio-1=-1.51e-7) & mu=0 both caught -> P1!
        p_cp = copy.deepcopy(p0)
        cy_arr = np.asarray(p_cp["runs"]["row9"]["coincident_control"]["y_grid"], dtype=np.float64)
        f_pert = np.asarray(p_cp["runs"]["row9"]["coincident_control"]["fL"], dtype=np.float64) * (1.0 + 1.0e-6 * (cy_arr ** 2))
        n_fp = _trapz(f_pert * f_pert, cy_arr)
        assert n_fp is not None
        f_pert = f_pert / math.sqrt(n_fp)
        p_cp["runs"]["row9"]["coincident_control"]["fL"] = f_pert.tolist()
        p_cp["runs"]["row9"]["coincident_control"]["fN"] = f_pert.tolist()
        p_mu0 = copy.deepcopy(p0)
        p_mu0["runs"]["row9"]["coincident_control"]["mu"] = 0.0
        check(
            "56_entry1470_row9_coinc_ctrl_perturb_and_mu0_caught_p1",
            evaluate_m13_11(p_cp, copy.deepcopy(a0), mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row9"]["priority"] == 1
            and evaluate_m13_11(p_mu0, copy.deepcopy(a0), mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row9"]["priority"] == 1,
        )

        # 57. entry_1470: Row 11 P278 swapped or equalized s_mu_over_w / s_e_over_w & nonzero s_tau_over_w caught -> P1!
        p_sw = copy.deepcopy(p0)
        c_sw = p_sw["runs"]["row11"]["p278_lepton_comparator"]
        c_sw["s_mu_over_w"], c_sw["s_e_over_w"] = c_sw["s_e_over_w"], c_sw["s_mu_over_w"]
        p_eq = copy.deepcopy(p0)
        p_eq["runs"]["row11"]["p278_lepton_comparator"]["s_e_over_w"] = p_eq["runs"]["row11"]["p278_lepton_comparator"]["s_mu_over_w"]
        p_st = copy.deepcopy(p0)
        p_st["runs"]["row11"]["p278_lepton_comparator"]["s_tau_over_w"] = 0.1
        check(
            "57_entry1470_row11_p278_swapped_equal_or_nonzero_stau_caught_p1",
            all(evaluate_m13_11(px, copy.deepcopy(a0), mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row11"]["priority"] == 1 for px in (p_sw, p_eq, p_st)),
        )

    dt = time.perf_counter() - t0
    print(f"\nM13.11 Fixtures: {passed}/{total} PASS ({dt:.3f} s)")
    return 0 if passed == total else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="M13.11 Hardened Standalone Raw-Series Replay Verifier")
    ap.add_argument("--run-fixtures", "--self-test", dest="run_fixtures", action="store_true", help="Run 100% synthetic/disjoint mutation fixture suite")
    ap.add_argument("--data-dir", type=Path, help="Archive directory containing m13_11_primary_raw.json[.gz] and m13_11_g_audit_raw.json[.gz]")
    ap.add_argument("--primary-json", type=Path, help="Primary solver raw JSON(.gz) bound directly to receipt slot")
    ap.add_argument("--g-audit-json", "--audit-json", dest="g_audit_json", type=Path, help="Independent G_audit raw JSON(.gz) bound directly to receipt slot")
    ap.add_argument("--receipt-json", type=Path, help="Required SHA-256 receipt JSON verifying decompressed bytes, archive_commit & solver_pin")
    ap.add_argument("--summary-json", type=Path, help="Required summary JSON to cross-check (required unless --write-summary is given)")
    ap.add_argument("--expected-pin", type=str, help="Mandatory 40-hex solver_pin SHA anchored to openwave-m13-11-pin-v4")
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

    prim_path = args.primary_json if args.primary_json is not None else resolve_archive_file(args.data_dir, "m13_11_primary_raw")
    aud_path = args.g_audit_json if args.g_audit_json is not None else (resolve_archive_file(args.data_dir, "m13_11_g_audit_raw") if args.data_dir is not None else None)

    def _try_load(p: Path) -> tuple[bool, Any, tuple[str, str] | None, str | None]:
        try:
            obj, raw_b, dec_b = read_json_single_pass(p)
            return True, obj, (hashlib.sha256(raw_b).hexdigest(), hashlib.sha256(dec_b).hexdigest()), None
        except (OSError, UnicodeDecodeError, ValueError, json.JSONDecodeError, gzip.BadGzipFile, zlib.error, EOFError) as exc:
            return False, None, None, f"{type(exc).__name__}:{exc}"

    ok_p, primary, prim_hashes, p_err = _try_load(prim_path)
    if not ok_p:
        print(strict_json_dumps({"task": "M13.11", "error_source": "primary", "verdict": VERDICT_P1, "error": p_err}))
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
                audit_slot_name=aud_path.name if aud_path is not None else "m13_11_g_audit_raw.json",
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
    res = evaluate_m13_11(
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
