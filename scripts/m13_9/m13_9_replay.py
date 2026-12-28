#!/usr/bin/env python3
"""
M13.9 Hardened Standalone Raw-Series Replay & Exposing Mutation Suite
(Rows 26, 27, 19, 28 on pinned v0.2.1 @ 5f409928: P274/0002, P275/0001-0002, P282).

Hardened gold-standard verifier:
- Stdlib + NumPy ONLY (zero SciPy dependency); single-thread BLAS pinned before NumPy import.
- Strict RFC-8259 JSON parser rejecting NaN/Infinity AND duplicate keys via object_pairs_hook;
  clean error reporting on malformed JSON, bad gzip, zlib/EOF/OSError (zero raw tracebacks).
- Overflow-safe to_exact_int (abs <= 10**18) and finite-safe numeric/division/exp/polyfit guards
  (zero ZeroDivisionError, OverflowError, or NaN in strict_json_dumps).
- Single-read decompressed-byte SHA-256 receipt binding directly to the parsed primary and
  g_audit payloads (zero --primary-json / --g-audit-json substitution bypass), separating
  archive_commit from mandatory --expected-pin <40-hex> anchored to openwave-m13-9-pin.
- Mandatory --receipt-json and --summary-json (omitting either without --write-summary -> P2),
  scale-aware 1e-10 relative summary verification + archive_binding, and strict per-row failure
  scoping (a row-specific summary or G_audit defect demotes ONLY the affected row).
- Strict UUID v4 attempt_id, ISO-8601 UTC chronology, metadata-only aborted_attempts allowlist,
  chronological supplemental_repeats check, and live Lean 4.37.1 axiom-receipt verification.
- 100% purely synthetic/disjoint --run-fixtures suite (34 targeted fixtures; ZERO real
  registered subproblems evaluated).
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
from contextlib import redirect_stdout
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
from typing import Any
import uuid
import zlib

import numpy as np

SCHEMA_VERSION = "m13_9_v1"
VERDICT_P1 = "INCONCLUSIVE — NUMERICS"
VERDICT_P2 = "AUDIT CONFLICT — UNRESOLVED"
VERDICT_P3 = "PASSES ON P274/P275 BENCHMARK (SUPPLIED-ACTION SCOPE)"
VERDICT_P4 = "HONEST NEGATIVE / GATE MISS"

V021_COMMIT = "5f409928a37a2bb99b100a798d293ae198895e66"
ALL_ROWS = ("row26", "row27", "row19", "row28")
ROW_NUM = {"row26": 26, "row27": 27, "row19": 19, "row28": 28}

CHI_CONF_REF = (12.0 / 10.0) / (420.0 ** 2)
P266_LOS_PROXY = 8.625e-6
CASSINI_2SIGMA = 2.3e-5
GM_OVER_B_REF = 2.0e-6
OMEGA_M0_REF = 0.315
EXPECTED_REDSHIFTS = [0.0, 0.5, 1.0, 2.0, 5.0, 10.0]
EXPECTED_FPI_SCAN = [0.2, 0.5, 1.0, 2.0, 5.0]
FM2_TO_CM2 = 1.0e-26
GEV_TO_G = 1.78266192e-24
HBAR_C_GEV_FM = 0.1973269804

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
    if not is_finite_num(x):
        return None
    return float(x)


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
    xm = float(np.mean(x))
    ym = float(np.mean(y))
    dx = x - xm
    dy = y - ym
    denom = float(np.dot(dx, dx))
    if not math.isfinite(denom) or denom <= 1e-300:
        return None
    num = float(np.dot(dx, dy))
    return safe_div(num, denom)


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
    """Single-read loader returning (parsed_obj, raw_bytes, decompressed_bytes)."""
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
# Provenance, Lean 4, Receipt & Summary Verification
# ---------------------------------------------------------------------------
def _rungs_match(actual: Any, expected: dict[str, Any]) -> bool:
    if not isinstance(actual, dict):
        return False
    for k, exp_v in expected.items():
        if k not in actual:
            return False
        act_v = actual[k]
        if isinstance(exp_v, list):
            if not isinstance(act_v, list) or len(act_v) != len(exp_v):
                return False
            for a, e in zip(act_v, exp_v):
                af, ef = safe_float(a), safe_float(e)
                if af is None or ef is None:
                    return False
                scale = max(abs(af), abs(ef), 1e-30)
                if abs(af - ef) > 1e-9 * scale:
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
    """Validate top-level metadata, per-row attempt UUID/UTC, aborted_attempts & supplemental_repeats."""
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
    if meta.get("complete") is not True:
        shared_errs.append(f"{expected_role}_metadata_incomplete")

    t_launch = parse_utc_iso8601(meta.get("launch_utc"))
    t_finish = parse_utc_iso8601(meta.get("finish_utc"))
    if t_launch is None:
        shared_errs.append(f"{expected_role}_invalid_launch_utc")
    if t_finish is None:
        shared_errs.append(f"{expected_role}_invalid_finish_utc")
    if t_launch is not None and t_finish is not None and t_launch > t_finish:
        shared_errs.append(f"{expected_role}_launch_after_finish")

    t_merge: datetime | None = None
    if prereg_merge_utc is not None:
        t_merge = parse_utc_iso8601(prereg_merge_utc)
        if t_merge is None:
            shared_errs.append(f"{expected_role}_invalid_prereg_merge_utc")
        elif t_launch is not None and t_launch < t_merge:
            shared_errs.append(f"{expected_role}_launched_before_prereg_merge")

    if expected_role == "primary":
        if not _rungs_match(meta.get("rungs"), MODE_RUNGS[expected_mode]):
            shared_errs.append(f"{expected_role}_rungs_mismatch_{expected_mode}")

    runs = doc.get("runs")
    scored_dts: dict[str, datetime] = {}
    if not isinstance(runs, dict):
        shared_errs.append(f"{expected_role}_missing_runs_map")
    else:
        for rk in ALL_ROWS:
            rec = runs.get(rk)
            if not isinstance(rec, dict):
                per_row_errs[rk].append(f"{expected_role}_missing_run:{rk}")
                continue
            if not is_valid_uuid(rec.get("attempt_id")):
                per_row_errs[rk].append(f"{expected_role}_invalid_uuid:{rk}")
            if rec.get("complete") is not True or rec.get("incomplete") is not False:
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
    rc = to_exact_int(lr.get("returncode"))
    if rc != 0:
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
    """Bind exact single-read raw & decompressed bytes directly to receipt slots (zero substitution bypass)."""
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
            if isinstance(k, str) and (k == f"{role_prefix}.json" or k == f"{role_prefix}.json.gz" or k.endswith(f"/{role_prefix}.json") or k.endswith(f"/{role_prefix}.json.gz")):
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
    """Scale-aware 1e-10 relative summary verification with strict per-row failure scoping."""
    shared_errs: list[str] = []
    per_row_errs: dict[str, list[str]] = {rk: [] for rk in ALL_ROWS}

    if not isinstance(summary, dict):
        return ["summary_not_dict"], per_row_errs
    if summary.get("schema_version") != SCHEMA_VERSION:
        shared_errs.append("summary_schema_version_mismatch")
    if summary.get("mode") != base_res["mode"]:
        shared_errs.append("summary_mode_mismatch")
    if summary.get("v021_commit") != V021_COMMIT:
        shared_errs.append("summary_v021_commit_mismatch")
    if summary.get("archive_binding") != base_res["archive_binding"]:
        shared_errs.append("summary_archive_binding_mismatch")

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
        if sr.get("p1_reasons") != br["p1_reasons"] or sr.get("p4_reasons") != br["p4_reasons"]:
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


def _fit_gem_omega_and_speed_drift(trace: Any) -> tuple[bool, float, float, str]:
    if not isinstance(trace, dict):
        return False, 0.0, 0.0, "missing_gem_trace"
    ts = as_finite_array(trace.get("t"), min_len=21)
    vx = as_finite_array(trace.get("vx"), min_len=21)
    vy = as_finite_array(trace.get("vy"), min_len=21)
    B0 = safe_float(trace.get("B0"))
    if ts is None or vx is None or vy is None or B0 is None or B0 <= 0.0:
        return False, 0.0, 0.0, "bad_gem_arrays"
    if not (len(ts) == len(vx) == len(vy)):
        return False, 0.0, 0.0, "gem_len_mismatch"
    if not bool(np.all(np.diff(ts) > 0.0)):
        return False, 0.0, 0.0, "gem_nonmonotonic_t"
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


def _evaluate_row26(
    sec: Any,
    aud: Any,
    p1_init: list[str],
    p2_init: list[str],
) -> dict[str, Any]:
    p1 = list(p1_init)
    p2 = list(p2_init)
    p4: list[str] = []
    scalars: dict[str, Any] = {}

    if not isinstance(sec, dict):
        return _route_verdict(26, p1 + ["missing_row26"], p2, [], {})

    disc = sec.get("disclosures")
    if not (isinstance(disc, dict) and disc.get("supplied_gravity_action_disclosed") is True and disc.get("G_N_supplied_not_derived") is True):
        p1.append("missing_row26_disclosures")

    cr_p = safe_float(sec.get("CR_plus_conformal"))
    cr_m = safe_float(sec.get("CR_minus_mirror"))
    lam_ratio = safe_float(sec.get("Lambda_minus_over_Lambda_plus"))
    chi_conf: float | None = None
    if cr_p is None or cr_m is None or lam_ratio is None or cr_p <= 0.0 or abs(lam_ratio) > 1e100:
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

    r_arr = as_finite_array(sec.get("static_r"), min_len=4)
    phi_arr = as_finite_array(sec.get("static_Phi"), min_len=4)
    pot_slope: float | None = None
    if r_arr is None or phi_arr is None or len(r_arr) != len(phi_arr) or not bool(np.all(r_arr > 0.0)) or not bool(np.all(phi_arr < 0.0)):
        p1.append("bad_static_potential_arrays")
    else:
        pot_slope = safe_linfit_slope(np.log(r_arr), np.log(np.abs(phi_arr)))
        if pot_slope is None:
            p1.append("static_potential_slope_fail")
        else:
            scalars["static_potential_slope"] = pot_slope

    ok1, g1, drift1, msg1 = _fit_gem_omega_and_speed_drift(sec.get("gem_R1"))
    ok2, g2, drift2, msg2 = _fit_gem_omega_and_speed_drift(sec.get("gem_R2"))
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

    mut_inv_ratio = safe_float(sec.get("mutation_inverted_Lambda_ratio"))
    if mut_inv_ratio is None or cr_p is None or cr_m is None or cr_p <= 0.0 or abs(mut_inv_ratio) > 1e100:
        p1.append("missing_inverted_ratio_mutation")
    else:
        q = safe_div(cr_m, cr_p)
        chi_mut = q * (mut_inv_ratio * mut_inv_ratio) if q is not None else None
        if chi_mut is None or not math.isfinite(chi_mut):
            p1.append("inverted_ratio_mutation_overflow")
        else:
            scalars["chi_mutation_inverted"] = chi_mut
            if chi_mut <= 1e5:
                p1.append(f"inverted_ratio_mutation_failed_to_expose({chi_mut:.3e})")

    okm, gm, _, msgm = _fit_gem_omega_and_speed_drift(sec.get("mutation_gem_g2"))
    if not okm:
        p1.append(f"mutation_gem_g2:{msgm}")
    else:
        scalars["gem_mutation_g2"] = gm
        if abs(gm - 4.0) / 4.0 < 0.49:
            p1.append(f"gem_g2_mutation_failed_to_expose({gm:.4f})")

    def phys_preds(chi_v: float | None, slope_v: float | None, gem_v: float | None) -> dict[str, bool]:
        return {
            "chi_conformal_window": bool(chi_v is not None and abs(chi_v - CHI_CONF_REF) <= 1e-11 and chi_v < P266_LOS_PROXY),
            "newton_1_over_r_slope": bool(slope_v is not None and abs(slope_v + 1.0) <= 1e-4),
            "gem_factor_4": bool(gem_v is not None and abs(gem_v - 4.0) <= 1e-5),
        }

    p_preds = phys_preds(chi_conf, pot_slope, g2 if ok2 else None)
    for pk, pv in p_preds.items():
        if not pv:
            p4.append(f"{pk}_miss")

    if not isinstance(aud, dict):
        p2.append("missing_row26_g_audit")
    else:
        oka, ga, drifta, msga = _fit_gem_omega_and_speed_drift(aud.get("gem_trace"))
        ra = as_finite_array(aud.get("static_r"), min_len=4)
        phia = as_finite_array(aud.get("static_Phi"), min_len=4)
        chi_a = safe_float(aud.get("chi_conformal"))
        chi_a_f = chi_a if chi_a is not None else chi_conf
        if not oka or ra is None or phia is None or len(ra) != len(phia) or not bool(np.all(ra > 0.0)) or not bool(np.all(phia < 0.0)):
            p2.append(f"row26_audit_invalid({msga})")
        elif drifta > 1e-11:
            p2.append(f"row26_audit_drift_fail({drifta:.3e})")
        else:
            slope_a = safe_linfit_slope(np.log(ra), np.log(np.abs(phia)))
            if slope_a is None:
                p2.append("row26_audit_slope_fail")
            else:
                scalars["audit_gem_factor"] = ga
                scalars["audit_static_slope"] = slope_a
                if chi_conf is not None and chi_a_f is not None and abs(chi_a_f - chi_conf) > 1e-11:
                    p2.append(f"row26_audit_chi_disagree({abs(chi_a_f - chi_conf):.3e})")
                if ok2 and abs(ga - g2) > 1e-5:
                    p2.append(f"row26_audit_gem_disagree({abs(ga - g2):.3e})")
                if pot_slope is not None and abs(slope_a - pot_slope) > 1e-5:
                    p2.append(f"row26_audit_slope_disagree({abs(slope_a - pot_slope):.3e})")
                a_preds = phys_preds(chi_a_f, slope_a, ga)
                for pk in p_preds:
                    if a_preds[pk] != p_preds[pk]:
                        p2.append(f"row26_audit_opposite_side:{pk}")

    return _route_verdict(26, p1, p2, p4, scalars)


def _recompute_optics_from_raw(rec: Any) -> tuple[bool, dict[str, float], str]:
    if not isinstance(rec, dict):
        return False, {}, "missing_optics_record"
    chi_f = safe_float(rec.get("chi"))
    GM_f = safe_float(rec.get("GM"))
    b_f = safe_float(rec.get("b_imp"))
    rmin_f = safe_float(rec.get("r_min"))
    Smax_f = safe_float(rec.get("S_max"))
    p1_f = safe_float(rec.get("Phi_r1"))
    p2_f = safe_float(rec.get("Phi_r2"))
    th = as_finite_array(rec.get("theta_grid"), min_len=21)
    phi_cum = as_finite_array(rec.get("phi_cumulative"), min_len=21)
    s_grid = as_finite_array(rec.get("shapiro_s_grid"), min_len=21)
    dt_cum = as_finite_array(rec.get("shapiro_dt_cumulative"), min_len=21)
    if any(v is None for v in (chi_f, GM_f, b_f, rmin_f, Smax_f, p1_f, p2_f)):
        return False, {}, "nonfinite_optics_scalars"
    assert chi_f is not None and GM_f is not None and b_f is not None and rmin_f is not None and Smax_f is not None and p1_f is not None and p2_f is not None
    if th is None or phi_cum is None or s_grid is None or dt_cum is None:
        return False, {}, "bad_optics_arrays"
    if len(th) != len(phi_cum) or len(s_grid) != len(dt_cum):
        return False, {}, "optics_len_mismatch"
    if not (bool(np.all(np.diff(th) > 0.0)) and bool(np.all(np.diff(s_grid) > 0.0))):
        return False, {}, "optics_nonmonotonic_grid"
    if abs(float(th[-1]) - 0.5 * math.pi) > 1e-6 or abs(float(s_grid[-1]) - Smax_f) > 1e-6:
        return False, {}, "optics_endpoint_mismatch"
    if GM_f <= 0.0 or b_f <= 0.0 or rmin_f <= 0.0 or Smax_f <= 0.0 or chi_f < 0.0:
        return False, {}, "nonpositive_optics_scale"
    gm_over_b = safe_div(GM_f, b_f)
    if gm_over_b is None or abs(gm_over_b - GM_OVER_B_REF) > 1e-12:
        return False, {}, "optics_gm_over_b_mismatch"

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
        "delta_theta": delta_theta,
        "rel_diff_gr": rel_diff_gr,
        "gamma_eff": gamma_eff,
        "gamma_minus_1": gamma_eff - 1.0,
        "shapiro_excess": dt_excess,
        "shapiro_rel_err": shapiro_rel_err,
        "redshift_rel_err": redshift_rel_err,
    }, "ok"


def _evaluate_row27(sec: Any, aud: Any, p1_init: list[str], p2_init: list[str]) -> dict[str, Any]:
    p1 = list(p1_init)
    p2 = list(p2_init)
    p4: list[str] = []
    scalars: dict[str, Any] = {}

    if not isinstance(sec, dict):
        return _route_verdict(27, p1 + ["missing_row27"], p2, [], {})

    disc = sec.get("disclosures")
    if not (isinstance(disc, dict) and disc.get("supplied_bimetric_exterior_disclosed") is True):
        p1.append("missing_row27_disclosures")

    ok1, d1, m1 = _recompute_optics_from_raw(sec.get("optics_R1"))
    ok2, d2, m2 = _recompute_optics_from_raw(sec.get("optics_R2"))
    if not ok1:
        p1.append(f"optics_R1:{m1}")
    if not ok2:
        p1.append(f"optics_R2:{m2}")
    if ok1 and ok2:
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

    okm, dm, mm = _recompute_optics_from_raw(sec.get("mutation_vdvz"))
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
            "redshift_1pn": d["redshift_rel_err"] <= 1e-5,
        }

    p_preds: dict[str, bool] | None = None
    if ok2:
        p_preds = phys_preds(d2)
        for pk, pv in p_preds.items():
            if not pv:
                p4.append(f"{pk}_miss")

    oka, da, ma = _recompute_optics_from_raw(aud)
    if not oka:
        p2.append(f"row27_audit_invalid:{ma}")
    elif ok2 and p_preds is not None:
        scalars["audit_delta_theta"] = da["delta_theta"]
        scalars["audit_shapiro_excess"] = da["shapiro_excess"]
        rel_th = safe_div(abs(da["delta_theta"] - d2["delta_theta"]), abs(d2["delta_theta"]))
        rel_sh = safe_div(abs(da["shapiro_excess"] - d2["shapiro_excess"]), abs(d2["shapiro_excess"]))
        if rel_th is None or rel_th > 1e-6:
            p2.append(f"row27_audit_theta_disagree({rel_th})")
        if rel_sh is None or rel_sh > 1e-6:
            p2.append(f"row27_audit_shapiro_disagree({rel_sh})")
        a_preds = phys_preds(da)
        for pk in p_preds:
            if a_preds[pk] != p_preds[pk]:
                p2.append(f"row27_audit_opposite_side:{pk}")

    return _route_verdict(27, p1, p2, p4, scalars)


def _check_dm_bvp(rec: Any) -> tuple[bool, float, float, float, float, str]:
    if not isinstance(rec, dict):
        return False, 0.0, 0.0, 0.0, 0.0, "missing_bvp"
    r = as_finite_array(rec.get("r"), min_len=21)
    F = as_finite_array(rec.get("F"), min_len=21)
    e2_d = as_finite_array(rec.get("e2_density"), min_len=21)
    e0_d = as_finite_array(rec.get("e0_density"), min_len=21)
    e4_d = as_finite_array(rec.get("e4_density"), min_len=21)
    ew_kin = safe_float(rec.get("Ew_kin_abs"))
    ew_mass = safe_float(rec.get("Ew_mass_abs"))
    if r is None or F is None or e2_d is None or e0_d is None or e4_d is None:
        return False, 0.0, 0.0, 0.0, 0.0, "bad_bvp_arrays"
    if not (len(r) == len(F) == len(e2_d) == len(e0_d) == len(e4_d)) or not bool(np.all(np.diff(r) > 0.0)):
        return False, 0.0, 0.0, 0.0, 0.0, "bvp_grid_mismatch"
    if ew_kin is None or ew_mass is None or ew_kin < 0.0 or ew_mass < 0.0:
        return False, 0.0, 0.0, 0.0, 0.0, "bad_ew_scalars"

    Fp = np.gradient(F, r, edge_order=2)
    if not bool(np.all(np.isfinite(Fp))):
        return False, 0.0, 0.0, 0.0, 0.0, "nonfinite_Fp"
    b_dens = -(2.0 / math.pi) * Fp * (np.sin(F) ** 2)
    B_tot = _trapz(b_dens, r)
    if B_tot is None or B_tot <= 0.1:
        return False, 0.0, 0.0, 0.0, 0.0, "zero_baryon_number"
    r2_int = _trapz((r ** 2) * b_dens, r)
    r2_avg = safe_div(r2_int, B_tot) if r2_int is not None else None
    if r2_avg is None or r2_avg <= 0.0:
        return False, 0.0, 0.0, 0.0, 0.0, "nonpositive_r2"
    r_rms = math.sqrt(r2_avg)

    E2 = _trapz(e2_d, r)
    E0 = _trapz(e0_d, r)
    E4 = _trapz(e4_d, r)
    if E2 is None or E0 is None or E4 is None:
        return False, 0.0, 0.0, 0.0, 0.0, "nonfinite_energy_integral"
    Ew = ew_kin + ew_mass
    M_tot = E2 + E0 + E4 + Ew
    if not math.isfinite(M_tot) or M_tot <= 0.0:
        return False, 0.0, 0.0, 0.0, 0.0, "nonpositive_mass"
    derrick_err = safe_div(abs(E2 + 3.0 * E0 - E4 - ew_kin - 3.0 * ew_mass), M_tot)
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


def _evaluate_row19(sec: Any, aud: Any, p1_init: list[str], p2_init: list[str]) -> dict[str, Any]:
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

    bvp_res: dict[str, tuple[float, float]] = {}
    for tag in ("p272", "p282"):
        ok1, B1, M1, r1, d1, msg1 = _check_dm_bvp(sec.get(f"{tag}_R1"))
        ok2, B2, M2, r2, d2, msg2 = _check_dm_bvp(sec.get(f"{tag}_R2"))
        if not ok1:
            p1.append(f"{tag}_R1:{msg1}")
        if not ok2:
            p1.append(f"{tag}_R2:{msg2}")
        if ok1 and ok2:
            scalars[f"{tag}_R2_B"] = B2
            scalars[f"{tag}_R2_M_over_fpi"] = M2
            scalars[f"{tag}_R2_r_rms_fpi"] = r2
            scalars[f"{tag}_R2_derrick_err"] = d2
            bvp_res[tag] = (M2, r2)
            rel_M = safe_div(abs(M2 - M1), abs(M2))
            rel_r = safe_div(abs(r2 - r1), abs(r2))
            if rel_M is None or rel_r is None or rel_M > 1e-4 or rel_r > 1e-4:
                p1.append(f"{tag}_bvp_refinement_fail")
            if abs(B2 - 1.0) > 1e-4 or d2 > 1e-5:
                p1.append(f"{tag}_bvp_integrity_fail(B={B2:.6f},derrick={d2:.2e})")

    p_preds_by_tag: dict[str, dict[str, bool]] = {}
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
            mut_f = safe_float(sec.get("mutation_light_fpi_GeV", 0.01))
            if mut_f is None or mut_f <= 0.0:
                p1.append("bad_light_mutation_scale")
            else:
                mut_sig = _sigma_over_m_cm2_g(M_d, r_d, mut_f)
                if mut_sig is None:
                    p1.append(f"{tag}_light_mutation_overflow")
                else:
                    scalars[f"{tag}_mut_light_sigma_m"] = mut_sig
                    if mut_sig <= 1.0:
                        p1.append(f"{tag}_light_mutation_failed_to_expose({mut_sig:.4f})")

    if not isinstance(aud, dict):
        p2.append("missing_row19_g_audit")
    else:
        for tag in ("p272", "p282"):
            oka, Ba, Ma, ra, da, msga = _check_dm_bvp(aud.get(tag))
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
                if tag in p_preds_by_tag:
                    a_preds: dict[str, bool] = {}
                    for f in EXPECTED_FPI_SCAN:
                        sv = _sigma_over_m_cm2_g(Ma, ra, f)
                        a_preds[f"bullet_f{f}"] = (sv is not None and sv < 1.0)
                    for pk in p_preds_by_tag[tag]:
                        if a_preds[pk] != p_preds_by_tag[tag][pk]:
                            p2.append(f"row19_audit_{tag}_opposite_side:{pk}")

    return _route_verdict(19, p1, p2, p4, scalars)


def _recompute_hr_history(rec: Any) -> tuple[bool, dict[str, Any], str]:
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
    if abs(Om0_f - OMEGA_M0_REF) > 1e-12:
        return False, {}, "cosmo_omega_m0_mismatch"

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
    if not (bool(np.all((us > 0.0) & (us < 1.0))) and bool(np.all((us_p > -0.5) & (us_p < 1.0))) and bool(np.all((us_m > -0.5) & (us_m < 1.0)))):
        return False, {}, "cosmo_u_out_of_range"

    def bf_fn(u: float) -> float | None:
        c = 1.0 - u
        inv_c = safe_div(1.0, c)
        if inv_c is None:
            return None
        return safe_div(B_f * (inv_c + 3.0 * r_f), eps_f)

    def bg_fn(u: float) -> float | None:
        c = 1.0 - u
        val = 3.0 * B_f * (c + r_f * c * c)
        return val if math.isfinite(val) else None

    max_fried_res = 0.0
    max_chi_excess = -1.0
    w_effs: list[float] = []
    for z_v, u_v, up_v, um_v in zip(zs, us, us_p, us_m):
        rho_z = 3.0 * Om0_f * ((1.0 + float(z_v)) ** 3)
        Bf_z = bf_fn(float(u_v))
        Bg_z = bg_fn(float(u_v))
        Bg_p = bg_fn(float(up_v))
        Bg_m = bg_fn(float(um_v))
        if Bf_z is None or Bg_z is None or Bg_p is None or Bg_m is None or Bf_z <= 0.0 or Bg_z <= 0.0:
            return False, {}, "nonpositive_friedmann_term"
        ratio = safe_div(rho_z + Bg_z, Bf_z)
        if ratio is None:
            return False, {}, "friedmann_div_fail"
        max_fried_res = max(max_fried_res, abs(ratio - 1.0))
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
        "max_friedmann_res": max_fried_res,
        "vac_mismatch_c1": vac_mismatch,
        "max_chi_excess": max_chi_excess,
        "H_dS_over_H0": H_dS_over_H0,
        "higuchi_ratio": higuchi,
        "w_eff_0": w0,
        "w_eff_all": w_effs,
        "q0": q0,
        "c_GW_over_c": c_gw,
    }, "ok"


def _evaluate_row28(sec: Any, aud: Any, p1_init: list[str], p2_init: list[str]) -> dict[str, Any]:
    p1 = list(p1_init)
    p2 = list(p2_init)
    p4: list[str] = []
    scalars: dict[str, Any] = {}

    if not isinstance(sec, dict):
        return _route_verdict(28, p1 + ["missing_row28"], p2, [], {})

    disc = sec.get("disclosures")
    if not (
        isinstance(disc, dict)
        and disc.get("r_tuning_disclosed") is True
        and disc.get("flrw_perturbation_health_open_disclosed") is True
        and disc.get("coupled_f_dm_distinct_branch_disclosed") is True
    ):
        p1.append("missing_row28_disclosures")

    ok1, d1, m1 = _recompute_hr_history(sec.get("cosmo_R1"))
    ok2, d2, m2 = _recompute_hr_history(sec.get("cosmo_R2"))
    if not ok1:
        p1.append(f"cosmo_R1:{m1}")
    if not ok2:
        p1.append(f"cosmo_R2:{m2}")
    if ok1 and ok2:
        scalars.update({k: v for k, v in d2.items() if k != "w_eff_all"})
        w_ref = max(abs(a - b) for a, b in zip(d1["w_eff_all"], d2["w_eff_all"]))
        scalars["refinement_w_eff_max"] = w_ref
        if w_ref > 1e-7:
            p1.append(f"cosmo_w_refinement_fail({w_ref:.3e})")
        if d2["max_friedmann_res"] > 1e-9:
            p1.append(f"cosmo_friedmann_res_fail({d2['max_friedmann_res']:.3e})")
        if d2["vac_mismatch_c1"] > 1e-12:
            p1.append(f"cosmo_c1_vacuum_mismatch({d2['vac_mismatch_c1']:.3e})")
        if d2["max_chi_excess"] > 1e-15:
            p1.append(f"cosmo_chi_exceeds_eps({d2['max_chi_excess']:.3e})")

    b1_chk = sec.get("beta1_only_crosscheck")
    if not (isinstance(b1_chk, dict) and is_finite_num(b1_chk.get("w_DE_0")) and is_finite_num(b1_chk.get("q0"))):
        p1.append("missing_beta1_crosscheck")
    else:
        w_ex = -2.0 / (2.0 - OMEGA_M0_REF)
        q_ex = -1.0 + 3.0 * OMEGA_M0_REF / (2.0 - OMEGA_M0_REF)
        if abs(float(b1_chk["w_DE_0"]) - w_ex) > 1e-6 or abs(float(b1_chk["q0"]) - q_ex) > 1e-6:
            p1.append("beta1_crosscheck_mismatch")

    r_mut = safe_float(sec.get("mutation_detuned_r"))
    c_ds_0001 = safe_float(sec.get("mutation_attempt0001_c_dS"))
    if r_mut is None or (1.0 + 2.0 * r_mut) >= 0.0:
        p1.append("detuned_r_tachyon_mutation_failed")
    if c_ds_0001 is None or c_ds_0001 <= 10.0:
        p1.append("attempt0001_c_dS_mutation_failed")

    def phys_preds(d: dict[str, Any]) -> dict[str, bool]:
        return {
            "eps_matches_p274_chi": abs(d["eps_alpha2"] - CHI_CONF_REF) <= 1e-11,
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

    oka, da, ma = _recompute_hr_history(aud)
    if not oka:
        p2.append(f"row28_audit_invalid:{ma}")
    elif da["max_friedmann_res"] > 1e-9 or da["vac_mismatch_c1"] > 1e-12:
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
    summary: Any = None,
    summary_required: bool = False,
    prereg_merge_utc: str | None = None,
) -> dict[str, Any]:
    p1_shared, p1_per_row = validate_doc_provenance(primary, "primary", mode, prereg_merge_utc)
    if audit is not None:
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
        "row26": _evaluate_row26(p_runs.get("row26"), a_runs.get("row26"), p1_shared + p1_per_row["row26"], p2_global + p2_aud_per_row["row26"]),
        "row27": _evaluate_row27(p_runs.get("row27"), a_runs.get("row27"), p1_shared + p1_per_row["row27"], p2_global + p2_aud_per_row["row27"]),
        "row19": _evaluate_row19(p_runs.get("row19"), a_runs.get("row19"), p1_shared + p1_per_row["row19"], p2_global + p2_aud_per_row["row19"]),
        "row28": _evaluate_row28(p_runs.get("row28"), a_runs.get("row28"), p1_shared + p1_per_row["row28"], p2_global + p2_aud_per_row["row28"]),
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

    if summary is not None:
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


def _make_gem_trace(g_val: float, B0: float = 1.0, n: int = 61, T: float = 10.0) -> dict[str, Any]:
    ts = np.linspace(0.0, T, n)
    ang = g_val * B0 * ts
    return {"B0": B0, "t": ts.tolist(), "vx": np.cos(ang).tolist(), "vy": (-np.sin(ang)).tolist()}


def _make_optics_rec(chi: float, GM: float = GM_OVER_B_REF, b_imp: float = 1.0, S_max: float = 1000.0, theta_bias: float = 0.0, shapiro_bias: float = 0.0) -> dict[str, Any]:
    gamma = (1.0 + (2.0 / 3.0) * chi) / (1.0 + (4.0 / 3.0) * chi)
    delta_theta = (2.0 * (1.0 + gamma) * GM / b_imp) * (1.0 + theta_bias)
    r_min = b_imp * (1.0 - (1.0 + gamma) * GM / b_imp)
    R_end = math.hypot(r_min, S_max)
    dt_exc = (2.0 * (1.0 + gamma) * GM * (math.log((S_max + R_end) / r_min) + (R_end - r_min) / S_max)) * (1.0 + shapiro_bias)
    th = np.linspace(0.0, 0.5 * math.pi, 31)
    phi_cum = ((math.pi + delta_theta) / 2.0) * (th / (0.5 * math.pi))
    s_grid = np.linspace(0.0, S_max, 31)
    dt_cum = (0.5 * dt_exc) * (s_grid / S_max)
    return {
        "chi": chi,
        "GM": GM,
        "b_imp": b_imp,
        "r_min": r_min,
        "S_max": S_max,
        "theta_grid": th.tolist(),
        "phi_cumulative": phi_cum.tolist(),
        "shapiro_s_grid": s_grid.tolist(),
        "shapiro_dt_cumulative": dt_cum.tolist(),
        "Phi_r1": -GM / (10.0 * b_imp),
        "Phi_r2": -GM / (1000.0 * b_imp),
    }


def _make_bvp_rec(M_target: float, r_rms_target: float, N: int = 600, derrick_bias: float = 0.0) -> dict[str, Any]:
    # 100% synthetic closed-form exponential toy profile (zero BVP solve!)
    r_u = np.linspace(0.0, 20.0, 2000)
    F_u = math.pi * np.exp(-r_u)
    b_u = -(2.0 / math.pi) * np.gradient(F_u, r_u, edge_order=2) * (np.sin(F_u) ** 2)
    num_u = _trapz((r_u ** 2) * b_u, r_u)
    den_u = _trapz(b_u, r_u)
    assert num_u is not None and den_u is not None
    r_rms_u = math.sqrt(num_u / den_u)
    lam = r_rms_target / r_rms_u
    r = np.linspace(0.0, 14.0 * lam, N)
    F = math.pi * np.exp(-r / lam)
    w_shape = np.exp(-r / lam)
    w_norm = _trapz(w_shape, r)
    assert w_norm is not None
    return {
        "r": r.tolist(),
        "F": F.tolist(),
        "e2_density": ((0.50 * M_target / w_norm) * w_shape).tolist(),
        "e0_density": ((0.05 * M_target / w_norm) * w_shape).tolist(),
        "e4_density": (((0.25 + derrick_bias) * M_target / w_norm) * w_shape).tolist(),
        "Ew_kin_abs": 0.10 * M_target,
        "Ew_mass_abs": 0.10 * M_target,
    }


def _make_synth_cosmo_rec(eps: float = CHI_CONF_REF, Om0: float = OMEGA_M0_REF, dz: float = 5e-4, u_pert: float = 0.0) -> dict[str, Any]:
    """Synthetic toy cosmology on disjoint finite-difference dz=5e-4/3e-4 (never evaluates registered dz=1e-4/1e-5)."""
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

    return {
        "eps_alpha2": eps,
        "r_beta2_over_beta1": r_val,
        "B_val": B_val,
        "Omega_m0": Om0,
        "c_GW_over_c": 1.0,
        "bare_beta_034": [0.0, 0.0, 0.0],
        "dz": dz,
        "z_grid": list(EXPECTED_REDSHIFTS),
        "u_grid": [solve_u(z) + u_pert for z in EXPECTED_REDSHIFTS],
        "u_grid_plus_dz": [solve_u(z + dz) + u_pert for z in EXPECTED_REDSHIFTS],
        "u_grid_minus_dz": [solve_u(z - dz) + u_pert for z in EXPECTED_REDSHIFTS],
    }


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
    r_stat = [10.0, 30.0, 100.0, 300.0, 1000.0]
    phi_stat = [-GM_OVER_B_REF / rv for rv in r_stat]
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
            "rungs": copy.deepcopy(MODE_RUNGS[mode]),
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
                "Lambda_minus_over_Lambda_plus": 1.0 / 420.0,
                "adm_hessian_4x4_unit": [[1.0, 0.0, 0.0, 0.0], [0.0, -1.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.0], [0.0, 0.0, 0.0, -1.0]],
                "lorentz_H6_det_unit": -64.0,
                "decoupled_delta_beta_123": [0.0, 0.0, 0.0],
                "static_r": r_stat,
                "static_Phi": phi_stat,
                "gem_R1": _make_gem_trace(4.0, n=51),
                "gem_R2": _make_gem_trace(4.0, n=81),
                "mutation_inverted_Lambda_ratio": 350.0,
                "mutation_gem_g2": _make_gem_trace(2.0, n=51),
            }, 10),
            "row27": _wrap_run({
                "disclosures": {"supplied_bimetric_exterior_disclosed": True},
                "optics_R1": _make_optics_rec(CHI_CONF_REF),
                "optics_R2": _make_optics_rec(CHI_CONF_REF),
                "mutation_vdvz": _make_optics_rec(1.0e6),
            }, 11),
            "row19": _wrap_run({
                "disclosures": {
                    "linear_f_matter_repulsion_disclosed": True,
                    "relic_abundance_derived": False,
                    "halo_profile_derived": False,
                },
                "Q_EM_shadow": 0,
                "p272_R1": _make_bvp_rec(13.5, 0.21, N=500),
                "p272_R2": _make_bvp_rec(13.5, 0.21, N=700),
                "p282_R1": _make_bvp_rec(14.5, 0.23, N=500),
                "p282_R2": _make_bvp_rec(14.5, 0.23, N=700),
                "mutation_light_fpi_GeV": 0.01,
            }, 12),
            "row28": _wrap_run({
                "disclosures": {
                    "r_tuning_disclosed": True,
                    "flrw_perturbation_health_open_disclosed": True,
                    "coupled_f_dm_distinct_branch_disclosed": True,
                },
                "cosmo_R1": _make_synth_cosmo_rec(dz=5e-4),
                "cosmo_R2": _make_synth_cosmo_rec(dz=3e-4),
                "beta1_only_crosscheck": {
                    "w_DE_0": -2.0 / (2.0 - OMEGA_M0_REF),
                    "q0": -1.0 + 3.0 * OMEGA_M0_REF / (2.0 - OMEGA_M0_REF),
                },
                "mutation_detuned_r": -0.6,
                "mutation_attempt0001_c_dS": 14.8,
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
            "audit_config": {"rk4_dt": 1.25e-3, "gl_order": 48, "cheb_M": 68, "bvp_out_N": 450, "cosmo_dz": 3e-5},
        },
        "aborted_attempts": {},
        "supplemental_repeats": {},
        "runs": {
            "row26": _wrap_run({"chi_conformal": CHI_CONF_REF, "gem_trace": _make_gem_trace(4.0, n=61), "static_r": r_stat, "static_Phi": phi_stat}, 20),
            "row27": _wrap_run(_make_optics_rec(CHI_CONF_REF), 21),
            "row19": _wrap_run({"p272": _make_bvp_rec(13.5, 0.21, N=600), "p282": _make_bvp_rec(14.5, 0.23, N=600)}, 22),
            "row28": _wrap_run(_make_synth_cosmo_rec(dz=4e-4), 23),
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

    p0, a0 = _make_clean_pair("calibration")

    # 1. Clean 4-row P3
    r1 = evaluate_m13_9(copy.deepcopy(p0), copy.deepcopy(a0), mode="calibration", expected_pin=SYNTH_PIN)
    check("01_clean_all_4_rows_p3", all(r1["rows"][k]["priority"] == 3 and r1["rows"][k]["gates"] == {"primary": True, "audit": True, "physical": True} for k in ALL_ROWS))

    # 2. Row 26 inverted-ratio mutation fails -> P1 isolated
    p, a = copy.deepcopy(p0), copy.deepcopy(a0)
    p["runs"]["row26"]["mutation_inverted_Lambda_ratio"] = 0.01
    r = evaluate_m13_9(p, a, mode="calibration", expected_pin=SYNTH_PIN)
    check("02_row26_inverted_mut_fail_p1_isolated", r["rows"]["row26"]["priority"] == 1 and all(r["rows"][k]["priority"] == 3 for k in ("row27", "row19", "row28")))

    # 3. Row 26 ADM Hessian rank drop -> P1
    p, a = copy.deepcopy(p0), copy.deepcopy(a0)
    p["runs"]["row26"]["adm_hessian_4x4_unit"][0][0] = 0.0
    check("03_row26_adm_rank_drop_p1", evaluate_m13_9(p, a, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row26"]["priority"] == 1)

    # 4. Row 26 audit quantitative disagree -> P2 strictly scoped to row26
    p, a = copy.deepcopy(p0), copy.deepcopy(a0)
    a["runs"]["row26"]["gem_trace"] = _make_gem_trace(4.0 + 2.0e-5, n=61)
    r = evaluate_m13_9(p, a, mode="calibration", expected_pin=SYNTH_PIN)
    check("04_row26_audit_disagree_p2_scoped", r["rows"]["row26"]["priority"] == 2 and all(r["rows"][k]["priority"] == 3 for k in ("row27", "row19", "row28")))

    # 5. Row 27 vDVZ mutation fails -> P1 isolated
    p, a = copy.deepcopy(p0), copy.deepcopy(a0)
    p["runs"]["row27"]["mutation_vdvz"] = _make_optics_rec(CHI_CONF_REF)
    r = evaluate_m13_9(p, a, mode="calibration", expected_pin=SYNTH_PIN)
    check("05_row27_vdvz_mut_fail_p1", r["rows"]["row27"]["priority"] == 1 and r["rows"]["row26"]["priority"] == 3)

    # 6. Row 27 audit boundary 1e-6
    p, a1 = copy.deepcopy(p0), copy.deepcopy(a0)
    a1["runs"]["row27"] = _wrap_run(_make_optics_rec(CHI_CONF_REF, theta_bias=0.95e-6), 21)
    a2 = copy.deepcopy(a0)
    a2["runs"]["row27"] = _wrap_run(_make_optics_rec(CHI_CONF_REF, theta_bias=1.15e-6), 21)
    check(
        "06_row27_audit_boundary_1e-6",
        evaluate_m13_9(p, a1, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row27"]["priority"] == 3
        and evaluate_m13_9(p, a2, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row27"]["priority"] == 2,
    )

    # 7. Row 27 honest negative Cassini -> P4
    p, a = copy.deepcopy(p0), copy.deepcopy(a0)
    chi_bad = 6.0e-5
    p["runs"]["row27"]["optics_R1"] = _make_optics_rec(chi_bad)
    p["runs"]["row27"]["optics_R2"] = _make_optics_rec(chi_bad)
    a["runs"]["row27"] = _wrap_run(_make_optics_rec(chi_bad), 21)
    r = evaluate_m13_9(p, a, mode="calibration", expected_pin=SYNTH_PIN)
    check("07_row27_clean_cassini_negative_p4", r["rows"]["row27"]["priority"] == 4 and "cassini_gamma_miss" in r["rows"]["row27"]["p4_reasons"])

    # 8. Row 19 missing disclosure -> P1
    p, a = copy.deepcopy(p0), copy.deepcopy(a0)
    p["runs"]["row19"]["disclosures"]["linear_f_matter_repulsion_disclosed"] = False
    check("08_row19_missing_disclosure_p1", evaluate_m13_9(p, a, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row19"]["priority"] == 1)

    # 9. Row 19 Derrick virial fail -> P1
    p, a = copy.deepcopy(p0), copy.deepcopy(a0)
    p["runs"]["row19"]["p282_R2"] = _make_bvp_rec(14.5, 0.23, N=500, derrick_bias=5e-4)
    check("09_row19_derrick_virial_fail_p1", evaluate_m13_9(p, a, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row19"]["priority"] == 1)

    # 10. Row 19 clean Bullet-Cluster miss -> P4
    p, a = copy.deepcopy(p0), copy.deepcopy(a0)
    p["runs"]["row19"]["p282_R1"] = _make_bvp_rec(14.5, 12.0, N=500)
    p["runs"]["row19"]["p282_R2"] = _make_bvp_rec(14.5, 12.0, N=700)
    a["runs"]["row19"]["p282"] = _make_bvp_rec(14.5, 12.0, N=600)
    r = evaluate_m13_9(p, a, mode="calibration", expected_pin=SYNTH_PIN)
    check("10_row19_clean_bullet_miss_p4", r["rows"]["row19"]["priority"] == 4 and "p282_bullet_cluster_miss" in r["rows"]["row19"]["p4_reasons"])

    # 11. Row 28 nonzero bare Lambda -> P1
    p, a = copy.deepcopy(p0), copy.deepcopy(a0)
    p["runs"]["row28"]["cosmo_R2"]["bare_beta_034"] = [1e-4, 0.0, 0.0]
    check("11_row28_nonzero_bare_lambda_p1", evaluate_m13_9(p, a, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row28"]["priority"] == 1)

    # 12. Row 28 detuned r tachyon mutation fails -> P1
    p, a = copy.deepcopy(p0), copy.deepcopy(a0)
    p["runs"]["row28"]["mutation_detuned_r"] = -0.2
    check("12_row28_detuned_r_mut_fail_p1", evaluate_m13_9(p, a, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row28"]["priority"] == 1)

    # 13. P1 + P2 precedence -> P1
    p, a = copy.deepcopy(p0), copy.deepcopy(a0)
    p["runs"]["row28"]["cosmo_R2"] = _make_synth_cosmo_rec(dz=3e-4, u_pert=1e-5)
    a["runs"].pop("row28")
    check("13_row28_p1_plus_p2_routes_p1", evaluate_m13_9(p, a, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row28"]["priority"] == 1)

    # 14. Per-row summary tamper strictly scoped to row27 (siblings stay P3!)
    clean_sum = evaluate_m13_9(copy.deepcopy(p0), copy.deepcopy(a0), mode="calibration", expected_pin=SYNTH_PIN)
    t_sum = copy.deepcopy(clean_sum)
    t_sum["rows"]["row27"]["scalars"]["R2_gamma_minus_1"] *= (1.0 + 1e-8)
    r = evaluate_m13_9(copy.deepcopy(p0), copy.deepcopy(a0), mode="calibration", expected_pin=SYNTH_PIN, summary=t_sum)
    check("14_summary_tamper_1e-10_strictly_per_row", r["rows"]["row27"]["priority"] == 2 and all(r["rows"][k]["priority"] == 3 for k in ("row26", "row19", "row28")))

    # 15. Four-row independent verdict isolation (P1, P2, P4, P3)
    p, a = copy.deepcopy(p0), copy.deepcopy(a0)
    p["runs"]["row26"]["gem_R2"]["vx"][0] = float("nan")
    a["runs"].pop("row27")
    p["runs"]["row19"]["p282_R1"] = _make_bvp_rec(14.5, 12.0, N=500)
    p["runs"]["row19"]["p282_R2"] = _make_bvp_rec(14.5, 12.0, N=700)
    a["runs"]["row19"]["p282"] = _make_bvp_rec(14.5, 12.0, N=600)
    r = evaluate_m13_9(p, a, mode="calibration", expected_pin=SYNTH_PIN)
    check(
        "15_four_row_independent_isolation",
        r["rows"]["row26"]["priority"] == 1 and r["rows"]["row27"]["priority"] == 2 and r["rows"]["row19"]["priority"] == 4 and r["rows"]["row28"]["priority"] == 3,
    )

    # 16. Missing primary row sets affected row gates False (siblings intact!)
    p, a = copy.deepcopy(p0), copy.deepcopy(a0)
    p["runs"].pop("row27")
    r = evaluate_m13_9(p, a, mode="calibration", expected_pin=SYNTH_PIN)
    check(
        "16_missing_primary_sets_gates_false",
        r["rows"]["row27"]["priority"] == 1
        and r["rows"]["row27"]["gates"]["primary"] is False
        and r["rows"]["row27"]["gates"]["physical"] is False
        and r["rows"]["row26"]["priority"] == 3,
    )

    # 17. Per-predicate opposite-side straddle on Row 28 -> P2
    p, a = copy.deepcopy(p0), copy.deepcopy(a0)
    p["runs"]["row28"]["cosmo_R1"]["c_GW_over_c"] = 1.05
    p["runs"]["row28"]["cosmo_R2"]["c_GW_over_c"] = 1.05
    a["runs"]["row28"]["eps_alpha2"] = 1e-4
    check("17_per_predicate_opposite_side_p2", evaluate_m13_9(p, a, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row28"]["priority"] == 2)

    # 18. Strict RFC-8259 duplicate key & NaN/Inf rejection
    dup_ok = nan_ok = False
    try:
        strict_json_loads('{"a": 1, "a": 2}')
    except ValueError:
        dup_ok = True
    try:
        strict_json_loads('{"a": NaN}')
    except ValueError:
        nan_ok = True
    check("18_rfc8259_dup_key_and_nan_rejected", dup_ok and nan_ok)

    # 19. Overflow-safe to_exact_int & is_finite_num on 10**310 (zero OverflowError!)
    huge = 10**310
    check(
        "19_overflow_safe_1e310_int",
        to_exact_int(huge) is None and to_exact_int(-huge) is None and is_finite_num(huge) is False and to_exact_int(42) == 42 and to_exact_int(True) is None,
    )

    # 20. Zero-denominator / constant-abscissa / extreme-value numeric safety (zero crashes/NaNs!)
    p, a = copy.deepcopy(p0), copy.deepcopy(a0)
    p["runs"]["row26"]["CR_plus_conformal"] = 0.0
    p["runs"]["row26"]["static_r"] = [10.0, 10.0, 10.0, 10.0]
    p["runs"]["row27"]["optics_R2"]["b_imp"] = 0.0
    p["runs"]["row19"]["p282_R2"]["F"] = [0.0] * len(p["runs"]["row19"]["p282_R2"]["F"])
    p["runs"]["row28"]["cosmo_R2"]["u_grid"] = [1.0] * 6
    r_hostile = evaluate_m13_9(p, a, mode="calibration", expected_pin=SYNTH_PIN)
    dumped = strict_json_dumps(r_hostile)
    check("20_hostile_zero_denom_no_crash_or_nan", all(r_hostile["rows"][k]["priority"] == 1 for k in ALL_ROWS) and len(dumped) > 50)

    # 21. Pre-merge launch_utc violation -> P1
    r = evaluate_m13_9(copy.deepcopy(p0), copy.deepcopy(a0), mode="calibration", expected_pin=SYNTH_PIN, prereg_merge_utc="2026-12-28T01:00:00Z")
    check("21_first_attempt_premerge_launch_p1", all(r["rows"][k]["priority"] == 1 for k in ALL_ROWS))

    # 22. Invalid UUID attempt_id rejected (primary -> P1, audit -> P2 scoped)
    p, a = copy.deepcopy(p0), copy.deepcopy(a0)
    p["runs"]["row26"]["attempt_id"] = "not-a-uuid"
    a["runs"]["row27"]["attempt_id"] = "not-a-uuid"
    r = evaluate_m13_9(p, a, mode="calibration", expected_pin=SYNTH_PIN)
    check("22_uuid_attempt_id_enforced", r["rows"]["row26"]["priority"] == 1 and r["rows"]["row27"]["priority"] == 2 and r["rows"]["row28"]["priority"] == 3)

    # 23. Metadata-only aborted_attempts allowlist: valid hw recovery passes, numeric payload rejected!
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
        "23_aborted_attempts_metadata_allowlist",
        evaluate_m13_9(p_ok, a, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row26"]["priority"] == 3
        and evaluate_m13_9(p_bad, a, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row26"]["priority"] == 1,
    )

    # 24. Chronological supplemental_repeats check (later passes, earlier rejected!)
    p_ok, a = copy.deepcopy(p0), copy.deepcopy(a0)
    p_ok["supplemental_repeats"]["row28"] = [{"attempt_id": _synth_uuid(91), "launch_utc": "2026-12-28T00:06:00.000000Z"}]
    p_bad = copy.deepcopy(p0)
    p_bad["supplemental_repeats"]["row28"] = [{"attempt_id": _synth_uuid(92), "launch_utc": "2026-12-28T00:04:00.000000Z"}]
    check(
        "24_supplemental_repeats_chronological",
        evaluate_m13_9(p_ok, a, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row28"]["priority"] == 3
        and evaluate_m13_9(p_bad, a, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row28"]["priority"] == 1,
    )

    # 25. Lean 4 receipt verification: custom axiom or verified_live=False -> P2
    p_ax, a = copy.deepcopy(p0), copy.deepcopy(a0)
    p_ax["lean_receipt"]["theorem_axioms"][REQUIRED_LEAN_THEOREMS[0]] = ["propext", "myCustomAxiom"]
    p_nl = copy.deepcopy(p0)
    p_nl["lean_receipt"]["verified_live"] = False
    check(
        "25_lean_receipt_custom_axiom_and_live_flag",
        evaluate_m13_9(p_ax, a, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row26"]["priority"] == 2
        and evaluate_m13_9(p_nl, a, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row26"]["priority"] == 2,
    )

    # 26. Mode / rung mismatch rejection (calibration payload replayed in registered mode -> P1)
    r_mm = evaluate_m13_9(copy.deepcopy(p0), copy.deepcopy(a0), mode="registered", expected_pin=SYNTH_PIN)
    check("26_mode_and_rung_mismatch_rejected", all(r_mm["rows"][k]["priority"] == 1 for k in ALL_ROWS))

    # 27. Incomplete first attempt (complete=False) -> P1 isolated
    p, a = copy.deepcopy(p0), copy.deepcopy(a0)
    p["runs"]["row19"]["complete"] = False
    p["runs"]["row19"]["incomplete"] = True
    r = evaluate_m13_9(p, a, mode="calibration", expected_pin=SYNTH_PIN)
    check("27_incomplete_first_attempt_p1", r["rows"]["row19"]["priority"] == 1 and r["rows"]["row26"]["priority"] == 3)

    # 28-34. End-to-end CLI tests: receipt binding, substitution bypass, missing receipt/summary -> P2,
    # archive_binding check, corrupt gzip/zlib & malformed JSON clean exit!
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

        # 28. Full CLI write-summary + clean replay with receipt & summary -> all P3
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc_w = main(["--data-dir", str(tdp), "--receipt-json", str(rec_path), "--expected-pin", SYNTH_PIN, "--mode", "calibration", "--write-summary", str(sum_path), "--json"])
        buf2 = io.StringIO()
        with redirect_stdout(buf2):
            rc_r = main(["--data-dir", str(tdp), "--receipt-json", str(rec_path), "--expected-pin", SYNTH_PIN, "--summary-json", str(sum_path), "--mode", "calibration", "--json"])
        rep_r = strict_json_loads(buf2.getvalue())
        check("28_cli_gz_receipt_and_summary_clean_p3", rc_w == 0 and rc_r == 0 and rep_r["receipt_ok"] is True and all(rep_r["rows"][k]["priority"] == 3 for k in ALL_ROWS))

        # 29. --primary-json substitution bypass caught -> P2
        evil_p = copy.deepcopy(p0)
        evil_p["runs"]["row26"]["lorentz_H6_det_unit"] = -65.0
        evil_path = tdp / "evil_primary.json"
        evil_path.write_text(strict_json_dumps(evil_p), encoding="utf-8")
        buf3 = io.StringIO()
        with redirect_stdout(buf3):
            rc_sub = main(["--data-dir", str(tdp), "--primary-json", str(evil_path), "--receipt-json", str(rec_path), "--expected-pin", SYNTH_PIN, "--summary-json", str(sum_path), "--mode", "calibration", "--json"])
        rep_sub = strict_json_loads(buf3.getvalue())
        check("29_primary_substitution_bypass_caught_p2", rc_sub == 0 and rep_sub["receipt_ok"] is False and all(rep_sub["rows"][k]["priority"] == 2 for k in ALL_ROWS))

        # 30. Omitting --receipt-json or --summary-json without --write-summary -> P2
        buf4 = io.StringIO()
        with redirect_stdout(buf4):
            main(["--data-dir", str(tdp), "--expected-pin", SYNTH_PIN, "--summary-json", str(sum_path), "--mode", "calibration", "--json"])
        rep_nr = strict_json_loads(buf4.getvalue())
        buf5 = io.StringIO()
        with redirect_stdout(buf5):
            main(["--data-dir", str(tdp), "--receipt-json", str(rec_path), "--expected-pin", SYNTH_PIN, "--mode", "calibration", "--json"])
        rep_ns = strict_json_loads(buf5.getvalue())
        check(
            "30_omitting_receipt_or_summary_demotes_p2",
            all(rep_nr["rows"][k]["priority"] == 2 for k in ALL_ROWS) and all(rep_ns["rows"][k]["priority"] == 2 for k in ALL_ROWS),
        )

        # 31. archive_binding tamper in summary -> P2
        bad_sum = strict_json_loads(sum_path.read_text(encoding="utf-8"))
        bad_sum["archive_binding"]["archive_commit"] = "3" * 40
        bad_sum_path = tdp / "bad_summary.json"
        bad_sum_path.write_text(strict_json_dumps(bad_sum), encoding="utf-8")
        buf6 = io.StringIO()
        with redirect_stdout(buf6):
            main(["--data-dir", str(tdp), "--receipt-json", str(rec_path), "--expected-pin", SYNTH_PIN, "--summary-json", str(bad_sum_path), "--mode", "calibration", "--json"])
        rep_ab = strict_json_loads(buf6.getvalue())
        check("31_archive_binding_tamper_caught_p2", all(rep_ab["rows"][k]["priority"] == 2 for k in ALL_ROWS))

        # 32. Wrong --expected-pin vs receipt solver_pin -> P2
        buf7 = io.StringIO()
        with redirect_stdout(buf7):
            main(["--data-dir", str(tdp), "--receipt-json", str(rec_path), "--expected-pin", "9" * 40, "--summary-json", str(sum_path), "--mode", "calibration", "--json"])
        rep_wp = strict_json_loads(buf7.getvalue())
        check("32_wrong_expected_pin_caught_p2", rep_wp["receipt_ok"] is False and all(rep_wp["rows"][k]["priority"] == 2 for k in ALL_ROWS))

        # 33. Corrupt gzip / zlib payload handled cleanly (non-zero exit, valid JSON, zero traceback)
        bad_gz = tdp / "corrupt.json.gz"
        bad_gz.write_bytes(b"\x1f\x8b\x08\x00corrupt_zlib_stream")
        buf8 = io.StringIO()
        with redirect_stdout(buf8):
            rc_gz = main(["--primary-json", str(bad_gz), "--g-audit-json", str(a_path), "--receipt-json", str(rec_path), "--expected-pin", SYNTH_PIN, "--mode", "calibration", "--write-summary", str(tdp / "unused.json")])
        err_gz = strict_json_loads(buf8.getvalue())
        check("33_corrupt_gzip_clean_exit", rc_gz != 0 and err_gz["verdict"] == VERDICT_P1)

        # 34. Malformed JSON handled cleanly (non-zero exit, valid JSON)
        bad_js = tdp / "malformed.json"
        bad_js.write_text("{bad_json", encoding="utf-8")
        buf9 = io.StringIO()
        with redirect_stdout(buf9):
            rc_mj = main(["--primary-json", str(bad_js), "--g-audit-json", str(a_path), "--receipt-json", str(rec_path), "--expected-pin", SYNTH_PIN, "--mode", "calibration", "--write-summary", str(tdp / "unused2.json")])
        err_mj = strict_json_loads(buf9.getvalue())
        check("34_malformed_json_clean_exit", rc_mj != 0 and err_mj["verdict"] == VERDICT_P1)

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
    ap.add_argument("--expected-pin", type=str, help="Mandatory 40-hex solver_pin SHA anchored to openwave-m13-9-pin")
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

    def _safe_load(p: Path, label: str) -> tuple[bool, Any, tuple[str, str] | None]:
        try:
            obj, raw_b, dec_b = read_json_single_pass(p)
            return True, obj, (hashlib.sha256(raw_b).hexdigest(), hashlib.sha256(dec_b).hexdigest())
        except (OSError, UnicodeDecodeError, ValueError, json.JSONDecodeError, gzip.BadGzipFile, zlib.error, EOFError) as exc:
            print(strict_json_dumps({"task": "M13.9", "error_source": label, "verdict": VERDICT_P1 if label == "primary" else VERDICT_P2, "error": str(exc)}))
            return False, None, None

    ok_p, primary, prim_hashes = _safe_load(prim_path, "primary")
    if not ok_p:
        return 1

    audit = None
    aud_hashes: tuple[str, str] | None = None
    if aud_path is not None and aud_path.is_file():
        ok_a, audit, aud_hashes = _safe_load(aud_path, "g_audit")
        if not ok_a:
            return 2

    receipt_ok = False
    receipt_errors: list[str] = []
    verified_archive_commit: str | None = None
    if args.receipt_json is None:
        receipt_errors = ["missing_required_receipt_json"]
    else:
        ok_rc, receipt_obj, _ = _safe_load(args.receipt_json, "receipt")
        if not ok_rc:
            return 2
        receipt_ok, receipt_errors, verified_archive_commit = verify_receipt_single_read(
            receipt_obj,
            expected_pin=args.expected_pin,
            primary_slot_name=prim_path.name,
            audit_slot_name=aud_path.name if aud_path is not None else "m13_9_g_audit_raw.json",
            primary_hashes=prim_hashes,
            audit_hashes=aud_hashes,
        )

    summary_obj = None
    if args.summary_json is not None:
        ok_s, summary_obj, _ = _safe_load(args.summary_json, "summary")
        if not ok_s:
            return 2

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
        summary=summary_obj,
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
