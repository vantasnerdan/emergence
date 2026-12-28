#!/usr/bin/env python3
"""
M13.10 Hardened Standalone Raw-Series Replay & Exposing Mutation Suite (v2)
(Rows 2, 5, 6, 20, 23, 31 on pinned v0.2.1 @ 5f409928: P282, P272/0002, P259, P261, P276).

Hardened gold-standard verifier:
- Stdlib + NumPy ONLY (zero SciPy dependency); single-thread BLAS pinned before NumPy import.
- Strict RFC-8259 JSON parser rejecting NaN/Infinity AND duplicate keys via object_pairs_hook;
  clean error reporting on malformed JSON, bad gzip, zlib/EOF/OSError (zero raw tracebacks).
- Overflow-safe to_exact_int (abs <= 10**18) and finite-safe numeric/division/exp/sinh/polyfit
  guards (zero ZeroDivisionError, OverflowError, or NaN in strict_json_dumps).
- Exact primary `rungs` AND resolved `audit_config` binding, plus per-run integration metadata
  binding across ALL 6 rows (catching metadata-header-only relabeling to registered; making no
  claim of cryptographically authenticating fabricated archives).
- Literal `null` / missing / tampered summary rejection (`lean_ok`, `receipt_ok`, `p2_reasons`,
  `archive_binding`, flags, gates, 1e-10 relative scalars), P1-first per-row routing even on
  malformed `g_audit`/receipt/summary loads, and valid pre-armed partial-interruption scoping.
- Single-read decompressed-byte SHA-256 receipt binding directly to parsed payloads, separating
  `archive_commit` from mandatory `--expected-pin <40-hex>` anchored to `openwave-m13-10-pin-v2`.
- 100% pure-synthetic / disjoint `--run-fixtures` suite (`48/48` targeted fixtures; toy spec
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

SCHEMA_VERSION = "m13_10_v3"
VERDICT_P1 = "INCONCLUSIVE — NUMERICS"
VERDICT_P2 = "AUDIT CONFLICT — UNRESOLVED"
VERDICT_P3 = "PASSES ON V0.2.1 BENCHMARK (COMPATIBILITY SCOPE LABELED)"
VERDICT_P4 = "HONEST NEGATIVE / GATE MISS"

V021_COMMIT = "5f409928a37a2bb99b100a798d293ae198895e66"
ALL_ROWS = ("row2", "row5", "row6", "row20", "row23", "row31")
ROW_NUM = {"row2": 2, "row5": 5, "row6": 6, "row20": 20, "row23": 23, "row31": 31}

M_E_MEV = 0.51099895
ALPHA_WALL_INV = 137.0350228963814
ALPHA_WALL = 1.0 / ALPHA_WALL_INV
A_E_PDG = 0.00115965218
RY_EV = 0.5 * (M_E_MEV * 1.0e6) * (ALPHA_WALL ** 2)
HBAR_C_MEV_FM = 197.3269804
A0_FM = HBAR_C_MEV_FM / (M_E_MEV * ALPHA_WALL)
RHO_PDG = 775.26
OMEGA_PDG = 782.66
F_PI_MEV = 92.4
D_OVER_W_P272 = 5.020945798348426
MV_OVER_FPI_P272 = 8.41
# Exact P272 Attempt 0002 Dirichlet anchor (verify_p272_v2.py:365-371 & results.json)
M1_D_P272 = 1.7479103105827778
P272_MV_REF = MV_OVER_FPI_P272 * F_PI_MEV
P272_INV_D_REF = (P272_MV_REF / M1_D_P272) / D_OVER_W_P272
P282_MV_REF = 775.26
P282_S_REF = 0.4 * math.asinh(math.sqrt(10.0 ** 5 - 1.0))
P282_LAM1_BAND = (3.45, 3.60)
INV_E4_SQ_TARGET = 137.035999 / (4.0 * math.pi)
W_259_FM_REF = HBAR_C_MEV_FM / (P272_MV_REF / M1_D_P272)
Q_5WEYL = [1, 5, -7, -8, 9]
EXPECTED_SIGMAS = ["sigma_1.0", "sigma_2.0", "sigma_4.0"]
EXPECTED_H_STATES = [("1s", 1), ("2s", 2), ("3s", 3), ("2p", 2), ("3p", 3), ("3d", 3)]
LARMOR_T_END = 10.0
LARMOR_N_R1 = 151
LARMOR_N_R2 = 251

MODE_RUNGS: dict[str, dict[str, Any]] = {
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

MODE_AUDIT_CONFIG: dict[str, dict[str, Any]] = {
    "calibration": {
        "rk4_dt": 1.25e-3,
        "rk4_n_steps": 8000,
        "rk4_dt_eff": 1.25e-3,
        "lag_n": 32,
        "cheb_p282": 100,
        "cheb_p259": 240,
        "numerov_h": 0.025,
        "numerov_N": 1800,
        "numerov_h_eff": 0.025,
    },
    "registered": {
        "rk4_dt": 0.5e-3,
        "rk4_n_steps": 20000,
        "rk4_dt_eff": 0.5e-3,
        "lag_n": 48,
        "cheb_p282": 130,
        "cheb_p259": 300,
        "numerov_h": 0.015,
        "numerov_N": 3000,
        "numerov_h_eff": 0.015,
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
    "p272_inv_d": P272_INV_D_REF,
    "p272_mV": P272_MV_REF,
    "p282_mV": P282_MV_REF,
    "larmor_n_r1": LARMOR_N_R1,
    "larmor_n_r2": LARMOR_N_R2,
    "min_kk_modes_p282": 15,
    "min_kk_modes_p259": 10,
    "p282_n_modes_computed": 60,
    "p259_n_modes_computed": 80,
}


@contextmanager
def _fixture_toy_spec_ctx(
    *,
    larmor_n_r1: int = 61,
    larmor_n_r2: int = 101,
    min_kk_modes_p282: int = 5,
    min_kk_modes_p259: int = 7,
) -> Iterator[None]:
    """Confine toy fixture parameters strictly to run_fixtures(); NEVER active in production."""
    saved = copy.deepcopy(_ACTIVE_SPEC)
    _ACTIVE_SPEC["larmor_n_r1"] = larmor_n_r1
    _ACTIVE_SPEC["larmor_n_r2"] = larmor_n_r2
    _ACTIVE_SPEC["min_kk_modes_p282"] = min_kk_modes_p282
    _ACTIVE_SPEC["min_kk_modes_p259"] = min_kk_modes_p259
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
            af, ef = safe_float(act_v), safe_float(exp_v)
            if af is None or ef is None or abs(af - ef) > 1e-9 * max(abs(af), abs(ef), 1e-30):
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
    if meta.get("task") != "M13.10":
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
        ("primary", primary_slot_name, "m13_10_primary_raw", primary_hashes),
        ("g_audit", audit_slot_name, "m13_10_g_audit_raw", audit_hashes),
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


def _check_kaplan_root(
    rec: Any,
    *,
    expected_method: str,
    expected_mV: float,
    expected_inv_d: float | None = None,
    expected_xtol: float | None = None,
    expected_cheb_p282: int | None = None,
) -> tuple[bool, dict[str, float], str]:
    if not isinstance(rec, dict):
        return False, {}, "missing_kaplan_rec"
    if rec.get("solver_method") != expected_method:
        return False, {}, f"kaplan_method_mismatch(expected={expected_method})"
    if expected_xtol is not None:
        xt_v = safe_float(rec.get("xtol"))
        if xt_v is None or abs(xt_v - expected_xtol) > 1e-12 * abs(expected_xtol):
            return False, {}, f"kaplan_xtol_mismatch(expected={expected_xtol:g})"
    if expected_cheb_p282 is not None and to_exact_int(rec.get("cheb_p282")) != expected_cheb_p282:
        return False, {}, f"kaplan_cheb_p282_mismatch(expected={expected_cheb_p282})"

    inv_df = safe_float(rec.get("inv_d_MeV"))
    zf = safe_float(rec.get("z_e"))
    Mf = safe_float(rec.get("M_e_MeV"))
    mVf = safe_float(rec.get("m_V_MeV"))
    if any(v is None or v <= 0.0 for v in (inv_df, zf, Mf, mVf)):
        return False, {}, "bad_kaplan_scalars"
    assert inv_df is not None and zf is not None and Mf is not None and mVf is not None
    if abs(mVf - expected_mV) > 1e-6 * abs(expected_mV):
        return False, {}, f"kaplan_mV_mismatch({mVf}!={expected_mV})"
    if expected_inv_d is not None and abs(inv_df - expected_inv_d) > 1e-6 * abs(expected_inv_d):
        return False, {}, f"kaplan_inv_d_mismatch({inv_df}!={expected_inv_d})"
    if not (50.0 <= inv_df <= 120.0):
        return False, {}, f"kaplan_inv_d_out_of_range({inv_df})"
    if zf > 700.0:
        return False, {}, "kaplan_z_overflow"
    Md = safe_div(Mf, inv_df)
    if Md is None or Md <= 0.0:
        return False, {}, "kaplan_Md_div_fail"
    sh_z = math.sinh(zf)
    z_over_Md = safe_div(zf, Md)
    m_e_calc = safe_div(zf * inv_df, sh_z)
    Me_over_mV = safe_div(Mf, mVf)
    if z_over_Md is None or m_e_calc is None or Me_over_mV is None:
        return False, {}, "kaplan_ratio_fail"
    bc_res = abs(math.tanh(zf) - z_over_Md)
    return True, {"z_e": zf, "M_e_MeV": Mf, "m_e_MeV": m_e_calc, "bc_res": bc_res, "Me_over_mV": Me_over_mV, "inv_d_MeV": inv_df, "m_V_MeV": mVf}, "ok"


def _evaluate_row2(sec: Any, aud: Any, p1_init: list[str], p2_init: list[str], mode: str) -> dict[str, Any]:
    p1, p2, p4 = list(p1_init), list(p2_init), []
    scalars: dict[str, Any] = {}
    if not isinstance(sec, dict):
        return _route_verdict(2, p1 + ["missing_row2"], p2, [], {})
    disc = sec.get("disclosures")
    if not (isinstance(disc, dict) and disc.get("electron_mass_calibrated") is True):
        p1.append("missing_row2_disclosure")

    rungs = _ACTIVE_SPEC["mode_rungs"][mode]
    aud_cfg = _ACTIVE_SPEC["mode_audit_config"][mode]
    xt1, xt2 = float(rungs["kaplan_xtol"][0]), float(rungs["kaplan_xtol"][1])

    # Bind P282 slab proper depth (inv_d_MeV) to P282 S and Dirichlet eigenvalue lam1!
    p282_S = safe_float(sec.get("p282_S"))
    p282_lam1 = safe_float(sec.get("p282_lam1"))
    exp_p282_inv_d: float | None = None
    if p282_S is None or p282_lam1 is None:
        p1.append("missing_p282_slab_scale")
    elif abs(p282_S - P282_S_REF) > 1e-10 * P282_S_REF or not (P282_LAM1_BAND[0] <= p282_lam1 <= P282_LAM1_BAND[1]):
        p1.append(f"p282_slab_scale_out_of_bounds(S={p282_S},lam1={p282_lam1})")
    else:
        exp_p282_inv_d = (P282_MV_REF / math.sqrt(p282_lam1)) / (2.0 * p282_S)
        scalars["p282_lam1"] = p282_lam1
        scalars["p282_inv_d_MeV"] = exp_p282_inv_d

    slab_specs = {
        "p272": (float(_ACTIVE_SPEC["p272_mV"]), float(_ACTIVE_SPEC["p272_inv_d"])),
        "p282": (float(_ACTIVE_SPEC["p282_mV"]), exp_p282_inv_d),
    }

    roots: dict[str, dict[str, float]] = {}
    for slab, (exp_mV, exp_inv_d) in slab_specs.items():
        ok1, d1, m1 = _check_kaplan_root(sec.get(f"{slab}_R1"), expected_method="brentq", expected_mV=exp_mV, expected_inv_d=exp_inv_d, expected_xtol=xt1)
        ok2, d2, m2 = _check_kaplan_root(sec.get(f"{slab}_R2"), expected_method="brentq", expected_mV=exp_mV, expected_inv_d=exp_inv_d, expected_xtol=xt2)
        if not ok1:
            p1.append(f"{slab}_R1:{m1}")
        if not ok2:
            p1.append(f"{slab}_R2:{m2}")
        if ok1 and ok2:
            roots[slab] = d2
            scalars[f"{slab}_m_e_MeV"] = d2["m_e_MeV"]
            scalars[f"{slab}_z_e"] = d2["z_e"]
            scalars[f"{slab}_Me_over_mV"] = d2["Me_over_mV"]
            if abs(d1["inv_d_MeV"] - d2["inv_d_MeV"]) > 1e-12 * d2["inv_d_MeV"]:
                p1.append(f"{slab}_R1_R2_inv_d_mismatch")
            if abs(d2["z_e"] - d1["z_e"]) > 1e-9:
                p1.append(f"{slab}_refinement_fail")
            # Enforce Kaplan BC residual on BOTH R1 AND R2!
            if d1["bc_res"] > 1e-12:
                p1.append(f"{slab}_R1_bc_residual_fail({d1['bc_res']:.2e})")
            if d2["bc_res"] > 1e-12:
                p1.append(f"{slab}_R2_bc_residual_fail({d2['bc_res']:.2e})")

    if "p272" in roots:
        inv_d = roots["p272"]["inv_d_MeV"]
        m_mu_md = safe_div(105.6583755, inv_d)
        m_tau_md = safe_div(1776.86, inv_d)
        if m_mu_md is None or m_tau_md is None:
            p1.append("super_ceiling_div_fail")
        else:
            scalars["p272_mu_md"] = m_mu_md
            scalars["p272_tau_md"] = m_tau_md
            if not (m_mu_md > 1.0 and m_tau_md > 1.0 and sec.get("mutation_super_ceiling_root_exists") is False):
                p1.append("super_ceiling_mutation_fail")

    ma1_ratio = safe_float(sec.get("p282_m_a1_over_m_rho"))
    p272_mV = safe_float(sec.get("p272_mV_pred_MeV"))
    if ma1_ratio is None or p272_mV is None:
        p1.append("missing_second_observables")
    else:
        scalars["p282_m_a1_over_m_rho"] = ma1_ratio
        scalars["p272_mV_pred_MeV"] = p272_mV
        # Bind p272_mV_pred_MeV strictly to p272's own supplied m_V anchor (NOT independent!)
        if "p272" in roots and abs(p272_mV - roots["p272"]["m_V_MeV"]) > 1e-11 * roots["p272"]["m_V_MeV"]:
            p1.append("p272_mV_pred_unbound_to_mV_anchor")

    def phys_preds(r_map: dict[str, dict[str, float]], a1_r: float, mV_p: float) -> dict[str, bool]:
        out: dict[str, bool] = {}
        for slab in ("p272", "p282"):
            out[f"{slab}_m_e"] = slab in r_map and abs(r_map[slab]["m_e_MeV"] - M_E_MEV) <= 1e-7
            out[f"{slab}_bulk_mass_O1"] = slab in r_map and (0.5 <= r_map[slab]["Me_over_mV"] <= 1.5)
        out["p282_ma1_ratio"] = 1.55 <= a1_r <= 1.75
        out["p272_mV_pdg"] = abs(mV_p - RHO_PDG) / RHO_PDG <= 0.01 and abs(mV_p - OMEGA_PDG) / OMEGA_PDG <= 0.01
        return out

    p_preds: dict[str, bool] | None = None
    if "p272" in roots and "p282" in roots and ma1_ratio is not None and p272_mV is not None:
        p_preds = phys_preds(roots, ma1_ratio, p272_mV)
        for pk, pv in p_preds.items():
            if not pv:
                p4.append(f"{pk}_miss")

    if not isinstance(aud, dict):
        p2.append("missing_row2_g_audit")
    else:
        a_S = safe_float(aud.get("p282_S"))
        a_lam1 = safe_float(aud.get("p282_lam1"))
        a_ma1 = safe_float(aud.get("p282_m_a1_over_m_rho"))
        a_p272_mV = safe_float(aud.get("p272_mV_pred_MeV"))
        a_exp_p282_inv_d: float | None = None
        if a_S is None or a_lam1 is None or a_ma1 is None or a_p272_mV is None:
            p2.append("row2_audit_missing_independent_scale_or_axial_ratio")
        elif abs(a_S - P282_S_REF) > 1e-10 * P282_S_REF or not (P282_LAM1_BAND[0] <= a_lam1 <= P282_LAM1_BAND[1]):
            p2.append("row2_audit_p282_slab_scale_out_of_bounds")
        else:
            a_exp_p282_inv_d = (P282_MV_REF / math.sqrt(a_lam1)) / (2.0 * a_S)
            scalars["audit_p282_m_a1_over_m_rho"] = a_ma1
            if ma1_ratio is not None and abs(a_ma1 - ma1_ratio) > 1e-4:
                p2.append(f"row2_audit_ma1_ratio_disagree({abs(a_ma1 - ma1_ratio):.3e})")

        aud_slab_specs = {
            "p272": (float(_ACTIVE_SPEC["p272_mV"]), float(_ACTIVE_SPEC["p272_inv_d"])),
            "p282": (float(_ACTIVE_SPEC["p282_mV"]), a_exp_p282_inv_d),
        }
        a_roots: dict[str, dict[str, float]] = {}
        for slab, (exp_mV, exp_inv_d) in aud_slab_specs.items():
            oka, da, ma = _check_kaplan_root(
                aud.get(slab),
                expected_method="log_newton",
                expected_mV=exp_mV,
                expected_inv_d=exp_inv_d,
                expected_cheb_p282=int(aud_cfg["cheb_p282"]) if slab == "p282" else None,
            )
            if not oka or da["bc_res"] > 1e-12:
                p2.append(f"row2_audit_{slab}_invalid:{ma}")
            else:
                a_roots[slab] = da
                scalars[f"audit_{slab}_z_e"] = da["z_e"]
                if slab in roots:
                    if abs(da["inv_d_MeV"] - roots[slab]["inv_d_MeV"]) > 1e-5 * roots[slab]["inv_d_MeV"]:
                        p2.append(f"row2_audit_{slab}_inv_d_disagree")
                    if abs(da["z_e"] - roots[slab]["z_e"]) > 1e-9:
                        p2.append(f"row2_audit_{slab}_disagree")
        if "p272" in a_roots and a_p272_mV is not None and abs(a_p272_mV - a_roots["p272"]["m_V_MeV"]) > 1e-11 * a_roots["p272"]["m_V_MeV"]:
            p2.append("row2_audit_p272_mV_pred_mismatch")
        if len(a_roots) == 2 and p_preds is not None and a_ma1 is not None and a_p272_mV is not None:
            a_preds = phys_preds(a_roots, a_ma1, a_p272_mV)
            for pk in p_preds:
                if a_preds[pk] != p_preds[pk]:
                    p2.append(f"row2_audit_opposite_side:{pk}")

    return _route_verdict(2, p1, p2, p4, scalars)


def _fit_larmor(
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
        return False, 0.0, 0.0, "missing_larmor_trace"
    if expected_method is not None and trace.get("solver_method") != expected_method:
        return False, 0.0, 0.0, f"larmor_method_mismatch(expected={expected_method})"
    if expected_rtol is not None:
        rv = safe_float(trace.get("rtol"))
        if rv is None or abs(rv - expected_rtol) > 1e-12 * abs(expected_rtol):
            return False, 0.0, 0.0, f"larmor_rtol_mismatch(expected={expected_rtol:g})"
    if expected_atol is not None:
        av = safe_float(trace.get("atol"))
        if av is None or abs(av - expected_atol) > 1e-12 * abs(expected_atol):
            return False, 0.0, 0.0, f"larmor_atol_mismatch(expected={expected_atol:g})"
    if expected_rk4_n_steps is not None and to_exact_int(trace.get("rk4_n_steps")) != expected_rk4_n_steps:
        return False, 0.0, 0.0, f"larmor_rk4_n_steps_mismatch(expected={expected_rk4_n_steps})"
    if expected_rk4_dt_eff is not None:
        dv = safe_float(trace.get("rk4_dt_eff"))
        if dv is None or abs(dv - expected_rk4_dt_eff) > 1e-12 * abs(expected_rk4_dt_eff):
            return False, 0.0, 0.0, f"larmor_rk4_dt_eff_mismatch(expected={expected_rk4_dt_eff:g})"

    ts = as_finite_array(trace.get("t"), min_len=21)
    sx = as_finite_array(trace.get("Sx"), min_len=21)
    sy = as_finite_array(trace.get("Sy"), min_len=21)
    sz = as_finite_array(trace.get("Sz"), min_len=21)
    if ts is None or sx is None or sy is None or sz is None or not (len(ts) == len(sx) == len(sy) == len(sz)):
        return False, 0.0, 0.0, "bad_larmor_arrays"
    if expected_len is not None and len(ts) != expected_len:
        return False, 0.0, 0.0, f"larmor_len_expected_{expected_len}_got_{len(ts)}"
    if not bool(np.all(np.diff(ts) > 0.0)):
        return False, 0.0, 0.0, "nonmonotonic_larmor_t"
    if abs(float(ts[0])) > 1e-12 or abs(float(ts[-1]) - LARMOR_T_END) > 1e-9:
        return False, 0.0, 0.0, "larmor_t_window_mismatch"
    norms = np.sqrt(sx * sx + sy * sy + sz * sz)
    if not bool(np.all(np.isfinite(norms))):
        return False, 0.0, 0.0, "nonfinite_larmor_norm"
    drift = float(np.max(np.abs(norms - 0.5)))
    ang = np.unwrap(np.arctan2(-sy, sx))
    omega = safe_linfit_slope(ts, ang)
    if omega is None:
        return False, 0.0, 0.0, "larmor_slope_fail"
    return True, omega, drift, "ok"


def _evaluate_row5(sec: Any, aud: Any, p1_init: list[str], p2_init: list[str], mode: str) -> dict[str, Any]:
    p1, p2, p4 = list(p1_init), list(p2_init), []
    scalars: dict[str, Any] = {}
    if not isinstance(sec, dict):
        return _route_verdict(5, p1 + ["missing_row5"], p2, [], {})
    disc = sec.get("disclosures")
    if not (isinstance(disc, dict) and disc.get("dirac_action_inherited") is True):
        p1.append("missing_row5_disclosure")

    rungs = _ACTIVE_SPEC["mode_rungs"][mode]
    aud_cfg = _ACTIVE_SPEC["mode_audit_config"][mode]
    rt1, rt2 = float(rungs["ode_rtol"][0]), float(rungs["ode_rtol"][1])
    at1, at2 = float(rungs["ode_atol"][0]), float(rungs["ode_atol"][1])

    g_tree = safe_float(sec.get("g_tree"))
    alpha_inv = safe_float(sec.get("alpha_wall_inv"))
    g_1loop: float | None = None
    a_e: float | None = None
    if g_tree is None or alpha_inv is None or alpha_inv <= 0.0:
        p1.append("bad_g_alpha_inputs")
    else:
        a_e = safe_div(1.0, alpha_inv * 2.0 * math.pi)
        if a_e is None:
            p1.append("alpha_inv_overflow")
        else:
            g_1loop = g_tree * (1.0 + a_e)
            if not math.isfinite(g_1loop) or g_1loop <= 0.0:
                g_1loop = None
                p1.append("g_1loop_invalid")
            else:
                scalars["g_tree"] = g_tree
                scalars["a_e_schwinger"] = a_e
                scalars["g_1loop"] = g_1loop

    ok1, w1, d1, m1 = _fit_larmor(
        sec.get("larmor_R1"),
        expected_len=int(_ACTIVE_SPEC["larmor_n_r1"]),
        expected_method="DOP853",
        expected_rtol=rt1,
        expected_atol=at1,
    )
    ok2, w2, d2, m2 = _fit_larmor(
        sec.get("larmor_R2"),
        expected_len=int(_ACTIVE_SPEC["larmor_n_r2"]),
        expected_method="DOP853",
        expected_rtol=rt2,
        expected_atol=at2,
    )
    if not ok1:
        p1.append(f"larmor_R1:{m1}")
    if not ok2:
        p1.append(f"larmor_R2:{m2}")
    if ok1 and ok2:
        scalars["omega_L_R2"] = w2
        scalars["norm_drift_R2"] = d2
        if abs(w2 - w1) > 1e-9:
            p1.append(f"larmor_refinement_fail({abs(w2 - w1):.3e})")
        if d1 > 1e-8 or d2 > 1e-11 or d2 > d1 + 1e-13:
            p1.append(f"larmor_norm_drift_fail(R1={d1:.3e},R2={d2:.3e})")

    divB = safe_float(sec.get("dipole_divB"))
    dr = as_finite_array(sec.get("dipole_r"), min_len=4)
    db = as_finite_array(sec.get("dipole_Bmag"), min_len=4)
    dip_slope: float | None = None
    if divB is None or dr is None or db is None or len(dr) != len(db) or not bool(np.all(dr > 0.0)) or not bool(np.all(db > 0.0)):
        p1.append("bad_dipole_arrays")
    else:
        dip_slope = safe_linfit_slope(np.log(dr), np.log(db))
        if dip_slope is None:
            p1.append("dipole_slope_fail")
        else:
            scalars["dipole_divB"] = abs(divB)
            scalars["dipole_slope"] = dip_slope
            if abs(divB) > 1e-11:
                p1.append(f"dipole_divB_fail({abs(divB):.2e})")

    # Require positive g = +1.0 AND preserved spinor norm (|S| = 0.5) on mutation_g1!
    okm, wm, dm, mm = _fit_larmor(
        sec.get("mutation_g1"),
        expected_len=int(_ACTIVE_SPEC["larmor_n_r1"]),
        expected_method="DOP853",
        expected_rtol=rt2,
        expected_atol=at2,
    )
    if not okm:
        p1.append(f"mutation_g1:{mm}")
    else:
        if dm > 1e-11:
            p1.append(f"g1_mutation_norm_drift_fail({dm:.3e})")
        if g_1loop is not None:
            scalars["mutation_g1_omega"] = wm
            rel_mut = safe_div(abs(wm - g_1loop), g_1loop)
            if not (wm > 0.0 and abs(wm - 1.0) <= 1e-4) or rel_mut is None or rel_mut < 0.49:
                p1.append(f"g1_mutation_failed_to_expose({wm:.4f})")

    def phys_preds(w_v: float, slope_v: float | None) -> dict[str, bool]:
        return {
            "g_tree_2": bool(g_tree is not None and abs(g_tree - 2.0) <= 1e-12),
            "schwinger_pdg": bool(a_e is not None and abs(a_e - A_E_PDG) / A_E_PDG <= 0.005),
            "larmor_freq": bool(g_1loop is not None and abs(w_v - g_1loop) <= 1e-8),
            "dipole_slope": bool(slope_v is not None and abs(slope_v + 3.0) <= 1e-10),
        }

    p_preds: dict[str, bool] | None = None
    if ok2:
        p_preds = phys_preds(w2, dip_slope)
        for pk, pv in p_preds.items():
            if not pv:
                p4.append(f"{pk}_miss")

    if not isinstance(aud, dict):
        p2.append("missing_row5_g_audit")
    else:
        oka, wa, da, ma = _fit_larmor(
            aud.get("larmor_trace"),
            expected_method="RK4",
            expected_rk4_n_steps=int(aud_cfg["rk4_n_steps"]),
            expected_rk4_dt_eff=float(aud_cfg["rk4_dt_eff"]),
        )
        dra = as_finite_array(aud.get("dipole_r"), min_len=4)
        dba = as_finite_array(aud.get("dipole_Bmag"), min_len=4)
        dip_slope_a: float | None = None
        if dra is not None and dba is not None and len(dra) == len(dba) and bool(np.all(dra > 0.0)) and bool(np.all(dba > 0.0)):
            dip_slope_a = safe_linfit_slope(np.log(dra), np.log(dba))
        if not oka or da > 1e-11:
            p2.append(f"row5_audit_invalid:{ma}")
        if dip_slope_a is None:
            p2.append("row5_audit_missing_dipole_arrays")
        if oka and da <= 1e-11 and dip_slope_a is not None and ok2 and p_preds is not None:
            scalars["audit_omega_L"] = wa
            scalars["audit_dipole_slope"] = dip_slope_a
            if abs(wa - w2) > 1e-6:
                p2.append(f"row5_audit_disagree({abs(wa - w2):.3e})")
            if dip_slope is not None and abs(dip_slope_a - dip_slope) > 1e-6:
                p2.append(f"row5_audit_dipole_slope_disagree({abs(dip_slope_a - dip_slope):.3e})")
            a_preds = phys_preds(wa, dip_slope_a)
            for pk in p_preds:
                if a_preds[pk] != p_preds[pk]:
                    p2.append(f"row5_audit_opposite_side:{pk}")

    return _route_verdict(5, p1, p2, p4, scalars)


def _evaluate_row6(sec: Any, aud: Any, p1_init: list[str], p2_init: list[str], mode: str) -> dict[str, Any]:
    p1, p2, p4 = list(p1_init), list(p2_init), []
    scalars: dict[str, Any] = {}
    if not isinstance(sec, dict):
        return _route_verdict(6, p1 + ["missing_row6"], p2, [], {})
    disc = sec.get("disclosures")
    if not (isinstance(disc, dict) and disc.get("dirac_spin_density_inherited") is True):
        p1.append("missing_row6_disclosure")

    rungs = _ACTIVE_SPEC["mode_rungs"][mode]
    aud_cfg = _ACTIVE_SPEC["mode_audit_config"][mode]
    n1_exp, n2_exp = int(rungs["spin_N"][0]), int(rungs["spin_N"][1])
    if sec.get("solver_method") != "fd4_cartesian_3d":
        p1.append("row6_solver_method_mismatch")
    if to_exact_int(sec.get("grid_R1_N")) != n1_exp or to_exact_int(sec.get("grid_R2_N")) != n2_exp:
        p1.append(f"row6_grid_N_mismatch(expected={n1_exp}/{n2_exp})")

    r1 = sec.get("Jz_R1")
    r2 = sec.get("Jz_R2")
    vals2: list[float] = []
    if not (isinstance(r1, dict) and isinstance(r2, dict)):
        p1.append("missing_Jz_rungs")
    else:
        # Bind each rung payload to its own grid N (catching whole Jz_R2 -> Jz_R1 copies!)
        if to_exact_int(r1.get("N")) != n1_exp:
            p1.append(f"Jz_R1_N_mismatch(expected={n1_exp})")
        if to_exact_int(r2.get("N")) != n2_exp:
            p1.append(f"Jz_R2_N_mismatch(expected={n2_exp})")
        for k in EXPECTED_SIGMAS:
            v1, v2 = safe_float(r1.get(k)), safe_float(r2.get(k))
            if v1 is None or v2 is None:
                p1.append(f"bad_Jz_{k}")
            else:
                scalars[f"R2_{k}"] = v2
                vals2.append(v2)
                if abs(v2 - v1) > 1e-6:
                    p1.append(f"Jz_refinement_fail_{k}")

    j_scal = safe_float(sec.get("mutation_scalar_Jz"))
    if j_scal is None or abs(j_scal) > 1e-10:
        p1.append("scalar_spin0_mutation_fail")
    else:
        scalars["mutation_scalar_Jz"] = j_scal

    def phys_preds(vs: list[float]) -> dict[str, bool]:
        if len(vs) != 3:
            return {"Jz_half": False, "Jz_width_indep": False}
        return {"Jz_half": max(abs(v - 0.5) for v in vs) <= 1e-5, "Jz_width_indep": (max(vs) - min(vs)) <= 1e-6}

    p_preds: dict[str, bool] | None = None
    if len(vals2) == 3:
        p_preds = phys_preds(vals2)
        for pk, pv in p_preds.items():
            if not pv:
                p4.append(f"{pk}_miss")

    if not isinstance(aud, dict):
        p2.append("missing_row6_g_audit")
    else:
        if aud.get("solver_method") != "gauss_laguerre" or to_exact_int(aud.get("lag_n")) != int(aud_cfg["lag_n"]):
            p2.append("row6_audit_method_or_lag_n_mismatch")
        va_opt = [safe_float(aud.get(k)) for k in EXPECTED_SIGMAS]
        if any(v is None for v in va_opt):
            p2.append("row6_audit_invalid")
        else:
            va_f = [float(v) for v in va_opt if v is not None]
            scalars["audit_Jz_mean"] = float(np.mean(va_f))
            if len(vals2) == 3 and p_preds is not None:
                if max(abs(a - b) for a, b in zip(va_f, vals2)) > 1e-5:
                    p2.append("row6_audit_disagree")
                a_preds = phys_preds(va_f)
                for pk in p_preds:
                    if a_preds[pk] != p_preds[pk]:
                        p2.append(f"row6_audit_opposite_side:{pk}")

    return _route_verdict(6, p1, p2, p4, scalars)


def _kk_spectra_match(a: Any, b: Any, tol: float = 1e-13) -> bool:
    if not (isinstance(a, dict) and isinstance(b, dict)):
        return False
    ma = as_finite_array(a.get("kk_masses"), min_len=1)
    mb = as_finite_array(b.get("kk_masses"), min_len=1)
    wa = as_finite_array(a.get("kk_weights"), min_len=1)
    wb = as_finite_array(b.get("kk_weights"), min_len=1)
    if ma is None or mb is None or wa is None or wb is None:
        return False
    if ma.shape != mb.shape or wa.shape != wb.shape:
        return False
    return bool(np.max(np.abs(ma - mb)) <= tol and np.max(np.abs(wa - wb)) <= tol)


def _coulomb_and_alpha_from_kk(
    spec: Any,
    r_far: list[float] | None = None,
    *,
    expected_N: int | None = None,
    expected_cheb_M: int | None = None,
    expected_method: str | None = None,
    min_modes: int = 3,
    expected_n_modes_computed: int | None = None,
    require_nonzero_weights: bool = True,
    model_kind: str | None = None,
) -> tuple[bool, dict[str, float], str]:
    if not isinstance(spec, dict):
        return False, {}, "missing_kk_spectrum"
    if expected_method is not None and spec.get("solver_method") != expected_method:
        return False, {}, f"kk_method_mismatch(expected={expected_method})"
    if expected_N is not None and to_exact_int(spec.get("N")) != expected_N:
        return False, {}, f"kk_N_mismatch(expected={expected_N})"
    if expected_cheb_M is not None and to_exact_int(spec.get("cheb_M")) != expected_cheb_M:
        return False, {}, f"kk_cheb_M_mismatch(expected={expected_cheb_M})"
    if expected_n_modes_computed is not None:
        nmc = to_exact_int(spec.get("n_modes_computed"))
        if nmc is None or nmc < expected_n_modes_computed:
            return False, {}, f"kk_n_modes_computed_fail(expected>={expected_n_modes_computed},got={nmc})"
    if model_kind == "p259":
        u0_sq = safe_float(spec.get("u0_sq_0"))
        if u0_sq is None or abs(u0_sq - 0.75) > 5e-3:
            return False, {}, f"p259_u0_sq_0_mismatch({u0_sq})"
        m1_ev = safe_float(spec.get("m1_odd_eval"))
        u1_sq = safe_float(spec.get("m1_odd_u1_sq_0"))
        if m1_ev is None or abs(m1_ev - 3.0) > 5e-2:
            return False, {}, f"p259_m1_odd_eval_mismatch({m1_ev})"
        if u1_sq is None or u1_sq < 0.0 or u1_sq > 1e-10:
            return False, {}, f"p259_m1_odd_u1_sq_0_fail({u1_sq})"
    elif model_kind == "p282":
        p0_s2 = safe_float(spec.get("psi0_S2"))
        if p0_s2 is None or p0_s2 <= 0.0:
            return False, {}, f"p282_psi0_S2_invalid({p0_s2})"

    masses = as_finite_array(spec.get("kk_masses"), min_len=min_modes)
    weights = as_finite_array(spec.get("kk_weights"), min_len=min_modes)
    if masses is None or weights is None or len(masses) != len(weights):
        return False, {}, f"bad_kk_arrays(min_modes={min_modes})"
    if not (bool(np.all(masses > 0.0)) and bool(np.all(weights >= 0.0))):
        return False, {}, "nonpositive_kk_entries"
    if not bool(np.all(np.diff(masses) >= -1e-12)):
        return False, {}, "nonmonotonic_kk_masses"
    if require_nonzero_weights:
        w_cut = 1e-14 if model_kind == "p282" else (1e-12 if model_kind == "p259" else 0.0)
        n_retained = int(np.sum(weights > w_cut))
        if n_retained < min_modes:
            return False, {}, f"kk_insufficient_nonzero_modes({n_retained}<{min_modes},cut={w_cut:g})"
        if float(np.sum(weights)) <= 1e-6:
            return False, {}, "kk_all_zero_weights"
    r_grid = np.asarray(r_far if r_far is not None else [5.0, 10.0, 20.0, 50.0], dtype=np.float64)
    v_list: list[float] = []
    for rv in r_grid:
        arg = np.clip(-masses * rv, -700.0, 0.0)
        val = (1.0 + float(np.sum(weights * np.exp(arg)))) / float(rv)
        if not math.isfinite(val) or val <= 0.0:
            return False, {}, "kk_potential_nonfinite"
        v_list.append(val)
    slope = safe_linfit_slope(np.log(r_grid), np.log(np.asarray(v_list, dtype=np.float64)))
    if slope is None:
        return False, {}, "kk_slope_fail"

    def alpha_eff(rv: float) -> float | None:
        mr = masses * rv
        if not bool(np.all(np.isfinite(mr))):
            return None
        arg = np.clip(-mr, -700.0, 0.0)
        val = 1.0 + float(np.sum(weights * (1.0 + mr) * np.exp(arg)))
        return val if math.isfinite(val) else None

    a20, a10, a2, a05 = alpha_eff(20.0), alpha_eff(10.0), alpha_eff(2.0), alpha_eff(0.5)
    if any(v is None for v in (a20, a10, a2, a05)):
        return False, {}, "kk_alpha_nonfinite"
    assert a20 is not None and a10 is not None and a2 is not None and a05 is not None
    return True, {"far_slope": slope, "alpha_r20": a20, "alpha_r10": a10, "alpha_r2": a2, "alpha_r0p5": a05}, "ok"


def _evaluate_row20(sec: Any, aud: Any, p1_init: list[str], p2_init: list[str], mode: str) -> dict[str, Any]:
    p1, p2, p4 = list(p1_init), list(p2_init), []
    scalars: dict[str, Any] = {}
    if not isinstance(sec, dict):
        return _route_verdict(20, p1 + ["missing_row20"], p2, [], {})
    disc = sec.get("disclosures")
    if not (isinstance(disc, dict) and disc.get("maxwell_declared_and_face_99pct_disclosed") is True):
        p1.append("missing_row20_disclosure")

    rungs = _ACTIVE_SPEC["mode_rungs"][mode]
    aud_cfg = _ACTIVE_SPEC["mode_audit_config"][mode]

    bulk_e = safe_float(sec.get("p282_bulk_inv_e2"))
    face_e = safe_float(sec.get("p282_face_delta_inv_e2"))
    face_frac: float | None = None
    if bulk_e is None or face_e is None or bulk_e <= 0.0 or face_e <= 0.0:
        p1.append("bad_p282_inv_e2_split")
    else:
        tot_e = bulk_e + face_e
        face_frac = safe_div(face_e, tot_e)
        if face_frac is None:
            p1.append("p282_face_frac_fail")
        else:
            scalars["p282_face_fraction"] = face_frac
            if abs(tot_e - INV_E4_SQ_TARGET) > 1e-4:
                p1.append(f"p282_face_total_normalization_mismatch({tot_e:.6f}!={INV_E4_SQ_TARGET:.6f})")
            if (tot_e - bulk_e) / tot_e <= 0.98:
                p1.append("p282_zero_face_mutation_fail")

    z1_l1 = safe_float(sec.get("mutation_Z1_inv_e2_L10"))
    z1_l2 = safe_float(sec.get("mutation_Z1_inv_e2_L20"))
    if z1_l1 is None or z1_l2 is None or z1_l1 <= 0.0 or z1_l2 <= 1.8 * z1_l1:
        p1.append("flat_bulk_Z1_delocalization_mut_fail")

    m1_ev_top = safe_float(sec.get("p259_m1_odd_eval"))
    u1_sq = safe_float(sec.get("p259_m1_odd_u1_sq_0"))
    if m1_ev_top is None or abs(m1_ev_top - 3.0) > 5e-2 or u1_sq is None or u1_sq < 0.0 or u1_sq > 1e-10:
        p1.append("p259_odd_mode_decoupling_fail")

    slopes_r2: dict[str, float] = {}
    for model, n_key, meth, min_k, n_comp_k in (
        ("p282", "p282_N", "tridiag_fd2", "min_kk_modes_p282", "p282_n_modes_computed"),
        ("p259", "p259_N", "pentadiag_fd4", "min_kk_modes_p259", "p259_n_modes_computed"),
    ):
        n1_e, n2_e = int(rungs[n_key][0]), int(rungs[n_key][1])
        ok1, d1, m1 = _coulomb_and_alpha_from_kk(
            sec.get(f"{model}_R1"),
            expected_N=n1_e,
            expected_method=meth,
            min_modes=int(_ACTIVE_SPEC[min_k]),
            expected_n_modes_computed=int(_ACTIVE_SPEC[n_comp_k]),
            model_kind=model,
        )
        ok2, d2, m2 = _coulomb_and_alpha_from_kk(
            sec.get(f"{model}_R2"),
            expected_N=n2_e,
            expected_method=meth,
            min_modes=int(_ACTIVE_SPEC[min_k]),
            expected_n_modes_computed=int(_ACTIVE_SPEC[n_comp_k]),
            model_kind=model,
        )
        if not ok1:
            p1.append(f"{model}_R1:{m1}")
        if not ok2:
            p1.append(f"{model}_R2:{m2}")
        if ok1 and ok2:
            slopes_r2[model] = d2["far_slope"]
            scalars[f"{model}_far_slope"] = d2["far_slope"]
            if abs(d2["far_slope"] - d1["far_slope"]) > 1e-4:
                p1.append(f"{model}_slope_refinement_fail")

    def phys_preds(sl: dict[str, float], ff: float | None) -> dict[str, bool]:
        return {
            "p282_coulomb_slope": "p282" in sl and abs(sl["p282"] + 1.0) <= 1e-3,
            "p259_coulomb_slope": "p259" in sl and abs(sl["p259"] + 1.0) <= 1e-3,
            "p282_face_fraction": bool(ff is not None and 0.985 <= ff <= 0.995),
        }

    p_preds: dict[str, bool] | None = None
    if len(slopes_r2) == 2:
        p_preds = phys_preds(slopes_r2, face_frac)
        for pk, pv in p_preds.items():
            if not pv:
                p4.append(f"{pk}_miss")

    if not isinstance(aud, dict):
        p2.append("missing_row20_g_audit")
    else:
        a_bulk = safe_float(aud.get("p282_bulk_inv_e2"))
        a_face = safe_float(aud.get("p282_face_delta_inv_e2"))
        a_face_frac: float | None = None
        if a_bulk is None or a_face is None or a_bulk <= 0.0 or a_face <= 0.0:
            p2.append("row20_audit_missing_face_split")
        else:
            a_tot = a_bulk + a_face
            a_face_frac = safe_div(a_face, a_tot)
            if a_face_frac is None:
                p2.append("row20_audit_face_frac_overflow")
            else:
                scalars["audit_p282_face_fraction"] = a_face_frac
                if abs(a_tot - INV_E4_SQ_TARGET) > 1e-4:
                    p2.append("row20_audit_face_total_normalization_mismatch")
                if face_frac is not None and abs(a_face_frac - face_frac) > 1e-4:
                    p2.append("row20_audit_face_fraction_disagree")
        a_sl: dict[str, float] = {}
        for model, c_key, min_k, n_comp_k in (
            ("p282", "cheb_p282", "min_kk_modes_p282", "p282_n_modes_computed"),
            ("p259", "cheb_p259", "min_kk_modes_p259", "p259_n_modes_computed"),
        ):
            oka, da, ma = _coulomb_and_alpha_from_kk(
                aud.get(model),
                expected_cheb_M=int(aud_cfg[c_key]),
                expected_method="chebyshev_lobatto_galerkin",
                min_modes=int(_ACTIVE_SPEC[min_k]),
                expected_n_modes_computed=int(_ACTIVE_SPEC[n_comp_k]),
                model_kind=model,
            )
            if not oka:
                p2.append(f"row20_audit_{model}_invalid:{ma}")
            else:
                a_sl[model] = da["far_slope"]
                scalars[f"audit_{model}_far_slope"] = da["far_slope"]
                if model in slopes_r2 and abs(da["far_slope"] - slopes_r2[model]) > 1e-3:
                    p2.append(f"row20_audit_{model}_disagree")
        if len(a_sl) == 2 and a_face_frac is not None and p_preds is not None:
            a_preds = phys_preds(a_sl, a_face_frac)
            for pk in p_preds:
                if a_preds[pk] != p_preds[pk]:
                    p2.append(f"row20_audit_opposite_side:{pk}")

    return _route_verdict(20, p1, p2, p4, scalars)


def _evaluate_row23(
    sec: Any,
    aud: Any,
    p1_init: list[str],
    p2_init: list[str],
    mode: str,
    *,
    p_row20: Any = None,
    a_row20: Any = None,
) -> dict[str, Any]:
    p1, p2, p4 = list(p1_init), list(p2_init), []
    scalars: dict[str, Any] = {}
    if not isinstance(sec, dict):
        return _route_verdict(23, p1 + ["missing_row23"], p2, [], {})
    disc = sec.get("disclosures")
    if not (isinstance(disc, dict) and disc.get("one_loop_qed_standard_and_p282_face_diluted_disclosed") is True):
        p1.append("missing_row23_disclosure")

    rungs = _ACTIVE_SPEC["mode_rungs"][mode]
    aud_cfg = _ACTIVE_SPEC["mode_audit_config"][mode]

    qs_raw = sec.get("p261_charges")
    qs = [to_exact_int(q) for q in qs_raw] if isinstance(qs_raw, list) else None
    if not (qs is not None and all(q is not None for q in qs) and qs == Q_5WEYL and sum(qs) == 0 and sum(q ** 3 for q in qs) == 0 and sum(q ** 2 for q in qs) == 220):
        p1.append("p261_5weyl_anomaly_fail")
    alpha_mZ = ALPHA_WALL_INV - (2.0 / (3.0 * math.pi)) * math.log(91187.6 / M_E_MEV)
    scalars["qed_alpha_inv_mZ"] = alpha_mZ

    okm, dm, mm = _coulomb_and_alpha_from_kk(sec.get("mutation_zero_kk"), require_nonzero_weights=False)
    if not okm:
        p1.append(f"mutation_zero_kk:{mm}")
    elif abs(dm["alpha_r0p5"] - 1.0) > 1e-12:
        p1.append(f"zero_kk_mutation_failed_to_flatten({dm['alpha_r0p5']:.6f})")

    ALL_RADII_TOLS = (("alpha_r0p5", 1e-3), ("alpha_r2", 1e-3), ("alpha_r10", 5e-4), ("alpha_r20", 5e-4))
    r2_data: dict[str, dict[str, float]] = {}
    for model, n_key, meth, min_k, n_comp_k in (
        ("p282", "p282_N", "tridiag_fd2", "min_kk_modes_p282", "p282_n_modes_computed"),
        ("p259", "p259_N", "pentadiag_fd4", "min_kk_modes_p259", "p259_n_modes_computed"),
    ):
        n1_e, n2_e = int(rungs[n_key][0]), int(rungs[n_key][1])
        ok1, d1, m1 = _coulomb_and_alpha_from_kk(
            sec.get(f"{model}_R1"),
            expected_N=n1_e,
            expected_method=meth,
            min_modes=int(_ACTIVE_SPEC[min_k]),
            expected_n_modes_computed=int(_ACTIVE_SPEC[n_comp_k]),
            model_kind=model,
        )
        ok2, d2, m2 = _coulomb_and_alpha_from_kk(
            sec.get(f"{model}_R2"),
            expected_N=n2_e,
            expected_method=meth,
            min_modes=int(_ACTIVE_SPEC[min_k]),
            expected_n_modes_computed=int(_ACTIVE_SPEC[n_comp_k]),
            model_kind=model,
        )
        if not ok1:
            p1.append(f"{model}_R1:{m1}")
        if not ok2:
            p1.append(f"{model}_R2:{m2}")
        if ok1 and ok2:
            r2_data[model] = d2
            scalars[f"{model}_alpha_r0p5"] = d2["alpha_r0p5"]
            scalars[f"{model}_alpha_r2"] = d2["alpha_r2"]
            scalars[f"{model}_alpha_r10"] = d2["alpha_r10"]
            scalars[f"{model}_alpha_r20"] = d2["alpha_r20"]
            # Check R1 vs R2 across ALL declared radii (not just r = 0.5!)
            for rk_rad, tol_r in ALL_RADII_TOLS:
                if abs(d2[rk_rad] - d1[rk_rad]) > tol_r:
                    p1.append(f"{model}_alpha_refinement_fail_{rk_rad}")
        # Shared-spectrum consistency with Row 20 when Row 20 is present & complete
        if isinstance(p_row20, dict) and p_row20.get("complete") is True:
            for rung_tag in ("R1", "R2"):
                if not _kk_spectra_match(sec.get(f"{model}_{rung_tag}"), p_row20.get(f"{model}_{rung_tag}")):
                    p1.append(f"row23_row20_shared_spectrum_mismatch_{model}_{rung_tag}")

    def phys_preds(dm_map: dict[str, dict[str, float]]) -> dict[str, bool]:
        out: dict[str, bool] = {}
        for model in ("p282", "p259"):
            d = dm_map.get(model)
            out[f"{model}_monotonic_running"] = d is not None and (d["alpha_r0p5"] > d["alpha_r2"] > d["alpha_r10"] >= 1.0)
        d259, d282 = dm_map.get("p259"), dm_map.get("p282")
        out["p259_far_unity_10w"] = d259 is not None and abs(d259["alpha_r10"] - 1.0) <= 1e-5
        out["p282_far_unity_20"] = d282 is not None and abs(d282["alpha_r10"] - 1.0) <= 5e-4 and abs(d282["alpha_r20"] - 1.0) <= 1e-5
        out["p259_short_dist_rise"] = d259 is not None and d259["alpha_r0p5"] > 1.2
        out["qed_alpha_mZ"] = 134.0 <= alpha_mZ <= 135.0
        return out

    p_preds: dict[str, bool] | None = None
    if len(r2_data) == 2:
        p_preds = phys_preds(r2_data)
        for pk, pv in p_preds.items():
            if not pv:
                p4.append(f"{pk}_miss")

    if not isinstance(aud, dict):
        p2.append("missing_row23_g_audit")
    else:
        a_map: dict[str, dict[str, float]] = {}
        for model, c_key, min_k, n_comp_k in (
            ("p282", "cheb_p282", "min_kk_modes_p282", "p282_n_modes_computed"),
            ("p259", "cheb_p259", "min_kk_modes_p259", "p259_n_modes_computed"),
        ):
            oka, da, ma = _coulomb_and_alpha_from_kk(
                aud.get(model),
                expected_cheb_M=int(aud_cfg[c_key]),
                expected_method="chebyshev_lobatto_galerkin",
                min_modes=int(_ACTIVE_SPEC[min_k]),
                expected_n_modes_computed=int(_ACTIVE_SPEC[n_comp_k]),
                model_kind=model,
            )
            if not oka:
                p2.append(f"row23_audit_{model}_invalid:{ma}")
            else:
                a_map[model] = da
                scalars[f"audit_{model}_alpha_r0p5"] = da["alpha_r0p5"]
                scalars[f"audit_{model}_alpha_r2"] = da["alpha_r2"]
                # Compare primary R2 vs audit across ALL declared radii!
                if model in r2_data:
                    for rk_rad, tol_r in ALL_RADII_TOLS:
                        if abs(da[rk_rad] - r2_data[model][rk_rad]) > tol_r:
                            p2.append(f"row23_audit_{model}_disagree_{rk_rad}")
            if isinstance(a_row20, dict) and a_row20.get("complete") is True:
                if not _kk_spectra_match(aud.get(model), a_row20.get(model)):
                    p2.append(f"row23_row20_audit_shared_spectrum_mismatch_{model}")
        if len(a_map) == 2 and p_preds is not None:
            a_preds = phys_preds(a_map)
            for pk in p_preds:
                if a_preds[pk] != p_preds[pk]:
                    p2.append(f"row23_audit_opposite_side:{pk}")

    return _route_verdict(23, p1, p2, p4, scalars)


def _recompute_wall_shift(kk_spec: Any, w_fm: float) -> float | None:
    if not isinstance(kk_spec, dict) or not (math.isfinite(w_fm) and w_fm > 0.0):
        return None
    masses = as_finite_array(kk_spec.get("kk_masses"), min_len=1)
    weights = as_finite_array(kk_spec.get("kk_weights"), min_len=1)
    if masses is None or weights is None or len(masses) != len(weights):
        return None
    if not (bool(np.all(masses > 0.0)) and bool(np.all(weights >= 0.0))):
        return None
    w_over_a0 = w_fm / A0_FM
    if not (math.isfinite(w_over_a0) and w_over_a0 > 0.0):
        return None
    denom = (2.0 + masses / w_over_a0) ** 2
    if not (bool(np.all(np.isfinite(denom))) and bool(np.all(denom > 0.0))):
        return None
    val = float(np.sum(-8.0 * RY_EV * weights / denom))
    return val if math.isfinite(val) else None


def _eval_hydrogen_levels(rec: Any, *, expected_N: int | None = None) -> tuple[bool, dict[str, float], str]:
    if not isinstance(rec, dict):
        return False, {}, "missing_hydrogen_rec"
    if expected_N is not None and to_exact_int(rec.get("N")) != expected_N:
        return False, {}, f"hydrogen_rec_N_mismatch(expected={expected_N})"
    out: dict[str, float] = {}
    for label, n in EXPECTED_H_STATES:
        ev = safe_float(rec.get(label))
        if ev is None or ev >= 0.0:
            return False, {}, f"bad_level_{label}"
        exact = -RY_EV / (n * n)
        rel = safe_div(abs(ev - exact), abs(exact))
        if rel is None:
            return False, {}, f"level_div_fail_{label}"
        out[label] = rel
    return True, out, "ok"


def _evaluate_row31(
    sec: Any,
    aud: Any,
    p1_init: list[str],
    p2_init: list[str],
    mode: str,
    *,
    p_kk_src: Any = None,
    a_kk_src: Any = None,
    p_row2: Any = None,
    a_row2: Any = None,
) -> dict[str, Any]:
    p1, p2, p4 = list(p1_init), list(p2_init), []
    scalars: dict[str, Any] = {}
    if not isinstance(sec, dict):
        return _route_verdict(31, p1 + ["missing_row31"], p2, [], {})
    disc = sec.get("disclosures")
    if not (isinstance(disc, dict) and disc.get("linear_4d_schrodinger_dirac_compat_disclosed") is True):
        p1.append("missing_row31_disclosure")

    rungs = _ACTIVE_SPEC["mode_rungs"][mode]
    aud_cfg = _ACTIVE_SPEC["mode_audit_config"][mode]
    nh1_e, nh2_e = int(rungs["hyd_N"][0]), int(rungs["hyd_N"][1])
    if sec.get("solver_method") != "tridiag_fd2":
        p1.append("row31_solver_method_mismatch")
    if to_exact_int(sec.get("N_H_R1")) != nh1_e or to_exact_int(sec.get("N_H_R2")) != nh2_e:
        p1.append(f"row31_N_H_mismatch(expected={nh1_e}/{nh2_e})")

    r1_raw = sec.get("levels_R1")
    r2_raw = sec.get("levels_R2")
    ok1, e1, m1 = _eval_hydrogen_levels(r1_raw, expected_N=nh1_e)
    ok2, e2, m2 = _eval_hydrogen_levels(r2_raw, expected_N=nh2_e)
    if not ok1:
        p1.append(f"levels_R1:{m1}")
    if not ok2:
        p1.append(f"levels_R2:{m2}")
    if ok1 and ok2:
        scalars["max_rel_err_R1"] = max(e1.values())
        scalars["max_rel_err_R2"] = max(e2.values())
        for label, _ in EXPECTED_H_STATES:
            if e2[label] > e1[label] + 1e-12:
                p1.append(f"hydrogen_nonmonotonic_refinement_{label}")

    def E_dirac(n: int, j: float) -> float:
        k_abs = j + 0.5
        den = math.sqrt(1.0 + (ALPHA_WALL / (n - k_abs + math.sqrt(k_abs * k_abs - ALPHA_WALL * ALPHA_WALL))) ** 2)
        return (M_E_MEV * 1.0e6) * (1.0 / den - 1.0)

    ly_a = E_dirac(2, 1.5) - E_dirac(1, 0.5)
    ba_a = E_dirac(3, 0.5) - E_dirac(2, 1.5)
    fs_2p = E_dirac(2, 1.5) - E_dirac(2, 0.5)
    scalars["lyman_alpha_eV"] = ly_a
    scalars["balmer_alpha_eV"] = ba_a
    scalars["fine_structure_2p_eV"] = fs_2p

    # Recompute BOTH negative wall shifts directly from primary's KK arrays and slab widths (NEVER unbound scalars!)
    w_259_fm = safe_float(sec.get("w_259_fm"))
    w_282_fm = safe_float(sec.get("w_282_fm"))
    mu_282 = safe_float(sec.get("p282_mu_MeV"))
    w_shift_259_arch = safe_float(sec.get("finite_wall_1s_shift_p259_eV"))
    w_shift_282_arch = safe_float(sec.get("finite_wall_1s_shift_p282_eV"))
    w_shift_259: float | None = None
    w_shift_282: float | None = None

    if w_259_fm is None or w_282_fm is None or mu_282 is None or w_shift_259_arch is None or w_shift_282_arch is None:
        p1.append("missing_wall_shift_inputs_or_scalars")
    else:
        if abs(w_259_fm - W_259_FM_REF) > 1e-9 * W_259_FM_REF:
            p1.append("w_259_fm_anchor_mismatch")
        if mu_282 <= 0.0 or abs(w_282_fm - HBAR_C_MEV_FM / mu_282) > 1e-9 * w_282_fm:
            p1.append("w_282_fm_mu_mismatch")
        if isinstance(p_row2, dict) and p_row2.get("complete") is True:
            l1_p = safe_float(p_row2.get("p282_lam1"))
            if l1_p is not None and l1_p > 0.0 and abs(mu_282 - P282_MV_REF / math.sqrt(l1_p)) > 1e-9 * mu_282:
                p1.append("p282_mu_MeV_row2_mismatch")
        kk_259 = p_kk_src.get("p259_R2") if isinstance(p_kk_src, dict) else None
        kk_282 = p_kk_src.get("p282_R2") if isinstance(p_kk_src, dict) else None
        rc_259 = _recompute_wall_shift(kk_259, w_259_fm)
        rc_282 = _recompute_wall_shift(kk_282, w_282_fm)
        if rc_259 is None or rc_282 is None:
            p1.append("missing_primary_kk_arrays_for_wall_shifts")
        elif rc_259 >= 0.0 or rc_282 >= 0.0:
            p1.append("wall_shifts_must_be_attractive_negative")
        else:
            if abs(w_shift_259_arch - rc_259) > 1e-9 * abs(rc_259) or abs(w_shift_282_arch - rc_282) > 1e-9 * abs(rc_282):
                p1.append("wall_shift_archived_vs_kk_recompute_mismatch")
            else:
                w_shift_259 = rc_259
                w_shift_282 = rc_282
                scalars["wall_shift_p259_eV"] = w_shift_259
                scalars["wall_shift_p282_eV"] = w_shift_282

    # Bind non-Coulomb mutation strictly to actual ordered negative eigenvalues E1 < E2 < 0 and real reduction!
    e1_mut = safe_float(sec.get("mutation_non_coulomb_E1_Ha"))
    e2_mut = safe_float(sec.get("mutation_non_coulomb_E2_Ha"))
    mut_ratio_arch = safe_float(sec.get("mutation_non_coulomb_2s_over_1s"))
    if e1_mut is None or e2_mut is None or mut_ratio_arch is None:
        p1.append("missing_non_coulomb_mutation_eigenvalues")
    elif not (e1_mut < e2_mut < 0.0):
        p1.append(f"non_coulomb_eigenvalues_not_ordered_bound({e1_mut},{e2_mut})")
    else:
        mut_ratio = safe_div(e2_mut, e1_mut)
        if mut_ratio is None or abs(mut_ratio - mut_ratio_arch) > 1e-10 or not (0.0 < mut_ratio < 0.15):
            p1.append(f"non_coulomb_mutation_failed_to_expose({mut_ratio})")
        else:
            scalars["mutation_non_coulomb_ratio"] = mut_ratio

    def phys_preds(errs: dict[str, float], ws259: float | None, ws282: float | None) -> dict[str, bool]:
        ws_ok = (
            ws259 is not None
            and ws282 is not None
            and ws259 < 0.0
            and ws282 < 0.0
            and max(abs(ws259), abs(ws282)) <= 1e-8
        )
        return {
            "hydrogen_fd_levels": max(errs.values()) <= 2e-3,
            "lyman_balmer": abs(ly_a - 10.2043) <= 0.01 and abs(ba_a - 1.8897) <= 0.01,
            "fine_structure_2p": abs(fs_2p - 4.528e-5) / 4.528e-5 <= 0.01,
            "wall_shift_bound": bool(ws_ok),
        }

    p_preds: dict[str, bool] | None = None
    if ok2:
        p_preds = phys_preds(e2, w_shift_259, w_shift_282)
        for pk, pv in p_preds.items():
            if not pv:
                p4.append(f"{pk}_miss")

    if not isinstance(aud, dict):
        p2.append("missing_row31_g_audit")
    else:
        if aud.get("solver_method") != "numerov_shooting" or to_exact_int(aud.get("numerov_N")) != int(aud_cfg["numerov_N"]):
            p2.append("row31_audit_method_or_numerov_N_mismatch")
        nh_v = safe_float(aud.get("numerov_h_eff"))
        if nh_v is None or abs(nh_v - float(aud_cfg["numerov_h_eff"])) > 1e-12 * float(aud_cfg["numerov_h_eff"]):
            p2.append("row31_audit_numerov_h_eff_mismatch")
        oka, ea, ma = _eval_hydrogen_levels(aud)

        # Recompute G_audit wall shifts strictly from G_audit's OWN Chebyshev KK arrays (NEVER borrow primary!)
        a_w259 = safe_float(aud.get("w_259_fm"))
        a_w282 = safe_float(aud.get("w_282_fm"))
        a_mu282 = safe_float(aud.get("p282_mu_MeV"))
        a_ws259_arch = safe_float(aud.get("finite_wall_1s_shift_p259_eV"))
        a_ws282_arch = safe_float(aud.get("finite_wall_1s_shift_p282_eV"))
        a_ws259: float | None = None
        a_ws282: float | None = None
        if a_w259 is None or a_w282 is None or a_mu282 is None or a_ws259_arch is None or a_ws282_arch is None:
            p2.append("row31_audit_missing_wall_shift_fields")
        else:
            if abs(a_w259 - W_259_FM_REF) > 1e-9 * W_259_FM_REF or a_mu282 <= 0.0 or abs(a_w282 - HBAR_C_MEV_FM / a_mu282) > 1e-9 * a_w282:
                p2.append("row31_audit_wall_width_mismatch")
            if isinstance(a_row2, dict) and a_row2.get("complete") is True:
                l1_a = safe_float(a_row2.get("p282_lam1"))
                if l1_a is not None and l1_a > 0.0 and abs(a_mu282 - P282_MV_REF / math.sqrt(l1_a)) > 1e-9 * a_mu282:
                    p2.append("row31_audit_p282_mu_row2_mismatch")
            a_kk259 = a_kk_src.get("p259") if isinstance(a_kk_src, dict) else None
            a_kk282 = a_kk_src.get("p282") if isinstance(a_kk_src, dict) else None
            arc_259 = _recompute_wall_shift(a_kk259, a_w259)
            arc_282 = _recompute_wall_shift(a_kk282, a_w282)
            if arc_259 is None or arc_282 is None or arc_259 >= 0.0 or arc_282 >= 0.0:
                p2.append("row31_audit_kk_wall_shift_invalid")
            elif abs(a_ws259_arch - arc_259) > 1e-9 * abs(arc_259) or abs(a_ws282_arch - arc_282) > 1e-9 * abs(arc_282):
                p2.append("row31_audit_wall_shift_vs_kk_recompute_mismatch")
            else:
                a_ws259 = arc_259
                a_ws282 = arc_282
                scalars["audit_wall_shift_p259_eV"] = a_ws259
                scalars["audit_wall_shift_p282_eV"] = a_ws282
                if w_shift_259 is not None and abs(a_ws259 - w_shift_259) > 5e-3 * abs(w_shift_259):
                    p2.append("row31_audit_wall_shift_p259_disagree")
                if w_shift_282 is not None and abs(a_ws282 - w_shift_282) > 5e-3 * abs(w_shift_282):
                    p2.append("row31_audit_wall_shift_p282_disagree")

        if not oka:
            p2.append(f"row31_audit_invalid:{ma}")
        elif ok2 and p_preds is not None and isinstance(r2_raw, dict) and a_ws259 is not None and a_ws282 is not None:
            scalars["audit_max_rel_err"] = max(ea.values())
            for label, _ in EXPECTED_H_STATES:
                a_v = safe_float(aud.get(label))
                r_v = safe_float(r2_raw.get(label))
                rel_d = safe_div(abs(a_v - r_v), abs(r_v)) if (a_v is not None and r_v is not None) else None
                if rel_d is None or rel_d > 1e-3:
                    p2.append(f"row31_audit_disagree_{label}({rel_d})")
            a_preds = phys_preds(ea, a_ws259, a_ws282)
            for pk in p_preds:
                if a_preds[pk] != p_preds[pk]:
                    p2.append(f"row31_audit_opposite_side:{pk}")

    return _route_verdict(31, p1, p2, p4, scalars)


def evaluate_m13_10(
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

    p_kk_src = p_runs.get("row20") if isinstance(p_runs.get("row20"), dict) and "p259_R2" in p_runs["row20"] else p_runs.get("row23")
    a_kk_src = a_runs.get("row20") if isinstance(a_runs.get("row20"), dict) and "p259" in a_runs["row20"] else a_runs.get("row23")
    rows = {
        "row2": _evaluate_row2(p_runs.get("row2"), a_runs.get("row2"), p1_shared + p1_per_row["row2"], p2_global + p2_aud_per_row["row2"], mode),
        "row5": _evaluate_row5(p_runs.get("row5"), a_runs.get("row5"), p1_shared + p1_per_row["row5"], p2_global + p2_aud_per_row["row5"], mode),
        "row6": _evaluate_row6(p_runs.get("row6"), a_runs.get("row6"), p1_shared + p1_per_row["row6"], p2_global + p2_aud_per_row["row6"], mode),
        "row20": _evaluate_row20(p_runs.get("row20"), a_runs.get("row20"), p1_shared + p1_per_row["row20"], p2_global + p2_aud_per_row["row20"], mode),
        "row23": _evaluate_row23(
            p_runs.get("row23"), a_runs.get("row23"), p1_shared + p1_per_row["row23"], p2_global + p2_aud_per_row["row23"], mode,
            p_row20=p_runs.get("row20"), a_row20=a_runs.get("row20"),
        ),
        "row31": _evaluate_row31(
            p_runs.get("row31"), a_runs.get("row31"), p1_shared + p1_per_row["row31"], p2_global + p2_aud_per_row["row31"], mode,
            p_kk_src=p_kk_src, a_kk_src=a_kk_src, p_row2=p_runs.get("row2"), a_row2=a_runs.get("row2"),
        ),
    }

    binding = archive_binding if archive_binding is not None else {
        "solver_pin": expected_pin,
        "archive_commit": None,
        "primary_decompressed_sha256": None,
        "g_audit_decompressed_sha256": None,
    }
    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "task": "M13.10",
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
SYNTH_PIN = "a" * 40
SYNTH_ARCHIVE = "b" * 40


def _synth_uuid(idx: int) -> str:
    return f"22345678-1234-4123-8123-{idx:012d}"


def _wrap_run(payload: dict[str, Any], idx: int) -> dict[str, Any]:
    return {
        "attempt_id": _synth_uuid(idx),
        "launch_utc": "2026-12-28T00:05:00.000000Z",
        "finish_utc": "2026-12-28T00:05:10.000000Z",
        "complete": True,
        "incomplete": False,
        **payload,
    }


def _make_kaplan_closed_form(
    z_toy: float,
    m_V: float,
    *,
    inv_d_override: float | None = None,
    solver_method: str = "brentq",
    xtol: float | None = None,
    cheb_p282: int | None = None,
) -> dict[str, Any]:
    """Pure closed-form algebraic toy Kaplan record (ZERO root solver!)."""
    inv_d = inv_d_override if inv_d_override is not None else M_E_MEV * math.sinh(z_toy) / z_toy
    if inv_d_override is not None:
        # Closed-form Newton steps in pure Python only for exact synthetic toy inv_d match
        log_t = math.log(M_E_MEV / inv_d)
        z = max(1.5, -log_t + math.log(2.0 * max(1.0, -log_t)))
        for _ in range(30):
            f = math.log(z) - math.log(math.sinh(z)) - log_t
            df = 1.0 / z - 1.0 / math.tanh(z)
            step = f / df
            z -= step
            if abs(step) < 1e-15 * max(1.0, abs(z)):
                break
        z_toy = z
    M_e = inv_d * z_toy / math.tanh(z_toy)
    rec: dict[str, Any] = {
        "solver_method": solver_method,
        "inv_d_MeV": inv_d,
        "z_e": z_toy,
        "M_e_MeV": M_e,
        "m_V_MeV": m_V,
    }
    if xtol is not None:
        rec["xtol"] = float(xtol)
    if cheb_p282 is not None:
        rec["cheb_p282"] = int(cheb_p282)
    return rec


def _make_larmor_trace(
    g_val: float,
    n: int = 81,
    T: float = 10.0,
    *,
    solver_method: str = "DOP853",
    rtol: float | None = None,
    atol: float | None = None,
    rk4_n_steps: int | None = None,
    rk4_dt_eff: float | None = None,
) -> dict[str, Any]:
    ts = np.linspace(0.0, T, n)
    ang = g_val * ts
    rec: dict[str, Any] = {
        "solver_method": solver_method,
        "t": ts.tolist(),
        "Sx": (0.5 * np.cos(ang)).tolist(),
        "Sy": (-0.5 * np.sin(ang)).tolist(),
        "Sz": np.zeros(n).tolist(),
    }
    if rtol is not None:
        rec["rtol"] = float(rtol)
    if atol is not None:
        rec["atol"] = float(atol)
    if rk4_n_steps is not None:
        rec["rk4_n_steps"] = int(rk4_n_steps)
    if rk4_dt_eff is not None:
        rec["rk4_dt_eff"] = float(rk4_dt_eff)
    return rec


def _make_clean_pair(mode: str = "calibration") -> tuple[dict[str, Any], dict[str, Any]]:
    rungs = _ACTIVE_SPEC["mode_rungs"][mode]
    aud_cfg = _ACTIVE_SPEC["mode_audit_config"][mode]
    g_1loop = 2.0 * (1.0 + ALPHA_WALL / (2.0 * math.pi))
    p259_m = [2.0, 2.1, 2.2, 2.4, 2.6, 2.9, 3.2]
    p259_w = [0.06, 0.08, 0.10, 0.12, 0.12, 0.10, 0.08]
    p282_m = [0.6, 1.9, 3.2, 4.4, 5.6]
    p282_w = [0.004, 0.0018, 0.0008, 0.0004, 0.0002]
    p282_lam1_toy = 3.51947
    p282_mu_toy = P282_MV_REF / math.sqrt(p282_lam1_toy)
    p282_inv_d_toy = p282_mu_toy / (2.0 * P282_S_REF)
    w_282_fm_toy = HBAR_C_MEV_FM / p282_mu_toy

    nh1, nh2 = int(rungs["hyd_N"][0]), int(rungs["hyd_N"][1])
    h_r1: dict[str, Any] = {"N": nh1, **{lbl: (-RY_EV / (n * n)) * (1.0 - 4e-4 / n) for lbl, n in EXPECTED_H_STATES}}
    h_r2: dict[str, Any] = {"N": nh2, **{lbl: (-RY_EV / (n * n)) * (1.0 - 1e-4 / n) for lbl, n in EXPECTED_H_STATES}}
    xt1, xt2 = float(rungs["kaplan_xtol"][0]), float(rungs["kaplan_xtol"][1])
    rt1, rt2 = float(rungs["ode_rtol"][0]), float(rungs["ode_rtol"][1])
    at1, at2 = float(rungs["ode_atol"][0]), float(rungs["ode_atol"][1])
    k272_r1 = _make_kaplan_closed_form(7.90, P272_MV_REF, inv_d_override=P272_INV_D_REF, xtol=xt1)
    k272_r2 = _make_kaplan_closed_form(7.90, P272_MV_REF, inv_d_override=P272_INV_D_REF, xtol=xt2)
    k272_aud = _make_kaplan_closed_form(7.90, P272_MV_REF, inv_d_override=P272_INV_D_REF, solver_method="log_newton")
    k282_r1 = _make_kaplan_closed_form(7.80, P282_MV_REF, inv_d_override=p282_inv_d_toy, xtol=xt1)
    k282_r2 = _make_kaplan_closed_form(7.80, P282_MV_REF, inv_d_override=p282_inv_d_toy, xtol=xt2)
    k282_aud = _make_kaplan_closed_form(7.80, P282_MV_REF, inv_d_override=p282_inv_d_toy, solver_method="log_newton", cheb_p282=int(aud_cfg["cheb_p282"]))

    n282_1, n282_2 = int(rungs["p282_N"][0]), int(rungs["p282_N"][1])
    n259_1, n259_2 = int(rungs["p259_N"][0]), int(rungs["p259_N"][1])
    p282_kk_r1 = {"solver_method": "tridiag_fd2", "N": n282_1, "n_modes_computed": 60, "psi0_S2": 0.0917, "kk_masses": p282_m, "kk_weights": p282_w}
    p282_kk_r2 = {"solver_method": "tridiag_fd2", "N": n282_2, "n_modes_computed": 60, "psi0_S2": 0.0917, "kk_masses": p282_m, "kk_weights": p282_w}
    p259_kk_r1 = {"solver_method": "pentadiag_fd4", "N": n259_1, "n_modes_computed": 80, "u0_sq_0": 0.75, "m1_odd_eval": 3.0, "m1_odd_u1_sq_0": 1e-26, "kk_masses": p259_m, "kk_weights": p259_w}
    p259_kk_r2 = {"solver_method": "pentadiag_fd4", "N": n259_2, "n_modes_computed": 80, "u0_sq_0": 0.75, "m1_odd_eval": 3.0, "m1_odd_u1_sq_0": 1e-26, "kk_masses": p259_m, "kk_weights": p259_w}
    p282_kk_aud = {"solver_method": "chebyshev_lobatto_galerkin", "cheb_M": int(aud_cfg["cheb_p282"]), "n_modes_computed": 60, "psi0_S2": 0.0917, "kk_masses": p282_m, "kk_weights": p282_w}
    p259_kk_aud = {"solver_method": "chebyshev_lobatto_galerkin", "cheb_M": int(aud_cfg["cheb_p259"]), "n_modes_computed": 80, "u0_sq_0": 0.75, "m1_odd_eval": 3.0, "m1_odd_u1_sq_0": 1e-26, "kk_masses": p259_m, "kk_weights": p259_w}

    ws_259_toy = _recompute_wall_shift(p259_kk_r2, W_259_FM_REF)
    ws_282_toy = _recompute_wall_shift(p282_kk_r2, w_282_fm_toy)
    assert ws_259_toy is not None and ws_282_toy is not None
    h_aud: dict[str, Any] = {
        "solver_method": "numerov_shooting",
        "numerov_N": int(aud_cfg["numerov_N"]),
        "numerov_h_eff": float(aud_cfg["numerov_h_eff"]),
        "w_259_fm": W_259_FM_REF,
        "w_282_fm": w_282_fm_toy,
        "p282_mu_MeV": p282_mu_toy,
        "finite_wall_1s_shift_p259_eV": ws_259_toy,
        "finite_wall_1s_shift_p282_eV": ws_282_toy,
        **{lbl: (-RY_EV / (n * n)) * (1.0 - 5e-5 / n) for lbl, n in EXPECTED_H_STATES},
    }

    primary: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "metadata": {
            "task": "M13.10",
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
            "row2": _wrap_run({
                "disclosures": {"electron_mass_calibrated": True, "p272_mV_supplied_anchor": True},
                "p272_R1": k272_r1,
                "p272_R2": k272_r2,
                "p282_R1": k282_r1,
                "p282_R2": k282_r2,
                "p282_S": P282_S_REF,
                "p282_lam1": p282_lam1_toy,
                "p282_m_a1_over_m_rho": 1.68,
                "p272_mV_pred_MeV": P272_MV_REF,
                "mutation_super_ceiling_root_exists": False,
            }, 10),
            "row5": _wrap_run({
                "disclosures": {"dirac_action_inherited": True},
                "g_tree": 2.0,
                "alpha_wall_inv": ALPHA_WALL_INV,
                "larmor_R1": _make_larmor_trace(g_1loop, n=int(_ACTIVE_SPEC["larmor_n_r1"]), rtol=rt1, atol=at1),
                "larmor_R2": _make_larmor_trace(g_1loop, n=int(_ACTIVE_SPEC["larmor_n_r2"]), rtol=rt2, atol=at2),
                "dipole_divB": 7.5e-14,
                "dipole_r": [2.0, 4.0, 8.0, 16.0],
                "dipole_Bmag": [0.5 * g_1loop / (rv ** 3) for rv in (2.0, 4.0, 8.0, 16.0)],
                "mutation_g1": _make_larmor_trace(1.0, n=int(_ACTIVE_SPEC["larmor_n_r1"]), rtol=rt2, atol=at2),
            }, 11),
            "row6": _wrap_run({
                "disclosures": {"dirac_spin_density_inherited": True},
                "solver_method": "fd4_cartesian_3d",
                "grid_R1_N": int(rungs["spin_N"][0]),
                "grid_R2_N": int(rungs["spin_N"][1]),
                "Jz_R1": {"N": int(rungs["spin_N"][0]), "sigma_1.0": 0.5000001, "sigma_2.0": 0.5000001, "sigma_4.0": 0.5000001},
                "Jz_R2": {"N": int(rungs["spin_N"][1]), "sigma_1.0": 0.50000001, "sigma_2.0": 0.50000001, "sigma_4.0": 0.50000001},
                "mutation_scalar_Jz": 0.0,
            }, 12),
            "row20": _wrap_run({
                "disclosures": {"maxwell_declared_and_face_99pct_disclosed": True},
                "p282_bulk_inv_e2": 0.09426,
                "p282_face_delta_inv_e2": INV_E4_SQ_TARGET - 0.09426,
                "mutation_Z1_inv_e2_L10": 20.0,
                "mutation_Z1_inv_e2_L20": 40.0,
                "p259_m1_odd_eval": 3.0,
                "p259_m1_odd_u1_sq_0": 1e-26,
                "p282_R1": copy.deepcopy(p282_kk_r1),
                "p282_R2": copy.deepcopy(p282_kk_r2),
                "p259_R1": copy.deepcopy(p259_kk_r1),
                "p259_R2": copy.deepcopy(p259_kk_r2),
            }, 13),
            "row23": _wrap_run({
                "disclosures": {"one_loop_qed_standard_and_p282_face_diluted_disclosed": True},
                "p261_charges": list(Q_5WEYL),
                "mutation_zero_kk": {"kk_masses": p259_m, "kk_weights": [0.0] * len(p259_m)},
                "p282_R1": copy.deepcopy(p282_kk_r1),
                "p282_R2": copy.deepcopy(p282_kk_r2),
                "p259_R1": copy.deepcopy(p259_kk_r1),
                "p259_R2": copy.deepcopy(p259_kk_r2),
            }, 14),
            "row31": _wrap_run({
                "disclosures": {"linear_4d_schrodinger_dirac_compat_disclosed": True},
                "solver_method": "tridiag_fd2",
                "N_H_R1": nh1,
                "N_H_R2": nh2,
                "levels_R1": h_r1,
                "levels_R2": h_r2,
                "w_259_fm": W_259_FM_REF,
                "w_282_fm": w_282_fm_toy,
                "p282_mu_MeV": p282_mu_toy,
                "finite_wall_1s_shift_p259_eV": ws_259_toy,
                "finite_wall_1s_shift_p282_eV": ws_282_toy,
                "mutation_non_coulomb_E1_Ha": -2.0,
                "mutation_non_coulomb_E2_Ha": -0.09,
                "mutation_non_coulomb_2s_over_1s": 0.045,
            }, 15),
        },
    }
    audit: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "metadata": {
            "task": "M13.10",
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
            "row2": _wrap_run({
                "p272": k272_aud,
                "p282": k282_aud,
                "p282_S": P282_S_REF,
                "p282_lam1": p282_lam1_toy,
                "p282_m_a1_over_m_rho": 1.68,
                "p272_mV_pred_MeV": P272_MV_REF,
            }, 20),
            "row5": _wrap_run({
                "larmor_trace": _make_larmor_trace(
                    g_1loop, n=81, solver_method="RK4", rk4_n_steps=int(aud_cfg["rk4_n_steps"]), rk4_dt_eff=float(aud_cfg["rk4_dt_eff"])
                ),
                "dipole_r": [3.0, 6.0, 12.0, 24.0],
                "dipole_Bmag": [0.5 * g_1loop / (rv ** 3) for rv in (3.0, 6.0, 12.0, 24.0)],
            }, 21),
            "row6": _wrap_run({"solver_method": "gauss_laguerre", "lag_n": int(aud_cfg["lag_n"]), "sigma_1.0": 0.5, "sigma_2.0": 0.5, "sigma_4.0": 0.5}, 22),
            "row20": _wrap_run({
                "p282_bulk_inv_e2": 0.09426,
                "p282_face_delta_inv_e2": INV_E4_SQ_TARGET - 0.09426,
                "p282": copy.deepcopy(p282_kk_aud),
                "p259": copy.deepcopy(p259_kk_aud),
            }, 23),
            "row23": _wrap_run({"p282": copy.deepcopy(p282_kk_aud), "p259": copy.deepcopy(p259_kk_aud)}, 24),
            "row31": _wrap_run(h_aud, 25),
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
        rungs_c = _ACTIVE_SPEC["mode_rungs"]["calibration"]
        aud_c = _ACTIVE_SPEC["mode_audit_config"]["calibration"]
        rt1_c, rt2_c = float(rungs_c["ode_rtol"][0]), float(rungs_c["ode_rtol"][1])
        at1_c, at2_c = float(rungs_c["ode_atol"][0]), float(rungs_c["ode_atol"][1])

        # 01. Clean all 6 rows P3
        r1 = evaluate_m13_10(copy.deepcopy(p0), copy.deepcopy(a0), mode="calibration", expected_pin=SYNTH_PIN)
        check("01_clean_all_6_rows_p3", all(r1["rows"][k]["priority"] == 3 and r1["rows"][k]["gates"] == {"primary": True, "audit": True, "physical": True} for k in ALL_ROWS))

        # 02. Row 2 Kaplan BC residual fail on R1 AND R2 isolated -> P1
        p_r1, a = copy.deepcopy(p0), copy.deepcopy(a0)
        p_r1["runs"]["row2"]["p272_R1"]["M_e_MeV"] += 0.5
        p_r2 = copy.deepcopy(p0)
        p_r2["runs"]["row2"]["p272_R2"]["M_e_MeV"] += 0.5
        rr1 = evaluate_m13_10(p_r1, a, mode="calibration", expected_pin=SYNTH_PIN)
        rr2 = evaluate_m13_10(p_r2, a, mode="calibration", expected_pin=SYNTH_PIN)
        check("02_row2_kaplan_bc_res_r1_and_r2_fail_p1_isolated", rr1["rows"]["row2"]["priority"] == 1 and rr2["rows"]["row2"]["priority"] == 1 and rr2["rows"]["row5"]["priority"] == 3)

        # 03. Row 2 super-ceiling mut fail & R2 copied to R1 -> P1
        p, a = copy.deepcopy(p0), copy.deepcopy(a0)
        p["runs"]["row2"]["mutation_super_ceiling_root_exists"] = True
        p_cp = copy.deepcopy(p0)
        p_cp["runs"]["row2"]["p282_R1"] = copy.deepcopy(p_cp["runs"]["row2"]["p282_R2"])
        check(
            "03_row2_super_ceiling_and_r2_copied_to_r1_p1",
            evaluate_m13_10(p, a, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row2"]["priority"] == 1
            and evaluate_m13_10(p_cp, a, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row2"]["priority"] == 1,
        )

        # 04. Row 5 g=1 mutation fail (both g=2 and negative g=-1 rejected!) -> P1
        p_g2, a = copy.deepcopy(p0), copy.deepcopy(a0)
        p_g2["runs"]["row5"]["mutation_g1"] = _make_larmor_trace(2.0023228, n=61, rtol=rt2_c, atol=at2_c)
        p_neg = copy.deepcopy(p0)
        p_neg["runs"]["row5"]["mutation_g1"] = _make_larmor_trace(-1.0, n=61, rtol=rt2_c, atol=at2_c)
        check(
            "04_row5_g1_mutation_and_negative_g_fail_p1",
            evaluate_m13_10(p_g2, a, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row5"]["priority"] == 1
            and evaluate_m13_10(p_neg, a, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row5"]["priority"] == 1,
        )

        # 05. Row 5 audit same-side boundary 1e-6
        g_1loop = 2.0 * (1.0 + ALPHA_WALL / (2.0 * math.pi))
        g_off = g_1loop + 2.0e-5
        p, a1 = copy.deepcopy(p0), copy.deepcopy(a0)
        p["runs"]["row5"]["larmor_R1"] = _make_larmor_trace(g_off, n=61, rtol=rt1_c, atol=at1_c)
        p["runs"]["row5"]["larmor_R2"] = _make_larmor_trace(g_off, n=101, rtol=rt2_c, atol=at2_c)
        a1["runs"]["row5"]["larmor_trace"] = _make_larmor_trace(g_off + 0.8e-6, n=81, solver_method="RK4", rk4_n_steps=int(aud_c["rk4_n_steps"]), rk4_dt_eff=float(aud_c["rk4_dt_eff"]))
        a2 = copy.deepcopy(a0)
        a2["runs"]["row5"]["larmor_trace"] = _make_larmor_trace(g_off + 1.5e-6, n=81, solver_method="RK4", rk4_n_steps=int(aud_c["rk4_n_steps"]), rk4_dt_eff=float(aud_c["rk4_dt_eff"]))
        check(
            "05_row5_audit_same_side_boundary_1e-6",
            evaluate_m13_10(p, a1, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row5"]["priority"] == 4
            and evaluate_m13_10(p, a2, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row5"]["priority"] == 2,
        )

        # 06. Row 5 audit opposite-side straddle & missing audit dipole -> P2 scoped
        p, a = copy.deepcopy(p0), copy.deepcopy(a0)
        a["runs"]["row5"]["larmor_trace"] = _make_larmor_trace(g_1loop + 5.0e-8, n=81, solver_method="RK4", rk4_n_steps=int(aud_c["rk4_n_steps"]), rk4_dt_eff=float(aud_c["rk4_dt_eff"]))
        r = evaluate_m13_10(p, a, mode="calibration", expected_pin=SYNTH_PIN)
        a_nodip = copy.deepcopy(a0)
        a_nodip["runs"]["row5"].pop("dipole_r")
        r_nd = evaluate_m13_10(copy.deepcopy(p0), a_nodip, mode="calibration", expected_pin=SYNTH_PIN)
        check(
            "06_row5_audit_straddle_and_missing_dipole_p2",
            r["rows"]["row5"]["priority"] == 2
            and r_nd["rows"]["row5"]["priority"] == 2
            and all(r["rows"][k]["priority"] == 3 for k in ("row2", "row6", "row20", "row23", "row31")),
        )

        # 07. Row 6 scalar control fail -> P1
        p, a = copy.deepcopy(p0), copy.deepcopy(a0)
        p["runs"]["row6"]["mutation_scalar_Jz"] = 0.05
        check("07_row6_scalar_ctrl_fail_p1", evaluate_m13_10(p, a, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row6"]["priority"] == 1)

        # 08. Row 6 clean negative P4
        p, a = copy.deepcopy(p0), copy.deepcopy(a0)
        for k in EXPECTED_SIGMAS:
            p["runs"]["row6"]["Jz_R1"][k] = 0.45
            p["runs"]["row6"]["Jz_R2"][k] = 0.45
            a["runs"]["row6"][k] = 0.45
        r = evaluate_m13_10(p, a, mode="calibration", expected_pin=SYNTH_PIN)
        check("08_row6_clean_negative_p4", r["rows"]["row6"]["priority"] == 4 and "Jz_half_miss" in r["rows"]["row6"]["p4_reasons"])

        # 09. Row 20 missing disclosure & missing audit face split
        p, a = copy.deepcopy(p0), copy.deepcopy(a0)
        p["runs"]["row20"]["disclosures"]["maxwell_declared_and_face_99pct_disclosed"] = False
        a_nf = copy.deepcopy(a0)
        a_nf["runs"]["row20"].pop("p282_face_delta_inv_e2")
        check(
            "09_row20_missing_disclosure_p1_and_audit_face_split_p2",
            evaluate_m13_10(p, a, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row20"]["priority"] == 1
            and evaluate_m13_10(copy.deepcopy(p0), a_nf, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row20"]["priority"] == 2,
        )

        # 10. Row 20 Z=1 deloc mut fail & R2 copied to R1 -> P1
        p, a = copy.deepcopy(p0), copy.deepcopy(a0)
        p["runs"]["row20"]["mutation_Z1_inv_e2_L20"] = 20.5
        p_cp = copy.deepcopy(p0)
        p_cp["runs"]["row20"]["p282_R1"] = copy.deepcopy(p_cp["runs"]["row20"]["p282_R2"])
        check(
            "10_row20_Z1_deloc_and_r2_copied_to_r1_p1",
            evaluate_m13_10(p, a, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row20"]["priority"] == 1
            and evaluate_m13_10(p_cp, a, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row20"]["priority"] == 1,
        )

        # 11. Row 23 5-Weyl anomaly fail -> P1
        p, a = copy.deepcopy(p0), copy.deepcopy(a0)
        p["runs"]["row23"]["p261_charges"] = [1, 5, -7, -8, 10]
        check("11_row23_5weyl_anomaly_fail_p1", evaluate_m13_10(p, a, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row23"]["priority"] == 1)

        # 12. Row 23 zero-KK mut fail -> P1
        p, a = copy.deepcopy(p0), copy.deepcopy(a0)
        p["runs"]["row23"]["mutation_zero_kk"]["kk_weights"][0] = 0.05
        check("12_row23_zero_kk_mut_fail_p1", evaluate_m13_10(p, a, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row23"]["priority"] == 1)

        # 13. Row 31 non-Coulomb mut fail & positive repulsive wall shift rejected -> P1
        p, a = copy.deepcopy(p0), copy.deepcopy(a0)
        p["runs"]["row31"]["mutation_non_coulomb_2s_over_1s"] = 0.24
        p_pos = copy.deepcopy(p0)
        p_pos["runs"]["row31"]["finite_wall_1s_shift_p282_eV"] = +1.5e-10
        check(
            "13_row31_non_coulomb_and_positive_wall_shift_p1",
            evaluate_m13_10(p, a, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row31"]["priority"] == 1
            and evaluate_m13_10(p_pos, a, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row31"]["priority"] == 1,
        )

        # 14. Row 31 nonmonotonic refinement -> P1
        p, a = copy.deepcopy(p0), copy.deepcopy(a0)
        p["runs"]["row31"]["levels_R2"]["1s"] = (-RY_EV) * (1.0 - 9e-4)
        check("14_row31_nonmonotonic_refinement_p1", evaluate_m13_10(p, a, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row31"]["priority"] == 1)

        # 15. Row 31 P1 + P2 routes P1
        p, a = copy.deepcopy(p0), copy.deepcopy(a0)
        p["runs"]["row31"]["mutation_non_coulomb_2s_over_1s"] = 0.25
        a["runs"].pop("row31")
        check("15_row31_p1_plus_p2_routes_p1", evaluate_m13_10(p, a, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row31"]["priority"] == 1)

        # 16. Scale-aware 1e-10 relative summary tamper strictly scoped to row31 (siblings stay P3!)
        clean_sum = evaluate_m13_10(copy.deepcopy(p0), copy.deepcopy(a0), mode="calibration", expected_pin=SYNTH_PIN)
        t_sum = copy.deepcopy(clean_sum)
        t_sum["rows"]["row31"]["scalars"]["wall_shift_p259_eV"] *= (1.0 + 1e-8)
        r = evaluate_m13_10(copy.deepcopy(p0), copy.deepcopy(a0), mode="calibration", expected_pin=SYNTH_PIN, summary=t_sum)
        check("16_summary_tamper_1e-10_strictly_per_row", r["rows"]["row31"]["priority"] == 2 and all(r["rows"][k]["priority"] == 3 for k in ("row2", "row5", "row6", "row20", "row23")))

        # 17. Summary lean_ok / p2_reasons tamper caught -> P2
        s_lean = copy.deepcopy(clean_sum)
        s_lean["lean_ok"] = False
        s_p2 = copy.deepcopy(clean_sum)
        s_p2["rows"]["row5"]["p2_reasons"] = ["spurious"]
        r_sl = evaluate_m13_10(copy.deepcopy(p0), copy.deepcopy(a0), mode="calibration", expected_pin=SYNTH_PIN, summary=s_lean)
        r_sp = evaluate_m13_10(copy.deepcopy(p0), copy.deepcopy(a0), mode="calibration", expected_pin=SYNTH_PIN, summary=s_p2)
        check("17_summary_lean_ok_and_p2_reasons_tamper_caught", r_sl["rows"]["row2"]["priority"] == 2 and r_sp["rows"]["row5"]["priority"] == 2 and r_sp["rows"]["row2"]["priority"] == 3)

        # 18. Six-row independent verdict isolation
        p, a = copy.deepcopy(p0), copy.deepcopy(a0)
        p["runs"]["row2"]["p282_R2"]["z_e"] = float("nan")
        a["metadata"]["complete"] = False
        a["runs"].pop("row5")
        for k in EXPECTED_SIGMAS:
            p["runs"]["row6"]["Jz_R1"][k] = 0.45
            p["runs"]["row6"]["Jz_R2"][k] = 0.45
            a["runs"]["row6"][k] = 0.45
        r = evaluate_m13_10(p, a, mode="calibration", expected_pin=SYNTH_PIN)
        check(
            "18_six_row_independent_isolation",
            r["rows"]["row2"]["priority"] == 1 and r["rows"]["row5"]["priority"] == 2 and r["rows"]["row6"]["priority"] == 4
            and all(r["rows"][k]["priority"] == 3 for k in ("row20", "row23", "row31")),
        )

        # 19. Missing primary row sets affected row gates False (and Row 31 stays P3 via Row 23 KK fallback!)
        p, a = copy.deepcopy(p0), copy.deepcopy(a0)
        p["metadata"]["complete"] = False
        p["runs"].pop("row20")
        r = evaluate_m13_10(p, a, mode="calibration", expected_pin=SYNTH_PIN)
        check("19_missing_primary_sets_gates_false", r["rows"]["row20"]["priority"] == 1 and r["rows"]["row20"]["gates"]["primary"] is False and r["rows"]["row20"]["gates"]["physical"] is False and r["rows"]["row2"]["priority"] == 3 and r["rows"]["row31"]["priority"] == 3)

        # 20. Valid pre-armed partial interruption keeps completed sibling rows P3!
        p, a = copy.deepcopy(p0), copy.deepcopy(a0)
        p["metadata"]["complete"] = False
        p["metadata"]["finish_utc"] = None
        p["runs"]["row23"] = {"attempt_id": _synth_uuid(55), "launch_utc": "2026-12-28T00:05:05.000000Z", "finish_utc": None, "complete": False, "incomplete": True}
        p["runs"].pop("row31")
        r_part = evaluate_m13_10(p, a, mode="calibration", expected_pin=SYNTH_PIN)
        check(
            "20_partial_interruption_keeps_completed_rows_p3",
            all(r_part["rows"][k]["priority"] == 3 for k in ("row2", "row5", "row6", "row20"))
            and r_part["rows"]["row23"]["priority"] == 1
            and r_part["rows"]["row31"]["priority"] == 1,
        )

        # 21. Missing or mismatched audit_config rejected -> P2
        a_bad = copy.deepcopy(a0)
        a_bad["metadata"].pop("audit_config")
        r_ac = evaluate_m13_10(copy.deepcopy(p0), a_bad, mode="calibration", expected_pin=SYNTH_PIN)
        check("21_missing_audit_config_rejected_p2", all(r_ac["rows"][k]["priority"] == 2 for k in ALL_ROWS))

        # 22. Metadata-header-only relabel to registered on unchanged calibration payload rejected across ALL 6 rows!
        p_rel, a_rel = copy.deepcopy(p0), copy.deepcopy(a0)
        p_rel["metadata"]["mode"] = "registered"
        p_rel["metadata"]["rungs"] = copy.deepcopy(MODE_RUNGS["registered"])
        a_rel["metadata"]["mode"] = "registered"
        a_rel["metadata"]["audit_config"] = copy.deepcopy(MODE_AUDIT_CONFIG["registered"])
        r_rel = evaluate_m13_10(p_rel, a_rel, mode="registered", expected_pin=SYNTH_PIN)
        check("22_metadata_only_relabel_to_registered_rejected_all_6_rows", all(r_rel["rows"][k]["priority"] == 1 for k in ALL_ROWS))

        # 23. Audit-only per-run metadata mismatches scoped cleanly per row -> P2!
        a_m6 = copy.deepcopy(a0)
        a_m6["runs"]["row6"]["lag_n"] = 48
        a_m31 = copy.deepcopy(a0)
        a_m31["runs"]["row31"]["numerov_N"] = 3000
        r_m6 = evaluate_m13_10(copy.deepcopy(p0), a_m6, mode="calibration", expected_pin=SYNTH_PIN)
        r_m31 = evaluate_m13_10(copy.deepcopy(p0), a_m31, mode="calibration", expected_pin=SYNTH_PIN)
        check("23_audit_per_run_metadata_mismatch_scoped_p2", r_m6["rows"]["row6"]["priority"] == 2 and r_m6["rows"]["row2"]["priority"] == 3 and r_m31["rows"]["row31"]["priority"] == 2 and r_m31["rows"]["row6"]["priority"] == 3)

        # 24. Row 2 nominal p272 inv_d tamper -> P1 (primary) / P2 (audit-only)
        p_id = copy.deepcopy(p0)
        p_id["runs"]["row2"]["p272_R1"] = _make_kaplan_closed_form(7.90, P272_MV_REF, inv_d_override=75.0, xtol=float(rungs_c["kaplan_xtol"][0]))
        p_id["runs"]["row2"]["p272_R2"] = _make_kaplan_closed_form(7.90, P272_MV_REF, inv_d_override=75.0, xtol=float(rungs_c["kaplan_xtol"][1]))
        a_id = copy.deepcopy(a0)
        a_id["runs"]["row2"]["p272"] = _make_kaplan_closed_form(7.90, P272_MV_REF, inv_d_override=75.0, solver_method="log_newton")
        check(
            "24_row2_nominal_p272_inv_d_bound_p1_and_p2",
            evaluate_m13_10(p_id, copy.deepcopy(a0), mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row2"]["priority"] == 1
            and evaluate_m13_10(copy.deepcopy(p0), a_id, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row2"]["priority"] == 2,
        )

        # 25. RFC-8259 duplicate key & Infinity rejected
        dup_ok = inf_ok = False
        try:
            strict_json_loads('{"x": 1, "x": 2}')
        except ValueError:
            dup_ok = True
        try:
            strict_json_loads('{"x": Infinity}')
        except ValueError:
            inf_ok = True
        check("25_rfc8259_dup_key_and_inf_rejected", dup_ok and inf_ok)

        # 26. Overflow-safe to_exact_int & is_finite_num on 10**310
        huge = 10**310
        check("26_overflow_safe_1e310_int", to_exact_int(huge) is None and is_finite_num(huge) is False and to_exact_int(900) == 900 and to_exact_int(False) is None)

        # 27. Hostile zero-denominator / sinh overflow / constant-abscissa safety (zero crashes/NaNs!)
        p, a = copy.deepcopy(p0), copy.deepcopy(a0)
        p["runs"]["row2"]["p272_R2"]["z_e"] = 9999.0
        p["runs"]["row5"]["alpha_wall_inv"] = 0.0
        p["runs"]["row5"]["dipole_r"] = [2.0, 2.0, 2.0, 2.0]
        p["runs"]["row20"]["p282_bulk_inv_e2"] = 0.0
        p["runs"]["row23"]["p282_R2"]["kk_masses"] = [1e305, 1e305, 1e305]
        p["runs"]["row31"]["levels_R2"]["1s"] = 0.0
        r_h = evaluate_m13_10(p, a, mode="calibration", expected_pin=SYNTH_PIN)
        check("27_hostile_zero_denom_overflow_safe", all(r_h["rows"][k]["priority"] == 1 for k in ("row2", "row5", "row20", "row31")) and len(strict_json_dumps(r_h)) > 50)

        # 28. Pre-merge launch_utc violation -> P1
        r = evaluate_m13_10(copy.deepcopy(p0), copy.deepcopy(a0), mode="calibration", expected_pin=SYNTH_PIN, prereg_merge_utc="2026-12-28T01:00:00Z")
        check("28_first_attempt_premerge_launch_p1", all(r["rows"][k]["priority"] == 1 for k in ALL_ROWS))

        # 29. UUID attempt_id enforced per row
        p, a = copy.deepcopy(p0), copy.deepcopy(a0)
        p["runs"]["row2"]["attempt_id"] = "bad"
        a["runs"]["row5"]["attempt_id"] = "bad"
        r = evaluate_m13_10(p, a, mode="calibration", expected_pin=SYNTH_PIN)
        check("29_uuid_attempt_id_enforced", r["rows"]["row2"]["priority"] == 1 and r["rows"]["row5"]["priority"] == 2 and r["rows"]["row6"]["priority"] == 3)

        # 30. Metadata-only aborted_attempts allowlist
        p_ok, a = copy.deepcopy(p0), copy.deepcopy(a0)
        p_ok["aborted_attempts"]["row6"] = [{
            "attempt_id": _synth_uuid(90),
            "launch_utc": "2026-12-28T00:04:00.000000Z",
            "aborted_utc": "2026-12-28T00:04:10.000000Z",
            "complete": False,
            "incomplete": True,
            "hardware_interruption_recovery": True,
            "recovery_reason": "oom_kill",
        }]
        p_bad = copy.deepcopy(p_ok)
        p_bad["aborted_attempts"]["row6"][0]["Jz_R1"] = {"sigma_1.0": 0.5}
        check(
            "30_aborted_attempts_metadata_allowlist",
            evaluate_m13_10(p_ok, a, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row6"]["priority"] == 3
            and evaluate_m13_10(p_bad, a, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row6"]["priority"] == 1,
        )

        # 31. Chronological supplemental_repeats
        p_ok, a = copy.deepcopy(p0), copy.deepcopy(a0)
        p_ok["supplemental_repeats"]["row31"] = [{"attempt_id": _synth_uuid(91), "launch_utc": "2026-12-28T00:06:00.000000Z"}]
        p_bad = copy.deepcopy(p0)
        p_bad["supplemental_repeats"]["row31"] = [{"attempt_id": _synth_uuid(92), "launch_utc": "2026-12-28T00:04:00.000000Z"}]
        check(
            "31_supplemental_repeats_chronological",
            evaluate_m13_10(p_ok, a, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row31"]["priority"] == 3
            and evaluate_m13_10(p_bad, a, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row31"]["priority"] == 1,
        )

        # 32. Lean 4 receipt verification
        p_ax, a = copy.deepcopy(p0), copy.deepcopy(a0)
        p_ax["lean_receipt"]["theorem_axioms"][REQUIRED_LEAN_THEOREMS[0]] = ["propext", "bogusAxiom"]
        p_nl = copy.deepcopy(p0)
        p_nl["lean_receipt"]["verified_live"] = False
        check(
            "32_lean_receipt_custom_axiom_and_live_flag",
            evaluate_m13_10(p_ax, a, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row2"]["priority"] == 2
            and evaluate_m13_10(p_nl, a, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row2"]["priority"] == 2,
        )

        # 33. Mode / rung mismatch rejection
        r_mm = evaluate_m13_10(copy.deepcopy(p0), copy.deepcopy(a0), mode="registered", expected_pin=SYNTH_PIN)
        check("33_mode_and_rung_mismatch_rejected", all(r_mm["rows"][k]["priority"] == 1 for k in ALL_ROWS))

        # 34. Incomplete first attempt -> P1 isolated (both finish_utc=None AND terminal non-null finish_utc!)
        p, a = copy.deepcopy(p0), copy.deepcopy(a0)
        p["metadata"]["complete"] = False
        p["runs"]["row23"]["complete"] = False
        p["runs"]["row23"]["incomplete"] = True
        r = evaluate_m13_10(p, a, mode="calibration", expected_pin=SYNTH_PIN)
        p_bogus = copy.deepcopy(p)
        p_bogus["metadata"]["complete"] = True
        r_bog = evaluate_m13_10(p_bogus, a, mode="calibration", expected_pin=SYNTH_PIN)
        check("34_incomplete_first_attempt_p1", r["rows"]["row23"]["priority"] == 1 and r["rows"]["row20"]["priority"] == 3 and r_bog["rows"]["row20"]["priority"] == 1)

        # 35-38. Clean P4 negatives across Row 2, Row 20, Row 23, Row 31 (with fixed spec inputs & aligned audit!)
        p, a = copy.deepcopy(p0), copy.deepcopy(a0)
        p["runs"]["row2"]["p282_m_a1_over_m_rho"] = 1.95
        a["runs"]["row2"]["p282_m_a1_over_m_rho"] = 1.95
        check("35_row2_clean_ma1_miss_p4", evaluate_m13_10(p, a, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row2"]["priority"] == 4)

        p, a = copy.deepcopy(p0), copy.deepcopy(a0)
        p["runs"]["row20"]["p282_bulk_inv_e2"] = INV_E4_SQ_TARGET - 2.0
        p["runs"]["row20"]["p282_face_delta_inv_e2"] = 2.0
        a["runs"]["row20"]["p282_bulk_inv_e2"] = INV_E4_SQ_TARGET - 2.0
        a["runs"]["row20"]["p282_face_delta_inv_e2"] = 2.0
        r_20 = evaluate_m13_10(p, a, mode="calibration", expected_pin=SYNTH_PIN)
        check("36_row20_zero_face_under_98pct_p1", r_20["rows"]["row20"]["priority"] == 1)

        p, a = copy.deepcopy(p0), copy.deepcopy(a0)
        for rk_s in ("row20", "row23"):
            p["runs"][rk_s]["p259_R1"]["kk_weights"] = [w * 0.05 for w in p["runs"][rk_s]["p259_R1"]["kk_weights"]]
            p["runs"][rk_s]["p259_R2"]["kk_weights"] = [w * 0.05 for w in p["runs"][rk_s]["p259_R2"]["kk_weights"]]
            a["runs"][rk_s]["p259"]["kk_weights"] = [w * 0.05 for w in a["runs"][rk_s]["p259"]["kk_weights"]]
        r_23 = evaluate_m13_10(p, a, mode="calibration", expected_pin=SYNTH_PIN)
        check("37_row23_clean_short_dist_miss_p4", r_23["rows"]["row23"]["priority"] == 4 and "p259_short_dist_rise_miss" in r_23["rows"]["row23"]["p4_reasons"])

        p, a = copy.deepcopy(p0), copy.deepcopy(a0)
        p["runs"]["row31"]["levels_R1"]["1s"] = (-RY_EV) * (1.0 - 4.0e-3)
        p["runs"]["row31"]["levels_R2"]["1s"] = (-RY_EV) * (1.0 - 3.0e-3)
        a["runs"]["row31"]["1s"] = (-RY_EV) * (1.0 - 3.0e-3)
        r_31 = evaluate_m13_10(p, a, mode="calibration", expected_pin=SYNTH_PIN)
        check("38_row31_clean_hydrogen_level_miss_p4", r_31["rows"]["row31"]["priority"] == 4 and "hydrogen_fd_levels_miss" in r_31["rows"]["row31"]["p4_reasons"])

        # 49-56. Targeted Marvin D17 entries 1455, 1456, 1457 exposing fixtures!
        # 49. entry_1455(2): terminal partial finish (complete=False with non-null finish_utc) scoped locally on BOTH primary AND audit!
        p_tp, a_tp = copy.deepcopy(p0), copy.deepcopy(a0)
        p_tp["metadata"]["complete"] = False
        p_tp["metadata"]["finish_utc"] = "2026-12-28T00:05:25.000000Z"
        p_tp["runs"]["row5"] = {"attempt_id": _synth_uuid(71), "launch_utc": "2026-12-28T00:05:02.000000Z", "finish_utc": None, "complete": False, "incomplete": True}
        r_tp_p = evaluate_m13_10(p_tp, copy.deepcopy(a0), mode="calibration", expected_pin=SYNTH_PIN)
        a_tp["metadata"]["complete"] = False
        a_tp["metadata"]["finish_utc"] = "2026-12-28T00:05:26.000000Z"
        a_tp["runs"]["row6"] = {"attempt_id": _synth_uuid(72), "launch_utc": "2026-12-28T00:05:03.000000Z", "finish_utc": None, "complete": False, "incomplete": True}
        r_tp_a = evaluate_m13_10(copy.deepcopy(p0), a_tp, mode="calibration", expected_pin=SYNTH_PIN)
        check(
            "49_entry1455_terminal_partial_finish_scoped_locally",
            r_tp_p["rows"]["row5"]["priority"] == 1 and all(r_tp_p["rows"][k]["priority"] == 3 for k in ("row2", "row6", "row20", "row23", "row31"))
            and r_tp_a["rows"]["row6"]["priority"] == 2 and all(r_tp_a["rows"][k]["priority"] == 3 for k in ("row2", "row5", "row20", "row23", "row31")),
        )

        # 50. entry_1455(3): bare abort missing aborted_utc / incomplete / recovery_reason, or bad chronology rejected!
        p_bare = copy.deepcopy(p0)
        p_bare["aborted_attempts"]["row6"] = [{"attempt_id": _synth_uuid(73), "launch_utc": "2026-12-28T00:04:00.000000Z", "complete": False, "hardware_interruption_recovery": True}]
        p_chron = copy.deepcopy(p0)
        p_chron["aborted_attempts"]["row6"] = [{
            "attempt_id": _synth_uuid(74), "launch_utc": "2026-12-28T00:04:00.000000Z", "aborted_utc": "2026-12-28T00:09:00.000000Z",
            "complete": False, "incomplete": True, "hardware_interruption_recovery": True, "recovery_reason": "oom_kill",
        }]
        check(
            "50_entry1455_bare_abort_and_bad_chronology_rejected",
            evaluate_m13_10(p_bare, copy.deepcopy(a0), mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row6"]["priority"] == 1
            and evaluate_m13_10(p_chron, copy.deepcopy(a0), mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row6"]["priority"] == 1,
        )

        # 51. entry_1456: P282 fake 95.20414 MeV at z=8, unbound p272_mV_pred, & audit axial ratio mismatch caught!
        p_fake282, a_fake282 = copy.deepcopy(p0), copy.deepcopy(a0)
        fake_k1 = _make_kaplan_closed_form(8.0, P282_MV_REF, inv_d_override=95.20414, xtol=float(rungs_c["kaplan_xtol"][0]))
        fake_k2 = _make_kaplan_closed_form(8.0, P282_MV_REF, inv_d_override=95.20414, xtol=float(rungs_c["kaplan_xtol"][1]))
        fake_ka = _make_kaplan_closed_form(8.0, P282_MV_REF, inv_d_override=95.20414, solver_method="log_newton", cheb_p282=int(aud_c["cheb_p282"]))
        p_fake282["runs"]["row2"]["p282_R1"] = fake_k1
        p_fake282["runs"]["row2"]["p282_R2"] = fake_k2
        a_fake282["runs"]["row2"]["p282"] = fake_ka
        p_ub = copy.deepcopy(p0)
        p_ub["runs"]["row2"]["p272_mV_pred_MeV"] = 780.0
        a_ax = copy.deepcopy(a0)
        a_ax["runs"]["row2"]["p282_m_a1_over_m_rho"] = 1.69
        check(
            "51_entry1456_p282_fake_depth_unbound_mV_and_audit_axial_caught",
            evaluate_m13_10(p_fake282, a_fake282, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row2"]["priority"] == 1
            and evaluate_m13_10(p_ub, copy.deepcopy(a0), mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row2"]["priority"] == 1
            and evaluate_m13_10(copy.deepcopy(p0), a_ax, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row2"]["priority"] == 2,
        )

        # 52. entry_1456: Row 31 unbound -1e-99 wall shift (P1) & audit wall shift tamper (P2) caught!
        p_99 = copy.deepcopy(p0)
        p_99["runs"]["row31"]["finite_wall_1s_shift_p259_eV"] = -1.0e-99
        a_99 = copy.deepcopy(a0)
        a_99["runs"]["row31"]["finite_wall_1s_shift_p259_eV"] = -1.0e-99
        check(
            "52_entry1456_row31_unbound_wall_shift_caught_p1_and_p2",
            evaluate_m13_10(p_99, copy.deepcopy(a0), mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row31"]["priority"] == 1
            and evaluate_m13_10(copy.deepcopy(p0), a_99, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row31"]["priority"] == 2,
        )

        # 53. entry_1457: G20 3-entry truncation, all-zero P259 R2 weights, 100x face+bulk scale, & Row 20/23 spectrum mismatch caught!
        p_tr, a_tr = copy.deepcopy(p0), copy.deepcopy(a0)
        for k in ("kk_masses", "kk_weights"):
            p_tr["runs"]["row20"]["p259_R1"][k] = p_tr["runs"]["row20"]["p259_R1"][k][:3]
            p_tr["runs"]["row20"]["p259_R2"][k] = p_tr["runs"]["row20"]["p259_R2"][k][:3]
            a_tr["runs"]["row20"]["p259"][k] = a_tr["runs"]["row20"]["p259"][k][:3]
        p_zw = copy.deepcopy(p0)
        p_zw["runs"]["row20"]["p259_R2"]["kk_weights"] = [0.0] * len(p_zw["runs"]["row20"]["p259_R2"]["kk_weights"])
        p_100 = copy.deepcopy(p0)
        p_100["runs"]["row20"]["p282_bulk_inv_e2"] *= 100.0
        p_100["runs"]["row20"]["p282_face_delta_inv_e2"] *= 100.0
        p_mis = copy.deepcopy(p0)
        p_mis["runs"]["row23"]["p259_R2"]["kk_weights"][0] *= 1.01
        check(
            "53_entry1457_g20_trunc_allzero_100x_and_shared_mismatch_caught",
            evaluate_m13_10(p_tr, a_tr, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row20"]["priority"] == 1
            and evaluate_m13_10(p_zw, copy.deepcopy(a0), mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row20"]["priority"] == 1
            and evaluate_m13_10(p_100, copy.deepcopy(a0), mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row20"]["priority"] == 1
            and evaluate_m13_10(p_mis, copy.deepcopy(a0), mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row23"]["priority"] == 1,
        )

        # 54. entry_1457: G23 all-radii attack (matching alpha(0.5) while shifting alpha(2) by 0.01966) caught on BOTH primary R1 & audit!
        m_atk = [2.0 + 0.01 * i for i in range(7)]
        orig_m = p0["runs"]["row23"]["p259_R2"]["kk_masses"]
        orig_w = p0["runs"]["row23"]["p259_R2"]["kk_weights"]
        a_old_05 = 1.0 + sum(w * (1.0 + 0.5 * m) * math.exp(-0.5 * m) for m, w in zip(orig_m, orig_w))
        denom_atk = sum((1.0 + 0.5 * m) * math.exp(-0.5 * m) for m in m_atk)
        w_atk = [(a_old_05 - 1.0) / denom_atk] * 7
        p_r2atk = copy.deepcopy(p0)
        p_r2atk["runs"]["row23"]["p259_R1"]["kk_masses"] = m_atk
        p_r2atk["runs"]["row23"]["p259_R1"]["kk_weights"] = w_atk
        p_r2atk["runs"]["row20"]["p259_R1"]["kk_masses"] = m_atk
        p_r2atk["runs"]["row20"]["p259_R1"]["kk_weights"] = w_atk
        a_r2atk = copy.deepcopy(a0)
        a_r2atk["runs"]["row23"]["p259"]["kk_masses"] = m_atk
        a_r2atk["runs"]["row23"]["p259"]["kk_weights"] = w_atk
        a_r2atk["runs"]["row20"]["p259"]["kk_masses"] = m_atk
        a_r2atk["runs"]["row20"]["p259"]["kk_weights"] = w_atk
        check(
            "54_entry1457_g23_all_radii_alpha_r2_attack_caught",
            evaluate_m13_10(p_r2atk, copy.deepcopy(a0), mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row23"]["priority"] == 1
            and evaluate_m13_10(copy.deepcopy(p0), a_r2atk, mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row23"]["priority"] == 2,
        )

        # 55. entry_1457: G5 mutation Sx, Sy * 5 (broken spinor norm) caught -> P1!
        p_5x = copy.deepcopy(p0)
        p_5x["runs"]["row5"]["mutation_g1"]["Sx"] = [5.0 * v for v in p_5x["runs"]["row5"]["mutation_g1"]["Sx"]]
        p_5x["runs"]["row5"]["mutation_g1"]["Sy"] = [5.0 * v for v in p_5x["runs"]["row5"]["mutation_g1"]["Sy"]]
        check("55_entry1457_g5_mutation_norm_5x_caught_p1", evaluate_m13_10(p_5x, copy.deepcopy(a0), mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row5"]["priority"] == 1)

        # 56. entry_1457: G6 Jz_R2->R1 copy, G31 levels_R2->R1 copy, and G31 ratio -7 all caught -> P1!
        p_c6 = copy.deepcopy(p0)
        p_c6["runs"]["row6"]["Jz_R1"] = copy.deepcopy(p_c6["runs"]["row6"]["Jz_R2"])
        p_c31 = copy.deepcopy(p0)
        p_c31["runs"]["row31"]["levels_R1"] = copy.deepcopy(p_c31["runs"]["row31"]["levels_R2"])
        p_n7 = copy.deepcopy(p0)
        p_n7["runs"]["row31"]["mutation_non_coulomb_E1_Ha"] = -1.0
        p_n7["runs"]["row31"]["mutation_non_coulomb_E2_Ha"] = 7.0
        p_n7["runs"]["row31"]["mutation_non_coulomb_2s_over_1s"] = -7.0
        check(
            "56_entry1457_g6_g31_r2_copy_and_neg7_ratio_caught_p1",
            evaluate_m13_10(p_c6, copy.deepcopy(a0), mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row6"]["priority"] == 1
            and evaluate_m13_10(p_c31, copy.deepcopy(a0), mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row31"]["priority"] == 1
            and evaluate_m13_10(p_n7, copy.deepcopy(a0), mode="calibration", expected_pin=SYNTH_PIN)["rows"]["row31"]["priority"] == 1,
        )

        # 57. entry_1469: 1 nonzero KK weight padded with zeros (P282 n=15, P259 n=10) caught on BOTH primary & audit!
        with _fixture_toy_spec_ctx(min_kk_modes_p282=15, min_kk_modes_p259=10):
            p_pad, a_pad = _make_clean_pair("calibration")
            m282_pad = [0.6 + 0.01 * i for i in range(15)]
            w282_pad = [0.004] + [0.0] * 14
            m259_pad = [2.0 + 0.01 * i for i in range(10)]
            w259_pad = [0.44] + [0.0] * 9
            w282_pos = [0.004 / 15.0] * 15
            w259_pos = [0.44 / 10.0] * 10
            p_valid, a_valid = copy.deepcopy(p_pad), copy.deepcopy(a_pad)
            for p_doc, a_doc, w82, w59 in ((p_pad, a_pad, w282_pad, w259_pad), (p_valid, a_valid, w282_pos, w259_pos)):
                for rk_s in ("row20", "row23"):
                    for rt_s in ("R1", "R2"):
                        p_doc["runs"][rk_s][f"p282_{rt_s}"]["kk_masses"] = m282_pad
                        p_doc["runs"][rk_s][f"p282_{rt_s}"]["kk_weights"] = w82
                        p_doc["runs"][rk_s][f"p259_{rt_s}"]["kk_masses"] = m259_pad
                        p_doc["runs"][rk_s][f"p259_{rt_s}"]["kk_weights"] = w59
                    a_doc["runs"][rk_s]["p282"]["kk_masses"] = m282_pad
                    a_doc["runs"][rk_s]["p282"]["kk_weights"] = w82
                    a_doc["runs"][rk_s]["p259"]["kk_masses"] = m259_pad
                    a_doc["runs"][rk_s]["p259"]["kk_weights"] = w59
                ws59 = _recompute_wall_shift(p_doc["runs"]["row20"]["p259_R2"], W_259_FM_REF)
                ws82 = _recompute_wall_shift(p_doc["runs"]["row20"]["p282_R2"], p_doc["runs"]["row31"]["w_282_fm"])
                p_doc["runs"]["row31"]["finite_wall_1s_shift_p259_eV"] = ws59
                p_doc["runs"]["row31"]["finite_wall_1s_shift_p282_eV"] = ws82
                a_doc["runs"]["row31"]["finite_wall_1s_shift_p259_eV"] = ws59
                a_doc["runs"]["row31"]["finite_wall_1s_shift_p282_eV"] = ws82
            r_v = evaluate_m13_10(p_valid, a_valid, mode="calibration", expected_pin=SYNTH_PIN)
            r_p = evaluate_m13_10(p_pad, a_valid, mode="calibration", expected_pin=SYNTH_PIN)
            r_a = evaluate_m13_10(p_valid, a_pad, mode="calibration", expected_pin=SYNTH_PIN)
            check(
                "57_entry1469_zero_padded_kk_weights_caught_p1_and_p2",
                all(r_v["rows"][k]["priority"] == 3 for k in ALL_ROWS)
                and r_p["rows"]["row20"]["priority"] == 1 and r_p["rows"]["row23"]["priority"] == 1 and r_p["rows"]["row2"]["priority"] == 3
                and r_a["rows"]["row20"]["priority"] == 2 and r_a["rows"]["row23"]["priority"] == 2 and r_a["rows"]["row2"]["priority"] == 3,
            )

        # 39-48. End-to-end CLI tests (gz receipt, literal null summary, P1-first over malformed audit/receipt, substitution bypass, archive_binding tamper, corrupt gz)
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            p_raw = strict_json_dumps(p0).encode("utf-8")
            a_raw = strict_json_dumps(a0).encode("utf-8")
            p_gz = gzip.compress(p_raw)
            a_gz = gzip.compress(a_raw)
            p_path = tdp / "m13_10_primary_raw.json.gz"
            a_path = tdp / "m13_10_g_audit_raw.json.gz"
            p_path.write_bytes(p_gz)
            a_path.write_bytes(a_gz)
            rec_obj = {
                "v021_commit": V021_COMMIT,
                "solver_pin": SYNTH_PIN,
                "archive_commit": SYNTH_ARCHIVE,
                "files": {
                    "m13_10_primary_raw.json.gz": {"sha256": hashlib.sha256(p_gz).hexdigest(), "decompressed_sha256": hashlib.sha256(p_raw).hexdigest()},
                    "m13_10_g_audit_raw.json.gz": {"sha256": hashlib.sha256(a_gz).hexdigest(), "decompressed_sha256": hashlib.sha256(a_raw).hexdigest()},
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
            check("39_cli_gz_receipt_and_summary_clean_p3", rc_w == 0 and rc_r == 0 and rep_r["receipt_ok"] is True and all(rep_r["rows"][k]["priority"] == 3 for k in ALL_ROWS))

            # 40. Literal `null` summary rejected -> P2!
            null_sum = tdp / "null_summary.json"
            null_sum.write_text("null\n", encoding="utf-8")
            buf_n = io.StringIO()
            with redirect_stdout(buf_n):
                main(["--data-dir", str(tdp), "--receipt-json", str(rec_path), "--expected-pin", SYNTH_PIN, "--summary-json", str(null_sum), "--mode", "calibration", "--json"])
            rep_null = strict_json_loads(buf_n.getvalue())
            check("40_cli_literal_null_summary_rejected_p2", all(rep_null["rows"][k]["priority"] == 2 for k in ALL_ROWS))

            # 41. P1-first over malformed g_audit & malformed receipt (missing row20 MUST stay P1!)
            p_miss = copy.deepcopy(p0)
            p_miss["metadata"]["complete"] = False
            p_miss["runs"].pop("row20")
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
            check(
                "41_p1_first_over_malformed_audit_and_receipt",
                rep_p1["rows"]["row20"]["priority"] == 1
                and all(rep_p1["rows"][k]["priority"] == 2 for k in ("row2", "row5", "row6", "row23", "row31")),
            )

            # 42. --g-audit-json substitution bypass caught -> P2
            evil_a = copy.deepcopy(a0)
            evil_a["runs"]["row6"]["sigma_1.0"] = 0.50000001
            evil_a_path = tdp / "evil_audit.json"
            evil_a_path.write_text(strict_json_dumps(evil_a), encoding="utf-8")
            buf3 = io.StringIO()
            with redirect_stdout(buf3):
                main(["--data-dir", str(tdp), "--g-audit-json", str(evil_a_path), "--receipt-json", str(rec_path), "--expected-pin", SYNTH_PIN, "--summary-json", str(sum_path), "--mode", "calibration", "--json"])
            rep_sub = strict_json_loads(buf3.getvalue())
            check("42_g_audit_substitution_bypass_caught_p2", rep_sub["receipt_ok"] is False and all(rep_sub["rows"][k]["priority"] == 2 for k in ALL_ROWS))

            # 43. Omitting --receipt-json or --summary-json without --write-summary -> P2
            buf4 = io.StringIO()
            with redirect_stdout(buf4):
                main(["--data-dir", str(tdp), "--expected-pin", SYNTH_PIN, "--summary-json", str(sum_path), "--mode", "calibration", "--json"])
            rep_nr = strict_json_loads(buf4.getvalue())
            buf5 = io.StringIO()
            with redirect_stdout(buf5):
                main(["--data-dir", str(tdp), "--receipt-json", str(rec_path), "--expected-pin", SYNTH_PIN, "--mode", "calibration", "--json"])
            rep_ns = strict_json_loads(buf5.getvalue())
            check("43_omitting_receipt_or_summary_demotes_p2", all(rep_nr["rows"][k]["priority"] == 2 for k in ALL_ROWS) and all(rep_ns["rows"][k]["priority"] == 2 for k in ALL_ROWS))

            # 44. archive_binding tamper caught -> P2
            bad_sum = strict_json_loads(sum_path.read_text(encoding="utf-8"))
            bad_sum["archive_binding"]["solver_pin"] = "c" * 40
            bad_sum_path = tdp / "bad_summary.json"
            bad_sum_path.write_text(strict_json_dumps(bad_sum), encoding="utf-8")
            buf6 = io.StringIO()
            with redirect_stdout(buf6):
                main(["--data-dir", str(tdp), "--receipt-json", str(rec_path), "--expected-pin", SYNTH_PIN, "--summary-json", str(bad_sum_path), "--mode", "calibration", "--json"])
            rep_ab = strict_json_loads(buf6.getvalue())
            check("44_archive_binding_tamper_caught_p2", all(rep_ab["rows"][k]["priority"] == 2 for k in ALL_ROWS))

            # 45. Wrong --expected-pin vs receipt solver_pin -> P2
            buf7 = io.StringIO()
            with redirect_stdout(buf7):
                main(["--data-dir", str(tdp), "--receipt-json", str(rec_path), "--expected-pin", "9" * 40, "--summary-json", str(sum_path), "--mode", "calibration", "--json"])
            rep_wp = strict_json_loads(buf7.getvalue())
            check("45_wrong_expected_pin_caught_p2", rep_wp["receipt_ok"] is False and all(rep_wp["rows"][k]["priority"] == 2 for k in ALL_ROWS))

            # 46. Corrupt gzip/zlib stream handled cleanly
            bad_gz = tdp / "corrupt.json.gz"
            bad_gz.write_bytes(b"\x1f\x8b\x08\x00not_valid_zlib")
            buf8 = io.StringIO()
            with redirect_stdout(buf8):
                rc_gz = main(["--primary-json", str(bad_gz), "--g-audit-json", str(a_path), "--receipt-json", str(rec_path), "--expected-pin", SYNTH_PIN, "--mode", "calibration", "--write-summary", str(tdp / "u1.json")])
            check("46_corrupt_gzip_clean_exit", rc_gz != 0 and strict_json_loads(buf8.getvalue())["verdict"] == VERDICT_P1)

            # 47. Duplicate-key JSON handled cleanly via CLI
            bad_js = tdp / "dup.json"
            bad_js.write_text('{"a": 1, "a": 2}', encoding="utf-8")
            buf9 = io.StringIO()
            with redirect_stdout(buf9):
                rc_dk = main(["--primary-json", str(bad_js), "--g-audit-json", str(a_path), "--receipt-json", str(rec_path), "--expected-pin", SYNTH_PIN, "--mode", "calibration", "--write-summary", str(tdp / "u2.json")])
            check("47_dup_key_json_clean_exit", rc_dk != 0 and strict_json_loads(buf9.getvalue())["verdict"] == VERDICT_P1)

            # 48. Malformed summary JSON preserves P1-first routing (missing row5 stays P1, others P2!)
            p_m5 = copy.deepcopy(p0)
            p_m5["metadata"]["complete"] = False
            p_m5["runs"].pop("row5")
            p_m5_path = tdp / "p_m5.json"
            p_m5_path.write_text(strict_json_dumps(p_m5), encoding="utf-8")
            bad_sum2 = tdp / "bad_sum2.json"
            bad_sum2.write_text("{broken_summary", encoding="utf-8")
            buf10 = io.StringIO()
            with redirect_stdout(buf10):
                main(["--primary-json", str(p_m5_path), "--g-audit-json", str(a_path), "--receipt-json", str(rec_path), "--expected-pin", SYNTH_PIN, "--summary-json", str(bad_sum2), "--mode", "calibration", "--json"])
            rep_s2 = strict_json_loads(buf10.getvalue())
            check("48_malformed_summary_preserves_p1_first", rep_s2["rows"]["row5"]["priority"] == 1 and rep_s2["rows"]["row2"]["priority"] == 2)

    dt = time.perf_counter() - t0
    print(f"\nM13.10 Fixtures: {passed}/{total} PASS ({dt:.3f} s)")
    return 0 if passed == total else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="M13.10 Hardened Standalone Raw-Series Replay Verifier")
    ap.add_argument("--run-fixtures", "--self-test", dest="run_fixtures", action="store_true", help="Run 100% synthetic/disjoint mutation fixture suite")
    ap.add_argument("--data-dir", type=Path, help="Archive directory containing m13_10_primary_raw.json[.gz] and m13_10_g_audit_raw.json[.gz]")
    ap.add_argument("--primary-json", type=Path, help="Primary solver raw JSON(.gz) bound directly to receipt slot")
    ap.add_argument("--g-audit-json", "--audit-json", dest="g_audit_json", type=Path, help="Independent G_audit raw JSON(.gz) bound directly to receipt slot")
    ap.add_argument("--receipt-json", type=Path, help="Required SHA-256 receipt JSON verifying decompressed bytes, archive_commit & solver_pin")
    ap.add_argument("--summary-json", type=Path, help="Required summary JSON to cross-check (required unless --write-summary is given)")
    ap.add_argument("--expected-pin", type=str, help="Mandatory 40-hex solver_pin SHA anchored to openwave-m13-10-pin-v4")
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

    prim_path = args.primary_json if args.primary_json is not None else resolve_archive_file(args.data_dir, "m13_10_primary_raw")
    aud_path = args.g_audit_json if args.g_audit_json is not None else (resolve_archive_file(args.data_dir, "m13_10_g_audit_raw") if args.data_dir is not None else None)

    def _try_load(p: Path) -> tuple[bool, Any, tuple[str, str] | None, str | None]:
        try:
            obj, raw_b, dec_b = read_json_single_pass(p)
            return True, obj, (hashlib.sha256(raw_b).hexdigest(), hashlib.sha256(dec_b).hexdigest()), None
        except (OSError, UnicodeDecodeError, ValueError, json.JSONDecodeError, gzip.BadGzipFile, zlib.error, EOFError) as exc:
            return False, None, None, f"{type(exc).__name__}:{exc}"

    ok_p, primary, prim_hashes, p_err = _try_load(prim_path)
    if not ok_p:
        print(strict_json_dumps({"task": "M13.10", "error_source": "primary", "verdict": VERDICT_P1, "error": p_err}))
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
                audit_slot_name=aud_path.name if aud_path is not None else "m13_10_g_audit_raw.json",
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
    res = evaluate_m13_10(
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
