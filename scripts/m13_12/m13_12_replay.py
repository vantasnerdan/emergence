#!/usr/bin/env python3
"""
M13.12 Hardened Standalone Raw-Data Replay Verifier & Targeted Mutation Suite
(Row 7 Full 5D Witten WZW 720°/Exchange on 3D-Relaxed P282 Solitons,
 Row 22 6D AdS_6 Wilson Loop + Dual-Higgs Flux Tube, and
 Track 2 Compatibility Rows 12, 18, 24, 25).

Standalone verifier (Python 3 stdlib + NumPy only; single-thread BLAS pinned;
zero repo-internal imports; strict RFC-8259 JSON parsing rejecting NaN/Infinity
AND duplicate object keys; transparent .json.gz support with single-read
decompressed byte binding to receipt SHA-256 & byte length).

Key properties:
  - Two-file single-read archive binding (m13_12_primary_raw.json[.gz] &
    m13_12_g6_raw.json[.gz]): selected files are read once as raw decompressed
    bytes and hashed directly against receipt slots, eliminating --primary-json
    / --g6-json substitution bypass.
  - Externally anchored solver pin: receipt separates 40-hex archive_commit and
    40-hex solver_pin; CLI requires --expected-pin <40-hex> anchored to
    annotated tag openwave-m13-12-pin, mandatory --receipt-json, and mandatory
    --summary-json (omitting without --write-summary -> P2).
  - Scale-aware summary verification (1e-10 relative, <= 1e-30 at zero; exact
    strings for rational charges; no loose absolute floor) plus archive_binding
    and full per-target verdict/priority/gates/reasons/scalars cross-checking.
  - Strict P1 -> P2 -> P3 -> P4 per-target precedence (P1 always before P2;
    missing/failed primary sets affected target integrity & physical gates
    False, never True when uncomputed), unconditional § 2 chronological
    provenance audit (ISO-8601 UTC launch_utc & attempt_id, aborted_attempts
    hardware-only filter, strictly later supplemental_repeats), overflow &
    zlib decompression guards, numeric CUDA self-check validation (rejecting
    null CPU fallback), independent raw-array recomputation across all 8
    targets (7a, 7b, 22a, 22b, C12, C18, C24, C25), full G6A/G6B quantitative &
    same-side parity across every shared physical limit, and 56 targeted
    single-fault mutation & CLI fixtures (--run-fixtures).
"""
from __future__ import annotations

import os

# Pin single-thread BLAS strictly before importing NumPy.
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
import cmath
from contextlib import redirect_stdout
import copy
from datetime import datetime, timezone
from fractions import Fraction
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import re
import sys
import tempfile
from typing import Any
import zlib

import numpy as np

# ---------------------------------------------------------------------------
# Frozen P282 & M13.12 Specification Constants
# ---------------------------------------------------------------------------
SCHEMA_VERSION = "m13_12_v1"
PINNED_COMMIT = "5f409928a37a2bb99b100a798d293ae198895e66"
REQUIRED_ARCHIVE_FILES = ("m13_12_primary_raw.json", "m13_12_g6_raw.json")

HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
ISO8601_UTC_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|\+00:00)$")

# P282 r_UV / r_0 = 10 constants (calibration uses U_cal = 8.0)
R_UV = 10.0
R_UV_CALIBRATION = 8.0
S_HALF_P282 = 0.4 * math.asinh(math.sqrt(R_UV**5 - 1.0))  # 2.579842965214274
F_PI_MEV = 92.4
M_PI_MEV_ANCHOR = 139.57
M_RHO_MEV_ANCHOR = 775.26
HBAR_C_MEV_FM = 197.3269804
HBAR_C_GEV_FM = 0.1973269804
HBAR_GEV_S = 6.582119569e-25

# Exact tension-normalized AdS Coulomb constant c_AdS = 8 pi^3 / Gamma(1/4)^4
C_ADS_EXACT = (8.0 * math.pi**3) / (math.gamma(0.25) ** 4)  # 1.43554002209...
LN10_OVER_SQRT5 = math.log(10.0) / math.sqrt(5.0)           # 1.029747634...

# PDG & physical reference constants for compatibility Part B2 / Part C
M_PI_ISO_MEV = 138.04
M_K_PDG_MEV = 495.64
M_ETA_PDG_MEV = 547.862
M_KSTAR_PDG_MEV = 891.67
M_PHI_PDG_MEV = 1019.46

G_F_GEV_INV2 = 1.1663788e-5
M_MU_GEV = 0.1056583755
M_E_GEV = 0.00051099895
M_E_MEV = 0.51099895
DELTA_M_NP_MEV = 1.29333236
ALPHA_EM = 1.0 / 137.0350228963814
TAU_MU_PDG_US = 2.1969811
V_UD = 0.97373
RAD_CORR_N = 1.03886
G_A_PDG = 1.2754
G_A_P282_CLASSICAL = 0.8209
TAU_N_PDG_S = 878.4

# Exact thresholds (m13_12_task_details.md § 5)
EQ_EPS = 1e-14
B_TET_TOL = 1e-3
VIRIAL_TOL = 5e-3
ANTIPODE_MIN_LIMIT = 0.20
IM_GAMMA_TOL = 1e-3
PHASE_ERR_FINE_TOL = 0.01
PHASE_ERR_COARSE_TOL = 0.02
ZERO_GAMMA_TOL = 1e-3
REV_SUM_TOL = 1e-3
ASYM_MISMATCH_MIN = 0.05
ALTFILL_JUMP_TOL = 0.02
CONV_R1_R2_TOL = 0.02
CONV_R2_Q2_TOL = 0.01
G6_COLLAR_TOL = 1e-6
G6_ANN2_TOL = 1e-6
G6_PHASE_AGREE_TOL = 0.01

IR_EPS_GRID = (1e-3, 1e-4, 1e-5)
COUL_RSTAR_GRID = (2.1, 2.3, 2.5)
IR_FORCE_TOL = 1e-9
IR_DECADE_TOL = 1e-3
COUL_RATIO_TOL = 1e-6
COUL_REL_TOL = 0.03
PURE_ADS_FMAX_TOL = 0.05
PURE_ADS_COUL_TOL = 0.05
G6B_AREA_TOL = 1e-6
G6B_FD_REL_TOL = 1e-4

BOGOMOLNYI_TOL = 1e-4
FLUX_MESH_TOL = 1e-4
SIGMA_PHYS_LO = 0.85
SIGMA_PHYS_HI = 1.05
CHARM_SPLIT_LO_MEV = 520.0
CHARM_SPLIT_HI_MEV = 660.0
CHARM_UNCONF_MAX_MEV = 150.0

CUDA_SELF_CHECK_TOL = 1e-12

VERDICT_P1 = "INCONCLUSIVE — NUMERICS"
VERDICT_P2 = "AUDIT CONFLICT — UNRESOLVED"
VERDICT_P3_BENCH = "PASSES ON P282 BENCHMARK"
VERDICT_P3_COMPAT = "PASSES COMPATIBILITY CHECK (SCOPE DISCLOSED)"
VERDICT_P4 = "HONEST NEGATIVE / GATE MISS"

ALL_TARGETS = ("7a", "7b", "22a", "22b", "C12", "C18", "C24", "C25")
COMPAT_TARGETS = {"C12", "C18", "C24", "C25"}

ROSTER_7A_PRIMARY = (
    "7a_R1_rot_2pi",
    "7a_R2_rot_2pi",
    "7a_R2Q2_rot_2pi",
    "7a_R1_rot_4pi",
    "7a_R2_rot_4pi",
    "7a_R1_rot_2pi_B2",
    "7a_R2_rot_2pi_B2",
    "7a_R2_rot_2pi_Nc2",
    "7a_R2_rot_2pi_B0",
    "7a_R2_rot_2pi_rev",
    "7a_R2_rot_2pi_asym",
)
ROSTER_7A_G6 = ("7a_G6_rot_2pi", "7a_G6_rot_4pi", "7a_G6_rot_2pi_B2")

ROSTER_7B_PRIMARY = (
    "7b_R1_exch_1",
    "7b_R2_exch_1",
    "7b_R2Q2_exch_1",
    "7b_R2_exch_2",
    "7b_R2_backtrack",
    "7b_R2_exch_Nc2",
    "7b_R2_exch_altfill",
)
ROSTER_7B_G6 = ("7b_G6_exch_1", "7b_G6_backtrack")

# Expected registered grid & parameter bindings per run/section
# label -> (grid_N, box_L, N_c, Q_disk)
EXPECTED_7A_REG_SPECS: dict[str, tuple[int, float, int, int]] = {
    "7a_R1_rot_2pi": (96, 4.8, 3, 32),
    "7a_R2_rot_2pi": (128, 4.8, 3, 32),
    "7a_R2Q2_rot_2pi": (128, 4.8, 3, 48),
    "7a_R1_rot_4pi": (96, 4.8, 3, 32),
    "7a_R2_rot_4pi": (128, 4.8, 3, 32),
    "7a_R1_rot_2pi_B2": (96, 4.8, 3, 32),
    "7a_R2_rot_2pi_B2": (128, 4.8, 3, 32),
    "7a_R2_rot_2pi_Nc2": (128, 4.8, 2, 32),
    "7a_R2_rot_2pi_B0": (128, 4.8, 3, 32),
    "7a_R2_rot_2pi_rev": (128, 4.8, 3, 32),
    "7a_R2_rot_2pi_asym": (128, 4.8, 3, 32),
}
# label -> (grid_N, box_L, d_sep, N_c, Q_disk)
EXPECTED_7B_REG_SPECS: dict[str, tuple[int, float, float, int, int]] = {
    "7b_R1_exch_1": (96, 6.4, 1.60, 3, 32),
    "7b_R2_exch_1": (128, 6.4, 1.60, 3, 32),
    "7b_R2Q2_exch_1": (128, 6.4, 1.60, 3, 48),
    "7b_R2_exch_2": (128, 6.4, 1.60, 3, 32),
    "7b_R2_backtrack": (128, 6.4, 1.60, 3, 32),
    "7b_R2_exch_Nc2": (128, 6.4, 1.60, 2, 32),
    "7b_R2_exch_altfill": (128, 6.4, 1.60, 3, 32),
}


# ---------------------------------------------------------------------------
# Strict RFC-8259 JSON (No NaN/Inf, No Duplicate Keys) & Single-Read .json.gz
# ---------------------------------------------------------------------------
def _reject_json_constant(val: str) -> Any:
    raise ValueError(f"Non-RFC-8259 JSON constant rejected: {val!r}")


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"duplicate_json_key:{k}")
        out[k] = v
    return out


def strict_json_loads(text: str) -> Any:
    return json.loads(
        text,
        parse_constant=_reject_json_constant,
        object_pairs_hook=_reject_duplicate_keys,
    )


def strict_json_dumps(obj: Any) -> str:
    return json.dumps(obj, indent=2, sort_keys=True, allow_nan=False)


def _read_raw_or_gz_bytes(path: Path) -> bytes | None:
    if path.is_file():
        if path.suffix == ".gz":
            with gzip.open(path, "rb") as fh:
                return fh.read()
        return path.read_bytes()
    gz = Path(str(path) + ".gz")
    if gz.is_file():
        with gzip.open(gz, "rb") as fh:
            return fh.read()
    return None


def safe_load_json_with_bytes(path: Path) -> tuple[Any, bytes | None, str | None]:
    """Read once as raw decompressed bytes and parse strictly (no NaN/Inf, no duplicate keys)."""
    try:
        raw = _read_raw_or_gz_bytes(path)
        if raw is None:
            return None, None, f"file_not_found:{path.name}"
        obj = strict_json_loads(raw.decode("utf-8"))
        return obj, raw, None
    except (OSError, ValueError, EOFError, UnicodeDecodeError, gzip.BadGzipFile, zlib.error) as exc:
        return None, None, f"json_load_error:{path.name}:{type(exc).__name__}"


def is_finite_num(v: Any) -> bool:
    if isinstance(v, bool):
        return False
    if isinstance(v, int):
        return abs(v) <= 10**308
    if isinstance(v, float):
        return math.isfinite(v)
    return False


def to_exact_int(v: Any) -> int | None:
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v if abs(v) <= 10**18 else None
    if isinstance(v, float):
        if math.isfinite(v) and abs(v) <= 1e18 and abs(v - round(v)) <= 1e-12:
            return int(round(v))
    return None


def parse_utc_iso8601(val: Any) -> datetime | None:
    """Parse strict RFC-3339 / ISO-8601 UTC timestamp string into aware UTC datetime, or None."""
    if not isinstance(val, str) or not ISO8601_UTC_RE.match(val):
        return None
    norm = val[:-1] + "+00:00" if val.endswith("Z") else val
    try:
        dt = datetime.fromisoformat(norm)
    except ValueError:
        return None
    if dt.tzinfo is None or dt.utcoffset() != timezone.utc.utcoffset(dt):
        return None
    return dt.astimezone(timezone.utc)


def _as_float_array(v: Any, min_len: int = 1) -> np.ndarray | None:
    if not isinstance(v, list) or len(v) < min_len:
        return None
    for item in v:
        if not is_finite_num(item):
            return None
    return np.asarray(v, dtype=np.float64)


def _neumaier_sum(arr: np.ndarray) -> float:
    """Compensated Neumaier summation for high-precision raw panel reduction."""
    s = 0.0
    c = 0.0
    for x in arr.flat:
        xf = float(x)
        t = s + xf
        if abs(s) >= abs(xf):
            c += (s - t) + xf
        else:
            c += (xf - t) + s
        s = t
    return s + c


def _trapezoid(y: np.ndarray, x: np.ndarray) -> float:
    fn = getattr(np, "trapezoid", None)
    if fn is not None:
        return float(fn(y, x))
    return float(np.trapz(y, x))


def _phase_err(gamma: complex, target: complex) -> float:
    return abs(cmath.exp(1j * gamma) - target)


def _phase_diff(g1: complex, g2: complex) -> float:
    return abs(cmath.exp(1j * g1) - cmath.exp(1j * g2))


# ---------------------------------------------------------------------------
# Unconditional § 2 Attempt Provenance & Chronological Audit
# ---------------------------------------------------------------------------
def _check_run_provenance_fields(rec: dict[str, Any], label: str) -> tuple[datetime | None, list[str]]:
    errs: list[str] = []
    if rec.get("complete") is not True or rec.get("incomplete") is True or rec.get("nonfinite_at") is not None:
        errs.append(f"{label}:incomplete_or_nonfinite")
    l_utc = rec.get("launch_utc")
    l_dt = parse_utc_iso8601(l_utc)
    if l_dt is None:
        errs.append(f"{label}:invalid_or_missing_launch_utc")
    aid = rec.get("attempt_id")
    if not isinstance(aid, str) or not aid.strip():
        errs.append(f"{label}:invalid_or_missing_attempt_id")
    return l_dt, errs


def audit_attempt_provenance(
    payload: dict[str, Any],
    scored_dts: dict[str, datetime | None],
    watched_labels: set[str],
    *,
    prefix: str,
) -> list[str]:
    """
    Enforce § 2 unconditional first-attempt retention & chronological provenance:
      - Any entry in aborted_attempts for a watched label MUST carry
        hardware_interruption_recovery == True and MUST NOT carry nonfinite_at,
        non-empty data arrays, numerical errors, or complete == True.
      - Any entry in supplemental_repeats for a watched label MUST carry valid
        ISO-8601 UTC launch_utc strictly later than the scored record's launch_utc.
    """
    errs: list[str] = []

    aborted = payload.get("aborted_attempts")
    if aborted is not None:
        if not isinstance(aborted, dict):
            errs.append(f"{prefix}:aborted_attempts_not_dict")
        else:
            for label, entries in aborted.items():
                if label not in watched_labels:
                    continue
                if not isinstance(entries, list):
                    errs.append(f"{prefix}:aborted_attempts_entries_not_list:{label}")
                    continue
                for idx, ent in enumerate(entries):
                    if not isinstance(ent, dict):
                        errs.append(f"{prefix}:aborted_attempts_entry_not_dict:{label}[{idx}]")
                        continue
                    if ent.get("hardware_interruption_recovery") is not True:
                        errs.append(f"{prefix}:aborted_attempts_missing_hw_recovery_flag:{label}[{idx}]")
                    if ent.get("nonfinite_at") is not None:
                        errs.append(f"{prefix}:aborted_attempts_has_nonfinite:{label}[{idx}]")
                    for arr_k in ("panel_integrals_re", "panel_integrals_im", "matched_cigar_points", "ir_window_Q2"):
                        arr_v = ent.get(arr_k)
                        if isinstance(arr_v, list) and len(arr_v) > 0:
                            errs.append(f"{prefix}:aborted_attempts_has_numerical_data:{label}[{idx}]")
                        elif arr_v is not None and not isinstance(arr_v, list):
                            errs.append(f"{prefix}:aborted_attempts_malformed_data:{label}[{idx}]")
                    if ent.get("numerical_error") or ent.get("error_type") == "numerical" or ent.get("complete") is True:
                        errs.append(f"{prefix}:aborted_attempts_has_numerical_error:{label}[{idx}]")

    repeats = payload.get("supplemental_repeats")
    if repeats is not None:
        if not isinstance(repeats, dict):
            errs.append(f"{prefix}:supplemental_repeats_not_dict")
        else:
            for label, entries in repeats.items():
                if label not in watched_labels:
                    continue
                if not isinstance(entries, list):
                    errs.append(f"{prefix}:supplemental_repeats_entries_not_list:{label}")
                    continue
                scored_dt = scored_dts.get(label)
                for idx, ent in enumerate(entries):
                    if not isinstance(ent, dict):
                        errs.append(f"{prefix}:supplemental_repeat_not_dict:{label}[{idx}]")
                        continue
                    rep_utc = ent.get("launch_utc")
                    rep_dt = parse_utc_iso8601(rep_utc)
                    if rep_dt is None:
                        errs.append(f"{prefix}:supplemental_repeat_invalid_launch_utc:{label}[{idx}]")
                    elif scored_dt is not None and rep_dt <= scored_dt:
                        errs.append(f"{prefix}:supplemental_repeat_not_after_scored:{label}[{idx}]({rep_utc})")

    return errs


# ---------------------------------------------------------------------------
# Single-Read Receipt & Scale-Aware Summary Verification (Priority 2 on Fail)
# ---------------------------------------------------------------------------
def verify_receipt(
    data_dir: Path,
    receipt: Any,
    *,
    loaded_bytes: dict[str, bytes | None],
    expected_pin: str | None,
) -> tuple[bool, list[str]]:
    """
    Verify receipt against the EXACT already-parsed decompressed bytes for required slots
    (preventing --primary-json/--g6-json substitution bypass) and externally anchored solver_pin.
    """
    errs: list[str] = []
    if not isinstance(receipt, dict):
        return False, ["receipt_not_dict"]

    if not isinstance(expected_pin, str) or not HEX40_RE.match(expected_pin):
        errs.append("expected_pin_not_provided_or_invalid")

    archive_commit = receipt.get("archive_commit")
    if not isinstance(archive_commit, str) or not HEX40_RE.match(archive_commit):
        errs.append("receipt_invalid_40hex_archive_commit")

    solver_pin = receipt.get("solver_pin")
    if not isinstance(solver_pin, str) or not HEX40_RE.match(solver_pin):
        errs.append("receipt_invalid_40hex_solver_pin")
    elif isinstance(expected_pin, str) and HEX40_RE.match(expected_pin) and solver_pin != expected_pin:
        errs.append(f"receipt_solver_pin_mismatch({solver_pin} vs {expected_pin})")

    fmap = receipt.get("files")
    if not isinstance(fmap, dict):
        errs.append("receipt_missing_files_map")
        return False, errs

    for req in REQUIRED_ARCHIVE_FILES:
        if req not in fmap:
            errs.append(f"receipt_missing_entry:{req}")

    for rel, meta in fmap.items():
        if not isinstance(rel, str) or not rel:
            errs.append("receipt_invalid_file_key")
            continue
        if not isinstance(meta, dict):
            errs.append(f"receipt_meta_not_dict:{rel}")
            continue
        if rel in loaded_bytes:
            raw = loaded_bytes[rel]
            if raw is None:
                errs.append(f"receipt_selected_input_unreadable:{rel}")
                continue
        else:
            try:
                raw = _read_raw_or_gz_bytes(data_dir / rel)
            except (OSError, EOFError, gzip.BadGzipFile, zlib.error) as exc:
                errs.append(f"receipt_read_error:{rel}:{type(exc).__name__}")
                continue
            if raw is None:
                errs.append(f"receipt_file_not_found:{rel}")
                continue
        sha_exp = meta.get("sha256")
        if not isinstance(sha_exp, str) or not HEX64_RE.match(sha_exp) or sha_exp != hashlib.sha256(raw).hexdigest():
            errs.append(f"receipt_sha256_mismatch:{rel}")
        b_exp = to_exact_int(meta.get("bytes"))
        if b_exp is None or b_exp != len(raw):
            errs.append(f"receipt_bytes_mismatch:{rel}")

    return len(errs) == 0, errs


def _compare_scalar_tree(path: str, got: Any, exp: Any, errs: list[str]) -> None:
    """Scale-aware scalar tree comparison (1e-10 relative; <= 1e-30 at zero; NO loose absolute floor)."""
    if isinstance(exp, dict):
        if not isinstance(got, dict):
            errs.append(f"summary_scalar_type:{path}")
            return
        exp_keys = set(exp.keys())
        got_keys = set(got.keys())
        if got_keys != exp_keys:
            missing = sorted(exp_keys - got_keys)
            extra = sorted(got_keys - exp_keys)
            errs.append(f"summary_scalar_keys:{path}(missing={missing},extra={extra})")
            return
        for k in sorted(exp_keys):
            _compare_scalar_tree(f"{path}.{k}" if path else k, got[k], exp[k], errs)
    elif isinstance(exp, bool):
        if not isinstance(got, bool) or got != exp:
            errs.append(f"summary_scalar_bool:{path}")
    elif is_finite_num(exp):
        if not is_finite_num(got):
            errs.append(f"summary_scalar_nonfinite:{path}")
            return
        a, b = float(got), float(exp)
        if b == 0.0:
            if abs(a) > 1e-30:
                errs.append(f"summary_scalar_value:{path}({a} vs 0.0)")
        else:
            if abs(a - b) > 1e-10 * abs(b):
                errs.append(f"summary_scalar_value:{path}({a} vs {b})")
    elif exp is None:
        if got is not None:
            errs.append(f"summary_scalar_null:{path}")
    else:
        if got != exp:
            errs.append(f"summary_scalar_eq:{path}")


def verify_summary_payload(summary: Any, base_res: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    if not isinstance(summary, dict):
        return ["summary_not_dict"]
    if summary.get("schema_version") != SCHEMA_VERSION:
        errs.append(f"summary_schema_version_mismatch({summary.get('schema_version')})")
    if "archive_binding" in base_res:
        if summary.get("archive_binding") != base_res["archive_binding"]:
            errs.append("summary_archive_binding_mismatch")

    s_targets = summary.get("targets")
    if not isinstance(s_targets, dict):
        errs.append("summary_missing_targets")
    else:
        for t in ALL_TARGETS:
            st = s_targets.get(t)
            bt = base_res["targets"][t]
            if not isinstance(st, dict):
                errs.append(f"summary_target_not_dict:{t}")
                continue
            if st.get("verdict") != bt["verdict"]:
                errs.append(f"summary_verdict_mismatch:{t}({st.get('verdict')} vs {bt['verdict']})")
            pr = to_exact_int(st.get("priority"))
            if pr is None or pr != bt["priority"]:
                errs.append(f"summary_priority_mismatch:{t}({st.get('priority')} vs {bt['priority']})")
            if st.get("gates") != bt["gates"]:
                errs.append(f"summary_gates_mismatch:{t}")
            if st.get("reasons") != bt["reasons"]:
                errs.append(f"summary_reasons_mismatch:{t}")

    _compare_scalar_tree("scalars", summary.get("scalars"), base_res["scalars"], errs)
    return errs


# ---------------------------------------------------------------------------
# Independent Physics Helpers (Pure NumPy)
# ---------------------------------------------------------------------------
def _solve_charmonium_2s_1s_mev(sigma_gev2: float, m_c: float = 1.32, alpha_s: float = 0.36) -> tuple[list[float], float]:
    """Independent radial Cornell Schrodinger eigensolve using pure NumPy."""
    mu_c = 0.5 * m_c
    r_max = 18.0
    n_g = 600
    h = r_max / (n_g + 1)
    r = np.arange(1, n_g + 1, dtype=np.float64) * h
    v_pot = -(4.0 * alpha_s / 3.0) / r + sigma_gev2 * r
    diag = 1.0 / (mu_c * h * h) + v_pot
    off = -1.0 / (2.0 * mu_c * h * h)
    mat = np.diag(diag) + np.diag(np.full(n_g - 1, off), 1) + np.diag(np.full(n_g - 1, off), -1)
    evals = np.linalg.eigvalsh(mat)[:3]
    levels = [float(2.0 * m_c + e) for e in evals]
    return levels, (levels[1] - levels[0]) * 1000.0


def _solve_p282_dirichlet_sl(n_s: int, flat: bool = False) -> tuple[float, float, float]:
    """Independent P282 5D Sturm-Liouville Dirichlet eigensolve on s in [-S, S]."""
    ds = (2.0 * S_HALF_P282) / n_s
    sf = np.linspace(-S_HALF_P282, S_HALF_P282, n_s + 1, dtype=np.float64)
    a2_f = np.ones_like(sf) if flat else (np.cosh(2.5 * sf) ** 0.8)
    diag = np.zeros(n_s, dtype=np.float64)
    diag[0] = (2.0 * a2_f[0] + a2_f[1]) / (ds * ds)
    diag[1:-1] = (a2_f[1:-2] + a2_f[2:-1]) / (ds * ds)
    diag[-1] = (a2_f[-2] + 2.0 * a2_f[-1]) / (ds * ds)
    off = -a2_f[1:-1] / (ds * ds)
    mat = np.diag(diag) + np.diag(off, 1) + np.diag(off, -1)
    ev = np.linalg.eigvalsh(mat)[:3]
    return float(ev[0]), float(ev[1]), float(ev[2])


def _finite_u_cigar_coulomb_ratio(r_star: float, u_uv: float = R_UV) -> float:
    """Exact finite-U cigar integral ratio (I_cigar(r_star) / I_inf)^2 using pure NumPy Gauss-Legendre."""
    nodes, weights = np.polynomial.legendre.leggauss(64)
    t_max = math.acos(r_star / u_uv)
    t = 0.5 * t_max * (nodes + 1.0)
    w = 0.5 * t_max * weights
    ct = np.cos(t)
    c2 = ct * ct
    r = r_star / ct
    fv = -np.expm1(-5.0 * np.log1p(r - 1.0))
    i_cigar = float(np.sum(w * c2 / np.sqrt(fv * (1.0 + c2))))

    t_inf = 0.25 * math.pi * (nodes + 1.0)
    w_inf = 0.25 * math.pi * weights
    c2_inf = np.cos(t_inf) ** 2
    i_inf = float(np.sum(w_inf * c2_inf / np.sqrt(1.0 + c2_inf)))
    return (i_cigar / i_inf) ** 2


def _extract_wzw_run(run: Any, label: str) -> tuple[dict[str, Any] | None, datetime | None, list[str]]:
    errs: list[str] = []
    if not isinstance(run, dict):
        return None, None, [f"{label}:not_a_dict"]
    l_dt, prov_errs = _check_run_provenance_fields(run, label)
    errs.extend(prov_errs)
    re_arr = _as_float_array(run.get("panel_integrals_re"), min_len=1)
    im_arr = _as_float_array(run.get("panel_integrals_im"), min_len=1)
    if re_arr is None or im_arr is None or len(re_arr) != len(im_arr):
        return None, l_dt, errs + [f"{label}:invalid_panel_arrays"]
    nc = to_exact_int(run.get("N_c"))
    if nc is None or nc <= 0:
        errs.append(f"{label}:invalid_Nc")
    gn = to_exact_int(run.get("grid_N"))
    if gn is None or gn < 32:
        errs.append(f"{label}:invalid_grid_N")
    if not is_finite_num(run.get("h")) or float(run["h"]) <= 0.0:
        errs.append(f"{label}:invalid_h")
    if not is_finite_num(run.get("box_L")) or float(run["box_L"]) <= 0.0:
        errs.append(f"{label}:invalid_box_L")
    if gn is not None and is_finite_num(run.get("h")) and is_finite_num(run.get("box_L")):
        if abs(float(run["h"]) - float(run["box_L"]) / float(gn)) > 1e-10:
            errs.append(f"{label}:h_boxL_gridN_mismatch")
    if not isinstance(run.get("seam_split_ok"), bool) or not run["seam_split_ok"]:
        errs.append(f"{label}:seam_split_not_verified")
    g_re = _neumaier_sum(re_arr)
    g_im = _neumaier_sum(im_arr)
    gamma = complex(g_re, g_im)
    if abs(g_im) > IM_GAMMA_TOL + EQ_EPS:
        errs.append(f"{label}:imag_leakage({abs(g_im):.3e}>{IM_GAMMA_TOL})")
    out = {
        "gamma_re": g_re,
        "gamma_im": g_im,
        "gamma": gamma,
        "N_c": nc,
        "grid_N": gn,
        "h": float(run["h"]) if is_finite_num(run.get("h")) else math.nan,
        "box_L": float(run["box_L"]) if is_finite_num(run.get("box_L")) else math.nan,
    }
    return out, l_dt, errs


def _check_relaxations(relax: Any, required_keys: tuple[str, ...]) -> list[str]:
    errs: list[str] = []
    if not isinstance(relax, dict):
        return ["relaxations:missing"]
    for k in required_keys:
        rec = relax.get(k)
        if not isinstance(rec, dict):
            errs.append(f"relax:{k}:missing")
            continue
        b_tgt = to_exact_int(rec.get("B_target"))
        b_tet = rec.get("B_tet")
        vir = rec.get("virial_residual")
        if b_tgt is None or not is_finite_num(b_tet) or not is_finite_num(vir):
            errs.append(f"relax:{k}:invalid_fields")
            continue
        if abs(float(b_tet) - float(b_tgt)) > B_TET_TOL + EQ_EPS:
            errs.append(f"relax:{k}:B_tet_err({abs(float(b_tet) - float(b_tgt)):.3e})")
        # If raw energy components are stored, independently recompute virial_residual!
        e_keys = ("E2", "E4", "E0", "Ew_vir", "E_tot")
        if any(ek in rec for ek in e_keys):
            if not all(is_finite_num(rec.get(ek)) for ek in e_keys) or float(rec["E_tot"]) <= 0.0:
                errs.append(f"relax:{k}:invalid_energy_components")
                continue
            vir_recomp = (
                float(rec["E2"]) - float(rec["E4"]) + 3.0 * float(rec["E0"]) + float(rec["Ew_vir"])
            ) / float(rec["E_tot"])
            if abs(vir_recomp - float(vir)) > 1e-10:
                errs.append(f"relax:{k}:virial_tamper({float(vir):.4e} vs {vir_recomp:.4e})")
            vir_use = vir_recomp
        else:
            vir_use = float(vir)
        if abs(vir_use) > VIRIAL_TOL + EQ_EPS:
            errs.append(f"relax:{k}:virial_err({abs(vir_use):.3e})")
    return errs


def _check_primary_self_checks(sc: Any) -> list[str]:
    errs: list[str] = []
    if not isinstance(sc, dict):
        return ["primary_self_checks:missing"]
    if sc.get("passed") is not True:
        errs.append("primary_self_checks:passed_not_true")
    if sc.get("cuda_checked") is not True:
        errs.append("primary_self_checks:cuda_not_checked")
    cu_err = sc.get("cuda_vs_py_err")
    if not is_finite_num(cu_err) or float(cu_err) < 0.0 or float(cu_err) >= CUDA_SELF_CHECK_TOL:
        errs.append(f"primary_self_checks:invalid_cuda_vs_py_err({cu_err})")
    for k in ("su3_trace_ident_err", "su4_trace_ident_err"):
        v = sc.get(k)
        if not is_finite_num(v) or float(v) < 0.0 or float(v) >= CUDA_SELF_CHECK_TOL:
            errs.append(f"primary_self_checks:{k}_invalid({v})")
    return errs


def _check_g6_audit_meta(eq_audit: Any, *, require_cuda: bool, require_g6b_fd: bool) -> list[str]:
    errs: list[str] = []
    if not isinstance(eq_audit, dict):
        return ["g6_audit:missing_equation_to_code_audit"]
    if eq_audit.get("uncorrected_bug_exposed") is True:
        errs.append("g6_audit:uncorrected_bug_exposed")
    if eq_audit.get("equation_to_code_fidelity") is not True:
        errs.append("g6_audit:equation_to_code_fidelity_false")
    issues = eq_audit.get("issues")
    if not isinstance(issues, list) or len(issues) != 0:
        errs.append(f"g6_audit:nonempty_issues({issues})")
    if require_cuda:
        if eq_audit.get("cuda_checked") is not True:
            errs.append("g6_audit:cuda_not_checked")
        cu_err = eq_audit.get("cuda_vs_py_err")
        if not is_finite_num(cu_err) or float(cu_err) < 0.0 or float(cu_err) >= CUDA_SELF_CHECK_TOL:
            errs.append(f"g6_audit:invalid_cuda_vs_py_err({cu_err})")
    if require_g6b_fd:
        fd_err = eq_audit.get("g6b_beltrami_vs_fd_rel_err")
        if not is_finite_num(fd_err) or float(fd_err) < 0.0 or float(fd_err) >= G6B_FD_REL_TOL:
            errs.append(f"g6_audit:invalid_g6b_fd_rel_err({fd_err})")
    return errs


def _check_lean_receipt(lean: Any, theorem_name: str) -> list[str]:
    errs: list[str] = []
    if not isinstance(lean, dict):
        return [f"lean:{theorem_name}:missing"]
    if lean.get("commit") != PINNED_COMMIT:
        errs.append(f"lean:{theorem_name}:commit_mismatch")
    if lean.get("zero_custom_axioms") is not True:
        errs.append(f"lean:{theorem_name}:custom_axioms_not_cleared")
    theorems = lean.get("verified_theorems")
    if not isinstance(theorems, list) or theorem_name not in theorems:
        errs.append(f"lean:{theorem_name}:theorem_not_listed")
    return errs


# ---------------------------------------------------------------------------
# Verdict Combinator (Strict IF / ELSE IF; Zero Dead Zones)
# ---------------------------------------------------------------------------
def _resolve_verdict(
    target: str,
    p1_reasons: list[str],
    p2_reasons: list[str],
    phys_failures: list[str],
) -> dict[str, Any]:
    primary_ok = len(p1_reasons) == 0
    audit_ok = len(p2_reasons) == 0
    # Missing/broken primary MUST set physical/compat gate False (never True when uncomputed!)
    phys_ok = primary_ok and (len(phys_failures) == 0)

    if not primary_ok:
        prio = 1
        verdict = VERDICT_P1
    elif not audit_ok:
        prio = 2
        verdict = VERDICT_P2
    elif phys_ok:
        prio = 3
        verdict = VERDICT_P3_COMPAT if target in COMPAT_TARGETS else VERDICT_P3_BENCH
    else:
        prio = 4
        verdict = VERDICT_P4

    if target in ("7a", "7b"):
        gates = {f"G1A_{target}": primary_ok, f"G2A_{target}": phys_ok, f"G6A_{target}": audit_ok}
    elif target == "22a":
        gates = {"G1B_22a": primary_ok, "G2B_22a": phys_ok, "G6B_22a": audit_ok}
    elif target == "22b":
        gates = {"G1B_22b": primary_ok, "G2B_22b": phys_ok}
    else:
        gates = {f"G_{target}_integrity": primary_ok, f"G_{target}_compat": phys_ok, f"G_{target}_audit": audit_ok}

    return {
        "target": target,
        "priority": prio,
        "verdict": verdict,
        "primary_integrity_ok": primary_ok,
        "audit_ok": audit_ok,
        "physical_pass": phys_ok,
        "gates": gates,
        "reasons": {
            "p1": p1_reasons,
            "p2": p2_reasons,
            "p4": phys_failures,
        },
    }


# ---------------------------------------------------------------------------
# Target Evaluators (7a, 7b, 22a, 22b, C12, C18, C24, C25)
# ---------------------------------------------------------------------------
def evaluate_7a(
    primary: dict[str, Any],
    g6: dict[str, Any] | None,
    *,
    mode: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    p1: list[str] = []
    p2: list[str] = []
    phys_fail: list[str] = []
    scalars: dict[str, Any] = {}

    data = primary.get("part_a_7a")
    lean = primary.get("lean_receipt")
    p1.extend(_check_primary_self_checks(primary.get("self_checks")))

    if not isinstance(data, dict):
        p1.append("7a:missing_section")
    else:
        p1.extend(_check_relaxations(data.get("relaxations"), ("R1_B1", "R2_B1", "R1_B2", "R2_B2")))

    runs_raw = data.get("runs") if isinstance(data, dict) else None
    parsed: dict[str, dict[str, Any]] = {}
    prim_dts: dict[str, datetime | None] = {}
    if not isinstance(runs_raw, dict):
        p1.append("7a:missing_runs")
    else:
        for k in ROSTER_7A_PRIMARY:
            r = runs_raw.get(k)
            rec, l_dt, errs = _extract_wzw_run(r, k)
            prim_dts[k] = l_dt
            p1.extend(errs)
            if rec is None:
                continue
            if mode == "registered":
                exp_n, exp_l, exp_nc, exp_q = EXPECTED_7A_REG_SPECS[k]
                if (
                    rec["grid_N"] != exp_n
                    or abs(rec["box_L"] - exp_l) > 1e-12
                    or rec["N_c"] != exp_nc
                    or to_exact_int(r.get("Q_tau")) != exp_q
                    or to_exact_int(r.get("Q_sigma")) != exp_q
                ):
                    p1.append(f"{k}:registered_param_mismatch")
            qmin = r.get("min_one_plus_qrel0")
            if not is_finite_num(qmin) or float(qmin) <= ANTIPODE_MIN_LIMIT + EQ_EPS:
                p1.append(f"{k}:antipode_clearance_fail({qmin})")
            parsed[k] = rec
            scalars[f"{k}_gamma_re"] = rec["gamma_re"]
            scalars[f"{k}_gamma_im"] = rec["gamma_im"]

    p1.extend(audit_attempt_provenance(primary, prim_dts, set(ROSTER_7A_PRIMARY), prefix="primary_7a"))

    if not p1:
        for ck in (
            "7a_R1_rot_4pi", "7a_R2_rot_4pi", "7a_R1_rot_2pi_B2",
            "7a_R2_rot_2pi_B2", "7a_R2_rot_2pi_Nc2", "7a_R2_rot_2pi_B0",
        ):
            tol = PHASE_ERR_COARSE_TOL if "_R1_" in ck else PHASE_ERR_FINE_TOL
            err = _phase_err(parsed[ck]["gamma"], +1.0 + 0j)
            scalars[f"{ck}_phase_err"] = err
            if not (err < tol - EQ_EPS):
                p1.append(f"{ck}:control_plus1_fail({err:.4e}>={tol})")
        if abs(parsed["7a_R2_rot_2pi_B0"]["gamma"]) >= ZERO_GAMMA_TOL - EQ_EPS:
            p1.append(f"7a_R2_rot_2pi_B0:nonzero_gamma({abs(parsed['7a_R2_rot_2pi_B0']['gamma']):.4e})")

        rev_sum = abs(parsed["7a_R2_rot_2pi_rev"]["gamma"] + parsed["7a_R2_rot_2pi"]["gamma"])
        scalars["7a_rev_sum_abs"] = rev_sum
        if rev_sum >= REV_SUM_TOL - EQ_EPS:
            p1.append(f"7a_R2_rot_2pi_rev:sign_flip_fail({rev_sum:.4e})")

        asym_mismatch = runs_raw["7a_R2_rot_2pi_asym"].get("spatial_iso_l2_mismatch")
        if not is_finite_num(asym_mismatch) or float(asym_mismatch) < ASYM_MISMATCH_MIN - EQ_EPS:
            p1.append(f"7a_R2_rot_2pi_asym:spatial_mismatch_too_small({asym_mismatch})")
        else:
            scalars["7a_asym_mismatch"] = float(asym_mismatch)

        d_r1_r2 = abs(parsed["7a_R2_rot_2pi"]["gamma"] - parsed["7a_R1_rot_2pi"]["gamma"])
        d_r2_q2 = abs(parsed["7a_R2Q2_rot_2pi"]["gamma"] - parsed["7a_R2_rot_2pi"]["gamma"])
        scalars["7a_conv_R1_R2"] = d_r1_r2
        scalars["7a_conv_R2_Q2"] = d_r2_q2
        if d_r1_r2 > CONV_R1_R2_TOL + EQ_EPS:
            p1.append(f"7a:conv_R1_R2_fail({d_r1_r2:.4e})")
        if d_r2_q2 > CONV_R2_Q2_TOL + EQ_EPS:
            p1.append(f"7a:conv_R2_Q2_fail({d_r2_q2:.4e})")

        # Physical fermion sign predicates (G2A -> P4 if cleanly missed)
        for pk, tol in (
            ("7a_R1_rot_2pi", PHASE_ERR_COARSE_TOL),
            ("7a_R2_rot_2pi", PHASE_ERR_FINE_TOL),
            ("7a_R2Q2_rot_2pi", PHASE_ERR_FINE_TOL),
            ("7a_R2_rot_2pi_asym", PHASE_ERR_FINE_TOL),
        ):
            perr = _phase_err(parsed[pk]["gamma"], -1.0 + 0j)
            scalars[f"{pk}_phase_err"] = perr
            if not (perr < tol - EQ_EPS):
                phys_fail.append(f"{pk}:phase_err_minus1({perr:.4e}>={tol})")

    # Independent G6A_rot audit + Lean 4 theorem receipt (P2)
    p2.extend(_check_lean_receipt(lean, "Emergence.Pack2BaryonsSpinMesons.wzw_spin_statistics_signs"))
    if not isinstance(g6, dict):
        p2.append("7a_G6:missing_g6_payload")
    else:
        p2.extend(_check_g6_audit_meta(g6.get("equation_to_code_audit"), require_cuda=True, require_g6b_fd=False))
        g6_runs = g6.get("g6a_7a_runs")
        g6_dts: dict[str, datetime | None] = {}
        if not isinstance(g6_runs, dict):
            p2.append("7a_G6:missing_g6a_7a_runs")
        else:
            g6_pairs = (
                ("7a_G6_rot_2pi", "7a_R1_rot_2pi", -1.0 + 0j, PHASE_ERR_COARSE_TOL),
                ("7a_G6_rot_4pi", "7a_R1_rot_4pi", +1.0 + 0j, PHASE_ERR_COARSE_TOL),
                ("7a_G6_rot_2pi_B2", "7a_R1_rot_2pi_B2", +1.0 + 0j, PHASE_ERR_COARSE_TOL),
            )
            for gk, pk, target_z, limit_tol in g6_pairs:
                gr = g6_runs.get(gk)
                grec, g_dt, gerrs = _extract_wzw_run(gr, gk)
                g6_dts[gk] = g_dt
                p2.extend(gerrs)
                if grec is None:
                    continue
                if mode == "registered" and (grec["grid_N"] != 96 or abs(grec["box_L"] - 4.8) > 1e-12):
                    p2.append(f"{gk}:registered_param_mismatch")
                if to_exact_int(gr.get("spatial_order")) != 6:
                    p2.append(f"{gk}:spatial_order_not_6")
                collar = gr.get("collar_gamma_abs")
                if not is_finite_num(collar) or float(collar) < 0.0 or float(collar) >= G6_COLLAR_TOL - EQ_EPS:
                    p2.append(f"{gk}:collar_leakage_fail({collar})")
                scalars[f"{gk}_gamma_re"] = grec["gamma_re"]
                if pk in parsed:
                    pdiff = _phase_diff(grec["gamma"], parsed[pk]["gamma"])
                    scalars[f"{gk}_phase_diff_vs_R1"] = pdiff
                    if pdiff >= G6_PHASE_AGREE_TOL - EQ_EPS:
                        p2.append(f"{gk}:phase_disagree_vs_R1({pdiff:.4e})")
                    g_pass = _phase_err(grec["gamma"], target_z) < limit_tol - EQ_EPS
                    p_pass = _phase_err(parsed[pk]["gamma"], target_z) < limit_tol - EQ_EPS
                    if g_pass != p_pass:
                        p2.append(f"{gk}:opposite_side_of_limit({limit_tol})")
        p2.extend(audit_attempt_provenance(g6, g6_dts, set(ROSTER_7A_G6), prefix="g6_7a"))

    return _resolve_verdict("7a", p1, p2, phys_fail), scalars


def evaluate_7b(
    primary: dict[str, Any],
    g6: dict[str, Any] | None,
    *,
    mode: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    p1: list[str] = []
    p2: list[str] = []
    phys_fail: list[str] = []
    scalars: dict[str, Any] = {}

    data = primary.get("part_a_7b")
    lean = primary.get("lean_receipt")
    p1.extend(_check_primary_self_checks(primary.get("self_checks")))

    if not isinstance(data, dict):
        p1.append("7b:missing_section")
    else:
        p1.extend(_check_relaxations(data.get("relaxations"), ("R1_B1", "R2_B1")))

    def _check_halo(r: dict[str, Any], label: str, p_order: int, bucket: list[str]) -> None:
        d_sep = r.get("d_sep")
        r_eff = r.get("r_eff")
        h = r.get("h")
        box_l = r.get("box_L")
        if not all(is_finite_num(x) for x in (d_sep, r_eff, h, box_l)):
            bucket.append(f"{label}:missing_halo_geometry")
            return
        d_f, r_f, h_f, l_f = float(d_sep), float(r_eff), float(h), float(box_l)
        if mode == "registered" and r_f > 1.35 + EQ_EPS:
            bucket.append(f"{label}:r_eff_exceeds_1.35({r_f:.4f})")
        if not (2.0 * (d_f - r_f) > 2.0 * p_order * h_f + EQ_EPS):
            bucket.append(f"{label}:stencil_halo_violation(2(d-r_eff)={2*(d_f-r_f):.4f}<=2ph={2*p_order*h_f:.4f})")
        if not (0.5 * l_f - d_f - r_f > p_order * h_f + EQ_EPS):
            bucket.append(f"{label}:box_margin_violation({0.5*l_f-d_f-r_f:.4f}<=ph={p_order*h_f:.4f})")

    runs_raw = data.get("runs") if isinstance(data, dict) else None
    parsed: dict[str, dict[str, Any]] = {}
    prim_dts: dict[str, datetime | None] = {}
    if not isinstance(runs_raw, dict):
        p1.append("7b:missing_runs")
    else:
        for k in ROSTER_7B_PRIMARY:
            r = runs_raw.get(k)
            rec, l_dt, errs = _extract_wzw_run(r, k)
            prim_dts[k] = l_dt
            p1.extend(errs)
            if rec is None:
                continue
            if mode == "registered":
                exp_n, exp_l, exp_d, exp_nc, exp_q = EXPECTED_7B_REG_SPECS[k]
                if (
                    rec["grid_N"] != exp_n
                    or abs(rec["box_L"] - exp_l) > 1e-12
                    or not is_finite_num(r.get("d_sep"))
                    or abs(float(r["d_sep"]) - exp_d) > 1e-12
                    or rec["N_c"] != exp_nc
                    or to_exact_int(r.get("Q_tau")) != exp_q
                    or to_exact_int(r.get("Q_sigma")) != exp_q
                ):
                    p1.append(f"{k}:registered_param_mismatch")
            _check_halo(r, k, p_order=2, bucket=p1)
            parsed[k] = rec
            scalars[f"{k}_gamma_re"] = rec["gamma_re"]
            scalars[f"{k}_gamma_im"] = rec["gamma_im"]

    p1.extend(audit_attempt_provenance(primary, prim_dts, set(ROSTER_7B_PRIMARY), prefix="primary_7b"))

    if not p1:
        for ck in ("7b_R2_exch_2", "7b_R2_backtrack", "7b_R2_exch_Nc2"):
            err = _phase_err(parsed[ck]["gamma"], +1.0 + 0j)
            scalars[f"{ck}_phase_err"] = err
            if not (err < PHASE_ERR_FINE_TOL - EQ_EPS):
                p1.append(f"{ck}:control_plus1_fail({err:.4e})")
        if abs(parsed["7b_R2_backtrack"]["gamma"]) >= ZERO_GAMMA_TOL - EQ_EPS:
            p1.append(f"7b_R2_backtrack:nonzero_gamma({abs(parsed['7b_R2_backtrack']['gamma']):.4e})")

        alt_diff = abs(parsed["7b_R2_exch_altfill"]["gamma_re"] - parsed["7b_R2_exch_1"]["gamma_re"])
        expected_jump = 2.0 * math.pi * 3.0
        scalars["7b_altfill_raw_jump"] = alt_diff
        if abs(alt_diff - expected_jump) >= ALTFILL_JUMP_TOL - EQ_EPS:
            p1.append(f"7b_R2_exch_altfill:topological_jump_fail({alt_diff:.4f} vs {expected_jump:.4f})")

        d_r1_r2 = abs(parsed["7b_R2_exch_1"]["gamma"] - parsed["7b_R1_exch_1"]["gamma"])
        d_r2_q2 = abs(parsed["7b_R2Q2_exch_1"]["gamma"] - parsed["7b_R2_exch_1"]["gamma"])
        scalars["7b_conv_R1_R2"] = d_r1_r2
        scalars["7b_conv_R2_Q2"] = d_r2_q2
        if d_r1_r2 > CONV_R1_R2_TOL + EQ_EPS:
            p1.append(f"7b:conv_R1_R2_fail({d_r1_r2:.4e})")
        if d_r2_q2 > CONV_R2_Q2_TOL + EQ_EPS:
            p1.append(f"7b:conv_R2_Q2_fail({d_r2_q2:.4e})")

        # Physical single-exchange fermion sign -> P4 if cleanly missed
        for pk, tol in (
            ("7b_R1_exch_1", PHASE_ERR_COARSE_TOL),
            ("7b_R2_exch_1", PHASE_ERR_FINE_TOL),
            ("7b_R2Q2_exch_1", PHASE_ERR_FINE_TOL),
            ("7b_R2_exch_altfill", PHASE_ERR_FINE_TOL),
        ):
            perr = _phase_err(parsed[pk]["gamma"], -1.0 + 0j)
            scalars[f"{pk}_phase_err"] = perr
            if not (perr < tol - EQ_EPS):
                phys_fail.append(f"{pk}:phase_err_minus1({perr:.4e}>={tol})")

    # Independent G6A_exch audit + Lean 4 theorem receipt (P2)
    p2.extend(_check_lean_receipt(lean, "Emergence.Pack2BaryonsSpinMesons.wzw_spin_statistics_signs"))
    if not isinstance(g6, dict):
        p2.append("7b_G6:missing_g6_payload")
    else:
        p2.extend(_check_g6_audit_meta(g6.get("equation_to_code_audit"), require_cuda=True, require_g6b_fd=False))
        g6_runs = g6.get("g6a_7b_runs")
        g6_dts: dict[str, datetime | None] = {}
        if not isinstance(g6_runs, dict):
            p2.append("7b_G6:missing_g6a_7b_runs")
        else:
            g6_pairs = (
                ("7b_G6_exch_1", "7b_R1_exch_1", -1.0 + 0j, PHASE_ERR_COARSE_TOL, False),
                ("7b_G6_backtrack", "7b_R2_backtrack", +1.0 + 0j, PHASE_ERR_FINE_TOL, True),
            )
            for gk, pk, target_z, limit_tol, check_zero_gamma in g6_pairs:
                gr = g6_runs.get(gk)
                grec, g_dt, gerrs = _extract_wzw_run(gr, gk)
                g6_dts[gk] = g_dt
                p2.extend(gerrs)
                if grec is None:
                    continue
                if mode == "registered":
                    if (
                        grec["grid_N"] != 96
                        or abs(grec["box_L"] - 6.4) > 1e-12
                        or not is_finite_num(gr.get("d_sep"))
                        or abs(float(gr["d_sep"]) - 1.60) > 1e-12
                    ):
                        p2.append(f"{gk}:registered_param_mismatch")
                if to_exact_int(gr.get("spatial_order")) != 6:
                    p2.append(f"{gk}:spatial_order_not_6")
                _check_halo(gr, gk, p_order=3, bucket=p2)
                ann2 = gr.get("annulus2_l1_leakage")
                if not is_finite_num(ann2) or float(ann2) < 0.0 or float(ann2) >= G6_ANN2_TOL - EQ_EPS:
                    p2.append(f"{gk}:annulus2_l1_leakage_fail({ann2})")
                scalars[f"{gk}_gamma_re"] = grec["gamma_re"]
                if pk in parsed:
                    gdiff = abs(grec["gamma"] - parsed[pk]["gamma"])
                    pdiff = _phase_diff(grec["gamma"], parsed[pk]["gamma"])
                    scalars[f"{gk}_gamma_diff"] = gdiff
                    if gdiff >= G6_PHASE_AGREE_TOL - EQ_EPS or pdiff >= G6_PHASE_AGREE_TOL - EQ_EPS:
                        p2.append(f"{gk}:disagree_vs_primary(gdiff={gdiff:.4e},pdiff={pdiff:.4e})")
                    g_pass = _phase_err(grec["gamma"], target_z) < limit_tol - EQ_EPS
                    p_pass = _phase_err(parsed[pk]["gamma"], target_z) < limit_tol - EQ_EPS
                    if g_pass != p_pass:
                        p2.append(f"{gk}:opposite_side_of_limit({limit_tol})")
                    if check_zero_gamma:
                        gz_ok = abs(grec["gamma"]) < ZERO_GAMMA_TOL - EQ_EPS
                        pz_ok = abs(parsed[pk]["gamma"]) < ZERO_GAMMA_TOL - EQ_EPS
                        if gz_ok != pz_ok:
                            p2.append(f"{gk}:opposite_side_of_zero_gamma_limit")
        p2.extend(audit_attempt_provenance(g6, g6_dts, set(ROSTER_7B_G6), prefix="g6_7b"))

    return _resolve_verdict("7b", p1, p2, phys_fail), scalars


def _recompute_bracket_force(entry: Any, label: str) -> tuple[dict[str, float] | None, list[str]]:
    if not isinstance(entry, dict):
        return None, [f"{label}:not_a_dict"]
    req = ("r_star", "R_hat", "V_reg", "R_minus", "V_minus", "R_plus", "V_plus")
    if not all(is_finite_num(entry.get(k)) for k in req):
        return None, [f"{label}:missing_or_nonfinite_bracket"]
    dR = float(entry["R_plus"]) - float(entry["R_minus"])
    dV = float(entry["V_plus"]) - float(entry["V_minus"])
    if abs(dR) < 1e-15:
        return None, [f"{label}:zero_dR_bracket"]
    return {
        "r_star": float(entry["r_star"]),
        "R_hat": float(entry["R_hat"]),
        "V_reg": float(entry["V_reg"]),
        "F_area": dV / dR,
    }, []


def evaluate_22a(
    primary: dict[str, Any],
    g6: dict[str, Any] | None,
    *,
    mode: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    p1: list[str] = []
    p2: list[str] = []
    phys_fail: list[str] = []
    scalars: dict[str, Any] = {}

    u_uv = R_UV_CALIBRATION if mode == "calibration" else R_UV
    data = primary.get("part_b_22a")
    prim_dt: datetime | None = None

    ir1_p: list[dict[str, float]] = []
    ir2_p: list[dict[str, float]] = []
    c1_p: list[dict[str, float]] = []
    c2_p: list[dict[str, float]] = []
    ads_p: list[dict[str, float]] = []

    if not isinstance(data, dict):
        p1.append("22a:missing_section")
    else:
        prim_dt, prov_errs = _check_run_provenance_fields(data, "part_b_22a")
        p1.extend(prov_errs)
        if not is_finite_num(data.get("U_uv")) or abs(float(data["U_uv"]) - u_uv) > 1e-12:
            p1.append(f"22a:U_uv_mismatch({data.get('U_uv')} vs {u_uv})")

        ir_q1 = data.get("ir_window_Q1")
        ir_q2 = data.get("ir_window_Q2")
        coul_q1 = data.get("coulomb_window_Q1")
        coul_q2 = data.get("coulomb_window_Q2")
        pure_ads = data.get("pure_ads_control")
        if not all(isinstance(x, list) for x in (ir_q1, ir_q2, coul_q1, coul_q2, pure_ads)):
            p1.append("22a:missing_raw_tables")
        elif len(ir_q1) != 3 or len(ir_q2) != 3 or len(coul_q1) != 3 or len(coul_q2) != 3 or len(pure_ads) < 4:
            p1.append("22a:wrong_table_lengths")
        else:
            for i in range(3):
                rec1, e1 = _recompute_bracket_force(ir_q1[i], f"22a_ir_Q1[{i}]")
                rec2, e2 = _recompute_bracket_force(ir_q2[i], f"22a_ir_Q2[{i}]")
                p1.extend(e1 + e2)
                if rec1 and rec2:
                    ir1_p.append(rec1)
                    ir2_p.append(rec2)
                cr1, ce1 = _recompute_bracket_force(coul_q1[i], f"22a_coul_Q1[{i}]")
                cr2, ce2 = _recompute_bracket_force(coul_q2[i], f"22a_coul_Q2[{i}]")
                p1.extend(ce1 + ce2)
                if cr1 and cr2:
                    c1_p.append(cr1)
                    c2_p.append(cr2)
            for i, row in enumerate(pure_ads):
                ar, ae = _recompute_bracket_force(row, f"22a_pure_ads[{i}]")
                p1.extend(ae)
                if ar:
                    ads_p.append(ar)

    p1.extend(audit_attempt_provenance(primary, {"part_b_22a": prim_dt}, {"part_b_22a"}, prefix="primary_22a"))

    ads_sorted: list[dict[str, float]] = sorted(ads_p, key=lambda x: x["R_hat"])
    if not p1:
        for i, eps in enumerate(IR_EPS_GRID):
            if abs(ir2_p[i]["r_star"] - (1.0 + eps)) > 1e-12:
                p1.append(f"22a_ir[{i}]:r_star_mismatch")
            qdiff = abs(ir2_p[i]["F_area"] - ir1_p[i]["F_area"])
            if qdiff >= IR_FORCE_TOL - EQ_EPS:
                p1.append(f"22a_ir[{i}]:Q1_Q2_conv_fail({qdiff:.3e})")

        for i, rstar_exp in enumerate(COUL_RSTAR_GRID):
            if abs(c2_p[i]["r_star"] - rstar_exp) > 1e-12:
                p1.append(f"22a_coul[{i}]:r_star_mismatch")
            ratio_q1 = (c1_p[i]["R_hat"] ** 2) * c1_p[i]["F_area"] / C_ADS_EXACT
            ratio_q2 = (c2_p[i]["R_hat"] ** 2) * c2_p[i]["F_area"] / C_ADS_EXACT
            if abs(ratio_q2 - ratio_q1) >= 1e-7 - EQ_EPS:
                p1.append(f"22a_coul[{i}]:Q1_Q2_conv_fail({abs(ratio_q2 - ratio_q1):.3e})")
            exact_fin = _finite_u_cigar_coulomb_ratio(rstar_exp, u_uv=u_uv)
            scalars[f"22a_coul_ratio_r{rstar_exp:.1f}"] = ratio_q2
            if abs(ratio_q2 - exact_fin) >= COUL_RATIO_TOL - EQ_EPS:
                p1.append(f"22a_coul[{i}]:finite_U_ratio_fail({abs(ratio_q2 - exact_fin):.3e})")
            if abs(ratio_q2 - 1.0) >= COUL_REL_TOL - EQ_EPS:
                p1.append(f"22a_coul[{i}]:c_AdS_3pct_fail({abs(ratio_q2 - 1.0):.4f})")

        for r_tgt in [x["R_hat"] for x in c2_p] + [x["R_hat"] for x in ir2_p]:
            if min(abs(a["R_hat"] - r_tgt) for a in ads_sorted) > 1e-6:
                p1.append(f"22a_pure_ads:unmatched_R_hat({r_tgt:.6f})")
        for j in range(len(ads_sorted) - 1):
            if not (ads_sorted[j + 1]["F_area"] < ads_sorted[j]["F_area"]):
                p1.append(f"22a_pure_ads:non_monotone_at_{j}")
        f_ads_max = ads_sorted[-1]["F_area"]
        coul_ads_max = (ads_sorted[-1]["R_hat"] ** 2) * f_ads_max / C_ADS_EXACT
        scalars["22a_pure_ads_F_at_Rmax"] = f_ads_max
        scalars["22a_pure_ads_coul_at_Rmax"] = coul_ads_max
        if f_ads_max >= PURE_ADS_FMAX_TOL - EQ_EPS:
            p1.append(f"22a_pure_ads:false_confinement({f_ads_max:.4f})")
        if abs(coul_ads_max - 1.0) >= PURE_ADS_COUL_TOL - EQ_EPS:
            p1.append(f"22a_pure_ads:coulomb_tail_fail({coul_ads_max:.4f})")

        # Physical IR confinement predicates (G2B -> P4 if cleanly missed)
        for i, eps in enumerate(IR_EPS_GRID):
            f_exact = 1.0 + 2.0 * eps + eps * eps
            ferr = abs(ir2_p[i]["F_area"] - f_exact)
            scalars[f"22a_ir_F_err_eps{i}"] = ferr
            if ferr >= IR_FORCE_TOL - EQ_EPS:
                phys_fail.append(f"22a_ir[{i}]:F_area_miss({ferr:.3e}>={IR_FORCE_TOL})")
        dR_dec = ir2_p[2]["R_hat"] - ir2_p[1]["R_hat"]
        scalars["22a_ir_dR_per_decade"] = dR_dec
        if abs(dR_dec - LN10_OVER_SQRT5) >= IR_DECADE_TOL - EQ_EPS:
            phys_fail.append(f"22a_ir:decade_growth_miss({dR_dec:.6f} vs {LN10_OVER_SQRT5:.6f})")

    # Independent G6B s-gauge BVP audit (cigar + pure AdS, full parity!) -> P2
    if not isinstance(g6, dict):
        p2.append("22a_G6B:missing_g6_payload")
    else:
        p2.extend(_check_g6_audit_meta(g6.get("equation_to_code_audit"), require_cuda=False, require_g6b_fd=True))
        g6b = g6.get("g6b_s_gauge_bvp")
        g6b_dt: datetime | None = None
        if not isinstance(g6b, dict):
            p2.append("22a_G6B:missing")
        else:
            g6b_dt, g6b_prov = _check_run_provenance_fields(g6b, "g6b_s_gauge_bvp")
            p2.extend(g6b_prov)
            if not is_finite_num(g6b.get("U_uv")) or abs(float(g6b["U_uv"]) - u_uv) > 1e-12:
                p2.append(f"22a_G6B:U_uv_mismatch({g6b.get('U_uv')} vs {u_uv})")
            if g6b.get("uncorrected_bug_exposed") is True:
                p2.append("22a_G6B:uncorrected_bug_exposed")
            if g6b.get("equation_to_code_fidelity") is not True:
                p2.append("22a_G6B:equation_to_code_fidelity_false")

            def _parse_g6b_pts(pts_raw: Any, label: str, min_n: int) -> list[dict[str, float]] | None:
                if not isinstance(pts_raw, list) or len(pts_raw) < min_n:
                    p2.append(f"{label}:missing_points")
                    return None
                out: list[dict[str, float]] = []
                for idx, pt in enumerate(pts_raw):
                    if not isinstance(pt, dict) or not all(
                        is_finite_num(pt.get(k)) for k in ("R_hat", "V_reg", "F_bvp", "F_area_fd_check")
                    ):
                        p2.append(f"{label}:pt[{idx}]:invalid")
                        return None
                    fb = float(pt["F_bvp"])
                    fd = float(pt["F_area_fd_check"])
                    if abs(fb - fd) / max(1e-12, abs(fb)) >= G6B_FD_REL_TOL:
                        p2.append(f"{label}:pt[{idx}]:beltrami_vs_fd_mismatch")
                    out.append({"R_hat": float(pt["R_hat"]), "V_reg": float(pt["V_reg"]), "F_bvp": fb})
                out.sort(key=lambda x: x["R_hat"])
                for j, pt in enumerate(out):
                    if pt["F_bvp"] <= 0.0:
                        p2.append(f"{label}:nonpositive_F_at_{j}")
                    if j > 0 and pt["F_bvp"] > out[j - 1]["F_bvp"] + 1e-9:
                        p2.append(f"{label}:nonconcave_F_at_{j}")
                return out

            cigar_g6 = _parse_g6b_pts(g6b.get("matched_cigar_points"), "22a_G6B_cigar", 6)
            ads_g6 = _parse_g6b_pts(g6b.get("matched_pure_ads_points"), "22a_G6B_pure_ads", 4)

            if cigar_g6 is not None and len(ir2_p) == 3 and len(c2_p) == 3:
                # Match all 3 IR points and all 3 Coulomb points by R_hat
                matched_ir = []
                for ir_pt in ir2_p:
                    best = min(cigar_g6, key=lambda x: abs(x["R_hat"] - ir_pt["R_hat"]))
                    if abs(best["R_hat"] - ir_pt["R_hat"]) > 1e-6:
                        p2.append(f"22a_G6B:unmatched_ir_R_hat({ir_pt['R_hat']:.6f})")
                    matched_ir.append(best)
                matched_coul = []
                for c_pt in c2_p:
                    best = min(cigar_g6, key=lambda x: abs(x["R_hat"] - c_pt["R_hat"]))
                    if abs(best["R_hat"] - c_pt["R_hat"]) > 1e-6:
                        p2.append(f"22a_G6B:unmatched_coul_R_hat({c_pt['R_hat']:.6f})")
                    matched_coul.append(best)

                for j in (1, 2):
                    dv_prim = ir2_p[j]["V_reg"] - ir2_p[0]["V_reg"]
                    dv_bvp = matched_ir[j]["V_reg"] - matched_ir[0]["V_reg"]
                    diff = abs(dv_bvp - dv_prim)
                    scalars[f"22a_G6B_dV_diff_{j}"] = diff
                    if diff >= G6B_AREA_TOL - EQ_EPS:
                        p2.append(f"22a_G6B:dV_mismatch_{j}({diff:.3e})")
                for j in (0, 1, 2):
                    dv_p = c2_p[j]["V_reg"] - ir2_p[0]["V_reg"]
                    dv_b = matched_coul[j]["V_reg"] - matched_ir[0]["V_reg"]
                    if abs(dv_b - dv_p) >= G6B_AREA_TOL - EQ_EPS:
                        p2.append(f"22a_G6B:coul_dV_mismatch_{j}({abs(dv_b - dv_p):.3e})")

                # Same-side parity on EVERY shared 22a physical limit!
                for i, eps in enumerate(IR_EPS_GRID):
                    f_exact = 1.0 + 2.0 * eps + eps * eps
                    g_ok = abs(matched_ir[i]["F_bvp"] - f_exact) < IR_FORCE_TOL - EQ_EPS
                    p_ok = abs(ir2_p[i]["F_area"] - f_exact) < IR_FORCE_TOL - EQ_EPS
                    if g_ok != p_ok:
                        p2.append(f"22a_G6B:opposite_side_ir_F_{i}")
                g_dec_ok = abs((matched_ir[2]["R_hat"] - matched_ir[1]["R_hat"]) - LN10_OVER_SQRT5) < IR_DECADE_TOL - EQ_EPS
                p_dec_ok = abs((ir2_p[2]["R_hat"] - ir2_p[1]["R_hat"]) - LN10_OVER_SQRT5) < IR_DECADE_TOL - EQ_EPS
                if g_dec_ok != p_dec_ok:
                    p2.append("22a_G6B:opposite_side_ir_decade")
                for i in range(3):
                    g_rat = (matched_coul[i]["R_hat"] ** 2) * matched_coul[i]["F_bvp"] / C_ADS_EXACT
                    p_rat = (c2_p[i]["R_hat"] ** 2) * c2_p[i]["F_area"] / C_ADS_EXACT
                    if (abs(g_rat - 1.0) < COUL_REL_TOL - EQ_EPS) != (abs(p_rat - 1.0) < COUL_REL_TOL - EQ_EPS):
                        p2.append(f"22a_G6B:opposite_side_coul_3pct_{i}")

            if ads_g6 is not None and len(ads_sorted) >= 4:
                # Match pure-AdS area differences & large-R limits
                matched_ads = []
                for a_pt in ads_sorted:
                    best = min(ads_g6, key=lambda x: abs(x["R_hat"] - a_pt["R_hat"]))
                    if abs(best["R_hat"] - a_pt["R_hat"]) > 1e-6:
                        p2.append(f"22a_G6B_pure_ads:unmatched_R_hat({a_pt['R_hat']:.6f})")
                    matched_ads.append(best)
                for j in range(1, len(matched_ads)):
                    dv_p = ads_sorted[j]["V_reg"] - ads_sorted[0]["V_reg"]
                    dv_b = matched_ads[j]["V_reg"] - matched_ads[0]["V_reg"]
                    if abs(dv_b - dv_p) >= G6B_AREA_TOL - EQ_EPS:
                        p2.append(f"22a_G6B_pure_ads:dV_mismatch_{j}({abs(dv_b - dv_p):.3e})")
                g_fmax_ok = ads_g6[-1]["F_bvp"] < PURE_ADS_FMAX_TOL - EQ_EPS
                p_fmax_ok = ads_sorted[-1]["F_area"] < PURE_ADS_FMAX_TOL - EQ_EPS
                if g_fmax_ok != p_fmax_ok:
                    p2.append("22a_G6B_pure_ads:opposite_side_Fmax")
                g_tail = (ads_g6[-1]["R_hat"] ** 2) * ads_g6[-1]["F_bvp"] / C_ADS_EXACT
                p_tail = (ads_sorted[-1]["R_hat"] ** 2) * ads_sorted[-1]["F_area"] / C_ADS_EXACT
                if (abs(g_tail - 1.0) < PURE_ADS_COUL_TOL - EQ_EPS) != (abs(p_tail - 1.0) < PURE_ADS_COUL_TOL - EQ_EPS):
                    p2.append("22a_G6B_pure_ads:opposite_side_coulomb_tail")

        p2.extend(audit_attempt_provenance(g6, {"g6b_s_gauge_bvp": g6b_dt}, {"g6b_s_gauge_bvp"}, prefix="g6_22a"))

    return _resolve_verdict("22a", p1, p2, phys_fail), scalars


def evaluate_22b(primary: dict[str, Any], *, mode: str) -> tuple[dict[str, Any], dict[str, Any]]:
    p1: list[str] = []
    p2: list[str] = []
    phys_fail: list[str] = []
    scalars: dict[str, Any] = {}

    data = primary.get("part_b_22b")
    prim_dt: datetime | None = None
    if not isinstance(data, dict):
        p1.append("22b:missing_section")
    else:
        prim_dt, prov_errs = _check_run_provenance_fields(data, "part_b_22b")
        p1.extend(prov_errs)

    p1.extend(audit_attempt_provenance(primary, {"part_b_22b": prim_dt}, {"part_b_22b"}, prefix="primary_22b"))

    def _integrate_flux_profile(prof: Any, label: str, expected_len: int | None) -> float | None:
        if not isinstance(prof, dict):
            p1.append(f"{label}:missing")
            return None
        r = _as_float_array(prof.get("r"), min_len=50)
        f = _as_float_array(prof.get("f"), min_len=50)
        fp = _as_float_array(prof.get("fp"), min_len=50)
        a = _as_float_array(prof.get("a"), min_len=50)
        ap = _as_float_array(prof.get("ap"), min_len=50)
        if any(x is None for x in (r, f, fp, a, ap)):
            p1.append(f"{label}:invalid_arrays")
            return None
        if not (len(r) == len(f) == len(fp) == len(a) == len(ap)):
            p1.append(f"{label}:length_mismatch")
            return None
        if expected_len is not None and len(r) != expected_len:
            p1.append(f"{label}:mesh_len_mismatch({len(r)} vs {expected_len})")
        if np.any(r <= 0.0) or np.any(np.diff(r) <= 0.0):
            p1.append(f"{label}:invalid_r_grid")
            return None
        kappa = prof.get("kappa_GL")
        if not is_finite_num(kappa) or abs(float(kappa) - 1.0) > 1e-12:
            p1.append(f"{label}:kappa_GL_not_1")
            return None
        if abs(float(f[-1]) - 1.0) > 1e-2 or abs(float(a[-1]) - 1.0) > 1e-2:
            p1.append(f"{label}:asymptotic_bc_mismatch")
            return None
        dens = (
            0.5 * (ap / r) ** 2
            + 0.5 * (fp**2)
            + 0.5 * ((1.0 - a) ** 2) * (f**2) / (r**2)
            + 0.125 * ((f**2 - 1.0) ** 2)
        )
        return 2.0 * math.pi * _trapezoid(r * dens, r)

    if isinstance(data, dict):
        exp_m1 = 1000 if mode == "registered" else 500
        exp_m2 = 4000 if mode == "registered" else 2000
        sig_m1 = _integrate_flux_profile(data.get("flux_profile_M1"), "22b_M1", exp_m1)
        sig_m2 = _integrate_flux_profile(data.get("flux_profile_M2"), "22b_M2", exp_m2)
        if sig_m1 is not None and sig_m2 is not None:
            bog_err = abs(sig_m2 - math.pi) / math.pi
            mesh_err = abs(sig_m2 - sig_m1) / math.pi
            scalars["22b_sigma_dimless_M1"] = sig_m1
            scalars["22b_sigma_dimless_M2"] = sig_m2
            scalars["22b_bogomolnyi_rel_err"] = bog_err
            scalars["22b_mesh_conv_err"] = mesh_err
            if bog_err >= BOGOMOLNYI_TOL - EQ_EPS:
                p1.append(f"22b:bogomolnyi_err({bog_err:.3e})")
            if mesh_err >= FLUX_MESH_TOL - EQ_EPS:
                p1.append(f"22b:mesh_conv_err({mesh_err:.3e})")

            m_v_gev = data.get("m_V_anchor_GeV")
            g_dual = data.get("g_dual")
            if not is_finite_num(m_v_gev) or not is_finite_num(g_dual) or float(m_v_gev) <= 0.0 or float(g_dual) <= 0.0:
                p1.append("22b:invalid_scale_anchors")
            else:
                v_dual = float(m_v_gev) / (math.sqrt(2.0) * float(g_dual))
                sigma_gev2 = sig_m2 * (v_dual**2)
                sigma_gev_fm = sigma_gev2 / HBAR_C_GEV_FM
                scalars["22b_sigma_GeV_per_fm"] = sigma_gev_fm

                _, split_mev = _solve_charmonium_2s_1s_mev(sigma_gev2)
                _, split_unconf_mev = _solve_charmonium_2s_1s_mev(0.0)
                scalars["22b_charmonium_2S_1S_MeV"] = split_mev
                scalars["22b_mutation_sigma0_2S_1S_MeV"] = split_unconf_mev
                if split_unconf_mev >= CHARM_UNCONF_MAX_MEV - EQ_EPS:
                    p1.append(f"22b:unconfined_control_fail({split_unconf_mev:.2f})")

                if not (SIGMA_PHYS_LO - EQ_EPS <= sigma_gev_fm <= SIGMA_PHYS_HI + EQ_EPS):
                    phys_fail.append(f"22b:sigma_out_of_range({sigma_gev_fm:.4f})")
                if not (CHARM_SPLIT_LO_MEV - EQ_EPS <= split_mev <= CHARM_SPLIT_HI_MEV + EQ_EPS):
                    phys_fail.append(f"22b:charmonium_split_out_of_range({split_mev:.2f})")

    return _resolve_verdict("22b", p1, p2, phys_fail), scalars


def evaluate_c12(primary: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    p1: list[str] = []
    p2: list[str] = []
    phys_fail: list[str] = []
    scalars: dict[str, Any] = {}

    data = primary.get("part_c_12")
    p2.extend(_check_lean_receipt(primary.get("lean_receipt"), "Emergence.Pack4StrongWeakFlavor.anomaly_forces_fractional_quark_hypercharges"))

    prim_dt: datetime | None = None
    if not isinstance(data, dict):
        p1.append("C12:missing_section")
    else:
        prim_dt, prov_errs = _check_run_provenance_fields(data, "part_c_12")
        p1.extend(prov_errs)

    p1.extend(audit_attempt_provenance(primary, {"part_c_12": prim_dt}, {"part_c_12"}, prefix="primary_c12"))

    if isinstance(data, dict):
        try:
            y_l = Fraction(str(data["Y_L"]))
            y_e = Fraction(str(data["Y_e"]))
            y_q = Fraction(str(data["Y_Q"]))
            y_uc = Fraction(str(data["Y_u_c"]))
            y_dc = Fraction(str(data["Y_d_c"]))
        except Exception:
            p1.append("C12:invalid_rational_hypercharges")
            return _resolve_verdict("C12", p1, p2, phys_fail), scalars

        if y_l != Fraction(-1, 2) or y_e != Fraction(1, 1):
            p1.append("C12:wrong_lepton_normalization")

        muts = data.get("exposing_mutations")
        if not isinstance(muts, dict):
            p1.append("C12:missing_exposing_mutations")
        else:
            if muts.get("drop_u1_cubed_loses_uniqueness") is not True:
                p1.append("C12:drop_u1_cubed_mutation_not_verified")
            try:
                yl_shift = Fraction(str(muts["shifted_Y_L"]))
                yq_shift = -yl_shift / 3
                qu_shift = Fraction(1, 2) + yq_shift
                qd_shift = Fraction(-1, 2) + yq_shift
                qp_shift = 2 * qu_shift + qd_shift
                if qp_shift == Fraction(1, 1):
                    p1.append("C12:shifted_Y_L_failed_to_break_proton_charge")
            except Exception:
                p1.append("C12:invalid_shifted_Y_L_mutation")

        r_su3 = 2 * y_q + y_uc + y_dc
        r_su2 = 3 * y_q + y_l
        r_grav = 6 * y_q + 3 * y_uc + 3 * y_dc + 2 * y_l + y_e
        r_u1 = 6 * (y_q**3) + 3 * (y_uc**3) + 3 * (y_dc**3) + 2 * (y_l**3) + (y_e**3)
        q_u = Fraction(1, 2) + y_q
        q_d = Fraction(-1, 2) + y_q
        q_p = 2 * q_u + q_d
        q_n = q_u + 2 * q_d
        scalars["C12_Q_u"] = str(q_u)
        scalars["C12_Q_d"] = str(q_d)
        scalars["C12_Q_p"] = str(q_p)
        scalars["C12_Q_n"] = str(q_n)

        if any(r != 0 for r in (r_su3, r_su2, r_grav, r_u1)):
            phys_fail.append("C12:nonzero_anomaly_residual")
        if (y_q, y_uc, y_dc) not in (
            (Fraction(1, 6), Fraction(-2, 3), Fraction(1, 3)),
            (Fraction(1, 6), Fraction(1, 3), Fraction(-2, 3)),
        ):
            phys_fail.append("C12:non_standard_hypercharge_solution")
        if q_u != Fraction(2, 3) or q_d != Fraction(-1, 3) or q_p != 1 or q_n != 0:
            phys_fail.append("C12:wrong_electric_charges")

    return _resolve_verdict("C12", p1, p2, phys_fail), scalars


def evaluate_c18(primary: dict[str, Any], *, mode: str) -> tuple[dict[str, Any], dict[str, Any]]:
    p1: list[str] = []
    p2: list[str] = []
    phys_fail: list[str] = []
    scalars: dict[str, Any] = {}

    data = primary.get("part_c_18")
    p2.extend(_check_lean_receipt(primary.get("lean_receipt"), "Emergence.Pack2BaryonsSpinMesons.su3_gell_mann_okubo_exact"))

    prim_dt: datetime | None = None
    if not isinstance(data, dict):
        p1.append("C18:missing_section")
    else:
        prim_dt, prov_errs = _check_run_provenance_fields(data, "part_c_18")
        p1.extend(prov_errs)

    p1.extend(audit_attempt_provenance(primary, {"part_c_18": prim_dt}, {"part_c_18"}, prefix="primary_c18"))

    if isinstance(data, dict):
        n1 = to_exact_int(data.get("sl_N1"))
        n2 = to_exact_int(data.get("sl_N2"))
        exp_n1, exp_n2 = (160, 320) if mode == "registered" else (120, 240)
        if n1 is None or n2 is None or n1 != exp_n1 or n2 != exp_n2:
            p1.append(f"C18:invalid_sl_grid_sizes({n1},{n2} vs {exp_n1},{exp_n2})")
        else:
            l1_n1, l2_n1, _ = _solve_p282_dirichlet_sl(n1, flat=False)
            l1_n2, l2_n2, l3_n2 = _solve_p282_dirichlet_sl(n2, flat=False)
            l1_flat, _, _ = _solve_p282_dirichlet_sl(n2, flat=True)
            ra1_n1 = math.sqrt(l2_n1 / l1_n1)
            ra1_n2 = math.sqrt(l2_n2 / l1_n2)
            rrp_n2 = math.sqrt(l3_n2 / l1_n2)
            scalars["C18_lam1_N2"] = l1_n2
            scalars["C18_m_a1_over_m_rho"] = ra1_n2
            scalars["C18_m_rhop_over_m_rho"] = rrp_n2
            scalars["C18_flat_control_lam1"] = l1_flat
            if abs(ra1_n2 - ra1_n1) >= 1e-3 - EQ_EPS:
                p1.append(f"C18:sl_conv_fail({abs(ra1_n2 - ra1_n1):.4e})")
            if l1_flat >= 0.50 - EQ_EPS:
                p1.append(f"C18:flat_slab_control_fail({l1_flat:.4f})")
            if not (1.60 <= ra1_n2 <= 1.75):
                phys_fail.append(f"C18:m_a1_over_m_rho_out_of_range({ra1_n2:.4f})")
            if not (2.25 <= rrp_n2 <= 2.50):
                phys_fail.append(f"C18:m_rhop_over_m_rho_out_of_range({rrp_n2:.4f})")

        m_pi = data.get("m_pi_MeV")
        m_k = data.get("m_K_MeV")
        m_rho = data.get("m_rho_MeV")
        m_kstar = data.get("m_Kstar_MeV")
        if not all(is_finite_num(x) and float(x) > 0.0 for x in (m_pi, m_k, m_rho, m_kstar)):
            p1.append("C18:invalid_meson_inputs")
        else:
            m_pi_f, m_k_f, m_rho_f, m_ks_f = float(m_pi), float(m_k), float(m_rho), float(m_kstar)
            m_eta8_sq = (4.0 * m_k_f**2 - m_pi_f**2) / 3.0
            if m_eta8_sq <= 0.0:
                phys_fail.append("C18:negative_m_eta8_sq")
            else:
                m_eta8 = math.sqrt(m_eta8_sq)
                gmo_res = abs(4.0 * m_k_f**2 - 3.0 * m_eta8**2 - m_pi_f**2)
                eta_err = abs(m_eta8 - M_ETA_PDG_MEV) / M_ETA_PDG_MEV
                m_phi = 2.0 * m_ks_f - m_rho_f
                phi_err = abs(m_phi - M_PHI_PDG_MEV) / M_PHI_PDG_MEV
                scalars["C18_m_eta8_MeV"] = m_eta8
                scalars["C18_eta_rel_err"] = eta_err
                scalars["C18_m_phi_MeV"] = m_phi
                scalars["C18_phi_rel_err"] = phi_err
                if gmo_res > 1e-8:
                    phys_fail.append(f"C18:gmo_residual_nonzero({gmo_res:.3e})")
                if eta_err >= 0.04 - EQ_EPS:
                    phys_fail.append(f"C18:eta_err_too_large({eta_err:.4f})")
                if phi_err >= 0.02 - EQ_EPS:
                    phys_fail.append(f"C18:phi_err_too_large({phi_err:.4f})")

    return _resolve_verdict("C18", p1, p2, phys_fail), scalars


def evaluate_c24(primary: dict[str, Any], *, mode: str) -> tuple[dict[str, Any], dict[str, Any]]:
    p1: list[str] = []
    p2: list[str] = []
    phys_fail: list[str] = []
    scalars: dict[str, Any] = {}

    data = primary.get("part_c_24")
    prim_dt: datetime | None = None
    if not isinstance(data, dict):
        p1.append("C24:missing_section")
    else:
        prim_dt, prov_errs = _check_run_provenance_fields(data, "part_c_24")
        p1.extend(prov_errs)

    p1.extend(audit_attempt_provenance(primary, {"part_c_24": prim_dt}, {"part_c_24"}, prefix="primary_c24"))

    g5 = np.diag([1.0, 1.0, -1.0, -1.0])
    eye4 = np.eye(4)
    p_l = 0.5 * (eye4 - g5)
    p_r = 0.5 * (eye4 + g5)
    if np.max(np.abs(p_l @ p_l - p_l)) > 1e-15 or np.max(np.abs(p_l @ p_r)) > 1e-15:
        p1.append("C24:projector_algebra_fail")

    if isinstance(data, dict):
        exp_q1, exp_q2 = (1001, 4001) if mode == "registered" else (501, 2001)
        x1 = _as_float_array(data.get("michel_x_Q1"), min_len=101)
        y1 = _as_float_array(data.get("michel_y_Q1"), min_len=101)
        x2 = _as_float_array(data.get("michel_x_Q2"), min_len=401)
        y2 = _as_float_array(data.get("michel_y_Q2"), min_len=401)
        y_mut = _as_float_array(data.get("mutation_rho0_y_Q2"), min_len=401)
        if (
            any(arr is None for arr in (x1, y1, x2, y2, y_mut))
            or len(x1) != len(y1)
            or len(x2) != len(y2)
            or len(x2) != len(y_mut)
        ):
            p1.append("C24:invalid_michel_arrays")
        else:
            if len(x1) != exp_q1 or len(x2) != exp_q2:
                p1.append(f"C24:quad_grid_mismatch({len(x1)},{len(x2)} vs {exp_q1},{exp_q2})")
            i1 = _trapezoid(y1, x1)
            i2 = _trapezoid(y2, x2)
            if abs(i2 - i1) >= 1e-6 - EQ_EPS:
                p1.append(f"C24:michel_Q1_Q2_conv_fail({abs(i2 - i1):.3e})")

            mean_x = _trapezoid(x2 * y2, x2) / i2 if abs(i2) > 1e-15 else math.nan
            f_nu = 1.0 - 0.5 * mean_x
            i_mut = _trapezoid(y_mut, x2)
            mean_x_mut = _trapezoid(x2 * y_mut, x2) / i_mut if abs(i_mut) > 1e-15 else math.nan
            f_nu_mut = 1.0 - 0.5 * mean_x_mut
            if not math.isfinite(f_nu_mut) or abs(f_nu_mut - 0.65) < 0.02:
                p1.append(f"C24:non_VA_mutation_failed_to_separate(f_nu_mut={f_nu_mut:.4f})")

            r_m = (M_E_GEV / M_MU_GEV) ** 2
            f_phase = 1.0 - 8.0 * r_m + 8.0 * (r_m**3) - (r_m**4) - 12.0 * (r_m**2) * math.log(r_m)
            qed_corr = 1.0 - (ALPHA_EM / (2.0 * math.pi)) * (math.pi**2 - 6.25)
            gamma_mu = ((G_F_GEV_INV2**2) * (M_MU_GEV**5) / (96.0 * (math.pi**3))) * i2 * f_phase * qed_corr
            tau_mu_us = (HBAR_GEV_S / gamma_mu) * 1e6
            tau_err = abs(tau_mu_us - TAU_MU_PDG_US) / TAU_MU_PDG_US
            rho_val = data.get("michel_rho")

            scalars["C24_I_michel_Q2"] = i2
            scalars["C24_neutral_nu_frac"] = f_nu
            scalars["C24_tau_mu_us"] = tau_mu_us
            scalars["C24_tau_mu_rel_err"] = tau_err

            if not is_finite_num(rho_val) or abs(float(rho_val) - 0.75) > 1e-12:
                phys_fail.append(f"C24:michel_rho_miss({rho_val})")
            if abs(i2 - 0.5) >= 1e-6 - EQ_EPS:
                phys_fail.append(f"C24:I_michel_miss({i2:.8f})")
            if abs(f_nu - 0.65) >= 1e-6 - EQ_EPS:
                phys_fail.append(f"C24:neutral_nu_frac_miss({f_nu:.8f})")
            if tau_err >= 1e-3 - EQ_EPS:
                phys_fail.append(f"C24:tau_mu_err({tau_err:.4e})")

    return _resolve_verdict("C24", p1, p2, phys_fail), scalars


def evaluate_c25(primary: dict[str, Any], *, mode: str) -> tuple[dict[str, Any], dict[str, Any]]:
    p1: list[str] = []
    p2: list[str] = []
    phys_fail: list[str] = []
    scalars: dict[str, Any] = {}

    data = primary.get("part_c_25")
    p2.extend(_check_lean_receipt(primary.get("lean_receipt"), "Emergence.Pack4StrongWeakFlavor.wu_beta_asymmetry_negative_for_gt_one"))

    prim_dt: datetime | None = None
    if not isinstance(data, dict):
        p1.append("C25:missing_section")
    else:
        prim_dt, prov_errs = _check_run_provenance_fields(data, "part_c_25")
        p1.extend(prov_errs)

    p1.extend(audit_attempt_provenance(primary, {"part_c_25": prim_dt}, {"part_c_25"}, prefix="primary_c25"))

    if isinstance(data, dict):
        exp_q1, exp_q2 = (1001, 4001) if mode == "registered" else (501, 2001)
        x1 = _as_float_array(data.get("fermi_x_Q1"), min_len=101)
        y1 = _as_float_array(data.get("fermi_y_Q1"), min_len=101)
        x2 = _as_float_array(data.get("fermi_x_Q2"), min_len=401)
        y2 = _as_float_array(data.get("fermi_y_Q2"), min_len=401)
        if any(arr is None for arr in (x1, y1, x2, y2)) or len(x1) != len(y1) or len(x2) != len(y2):
            p1.append("C25:invalid_fermi_arrays")
        else:
            if len(x1) != exp_q1 or len(x2) != exp_q2:
                p1.append(f"C25:quad_grid_mismatch({len(x1)},{len(x2)} vs {exp_q1},{exp_q2})")
            # Verify exact analytic Coulomb-enhancement endpoint 2*pi*alpha*(x0 - 1)^2 at x = 1^+
            x0 = DELTA_M_NP_MEV / M_E_MEV
            y0_exact = 2.0 * math.pi * ALPHA_EM * ((x0 - 1.0) ** 2)
            if abs(float(y2[0]) - y0_exact) / y0_exact >= 1e-6 or abs(float(y1[0]) - y0_exact) / y0_exact >= 1e-6:
                p1.append(f"C25:coulomb_endpoint_mismatch({float(y2[0]):.6e} vs {y0_exact:.6e})")

            f1 = _trapezoid(y1, x1)
            f2 = _trapezoid(y2, x2)
            if f2 <= 0.0 or abs(f2 - f1) / f2 >= 1e-4 - EQ_EPS:
                p1.append(f"C25:fermi_Q1_Q2_conv_fail(f1={f1:.6f},f2={f2:.6f})")

            def _beta_obs(g_a: float) -> tuple[float, float]:
                gam = ((G_F_GEV_INV2**2) * (V_UD**2) * (M_E_GEV**5) / (2.0 * (math.pi**3))) * f2 * RAD_CORR_N * (1.0 + 3.0 * g_a**2)
                tau = HBAR_GEV_S / gam
                ae = -2.0 * g_a * (g_a - 1.0) / (1.0 + 3.0 * g_a**2)
                return tau, ae

            g_a_mut = data.get("mutation_g_A_zero")
            if not is_finite_num(g_a_mut) or abs(float(g_a_mut)) > 1e-12:
                p1.append("C25:mutation_gA0_not_zero")
            else:
                tau_mut, ae_mut = _beta_obs(0.0)
                scalars["C25_mut_gA0_tau_n_s"] = tau_mut
                scalars["C25_mut_gA0_A_e"] = ae_mut
                if abs(ae_mut) > 1e-15 or tau_mut <= 4500.0:
                    p1.append(f"C25:mutation_gA0_fail(tau={tau_mut:.1f},Ae={ae_mut})")

            p282_disc = data.get("p282_classical_gA_disclosure")
            if not isinstance(p282_disc, dict) or not is_finite_num(p282_disc.get("g_A_p282")):
                p1.append("C25:missing_p282_classical_gA_disclosure")
            else:
                g_cl = float(p282_disc["g_A_p282"])
                tau_cl, ae_cl = _beta_obs(g_cl)
                scalars["C25_p282_classical_tau_n_s"] = tau_cl
                scalars["C25_p282_classical_A_e"] = ae_cl
                if abs(g_cl - G_A_P282_CLASSICAL) > 1e-3 or ae_cl <= 0.0 or p282_disc.get("wrong_sign_disclosed") is not True:
                    p1.append(f"C25:p282_classical_gA_disclosure_incomplete(gA={g_cl},Ae={ae_cl:.4f})")

            g_a_ref = data.get("g_A_pdg_ref")
            if not is_finite_num(g_a_ref):
                p1.append("C25:invalid_gA_ref")
            else:
                tau_n, ae_wu = _beta_obs(float(g_a_ref))
                tau_err = abs(tau_n - TAU_N_PDG_S) / TAU_N_PDG_S
                scalars["C25_fermi_f_Q2"] = f2
                scalars["C25_tau_n_s"] = tau_n
                scalars["C25_tau_n_rel_err"] = tau_err
                scalars["C25_wu_A_e"] = ae_wu
                if tau_err >= 0.015 - EQ_EPS:
                    phys_fail.append(f"C25:tau_n_err({tau_err:.4f})")
                if not (-0.125 <= ae_wu <= -0.114):
                    phys_fail.append(f"C25:wu_A_e_out_of_range({ae_wu:.5f})")

    return _resolve_verdict("C25", p1, p2, phys_fail), scalars


# ---------------------------------------------------------------------------
# Master Evaluator (Strict P1 -> P2 -> P3 -> P4 Precedence; Zero Dead Zones)
# ---------------------------------------------------------------------------
def evaluate_m13_12(
    primary: Any,
    g6: Any,
    *,
    mode: str = "registered",
    summary: Any = None,
    receipt_errors: list[str] | None = None,
    summary_load_error: str | None = None,
    summary_checked: bool = False,
    archive_binding: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if mode not in ("registered", "calibration"):
        raise ValueError(f"Unsupported replay mode: {mode!r}")

    global_p1: list[str] = []
    if not isinstance(primary, dict):
        global_p1.append("primary:missing_or_not_dict")
    else:
        if primary.get("schema_version") != SCHEMA_VERSION:
            global_p1.append(f"primary:schema_version_mismatch({primary.get('schema_version')})")
        p_mode = primary.get("mode")
        if p_mode != mode:
            global_p1.append(f"primary:mode_mismatch({p_mode!r} vs {mode!r})")

    global_p2: list[str] = list(receipt_errors or [])
    if not isinstance(g6, dict):
        global_p2.append("g6:missing_or_not_dict")
    else:
        if g6.get("schema_version") != SCHEMA_VERSION:
            global_p2.append(f"g6:schema_version_mismatch({g6.get('schema_version')})")
        g_mode = g6.get("mode")
        if g_mode != mode:
            global_p2.append(f"g6:mode_mismatch({g_mode!r} vs {mode!r})")

    target_reports: dict[str, dict[str, Any]] = {}
    all_scalars: dict[str, Any] = {}

    if global_p1:
        for t in ALL_TARGETS:
            target_reports[t] = _resolve_verdict(t, list(global_p1), list(global_p2), [])
    else:
        g6_use = g6 if (isinstance(g6, dict) and g6.get("schema_version") == SCHEMA_VERSION and g6.get("mode") == mode) else None
        evaluators = {
            "7a": lambda: evaluate_7a(primary, g6_use, mode=mode),
            "7b": lambda: evaluate_7b(primary, g6_use, mode=mode),
            "22a": lambda: evaluate_22a(primary, g6_use, mode=mode),
            "22b": lambda: evaluate_22b(primary, mode=mode),
            "C12": lambda: evaluate_c12(primary),
            "C18": lambda: evaluate_c18(primary, mode=mode),
            "C24": lambda: evaluate_c24(primary, mode=mode),
            "C25": lambda: evaluate_c25(primary, mode=mode),
        }
        for t in ALL_TARGETS:
            rep, sc = evaluators[t]()
            if global_p2:
                rep = _resolve_verdict(
                    t,
                    list(rep["reasons"]["p1"]),
                    list(rep["reasons"]["p2"]) + list(global_p2),
                    list(rep["reasons"]["p4"]),
                )
            target_reports[t] = rep
            all_scalars.update(sc)

    base_res: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "mode": mode,
        "targets": target_reports,
        "scalars": all_scalars,
        "receipt_errors": list(receipt_errors or []),
        "summary_mismatches": [],
    }
    if archive_binding is not None:
        base_res["archive_binding"] = archive_binding

    summary_mismatches: list[str] = []
    if summary_checked:
        if summary_load_error is not None:
            summary_mismatches.append(summary_load_error)
        else:
            summary_mismatches.extend(verify_summary_payload(summary, base_res))

    if summary_mismatches:
        base_res["summary_mismatches"] = summary_mismatches
        for t in ALL_TARGETS:
            rep = target_reports[t]
            target_reports[t] = _resolve_verdict(
                t,
                list(rep["reasons"]["p1"]),
                list(rep["reasons"]["p2"]) + list(summary_mismatches),
                list(rep["reasons"]["p4"]),
            )
        base_res["targets"] = target_reports

    base_res["summary_match_ok"] = len(summary_mismatches) == 0 and len(receipt_errors or []) == 0
    return base_res


# ---------------------------------------------------------------------------
# Physics-Accurate Synthetic (Primary, G6) Fixture Generator (Pure NumPy)
# ---------------------------------------------------------------------------
SYNTH_ARCHIVE_COMMIT = "a" * 40
SYNTH_PIN = "b" * 40
SYNTH_LAUNCH_UTC = "2026-12-28T01:00:00Z"


def _make_receipt(prim_bytes: bytes, g6_bytes: bytes, solver_pin: str = SYNTH_PIN) -> dict[str, Any]:
    return {
        "archive_commit": SYNTH_ARCHIVE_COMMIT,
        "solver_pin": solver_pin,
        "files": {
            "m13_12_primary_raw.json": {
                "sha256": hashlib.sha256(prim_bytes).hexdigest(),
                "bytes": len(prim_bytes),
            },
            "m13_12_g6_raw.json": {
                "sha256": hashlib.sha256(g6_bytes).hexdigest(),
                "bytes": len(g6_bytes),
            },
        },
    }


def _make_panels(total_re: float, total_im: float = 0.0, n_panels: int = 16) -> tuple[list[float], list[float]]:
    base_re = total_re / n_panels
    base_im = total_im / n_panels
    re_list = [base_re + (1e-6 if i % 2 == 0 else -1e-6) for i in range(n_panels)]
    im_list = [base_im for _ in range(n_panels)]
    return re_list, im_list


def _make_wzw_run(
    total_re: float,
    total_im: float = 0.0,
    n_c: int = 3,
    grid_n: int = 128,
    box_l: float = 4.8,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    re_p, im_p = _make_panels(total_re, total_im)
    d: dict[str, Any] = {
        "complete": True,
        "incomplete": False,
        "nonfinite_at": None,
        "launch_utc": SYNTH_LAUNCH_UTC,
        "attempt_id": "00000000-0000-4000-8000-000000000001",
        "N_c": n_c,
        "grid_N": grid_n,
        "box_L": box_l,
        "h": box_l / grid_n,
        "Q_tau": 32,
        "Q_sigma": 32,
        "seam_split_ok": True,
        "panel_integrals_re": re_p,
        "panel_integrals_im": im_p,
    }
    if extra:
        d.update(extra)
    return d


def _quad_ads6_wilson(r_star: float, n_gl: int, pure_ads: bool = False, eps_exact: float | None = None) -> tuple[float, float]:
    nodes, weights = np.polynomial.legendre.leggauss(n_gl)
    if not pure_ads and (eps_exact is not None or (r_star - 1.0) < 0.05):
        eps = eps_exact if eps_exact is not None else (r_star - 1.0)
        rs = 1.0 + eps
        u_max = math.asinh(math.sqrt((R_UV - 1.0 - eps) / eps))
        edges = np.linspace(0.0, u_max, 17)
        r_sum = v_sum = 0.0
        for a, b in zip(edges[:-1], edges[1:]):
            u = 0.5 * (b - a) * nodes + 0.5 * (a + b)
            w = 0.5 * (b - a) * weights
            sh, ch = np.sinh(u), np.cosh(u)
            x = eps * (ch**2)
            r = 1.0 + x
            inv_sqrt_f = 1.0 / np.sqrt(-np.expm1(-5.0 * np.log1p(x)))
            q = np.sqrt((r + rs) * (r**2 + rs**2))
            fac = 2.0 * math.sqrt(eps) * ch / q
            r_sum += float(np.sum(w * 2.0 * (rs**2) / (r**2) * inv_sqrt_f * fac))
            s_rad = math.sqrt(eps) * sh * q
            v_sum += float(np.sum(w * 2.0 * inv_sqrt_f * (rs**4) * fac / (r**2 + s_rad)))
        th = 0.25 * math.pi * (nodes + 1.0)
        wth = 0.25 * math.pi * weights
        x_lo = eps * (np.sin(th) ** 2)
        v_sub = float(np.sum(wth * 4.0 * eps * np.sin(th) * np.cos(th) / np.sqrt(-np.expm1(-5.0 * np.log1p(x_lo)))))
        return r_sum, v_sum - v_sub

    s_max = math.sqrt(R_UV - r_star)
    edges = np.linspace(0.0, s_max, 17)
    r_sum = v_sum = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        s = 0.5 * (b - a) * nodes + 0.5 * (a + b)
        w = 0.5 * (b - a) * weights
        r = r_star + s * s
        inv_sqrt_f = np.ones_like(r) if pure_ads else (1.0 / np.sqrt(-np.expm1(-5.0 * np.log1p(r - 1.0))))
        q = np.sqrt((r + r_star) * (r**2 + r_star**2))
        fac = 2.0 / q
        r_sum += float(np.sum(w * 2.0 * (r_star**2) / (r**2) * inv_sqrt_f * fac))
        v_sum += float(np.sum(w * 2.0 * inv_sqrt_f * (r_star**4) * fac / (r**2 + s * q)))
    if not pure_ads:
        t_max = math.sqrt(r_star - 1.0)
        t = 0.5 * t_max * (nodes + 1.0)
        wt = 0.5 * t_max * weights
        v_sub = float(np.sum(wt * 4.0 * t / np.sqrt(-np.expm1(-5.0 * np.log1p(t * t)))))
        v_sum -= v_sub
    else:
        v_sum -= 2.0 * r_star
    return r_sum, v_sum


def _make_wilson_bracket(r_star: float, n_gl: int, pure_ads: bool = False, eps_exact: float | None = None) -> dict[str, float]:
    if eps_exact is not None and not pure_ads:
        R0, V0 = _quad_ads6_wilson(1.0 + eps_exact, n_gl, pure_ads=False, eps_exact=eps_exact)
        de = 1e-3 * eps_exact
        Rm, Vm = _quad_ads6_wilson(1.0 + eps_exact - de, n_gl, pure_ads=False, eps_exact=eps_exact - de)
        Rp, Vp = _quad_ads6_wilson(1.0 + eps_exact + de, n_gl, pure_ads=False, eps_exact=eps_exact + de)
        return {"r_star": 1.0 + eps_exact, "R_hat": R0, "V_reg": V0, "R_minus": Rm, "V_minus": Vm, "R_plus": Rp, "V_plus": Vp}
    R0, V0 = _quad_ads6_wilson(r_star, n_gl, pure_ads=pure_ads)
    dr = 1e-4 * r_star
    Rm, Vm = _quad_ads6_wilson(r_star - dr, n_gl, pure_ads=pure_ads)
    Rp, Vp = _quad_ads6_wilson(r_star + dr, n_gl, pure_ads=pure_ads)
    return {"r_star": r_star, "R_hat": R0, "V_reg": V0, "R_minus": Rm, "V_minus": Vm, "R_plus": Rp, "V_plus": Vp}


def _solve_pure_ads_rstar_for_R(target_R: float, n_gl: int = 32) -> float:
    lo, hi = 0.05, 9.5
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        R_mid, _ = _quad_ads6_wilson(mid, n_gl, pure_ads=True)
        if R_mid > target_R:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _make_bogomolnyi_profile(n_pts: int) -> dict[str, Any]:
    r_min, r_max = 1e-3, 12.0
    r = np.geomspace(r_min, r_max, n_pts)

    def _shoot(c1: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]:
        f = np.empty(n_pts, dtype=np.float64)
        a = np.empty(n_pts, dtype=np.float64)
        f[0] = c1 * r[0]
        a[0] = 0.25 * (r[0] ** 2)
        overshot = False
        for i in range(n_pts - 1):
            ri = r[i]
            h = r[i + 1] - ri
            fi, ai = f[i], a[i]

            def rhs(rv: float, fv: float, av: float) -> tuple[float, float]:
                return ((1.0 - av) * fv / rv, 0.5 * rv * (1.0 - fv * fv))

            k1f, k1a = rhs(ri, fi, ai)
            k2f, k2a = rhs(ri + 0.5 * h, fi + 0.5 * h * k1f, ai + 0.5 * h * k1a)
            k3f, k3a = rhs(ri + 0.5 * h, fi + 0.5 * h * k2f, ai + 0.5 * h * k2a)
            k4f, k4a = rhs(ri + h, fi + h * k3f, ai + h * k3a)
            fn = fi + (h / 6.0) * (k1f + 2.0 * k2f + 2.0 * k3f + k4f)
            an = ai + (h / 6.0) * (k1a + 2.0 * k2a + 2.0 * k3a + k4a)
            if fn > 1.0:
                overshot = True
                f[i + 1 :] = 1.0
                a[i + 1 :] = 1.0
                break
            if an > 1.0:
                f[i + 1 :] = fn
                a[i + 1 :] = 1.0
                break
            f[i + 1] = fn
            a[i + 1] = an
        fp = (1.0 - a) * f / r
        ap = 0.5 * r * (1.0 - f * f)
        return f, fp, a, ap, overshot

    lo, hi = 0.40, 1.00
    for _ in range(52):
        mid = 0.5 * (lo + hi)
        _, _, _, _, over = _shoot(mid)
        if over:
            hi = mid
        else:
            lo = mid
    f, fp, a, ap, _ = _shoot(0.5 * (lo + hi))
    return {"kappa_GL": 1.0, "r": r.tolist(), "f": f.tolist(), "fp": fp.tolist(), "a": a.tolist(), "ap": ap.tolist()}


def _make_fermi_grid(n_pts: int) -> tuple[list[float], list[float]]:
    x0 = DELTA_M_NP_MEV / M_E_MEV
    x = np.linspace(1.0, x0, n_pts, dtype=np.float64)
    p = np.sqrt(np.maximum(x * x - 1.0, 0.0))
    y = np.zeros_like(x)
    y[0] = 2.0 * math.pi * ALPHA_EM * ((x0 - 1.0) ** 2)
    mask = p > 1e-12
    eta = 2.0 * math.pi * ALPHA_EM / (p[mask] / x[mask])
    y[mask] = x[mask] * p[mask] * ((x0 - x[mask]) ** 2) * (eta / (-np.expm1(-eta)))
    return x.tolist(), y.tolist()


_CLEAN_PAIR_CACHE: tuple[dict[str, Any], dict[str, Any]] | None = None


def _make_clean_pair() -> tuple[dict[str, Any], dict[str, Any]]:
    global _CLEAN_PAIR_CACHE
    if _CLEAN_PAIR_CACHE is not None:
        return copy.deepcopy(_CLEAN_PAIR_CACHE[0]), copy.deepcopy(_CLEAN_PAIR_CACHE[1])

    pi = math.pi
    relax = {
        "R1_B1": {"B_target": 1, "B_tet": 0.9999, "E2": 8.0889, "E4": 3.1958, "E0": 0.43895, "Ew_vir": -6.2112, "E_tot": 14.5597, "virial_residual": (8.0889 - 3.1958 + 3 * 0.43895 - 6.2112) / 14.5597},
        "R2_B1": {"B_target": 1, "B_tet": 0.99995, "E2": 8.0889, "E4": 3.1958, "E0": 0.43895, "Ew_vir": -6.2111, "E_tot": 14.5597, "virial_residual": (8.0889 - 3.1958 + 3 * 0.43895 - 6.2111) / 14.5597},
        "R1_B2": {"B_target": 2, "B_tet": 1.9998, "E2": 15.6828, "E4": 5.9949, "E0": 0.9267, "Ew_vir": -12.4700, "E_tot": 27.8533, "virial_residual": (15.6828 - 5.9949 + 3 * 0.9267 - 12.4700) / 27.8533},
        "R2_B2": {"B_target": 2, "B_tet": 1.9999, "E2": 15.6829, "E4": 5.9949, "E0": 0.92675, "Ew_vir": -12.4699, "E_tot": 27.8534, "virial_residual": (15.6829 - 5.9949 + 3 * 0.92675 - 12.4699) / 27.8534},
    }

    runs_7a = {
        "7a_R1_rot_2pi": _make_wzw_run(3.0 * pi - 0.004, 1e-5, 3, 96, 4.8, {"min_one_plus_qrel0": 0.82}),
        "7a_R2_rot_2pi": _make_wzw_run(3.0 * pi - 0.0012, 5e-6, 3, 128, 4.8, {"min_one_plus_qrel0": 0.84}),
        "7a_R2Q2_rot_2pi": _make_wzw_run(3.0 * pi - 0.0008, 3e-6, 3, 128, 4.8, {"Q_tau": 48, "Q_sigma": 48, "min_one_plus_qrel0": 0.84}),
        "7a_R1_rot_4pi": _make_wzw_run(6.0 * pi - 0.006, 1e-5, 3, 96, 4.8, {"min_one_plus_qrel0": 0.81}),
        "7a_R2_rot_4pi": _make_wzw_run(6.0 * pi - 0.002, 5e-6, 3, 128, 4.8, {"min_one_plus_qrel0": 0.83}),
        "7a_R1_rot_2pi_B2": _make_wzw_run(6.0 * pi - 0.007, 1e-5, 3, 96, 4.8, {"min_one_plus_qrel0": 0.68}),
        "7a_R2_rot_2pi_B2": _make_wzw_run(6.0 * pi - 0.0025, 6e-6, 3, 128, 4.8, {"min_one_plus_qrel0": 0.70}),
        "7a_R2_rot_2pi_Nc2": _make_wzw_run(2.0 * pi - 0.0009, 4e-6, 2, 128, 4.8, {"min_one_plus_qrel0": 0.84}),
        "7a_R2_rot_2pi_B0": _make_wzw_run(1.2e-5, 1e-6, 3, 128, 4.8, {"min_one_plus_qrel0": 1.98}),
        "7a_R2_rot_2pi_rev": _make_wzw_run(-(3.0 * pi - 0.0012), -5e-6, 3, 128, 4.8, {"min_one_plus_qrel0": 0.84}),
        "7a_R2_rot_2pi_asym": _make_wzw_run(
            3.0 * pi - 0.0018, 6e-6, 3, 128, 4.8, {"min_one_plus_qrel0": 0.62, "spatial_iso_l2_mismatch": 0.19}
        ),
    }
    g6_7a = {
        "7a_G6_rot_2pi": _make_wzw_run(3.0 * pi - 0.0032, 4e-6, 3, 96, 4.8, {"spatial_order": 6, "collar_gamma_abs": 2.4e-13}),
        "7a_G6_rot_4pi": _make_wzw_run(6.0 * pi - 0.0051, 5e-6, 3, 96, 4.8, {"spatial_order": 6, "collar_gamma_abs": 3.1e-13}),
        "7a_G6_rot_2pi_B2": _make_wzw_run(6.0 * pi - 0.0062, 6e-6, 3, 96, 4.8, {"spatial_order": 6, "collar_gamma_abs": 4.2e-13}),
    }

    halo = {"d_sep": 1.60, "r_eff": 1.30}
    runs_7b = {
        "7b_R1_exch_1": _make_wzw_run(3.0 * pi - 0.0045, 1e-5, 3, 96, 6.4, halo),
        "7b_R2_exch_1": _make_wzw_run(3.0 * pi - 0.0014, 5e-6, 3, 128, 6.4, halo),
        "7b_R2Q2_exch_1": _make_wzw_run(3.0 * pi - 0.0009, 3e-6, 3, 128, 6.4, {**halo, "Q_tau": 48, "Q_sigma": 48}),
        "7b_R2_exch_2": _make_wzw_run(6.0 * pi - 0.0028, 6e-6, 3, 128, 6.4, halo),
        "7b_R2_backtrack": _make_wzw_run(2.1e-5, 1e-6, 3, 128, 6.4, halo),
        "7b_R2_exch_Nc2": _make_wzw_run(2.0 * pi - 0.0010, 4e-6, 2, 128, 6.4, halo),
        "7b_R2_exch_altfill": _make_wzw_run(9.0 * pi - 0.0019, 6e-6, 3, 128, 6.4, halo),
    }
    g6_7b = {
        "7b_G6_exch_1": _make_wzw_run(3.0 * pi - 0.0036, 4e-6, 3, 96, 6.4, {**halo, "spatial_order": 6, "annulus2_l1_leakage": 1.8e-12}),
        "7b_G6_backtrack": _make_wzw_run(1.5e-5, 1e-6, 3, 96, 6.4, {**halo, "spatial_order": 6, "annulus2_l1_leakage": 1.1e-12}),
    }

    ir_q1 = [_make_wilson_bracket(1.0 + e, 24, pure_ads=False, eps_exact=e) for e in IR_EPS_GRID]
    ir_q2 = [_make_wilson_bracket(1.0 + e, 48, pure_ads=False, eps_exact=e) for e in IR_EPS_GRID]
    coul_q1 = [_make_wilson_bracket(rs, 24, pure_ads=False) for rs in COUL_RSTAR_GRID]
    coul_q2 = [_make_wilson_bracket(rs, 48, pure_ads=False) for rs in COUL_RSTAR_GRID]
    pure_ads_rows = []
    for r_target in sorted([x["R_hat"] for x in coul_q2] + [x["R_hat"] for x in ir_q2]):
        rs_ads = _solve_pure_ads_rstar_for_R(r_target, n_gl=32)
        pure_ads_rows.append(_make_wilson_bracket(rs_ads, 48, pure_ads=True))

    g6b_cigar = []
    for row in coul_q2 + ir_q2:
        f_val = (row["V_plus"] - row["V_minus"]) / (row["R_plus"] - row["R_minus"])
        g6b_cigar.append({"R_hat": row["R_hat"], "V_reg": row["V_reg"] + 2e-8, "F_bvp": f_val + 1e-11, "F_area_fd_check": f_val + 2e-9})
    g6b_ads = []
    for row in pure_ads_rows:
        f_val = (row["V_plus"] - row["V_minus"]) / (row["R_plus"] - row["R_minus"])
        g6b_ads.append({"R_hat": row["R_hat"], "V_reg": row["V_reg"] + 2e-8, "F_bvp": f_val + 1e-11, "F_area_fd_check": f_val + 2e-9})

    flux_m1 = _make_bogomolnyi_profile(1000)
    flux_m2 = _make_bogomolnyi_profile(4000)

    mx1 = np.linspace(0.0, 1.0, 1001)
    mx2 = np.linspace(0.0, 1.0, 4001)
    my1 = (mx1**2) * (3.0 - 2.0 * mx1)
    my2 = (mx2**2) * (3.0 - 2.0 * mx2)
    my_mut_rho0 = (mx2**2) * (3.0 - 3.0 * mx2)
    fx1, fy1 = _make_fermi_grid(1001)
    fx2, fy2 = _make_fermi_grid(4001)

    prov = {
        "complete": True,
        "incomplete": False,
        "nonfinite_at": None,
        "launch_utc": SYNTH_LAUNCH_UTC,
        "attempt_id": "00000000-0000-4000-8000-000000000002",
    }

    primary = {
        "schema_version": SCHEMA_VERSION,
        "mode": "registered",
        "aborted_attempts": {},
        "supplemental_repeats": {},
        "self_checks": {
            "su3_trace_ident_err": 1.2e-16,
            "su4_trace_ident_err": 2.4e-16,
            "cuda_checked": True,
            "cuda_vs_py_err": 3.5e-15,
            "passed": True,
        },
        "lean_receipt": {
            "commit": PINNED_COMMIT,
            "lean_toolchain": "leanprover/lean4:v4.37.1",
            "zero_custom_axioms": True,
            "verified_theorems": [
                "Emergence.Pack2BaryonsSpinMesons.wzw_spin_statistics_signs",
                "Emergence.Pack2BaryonsSpinMesons.su3_gell_mann_okubo_exact",
                "Emergence.Pack4StrongWeakFlavor.anomaly_forces_fractional_quark_hypercharges",
                "Emergence.Pack4StrongWeakFlavor.wu_beta_asymmetry_negative_for_gt_one",
            ],
        },
        "part_a_7a": {"relaxations": relax, "runs": runs_7a},
        "part_a_7b": {"relaxations": {"R1_B1": relax["R1_B1"], "R2_B1": relax["R2_B1"]}, "runs": runs_7b},
        "part_b_22a": {
            **prov,
            "U_uv": R_UV,
            "ir_window_Q1": ir_q1,
            "ir_window_Q2": ir_q2,
            "coulomb_window_Q1": coul_q1,
            "coulomb_window_Q2": coul_q2,
            "pure_ads_control": pure_ads_rows,
        },
        "part_b_22b": {
            **prov,
            "m_V_anchor_GeV": M_RHO_MEV_ANCHOR / 1000.0,
            "g_dual": 2.25,
            "flux_profile_M1": flux_m1,
            "flux_profile_M2": flux_m2,
        },
        "part_c_12": {
            **prov,
            "Y_L": "-1/2",
            "Y_e": "1",
            "Y_Q": "1/6",
            "Y_u_c": "-2/3",
            "Y_d_c": "1/3",
            "exposing_mutations": {"drop_u1_cubed_loses_uniqueness": True, "shifted_Y_L": "-1/3"},
        },
        "part_c_18": {
            **prov,
            "sl_N1": 160,
            "sl_N2": 320,
            "m_pi_MeV": M_PI_ISO_MEV,
            "m_K_MeV": M_K_PDG_MEV,
            "m_rho_MeV": M_RHO_MEV_ANCHOR,
            "m_Kstar_MeV": M_KSTAR_PDG_MEV,
        },
        "part_c_24": {
            **prov,
            "michel_rho": 0.75,
            "michel_x_Q1": mx1.tolist(),
            "michel_y_Q1": my1.tolist(),
            "michel_x_Q2": mx2.tolist(),
            "michel_y_Q2": my2.tolist(),
            "mutation_rho0_y_Q2": my_mut_rho0.tolist(),
        },
        "part_c_25": {
            **prov,
            "g_A_pdg_ref": G_A_PDG,
            "mutation_g_A_zero": 0.0,
            "p282_classical_gA_disclosure": {"g_A_p282": G_A_P282_CLASSICAL, "wrong_sign_disclosed": True},
            "fermi_x_Q1": fx1,
            "fermi_y_Q1": fy1,
            "fermi_x_Q2": fx2,
            "fermi_y_Q2": fy2,
        },
    }

    g6 = {
        "schema_version": SCHEMA_VERSION,
        "mode": "registered",
        "aborted_attempts": {},
        "supplemental_repeats": {},
        "equation_to_code_audit": {
            "equation_to_code_fidelity": True,
            "uncorrected_bug_exposed": False,
            "cuda_checked": True,
            "cuda_vs_py_err": 4.1e-15,
            "g6b_beltrami_vs_fd_rel_err": 1.2e-6,
            "issues": [],
        },
        "g6a_7a_runs": g6_7a,
        "g6a_7b_runs": g6_7b,
        "g6b_s_gauge_bvp": {
            **prov,
            "equation_to_code_fidelity": True,
            "uncorrected_bug_exposed": False,
            "U_uv": R_UV,
            "matched_cigar_points": g6b_cigar,
            "matched_pure_ads_points": g6b_ads,
        },
    }

    _CLEAN_PAIR_CACHE = (copy.deepcopy(primary), copy.deepcopy(g6))
    return primary, g6


# ---------------------------------------------------------------------------
# Targeted Single-Fault Mutation & CLI Fixture Suite (56 Fixtures)
# ---------------------------------------------------------------------------
def run_fixtures() -> int:
    passed = 0
    total = 0

    def check(name: str, report: dict[str, Any], target: str, expected_prio: int, expected_verdict: str, extra_pred=None) -> None:
        nonlocal passed, total
        total += 1
        tr = report["targets"][target]
        ok = tr["priority"] == expected_prio and tr["verdict"] == expected_verdict and (extra_pred is None or bool(extra_pred(report)))
        status = "PASS" if ok else "FAIL"
        print(f"  [{status}] {name:50s} [{target:3s}] -> P{tr['priority']} {tr['verdict']}")
        if not ok:
            print(f"         expected=P{expected_prio} {expected_verdict!r} detail={tr}")
        else:
            passed += 1

    # 01. Clean full registered pair + matching summary + .json.gz CLI roundtrip -> all 8 targets P3
    p01, g01 = _make_clean_pair()
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        pb = strict_json_dumps(p01).encode("utf-8")
        gb = strict_json_dumps(g01).encode("utf-8")
        (tdp / "m13_12_primary_raw.json.gz").write_bytes(gzip.compress(pb))
        (tdp / "m13_12_g6_raw.json.gz").write_bytes(gzip.compress(gb))
        rcpt_p = tdp / "receipt.json"
        rcpt_p.write_text(strict_json_dumps(_make_receipt(pb, gb)), encoding="utf-8")
        sum_p = tdp / "summary.json"
        buf_w = io.StringIO()
        with redirect_stdout(buf_w):
            main(["--data-dir", str(tdp), "--receipt-json", str(rcpt_p), "--expected-pin", SYNTH_PIN, "--write-summary", str(sum_p), "--json"])
        buf_v = io.StringIO()
        with redirect_stdout(buf_v):
            main(["--data-dir", str(tdp), "--receipt-json", str(rcpt_p), "--expected-pin", SYNTH_PIN, "--summary-json", str(sum_p), "--json"])
        r01 = strict_json_loads(buf_v.getvalue())
    check(
        "01_clean_full_gz_cli_roundtrip_all_8_p3",
        r01, "7a", 3, VERDICT_P3_BENCH,
        lambda r: (
            r["summary_match_ok"]
            and all(r["targets"][t]["priority"] == 3 for t in ALL_TARGETS)
            and r["targets"]["C25"]["verdict"] == VERDICT_P3_COMPAT
            and r["scalars"]["C25_p282_classical_A_e"] > 0.0
        ),
    )

    # 02. 7a wrong fermion sign (+1 instead of -1, G6 agrees) -> 7a P4, 7b/22a stay P3
    p, g = _make_clean_pair()
    for k in ("7a_R1_rot_2pi", "7a_R2_rot_2pi", "7a_R2Q2_rot_2pi", "7a_R2_rot_2pi_asym"):
        p["part_a_7a"]["runs"][k]["panel_integrals_re"], p["part_a_7a"]["runs"][k]["panel_integrals_im"] = _make_panels(2.0 * math.pi, 1e-6)
    g["g6a_7a_runs"]["7a_G6_rot_2pi"]["panel_integrals_re"], g["g6a_7a_runs"]["7a_G6_rot_2pi"]["panel_integrals_im"] = _make_panels(2.0 * math.pi, 1e-6)
    p["part_a_7a"]["runs"]["7a_R2_rot_2pi_rev"]["panel_integrals_re"], p["part_a_7a"]["runs"]["7a_R2_rot_2pi_rev"]["panel_integrals_im"] = _make_panels(-2.0 * math.pi, -1e-6)
    check("02_7a_wrong_sign_bosonic_p4_isolated", evaluate_m13_12(p, g), "7a", 4, VERDICT_P4, lambda r: r["targets"]["7b"]["priority"] == 3)

    # 03. 7a tampered cached virial_residual inconsistent with raw E2/E4/E0/Ew_vir -> P1
    p, g = _make_clean_pair()
    p["part_a_7a"]["relaxations"]["R2_B1"]["virial_residual"] = 0.0
    check("03_7a_relax_virial_tamper_p1", evaluate_m13_12(p, g), "7a", 1, VERDICT_P1, lambda r: any("virial_tamper" in s for s in r["targets"]["7a"]["reasons"]["p1"]))

    # 04. 7a relaxation B_tet error > 1e-3 -> P1
    p, g = _make_clean_pair()
    p["part_a_7a"]["relaxations"]["R1_B2"]["B_tet"] = 1.997
    check("04_7a_relax_B_tet_fail_p1", evaluate_m13_12(p, g), "7a", 1, VERDICT_P1)

    # 05. 7a antipode clearance violation (<= 0.20) -> P1
    p, g = _make_clean_pair()
    p["part_a_7a"]["runs"]["7a_R2_rot_2pi"]["min_one_plus_qrel0"] = 0.20
    check("05_7a_antipode_lift_fail_p1", evaluate_m13_12(p, g), "7a", 1, VERDICT_P1)

    # 06. 7a seam_split_ok == False -> P1
    p, g = _make_clean_pair()
    p["part_a_7a"]["runs"]["7a_R2_rot_2pi"]["seam_split_ok"] = False
    check("06_7a_seam_split_false_p1", evaluate_m13_12(p, g), "7a", 1, VERDICT_P1)

    # 07. 7a imaginary leakage (> 1e-3) -> P1
    p, g = _make_clean_pair()
    p["part_a_7a"]["runs"]["7a_R2Q2_rot_2pi"]["panel_integrals_im"] = [0.002 / 16.0] * 16
    check("07_7a_imag_leakage_fail_p1", evaluate_m13_12(p, g), "7a", 1, VERDICT_P1)

    # 08. 7a 4pi double-cover control fails -> P1
    p, g = _make_clean_pair()
    p["part_a_7a"]["runs"]["7a_R2_rot_4pi"]["panel_integrals_re"], _ = _make_panels(5.0 * math.pi)
    check("08_7a_4pi_control_fail_p1", evaluate_m13_12(p, g), "7a", 1, VERDICT_P1)

    # 09. 7a B=2 deuteron bosonic control fails -> P1
    p, g = _make_clean_pair()
    p["part_a_7a"]["runs"]["7a_R2_rot_2pi_B2"]["panel_integrals_re"], _ = _make_panels(5.0 * math.pi)
    check("09_7a_b2_deuteron_control_fail_p1", evaluate_m13_12(p, g), "7a", 1, VERDICT_P1)

    # 10. 7a N_c=2 even-color control fails -> P1
    p, g = _make_clean_pair()
    p["part_a_7a"]["runs"]["7a_R2_rot_2pi_Nc2"]["panel_integrals_re"], _ = _make_panels(3.0 * math.pi)
    check("10_7a_nc2_control_fail_p1", evaluate_m13_12(p, g), "7a", 1, VERDICT_P1)

    # 11. 7a B=0 polar control nonzero -> P1
    p, g = _make_clean_pair()
    p["part_a_7a"]["runs"]["7a_R2_rot_2pi_B0"]["panel_integrals_re"], _ = _make_panels(0.005)
    check("11_7a_b0_polar_nonzero_p1", evaluate_m13_12(p, g), "7a", 1, VERDICT_P1)

    # 12. 7a reversal sign-flip fail -> P1
    p, g = _make_clean_pair()
    p["part_a_7a"]["runs"]["7a_R2_rot_2pi_rev"]["panel_integrals_re"], _ = _make_panels(3.0 * math.pi - 0.0012)
    check("12_7a_reversal_sign_flip_fail_p1", evaluate_m13_12(p, g), "7a", 1, VERDICT_P1)

    # 13. 7a fake isorotation (asymmetric spatial mismatch < 0.05) -> P1
    p, g = _make_clean_pair()
    p["part_a_7a"]["runs"]["7a_R2_rot_2pi_asym"]["spatial_iso_l2_mismatch"] = 0.01
    check("13_7a_fake_isorotation_asym_fail_p1", evaluate_m13_12(p, g), "7a", 1, VERDICT_P1)

    # 14. 7a R1->R2 convergence shift > 0.02 -> P1
    p, g = _make_clean_pair()
    p["part_a_7a"]["runs"]["7a_R1_rot_2pi"]["panel_integrals_re"], _ = _make_panels(3.0 * math.pi - 0.03)
    check("14_7a_conv_R1_R2_fail_p1", evaluate_m13_12(p, g), "7a", 1, VERDICT_P1)

    # 15. Primary self_checks null CUDA fallback rejected -> P1 on 7a & 7b
    p, g = _make_clean_pair()
    p["self_checks"]["cuda_checked"] = False
    p["self_checks"]["cuda_vs_py_err"] = None
    check("15_primary_null_cuda_fallback_rejected_p1", evaluate_m13_12(p, g), "7a", 1, VERDICT_P1, lambda r: r["targets"]["7b"]["priority"] == 1)

    # 16. 7a G6 outer SU(2) collar leakage >= 1e-6 -> P2
    p, g = _make_clean_pair()
    g["g6a_7a_runs"]["7a_G6_rot_2pi"]["collar_gamma_abs"] = 2e-6
    check("16_7a_g6_collar_leakage_p2", evaluate_m13_12(p, g), "7a", 2, VERDICT_P2)

    # 17. 7a G6 opposite side of R1 0.02 gate limit -> P2
    p, g = _make_clean_pair()
    p["part_a_7a"]["runs"]["7a_R1_rot_2pi"]["panel_integrals_re"], _ = _make_panels(3.0 * math.pi - 0.018)
    g["g6a_7a_runs"]["7a_G6_rot_2pi"]["panel_integrals_re"], _ = _make_panels(3.0 * math.pi - 0.022)
    check("17_7a_g6_opposite_side_limit_p2", evaluate_m13_12(p, g), "7a", 2, VERDICT_P2, lambda r: any("opposite_side_of_limit" in s for s in r["targets"]["7a"]["reasons"]["p2"]))

    # 18. G6 equation_to_code_audit null CUDA fallback rejected -> P2 on 7a & 7b
    p, g = _make_clean_pair()
    g["equation_to_code_audit"]["cuda_checked"] = False
    g["equation_to_code_audit"]["cuda_vs_py_err"] = None
    check("18_g6_null_cuda_fallback_rejected_p2", evaluate_m13_12(p, g), "7a", 2, VERDICT_P2, lambda r: r["targets"]["7b"]["priority"] == 2)

    # 19. Lean 4 receipt custom axiom failure -> P2 on 7a, 7b, C12, C18, C25
    p, g = _make_clean_pair()
    p["lean_receipt"]["zero_custom_axioms"] = False
    check("19_lean_custom_axiom_fail_p2", evaluate_m13_12(p, g), "7a", 2, VERDICT_P2, lambda r: r["targets"]["C12"]["priority"] == 2 and r["targets"]["C25"]["priority"] == 2)

    # 20. 7b wrong exchange sign (+1, G6 agrees) -> P4
    p, g = _make_clean_pair()
    for k in ("7b_R1_exch_1", "7b_R2_exch_1", "7b_R2Q2_exch_1"):
        p["part_a_7b"]["runs"][k]["panel_integrals_re"], _ = _make_panels(2.0 * math.pi)
    p["part_a_7b"]["runs"]["7b_R2_exch_altfill"]["panel_integrals_re"], _ = _make_panels(8.0 * math.pi)
    g["g6a_7b_runs"]["7b_G6_exch_1"]["panel_integrals_re"], _ = _make_panels(2.0 * math.pi)
    check("20_7b_wrong_exchange_sign_p4", evaluate_m13_12(p, g), "7b", 4, VERDICT_P4)

    # 21. 7b Annulus I p=2 stencil halo violation -> P1
    p, g = _make_clean_pair()
    p["part_a_7b"]["runs"]["7b_R1_exch_1"]["r_eff"] = 1.50
    check("21_7b_stencil_halo_violation_p1", evaluate_m13_12(p, g), "7b", 1, VERDICT_P1)

    # 22. 7b box margin violation -> P1
    p, g = _make_clean_pair()
    p["part_a_7b"]["runs"]["7b_R1_exch_1"]["r_eff"] = 1.34
    p["part_a_7b"]["runs"]["7b_R1_exch_1"]["box_L"] = 6.0  # L/2 - d - r_eff = 0.06 <= 2h
    p["part_a_7b"]["runs"]["7b_R1_exch_1"]["h"] = 6.0 / 96.0
    check("22_7b_box_margin_violation_p1", evaluate_m13_12(p, g), "7b", 1, VERDICT_P1)

    # 23. 7b contractible B=2 backtrack nonzero -> P1
    p, g = _make_clean_pair()
    p["part_a_7b"]["runs"]["7b_R2_backtrack"]["panel_integrals_re"], _ = _make_panels(0.25)
    check("23_7b_backtrack_control_fail_p1", evaluate_m13_12(p, g), "7b", 1, VERDICT_P1)

    # 24. 7b alternate-fill topological jump wrong -> P1
    p, g = _make_clean_pair()
    p["part_a_7b"]["runs"]["7b_R2_exch_altfill"]["panel_integrals_re"], _ = _make_panels(5.0 * math.pi)
    check("24_7b_altfill_topological_fail_p1", evaluate_m13_12(p, g), "7b", 1, VERDICT_P1)

    # 25. 7b G6 p=3 halo violation (passes p=2, fails p=3!) -> P2
    p, g = _make_clean_pair()
    g["g6a_7b_runs"]["7b_G6_exch_1"]["r_eff"] = 1.42  # 2(1.60-1.42)=0.36 <= 6h=0.40
    check("25_7b_g6_p3_halo_violation_p2", evaluate_m13_12(p, g), "7b", 2, VERDICT_P2)

    # 26. 7b G6 Annulus II L^1 leakage >= 1e-6 -> P2
    p, g = _make_clean_pair()
    g["g6a_7b_runs"]["7b_G6_exch_1"]["annulus2_l1_leakage"] = 5e-6
    check("26_7b_g6_annulus2_leakage_p2", evaluate_m13_12(p, g), "7b", 2, VERDICT_P2)

    # 27. 7b G6 opposite side of R1 0.02 gate limit -> P2
    p, g = _make_clean_pair()
    p["part_a_7b"]["runs"]["7b_R1_exch_1"]["panel_integrals_re"], _ = _make_panels(3.0 * math.pi - 0.018)
    g["g6a_7b_runs"]["7b_G6_exch_1"]["panel_integrals_re"], _ = _make_panels(3.0 * math.pi - 0.022)
    check("27_7b_g6_opposite_side_limit_p2", evaluate_m13_12(p, g), "7b", 2, VERDICT_P2, lambda r: any("opposite_side_of_limit" in s for s in r["targets"]["7b"]["reasons"]["p2"]))

    # 28. 22a Q1->Q2 quadrature convergence fail -> P1
    p, g = _make_clean_pair()
    row0 = p["part_b_22a"]["ir_window_Q1"][0]
    row0["V_plus"] = row0["V_minus"] + 1.003 * (row0["R_plus"] - row0["R_minus"])
    check("28_22a_q1_q2_conv_fail_p1", evaluate_m13_12(p, g), "22a", 1, VERDICT_P1)

    # 29. 22a pure-AdS control falsely confines -> P1
    p, g = _make_clean_pair()
    last_ads = p["part_b_22a"]["pure_ads_control"][-1]
    last_ads["V_plus"] = last_ads["V_minus"] + 0.50 * (last_ads["R_plus"] - last_ads["R_minus"])
    check("29_22a_pure_ads_false_confinement_p1", evaluate_m13_12(p, g), "22a", 1, VERDICT_P1)

    # 30. 22a clean non-confining IR force (Q1, Q2, G6B agree on F=0.40) -> P4
    p, g = _make_clean_pair()
    for tab in ("ir_window_Q1", "ir_window_Q2"):
        for row in p["part_b_22a"][tab]:
            row["V_plus"] = row["V_minus"] + 0.40 * (row["R_plus"] - row["R_minus"])
    for pt in g["g6b_s_gauge_bvp"]["matched_cigar_points"][3:]:
        pt["F_bvp"] = 0.40
        pt["F_area_fd_check"] = 0.40
    check("30_22a_ir_non_confining_p4", evaluate_m13_12(p, g), "22a", 4, VERDICT_P4)

    # 31. 22a G6B s-gauge BVP area mismatch > 1e-6 -> P2
    p, g = _make_clean_pair()
    g["g6b_s_gauge_bvp"]["matched_cigar_points"][-1]["V_reg"] += 1e-4
    check("31_22a_g6b_bvp_area_mismatch_p2", evaluate_m13_12(p, g), "22a", 2, VERDICT_P2)

    # 32. 22a G6B non-concave F_bvp -> P2
    p, g = _make_clean_pair()
    g["g6b_s_gauge_bvp"]["matched_cigar_points"][-1]["F_bvp"] = 1.50
    g["g6b_s_gauge_bvp"]["matched_cigar_points"][-1]["F_area_fd_check"] = 1.50
    check("32_22a_g6b_nonconcave_F_p2", evaluate_m13_12(p, g), "22a", 2, VERDICT_P2, lambda r: any("nonconcave" in s for s in r["targets"]["22a"]["reasons"]["p2"]))

    # 33. 22a G6B opposite-side on IR force limit -> P2
    p, g = _make_clean_pair()
    g["g6b_s_gauge_bvp"]["matched_cigar_points"][-1]["F_bvp"] += 5e-9
    g["g6b_s_gauge_bvp"]["matched_cigar_points"][-1]["F_area_fd_check"] += 5e-9
    check("33_22a_g6b_opposite_side_ir_F_p2", evaluate_m13_12(p, g), "22a", 2, VERDICT_P2, lambda r: any("opposite_side_ir_F" in s for s in r["targets"]["22a"]["reasons"]["p2"]))

    # 34. 22a G6B pure-AdS area mismatch -> P2
    p, g = _make_clean_pair()
    g["g6b_s_gauge_bvp"]["matched_pure_ads_points"][-1]["V_reg"] += 1e-4
    check("34_22a_g6b_pure_ads_mismatch_p2", evaluate_m13_12(p, g), "22a", 2, VERDICT_P2)

    # 35. 22b corrupted flux-tube profile violates Bogomol'nyi pi -> P1
    p, g = _make_clean_pair()
    p["part_b_22b"]["flux_profile_M2"]["fp"] = [1.5 * x for x in p["part_b_22b"]["flux_profile_M2"]["fp"]]
    check("35_22b_flux_tube_bogomolnyi_fail_p1", evaluate_m13_12(p, g), "22b", 1, VERDICT_P1)

    # 36. 22b out-of-range physical sigma -> P4
    p, g = _make_clean_pair()
    p["part_b_22b"]["g_dual"] = 5.0
    check("36_22b_sigma_out_of_range_p4", evaluate_m13_12(p, g), "22b", 4, VERDICT_P4)

    # 37. Part C Row 12 bad quark hypercharge -> P4
    p, g = _make_clean_pair()
    p["part_c_12"]["Y_u_c"] = "-1/2"
    check("37_partC_row12_anomaly_fail_p4", evaluate_m13_12(p, g), "C12", 4, VERDICT_P4)

    # 38. Part C Row 18 bad meson mass -> P4
    p, g = _make_clean_pair()
    p["part_c_18"]["m_K_MeV"] = 600.0
    check("38_partC_row18_gmo_fail_p4", evaluate_m13_12(p, g), "C18", 4, VERDICT_P4)

    # 39. Part C Row 24 wrong Michel rho -> P4 & bad non-VA mutation -> P1
    p, g = _make_clean_pair()
    p["part_c_24"]["michel_rho"] = 0.0
    r39a = evaluate_m13_12(p, g)
    p2, g2 = _make_clean_pair()
    p2["part_c_24"]["mutation_rho0_y_Q2"] = list(p2["part_c_24"]["michel_y_Q2"])
    r39b = evaluate_m13_12(p2, g2)
    check("39_partC_row24_rho_p4_and_mut_p1", r39a, "C24", 4, VERDICT_P4, lambda r: r39b["targets"]["C24"]["priority"] == 1)

    # 40. Part C Row 25 omitted honest P282 classical g_A disclosure -> P1
    p, g = _make_clean_pair()
    p["part_c_25"]["p282_classical_gA_disclosure"]["wrong_sign_disclosed"] = False
    check("40_partC_row25_missing_p282_disclosure_p1", evaluate_m13_12(p, g), "C25", 1, VERDICT_P1)

    # 41. Part C Row 25 zero Coulomb endpoint bug (y[0]=0 instead of 2*pi*alpha*(x0-1)^2) -> P1
    p, g = _make_clean_pair()
    p["part_c_25"]["fermi_y_Q2"][0] = 0.0
    check("41_partC_row25_coulomb_endpoint_bug_p1", evaluate_m13_12(p, g), "C25", 1, VERDICT_P1, lambda r: any("coulomb_endpoint_mismatch" in s for s in r["targets"]["C25"]["reasons"]["p1"]))

    # 42. Simultaneous P1 + P2 on 7a -> P1 strictly wins!
    p, g = _make_clean_pair()
    p["part_a_7a"]["runs"]["7a_R2_rot_2pi"]["min_one_plus_qrel0"] = 0.10
    g["equation_to_code_audit"]["uncorrected_bug_exposed"] = True
    check("42_p1_plus_p2_precedence_p1_wins", evaluate_m13_12(p, g, receipt_errors=["receipt_sha256_mismatch:test"]), "7a", 1, VERDICT_P1)

    # 43. Missing primary run sets affected target G1 & G2 BOTH False (never True when uncomputed!)
    p, g = _make_clean_pair()
    p["part_a_7a"]["runs"].pop("7a_R2_rot_2pi")
    check(
        "43_missing_primary_sets_G1_G2_false_p1",
        evaluate_m13_12(p, g), "7a", 1, VERDICT_P1,
        lambda r: (not r["targets"]["7a"]["gates"]["G1A_7a"]) and (not r["targets"]["7a"]["gates"]["G2A_7a"]) and (not r["targets"]["7a"]["physical_pass"]),
    )

    # 44. Valid evidenced hardware_interruption_recovery + strictly later supplemental_repeat stays P3
    p, g = _make_clean_pair()
    p["aborted_attempts"] = {
        "7a_R2_rot_2pi": [{
            "hardware_interruption_recovery": True,
            "reason": "GPU ECC reset before step 1",
            "launch_utc": "2026-12-28T00:50:00Z",
            "attempt_id": "00000000-0000-4000-8000-000000000099",
            "panel_integrals_re": [],
        }]
    }
    rep_later = copy.deepcopy(p["part_a_7a"]["runs"]["7a_R2_rot_2pi"])
    rep_later["launch_utc"] = "2026-12-28T02:00:00Z"
    p["supplemental_repeats"] = {"7a_R2_rot_2pi": [rep_later]}
    check("44_valid_hw_aborted_and_later_repeat_p3", evaluate_m13_12(p, g), "7a", 3, VERDICT_P3_BENCH)

    # 45. Primary & G6 aborted_attempts numerical demotion rejected (P1 primary, P2 G6)
    p1, g1 = _make_clean_pair()
    p1["aborted_attempts"] = {"7a_R2_rot_2pi": [{"complete": False, "nonfinite_at": 1, "panel_integrals_re": [1.0]}]}
    r45a = evaluate_m13_12(p1, g1)
    p2, g2 = _make_clean_pair()
    g2["aborted_attempts"] = {"7a_G6_rot_2pi": [{"hardware_interruption_recovery": True, "nonfinite_at": 2}]}
    r45b = evaluate_m13_12(p2, g2)
    check("45_aborted_attempts_numerical_demotion_p1_p2", r45a, "7a", 1, VERDICT_P1, lambda r: r45b["targets"]["7a"]["priority"] == 2)

    # 46. Earlier/equal supplemental_repeats launch_utc rejected (P1 primary, P2 G6)
    p1, g1 = _make_clean_pair()
    rep_early = copy.deepcopy(p1["part_a_7a"]["runs"]["7a_R2_rot_2pi"])
    rep_early["launch_utc"] = "2026-12-28T00:59:59Z"
    p1["supplemental_repeats"] = {"7a_R2_rot_2pi": [rep_early]}
    r46a = evaluate_m13_12(p1, g1)
    p2, g2 = _make_clean_pair()
    rep_eq = copy.deepcopy(g2["g6a_7a_runs"]["7a_G6_rot_2pi"])
    rep_eq["launch_utc"] = SYNTH_LAUNCH_UTC
    g2["supplemental_repeats"] = {"7a_G6_rot_2pi": [rep_eq]}
    r46b = evaluate_m13_12(p2, g2)
    check("46_supplemental_repeat_not_after_scored_p1_p2", r46a, "7a", 1, VERDICT_P1, lambda r: r46b["targets"]["7a"]["priority"] == 2)

    # 47. Missing/malformed launch_utc or attempt_id rejected (P1 primary, P2 G6)
    p1, g1 = _make_clean_pair()
    p1["part_a_7a"]["runs"]["7a_R2_rot_2pi"].pop("launch_utc")
    p1["part_a_7a"]["runs"]["7a_R2_rot_2pi"]["attempt_id"] = ""
    r47a = evaluate_m13_12(p1, g1)
    p2, g2 = _make_clean_pair()
    g2["g6a_7a_runs"]["7a_G6_rot_2pi"]["launch_utc"] = "bad-date"
    g2["g6a_7a_runs"]["7a_G6_rot_2pi"].pop("attempt_id")
    r47b = evaluate_m13_12(p2, g2)
    check("47_missing_launch_utc_or_attempt_id_p1_p2", r47a, "7a", 1, VERDICT_P1, lambda r: r47b["targets"]["7a"]["priority"] == 2)

    # 48. Scale-aware 1e-10 relative summary catches tiny scalar tampering + archive_binding mismatch -> P2
    p, g = _make_clean_pair()
    base48 = evaluate_m13_12(p, g, archive_binding={"solver_pin": SYNTH_PIN, "files_sha256": {"a": "0" * 64}})
    tamp_tiny = copy.deepcopy(base48)
    tamp_tiny["scalars"]["22a_ir_F_err_eps2"] *= 1.001  # tiny 1e-12 scalar perturbed by 1e-15!
    r48a = evaluate_m13_12(p, g, summary=tamp_tiny, summary_checked=True, archive_binding=base48["archive_binding"])
    tamp_bind = copy.deepcopy(base48)
    tamp_bind["archive_binding"]["solver_pin"] = "c" * 40
    r48b = evaluate_m13_12(p, g, summary=tamp_bind, summary_checked=True, archive_binding=base48["archive_binding"])
    check(
        "48_scale_aware_summary_tiny_and_binding_p2",
        r48a, "22a", 2, VERDICT_P2,
        lambda r: (
            any("summary_scalar_value:scalars.22a_ir_F_err_eps2" in s for s in r["summary_mismatches"])
            and "summary_archive_binding_mismatch" in r48b["summary_mismatches"]
        ),
    )

    # 49. CLI omitting --receipt-json, --expected-pin, and --summary-json (without --write-summary) -> P2
    p, g = _make_clean_pair()
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        (tdp / "m13_12_primary_raw.json").write_text(strict_json_dumps(p), encoding="utf-8")
        (tdp / "m13_12_g6_raw.json").write_text(strict_json_dumps(g), encoding="utf-8")
        buf = io.StringIO()
        with redirect_stdout(buf):
            main(["--data-dir", str(tdp), "--json"])
        r49 = strict_json_loads(buf.getvalue())
    check(
        "49_cli_omitted_receipt_pin_and_summary_p2",
        r49, "7a", 2, VERDICT_P2,
        lambda r: (
            "receipt_json_not_provided" in r["receipt_errors"]
            and "expected_pin_not_provided_or_invalid" in r["receipt_errors"]
            and "summary_json_not_provided" in r["summary_mismatches"]
        ),
    )

    # 50. Single-read --primary-json AND --g6-json substitution bypass caught -> P2
    p, g = _make_clean_pair()
    p_forged = copy.deepcopy(p)
    p_forged["part_a_7a"]["runs"]["7a_R2_rot_2pi"]["min_one_plus_qrel0"] = 0.77
    g_forged = copy.deepcopy(g)
    g_forged["g6a_7a_runs"]["7a_G6_rot_2pi"]["collar_gamma_abs"] = 1e-12
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        pb = strict_json_dumps(p).encode("utf-8")
        gb = strict_json_dumps(g).encode("utf-8")
        (tdp / "m13_12_primary_raw.json").write_bytes(pb)
        (tdp / "m13_12_g6_raw.json").write_bytes(gb)
        forged_p = tdp / "forged_primary.json"
        forged_g = tdp / "forged_g6.json"
        forged_p.write_text(strict_json_dumps(p_forged), encoding="utf-8")
        forged_g.write_text(strict_json_dumps(g_forged), encoding="utf-8")
        rcpt_p = tdp / "receipt.json"
        rcpt_p.write_text(strict_json_dumps(_make_receipt(pb, gb)), encoding="utf-8")
        sum_p = tdp / "summary.json"
        with redirect_stdout(io.StringIO()):
            main(["--data-dir", str(tdp), "--receipt-json", str(rcpt_p), "--expected-pin", SYNTH_PIN, "--write-summary", str(sum_p), "--json"])
        buf_p = io.StringIO()
        with redirect_stdout(buf_p):
            main(["--data-dir", str(tdp), "--primary-json", str(forged_p), "--receipt-json", str(rcpt_p), "--expected-pin", SYNTH_PIN, "--summary-json", str(sum_p), "--json"])
        r50p = strict_json_loads(buf_p.getvalue())
        buf_g = io.StringIO()
        with redirect_stdout(buf_g):
            main(["--data-dir", str(tdp), "--g6-json", str(forged_g), "--receipt-json", str(rcpt_p), "--expected-pin", SYNTH_PIN, "--summary-json", str(sum_p), "--json"])
        r50g = strict_json_loads(buf_g.getvalue())
    check(
        "50_primary_and_g6_substitution_bypass_caught_p2",
        r50p, "7a", 2, VERDICT_P2,
        lambda r: (
            "receipt_sha256_mismatch:m13_12_primary_raw.json" in r["receipt_errors"]
            and "receipt_sha256_mismatch:m13_12_g6_raw.json" in r50g["receipt_errors"]
        ),
    )

    # 51. Wrong --expected-pin against valid 40-hex receipt -> P2
    p, g = _make_clean_pair()
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        pb = strict_json_dumps(p).encode("utf-8")
        gb = strict_json_dumps(g).encode("utf-8")
        (tdp / "m13_12_primary_raw.json").write_bytes(pb)
        (tdp / "m13_12_g6_raw.json").write_bytes(gb)
        rcpt_p = tdp / "receipt.json"
        rcpt_p.write_text(strict_json_dumps(_make_receipt(pb, gb)), encoding="utf-8")
        buf = io.StringIO()
        with redirect_stdout(buf):
            main(["--data-dir", str(tdp), "--receipt-json", str(rcpt_p), "--expected-pin", "f" * 40, "--write-summary", str(tdp / "s.json"), "--json"])
        r51 = strict_json_loads(buf.getvalue())
    check("51_wrong_expected_pin_fails_p2", r51, "7a", 2, VERDICT_P2, lambda r: any("receipt_solver_pin_mismatch" in s for s in r["receipt_errors"]))

    # 52. Huge integer 10**310 in receipt bytes & summary priority -> clean P2 (NO OverflowError!)
    p, g = _make_clean_pair()
    pb = strict_json_dumps(p).encode("utf-8")
    gb = strict_json_dumps(g).encode("utf-8")
    huge_rcpt = _make_receipt(pb, gb)
    huge_rcpt["files"]["m13_12_primary_raw.json"]["bytes"] = 10**310
    with tempfile.TemporaryDirectory() as td:
        _, r_errs_52 = verify_receipt(
            Path(td), huge_rcpt,
            loaded_bytes={"m13_12_primary_raw.json": pb, "m13_12_g6_raw.json": gb},
            expected_pin=SYNTH_PIN,
        )
    huge_sum = copy.deepcopy(evaluate_m13_12(p, g))
    huge_sum["targets"]["7a"]["priority"] = 10**310
    r52 = evaluate_m13_12(p, g, summary=huge_sum, receipt_errors=r_errs_52, summary_checked=True)
    check(
        "52_overflow_huge_int_10_310_no_crash_p2",
        r52, "7a", 2, VERDICT_P2,
        lambda r: (
            "receipt_bytes_mismatch:m13_12_primary_raw.json" in r["receipt_errors"]
            and any("summary_priority_mismatch:7a" in s for s in r["summary_mismatches"])
        ),
    )

    # 53. Damaged DEFLATE stream (zlib.error) handled cleanly without traceback -> P1!
    p, g = _make_clean_pair()
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        gz_good = gzip.compress(b'{"hello": "world", "padding": "' + b"a" * 200 + b'"}')
        gz_corrupt = gz_good[:12] + bytes([b ^ 0xFF for b in gz_good[12:30]]) + gz_good[30:]
        (tdp / "m13_12_primary_raw.json.gz").write_bytes(gz_corrupt)
        (tdp / "m13_12_g6_raw.json").write_text(strict_json_dumps(g), encoding="utf-8")
        buf = io.StringIO()
        with redirect_stdout(buf):
            main(["--data-dir", str(tdp), "--json"])
        r53 = strict_json_loads(buf.getvalue())
    check("53_damaged_deflate_zlib_error_no_crash_p1", r53, "7a", 1, VERDICT_P1, lambda r: any("primary:missing_or_not_dict" in s for s in r["targets"]["7a"]["reasons"]["p1"]))

    # 54. Duplicate JSON keys, malformed '{', RFC-8259 NaN/Inf, & calibration-in-registered rejection -> P1
    nan_rej = inf_rej = dup_rej = False
    for bad_s, flag_name in (('{"x": NaN}', "nan"), ('{"x": Infinity}', "inf"), ('{"a": 1, "a": 2}', "dup")):
        try:
            strict_json_loads(bad_s)
        except ValueError as exc:
            if flag_name == "nan":
                nan_rej = True
            elif flag_name == "inf":
                inf_rej = True
            elif flag_name == "dup":
                dup_rej = "duplicate_json_key:a" in str(exc)
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        (tdp / "m13_12_primary_raw.json").write_text("{", encoding="utf-8")
        (tdp / "m13_12_g6_raw.json").write_text('{"mode": "registered", "mode": "calibration"}', encoding="utf-8")
        (tdp / "bad_rcpt.json").write_text("{", encoding="utf-8")
        (tdp / "bad_sum.json").write_text("null", encoding="utf-8")
        buf = io.StringIO()
        with redirect_stdout(buf):
            main([
                "--data-dir", str(tdp),
                "--receipt-json", str(tdp / "bad_rcpt.json"),
                "--expected-pin", SYNTH_PIN,
                "--summary-json", str(tdp / "bad_sum.json"),
                "--json",
            ])
        r54 = strict_json_loads(buf.getvalue())
    p_cal, g_cal = _make_clean_pair()
    p_cal["mode"] = "calibration"
    r54_cal = evaluate_m13_12(p_cal, g_cal, mode="registered")
    check(
        "54_dupkey_malformed_nan_inf_and_cal_reject_p1",
        r54, "7a", 1, VERDICT_P1,
        lambda r: nan_rej and inf_rej and dup_rej and r54_cal["targets"]["7a"]["priority"] == 1,
    )

    # 55. Wrong registered Q_tau/Q_sigma on 7a_R2Q2_rot_2pi -> P1
    p, g = _make_clean_pair()
    p["part_a_7a"]["runs"]["7a_R2Q2_rot_2pi"]["Q_tau"] = 32
    check("55_7a_R2Q2_wrong_disk_quadrature_p1", evaluate_m13_12(p, g), "7a", 1, VERDICT_P1)

    # 56. Missing required fields (no silent defaults!) in C18 & 22b -> P1
    p, g = _make_clean_pair()
    p["part_c_18"].pop("m_K_MeV")
    p["part_b_22b"].pop("g_dual")
    check("56_missing_required_fields_no_silent_defaults_p1", evaluate_m13_12(p, g), "C18", 1, VERDICT_P1, lambda r: r["targets"]["22b"]["priority"] == 1)

    print(f"\nM13.12 TARGETED FIXTURE SUITE: {passed}/{total} PASS")
    return 0 if passed == total else 1


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Hardened standalone raw-data replay verifier for OpenWave M13.12 (Rows 7, 22, 12, 18, 24, 25)."
    )
    ap.add_argument("--run-fixtures", "--self-test", "--test-fixtures", dest="run_fixtures", action="store_true", help="Run targeted mutation & CLI fixtures")
    ap.add_argument("--data-dir", type=Path, help="Archive directory containing m13_12_primary_raw.json[.gz] and m13_12_g6_raw.json[.gz]")
    ap.add_argument("--primary-json", type=Path, help="Explicit path to m13_12_primary_raw.json[.gz] (bound directly to receipt slot)")
    ap.add_argument("--g6-json", type=Path, help="Explicit path to m13_12_g6_raw.json[.gz] (bound directly to receipt slot)")
    ap.add_argument("--receipt-json", type=Path, help="Required SHA-256 receipt JSON verifying decompressed bytes, archive_commit & solver_pin")
    ap.add_argument("--expected-pin", type=str, help="Required 40-hex solver_pin SHA anchored to openwave-m13-12-pin")
    ap.add_argument("--summary-json", type=Path, help="Summary JSON to cross-check against recomputed verdicts, priorities, gates, reasons, binding & scalars")
    ap.add_argument("--write-summary", type=Path, help="Write recomputed summary JSON to this path")
    ap.add_argument("--mode", choices=("registered", "calibration"), default="registered", help="Spec mode: registered (default) or calibration")
    ap.add_argument("--json", action="store_true", help="Emit full replay report as strict RFC-8259 JSON")
    args = ap.parse_args(argv)

    if args.run_fixtures:
        return run_fixtures()

    if args.data_dir is None and (args.primary_json is None or args.g6_json is None):
        ap.error("Provide --data-dir <dir> (or both --primary-json and --g6-json), or --run-fixtures.")

    prim_path = args.primary_json if args.primary_json is not None else (args.data_dir / "m13_12_primary_raw.json")
    g6_path = args.g6_json if args.g6_json is not None else (args.data_dir / "m13_12_g6_raw.json")
    ddir = args.data_dir if args.data_dir is not None else prim_path.parent

    # Single-read: parse once and bind the exact parsed decompressed bytes to receipt & summary
    prim, prim_bytes, _ = safe_load_json_with_bytes(prim_path)
    g6, g6_bytes, _ = safe_load_json_with_bytes(g6_path)
    loaded_bytes = {
        "m13_12_primary_raw.json": prim_bytes,
        "m13_12_g6_raw.json": g6_bytes,
    }

    receipt_errs: list[str] = []
    if args.receipt_json is not None:
        rec_obj, _, rec_err = safe_load_json_with_bytes(args.receipt_json)
        if rec_err is not None:
            receipt_errs.append(f"receipt_load_failed:{rec_err}")
            if not (isinstance(args.expected_pin, str) and HEX40_RE.match(args.expected_pin)):
                receipt_errs.append("expected_pin_not_provided_or_invalid")
        else:
            _, r_errs = verify_receipt(
                ddir, rec_obj,
                loaded_bytes=loaded_bytes,
                expected_pin=args.expected_pin,
            )
            receipt_errs.extend(r_errs)
    else:
        receipt_errs.append("receipt_json_not_provided")
        if not (isinstance(args.expected_pin, str) and HEX40_RE.match(args.expected_pin)):
            receipt_errs.append("expected_pin_not_provided_or_invalid")

    archive_binding = {
        "solver_pin": args.expected_pin if (isinstance(args.expected_pin, str) and HEX40_RE.match(args.expected_pin)) else None,
        "files_sha256": {
            "m13_12_primary_raw.json": hashlib.sha256(prim_bytes).hexdigest() if prim_bytes is not None else None,
            "m13_12_g6_raw.json": hashlib.sha256(g6_bytes).hexdigest() if g6_bytes is not None else None,
        },
    }

    summary = None
    summary_load_err = None
    summary_checked = False
    if args.summary_json is not None:
        summary, _, summary_load_err = safe_load_json_with_bytes(args.summary_json)
        summary_checked = True
    elif args.write_summary is None:
        summary_load_err = "summary_json_not_provided"
        summary_checked = True
    else:
        print("Notice: --summary-json omitted while generating summary via --write-summary.", file=sys.stderr)

    report = evaluate_m13_12(
        prim, g6,
        mode=args.mode,
        summary=summary,
        receipt_errors=receipt_errs,
        summary_load_error=summary_load_err,
        summary_checked=summary_checked,
        archive_binding=archive_binding,
    )

    if args.write_summary is not None:
        args.write_summary.parent.mkdir(parents=True, exist_ok=True)
        args.write_summary.write_text(strict_json_dumps(report) + "\n", encoding="utf-8")

    if args.json:
        print(strict_json_dumps(report))
    else:
        for t in ALL_TARGETS:
            tr = report["targets"][t]
            print(f"  {t:4s}: [P{tr['priority']}] {tr['verdict']} | gates={tr['gates']}")
            for rk in ("p1", "p2", "p4"):
                if tr["reasons"][rk]:
                    print(f"        {rk.upper()}: {tr['reasons'][rk]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
