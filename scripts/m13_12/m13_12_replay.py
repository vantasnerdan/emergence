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

Key properties (v2 — incorporating entry_1403, entry_1407, entry_1412, entry_1413):
  - Two-file single-read archive binding (m13_12_primary_raw.json[.gz] &
    m13_12_g6_raw.json[.gz]): selected files are read once as raw decompressed
    bytes and hashed directly against receipt slots, eliminating --primary-json
    / --g6-json substitution bypass.
  - Externally anchored solver pin: receipt separates 40-hex archive_commit and
    40-hex solver_pin; CLI requires --expected-pin <40-hex> anchored to
    annotated tag openwave-m13-12-pin-v2, mandatory --receipt-json, and
    mandatory --summary-json (omitting without --write-summary -> P2).
  - Scale-aware summary verification (1e-10 relative, <= 1e-30 at zero; exact
    strings for rational charges; no loose absolute floor), full mode /
    archive_binding (including archive_commit) / per-target flags & gates check,
    and strict per-row failure scoping (a 7b-only summary mismatch or G6 defect
    never demotes unrelated targets).
  - Numeric safety: zero ZeroDivisionError, OverflowError, or NaN in
    strict_json_dumps (guarded grid_N, Neumaier overflow check, Im(Gamma)
    guard before cmath.exp, zero-ordinate/constant-abscissa guards on C24/C25).
  - Exact relaxation (B_target, grid_N, positive energies, virial recomputation,
    B_tet_tapered, solitons_npz_sha256 cross-binding), exact panel counts
    (16/16/7/8), raw panel-0 collar recomputation, per-zone quadrature counts,
    spatial_order, G6 N_c binding, live Lean 4 axiom set verification, strict
    UUID attempt_id, metadata-only recovery allowlist on aborted_attempts,
    strict G6B s0-recomputed Beltrami force & finite-U parity, distinct M1/M2
    22b BVP mesh checks, algebraic C12 mutation witnesses, dual-mode C18 SL
    convergence, and exact C24/C25 abscissa & pointwise integrand binding.
  - 100% synthetic/disjoint --run-fixtures (68 targeted fixtures): NEVER
    evaluates real held-out registered U=10 / M=1500/3000 / SL=200/400 /
    Q=1501/3001 subproblems during fixture testing.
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
from contextlib import contextmanager, redirect_stdout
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
from typing import Any, Iterator
import zlib

import numpy as np

# ---------------------------------------------------------------------------
# Frozen P282 & M13.12 Specification Constants
# ---------------------------------------------------------------------------
SCHEMA_VERSION = "m13_12_v1"
PINNED_COMMIT = "5f409928a37a2bb99b100a798d293ae198895e66"
REQUIRED_ARCHIVE_FILES = ("m13_12_primary_raw.json", "m13_12_g6_raw.json")
LEAN_TOOLCHAIN_EXPECTED = "leanprover/lean4:v4.37.1"
STANDARD_LEAN_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}

HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$", re.IGNORECASE)
ISO8601_UTC_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|\+00:00)$")

# Strict metadata-only recovery allowlist for aborted_attempts entries
ALLOWED_ABORTED_KEYS = {
    "hardware_interruption_recovery",
    "hardware_interruption_evidence",
    "reason",
    "launch_utc",
    "attempt_id",
    "aborted_utc",
    "host",
    "gpu",
    "complete",
    "incomplete",
    "nonfinite_at",
    "panel_integrals_re",
    "panel_integrals_im",
    "series",
}

# P282 r_UV / r_0 = 10 constants
R_UV_REGISTERED = 10.0
S_HALF_P282 = 0.4 * math.asinh(math.sqrt(R_UV_REGISTERED**5 - 1.0))  # 2.579842965214274
F_PI_MEV = 92.4
M_PI_MEV_ANCHOR = 139.57
M_RHO_MEV_ANCHOR = 775.26
G_DUAL_ANCHOR = 2.25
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

# Frozen Spec Tables: registered (CLI default), calibration, and private disjoint toy fixture spec
IR_EPS_GRID = (1e-3, 1e-4, 1e-5)

REGISTERED_SPEC: dict[str, Any] = {
    "N_R1": 96,
    "N_R2": 128,
    "L_7a": 4.8,
    "L_7b": 6.4,
    "d_7b": 1.60,
    "r_eff_max": 1.35,
    "Q1_disk": 32,
    "Q2_disk": 48,
    "prim_spatial_order": 4,
    "Q_g6": 32,
    "Q_g6_collar_t": 16,
    "Q_g6_collar_s": 8,
    "Q_g6_ann2_t": 8,
    "Q_g6_ann2_s": 5,
    "U_uv": 10.0,
    "Q_wilson": (32, 64),
    "coul_rstar": (2.0, 2.2, 2.4),
    "M_flux": (1500, 3000),
    "bvp_solve_specs": ((300, 1e-9), (600, 1e-11)),
    "sl_N": (200, 400),
    "Q_weak": (1501, 3001),
}

CALIBRATION_SPEC: dict[str, Any] = {
    "N_R1": 64,
    "N_R2": 80,
    "L_7a": 4.8,
    "L_7b": 6.8,
    "d_7b": 1.80,
    "r_eff_max": 1.35,
    "Q1_disk": 24,
    "Q2_disk": 32,
    "prim_spatial_order": 6,
    "Q_g6": 24,
    "Q_g6_collar_t": 12,
    "Q_g6_collar_s": 6,
    "Q_g6_ann2_t": 6,
    "Q_g6_ann2_s": 4,
    "U_uv": 8.0,
    "Q_wilson": (24, 48),
    "coul_rstar": (2.1, 2.3, 2.5),
    "M_flux": (500, 2000),
    "bvp_solve_specs": ((200, 1e-8), (400, 1e-10)),
    "sl_N": (120, 240),
    "Q_weak": (501, 2001),
}

# Disjoint toy spec used ONLY inside --run-fixtures (NEVER reachable via CLI!)
_FIXTURE_TOY_SPEC: dict[str, Any] = {
    "N_R1": 96,
    "N_R2": 128,
    "L_7a": 4.8,
    "L_7b": 6.4,
    "d_7b": 1.60,
    "r_eff_max": 1.35,
    "Q1_disk": 32,
    "Q2_disk": 48,
    "prim_spatial_order": 4,
    "Q_g6": 32,
    "Q_g6_collar_t": 16,
    "Q_g6_collar_s": 8,
    "Q_g6_ann2_t": 8,
    "Q_g6_ann2_s": 5,
    "U_uv": 7.0,
    "Q_wilson": (12, 20),
    "coul_rstar": (1.75, 1.85, 1.95),
    "M_flux": (120, 240),
    "bvp_solve_specs": ((120, 1e-7), (240, 1e-9)),
    "sl_N": (140, 280),
    "Q_weak": (401, 801),
}

_ACTIVE_SPEC_OVERRIDE: dict[str, Any] | None = None


@contextmanager
def _fixture_toy_spec_ctx() -> Iterator[None]:
    """Private context manager confining disjoint toy parameters strictly to --run-fixtures."""
    global _ACTIVE_SPEC_OVERRIDE
    prev = _ACTIVE_SPEC_OVERRIDE
    _ACTIVE_SPEC_OVERRIDE = _FIXTURE_TOY_SPEC
    try:
        yield
    finally:
        _ACTIVE_SPEC_OVERRIDE = prev


def _get_spec(mode: str) -> dict[str, Any]:
    if _ACTIVE_SPEC_OVERRIDE is not None and mode == "registered":
        return _ACTIVE_SPEC_OVERRIDE
    return CALIBRATION_SPEC if mode == "calibration" else REGISTERED_SPEC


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
G6_TARGETS = {"7a", "7b", "22a"}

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
    arr = np.asarray(v, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        return None
    return arr


def _neumaier_sum_safe(arr: np.ndarray) -> float | None:
    """Overflow-safe compensated Neumaier summation returning None on any inf/nan."""
    s = 0.0
    c = 0.0
    for x in arr.flat:
        xf = float(x)
        if not math.isfinite(xf):
            return None
        t = s + xf
        if not math.isfinite(t):
            return None
        if abs(s) >= abs(xf):
            c += (s - t) + xf
        else:
            c += (xf - t) + s
        if not math.isfinite(c):
            return None
        s = t
    tot = s + c
    return tot if math.isfinite(tot) else None


def _trapezoid_safe(y: np.ndarray, x: np.ndarray) -> float | None:
    fn = getattr(np, "trapezoid", None)
    val = float(fn(y, x)) if fn is not None else float(np.trapz(y, x))
    return val if math.isfinite(val) else None


def _safe_phase_err(gamma: complex, target: complex) -> float | None:
    if not (math.isfinite(gamma.real) and math.isfinite(gamma.imag)):
        return None
    if abs(gamma.imag) > 50.0 or abs(gamma.real) > 1e12:
        return None
    val = abs(cmath.exp(1j * gamma) - target)
    return val if math.isfinite(val) else None


def _safe_phase_diff(g1: complex, g2: complex) -> float | None:
    if not all(math.isfinite(x) for x in (g1.real, g1.imag, g2.real, g2.imag)):
        return None
    if abs(g1.imag) > 50.0 or abs(g2.imag) > 50.0 or abs(g1.real) > 1e12 or abs(g2.real) > 1e12:
        return None
    val = abs(cmath.exp(1j * g1) - cmath.exp(1j * g2))
    return val if math.isfinite(val) else None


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
    if not isinstance(aid, str) or not UUID_RE.match(aid):
        errs.append(f"{label}:invalid_or_missing_uuid_attempt_id")
    return l_dt, errs


def audit_attempt_provenance(
    payload: dict[str, Any],
    scored_dts: dict[str, datetime | None],
    watched_labels: set[str],
    *,
    prefix: str,
) -> list[str]:
    """
    Enforce § 2 unconditional first-attempt retention, strict metadata-only
    recovery allowlist on aborted_attempts, and strict chronological repeats.
    """
    errs: list[str] = []

    aborted = payload.get("aborted_attempts")
    if not isinstance(aborted, dict):
        errs.append(f"{prefix}:aborted_attempts_missing_or_not_dict")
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
                extra_keys = sorted(set(ent.keys()) - ALLOWED_ABORTED_KEYS)
                if extra_keys:
                    errs.append(f"{prefix}:aborted_attempts_disallowed_payload_keys:{label}[{idx}]({extra_keys})")
                if ent.get("hardware_interruption_recovery") is not True:
                    errs.append(f"{prefix}:aborted_attempts_missing_hw_recovery_flag:{label}[{idx}]")
                if ent.get("complete") is not False:
                    errs.append(f"{prefix}:aborted_attempts_complete_not_false:{label}[{idx}]")
                if ent.get("nonfinite_at") is not None:
                    errs.append(f"{prefix}:aborted_attempts_has_nonfinite:{label}[{idx}]")
                ev = ent.get("hardware_interruption_evidence")
                if not isinstance(ev, str) or len(ev.strip()) == 0:
                    errs.append(f"{prefix}:aborted_attempts_missing_hw_evidence:{label}[{idx}]")
                if parse_utc_iso8601(ent.get("launch_utc")) is None:
                    errs.append(f"{prefix}:aborted_attempts_missing_or_invalid_launch_utc:{label}[{idx}]")
                ab_aid = ent.get("attempt_id")
                if not isinstance(ab_aid, str) or not UUID_RE.match(ab_aid):
                    errs.append(f"{prefix}:aborted_attempts_missing_or_invalid_uuid:{label}[{idx}]")
                for arr_k in ("panel_integrals_re", "panel_integrals_im", "series"):
                    arr_v = ent.get(arr_k)
                    if isinstance(arr_v, list) and len(arr_v) > 0:
                        errs.append(f"{prefix}:aborted_attempts_has_numerical_data:{label}[{idx}]")
                    elif arr_v is not None and not isinstance(arr_v, list):
                        errs.append(f"{prefix}:aborted_attempts_malformed_data:{label}[{idx}]")

    repeats = payload.get("supplemental_repeats")
    if not isinstance(repeats, dict):
        errs.append(f"{prefix}:supplemental_repeats_missing_or_not_dict")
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
                rep_aid = ent.get("attempt_id")
                if not isinstance(rep_aid, str) or not UUID_RE.match(rep_aid):
                    errs.append(f"{prefix}:supplemental_repeat_invalid_uuid:{label}[{idx}]")

    return errs


# ---------------------------------------------------------------------------
# Single-Read Receipt & Scale-Aware Per-Target Summary Verification (P2)
# ---------------------------------------------------------------------------
def verify_receipt(
    data_dir: Path,
    receipt: Any,
    *,
    loaded_bytes: dict[str, bytes | None],
    expected_pin: str | None,
) -> tuple[bool, list[str], str | None]:
    """
    Verify receipt against exact parsed decompressed bytes and externally anchored solver_pin.
    Returns (ok, errors, verified_archive_commit).
    """
    errs: list[str] = []
    if not isinstance(receipt, dict):
        return False, ["receipt_not_dict"], None

    if not isinstance(expected_pin, str) or not HEX40_RE.match(expected_pin):
        errs.append("expected_pin_not_provided_or_invalid")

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
        errs.append(f"receipt_solver_pin_mismatch({solver_pin} vs {expected_pin})")

    fmap = receipt.get("files")
    if not isinstance(fmap, dict):
        errs.append("receipt_missing_files_map")
        return False, errs, verified_archive_commit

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

    return len(errs) == 0, errs, verified_archive_commit


def _owner_target_for_scalar(key: str) -> str | None:
    for t in ALL_TARGETS:
        if key.startswith(t + "_"):
            return t
    return None


def _compare_scalar_value(path: str, got: Any, exp: Any) -> str | None:
    if isinstance(exp, bool):
        return None if (isinstance(got, bool) and got == exp) else f"summary_scalar_bool:{path}"
    if is_finite_num(exp):
        if not is_finite_num(got):
            return f"summary_scalar_nonfinite:{path}"
        a, b = float(got), float(exp)
        if b == 0.0:
            return None if abs(a) <= 1e-30 else f"summary_scalar_value:{path}({a} vs 0.0)"
        return None if abs(a - b) <= 1e-10 * abs(b) else f"summary_scalar_value:{path}({a} vs {b})"
    if exp is None:
        return None if got is None else f"summary_scalar_null:{path}"
    return None if got == exp else f"summary_scalar_eq:{path}"


def verify_summary_payload(
    summary: Any,
    base_res: dict[str, Any],
) -> tuple[list[str], dict[str, list[str]]]:
    """
    Scale-aware summary validation returning (shared_errors, per_target_errors).
    Per-row target or scalar mismatches are scoped strictly to the affected target(s).
    """
    shared_errs: list[str] = []
    per_target_errs: dict[str, list[str]] = {t: [] for t in ALL_TARGETS}

    if not isinstance(summary, dict):
        return ["summary_not_dict"], per_target_errs
    if summary.get("schema_version") != SCHEMA_VERSION:
        shared_errs.append(f"summary_schema_version_mismatch({summary.get('schema_version')})")
    if summary.get("mode") != base_res["mode"]:
        shared_errs.append(f"summary_mode_mismatch({summary.get('mode')!r} vs {base_res['mode']!r})")
    if "archive_binding" in base_res:
        if summary.get("archive_binding") != base_res["archive_binding"]:
            shared_errs.append("summary_archive_binding_mismatch")

    s_targets = summary.get("targets")
    if not isinstance(s_targets, dict):
        shared_errs.append("summary_missing_targets")
    else:
        for t in ALL_TARGETS:
            st = s_targets.get(t)
            bt = base_res["targets"][t]
            if not isinstance(st, dict):
                per_target_errs[t].append(f"summary_target_not_dict:{t}")
                continue
            if st.get("verdict") != bt["verdict"]:
                per_target_errs[t].append(f"summary_verdict_mismatch:{t}({st.get('verdict')} vs {bt['verdict']})")
            pr = to_exact_int(st.get("priority"))
            if pr is None or pr != bt["priority"]:
                per_target_errs[t].append(f"summary_priority_mismatch:{t}({st.get('priority')} vs {bt['priority']})")
            for fk in ("primary_integrity_ok", "audit_ok", "physical_pass"):
                if st.get(fk) is not bt[fk]:
                    per_target_errs[t].append(f"summary_flag_mismatch:{t}.{fk}")
            if st.get("gates") != bt["gates"]:
                per_target_errs[t].append(f"summary_gates_mismatch:{t}")
            if st.get("reasons") != bt["reasons"]:
                per_target_errs[t].append(f"summary_reasons_mismatch:{t}")

    s_scalars = summary.get("scalars")
    b_scalars = base_res["scalars"]
    if not isinstance(s_scalars, dict):
        shared_errs.append("summary_scalars_not_dict")
    else:
        exp_keys = set(b_scalars.keys())
        got_keys = set(s_scalars.keys())
        for mk in sorted(exp_keys - got_keys):
            owner = _owner_target_for_scalar(mk)
            msg = f"summary_scalar_missing:scalars.{mk}"
            if owner is not None:
                per_target_errs[owner].append(msg)
            else:
                shared_errs.append(msg)
        for ek in sorted(got_keys - exp_keys):
            owner = _owner_target_for_scalar(ek)
            msg = f"summary_scalar_extra:scalars.{ek}"
            if owner is not None:
                per_target_errs[owner].append(msg)
            else:
                shared_errs.append(msg)
        for k in sorted(exp_keys & got_keys):
            err = _compare_scalar_value(f"scalars.{k}", s_scalars[k], b_scalars[k])
            if err is not None:
                owner = _owner_target_for_scalar(k)
                if owner is not None:
                    per_target_errs[owner].append(err)
                else:
                    shared_errs.append(err)

    return shared_errs, per_target_errs


# ---------------------------------------------------------------------------
# Independent Physics Helpers (Pure NumPy — No Real BVP/Wilson Solvers!)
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


def _finite_u_cigar_coulomb_ratio(r_star: float, u_uv: float) -> float | None:
    """Exact finite-U cigar integral ratio (I_cigar(r_star) / I_inf)^2 using pure NumPy Gauss-Legendre."""
    if not (is_finite_num(r_star) and is_finite_num(u_uv) and 1.0 < float(r_star) < float(u_uv)):
        return None
    nodes, weights = np.polynomial.legendre.leggauss(64)
    t_max = math.acos(float(r_star) / float(u_uv))
    t = 0.5 * t_max * (nodes + 1.0)
    w = 0.5 * t_max * weights
    ct = np.cos(t)
    c2 = ct * ct
    r = float(r_star) / ct
    fv = -np.expm1(-5.0 * np.log1p(r - 1.0))
    i_cigar = float(np.sum(w * c2 / np.sqrt(fv * (1.0 + c2))))

    t_inf = 0.25 * math.pi * (nodes + 1.0)
    w_inf = 0.25 * math.pi * weights
    c2_inf = np.cos(t_inf) ** 2
    i_inf = float(np.sum(w_inf * c2_inf / np.sqrt(1.0 + c2_inf)))
    if i_inf <= 0.0:
        return None
    val = (i_cigar / i_inf) ** 2
    return val if math.isfinite(val) else None


def _extract_wzw_run(
    run: Any,
    label: str,
    *,
    expected_panels: int,
) -> tuple[dict[str, Any] | None, datetime | None, list[str]]:
    errs: list[str] = []
    if not isinstance(run, dict):
        return None, None, [f"{label}:not_a_dict"]
    l_dt, prov_errs = _check_run_provenance_fields(run, label)
    errs.extend(prov_errs)
    re_arr = _as_float_array(run.get("panel_integrals_re"), min_len=1)
    im_arr = _as_float_array(run.get("panel_integrals_im"), min_len=1)
    if re_arr is None or im_arr is None or len(re_arr) != len(im_arr):
        return None, l_dt, errs + [f"{label}:invalid_panel_arrays"]
    if len(re_arr) != expected_panels:
        errs.append(f"{label}:panel_count_mismatch({len(re_arr)} vs {expected_panels})")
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
    # Guard gn >= 32 strictly before division (zero ZeroDivisionError on grid_N = 0!)
    if gn is not None and gn >= 32 and is_finite_num(run.get("h")) and is_finite_num(run.get("box_L")):
        if abs(float(run["h"]) - float(run["box_L"]) / float(gn)) > 1e-10:
            errs.append(f"{label}:h_boxL_gridN_mismatch")
    if not isinstance(run.get("seam_split_ok"), bool) or not run["seam_split_ok"]:
        errs.append(f"{label}:seam_split_not_verified")

    g_re = _neumaier_sum_safe(re_arr)
    g_im = _neumaier_sum_safe(im_arr)
    if g_re is None or g_im is None or abs(g_re) > 1e12:
        errs.append(f"{label}:panel_sum_overflow")
        return None, l_dt, errs
    gamma = complex(g_re, g_im)
    if abs(g_im) > IM_GAMMA_TOL + EQ_EPS:
        errs.append(f"{label}:imag_leakage({abs(g_im):.3e}>{IM_GAMMA_TOL})")
    out = {
        "gamma_re": g_re,
        "gamma_im": g_im,
        "gamma": gamma,
        "imag_ok": abs(g_im) <= IM_GAMMA_TOL + EQ_EPS,
        "panel_re": re_arr,
        "panel_im": im_arr,
        "N_c": nc,
        "grid_N": gn,
        "h": float(run["h"]) if is_finite_num(run.get("h")) else math.nan,
        "box_L": float(run["box_L"]) if is_finite_num(run.get("box_L")) else math.nan,
    }
    return out, l_dt, errs


def _check_relaxations(
    relax: Any,
    required_keys: tuple[str, ...],
    spec: dict[str, Any],
) -> tuple[dict[str, datetime | None], list[str]]:
    errs: list[str] = []
    dts: dict[str, datetime | None] = {}
    if not isinstance(relax, dict):
        return dts, ["relaxations:missing"]
    for k in required_keys:
        rec = relax.get(k)
        if not isinstance(rec, dict):
            errs.append(f"relax:{k}:missing")
            continue
        r_dt, prov_errs = _check_run_provenance_fields(rec, f"relax:{k}")
        dts[k] = r_dt
        errs.extend(prov_errs)

        exp_b = 1 if k.endswith("_B1") else 2
        exp_n = spec["N_R1"] if k.startswith("R1_") else spec["N_R2"]
        b_tgt = to_exact_int(rec.get("B_target"))
        b_tet = rec.get("B_tet")
        b_tap = rec.get("B_tet_tapered")
        vir = rec.get("virial_residual")
        gn = to_exact_int(rec.get("grid_N"))
        box_l = rec.get("box_L")
        h_v = rec.get("h")

        if b_tgt != exp_b:
            errs.append(f"relax:{k}:B_target_mismatch({b_tgt} vs {exp_b})")
        if gn != exp_n:
            errs.append(f"relax:{k}:grid_N_mismatch({gn} vs {exp_n})")
        if not is_finite_num(box_l) or abs(float(box_l) - spec["L_7a"]) > 1e-12:
            errs.append(f"relax:{k}:box_L_mismatch({box_l})")
        if gn is not None and gn >= 32 and is_finite_num(h_v) and is_finite_num(box_l):
            if abs(float(h_v) - float(box_l) / float(gn)) > 1e-10:
                errs.append(f"relax:{k}:h_mismatch")
        else:
            errs.append(f"relax:{k}:invalid_h")

        if not is_finite_num(b_tet) or abs(float(b_tet) - float(exp_b)) > B_TET_TOL + EQ_EPS:
            errs.append(f"relax:{k}:B_tet_err({b_tet})")
        if not is_finite_num(b_tap) or abs(float(b_tap) - float(exp_b)) > B_TET_TOL + EQ_EPS:
            errs.append(f"relax:{k}:B_tet_tapered_err({b_tap})")

        pos_keys = ("E_tot", "E2", "E4", "E0", "Ew")
        if not all(is_finite_num(rec.get(ek)) and float(rec[ek]) > 0.0 for ek in pos_keys) or not is_finite_num(rec.get("Ew_vir")) or not is_finite_num(vir):
            errs.append(f"relax:{k}:missing_or_nonpositive_energies")
            continue
        vir_recomp = (
            float(rec["E2"]) - float(rec["E4"]) + 3.0 * float(rec["E0"]) + float(rec["Ew_vir"])
        ) / float(rec["E_tot"])
        if abs(vir_recomp - float(vir)) > 1e-10:
            errs.append(f"relax:{k}:virial_tamper({float(vir):.4e} vs {vir_recomp:.4e})")
        if abs(vir_recomp) > VIRIAL_TOL + EQ_EPS:
            errs.append(f"relax:{k}:virial_err({abs(vir_recomp):.3e})")
    return dts, errs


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


def _check_g6_audit_meta(eq_audit: Any, *, require_cuda: bool, require_g6b_fd: bool) -> tuple[datetime | None, list[str]]:
    errs: list[str] = []
    if not isinstance(eq_audit, dict):
        return None, ["g6_audit:missing_equation_to_code_audit"]
    eq_dt, prov_errs = _check_run_provenance_fields(eq_audit, "equation_to_code_audit")
    errs.extend(prov_errs)
    if eq_audit.get("uncorrected_bug_exposed") is not False:
        errs.append("g6_audit:uncorrected_bug_exposed_not_false")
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
    return eq_dt, errs


def _check_lean_receipt(lean: Any, theorem_name: str) -> list[str]:
    """Verify live Lean 4.37.1 receipt & theorem-local axiom set (zero TypeError on non-strings, isolated per theorem!)."""
    errs: list[str] = []
    if not isinstance(lean, dict):
        return [f"lean:{theorem_name}:missing"]
    if lean.get("commit") != PINNED_COMMIT:
        errs.append(f"lean:{theorem_name}:commit_mismatch")
    if lean.get("lean_toolchain") != LEAN_TOOLCHAIN_EXPECTED:
        errs.append(f"lean:{theorem_name}:toolchain_mismatch({lean.get('lean_toolchain')})")
    if lean.get("verified_live") is not True or to_exact_int(lean.get("returncode")) != 0:
        errs.append(f"lean:{theorem_name}:not_verified_live")
    theorems = lean.get("verified_theorems")
    if not isinstance(theorems, list) or theorem_name not in theorems:
        errs.append(f"lean:{theorem_name}:theorem_not_listed")
    tax = lean.get("theorem_axioms")
    if not isinstance(tax, dict) or not isinstance(tax.get(theorem_name), list) or len(tax[theorem_name]) == 0:
        errs.append(f"lean:{theorem_name}:missing_theorem_axioms")
    else:
        ax_list = tax[theorem_name]
        if not all(isinstance(a, str) for a in ax_list):
            errs.append(f"lean:{theorem_name}:nonstring_axiom_entry")
        else:
            bad_ax = [a for a in ax_list if a not in STANDARD_LEAN_AXIOMS]
            if bad_ax:
                errs.append(f"lean:{theorem_name}:nonstandard_axioms({bad_ax})")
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
    spec: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    p1: list[str] = []
    p2: list[str] = []
    phys_fail: list[str] = []
    scalars: dict[str, Any] = {}

    data = primary.get("part_a_7a")
    lean = primary.get("lean_receipt")
    p1.extend(_check_primary_self_checks(primary.get("self_checks")))

    prim_dts: dict[str, datetime | None] = {}
    prim_sol_sha: str | None = None
    if not isinstance(data, dict):
        p1.append("7a:missing_section")
    else:
        r_dts, r_errs = _check_relaxations(data.get("relaxations"), ("R1_B1", "R2_B1", "R1_B2", "R2_B2"), spec)
        prim_dts.update(r_dts)
        p1.extend(r_errs)
        s_sha = data.get("solitons_npz_sha256")
        if not isinstance(s_sha, str) or not HEX64_RE.match(s_sha):
            p1.append("7a:missing_or_invalid_solitons_npz_sha256")
        else:
            prim_sol_sha = s_sha

    runs_raw = data.get("runs") if isinstance(data, dict) else None
    parsed: dict[str, dict[str, Any]] = {}
    if not isinstance(runs_raw, dict):
        p1.append("7a:missing_runs")
    else:
        for k in ROSTER_7A_PRIMARY:
            r = runs_raw.get(k)
            rec, l_dt, errs = _extract_wzw_run(r, k, expected_panels=16)
            prim_dts[k] = l_dt
            p1.extend(errs)
            if rec is None:
                continue
            exp_n = spec["N_R1"] if "_R1_" in k else spec["N_R2"]
            exp_nc = 2 if "_Nc2" in k else 3
            exp_q = spec["Q2_disk"] if "_R2Q2_" in k else spec["Q1_disk"]
            if (
                rec["grid_N"] != exp_n
                or abs(rec["box_L"] - spec["L_7a"]) > 1e-12
                or rec["N_c"] != exp_nc
                or to_exact_int(r.get("Q_tau")) != exp_q
                or to_exact_int(r.get("Q_sigma")) != exp_q
                or to_exact_int(r.get("spatial_order")) != spec["prim_spatial_order"]
            ):
                p1.append(f"{k}:param_or_order_mismatch")
            qmin = r.get("min_one_plus_qrel0")
            if not is_finite_num(qmin) or float(qmin) <= ANTIPODE_MIN_LIMIT + EQ_EPS:
                p1.append(f"{k}:antipode_clearance_fail({qmin})")
            parsed[k] = rec
            scalars[f"{k}_gamma_re"] = rec["gamma_re"]
            scalars[f"{k}_gamma_im"] = rec["gamma_im"]

    p1.extend(
        audit_attempt_provenance(
            primary, prim_dts, set(ROSTER_7A_PRIMARY) | {"R1_B1", "R2_B1", "R1_B2", "R2_B2"}, prefix="primary_7a"
        )
    )

    if not p1:
        for ck in (
            "7a_R1_rot_4pi", "7a_R2_rot_4pi", "7a_R1_rot_2pi_B2",
            "7a_R2_rot_2pi_B2", "7a_R2_rot_2pi_Nc2", "7a_R2_rot_2pi_B0",
        ):
            tol = PHASE_ERR_COARSE_TOL if "_R1_" in ck else PHASE_ERR_FINE_TOL
            err = _safe_phase_err(parsed[ck]["gamma"], +1.0 + 0j)
            if err is None:
                p1.append(f"{ck}:phase_eval_overflow")
                continue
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

        for pk, tol in (
            ("7a_R1_rot_2pi", PHASE_ERR_COARSE_TOL),
            ("7a_R2_rot_2pi", PHASE_ERR_FINE_TOL),
            ("7a_R2Q2_rot_2pi", PHASE_ERR_FINE_TOL),
            ("7a_R2_rot_2pi_asym", PHASE_ERR_FINE_TOL),
        ):
            perr = _safe_phase_err(parsed[pk]["gamma"], -1.0 + 0j)
            if perr is None:
                p1.append(f"{pk}:phase_eval_overflow")
                continue
            scalars[f"{pk}_phase_err"] = perr
            if not (perr < tol - EQ_EPS):
                phys_fail.append(f"{pk}:phase_err_minus1({perr:.4e}>={tol})")

    # Independent G6A_rot audit + Lean 4 receipt (P2)
    p2.extend(_check_lean_receipt(lean, "Emergence.Pack2BaryonsSpinMesons.wzw_spin_statistics_signs"))
    if not isinstance(g6, dict):
        p2.append("7a_G6:missing_g6_payload")
    else:
        eq_dt, eq_errs = _check_g6_audit_meta(g6.get("equation_to_code_audit"), require_cuda=True, require_g6b_fd=False)
        p2.extend(eq_errs)
        g6_sol_sha = g6.get("solitons_npz_sha256")
        if not isinstance(g6_sol_sha, str) or not HEX64_RE.match(g6_sol_sha):
            p2.append("7a_G6:missing_solitons_npz_sha256")
        elif prim_sol_sha is not None and g6_sol_sha != prim_sol_sha:
            p2.append("7a_G6:solitons_npz_sha256_mismatch")

        g6_runs = g6.get("g6a_7a_runs")
        g6_dts: dict[str, datetime | None] = {"equation_to_code_audit": eq_dt}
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
                grec, g_dt, gerrs = _extract_wzw_run(gr, gk, expected_panels=7)
                g6_dts[gk] = g_dt
                p2.extend(gerrs)
                if grec is None:
                    continue
                if (
                    grec["N_c"] != 3
                    or grec["grid_N"] != spec["N_R1"]
                    or abs(grec["box_L"] - spec["L_7a"]) > 1e-12
                    or to_exact_int(gr.get("spatial_order")) != 6
                    or to_exact_int(gr.get("Q_g6")) != spec["Q_g6"]
                    or to_exact_int(gr.get("Q_g6_collar_t")) != spec["Q_g6_collar_t"]
                    or to_exact_int(gr.get("Q_g6_collar_s")) != spec["Q_g6_collar_s"]
                ):
                    p2.append(f"{gk}:param_or_Nc_mismatch")
                # Recompute collar_abs DIRECTLY from raw panel 0 (never trust cached collar_gamma_abs!)
                collar_raw = math.hypot(float(grec["panel_re"][0]), float(grec["panel_im"][0]))
                collar_cached = gr.get("collar_gamma_abs")
                if not is_finite_num(collar_cached) or abs(float(collar_cached) - collar_raw) > 1e-12:
                    p2.append(f"{gk}:collar_cached_vs_raw_panel0_mismatch")
                if collar_raw >= G6_COLLAR_TOL - EQ_EPS:
                    p2.append(f"{gk}:collar_leakage_fail({collar_raw:.3e})")
                scalars[f"{gk}_gamma_re"] = grec["gamma_re"]
                # Guard against Im(Gamma) overflow before cmath.exp!
                if pk in parsed and grec["imag_ok"] and parsed[pk]["imag_ok"]:
                    pdiff = _safe_phase_diff(grec["gamma"], parsed[pk]["gamma"])
                    g_err = _safe_phase_err(grec["gamma"], target_z)
                    p_err = _safe_phase_err(parsed[pk]["gamma"], target_z)
                    if pdiff is None or g_err is None or p_err is None:
                        p2.append(f"{gk}:phase_eval_overflow")
                        continue
                    scalars[f"{gk}_phase_diff_vs_R1"] = pdiff
                    if pdiff >= G6_PHASE_AGREE_TOL - EQ_EPS:
                        p2.append(f"{gk}:phase_disagree_vs_R1({pdiff:.4e})")
                    if (g_err < limit_tol - EQ_EPS) != (p_err < limit_tol - EQ_EPS):
                        p2.append(f"{gk}:opposite_side_of_limit({limit_tol})")
        p2.extend(audit_attempt_provenance(g6, g6_dts, set(ROSTER_7A_G6) | {"equation_to_code_audit"}, prefix="g6_7a"))

    return _resolve_verdict("7a", p1, p2, phys_fail), scalars


def evaluate_7b(
    primary: dict[str, Any],
    g6: dict[str, Any] | None,
    *,
    spec: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    p1: list[str] = []
    p2: list[str] = []
    phys_fail: list[str] = []
    scalars: dict[str, Any] = {}

    data = primary.get("part_a_7b")
    lean = primary.get("lean_receipt")
    p1.extend(_check_primary_self_checks(primary.get("self_checks")))

    prim_dts: dict[str, datetime | None] = {}
    prim_sol_sha: str | None = None
    if not isinstance(data, dict):
        p1.append("7b:missing_section")
    else:
        r_dts, r_errs = _check_relaxations(data.get("relaxations"), ("R1_B1", "R2_B1"), spec)
        prim_dts.update(r_dts)
        p1.extend(r_errs)
        s_sha = data.get("solitons_npz_sha256")
        if not isinstance(s_sha, str) or not HEX64_RE.match(s_sha):
            p1.append("7b:missing_or_invalid_solitons_npz_sha256")
        else:
            prim_sol_sha = s_sha

    def _check_halo(r: dict[str, Any], label: str, p_order: int, bucket: list[str]) -> None:
        d_sep = r.get("d_sep")
        r_eff = r.get("r_eff")
        h = r.get("h")
        box_l = r.get("box_L")
        if not all(is_finite_num(x) for x in (d_sep, r_eff, h, box_l)):
            bucket.append(f"{label}:missing_halo_geometry")
            return
        d_f, r_f, h_f, l_f = float(d_sep), float(r_eff), float(h), float(box_l)
        if r_f > spec["r_eff_max"] + EQ_EPS or r_f <= 0.0:
            bucket.append(f"{label}:r_eff_out_of_range({r_f:.4f})")
        if not (2.0 * (d_f - r_f) > 2.0 * p_order * h_f + EQ_EPS):
            bucket.append(f"{label}:stencil_halo_violation(2(d-r_eff)={2*(d_f-r_f):.4f}<=2ph={2*p_order*h_f:.4f})")
        if not (0.5 * l_f - d_f - r_f > p_order * h_f + EQ_EPS):
            bucket.append(f"{label}:box_margin_violation({0.5*l_f-d_f-r_f:.4f}<=ph={p_order*h_f:.4f})")

    runs_raw = data.get("runs") if isinstance(data, dict) else None
    parsed: dict[str, dict[str, Any]] = {}
    if not isinstance(runs_raw, dict):
        p1.append("7b:missing_runs")
    else:
        for k in ROSTER_7B_PRIMARY:
            r = runs_raw.get(k)
            rec, l_dt, errs = _extract_wzw_run(r, k, expected_panels=16)
            prim_dts[k] = l_dt
            p1.extend(errs)
            if rec is None:
                continue
            exp_n = spec["N_R1"] if "_R1_" in k else spec["N_R2"]
            exp_nc = 2 if "_Nc2" in k else 3
            exp_q = spec["Q2_disk"] if "_R2Q2_" in k else spec["Q1_disk"]
            exp_ann2_t = 4 * max(2, (exp_q // 4) // 2)
            exp_ann2_s = 2 * max(2, (exp_q // 4) // 2)
            if (
                rec["grid_N"] != exp_n
                or abs(rec["box_L"] - spec["L_7b"]) > 1e-12
                or not is_finite_num(r.get("d_sep"))
                or abs(float(r["d_sep"]) - spec["d_7b"]) > 1e-12
                or rec["N_c"] != exp_nc
                or to_exact_int(r.get("Q_tau")) != exp_q
                or to_exact_int(r.get("Q_sigma")) != exp_q
                or to_exact_int(r.get("Q_tau_ann2")) != exp_ann2_t
                or to_exact_int(r.get("Q_sigma_ann2")) != exp_ann2_s
                or to_exact_int(r.get("spatial_order")) != spec["prim_spatial_order"]
            ):
                p1.append(f"{k}:param_or_order_mismatch")
            _check_halo(r, k, p_order=2, bucket=p1)
            parsed[k] = rec
            scalars[f"{k}_gamma_re"] = rec["gamma_re"]
            scalars[f"{k}_gamma_im"] = rec["gamma_im"]

    p1.extend(audit_attempt_provenance(primary, prim_dts, set(ROSTER_7B_PRIMARY) | {"R1_B1", "R2_B1"}, prefix="primary_7b"))

    if not p1:
        for ck in ("7b_R2_exch_2", "7b_R2_backtrack", "7b_R2_exch_Nc2"):
            err = _safe_phase_err(parsed[ck]["gamma"], +1.0 + 0j)
            if err is None:
                p1.append(f"{ck}:phase_eval_overflow")
                continue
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

        for pk, tol in (
            ("7b_R1_exch_1", PHASE_ERR_COARSE_TOL),
            ("7b_R2_exch_1", PHASE_ERR_FINE_TOL),
            ("7b_R2Q2_exch_1", PHASE_ERR_FINE_TOL),
            ("7b_R2_exch_altfill", PHASE_ERR_FINE_TOL),
        ):
            perr = _safe_phase_err(parsed[pk]["gamma"], -1.0 + 0j)
            if perr is None:
                p1.append(f"{pk}:phase_eval_overflow")
                continue
            scalars[f"{pk}_phase_err"] = perr
            if not (perr < tol - EQ_EPS):
                phys_fail.append(f"{pk}:phase_err_minus1({perr:.4e}>={tol})")

    # Independent G6A_exch audit + Lean 4 receipt (P2)
    p2.extend(_check_lean_receipt(lean, "Emergence.Pack2BaryonsSpinMesons.wzw_spin_statistics_signs"))
    if not isinstance(g6, dict):
        p2.append("7b_G6:missing_g6_payload")
    else:
        eq_dt, eq_errs = _check_g6_audit_meta(g6.get("equation_to_code_audit"), require_cuda=True, require_g6b_fd=False)
        p2.extend(eq_errs)
        g6_sol_sha = g6.get("solitons_npz_sha256")
        if not isinstance(g6_sol_sha, str) or not HEX64_RE.match(g6_sol_sha):
            p2.append("7b_G6:missing_solitons_npz_sha256")
        elif prim_sol_sha is not None and g6_sol_sha != prim_sol_sha:
            p2.append("7b_G6:solitons_npz_sha256_mismatch")

        g6_runs = g6.get("g6a_7b_runs")
        g6_dts: dict[str, datetime | None] = {"equation_to_code_audit": eq_dt}
        if not isinstance(g6_runs, dict):
            p2.append("7b_G6:missing_g6a_7b_runs")
        else:
            g6_pairs = (
                ("7b_G6_exch_1", "7b_R1_exch_1", -1.0 + 0j, PHASE_ERR_COARSE_TOL, False),
                ("7b_G6_backtrack", "7b_R2_backtrack", +1.0 + 0j, PHASE_ERR_FINE_TOL, True),
            )
            for gk, pk, target_z, limit_tol, check_zero_gamma in g6_pairs:
                gr = g6_runs.get(gk)
                grec, g_dt, gerrs = _extract_wzw_run(gr, gk, expected_panels=8)
                g6_dts[gk] = g_dt
                p2.extend(gerrs)
                if grec is None:
                    continue
                if (
                    grec["N_c"] != 3
                    or grec["grid_N"] != spec["N_R1"]
                    or abs(grec["box_L"] - spec["L_7b"]) > 1e-12
                    or not is_finite_num(gr.get("d_sep"))
                    or abs(float(gr["d_sep"]) - spec["d_7b"]) > 1e-12
                    or to_exact_int(gr.get("spatial_order")) != 6
                    or to_exact_int(gr.get("Q_g6")) != spec["Q_g6"]
                    or to_exact_int(gr.get("Q_g6_ann2_t")) != spec["Q_g6_ann2_t"]
                    or to_exact_int(gr.get("Q_g6_ann2_s")) != spec["Q_g6_ann2_s"]
                ):
                    p2.append(f"{gk}:param_or_Nc_mismatch")
                _check_halo(gr, gk, p_order=3, bucket=p2)
                ann2 = gr.get("annulus2_l1_leakage")
                if not is_finite_num(ann2) or float(ann2) < 0.0 or float(ann2) >= G6_ANN2_TOL - EQ_EPS:
                    p2.append(f"{gk}:annulus2_l1_leakage_fail({ann2})")
                scalars[f"{gk}_gamma_re"] = grec["gamma_re"]
                if pk in parsed and grec["imag_ok"] and parsed[pk]["imag_ok"]:
                    gdiff = abs(grec["gamma"] - parsed[pk]["gamma"])
                    pdiff = _safe_phase_diff(grec["gamma"], parsed[pk]["gamma"])
                    g_err = _safe_phase_err(grec["gamma"], target_z)
                    p_err = _safe_phase_err(parsed[pk]["gamma"], target_z)
                    if pdiff is None or g_err is None or p_err is None:
                        p2.append(f"{gk}:phase_eval_overflow")
                        continue
                    scalars[f"{gk}_gamma_diff"] = gdiff
                    if gdiff >= G6_PHASE_AGREE_TOL - EQ_EPS or pdiff >= G6_PHASE_AGREE_TOL - EQ_EPS:
                        p2.append(f"{gk}:disagree_vs_primary(gdiff={gdiff:.4e},pdiff={pdiff:.4e})")
                    if (g_err < limit_tol - EQ_EPS) != (p_err < limit_tol - EQ_EPS):
                        p2.append(f"{gk}:opposite_side_of_limit({limit_tol})")
                    if check_zero_gamma:
                        gz_ok = abs(grec["gamma"]) < ZERO_GAMMA_TOL - EQ_EPS
                        pz_ok = abs(parsed[pk]["gamma"]) < ZERO_GAMMA_TOL - EQ_EPS
                        if gz_ok != pz_ok:
                            p2.append(f"{gk}:opposite_side_of_zero_gamma_limit")
        p2.extend(audit_attempt_provenance(g6, g6_dts, set(ROSTER_7B_G6) | {"equation_to_code_audit"}, prefix="g6_7b"))

    return _resolve_verdict("7b", p1, p2, phys_fail), scalars


def _recompute_bracket_force(entry: Any, label: str, *, require_rstar_gt_one: bool) -> tuple[dict[str, float] | None, list[str]]:
    if not isinstance(entry, dict):
        return None, [f"{label}:not_a_dict"]
    req = ("r_star", "R_hat", "V_reg", "R_minus", "V_minus", "R_plus", "V_plus")
    if not all(is_finite_num(entry.get(k)) for k in req):
        return None, [f"{label}:missing_or_nonfinite_bracket"]
    r_star = float(entry["r_star"])
    if require_rstar_gt_one and r_star <= 1.0:
        return None, [f"{label}:r_star_not_gt_1({r_star})"]
    if not require_rstar_gt_one and r_star <= 0.0:
        return None, [f"{label}:r_star_nonpositive({r_star})"]
    r_hat = float(entry["R_hat"])
    if r_hat <= 0.0 or r_hat > 1e100:
        return None, [f"{label}:R_hat_out_of_range({r_hat})"]
    v_reg = float(entry["V_reg"])
    if abs(v_reg) > 1e100:
        return None, [f"{label}:V_reg_out_of_range({v_reg})"]
    dR = float(entry["R_plus"]) - float(entry["R_minus"])
    dV = float(entry["V_plus"]) - float(entry["V_minus"])
    if abs(dR) < 1e-15 or not math.isfinite(dR) or not math.isfinite(dV):
        return None, [f"{label}:zero_or_nonfinite_dR_bracket"]
    f_area = dV / dR
    if not math.isfinite(f_area) or abs(f_area) > 1e100:
        return None, [f"{label}:nonfinite_or_huge_F_area"]
    return {
        "r_star": r_star,
        "R_hat": r_hat,
        "V_reg": v_reg,
        "F_area": f_area,
    }, []


def evaluate_22a(
    primary: dict[str, Any],
    g6: dict[str, Any] | None,
    *,
    spec: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    p1: list[str] = []
    p2: list[str] = []
    phys_fail: list[str] = []
    scalars: dict[str, Any] = {}

    u_uv = float(spec["U_uv"])
    coul_grid = tuple(float(x) for x in spec["coul_rstar"])
    q1_exp, q2_exp = spec["Q_wilson"]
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
        if to_exact_int(data.get("Q_gl_Q1")) != q1_exp or to_exact_int(data.get("Q_gl_Q2")) != q2_exp:
            p1.append(f"22a:Q_gl_mismatch({data.get('Q_gl_Q1')},{data.get('Q_gl_Q2')} vs {q1_exp},{q2_exp})")

        ir_q1 = data.get("ir_window_Q1")
        ir_q2 = data.get("ir_window_Q2")
        coul_q1 = data.get("coulomb_window_Q1")
        coul_q2 = data.get("coulomb_window_Q2")
        pure_ads = data.get("pure_ads_control")
        if not all(isinstance(x, list) for x in (ir_q1, ir_q2, coul_q1, coul_q2, pure_ads)):
            p1.append("22a:missing_raw_tables")
        elif len(ir_q1) != 3 or len(ir_q2) != 3 or len(coul_q1) != 3 or len(coul_q2) != 3 or len(pure_ads) != 6:
            p1.append("22a:wrong_table_lengths")
        else:
            for i in range(3):
                rec1, e1 = _recompute_bracket_force(ir_q1[i], f"22a_ir_Q1[{i}]", require_rstar_gt_one=True)
                rec2, e2 = _recompute_bracket_force(ir_q2[i], f"22a_ir_Q2[{i}]", require_rstar_gt_one=True)
                p1.extend(e1 + e2)
                if rec1 and rec2:
                    ir1_p.append(rec1)
                    ir2_p.append(rec2)
                cr1, ce1 = _recompute_bracket_force(coul_q1[i], f"22a_coul_Q1[{i}]", require_rstar_gt_one=True)
                cr2, ce2 = _recompute_bracket_force(coul_q2[i], f"22a_coul_Q2[{i}]", require_rstar_gt_one=True)
                p1.extend(ce1 + ce2)
                if cr1 and cr2:
                    c1_p.append(cr1)
                    c2_p.append(cr2)
            for i, row in enumerate(pure_ads):
                ar, ae = _recompute_bracket_force(row, f"22a_pure_ads[{i}]", require_rstar_gt_one=False)
                p1.extend(ae)
                if ar:
                    ads_p.append(ar)

    p1.extend(audit_attempt_provenance(primary, {"part_b_22a": prim_dt}, {"part_b_22a"}, prefix="primary_22a"))

    ads_sorted: list[dict[str, float]] = sorted(ads_p, key=lambda x: x["R_hat"])
    exact_fin_list: list[float] = []
    if not p1:
        for i, eps in enumerate(IR_EPS_GRID):
            exp_rs = 1.0 + eps
            if abs(ir1_p[i]["r_star"] - exp_rs) > 1e-12 or abs(ir2_p[i]["r_star"] - exp_rs) > 1e-12:
                p1.append(f"22a_ir[{i}]:r_star_mismatch")
            qdiff = abs(ir2_p[i]["F_area"] - ir1_p[i]["F_area"])
            if qdiff >= IR_FORCE_TOL - EQ_EPS:
                p1.append(f"22a_ir[{i}]:Q1_Q2_conv_fail({qdiff:.3e})")

        for i, rstar_exp in enumerate(coul_grid):
            if abs(c1_p[i]["r_star"] - rstar_exp) > 1e-12 or abs(c2_p[i]["r_star"] - rstar_exp) > 1e-12:
                p1.append(f"22a_coul[{i}]:r_star_mismatch")
            ratio_q1 = (c1_p[i]["R_hat"] ** 2) * c1_p[i]["F_area"] / C_ADS_EXACT
            ratio_q2 = (c2_p[i]["R_hat"] ** 2) * c2_p[i]["F_area"] / C_ADS_EXACT
            if not (math.isfinite(ratio_q1) and math.isfinite(ratio_q2)):
                p1.append(f"22a_coul[{i}]:nonfinite_coulomb_ratio")
                continue
            if abs(ratio_q2 - ratio_q1) >= 1e-7 - EQ_EPS:
                p1.append(f"22a_coul[{i}]:Q1_Q2_conv_fail({abs(ratio_q2 - ratio_q1):.3e})")
            exact_fin = _finite_u_cigar_coulomb_ratio(rstar_exp, u_uv=u_uv)
            if exact_fin is None:
                p1.append(f"22a_coul[{i}]:invalid_rstar_domain")
                continue
            exact_fin_list.append(exact_fin)
            scalars[f"22a_coul_ratio_idx{i}"] = ratio_q2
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
        if not math.isfinite(coul_ads_max):
            p1.append("22a_pure_ads:nonfinite_coul_at_Rmax")
        else:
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

    # Independent G6B s-gauge Beltrami BVP audit (cigar + pure AdS, s0-recomputed F & finite-U parity) -> P2
    if not isinstance(g6, dict):
        p2.append("22a_G6B:missing_g6_payload")
    else:
        eq_dt, eq_errs = _check_g6_audit_meta(g6.get("equation_to_code_audit"), require_cuda=False, require_g6b_fd=True)
        p2.extend(eq_errs)
        g6b = g6.get("g6b_s_gauge_bvp")
        g6b_dt: datetime | None = None
        if not isinstance(g6b, dict):
            p2.append("22a_G6B:missing")
        else:
            g6b_dt, g6b_prov = _check_run_provenance_fields(g6b, "g6b_s_gauge_bvp")
            p2.extend(g6b_prov)
            if not is_finite_num(g6b.get("U_uv")) or abs(float(g6b["U_uv"]) - u_uv) > 1e-12:
                p2.append(f"22a_G6B:U_uv_mismatch({g6b.get('U_uv')} vs {u_uv})")
            if g6b.get("uncorrected_bug_exposed") is not False:
                p2.append("22a_G6B:uncorrected_bug_exposed_not_false")
            if g6b.get("equation_to_code_fidelity") is not True:
                p2.append("22a_G6B:equation_to_code_fidelity_false")

            def _parse_g6b_pts(pts_raw: Any, label: str, exact_n: int, *, pure_ads_flag: bool) -> list[dict[str, float]] | None:
                if not isinstance(pts_raw, list) or len(pts_raw) != exact_n:
                    p2.append(f"{label}:wrong_point_count({len(pts_raw) if isinstance(pts_raw, list) else None} vs {exact_n})")
                    return None
                out: list[dict[str, float]] = []
                for idx, pt in enumerate(pts_raw):
                    if not isinstance(pt, dict) or not all(
                        is_finite_num(pt.get(k)) for k in ("R_hat", "s0", "V_reg", "F_bvp", "F_area_fd_check")
                    ):
                        p2.append(f"{label}:pt[{idx}]:invalid")
                        return None
                    r_hat_v = float(pt["R_hat"])
                    if r_hat_v <= 0.0 or r_hat_v > 1e100:
                        p2.append(f"{label}:pt[{idx}]:R_hat_out_of_range")
                        return None
                    v_reg_v = float(pt["V_reg"])
                    if abs(v_reg_v) > 1e100:
                        p2.append(f"{label}:pt[{idx}]:V_reg_out_of_range")
                        return None
                    s0_v = float(pt["s0"])
                    fb = float(pt["F_bvp"])
                    fd = float(pt["F_area_fd_check"])
                    # Recompute Beltrami F directly from s0: a(s0)^2!
                    if pure_ads_flag:
                        if abs(s0_v) > 50.0:
                            p2.append(f"{label}:pt[{idx}]:s0_out_of_range")
                            return None
                        f_recomp = math.exp(2.0 * s0_v)
                    else:
                        if s0_v < 0.0 or s0_v > 20.0:
                            p2.append(f"{label}:pt[{idx}]:s0_out_of_range")
                            return None
                        f_recomp = math.cosh(2.5 * s0_v) ** 0.8
                    if abs(f_recomp - fb) > 1e-11 * max(1.0, abs(f_recomp)):
                        p2.append(f"{label}:pt[{idx}]:F_bvp_vs_s0_tamper")
                    if abs(f_recomp - fd) / max(1e-12, abs(f_recomp)) >= G6B_FD_REL_TOL:
                        p2.append(f"{label}:pt[{idx}]:beltrami_vs_fd_mismatch")
                    out.append({"R_hat": r_hat_v, "V_reg": v_reg_v, "F_bvp": f_recomp})
                out.sort(key=lambda x: x["R_hat"])
                for j, pt in enumerate(out):
                    if pt["F_bvp"] <= 0.0:
                        p2.append(f"{label}:nonpositive_F_at_{j}")
                    if j > 0:
                        if pure_ads_flag:
                            if not (pt["F_bvp"] < out[j - 1]["F_bvp"]):
                                p2.append(f"{label}:pure_ads_not_strictly_decreasing_at_{j}")
                        else:
                            if pt["F_bvp"] > out[j - 1]["F_bvp"] + 1e-9:
                                p2.append(f"{label}:nonconcave_F_at_{j}")
                return out

            cigar_g6 = _parse_g6b_pts(g6b.get("matched_cigar_points"), "22a_G6B_cigar", 6, pure_ads_flag=False)
            ads_g6 = _parse_g6b_pts(g6b.get("matched_pure_ads_points"), "22a_G6B_pure_ads", 6, pure_ads_flag=True)

            if cigar_g6 is not None and len(ir2_p) == 3 and len(c2_p) == 3:
                used_cigar_idx: set[int] = set()
                matched_ir = []
                for ir_pt in ir2_p:
                    best_i = min(range(len(cigar_g6)), key=lambda idx: abs(cigar_g6[idx]["R_hat"] - ir_pt["R_hat"]))
                    best = cigar_g6[best_i]
                    if abs(best["R_hat"] - ir_pt["R_hat"]) > 1e-12:
                        p2.append(f"22a_G6B:unmatched_ir_R_hat({ir_pt['R_hat']:.6f})")
                    used_cigar_idx.add(best_i)
                    matched_ir.append(best)
                matched_coul = []
                for c_pt in c2_p:
                    best_i = min(range(len(cigar_g6)), key=lambda idx: abs(cigar_g6[idx]["R_hat"] - c_pt["R_hat"]))
                    best = cigar_g6[best_i]
                    if abs(best["R_hat"] - c_pt["R_hat"]) > 1e-12:
                        p2.append(f"22a_G6B:unmatched_coul_R_hat({c_pt['R_hat']:.6f})")
                    used_cigar_idx.add(best_i)
                    matched_coul.append(best)
                if len(used_cigar_idx) != 6:
                    p2.append("22a_G6B:cigar_not_1to1_bijection")

                # Shared-side parity on IR delta_R_decade between primary and G6B!
                p_dR_dec = ir2_p[2]["R_hat"] - ir2_p[1]["R_hat"]
                g_dR_dec = matched_ir[2]["R_hat"] - matched_ir[1]["R_hat"]
                if (abs(g_dR_dec - LN10_OVER_SQRT5) < IR_DECADE_TOL - EQ_EPS) != (abs(p_dR_dec - LN10_OVER_SQRT5) < IR_DECADE_TOL - EQ_EPS):
                    p2.append("22a_G6B:opposite_side_ir_decade_growth")

                for j in (1, 2):
                    dv_prim = ir2_p[j]["V_reg"] - ir2_p[0]["V_reg"]
                    dv_bvp = matched_ir[j]["V_reg"] - matched_ir[0]["V_reg"]
                    diff = abs(dv_bvp - dv_prim)
                    if not (math.isfinite(dv_prim) and math.isfinite(dv_bvp) and math.isfinite(diff)):
                        p2.append(f"22a_G6B:dV_nonfinite_{j}")
                    else:
                        scalars[f"22a_G6B_dV_diff_{j}"] = diff
                        if diff >= G6B_AREA_TOL - EQ_EPS:
                            p2.append(f"22a_G6B:dV_mismatch_{j}({diff:.3e})")
                for j in (0, 1, 2):
                    dv_p = c2_p[j]["V_reg"] - ir2_p[0]["V_reg"]
                    dv_b = matched_coul[j]["V_reg"] - matched_ir[0]["V_reg"]
                    diff_c = abs(dv_b - dv_p)
                    if not (math.isfinite(dv_p) and math.isfinite(dv_b) and math.isfinite(diff_c)):
                        p2.append(f"22a_G6B:coul_dV_nonfinite_{j}")
                    elif diff_c >= G6B_AREA_TOL - EQ_EPS:
                        p2.append(f"22a_G6B:coul_dV_mismatch_{j}({diff_c:.3e})")

                for i, eps in enumerate(IR_EPS_GRID):
                    f_exact = 1.0 + 2.0 * eps + eps * eps
                    g_ok = abs(matched_ir[i]["F_bvp"] - f_exact) < IR_FORCE_TOL - EQ_EPS
                    p_ok = abs(ir2_p[i]["F_area"] - f_exact) < IR_FORCE_TOL - EQ_EPS
                    if g_ok != p_ok:
                        p2.append(f"22a_G6B:opposite_side_ir_F_{i}")
                for i in range(3):
                    g_rat = (matched_coul[i]["R_hat"] ** 2) * matched_coul[i]["F_bvp"] / C_ADS_EXACT
                    p_rat = (c2_p[i]["R_hat"] ** 2) * c2_p[i]["F_area"] / C_ADS_EXACT
                    if not (math.isfinite(g_rat) and math.isfinite(p_rat)):
                        p2.append(f"22a_G6B:nonfinite_coul_ratio_{i}")
                        continue
                    if (abs(g_rat - 1.0) < COUL_REL_TOL - EQ_EPS) != (abs(p_rat - 1.0) < COUL_REL_TOL - EQ_EPS):
                        p2.append(f"22a_G6B:opposite_side_coul_3pct_{i}")
                    # Shared finite-U parity (1e-6) on G6B Coulomb ratios!
                    if i < len(exact_fin_list):
                        if (abs(g_rat - exact_fin_list[i]) < COUL_RATIO_TOL - EQ_EPS) != (abs(p_rat - exact_fin_list[i]) < COUL_RATIO_TOL - EQ_EPS):
                            p2.append(f"22a_G6B:opposite_side_coul_finiteU_{i}")

            if ads_g6 is not None and len(ads_sorted) == 6:
                used_ads_idx: set[int] = set()
                matched_ads = []
                for a_pt in ads_sorted:
                    best_i = min(range(len(ads_g6)), key=lambda idx: abs(ads_g6[idx]["R_hat"] - a_pt["R_hat"]))
                    best = ads_g6[best_i]
                    if abs(best["R_hat"] - a_pt["R_hat"]) > 1e-12:
                        p2.append(f"22a_G6B_pure_ads:unmatched_R_hat({a_pt['R_hat']:.6f})")
                    used_ads_idx.add(best_i)
                    matched_ads.append(best)
                if len(used_ads_idx) != 6:
                    p2.append("22a_G6B_pure_ads:not_1to1_bijection")
                for j in range(1, len(matched_ads)):
                    dv_p = ads_sorted[j]["V_reg"] - ads_sorted[0]["V_reg"]
                    dv_b = matched_ads[j]["V_reg"] - matched_ads[0]["V_reg"]
                    diff_a = abs(dv_b - dv_p)
                    if not (math.isfinite(dv_p) and math.isfinite(dv_b) and math.isfinite(diff_a)):
                        p2.append(f"22a_G6B_pure_ads:dV_nonfinite_{j}")
                    elif diff_a >= G6B_AREA_TOL - EQ_EPS:
                        p2.append(f"22a_G6B_pure_ads:dV_mismatch_{j}({diff_a:.3e})")
                g_end = matched_ads[-1]
                g_fmax_ok = g_end["F_bvp"] < PURE_ADS_FMAX_TOL - EQ_EPS
                p_fmax_ok = ads_sorted[-1]["F_area"] < PURE_ADS_FMAX_TOL - EQ_EPS
                if g_fmax_ok != p_fmax_ok:
                    p2.append("22a_G6B_pure_ads:opposite_side_Fmax")
                g_tail = (g_end["R_hat"] ** 2) * g_end["F_bvp"] / C_ADS_EXACT
                p_tail = (ads_sorted[-1]["R_hat"] ** 2) * ads_sorted[-1]["F_area"] / C_ADS_EXACT
                if not (math.isfinite(g_tail) and math.isfinite(p_tail)):
                    p2.append("22a_G6B_pure_ads:nonfinite_coulomb_tail")
                elif (abs(g_tail - 1.0) < PURE_ADS_COUL_TOL - EQ_EPS) != (abs(p_tail - 1.0) < PURE_ADS_COUL_TOL - EQ_EPS):
                    p2.append("22a_G6B_pure_ads:opposite_side_coulomb_tail")

        p2.extend(
            audit_attempt_provenance(
                g6,
                {"g6b_s_gauge_bvp": g6b_dt, "equation_to_code_audit": eq_dt},
                {"g6b_s_gauge_bvp", "equation_to_code_audit"},
                prefix="g6_22a",
            )
        )

    return _resolve_verdict("22a", p1, p2, phys_fail), scalars


def evaluate_22b(primary: dict[str, Any], *, spec: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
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

    def _integrate_flux_profile(
        prof: Any, label: str, expected_len: int, expected_init: int, expected_tol: float
    ) -> float | None:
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
        if len(r) != expected_len:
            p1.append(f"{label}:mesh_len_mismatch({len(r)} vs {expected_len})")
        if np.any(r <= 0.0) or np.any(np.diff(r) <= 0.0):
            p1.append(f"{label}:invalid_r_grid")
            return None
        kappa = prof.get("kappa_GL")
        if not is_finite_num(kappa) or abs(float(kappa) - 1.0) > 1e-12:
            p1.append(f"{label}:kappa_GL_not_1")
            return None
        # Check BOTH inner Robin BCs (r*f' - f = 0, r*a' - 2*a = 0 at r_min) AND strict outer BCs!
        r0 = float(r[0])
        if r0 > 1e-2 or float(f[0]) < 0.0 or float(f[0]) >= 0.05 or abs(r0 * float(fp[0]) - float(f[0])) > 1e-2:
            p1.append(f"{label}:inner_robin_f_bc_mismatch")
            return None
        if float(a[0]) < 0.0 or float(a[0]) >= 0.05 or abs(r0 * float(ap[0]) - 2.0 * float(a[0])) > 1e-2:
            p1.append(f"{label}:inner_robin_a_bc_mismatch")
            return None
        if abs(float(f[-1]) - 1.0) > 1e-2 or abs(float(a[-1]) - 1.0) > 1e-2:
            p1.append(f"{label}:asymptotic_bc_mismatch")
            return None
        bvp_init = to_exact_int(prof.get("bvp_init_nodes"))
        if bvp_init != expected_init:
            p1.append(f"{label}:bvp_init_nodes_mismatch({bvp_init} vs {expected_init})")
        bvp_tol = prof.get("bvp_tol")
        if not is_finite_num(bvp_tol) or float(bvp_tol) != float(expected_tol):
            p1.append(f"{label}:bvp_tol_mismatch({bvp_tol} vs {expected_tol})")
        if (
            np.any(np.abs(f) > 1e50)
            or np.any(np.abs(fp) > 1e50)
            or np.any(np.abs(a) > 1e50)
            or np.any(np.abs(ap) > 1e50)
            or np.any(r > 1e50)
        ):
            p1.append(f"{label}:profile_magnitude_overflow")
            return None
        with np.errstate(over="ignore", invalid="ignore"):
            dens = (
                0.5 * (ap / r) ** 2
                + 0.5 * (fp**2)
                + 0.5 * ((1.0 - a) ** 2) * (f**2) / (r**2)
                + 0.125 * ((f**2 - 1.0) ** 2)
            )
            r_dens = r * dens
        if not np.all(np.isfinite(r_dens)):
            p1.append(f"{label}:density_overflow")
            return None
        integ = _trapezoid_safe(r_dens, r)
        if integ is None:
            p1.append(f"{label}:integral_overflow")
            return None
        sigma_val = 2.0 * math.pi * integ
        if not math.isfinite(sigma_val):
            p1.append(f"{label}:sigma_2pi_overflow")
            return None
        return sigma_val

    if isinstance(data, dict):
        exp_m1, exp_m2 = spec["M_flux"]
        (exp_i1, exp_t1), (exp_i2, exp_t2) = spec["bvp_solve_specs"]
        sig_m1 = _integrate_flux_profile(data.get("flux_profile_M1"), "22b_M1", exp_m1, exp_i1, exp_t1)
        sig_m2 = _integrate_flux_profile(data.get("flux_profile_M2"), "22b_M2", exp_m2, exp_i2, exp_t2)
        if sig_m1 is not None and sig_m2 is not None:
            bog_err = abs(sig_m2 - math.pi) / math.pi
            mesh_err = abs(sig_m2 - sig_m1) / math.pi
            if not (math.isfinite(bog_err) and math.isfinite(mesh_err)):
                p1.append("22b:nonfinite_bog_or_mesh_err")
                return _resolve_verdict("22b", p1, p2, phys_fail), scalars
            scalars["22b_sigma_dimless_M1"] = sig_m1
            scalars["22b_sigma_dimless_M2"] = sig_m2
            scalars["22b_bogomolnyi_rel_err"] = bog_err
            scalars["22b_mesh_conv_err"] = mesh_err
            if bog_err >= BOGOMOLNYI_TOL - EQ_EPS:
                p1.append(f"22b:bogomolnyi_err({bog_err:.3e})")
            if mesh_err >= FLUX_MESH_TOL - EQ_EPS:
                p1.append(f"22b:mesh_conv_err({mesh_err:.3e})")

            # Bind exact P282 m_V = 775.26 MeV and g_dual = 2.25 anchors (no arbitrary tuning!)
            m_v_gev = data.get("m_V_anchor_GeV")
            g_dual = data.get("g_dual")
            if not is_finite_num(m_v_gev) or abs(float(m_v_gev) - M_RHO_MEV_ANCHOR / 1000.0) > 1e-12:
                p1.append(f"22b:m_V_anchor_mismatch({m_v_gev})")
            elif not is_finite_num(g_dual) or abs(float(g_dual) - G_DUAL_ANCHOR) > 1e-12:
                p1.append(f"22b:g_dual_anchor_mismatch({g_dual})")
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

        # Verify actual solved rational roots list
        raw_roots = data.get("solved_roots")
        if not isinstance(raw_roots, list) or len(raw_roots) != 2:
            p1.append("C12:missing_or_invalid_solved_roots")
        else:
            try:
                root_set = {tuple(Fraction(str(x)) for x in row) for row in raw_roots if isinstance(row, list) and len(row) == 3}
                if root_set != {(Fraction(1, 6), Fraction(-2, 3), Fraction(1, 3)), (Fraction(1, 6), Fraction(1, 3), Fraction(-2, 3))}:
                    p1.append("C12:solved_roots_mismatch")
            except Exception:
                p1.append("C12:malformed_solved_roots")

        # Verify explicit algebraic witnesses (not bare booleans!)
        muts = data.get("exposing_mutations")
        if not isinstance(muts, dict):
            p1.append("C12:missing_exposing_mutations")
        else:
            if muts.get("drop_u1_cubed_loses_uniqueness") is not True:
                p1.append("C12:drop_u1_cubed_flag_false")
            cw = muts.get("cubic_drop_witness")
            if not isinstance(cw, dict):
                p1.append("C12:missing_cubic_drop_witness")
            else:
                try:
                    cw_q = Fraction(str(cw["Y_Q"]))
                    cw_u = Fraction(str(cw["Y_u_c"]))
                    cw_d = Fraction(str(cw["Y_d_c"]))
                    lin1 = 2 * cw_q + cw_u + cw_d
                    lin2 = 3 * cw_q + y_l
                    lin3 = 6 * cw_q + 3 * cw_u + 3 * cw_d + 2 * y_l + y_e
                    cub = 6 * (cw_q**3) + 3 * (cw_u**3) + 3 * (cw_d**3) + 2 * (y_l**3) + (y_e**3)
                    if lin1 != 0 or lin2 != 0 or lin3 != 0 or cub == 0:
                        p1.append("C12:cubic_drop_witness_invalid")
                except Exception:
                    p1.append("C12:malformed_cubic_drop_witness")

            if "shifted_Y_L" in muts:
                try:
                    if Fraction(str(muts["shifted_Y_L"])) != Fraction(-1, 3):
                        p1.append("C12:conflicting_shifted_Y_L_field")
                except Exception:
                    p1.append("C12:malformed_shifted_Y_L_field")
            sw = muts.get("shifted_Y_L_witness")
            if not isinstance(sw, dict):
                p1.append("C12:missing_shifted_Y_L_witness")
            else:
                try:
                    yl_s = Fraction(str(sw["Y_L"]))
                    yq_s = Fraction(str(sw["Y_Q"]))
                    qu_s = Fraction(str(sw["Q_u"]))
                    qd_s = Fraction(str(sw["Q_d"]))
                    qp_s = Fraction(str(sw["Q_p"]))
                    qn_s = Fraction(str(sw["Q_n"]))
                    if (
                        yl_s != Fraction(-1, 3)
                        or yq_s != -yl_s / 3
                        or qu_s != Fraction(1, 2) + yq_s
                        or qd_s != Fraction(-1, 2) + yq_s
                        or qp_s != 2 * qu_s + qd_s
                        or qn_s != qu_s + 2 * qd_s
                        or qp_s.denominator == 1
                        or qn_s.denominator == 1
                    ):
                        p1.append("C12:shifted_Y_L_witness_invalid")
                except Exception:
                    p1.append("C12:malformed_shifted_Y_L_witness")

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


def evaluate_c18(primary: dict[str, Any], *, spec: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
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
        exp_n1, exp_n2 = spec["sl_N"]
        if n1 is None or n2 is None or n1 != exp_n1 or n2 != exp_n2:
            p1.append(f"C18:invalid_sl_grid_sizes({n1},{n2} vs {exp_n1},{exp_n2})")
        else:
            l1_n1, l2_n1, l3_n1 = _solve_p282_dirichlet_sl(n1, flat=False)
            l1_n2, l2_n2, l3_n2 = _solve_p282_dirichlet_sl(n2, flat=False)
            l1_flat, _, _ = _solve_p282_dirichlet_sl(n2, flat=True)
            if l1_n1 <= 0.0 or l1_n2 <= 0.0 or l2_n1 < 0.0 or l2_n2 < 0.0 or l3_n1 < 0.0 or l3_n2 < 0.0:
                p1.append("C18:nonpositive_sl_eigenvalue")
            else:
                ra1_n1 = math.sqrt(l2_n1 / l1_n1)
                ra1_n2 = math.sqrt(l2_n2 / l1_n2)
                rrp_n1 = math.sqrt(l3_n1 / l1_n1)
                rrp_n2 = math.sqrt(l3_n2 / l1_n2)
                scalars["C18_lam1_N2"] = l1_n2
                scalars["C18_m_a1_over_m_rho"] = ra1_n2
                scalars["C18_m_rhop_over_m_rho"] = rrp_n2
                scalars["C18_flat_control_lam1"] = l1_flat
                # Enforce N1 -> N2 convergence on BOTH m_{a1}/m_rho AND m_{rho'}/m_rho!
                if abs(ra1_n2 - ra1_n1) >= 1e-3 - EQ_EPS:
                    p1.append(f"C18:sl_a1_conv_fail({abs(ra1_n2 - ra1_n1):.4e})")
                if abs(rrp_n2 - rrp_n1) >= 1e-3 - EQ_EPS:
                    p1.append(f"C18:sl_rhop_conv_fail({abs(rrp_n2 - rrp_n1):.4e})")
                if l1_flat >= 0.50 - EQ_EPS:
                    p1.append(f"C18:flat_slab_control_fail({l1_flat:.4f})")
                if not (1.60 <= ra1_n2 <= 1.75):
                    phys_fail.append(f"C18:m_a1_over_m_rho_out_of_range({ra1_n2:.4f})")
                if not (2.25 <= rrp_n2 <= 2.50):
                    phys_fail.append(f"C18:m_rhop_over_m_rho_out_of_range({rrp_n2:.4f})")

        # Bind exact PDG meson anchors (isospin-averaged m_pi=138.04 MeV vs charged 139.57 MeV)
        m_pi = data.get("m_pi_MeV")
        m_k = data.get("m_K_MeV")
        m_rho = data.get("m_rho_MeV")
        m_kstar = data.get("m_Kstar_MeV")
        if not all(is_finite_num(x) and float(x) > 0.0 for x in (m_pi, m_k, m_rho, m_kstar)):
            p1.append("C18:invalid_meson_inputs")
        else:
            m_pi_f, m_k_f, m_rho_f, m_ks_f = float(m_pi), float(m_k), float(m_rho), float(m_kstar)
            anchor_ok = True
            for lbl, val, exp in (
                ("m_pi_MeV", m_pi_f, M_PI_ISO_MEV),
                ("m_K_MeV", m_k_f, M_K_PDG_MEV),
                ("m_rho_MeV", m_rho_f, M_RHO_MEV_ANCHOR),
                ("m_Kstar_MeV", m_ks_f, M_KSTAR_PDG_MEV),
            ):
                if abs(val - exp) > 1e-9:
                    p1.append(f"C18:pdg_anchor_mismatch:{lbl}({val} vs {exp})")
                    anchor_ok = False
            if anchor_ok:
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


def evaluate_c24(primary: dict[str, Any], *, spec: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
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
        exp_q1, exp_q2 = spec["Q_weak"]
        x1 = _as_float_array(data.get("michel_x_Q1"), min_len=101)
        y1 = _as_float_array(data.get("michel_y_Q1"), min_len=101)
        x2 = _as_float_array(data.get("michel_x_Q2"), min_len=201)
        y2 = _as_float_array(data.get("michel_y_Q2"), min_len=201)
        y_mut = _as_float_array(data.get("mutation_rho0_y_Q2"), min_len=201)
        rho_val = data.get("michel_rho")
        if not is_finite_num(rho_val):
            p1.append(f"C24:missing_or_nonfinite_michel_rho({rho_val})")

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
            else:
                # Bind exact uniform abscissa grids & pointwise Michel / rho=0 templates!
                exp_x1 = np.linspace(0.0, 1.0, exp_q1, dtype=np.float64)
                exp_x2 = np.linspace(0.0, 1.0, exp_q2, dtype=np.float64)
                if np.max(np.abs(x1 - exp_x1)) > 1e-12 or np.max(np.abs(x2 - exp_x2)) > 1e-12:
                    p1.append("C24:abscissa_grid_mismatch")
                if (
                    np.max(np.abs(y1 - (exp_x1**2) * (3.0 - 2.0 * exp_x1))) > 1e-12
                    or np.max(np.abs(y2 - (exp_x2**2) * (3.0 - 2.0 * exp_x2))) > 1e-12
                ):
                    p1.append("C24:michel_integrand_template_mismatch")
                if np.max(np.abs(y_mut - (exp_x2**2) * (3.0 - 3.0 * exp_x2))) > 1e-12:
                    p1.append("C24:rho0_mutation_template_mismatch")

            i1 = _trapezoid_safe(y1, x1)
            i2 = _trapezoid_safe(y2, x2)
            i_mut = _trapezoid_safe(y_mut, x2)
            if i1 is None or i2 is None or i2 <= 1e-15:
                p1.append(f"C24:nonpositive_or_nonfinite_I_michel({i2})")
            else:
                if abs(i2 - i1) >= 1e-6 - EQ_EPS:
                    p1.append(f"C24:michel_Q1_Q2_conv_fail({abs(i2 - i1):.3e})")
                mx_int = _trapezoid_safe(x2 * y2, x2)
                if mx_int is None:
                    p1.append("C24:mean_x_overflow")
                else:
                    mean_x = mx_int / i2
                    f_nu = 1.0 - 0.5 * mean_x
                    if i_mut is None or abs(i_mut) <= 1e-15:
                        p1.append("C24:nonpositive_or_zero_mutation_integral")
                    else:
                        mx_mut = _trapezoid_safe(x2 * y_mut, x2)
                        f_nu_mut = (1.0 - 0.5 * (mx_mut / i_mut)) if mx_mut is not None else math.nan
                        if not math.isfinite(f_nu_mut) or abs(f_nu_mut - 0.65) < 0.02:
                            p1.append(f"C24:non_VA_mutation_failed_to_separate(f_nu_mut={f_nu_mut:.4f})")

                    r_m = (M_E_GEV / M_MU_GEV) ** 2
                    f_phase = 1.0 - 8.0 * r_m + 8.0 * (r_m**3) - (r_m**4) - 12.0 * (r_m**2) * math.log(r_m)
                    qed_corr = 1.0 - (ALPHA_EM / (2.0 * math.pi)) * (math.pi**2 - 6.25)
                    gamma_mu = ((G_F_GEV_INV2**2) * (M_MU_GEV**5) / (96.0 * (math.pi**3))) * i2 * f_phase * qed_corr
                    if gamma_mu <= 0.0 or not math.isfinite(gamma_mu):
                        p1.append("C24:nonpositive_gamma_mu")
                    else:
                        tau_mu_us = (HBAR_GEV_S / gamma_mu) * 1e6
                        tau_err = abs(tau_mu_us - TAU_MU_PDG_US) / TAU_MU_PDG_US
                        scalars["C24_I_michel_Q2"] = i2
                        scalars["C24_neutral_nu_frac"] = f_nu
                        scalars["C24_tau_mu_us"] = tau_mu_us
                        scalars["C24_tau_mu_rel_err"] = tau_err

                        if is_finite_num(rho_val) and abs(float(rho_val) - 0.75) > 1e-12:
                            phys_fail.append(f"C24:michel_rho_miss({rho_val})")
                        if abs(i2 - 0.5) >= 1e-6 - EQ_EPS:
                            phys_fail.append(f"C24:I_michel_miss({i2:.8f})")
                        if abs(f_nu - 0.65) >= 1e-6 - EQ_EPS:
                            phys_fail.append(f"C24:neutral_nu_frac_miss({f_nu:.8f})")
                        if tau_err >= 1e-3 - EQ_EPS:
                            phys_fail.append(f"C24:tau_mu_err({tau_err:.4e})")

    return _resolve_verdict("C24", p1, p2, phys_fail), scalars


def _exact_fermi_integrand(x: np.ndarray) -> np.ndarray:
    x0 = DELTA_M_NP_MEV / M_E_MEV
    p = np.sqrt(np.maximum(x * x - 1.0, 0.0))
    y = np.zeros_like(x)
    y[0] = 2.0 * math.pi * ALPHA_EM * ((x0 - 1.0) ** 2)
    mask = p > 1e-12
    eta = 2.0 * math.pi * ALPHA_EM / (p[mask] / x[mask])
    y[mask] = x[mask] * p[mask] * ((x0 - x[mask]) ** 2) * (eta / (-np.expm1(-eta)))
    return y


def evaluate_c25(primary: dict[str, Any], *, spec: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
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
        exp_q1, exp_q2 = spec["Q_weak"]
        x1 = _as_float_array(data.get("fermi_x_Q1"), min_len=101)
        y1 = _as_float_array(data.get("fermi_y_Q1"), min_len=101)
        x2 = _as_float_array(data.get("fermi_x_Q2"), min_len=201)
        y2 = _as_float_array(data.get("fermi_y_Q2"), min_len=201)
        if any(arr is None for arr in (x1, y1, x2, y2)) or len(x1) != len(y1) or len(x2) != len(y2):
            p1.append("C25:invalid_fermi_arrays")
        else:
            x0 = DELTA_M_NP_MEV / M_E_MEV
            if len(x1) != exp_q1 or len(x2) != exp_q2:
                p1.append(f"C25:quad_grid_mismatch({len(x1)},{len(x2)} vs {exp_q1},{exp_q2})")
            elif np.any(np.diff(x1) <= 0.0) or np.any(np.diff(x2) <= 0.0):
                p1.append("C25:nonincreasing_fermi_abscissae")
            else:
                exp_x1 = np.linspace(1.0, x0, exp_q1, dtype=np.float64)
                exp_x2 = np.linspace(1.0, x0, exp_q2, dtype=np.float64)
                if np.max(np.abs(x1 - exp_x1)) > 1e-12 or np.max(np.abs(x2 - exp_x2)) > 1e-12:
                    p1.append("C25:fermi_abscissa_grid_mismatch")
                y0_exact = 2.0 * math.pi * ALPHA_EM * ((x0 - 1.0) ** 2)
                if abs(float(y2[0]) - y0_exact) / y0_exact >= 1e-6 or abs(float(y1[0]) - y0_exact) / y0_exact >= 1e-6:
                    p1.append(f"C25:coulomb_endpoint_mismatch({float(y2[0]):.6e} vs {y0_exact:.6e})")
                if (
                    np.max(np.abs(y1 - _exact_fermi_integrand(exp_x1))) > 1e-11
                    or np.max(np.abs(y2 - _exact_fermi_integrand(exp_x2))) > 1e-11
                ):
                    p1.append("C25:fermi_integrand_template_mismatch")

            f1 = _trapezoid_safe(y1, x1)
            f2 = _trapezoid_safe(y2, x2)
            # Guard f2 <= 0 strictly BEFORE calling _beta_obs (ZERO ZeroDivisionError!)
            if f1 is None or f2 is None or f2 <= 1e-15:
                p1.append(f"C25:nonpositive_or_nonfinite_fermi_integral(f1={f1},f2={f2})")
            else:
                if abs(f2 - f1) / f2 >= 1e-4 - EQ_EPS:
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
                    if abs(g_cl - G_A_P282_CLASSICAL) > 1e-9 or p282_disc.get("wrong_sign_disclosed") is not True:
                        p1.append(f"C25:p282_classical_gA_disclosure_incomplete(gA={g_cl})")
                    else:
                        tau_cl, ae_cl = _beta_obs(g_cl)
                        scalars["C25_p282_classical_tau_n_s"] = tau_cl
                        scalars["C25_p282_classical_A_e"] = ae_cl
                        if ae_cl <= 0.0:
                            p1.append(f"C25:p282_classical_gA_sign_fail(Ae={ae_cl:.4f})")

                g_a_ref = data.get("g_A_pdg_ref")
                if not is_finite_num(g_a_ref) or abs(float(g_a_ref) - G_A_PDG) > 1e-9:
                    p1.append(f"C25:gA_pdg_ref_mismatch({g_a_ref})")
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
# Master Evaluator (Strict P1 -> P2 -> P3 -> P4 Precedence & Per-Row Scoping)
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

    spec = _get_spec(mode)

    global_p1: list[str] = []
    if not isinstance(primary, dict):
        global_p1.append("primary:missing_or_not_dict")
    else:
        if primary.get("schema_version") != SCHEMA_VERSION:
            global_p1.append(f"primary:schema_version_mismatch({primary.get('schema_version')})")
        p_mode = primary.get("mode")
        if p_mode != mode:
            global_p1.append(f"primary:mode_mismatch({p_mode!r} vs {mode!r})")

    # Separate genuinely shared archive receipt errors from G6-only payload schema errors!
    shared_receipt_p2: list[str] = list(receipt_errors or [])
    g6_payload_p2: list[str] = []
    if not isinstance(g6, dict):
        g6_payload_p2.append("g6:missing_or_not_dict")
    else:
        if g6.get("schema_version") != SCHEMA_VERSION:
            g6_payload_p2.append(f"g6:schema_version_mismatch({g6.get('schema_version')})")
        g_mode = g6.get("mode")
        if g_mode != mode:
            g6_payload_p2.append(f"g6:mode_mismatch({g_mode!r} vs {mode!r})")

    target_reports: dict[str, dict[str, Any]] = {}
    all_scalars: dict[str, Any] = {}

    if global_p1:
        for t in ALL_TARGETS:
            t_p2 = list(shared_receipt_p2) + (list(g6_payload_p2) if t in G6_TARGETS else [])
            target_reports[t] = _resolve_verdict(t, list(global_p1), t_p2, [])
    else:
        g6_use = g6 if not g6_payload_p2 else None
        evaluators = {
            "7a": lambda: evaluate_7a(primary, g6_use, spec=spec),
            "7b": lambda: evaluate_7b(primary, g6_use, spec=spec),
            "22a": lambda: evaluate_22a(primary, g6_use, spec=spec),
            "22b": lambda: evaluate_22b(primary, spec=spec),
            "C12": lambda: evaluate_c12(primary),
            "C18": lambda: evaluate_c18(primary, spec=spec),
            "C24": lambda: evaluate_c24(primary, spec=spec),
            "C25": lambda: evaluate_c25(primary, spec=spec),
        }
        for t in ALL_TARGETS:
            rep, sc = evaluators[t]()
            extra_p2 = list(shared_receipt_p2) + (list(g6_payload_p2) if t in G6_TARGETS else [])
            if extra_p2:
                rep = _resolve_verdict(
                    t,
                    list(rep["reasons"]["p1"]),
                    list(rep["reasons"]["p2"]) + extra_p2,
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

    shared_sum_errs: list[str] = []
    per_target_sum_errs: dict[str, list[str]] = {t: [] for t in ALL_TARGETS}
    if summary_checked:
        if summary_load_error is not None:
            shared_sum_errs.append(summary_load_error)
        else:
            shared_sum_errs, per_target_sum_errs = verify_summary_payload(summary, base_res)

    all_sum_errs = list(shared_sum_errs) + [e for t in ALL_TARGETS for e in per_target_sum_errs[t]]
    if all_sum_errs:
        base_res["summary_mismatches"] = all_sum_errs
        for t in ALL_TARGETS:
            t_extra = list(shared_sum_errs) + list(per_target_sum_errs[t])
            if t_extra:
                rep = target_reports[t]
                target_reports[t] = _resolve_verdict(
                    t,
                    list(rep["reasons"]["p1"]),
                    list(rep["reasons"]["p2"]) + t_extra,
                    list(rep["reasons"]["p4"]),
                )
        base_res["targets"] = target_reports

    base_res["summary_match_ok"] = len(all_sum_errs) == 0 and len(receipt_errors or []) == 0
    return base_res


# ---------------------------------------------------------------------------
# 100% Synthetic/Disjoint Fixture Generator (ZERO Real Held-Out Evaluations!)
# ---------------------------------------------------------------------------
SYNTH_ARCHIVE_COMMIT = "a" * 40
SYNTH_PIN = "b" * 40
SYNTH_SOLITONS_SHA = "c" * 64
SYNTH_LAUNCH_UTC = "2026-12-28T01:00:00Z"
SYNTH_UUID_1 = "11111111-1111-4111-8111-111111111111"
SYNTH_UUID_2 = "22222222-2222-4222-8222-222222222222"


def _make_receipt(prim_bytes: bytes, g6_bytes: bytes, solver_pin: str = SYNTH_PIN, archive_commit: str = SYNTH_ARCHIVE_COMMIT) -> dict[str, Any]:
    return {
        "archive_commit": archive_commit,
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


def _make_panels(total_re: float, total_im: float = 0.0, n_panels: int = 16, *, collar_first: bool = False) -> tuple[list[float], list[float]]:
    if collar_first:
        # Panel 0 = pure-SU(2) outer collar (~1e-13); remaining n_panels - 1 = inner cap
        n_cap = n_panels - 1
        base_re = total_re / n_cap
        base_im = total_im / n_cap
        re_list = [2.4e-13] + [base_re + (1e-6 if i % 2 == 0 else -1e-6) for i in range(n_cap)]
        im_list = [0.0] + [base_im for _ in range(n_cap)]
        return re_list, im_list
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
    n_panels: int = 16,
    *,
    collar_first: bool = False,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    re_p, im_p = _make_panels(total_re, total_im, n_panels=n_panels, collar_first=collar_first)
    d: dict[str, Any] = {
        "complete": True,
        "incomplete": False,
        "nonfinite_at": None,
        "launch_utc": SYNTH_LAUNCH_UTC,
        "attempt_id": SYNTH_UUID_1,
        "N_c": n_c,
        "grid_N": grid_n,
        "box_L": box_l,
        "h": box_l / grid_n,
        "spatial_order": 4,
        "Q_tau": 32,
        "Q_sigma": 32,
        "seam_split_ok": True,
        "panel_integrals_re": re_p,
        "panel_integrals_im": im_p,
    }
    if extra:
        d.update(extra)
    return d


def _make_synthetic_linear_bracket(r_star: float, r_hat: float, v_reg: float, f_val: float) -> dict[str, float]:
    """Purely synthetic algebraic bracket (ZERO hanging-string quadrature solver!)."""
    dr = 1e-4
    return {
        "r_star": r_star,
        "R_hat": r_hat,
        "V_reg": v_reg,
        "R_minus": r_hat - dr,
        "V_minus": v_reg - f_val * dr,
        "R_plus": r_hat + dr,
        "V_plus": v_reg + f_val * dr,
    }


def _make_synthetic_flux_profile(n_pts: int, *, init_nodes: int, bvp_tol: float) -> dict[str, Any]:
    """Purely synthetic analytic profile satisfying BOTH inner Robin BCs, outer BCs, and pi integral (ZERO BPS solver!)."""
    t = np.linspace(0.0, 1.0, n_pts, dtype=np.float64)
    r = 1e-4 + (16.0 - 1e-4) * (np.sinh(3.5 * t) / np.sinh(3.5))
    k = 0.85
    f = np.tanh(k * r)
    a = 1.0 - np.exp(-0.4 * r * r)
    ap = 0.8 * r * np.exp(-0.4 * r * r)
    rest = 0.5 * (ap / r) ** 2 + 0.5 * ((1.0 - a) * f / r) ** 2 + 0.125 * ((f * f - 1.0) ** 2)
    i_rest = _trapezoid_safe(r * rest, r)
    assert i_rest is not None
    fp0 = (k / (np.cosh(k * r) ** 2)) * np.exp(-2.0 * r * r)
    bump = (r**3) * np.exp(-0.8 * r * r)
    aa = _trapezoid_safe(r * 0.5 * bump * bump, r)
    bb = _trapezoid_safe(r * fp0 * bump, r)
    cc_0 = _trapezoid_safe(r * 0.5 * fp0 * fp0, r)
    assert aa is not None and bb is not None and cc_0 is not None
    cc = cc_0 + i_rest - 0.5
    c_scale = (-bb + math.sqrt(bb * bb - 4.0 * aa * cc)) / (2.0 * aa)
    fp = fp0 + c_scale * bump
    return {
        "kappa_GL": 1.0,
        "M_points": n_pts,
        "bvp_init_nodes": init_nodes,
        "bvp_final_nodes": init_nodes,
        "bvp_tol": bvp_tol,
        "r": r.tolist(),
        "f": f.tolist(),
        "fp": fp.tolist(),
        "a": a.tolist(),
        "ap": ap.tolist(),
    }


_CLEAN_PAIR_CACHE: tuple[dict[str, Any], dict[str, Any]] | None = None


def _make_clean_pair() -> tuple[dict[str, Any], dict[str, Any]]:
    """Build 100% synthetic/disjoint fixture pair on _FIXTURE_TOY_SPEC (zero real U=10 / M=1500/3000 / SL=200/400 / Q=1501/3001!)."""
    global _CLEAN_PAIR_CACHE
    if _CLEAN_PAIR_CACHE is not None:
        return copy.deepcopy(_CLEAN_PAIR_CACHE[0]), copy.deepcopy(_CLEAN_PAIR_CACHE[1])

    spec = _FIXTURE_TOY_SPEC
    pi = math.pi
    prov = {
        "complete": True,
        "incomplete": False,
        "nonfinite_at": None,
        "launch_utc": SYNTH_LAUNCH_UTC,
        "attempt_id": SYNTH_UUID_2,
    }

    def _rel(b_tgt: int, n_g: int, e2: float, e4: float, e0: float, ew: float, ew_vir: float) -> dict[str, Any]:
        et = e2 + e4 + e0 + ew
        return {
            **prov,
            "B_target": b_tgt,
            "B_tet": float(b_tgt) - 1e-4,
            "B_tet_tapered": float(b_tgt) - 1e-4,
            "E_tot": et,
            "E2": e2,
            "E4": e4,
            "E0": e0,
            "Ew": ew,
            "Ew_vir": ew_vir,
            "virial_residual": (e2 - e4 + 3.0 * e0 + ew_vir) / et,
            "grid_N": n_g,
            "box_L": 4.8,
            "h": 4.8 / n_g,
        }

    relax = {
        "R1_B1": _rel(1, 96, 8.0889, 3.1958, 0.43895, 2.8360, -6.2112),
        "R2_B1": _rel(1, 128, 8.0889, 3.1958, 0.43895, 2.8360, -6.2111),
        "R1_B2": _rel(2, 96, 15.6828, 5.9949, 0.9267, 5.2489, -12.4700),
        "R2_B2": _rel(2, 128, 15.6829, 5.9949, 0.92675, 5.2488, -12.4699),
    }

    runs_7a = {
        "7a_R1_rot_2pi": _make_wzw_run(3.0 * pi - 0.004, 1e-5, 3, 96, 4.8, 16, extra={"min_one_plus_qrel0": 0.82}),
        "7a_R2_rot_2pi": _make_wzw_run(3.0 * pi - 0.0012, 5e-6, 3, 128, 4.8, 16, extra={"min_one_plus_qrel0": 0.84}),
        "7a_R2Q2_rot_2pi": _make_wzw_run(3.0 * pi - 0.0008, 3e-6, 3, 128, 4.8, 16, extra={"Q_tau": 48, "Q_sigma": 48, "min_one_plus_qrel0": 0.84}),
        "7a_R1_rot_4pi": _make_wzw_run(6.0 * pi - 0.006, 1e-5, 3, 96, 4.8, 16, extra={"min_one_plus_qrel0": 0.81}),
        "7a_R2_rot_4pi": _make_wzw_run(6.0 * pi - 0.002, 5e-6, 3, 128, 4.8, 16, extra={"min_one_plus_qrel0": 0.83}),
        "7a_R1_rot_2pi_B2": _make_wzw_run(6.0 * pi - 0.007, 1e-5, 3, 96, 4.8, 16, extra={"min_one_plus_qrel0": 0.68}),
        "7a_R2_rot_2pi_B2": _make_wzw_run(6.0 * pi - 0.0025, 6e-6, 3, 128, 4.8, 16, extra={"min_one_plus_qrel0": 0.70}),
        "7a_R2_rot_2pi_Nc2": _make_wzw_run(2.0 * pi - 0.0009, 4e-6, 2, 128, 4.8, 16, extra={"min_one_plus_qrel0": 0.84}),
        "7a_R2_rot_2pi_B0": _make_wzw_run(1.2e-5, 1e-6, 3, 128, 4.8, 16, extra={"min_one_plus_qrel0": 1.98}),
        "7a_R2_rot_2pi_rev": _make_wzw_run(-(3.0 * pi - 0.0012), -5e-6, 3, 128, 4.8, 16, extra={"min_one_plus_qrel0": 0.84}),
        "7a_R2_rot_2pi_asym": _make_wzw_run(
            3.0 * pi - 0.0018, 6e-6, 3, 128, 4.8, 16, extra={"min_one_plus_qrel0": 0.62, "spatial_iso_l2_mismatch": 0.19}
        ),
    }
    g6_7a_extra = {
        "spatial_order": 6,
        "Q_g6": spec["Q_g6"],
        "Q_g6_collar_t": spec["Q_g6_collar_t"],
        "Q_g6_collar_s": spec["Q_g6_collar_s"],
        "collar_gamma_abs": 2.4e-13,
    }
    g6_7a = {
        "7a_G6_rot_2pi": _make_wzw_run(3.0 * pi - 0.0032, 4e-6, 3, 96, 4.8, 7, collar_first=True, extra=dict(g6_7a_extra)),
        "7a_G6_rot_4pi": _make_wzw_run(6.0 * pi - 0.0051, 5e-6, 3, 96, 4.8, 7, collar_first=True, extra=dict(g6_7a_extra)),
        "7a_G6_rot_2pi_B2": _make_wzw_run(6.0 * pi - 0.0062, 6e-6, 3, 96, 4.8, 7, collar_first=True, extra=dict(g6_7a_extra)),
    }

    halo_q1 = {"d_sep": 1.60, "r_eff": 1.30, "Q_tau_ann2": 16, "Q_sigma_ann2": 8}
    halo_q2 = {"d_sep": 1.60, "r_eff": 1.30, "Q_tau": 48, "Q_sigma": 48, "Q_tau_ann2": 24, "Q_sigma_ann2": 12}
    runs_7b = {
        "7b_R1_exch_1": _make_wzw_run(3.0 * pi - 0.0045, 1e-5, 3, 96, 6.4, 16, extra=dict(halo_q1)),
        "7b_R2_exch_1": _make_wzw_run(3.0 * pi - 0.0014, 5e-6, 3, 128, 6.4, 16, extra=dict(halo_q1)),
        "7b_R2Q2_exch_1": _make_wzw_run(3.0 * pi - 0.0009, 3e-6, 3, 128, 6.4, 16, extra=dict(halo_q2)),
        "7b_R2_exch_2": _make_wzw_run(6.0 * pi - 0.0028, 6e-6, 3, 128, 6.4, 16, extra=dict(halo_q1)),
        "7b_R2_backtrack": _make_wzw_run(2.1e-5, 1e-6, 3, 128, 6.4, 16, extra=dict(halo_q1)),
        "7b_R2_exch_Nc2": _make_wzw_run(2.0 * pi - 0.0010, 4e-6, 2, 128, 6.4, 16, extra=dict(halo_q1)),
        "7b_R2_exch_altfill": _make_wzw_run(9.0 * pi - 0.0019, 6e-6, 3, 128, 6.4, 16, extra=dict(halo_q1)),
    }
    g6_7b_extra = {
        "d_sep": 1.60,
        "r_eff": 1.30,
        "spatial_order": 6,
        "Q_g6": spec["Q_g6"],
        "Q_g6_ann2_t": spec["Q_g6_ann2_t"],
        "Q_g6_ann2_s": spec["Q_g6_ann2_s"],
        "annulus2_l1_leakage": 1.8e-12,
    }
    g6_7b = {
        "7b_G6_exch_1": _make_wzw_run(3.0 * pi - 0.0036, 4e-6, 3, 96, 6.4, 8, extra=dict(g6_7b_extra)),
        "7b_G6_backtrack": _make_wzw_run(1.5e-5, 1e-6, 3, 96, 6.4, 8, extra=dict(g6_7b_extra)),
    }

    # Part B 22a: Purely synthetic algebraic brackets on toy U = 7.0 (ZERO Wilson quadrature solver!)
    u_toy = spec["U_uv"]
    coul_rs = spec["coul_rstar"]
    coul_R_vals = (0.62, 0.57, 0.53)
    coul_q2 = []
    for i, rs in enumerate(coul_rs):
        rat = _finite_u_cigar_coulomb_ratio(rs, u_toy)
        assert rat is not None
        rh = coul_R_vals[i]
        fv = rat * C_ADS_EXACT / (rh * rh)
        coul_q2.append(_make_synthetic_linear_bracket(rs, rh, -1.5 - 0.2 * i, fv))
    coul_q1 = copy.deepcopy(coul_q2)

    ir_R_vals = (3.50, 3.50 + LN10_OVER_SQRT5, 3.50 + 2.0 * LN10_OVER_SQRT5)
    ir_q2 = []
    for i, eps in enumerate(IR_EPS_GRID):
        fv = 1.0 + 2.0 * eps + eps * eps
        ir_q2.append(_make_synthetic_linear_bracket(1.0 + eps, ir_R_vals[i], 2.5 + float(i) * LN10_OVER_SQRT5, fv))
    ir_q1 = copy.deepcopy(ir_q2)

    pure_ads_rows = []
    for idx, rh in enumerate(sorted(list(coul_R_vals) + list(ir_R_vals))):
        f_ads = C_ADS_EXACT / (rh * rh)
        pure_ads_rows.append(_make_synthetic_linear_bracket(0.2 + 0.1 * idx, rh, -C_ADS_EXACT / rh, f_ads))

    g6b_cigar = []
    for row in coul_q2 + ir_q2:
        fv = (row["V_plus"] - row["V_minus"]) / (row["R_plus"] - row["R_minus"])
        s0_c = 0.4 * math.acosh(fv ** 1.25)
        f_exact_s0 = math.cosh(2.5 * s0_c) ** 0.8
        g6b_cigar.append({"R_hat": row["R_hat"], "s0": s0_c, "V_reg": row["V_reg"] + 2e-8, "F_bvp": f_exact_s0, "F_area_fd_check": f_exact_s0 + 1e-9})
    g6b_ads = []
    for row in pure_ads_rows:
        fv = (row["V_plus"] - row["V_minus"]) / (row["R_plus"] - row["R_minus"])
        s0_a = 0.5 * math.log(fv)
        f_exact_s0 = math.exp(2.0 * s0_a)
        g6b_ads.append({"R_hat": row["R_hat"], "s0": s0_a, "V_reg": row["V_reg"] + 2e-8, "F_bvp": f_exact_s0, "F_area_fd_check": f_exact_s0 + 1e-9})

    # Part B 22b: Purely synthetic analytic profiles on toy M = (120, 240)
    m1_t, m2_t = spec["M_flux"]
    (bi1, bt1), (bi2, bt2) = spec["bvp_solve_specs"]
    flux_m1 = _make_synthetic_flux_profile(m1_t, init_nodes=bi1, bvp_tol=bt1)
    flux_m2 = _make_synthetic_flux_profile(m2_t, init_nodes=bi2, bvp_tol=bt2)

    # Part C 24 & 25: Disjoint toy grids Q = (201, 401)
    q1_w, q2_w = spec["Q_weak"]
    mx1 = np.linspace(0.0, 1.0, q1_w, dtype=np.float64)
    mx2 = np.linspace(0.0, 1.0, q2_w, dtype=np.float64)
    x0 = DELTA_M_NP_MEV / M_E_MEV
    fx1 = np.linspace(1.0, x0, q1_w, dtype=np.float64)
    fx2 = np.linspace(1.0, x0, q2_w, dtype=np.float64)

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
            "lean_toolchain": LEAN_TOOLCHAIN_EXPECTED,
            "verified_live": True,
            "returncode": 0,
            "zero_custom_axioms": True,
            "verified_theorems": [
                "Emergence.Pack2BaryonsSpinMesons.wzw_spin_statistics_signs",
                "Emergence.Pack2BaryonsSpinMesons.su3_gell_mann_okubo_exact",
                "Emergence.Pack4StrongWeakFlavor.anomaly_forces_fractional_quark_hypercharges",
                "Emergence.Pack4StrongWeakFlavor.wu_beta_asymmetry_negative_for_gt_one",
            ],
            "theorem_axioms": {
                "Emergence.Pack2BaryonsSpinMesons.wzw_spin_statistics_signs": ["propext", "Quot.sound"],
                "Emergence.Pack2BaryonsSpinMesons.su3_gell_mann_okubo_exact": ["propext", "Classical.choice", "Quot.sound"],
                "Emergence.Pack4StrongWeakFlavor.anomaly_forces_fractional_quark_hypercharges": ["propext", "Classical.choice", "Quot.sound"],
                "Emergence.Pack4StrongWeakFlavor.wu_beta_asymmetry_negative_for_gt_one": ["propext", "Classical.choice", "Quot.sound"],
            },
        },
        "part_a_7a": {"relaxations": relax, "solitons_npz_sha256": SYNTH_SOLITONS_SHA, "runs": runs_7a},
        "part_a_7b": {"relaxations": {"R1_B1": relax["R1_B1"], "R2_B1": relax["R2_B1"]}, "solitons_npz_sha256": SYNTH_SOLITONS_SHA, "runs": runs_7b},
        "part_b_22a": {
            **prov,
            "U_uv": u_toy,
            "Q_gl_Q1": spec["Q_wilson"][0],
            "Q_gl_Q2": spec["Q_wilson"][1],
            "coulomb_rstar_grid": list(coul_rs),
            "ir_window_Q1": ir_q1,
            "ir_window_Q2": ir_q2,
            "coulomb_window_Q1": coul_q1,
            "coulomb_window_Q2": coul_q2,
            "pure_ads_control": pure_ads_rows,
        },
        "part_b_22b": {
            **prov,
            "m_V_anchor_GeV": M_RHO_MEV_ANCHOR / 1000.0,
            "g_dual": G_DUAL_ANCHOR,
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
            "solved_roots": [["1/6", "-2/3", "1/3"], ["1/6", "1/3", "-2/3"]],
            "exposing_mutations": {
                "drop_u1_cubed_loses_uniqueness": True,
                "cubic_drop_witness": {"Y_Q": "1/6", "Y_u_c": "0", "Y_d_c": "-1/3"},
                "shifted_Y_L_witness": {
                    "Y_L": "-1/3",
                    "Y_Q": "1/9",
                    "Q_u": "11/18",
                    "Q_d": "-7/18",
                    "Q_p": "5/6",
                    "Q_n": "-1/6",
                },
            },
        },
        "part_c_18": {
            **prov,
            "sl_N1": spec["sl_N"][0],
            "sl_N2": spec["sl_N"][1],
            "m_pi_MeV": M_PI_ISO_MEV,
            "m_K_MeV": M_K_PDG_MEV,
            "m_rho_MeV": M_RHO_MEV_ANCHOR,
            "m_Kstar_MeV": M_KSTAR_PDG_MEV,
        },
        "part_c_24": {
            **prov,
            "michel_rho": 0.75,
            "michel_x_Q1": mx1.tolist(),
            "michel_y_Q1": ((mx1**2) * (3.0 - 2.0 * mx1)).tolist(),
            "michel_x_Q2": mx2.tolist(),
            "michel_y_Q2": ((mx2**2) * (3.0 - 2.0 * mx2)).tolist(),
            "mutation_rho0_y_Q2": ((mx2**2) * (3.0 - 3.0 * mx2)).tolist(),
        },
        "part_c_25": {
            **prov,
            "g_A_pdg_ref": G_A_PDG,
            "mutation_g_A_zero": 0.0,
            "p282_classical_gA_disclosure": {"g_A_p282": G_A_P282_CLASSICAL, "wrong_sign_disclosed": True},
            "fermi_x_Q1": fx1.tolist(),
            "fermi_y_Q1": _exact_fermi_integrand(fx1).tolist(),
            "fermi_x_Q2": fx2.tolist(),
            "fermi_y_Q2": _exact_fermi_integrand(fx2).tolist(),
        },
    }

    g6 = {
        "schema_version": SCHEMA_VERSION,
        "mode": "registered",
        "solitons_npz_sha256": SYNTH_SOLITONS_SHA,
        "aborted_attempts": {},
        "supplemental_repeats": {},
        "equation_to_code_audit": {
            **prov,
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
            "U_uv": u_toy,
            "matched_cigar_points": g6b_cigar,
            "matched_pure_ads_points": g6b_ads,
        },
    }

    _CLEAN_PAIR_CACHE = (copy.deepcopy(primary), copy.deepcopy(g6))
    return primary, g6


# ---------------------------------------------------------------------------
# Targeted Single-Fault Mutation & CLI Fixture Suite (68 Fixtures)
# ---------------------------------------------------------------------------
def run_fixtures() -> int:
    passed = 0
    total = 0

    def check(name: str, report: dict[str, Any], target: str, expected_prio: int, expected_verdict: str, extra_pred=None) -> None:
        nonlocal passed, total
        total += 1
        tr = report["targets"][target]
        # Every report MUST serialize cleanly via strict_json_dumps (zero NaN/Inf!)
        try:
            strict_json_dumps(report)
            json_ok = True
        except ValueError:
            json_ok = False
        ok = json_ok and tr["priority"] == expected_prio and tr["verdict"] == expected_verdict and (extra_pred is None or bool(extra_pred(report)))
        status = "PASS" if ok else "FAIL"
        print(f"  [{status}] {name:52s} [{target:3s}] -> P{tr['priority']} {tr['verdict']}")
        if not ok:
            print(f"         expected=P{expected_prio} {expected_verdict!r} json_ok={json_ok} detail={tr}")
        else:
            passed += 1

    with _fixture_toy_spec_ctx():
        # 01. Clean full .json.gz CLI roundtrip -> all 8 targets P3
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
            with redirect_stdout(io.StringIO()):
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
                and r["archive_binding"]["archive_commit"] == SYNTH_ARCHIVE_COMMIT
                and all(r["targets"][t]["priority"] == 3 for t in ALL_TARGETS)
                and r["targets"]["C25"]["verdict"] == VERDICT_P3_COMPAT
            ),
        )

        # 02. 7a wrong fermion sign (+1, G6 agrees) -> 7a P4, 7b stays P3
        p, g = _make_clean_pair()
        for k in ("7a_R1_rot_2pi", "7a_R2_rot_2pi", "7a_R2Q2_rot_2pi", "7a_R2_rot_2pi_asym"):
            p["part_a_7a"]["runs"][k]["panel_integrals_re"], p["part_a_7a"]["runs"][k]["panel_integrals_im"] = _make_panels(2.0 * math.pi, 1e-6, 16)
        g["g6a_7a_runs"]["7a_G6_rot_2pi"]["panel_integrals_re"], g["g6a_7a_runs"]["7a_G6_rot_2pi"]["panel_integrals_im"] = _make_panels(2.0 * math.pi, 1e-6, 7, collar_first=True)
        p["part_a_7a"]["runs"]["7a_R2_rot_2pi_rev"]["panel_integrals_re"], p["part_a_7a"]["runs"]["7a_R2_rot_2pi_rev"]["panel_integrals_im"] = _make_panels(-2.0 * math.pi, -1e-6, 16)
        check("02_7a_wrong_sign_bosonic_p4_isolated", evaluate_m13_12(p, g), "7a", 4, VERDICT_P4, lambda r: r["targets"]["7b"]["priority"] == 3)

        # 03. 7a tampered virial_residual & forged B_target=0 relaxation -> P1
        p, g = _make_clean_pair()
        p["part_a_7a"]["relaxations"]["R2_B1"]["virial_residual"] = 0.0
        r03a = evaluate_m13_12(p, g)
        p2, g2 = _make_clean_pair()
        p2["part_a_7a"]["relaxations"]["R1_B1"] = {"B_target": 0, "B_tet": 0.0, "virial_residual": 0.0}
        r03b = evaluate_m13_12(p2, g2)
        check("03_7a_relax_virial_tamper_and_fake_B0_p1", r03a, "7a", 1, VERDICT_P1, lambda r: r03b["targets"]["7a"]["priority"] == 1)

        # 04. 7a relaxation B_tet_tapered fail -> P1
        p, g = _make_clean_pair()
        p["part_a_7a"]["relaxations"]["R1_B2"]["B_tet_tapered"] = 1.995
        check("04_7a_relax_B_tet_tapered_fail_p1", evaluate_m13_12(p, g), "7a", 1, VERDICT_P1)

        # 05. 7a antipode clearance violation -> P1
        p, g = _make_clean_pair()
        p["part_a_7a"]["runs"]["7a_R2_rot_2pi"]["min_one_plus_qrel0"] = 0.20
        check("05_7a_antipode_lift_fail_p1", evaluate_m13_12(p, g), "7a", 1, VERDICT_P1)

        # 06. 7a seam_split_ok == False -> P1
        p, g = _make_clean_pair()
        p["part_a_7a"]["runs"]["7a_R2_rot_2pi"]["seam_split_ok"] = False
        check("06_7a_seam_split_false_p1", evaluate_m13_12(p, g), "7a", 1, VERDICT_P1)

        # 07. 7a imaginary leakage + Im=-1000 overflow guard (NO OverflowError!) -> P1
        p, g = _make_clean_pair()
        p["part_a_7a"]["runs"]["7a_R2Q2_rot_2pi"]["panel_integrals_im"] = [-1000.0 / 16.0] * 16
        check("07_7a_imag_neg1000_no_overflow_p1", evaluate_m13_12(p, g), "7a", 1, VERDICT_P1)

        # 08. Neumaier sum overflow [1e308, 1e308] (NO NaN in strict_json_dumps!) -> P1
        p, g = _make_clean_pair()
        p["part_a_7a"]["runs"]["7a_R2_rot_2pi"]["panel_integrals_re"] = [1e308] * 16
        check("08_neumaier_overflow_1e308_no_nan_p1", evaluate_m13_12(p, g), "7a", 1, VERDICT_P1, lambda r: any("panel_sum_overflow" in s for s in r["targets"]["7a"]["reasons"]["p1"]))

        # 09. grid_N = 0 in G6 (NO ZeroDivisionError!) -> P2
        p, g = _make_clean_pair()
        g["g6a_7b_runs"]["7b_G6_exch_1"]["grid_N"] = 0
        check("09_g6_grid_N_zero_no_zerodiv_p2", evaluate_m13_12(p, g), "7b", 2, VERDICT_P2)

        # 10. 1-panel exchange rejected (panel count != 16 / != 8) -> P1 & P2
        p, g = _make_clean_pair()
        p["part_a_7b"]["runs"]["7b_R2_exch_1"]["panel_integrals_re"] = [3.0 * math.pi]
        p["part_a_7b"]["runs"]["7b_R2_exch_1"]["panel_integrals_im"] = [0.0]
        r10a = evaluate_m13_12(p, g)
        p2, g2 = _make_clean_pair()
        g2["g6a_7b_runs"]["7b_G6_exch_1"]["panel_integrals_re"] = [3.0 * math.pi]
        g2["g6a_7b_runs"]["7b_G6_exch_1"]["panel_integrals_im"] = [0.0]
        r10b = evaluate_m13_12(p2, g2)
        check("10_one_panel_exchange_rejected_p1_p2", r10a, "7b", 1, VERDICT_P1, lambda r: r10b["targets"]["7b"]["priority"] == 2)

        # 11. G6A_rot tampered cached collar_gamma_abs vs raw panel[0] -> P2
        p, g = _make_clean_pair()
        g["g6a_7a_runs"]["7a_G6_rot_2pi"]["panel_integrals_re"][0] = 5e-5  # raw panel 0 leaks!
        g["g6a_7a_runs"]["7a_G6_rot_2pi"]["collar_gamma_abs"] = 0.0         # cached lies!
        check("11_g6a_rot_raw_panel0_collar_tamper_p2", evaluate_m13_12(p, g), "7a", 2, VERDICT_P2, lambda r: any("collar_cached_vs_raw_panel0_mismatch" in s for s in r["targets"]["7a"]["reasons"]["p2"]))

        # 12. G6A wrong N_c=2 on N_c=3 run rejected -> P2
        p, g = _make_clean_pair()
        g["g6a_7b_runs"]["7b_G6_exch_1"]["N_c"] = 2
        check("12_g6a_wrong_Nc2_rejected_p2", evaluate_m13_12(p, g), "7b", 2, VERDICT_P2)

        # 13. Soliton NPZ SHA-256 mismatch between primary and G6 -> P2
        p, g = _make_clean_pair()
        g["solitons_npz_sha256"] = "d" * 64
        check("13_solitons_npz_sha256_mismatch_p2", evaluate_m13_12(p, g), "7a", 2, VERDICT_P2, lambda r: r["targets"]["7b"]["priority"] == 2)

        # 14. 7a 4pi, B=2, Nc=2, B=0, rev, asym, conv controls -> P1
        for idx_c, (cname, mut_fn) in enumerate([
            ("14_7a_4pi_control_fail_p1", lambda p: p["part_a_7a"]["runs"]["7a_R2_rot_4pi"].__setitem__("panel_integrals_re", _make_panels(5.0 * math.pi)[0])),
            ("15_7a_b2_deuteron_control_fail_p1", lambda p: p["part_a_7a"]["runs"]["7a_R2_rot_2pi_B2"].__setitem__("panel_integrals_re", _make_panels(5.0 * math.pi)[0])),
            ("16_7a_nc2_control_fail_p1", lambda p: p["part_a_7a"]["runs"]["7a_R2_rot_2pi_Nc2"].__setitem__("panel_integrals_re", _make_panels(3.0 * math.pi)[0])),
            ("17_7a_b0_polar_nonzero_p1", lambda p: p["part_a_7a"]["runs"]["7a_R2_rot_2pi_B0"].__setitem__("panel_integrals_re", _make_panels(0.005)[0])),
            ("18_7a_reversal_sign_flip_fail_p1", lambda p: p["part_a_7a"]["runs"]["7a_R2_rot_2pi_rev"].__setitem__("panel_integrals_re", _make_panels(3.0 * math.pi - 0.0012)[0])),
            ("19_7a_fake_isorotation_asym_fail_p1", lambda p: p["part_a_7a"]["runs"]["7a_R2_rot_2pi_asym"].__setitem__("spatial_iso_l2_mismatch", 0.01)),
            ("20_7a_conv_R1_R2_fail_p1", lambda p: p["part_a_7a"]["runs"]["7a_R1_rot_2pi"].__setitem__("panel_integrals_re", _make_panels(3.0 * math.pi - 0.03)[0])),
        ]):
            p, g = _make_clean_pair()
            mut_fn(p)
            check(cname, evaluate_m13_12(p, g), "7a", 1, VERDICT_P1)

        # 21. Primary & G6 null CUDA fallback rejected -> P1 / P2
        p, g = _make_clean_pair()
        p["self_checks"]["cuda_checked"] = False
        p["self_checks"]["cuda_vs_py_err"] = None
        check("21_primary_null_cuda_fallback_p1", evaluate_m13_12(p, g), "7a", 1, VERDICT_P1, lambda r: r["targets"]["7b"]["priority"] == 1)

        p, g = _make_clean_pair()
        g["equation_to_code_audit"]["cuda_checked"] = False
        g["equation_to_code_audit"]["cuda_vs_py_err"] = None
        check("22_g6_null_cuda_fallback_p2", evaluate_m13_12(p, g), "7a", 2, VERDICT_P2, lambda r: r["targets"]["7b"]["priority"] == 2)

        # 23. 7a G6 opposite side of R1 0.02 gate limit -> P2
        p, g = _make_clean_pair()
        p["part_a_7a"]["runs"]["7a_R1_rot_2pi"]["panel_integrals_re"], _ = _make_panels(3.0 * math.pi - 0.018)
        g["g6a_7a_runs"]["7a_G6_rot_2pi"]["panel_integrals_re"], _ = _make_panels(3.0 * math.pi - 0.022, 0.0, 7, collar_first=True)
        check("23_7a_g6_opposite_side_limit_p2", evaluate_m13_12(p, g), "7a", 2, VERDICT_P2)

        # 24. Lean 4 receipt live check & nonstandard axiom rejected -> P2
        p, g = _make_clean_pair()
        p["lean_receipt"]["theorem_axioms"]["Emergence.Pack2BaryonsSpinMesons.wzw_spin_statistics_signs"] = ["propext", "my_custom_axiom"]
        check("24_lean_nonstandard_axiom_rejected_p2", evaluate_m13_12(p, g), "7a", 2, VERDICT_P2, lambda r: r["targets"]["7b"]["priority"] == 2)

        # 25. 7b wrong exchange sign (+1, G6 agrees) -> P4
        p, g = _make_clean_pair()
        for k in ("7b_R1_exch_1", "7b_R2_exch_1", "7b_R2Q2_exch_1"):
            p["part_a_7b"]["runs"][k]["panel_integrals_re"], _ = _make_panels(2.0 * math.pi)
        p["part_a_7b"]["runs"]["7b_R2_exch_altfill"]["panel_integrals_re"], _ = _make_panels(8.0 * math.pi)
        g["g6a_7b_runs"]["7b_G6_exch_1"]["panel_integrals_re"], _ = _make_panels(2.0 * math.pi, 0.0, 8)
        check("25_7b_wrong_exchange_sign_p4", evaluate_m13_12(p, g), "7b", 4, VERDICT_P4)

        # 26-32. 7b halo, margin, backtrack, altfill, G6 p=3 halo, G6 Ann2 leakage, G6 opposite side
        p, g = _make_clean_pair()
        p["part_a_7b"]["runs"]["7b_R1_exch_1"]["r_eff"] = 1.50
        check("26_7b_stencil_halo_violation_p1", evaluate_m13_12(p, g), "7b", 1, VERDICT_P1)

        p, g = _make_clean_pair()
        p["part_a_7b"]["runs"]["7b_R1_exch_1"]["box_L"] = 6.0
        p["part_a_7b"]["runs"]["7b_R1_exch_1"]["h"] = 6.0 / 96.0
        check("27_7b_box_margin_violation_p1", evaluate_m13_12(p, g), "7b", 1, VERDICT_P1)

        p, g = _make_clean_pair()
        p["part_a_7b"]["runs"]["7b_R2_backtrack"]["panel_integrals_re"], _ = _make_panels(0.25)
        check("28_7b_backtrack_control_fail_p1", evaluate_m13_12(p, g), "7b", 1, VERDICT_P1)

        p, g = _make_clean_pair()
        p["part_a_7b"]["runs"]["7b_R2_exch_altfill"]["panel_integrals_re"], _ = _make_panels(5.0 * math.pi)
        check("29_7b_altfill_topological_fail_p1", evaluate_m13_12(p, g), "7b", 1, VERDICT_P1)

        p, g = _make_clean_pair()
        g["g6a_7b_runs"]["7b_G6_exch_1"]["r_eff"] = 1.42
        check("30_7b_g6_p3_halo_violation_p2", evaluate_m13_12(p, g), "7b", 2, VERDICT_P2)

        p, g = _make_clean_pair()
        g["g6a_7b_runs"]["7b_G6_exch_1"]["annulus2_l1_leakage"] = 5e-6
        check("31_7b_g6_annulus2_leakage_p2", evaluate_m13_12(p, g), "7b", 2, VERDICT_P2)

        p, g = _make_clean_pair()
        p["part_a_7b"]["runs"]["7b_R1_exch_1"]["panel_integrals_re"], _ = _make_panels(3.0 * math.pi - 0.018)
        g["g6a_7b_runs"]["7b_G6_exch_1"]["panel_integrals_re"], _ = _make_panels(3.0 * math.pi - 0.022, 0.0, 8)
        check("32_7b_g6_opposite_side_limit_p2", evaluate_m13_12(p, g), "7b", 2, VERDICT_P2)

        # 33-42. 22a: Q1 negative r_star, Q1->Q2 conv, Q_gl mismatch, pure-AdS fail, IR P4, G6B s0 tamper, G6B area, G6B nonconcave, G6B finite-U parity, G6B pure-AdS non-monotone
        p, g = _make_clean_pair()
        p["part_b_22a"]["ir_window_Q1"][0]["r_star"] = -1.0
        check("33_22a_q1_negative_rstar_rejected_p1", evaluate_m13_12(p, g), "22a", 1, VERDICT_P1)

        p, g = _make_clean_pair()
        row0 = p["part_b_22a"]["ir_window_Q1"][0]
        row0["V_plus"] = row0["V_minus"] + 1.003 * (row0["R_plus"] - row0["R_minus"])
        check("34_22a_q1_q2_conv_fail_p1", evaluate_m13_12(p, g), "22a", 1, VERDICT_P1)

        p, g = _make_clean_pair()
        p["part_b_22a"]["Q_gl_Q2"] = 48
        check("35_22a_wrong_Q_gl_rung_p1", evaluate_m13_12(p, g), "22a", 1, VERDICT_P1)

        p, g = _make_clean_pair()
        last_ads = p["part_b_22a"]["pure_ads_control"][-1]
        last_ads["V_plus"] = last_ads["V_minus"] + 0.50 * (last_ads["R_plus"] - last_ads["R_minus"])
        check("36_22a_pure_ads_false_confinement_p1", evaluate_m13_12(p, g), "22a", 1, VERDICT_P1)

        p, g = _make_clean_pair()
        for tab in ("ir_window_Q1", "ir_window_Q2"):
            for row in p["part_b_22a"][tab]:
                row["V_plus"] = row["V_minus"] + 1.05 * (row["R_plus"] - row["R_minus"])
        s0_105 = 0.4 * math.acosh(1.05 ** 1.25)
        for pt in g["g6b_s_gauge_bvp"]["matched_cigar_points"][3:]:
            pt["s0"] = s0_105
            pt["F_bvp"] = math.cosh(2.5 * s0_105) ** 0.8
            pt["F_area_fd_check"] = pt["F_bvp"]
        check("37_22a_ir_wrong_slope_p4", evaluate_m13_12(p, g), "22a", 4, VERDICT_P4)

        p, g = _make_clean_pair()
        g["g6b_s_gauge_bvp"]["matched_cigar_points"][-1]["F_bvp"] += 0.01  # disagrees with s0!
        check("38_22a_g6b_F_vs_s0_tamper_p2", evaluate_m13_12(p, g), "22a", 2, VERDICT_P2, lambda r: any("F_bvp_vs_s0_tamper" in s for s in r["targets"]["22a"]["reasons"]["p2"]))

        p, g = _make_clean_pair()
        g["g6b_s_gauge_bvp"]["matched_cigar_points"][-1]["V_reg"] += 1e-4
        check("39_22a_g6b_bvp_area_mismatch_p2", evaluate_m13_12(p, g), "22a", 2, VERDICT_P2)

        p, g = _make_clean_pair()
        s0_hi = 0.4 * math.acosh(1.50 ** 1.25)
        g["g6b_s_gauge_bvp"]["matched_cigar_points"][-1]["s0"] = s0_hi
        g["g6b_s_gauge_bvp"]["matched_cigar_points"][-1]["F_bvp"] = math.cosh(2.5 * s0_hi) ** 0.8
        g["g6b_s_gauge_bvp"]["matched_cigar_points"][-1]["F_area_fd_check"] = g["g6b_s_gauge_bvp"]["matched_cigar_points"][-1]["F_bvp"]
        check("40_22a_g6b_nonconcave_F_p2", evaluate_m13_12(p, g), "22a", 2, VERDICT_P2)

        p, g = _make_clean_pair()
        # Perturb G6B Coulomb point by 5e-5 (still inside 3%, but fails 1e-6 finite-U parity!)
        pt0 = g["g6b_s_gauge_bvp"]["matched_cigar_points"][0]
        f_pert = pt0["F_bvp"] * (1.0 + 5e-5)
        s0_p = 0.4 * math.acosh(f_pert ** 1.25)
        pt0["s0"] = s0_p
        pt0["F_bvp"] = math.cosh(2.5 * s0_p) ** 0.8
        pt0["F_area_fd_check"] = pt0["F_bvp"]
        check("41_22a_g6b_finite_U_coul_parity_p2", evaluate_m13_12(p, g), "22a", 2, VERDICT_P2, lambda r: any("opposite_side_coul_finiteU" in s for s in r["targets"]["22a"]["reasons"]["p2"]))

        p, g = _make_clean_pair()
        # Pure-AdS non-strictly-decreasing (equal F at last two points) -> P2
        pa = g["g6b_s_gauge_bvp"]["matched_pure_ads_points"]
        pa[-1]["s0"] = pa[-2]["s0"]
        pa[-1]["F_bvp"] = pa[-2]["F_bvp"]
        pa[-1]["F_area_fd_check"] = pa[-2]["F_area_fd_check"]
        check("42_22a_g6b_pure_ads_not_strictly_decreasing_p2", evaluate_m13_12(p, g), "22a", 2, VERDICT_P2)

        # 43-45. 22b: Bogomol'nyi fail, unrefined bvp_init_nodes, tampered g_dual/m_V anchor
        p, g = _make_clean_pair()
        p["part_b_22b"]["flux_profile_M2"]["fp"] = [1.5 * x for x in p["part_b_22b"]["flux_profile_M2"]["fp"]]
        check("43_22b_flux_tube_bogomolnyi_fail_p1", evaluate_m13_12(p, g), "22b", 1, VERDICT_P1)

        p, g = _make_clean_pair()
        p["part_b_22b"]["flux_profile_M2"]["bvp_init_nodes"] = 121
        p2, g2 = _make_clean_pair()
        p2["part_b_22b"]["flux_profile_M2"]["bvp_tol"] = 1.0
        r44a = evaluate_m13_12(p, g)
        r44b = evaluate_m13_12(p2, g2)
        check("44_22b_bvp_frozen_init_and_tol_enforced_p1", r44a, "22b", 1, VERDICT_P1, lambda r: r44b["targets"]["22b"]["priority"] == 1)

        p, g = _make_clean_pair()
        p["part_b_22b"]["g_dual"] = 5.0
        check("45_22b_g_dual_anchor_tamper_p1", evaluate_m13_12(p, g), "22b", 1, VERDICT_P1)

        # 46-52. Part C: C12 bad root & bad cubic witness, C18 wrong PDG anchor, C24 missing rho (P1) & wrong rho (P4) & template tamper (+eps,-2eps,+eps) & zero-ordinate guard, C25 constant-abscissa / zero-integral / translated grid / missing disclosure
        p, g = _make_clean_pair()
        p["part_c_12"]["Y_u_c"] = "-1/2"
        check("46_partC_row12_anomaly_fail_p4", evaluate_m13_12(p, g), "C12", 4, VERDICT_P4)

        p, g = _make_clean_pair()
        p["part_c_12"]["exposing_mutations"]["cubic_drop_witness"] = {"Y_Q": "1/6", "Y_u_c": "-2/3", "Y_d_c": "1/3"}  # satisfies cubic -> invalid witness!
        check("47_partC_row12_invalid_cubic_witness_p1", evaluate_m13_12(p, g), "C12", 1, VERDICT_P1)

        p, g = _make_clean_pair()
        p["part_c_18"]["m_K_MeV"] = 600.0
        check("48_partC_row18_pdg_anchor_mismatch_p1", evaluate_m13_12(p, g), "C18", 1, VERDICT_P1)

        p, g = _make_clean_pair()
        p["part_c_24"].pop("michel_rho")
        r49a = evaluate_m13_12(p, g)
        p2, g2 = _make_clean_pair()
        p2["part_c_24"]["michel_rho"] = 0.0
        r49b = evaluate_m13_12(p2, g2)
        check("49_partC_row24_missing_rho_p1_wrong_rho_p4", r49a, "C24", 1, VERDICT_P1, lambda r: r49b["targets"]["C24"]["priority"] == 4)

        p, g = _make_clean_pair()
        p["part_c_24"]["michel_y_Q2"][50] += 1e-4
        p["part_c_24"]["michel_y_Q2"][51] -= 2e-4
        p["part_c_24"]["michel_y_Q2"][52] += 1e-4
        check("50_partC_row24_pointwise_integrand_tamper_p1", evaluate_m13_12(p, g), "C24", 1, VERDICT_P1)

        p, g = _make_clean_pair()
        p["part_c_24"]["michel_y_Q2"] = [0.0] * len(p["part_c_24"]["michel_y_Q2"])
        p["part_c_25"]["fermi_x_Q2"] = [1.0] * len(p["part_c_25"]["fermi_x_Q2"])
        r51 = evaluate_m13_12(p, g)
        check("51_c24_zero_y_and_c25_const_x_no_zerodiv_p1", r51, "C24", 1, VERDICT_P1, lambda r: r["targets"]["C25"]["priority"] == 1)

        p, g = _make_clean_pair()
        p["part_c_25"]["fermi_x_Q2"] = [v + 0.1 for v in p["part_c_25"]["fermi_x_Q2"]]
        check("52_partC_row25_translated_grid_rejected_p1", evaluate_m13_12(p, g), "C25", 1, VERDICT_P1)

        p, g = _make_clean_pair()
        p["part_c_25"]["p282_classical_gA_disclosure"]["wrong_sign_disclosed"] = False
        check("53_partC_row25_missing_p282_disclosure_p1", evaluate_m13_12(p, g), "C25", 1, VERDICT_P1)

        # 54-59. Precedence, uncomputed gates, UUID check, metadata-only aborted_attempts allowlist, chronological repeats
        p, g = _make_clean_pair()
        p["part_a_7a"]["runs"]["7a_R2_rot_2pi"]["min_one_plus_qrel0"] = 0.10
        g["equation_to_code_audit"]["uncorrected_bug_exposed"] = True
        check("54_p1_plus_p2_precedence_p1_wins", evaluate_m13_12(p, g, receipt_errors=["receipt_sha256_mismatch:test"]), "7a", 1, VERDICT_P1)

        p, g = _make_clean_pair()
        p["part_a_7a"]["runs"].pop("7a_R2_rot_2pi")
        check("55_missing_primary_sets_G1_G2_false_p1", evaluate_m13_12(p, g), "7a", 1, VERDICT_P1, lambda r: (not r["targets"]["7a"]["gates"]["G1A_7a"]) and (not r["targets"]["7a"]["gates"]["G2A_7a"]))

        p, g = _make_clean_pair()
        p["part_a_7a"]["runs"]["7a_R2_rot_2pi"]["attempt_id"] = "x"
        check("56_non_uuid_attempt_id_x_rejected_p1", evaluate_m13_12(p, g), "7a", 1, VERDICT_P1)

        p, g = _make_clean_pair()
        p["aborted_attempts"] = {
            "7a_R2_rot_2pi": [{
                "hardware_interruption_recovery": True,
                "hardware_interruption_evidence": "NVIDIA ECC uncorrectable reset dmesg 00:50:12Z before step 1",
                "complete": False,
                "launch_utc": "2026-12-28T00:50:00Z",
                "attempt_id": SYNTH_UUID_1,
                "panel_integrals_re": [],
            }]
        }
        rep_later = copy.deepcopy(p["part_a_7a"]["runs"]["7a_R2_rot_2pi"])
        rep_later["launch_utc"] = "2026-12-28T02:00:00Z"
        rep_later["attempt_id"] = SYNTH_UUID_2
        p["supplemental_repeats"] = {"7a_R2_rot_2pi": [rep_later]}
        check("57_valid_hw_aborted_and_later_repeat_p3", evaluate_m13_12(p, g), "7a", 3, VERDICT_P3_BENCH)

        p, g = _make_clean_pair()
        # Numerical payload key smuggled into aborted_attempts even with hw_recovery=True & complete=False!
        p["aborted_attempts"] = {
            "part_c_12": [{
                "hardware_interruption_recovery": True,
                "complete": False,
                "Y_Q": "1/6",
            }]
        }
        check("58_aborted_attempts_payload_key_blocked_p1", evaluate_m13_12(p, g), "C12", 1, VERDICT_P1, lambda r: any("disallowed_payload_keys" in s for s in r["targets"]["C12"]["reasons"]["p1"]))

        p, g = _make_clean_pair()
        rep_early = copy.deepcopy(p["part_a_7a"]["runs"]["7a_R2_rot_2pi"])
        rep_early["launch_utc"] = "2026-12-28T00:59:59Z"
        p["supplemental_repeats"] = {"7a_R2_rot_2pi": [rep_early]}
        check("59_earlier_supplemental_repeat_rejected_p1", evaluate_m13_12(p, g), "7a", 1, VERDICT_P1)

        # 60-61. Strict per-row failure scoping: (a) bad G6 schema demotes ONLY 7a/7b/22a, NOT 22b/C12/C18/C24/C25; (b) 7b-only summary mismatch demotes ONLY 7b, NOT 7a/C12!
        p, g = _make_clean_pair()
        g_bad = {"schema_version": "wrong", "mode": "registered"}
        r60 = evaluate_m13_12(p, g_bad)
        check(
            "60_bad_g6_schema_scoped_to_7a_7b_22a_only",
            r60, "7a", 2, VERDICT_P2,
            lambda r: (
                r["targets"]["7b"]["priority"] == 2
                and r["targets"]["22a"]["priority"] == 2
                and all(r["targets"][t]["priority"] == 3 for t in ("22b", "C12", "C18", "C24", "C25"))
            ),
        )

        p, g = _make_clean_pair()
        ab61 = {"archive_commit": SYNTH_ARCHIVE_COMMIT, "solver_pin": SYNTH_PIN, "files_sha256": {"a": "0" * 64}}
        base61 = evaluate_m13_12(p, g, archive_binding=ab61)
        tamp_7b = copy.deepcopy(base61)
        tamp_7b["scalars"]["7b_R2Q2_exch_1_gamma_re"] += 1e-6
        r61 = evaluate_m13_12(p, g, summary=tamp_7b, summary_checked=True, archive_binding=ab61)
        check(
            "61_7b_summary_mismatch_scoped_to_7b_only",
            r61, "7b", 2, VERDICT_P2,
            lambda r: r["targets"]["7a"]["priority"] == 3 and r["targets"]["C12"]["priority"] == 3,
        )

        # 62. Summary mode & archive_commit & boolean flag tamper caught -> P2
        tamp_mode = copy.deepcopy(base61)
        tamp_mode["mode"] = "calibration"
        r62a = evaluate_m13_12(p, g, summary=tamp_mode, summary_checked=True, archive_binding=ab61)
        tamp_ac = copy.deepcopy(base61)
        tamp_ac["archive_binding"]["archive_commit"] = "e" * 40
        r62b = evaluate_m13_12(p, g, summary=tamp_ac, summary_checked=True, archive_binding=ab61)
        tamp_flag = copy.deepcopy(base61)
        tamp_flag["targets"]["7a"]["physical_pass"] = False
        r62c = evaluate_m13_12(p, g, summary=tamp_flag, summary_checked=True, archive_binding=ab61)
        check(
            "62_summary_mode_archive_commit_flag_tamper_p2",
            r62a, "7a", 2, VERDICT_P2,
            lambda r: (
                any("summary_mode_mismatch" in s for s in r["summary_mismatches"])
                and "summary_archive_binding_mismatch" in r62b["summary_mismatches"]
                and "summary_flag_mismatch:7a.physical_pass" in r62c["summary_mismatches"]
            ),
        )

        # 63. CLI omitting --receipt-json, --expected-pin, and --summary-json -> P2
        p, g = _make_clean_pair()
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            (tdp / "m13_12_primary_raw.json").write_text(strict_json_dumps(p), encoding="utf-8")
            (tdp / "m13_12_g6_raw.json").write_text(strict_json_dumps(g), encoding="utf-8")
            buf = io.StringIO()
            with redirect_stdout(buf):
                main(["--data-dir", str(tdp), "--json"])
            r63 = strict_json_loads(buf.getvalue())
        check("63_cli_omitted_receipt_pin_and_summary_p2", r63, "7a", 2, VERDICT_P2)

        # 64. Single-read --primary-json & --g6-json substitution bypass caught -> P2
        p, g = _make_clean_pair()
        p_forged = copy.deepcopy(p)
        p_forged["part_a_7a"]["runs"]["7a_R2_rot_2pi"]["min_one_plus_qrel0"] = 0.77
        g_forged = copy.deepcopy(g)
        g_forged["g6a_7b_runs"]["7b_G6_exch_1"]["annulus2_l1_leakage"] = 2e-12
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
            r64p = strict_json_loads(buf_p.getvalue())
            buf_g = io.StringIO()
            with redirect_stdout(buf_g):
                main(["--data-dir", str(tdp), "--g6-json", str(forged_g), "--receipt-json", str(rcpt_p), "--expected-pin", SYNTH_PIN, "--summary-json", str(sum_p), "--json"])
            r64g = strict_json_loads(buf_g.getvalue())
        check(
            "64_primary_and_g6_substitution_bypass_caught_p2",
            r64p, "7a", 2, VERDICT_P2,
            lambda r: (
                "receipt_sha256_mismatch:m13_12_primary_raw.json" in r["receipt_errors"]
                and "receipt_sha256_mismatch:m13_12_g6_raw.json" in r64g["receipt_errors"]
            ),
        )

        # 65. Wrong --expected-pin & 10**310 overflow guard -> P2
        p, g = _make_clean_pair()
        pb = strict_json_dumps(p).encode("utf-8")
        gb = strict_json_dumps(g).encode("utf-8")
        huge_rcpt = _make_receipt(pb, gb)
        huge_rcpt["files"]["m13_12_primary_raw.json"]["bytes"] = 10**310
        with tempfile.TemporaryDirectory() as td:
            _, r_errs_65, _ = verify_receipt(
                Path(td), huge_rcpt,
                loaded_bytes={"m13_12_primary_raw.json": pb, "m13_12_g6_raw.json": gb},
                expected_pin="f" * 40,
            )
        huge_sum = copy.deepcopy(evaluate_m13_12(p, g))
        huge_sum["targets"]["7a"]["priority"] = 10**310
        r65 = evaluate_m13_12(p, g, summary=huge_sum, receipt_errors=r_errs_65, summary_checked=True)
        check(
            "65_wrong_pin_and_10_310_overflow_guard_p2",
            r65, "7a", 2, VERDICT_P2,
            lambda r: any("receipt_solver_pin_mismatch" in s for s in r["receipt_errors"]) and "receipt_bytes_mismatch:m13_12_primary_raw.json" in r["receipt_errors"],
        )

        # 66. Damaged DEFLATE stream (zlib.error) -> clean P1 (NO traceback!)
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
            r66 = strict_json_loads(buf.getvalue())
        check("66_damaged_deflate_zlib_error_no_crash_p1", r66, "7a", 1, VERDICT_P1)

        # 67. Duplicate JSON keys, malformed '{', RFC-8259 NaN/Inf, & calibration-in-registered -> P1
        nan_rej = inf_rej = dup_rej = False
        for bad_s, fn in (('{"x": NaN}', "nan"), ('{"x": Infinity}', "inf"), ('{"a": 1, "a": 2}', "dup")):
            try:
                strict_json_loads(bad_s)
            except ValueError as exc:
                if fn == "nan":
                    nan_rej = True
                elif fn == "inf":
                    inf_rej = True
                elif fn == "dup":
                    dup_rej = "duplicate_json_key:a" in str(exc)
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            (tdp / "m13_12_primary_raw.json").write_text("{", encoding="utf-8")
            (tdp / "m13_12_g6_raw.json").write_text('{"mode": "registered", "mode": "calibration"}', encoding="utf-8")
            buf = io.StringIO()
            with redirect_stdout(buf):
                main(["--data-dir", str(tdp), "--json"])
            r67 = strict_json_loads(buf.getvalue())
        p_cal, g_cal = _make_clean_pair()
        p_cal["mode"] = "calibration"
        r67_cal = evaluate_m13_12(p_cal, g_cal, mode="registered")
        check("67_dupkey_malformed_nan_inf_and_cal_reject_p1", r67, "7a", 1, VERDICT_P1, lambda r: nan_rej and inf_rej and dup_rej and r67_cal["targets"]["7a"]["priority"] == 1)

        # 68-79. D17 v3 hardening fixtures (entry_1421 & entry_1422):
        # 68. 22a R_hat = 1e200 overflow guard on primary coulomb & G6B pure-AdS -> local P1 / P2 (NO OverflowError!)
        p, g = _make_clean_pair()
        p["part_b_22a"]["coulomb_window_Q2"][0]["R_hat"] = 1e200
        r68a = evaluate_m13_12(p, g)
        p2, g2 = _make_clean_pair()
        g2["g6b_s_gauge_bvp"]["matched_pure_ads_points"][0]["R_hat"] = 1e200
        r68b = evaluate_m13_12(p2, g2)
        check("68_22a_Rhat_1e200_overflow_guard_p1_p2", r68a, "22a", 1, VERDICT_P1, lambda r: r68b["targets"]["22a"]["priority"] == 2)

        # 69. C18 m_K = 1e200 & m_Kstar = 1e308 overflow guard -> local P1 (NO OverflowError!)
        p, g = _make_clean_pair()
        p["part_c_18"]["m_K_MeV"] = 1e200
        r69a = evaluate_m13_12(p, g)
        p2, g2 = _make_clean_pair()
        p2["part_c_18"]["m_Kstar_MeV"] = 1e308
        r69b = evaluate_m13_12(p2, g2)
        check("69_c18_mK_1e200_mKstar_1e308_no_overflow_p1", r69a, "C18", 1, VERDICT_P1, lambda r: r69b["targets"]["C18"]["priority"] == 1)

        # 70. C25 g_A_p282 = 1e200 overflow guard -> local P1 (NO OverflowError!)
        p, g = _make_clean_pair()
        p["part_c_25"]["p282_classical_gA_disclosure"]["g_A_p282"] = 1e200
        check("70_c25_gA_p282_1e200_no_overflow_p1", evaluate_m13_12(p, g), "C25", 1, VERDICT_P1)

        # 71. Lean theorem_axioms = [{}] non-string rejected without TypeError -> P2
        p, g = _make_clean_pair()
        p["lean_receipt"]["theorem_axioms"]["Emergence.Pack4StrongWeakFlavor.anomaly_forces_fractional_quark_hypercharges"] = [{}]
        check("71_lean_nonstring_axiom_dict_no_typeerror_p2", evaluate_m13_12(p, g), "C12", 2, VERDICT_P2)

        # 72. Theorem-local Lean scoping: custom axiom on C12 demotes ONLY C12, NOT 7a/7b/C18/C25!
        p, g = _make_clean_pair()
        p["lean_receipt"]["zero_custom_axioms"] = False
        p["lean_receipt"]["theorem_axioms"]["Emergence.Pack4StrongWeakFlavor.anomaly_forces_fractional_quark_hypercharges"] = ["propext", "bad_c12_ax"]
        p["lean_receipt"]["verified_theorems"].remove("Emergence.Pack4StrongWeakFlavor.anomaly_forces_fractional_quark_hypercharges")
        check(
            "72_lean_theorem_local_scoping_c12_only_p2",
            evaluate_m13_12(p, g), "C12", 2, VERDICT_P2,
            lambda r: all(r["targets"][t]["priority"] == 3 for t in ("7a", "7b", "C18", "C25")),
        )

        # 73. 22a G6B appended 7th pure-AdS tail point rejected -> P2
        p, g = _make_clean_pair()
        extra_pt = copy.deepcopy(g["g6b_s_gauge_bvp"]["matched_pure_ads_points"][-1])
        extra_pt["R_hat"] += 5.0
        extra_pt["s0"] = 0.5 * math.log(C_ADS_EXACT / (extra_pt["R_hat"] ** 2))
        extra_pt["F_bvp"] = math.exp(2.0 * extra_pt["s0"])
        extra_pt["F_area_fd_check"] = extra_pt["F_bvp"]
        g["g6b_s_gauge_bvp"]["matched_pure_ads_points"].append(extra_pt)
        check("73_22a_g6b_appended_7th_tail_point_rejected_p2", evaluate_m13_12(p, g), "22a", 2, VERDICT_P2)

        # 74. 22a G6B delta_R_decade straddle (primary inside 1e-3, G6 outside 1e-3) -> P2
        p, g = _make_clean_pair()
        p["part_b_22a"]["ir_window_Q2"][2]["R_hat"] = p["part_b_22a"]["ir_window_Q2"][1]["R_hat"] + LN10_OVER_SQRT5 + 0.0009996
        p["part_b_22a"]["pure_ads_control"][-1]["R_hat"] = p["part_b_22a"]["ir_window_Q2"][2]["R_hat"]
        g["g6b_s_gauge_bvp"]["matched_cigar_points"][-1]["R_hat"] = p["part_b_22a"]["ir_window_Q2"][1]["R_hat"] + LN10_OVER_SQRT5 + 0.0010004
        g["g6b_s_gauge_bvp"]["matched_pure_ads_points"][-1]["R_hat"] = p["part_b_22a"]["pure_ads_control"][-1]["R_hat"]
        check("74_22a_g6b_delta_R_decade_straddle_rejected_p2", evaluate_m13_12(p, g), "22a", 2, VERDICT_P2)

        # 75. 22b inner Robin BC violation (a[0] -> 2 - a[0]) rejected -> P1
        p, g = _make_clean_pair()
        p["part_b_22b"]["flux_profile_M2"]["a"][0] = 2.0 - p["part_b_22b"]["flux_profile_M2"]["a"][0]
        check("75_22b_inner_robin_bc_a0_tamper_rejected_p1", evaluate_m13_12(p, g), "22b", 1, VERDICT_P1)

        # 76. C12 contradictory shifted_Y_L_witness (Y_L=0 tuple) rejected -> P1
        p, g = _make_clean_pair()
        p["part_c_12"]["exposing_mutations"]["shifted_Y_L_witness"] = {
            "Y_L": "0", "Y_Q": "0", "Q_u": "1/2", "Q_d": "-1/2", "Q_p": "1/2", "Q_n": "-1/2"
        }
        check("76_c12_contradictory_shifted_YL_witness_p1", evaluate_m13_12(p, g), "C12", 1, VERDICT_P1)

        # 77. Bare aborted_attempts (missing evidence/complete/uuid/utc) & missing dicts rejected -> P1
        p, g = _make_clean_pair()
        p["aborted_attempts"] = {"7a_R2_rot_2pi": [{"hardware_interruption_recovery": True}]}
        r77a = evaluate_m13_12(p, g)
        p2, g2 = _make_clean_pair()
        p2.pop("aborted_attempts")
        r77b = evaluate_m13_12(p2, g2)
        check("77_bare_or_missing_aborted_attempts_rejected_p1", r77a, "7a", 1, VERDICT_P1, lambda r: r77b["targets"]["7a"]["priority"] == 1)

        # 78. supplemental_repeats with invalid UUID attempt_id='x' rejected -> P1
        p, g = _make_clean_pair()
        rep_bad = copy.deepcopy(p["part_a_7a"]["runs"]["7a_R2_rot_2pi"])
        rep_bad["launch_utc"] = "2026-12-28T02:00:00Z"
        rep_bad["attempt_id"] = "x"
        p["supplemental_repeats"] = {"7a_R2_rot_2pi": [rep_bad]}
        check("78_supplemental_repeat_bad_uuid_rejected_p1", evaluate_m13_12(p, g), "7a", 1, VERDICT_P1)

        # 79. Missing uncorrected_bug_exposed (None) rejected on BOTH eq_audit & G6B -> P2
        p, g = _make_clean_pair()
        g["equation_to_code_audit"].pop("uncorrected_bug_exposed")
        r79a = evaluate_m13_12(p, g)
        p2, g2 = _make_clean_pair()
        g2["g6b_s_gauge_bvp"].pop("uncorrected_bug_exposed")
        r79b = evaluate_m13_12(p2, g2)
        check("79_missing_uncorrected_bug_exposed_rejected_p2", r79a, "7a", 2, VERDICT_P2, lambda r: r79b["targets"]["22a"]["priority"] == 2)

        # 80-83. D17 v4 consumer fixes (entry_1434):
        # 80. equation_to_code_audit earlier repeat & bare abort demote ONLY 7a, 7b, 22a -> P2 (NOT 22b/C12/C18/C24/C25!)
        p, g = _make_clean_pair()
        eq_early = copy.deepcopy(g["equation_to_code_audit"])
        eq_early["launch_utc"] = "2026-12-28T00:59:59Z"
        g["supplemental_repeats"] = {"equation_to_code_audit": [eq_early]}
        r80a = evaluate_m13_12(p, g)
        p2, g2 = _make_clean_pair()
        g2["aborted_attempts"] = {"equation_to_code_audit": [{"hardware_interruption_recovery": True}]}
        r80b = evaluate_m13_12(p2, g2)
        check(
            "80_eq_audit_early_repeat_and_bare_abort_scoped_p2",
            r80a, "7a", 2, VERDICT_P2,
            lambda r: (
                all(r["targets"][t]["priority"] == 2 for t in ("7a", "7b", "22a"))
                and all(r["targets"][t]["priority"] == 3 for t in ("22b", "C12", "C18", "C24", "C25"))
                and all(r80b["targets"][t]["priority"] == 2 for t in ("7a", "7b", "22a"))
                and all(r80b["targets"][t]["priority"] == 3 for t in ("22b", "C12", "C18", "C24", "C25"))
            ),
        )

        # 81. 22a V_reg = +1e308 vs -1e308 overflow guard -> local P1 (primary) / P2 (G6B), JSON-safe!
        p, g = _make_clean_pair()
        p["part_b_22a"]["ir_window_Q2"][0]["V_reg"] = -1e308
        p["part_b_22a"]["ir_window_Q2"][1]["V_reg"] = 1e308
        r81a = evaluate_m13_12(p, g)
        p2, g2 = _make_clean_pair()
        g2["g6b_s_gauge_bvp"]["matched_cigar_points"][3]["V_reg"] = -1e308
        g2["g6b_s_gauge_bvp"]["matched_cigar_points"][4]["V_reg"] = 1e308
        r81b = evaluate_m13_12(p2, g2)
        strict_json_dumps(r81b)
        check("81_22a_Vreg_pm1e308_overflow_guard_p1_p2", r81a, "22a", 1, VERDICT_P1, lambda r: r81b["targets"]["22a"]["priority"] == 2)

        # 82. 22b fp = 8e152 integral overflow guard -> local P1, JSON-safe!
        p, g = _make_clean_pair()
        p["part_b_22b"]["flux_profile_M2"]["fp"][50] = 8e152
        check("82_22b_fp_8e152_integral_overflow_guard_p1", evaluate_m13_12(p, g), "22b", 1, VERDICT_P1)

        # 83. 22b bvp_tol exact literal equality rejects tol + 5e-16 -> local P1!
        p, g = _make_clean_pair()
        p["part_b_22b"]["flux_profile_M2"]["bvp_tol"] = _FIXTURE_TOY_SPEC["bvp_solve_specs"][1][1] + 5e-16
        check("83_22b_bvp_tol_plus_5e_16_rejected_p1", evaluate_m13_12(p, g), "22b", 1, VERDICT_P1)

    # 84. Outside toy context: verify frozen REGISTERED_SPEC constants match pre-registration verbatim (zero execution!)
    total += 1
    spec_ok = (
        _ACTIVE_SPEC_OVERRIDE is None
        and REGISTERED_SPEC["N_R1"] == 96
        and REGISTERED_SPEC["N_R2"] == 128
        and REGISTERED_SPEC["d_7b"] == 1.60
        and REGISTERED_SPEC["Q1_disk"] == 32
        and REGISTERED_SPEC["Q2_disk"] == 48
        and REGISTERED_SPEC["U_uv"] == 10.0
        and REGISTERED_SPEC["Q_wilson"] == (32, 64)
        and REGISTERED_SPEC["coul_rstar"] == (2.0, 2.2, 2.4)
        and REGISTERED_SPEC["M_flux"] == (1500, 3000)
        and REGISTERED_SPEC["bvp_solve_specs"] == ((300, 1e-9), (600, 1e-11))
        and REGISTERED_SPEC["sl_N"] == (200, 400)
        and REGISTERED_SPEC["Q_weak"] == (1501, 3001)
    )
    if spec_ok:
        passed += 1
        print(f"  [PASS] {'84_frozen_registered_spec_constants_verified':52s} [CFG] -> exact pre-reg match")
    else:
        print(f"  [FAIL] {'84_frozen_registered_spec_constants_verified':52s} [CFG] -> mismatch: {REGISTERED_SPEC}")

    print(f"\nM13.12 TARGETED FIXTURE SUITE: {passed}/{total} PASS")
    return 0 if passed == total else 1


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Hardened standalone raw-data replay verifier for OpenWave M13.12 (Rows 7, 22, 12, 18, 24, 25)."
    )
    ap.add_argument("--run-fixtures", "--self-test", "--test-fixtures", dest="run_fixtures", action="store_true", help="Run targeted mutation & CLI fixtures (100% synthetic/disjoint)")
    ap.add_argument("--data-dir", type=Path, help="Archive directory containing m13_12_primary_raw.json[.gz] and m13_12_g6_raw.json[.gz]")
    ap.add_argument("--primary-json", type=Path, help="Explicit path to m13_12_primary_raw.json[.gz] (bound directly to receipt slot)")
    ap.add_argument("--g6-json", type=Path, help="Explicit path to m13_12_g6_raw.json[.gz] (bound directly to receipt slot)")
    ap.add_argument("--receipt-json", type=Path, help="Required SHA-256 receipt JSON verifying decompressed bytes, archive_commit & solver_pin")
    ap.add_argument("--expected-pin", type=str, help="Required 40-hex solver_pin SHA anchored to openwave-m13-12-pin-v4")
    ap.add_argument("--summary-json", type=Path, help="Summary JSON to cross-check against recomputed verdicts, priorities, flags, gates, reasons, binding & scalars")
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
    verified_archive_commit: str | None = None
    if args.receipt_json is not None:
        rec_obj, _, rec_err = safe_load_json_with_bytes(args.receipt_json)
        if rec_err is not None:
            receipt_errs.append(f"receipt_load_failed:{rec_err}")
            if not (isinstance(args.expected_pin, str) and HEX40_RE.match(args.expected_pin)):
                receipt_errs.append("expected_pin_not_provided_or_invalid")
        else:
            _, r_errs, verified_archive_commit = verify_receipt(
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
        "archive_commit": verified_archive_commit,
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
