#!/usr/bin/env python3
"""
M13.6 Standalone Raw-Series Hardened Replay Verifier & Targeted Mutation Suite
(Row 3: Held-Out Omega_ref = 0.80 m_pi P271 2D/3D Non-Rigid Sub-Pion Rotating Soliton Branch on P282).

Standalone verifier (Python 3 stdlib + NumPy only; single-thread BLAS pinned;
zero repo-internal imports; strict RFC-8259 JSON parsing rejecting NaN/Infinity AND
duplicate object keys; transparent .json.gz support with single-read decompressed
byte binding to receipt SHA-256 & byte length).

Key properties:
  - Exact 13-run held-out prospective Omega_ref = 0.80 m_pi = 1.20839827 f_pi roster
    (9 primary + 4 independent 6th-order G6 runs) + Stage 2D BVP/Hessian/wrong-Schur:
      R1 (96^3, L=6.0, dt=0.0125, CFL=0.20, T=22.0): R1_per, R1_spg, R1_shear005, R1_tor_rev
      R2 (144^3, L=6.0, dt=0.25/30, CFL=0.20, T=22.0): R2_per, R2_spg, R2_shear005
      R3 (128^3, L=8.0, dt=0.0125, CFL=0.20, T=22.0): R3_per
      dt2 (144^3, L=6.0, dt=0.25/60, CFL=0.10, T=5.5): R2_dt2
      G6 (96^3, L=6.0, 6th-order D6/Delta6 + Cholesky + Proca-2 + IIM dt=0.00625, n_iter=4, T=22.0):
         G6_R1_per, G6_R1_spg, G6_R1_shear005, G6_R1_tor_rev
  - Single-read decompressed byte binding: selected primary & G6 files are read once as raw
    decompressed bytes and those exact parsed bytes are hashed against receipt slots
    (eliminating --primary-json / --g6-json substitution bypass).
  - Externally anchored solver pin: receipt separates archive_commit and solver_pin (both 40-hex);
    CLI requires --expected-pin <40-hex> anchored to annotated tag openwave-m13-6-pin-v4.
  - Scale-aware summary verification (1e-10 relative, <= 1e-30 at zero; no loose absolute floor)
    plus archive_binding tied to verified archive SHA-256 and solver_pin.
  - Strict P1 -> P2 -> P3 -> P4 precedence (P1 always before P2; missing primary sets G2/G3/G4/G5
    False, never True when uncomputed), unconditional § 2 first-attempt retention & chronological
    audit (requiring valid ISO-8601 UTC launch_utc & attempt_id, rejecting numerical demotions in
    aborted_attempts, and rejecting supplemental_repeats with launch_utc <= scored.launch_utc),
    raw physical identities (A_0 == C_re(0), C_im(0) == 0, shape_l2(0) == 0, two-sided
    Cauchy-Schwarz ||C|/A_0 - 1| <= shape_l2/sqrt(A_0), 0 <= m2 <= 1, monotone cumulative E_abs,
    Q_pi_e4(0) >= Omega_ref*A_0, tor_sign*Q_tor(0) > 0, per/tor_rev exact split identities),
    independently recomputed Stage 2D identities (Lam_tot, J, R_omega, R_omega_rigid, dE_rel,
    dJ_rel) + G6 retained_modes/total_modes audit, safe-denominator / overflow / zlib guards,
    matched [0, 5.5] R2_dt2 vs R2_per ledger comparison with strict '<' above 1e-6 floor, strict '<'
    G3 refinement above clean floors, numeric validation of all unit tests & G6 self-audit
    (rejecting null CUDA fallback), full G6 vs R1 quantitative (including all 4 coherence checks) &
    same-side parity across EVERY shared physical limit, and 72 targeted single-fault mutation
    fixtures (--run-fixtures).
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
import copy
from datetime import datetime, timezone
import gzip
import hashlib
import io
import json
import math
import re
import sys
import tempfile
import zlib
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Frozen M13.6 Held-Out Omega_ref = 0.80 m_pi Specification Constants
# ---------------------------------------------------------------------------
SCHEMA_VERSION = "m13_6_v1"

M_PI_REF = 139.57 / 92.4
M_V_REF = 775.26 / 92.4
KAPPA4_REF = 0.0189270
G_OMEGA_REF = 8.68840
OMEGA_REF = 0.80 * M_PI_REF  # 1.2083982683982684 f_pi (< m_pi; held-out registered target)
ETA_ANALYTIC_BOUND_REF = KAPPA4_REF * (OMEGA_REF ** 2)  # 0.02763769...
DT_REC = 0.25
DT_G6_REF = 0.00625
G6_N_ITER_REF = 4

VERDICT_P1 = "INCONCLUSIVE — NUMERICS"
VERDICT_P2 = "AUDIT CONFLICT — UNRESOLVED"
VERDICT_P3 = "COHERENT NON-RIGID ROTATING BRANCH ON P282"
VERDICT_P4 = "HONEST NEGATIVE / ALTERNATIVE"

REQUIRED_ARCHIVE_FILES = ("m13_6_primary.json", "m13_6_g6.json")
HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

# Exact 9-run primary held-out Omega_ref = 0.80 m_pi roster:
# label -> (N, L, T, dt, cfl, gamma_max, delta_shear, tor_sign, rung)
EXPECTED_PRIMARY_ARMS: dict[str, tuple[int, float, float, float, float, float, float, float, str]] = {
    "R1_per": (96, 6.0, 22.0, 0.0125, 0.20, 0.0, 0.0, 1.0, "R1"),
    "R1_spg": (96, 6.0, 22.0, 0.0125, 0.20, 2.0, 0.0, 1.0, "R1"),
    "R1_shear005": (96, 6.0, 22.0, 0.0125, 0.20, 0.0, 0.05, 1.0, "R1"),
    "R1_tor_rev": (96, 6.0, 22.0, 0.0125, 0.20, 0.0, 0.0, -1.0, "R1"),
    "R2_per": (144, 6.0, 22.0, 0.25 / 30.0, 0.20, 0.0, 0.0, 1.0, "R2"),
    "R2_spg": (144, 6.0, 22.0, 0.25 / 30.0, 0.20, 2.0, 0.0, 1.0, "R2"),
    "R2_shear005": (144, 6.0, 22.0, 0.25 / 30.0, 0.20, 0.0, 0.05, 1.0, "R2"),
    "R3_per": (128, 8.0, 22.0, 0.0125, 0.20, 0.0, 0.0, 1.0, "R3"),
    "R2_dt2": (144, 6.0, 5.5, 0.25 / 60.0, 0.10, 0.0, 0.0, 1.0, "dt2"),
}

# Exact 4-run independent G6 held-out Omega_ref = 0.80 m_pi roster:
# label -> (N, L, T, dt, n_iter, gamma_max, delta_shear, tor_sign, rung)
EXPECTED_G6_ARMS: dict[str, tuple[int, float, float, float, int, float, float, float, str]] = {
    "G6_R1_per": (96, 6.0, 22.0, DT_G6_REF, G6_N_ITER_REF, 0.0, 0.0, 1.0, "G6"),
    "G6_R1_spg": (96, 6.0, 22.0, DT_G6_REF, G6_N_ITER_REF, 2.0, 0.0, 1.0, "G6"),
    "G6_R1_shear005": (96, 6.0, 22.0, DT_G6_REF, G6_N_ITER_REF, 0.0, 0.05, 1.0, "G6"),
    "G6_R1_tor_rev": (96, 6.0, 22.0, DT_G6_REF, G6_N_ITER_REF, 0.0, 0.0, -1.0, "G6"),
}


# ---------------------------------------------------------------------------
# Strict RFC-8259 JSON (No NaN/Inf, No Duplicate Keys) + Single-Read .json.gz
# ---------------------------------------------------------------------------
def _reject_const(val: str) -> Any:
    raise ValueError(f"Non-RFC-8259 constant rejected: {val}")


def _no_dup_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"duplicate_json_key:{k}")
        out[k] = v
    return out


def strict_json_loads(raw_text: str) -> Any:
    return json.loads(raw_text, parse_constant=_reject_const, object_pairs_hook=_no_dup_pairs)


def strict_json_dumps(obj: Any) -> str:
    return json.dumps(obj, indent=2, allow_nan=False)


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


ISO8601_UTC_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|\+00:00)$")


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


def audit_attempt_provenance(
    payload: dict[str, Any],
    scored_res: dict[str, dict[str, Any]],
    expected_labels: set[str],
    *,
    prefix: str,
) -> list[str]:
    """
    Enforce § 2 unconditional first-attempt retention & chronological provenance:
      - Any entry in aborted_attempts for a scored arm MUST carry hardware_interruption_recovery == True
        and MUST NOT carry nonfinite_at, numerical snapshots (non-empty series), or numerical errors.
      - Any entry in supplemental_repeats for a scored arm MUST carry valid ISO-8601 UTC launch_utc
        strictly later than the scored run's launch_utc.
    """
    errs: list[str] = []

    aborted = payload.get("aborted_attempts")
    if aborted is not None:
        if not isinstance(aborted, dict):
            errs.append(f"{prefix}:aborted_attempts_not_dict")
        else:
            for label, entries in aborted.items():
                if label not in expected_labels:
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
                    ent_sum = ent.get("summary") if isinstance(ent.get("summary"), dict) else {}
                    if ent.get("nonfinite_at") is not None or ent_sum.get("nonfinite_at") is not None:
                        errs.append(f"{prefix}:aborted_attempts_has_nonfinite:{label}[{idx}]")
                    ent_ser = ent.get("series")
                    if isinstance(ent_ser, list) and len(ent_ser) > 0:
                        errs.append(f"{prefix}:aborted_attempts_has_snapshots:{label}[{idx}]")
                    elif ent_ser is not None and not isinstance(ent_ser, list):
                        errs.append(f"{prefix}:aborted_attempts_malformed_series:{label}[{idx}]")
                    if (
                        ent.get("numerical_error")
                        or ent_sum.get("numerical_error")
                        or ent.get("error_type") == "numerical"
                        or ent_sum.get("complete") is True
                    ):
                        errs.append(f"{prefix}:aborted_attempts_has_numerical_error:{label}[{idx}]")

    repeats = payload.get("supplemental_repeats")
    if repeats is not None:
        if not isinstance(repeats, dict):
            errs.append(f"{prefix}:supplemental_repeats_not_dict")
        else:
            for label, entries in repeats.items():
                if label not in expected_labels:
                    continue
                if not isinstance(entries, list):
                    errs.append(f"{prefix}:supplemental_repeats_entries_not_list:{label}")
                    continue
                scored_dt = scored_res[label].get("launch_dt") if label in scored_res else None
                for idx, ent in enumerate(entries):
                    if not isinstance(ent, dict):
                        errs.append(f"{prefix}:supplemental_repeat_not_dict:{label}[{idx}]")
                        continue
                    ent_sum = ent.get("summary") if isinstance(ent.get("summary"), dict) else {}
                    rep_utc = ent_sum.get("launch_utc") if "launch_utc" in ent_sum else ent.get("launch_utc")
                    rep_dt = parse_utc_iso8601(rep_utc)
                    if rep_dt is None:
                        errs.append(f"{prefix}:supplemental_repeat_invalid_launch_utc:{label}[{idx}]")
                    elif scored_dt is not None and rep_dt <= scored_dt:
                        errs.append(
                            f"{prefix}:supplemental_repeat_not_after_scored:{label}[{idx}]"
                            f"({rep_utc}<={scored_res[label].get('launch_utc')})"
                        )

    return errs


def is_finite_num(x: Any) -> bool:
    if isinstance(x, bool):
        return False
    if isinstance(x, int):
        return abs(x) <= 10**308
    if isinstance(x, float):
        return math.isfinite(x)
    return False


def to_exact_int(x: Any) -> int | None:
    if isinstance(x, bool):
        return None
    if isinstance(x, int):
        return x if abs(x) <= 10**18 else None
    if isinstance(x, float):
        if math.isfinite(x) and abs(x) <= 1e18 and abs(x - round(x)) <= 1e-12:
            return int(round(x))
    return None


def is_exact_int(x: Any) -> bool:
    return to_exact_int(x) is not None


def check_uniform_timestamps(series: Any, T_exp: float, dt_rec: float = DT_REC) -> tuple[bool, str]:
    n_exp = int(round(T_exp / dt_rec)) + 1
    if not isinstance(series, list) or len(series) != n_exp:
        return False, f"len_mismatch({len(series) if isinstance(series, list) else 'bad'} vs {n_exp})"
    for idx, s in enumerate(series):
        if not isinstance(s, dict):
            return False, f"non_dict_sample_{idx}"
        t = s.get("t")
        if not is_finite_num(t):
            return False, f"nonfinite_t_at_{idx}"
        t_exp = idx * dt_rec
        if abs(float(t) - t_exp) > 1e-6:
            return False, f"timestamp_mismatch_at_{idx}({t} vs {t_exp})"
    return True, "ok"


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
    if summary.get("verdict") != base_res["verdict"]:
        errs.append(f"summary_verdict_mismatch({summary.get('verdict')} vs {base_res['verdict']})")
    pr = to_exact_int(summary.get("priority"))
    if pr is None or pr != base_res["priority"]:
        errs.append(f"summary_priority_mismatch({summary.get('priority')} vs {base_res['priority']})")
    if summary.get("gates") != base_res["gates"]:
        errs.append("summary_gates_mismatch")
    if summary.get("reasons") != base_res["reasons"]:
        errs.append("summary_reasons_mismatch")
    if "archive_binding" in base_res:
        if summary.get("archive_binding") != base_res["archive_binding"]:
            errs.append("summary_archive_binding_mismatch")
    _compare_scalar_tree("scalars", summary.get("scalars"), base_res["scalars"], errs)
    return errs


# ---------------------------------------------------------------------------
# Stage 2D P282 Non-Rigid BVP Evaluator
# ---------------------------------------------------------------------------
def evaluate_2d_bvp(
    bvp: Any,
    *,
    is_g6: bool = False,
) -> tuple[bool, list[str], dict[str, bool], list[str], dict[str, float]]:
    """
    Evaluate Stage 2D P282 non-rigid BVP: (integ_ok, integ_fails, phys_flags, phys_fails, metrics).
    Independently recomputes Lam_tot, J, R_omega, R_omega_rigid, larger_reg_dE_rel, and larger_reg_dJ_rel
    from unrounded recorded fields (never trusting cached summaries!).
    """
    integ_fails: list[str] = []
    phys_fails: list[str] = []
    if not isinstance(bvp, dict):
        return False, ["bvp2d:missing_or_not_dict"], {}, [], {}

    req = (
        "Omega_ref", "B_2d", "grad_norm", "E", "J", "Lambda", "Lambda_pi_e4", "Lambda_tor",
        "E_static", "Lambda_static", "R_omega", "R_omega_rigid",
        "ang_rms_F_frac", "hess_R_min", "hess_J_min", "hess_wrong_schur_min",
        "fine_E", "fine_J", "larger_reg_dE_rel", "larger_reg_dJ_rel",
    )
    for k in req:
        if not is_finite_num(bvp.get(k)):
            integ_fails.append(f"bvp2d:missing_or_nonfinite:{k}")
    if is_g6:
        cres = bvp.get("cheb_radial_max_res")
        if not (is_finite_num(cres) and 0.0 <= float(cres) < 1e-9):
            integ_fails.append(f"bvp2d:cheb_radial_max_res({cres})")
        rm = to_exact_int(bvp.get("retained_modes"))
        tm = to_exact_int(bvp.get("total_modes"))
        if rm is None or tm is None or rm < 6 or tm < rm:
            integ_fails.append(f"bvp2d:invalid_retained_or_total_modes(retained={bvp.get('retained_modes')},total={bvp.get('total_modes')})")

    if integ_fails:
        return False, integ_fails, {}, [], {}

    om_bvp = float(bvp["Omega_ref"])
    E_val = float(bvp["E"])
    J_val = float(bvp["J"])
    lam_val = float(bvp["Lambda"])
    lam_pi = float(bvp["Lambda_pi_e4"])
    lam_tor = float(bvp["Lambda_tor"])
    E_stat = float(bvp["E_static"])
    lam_stat = float(bvp["Lambda_static"])
    R_val = float(bvp["R_omega"])
    R_rig_val = float(bvp["R_omega_rigid"])
    fine_E = float(bvp["fine_E"])
    fine_J = float(bvp["fine_J"])
    dE_cached = float(bvp["larger_reg_dE_rel"])
    dJ_cached = float(bvp["larger_reg_dJ_rel"])

    if abs(om_bvp - OMEGA_REF) > 1e-6:
        integ_fails.append("bvp2d:Omega_ref_mismatch")
    if E_val <= 0.0 or J_val <= 0.0 or lam_val <= 0.0 or lam_pi <= 0.0 or lam_tor <= 0.0 or E_stat <= 0.0 or lam_stat <= 0.0 or fine_E <= 0.0 or fine_J <= 0.0:
        integ_fails.append("bvp2d:nonpositive_E_J_or_Lambda")
    if abs(float(bvp["B_2d"]) - 1.0) >= 1e-8:
        integ_fails.append(f"bvp2d:B_2d({bvp['B_2d']})")
    if float(bvp["grad_norm"]) < 0.0 or float(bvp["grad_norm"]) >= 1e-5:
        integ_fails.append(f"bvp2d:grad_norm({bvp['grad_norm']:.2e})")
    if float(bvp["ang_rms_F_frac"]) < 0.0:
        integ_fails.append("bvp2d:negative_ang_rms_F_frac")

    # Independent recomputation of Stage 2D thermodynamic & refinement identities (safe denominators!)
    lam_calc = lam_pi + lam_tor
    J_calc = om_bvp * lam_calc
    R_calc = E_val - om_bvp * J_calc
    R_rig_calc = E_stat - 0.5 * (om_bvp * om_bvp) * lam_stat

    if abs(lam_val - lam_calc) > 1e-10 * max(1.0, abs(lam_calc)):
        integ_fails.append(f"bvp2d:Lambda_split_mismatch({lam_val:.12g} vs {lam_calc:.12g})")
    if abs(J_val - J_calc) > 1e-10 * max(1.0, abs(J_calc)):
        integ_fails.append(f"bvp2d:J_identity_mismatch({J_val:.12g} vs {J_calc:.12g})")
    if abs(R_val - R_calc) > 1e-10 * max(1.0, abs(E_val)):
        integ_fails.append(f"bvp2d:R_omega_identity_mismatch({R_val:.12g} vs {R_calc:.12g})")
    if abs(R_rig_val - R_rig_calc) > 1e-10 * max(1.0, abs(E_stat)):
        integ_fails.append(f"bvp2d:R_omega_rigid_identity_mismatch({R_rig_val:.12g} vs {R_rig_calc:.12g})")

    if fine_E > 0.0 and E_val > 0.0:
        dE_calc = abs(fine_E - E_val) / abs(fine_E)
        if abs(dE_cached - dE_calc) > 1e-10:
            integ_fails.append(f"bvp2d:dE_rel_mismatch({dE_cached:.3e} vs {dE_calc:.3e})")
        if dE_calc >= 1e-3:
            integ_fails.append("bvp2d:larger_regulator_not_converged")
    if fine_J > 0.0 and J_calc > 0.0:
        dJ_calc = abs(fine_J - J_calc) / abs(fine_J)
        if abs(dJ_cached - dJ_calc) > 1e-10:
            integ_fails.append(f"bvp2d:dJ_rel_mismatch({dJ_cached:.3e} vs {dJ_calc:.3e})")
        if dJ_calc >= 1e-3:
            integ_fails.append("bvp2d:larger_regulator_not_converged")

    if integ_fails:
        return False, integ_fails, {}, [], {}

    # Physical 2D stability & non-rigidity predicates (evaluated on recomputed R_calc, R_rig_calc)
    phys_flags = {
        "nonrigid_deform": float(bvp["ang_rms_F_frac"]) > 0.005,
        "routhian_below_rigid": R_calc < R_rig_calc,
        "hess_R_pos": float(bvp["hess_R_min"]) > 0.0,
        "hess_J_pos": float(bvp["hess_J_min"]) > 0.0,
        "wrong_schur_neg": float(bvp["hess_wrong_schur_min"]) < -1.0,
    }
    if not phys_flags["nonrigid_deform"]:
        phys_fails.append("bvp2d:nonrigid_deformation_too_small")
    if not phys_flags["routhian_below_rigid"]:
        phys_fails.append("bvp2d:R_omega_not_below_rigid")
    if not phys_flags["hess_R_pos"]:
        phys_fails.append(f"bvp2d:hess_R_nonpositive({float(bvp['hess_R_min']):.4f})")
    if not phys_flags["hess_J_pos"]:
        phys_fails.append(f"bvp2d:hess_J_nonpositive({float(bvp['hess_J_min']):.4f})")
    if not phys_flags["wrong_schur_neg"]:
        phys_fails.append(f"bvp2d:wrong_schur_not_exposed({float(bvp['hess_wrong_schur_min']):.4f})")

    metrics: dict[str, float] = {
        "E": E_val,
        "J": J_calc,
        "Lambda": lam_calc,
        "R_omega": R_calc,
        "R_omega_rigid": R_rig_calc,
        "ang_rms_F_frac": float(bvp["ang_rms_F_frac"]),
        "hess_R_min": float(bvp["hess_R_min"]),
        "hess_J_min": float(bvp["hess_J_min"]),
        "hess_wrong_schur_min": float(bvp["hess_wrong_schur_min"]),
    }
    if is_g6:
        metrics["retained_modes"] = float(to_exact_int(bvp["retained_modes"]) or 0)
        metrics["total_modes"] = float(to_exact_int(bvp["total_modes"]) or 0)
    return True, [], phys_flags, phys_fails, metrics


# ---------------------------------------------------------------------------
# Per-Run Raw-Series & Step-Extrema Analysis
# ---------------------------------------------------------------------------
def analyze_single_rot_run(
    label: str,
    rec: Any,
    spec: tuple[Any, ...],
    *,
    is_g6: bool = False,
) -> dict[str, Any]:
    """Recompute all observables strictly from raw series + per-step extrema."""
    if is_g6:
        exp_N, exp_L, exp_T, exp_dt, exp_niter, exp_gm, exp_ds, exp_ts, rung = spec
        exp_cfl = None
    else:
        exp_N, exp_L, exp_T, exp_dt, exp_cfl, exp_gm, exp_ds, exp_ts, rung = spec
        exp_niter = None

    integ_fails: list[str] = []
    replay_mismatches: list[str] = []

    if not isinstance(rec, dict):
        return {"integ_ok": False, "integ_fails": [f"{label}:not_dict"], "replay_mismatches": []}

    s_emb = rec.get("summary")
    ser = rec.get("series")
    ext = rec.get("step_extrema")

    if not isinstance(s_emb, dict) or not isinstance(ext, dict):
        return {"integ_ok": False, "integ_fails": [f"{label}:missing_summary_or_extrema"], "replay_mismatches": []}

    if s_emb.get("complete") is not True or s_emb.get("nonfinite_at") is not None:
        integ_fails.append(f"{label}:incomplete_or_nonfinite_flag")

    # Strict § 2 first-attempt provenance metadata (valid ISO-8601 UTC launch_utc & non-empty attempt_id)
    launch_utc = s_emb.get("launch_utc")
    launch_dt = parse_utc_iso8601(launch_utc)
    if launch_dt is None:
        integ_fails.append(f"{label}:invalid_or_missing_launch_utc")
    attempt_id = s_emb.get("attempt_id")
    if not isinstance(attempt_id, str) or not attempt_id.strip():
        integ_fails.append(f"{label}:invalid_or_missing_attempt_id")

    # Strict parameter match (N, L, T, dt, cfl/n_iter, gamma_max, delta_shear, tor_sign, Omega_ref, A0)
    if to_exact_int(s_emb.get("N")) != exp_N:
        integ_fails.append(f"{label}:N_mismatch")
    if not is_finite_num(s_emb.get("L")) or abs(float(s_emb["L"]) - exp_L) > 1e-12:
        integ_fails.append(f"{label}:L_mismatch")
    if not is_finite_num(s_emb.get("T")) or abs(float(s_emb["T"]) - exp_T) > 1e-12:
        integ_fails.append(f"{label}:T_mismatch")
    if not is_finite_num(s_emb.get("dt")) or abs(float(s_emb["dt"]) - exp_dt) > 1e-9:
        integ_fails.append(f"{label}:dt_mismatch")
    if exp_cfl is not None:
        if not is_finite_num(s_emb.get("cfl")) or abs(float(s_emb["cfl"]) - exp_cfl) > 1e-9:
            integ_fails.append(f"{label}:cfl_mismatch")
    if exp_niter is not None:
        if to_exact_int(s_emb.get("n_iter")) != exp_niter:
            integ_fails.append(f"{label}:n_iter_mismatch")
    if not is_finite_num(s_emb.get("gamma_max")) or abs(float(s_emb["gamma_max"]) - exp_gm) > 1e-12:
        integ_fails.append(f"{label}:gamma_max_mismatch")
    if not is_finite_num(s_emb.get("delta_shear")) or abs(float(s_emb["delta_shear"]) - exp_ds) > 1e-12:
        integ_fails.append(f"{label}:delta_shear_mismatch")
    if not is_finite_num(s_emb.get("tor_sign")) or abs(float(s_emb["tor_sign"]) - exp_ts) > 1e-12:
        integ_fails.append(f"{label}:tor_sign_mismatch")
    if not is_finite_num(s_emb.get("Omega_ref")) or abs(float(s_emb["Omega_ref"]) - OMEGA_REF) > 1e-6:
        integ_fails.append(f"{label}:Omega_ref_mismatch")
    if not is_finite_num(s_emb.get("A0")) or float(s_emb["A0"]) <= 0.0:
        integ_fails.append(f"{label}:invalid_A0")

    ts_ok, ts_msg = check_uniform_timestamps(ser, exp_T)
    if not ts_ok:
        integ_fails.append(f"{label}:timestamps:{ts_msg}")

    req_sample_keys = (
        "t", "H_tot", "E_abs", "Q_pi_e4", "Q_tor", "Q_tot", "R_routh", "B_tot",
        "deg_ambiguous_count", "C_re", "C_im", "phase", "phase_unwrapped", "phase_err",
        "shape_l2", "m2_quad_norm", "gauss_abs_rel0", "H_defect_frac",
        "eta_max", "pre_norm_max", "pre_tang_max",
    )
    req_ext_keys = [
        "max_eta_step", "max_pre_norm_step", "max_pre_tang_step",
        "max_ledger_rel_step", "max_gauss_rel0_step", "max_H_defect_frac_step",
    ]
    if label == "R2_per":
        req_ext_keys.append("max_ledger_rel_step_t55")

    for k in req_ext_keys:
        val = ext.get(k)
        if not is_finite_num(val):
            integ_fails.append(f"{label}:missing_or_nonfinite_ext:{k}")
        elif float(val) < 0.0:
            integ_fails.append(f"{label}:negative_ext:{k}({float(val):.2e})")

    if isinstance(ser, list):
        for idx, s in enumerate(ser):
            if not isinstance(s, dict):
                integ_fails.append(f"{label}:bad_sample_{idx}")
                continue
            for k in req_sample_keys:
                if not is_finite_num(s.get(k)):
                    integ_fails.append(f"{label}:missing_or_nonfinite_sample:{k}@{idx}")
            amb_i = to_exact_int(s.get("deg_ambiguous_count"))
            if amb_i is None or amb_i < 0:
                integ_fails.append(f"{label}:malformed_amb@{idx}")
            deg = s.get("deg")
            if not isinstance(deg, list) or len(deg) != 3 or not all(isinstance(d, int) and not isinstance(d, bool) for d in deg):
                integ_fails.append(f"{label}:malformed_deg@{idx}")

    if integ_fails:
        return {
            "integ_ok": False,
            "integ_fails": integ_fails,
            "replay_mismatches": replay_mismatches,
            "launch_dt": launch_dt,
            "launch_utc": launch_utc,
        }

    A0_emb = float(s_emb["A0"])
    cre0 = float(ser[0]["C_re"])
    cim0 = float(ser[0]["C_im"])
    sh0 = float(ser[0]["shape_l2"])
    H0 = float(ser[0]["H_tot"])
    Q_pi0 = float(ser[0]["Q_pi_e4"])
    Q_tor0 = float(ser[0]["Q_tor"])
    Q0 = Q_pi0 + Q_tor0
    R0 = H0 - OMEGA_REF * Q0
    B0 = float(ser[0]["B_tot"])
    if H0 <= 0.0 or B0 <= 0.0 or abs(Q0) <= 1e-12 or cre0 <= 0.0:
        integ_fails.append(f"{label}:nonpositive_H0_B0_Q0_or_Cre0")
        return {
            "integ_ok": False,
            "integ_fails": integ_fails,
            "replay_mismatches": replay_mismatches,
            "launch_dt": launch_dt,
            "launch_utc": launch_utc,
        }

    # Bind A_0 strictly to raw t=0 overlap C_re(0), C_im(0) == 0, shape_l2(0) == 0, E_abs(0) == 0
    if abs(cre0 - A0_emb) > 1e-10 * max(1.0, A0_emb):
        integ_fails.append(f"{label}:A0_vs_Cre0_mismatch({A0_emb:.10g} vs {cre0:.10g})")
    if abs(cim0) > 1e-10 * max(1.0, A0_emb):
        integ_fails.append(f"{label}:Cim0_nonzero({cim0:.3e})")
    if sh0 > 1e-10:
        integ_fails.append(f"{label}:shape_l2_0_nonzero({sh0:.3e})")
    if abs(float(ser[0]["E_abs"])) > 1e-12:
        integ_fails.append(f"{label}:E_abs_0_nonzero({float(ser[0]['E_abs']):.3e})")

    # Use raw C_re(0) as the denominator scale for all coherence / Cauchy-Schwarz identities
    A0 = cre0

    # Canonical charge sign/scale identities at t=0: Q_pi_e4(0) >= Omega_ref*A_0 > 0, tor_sign*Q_tor(0) > 0
    if Q_pi0 <= 0.0 or Q_pi0 < OMEGA_REF * A0 - 1e-6:
        integ_fails.append(f"{label}:Q_pi_e4_0_below_Omega_A0({Q_pi0:.6f}<{OMEGA_REF * A0:.6f})")
    if exp_ts * Q_tor0 <= 0.0:
        integ_fails.append(f"{label}:Q_tor_0_wrong_sign(tor_sign={exp_ts:+.0f},Q_tor0={Q_tor0:.6f})")

    ts: list[float] = []
    ph_unw: list[float] = []
    ph_errs: list[float] = []
    cohs: list[float] = []
    q_tots: list[float] = []
    m2_all: list[float] = []
    m2_late: list[float] = []

    max_amb = 0
    deg_ok = True
    max_b_rel = 0.0
    max_q_rel = 0.0
    max_shape = 0.0
    max_ledg_samp = 0.0
    max_ledg_samp_t55 = 0.0
    max_g0_samp = 0.0
    max_hdef_samp = 0.0
    max_eta_samp = 0.0
    max_pn_samp = 0.0
    max_pt_samp = 0.0

    ph_prev = 0.0
    prev_e_abs = float(ser[0]["E_abs"])
    for idx, s in enumerate(ser):
        t = float(s["t"])
        H = float(s["H_tot"])
        E_abs = float(s["E_abs"])
        sh = float(s["shape_l2"])
        m2_v = float(s["m2_quad_norm"])
        g0_s = float(s["gauss_abs_rel0"])
        hd_s = float(s["H_defect_frac"])
        eta_s = float(s["eta_max"])
        pn_s = float(s["pre_norm_max"])
        pt_s = float(s["pre_tang_max"])

        if sh < 0.0 or g0_s < 0.0 or hd_s < 0.0 or eta_s < 0.0 or pn_s < 0.0 or pt_s < 0.0 or E_abs < -1e-12:
            integ_fails.append(f"{label}:out_of_domain_sample_diag@{t:.2f}")
            return {
                "integ_ok": False,
                "integ_fails": integ_fails,
                "replay_mismatches": replay_mismatches,
                "launch_dt": launch_dt,
                "launch_utc": launch_utc,
            }
        if m2_v < -1e-12 or m2_v > 1.0 + 1e-12:
            integ_fails.append(f"{label}:m2_out_of_unit_range({m2_v:.6f})@{t:.2f}")
        if exp_gm == 0.0:
            if abs(E_abs) > 1e-12 * H0:
                integ_fails.append(f"{label}:E_abs_nonzero_on_undamped({E_abs:.3e})@{t:.2f}")
        else:
            if idx > 0 and E_abs < prev_e_abs - 1e-12 * H0:
                integ_fails.append(f"{label}:E_abs_nonmonotone({E_abs:.6e}<{prev_e_abs:.6e})@{t:.2f}")
        prev_e_abs = E_abs

        q_rec = float(s["Q_pi_e4"]) + float(s["Q_tor"])
        r_rec = H - OMEGA_REF * q_rec
        if abs(q_rec - float(s["Q_tot"])) > 1e-10:
            replay_mismatches.append(f"{label}:Q_tot_tamper@{t:.2f}")
        if abs(r_rec - float(s["R_routh"])) > 1e-10:
            replay_mismatches.append(f"{label}:R_routh_tamper@{t:.2f}")

        cre, cim = float(s["C_re"]), float(s["C_im"])
        c_abs = math.hypot(cre, cim)
        coh = c_abs / A0
        # Exact two-sided Cauchy-Schwarz bound: | |C(t)|/A_0 - 1 | <= shape_l2(t)/sqrt(A_0) + 1e-6
        if abs(coh - 1.0) > sh / math.sqrt(A0) + 1e-6:
            integ_fails.append(f"{label}:cauchy_schwarz_violation@{t:.2f}")

        ph = math.atan2(cim, cre)
        dwrap = abs(((ph - float(s["phase"]) + math.pi) % (2.0 * math.pi)) - math.pi)
        if dwrap > 1e-8:
            replay_mismatches.append(f"{label}:phase_tamper@{t:.2f}")

        # Bounded direct minimal-wrap unwrap (dph in (-pi, pi], zero while-loop)
        if idx == 0:
            ph_u = ph
        else:
            raw_dph = ph - ph_prev
            dph = ((raw_dph + math.pi) % (2.0 * math.pi)) - math.pi
            if dph <= -math.pi:
                dph += 2.0 * math.pi
            ph_u = ph_unw[-1] + dph
        ph_prev = ph
        pe = ph_u + OMEGA_REF * t

        if abs(ph_u - float(s["phase_unwrapped"])) > 1e-7:
            replay_mismatches.append(f"{label}:phase_unwrapped_tamper@{t:.2f}")
        if abs(pe - float(s["phase_err"])) > 1e-7:
            replay_mismatches.append(f"{label}:phase_err_tamper@{t:.2f}")

        if s["deg"] != [1, 1, 1]:
            deg_ok = False
        max_amb = max(max_amb, to_exact_int(s["deg_ambiguous_count"]) or 0)
        max_b_rel = max(max_b_rel, abs(float(s["B_tot"]) - B0) / B0)
        max_q_rel = max(max_q_rel, abs(q_rec - Q0) / abs(Q0))
        max_shape = max(max_shape, sh)
        ledg_cur = abs(H + E_abs - H0) / H0
        max_ledg_samp = max(max_ledg_samp, ledg_cur)
        if t <= 5.5 + 1e-9:
            max_ledg_samp_t55 = max(max_ledg_samp_t55, ledg_cur)
        max_g0_samp = max(max_g0_samp, g0_s)
        max_hdef_samp = max(max_hdef_samp, hd_s)
        max_eta_samp = max(max_eta_samp, eta_s)
        max_pn_samp = max(max_pn_samp, pn_s)
        max_pt_samp = max(max_pt_samp, pt_s)

        ts.append(t)
        ph_unw.append(ph_u)
        ph_errs.append(pe)
        cohs.append(coh)
        q_tots.append(q_rec)
        m2_all.append(m2_v)
        if t >= 0.5 * exp_T - 1e-9:
            m2_late.append(m2_v)

    om_fit = -float(np.polyfit(np.array(ts, dtype=np.float64), np.array(ph_unw, dtype=np.float64), 1)[0])
    freq_err = abs(om_fit - OMEGA_REF) / OMEGA_REF
    turns_obs = -ph_unw[-1] / (2.0 * math.pi)
    max_phase_err = max(abs(x) for x in ph_errs)
    min_coh = min(cohs)
    shape_norm = max_shape / math.sqrt(A0)
    min_cs_lb = 1.0 - shape_norm
    abs_frac = float(ser[-1]["E_abs"]) / H0
    final_g0 = float(ser[-1]["gauss_abs_rel0"])
    final_hdef = float(ser[-1]["H_defect_frac"])

    max_eta_step = float(ext["max_eta_step"])
    max_pn_step = float(ext["max_pre_norm_step"])
    max_pt_step = float(ext["max_pre_tang_step"])
    max_ledg_step = float(ext["max_ledger_rel_step"])
    max_g0_step = float(ext["max_gauss_rel0_step"])
    max_hdef_step = float(ext["max_H_defect_frac_step"])
    max_ledg_step_t55 = (
        float(ext["max_ledger_rel_step_t55"]) if is_finite_num(ext.get("max_ledger_rel_step_t55")) else None
    )

    if (
        max_eta_step + 1e-12 < max_eta_samp
        or max_pn_step + 1e-12 < max_pn_samp
        or max_pt_step + 1e-12 < max_pt_samp
        or max_ledg_step + 1e-12 < max_ledg_samp
        or max_g0_step + 1e-12 < max_g0_samp
        or max_hdef_step + 1e-12 < max_hdef_samp
    ):
        replay_mismatches.append(f"{label}:step_extrema_below_snapshot")

    if label == "R2_per" and max_ledg_step_t55 is not None:
        if max_ledg_step_t55 + 1e-12 < max_ledg_samp_t55 or max_ledg_step_t55 > max_ledg_step + 1e-12:
            replay_mismatches.append(f"{label}:step_extrema_t55_inconsistent")

    # Embedded per-run summary anti-tamper checks
    for key, val, tol in (
        ("H0", H0, 1e-10),
        ("Q0", Q0, 1e-10),
        ("B0", B0, 1e-10),
        ("Omega_fit", om_fit, 1e-8),
        ("min_coherence", min_coh, 1e-8),
        ("turns_observed", turns_obs, 1e-8),
        ("max_ledger_rel_step", max_ledg_step, 1e-10),
    ):
        if key in s_emb:
            if not is_finite_num(s_emb[key]) or abs(float(s_emb[key]) - val) > tol:
                replay_mismatches.append(f"{label}:summary_tamper:{key}")

    # Native single-run integrity bounds (G1 for primary, G6 native for G6)
    if not deg_ok:
        integ_fails.append(f"{label}:deg_not_111")
    if max_amb > 0:
        integ_fails.append(f"{label}:deg_ambiguous({max_amb})")
    if max_eta_step > 0.999:
        integ_fails.append(f"{label}:eta_exceeds_0.999({max_eta_step:.6f})")
    if max_pn_step >= 1e-4 or max_pt_step >= 1e-4:
        integ_fails.append(f"{label}:pre_proj_defect(pn={max_pn_step:.2e},pt={max_pt_step:.2e})")
    ledg_lim = 1e-4 if rung in ("R2", "dt2") else 1e-3
    hdef_lim = 0.01 if rung in ("R2", "dt2") else 0.05
    b_lim = 0.002 if rung in ("R2", "dt2") else 0.01
    if max_ledg_step >= ledg_lim:
        integ_fails.append(f"{label}:ledger({max_ledg_step:.2e}>={ledg_lim:.2e})")
    if max_hdef_step >= hdef_lim:
        integ_fails.append(f"{label}:H_defect({max_hdef_step:.4f}>={hdef_lim})")
    if max_b_rel >= b_lim:
        integ_fails.append(f"{label}:B_drift({max_b_rel:.5f}>={b_lim})")

    return {
        "integ_ok": len(integ_fails) == 0,
        "integ_fails": integ_fails,
        "replay_mismatches": replay_mismatches,
        "H0": H0,
        "Q0": Q0,
        "Q_pi0": Q_pi0,
        "Q_tor0": Q_tor0,
        "R0": R0,
        "B0": B0,
        "A0": A0,
        "Omega_fit": om_fit,
        "freq_err": freq_err,
        "turns_obs": turns_obs,
        "max_phase_err": max_phase_err,
        "min_coh": min_coh,
        "min_cs_lb": min_cs_lb,
        "max_shape": max_shape,
        "shape_norm": shape_norm,
        "max_q_rel": max_q_rel,
        "abs_frac": abs_frac,
        "final_g0": final_g0,
        "final_hdef": final_hdef,
        "m2_0": m2_all[0],
        "m2_end": m2_all[-1],
        "m2_late_mean": float(np.mean(m2_late)),
        "m2_late_max": max(m2_late),
        "ph_unw": ph_unw,
        "cohs": cohs,
        "q_tots": q_tots,
        "max_eta_step": max_eta_step,
        "max_ledger_rel_step": max_ledg_step,
        "max_ledger_rel_step_t55": max_ledg_step_t55,
        "max_hdef_step": max_hdef_step,
        "max_b_rel": max_b_rel,
        "launch_dt": launch_dt,
        "launch_utc": launch_utc,
    }


# ---------------------------------------------------------------------------
# Shared Physical Predicate Evaluators (Used Identically by R1, R2, and G6)
# ---------------------------------------------------------------------------
def _eval_g2_rung(
    prefix: str,
    r_per: dict[str, Any],
    r_spg: dict[str, Any],
) -> tuple[dict[str, bool], list[str], dict[str, float]]:
    """Evaluate every physical G2 predicate on a (per, spg) pair."""
    spg_vs_per = abs(r_spg["Omega_fit"] - r_per["Omega_fit"]) / OMEGA_REF
    flags = {
        "per_turns": r_per["turns_obs"] >= 4.0,
        "per_freq_err": r_per["freq_err"] < 0.02,
        "per_phase_err": r_per["max_phase_err"] < 0.50,
        "per_min_coh": r_per["min_coh"] >= 0.92,
        "per_cs_lb": r_per["min_cs_lb"] >= 0.90,
        "per_Q_drift": r_per["max_q_rel"] < 0.10,
        "spg_turns": r_spg["turns_obs"] >= 4.0,
        "spg_freq_err": r_spg["freq_err"] < 0.02,
        "spg_vs_per_freq": spg_vs_per < 0.015,
        "spg_min_coh": r_spg["min_coh"] >= 0.92,
        "spg_abs": r_spg["abs_frac"] < 0.01,
    }
    fails: list[str] = []
    if not flags["per_turns"]:
        fails.append(f"g2:{prefix}_per_turns({r_per['turns_obs']:.3f}<4.0)")
    if not flags["per_freq_err"]:
        fails.append(f"g2:{prefix}_per_freq_err({r_per['freq_err']:.4f})")
    if not flags["per_phase_err"]:
        fails.append(f"g2:{prefix}_per_phase_err({r_per['max_phase_err']:.4f})")
    if not flags["per_min_coh"]:
        fails.append(f"g2:{prefix}_per_min_coh({r_per['min_coh']:.4f})")
    if not flags["per_cs_lb"]:
        fails.append(f"g2:{prefix}_per_cs_lb({r_per['min_cs_lb']:.4f})")
    if not flags["per_Q_drift"]:
        fails.append(f"g2:{prefix}_per_Q_drift({r_per['max_q_rel']:.4f})")
    if not flags["spg_turns"]:
        fails.append(f"g2:{prefix}_spg_turns({r_spg['turns_obs']:.3f}<4.0)")
    if not flags["spg_freq_err"]:
        fails.append(f"g2:{prefix}_spg_freq_err({r_spg['freq_err']:.4f})")
    if not flags["spg_vs_per_freq"]:
        fails.append(f"g2:{prefix}_spg_vs_per_freq({spg_vs_per:.4f}>=0.015)")
    if not flags["spg_min_coh"]:
        fails.append(f"g2:{prefix}_spg_min_coh({r_spg['min_coh']:.4f})")
    if not flags["spg_abs"]:
        fails.append(f"g2:{prefix}_spg_absorption({r_spg['abs_frac']:.4f}>=0.01)")

    metrics = {
        "per_turns": r_per["turns_obs"],
        "per_Omega_fit": r_per["Omega_fit"],
        "per_freq_err": r_per["freq_err"],
        "per_max_phase_err": r_per["max_phase_err"],
        "per_min_coh": r_per["min_coh"],
        "per_min_cs_lb": r_per["min_cs_lb"],
        "per_max_q_rel": r_per["max_q_rel"],
        "per_max_eta_step": r_per["max_eta_step"],
        "per_max_ledger_rel_step": r_per["max_ledger_rel_step"],
        "per_final_hdef": r_per["final_hdef"],
        "spg_turns": r_spg["turns_obs"],
        "spg_Omega_fit": r_spg["Omega_fit"],
        "spg_vs_per_freq_shift": spg_vs_per,
        "spg_min_coh": r_spg["min_coh"],
        "spg_abs_frac": r_spg["abs_frac"],
    }
    return flags, fails, metrics


def _eval_g4_shear(
    prefix: str,
    r_per: dict[str, Any],
    r_sh: dict[str, Any],
) -> tuple[dict[str, bool], list[str], dict[str, float]]:
    """Evaluate every physical G4 m=2 shear attenuation predicate on a (per, shear005) pair."""
    m0 = r_sh["m2_0"]
    flags = {
        "dR0_pos": r_sh["R0"] > r_per["R0"],
        "m2_0_resolved": m0 >= 0.03,
        "m2_late_mean": m0 > 0.0 and r_sh["m2_late_mean"] < 0.25 * m0,
        "m2_end": m0 > 0.0 and r_sh["m2_end"] < 0.30 * m0,
        "m2_late_max": m0 > 0.0 and r_sh["m2_late_max"] < 0.40 * m0,
        "shear_turns": r_sh["turns_obs"] >= 4.0,
        "shear_freq_err": r_sh["freq_err"] < 0.02,
        "shear_min_coh": r_sh["min_coh"] >= 0.90,
    }
    fails: list[str] = []
    if not flags["dR0_pos"]:
        fails.append(f"g4:{prefix}_dR0_nonpositive({r_sh['R0'] - r_per['R0']:.4e})")
    if not flags["m2_0_resolved"]:
        fails.append(f"g4:{prefix}_m2_0_too_small({m0:.4f}<0.03)")
    if not flags["m2_late_mean"]:
        fails.append(f"g4:{prefix}_m2_late_mean({r_sh['m2_late_mean']:.4f}>=0.25*{m0:.4f})")
    if not flags["m2_end"]:
        fails.append(f"g4:{prefix}_m2_end({r_sh['m2_end']:.4f}>=0.30*{m0:.4f})")
    if not flags["m2_late_max"]:
        fails.append(f"g4:{prefix}_m2_late_max({r_sh['m2_late_max']:.4f}>=0.40*{m0:.4f})")
    if not flags["shear_turns"]:
        fails.append(f"g4:{prefix}_shear_turns({r_sh['turns_obs']:.3f}<4.0)")
    if not flags["shear_freq_err"]:
        fails.append(f"g4:{prefix}_shear_freq_err({r_sh['freq_err']:.4f})")
    if not flags["shear_min_coh"]:
        fails.append(f"g4:{prefix}_shear_min_coh({r_sh['min_coh']:.4f})")

    metrics = {
        "dR0": r_sh["R0"] - r_per["R0"],
        "m2_0": m0,
        "m2_late_mean": r_sh["m2_late_mean"],
        "m2_end": r_sh["m2_end"],
        "m2_late_max": r_sh["m2_late_max"],
        "m2_end_ratio": r_sh["m2_end"] / max(m0, 1e-30),
        "shear_turns": r_sh["turns_obs"],
        "shear_freq_err": r_sh["freq_err"],
        "shear_min_coh": r_sh["min_coh"],
    }
    return flags, fails, metrics


def _eval_g5_tor_rev(
    prefix: str,
    r_per: dict[str, Any],
    r_rev: dict[str, Any],
) -> tuple[list[str], dict[str, bool], list[str], dict[str, Any]]:
    """Evaluate G5 toroidal-reversal initial split identities (P1/P2) and dynamical breakdown (P4)."""
    init_fails: list[str] = []
    if r_per["H0"] <= 0.0:
        init_fails.append(f"g5_init:{prefix}_H0_nonpositive")
    elif abs(r_rev["H0"] - r_per["H0"]) >= 1e-10 * r_per["H0"]:
        init_fails.append(f"g5_init:{prefix}_H0_not_invariant")

    if r_per["Q_pi0"] <= 0.0:
        init_fails.append(f"g5_init:{prefix}_Q_pi_e4_nonpositive")
    elif abs(r_rev["Q_pi0"] - r_per["Q_pi0"]) >= 1e-10 * r_per["Q_pi0"]:
        init_fails.append(f"g5_init:{prefix}_Q_pi_e4_not_invariant")

    if r_per["Q_tor0"] <= 0.0:
        init_fails.append(f"g5_init:{prefix}_Q_tor_nonpositive")
    elif abs(r_rev["Q_tor0"] + r_per["Q_tor0"]) >= 1e-10 * r_per["Q_tor0"]:
        init_fails.append(f"g5_init:{prefix}_Q_tor_not_negated")

    if r_per["Q0"] <= 0.0:
        init_fails.append(f"g5_init:{prefix}_Q0_nonpositive")
    else:
        if abs((r_rev["Q0"] - r_per["Q0"]) + 2.0 * r_per["Q_tor0"]) >= 1e-10 * r_per["Q0"]:
            init_fails.append(f"g5_init:{prefix}_Q0_shift_not_minus_2Qtor")
        if r_per["Q_tor0"] < 0.10 * r_per["Q0"]:
            init_fails.append(f"g5_init:{prefix}_Q_tor_share_below_10pct")

    sh_rev = r_rev["shape_norm"]
    sh_per = r_per["shape_norm"]
    flags = {
        "tor_rev_freq_err": r_rev["freq_err"] >= 0.15,
        "tor_rev_freq_worse": r_rev["freq_err"] > r_per["freq_err"],
        "tor_rev_phase_err": r_rev["max_phase_err"] >= 2.0,
        "tor_rev_shape_or_coh": (sh_rev >= 0.12) or (r_rev["min_coh"] < 0.93),
        "tor_rev_shape_worse": sh_rev > sh_per,
    }
    phys_fails: list[str] = []
    if not flags["tor_rev_freq_err"]:
        phys_fails.append(f"g5:{prefix}_tor_rev_freq_not_broken({r_rev['freq_err']:.4f}<0.15)")
    if not flags["tor_rev_freq_worse"]:
        phys_fails.append(f"g5:{prefix}_tor_rev_freq_not_worse_than_per")
    if not flags["tor_rev_phase_err"]:
        phys_fails.append(f"g5:{prefix}_tor_rev_phase_not_broken({r_rev['max_phase_err']:.4f}<2.0)")
    if not flags["tor_rev_shape_or_coh"]:
        phys_fails.append(f"g5:{prefix}_tor_rev_shape_and_coh_not_broken(sh_norm={sh_rev:.4f},coh={r_rev['min_coh']:.4f})")
    if not flags["tor_rev_shape_worse"]:
        phys_fails.append(f"g5:{prefix}_tor_rev_shape_not_worse_than_per")

    metrics: dict[str, Any] = {
        "Q_tor_share": (r_per["Q_tor0"] / r_per["Q0"]) if r_per["Q0"] > 0.0 else None,
        "Omega_fit": r_rev["Omega_fit"],
        "freq_err": r_rev["freq_err"],
        "max_phase_err": r_rev["max_phase_err"],
        "min_coh": r_rev["min_coh"],
        "shape_norm": sh_rev,
    }
    return init_fails, flags, phys_fails, metrics


# ---------------------------------------------------------------------------
# Exhaustive 4-Priority Evaluation Engine (Strict P1 -> P2 -> P3 -> P4)
# ---------------------------------------------------------------------------
def evaluate_m13_6(
    prim: Any,
    g6: Any,
    *,
    summary: Any = None,
    receipt_errors: list[str] | None = None,
    summary_load_error: str | None = None,
    summary_checked: bool = False,
    archive_binding: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Exhaustive 4-priority evaluation of M13.6 (Held-Out Omega_ref = 0.80 m_pi, Row 3)."""
    reasons: dict[str, list[str]] = {
        "G1": [],
        "G1_2d_physical": [],
        "G2": [],
        "G3": [],
        "G4": [],
        "G5_integrity": [],
        "G5_physical": [],
        "G6": [],
        "summary_mismatches": [],
    }
    scalars: dict[str, Any] = {}

    # 1. Primary header, Stage 2D BVP & pre-exec unit tests (G1; never trust bare booleans!)
    bvp_iok = False
    bvp_pflags: dict[str, bool] = {}
    bvp_m: dict[str, float] = {}
    if not isinstance(prim, dict):
        reasons["G1"].append("primary:missing_or_not_dict")
    else:
        if prim.get("schema_version") != SCHEMA_VERSION:
            reasons["G1"].append(f"primary:schema_version_mismatch({prim.get('schema_version')})")
        if prim.get("mode") != "registered":
            reasons["G1"].append(f"primary:mode_not_registered({prim.get('mode')})")
        if not is_finite_num(prim.get("Omega_ref")) or abs(float(prim["Omega_ref"]) - OMEGA_REF) > 1e-6:
            reasons["G1"].append(f"primary:Omega_ref_mismatch({prim.get('Omega_ref')})")

        bvp_iok, bvp_ifails, bvp_pflags, bvp_pfails, bvp_m = evaluate_2d_bvp(prim.get("bvp_2d"), is_g6=False)
        reasons["G1"].extend(bvp_ifails)
        reasons["G1_2d_physical"].extend(bvp_pfails)
        if bvp_iok:
            scalars["bvp_2d"] = bvp_m

        ut = prim.get("unit_tests")
        if not isinstance(ut, dict) or ut.get("passed") is not True:
            reasons["G1"].append("unit_tests:not_passed")
        else:
            if not (is_finite_num(ut.get("semidiscrete_dH_dt_rel")) and 0.0 <= float(ut["semidiscrete_dH_dt_rel"]) < 1e-11):
                reasons["G1"].append("unit_tests:dH_dt")
            if not (is_finite_num(ut.get("mag_variation_order")) and float(ut["mag_variation_order"]) >= 3.5):
                reasons["G1"].append("unit_tests:mag_order")
            if not (is_finite_num(ut.get("mag_drop_mut_err")) and float(ut["mag_drop_mut_err"]) > 0.50):
                reasons["G1"].append("unit_tests:mag_drop_mut")
            if not (is_finite_num(ut.get("mag_flip_mut_err")) and float(ut["mag_flip_mut_err"]) > 1.50):
                reasons["G1"].append("unit_tests:mag_flip_mut")
            if not (is_finite_num(ut.get("consumer_B_err")) and 0.0 <= abs(float(ut["consumer_B_err"])) < 0.02):
                reasons["G1"].append("unit_tests:consumer_B")
            if not (is_finite_num(ut.get("consumer_init_gauss")) and 0.0 <= float(ut["consumer_init_gauss"]) < 1e-12):
                reasons["G1"].append("unit_tests:consumer_gauss")
            if ut.get("eta_subpion_bound_ok") is not True:
                reasons["G1"].append("unit_tests:eta_subpion_flag")
            eta_init = ut.get("eta_max_init", ut.get("consumer_eta_max"))
            k4_om2 = ut.get("kappa4_omega2_bound", ut.get("eta_analytic_bound"))
            if not (is_finite_num(k4_om2) and abs(float(k4_om2) - ETA_ANALYTIC_BOUND_REF) <= 1e-10):
                reasons["G1"].append(f"unit_tests:kappa4_omega2_bound({k4_om2})")
            if not (is_finite_num(eta_init) and 0.0 <= float(eta_init) <= ETA_ANALYTIC_BOUND_REF + 1e-12 and float(eta_init) < 0.1):
                reasons["G1"].append(f"unit_tests:eta_max_init({eta_init})")
            if not (is_finite_num(ut.get("woodbury_vs_dense_err")) and 0.0 <= float(ut["woodbury_vs_dense_err"]) < 1e-13):
                reasons["G1"].append(f"unit_tests:woodbury_vs_dense_err({ut.get('woodbury_vs_dense_err')})")
            if not (is_finite_num(ut.get("parseval_hdef_err")) and 0.0 <= float(ut["parseval_hdef_err"]) < 1e-13):
                reasons["G1"].append(f"unit_tests:parseval_hdef_err({ut.get('parseval_hdef_err')})")
            if ut.get("cuda_checked") is not True:
                reasons["G1"].append("unit_tests:cuda_not_checked")
            c_err = ut.get("cuda_vs_py_rhs_err")
            if not (is_finite_num(c_err) and 0.0 <= float(c_err) < 1e-13):
                reasons["G1"].append(f"unit_tests:cuda_vs_py_rhs_err({c_err})")

    # 2. Primary 9-run arm set & raw-series analysis (G1 + embedded replay_mismatch -> G6)
    p_res: dict[str, dict[str, Any]] = {}
    runs = prim.get("runs") if isinstance(prim, dict) else None
    if not isinstance(runs, dict):
        reasons["G1"].append("primary:runs_missing_or_not_dict")
    else:
        present = set(runs.keys())
        expected = set(EXPECTED_PRIMARY_ARMS.keys())
        if present != expected:
            reasons["G1"].append(
                f"primary:arm_set_mismatch(missing={sorted(expected - present)},extra={sorted(present - expected)})"
            )
        for label, spec in EXPECTED_PRIMARY_ARMS.items():
            if label not in runs:
                continue
            r = analyze_single_rot_run(label, runs[label], spec, is_g6=False)
            p_res[label] = r
            reasons["G1"].extend(r["integ_fails"])
            reasons["G6"].extend([f"replay_mismatch:{m}" for m in r["replay_mismatches"]])
        if isinstance(prim, dict):
            reasons["G1"].extend(
                audit_attempt_provenance(prim, p_res, set(EXPECTED_PRIMARY_ARMS.keys()), prefix="primary")
            )

    def _has_obs(res_map: dict[str, dict[str, Any]], key: str) -> bool:
        return key in res_map and "Omega_fit" in res_map[key]

    # 3. Matched [0, 5.5] dt2 check (R2_dt2 vs R2_per) -> G1 (STRICT '<' above 1e-6 floor!)
    if _has_obs(p_res, "R2_per") and _has_obs(p_res, "R2_dt2"):
        a = p_res["R2_per"]
        b = p_res["R2_dt2"]
        a_ledg_t55 = a["max_ledger_rel_step_t55"]
        if a_ledg_t55 is None:
            reasons["G1"].append("dt2:missing_R2_per_max_ledger_rel_step_t55")
        elif not (b["max_ledger_rel_step"] < a_ledg_t55 or (a_ledg_t55 < 1e-6 and b["max_ledger_rel_step"] < 1e-6)):
            reasons["G1"].append(f"dt2:ledger_did_not_strictly_shrink({b['max_ledger_rel_step']:.2e}>={a_ledg_t55:.2e})")
        n_m = len(b["ph_unw"])
        max_dph = max(abs(a["ph_unw"][i] - b["ph_unw"][i]) for i in range(n_m))
        max_dc = max(abs(a["cohs"][i] - b["cohs"][i]) for i in range(n_m))
        max_dq = max(abs(a["q_tots"][i] - b["q_tots"][i]) / abs(a["Q0"]) for i in range(n_m))
        if max_dph >= 1e-3:
            reasons["G1"].append(f"dt2:phase_diff({max_dph:.2e})")
        if max_dc >= 1e-3:
            reasons["G1"].append(f"dt2:coh_diff({max_dc:.2e})")
        if max_dq >= 1e-3:
            reasons["G1"].append(f"dt2:Q_diff({max_dq:.2e})")
        scalars["dt2"] = {
            "R2_per_ledger_t55": a_ledg_t55,
            "R2_dt2_ledger": b["max_ledger_rel_step"],
            "max_phase_diff": max_dph,
            "max_coh_diff": max_dc,
            "max_Q_rel_diff": max_dq,
        }

    # 4. G3 strict '<' refinement (R1_per -> R2_per) & box isolation (R1_per -> R3_per) -> Priority 1
    g3_have = all(_has_obs(p_res, k) for k in ("R1_per", "R2_per", "R3_per"))
    if not g3_have:
        reasons["G3"].append("g3:missing_required_runs")
    else:
        r1, r2, r3 = p_res["R1_per"], p_res["R2_per"], p_res["R3_per"]
        for metric, floor in (
            ("final_g0", 0.05),
            ("final_hdef", 1e-3),
            ("max_q_rel", 0.01),
            ("max_shape", 0.02),
            ("freq_err", 0.002),
        ):
            if not (r2[metric] < r1[metric] or (r1[metric] < floor and r2[metric] < floor)):
                reasons["G3"].append(f"g3_refinement:{metric}(r1={r1[metric]:.4g},r2={r2[metric]:.4g})")
        box_om = abs(r3["Omega_fit"] - r1["Omega_fit"]) / OMEGA_REF
        box_coh = abs(r3["min_coh"] - r1["min_coh"])
        box_hd = abs(r3["final_hdef"] - r1["final_hdef"])
        if box_om >= 0.005:
            reasons["G3"].append(f"g3_box:Omega_fit({box_om:.4f})")
        if box_coh >= 0.01:
            reasons["G3"].append(f"g3_box:min_coh({box_coh:.4f})")
        if box_hd >= 0.005:
            reasons["G3"].append(f"g3_box:final_hdef({box_hd:.4f})")
        scalars["G3"] = {
            "box_Omega_shift": box_om,
            "box_coh_shift": box_coh,
            "box_hdef_shift": box_hd,
        }

    # 5. Primary G5 initial identity & dynamical breakdown (R1_tor_rev vs R1_per)
    r1_g5_flags: dict[str, bool] = {}
    g5_have = all(_has_obs(p_res, k) for k in ("R1_per", "R1_tor_rev"))
    if not g5_have:
        reasons["G5_integrity"].append("g5:missing_required_runs")
    else:
        g5_ifails, r1_g5_flags, g5_pfails, g5_m = _eval_g5_tor_rev("R1", p_res["R1_per"], p_res["R1_tor_rev"])
        reasons["G5_integrity"].extend(g5_ifails)
        reasons["G5_physical"].extend(g5_pfails)
        scalars["G5_R1"] = g5_m

    # 6. Primary G2 (on BOTH R1 and R2) & G4 (on BOTH R1 and R2)
    r1_g2_flags: dict[str, bool] = {}
    r1_g4_flags: dict[str, bool] = {}
    if all(_has_obs(p_res, k) for k in ("R1_per", "R1_spg")):
        r1_g2_flags, r1_g2_fails, r1_g2_m = _eval_g2_rung("R1", p_res["R1_per"], p_res["R1_spg"])
        reasons["G2"].extend(r1_g2_fails)
        scalars["G2_R1"] = r1_g2_m
    if all(_has_obs(p_res, k) for k in ("R2_per", "R2_spg")):
        _, r2_g2_fails, r2_g2_m = _eval_g2_rung("R2", p_res["R2_per"], p_res["R2_spg"])
        reasons["G2"].extend(r2_g2_fails)
        scalars["G2_R2"] = r2_g2_m

    if all(_has_obs(p_res, k) for k in ("R1_per", "R1_shear005")):
        r1_g4_flags, r1_g4_fails, r1_g4_m = _eval_g4_shear("R1", p_res["R1_per"], p_res["R1_shear005"])
        reasons["G4"].extend(r1_g4_fails)
        scalars["G4_R1"] = r1_g4_m
    if all(_has_obs(p_res, k) for k in ("R2_per", "R2_shear005")):
        _, r2_g4_fails, r2_g4_m = _eval_g4_shear("R2", p_res["R2_per"], p_res["R2_shear005"])
        reasons["G4"].extend(r2_g4_fails)
        scalars["G4_R2"] = r2_g4_m

    # 7. Independent G6 6th-order 3D + 2D BVP audit + receipt errors (Priority 2; evaluated after P1 precedence)
    if receipt_errors:
        reasons["G6"].extend(receipt_errors)

    if not isinstance(g6, dict):
        reasons["G6"].append("g6:missing_or_not_dict")
    else:
        if g6.get("schema_version") != SCHEMA_VERSION:
            reasons["G6"].append(f"g6:schema_version_mismatch({g6.get('schema_version')})")
        if g6.get("mode") != "registered":
            reasons["G6"].append(f"g6:mode_not_registered({g6.get('mode')})")
        if not is_finite_num(g6.get("Omega_ref")) or abs(float(g6["Omega_ref"]) - OMEGA_REF) > 1e-6:
            reasons["G6"].append(f"g6:Omega_ref_mismatch({g6.get('Omega_ref')})")

        e2c = g6.get("equation_to_code_audit")
        if (
            g6.get("equation_to_code_fidelity") is not True
            or not isinstance(e2c, dict)
            or e2c.get("equation_to_code_fidelity") is not True
            or e2c.get("issues") != []
        ):
            reasons["G6"].append("g6:equation_to_code_fidelity_failed")
        else:
            if to_exact_int(e2c.get("iim_n_iter")) != G6_N_ITER_REF:
                reasons["G6"].append(f"g6:e2c_iim_n_iter({e2c.get('iim_n_iter')})")
            if not is_finite_num(e2c.get("iim_dt")) or abs(float(e2c["iim_dt"]) - DT_G6_REF) > 1e-12:
                reasons["G6"].append(f"g6:e2c_iim_dt({e2c.get('iim_dt')})")
            if e2c.get("cuda_checked") is not True:
                reasons["G6"].append("g6:e2c_cuda_not_checked")
            for ek, elim in (
                ("cholesky_vs_kkt_err", 1e-12),
                ("g6_semidiscrete_dH_dt_rel", 1e-11),
                ("g6_iim_reversibility_err", 1e-7),
                ("iim_step_pre_norm", 1e-7),
                ("iim_step_pre_tang", 1e-7),
                ("cuda_vs_python_rhs_rel_err", 1e-13),
            ):
                ev = e2c.get(ek)
                if not (is_finite_num(ev) and 0.0 <= float(ev) < elim):
                    reasons["G6"].append(f"g6:e2c_numeric_bound:{ek}({ev})")

        # Independent Stage 2D BVP cross-check (0.1% quantitative + FULL per-clause same-side parity)
        g6_biok, g6_bifails, g6_bpflags, _, g6_bm = evaluate_2d_bvp(g6.get("bvp_2d_audit"), is_g6=True)
        if not g6_biok:
            reasons["G6"].extend([f"g6_bvp2d:{m}" for m in g6_bifails])
        else:
            scalars["G6_bvp_2d"] = g6_bm
            if bvp_iok:
                for k in ("E", "J", "Lambda"):
                    if abs(g6_bm[k] - bvp_m[k]) / abs(bvp_m[k]) > 0.001:
                        reasons["G6"].append(f"g6_bvp2d_quant:{k}")
                for fk, p_val in bvp_pflags.items():
                    if g6_bpflags.get(fk) != p_val:
                        reasons["G6"].append(f"g6_straddle_bvp2d:{fk}")

        # Independent G6 4-run 3D audit
        g6_runs = g6.get("runs")
        if not isinstance(g6_runs, dict) or set(g6_runs.keys()) != set(EXPECTED_G6_ARMS.keys()):
            reasons["G6"].append("g6:arm_set_mismatch")
        else:
            g6_res: dict[str, dict[str, Any]] = {}
            for label, spec in EXPECTED_G6_ARMS.items():
                r = analyze_single_rot_run(label, g6_runs[label], spec, is_g6=True)
                g6_res[label] = r
                if not r["integ_ok"]:
                    reasons["G6"].extend([f"g6_native:{m}" for m in r["integ_fails"]])
                reasons["G6"].extend([f"g6_replay_mismatch:{m}" for m in r["replay_mismatches"]])
            reasons["G6"].extend(
                audit_attempt_provenance(g6, g6_res, set(EXPECTED_G6_ARMS.keys()), prefix="g6")
            )

            if all(_has_obs(g6_res, k) for k in EXPECTED_G6_ARMS):
                g6_g2_flags, _, g6_g2_m = _eval_g2_rung("G6", g6_res["G6_R1_per"], g6_res["G6_R1_spg"])
                g6_g4_flags, _, g6_g4_m = _eval_g4_shear("G6", g6_res["G6_R1_per"], g6_res["G6_R1_shear005"])
                g6_g5_ifails, g6_g5_flags, _, g6_g5_m = _eval_g5_tor_rev("G6", g6_res["G6_R1_per"], g6_res["G6_R1_tor_rev"])
                reasons["G6"].extend([f"g6_native:{m}" for m in g6_g5_ifails])
                scalars["G6_G2"] = g6_g2_m
                scalars["G6_G4"] = g6_g4_m
                scalars["G6_G5"] = g6_g5_m

                if all(_has_obs(p_res, k) for k in ("R1_per", "R1_spg", "R1_shear005", "R1_tor_rev")):
                    for short in ("R1_per", "R1_spg", "R1_shear005"):
                        pr = p_res[short]
                        gr = g6_res[f"G6_{short}"]
                        if abs(gr["Omega_fit"] - pr["Omega_fit"]) / OMEGA_REF > 0.02:
                            reasons["G6"].append(f"g6_quant_omega:{short}")
                    for short in ("R1_per", "R1_spg", "R1_shear005", "R1_tor_rev"):
                        pr = p_res[short]
                        gr = g6_res[f"G6_{short}"]
                        if abs(gr["min_coh"] - pr["min_coh"]) > 0.03:
                            reasons["G6"].append(f"g6_quant_coh:{short}")
                    if abs(g6_res["G6_R1_spg"]["abs_frac"] - p_res["R1_spg"]["abs_frac"]) > 0.005:
                        reasons["G6"].append("g6_quant_spg_abs")
                    if abs(g6_res["G6_R1_shear005"]["m2_late_mean"] - p_res["R1_shear005"]["m2_late_mean"]) > 0.01:
                        reasons["G6"].append("g6_quant_m2")
                    if abs(g6_res["G6_R1_tor_rev"]["Omega_fit"] - p_res["R1_tor_rev"]["Omega_fit"]) / OMEGA_REF > 0.05:
                        reasons["G6"].append("g6_quant_tor_rev")

                    # FULL same-side parity across EVERY shared physical limit (G2, G4, G5)
                    for fk, r1_val in r1_g2_flags.items():
                        if g6_g2_flags.get(fk) != r1_val:
                            reasons["G6"].append(f"g6_straddle_g2:{fk}")
                    for fk, r1_val in r1_g4_flags.items():
                        if g6_g4_flags.get(fk) != r1_val:
                            reasons["G6"].append(f"g6_straddle_g4:{fk}")
                    for fk, r1_val in r1_g5_flags.items():
                        if g6_g5_flags.get(fk) != r1_val:
                            reasons["G6"].append(f"g6_straddle_g5:{fk}")

    # 8. Build structured verdict (BEFORE summary verification so valid summary matches)
    def _build_result(cur_reasons: dict[str, list[str]]) -> dict[str, Any]:
        p1_ok = not (cur_reasons["G1"] or cur_reasons["G3"] or cur_reasons["G5_integrity"])
        p2_ok = not (cur_reasons["G6"] or cur_reasons["summary_mismatches"])
        g1_2d_phys_ok = bvp_iok and (not cur_reasons["G1_2d_physical"])
        g2_ok = (not cur_reasons["G2"]) and ("G2_R1" in scalars) and ("G2_R2" in scalars)
        g4_ok = (not cur_reasons["G4"]) and ("G4_R1" in scalars) and ("G4_R2" in scalars)
        g5_ok = g5_have and (not cur_reasons["G5_integrity"]) and (not cur_reasons["G5_physical"])

        if not p1_ok:
            priority, verdict = 1, VERDICT_P1
        elif not p2_ok:
            priority, verdict = 2, VERDICT_P2
        elif g1_2d_phys_ok and g2_ok and g4_ok and g5_ok:
            priority, verdict = 3, VERDICT_P3
        else:
            priority, verdict = 4, VERDICT_P4

        gates = {
            "G1": (len(cur_reasons["G1"]) == 0) and g1_2d_phys_ok,
            "G2": p1_ok and g2_ok,
            "G3": len(cur_reasons["G3"]) == 0,
            "G4": p1_ok and g4_ok,
            "G5": g5_ok,
            "G6": p2_ok,
        }
        out_res: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "verdict": verdict,
            "priority": priority,
            "gates": gates,
            "reasons": cur_reasons,
            "scalars": scalars,
        }
        if archive_binding is not None:
            out_res["archive_binding"] = archive_binding
        return out_res

    base_res = _build_result(copy.deepcopy(reasons))

    # 9. Summary verification (Priority 2 on mismatch; NEVER masks P1!)
    if summary_checked:
        if summary_load_error is not None:
            reasons["summary_mismatches"].append(summary_load_error)
        else:
            reasons["summary_mismatches"].extend(verify_summary_payload(summary, base_res))
        return _build_result(reasons)

    return base_res


# ---------------------------------------------------------------------------
# Synthetic Clean Bundle Builder & 52 Targeted Single-Fault Mutation Fixtures
# ---------------------------------------------------------------------------
SYNTH_PIN = "1" * 40
SYNTH_ARCH_COMMIT = "2" * 40


def _make_synth_rot_run(
    N: int,
    L: float,
    T: float,
    dt: float,
    gamma_max: float,
    delta_shear: float,
    tor_sign: float,
    *,
    cfl: float | None = 0.20,
    n_iter: int | None = None,
    om_eff: float = OMEGA_REF,
    H0: float = 14.88,
    Q_pi0: float = 0.415,
    Q_tor0: float = 0.095,
    A0: float = 0.26,
    q_drift_end: float = 0.01,
    shape_end: float = 0.015,
    coh_end: float = 0.985,
    abs_frac: float = 0.0,
    m2_0: float = 0.0,
    m2_decay: float = 0.35,
    m2_floor_frac: float = 0.05,
    g0_end: float = 0.04,
    hdef_end: float = 8e-4,
    ledg_step: float = 1e-6,
    ledg_step_t55: float | None = None,
    eta_step: float = 0.028,
) -> dict[str, Any]:
    n_pts = int(round(T / DT_REC)) + 1
    q_tor_init = tor_sign * Q_tor0
    Q0 = Q_pi0 + q_tor_init

    series = []
    for i in range(n_pts):
        t = round(i * DT_REC, 8)
        frac = t / max(T, 1e-12)
        ph_u = -om_eff * t
        ph_w = ((ph_u + math.pi) % (2.0 * math.pi)) - math.pi
        pe = ph_u + OMEGA_REF * t
        coh = 1.0 - (1.0 - coh_end) * frac
        sh = shape_end * frac
        cre = A0 * coh * math.cos(ph_w)
        cim = A0 * coh * math.sin(ph_w)
        E_abs = H0 * abs_frac * frac
        H_t = H0 - E_abs + H0 * 0.4 * ledg_step * math.sin(t)
        q_pi = Q_pi0 * (1.0 - q_drift_end * frac)
        q_tor = q_tor_init * (1.0 - 0.5 * q_drift_end * frac)
        q_tot = q_pi + q_tor
        r_routh = H_t - OMEGA_REF * q_tot
        m2_v = m2_0 * (m2_floor_frac + (1.0 - m2_floor_frac) * math.exp(-m2_decay * t)) if m2_0 > 0.0 else 0.0
        series.append({
            "t": t,
            "H_tot": H_t,
            "E_abs": E_abs,
            "Q_pi_e4": q_pi,
            "Q_tor": q_tor,
            "Q_tot": q_tot,
            "R_routh": r_routh,
            "B_tot": 0.9996,
            "deg": [1, 1, 1],
            "deg_ambiguous_count": 0,
            "C_re": cre,
            "C_im": cim,
            "phase": ph_w,
            "phase_unwrapped": ph_u,
            "phase_err": pe,
            "shape_l2": sh,
            "m2_quad_norm": m2_v,
            "gauss_abs_rel0": g0_end * frac,
            "H_defect_frac": hdef_end * (frac * frac),
            "eta_max": eta_step * 0.98,
            "pre_norm_max": 1e-7,
            "pre_tang_max": 1e-7,
        })

    ts_arr = np.array([row["t"] for row in series], dtype=np.float64)
    ph_arr = np.array([row["phase_unwrapped"] for row in series], dtype=np.float64)
    om_fit = -float(np.polyfit(ts_arr, ph_arr, 1)[0])
    turns_obs = float(-ph_arr[-1] / (2.0 * math.pi))
    min_coh = float(min(math.hypot(row["C_re"], row["C_im"]) / A0 for row in series))

    summ: dict[str, Any] = {
        "complete": True,
        "incomplete": False,
        "nonfinite_at": None,
        "launch_utc": "2026-12-28T00:00:00Z",
        "attempt_id": "00000000-0000-0000-0000-000000000001",
        "Omega_ref": OMEGA_REF,
        "N": N,
        "L": L,
        "T": T,
        "dt": dt,
        "gamma_max": gamma_max,
        "delta_shear": delta_shear,
        "tor_sign": tor_sign,
        "A0": A0,
        "H0": series[0]["H_tot"],
        "Q0": Q0,
        "B0": series[0]["B_tot"],
        "Omega_fit": om_fit,
        "min_coherence": min_coh,
        "turns_observed": turns_obs,
        "max_ledger_rel_step": ledg_step,
    }
    if cfl is not None:
        summ["cfl"] = cfl
    if n_iter is not None:
        summ["n_iter"] = n_iter

    ext: dict[str, Any] = {
        "max_eta_step": eta_step,
        "max_pre_norm_step": 2e-7,
        "max_pre_tang_step": 2e-7,
        "max_ledger_rel_step": ledg_step,
        "max_ledger_rel_step_t55": ledg_step if ledg_step_t55 is None else ledg_step_t55,
        "max_gauss_rel0_step": g0_end,
        "max_H_defect_frac_step": hdef_end,
    }
    return {"summary": summ, "step_extrema": ext, "series": series}


def _to_g6_run(r_in: dict[str, Any]) -> dict[str, Any]:
    r = copy.deepcopy(r_in)
    r["summary"]["dt"] = DT_G6_REF
    r["summary"]["n_iter"] = G6_N_ITER_REF
    r["summary"].pop("cfl", None)
    return r


def make_clean_m13_6_fixture() -> tuple[dict[str, Any], dict[str, Any]]:
    dt_r2 = 0.25 / 30.0
    dt_dt2 = 0.25 / 60.0
    E_2d = 14.882
    lam_pi_2d = 0.34805
    lam_tor_2d = 0.07400
    lam_2d = lam_pi_2d + lam_tor_2d
    J_2d = OMEGA_REF * lam_2d
    R_2d = E_2d - OMEGA_REF * J_2d
    E_stat_2d = 14.559515
    lam_stat_2d = 0.353297
    R_rig_2d = E_stat_2d - 0.5 * (OMEGA_REF ** 2) * lam_stat_2d
    fine_E_2d = E_2d * (1.0 + 2.1e-5)
    fine_J_2d = J_2d * (1.0 + 3.4e-5)
    bvp_2d = {
        "Omega_ref": OMEGA_REF,
        "Omega_over_mpi": 0.80,
        "B_2d": 1.0 + 2e-11,
        "grad_norm": 4.2e-7,
        "E": E_2d,
        "J": J_2d,
        "Lambda": lam_2d,
        "Lambda_pi_e4": lam_pi_2d,
        "Lambda_tor": lam_tor_2d,
        "E_static": E_stat_2d,
        "Lambda_static": lam_stat_2d,
        "R_omega": R_2d,
        "R_omega_rigid": R_rig_2d,
        "ang_rms_F_frac": 0.042,
        "hess_R_min": 0.812,
        "hess_J_min": 0.848,
        "hess_wrong_schur_min": -38.5,
        "fine_E": fine_E_2d,
        "fine_J": fine_J_2d,
        "larger_reg_dE_rel": abs(fine_E_2d - E_2d) / abs(fine_E_2d),
        "larger_reg_dJ_rel": abs(fine_J_2d - J_2d) / abs(fine_J_2d),
    }

    runs = {
        "R1_per": _make_synth_rot_run(96, 6.0, 22.0, 0.0125, 0.0, 0.0, 1.0, om_eff=OMEGA_REF * 0.991, q_drift_end=0.045, shape_end=0.040, coh_end=0.960, g0_end=0.14, hdef_end=6.0e-3, ledg_step=4.0e-6),
        "R1_spg": _make_synth_rot_run(96, 6.0, 22.0, 0.0125, 2.0, 0.0, 1.0, om_eff=OMEGA_REF * 0.9908, q_drift_end=0.046, shape_end=0.041, coh_end=0.959, abs_frac=4.5e-4, g0_end=0.14, hdef_end=6.0e-3, ledg_step=4.0e-6),
        "R1_shear005": _make_synth_rot_run(96, 6.0, 22.0, 0.0125, 0.0, 0.05, 1.0, H0=14.915, om_eff=OMEGA_REF * 0.9905, q_drift_end=0.045, shape_end=0.042, coh_end=0.956, m2_0=0.049, m2_decay=0.35, m2_floor_frac=0.04, g0_end=0.14, hdef_end=6.0e-3, ledg_step=5.0e-6),
        "R1_tor_rev": _make_synth_rot_run(96, 6.0, 22.0, 0.0125, 0.0, 0.0, -1.0, om_eff=OMEGA_REF * 0.62, q_drift_end=0.08, shape_end=0.38, coh_end=0.68, g0_end=0.08, hdef_end=1.8e-3, ledg_step=2.0e-5),
        "R2_per": _make_synth_rot_run(144, 6.0, 22.0, dt_r2, 0.0, 0.0, 1.0, om_eff=OMEGA_REF * 0.9985, q_drift_end=0.008, shape_end=0.012, coh_end=0.988, g0_end=0.035, hdef_end=4.5e-4, ledg_step=2.0e-6, ledg_step_t55=1.5e-6),
        "R2_spg": _make_synth_rot_run(144, 6.0, 22.0, dt_r2, 2.0, 0.0, 1.0, om_eff=OMEGA_REF * 0.9984, q_drift_end=0.008, shape_end=0.012, coh_end=0.988, abs_frac=3.8e-4, g0_end=0.035, hdef_end=4.5e-4, ledg_step=6.0e-7),
        "R2_shear005": _make_synth_rot_run(144, 6.0, 22.0, dt_r2, 0.0, 0.05, 1.0, H0=14.915, om_eff=OMEGA_REF * 0.9982, q_drift_end=0.008, shape_end=0.014, coh_end=0.984, m2_0=0.049, m2_decay=0.35, m2_floor_frac=0.04, g0_end=0.035, hdef_end=4.5e-4, ledg_step=7.0e-7),
        "R3_per": _make_synth_rot_run(128, 8.0, 22.0, 0.0125, 0.0, 0.0, 1.0, om_eff=OMEGA_REF * 0.9912, q_drift_end=0.045, shape_end=0.040, coh_end=0.9605, g0_end=0.14, hdef_end=6.0e-3, ledg_step=4.0e-6),
        "R2_dt2": _make_synth_rot_run(144, 6.0, 5.5, dt_dt2, 0.0, 0.0, 1.0, cfl=0.10, om_eff=OMEGA_REF * 0.9985, q_drift_end=0.002, shape_end=0.003, coh_end=0.997, g0_end=0.00875, hdef_end=2.8125e-5, ledg_step=2.0e-7),
    }

    prim = {
        "schema_version": SCHEMA_VERSION,
        "task": "M13.6",
        "mode": "registered",
        "Omega_over_mpi": 0.80,
        "Omega_ref": OMEGA_REF,
        "bvp_2d": copy.deepcopy(bvp_2d),
        "unit_tests": {
            "passed": True,
            "semidiscrete_dH_dt_rel": 7.4e-18,
            "mag_variation_order": 3.93,
            "mag_drop_mut_err": 1.0000,
            "mag_flip_mut_err": 1.9999,
            "consumer_B_err": 8.8e-3,
            "consumer_init_gauss": 1.3e-15,
            "consumer_eta_max": 0.0195,
            "eta_max_init": 0.0195,
            "eta_analytic_bound": ETA_ANALYTIC_BOUND_REF,
            "kappa4_omega2_bound": ETA_ANALYTIC_BOUND_REF,
            "eta_subpion_bound_ok": True,
            "woodbury_vs_dense_err": 1.1e-16,
            "parseval_hdef_err": 1.2e-16,
            "cuda_checked": True,
            "cuda_vs_py_rhs_err": 4.1e-14,
        },
        "runs": runs,
    }

    bvp_g6 = copy.deepcopy(bvp_2d)
    bvp_g6["cheb_radial_max_res"] = 1.01e-11
    bvp_g6["retained_modes"] = 186
    bvp_g6["total_modes"] = 204
    g6 = {
        "schema_version": SCHEMA_VERSION,
        "task": "M13.6",
        "mode": "registered",
        "Omega_over_mpi": 0.80,
        "Omega_ref": OMEGA_REF,
        "equation_to_code_fidelity": True,
        "equation_to_code_audit": {
            "equation_to_code_fidelity": True,
            "issues": [],
            "iim_n_iter": G6_N_ITER_REF,
            "iim_dt": DT_G6_REF,
            "cholesky_vs_kkt_err": 5.6e-17,
            "g6_semidiscrete_dH_dt_rel": 2.9e-18,
            "g6_iim_reversibility_err": 1.3e-10,
            "iim_step_pre_norm": 2.3e-14,
            "iim_step_pre_tang": 3.9e-13,
            "cuda_checked": True,
            "cuda_vs_python_rhs_rel_err": 6.4e-14,
        },
        "bvp_2d_audit": bvp_g6,
        "runs": {
            "G6_R1_per": _to_g6_run(runs["R1_per"]),
            "G6_R1_spg": _to_g6_run(runs["R1_spg"]),
            "G6_R1_shear005": _to_g6_run(runs["R1_shear005"]),
            "G6_R1_tor_rev": _to_g6_run(runs["R1_tor_rev"]),
        },
    }
    return prim, g6


def _nonempty_reason_keys(res: dict[str, Any]) -> list[str]:
    return [k for k, v in res["reasons"].items() if v]


def _make_receipt(
    prim_bytes: bytes,
    g6_bytes: bytes,
    *,
    archive_commit: str = SYNTH_ARCH_COMMIT,
    solver_pin: str = SYNTH_PIN,
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "archive_commit": archive_commit,
        "solver_pin": solver_pin,
        "files": {
            "m13_6_primary.json": {
                "sha256": hashlib.sha256(prim_bytes).hexdigest(),
                "bytes": len(prim_bytes),
            },
            "m13_6_g6.json": {
                "sha256": hashlib.sha256(g6_bytes).hexdigest(),
                "bytes": len(g6_bytes),
            },
        },
    }


def run_fixtures() -> int:
    """Run 72 targeted single-fault mutation fixtures (targeted isolation, not claiming exhaustive compound coverage)."""
    passed = 0
    total = 0
    dt_r2 = 0.25 / 30.0
    dt_dt2 = 0.25 / 60.0

    def _assert_fixture(
        name: str,
        res: dict[str, Any],
        exp_priority: int,
        exp_verdict: str,
        extra_pred: Any = None,
    ) -> None:
        nonlocal passed, total
        total += 1
        ok = (
            res["priority"] == exp_priority
            and res["verdict"] == exp_verdict
            and (extra_pred is None or bool(extra_pred(res)))
        )
        if not ok:
            raise AssertionError(
                f"Fixture {name} FAILED: got priority={res['priority']} verdict={res['verdict']} "
                f"gates={res['gates']} reasons={res['reasons']}"
            )
        passed += 1
        brief = {k: v[:1] for k, v in res["reasons"].items() if v}
        print(f"[PASS] {name:50s} -> P{res['priority']} {res['verdict']} {brief}")

    # 1. Clean baseline P3 + full CLI .json.gz receipt & summary round-trip with --expected-pin
    p, g = make_clean_m13_6_fixture()
    res_clean = evaluate_m13_6(p, g)
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        pb = strict_json_dumps(p).encode("utf-8")
        gb = strict_json_dumps(g).encode("utf-8")
        with gzip.open(tdp / "m13_6_primary.json.gz", "wb") as fh:
            fh.write(pb)
        with gzip.open(tdp / "m13_6_g6.json.gz", "wb") as fh:
            fh.write(gb)
        rcpt_p = tdp / "receipt.json"
        rcpt_p.write_text(strict_json_dumps(_make_receipt(pb, gb)), encoding="utf-8")
        sum_p = tdp / "summary.json"
        buf_w = io.StringIO()
        with redirect_stdout(buf_w):
            rc_w = main([
                "--data-dir", str(tdp), "--receipt-json", str(rcpt_p),
                "--expected-pin", SYNTH_PIN, "--write-summary", str(sum_p), "--json",
            ])
        buf_v = io.StringIO()
        with redirect_stdout(buf_v):
            rc_v = main([
                "--data-dir", str(tdp), "--receipt-json", str(rcpt_p),
                "--expected-pin", SYNTH_PIN, "--summary-json", str(sum_p), "--json",
            ])
        res_cli = strict_json_loads(buf_v.getvalue())
    _assert_fixture(
        "01_clean_baseline_and_gz_cli_roundtrip_p3",
        res_cli, 3, VERDICT_P3,
        lambda r: rc_w == 0 and rc_v == 0 and res_clean["priority"] == 3 and all(r["gates"].values()) and not _nonempty_reason_keys(r),
    )

    # 2. Exact hyperbolicity boundary max_eta_step == 0.999 stays P3
    p, g = make_clean_m13_6_fixture()
    p["runs"]["R2_per"]["step_extrema"]["max_eta_step"] = 0.999
    _assert_fixture("02_exact_eta_boundary_0999_p3", evaluate_m13_6(p, g), 3, VERDICT_P3)

    # 3. Per-step eta > 0.999 -> P1 G1 alone
    p, g = make_clean_m13_6_fixture()
    p["runs"]["R2_per"]["step_extrema"]["max_eta_step"] = 1.001
    _assert_fixture(
        "03_per_step_eta_crossing_p1", evaluate_m13_6(p, g), 1, VERDICT_P1,
        lambda r: _nonempty_reason_keys(r) == ["G1"] and any("eta_exceeds_0.999" in s for s in r["reasons"]["G1"]),
    )

    # 4. Negative step extremum -> P1 G1
    p, g = make_clean_m13_6_fixture()
    p["runs"]["R2_per"]["step_extrema"]["max_H_defect_frac_step"] = -1e-4
    _assert_fixture(
        "04_negative_step_extrema_p1", evaluate_m13_6(p, g), 1, VERDICT_P1,
        lambda r: any("negative_ext:max_H_defect_frac_step" in s for s in r["reasons"]["G1"]),
    )

    # 5. Tight R2 ledger bound fail (>= 1e-4) -> P1 G1 alone
    p, g = make_clean_m13_6_fixture()
    p["runs"]["R2_per"]["step_extrema"]["max_ledger_rel_step"] = 2.0e-4
    p["runs"]["R2_per"]["summary"]["max_ledger_rel_step"] = 2.0e-4
    _assert_fixture(
        "05_r2_ledger_exceeds_limit_p1", evaluate_m13_6(p, g), 1, VERDICT_P1,
        lambda r: _nonempty_reason_keys(r) == ["G1"] and any("R2_per:ledger(" in s for s in r["reasons"]["G1"]),
    )

    # 6. Tight R2 H_defect bound fail (>= 0.01) -> P1 G1
    p, g = make_clean_m13_6_fixture()
    p["runs"]["R2_per"]["step_extrema"]["max_H_defect_frac_step"] = 0.015
    _assert_fixture(
        "06_r2_hdef_exceeds_limit_p1", evaluate_m13_6(p, g), 1, VERDICT_P1,
        lambda r: any("R2_per:H_defect(" in s for s in r["reasons"]["G1"]),
    )

    # 7. Tight R2 baryon drift fail (>= 0.002) -> P1 G1 alone
    p, g = make_clean_m13_6_fixture()
    p["runs"]["R2_per"]["series"][40]["B_tot"] = 0.996
    _assert_fixture(
        "07_r2_baryon_drift_exceeds_limit_p1", evaluate_m13_6(p, g), 1, VERDICT_P1,
        lambda r: _nonempty_reason_keys(r) == ["G1"] and any("R2_per:B_drift(" in s for s in r["reasons"]["G1"]),
    )

    # 8. Topological degree deg != [1,1,1] -> P1 G1 alone
    p, g = make_clean_m13_6_fixture()
    p["runs"]["R2_per"]["series"][12]["deg"] = [1, 0, 1]
    _assert_fixture(
        "08_deg_not_111_p1", evaluate_m13_6(p, g), 1, VERDICT_P1,
        lambda r: _nonempty_reason_keys(r) == ["G1"] and any("deg_not_111" in s for s in r["reasons"]["G1"]),
    )

    # 9. Ambiguous tetrahedron > 0 -> P1 G1 alone
    p, g = make_clean_m13_6_fixture()
    p["runs"]["R2_spg"]["series"][5]["deg_ambiguous_count"] = 2
    _assert_fixture(
        "09_deg_ambiguous_nonzero_p1", evaluate_m13_6(p, g), 1, VERDICT_P1,
        lambda r: _nonempty_reason_keys(r) == ["G1"] and any("deg_ambiguous" in s for s in r["reasons"]["G1"]),
    )

    # 10. Missing timestamp -> P1 G1
    p, g = make_clean_m13_6_fixture()
    p["runs"]["R2_per"]["series"].pop(20)
    _assert_fixture(
        "10_missing_timestamp_p1", evaluate_m13_6(p, g), 1, VERDICT_P1,
        lambda r: any("timestamps" in s for s in r["reasons"]["G1"]),
    )

    # 11. Cauchy-Schwarz violation -> P1 G1
    p, g = make_clean_m13_6_fixture()
    p["runs"]["R2_per"]["series"][40]["C_re"] *= 0.80
    p["runs"]["R2_per"]["series"][40]["C_im"] *= 0.80
    _assert_fixture(
        "11_cauchy_schwarz_violation_p1", evaluate_m13_6(p, g), 1, VERDICT_P1,
        lambda r: any("cauchy_schwarz_violation" in s for s in r["reasons"]["G1"]),
    )

    # 12. Wrong mode / dt / cfl / Omega_ref -> P1 G1
    p, g = make_clean_m13_6_fixture()
    p["mode"] = "calibration"
    p["runs"]["R2_dt2"]["summary"]["dt"] = 0.01
    p["runs"]["R2_dt2"]["summary"]["cfl"] = 0.20
    p["runs"]["R2_dt2"]["summary"]["Omega_ref"] = 0.70 * M_PI_REF
    _assert_fixture(
        "12_wrong_mode_dt_cfl_omega_p1", evaluate_m13_6(p, g), 1, VERDICT_P1,
        lambda r: (
            any("mode_not_registered" in s for s in r["reasons"]["G1"])
            and any("R2_dt2:dt_mismatch" in s for s in r["reasons"]["G1"])
            and any("R2_dt2:cfl_mismatch" in s for s in r["reasons"]["G1"])
            and any("R2_dt2:Omega_ref_mismatch" in s for s in r["reasons"]["G1"])
        ),
    )

    # 13. 2D BVP grad_norm >= 1e-5 -> P1 G1 alone
    p, g = make_clean_m13_6_fixture()
    p["bvp_2d"]["grad_norm"] = 2e-5
    _assert_fixture(
        "13_bvp2d_grad_norm_fail_p1", evaluate_m13_6(p, g), 1, VERDICT_P1,
        lambda r: _nonempty_reason_keys(r) == ["G1"] and any("bvp2d:grad_norm" in s for s in r["reasons"]["G1"]),
    )

    # 14. 2D BVP larger-regulator shift >= 1e-3 (recomputed from fine_E!) -> P1 G1 alone
    p, g = make_clean_m13_6_fixture()
    p["bvp_2d"]["fine_E"] = p["bvp_2d"]["E"] * 1.002
    p["bvp_2d"]["larger_reg_dE_rel"] = abs(p["bvp_2d"]["fine_E"] - p["bvp_2d"]["E"]) / abs(p["bvp_2d"]["fine_E"])
    _assert_fixture(
        "14_bvp2d_larger_reg_fail_p1", evaluate_m13_6(p, g), 1, VERDICT_P1,
        lambda r: _nonempty_reason_keys(r) == ["G1"] and any("bvp2d:larger_regulator" in s for s in r["reasons"]["G1"]),
    )

    # 15. Unit test: eta_max_init exceeds kappa4*Omega^2 even with boolean True -> P1 G1 alone
    p, g = make_clean_m13_6_fixture()
    p["unit_tests"]["eta_max_init"] = 0.05
    _assert_fixture(
        "15_unit_test_eta_numeric_fail_p1", evaluate_m13_6(p, g), 1, VERDICT_P1,
        lambda r: _nonempty_reason_keys(r) == ["G1"] and any("unit_tests:eta_max_init" in s for s in r["reasons"]["G1"]),
    )

    # 16. Unit test: woodbury_vs_dense_err high and cuda_vs_py_rhs_err = None -> P1 G1 alone
    p, g = make_clean_m13_6_fixture()
    p["unit_tests"]["woodbury_vs_dense_err"] = 1e-10
    p["unit_tests"]["cuda_checked"] = False
    p["unit_tests"]["cuda_vs_py_rhs_err"] = None
    _assert_fixture(
        "16_unit_test_woodbury_and_cuda_null_p1", evaluate_m13_6(p, g), 1, VERDICT_P1,
        lambda r: (
            _nonempty_reason_keys(r) == ["G1"]
            and any("woodbury_vs_dense_err" in s for s in r["reasons"]["G1"])
            and "unit_tests:cuda_not_checked" in r["reasons"]["G1"]
            and any("cuda_vs_py_rhs_err(None)" in s for s in r["reasons"]["G1"])
        ),
    )

    # 17. dt2 matched [0, 5.5] ledger EQUAL (1.5e-6 == 1.5e-6) fails strict '<' -> P1 G1 alone
    p, g = make_clean_m13_6_fixture()
    p["runs"]["R2_dt2"]["step_extrema"]["max_ledger_rel_step"] = 1.5e-6
    p["runs"]["R2_dt2"]["summary"]["max_ledger_rel_step"] = 1.5e-6
    _assert_fixture(
        "17_dt2_equal_ledger_t55_fails_strict_lt_p1", evaluate_m13_6(p, g), 1, VERDICT_P1,
        lambda r: _nonempty_reason_keys(r) == ["G1"] and any("dt2:ledger_did_not_strictly_shrink" in s for s in r["reasons"]["G1"]),
    )

    # 18. dt2 phase mismatch >= 1e-3 -> P1 G1 alone
    p, g = make_clean_m13_6_fixture()
    p["runs"]["R2_dt2"] = _make_synth_rot_run(
        144, 6.0, 5.5, dt_dt2, 0.0, 0.0, 1.0, cfl=0.10, om_eff=OMEGA_REF * 0.996,
        q_drift_end=0.002, shape_end=0.003, coh_end=0.997, g0_end=0.00875, hdef_end=2.8125e-5, ledg_step=2.0e-7,
    )
    _assert_fixture(
        "18_dt2_phase_mismatch_p1", evaluate_m13_6(p, g), 1, VERDICT_P1,
        lambda r: _nonempty_reason_keys(r) == ["G1"] and any("dt2:phase_diff" in s for s in r["reasons"]["G1"]),
    )

    # 19. G3 strict '<' refinement: equal final_hdef (6.0e-3 == 6.0e-3 above 1e-3 floor) fails -> P1 G3 alone
    p, g = make_clean_m13_6_fixture()
    p["runs"]["R2_per"] = _make_synth_rot_run(
        144, 6.0, 22.0, dt_r2, 0.0, 0.0, 1.0, om_eff=OMEGA_REF * 0.9985,
        q_drift_end=0.008, shape_end=0.012, coh_end=0.988, g0_end=0.035, hdef_end=6.0e-3, ledg_step=2.0e-6, ledg_step_t55=1.5e-6,
    )
    _assert_fixture(
        "19_g3_equal_hdef_fails_strict_lt_p1", evaluate_m13_6(p, g), 1, VERDICT_P1,
        lambda r: _nonempty_reason_keys(r) == ["G3"] and any("g3_refinement:final_hdef" in s for s in r["reasons"]["G3"]),
    )

    # 20. G3 R1 -> R3 box shift >= 0.5% -> P1 G3 alone
    p, g = make_clean_m13_6_fixture()
    p["runs"]["R3_per"] = _make_synth_rot_run(
        128, 8.0, 22.0, 0.0125, 0.0, 0.0, 1.0, om_eff=OMEGA_REF * 0.982,
        q_drift_end=0.045, shape_end=0.040, coh_end=0.9605, g0_end=0.14, hdef_end=6.0e-3, ledg_step=4.0e-6,
    )
    _assert_fixture(
        "20_g3_r1_r3_box_shift_p1", evaluate_m13_6(p, g), 1, VERDICT_P1,
        lambda r: _nonempty_reason_keys(r) == ["G3"] and any("g3_box:Omega_fit" in s for s in r["reasons"]["G3"]),
    )

    # 21. G5 tor_rev initial Q0 shift violates -2*Q_tor -> P1 G5_integrity alone
    p, g = make_clean_m13_6_fixture()
    p["runs"]["R1_tor_rev"]["series"][0]["Q_tor"] += 0.01
    p["runs"]["R1_tor_rev"]["series"][0]["Q_tot"] += 0.01
    p["runs"]["R1_tor_rev"]["series"][0]["R_routh"] -= OMEGA_REF * 0.01
    p["runs"]["R1_tor_rev"]["summary"]["Q0"] += 0.01
    _assert_fixture(
        "21_g5_tor_rev_init_Q_mismatch_p1", evaluate_m13_6(p, g), 1, VERDICT_P1,
        lambda r: _nonempty_reason_keys(r) == ["G5_integrity"] and any("Q0_shift_not_minus_2Qtor" in s for s in r["reasons"]["G5_integrity"]),
    )

    # 22. G5 tor_rev initial H0 not invariant -> P1 G5_integrity alone
    p, g = make_clean_m13_6_fixture()
    p["runs"]["R1_tor_rev"]["series"][0]["H_tot"] += 1e-6
    p["runs"]["R1_tor_rev"]["series"][0]["R_routh"] += 1e-6
    p["runs"]["R1_tor_rev"]["summary"]["H0"] += 1e-6
    _assert_fixture(
        "22_g5_tor_rev_init_H_mismatch_p1", evaluate_m13_6(p, g), 1, VERDICT_P1,
        lambda r: _nonempty_reason_keys(r) == ["G5_integrity"] and any("H0_not_invariant" in s for s in r["reasons"]["G5_integrity"]),
    )

    # 23. Clean P4: 2D shape Hessian turns negative (primary & G6 agree)
    p, g = make_clean_m13_6_fixture()
    p["bvp_2d"]["hess_R_min"] = -0.05
    g["bvp_2d_audit"]["hess_R_min"] = -0.05
    _assert_fixture(
        "23_clean_p4_2d_hessian_negative", evaluate_m13_6(p, g), 4, VERDICT_P4,
        lambda r: _nonempty_reason_keys(r) == ["G1_2d_physical"] and any("hess_R_nonpositive" in s for s in r["reasons"]["G1_2d_physical"]),
    )

    # 24. Clean P4: 2D wrong-Schur control fails to expose (primary & G6 agree)
    p, g = make_clean_m13_6_fixture()
    p["bvp_2d"]["hess_wrong_schur_min"] = -0.20
    g["bvp_2d_audit"]["hess_wrong_schur_min"] = -0.20
    _assert_fixture(
        "24_clean_p4_2d_wrong_schur_not_exposed", evaluate_m13_6(p, g), 4, VERDICT_P4,
        lambda r: _nonempty_reason_keys(r) == ["G1_2d_physical"] and any("wrong_schur_not_exposed" in s for s in r["reasons"]["G1_2d_physical"]),
    )

    # 25. Clean P4: R2_spg radiates >= 1% into sponge
    p, g = make_clean_m13_6_fixture()
    p["runs"]["R2_spg"] = _make_synth_rot_run(
        144, 6.0, 22.0, dt_r2, 2.0, 0.0, 1.0, om_eff=OMEGA_REF * 0.9984,
        q_drift_end=0.008, shape_end=0.012, coh_end=0.988, abs_frac=0.025, g0_end=0.035, hdef_end=4.5e-4, ledg_step=6.0e-7,
    )
    _assert_fixture(
        "25_clean_p4_g2_sponge_leakage", evaluate_m13_6(p, g), 4, VERDICT_P4,
        lambda r: _nonempty_reason_keys(r) == ["G2"] and any("g2:R2_spg_absorption" in s for s in r["reasons"]["G2"]),
    )

    # 26. Clean P4: R2_spg vs R2_per freq shift >= 1.5%
    p, g = make_clean_m13_6_fixture()
    p["runs"]["R2_spg"] = _make_synth_rot_run(
        144, 6.0, 22.0, dt_r2, 2.0, 0.0, 1.0, om_eff=OMEGA_REF * 0.981,
        q_drift_end=0.008, shape_end=0.012, coh_end=0.988, abs_frac=3.8e-4, g0_end=0.035, hdef_end=4.5e-4, ledg_step=6.0e-7,
    )
    _assert_fixture(
        "26_clean_p4_g2_spg_vs_per_freq_shift", evaluate_m13_6(p, g), 4, VERDICT_P4,
        lambda r: _nonempty_reason_keys(r) == ["G2"] and any("g2:R2_spg_vs_per_freq" in s for s in r["reasons"]["G2"]),
    )

    # 27. Clean P4: Single-grid physical miss (R1 misses Q_drift >= 10%, R2 passes 0.8%, G3 & G6 clean!)
    p, g = make_clean_m13_6_fixture()
    p["runs"]["R1_per"] = _make_synth_rot_run(
        96, 6.0, 22.0, 0.0125, 0.0, 0.0, 1.0, om_eff=OMEGA_REF * 0.991,
        q_drift_end=0.14, shape_end=0.040, coh_end=0.960, g0_end=0.14, hdef_end=6.0e-3, ledg_step=4.0e-6,
    )
    g["runs"]["G6_R1_per"] = _to_g6_run(p["runs"]["R1_per"])
    _assert_fixture(
        "27_clean_p4_g2_single_grid_r1_only_miss", evaluate_m13_6(p, g), 4, VERDICT_P4,
        lambda r: (
            _nonempty_reason_keys(r) == ["G2"]
            and any("g2:R1_per_Q_drift" in s for s in r["reasons"]["G2"])
            and not any("g2:R2_" in s for s in r["reasons"]["G2"])
        ),
    )

    # 28. Clean P4: m=2 shear fails to attenuate on R2_shear005
    p, g = make_clean_m13_6_fixture()
    p["runs"]["R2_shear005"] = _make_synth_rot_run(
        144, 6.0, 22.0, dt_r2, 0.0, 0.05, 1.0, H0=14.915, om_eff=OMEGA_REF * 0.9982,
        q_drift_end=0.008, shape_end=0.014, coh_end=0.984, m2_0=0.049, m2_decay=0.01, m2_floor_frac=0.80,
        g0_end=0.035, hdef_end=4.5e-4, ledg_step=7.0e-7,
    )
    _assert_fixture(
        "28_clean_p4_g4_m2_no_attenuation", evaluate_m13_6(p, g), 4, VERDICT_P4,
        lambda r: _nonempty_reason_keys(r) == ["G4"] and any("g4:R2_m2_late_mean" in s for s in r["reasons"]["G4"]),
    )

    # 29. Clean P4: toroidal-reversal control fails to break down (primary & G6 agree)
    p, g = make_clean_m13_6_fixture()
    p["runs"]["R1_tor_rev"] = _make_synth_rot_run(
        96, 6.0, 22.0, 0.0125, 0.0, 0.0, -1.0, om_eff=OMEGA_REF * 0.98,
        q_drift_end=0.02, shape_end=0.03, coh_end=0.96, g0_end=0.08, hdef_end=1.8e-3, ledg_step=2.0e-5,
    )
    g["runs"]["G6_R1_tor_rev"] = _to_g6_run(p["runs"]["R1_tor_rev"])
    _assert_fixture(
        "29_clean_p4_g5_tor_rev_no_breakdown", evaluate_m13_6(p, g), 4, VERDICT_P4,
        lambda r: _nonempty_reason_keys(r) == ["G5_physical"] and any("g5:R1_tor_rev_freq_not_broken" in s for s in r["reasons"]["G5_physical"]),
    )

    # 30. Clean P4: tor_rev breaks freq/phase but keeps shape_norm < 0.12 AND coh >= 0.93 (primary & G6 agree)
    p, g = make_clean_m13_6_fixture()
    p["runs"]["R1_tor_rev"] = _make_synth_rot_run(
        96, 6.0, 22.0, 0.0125, 0.0, 0.0, -1.0, om_eff=OMEGA_REF * 0.62,
        q_drift_end=0.08, shape_end=0.050, coh_end=0.95, g0_end=0.08, hdef_end=1.8e-3, ledg_step=2.0e-5,
    )
    g["runs"]["G6_R1_tor_rev"] = _to_g6_run(p["runs"]["R1_tor_rev"])
    _assert_fixture(
        "30_clean_p4_g5_tor_rev_shape_and_coh_ok", evaluate_m13_6(p, g), 4, VERDICT_P4,
        lambda r: _nonempty_reason_keys(r) == ["G5_physical"] and any("tor_rev_shape_and_coh_not_broken" in s for s in r["reasons"]["G5_physical"]),
    )

    # 31. G6 own native integrity fail (max_eta_step > 0.999) -> P2 G6 alone
    p, g = make_clean_m13_6_fixture()
    g["runs"]["G6_R1_per"]["step_extrema"]["max_eta_step"] = 1.05
    _assert_fixture(
        "31_g6_native_eta_fail_p2", evaluate_m13_6(p, g), 2, VERDICT_P2,
        lambda r: _nonempty_reason_keys(r) == ["G6"] and any("g6_native:G6_R1_per:eta_exceeds_0.999" in s for s in r["reasons"]["G6"]),
    )

    # 32. G6 wrong dt != 0.00625 or iim_n_iter != 4 -> P2 G6 alone
    p, g = make_clean_m13_6_fixture()
    g["equation_to_code_audit"]["iim_n_iter"] = 6
    g["runs"]["G6_R1_per"]["summary"]["dt"] = 0.010
    _assert_fixture(
        "32_g6_wrong_dt_or_niter_p2", evaluate_m13_6(p, g), 2, VERDICT_P2,
        lambda r: (
            _nonempty_reason_keys(r) == ["G6"]
            and any("e2c_iim_n_iter" in s for s in r["reasons"]["G6"])
            and any("G6_R1_per:dt_mismatch" in s for s in r["reasons"]["G6"])
        ),
    )

    # 33. G6 cuda_vs_python_rhs_rel_err = null (NumPy fallback) rejected -> P2 G6 alone
    p, g = make_clean_m13_6_fixture()
    g["equation_to_code_audit"]["cuda_checked"] = False
    g["equation_to_code_audit"]["cuda_vs_python_rhs_rel_err"] = None
    _assert_fixture(
        "33_g6_e2c_cuda_null_fallback_rejected_p2", evaluate_m13_6(p, g), 2, VERDICT_P2,
        lambda r: (
            _nonempty_reason_keys(r) == ["G6"]
            and "g6:e2c_cuda_not_checked" in r["reasons"]["G6"]
            and any("cuda_vs_python_rhs_rel_err(None)" in s for s in r["reasons"]["G6"])
        ),
    )

    # 34. G6 e2c numeric reversibility bound fail (>= 1e-7) -> P2 G6 alone
    p, g = make_clean_m13_6_fixture()
    g["equation_to_code_audit"]["g6_iim_reversibility_err"] = 2.0e-7
    _assert_fixture(
        "34_g6_e2c_numeric_reversibility_fail_p2", evaluate_m13_6(p, g), 2, VERDICT_P2,
        lambda r: _nonempty_reason_keys(r) == ["G6"] and any("g6_iim_reversibility_err" in s for s in r["reasons"]["G6"]),
    )

    # 35. G6 2D BVP quantitative disagreement (> 0.1%, internally consistent!) -> P2 G6 alone
    p, g = make_clean_m13_6_fixture()
    g["bvp_2d_audit"]["E"] *= 1.005
    g["bvp_2d_audit"]["R_omega"] = g["bvp_2d_audit"]["E"] - OMEGA_REF * g["bvp_2d_audit"]["J"]
    g["bvp_2d_audit"]["fine_E"] = g["bvp_2d_audit"]["E"] * (1.0 + 2.1e-5)
    g["bvp_2d_audit"]["larger_reg_dE_rel"] = abs(g["bvp_2d_audit"]["fine_E"] - g["bvp_2d_audit"]["E"]) / abs(g["bvp_2d_audit"]["fine_E"])
    _assert_fixture(
        "35_g6_bvp2d_quant_disagree_p2", evaluate_m13_6(p, g), 2, VERDICT_P2,
        lambda r: _nonempty_reason_keys(r) == ["G6"] and "g6_bvp2d_quant:E" in r["reasons"]["G6"],
    )

    # 36. G6 2D BVP straddles hess_R_min > 0 -> P2 G6 alone
    p, g = make_clean_m13_6_fixture()
    g["bvp_2d_audit"]["hess_R_min"] = -0.01
    _assert_fixture(
        "36_g6_bvp2d_straddle_hess_p2", evaluate_m13_6(p, g), 2, VERDICT_P2,
        lambda r: _nonempty_reason_keys(r) == ["G6"] and "g6_straddle_bvp2d:hess_R_pos" in r["reasons"]["G6"],
    )

    # 37. G6 quantitative Omega_fit disagreement (> 2%) -> P2 G6 alone
    p, g = make_clean_m13_6_fixture()
    g["runs"]["G6_R1_per"] = _make_synth_rot_run(
        96, 6.0, 22.0, DT_G6_REF, 0.0, 0.0, 1.0, cfl=None, n_iter=G6_N_ITER_REF,
        om_eff=OMEGA_REF * 0.960, q_drift_end=0.045, shape_end=0.040, coh_end=0.960, g0_end=0.14, hdef_end=6.0e-3, ledg_step=4.0e-6,
    )
    _assert_fixture(
        "37_g6_quant_omega_disagree_p2", evaluate_m13_6(p, g), 2, VERDICT_P2,
        lambda r: _nonempty_reason_keys(r) == ["G6"] and "g6_quant_omega:R1_per" in r["reasons"]["G6"],
    )

    # 38. G6 straddles G2 per_freq_err (< 2%) while within 2% quant tol -> P2 G6 alone
    p, g = make_clean_m13_6_fixture()
    p["runs"]["R1_per"] = _make_synth_rot_run(
        96, 6.0, 22.0, 0.0125, 0.0, 0.0, 1.0, om_eff=OMEGA_REF * 0.982,
        q_drift_end=0.045, shape_end=0.040, coh_end=0.960, g0_end=0.14, hdef_end=6.0e-3, ledg_step=4.0e-6,
    )
    p["runs"]["R3_per"] = _make_synth_rot_run(
        128, 8.0, 22.0, 0.0125, 0.0, 0.0, 1.0, om_eff=OMEGA_REF * 0.982,
        q_drift_end=0.045, shape_end=0.040, coh_end=0.9605, g0_end=0.14, hdef_end=6.0e-3, ledg_step=4.0e-6,
    )
    g["runs"]["G6_R1_per"] = _make_synth_rot_run(
        96, 6.0, 22.0, DT_G6_REF, 0.0, 0.0, 1.0, cfl=None, n_iter=G6_N_ITER_REF,
        om_eff=OMEGA_REF * 0.978, q_drift_end=0.045, shape_end=0.040, coh_end=0.960, g0_end=0.14, hdef_end=6.0e-3, ledg_step=4.0e-6,
    )
    _assert_fixture(
        "38_g6_straddle_g2_per_freq_p2", evaluate_m13_6(p, g), 2, VERDICT_P2,
        lambda r: _nonempty_reason_keys(r) == ["G6"] and "g6_straddle_g2:per_freq_err" in r["reasons"]["G6"],
    )

    # 39. G6 straddles G2 sponge absorption (0.01) while within 0.005 quant tol -> P2 G6 alone
    p, g = make_clean_m13_6_fixture()
    p["runs"]["R1_spg"] = _make_synth_rot_run(
        96, 6.0, 22.0, 0.0125, 2.0, 0.0, 1.0, om_eff=OMEGA_REF * 0.9908,
        q_drift_end=0.046, shape_end=0.041, coh_end=0.959, abs_frac=0.009, g0_end=0.14, hdef_end=6.0e-3, ledg_step=4.0e-6,
    )
    g["runs"]["G6_R1_spg"] = _make_synth_rot_run(
        96, 6.0, 22.0, DT_G6_REF, 2.0, 0.0, 1.0, cfl=None, n_iter=G6_N_ITER_REF, om_eff=OMEGA_REF * 0.9908,
        q_drift_end=0.046, shape_end=0.041, coh_end=0.959, abs_frac=0.011, g0_end=0.14, hdef_end=6.0e-3, ledg_step=4.0e-6,
    )
    _assert_fixture(
        "39_g6_straddle_g2_spg_abs_p2", evaluate_m13_6(p, g), 2, VERDICT_P2,
        lambda r: _nonempty_reason_keys(r) == ["G6"] and "g6_straddle_g2:spg_abs" in r["reasons"]["G6"],
    )

    # 40. G6 straddles G4 m2 attenuation (< 0.25*m2_0) -> P2 G6 alone
    p, g = make_clean_m13_6_fixture()
    p["runs"]["R1_shear005"] = _make_synth_rot_run(
        96, 6.0, 22.0, 0.0125, 0.0, 0.05, 1.0, H0=14.915, om_eff=OMEGA_REF * 0.9905,
        q_drift_end=0.045, shape_end=0.042, coh_end=0.956, m2_0=0.049, m2_decay=0.35, m2_floor_frac=0.22,
        g0_end=0.14, hdef_end=6.0e-3, ledg_step=5.0e-6,
    )
    g["runs"]["G6_R1_shear005"] = _make_synth_rot_run(
        96, 6.0, 22.0, DT_G6_REF, 0.0, 0.05, 1.0, cfl=None, n_iter=G6_N_ITER_REF, H0=14.915, om_eff=OMEGA_REF * 0.9905,
        q_drift_end=0.045, shape_end=0.042, coh_end=0.956, m2_0=0.049, m2_decay=0.35, m2_floor_frac=0.26,
        g0_end=0.14, hdef_end=6.0e-3, ledg_step=5.0e-6,
    )
    _assert_fixture(
        "40_g6_straddle_g4_m2_atten_p2", evaluate_m13_6(p, g), 2, VERDICT_P2,
        lambda r: _nonempty_reason_keys(r) == ["G6"] and "g6_straddle_g4:m2_late_mean" in r["reasons"]["G6"],
    )

    # 41. G6 straddles G5 tor_rev freq breakdown (>= 15%) -> P2 G6 alone
    p, g = make_clean_m13_6_fixture()
    p["runs"]["R1_tor_rev"] = _make_synth_rot_run(
        96, 6.0, 22.0, 0.0125, 0.0, 0.0, -1.0, om_eff=OMEGA_REF * 0.84,
        q_drift_end=0.08, shape_end=0.38, coh_end=0.68, g0_end=0.08, hdef_end=1.8e-3, ledg_step=2.0e-5,
    )
    g["runs"]["G6_R1_tor_rev"] = _make_synth_rot_run(
        96, 6.0, 22.0, DT_G6_REF, 0.0, 0.0, -1.0, cfl=None, n_iter=G6_N_ITER_REF, om_eff=OMEGA_REF * 0.86,
        q_drift_end=0.08, shape_end=0.38, coh_end=0.68, g0_end=0.08, hdef_end=1.8e-3, ledg_step=2.0e-5,
    )
    _assert_fixture(
        "41_g6_straddle_g5_tor_rev_freq_p2", evaluate_m13_6(p, g), 2, VERDICT_P2,
        lambda r: _nonempty_reason_keys(r) == ["G6"] and "g6_straddle_g5:tor_rev_freq_err" in r["reasons"]["G6"],
    )

    # 42. G6 straddles G5 tor_rev scale-invariant shape/coh breakdown -> P2 G6 alone
    p, g = make_clean_m13_6_fixture()
    p["runs"]["R1_tor_rev"] = _make_synth_rot_run(
        96, 6.0, 22.0, 0.0125, 0.0, 0.0, -1.0, om_eff=OMEGA_REF * 0.62,
        q_drift_end=0.08, shape_end=0.070, coh_end=0.94, g0_end=0.08, hdef_end=1.8e-3, ledg_step=2.0e-5,
    )
    g["runs"]["G6_R1_tor_rev"] = _make_synth_rot_run(
        96, 6.0, 22.0, DT_G6_REF, 0.0, 0.0, -1.0, cfl=None, n_iter=G6_N_ITER_REF, om_eff=OMEGA_REF * 0.62,
        q_drift_end=0.08, shape_end=0.055, coh_end=0.94, g0_end=0.08, hdef_end=1.8e-3, ledg_step=2.0e-5,
    )
    _assert_fixture(
        "42_g6_straddle_g5_tor_rev_degrade_p2", evaluate_m13_6(p, g), 2, VERDICT_P2,
        lambda r: _nonempty_reason_keys(r) == ["G6"] and "g6_straddle_g5:tor_rev_shape_or_coh" in r["reasons"]["G6"],
    )

    # 43. Anti-tamper: stale Q_tot altered AND step_extrema < snapshot -> P2 G6 alone
    p, g = make_clean_m13_6_fixture()
    p["runs"]["R2_per"]["series"][12]["Q_tot"] += 1e-3
    p["runs"]["R2_per"]["step_extrema"]["max_pre_norm_step"] = 5e-8
    _assert_fixture(
        "43_stale_Q_tot_and_extrema_below_p2", evaluate_m13_6(p, g), 2, VERDICT_P2,
        lambda r: (
            _nonempty_reason_keys(r) == ["G6"]
            and any("Q_tot_tamper" in s for s in r["reasons"]["G6"])
            and any("step_extrema_below_snapshot" in s for s in r["reasons"]["G6"])
        ),
    )

    # 44. Receipt bad archive_commit, mismatched solver_pin, missing entry, bad sha/bytes -> P2
    p, g = make_clean_m13_6_fixture()
    pb = strict_json_dumps(p).encode("utf-8")
    gb = strict_json_dumps(g).encode("utf-8")
    with tempfile.TemporaryDirectory() as td:
        bad_rcpt = {
            "archive_commit": "5f40992",
            "solver_pin": "9" * 40,
            "files": {"m13_6_primary.json": {"sha256": "0" * 64}},
        }
        ok_r, r_errs = verify_receipt(
            Path(td), bad_rcpt,
            loaded_bytes={"m13_6_primary.json": pb, "m13_6_g6.json": gb},
            expected_pin=SYNTH_PIN,
        )
    res_44 = evaluate_m13_6(p, g, receipt_errors=r_errs)
    _assert_fixture(
        "44_receipt_bad_bytes_sha_entry_commit_pin_p2", res_44, 2, VERDICT_P2,
        lambda r: (
            not ok_r
            and "receipt_invalid_40hex_archive_commit" in r["reasons"]["G6"]
            and any("receipt_solver_pin_mismatch" in s for s in r["reasons"]["G6"])
            and "receipt_missing_entry:m13_6_g6.json" in r["reasons"]["G6"]
            and "receipt_sha256_mismatch:m13_6_primary.json" in r["reasons"]["G6"]
            and "receipt_bytes_mismatch:m13_6_primary.json" in r["reasons"]["G6"]
        ),
    )

    # 45. Simultaneous P1 + bad receipt + bad summary -> P1 WINS!
    p, g = make_clean_m13_6_fixture()
    p["runs"]["R2_per"]["step_extrema"]["max_eta_step"] = 1.25
    res_45 = evaluate_m13_6(
        p, g,
        summary={"verdict": "TAMPERED"},
        receipt_errors=["receipt_sha256_mismatch:m13_6_primary.json"],
        summary_checked=True,
    )
    _assert_fixture(
        "45_simultaneous_p1_and_bad_receipt_p1_wins", res_45, 1, VERDICT_P1,
        lambda r: any("eta_exceeds_0.999" in s for s in r["reasons"]["G1"]) and len(r["reasons"]["G6"]) > 0,
    )

    # 46. Tampered summary + null summary guard -> P2
    p, g = make_clean_m13_6_fixture()
    base_46 = evaluate_m13_6(p, g)
    bad_sum = copy.deepcopy(base_46)
    bad_sum["gates"]["G2"] = False
    bad_sum["scalars"]["G2_R2"]["per_Omega_fit"] += 1e-4
    res_46a = evaluate_m13_6(p, g, summary=bad_sum, summary_checked=True)
    res_46b = evaluate_m13_6(p, g, summary=None, summary_checked=True)
    _assert_fixture(
        "46_summary_mismatch_and_null_guard_p2", res_46a, 2, VERDICT_P2,
        lambda r: (
            "summary_gates_mismatch" in r["reasons"]["summary_mismatches"]
            and any("summary_scalar_value:scalars.G2_R2.per_Omega_fit" in s for s in r["reasons"]["summary_mismatches"])
            and res_46b["priority"] == 2
            and "summary_not_dict" in res_46b["reasons"]["summary_mismatches"]
        ),
    )

    # 47. Scale-aware 1e-10 relative summary catches tampering on tiny scalar (no loose absolute floor!) -> P2
    p, g = make_clean_m13_6_fixture()
    base_47 = evaluate_m13_6(p, g)
    tampered_47 = copy.deepcopy(base_47)
    tampered_47["scalars"]["dt2"]["R2_dt2_ledger"] = 2.0001e-7
    res_47 = evaluate_m13_6(p, g, summary=tampered_47, summary_checked=True)
    _assert_fixture(
        "47_scale_aware_summary_catches_tiny_scalar_p2", res_47, 2, VERDICT_P2,
        lambda r: any("summary_scalar_value:scalars.dt2.R2_dt2_ledger" in s for s in r["reasons"]["summary_mismatches"]),
    )

    # 48. CLI omits --receipt-json, --expected-pin, and --summary-json -> P2!
    p, g = make_clean_m13_6_fixture()
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        (tdp / "m13_6_primary.json").write_text(strict_json_dumps(p), encoding="utf-8")
        (tdp / "m13_6_g6.json").write_text(strict_json_dumps(g), encoding="utf-8")
        buf = io.StringIO()
        with redirect_stdout(buf):
            main(["--data-dir", str(tdp), "--json"])
        res_48 = strict_json_loads(buf.getvalue())
    _assert_fixture(
        "48_cli_omitted_receipt_pin_and_summary_p2", res_48, 2, VERDICT_P2,
        lambda r: (
            "receipt_json_not_provided" in r["reasons"]["G6"]
            and "expected_pin_not_provided_or_invalid" in r["reasons"]["G6"]
            and "summary_json_not_provided" in r["reasons"]["summary_mismatches"]
        ),
    )

    # 49. --primary-json substitution bypass caught by single-read decompressed byte binding!
    p, g = make_clean_m13_6_fixture()
    p_forged = copy.deepcopy(p)
    p_forged["runs"]["R2_per"]["step_extrema"]["max_eta_step"] = 0.50
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        pb = strict_json_dumps(p).encode("utf-8")
        gb = strict_json_dumps(g).encode("utf-8")
        (tdp / "m13_6_primary.json").write_bytes(pb)
        (tdp / "m13_6_g6.json").write_bytes(gb)
        forged_p = tdp / "forged_primary.json"
        forged_p.write_text(strict_json_dumps(p_forged), encoding="utf-8")
        rcpt_p = tdp / "receipt.json"
        rcpt_p.write_text(strict_json_dumps(_make_receipt(pb, gb)), encoding="utf-8")
        sum_p = tdp / "summary.json"
        buf_w = io.StringIO()
        with redirect_stdout(buf_w):
            main(["--data-dir", str(tdp), "--receipt-json", str(rcpt_p), "--expected-pin", SYNTH_PIN, "--write-summary", str(sum_p), "--json"])
        buf_atk = io.StringIO()
        with redirect_stdout(buf_atk):
            main([
                "--data-dir", str(tdp), "--primary-json", str(forged_p),
                "--receipt-json", str(rcpt_p), "--expected-pin", SYNTH_PIN,
                "--summary-json", str(sum_p), "--json",
            ])
        res_49 = strict_json_loads(buf_atk.getvalue())
    _assert_fixture(
        "49_primary_json_substitution_bypass_caught_p2", res_49, 2, VERDICT_P2,
        lambda r: "receipt_sha256_mismatch:m13_6_primary.json" in r["reasons"]["G6"],
    )

    # 50. Wrong --expected-pin against valid 40-hex receipt -> P2
    p, g = make_clean_m13_6_fixture()
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        pb = strict_json_dumps(p).encode("utf-8")
        gb = strict_json_dumps(g).encode("utf-8")
        (tdp / "m13_6_primary.json").write_bytes(pb)
        (tdp / "m13_6_g6.json").write_bytes(gb)
        rcpt_p = tdp / "receipt.json"
        rcpt_p.write_text(strict_json_dumps(_make_receipt(pb, gb)), encoding="utf-8")
        buf = io.StringIO()
        with redirect_stdout(buf):
            main([
                "--data-dir", str(tdp), "--receipt-json", str(rcpt_p),
                "--expected-pin", "f" * 40, "--write-summary", str(tdp / "s.json"), "--json",
            ])
        res_50 = strict_json_loads(buf.getvalue())
    _assert_fixture(
        "50_wrong_expected_pin_fails_p2", res_50, 2, VERDICT_P2,
        lambda r: any("receipt_solver_pin_mismatch" in s for s in r["reasons"]["G6"]),
    )

    # 51. Duplicate JSON keys, malformed '{', and RFC-8259 NaN/Inf handled cleanly without traceback -> P1
    nan_rej = inf_rej = dup_rej = False
    try:
        strict_json_loads('{"x": NaN}')
    except ValueError:
        nan_rej = True
    try:
        strict_json_loads('{"x": Infinity}')
    except ValueError:
        inf_rej = True
    try:
        strict_json_loads('{"a": 1, "a": 2}')
    except ValueError as exc:
        dup_rej = "duplicate_json_key:a" in str(exc)
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        (tdp / "m13_6_primary.json").write_text("{", encoding="utf-8")
        (tdp / "m13_6_g6.json").write_text('{"mode": "registered", "mode": "calibration"}', encoding="utf-8")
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
        res_51 = strict_json_loads(buf.getvalue())
    _assert_fixture(
        "51_duplicate_json_keys_and_malformed_and_nan_p1", res_51, 1, VERDICT_P1,
        lambda r: nan_rej and inf_rej and dup_rej and any("primary:missing_or_not_dict" in s for s in r["reasons"]["G1"]),
    )

    # 52. Missing primary run sets G1, G2, G3, G4, G5 ALL False (never True when uncomputed!) -> P1
    p, g = make_clean_m13_6_fixture()
    p["runs"].pop("R1_per")
    _assert_fixture(
        "52_missing_primary_sets_G2_G3_G4_G5_false_p1", evaluate_m13_6(p, g), 1, VERDICT_P1,
        lambda r: (
            (not r["gates"]["G1"])
            and (not r["gates"]["G2"])
            and (not r["gates"]["G3"])
            and (not r["gates"]["G4"])
            and (not r["gates"]["G5"])
        ),
    )

    # 53. Valid evidenced hardware_interruption_recovery in aborted_attempts + later repeat stays P3
    p, g = make_clean_m13_6_fixture()
    p["aborted_attempts"] = {
        "R2_per": [{
            "hardware_interruption_recovery": True,
            "reason": "GPU power-loss reset prior to step 1; zero numerical snapshots",
            "launch_utc": "2026-12-27T23:50:00Z",
            "attempt_id": "00000000-0000-0000-0000-000000000099",
            "series": [],
        }]
    }
    rep_later = copy.deepcopy(p["runs"]["R2_per"])
    rep_later["summary"]["launch_utc"] = "2026-12-28T01:30:00Z"
    p["supplemental_repeats"] = {"R2_per": [rep_later]}
    _assert_fixture(
        "53_valid_hw_recovery_aborted_and_later_repeat_p3", evaluate_m13_6(p, g), 3, VERDICT_P3,
        lambda r: all(r["gates"].values()) and not _nonempty_reason_keys(r),
    )

    # 54. Primary aborted_attempts carrying numerical demotion (no hw flag / nonfinite / snapshots) -> P1 G1 alone
    p, g = make_clean_m13_6_fixture()
    p["aborted_attempts"] = {
        "R2_per": [{
            "summary": {"complete": False, "incomplete": True, "nonfinite_at": 1.25},
            "series": [p["runs"]["R2_per"]["series"][0]],
        }]
    }
    _assert_fixture(
        "54_aborted_attempts_numerical_demotion_primary_p1", evaluate_m13_6(p, g), 1, VERDICT_P1,
        lambda r: (
            _nonempty_reason_keys(r) == ["G1"]
            and any("primary:aborted_attempts_missing_hw_recovery_flag:R2_per[0]" in s for s in r["reasons"]["G1"])
            and any("primary:aborted_attempts_has_nonfinite:R2_per[0]" in s for s in r["reasons"]["G1"])
            and any("primary:aborted_attempts_has_snapshots:R2_per[0]" in s for s in r["reasons"]["G1"])
        ),
    )

    # 55. G6 aborted_attempts carrying numerical demotion -> P2 G6 alone
    p, g = make_clean_m13_6_fixture()
    g["aborted_attempts"] = {
        "G6_R1_per": [{
            "hardware_interruption_recovery": True,
            "nonfinite_at": 2.5,
            "series": [],
        }]
    }
    _assert_fixture(
        "55_aborted_attempts_numerical_demotion_g6_p2", evaluate_m13_6(p, g), 2, VERDICT_P2,
        lambda r: (
            _nonempty_reason_keys(r) == ["G6"]
            and any("g6:aborted_attempts_has_nonfinite:G6_R1_per[0]" in s for s in r["reasons"]["G6"])
        ),
    )

    # 56. Earlier/equal supplemental_repeats launch_utc rejected (P1 primary, P2 G6)
    p1, g1 = make_clean_m13_6_fixture()
    rep_early = copy.deepcopy(p1["runs"]["R2_per"])
    rep_early["summary"]["launch_utc"] = "2026-12-27T23:59:59Z"
    p1["supplemental_repeats"] = {"R2_per": [rep_early]}
    res_56a = evaluate_m13_6(p1, g1)

    p2, g2 = make_clean_m13_6_fixture()
    rep_eq = copy.deepcopy(g2["runs"]["G6_R1_per"])
    rep_eq["summary"]["launch_utc"] = g2["runs"]["G6_R1_per"]["summary"]["launch_utc"]
    g2["supplemental_repeats"] = {"G6_R1_per": [rep_eq]}
    res_56b = evaluate_m13_6(p2, g2)
    _assert_fixture(
        "56_supplemental_repeat_not_after_scored_p1_and_p2", res_56a, 1, VERDICT_P1,
        lambda r: (
            _nonempty_reason_keys(r) == ["G1"]
            and any("primary:supplemental_repeat_not_after_scored:R2_per[0]" in s for s in r["reasons"]["G1"])
            and res_56b["priority"] == 2
            and _nonempty_reason_keys(res_56b) == ["G6"]
            and any("g6:supplemental_repeat_not_after_scored:G6_R1_per[0]" in s for s in res_56b["reasons"]["G6"])
        ),
    )

    # 57. Deleted launch_utc / attempt_id rejected (P1 primary, P2 G6)
    p1, g1 = make_clean_m13_6_fixture()
    p1["runs"]["R2_per"]["summary"].pop("launch_utc")
    p1["runs"]["R2_per"]["summary"]["attempt_id"] = ""
    res_57a = evaluate_m13_6(p1, g1)

    p2, g2 = make_clean_m13_6_fixture()
    g2["runs"]["G6_R1_per"]["summary"]["launch_utc"] = "not-a-timestamp"
    g2["runs"]["G6_R1_per"]["summary"].pop("attempt_id")
    res_57b = evaluate_m13_6(p2, g2)
    _assert_fixture(
        "57_missing_launch_utc_or_attempt_id_p1_and_p2", res_57a, 1, VERDICT_P1,
        lambda r: (
            any("R2_per:invalid_or_missing_launch_utc" in s for s in r["reasons"]["G1"])
            and any("R2_per:invalid_or_missing_attempt_id" in s for s in r["reasons"]["G1"])
            and res_57b["priority"] == 2
            and any("G6_R1_per:invalid_or_missing_launch_utc" in s for s in res_57b["reasons"]["G6"])
            and any("G6_R1_per:invalid_or_missing_attempt_id" in s for s in res_57b["reasons"]["G6"])
        ),
    )

    # --- MARVIN D17 PRE-AUDIT FIXTURES (58-67: entry_1382-1386) ---

    # 58. entry_1382: A_0 mismatch vs raw C_re(0) -> P1 G1 alone
    p, g = make_clean_m13_6_fixture()
    p["runs"]["R2_per"]["summary"]["A0"] *= 0.90
    _assert_fixture(
        "58_A0_vs_Cre0_mismatch_p1", evaluate_m13_6(p, g), 1, VERDICT_P1,
        lambda r: _nonempty_reason_keys(r) == ["G1"] and any("R2_per:A0_vs_Cre0_mismatch" in s for s in r["reasons"]["G1"]),
    )

    # 59. entry_1382: Normalized m2_quad_norm = 1.5 (> 1.0) rejected -> P1 G1
    p, g = make_clean_m13_6_fixture()
    p["runs"]["R2_shear005"]["series"][0]["m2_quad_norm"] = 1.5
    _assert_fixture(
        "59_m2_exceeds_unit_bound_1_5_p1", evaluate_m13_6(p, g), 1, VERDICT_P1,
        lambda r: any("R2_shear005:m2_out_of_unit_range" in s for s in r["reasons"]["G1"]),
    )

    # 60. entry_1382: Non-monotone E_abs on sponge arm & nonzero E_abs on undamped arm -> P1 G1
    p, g = make_clean_m13_6_fixture()
    p["runs"]["R2_spg"]["series"][30]["E_abs"] = 0.0
    p["runs"]["R2_per"]["series"][10]["E_abs"] = 1e-4
    _assert_fixture(
        "60_E_abs_nonmonotone_and_undamped_nonzero_p1", evaluate_m13_6(p, g), 1, VERDICT_P1,
        lambda r: (
            any("R2_spg:E_abs_nonmonotone" in s for s in r["reasons"]["G1"])
            and any("R2_per:E_abs_nonzero_on_undamped" in s for s in r["reasons"]["G1"])
        ),
    )

    # 61. entry_1383: Huge integer 10**310 in receipt bytes & summary priority -> clean P2 (NO OverflowError!)
    p, g = make_clean_m13_6_fixture()
    pb = strict_json_dumps(p).encode("utf-8")
    gb = strict_json_dumps(g).encode("utf-8")
    huge_rcpt = _make_receipt(pb, gb)
    huge_rcpt["files"]["m13_6_primary.json"]["bytes"] = 10**310
    with tempfile.TemporaryDirectory() as td:
        _, r_errs_61 = verify_receipt(
            Path(td), huge_rcpt,
            loaded_bytes={"m13_6_primary.json": pb, "m13_6_g6.json": gb},
            expected_pin=SYNTH_PIN,
        )
    huge_sum = copy.deepcopy(evaluate_m13_6(p, g))
    huge_sum["priority"] = 10**310
    res_61 = evaluate_m13_6(p, g, summary=huge_sum, receipt_errors=r_errs_61, summary_checked=True)
    _assert_fixture(
        "61_overflow_huge_int_10_310_no_crash_p2", res_61, 2, VERDICT_P2,
        lambda r: (
            "receipt_bytes_mismatch:m13_6_primary.json" in r["reasons"]["G6"]
            and any("summary_priority_mismatch" in s for s in r["reasons"]["summary_mismatches"])
        ),
    )

    # 62. entry_1383: Damaged DEFLATE stream (zlib.error) handled cleanly without traceback -> P1!
    p, g = make_clean_m13_6_fixture()
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        # Valid gzip header followed by corrupted DEFLATE bytes (triggers zlib.error!)
        gz_good = gzip.compress(b'{"hello": "world", "padding": "' + b"a" * 200 + b'"}')
        gz_corrupt = gz_good[:12] + bytes([b ^ 0xFF for b in gz_good[12:30]]) + gz_good[30:]
        (tdp / "m13_6_primary.json.gz").write_bytes(gz_corrupt)
        (tdp / "m13_6_g6.json").write_text(strict_json_dumps(g), encoding="utf-8")
        buf = io.StringIO()
        with redirect_stdout(buf):
            main(["--data-dir", str(tdp), "--json"])
        res_62 = strict_json_loads(buf.getvalue())
    _assert_fixture(
        "62_damaged_deflate_zlib_error_no_crash_p1", res_62, 1, VERDICT_P1,
        lambda r: any("primary:missing_or_not_dict" in s for s in r["reasons"]["G1"]),
    )

    # 63. entry_1383: G6_R1_tor_rev coherence disagrees by 0.28 (> 0.03) -> P2 G6 alone!
    p, g = make_clean_m13_6_fixture()
    g["runs"]["G6_R1_tor_rev"] = _make_synth_rot_run(
        96, 6.0, 22.0, DT_G6_REF, 0.0, 0.0, -1.0, cfl=None, n_iter=G6_N_ITER_REF,
        om_eff=OMEGA_REF * 0.62, q_drift_end=0.08, shape_end=0.38, coh_end=0.40,
        g0_end=0.08, hdef_end=1.8e-3, ledg_step=2.0e-5,
    )
    _assert_fixture(
        "63_g6_tor_rev_coh_disagree_028_p2", evaluate_m13_6(p, g), 2, VERDICT_P2,
        lambda r: _nonempty_reason_keys(r) == ["G6"] and "g6_quant_coh:R1_tor_rev" in r["reasons"]["G6"],
    )

    # 64. entry_1384: Negated Q components (Q_pi_e4(0) < Omega_ref*A_0, wrong-sign Q_tor(0)) -> P1 G1
    p, g = make_clean_m13_6_fixture()
    p["runs"]["R2_per"]["series"][0]["Q_pi_e4"] = -0.415
    p["runs"]["R2_per"]["series"][0]["Q_tor"] = -0.095
    p["runs"]["R2_per"]["series"][0]["Q_tot"] = -0.510
    p["runs"]["R2_per"]["series"][0]["R_routh"] = p["runs"]["R2_per"]["series"][0]["H_tot"] - OMEGA_REF * (-0.510)
    p["runs"]["R2_per"]["summary"]["Q0"] = -0.510
    _assert_fixture(
        "64_negated_Q_components_p1", evaluate_m13_6(p, g), 1, VERDICT_P1,
        lambda r: (
            any("R2_per:Q_pi_e4_0_below_Omega_A0" in s for s in r["reasons"]["G1"])
            and any("R2_per:Q_tor_0_wrong_sign" in s for s in r["reasons"]["G1"])
        ),
    )

    # 65. entry_1384: tor_rev keeps total Q0 = Q0_per - 2*Q_tor_per by shifting into Q_pi_e4 with Q_tor^rev(0) > 0 -> P1!
    p, g = make_clean_m13_6_fixture()
    # Keep Q0 = 0.415 - 0.095 = 0.320, but put Q_tor = +0.095 and Q_pi_e4 = 0.225 (wrong split!)
    p["runs"]["R1_tor_rev"]["series"][0]["Q_pi_e4"] = 0.225
    p["runs"]["R1_tor_rev"]["series"][0]["Q_tor"] = 0.095
    _assert_fixture(
        "65_tor_rev_Q_tor_moved_into_Q_pi_e4_p1", evaluate_m13_6(p, g), 1, VERDICT_P1,
        lambda r: (
            any("R1_tor_rev:Q_tor_0_wrong_sign" in s for s in r["reasons"]["G1"])
            and any("g5_init:R1_Q_pi_e4_not_invariant" in s for s in r["reasons"]["G5_integrity"])
            and any("g5_init:R1_Q_tor_not_negated" in s for s in r["reasons"]["G5_integrity"])
        ),
    )

    # 66. entry_1385: Stage 2D E = 15.1 inconsistent with cached R_omega -> P1 G1 alone!
    p, g = make_clean_m13_6_fixture()
    p["bvp_2d"]["E"] = 15.1
    _assert_fixture(
        "66_bvp2d_inconsistent_cached_E_R_omega_p1", evaluate_m13_6(p, g), 1, VERDICT_P1,
        lambda r: _nonempty_reason_keys(r) == ["G1"] and any("bvp2d:R_omega_identity_mismatch" in s for s in r["reasons"]["G1"]),
    )

    # 67. entry_1386: G6 2D BVP missing retained_modes / total_modes -> P2 G6 alone!
    p, g = make_clean_m13_6_fixture()
    g["bvp_2d_audit"].pop("retained_modes")
    _assert_fixture(
        "67_g6_bvp2d_missing_retained_modes_p2", evaluate_m13_6(p, g), 2, VERDICT_P2,
        lambda r: _nonempty_reason_keys(r) == ["G6"] and any("bvp2d:invalid_retained_or_total_modes" in s for s in r["reasons"]["G6"]),
    )

    # --- MARVIN D17 SAFE-DENOMINATOR FIXTURES (68-72: entry_1396/1398) ---

    # 68. fine_E = 0 and fine_J = 0 on primary (P1) and G6 (P2) -> ZERO ZeroDivisionError!
    p_fe, g_fe = make_clean_m13_6_fixture()
    p_fe["bvp_2d"]["fine_E"] = 0.0
    res_68a = evaluate_m13_6(p_fe, g_fe)

    p_fj, g_fj = make_clean_m13_6_fixture()
    p_fj["bvp_2d"]["fine_J"] = 0.0
    res_68b = evaluate_m13_6(p_fj, g_fj)

    p_gfe, g_gfe = make_clean_m13_6_fixture()
    g_gfe["bvp_2d_audit"]["fine_E"] = 0.0
    res_68c = evaluate_m13_6(p_gfe, g_gfe)

    p_gfj, g_gfj = make_clean_m13_6_fixture()
    g_gfj["bvp_2d_audit"]["fine_J"] = 0.0
    res_68d = evaluate_m13_6(p_gfj, g_gfj)
    _assert_fixture(
        "68_bvp2d_zero_fine_E_and_fine_J_no_zde_p1_and_p2", res_68a, 1, VERDICT_P1,
        lambda r: (
            any("bvp2d:nonpositive_E_J_or_Lambda" in s for s in r["reasons"]["G1"])
            and res_68b["priority"] == 1
            and any("bvp2d:nonpositive_E_J_or_Lambda" in s for s in res_68b["reasons"]["G1"])
            and res_68c["priority"] == 2
            and any("g6_bvp2d:bvp2d:nonpositive_E_J_or_Lambda" in s for s in res_68c["reasons"]["G6"])
            and res_68d["priority"] == 2
            and any("g6_bvp2d:bvp2d:nonpositive_E_J_or_Lambda" in s for s in res_68d["reasons"]["G6"])
        ),
    )

    # 69. Q_pi_e4(0) = 0 on R1_per (P1) and G6_R1_per (P2) -> ZERO ZeroDivisionError!
    p1, g1 = make_clean_m13_6_fixture()
    p1["runs"]["R1_per"]["series"][0]["Q_pi_e4"] = 0.0
    p1["runs"]["R1_per"]["series"][0]["Q_tot"] = p1["runs"]["R1_per"]["series"][0]["Q_tor"]
    p1["runs"]["R1_per"]["series"][0]["R_routh"] = p1["runs"]["R1_per"]["series"][0]["H_tot"] - OMEGA_REF * p1["runs"]["R1_per"]["series"][0]["Q_tot"]
    p1["runs"]["R1_per"]["summary"]["Q0"] = p1["runs"]["R1_per"]["series"][0]["Q_tot"]
    res_69a = evaluate_m13_6(p1, g1)

    p2, g2 = make_clean_m13_6_fixture()
    g2["runs"]["G6_R1_per"]["series"][0]["Q_pi_e4"] = 0.0
    g2["runs"]["G6_R1_per"]["series"][0]["Q_tot"] = g2["runs"]["G6_R1_per"]["series"][0]["Q_tor"]
    g2["runs"]["G6_R1_per"]["series"][0]["R_routh"] = g2["runs"]["G6_R1_per"]["series"][0]["H_tot"] - OMEGA_REF * g2["runs"]["G6_R1_per"]["series"][0]["Q_tot"]
    g2["runs"]["G6_R1_per"]["summary"]["Q0"] = g2["runs"]["G6_R1_per"]["series"][0]["Q_tot"]
    res_69b = evaluate_m13_6(p2, g2)
    _assert_fixture(
        "69_g5_zero_Q_pi_e4_no_zde_p1_and_p2", res_69a, 1, VERDICT_P1,
        lambda r: (
            any("g5_init:R1_Q_pi_e4_nonpositive" in s for s in r["reasons"]["G5_integrity"])
            and res_69b["priority"] == 2
            and any("g6_native:g5_init:G6_Q_pi_e4_nonpositive" in s for s in res_69b["reasons"]["G6"])
        ),
    )

    # 70. Q_tor(0) = 0 on R1_per (P1) and G6_R1_per (P2) -> ZERO ZeroDivisionError!
    p1, g1 = make_clean_m13_6_fixture()
    p1["runs"]["R1_per"]["series"][0]["Q_tor"] = 0.0
    p1["runs"]["R1_per"]["series"][0]["Q_tot"] = p1["runs"]["R1_per"]["series"][0]["Q_pi_e4"]
    p1["runs"]["R1_per"]["series"][0]["R_routh"] = p1["runs"]["R1_per"]["series"][0]["H_tot"] - OMEGA_REF * p1["runs"]["R1_per"]["series"][0]["Q_tot"]
    p1["runs"]["R1_per"]["summary"]["Q0"] = p1["runs"]["R1_per"]["series"][0]["Q_tot"]
    res_70a = evaluate_m13_6(p1, g1)

    p2, g2 = make_clean_m13_6_fixture()
    g2["runs"]["G6_R1_per"]["series"][0]["Q_tor"] = 0.0
    g2["runs"]["G6_R1_per"]["series"][0]["Q_tot"] = g2["runs"]["G6_R1_per"]["series"][0]["Q_pi_e4"]
    g2["runs"]["G6_R1_per"]["series"][0]["R_routh"] = g2["runs"]["G6_R1_per"]["series"][0]["H_tot"] - OMEGA_REF * g2["runs"]["G6_R1_per"]["series"][0]["Q_tot"]
    g2["runs"]["G6_R1_per"]["summary"]["Q0"] = g2["runs"]["G6_R1_per"]["series"][0]["Q_tot"]
    res_70b = evaluate_m13_6(p2, g2)
    _assert_fixture(
        "70_g5_zero_Q_tor_no_zde_p1_and_p2", res_70a, 1, VERDICT_P1,
        lambda r: (
            any("g5_init:R1_Q_tor_nonpositive" in s for s in r["reasons"]["G5_integrity"])
            and res_70b["priority"] == 2
            and any("g6_native:g5_init:G6_Q_tor_nonpositive" in s for s in res_70b["reasons"]["G6"])
        ),
    )

    # 71. Primary missing R3_per + G6 fine_J = 0 -> P1 WINS (never ZeroDivisionError or P2!)
    p, g = make_clean_m13_6_fixture()
    p["runs"].pop("R3_per")
    g["bvp_2d_audit"]["fine_J"] = 0.0
    _assert_fixture(
        "71_primary_missing_R3_plus_g6_fine_J_zero_p1_wins", evaluate_m13_6(p, g), 1, VERDICT_P1,
        lambda r: (
            any("primary:arm_set_mismatch" in s for s in r["reasons"]["G1"])
            and any("g6_bvp2d:bvp2d:nonpositive_E_J_or_Lambda" in s for s in r["reasons"]["G6"])
        ),
    )

    # 72. Nonpositive Q0 on R1_per -> P1 with JSON-safe Q_tor_share = null (zero ZeroDivisionError!)
    p, g = make_clean_m13_6_fixture()
    p["runs"]["R1_per"]["series"][0]["Q_pi_e4"] = -0.10
    p["runs"]["R1_per"]["series"][0]["Q_tor"] = 0.0
    p["runs"]["R1_per"]["series"][0]["Q_tot"] = -0.10
    p["runs"]["R1_per"]["series"][0]["R_routh"] = p["runs"]["R1_per"]["series"][0]["H_tot"] - OMEGA_REF * (-0.10)
    p["runs"]["R1_per"]["summary"]["Q0"] = -0.10
    res_72 = evaluate_m13_6(p, g)
    _ = strict_json_dumps(res_72)
    _assert_fixture(
        "72_g5_nonpositive_Q0_json_safe_p1", res_72, 1, VERDICT_P1,
        lambda r: (
            any("g5_init:R1_Q0_nonpositive" in s for s in r["reasons"]["G5_integrity"])
            and r["scalars"]["G5_R1"]["Q_tor_share"] is None
        ),
    )

    print(f"\nM13.6 TARGETED FIXTURE SUITE: {passed}/{total} PASS")
    return 0 if passed == total else 1


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Hardened standalone raw-series replay for OpenWave M13.6 (Held-Out Omega_ref = 0.80 m_pi, Row 3)."
    )
    ap.add_argument("--run-fixtures", "--test-fixtures", dest="run_fixtures", action="store_true")
    ap.add_argument("--data-dir", type=Path, help="Archive directory containing m13_6_primary.json[.gz] and m13_6_g6.json[.gz].")
    ap.add_argument("--primary-json", type=Path, help="Explicit path to m13_6_primary.json[.gz] (bound directly to receipt slot).")
    ap.add_argument("--g6-json", type=Path, help="Explicit path to m13_6_g6.json[.gz] (bound directly to receipt slot).")
    ap.add_argument("--receipt-json", type=Path, help="Required receipt JSON verifying SHA-256, decompressed bytes, archive_commit & solver_pin.")
    ap.add_argument("--expected-pin", type=str, help="Required 40-hex solver_pin SHA anchored to openwave-m13-6-pin-v4.")
    ap.add_argument("--summary-json", type=Path, help="Summary JSON to cross-check against recomputed verdicts, gates, reasons, binding & scalars.")
    ap.add_argument("--write-summary", type=Path, help="Write recomputed summary JSON to this path.")
    ap.add_argument("--json", action="store_true", help="Print full JSON verdict payload to stdout.")
    args = ap.parse_args(argv)

    if args.run_fixtures:
        return run_fixtures()

    if args.data_dir is None and (args.primary_json is None or args.g6_json is None):
        ap.error("Provide --data-dir <dir> (or both --primary-json and --g6-json), or --run-fixtures.")

    prim_path = args.primary_json if args.primary_json is not None else (args.data_dir / "m13_6_primary.json")
    g6_path = args.g6_json if args.g6_json is not None else (args.data_dir / "m13_6_g6.json")
    ddir = args.data_dir if args.data_dir is not None else prim_path.parent

    # Single-read: parse once and bind the exact parsed decompressed bytes to receipt & summary
    prim, prim_bytes, _ = safe_load_json_with_bytes(prim_path)
    g6, g6_bytes, _ = safe_load_json_with_bytes(g6_path)
    loaded_bytes = {
        "m13_6_primary.json": prim_bytes,
        "m13_6_g6.json": g6_bytes,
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
            "m13_6_primary.json": hashlib.sha256(prim_bytes).hexdigest() if prim_bytes is not None else None,
            "m13_6_g6.json": hashlib.sha256(g6_bytes).hexdigest() if g6_bytes is not None else None,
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

    res = evaluate_m13_6(
        prim, g6,
        summary=summary,
        receipt_errors=receipt_errs,
        summary_load_error=summary_load_err,
        summary_checked=summary_checked,
        archive_binding=archive_binding,
    )

    if args.write_summary is not None:
        args.write_summary.parent.mkdir(parents=True, exist_ok=True)
        args.write_summary.write_text(strict_json_dumps(res) + "\n", encoding="utf-8")

    if args.json:
        print(strict_json_dumps(res))
    else:
        print(f"Verdict (Priority {res['priority']}): {res['verdict']}")
        print(f"Gates: {res['gates']}")
        for k, v in res["reasons"].items():
            if v:
                print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
