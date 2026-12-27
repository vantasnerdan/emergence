#!/usr/bin/env python3
"""
M13.5 Standalone Raw-Series Hardened Replay Verifier & Targeted Mutation Suite
(Row 21: Held-Out v = 0.60 3D Boosted Lorentz Contraction on P282 + P273 5D N=1 BPS Wall UV Protection).

Standalone verifier (Python 3 stdlib + NumPy only; single-thread BLAS pinned;
zero repo-internal imports; strict RFC-8259 JSON parsing rejecting NaN/Infinity;
transparent .json.gz support verifying exact decompressed byte SHA-256 & byte length).

Key properties:
  - Enforces exact 13-run held-out prospective v = 0.60 roster (9 primary + 4 G6):
      R1 (100^3, L=4.0, T=8.0): R1_v00, R1_v60, R1_v60_mag_drop, R1_v60_mag_flip
      R2 (120^3, L=4.0, T=8.0): R2_v00, R2_v60
      R3 (120^3, L=4.8, T=8.0): R3_v00, R3_v60
      dt2 (120^3, L=4.0, T=4.0): R2_v60_dt2
      G6 (100^3, L=4.0, T=8.0, 6th-order D6/Delta6 + Cholesky + Proca-2 + IIM dt=0.005):
         G6_R1_v00, G6_R1_v60, G6_R1_v60_mag_drop, G6_R1_v60_mag_flip
    plus Sector B P273 Attempt 0002 (P282 d/w = 5.159686 & P272 d/w = 5.0209 + 3 UV mutations).
  - Recomputes all dynamical observables strictly from raw snapshot series (dt_rec = 0.20)
    and verifies per-step extrema non-negativity + snapshot-bounding consistency + exact
    sample-by-sample rz_over_rperp = 2*rz/(rx+ry) + embedded summary anti-tamper.
  - Enforces full G6 vs R1 parity across EVERY shared physical limit (G2 contraction,
    dispersion, speed, subluminality, invariant mass; G4 mag_drop/mag_flip aspect error,
    transverse broadening, and |dr_perp| > 2|dr_z|; G5 P273 |Delta c| < 1e-15 & all 3 UV
    mutations > 1e-8), quantitative tolerances, and G6 native integrity + numeric
    equation-to-code audit checks.
  - Strict P1 -> P2 -> P3 -> P4 verdict precedence (P1 always evaluated before receipt,
    summary, or G6 checks; malformed JSON and null/non-dict payloads handled cleanly
    without uncaught tracebacks).
  - CLI enforces --receipt-json (exact decompressed SHA-256 & bytes for all required files +
    40-hex commit pin) and --summary-json (verdict, priority, gates, reasons, scalars)
    unless --write-summary is explicitly generating a summary (omission -> Priority 2).
  - Targeted single-fault mutation fixture suite (--run-fixtures, 40 fixtures; isolates
    targeted single-fault clauses and does not claim exhaustive branch coverage).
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
import gzip
import hashlib
import io
import json
import math
import re
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Frozen M13.5 Held-Out v = 0.60 Specification Constants
# ---------------------------------------------------------------------------
SCHEMA_VERSION = "m13_5_v1"

M_PI_REF = 139.57 / 92.4
M_V_REF = 775.26 / 92.4
KAPPA4_REF = 0.0189270
G_OMEGA_REF = 8.68840
M0_REF = 14.559515179297085
R0_REF = 0.22790543003659547
P282_SLAB_D_OVER_W = 2.0 * 2.579842965214274  # 5.159685930428548
P272_SLAB_D_OVER_W = 5.0209

# Exact 3-4-5 Pythagorean rational Lorentz boost targets at held-out v = 0.60 = 3/5
V_HELDOUT = 0.60
GAMMA_HELDOUT = 1.25       # 5/4
INV_GAMMA_HELDOUT = 0.80   # 4/5
GAMMA_V_HELDOUT = 0.75     # 3/4
DT_REC = 0.20

VERDICT_P1 = "INCONCLUSIVE — NUMERICS"
VERDICT_P2 = "AUDIT CONFLICT — UNRESOLVED"
VERDICT_P3 = "COVARIANT BOOST & WALL UV PROTECTION ON P282"
VERDICT_P4 = "HONEST NEGATIVE / ALTERNATIVE"

REQUIRED_ARCHIVE_FILES = ("m13_5_primary.json", "m13_5_g6.json")
HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

# Exact 9-run primary held-out v = 0.60 roster: label -> (N, L, T, v_init, mag_sign, rung)
EXPECTED_PRIMARY_ARMS: dict[str, tuple[int, float, float, float, float, str]] = {
    "R1_v00": (100, 4.0, 8.0, 0.00, 1.0, "R1"),
    "R1_v60": (100, 4.0, 8.0, 0.60, 1.0, "R1"),
    "R1_v60_mag_drop": (100, 4.0, 8.0, 0.60, 0.0, "R1"),
    "R1_v60_mag_flip": (100, 4.0, 8.0, 0.60, -1.0, "R1"),
    "R2_v00": (120, 4.0, 8.0, 0.00, 1.0, "R2"),
    "R2_v60": (120, 4.0, 8.0, 0.60, 1.0, "R2"),
    "R3_v00": (120, 4.8, 8.0, 0.00, 1.0, "R3"),
    "R3_v60": (120, 4.8, 8.0, 0.60, 1.0, "R3"),
    "R2_v60_dt2": (120, 4.0, 4.0, 0.60, 1.0, "dt2"),
}

# Exact 4-run independent G6 held-out v = 0.60 roster
EXPECTED_G6_ARMS: dict[str, tuple[int, float, float, float, float, str]] = {
    "G6_R1_v00": (100, 4.0, 8.0, 0.00, 1.0, "G6"),
    "G6_R1_v60": (100, 4.0, 8.0, 0.60, 1.0, "G6"),
    "G6_R1_v60_mag_drop": (100, 4.0, 8.0, 0.60, 0.0, "G6"),
    "G6_R1_v60_mag_flip": (100, 4.0, 8.0, 0.60, -1.0, "G6"),
}


# ---------------------------------------------------------------------------
# Strict RFC-8259 JSON + Transparent .json.gz I/O Helpers
# ---------------------------------------------------------------------------
def _reject_const(val: str) -> Any:
    raise ValueError(f"Non-RFC-8259 constant rejected: {val}")


def strict_json_loads(raw_text: str) -> Any:
    return json.loads(raw_text, parse_constant=_reject_const)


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


def safe_load_json(path: Path) -> tuple[Any, str | None]:
    try:
        raw = _read_raw_or_gz_bytes(path)
        if raw is None:
            return None, f"file_not_found:{path.name}"
        return strict_json_loads(raw.decode("utf-8")), None
    except (OSError, ValueError, EOFError, UnicodeDecodeError, gzip.BadGzipFile) as exc:
        return None, f"json_load_error:{path.name}:{type(exc).__name__}"


def is_finite_num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def is_exact_int(x: Any) -> bool:
    if isinstance(x, bool):
        return False
    if isinstance(x, int):
        return True
    if is_finite_num(x):
        return abs(float(x) - round(float(x))) <= 1e-12
    return False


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
# Receipt & Summary Verification (CLI Enforcement -> Priority 2 on Failure)
# ---------------------------------------------------------------------------
def verify_receipt(
    data_dir: Path,
    receipt: Any,
    expected_commit: str | None = None,
) -> tuple[bool, list[str]]:
    errs: list[str] = []
    if not isinstance(receipt, dict):
        return False, ["receipt_not_dict"]

    commit = receipt.get("commit")
    if not isinstance(commit, str) or not HEX40_RE.match(commit):
        errs.append("receipt_invalid_40hex_commit")
    elif expected_commit is not None and commit != expected_commit:
        errs.append(f"receipt_commit_mismatch({commit} vs {expected_commit})")

    if "pin_commit" in receipt:
        pc = receipt.get("pin_commit")
        if not isinstance(pc, str) or not HEX40_RE.match(pc):
            errs.append("receipt_invalid_40hex_pin_commit")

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
        try:
            raw = _read_raw_or_gz_bytes(data_dir / rel)
        except (OSError, EOFError, gzip.BadGzipFile) as exc:
            errs.append(f"receipt_read_error:{rel}:{type(exc).__name__}")
            continue
        if raw is None:
            errs.append(f"receipt_file_not_found:{rel}")
            continue
        sha_exp = meta.get("sha256")
        if not isinstance(sha_exp, str) or not HEX64_RE.match(sha_exp) or sha_exp != hashlib.sha256(raw).hexdigest():
            errs.append(f"receipt_sha256_mismatch:{rel}")
        b_exp = meta.get("bytes")
        if not is_exact_int(b_exp) or int(round(float(b_exp))) != len(raw):
            errs.append(f"receipt_bytes_mismatch:{rel}")

    return len(errs) == 0, errs


def _compare_scalar_tree(path: str, got: Any, exp: Any, errs: list[str]) -> None:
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
        tol = max(1e-15, 1e-12 * max(abs(a), abs(b)))
        if abs(a - b) > tol:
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
    pr = summary.get("priority")
    if isinstance(pr, bool) or not is_exact_int(pr) or int(round(float(pr))) != base_res["priority"]:
        errs.append(f"summary_priority_mismatch({pr} vs {base_res['priority']})")
    if summary.get("gates") != base_res["gates"]:
        errs.append("summary_gates_mismatch")
    if summary.get("reasons") != base_res["reasons"]:
        errs.append("summary_reasons_mismatch")
    _compare_scalar_tree("scalars", summary.get("scalars"), base_res["scalars"], errs)
    return errs


# ---------------------------------------------------------------------------
# Per-Run Raw-Series & Step-Extrema Analysis
# ---------------------------------------------------------------------------
def analyze_single_boost_run(
    label: str,
    rec: Any,
    spec: tuple[int, float, float, float, float, str],
) -> dict[str, Any]:
    """Recompute all observables strictly from raw series + step extrema; flag integrity & replay mismatches."""
    exp_N, exp_L, exp_T, exp_v, exp_ms, rung = spec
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

    # Strict parameter match (prevents drop/flip swap or wrong-grid attribution)
    if not is_exact_int(s_emb.get("N")) or int(round(float(s_emb["N"]))) != exp_N:
        integ_fails.append(f"{label}:N_mismatch")
    if not is_finite_num(s_emb.get("L")) or abs(float(s_emb["L"]) - exp_L) > 1e-12:
        integ_fails.append(f"{label}:L_mismatch")
    if not is_finite_num(s_emb.get("T")) or abs(float(s_emb["T"]) - exp_T) > 1e-12:
        integ_fails.append(f"{label}:T_mismatch")
    if not is_finite_num(s_emb.get("v_init")) or abs(float(s_emb["v_init"]) - exp_v) > 1e-12:
        integ_fails.append(f"{label}:v_init_mismatch")
    if not is_finite_num(s_emb.get("mag_sign")) or abs(float(s_emb["mag_sign"]) - exp_ms) > 1e-12:
        integ_fails.append(f"{label}:mag_sign_mismatch")

    ts_ok, ts_msg = check_uniform_timestamps(ser, exp_T)
    if not ts_ok:
        integ_fails.append(f"{label}:timestamps:{ts_msg}")

    req_sample_keys = (
        "t", "H_tot", "Pz", "B_tot", "B_plus", "B_minus", "deg_ambiguous_count",
        "z_cm_per", "rx", "ry", "rz", "rz_over_rperp", "f_core_com",
        "gauss_rel_global", "eta_max", "pre_norm_max", "pre_tang_max",
    )
    req_ext_keys = (
        "max_eta_step", "max_pre_norm_step", "max_pre_tang_step",
        "max_ledger_rel_step", "max_Pz_rel_step", "max_gauss_rel_step",
    )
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
            amb = s.get("deg_ambiguous_count")
            if not is_exact_int(amb) or int(round(float(amb))) < 0:
                integ_fails.append(f"{label}:malformed_amb@{idx}")
            deg = s.get("deg")
            if not isinstance(deg, list) or len(deg) != 3 or not all(isinstance(d, int) and not isinstance(d, bool) for d in deg):
                integ_fails.append(f"{label}:malformed_deg@{idx}")

    if integ_fails:
        return {"integ_ok": False, "integ_fails": integ_fails, "replay_mismatches": replay_mismatches}

    # Recompute strictly from raw series
    H0 = float(ser[0]["H_tot"])
    Pz0 = float(ser[0]["Pz"])
    B0 = float(ser[0]["B_tot"])
    if H0 <= 0.0 or B0 <= 0.0:
        integ_fails.append(f"{label}:nonpositive_H0_or_B0")
        return {"integ_ok": False, "integ_fails": integ_fails, "replay_mismatches": replay_mismatches}

    gam_init = 1.0 / math.sqrt(1.0 - exp_v * exp_v)
    inv_gam_init = 1.0 / gam_init

    ratios_all: list[float] = []
    ratios_late: list[float] = []
    rperp_late: list[float] = []
    rz_late: list[float] = []
    ts: list[float] = []
    Hs: list[float] = []
    Pzs: list[float] = []
    minvs: list[float] = []

    max_amb = 0
    deg_ok = True
    max_b_rel = 0.0
    max_bminus_frac = 0.0
    min_f_core = 1e9
    max_ledg_samp = 0.0
    max_pz_samp = 0.0
    max_gg_samp = 0.0
    max_eta_samp = 0.0
    max_pn_samp = 0.0
    max_pt_samp = 0.0

    for s in ser:
        t = float(s["t"])
        H = float(s["H_tot"])
        Pz = float(s["Pz"])
        B = float(s["B_tot"])
        Bp = float(s["B_plus"])
        Bm = float(s["B_minus"])
        rx, ry, rz = float(s["rx"]), float(s["ry"]), float(s["rz"])
        f_core = float(s["f_core_com"])
        gg = float(s["gauss_rel_global"])
        eta_s = float(s["eta_max"])
        pn_s = float(s["pre_norm_max"])
        pt_s = float(s["pre_tang_max"])

        if rx <= 0.0 or ry <= 0.0 or rz <= 0.0 or Bp <= 0.0:
            integ_fails.append(f"{label}:nonpositive_width_or_Bp")
            return {"integ_ok": False, "integ_fails": integ_fails, "replay_mismatches": replay_mismatches}
        if gg < 0.0 or eta_s < 0.0 or pn_s < 0.0 or pt_s < 0.0 or f_core < 0.0 or f_core > 1.0 + 1e-9:
            integ_fails.append(f"{label}:out_of_domain_sample_diag@{t:.2f}")
            return {"integ_ok": False, "integ_fails": integ_fails, "replay_mismatches": replay_mismatches}

        rp = 0.5 * (rx + ry)
        ratio = (2.0 * rz) / (rx + ry)
        if abs(ratio - float(s["rz_over_rperp"])) > 1e-10:
            replay_mismatches.append(f"{label}:rz_over_rperp_tamper@{t:.2f}")

        if s["deg"] != [1, 1, 1]:
            deg_ok = False
        max_amb = max(max_amb, int(round(float(s["deg_ambiguous_count"]))))
        max_b_rel = max(max_b_rel, abs(B - B0) / B0)
        max_bminus_frac = max(max_bminus_frac, abs(Bm) / Bp)
        min_f_core = min(min_f_core, f_core)
        max_ledg_samp = max(max_ledg_samp, abs(H - H0) / H0)
        max_pz_samp = max(max_pz_samp, abs(Pz - Pz0) / H0)
        max_gg_samp = max(max_gg_samp, gg)
        max_eta_samp = max(max_eta_samp, eta_s)
        max_pn_samp = max(max_pn_samp, pn_s)
        max_pt_samp = max(max_pt_samp, pt_s)

        if H * H <= Pz * Pz:
            integ_fails.append(f"{label}:spacelike_EPz@{t:.2f}")
            return {"integ_ok": False, "integ_fails": integ_fails, "replay_mismatches": replay_mismatches}

        ts.append(t)
        Hs.append(H)
        Pzs.append(Pz)
        minvs.append(math.sqrt(H * H - Pz * Pz))
        ratios_all.append(ratio)
        if t >= 0.5 * exp_T - 1e-9:
            ratios_late.append(ratio)
            rperp_late.append(rp)
            rz_late.append(rz)

    # Unwrap periodic z_cm_per with minimal signed wrap dz in (-L/2, L/2]
    z_unw = [float(ser[0]["z_cm_per"])]
    for idx in range(1, len(ser)):
        dz = float(ser[idx]["z_cm_per"]) - float(ser[idx - 1]["z_cm_per"])
        while dz > 0.5 * exp_L:
            dz -= exp_L
        while dz <= -0.5 * exp_L:
            dz += exp_L
        z_unw.append(z_unw[-1] + dz)

    v_fit = float(np.polyfit(np.array(ts, dtype=np.float64), np.array(z_unw, dtype=np.float64), 1)[0])
    inv_gam_fit = math.sqrt(1.0 - v_fit * v_fit) if abs(v_fit) < 1.0 else float("nan")

    late_aspect = float(np.mean(ratios_late))
    late_rperp = float(np.mean(rperp_late))
    late_rz = float(np.mean(rz_late))
    mean_H = float(np.mean(Hs))
    mean_Pz = float(np.mean(Pzs))
    mean_Minv = float(np.mean(minvs))

    late_err_vinit = abs(late_aspect - inv_gam_init) / inv_gam_init
    late_err_vfit = abs(late_aspect - inv_gam_fit) / inv_gam_fit if math.isfinite(inv_gam_fit) else float("inf")
    max_pt_err_vinit = max(abs(r - inv_gam_init) / inv_gam_init for r in ratios_all)

    # Verify per-step extrema bound EVERY snapshot extremum
    max_eta_step = float(ext["max_eta_step"])
    max_pn_step = float(ext["max_pre_norm_step"])
    max_pt_step = float(ext["max_pre_tang_step"])
    max_ledg_step = float(ext["max_ledger_rel_step"])
    max_pz_step = float(ext["max_Pz_rel_step"])
    max_gg_step = float(ext["max_gauss_rel_step"])

    if (
        max_eta_step + 1e-12 < max_eta_samp
        or max_pn_step + 1e-12 < max_pn_samp
        or max_pt_step + 1e-12 < max_pt_samp
        or max_ledg_step + 1e-12 < max_ledg_samp
        or max_pz_step + 1e-12 < max_pz_samp
        or max_gg_step + 1e-12 < max_gg_samp
    ):
        replay_mismatches.append(f"{label}:step_extrema_below_snapshot")

    # Embedded per-run summary anti-tamper checks
    summary_checks = [
        ("H0", H0, 1e-10),
        ("B0", B0, 1e-10),
        ("v_fit", v_fit, 1e-8),
        ("late_aspect", late_aspect, 1e-8),
        ("mean_H", mean_H, 1e-8),
        ("mean_Pz", mean_Pz, 1e-8),
        ("max_ledger_rel_step", max_ledg_step, 1e-10),
    ]
    for key, val, tol in summary_checks:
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
    gg_lim = 0.02 if rung in ("R2", "dt2") else 0.05
    pz_lim = 1e-3 if rung in ("R2", "dt2") else 5e-3
    if max_ledg_step >= ledg_lim:
        integ_fails.append(f"{label}:ledger({max_ledg_step:.2e}>={ledg_lim:.2e})")
    if exp_ms == 1.0 and max_pz_step >= pz_lim:
        integ_fails.append(f"{label}:Pz_drift({max_pz_step:.2e}>={pz_lim:.2e})")
    if max_gg_step >= gg_lim:
        integ_fails.append(f"{label}:gauss({max_gg_step:.2e}>={gg_lim:.2e})")
    if exp_ms == 1.0:
        if max_b_rel >= 0.01:
            integ_fails.append(f"{label}:B_drift({max_b_rel:.4f})")
        if max_bminus_frac >= 0.02:
            integ_fails.append(f"{label}:B_minus_frac({max_bminus_frac:.4f})")
        if min_f_core < 0.85:
            integ_fails.append(f"{label}:f_core_com({min_f_core:.4f}<0.85)")

    return {
        "integ_ok": len(integ_fails) == 0,
        "integ_fails": integ_fails,
        "replay_mismatches": replay_mismatches,
        "H0": H0,
        "Pz0": Pz0,
        "B0": B0,
        "aspect0": ratios_all[0],
        "v_init": exp_v,
        "v_fit": v_fit,
        "gam_init": gam_init,
        "inv_gam_init": inv_gam_init,
        "inv_gam_fit": inv_gam_fit,
        "late_aspect": late_aspect,
        "late_rperp": late_rperp,
        "late_rz": late_rz,
        "late_err_vinit": late_err_vinit,
        "late_err_vfit": late_err_vfit,
        "max_pt_err_vinit": max_pt_err_vinit,
        "mean_H": mean_H,
        "mean_Pz": mean_Pz,
        "mean_Minv": mean_Minv,
        "minvs": minvs,
        "ratios_all": ratios_all,
        "z_unw": z_unw,
        "max_eta_step": max_eta_step,
        "max_ledger_rel_step": max_ledg_step,
        "max_Pz_rel_step": max_pz_step,
        "max_gauss_rel_step": max_gg_step,
        "max_b_rel": max_b_rel,
        "min_f_core": min_f_core,
    }


# ---------------------------------------------------------------------------
# Shared Physical Predicate Evaluators (Used Identically by R1, R2, and G6)
# ---------------------------------------------------------------------------
def _eval_g2_rung(
    prefix: str,
    r_v00: dict[str, Any],
    r_v60: dict[str, Any],
) -> tuple[dict[str, bool], list[str], dict[str, float]]:
    """Evaluate every physical G2 predicate on a (v=0.00, v=0.60) pair."""
    E0 = r_v00["mean_H"]
    e_err = abs(r_v60["mean_H"] - r_v60["gam_init"] * E0) / (r_v60["gam_init"] * E0)
    p_err = abs(r_v60["mean_Pz"] - r_v60["gam_init"] * r_v60["v_init"] * E0) / (r_v60["gam_init"] * E0)
    m_mean_err = abs(r_v60["mean_Minv"] - E0) / E0
    m_pt_err = max(abs(m - E0) / E0 for m in r_v60["minvs"])

    flags = {
        "v00_drift": abs(r_v00["v_fit"]) <= 1e-5,
        "late_err_vinit": r_v60["late_err_vinit"] < 0.01,
        "late_err_vfit": r_v60["late_err_vfit"] < 0.005,
        "max_pt_err_vinit": r_v60["max_pt_err_vinit"] < 0.015,
        "v_fit_acc": abs(r_v60["v_fit"] - r_v60["v_init"]) <= 0.010,
        "subluminal": (0.0 <= r_v60["v_fit"] < 1.0),
        "E_disp": e_err < 0.005,
        "Pz_disp": p_err < 0.005,
        "Minv_mean": m_mean_err < 0.005,
        "Minv_pt": m_pt_err < 0.005,
    }
    fails: list[str] = []
    if not flags["v00_drift"]:
        fails.append(f"g2:{prefix}_v00_drift({r_v00['v_fit']:.2e})")
    if not flags["late_err_vinit"]:
        fails.append(f"g2:{prefix}_late_err_vinit({r_v60['late_err_vinit']:.4f})")
    if not flags["late_err_vfit"]:
        fails.append(f"g2:{prefix}_late_err_vfit({r_v60['late_err_vfit']:.4f})")
    if not flags["max_pt_err_vinit"]:
        fails.append(f"g2:{prefix}_max_pt_err_vinit({r_v60['max_pt_err_vinit']:.4f})")
    if not flags["v_fit_acc"]:
        fails.append(f"g2:{prefix}_v_fit_acc({r_v60['v_fit']:.5f})")
    if not flags["subluminal"]:
        fails.append(f"g2:{prefix}_subluminal({r_v60['v_fit']:.5f})")
    if not flags["E_disp"]:
        fails.append(f"g2:{prefix}_E_disp({e_err:.4f})")
    if not flags["Pz_disp"]:
        fails.append(f"g2:{prefix}_Pz_disp({p_err:.4f})")
    if not flags["Minv_mean"]:
        fails.append(f"g2:{prefix}_Minv_mean({m_mean_err:.4f})")
    if not flags["Minv_pt"]:
        fails.append(f"g2:{prefix}_Minv_pt({m_pt_err:.4f})")

    metrics = {
        "E0": E0,
        "v_fit": r_v60["v_fit"],
        "late_aspect": r_v60["late_aspect"],
        "late_err_vinit": r_v60["late_err_vinit"],
        "late_err_vfit": r_v60["late_err_vfit"],
        "max_pt_err_vinit": r_v60["max_pt_err_vinit"],
        "E_disp_err": e_err,
        "Pz_disp_err": p_err,
        "Minv_mean_err": m_mean_err,
        "Minv_pt_err": m_pt_err,
        "max_eta_step": r_v60["max_eta_step"],
        "max_ledger_rel_step": r_v60["max_ledger_rel_step"],
        "max_gauss_rel_step": r_v60["max_gauss_rel_step"],
    }
    return flags, fails, metrics


def _eval_g4_pinch(
    prefix: str,
    r_phys: dict[str, Any],
    r_drop: dict[str, Any],
    r_flip: dict[str, Any],
) -> tuple[dict[str, bool], list[str], dict[str, float]]:
    """Evaluate every physical G4 magnetic-pinch predicate on (phys, mag_drop, mag_flip)."""
    drp_drop = (r_drop["late_rperp"] - r_phys["late_rperp"]) / r_phys["late_rperp"]
    drz_drop = (r_drop["late_rz"] - r_phys["late_rz"]) / r_phys["late_rz"]
    drp_flip = (r_flip["late_rperp"] - r_phys["late_rperp"]) / r_phys["late_rperp"]
    drz_flip = (r_flip["late_rz"] - r_phys["late_rz"]) / r_phys["late_rz"]

    flags = {
        "phys_err_vfit": r_phys["late_err_vfit"] < 0.01,
        "drop_err_vfit": r_drop["late_err_vfit"] >= 0.02,
        "flip_err_vfit": r_flip["late_err_vfit"] >= 0.04,
        "flip_gt_drop_err": r_flip["late_err_vfit"] > r_drop["late_err_vfit"],
        "drop_drp": drp_drop >= 0.015,
        "drop_trans_dom": abs(drp_drop) > 2.0 * abs(drz_drop),
        "flip_drp": drp_flip >= 0.030,
        "flip_gt_drop_drp": drp_flip > drp_drop,
        "flip_trans_dom": abs(drp_flip) > 2.0 * abs(drz_flip),
    }
    fails: list[str] = []
    if not flags["phys_err_vfit"]:
        fails.append(f"g4:{prefix}_phys_err({r_phys['late_err_vfit']:.4f})")
    if not flags["drop_err_vfit"]:
        fails.append(f"g4:{prefix}_mag_drop_err({r_drop['late_err_vfit']:.4f})")
    if not flags["flip_err_vfit"]:
        fails.append(f"g4:{prefix}_mag_flip_err({r_flip['late_err_vfit']:.4f})")
    if not flags["flip_gt_drop_err"]:
        fails.append(f"g4:{prefix}_flip_not_gt_drop_err({r_flip['late_err_vfit']:.4f}<={r_drop['late_err_vfit']:.4f})")
    if not flags["drop_drp"]:
        fails.append(f"g4:{prefix}_mag_drop_drp({drp_drop:.4f})")
    if not flags["drop_trans_dom"]:
        fails.append(f"g4:{prefix}_mag_drop_trans_dom({drp_drop:.4f},{drz_drop:.4f})")
    if not flags["flip_drp"]:
        fails.append(f"g4:{prefix}_mag_flip_drp({drp_flip:.4f})")
    if not flags["flip_gt_drop_drp"]:
        fails.append(f"g4:{prefix}_flip_not_gt_drop_drp({drp_flip:.4f}<={drp_drop:.4f})")
    if not flags["flip_trans_dom"]:
        fails.append(f"g4:{prefix}_mag_flip_trans_dom({drp_flip:.4f},{drz_flip:.4f})")

    metrics = {
        "drop_err_vfit": r_drop["late_err_vfit"],
        "flip_err_vfit": r_flip["late_err_vfit"],
        "drop_drp": drp_drop,
        "drop_drz": drz_drop,
        "flip_drp": drp_flip,
        "flip_drz": drz_flip,
    }
    return flags, fails, metrics


def evaluate_p273(p273: Any) -> tuple[bool, list[str], dict[str, bool], list[str], dict[str, float]]:
    """Return (integ_ok, integ_fails, phys_flags, phys_fails, metrics)."""
    integ_fails: list[str] = []
    phys_fails: list[str] = []
    if not isinstance(p273, dict):
        return False, ["p273:missing_or_not_dict"], {}, [], {}

    kk = p273.get("compatible_adjoint_kk")
    sym = p273.get("superspace_and_control")
    p282_s = p273.get("p282_slab_benchmark")
    p272_s = p273.get("p272_slab_benchmark")
    muts = p273.get("mutations")

    if not isinstance(sym, dict):
        integ_fails.append("p273:superspace_missing")
    elif sym.get("opposite_chirality_u1_sech2") != "5/8" or sym.get("opposite_chirality_v1_sech2") != "5/6":
        integ_fails.append("p273:sympy_5_8_vs_5_6_missing")

    if not isinstance(kk, dict):
        integ_fails.append("p273:compatible_adjoint_kk_missing")
    else:
        p_conv = kk.get("p_conv")
        fine = kk.get("fine")
        if not (is_finite_num(p_conv) and float(p_conv) >= 1.95):
            integ_fails.append(f"p273:p_conv({p_conv})")
        if not isinstance(fine, dict):
            integ_fails.append("p273:fine_missing")
        else:
            z_ev = fine.get("zero_mode_eval")
            split = fine.get("max_exact_adjoint_splitting")
            if not (is_finite_num(z_ev) and abs(float(z_ev)) < 1e-10):
                integ_fails.append(f"p273:zero_mode({z_ev})")
            if not (is_finite_num(split) and 0.0 <= float(split) < 1e-10):
                integ_fails.append(f"p273:adjoint_split({split})")

    for tag, blk, d_ref in (("p282", p282_s, P282_SLAB_D_OVER_W), ("p272", p272_s, P272_SLAB_D_OVER_W)):
        if not isinstance(blk, dict):
            integ_fails.append(f"p273:{tag}_missing")
            continue
        for k in ("d_over_w", "M_mess_w", "m_soft_over_Lambda", "dc_gaussian_tot", "dc_rational_tot"):
            if not is_finite_num(blk.get(k)):
                integ_fails.append(f"p273:{tag}_nonfinite:{k}")
        if is_finite_num(blk.get("d_over_w")) and abs(float(blk["d_over_w"]) - d_ref) > 1e-3:
            integ_fails.append(f"p273:{tag}_d_over_w_mismatch")
        if is_finite_num(blk.get("m_soft_over_Lambda")) and float(blk["m_soft_over_Lambda"]) < 0.0:
            integ_fails.append(f"p273:{tag}_negative_m_soft")

    req_muts = ("opposite_chirality_5_8_vs_5_6", "thin_slab_Md1", "non_bps_10pct_detune")
    if not isinstance(muts, dict):
        integ_fails.append("p273:mutations_missing")
    else:
        for mk in req_muts:
            if not is_finite_num(muts.get(mk)):
                integ_fails.append(f"p273:missing_mutation:{mk}")

    if integ_fails:
        return False, integ_fails, {}, [], {}

    phys_flags: dict[str, bool] = {}
    for tag, blk in (("p282", p282_s), ("p272", p272_s)):
        ms_ok = float(blk["m_soft_over_Lambda"]) < 1e-6
        dg_ok = abs(float(blk["dc_gaussian_tot"])) < 1e-15
        dr_ok = abs(float(blk["dc_rational_tot"])) < 1e-15
        phys_flags[f"{tag}_m_soft"] = ms_ok
        phys_flags[f"{tag}_dc_gauss"] = dg_ok
        phys_flags[f"{tag}_dc_rat"] = dr_ok
        if not ms_ok:
            phys_fails.append(f"p273:{tag}_m_soft>=1e-6")
        if not dg_ok:
            phys_fails.append(f"p273:{tag}_dc_gauss>=1e-15")
        if not dr_ok:
            phys_fails.append(f"p273:{tag}_dc_rat>=1e-15")

    for mk in req_muts:
        m_ok = abs(float(muts[mk])) > 1e-8
        phys_flags[f"mut_{mk}"] = m_ok
        if not m_ok:
            phys_fails.append(f"p273:mutation_failed_to_expose:{mk}")

    metrics = {
        "p282_m_soft": float(p282_s["m_soft_over_Lambda"]),
        "p282_dc_gauss": abs(float(p282_s["dc_gaussian_tot"])),
        "p282_dc_rat": abs(float(p282_s["dc_rational_tot"])),
        "p272_m_soft": float(p272_s["m_soft_over_Lambda"]),
        "p272_dc_gauss": abs(float(p272_s["dc_gaussian_tot"])),
        "p272_dc_rat": abs(float(p272_s["dc_rational_tot"])),
        "mut_opposite_chirality_5_8_vs_5_6": abs(float(muts["opposite_chirality_5_8_vs_5_6"])),
        "mut_thin_slab_Md1": abs(float(muts["thin_slab_Md1"])),
        "mut_non_bps_10pct_detune": abs(float(muts["non_bps_10pct_detune"])),
    }
    return True, [], phys_flags, phys_fails, metrics


# ---------------------------------------------------------------------------
# Exhaustive 4-Priority Evaluation Engine (Strict P1 -> P2 -> P3 -> P4)
# ---------------------------------------------------------------------------
def evaluate_m13_5(
    prim: Any,
    g6: Any,
    *,
    summary: Any = None,
    receipt_errors: list[str] | None = None,
    summary_load_error: str | None = None,
    summary_checked: bool = False,
) -> dict[str, Any]:
    """Exhaustive 4-priority evaluation of M13.5 (Held-Out v = 0.60, Row 21)."""
    reasons: dict[str, list[str]] = {
        "G1": [],
        "G2": [],
        "G3": [],
        "G4_integrity": [],
        "G4_physical": [],
        "G5_integrity": [],
        "G5_physical": [],
        "G6": [],
        "summary_mismatches": [],
    }
    scalars: dict[str, Any] = {}

    # 1. Primary payload check + unit tests (G1)
    if not isinstance(prim, dict):
        reasons["G1"].append("primary:missing_or_not_dict")
    else:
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
            if ut.get("eta_boost_bound_ok") is not True:
                reasons["G1"].append("unit_tests:eta_boost_bound")
            if not (is_finite_num(ut.get("belinfante_Pz_rel")) and 0.0 <= float(ut["belinfante_Pz_rel"]) < 1e-11):
                reasons["G1"].append("unit_tests:belinfante_Pz")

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
            r = analyze_single_boost_run(label, runs[label], spec)
            p_res[label] = r
            reasons["G1"].extend(r["integ_fails"])
            reasons["G6"].extend([f"replay_mismatch:{m}" for m in r["replay_mismatches"]])

    # 3. dt2 comparison (R2_v60_dt2 vs R2_v60 on [0, 4.0]) -> G1
    if (
        "R2_v60" in p_res and "R2_v60_dt2" in p_res
        and p_res["R2_v60"]["integ_ok"] and p_res["R2_v60_dt2"]["integ_ok"]
    ):
        a = p_res["R2_v60"]
        b = p_res["R2_v60_dt2"]
        dt_meta = prim.get("dt2_comparison") if isinstance(prim, dict) else None
        if not (
            b["max_ledger_rel_step"] <= a["max_ledger_rel_step"]
            or (a["max_ledger_rel_step"] < 1e-6 and b["max_ledger_rel_step"] < 1e-6)
        ):
            reasons["G1"].append("dt2:ledger_did_not_shrink")
        n_m = len(b["ratios_all"])
        max_da = max(abs(a["ratios_all"][i] - b["ratios_all"][i]) for i in range(n_m))
        max_dz = max(abs(a["z_unw"][i] - b["z_unw"][i]) for i in range(n_m))
        phi_diff = dt_meta.get("matched_phi_rel_diff") if isinstance(dt_meta, dict) else None
        if max_da >= 1e-3:
            reasons["G1"].append(f"dt2:aspect_diff({max_da:.2e})")
        if max_dz >= 1e-3:
            reasons["G1"].append(f"dt2:z_diff({max_dz:.2e})")
        if not (is_finite_num(phi_diff) and 0.0 <= float(phi_diff) < 1e-2):
            reasons["G1"].append(f"dt2:phi_diff({phi_diff})")
        scalars["dt2"] = {
            "max_aspect_diff": max_da,
            "max_z_diff": max_dz,
            "matched_phi_rel_diff": float(phi_diff) if is_finite_num(phi_diff) else None,
        }

    # 4. G4 initial-state identity check (Priority 1 if seed mismatch)
    if all(k in p_res and p_res[k]["integ_ok"] for k in ("R1_v60", "R1_v60_mag_drop", "R1_v60_mag_flip")):
        ref = p_res["R1_v60"]
        for ck in ("R1_v60_mag_drop", "R1_v60_mag_flip"):
            c = p_res[ck]
            if abs(c["H0"] - ref["H0"]) >= 1e-12 or abs(c["aspect0"] - ref["aspect0"]) >= 1e-12:
                reasons["G4_integrity"].append(f"g4_seed_mismatch:{ck}")

    # 5. G3 refinement (R1_v60 -> R2_v60) & box isolation (R1 -> R3 on v00, v60) -> Priority 1
    if all(k in p_res and p_res[k]["integ_ok"] for k in ("R1_v00", "R1_v60", "R2_v00", "R2_v60")):
        E0_r1 = p_res["R1_v00"]["mean_H"]
        E0_r2 = p_res["R2_v00"]["mean_H"]
        r1 = p_res["R1_v60"]
        r2 = p_res["R2_v60"]
        if not (r2["late_err_vinit"] <= r1["late_err_vinit"] or (r1["late_err_vinit"] < 1e-3 and r2["late_err_vinit"] < 1e-3)):
            reasons["G3"].append("g3_refinement_aspect:v60")
        dv1 = abs(r1["v_fit"] - r1["v_init"])
        dv2 = abs(r2["v_fit"] - r2["v_init"])
        if not (dv2 <= dv1 or (dv1 < 1e-3 and dv2 < 1e-3)):
            reasons["G3"].append("g3_refinement_vfit:v60")
        if not (r2["max_gauss_rel_step"] <= r1["max_gauss_rel_step"] or (r1["max_gauss_rel_step"] < 5e-3 and r2["max_gauss_rel_step"] < 5e-3)):
            reasons["G3"].append("g3_refinement_gauss:v60")
        e1 = abs(r1["mean_H"] - r1["gam_init"] * E0_r1) / (r1["gam_init"] * E0_r1)
        e2 = abs(r2["mean_H"] - r2["gam_init"] * E0_r2) / (r2["gam_init"] * E0_r2)
        if not (e2 <= e1 or (e1 < 5e-4 and e2 < 5e-4)):
            reasons["G3"].append("g3_refinement_energy:v60")

    if all(k in p_res and p_res[k]["integ_ok"] for k in ("R1_v00", "R1_v60", "R3_v00", "R3_v60")):
        E0_r1 = p_res["R1_v00"]["mean_H"]
        E0_r3 = p_res["R3_v00"]["mean_H"]
        for vtag in ("v00", "v60"):
            r1 = p_res[f"R1_{vtag}"]
            r3 = p_res[f"R3_{vtag}"]
            if abs(r3["late_aspect"] - r1["late_aspect"]) / r1["late_aspect"] >= 0.005:
                reasons["G3"].append(f"g3_box_aspect:{vtag}")
            if abs(r3["v_fit"] - r1["v_fit"]) >= 0.005:
                reasons["G3"].append(f"g3_box_vfit:{vtag}")
            if abs(r3["mean_Minv"] / E0_r3 - r1["mean_Minv"] / E0_r1) >= 0.002:
                reasons["G3"].append(f"g3_box_Minv:{vtag}")

    # 6. Sector B P273 evaluation (integrity -> G5_integrity P1; physical -> G5_physical P4)
    p273_iok, p273_ifails, p273_pflags, p273_pfails, p273_m = evaluate_p273(
        prim.get("p273") if isinstance(prim, dict) else None
    )
    reasons["G5_integrity"].extend(p273_ifails)
    reasons["G5_physical"].extend(p273_pfails)
    if p273_iok:
        scalars["p273"] = p273_m

    # 7. Primary physical predicates G2 (evaluated on BOTH R1 and R2!) & G4 (on R1)
    r1_g2_flags: dict[str, bool] = {}
    r1_g4_flags: dict[str, bool] = {}
    if all(k in p_res and p_res[k]["integ_ok"] for k in ("R1_v00", "R1_v60")):
        r1_g2_flags, r1_g2_fails, r1_g2_m = _eval_g2_rung("R1", p_res["R1_v00"], p_res["R1_v60"])
        reasons["G2"].extend(r1_g2_fails)
        scalars["R1"] = r1_g2_m
    if all(k in p_res and p_res[k]["integ_ok"] for k in ("R2_v00", "R2_v60")):
        _, r2_g2_fails, r2_g2_m = _eval_g2_rung("R2", p_res["R2_v00"], p_res["R2_v60"])
        reasons["G2"].extend(r2_g2_fails)
        scalars["R2"] = r2_g2_m
    if all(k in p_res and p_res[k]["integ_ok"] for k in ("R1_v60", "R1_v60_mag_drop", "R1_v60_mag_flip")):
        r1_g4_flags, r1_g4_fails, r1_g4_m = _eval_g4_pinch(
            "R1", p_res["R1_v60"], p_res["R1_v60_mag_drop"], p_res["R1_v60_mag_flip"]
        )
        reasons["G4_physical"].extend(r1_g4_fails)
        scalars["G4_R1"] = r1_g4_m

    # 8. Independent G6 audit + receipt errors (Priority 2; ALWAYS evaluated after P1 precedence)
    if receipt_errors:
        reasons["G6"].extend(receipt_errors)

    if not isinstance(g6, dict):
        reasons["G6"].append("g6:missing_or_not_dict")
    else:
        e2c = g6.get("equation_to_code_audit")
        if (
            g6.get("equation_to_code_fidelity") is not True
            or not isinstance(e2c, dict)
            or e2c.get("equation_to_code_fidelity") is not True
            or e2c.get("issues") != []
        ):
            reasons["G6"].append("g6:equation_to_code_fidelity_failed")
        else:
            # Verify programmatic numeric bounds of equation_to_code_audit (never trust bare boolean!)
            e2c_bounds = (
                ("cheb_bvp_max_res", 1e-11),
                ("cholesky_vs_kkt_err", 1e-12),
                ("iim_time_reversibility_err", 1e-9),
                ("iim_step_pre_norm", 1e-7),
                ("iim_step_pre_tang", 1e-7),
                ("cuda_d6_vs_py_err", 1e-13),
            )
            for ek, elim in e2c_bounds:
                ev = e2c.get(ek)
                if not (is_finite_num(ev) and 0.0 <= float(ev) < elim):
                    reasons["G6"].append(f"g6:e2c_numeric_bound:{ek}({ev})")

        g6_runs = g6.get("runs")
        if not isinstance(g6_runs, dict) or set(g6_runs.keys()) != set(EXPECTED_G6_ARMS.keys()):
            reasons["G6"].append("g6:arm_set_mismatch")
        else:
            g6_res: dict[str, dict[str, Any]] = {}
            for label, spec in EXPECTED_G6_ARMS.items():
                r = analyze_single_boost_run(label, g6_runs[label], spec)
                g6_res[label] = r
                if not r["integ_ok"]:
                    reasons["G6"].extend([f"g6_native:{m}" for m in r["integ_fails"]])
                reasons["G6"].extend([f"g6_replay_mismatch:{m}" for m in r["replay_mismatches"]])

            if all(r["integ_ok"] for r in g6_res.values()):
                # G6 seed identity across G6_R1_v60, mag_drop, mag_flip
                g6_ref = g6_res["G6_R1_v60"]
                for ck in ("G6_R1_v60_mag_drop", "G6_R1_v60_mag_flip"):
                    c = g6_res[ck]
                    if abs(c["H0"] - g6_ref["H0"]) >= 1e-12 or abs(c["aspect0"] - g6_ref["aspect0"]) >= 1e-12:
                        reasons["G6"].append(f"g6_seed_mismatch:{ck}")

                g6_g2_flags, _, g6_g2_m = _eval_g2_rung("G6", g6_res["G6_R1_v00"], g6_res["G6_R1_v60"])
                g6_g4_flags, _, g6_g4_m = _eval_g4_pinch(
                    "G6", g6_res["G6_R1_v60"], g6_res["G6_R1_v60_mag_drop"], g6_res["G6_R1_v60_mag_flip"]
                )
                scalars["G6_R1"] = g6_g2_m
                scalars["G6_G4"] = g6_g4_m

                if all(k in p_res and p_res[k]["integ_ok"] for k in ("R1_v00", "R1_v60", "R1_v60_mag_drop", "R1_v60_mag_flip")):
                    E0_r1 = p_res["R1_v00"]["mean_H"]
                    E0_g6 = g6_res["G6_R1_v00"]["mean_H"]
                    for short in ("R1_v00", "R1_v60", "R1_v60_mag_drop", "R1_v60_mag_flip"):
                        pr = p_res[short]
                        gr = g6_res[f"G6_{short}"]
                        if abs(gr["late_aspect"] - pr["late_aspect"]) / pr["late_aspect"] > 0.005:
                            reasons["G6"].append(f"g6_quant_aspect:{short}")
                        if abs(gr["v_fit"] - pr["v_fit"]) > 0.005:
                            reasons["G6"].append(f"g6_quant_vfit:{short}")
                        if abs(gr["mean_Minv"] / E0_g6 - pr["mean_Minv"] / E0_r1) > 0.002:
                            reasons["G6"].append(f"g6_quant_Minv:{short}")

                    # Quantitative magnetic-pinch agreement
                    for tag in ("drop", "flip"):
                        if abs(g6_g4_m[f"{tag}_drp"] - scalars["G4_R1"][f"{tag}_drp"]) > 0.005:
                            reasons["G6"].append(f"g6_quant_pinch_drp:mag_{tag}")
                        if abs(g6_g4_m[f"{tag}_drz"] - scalars["G4_R1"][f"{tag}_drz"]) > 0.005:
                            reasons["G6"].append(f"g6_quant_pinch_drz:mag_{tag}")

                    # FULL same-side parity on EVERY shared G2 physical limit
                    for fk, r1_val in r1_g2_flags.items():
                        if g6_g2_flags.get(fk) != r1_val:
                            reasons["G6"].append(f"g6_straddle_g2:{fk}")

                    # FULL same-side parity on EVERY shared G4 physical limit
                    for fk, r1_val in r1_g4_flags.items():
                        if g6_g4_flags.get(fk) != r1_val:
                            reasons["G6"].append(f"g6_straddle_g4:{fk}")

        # G6 Sector B P273 audit (integrity + 1% quantitative + FULL per-clause same-side parity)
        g6_piok, g6_pifails, g6_ppflags, _, g6_pm = evaluate_p273(g6.get("p273_audit"))
        if not g6_piok:
            reasons["G6"].extend([f"g6_p273:{m}" for m in g6_pifails])
        elif p273_iok:
            for mk in (
                "p282_dc_gauss", "p282_dc_rat", "p272_dc_gauss", "p272_dc_rat",
                "mut_opposite_chirality_5_8_vs_5_6", "mut_thin_slab_Md1", "mut_non_bps_10pct_detune",
            ):
                pv, gv = p273_m[mk], g6_pm[mk]
                if abs(gv - pv) / max(pv, 1e-30) > 0.01:
                    reasons["G6"].append(f"g6_p273_quant:{mk}")
            for fk, p_val in p273_pflags.items():
                if g6_ppflags.get(fk) != p_val:
                    reasons["G6"].append(f"g6_straddle_g5:{fk}")

    # 9. Compute base gates & verdict (BEFORE summary self-verification so valid summary matches)
    def _build_result(cur_reasons: dict[str, list[str]]) -> dict[str, Any]:
        p1_ok = not (cur_reasons["G1"] or cur_reasons["G3"] or cur_reasons["G4_integrity"] or cur_reasons["G5_integrity"])
        p2_ok = not (cur_reasons["G6"] or cur_reasons["summary_mismatches"])
        g2_ok = not cur_reasons["G2"]
        g4_ok = not (cur_reasons["G4_integrity"] or cur_reasons["G4_physical"])
        g5_ok = not (cur_reasons["G5_integrity"] or cur_reasons["G5_physical"])

        if not p1_ok:
            priority, verdict = 1, VERDICT_P1
        elif not p2_ok:
            priority, verdict = 2, VERDICT_P2
        elif g2_ok and g4_ok and g5_ok:
            priority, verdict = 3, VERDICT_P3
        else:
            priority, verdict = 4, VERDICT_P4

        gates = {
            "G1": len(cur_reasons["G1"]) == 0,
            "G2": p1_ok and g2_ok,
            "G3": len(cur_reasons["G3"]) == 0,
            "G4": g4_ok,
            "G5": g5_ok,
            "G6": p2_ok,
        }
        return {
            "schema_version": SCHEMA_VERSION,
            "verdict": verdict,
            "priority": priority,
            "gates": gates,
            "reasons": cur_reasons,
            "scalars": scalars,
        }

    base_res = _build_result(copy.deepcopy(reasons))

    # 10. Optional / CLI-enforced summary verification (Priority 2 on mismatch; NEVER masks P1!)
    if summary_checked:
        if summary_load_error is not None:
            reasons["summary_mismatches"].append(summary_load_error)
        else:
            reasons["summary_mismatches"].extend(verify_summary_payload(summary, base_res))
        return _build_result(reasons)

    return base_res


# ---------------------------------------------------------------------------
# Synthetic Clean Bundle Builder & 40 Targeted Single-Fault Mutation Fixtures
# ---------------------------------------------------------------------------
def _make_synth_boost_run(
    N: int,
    L: float,
    T: float,
    v_init: float,
    mag_sign: float,
    v_eff: float | None = None,
    aspect_scale: float = 1.0,
    rperp_scale: float = 1.0,
    rz_scale: float = 1.0,
    E0: float = M0_REF,
    E_scale: float = 1.0,
    Pz_scale: float | None = None,
    ledg_step: float = 2e-7,
    pz_step: float | None = None,
    gauss_step: float = 2e-3,
    eta_step: float | None = None,
) -> dict[str, Any]:
    v_use = v_init if v_eff is None else v_eff
    gam = 1.0 / math.sqrt(1.0 - v_init * v_init)
    inv_gam = 1.0 / gam
    n_pts = int(round(T / DT_REC)) + 1
    r0_1d = R0_REF / math.sqrt(3.0)
    H_val = gam * E0 * E_scale
    Pz_val = gam * v_init * E0 * (E_scale if Pz_scale is None else Pz_scale)
    pz_s = ledg_step if pz_step is None else pz_step
    eta_val = min(0.32, v_init * v_init * 0.72 + 0.002) if eta_step is None else eta_step

    series = []
    for i in range(n_pts):
        t = round(i * DT_REC, 8)
        z_unw = v_use * t
        z_per = ((z_unw + 0.5 * L) % L) - 0.5 * L
        # Apply dynamic distortion smoothly for t > 0 so t=0 stays exact across mag controls
        s_dyn = 0.0 if i == 0 else 1.0
        rp = r0_1d * (1.0 + s_dyn * (rperp_scale - 1.0))
        rz = r0_1d * inv_gam * (1.0 + s_dyn * (aspect_scale * rz_scale - 1.0))
        ratio = (2.0 * rz) / (rp + rp)
        H_t = H_val * (1.0 + 0.5 * ledg_step * math.sin(t))
        Pz_t = Pz_val * (1.0 + 0.2 * pz_s * math.cos(t))
        series.append({
            "t": t,
            "H_tot": H_t,
            "Pz": Pz_t,
            "B_tot": 0.9998,
            "B_plus": 0.9999,
            "B_minus": -0.0001,
            "deg": [1, 1, 1],
            "deg_ambiguous_count": 0,
            "z_cm_per": z_per,
            "rx": rp,
            "ry": rp,
            "rz": rz,
            "rz_over_rperp": ratio,
            "f_core_com": 0.975,
            "gauss_rel_global": gauss_step * (0.8 + 0.2 * (i / max(n_pts - 1, 1))),
            "eta_max": eta_val * 0.98,
            "pre_norm_max": 1e-7,
            "pre_tang_max": 1e-7,
        })

    z_unw_arr = [series[0]["z_cm_per"]]
    for idx in range(1, len(series)):
        dz = series[idx]["z_cm_per"] - series[idx - 1]["z_cm_per"]
        while dz > 0.5 * L:
            dz -= L
        while dz <= -0.5 * L:
            dz += L
        z_unw_arr.append(z_unw_arr[-1] + dz)
    ts_arr = np.array([row["t"] for row in series], dtype=np.float64)
    vf_rec = float(np.polyfit(ts_arr, np.array(z_unw_arr, dtype=np.float64), 1)[0])
    la_rec = float(np.mean([row["rz_over_rperp"] for row in series if row["t"] >= 0.5 * T - 1e-9]))
    mH_rec = float(np.mean([row["H_tot"] for row in series]))
    mPz_rec = float(np.mean([row["Pz"] for row in series]))

    return {
        "summary": {
            "complete": True,
            "nonfinite_at": None,
            "N": N,
            "L": L,
            "T": T,
            "v_init": v_init,
            "mag_sign": mag_sign,
            "H0": series[0]["H_tot"],
            "B0": series[0]["B_tot"],
            "v_fit": vf_rec,
            "late_aspect": la_rec,
            "mean_H": mH_rec,
            "mean_Pz": mPz_rec,
            "max_ledger_rel_step": ledg_step,
        },
        "step_extrema": {
            "max_eta_step": eta_val,
            "max_pre_norm_step": 2e-7,
            "max_pre_tang_step": 2e-7,
            "max_ledger_rel_step": ledg_step,
            "max_Pz_rel_step": pz_s,
            "max_gauss_rel_step": gauss_step,
        },
        "series": series,
    }


def make_clean_m13_5_fixture() -> tuple[dict[str, Any], dict[str, Any]]:
    runs = {
        "R1_v00": _make_synth_boost_run(100, 4.0, 8.0, 0.00, 1.0, E0=14.54, ledg_step=3e-6, gauss_step=2e-3),
        "R1_v60": _make_synth_boost_run(100, 4.0, 8.0, 0.60, 1.0, v_eff=0.5980, aspect_scale=1.0010, E0=14.54, E_scale=1.0010, ledg_step=1.0e-5, gauss_step=4.0e-3),
        "R1_v60_mag_drop": _make_synth_boost_run(100, 4.0, 8.0, 0.60, 0.0, v_eff=0.5850, rperp_scale=1.080, rz_scale=1.020, E0=14.54, E_scale=1.0010, ledg_step=1.2e-5, gauss_step=4.2e-3),
        "R1_v60_mag_flip": _make_synth_boost_run(100, 4.0, 8.0, 0.60, -1.0, v_eff=0.5580, rperp_scale=1.135, rz_scale=1.045, E0=14.54, E_scale=1.0010, ledg_step=2.0e-5, gauss_step=4.5e-3),
        "R2_v00": _make_synth_boost_run(120, 4.0, 8.0, 0.00, 1.0, E0=14.55, ledg_step=5e-7, gauss_step=5e-4),
        "R2_v60": _make_synth_boost_run(120, 4.0, 8.0, 0.60, 1.0, v_eff=0.5990, aspect_scale=1.0005, E0=14.55, E_scale=1.0004, ledg_step=1.5e-6, gauss_step=2.0e-3),
        "R3_v00": _make_synth_boost_run(120, 4.8, 8.0, 0.00, 1.0, E0=14.541, ledg_step=3e-6, gauss_step=2e-3),
        "R3_v60": _make_synth_boost_run(120, 4.8, 8.0, 0.60, 1.0, v_eff=0.5981, aspect_scale=1.0009, E0=14.541, E_scale=1.0009, ledg_step=1.0e-5, gauss_step=4.0e-3),
        "R2_v60_dt2": _make_synth_boost_run(120, 4.0, 4.0, 0.60, 1.0, v_eff=0.5990, aspect_scale=1.0005, E0=14.55, E_scale=1.0004, ledg_step=4.0e-8, gauss_step=2.0e-3),
    }

    p273 = {
        "superspace_and_control": {
            "opposite_chirality_u1_sech2": "5/8",
            "opposite_chirality_v1_sech2": "5/6",
        },
        "compatible_adjoint_kk": {
            "p_conv": 2.0056,
            "fine": {
                "zero_mode_eval": -1.45e-13,
                "max_exact_adjoint_splitting": 2.09e-13,
            },
        },
        "p282_slab_benchmark": {
            "d_over_w": P282_SLAB_D_OVER_W,
            "M_mess_w": 2.8,
            "m_soft_over_Lambda": math.exp(-2.8 * P282_SLAB_D_OVER_W),
            "dc_gaussian_tot": 5.6647e-18,
            "dc_rational_tot": 5.5239e-18,
        },
        "p272_slab_benchmark": {
            "d_over_w": P272_SLAB_D_OVER_W,
            "M_mess_w": 2.8,
            "m_soft_over_Lambda": math.exp(-2.8 * P272_SLAB_D_OVER_W),
            "dc_gaussian_tot": 1.2323e-17,
            "dc_rational_tot": 1.2017e-17,
        },
        "mutations": {
            "opposite_chirality_5_8_vs_5_6": 2.2744e-7,
            "thin_slab_Md1": 2.6788e-7,
            "non_bps_10pct_detune": 4.7545e-8,
        },
    }

    prim = {
        "schema_version": SCHEMA_VERSION,
        "task": "M13.5",
        "mode": "registered_v60",
        "unit_tests": {
            "passed": True,
            "semidiscrete_dH_dt_rel": 7.4e-18,
            "mag_variation_order": 3.93,
            "mag_drop_mut_err": 1.0000,
            "mag_flip_mut_err": 1.9999,
            "eta_boost_bound_ok": True,
            "belinfante_Pz_rel": 0.0,
        },
        "dt2_comparison": {"t_matched": 4.0, "matched_phi_rel_diff": 2.5e-5},
        "p273": copy.deepcopy(p273),
        "runs": runs,
    }

    g6 = {
        "schema_version": SCHEMA_VERSION,
        "task": "M13.5",
        "mode": "registered_v60",
        "equation_to_code_fidelity": True,
        "equation_to_code_audit": {
            "equation_to_code_fidelity": True,
            "issues": [],
            "cheb_bvp_max_res": 7.0e-12,
            "cholesky_vs_kkt_err": 4.7e-16,
            "iim_time_reversibility_err": 1.8e-12,
            "iim_step_pre_norm": 7.9e-14,
            "iim_step_pre_tang": 4.3e-12,
            "cuda_d6_vs_py_err": 8.0e-14,
        },
        "p273_audit": copy.deepcopy(p273),
        "runs": {
            "G6_R1_v00": copy.deepcopy(runs["R1_v00"]),
            "G6_R1_v60": copy.deepcopy(runs["R1_v60"]),
            "G6_R1_v60_mag_drop": copy.deepcopy(runs["R1_v60_mag_drop"]),
            "G6_R1_v60_mag_flip": copy.deepcopy(runs["R1_v60_mag_flip"]),
        },
    }
    return prim, g6


def _nonempty_reason_keys(res: dict[str, Any]) -> list[str]:
    return [k for k, v in res["reasons"].items() if v]


def _make_receipt(prim_bytes: bytes, g6_bytes: bytes, commit: str = "a" * 40) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "commit": commit,
        "files": {
            "m13_5_primary.json": {
                "sha256": hashlib.sha256(prim_bytes).hexdigest(),
                "bytes": len(prim_bytes),
            },
            "m13_5_g6.json": {
                "sha256": hashlib.sha256(g6_bytes).hexdigest(),
                "bytes": len(g6_bytes),
            },
        },
    }


def run_fixtures() -> int:
    """Run 40 targeted single-fault mutation fixtures (not claiming exhaustive branch coverage)."""
    passed = 0
    total = 0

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
            raise AssertionError(f"Fixture {name} FAILED: got priority={res['priority']} verdict={res['verdict']} reasons={res['reasons']}")
        passed += 1
        brief = {k: v[:1] for k, v in res["reasons"].items() if v}
        print(f"[PASS] {name:46s} -> P{res['priority']} {res['verdict']} {brief}")

    # 1. Clean baseline P3 + full CLI .json.gz receipt & summary round-trip
    p, g = make_clean_m13_5_fixture()
    res_clean = evaluate_m13_5(p, g)
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        pb = strict_json_dumps(p).encode("utf-8")
        gb = strict_json_dumps(g).encode("utf-8")
        with gzip.open(tdp / "m13_5_primary.json.gz", "wb") as fh:
            fh.write(pb)
        with gzip.open(tdp / "m13_5_g6.json.gz", "wb") as fh:
            fh.write(gb)
        rcpt_p = tdp / "receipt.json"
        rcpt_p.write_text(strict_json_dumps(_make_receipt(pb, gb)), encoding="utf-8")
        sum_p = tdp / "summary.json"
        buf_w = io.StringIO()
        with redirect_stdout(buf_w):
            rc_w = main(["--data-dir", str(tdp), "--receipt-json", str(rcpt_p), "--write-summary", str(sum_p), "--json"])
        buf_v = io.StringIO()
        with redirect_stdout(buf_v):
            rc_v = main(["--data-dir", str(tdp), "--receipt-json", str(rcpt_p), "--summary-json", str(sum_p), "--json"])
        res_cli = strict_json_loads(buf_v.getvalue())
    _assert_fixture(
        "01_clean_baseline_and_gz_cli_roundtrip_p3",
        res_cli, 3, VERDICT_P3,
        lambda r: rc_w == 0 and rc_v == 0 and res_clean["priority"] == 3 and all(r["gates"].values()) and not _nonempty_reason_keys(r),
    )

    # 2. Exact hyperbolicity boundary max_eta_step == 0.999 stays P3
    p, g = make_clean_m13_5_fixture()
    p["runs"]["R2_v60"]["step_extrema"]["max_eta_step"] = 0.999
    _assert_fixture("02_exact_eta_boundary_0999_p3", evaluate_m13_5(p, g), 3, VERDICT_P3)

    # 3. Per-step eta > 0.999 (snapshot stays < 0.35) -> P1 G1 alone
    p, g = make_clean_m13_5_fixture()
    p["runs"]["R2_v60"]["step_extrema"]["max_eta_step"] = 0.9995
    _assert_fixture(
        "03_per_step_eta_crossing_p1", evaluate_m13_5(p, g), 1, VERDICT_P1,
        lambda r: _nonempty_reason_keys(r) == ["G1"] and any("eta_exceeds_0.999" in s for s in r["reasons"]["G1"]),
    )

    # 4. Negative step extremum -> P1 G1
    p, g = make_clean_m13_5_fixture()
    p["runs"]["R2_v60"]["step_extrema"]["max_gauss_rel_step"] = -1e-4
    _assert_fixture(
        "04_negative_step_extrema_p1", evaluate_m13_5(p, g), 1, VERDICT_P1,
        lambda r: any("negative_ext:max_gauss_rel_step" in s for s in r["reasons"]["G1"]),
    )

    # 5. Tight R2 ledger bound fail (>= 1e-4) -> P1 G1
    p, g = make_clean_m13_5_fixture()
    p["runs"]["R2_v60"]["step_extrema"]["max_ledger_rel_step"] = 2.0e-4
    p["runs"]["R2_v60"]["summary"]["max_ledger_rel_step"] = 2.0e-4
    _assert_fixture(
        "05_ledger_exceeds_r2_limit_p1", evaluate_m13_5(p, g), 1, VERDICT_P1,
        lambda r: _nonempty_reason_keys(r) == ["G1"] and any("ledger(" in s for s in r["reasons"]["G1"]),
    )

    # 6. Tight R2 Gauss bound fail (>= 0.02) -> P1 G1
    p, g = make_clean_m13_5_fixture()
    p["runs"]["R2_v60"]["step_extrema"]["max_gauss_rel_step"] = 0.025
    _assert_fixture(
        "06_gauss_exceeds_r2_limit_p1", evaluate_m13_5(p, g), 1, VERDICT_P1,
        lambda r: any("R2_v60:gauss(" in s for s in r["reasons"]["G1"]),
    )

    # 7. Tight R2 Pz drift fail (>= 1e-3) -> P1 G1
    p, g = make_clean_m13_5_fixture()
    p["runs"]["R2_v60"]["step_extrema"]["max_Pz_rel_step"] = 2.0e-3
    _assert_fixture(
        "07_pz_drift_exceeds_r2_limit_p1", evaluate_m13_5(p, g), 1, VERDICT_P1,
        lambda r: _nonempty_reason_keys(r) == ["G1"] and any("Pz_drift(" in s for s in r["reasons"]["G1"]),
    )

    # 8. Comoving core retention f_core_com < 0.85 -> P1 G1
    p, g = make_clean_m13_5_fixture()
    p["runs"]["R2_v60"]["series"][20]["f_core_com"] = 0.80
    _assert_fixture(
        "08_f_core_com_below_085_p1", evaluate_m13_5(p, g), 1, VERDICT_P1,
        lambda r: _nonempty_reason_keys(r) == ["G1"] and any("f_core_com(" in s for s in r["reasons"]["G1"]),
    )

    # 9. Topological degree deg != [1,1,1] -> P1 G1
    p, g = make_clean_m13_5_fixture()
    p["runs"]["R2_v60"]["series"][12]["deg"] = [1, 0, 1]
    _assert_fixture(
        "09_deg_not_111_p1", evaluate_m13_5(p, g), 1, VERDICT_P1,
        lambda r: _nonempty_reason_keys(r) == ["G1"] and any("deg_not_111" in s for s in r["reasons"]["G1"]),
    )

    # 10. Ambiguous tetrahedron count > 0 -> P1 G1
    p, g = make_clean_m13_5_fixture()
    p["runs"]["R2_v60"]["series"][10]["deg_ambiguous_count"] = 1
    _assert_fixture(
        "10_deg_ambiguous_nonzero_p1", evaluate_m13_5(p, g), 1, VERDICT_P1,
        lambda r: _nonempty_reason_keys(r) == ["G1"] and any("deg_ambiguous" in s for s in r["reasons"]["G1"]),
    )

    # 11. Missing timestamp -> P1 G1
    p, g = make_clean_m13_5_fixture()
    p["runs"]["R2_v60"]["series"].pop(15)
    _assert_fixture(
        "11_missing_timestamp_p1", evaluate_m13_5(p, g), 1, VERDICT_P1,
        lambda r: any("timestamps" in s for s in r["reasons"]["G1"]),
    )

    # 12. Swapped mag_sign attribution -> P1 G1
    p, g = make_clean_m13_5_fixture()
    p["runs"]["R1_v60_mag_drop"]["summary"]["mag_sign"] = -1.0
    _assert_fixture(
        "12_mag_sign_swap_attribution_p1", evaluate_m13_5(p, g), 1, VERDICT_P1,
        lambda r: any("mag_sign_mismatch" in s for s in r["reasons"]["G1"]),
    )

    # 13. Pre-execution unit test F_B order < 3.5 -> P1 G1
    p, g = make_clean_m13_5_fixture()
    p["unit_tests"]["mag_variation_order"] = 3.1
    _assert_fixture(
        "13_unit_test_mag_order_fail_p1", evaluate_m13_5(p, g), 1, VERDICT_P1,
        lambda r: _nonempty_reason_keys(r) == ["G1"] and r["reasons"]["G1"] == ["unit_tests:mag_order"],
    )

    # 14. dt2 ledger fails to shrink -> P1 G1
    p, g = make_clean_m13_5_fixture()
    p["runs"]["R2_v60_dt2"]["step_extrema"]["max_ledger_rel_step"] = 5.0e-6
    p["runs"]["R2_v60_dt2"]["summary"]["max_ledger_rel_step"] = 5.0e-6
    _assert_fixture(
        "14_dt2_ledger_no_shrink_p1", evaluate_m13_5(p, g), 1, VERDICT_P1,
        lambda r: _nonempty_reason_keys(r) == ["G1"] and any("dt2:ledger" in s for s in r["reasons"]["G1"]),
    )

    # 15. dt2 matched-time aspect mismatch >= 1e-3 -> P1 G1
    p, g = make_clean_m13_5_fixture()
    p["runs"]["R2_v60_dt2"] = _make_synth_boost_run(
        120, 4.0, 4.0, 0.60, 1.0, v_eff=0.5990, aspect_scale=1.0030, E0=14.55, E_scale=1.0004, ledg_step=4.0e-8, gauss_step=2.0e-3
    )
    _assert_fixture(
        "15_dt2_aspect_mismatch_p1", evaluate_m13_5(p, g), 1, VERDICT_P1,
        lambda r: _nonempty_reason_keys(r) == ["G1"] and any("dt2:aspect_diff" in s for s in r["reasons"]["G1"]),
    )

    # 16. R1 -> R2 refinement fails (R2 aspect error > R1; dt2 synced) -> P1 G3 alone
    p, g = make_clean_m13_5_fixture()
    p["runs"]["R2_v60"] = _make_synth_boost_run(
        120, 4.0, 8.0, 0.60, 1.0, v_eff=0.5990, aspect_scale=1.0030, E0=14.55, E_scale=1.0004, ledg_step=1.5e-6, gauss_step=2.0e-3
    )
    p["runs"]["R2_v60_dt2"] = _make_synth_boost_run(
        120, 4.0, 4.0, 0.60, 1.0, v_eff=0.5990, aspect_scale=1.0030, E0=14.55, E_scale=1.0004, ledg_step=4.0e-8, gauss_step=2.0e-3
    )
    _assert_fixture(
        "16_r1_r2_refinement_aspect_fail_p1", evaluate_m13_5(p, g), 1, VERDICT_P1,
        lambda r: _nonempty_reason_keys(r) == ["G3"] and r["reasons"]["G3"] == ["g3_refinement_aspect:v60"],
    )

    # 17. R1 -> R3 box-size shift >= 0.5% -> P1 G3 alone
    p, g = make_clean_m13_5_fixture()
    p["runs"]["R3_v60"] = _make_synth_boost_run(
        120, 4.8, 8.0, 0.60, 1.0, v_eff=0.5981, aspect_scale=1.0120, E0=14.541, E_scale=1.0009, ledg_step=1.0e-5, gauss_step=4.0e-3
    )
    _assert_fixture(
        "17_r1_r3_box_shift_fail_p1", evaluate_m13_5(p, g), 1, VERDICT_P1,
        lambda r: _nonempty_reason_keys(r) == ["G3"] and r["reasons"]["G3"] == ["g3_box_aspect:v60"],
    )

    # 18. G4 initial seed mismatch -> P1 G4_integrity alone
    p, g = make_clean_m13_5_fixture()
    p["runs"]["R1_v60_mag_drop"]["series"][0]["H_tot"] += 1e-9
    p["runs"]["R1_v60_mag_drop"]["summary"]["H0"] = p["runs"]["R1_v60_mag_drop"]["series"][0]["H_tot"]
    p["runs"]["R1_v60_mag_drop"]["summary"]["mean_H"] = float(np.mean([s["H_tot"] for s in p["runs"]["R1_v60_mag_drop"]["series"]]))
    _assert_fixture(
        "18_g4_seed_mismatch_p1", evaluate_m13_5(p, g), 1, VERDICT_P1,
        lambda r: _nonempty_reason_keys(r) == ["G4_integrity"] and any("g4_seed_mismatch" in s for s in r["reasons"]["G4_integrity"]),
    )

    # 19. P273 adjoint KK convergence order < 1.95 -> P1 G5_integrity alone
    p, g = make_clean_m13_5_fixture()
    p["p273"]["compatible_adjoint_kk"]["p_conv"] = 1.80
    _assert_fixture(
        "19_p273_adjoint_conv_fail_p1", evaluate_m13_5(p, g), 1, VERDICT_P1,
        lambda r: _nonempty_reason_keys(r) == ["G5_integrity"] and any("p273:p_conv" in s for s in r["reasons"]["G5_integrity"]),
    )

    # 20. Clean P4: G2 Lorentz contraction miss (>= 1.0%) on R1 & R2 (G3 & G6 clean)
    p, g = make_clean_m13_5_fixture()
    p["runs"]["R1_v60"] = _make_synth_boost_run(100, 4.0, 8.0, 0.60, 1.0, v_eff=0.5980, aspect_scale=1.014, E0=14.54, E_scale=1.0010, ledg_step=1.0e-5, gauss_step=4.0e-3)
    p["runs"]["R3_v60"] = _make_synth_boost_run(120, 4.8, 8.0, 0.60, 1.0, v_eff=0.5981, aspect_scale=1.014, E0=14.541, E_scale=1.0009, ledg_step=1.0e-5, gauss_step=4.0e-3)
    p["runs"]["R2_v60"] = _make_synth_boost_run(120, 4.0, 8.0, 0.60, 1.0, v_eff=0.5990, aspect_scale=1.012, E0=14.55, E_scale=1.0004, ledg_step=1.5e-6, gauss_step=2.0e-3)
    p["runs"]["R2_v60_dt2"] = _make_synth_boost_run(120, 4.0, 4.0, 0.60, 1.0, v_eff=0.5990, aspect_scale=1.012, E0=14.55, E_scale=1.0004, ledg_step=4.0e-8, gauss_step=2.0e-3)
    g["runs"]["G6_R1_v60"] = copy.deepcopy(p["runs"]["R1_v60"])
    # Sync G4 phys error limit by keeping drop/flip distinct while R1_v60 misses G2 contraction
    _assert_fixture(
        "20_g2_contraction_miss_p4", evaluate_m13_5(p, g), 4, VERDICT_P4,
        lambda r: any("g2:R2_late_err_vinit" in s for s in r["reasons"]["G2"]) and r["gates"]["G1"] and r["gates"]["G3"] and r["gates"]["G6"],
    )

    # 21. Clean P4: G2 relativistic E(v) dispersion miss (>= 0.5%) on R1 & R2 (G3 & G6 clean)
    p, g = make_clean_m13_5_fixture()
    p["runs"]["R1_v60"] = _make_synth_boost_run(100, 4.0, 8.0, 0.60, 1.0, v_eff=0.5980, aspect_scale=1.0010, E0=14.54, E_scale=1.010, ledg_step=1.0e-5, gauss_step=4.0e-3)
    p["runs"]["R3_v60"] = _make_synth_boost_run(120, 4.8, 8.0, 0.60, 1.0, v_eff=0.5981, aspect_scale=1.0009, E0=14.541, E_scale=1.010, ledg_step=1.0e-5, gauss_step=4.0e-3)
    p["runs"]["R2_v60"] = _make_synth_boost_run(120, 4.0, 8.0, 0.60, 1.0, v_eff=0.5990, aspect_scale=1.0005, E0=14.55, E_scale=1.008, ledg_step=1.5e-6, gauss_step=2.0e-3)
    p["runs"]["R2_v60_dt2"] = _make_synth_boost_run(120, 4.0, 4.0, 0.60, 1.0, v_eff=0.5990, aspect_scale=1.0005, E0=14.55, E_scale=1.008, ledg_step=4.0e-8, gauss_step=2.0e-3)
    p["runs"]["R1_v60_mag_drop"] = _make_synth_boost_run(100, 4.0, 8.0, 0.60, 0.0, v_eff=0.5850, rperp_scale=1.080, rz_scale=1.020, E0=14.54, E_scale=1.010, ledg_step=1.2e-5, gauss_step=4.2e-3)
    p["runs"]["R1_v60_mag_flip"] = _make_synth_boost_run(100, 4.0, 8.0, 0.60, -1.0, v_eff=0.5580, rperp_scale=1.135, rz_scale=1.045, E0=14.54, E_scale=1.010, ledg_step=2.0e-5, gauss_step=4.5e-3)
    g["runs"]["G6_R1_v60"] = copy.deepcopy(p["runs"]["R1_v60"])
    g["runs"]["G6_R1_v60_mag_drop"] = copy.deepcopy(p["runs"]["R1_v60_mag_drop"])
    g["runs"]["G6_R1_v60_mag_flip"] = copy.deepcopy(p["runs"]["R1_v60_mag_flip"])
    _assert_fixture(
        "21_g2_dispersion_E_miss_p4", evaluate_m13_5(p, g), 4, VERDICT_P4,
        lambda r: _nonempty_reason_keys(r) == ["G2"] and any("g2:R2_E_disp" in s for s in r["reasons"]["G2"]),
    )

    # 22. Clean P4: G2 invariant mass M_inv miss (>= 0.5%) via Pz deficit while E stays on-shell
    p, g = make_clean_m13_5_fixture()
    p["runs"]["R1_v60"] = _make_synth_boost_run(100, 4.0, 8.0, 0.60, 1.0, v_eff=0.5980, aspect_scale=1.0010, E0=14.54, E_scale=1.0010, Pz_scale=0.985, ledg_step=1.0e-5, gauss_step=4.0e-3)
    p["runs"]["R3_v60"] = _make_synth_boost_run(120, 4.8, 8.0, 0.60, 1.0, v_eff=0.5981, aspect_scale=1.0009, E0=14.541, E_scale=1.0009, Pz_scale=0.985, ledg_step=1.0e-5, gauss_step=4.0e-3)
    p["runs"]["R2_v60"] = _make_synth_boost_run(120, 4.0, 8.0, 0.60, 1.0, v_eff=0.5990, aspect_scale=1.0005, E0=14.55, E_scale=1.0004, Pz_scale=0.985, ledg_step=1.5e-6, gauss_step=2.0e-3)
    p["runs"]["R2_v60_dt2"] = _make_synth_boost_run(120, 4.0, 4.0, 0.60, 1.0, v_eff=0.5990, aspect_scale=1.0005, E0=14.55, E_scale=1.0004, Pz_scale=0.985, ledg_step=4.0e-8, gauss_step=2.0e-3)
    g["runs"]["G6_R1_v60"] = copy.deepcopy(p["runs"]["R1_v60"])
    _assert_fixture(
        "22_g2_Minv_miss_p4", evaluate_m13_5(p, g), 4, VERDICT_P4,
        lambda r: _nonempty_reason_keys(r) == ["G2"] and any("g2:R2_Minv_mean" in s for s in r["reasons"]["G2"]),
    )

    # 23. Clean P4: Single-grid physical miss (R1 misses E_disp/Minv 0.60%, R2 passes 0.40%, G3 & G6 clean)
    p, g = make_clean_m13_5_fixture()
    p["runs"]["R1_v60"] = _make_synth_boost_run(100, 4.0, 8.0, 0.60, 1.0, v_eff=0.5980, aspect_scale=1.0010, E0=14.54, E_scale=1.0060, ledg_step=1.0e-5, gauss_step=4.0e-3)
    p["runs"]["R3_v60"] = _make_synth_boost_run(120, 4.8, 8.0, 0.60, 1.0, v_eff=0.5981, aspect_scale=1.0009, E0=14.541, E_scale=1.0060, ledg_step=1.0e-5, gauss_step=4.0e-3)
    p["runs"]["R2_v60"] = _make_synth_boost_run(120, 4.0, 8.0, 0.60, 1.0, v_eff=0.5990, aspect_scale=1.0005, E0=14.55, E_scale=1.0040, ledg_step=1.5e-6, gauss_step=2.0e-3)
    p["runs"]["R2_v60_dt2"] = _make_synth_boost_run(120, 4.0, 4.0, 0.60, 1.0, v_eff=0.5990, aspect_scale=1.0005, E0=14.55, E_scale=1.0040, ledg_step=4.0e-8, gauss_step=2.0e-3)
    p["runs"]["R1_v60_mag_drop"] = _make_synth_boost_run(100, 4.0, 8.0, 0.60, 0.0, v_eff=0.5850, rperp_scale=1.080, rz_scale=1.020, E0=14.54, E_scale=1.0060, ledg_step=1.2e-5, gauss_step=4.2e-3)
    p["runs"]["R1_v60_mag_flip"] = _make_synth_boost_run(100, 4.0, 8.0, 0.60, -1.0, v_eff=0.5580, rperp_scale=1.135, rz_scale=1.045, E0=14.54, E_scale=1.0060, ledg_step=2.0e-5, gauss_step=4.5e-3)
    g["runs"]["G6_R1_v60"] = copy.deepcopy(p["runs"]["R1_v60"])
    g["runs"]["G6_R1_v60_mag_drop"] = copy.deepcopy(p["runs"]["R1_v60_mag_drop"])
    g["runs"]["G6_R1_v60_mag_flip"] = copy.deepcopy(p["runs"]["R1_v60_mag_flip"])
    _assert_fixture(
        "23_single_grid_physical_miss_r1_only_p4", evaluate_m13_5(p, g), 4, VERDICT_P4,
        lambda r: (
            _nonempty_reason_keys(r) == ["G2"]
            and any("g2:R1_E_disp" in s for s in r["reasons"]["G2"])
            and not any("g2:R2_" in s for s in r["reasons"]["G2"])
        ),
    )

    # 24. Clean P4: G4 mag_drop fails to break covariance (primary & G6 agree)
    p, g = make_clean_m13_5_fixture()
    p["runs"]["R1_v60_mag_drop"] = _make_synth_boost_run(100, 4.0, 8.0, 0.60, 0.0, v_eff=0.5980, rperp_scale=1.003, rz_scale=1.000, E0=14.54, E_scale=1.0010, ledg_step=1.2e-5, gauss_step=4.2e-3)
    g["runs"]["G6_R1_v60_mag_drop"] = copy.deepcopy(p["runs"]["R1_v60_mag_drop"])
    _assert_fixture(
        "24_g4_mag_drop_no_breakdown_p4", evaluate_m13_5(p, g), 4, VERDICT_P4,
        lambda r: _nonempty_reason_keys(r) == ["G4_physical"] and any("g4:R1_mag_drop_err" in s for s in r["reasons"]["G4_physical"]),
    )

    # 25. Clean P4: G4 mag_flip fails transverse dominance |drp| > 2|drz| (primary & G6 agree)
    p, g = make_clean_m13_5_fixture()
    p["runs"]["R1_v60_mag_flip"] = _make_synth_boost_run(100, 4.0, 8.0, 0.60, -1.0, v_eff=0.5580, rperp_scale=1.135, rz_scale=1.080, E0=14.54, E_scale=1.0010, ledg_step=2.0e-5, gauss_step=4.5e-3)
    g["runs"]["G6_R1_v60_mag_flip"] = copy.deepcopy(p["runs"]["R1_v60_mag_flip"])
    _assert_fixture(
        "25_g4_mag_flip_weak_transverse_p4", evaluate_m13_5(p, g), 4, VERDICT_P4,
        lambda r: _nonempty_reason_keys(r) == ["G4_physical"] and any("g4:R1_mag_flip_trans_dom" in s for s in r["reasons"]["G4_physical"]),
    )

    # 26. Clean P4: G5 P273 UV suppression miss (|dc_gauss| >= 1e-15; primary & G6 agree)
    p, g = make_clean_m13_5_fixture()
    p["p273"]["p282_slab_benchmark"]["dc_gaussian_tot"] = 2.0e-15
    g["p273_audit"]["p282_slab_benchmark"]["dc_gaussian_tot"] = 2.0e-15
    _assert_fixture(
        "26_g5_p273_uv_suppression_miss_p4", evaluate_m13_5(p, g), 4, VERDICT_P4,
        lambda r: _nonempty_reason_keys(r) == ["G5_physical"] and r["reasons"]["G5_physical"] == ["p273:p282_dc_gauss>=1e-15"],
    )

    # 27. Clean P4: G5 P273 UV mutation fails to expose (|dc| <= 1e-8; primary & G6 agree)
    p, g = make_clean_m13_5_fixture()
    p["p273"]["mutations"]["thin_slab_Md1"] = 1e-12
    g["p273_audit"]["mutations"]["thin_slab_Md1"] = 1e-12
    _assert_fixture(
        "27_g5_p273_uv_mutation_silent_p4", evaluate_m13_5(p, g), 4, VERDICT_P4,
        lambda r: _nonempty_reason_keys(r) == ["G5_physical"] and any("mutation_failed_to_expose:thin_slab_Md1" in s for s in r["reasons"]["G5_physical"]),
    )

    # 28. G6 own native single-run integrity fail (G6 max_eta_step > 0.999) -> P2 G6 alone
    p, g = make_clean_m13_5_fixture()
    g["runs"]["G6_R1_v60"]["step_extrema"]["max_eta_step"] = 1.05
    _assert_fixture(
        "28_g6_native_eta_fail_p2", evaluate_m13_5(p, g), 2, VERDICT_P2,
        lambda r: _nonempty_reason_keys(r) == ["G6"] and any("g6_native:G6_R1_v60:eta_exceeds_0.999" in s for s in r["reasons"]["G6"]),
    )

    # 29. G6 equation_to_code numeric bound fails even while boolean is True -> P2 G6 alone
    p, g = make_clean_m13_5_fixture()
    g["equation_to_code_audit"]["iim_time_reversibility_err"] = 1.0e-7
    _assert_fixture(
        "29_g6_e2c_numeric_fail_p2", evaluate_m13_5(p, g), 2, VERDICT_P2,
        lambda r: _nonempty_reason_keys(r) == ["G6"] and any("e2c_numeric_bound:iim_time_reversibility_err" in s for s in r["reasons"]["G6"]),
    )

    # 30. G6 quantitative contraction disagreement (> 0.5%) -> P2 G6 alone
    p, g = make_clean_m13_5_fixture()
    g["runs"]["G6_R1_v60"] = _make_synth_boost_run(100, 4.0, 8.0, 0.60, 1.0, v_eff=0.5980, aspect_scale=0.9945, E0=14.54, E_scale=1.0010, ledg_step=1.0e-5, gauss_step=4.0e-3)
    _assert_fixture(
        "30_g6_quant_contraction_disagree_p2", evaluate_m13_5(p, g), 2, VERDICT_P2,
        lambda r: _nonempty_reason_keys(r) == ["G6"] and any("g6_quant_aspect:R1_v60" in s for s in r["reasons"]["G6"]),
    )

    # 31. G6 straddles G2 late_err_vfit (< 0.5%) while within 0.5% quant tol -> P2 G6 alone
    p, g = make_clean_m13_5_fixture()
    p["runs"]["R1_v60"] = _make_synth_boost_run(100, 4.0, 8.0, 0.60, 1.0, v_eff=0.5990, aspect_scale=0.9965, E0=14.54, E_scale=1.0010, ledg_step=1.0e-5, gauss_step=4.0e-3)
    p["runs"]["R3_v60"] = _make_synth_boost_run(120, 4.8, 8.0, 0.60, 1.0, v_eff=0.5990, aspect_scale=0.9965, E0=14.541, E_scale=1.0009, ledg_step=1.0e-5, gauss_step=4.0e-3)
    g["runs"]["G6_R1_v60"] = _make_synth_boost_run(100, 4.0, 8.0, 0.60, 1.0, v_eff=0.5990, aspect_scale=0.9955, E0=14.54, E_scale=1.0010, ledg_step=1.0e-5, gauss_step=4.0e-3)
    _assert_fixture(
        "31_g6_straddle_g2_contraction_p2", evaluate_m13_5(p, g), 2, VERDICT_P2,
        lambda r: _nonempty_reason_keys(r) == ["G6"] and any("g6_straddle_g2:late_err_vfit" in s for s in r["reasons"]["G6"]),
    )

    # 32. G6 straddles G4 mag_drop transverse broadening (>= 1.5%) -> P2 G6
    p, g = make_clean_m13_5_fixture()
    p["runs"]["R1_v60_mag_drop"] = _make_synth_boost_run(100, 4.0, 8.0, 0.60, 0.0, v_eff=0.5850, rperp_scale=1.016, rz_scale=0.995, E0=14.54, E_scale=1.0010, ledg_step=1.2e-5, gauss_step=4.2e-3)
    g["runs"]["G6_R1_v60_mag_drop"] = _make_synth_boost_run(100, 4.0, 8.0, 0.60, 0.0, v_eff=0.5850, rperp_scale=1.014, rz_scale=0.995, E0=14.54, E_scale=1.0010, ledg_step=1.2e-5, gauss_step=4.2e-3)
    _assert_fixture(
        "32_g6_straddle_g4_mag_drop_p2", evaluate_m13_5(p, g), 2, VERDICT_P2,
        lambda r: any("g6_straddle_g4:drop_drp" in s for s in r["reasons"]["G6"]),
    )

    # 33. G6 straddles G4 mag_flip transverse dominance (|drp| > 2|drz|) -> P2 G6
    p, g = make_clean_m13_5_fixture()
    p["runs"]["R1_v60_mag_flip"] = _make_synth_boost_run(100, 4.0, 8.0, 0.60, -1.0, v_eff=0.5580, rperp_scale=1.135, rz_scale=1.066, E0=14.54, E_scale=1.0010, ledg_step=2.0e-5, gauss_step=4.5e-3)
    g["runs"]["G6_R1_v60_mag_flip"] = _make_synth_boost_run(100, 4.0, 8.0, 0.60, -1.0, v_eff=0.5580, rperp_scale=1.135, rz_scale=1.069, E0=14.54, E_scale=1.0010, ledg_step=2.0e-5, gauss_step=4.5e-3)
    _assert_fixture(
        "33_g6_straddle_g4_mag_flip_p2", evaluate_m13_5(p, g), 2, VERDICT_P2,
        lambda r: _nonempty_reason_keys(r) == ["G6"] and any("g6_straddle_g4:flip_trans_dom" in s for s in r["reasons"]["G6"]),
    )

    # 34. G6 P273 straddles |dc_gauss| < 1e-15 while within 1% quantitative tolerance -> P2 G6
    p, g = make_clean_m13_5_fixture()
    p["p273"]["p282_slab_benchmark"]["dc_gaussian_tot"] = 0.996e-15
    g["p273_audit"]["p282_slab_benchmark"]["dc_gaussian_tot"] = 1.004e-15
    _assert_fixture(
        "34_g6_straddle_g5_p273_p2", evaluate_m13_5(p, g), 2, VERDICT_P2,
        lambda r: _nonempty_reason_keys(r) == ["G6"] and r["reasons"]["G6"] == ["g6_straddle_g5:p282_dc_gauss"],
    )

    # 35. Anti-tamper: cached rz_over_rperp altered AND step_extrema < snapshot -> P2 G6
    p, g = make_clean_m13_5_fixture()
    p["runs"]["R2_v60"]["series"][20]["rz_over_rperp"] += 1e-4
    p["runs"]["R2_v60"]["step_extrema"]["max_pre_norm_step"] = 5e-8
    _assert_fixture(
        "35_stale_rz_over_rperp_and_extrema_below_p2", evaluate_m13_5(p, g), 2, VERDICT_P2,
        lambda r: (
            _nonempty_reason_keys(r) == ["G6"]
            and any("rz_over_rperp_tamper" in s for s in r["reasons"]["G6"])
            and any("step_extrema_below_snapshot" in s for s in r["reasons"]["G6"])
        ),
    )

    # 36. Receipt missing bytes, bad SHA, missing required file, or short commit -> P2 G6
    p, g = make_clean_m13_5_fixture()
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        pb = strict_json_dumps(p).encode("utf-8")
        gb = strict_json_dumps(g).encode("utf-8")
        (tdp / "m13_5_primary.json").write_bytes(pb)
        (tdp / "m13_5_g6.json").write_bytes(gb)
        bad_rcpt = {
            "commit": "5f40992",  # short commit rejected!
            "files": {
                "m13_5_primary.json": {"sha256": "0" * 64},  # missing bytes + bad sha!
                # missing m13_5_g6.json!
            },
        }
        ok_r, r_errs = verify_receipt(tdp, bad_rcpt)
    res_36 = evaluate_m13_5(p, g, receipt_errors=r_errs)
    _assert_fixture(
        "36_receipt_missing_bytes_sha_entry_commit_p2", res_36, 2, VERDICT_P2,
        lambda r: (
            not ok_r
            and "receipt_invalid_40hex_commit" in r["reasons"]["G6"]
            and "receipt_missing_entry:m13_5_g6.json" in r["reasons"]["G6"]
            and "receipt_sha256_mismatch:m13_5_primary.json" in r["reasons"]["G6"]
            and "receipt_bytes_mismatch:m13_5_primary.json" in r["reasons"]["G6"]
        ),
    )

    # 37. Simultaneous P1 + bad receipt + bad summary -> P1 WINS!
    p, g = make_clean_m13_5_fixture()
    p["runs"]["R2_v60"]["step_extrema"]["max_eta_step"] = 1.25
    res_37 = evaluate_m13_5(
        p, g,
        summary={"verdict": "TAMPERED"},
        receipt_errors=["receipt_sha256_mismatch:m13_5_primary.json"],
        summary_checked=True,
    )
    _assert_fixture(
        "37_simultaneous_p1_and_bad_receipt_p1_wins", res_37, 1, VERDICT_P1,
        lambda r: any("eta_exceeds_0.999" in s for s in r["reasons"]["G1"]) and len(r["reasons"]["G6"]) > 0,
    )

    # 38. Tampered summary (verdict/gates/reasons/scalars) AND null summary -> P2
    p, g = make_clean_m13_5_fixture()
    base_38 = evaluate_m13_5(p, g)
    bad_sum = copy.deepcopy(base_38)
    bad_sum["gates"]["G2"] = False
    bad_sum["scalars"]["R2"]["late_aspect"] += 1e-4
    res_38a = evaluate_m13_5(p, g, summary=bad_sum, summary_checked=True)
    res_38b = evaluate_m13_5(p, g, summary=None, summary_checked=True)
    _assert_fixture(
        "38_summary_mismatch_and_null_guard_p2", res_38a, 2, VERDICT_P2,
        lambda r: (
            "summary_gates_mismatch" in r["reasons"]["summary_mismatches"]
            and any("summary_scalar_value:scalars.R2.late_aspect" in s for s in r["reasons"]["summary_mismatches"])
            and res_38b["priority"] == 2
            and "summary_not_dict" in res_38b["reasons"]["summary_mismatches"]
        ),
    )

    # 39. CLI omits --receipt-json and --summary-json (without --write-summary) -> P2!
    p, g = make_clean_m13_5_fixture()
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        (tdp / "m13_5_primary.json").write_text(strict_json_dumps(p), encoding="utf-8")
        (tdp / "m13_5_g6.json").write_text(strict_json_dumps(g), encoding="utf-8")
        buf = io.StringIO()
        with redirect_stdout(buf):
            main(["--data-dir", str(tdp), "--json"])
        res_39 = strict_json_loads(buf.getvalue())
    _assert_fixture(
        "39_cli_omitted_receipt_and_summary_p2", res_39, 2, VERDICT_P2,
        lambda r: (
            "receipt_json_not_provided" in r["reasons"]["G6"]
            and "summary_json_not_provided" in r["reasons"]["summary_mismatches"]
        ),
    )

    # 40. Malformed JSON '{' handled cleanly without traceback + RFC-8259 rejects NaN/Inf
    nan_rejected = False
    try:
        strict_json_loads('{"x": NaN}')
    except ValueError:
        nan_rejected = True
    inf_rejected = False
    try:
        strict_json_loads('{"x": Infinity}')
    except ValueError:
        inf_rejected = True
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        (tdp / "m13_5_primary.json").write_text("{", encoding="utf-8")
        (tdp / "m13_5_g6.json").write_text("null", encoding="utf-8")
        (tdp / "bad_receipt.json").write_text("{", encoding="utf-8")
        (tdp / "bad_summary.json").write_text("null", encoding="utf-8")
        buf = io.StringIO()
        with redirect_stdout(buf):
            main([
                "--data-dir", str(tdp),
                "--receipt-json", str(tdp / "bad_receipt.json"),
                "--summary-json", str(tdp / "bad_summary.json"),
                "--json",
            ])
        res_40 = strict_json_loads(buf.getvalue())
    _assert_fixture(
        "40_malformed_json_and_nan_rejection_p1", res_40, 1, VERDICT_P1,
        lambda r: nan_rejected and inf_rejected and any("primary:missing_or_not_dict" in s for s in r["reasons"]["G1"]),
    )

    print(f"\nM13.5 TARGETED FIXTURE SUITE: {passed}/{total} PASS")
    return 0 if passed == total else 1


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Hardened standalone raw-series replay for OpenWave M13.5 (Held-Out v = 0.60, Row 21)."
    )
    ap.add_argument("--run-fixtures", "--test-fixtures", dest="run_fixtures", action="store_true")
    ap.add_argument("--data-dir", type=Path, help="Archive directory containing m13_5_primary.json[.gz] and m13_5_g6.json[.gz].")
    ap.add_argument("--primary-json", type=Path, help="Explicit path to m13_5_primary.json[.gz] (overrides --data-dir).")
    ap.add_argument("--g6-json", type=Path, help="Explicit path to m13_5_g6.json[.gz] (overrides --data-dir).")
    ap.add_argument("--receipt-json", type=Path, help="Required receipt JSON verifying SHA-256, decompressed bytes & 40-hex commit.")
    ap.add_argument("--expected-commit", type=str, help="Optional exact 40-hex git commit SHA expected in receipt.")
    ap.add_argument("--summary-json", type=Path, help="Summary JSON to cross-check against recomputed verdicts, gates, reasons & scalars.")
    ap.add_argument("--write-summary", type=Path, help="Write recomputed summary JSON to this path.")
    ap.add_argument("--json", action="store_true", help="Print full JSON verdict payload to stdout.")
    args = ap.parse_args(argv)

    if args.run_fixtures:
        return run_fixtures()

    if args.data_dir is None and (args.primary_json is None or args.g6_json is None):
        ap.error("Provide --data-dir <dir> (or both --primary-json and --g6-json), or --run-fixtures.")

    prim_path = args.primary_json if args.primary_json is not None else (args.data_dir / "m13_5_primary.json")
    g6_path = args.g6_json if args.g6_json is not None else (args.data_dir / "m13_5_g6.json")
    ddir = args.data_dir if args.data_dir is not None else prim_path.parent

    prim, _ = safe_load_json(prim_path)
    g6, _ = safe_load_json(g6_path)

    receipt_errs: list[str] = []
    if args.receipt_json is not None:
        rec_obj, rec_err = safe_load_json(args.receipt_json)
        if rec_err is not None:
            receipt_errs.append(f"receipt_load_failed:{rec_err}")
        else:
            _, r_errs = verify_receipt(ddir, rec_obj, expected_commit=args.expected_commit)
            receipt_errs.extend(r_errs)
    else:
        receipt_errs.append("receipt_json_not_provided")

    summary = None
    summary_load_err = None
    summary_checked = False
    if args.summary_json is not None:
        summary, summary_load_err = safe_load_json(args.summary_json)
        summary_checked = True
    elif args.write_summary is None:
        summary_load_err = "summary_json_not_provided"
        summary_checked = True
    else:
        print("Notice: --summary-json omitted while generating summary via --write-summary.", file=sys.stderr)

    res = evaluate_m13_5(
        prim, g6,
        summary=summary,
        receipt_errors=receipt_errs,
        summary_load_error=summary_load_err,
        summary_checked=summary_checked,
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
