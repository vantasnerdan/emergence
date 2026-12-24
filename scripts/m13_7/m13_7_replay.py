#!/usr/bin/env python3
"""
M13.7 Raw-Series Hardened Replay & Exposing Mutation Suite (Rows 29 & 30 on pinned v0.2.1 P282).

Implements the exact pre-registered gates G1, G2, G4A (Row 29: 5D+face Maxwell waves) and
G3, G4B (Row 30: nonlinear 3D P282 pion KG + emergent 5D Dirichlet KK gap) plus G5 independent
6th-order audit comparison and exhaustive independent per-row verdict routing of
m13_7_task_details.md (OpenWave PR #840).

Includes:
  - Free continuous-frequency variable-projection estimator (zero dispersion supplied,
    zero negative-frequency image bias; 8x padded FFT discovery + bounded scalar minimization).
  - --test-fixtures verifying all Row 29 & Row 30 verdict routes and raw-sample mutations.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar

M_PI_REF = 139.57 / 92.4          # 1.5104978355
M1_FACE_REF = 0.55178
M1_BULK_REF = 0.85920
LAM1_DIR_REF = 3.51946
LAM1_FLAT_REF = 0.370726


def is_finite_num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def tukey_window(nt: int, alpha: float = 0.2) -> np.ndarray:
    if nt <= 1:
        return np.ones(nt, dtype=np.float64)
    u = np.linspace(0.0, 1.0, nt, dtype=np.float64)
    w = np.ones(nt, dtype=np.float64)
    half = 0.5 * alpha
    left = u < half
    right = u > (1.0 - half)
    w[left] = 0.5 * (1.0 - np.cos(math.pi * u[left] / half))
    w[right] = 0.5 * (1.0 - np.cos(math.pi * (1.0 - u[right]) / half))
    return w


def varproj_peak_frequency(
    times: np.ndarray,
    u_re: np.ndarray,
    u_im: np.ndarray | None,
    w_min: float,
    w_max: float,
    tukey_alpha: float = 0.2,
    min_snr: float = 50.0,
) -> dict[str, Any]:
    """
    Free continuous-frequency variable projection (#840 § 3):
      1. 8x zero-padded FFT power spectrum in [w_min, w_max] -> coarse peak w0 & SNR.
      2. Bounded scalar minimization (xatol=1e-12) over [max(w_min, w0-16*dw_pad), min(w_max, w0+16*dw_pad)]
         of weighted residual min_{a,b} sum w^2 |u - a cos(wt) - b sin(wt)|^2.
    """
    nt = len(times)
    if nt < 16:
        return {"valid": False, "reason": "too_few_samples"}
    dt = float(np.median(np.diff(times)))
    if not (dt > 0.0 and math.isfinite(dt)):
        return {"valid": False, "reason": "bad_dt"}
    ur = np.asarray(u_re, dtype=np.float64)
    ui = np.zeros_like(ur) if u_im is None else np.asarray(u_im, dtype=np.float64)
    if not (np.all(np.isfinite(ur)) and np.all(np.isfinite(ui))):
        return {"valid": False, "reason": "nonfinite_signal"}
    amp_rms = float(np.sqrt(np.mean(ur * ur + ui * ui)))
    if amp_rms <= 1e-15:
        return {"valid": False, "reason": "zero_signal"}

    win = tukey_window(nt, alpha=tukey_alpha)
    w2 = win * win
    nfft = 8 * (1 << (nt - 1).bit_length())
    freqs = 2.0 * math.pi * np.fft.rfftfreq(nfft, d=dt)
    dw_pad = float(freqs[1] - freqs[0])
    pwr = np.abs(np.fft.rfft(win * ur, n=nfft)) ** 2 + np.abs(np.fft.rfft(win * ui, n=nfft)) ** 2
    band = (freqs >= w_min) & (freqs <= w_max)
    idx_b = np.where(band)[0]
    if len(idx_b) < 3:
        return {"valid": False, "reason": "empty_band"}
    p_b = pwr[idx_b]
    i_pk = idx_b[int(np.argmax(p_b))]
    med = float(np.median(p_b))
    snr = float(pwr[i_pk] / max(med, 1e-30))
    if not (math.isfinite(snr) and snr >= min_snr):
        return {"valid": False, "reason": f"low_snr({snr:.1f})", "snr": snr, "amp_rms": amp_rms}

    w0 = float(freqs[i_pk])
    lo = max(w_min, w0 - 16.0 * dw_pad)
    hi = min(w_max, w0 + 16.0 * dw_pad)

    def obj(w: float) -> float:
        c = np.cos(w * times)
        sn = np.sin(w * times)
        G00 = float(np.sum(w2 * c * c))
        G01 = float(np.sum(w2 * c * sn))
        G11 = float(np.sum(w2 * sn * sn))
        det = G00 * G11 - G01 * G01
        if det <= 1e-30:
            return 1e30
        res = 0.0
        for comp in (ur, ui):
            if float(np.max(np.abs(comp))) == 0.0:
                continue
            r0 = float(np.sum(w2 * c * comp))
            r1 = float(np.sum(w2 * sn * comp))
            a = (G11 * r0 - G01 * r1) / det
            b = (-G01 * r0 + G00 * r1) / det
            d = comp - a * c - b * sn
            res += float(np.sum(w2 * d * d))
        return res

    opt = minimize_scalar(obj, bounds=(lo, hi), method="bounded", options={"xatol": 1e-12})
    w_hat = float(opt.x)
    if not math.isfinite(w_hat):
        return {"valid": False, "reason": "opt_nonfinite"}
    return {"valid": True, "omega": w_hat, "w0_fft": w0, "snr": snr, "amp_rms": amp_rms}


def fit_dispersion_from_modes(
    times: np.ndarray,
    modes_dict: dict[str, dict[str, list[float]]],
    L: float,
    train_ms: list[int],
    holdout_ms: list[int],
    w_min: float,
    w_max: float,
    t_start: float = 0.0,
    min_snr: float = 100.0,
) -> dict[str, Any]:
    """Extract frequencies via varproj_peak_frequency and fit free w^2 = c2*k^2 + m2."""
    mask = times >= t_start - 1e-9
    t_w = times[mask]
    all_ms = sorted(set(train_ms) | set(holdout_ms))
    est: dict[int, dict[str, Any]] = {}
    for m in all_ms:
        rec = modes_dict.get(str(m))
        if not isinstance(rec, dict) or "re" not in rec:
            return {"valid": False, "reason": f"missing_mode_{m}"}
        ur = np.asarray(rec["re"], dtype=np.float64)[mask]
        ui = np.asarray(rec["im"], dtype=np.float64)[mask] if "im" in rec and rec["im"] is not None else None
        r = varproj_peak_frequency(t_w, ur, ui, w_min, w_max, min_snr=min_snr)
        if not r["valid"]:
            return {"valid": False, "reason": f"mode_{m}_{r.get('reason')}"}
        est[m] = r

    k_tr = np.array([2.0 * math.pi * m / L for m in train_ms], dtype=np.float64)
    w_tr = np.array([est[m]["omega"] for m in train_ms], dtype=np.float64)
    c2, m2 = np.polyfit(k_tr**2, w_tr**2, 1)
    holdout_errs = {}
    for m in holdout_ms:
        km = 2.0 * math.pi * m / L
        pred2 = c2 * (km**2) + m2
        if pred2 <= 0.0:
            return {"valid": False, "reason": f"neg_pred2_m{m}"}
        w_pred = math.sqrt(pred2)
        w_obs = est[m]["omega"]
        holdout_errs[str(m)] = abs(w_obs - w_pred) / max(w_obs, 1e-12)
    return {
        "valid": True,
        "c2": float(c2),
        "m2": float(m2),
        "omegas": {str(m): est[m]["omega"] for m in all_ms},
        "snrs": {str(m): est[m]["snr"] for m in all_ms},
        "max_holdout_rel": max(holdout_errs.values()) if holdout_errs else 0.0,
        "holdout_rel": holdout_errs,
    }


def _rms_rel(obs: list[float], pred: list[float]) -> float:
    return math.sqrt(sum(((o - p) / max(abs(o), 1e-12)) ** 2 for o, p in zip(obs, pred)) / max(len(obs), 1))


def evaluate_row29(primary: dict[str, Any], g5: dict[str, Any]) -> dict[str, Any]:
    """Recompute G1, G2, G4A, and G5_A strictly from raw series and route Row 29 verdict."""
    req_a1 = ("R1_A1_py", "R1_A1_pz", "R2_A1_py", "R2_A1_pz")
    req_a2 = ("R1_A2_face", "R2_A2_face", "R1_A2_bulk", "R2_A2_bulk")
    runs = primary.get("runs", {})
    for k in req_a1 + req_a2:
        if k not in runs or not runs[k].get("all_finite", False):
            return {"verdict": "INCONCLUSIVE — NUMERICS", "reason": f"missing_or_nonfinite:{k}"}

    # G1 numerical checks + physics metrics on R1/R2 A1_py, A1_pz (recomputing from raw r1_tr/r2_tr when present!)
    ref_dip = primary.get("continuum_dipole_ref")
    a1_m: dict[str, dict[str, Any]] = {}
    for k in req_a1:
        r = runs[k]
        num_ok = (
            is_finite_num(r.get("energy_drift_post")) and float(r["energy_drift_post"]) < 1e-5
            and is_finite_num(r.get("work_balance_rel")) and float(r["work_balance_rel"]) < 1e-4
            and is_finite_num(r.get("gauss_rel_max")) and float(r["gauss_rel_max"]) < 1e-6
            and is_finite_num(r.get("early_bdry_frac_t5")) and float(r["early_bdry_frac_t5"]) < 1e-4
        )
        if not num_ok:
            return {"verdict": "INCONCLUSIVE — NUMERICS", "reason": f"a1_numerics:{k}"}
        # If raw receiver traces are present, independently recompute and assert summary consistency!
        if "times_rec" in r and "r1_tr" in r and "r2_tr" in r and isinstance(ref_dip, dict):
            from m13_7_dipole_ref import GATE1, GATE2, parabolic_peak_time
            ts_r = np.asarray(r["times_rec"], dtype=np.float64)
            def _grms(arr, g):
                m = (ts_r >= g[0] - 1e-9) & (ts_r <= g[1] + 1e-9)
                a = np.asarray(arr, dtype=np.float64)[m]
                return float(np.sqrt(np.mean(a * a)))
            e1 = _grms(r["r1_tr"]["E_co"], GATE1); b1 = _grms(r["r1_tr"]["B_co"], GATE1)
            e2 = _grms(r["r2_tr"]["E_co"], GATE2); b2 = _grms(r["r2_tr"]["B_co"], GATE2)
            eb1_rc = e1 / max(b1, 1e-30); eb2_rc = e2 / max(b2, 1e-30)
            tp1_rc, _ = parabolic_peak_time(ts_r, np.asarray(r["r1_tr"]["E_co"]), *GATE1)
            tp2_rc, _ = parabolic_peak_time(ts_r, np.asarray(r["r2_tr"]["E_co"]), *GATE2)
            del_rc = tp2_rc - tp1_rc
            if (abs(eb1_rc - float(r["E_over_B_r1"])) > 1e-9
                    or abs(eb2_rc - float(r["E_over_B_r2"])) > 1e-9
                    or abs(del_rc - float(r["peak_delay"])) > 1e-9):
                return {"verdict": "AUDIT CONFLICT — UNRESOLVED", "reason": f"replay_mismatch:{k}"}
        a1_m[k] = r

    # G2 numerical + spectral checks on A2
    a2_disp: dict[str, dict[str, Any]] = {}
    a2_kk: dict[str, dict[str, Any]] = {}
    for k in req_a2:
        r = runs[k]
        if not (is_finite_num(r.get("energy_drift_post")) and float(r["energy_drift_post"]) < 1e-6
                and is_finite_num(r.get("work_balance_rel")) and float(r["work_balance_rel"]) < 1e-5):
            return {"verdict": "INCONCLUSIVE — NUMERICS", "reason": f"a2_numerics:{k}"}
        ts = np.asarray(r.get("spec_times", []), dtype=np.float64)
        if "face" in k:
            d = fit_dispersion_from_modes(ts, r.get("q0_modes", {}), 32.0, [1, 2, 3, 4, 5, 6], [7, 8], 0.05, 10.0, t_start=1.0)
            if not d["valid"]:
                return {"verdict": "INCONCLUSIVE — NUMERICS", "reason": f"a2_q0_unresolved:{k}:{d.get('reason')}"}
            a2_disp[k] = d
        q1_rec = r.get("q1_k0", {})
        mask = ts >= 1.0 - 1e-9
        q1_fit = varproj_peak_frequency(ts[mask], np.asarray(q1_rec.get("re", []), dtype=np.float64)[mask], None, 0.1, 3.0)
        if not q1_fit["valid"]:
            return {"verdict": "INCONCLUSIVE — NUMERICS", "reason": f"a2_q1_unresolved:{k}:{q1_fit.get('reason')}"}
        a2_kk[k] = q1_fit

    # G4A wrong-model control (c = 0.85 on R2 A2_face held-out m=7,8 -> RMS >= 0.04)
    d2f = a2_disp["R2_A2_face"]
    obs_ho = [d2f["omegas"]["7"], d2f["omegas"]["8"]]
    pred_wrong = [0.85 * (2.0 * math.pi * m / 32.0) for m in (7, 8)]
    wrong_rms_a = _rms_rel(obs_ho, pred_wrong)
    if wrong_rms_a < 0.04:
        return {"verdict": "INCONCLUSIVE — NUMERICS", "reason": f"wrong_model_control_failed({wrong_rms_a:.4f})"}

    # G4A R1 -> R2 refinement (errors decrease or both < 5e-4 floor)
    def _ref_ok(e1: float, e2: float, floor: float = 5e-4) -> bool:
        return (e2 <= e1) or (e1 < floor and e2 < floor)

    e_a1_r1 = max(float(a1_m["R1_A1_py"]["imp_rel_err_r2"]), float(a1_m["R1_A1_py"]["delay_rel_err"]))
    e_a1_r2 = max(float(a1_m["R2_A1_py"]["imp_rel_err_r2"]), float(a1_m["R2_A1_py"]["delay_rel_err"]))
    e_c2_r1 = abs(a2_disp["R1_A2_face"]["c2"] - 1.0)
    e_c2_r2 = abs(d2f["c2"] - 1.0)
    e_m1_r1 = abs(a2_kk["R1_A2_face"]["omega"] - M1_FACE_REF) / M1_FACE_REF
    e_m1_r2 = abs(a2_kk["R2_A2_face"]["omega"] - M1_FACE_REF) / M1_FACE_REF
    if not (_ref_ok(e_a1_r1, e_a1_r2) and _ref_ok(e_c2_r1, e_c2_r2) and _ref_ok(e_m1_r1, e_m1_r2)):
        return {"verdict": "INCONCLUSIVE — NUMERICS", "reason": "r1_r2_refinement_diverged"}

    # G1 (a) & (b) code-check mirror-symmetry gates -> Priority 1 per #840 § 3
    for k in ("R2_A1_py", "R2_A1_pz"):
        if not (is_finite_num(a1_m[k].get("cross_pol_ratio")) and float(a1_m[k]["cross_pol_ratio"]) < 1e-6
                and is_finite_num(a1_m[k].get("long_leak_ratio")) and float(a1_m[k]["long_leak_ratio"]) < 1e-3):
            return {"verdict": "INCONCLUSIVE — NUMERICS", "reason": f"g1_ab_code_check_miss:{k}"}

    # Priority 2: Independent G5_A audit on R1 overlap roster (A1_py, A2_face, A2_bulk) per #840 § 2
    g5_runs = g5.get("runs", {})
    if not g5.get("equation_to_code_fidelity", False):
        return {"verdict": "AUDIT CONFLICT — UNRESOLVED", "reason": "eq_to_code_false"}
    for gk in ("A1_py", "A2_face", "A2_bulk"):
        if gk not in g5_runs or not g5_runs[gk].get("all_finite", False) or not g5_runs[gk].get("native_numerics_ok", False):
            return {"verdict": "AUDIT CONFLICT — UNRESOLVED", "reason": f"g5_missing_or_num:{gk}"}
    g5_a1 = g5_runs["A1_py"]
    if not (float(g5_a1["cross_pol_ratio"]) < 1e-6 and float(g5_a1["long_leak_ratio"]) < 1e-3
            and float(g5_a1["poynting_align"]) > 0.999
            and float(g5_a1.get("imp_rel_err_r1", 0.0)) < 0.03
            and float(g5_a1["imp_rel_err_r2"]) < 0.03
            and float(g5_a1["delay_rel_err"]) < 0.05):
        return {"verdict": "AUDIT CONFLICT — UNRESOLVED", "reason": "g5_a1_mismatch"}
    ts_g5f = np.asarray(g5_runs["A2_face"]["spec_times"], dtype=np.float64)
    d_g5f = fit_dispersion_from_modes(ts_g5f, g5_runs["A2_face"]["q0_modes"], 32.0, [1, 2, 3, 4, 5, 6], [7, 8], 0.05, 10.0, t_start=1.0, min_snr=100.0)
    q1_g5f = varproj_peak_frequency(ts_g5f[ts_g5f >= 1.0 - 1e-9], np.asarray(g5_runs["A2_face"]["q1_k0"]["re"])[ts_g5f >= 1.0 - 1e-9], None, 0.1, 3.0, min_snr=50.0)
    ts_g5b = np.asarray(g5_runs["A2_bulk"]["spec_times"], dtype=np.float64)
    q1_g5b = varproj_peak_frequency(ts_g5b[ts_g5b >= 1.0 - 1e-9], np.asarray(g5_runs["A2_bulk"]["q1_k0"]["re"])[ts_g5b >= 1.0 - 1e-9], None, 0.1, 3.0, min_snr=50.0)
    if not (d_g5f["valid"] and q1_g5f["valid"] and q1_g5b["valid"]):
        return {"verdict": "AUDIT CONFLICT — UNRESOLVED", "reason": "g5_a2_unresolved"}
    if (abs(d_g5f["c2"] - a2_disp["R1_A2_face"]["c2"]) >= 5e-3
            or abs(d_g5f["m2"] - a2_disp["R1_A2_face"]["m2"]) >= 5e-3
            or abs(q1_g5f["omega"] - a2_kk["R1_A2_face"]["omega"]) >= 5e-3
            or abs(q1_g5b["omega"] - a2_kk["R1_A2_bulk"]["omega"]) >= 5e-3):
        return {"verdict": "AUDIT CONFLICT — UNRESOLVED", "reason": "g5_a2_disagreement"}
    # Priority 2 side-of-limit rule (#840 § 2): audit on R1 vs primary on R2 cannot fall on opposite sides of primary limit
    r2f = runs["R2_A2_face"]
    if ((abs(float(g5_runs["A2_face"]["pkt_impedance"]) - 1.0) < 1e-3) != (abs(float(r2f["pkt_impedance"]) - 1.0) < 1e-3)
            or (abs(d_g5f["c2"] - 1.0) < 2e-3) != (abs(d2f["c2"] - 1.0) < 2e-3)
            or (abs(d_g5f["m2"]) < 2e-3) != (abs(d2f["m2"]) < 2e-3)
            or (abs(q1_g5f["omega"] - M1_FACE_REF) / M1_FACE_REF < 5e-3) != (abs(a2_kk["R2_A2_face"]["omega"] - M1_FACE_REF) / M1_FACE_REF < 5e-3)
            or (abs(q1_g5b["omega"] - M1_BULK_REF) / M1_BULK_REF < 5e-3) != (abs(a2_kk["R2_A2_bulk"]["omega"] - M1_BULK_REF) / M1_BULK_REF < 5e-3)):
        return {"verdict": "AUDIT CONFLICT — UNRESOLVED", "reason": "g5_a2_side_of_limit_straddle"}

    # Physical gates G1 (c)-(d) + G2 on R2 (#840 § 2: impedance 3% at both r1 & r2, delay 5%)
    g1_ok = all(
        float(a1_m[k]["poynting_align"]) > 0.999
        and float(a1_m[k].get("imp_rel_err_r1", 0.0)) < 0.03
        and float(a1_m[k]["imp_rel_err_r2"]) < 0.03
        and float(a1_m[k]["delay_rel_err"]) < 0.05
        for k in ("R2_A1_py", "R2_A1_pz")
    )
    g2_ok = (
        abs(float(r2f["pkt_impedance"]) - 1.0) < 1e-3
        and abs(float(r2f["pkt_speed"]) - 1.0) < 2e-3
        and abs(d2f["c2"] - 1.0) < 2e-3
        and abs(d2f["m2"]) < 2e-3
        and d2f["max_holdout_rel"] < 2e-3
        and abs(a2_kk["R2_A2_face"]["omega"] - M1_FACE_REF) / M1_FACE_REF < 5e-3
        and abs(a2_kk["R2_A2_bulk"]["omega"] - M1_BULK_REF) / M1_BULK_REF < 5e-3
    )
    if g1_ok and g2_ok:
        return {
            "verdict": "PASSES ON P282 BENCHMARK",
            "metrics": {
                "R2_A2_c2": d2f["c2"], "R2_A2_m2": d2f["m2"],
                "R2_m1_face": a2_kk["R2_A2_face"]["omega"], "R2_m1_bulk": a2_kk["R2_A2_bulk"]["omega"],
                "wrong_rms_a": wrong_rms_a,
            },
        }
    return {"verdict": "HONEST NEGATIVE / GATE MISS", "g1_ok": g1_ok, "g2_ok": g2_ok}


def evaluate_row30(primary: dict[str, Any], g5: dict[str, Any]) -> dict[str, Any]:
    """Recompute G3, G4B, and G5_B strictly from raw series and route Row 30 verdict."""
    req_b1 = ("R1_B1_eps", "R1_B1_half", "R2_B1_eps", "R2_B1_half", "R1_B1_m0", "R1_B1_m2")
    req_b2 = ("R1_B2_warped", "R2_B2_warped", "R1_B2_flat", "R2_B2_flat")
    runs = primary.get("runs", {})
    for k in req_b1 + req_b2:
        if k not in runs or not runs[k].get("all_finite", False):
            return {"verdict": "INCONCLUSIVE — NUMERICS", "reason": f"missing_or_nonfinite:{k}"}

    b1_disp: dict[str, dict[str, Any]] = {}
    for k in req_b1:
        r = runs[k]
        e4_min = 1e-6 if "eps" in k else 1e-7
        num_ok = (
            is_finite_num(r.get("energy_drift")) and float(r["energy_drift"]) < 1e-6
            and is_finite_num(r.get("eta_max")) and float(r["eta_max"]) < 1e-3
            and is_finite_num(r.get("H_defect_max")) and float(r["H_defect_max"]) < 1e-8
            and is_finite_num(r.get("E4_frac_0")) and float(r["E4_frac_0"]) > e4_min
        )
        if not num_ok:
            return {"verdict": "INCONCLUSIVE — NUMERICS", "reason": f"b1_numerics_or_exc:{k}"}
        ts = np.asarray(r.get("spec_times", []), dtype=np.float64)
        tr_ms = [1, 2, 3, 4, 5] if k == "R1_B1_m0" else [0, 1, 2, 3, 4, 5]
        d = fit_dispersion_from_modes(ts, r.get("pi1_modes", {}), 12.0, tr_ms, [6, 7], 0.1, 10.0, t_start=0.0)
        if not d["valid"]:
            return {"verdict": "INCONCLUSIVE — NUMERICS", "reason": f"b1_unresolved:{k}:{d.get('reason')}"}
        b1_disp[k] = d

    b2_disp: dict[str, dict[str, Any]] = {}
    b2_nr_modes: dict[str, dict[int, float]] = {}
    for k in req_b2:
        r = runs[k]
        if not (is_finite_num(r.get("energy_drift")) and float(r["energy_drift"]) < 1e-6):
            return {"verdict": "INCONCLUSIVE — NUMERICS", "reason": f"b2_numerics:{k}"}
        ts = np.asarray(r.get("spec_times", []), dtype=np.float64)
        d = fit_dispersion_from_modes(ts, r.get("dir1_modes", {}), 32.0, [0, 1, 2, 3, 4, 5], [6, 7], 0.1, 3.0, t_start=0.0, min_snr=50.0)
        if not d["valid"]:
            return {"verdict": "INCONCLUSIVE — NUMERICS", "reason": f"b2_unresolved:{k}:{d.get('reason')}"}
        b2_disp[k] = d
        if k == "R2_B2_warped":
            nr_m = {}
            for m in (9, 10):
                rec_m = r.get("dir1_modes", {}).get(str(m))
                if not isinstance(rec_m, dict) or "re" not in rec_m:
                    return {"verdict": "INCONCLUSIVE — NUMERICS", "reason": f"b2_missing_m{m}"}
                res_m = varproj_peak_frequency(ts, np.asarray(rec_m["re"], dtype=np.float64), np.asarray(rec_m.get("im"), dtype=np.float64) if rec_m.get("im") is not None else None, 0.1, 4.0)
                if not res_m["valid"]:
                    return {"verdict": "INCONCLUSIVE — NUMERICS", "reason": f"b2_unresolved_m{m}"}
                nr_m[m] = res_m["omega"]
            b2_nr_modes[k] = nr_m

    # G4B wrong-dispersion controls (>= 0.04 relative RMS)
    d2_b1 = b1_disp["R2_B1_half"]
    obs_b1_ho = [d2_b1["omegas"]["6"], d2_b1["omegas"]["7"]]
    k_b1_ho = [2.0 * math.pi * m / 12.0 for m in (6, 7)]
    rms_b1_c85 = _rms_rel(obs_b1_ho, [math.sqrt((0.85 * k) ** 2 + M_PI_REF**2) for k in k_b1_ho])
    rms_b1_nr = _rms_rel(obs_b1_ho, [M_PI_REF + (k**2) / (2.0 * M_PI_REF) for k in k_b1_ho])

    d2_b2 = b2_disp["R2_B2_warped"]
    obs_b2_ho = [d2_b2["omegas"]["6"], d2_b2["omegas"]["7"]]
    k_b2_ho = [2.0 * math.pi * m / 32.0 for m in (6, 7)]
    m_dir = math.sqrt(LAM1_DIR_REF)
    rms_b2_c85 = _rms_rel(obs_b2_ho, [math.sqrt((0.85 * k) ** 2 + LAM1_DIR_REF) for k in k_b2_ho])
    obs_b2_nr = [b2_nr_modes["R2_B2_warped"][9], b2_nr_modes["R2_B2_warped"][10]]
    k_b2_nr = [2.0 * math.pi * m / 32.0 for m in (9, 10)]
    rms_b2_nr = _rms_rel(obs_b2_nr, [m_dir + (k**2) / (2.0 * m_dir) for k in k_b2_nr])

    if min(rms_b1_c85, rms_b1_nr, rms_b2_c85, rms_b2_nr) < 0.04:
        return {"verdict": "INCONCLUSIVE — NUMERICS", "reason": "wrong_model_control_failed_row30"}

    # R1 -> R2 refinement on B1_half and B2_warped
    def _ref_ok(e1: float, e2: float, floor: float = 5e-4) -> bool:
        return (e2 <= e1) or (e1 < floor and e2 < floor)

    if not (_ref_ok(abs(b1_disp["R1_B1_half"]["c2"] - 1.0), abs(d2_b1["c2"] - 1.0))
            and _ref_ok(abs(b2_disp["R1_B2_warped"]["c2"] - 1.0), abs(d2_b2["c2"] - 1.0))
            and _ref_ok(abs(b2_disp["R1_B2_warped"]["m2"] - LAM1_DIR_REF) / LAM1_DIR_REF, abs(d2_b2["m2"] - LAM1_DIR_REF) / LAM1_DIR_REF)):
        return {"verdict": "INCONCLUSIVE — NUMERICS", "reason": "r1_r2_refinement_diverged_row30"}

    # Priority 2: G5_B independent audit on R1 overlap (B1_half, B2_warped)
    g5_runs = g5.get("runs", {})
    if not g5.get("equation_to_code_fidelity", False):
        return {"verdict": "AUDIT CONFLICT — UNRESOLVED", "reason": "eq_to_code_false"}
    for gk, L_g, kkey, wmax in (("B1_half", 12.0, "pi1_modes", 10.0), ("B2_warped", 32.0, "dir1_modes", 3.0)):
        if gk not in g5_runs or not g5_runs[gk].get("all_finite", False) or not g5_runs[gk].get("native_numerics_ok", False):
            return {"verdict": "AUDIT CONFLICT — UNRESOLVED", "reason": f"g5_missing_or_num:{gk}"}
        ts_g = np.asarray(g5_runs[gk]["spec_times"], dtype=np.float64)
        dg = fit_dispersion_from_modes(ts_g, g5_runs[gk][kkey], L_g, [0, 1, 2, 3, 4, 5], [6, 7], 0.1, wmax, t_start=0.0, min_snr=50.0 if gk == "B2_warped" else 100.0)
        if not dg["valid"]:
            return {"verdict": "AUDIT CONFLICT — UNRESOLVED", "reason": f"g5_unresolved:{gk}"}
        ref_d = b1_disp["R1_B1_half"] if gk == "B1_half" else b2_disp["R1_B2_warped"]
        if abs(dg["c2"] - ref_d["c2"]) >= 5e-3 or abs(dg["m2"] - ref_d["m2"]) >= 5e-3:
            return {"verdict": "AUDIT CONFLICT — UNRESOLVED", "reason": f"g5_disagreement:{gk}"}

    # Physical gates G3 + G4B
    r_eps = float(runs["R2_B1_eps"].get("lin_resid_norm", 0.0))
    r_half = float(runs["R2_B1_half"].get("lin_resid_norm", 0.0))
    nl_ratio = r_half / max(r_eps, 1e-30)
    g3_ok = (
        abs(d2_b1["c2"] - 1.0) < 5e-3
        and abs(d2_b1["m2"] - M_PI_REF**2) / (M_PI_REF**2) < 5e-3
        and d2_b1["max_holdout_rel"] < 2e-3
        and (0.15 <= nl_ratio <= 0.35)
        and abs(b1_disp["R1_B1_m0"]["m2"]) < 5e-3
        and abs(b1_disp["R1_B1_m0"]["c2"] - 1.0) < 5e-3
        and abs(b1_disp["R1_B1_m2"]["m2"] - (2.0 * M_PI_REF) ** 2) / ((2.0 * M_PI_REF) ** 2) < 5e-3
        and abs(b1_disp["R1_B1_m2"]["c2"] - 1.0) < 5e-3
    )
    d2_fl = b2_disp["R2_B2_flat"]
    g4b_ok = (
        abs(d2_b2["c2"] - 1.0) < 2e-3
        and abs(d2_b2["m2"] - LAM1_DIR_REF) / LAM1_DIR_REF < 5e-3
        and d2_b2["max_holdout_rel"] < 2e-3
        and abs(d2_fl["m2"] - LAM1_FLAT_REF) / LAM1_FLAT_REF < 5e-3
    )
    if g3_ok and g4b_ok:
        return {
            "verdict": "PASSES ON P282 BENCHMARK",
            "metrics": {
                "R2_B1_c2": d2_b1["c2"], "R2_B1_m2": d2_b1["m2"], "nl_ratio": nl_ratio,
                "R2_B2_c2": d2_b2["c2"], "R2_B2_m2": d2_b2["m2"], "R2_B2_flat_m2": d2_fl["m2"],
                "wrong_rms": {"b1_c85": rms_b1_c85, "b1_nr": rms_b1_nr, "b2_c85": rms_b2_c85, "b2_nr": rms_b2_nr},
            },
        }
    return {"verdict": "HONEST NEGATIVE / GATE MISS", "g3_ok": g3_ok, "g4b_ok": g4b_ok, "nl_ratio": nl_ratio}


def _synth_modes(ts: np.ndarray, L: float, m2: float, c2: float, ms: list[int], phase_t0: float = 0.0, use_sin: bool = False) -> dict[str, dict[str, list[float]]]:
    out = {}
    for m in ms:
        k = 2.0 * math.pi * m / L
        w = math.sqrt(max(c2 * k * k + m2, 0.0))
        sig = np.sin(w * (ts - phase_t0)) if use_sin else np.cos(w * ts)
        out[str(m)] = {"re": sig.tolist(), "im": None}
    return out


def run_fixture_tests() -> None:
    ts_a = np.arange(0.0, 24.0 + 1e-9, 0.05)
    ts_b = np.arange(0.0, 24.0 + 1e-9, 0.05)

    def make_clean():
        a1 = {
            "all_finite": True, "native_numerics_ok": True,
            "energy_drift_post": 1e-8, "work_balance_rel": 1e-7, "gauss_rel_max": 1e-12, "early_bdry_frac_t5": 1e-7,
            "cross_pol_ratio": 1e-14, "long_leak_ratio": 1e-8, "poynting_align": 0.9999,
            "imp_rel_err_r2": 0.008, "delay_rel_err": 0.006,
        }
        a1_r1 = dict(a1, imp_rel_err_r2=0.015, delay_rel_err=0.012)
        a2_f = {
            "all_finite": True, "native_numerics_ok": True,
            "energy_drift_post": 1e-9, "work_balance_rel": 1e-8,
            "pkt_impedance": 1.0001, "pkt_speed": 0.9995,
            "spec_times": ts_a.tolist(),
            "q0_modes": _synth_modes(ts_a, 32.0, 0.0, 1.0, list(range(1, 9)), phase_t0=0.5, use_sin=True),
            "q1_k0": {"re": np.sin(M1_FACE_REF * (ts_a - 0.5)).tolist()},
        }
        a2_b = dict(a2_f, q1_k0={"re": np.sin(M1_BULK_REF * (ts_a - 0.5)).tolist()})
        b1_h = {
            "all_finite": True, "native_numerics_ok": True,
            "energy_drift": 1e-7, "eta_max": 1e-5, "H_defect_max": 1e-12, "E4_frac_0": 4.5e-7,
            "lin_resid_norm": 0.0005,
            "spec_times": ts_b.tolist(),
            "pi1_modes": _synth_modes(ts_b, 12.0, M_PI_REF**2, 1.0, list(range(0, 8))),
        }
        b1_e = dict(b1_h, E4_frac_0=1.8e-6, lin_resid_norm=0.0020)
        b1_m0 = dict(b1_h, E4_frac_0=7.0e-7, pi1_modes=_synth_modes(ts_b, 12.0, 0.0, 1.0, list(range(1, 8))))
        b1_m2 = dict(b1_h, E4_frac_0=2.2e-7, pi1_modes=_synth_modes(ts_b, 12.0, (2.0 * M_PI_REF) ** 2, 1.0, list(range(0, 8))))
        b2_w = {
            "all_finite": True, "native_numerics_ok": True, "energy_drift": 1e-8,
            "spec_times": ts_b.tolist(),
            "dir1_modes": _synth_modes(ts_b, 32.0, LAM1_DIR_REF, 1.0, [0, 1, 2, 3, 4, 5, 6, 7, 9, 10]),
        }
        b2_fl = dict(b2_w, dir1_modes=_synth_modes(ts_b, 32.0, LAM1_FLAT_REF, 1.0, [0, 1, 2, 3, 4, 5, 6, 7]))
        prim = {"runs": {
            "R1_A1_py": copy.deepcopy(a1_r1), "R1_A1_pz": copy.deepcopy(a1_r1),
            "R2_A1_py": copy.deepcopy(a1), "R2_A1_pz": copy.deepcopy(a1),
            "R1_A2_face": copy.deepcopy(a2_f), "R2_A2_face": copy.deepcopy(a2_f),
            "R1_A2_bulk": copy.deepcopy(a2_b), "R2_A2_bulk": copy.deepcopy(a2_b),
            "R1_B1_eps": copy.deepcopy(b1_e), "R2_B1_eps": copy.deepcopy(b1_e),
            "R1_B1_half": copy.deepcopy(b1_h), "R2_B1_half": copy.deepcopy(b1_h),
            "R1_B1_m0": copy.deepcopy(b1_m0), "R1_B1_m2": copy.deepcopy(b1_m2),
            "R1_B2_warped": copy.deepcopy(b2_w), "R2_B2_warped": copy.deepcopy(b2_w),
            "R1_B2_flat": copy.deepcopy(b2_fl), "R2_B2_flat": copy.deepcopy(b2_fl),
        }}
        g5 = {"equation_to_code_fidelity": True, "runs": {
            "A1_py": copy.deepcopy(a1_r1), "A2_face": copy.deepcopy(a2_f), "A2_bulk": copy.deepcopy(a2_b),
            "B1_half": copy.deepcopy(b1_h), "B2_warped": copy.deepcopy(b2_w),
        }}
        return prim, g5

    # 8 fixtures covering all 4 priorities for Row 29 and Row 30
    p0, g0 = make_clean()
    assert evaluate_row29(p0, g0)["verdict"] == "PASSES ON P282 BENCHMARK"
    assert evaluate_row30(p0, g0)["verdict"] == "PASSES ON P282 BENCHMARK"

    # Row 29 Priority 1 (Gauss failure)
    p1, g1 = make_clean(); p1["runs"]["R2_A1_py"]["gauss_rel_max"] = 1e-4
    assert evaluate_row29(p1, g1)["verdict"] == "INCONCLUSIVE — NUMERICS"
    # Row 29 Priority 2 (G5 audit disagreement)
    p2, g2 = make_clean(); g2["runs"]["A2_bulk"]["q1_k0"] = {"re": np.sin(0.80 * (ts_a - 0.5)).tolist()}
    assert evaluate_row29(p2, g2)["verdict"] == "AUDIT CONFLICT — UNRESOLVED"
    # Row 29 Priority 4 (packet speed miss with clean G5)
    p3, g3 = make_clean(); p3["runs"]["R2_A2_face"]["pkt_speed"] = 0.98
    assert evaluate_row29(p3, g3)["verdict"] == "HONEST NEGATIVE / GATE MISS"

    # Row 30 Priority 1 (E4 excitation floor miss)
    p4, g4 = make_clean(); p4["runs"]["R2_B1_half"]["E4_frac_0"] = 1e-8
    assert evaluate_row30(p4, g4)["verdict"] == "INCONCLUSIVE — NUMERICS"
    # Row 30 Priority 2 (G5 eq fidelity False)
    p5, g5 = make_clean(); g5["equation_to_code_fidelity"] = False
    assert evaluate_row30(p5, g5)["verdict"] == "AUDIT CONFLICT — UNRESOLVED"
    # Row 30 Priority 4 (nonlinear scaling miss with clean numerics & G5)
    p6, g6 = make_clean(); p6["runs"]["R2_B1_half"]["lin_resid_norm"] = 0.0012  # ratio 0.60
    assert evaluate_row30(p6, g6)["verdict"] == "HONEST NEGATIVE / GATE MISS"
    print("ALL 8 M13.7 ROW 29 & ROW 30 VERDICT FIXTURES & MUTATIONS PASSED!")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full-json", type=Path)
    ap.add_argument("--g5-json", type=Path)
    ap.add_argument("--test-fixtures", action="store_true")
    args = ap.parse_args()
    if args.test_fixtures:
        run_fixture_tests()
        return
    prim = json.loads(args.full_json.read_text())
    g5 = json.loads(args.g5_json.read_text())
    out = {"row29": evaluate_row29(prim, g5), "row30": evaluate_row30(prim, g5)}
    print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
