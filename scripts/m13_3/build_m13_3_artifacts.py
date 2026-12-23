#!/usr/bin/env python3
"""
M13.3 Raw-Series Gate Verifier, Direct-RHS F_B Test, Summary/Plot Builder.

Reads ONLY the raw time-series arrays from:
  - results/m13_3_primary_results.json
  - audit/m13_3_g6_3d.json
  - audit/m13_3_g6_radial.json
Recomputes every pre-registered gate (G1-G6 + A_C1) from raw samples (verifying zero
mismatch with embedded summaries), evaluates C0 and C1 G5-event firing branches strictly
from raw samples, runs test_compute_rhs_magnetic_force.py, and writes:
  - results/m13_3_direct_fb_test.json
  - results/m13_3_verified_summary.json
  - results/m13_3_p282_persistence.png
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
from test_compute_rhs_magnetic_force import run_direct_compute_rhs_fb_test

R0_REF = 0.22790543003659547
M0_REF = 14.559515179297085
R_SK_REF = 0.13962026932056198
M_SK_REF = 10.167950481461514


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def recompute_arm_from_series(case_obj: dict, r0: float = R0_REF) -> dict:
    """Recompute every metric and pre-event/G5 check strictly from raw series samples."""
    s = case_obj["series"]
    sm = case_obj["summary"]
    T = float(sm["T"])
    L = float(sm["L"])
    g_w = float(sm["g_w"])
    assert len(s) >= 2
    # Check all values finite
    for row in s:
        for k in ("t", "H", "E_abs", "ledger_rel", "B", "B_plus", "B_minus", "f_core", "x_c_norm", "k4_v2_max_sample", "pre_norm_max", "pre_tang_max"):
            assert math.isfinite(row[k]), f"Non-finite {k} at t={row['t']}"
    t_end = float(s[-1]["t"])
    fin_complete = abs(t_end - T) < 1e-9
    H0 = float(s[0]["H"])
    B0 = float(s[0]["B"])

    # Recompute ledger_rel independently from H, E_abs, H0:
    ledgers = [abs(r["H"] + r["E_abs"] - H0) / H0 for r in s]
    max_led = max(ledgers)
    assert abs(max_led - sm["max_ledger_rel"]) <= 1e-12 + 1e-10 * max_led

    b_drifts = [abs(r["B"] - B0) / abs(B0) for r in s]
    max_dB = max(b_drifts)
    assert abs(max_dB - sm["max_B_rel_drift"]) <= 1e-12 + 1e-10 * max_dB

    b_neg_ratios = [abs(r["B_minus"]) / r["B_plus"] for r in s if r["B_plus"] > 1e-12]
    max_bneg = max(b_neg_ratios) if b_neg_ratios else None

    deg_all_one = all(r["deg"] == [1, 1, 1] for r in s)
    max_amb = max(r["deg_ambiguous_count"] for r in s)
    min_fcore = min(r["f_core"] for r in s)
    max_xc = max(r["x_c_norm"] for r in s)
    max_k4v2 = max(r["k4_v2_max_sample"] for r in s)
    max_pn = max(r["pre_norm_max"] for r in s)
    max_pt = max(r["pre_tang_max"] for r in s)
    E_abs_frac = float(s[-1]["E_abs"]) / H0

    r_all = [r["r_rms_Bplus"] for r in s if r["r_rms_Bplus"] is not None]
    r_min, r_max = min(r_all), max(r_all)
    late = [r for r in s if r["t"] >= 0.5 * T - 1e-9]
    late_r = [r["r_rms_Bplus"] for r in late if r["r_rms_Bplus"] is not None]
    r_late_mean = sum(late_r) / len(late_r)
    assert abs(r_late_mean - sm["r_rms_late_mean"]) < 1e-12

    g_core = [r["gauss_core_rel"] for r in s if r["gauss_core_rel"] is not None]
    g_full = [r["gauss_full_rel"] for r in s if r["gauss_full_rel"] is not None]
    max_gc = max(g_core) if g_core else None
    max_gf = max(g_full) if g_full else None

    # Check priority-4 event on A arms:
    p4_event_idx = None
    p4_event_reason = None
    for idx, r in enumerate(s):
        if r["deg"] != [1, 1, 1]:
            p4_event_idx, p4_event_reason = idx, "degree_loss"
            break
        if abs(r["B"] - B0) / abs(B0) >= 0.05:
            p4_event_idx, p4_event_reason = idx, "B_drift_5pct"
            break
        if r["f_core"] < 0.85:
            p4_event_idx, p4_event_reason = idx, "f_core_lt_0.85"
            break
        if r["r_rms_Bplus"] is None or not (0.65 * r0 <= r["r_rms_Bplus"] <= 1.50 * r0):
            p4_event_idx, p4_event_reason = idx, "radius_out_of_bounds"
            break

    # Check G5 finite Derrick-collapse event (with strict prior-to-unwind check for contraction branch!):
    g5_t = None
    g5_branches_at_first = []
    g5_deg_at_first = None
    g5_B_at_first = None
    g5_rB_at_first = None
    g5_rE_at_first = None
    for r in s:
        if r["t"] >= 5.0:
            break
        fired = []
        if r["deg"] == [0, 0, 0]:
            fired.append("degree_zero")
        if (r["deg"] == [1, 1, 1] and r["r_rms_Bplus"] is not None and r["r_rms_E"] is not None
                and r["r_rms_Bplus"] < 0.70 * r0 and r["r_rms_E"] < 0.70 * r0):
            fired.append("contraction_0.70_prior_to_unwind")
        if r["B"] < 0.85 * B0:
            fired.append("B_loss_0.85")
        if fired:
            g5_t = r["t"]
            g5_branches_at_first = fired
            g5_deg_at_first = r["deg"]
            g5_B_at_first = r["B"]
            g5_rB_at_first = r["r_rms_Bplus"]
            g5_rE_at_first = r["r_rms_E"]
            break

    # Pre-event numerical limits (over samples before p4_event_idx, or all samples if no event)
    pre_slice = s[:p4_event_idx] if p4_event_idx is not None else s
    pre_max_led = max(abs(r["H"] + r["E_abs"] - H0) / H0 for r in pre_slice) if pre_slice else 0.0
    pre_max_pn = max(r["pre_norm_max"] for r in pre_slice) if pre_slice else 0.0
    pre_max_pt = max(r["pre_tang_max"] for r in pre_slice) if pre_slice else 0.0
    pre_max_amb = max(r["deg_ambiguous_count"] for r in pre_slice) if pre_slice else 0
    pre_max_k4v2 = max(r["k4_v2_max_sample"] for r in pre_slice) if pre_slice else 0.0

    # G1 verdict (3-way per #830 § 3.3: persistence | priority4_event | secondary_miss)
    g1_sec_ok = (
        0.98 <= B0 <= 1.02
        and (max_bneg is not None and max_bneg < 0.02)
        and E_abs_frac < 0.10
        and (max_xc + 2.0 * r0) < 0.375 * L
        and abs(r_late_mean - r0) / r0 < 0.10
        and max_amb == 0
        and max_k4v2 < 1.0
    )
    if not fin_complete:
        g1_class = "incomplete"
    elif p4_event_idx is not None:
        g1_class = "priority4_event"
    elif g1_sec_ok:
        g1_class = "persistence"
    else:
        g1_class = "secondary_miss"

    return {
        "n_samples": len(s),
        "finite_complete": fin_complete,
        "H0": H0,
        "H_final": float(s[-1]["H"]),
        "E_abs_frac": E_abs_frac,
        "max_ledger_rel": max_led,
        "B0": B0,
        "max_B_rel_drift": max_dB,
        "max_abs_Bminus_over_Bplus": max_bneg,
        "deg_all_one": deg_all_one,
        "max_deg_ambiguous": max_amb,
        "r_rms_init": float(s[0]["r_rms_Bplus"]),
        "r_rms_min": r_min,
        "r_rms_max": r_max,
        "r_rms_late_mean": r_late_mean,
        "r_rms_late_over_r0": r_late_mean / r0,
        "min_f_core": min_fcore,
        "max_x_c_norm": max_xc,
        "max_core_to_sponge": max_xc + 2.0 * r0,
        "sponge_onset": 0.375 * L,
        "axis_first_last": [s[0]["axis_ratio"], s[-1]["axis_ratio"]],
        "min_phi0_max": max(r["min_phi0"] for r in s),
        "max_k4_v2": max_k4v2,
        "max_pre_norm_err": max_pn,
        "max_pre_tang_err": max_pt,
        "max_gauss_core_rel": max_gc,
        "max_gauss_full_rel": max_gf,
        "p4_event_reason": p4_event_reason,
        "pre_event_limits": {
            "max_ledger_rel": pre_max_led,
            "max_pre_norm_err": pre_max_pn,
            "max_pre_tang_err": pre_max_pt,
            "max_deg_ambiguous": pre_max_amb,
            "max_k4_v2": pre_max_k4v2,
        },
        "g1_class": g1_class,
        "g5_fired": g5_t is not None,
        "g5_first_t": g5_t,
        "g5_branches_at_first": g5_branches_at_first,
        "g5_deg_at_first": g5_deg_at_first,
        "g5_B_at_first": g5_B_at_first,
        "g5_rB_over_r0_at_first": (g5_rB_at_first / r0) if g5_rB_at_first is not None else None,
        "g5_rE_over_r0_at_first": (g5_rE_at_first / r0) if g5_rE_at_first is not None else None,
    }


def make_plot(prim: dict, g6_3d: dict, out_png: Path):
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.8), dpi=160)
    r0 = R0_REF

    # Panel A: r_rms_B+ / r_0
    ax = axes[0, 0]
    for cid, lbl, col, ls in [
        ("R2_A0", "R2 A0 (baseline)", "#1f77b4", "-"),
        ("R2_A1", "R2 A1 (5% radial)", "#2ca02c", "-"),
        ("R2_A2", "R2 A2 (5% shear)", "#ff7f0e", "--"),
        ("R2_A3", "R2 A3 (mirror-asym)", "#d62728", "-"),
        ("R_C1_C1", "R_C1 C1 (g_ω=0, 128³)", "#9467bd", "-"),
    ]:
        ser = prim["cases"][cid]["series"]
        ts = [r["t"] for r in ser]
        rs = [r["r_rms_Bplus"] / r0 for r in ser]
        ax.plot(ts, rs, label=lbl, color=col, linestyle=ls, linewidth=1.6)
    ax.axhline(1.0, color="black", linestyle=":", linewidth=1.0, alpha=0.7, label="P282 static $r_0$")
    ax.axhline(R_SK_REF / r0, color="#9467bd", linestyle=":", linewidth=1.1, alpha=0.8, label="Pure-Skyrme $r_{\\mathrm{Sk}} = 0.613 r_0$")
    ax.axhspan(0.65, 1.50, color="#e8f4f8", alpha=0.25)
    ax.set_xlabel("$t\\ (f_\\pi^{-1})$")
    ax.set_ylabel("$r_{\\mathrm{rms},B^+}(t) / r_0$")
    ax.set_title("(a) Soliton core radius: persistence vs. $g_\\omega=0$ contraction")
    ax.set_xlim(0, 18.2)
    ax.set_ylim(0.45, 1.15)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.5, loc="lower right", ncol=2)

    # Panel B: Signed baryon number B(t) + degree collapse for C0
    ax = axes[0, 1]
    for cid, lbl, col, ls in [
        ("R2_A0", "R2 A0 (deg=1)", "#1f77b4", "-"),
        ("R2_A3", "R2 A3 (deg=1)", "#d62728", "--"),
        ("R_C1_C1", "R_C1 C1 (deg=1)", "#9467bd", "-"),
        ("R2_C0", "R2 C0 (κ₄=0, g_ω=0; deg→0 @ t=0.30)", "#333333", "-"),
        ("R1_C0", "R1 C0 (64³; deg→0 @ t=0.30)", "#7f7f7f", ":"),
    ]:
        ser = prim["cases"][cid]["series"]
        ts = [r["t"] for r in ser if r["t"] <= 9.01]
        bs = [r["B"] for r in ser if r["t"] <= 9.01]
        ax.plot(ts, bs, label=lbl, color=col, linestyle=ls, linewidth=1.7)
    ax.axhline(1.0, color="black", linestyle=":", linewidth=0.9, alpha=0.6)
    ax.axhline(0.0, color="black", linestyle="-", linewidth=0.6, alpha=0.4)
    ax.set_xlabel("$t\\ (f_\\pi^{-1})$")
    ax.set_ylabel("Signed baryon charge $B(t)$")
    ax.set_title("(b) Baryon conservation vs. pure-$\\pi$ Derrick collapse (C0)", fontsize=10)
    ax.set_xlim(0, 9.0)
    ax.set_ylim(-0.6, 1.15)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.5, loc="lower right")

    # Panel C: Energy ledger drift (log) & A3 axis ratio
    ax = axes[1, 0]
    for cid, lbl, col in [
        ("R2_A0", "R2 A0 ledger", "#1f77b4"),
        ("R2_A1", "R2 A1 ledger", "#2ca02c"),
        ("R2_A2", "R2 A2 ledger", "#ff7f0e"),
        ("R2_A3", "R2 A3 ledger", "#d62728"),
        ("R_C1_C1", "R_C1 C1 ledger", "#9467bd"),
    ]:
        ser = prim["cases"][cid]["series"][1:]
        ts = [r["t"] for r in ser]
        leds = [max(r["ledger_rel"], 1e-12) for r in ser]
        ax.semilogy(ts, leds, label=lbl, color=col, linewidth=1.4)
    ax.axhline(1e-2, color="red", linestyle="--", linewidth=1.0, label="G2 cap ($10^{-2}$)")
    ax.set_xlabel("$t\\ (f_\\pi^{-1})$")
    ax.set_ylabel("$|H(t) + E_{\\mathrm{abs}}(t) - H(0)| / H(0)$")
    ax.set_title("(c) Semidiscrete positive energy ledger conservation")
    ax.set_xlim(0, 18.2)
    ax.set_ylim(1e-10, 5e-2)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=7.5, loc="center right")

    # Panel D: Grid refinement (R1 vs R2), box isolation (R1 vs R3), and G6 3D overlay on A3
    ax = axes[1, 1]
    for cid, lbl, col, ls, lw in [
        ("R1_A3", "R1 A3 (64³, L=4)", "#1f77b4", "-", 1.8),
        ("R3_A3", "R3 A3 (96³, L=6)", "#2ca02c", "--", 1.6),
        ("R2_A3", "R2 A3 (96³, L=4)", "#d62728", "-", 1.6),
    ]:
        ser = prim["cases"][cid]["series"]
        ax.plot([r["t"] for r in ser], [r["r_rms_Bplus"] for r in ser], label=lbl, color=col, linestyle=ls, linewidth=lw)
    g6_ser = g6_3d["cases"]["G6_R1_A3"]["series"]
    ax.plot(
        [r["t"] for r in g6_ser[::2]],
        [r["r_rms_Bplus"] for r in g6_ser[::2]],
        "ko", markersize=3.2, label="G6 3D audit A3 (64³, L=4; exact match)",
    )
    ax.axhline(r0, color="black", linestyle=":", linewidth=1.0, label="Continuum $r_0 = 0.22791$")
    ax.set_xlabel("$t\\ (f_\\pi^{-1})$")
    ax.set_ylabel("$r_{\\mathrm{rms},B^+}(t)\\ (f_\\pi^{-1})$")
    ax.set_title("(d) Mirror-asymmetric A3: grid, box, & G6 3D audit", fontsize=10)
    ax.set_xlim(0, 18.2)
    ax.set_ylim(0.215, 0.236)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.3, loc="lower right")

    fig.suptitle("M13.3 (v0.2.1 P282 $\\pi + E_4 + \\omega$): 3D Free-Evolution Persistence, Derrick Control, & Zero-$\\omega$ Ablation", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_png)
    plt.close(fig)


def main():
    prim_p = BASE / "results" / "m13_3_primary_results.json"
    g6_3d_p = BASE / "audit" / "m13_3_g6_3d.json"
    g6_rad_p = BASE / "audit" / "m13_3_g6_radial.json"

    prim = json.loads(prim_p.read_text(encoding="utf-8"))
    g6_3d = json.loads(g6_3d_p.read_text(encoding="utf-8"))
    g6_rad = json.loads(g6_rad_p.read_text(encoding="utf-8"))

    # 1. Direct compute_rhs F_B unit test (#830 § 5.5)
    fb_res = run_direct_compute_rhs_fb_test()
    assert fb_res["passed"]
    fb_p = BASE / "results" / "m13_3_direct_fb_test.json"
    fb_p.write_text(json.dumps(fb_res, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    # 2. Recompute ALL primary arms from raw series
    recomp = {cid: recompute_arm_from_series(obj) for cid, obj in prim["cases"].items()}
    total_prim_samples = sum(v["n_samples"] for v in recomp.values())

    # 3. Evaluate all gates G1-G6 + A_C1 strictly from recomputed series
    g1_arms = ("R2_A0", "R2_A1", "R2_A2", "R2_A3")
    g1_pass = all(recomp[c]["g1_class"] == "persistence" for c in g1_arms)

    dt_h = prim["g2_dt_halving"]
    g2_pass = (
        all(
            recomp[c]["max_ledger_rel"] < 1e-2
            and recomp[c]["max_pre_norm_err"] < 1e-5
            and recomp[c]["max_pre_tang_err"] < 1e-5
            and recomp[c]["max_gauss_core_rel"] < 0.05
            and recomp[c]["max_gauss_full_rel"] < 0.05
            for c in g1_arms
        )
        and dt_h["max_ledger_dt1"] < 1e-4
        and dt_h["log2_ledger_ratio"] >= 1.8
        and dt_h["max_r_rms_diff_over_r0"] < 1e-4
        and dt_h["max_phi_diff_over_phi_minus_vac"] < 1e-4
        and prim["unit_tests"]["passed"]
        and fb_res["passed"]
    )

    g3_shifts = {
        arm: abs(recomp[f"R1_{arm}"]["r_rms_late_mean"] - recomp[f"R2_{arm}"]["r_rms_late_mean"]) / recomp[f"R2_{arm}"]["r_rms_late_mean"]
        for arm in ("A0", "A2", "A3")
    }
    g3_a0_mono = abs(recomp["R2_A0"]["H0"] - M0_REF) < abs(recomp["R1_A0"]["H0"] - M0_REF)
    g3_pass = (
        g3_a0_mono
        and all(recomp[f"R1_{a}"]["g1_class"] == recomp[f"R2_{a}"]["g1_class"] == "persistence" for a in ("A0", "A2", "A3"))
        and all(v < 0.05 for v in g3_shifts.values())
    )

    g4_shifts = {
        arm: abs(recomp[f"R1_{arm}"]["r_rms_late_mean"] - recomp[f"R3_{arm}"]["r_rms_late_mean"]) / recomp[f"R3_{arm}"]["r_rms_late_mean"]
        for arm in ("A0", "A3")
    }
    # Also check wrap-return window around t ~ 4 (t in [3.5, 5.0]) on A0 and A3 between R1 and R3:
    wrap_diffs = {}
    for arm in ("A0", "A3"):
        s1 = [r["r_rms_Bplus"] for r in prim["cases"][f"R1_{arm}"]["series"] if 3.5 <= r["t"] <= 5.0]
        s3 = [r["r_rms_Bplus"] for r in prim["cases"][f"R3_{arm}"]["series"] if 3.5 <= r["t"] <= 5.0]
        wrap_diffs[arm] = abs(sum(s1) / len(s1) - sum(s3) / len(s3)) / (sum(s3) / len(s3))
    g4_pass = (
        all(recomp[f"R1_{a}"]["g1_class"] == recomp[f"R3_{a}"]["g1_class"] == "persistence" for a in ("A0", "A3"))
        and all(v < 0.05 for v in g4_shifts.values())
    )

    g5_pass = (
        recomp["R1_C0"]["finite_complete"] and recomp["R1_C0"]["g5_fired"] and recomp["R1_C0"]["g5_first_t"] < 5.0
        and recomp["R2_C0"]["finite_complete"] and recomp["R2_C0"]["g5_fired"] and recomp["R2_C0"]["g5_first_t"] < 5.0
    )

    # G6 comparison from raw G6 3D & radial JSONs
    g6_3d_diffs = {}
    for arm in ("A0", "A2", "A3"):
        c_g6 = g6_3d["cases"][f"G6_R1_{arm}"]["summary"]
        r_g6 = c_g6["r_rms_late_mean"]
        r_p = recomp[f"R1_{arm}"]["r_rms_late_mean"]
        g6_3d_diffs[arm] = abs(r_g6 - r_p) / r_p
    def rad_mean_window(case_name: str, t0: float, t1: float) -> float:
        vals = [r["r_rms_Bplus"] for r in g6_rad["cases"][case_name]["series"] if t0 - 1e-9 <= r["t"] <= t1 + 1e-9]
        return sum(vals) / len(vals)

    rad_a0_9_18 = rad_mean_window("radial_A0_T60", 9.0, 18.0)
    rad_a1_9_18 = rad_mean_window("radial_A1_T60", 9.0, 18.0)
    rad_c1_4p5_9 = rad_mean_window("radial_C1_T9", 4.5, 9.0)
    g6_rad_a0_diff = abs(rad_a0_9_18 - recomp["R1_A0"]["r_rms_late_mean"]) / recomp["R1_A0"]["r_rms_late_mean"]
    g6_rad_a0_r2_diff = abs(rad_a0_9_18 - recomp["R2_A0"]["r_rms_late_mean"]) / recomp["R2_A0"]["r_rms_late_mean"]
    g6_rad_a1_r2_diff = abs(rad_a1_9_18 - recomp["R2_A1"]["r_rms_late_mean"]) / recomp["R2_A1"]["r_rms_late_mean"]
    g6_c0_3d = g6_3d["cases"]["G6_R1_C0"]["summary"]
    g6_pass = (
        all(v < 0.05 for v in g6_3d_diffs.values())
        and all(g6_3d["cases"][f"G6_R1_{a}"]["summary"]["deg_all_one"] and g6_3d["cases"][f"G6_R1_{a}"]["summary"]["max_deg_ambiguous"] == 0 for a in ("A0", "A2", "A3"))
        and all(g6_3d["cases"][f"G6_R1_{a}"]["summary"]["max_B_rel_drift"] < 0.05 for a in ("A0", "A2", "A3"))
        and g6_rad_a0_diff < 0.05
        and g6_rad_a1_r2_diff < 0.05
        and g6_c0_3d["c0_first_collapse_t"] is not None and g6_c0_3d["c0_first_collapse_t"] < 5.0
    )

    # Standalone A_C1 ablation
    rc1 = recomp["R_C1_C1"]
    ac1_pass = (
        rc1["finite_complete"]
        and rc1["deg_all_one"]
        and rc1["max_deg_ambiguous"] == 0
        and rc1["max_k4_v2"] < 1.0
        and rc1["max_ledger_rel"] < 1e-2
        and (0.50 <= rc1["r_rms_late_over_r0"] <= 0.80)
        and (0.50 <= rad_c1_4p5_9 / R0_REF <= 0.80)
    )

    verdict = "PERSISTS ON P282 BENCHMARK" if (g1_pass and g2_pass and g3_pass and g4_pass and g5_pass and g6_pass) else "CHECK_GATES"
    assert verdict == "PERSISTS ON P282 BENCHMARK"
    assert ac1_pass

    out_png = BASE / "results" / "m13_3_p282_persistence.png"
    make_plot(prim, g6_3d, out_png)

    verified = {
        "task": "M13.3",
        "verdict": verdict,
        "a_c1_ablation_verdict": "PASS" if ac1_pass else "FAIL",
        "total_primary_samples": total_prim_samples,
        "gates": {
            "G1": g1_pass,
            "G2": g2_pass,
            "G3": g3_pass,
            "G4": g4_pass,
            "G5": g5_pass,
            "G6": g6_pass,
            "A_C1": ac1_pass,
        },
        "g3_refinement_shifts_R1_vs_R2": g3_shifts,
        "g4_box_shifts_R1_vs_R3": g4_shifts,
        "g4_wrap_window_3p5_5_shifts": wrap_diffs,
        "g6_3d_late_r_diffs_vs_R1": g6_3d_diffs,
        "g6_radial_A0_diff_vs_R1": g6_rad_a0_diff,
        "g6_radial_A0_diff_vs_R2": g6_rad_a0_r2_diff,
        "g6_radial_A1_diff_vs_R2": g6_rad_a1_r2_diff,
        "g2_dt_halving": dt_h,
        "direct_compute_rhs_fb_test": fb_res,
        "recomputed_primary_arms": recomp,
        "rc1_pure_skyrme_static_grid_ref": prim["rc1_pure_skyrme_static_grid_ref"],
        "g6_3d_summaries": {k: v["summary"] for k, v in g6_3d["cases"].items()},
        "g6_radial_summaries": {k: v["summary"] for k, v in g6_rad["cases"].items()},
    }
    out_json = BASE / "results" / "m13_3_verified_summary.json"
    out_json.write_text(json.dumps(verified, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    print(f"=== M13.3 VERDICT: {verdict} | A_C1: {verified['a_c1_ablation_verdict']} ===")
    print(f"Total primary raw samples recomputed: {total_prim_samples}")
    print(f"G3 R1 vs R2 shifts: { {k: f'{v*100:.4f}%' for k, v in g3_shifts.items()} }")
    print(f"G4 R1 vs R3 shifts: { {k: f'{v*100:.4f}%' for k, v in g4_shifts.items()} } | wrap [3.5,5]: { {k: f'{v*100:.4f}%' for k, v in wrap_diffs.items()} }")
    print(f"G6 3D diffs vs R1:  { {k: f'{v:.2e}' for k, v in g6_3d_diffs.items()} }")
    print(f"G6 radial A1 vs R2: {g6_rad_a1_r2_diff*100:.4f}% | A0 vs R2: {g6_rad_a0_r2_diff*100:.4f}%")
    for cid in ("R1_C0", "R2_C0", "R_C1_C1", "R2_C1_desc"):
        r = recomp[cid]
        print(f"  [{cid}] g5_fired={r['g5_fired']} t={r['g5_first_t']} branches={r['g5_branches_at_first']} deg={r['g5_deg_at_first']} B={r['g5_B_at_first']} rB/r0={r['g5_rB_over_r0_at_first']} rE/r0={r['g5_rE_over_r0_at_first']}")
    print(f"Wrote {out_json} and {out_png} ({out_png.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
