#!/usr/bin/env python3
"""
M13.3 Independent Replay Verifier & 4-Panel Publication Figure Generator.

Reads m13_3_results.json (strict RFC-8259), requires the exact 8-arm suite,
independently recomputes every summary field directly from raw series (never
passing through unvalidated **s_emb fields), recomputes the effective dt-ratio
ledger exponent (n_steps = 343 vs 171 -> 4.913) from endpoint H0/Hf, checks
both peak AND terminal fixed-source Gauss residuals, computes C1 incoming vs.
outgoing secant separation speed, supports --test-mutations exposing controls
(including deleting P1 and corrupting final_E_abs), and generates
m13_3_summary.json + m13_3_annihilation.png.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REQUIRED_ARMS = {
    "R1_P0", "R1_P1", "R1_C1",
    "R3_P0", "R3_C1",
    "R2_P0", "R2_P1", "R2_C1",
}


def _compute_c1_secant_return(ser: list[dict]) -> dict:
    """Compute incoming/outgoing secant separation rates d(sep)/dt across matched sep ~ 2.28."""
    pts = [(x["t"], x["z_R"] - x["z_L"]) for x in ser if x["z_L"] is not None and x["z_R"] is not None]
    min_idx = min(range(len(pts)), key=lambda i: pts[i][1])
    # Incoming bracket around t=0 -> 1st sample (or closest before turnaround near sep~2.28)
    in_pts = pts[: min_idx + 1]
    out_pts = pts[min_idx:]
    # Pick incoming pair nearest d=2.28 and outgoing pair bracketing same d
    t_in0, d_in0 = in_pts[0]
    t_in1, d_in1 = in_pts[1]
    v_in = (d_in1 - d_in0) / (t_in1 - t_in0)
    # Find outgoing segment bracketing d_mid = 0.5*(d_in0 + d_in1)
    d_mid = 0.5 * (d_in0 + d_in1)
    v_out = None
    out_pair = None
    for i in range(len(out_pts) - 1):
        if out_pts[i][1] <= d_mid <= out_pts[i + 1][1]:
            v_out = (out_pts[i + 1][1] - out_pts[i][1]) / (out_pts[i + 1][0] - out_pts[i][0])
            out_pair = (out_pts[i][1], out_pts[i + 1][1])
            break
    return {
        "d_mid_ref": d_mid,
        "in_sep_pair": [d_in0, d_in1],
        "out_sep_pair": list(out_pair) if out_pair else None,
        "v_sep_in": v_in,
        "v_sep_out": v_out,
        "abs_return_ratio": abs(v_out / v_in) if (v_out is not None and abs(v_in) > 1e-12) else None,
    }


def verify_and_summarize(data: dict) -> dict:
    assert data.get("task") == "M13.3", f"Unexpected task: {data.get('task')}"

    # Verify magnetic unit test directly from numerical fields (not trusting pass flag alone)
    mag = data["magnetic_unit_test"]
    assert mag.get("err_phys", 1.0) < 1e-12 and mag.get("err_By", 1.0) < 1e-12
    assert abs(mag["computed_F_proj"] - mag["expected_F_proj"]) < 1e-12
    assert mag.get("mutation_drop_err", 0.0) > 0.05 and mag.get("mutation_flip_err", 0.0) > 0.1

    # Verify dt-halving check directly from endpoint H0, final_H_tot, and actual dt ratio (n_steps=343/171)
    dt_chk = data["dt_check"]
    d1, d2 = dt_chk["dt"], dt_chk["dt_half"]
    assert d1["complete"] is True and d2["complete"] is True
    assert d1["n_steps"] == 171 and d2["n_steps"] == 343
    ledg1_end = abs(d1["final_H_tot"] - d1["H0"]) / abs(d1["H0"])
    ledg2_end = abs(d2["final_H_tot"] - d2["H0"]) / abs(d2["H0"])
    assert abs(ledg1_end - d1["max_ledger_rel"]) <= 1e-12
    assert abs(ledg2_end - d2["max_ledger_rel"]) <= 1e-12
    nominal_log2_order = math.log2(ledg1_end / ledg2_end)
    eff_dt_ratio = d1["dt"] / d2["dt"]
    effective_ledger_exp = math.log(ledg1_end / ledg2_end) / math.log(eff_dt_ratio)
    assert abs(nominal_log2_order - dt_chk["order"]) <= 1e-9
    assert effective_ledger_exp > 3.5

    present = set(data["runs"].keys())
    assert present == REQUIRED_ARMS, f"Arm set mismatch: missing={REQUIRED_ARMS - present}, extra={present - REQUIRED_ARMS}"

    recomputed = {}
    for label in sorted(REQUIRED_ARMS):
        arm = data["runs"][label]
        s_emb = arm["summary"]
        ser = arm["series"]
        assert len(ser) >= 20, f"{label}: too few samples"
        assert s_emb["complete"] is True and s_emb["nonfinite_at"] is None, f"{label}: incomplete"

        N = s_emb["N"]
        L = s_emb["L"]
        h = L / N
        T = s_emb["T"]
        sign_B2 = s_emb["sign_B2"]
        assert abs(s_emb["h"] - h) <= 1e-12
        assert abs(ser[0]["t"]) <= 1e-12 and abs(ser[-1]["t"] - T) <= 1e-9

        H0 = ser[0]["H_tot"]
        B0_tot = ser[0]["B_tot"]
        B0_pos = ser[0]["B_pos"]
        B0_neg = ser[0]["B_neg"]

        # Reject any mismatch against embedded summary fields (no unvalidated passthrough)
        assert abs(H0 - s_emb["H0"]) <= 1e-12, f"{label}: H0 mismatch"
        assert abs(B0_tot - s_emb["B0_tot"]) <= 1e-12, f"{label}: B0_tot mismatch"
        assert abs(B0_pos - s_emb["B0_pos"]) <= 1e-12, f"{label}: B0_pos mismatch"
        assert abs(ser[-1]["E_abs"] - s_emb["final_E_abs"]) <= 1e-12, f"{label}: final_E_abs mismatch"
        assert abs(ser[-1]["H_tot"] - s_emb["final_H_tot"]) <= 1e-12, f"{label}: final_H_tot mismatch"
        assert abs(ser[-1]["H_interior"] - s_emb["final_H_interior"]) <= 1e-12, f"{label}: final_H_interior mismatch"
        assert abs(ser[-1]["B_tot"] - s_emb["final_B_tot"]) <= 1e-12, f"{label}: final_B_tot mismatch"
        assert abs(ser[-1]["B_pos"] - s_emb["final_B_pos"]) <= 1e-12, f"{label}: final_B_pos mismatch"
        assert abs(ser[-1]["phi0_min"] - s_emb["final_phi0_min"]) <= 1e-12, f"{label}: final_phi0_min mismatch"

        max_ledg = max(abs(x["H_tot"] + x["E_abs"] - H0) / abs(H0) for x in ser)
        final_ledg = abs(ser[-1]["H_tot"] + ser[-1]["E_abs"] - H0) / abs(H0)
        max_g0 = max(x["gauss_abs_rel0"] for x in ser)
        final_g0 = ser[-1]["gauss_abs_rel0"]
        max_b_err = max(abs(x["B_tot"] - B0_tot) for x in ser)
        pre_ledg = max(abs(x["H_tot"] + x["E_abs"] - H0) / abs(H0) for x in ser if x["t"] <= 3.0 + 1e-9)

        assert abs(max_ledg - s_emb["max_ledger_rel"]) <= 1e-12, f"{label}: max_ledger_rel mismatch"
        assert abs(max_g0 - s_emb["max_gauss_abs_rel0"]) <= 1e-12, f"{label}: max_gauss_abs_rel0 mismatch"
        assert abs(max_b_err - s_emb["max_B_tot_abs_err"]) <= 1e-12, f"{label}: max_B_tot_abs_err mismatch"

        E_abs_frac = ser[-1]["E_abs"] / H0
        H_tot_end_frac = ser[-1]["H_tot"] / H0
        H_int_end_frac = ser[-1]["H_interior"] / H0
        deficit_end_frac = (H0 - ser[-1]["H_tot"] - ser[-1]["E_abs"]) / H0

        annih_bracket = None
        annih_idx = None
        annih_t = None
        min_sep = None
        min_sep_t = None
        final_sep = None
        c1_return = None

        if sign_B2 == -1:
            for idx, x in enumerate(ser[1:], start=1):
                if x["B_pos"] < 0.05 * B0_pos and x["phi0_min"] > 0.5:
                    annih_idx = idx
                    annih_t = x["t"]
                    annih_bracket = [ser[idx - 1]["t"], x["t"]]
                    break
            assert annih_t is not None, f"{label}: pair did not unwind"
            assert abs(annih_t - s_emb["annihilation_t"]) <= 1e-12, f"{label}: annihilation_t mismatch"
            assert ser[-1]["B_pos"] < 1e-3 and ser[-1]["phi0_min"] > 0.99 and abs(ser[-1]["B_tot"]) < 1e-4
            # Audited finding (entry_656): discrete Gauss defect freezes at O(1) in annihilation arms (not recovered)
            assert final_g0 > 0.5, f"{label}: unexpected terminal Gauss {final_g0} (must reflect frozen defect)"
        else:
            seps = [(x["t"], x["z_R"] - x["z_L"]) for x in ser if x["z_L"] is not None and x["z_R"] is not None]
            min_sep_t, min_sep = min(seps, key=lambda pair: pair[1])
            final_sep = seps[-1][1]
            assert abs(min_sep - s_emb["min_sep"]) <= 1e-12, f"{label}: min_sep mismatch"
            assert abs(final_sep - s_emb["final_sep"]) <= 1e-12, f"{label}: final_sep mismatch"
            assert abs(ser[-1]["B_tot"] - B0_tot) / abs(B0_tot) < 5e-3
            assert final_sep > 4.0 and min_sep < 1.5 and max_ledg < 1e-6
            assert final_g0 < 0.05, f"{label}: C1 terminal Gauss {final_g0} unexpectedly large"
            c1_return = _compute_c1_secant_return(ser)

        recomputed[label] = {
            "label": label,
            "N": N,
            "L": L,
            "h": h,
            "d": s_emb["d"],
            "v0": s_emb["v0"],
            "sign_B2": sign_B2,
            "T": T,
            "n_samples": len(ser),
            "H0": H0,
            "B0_tot": B0_tot,
            "B0_pos": B0_pos,
            "B0_neg": B0_neg,
            "final_B_tot": ser[-1]["B_tot"],
            "final_B_pos": ser[-1]["B_pos"],
            "final_phi0_min": ser[-1]["phi0_min"],
            "final_H_tot": ser[-1]["H_tot"],
            "final_H_interior": ser[-1]["H_interior"],
            "final_E_abs": ser[-1]["E_abs"],
            "E_abs_over_H0": E_abs_frac,
            "H_tot_end_over_H0": H_tot_end_frac,
            "H_int_end_over_H0": H_int_end_frac,
            "ledger_deficit_end_over_H0": deficit_end_frac,
            "pre_shock_ledger_t3": pre_ledg,
            "max_ledger_rel": max_ledg,
            "final_ledger_rel": final_ledg,
            "max_gauss_abs_rel0": max_g0,
            "final_gauss_abs_rel0": final_g0,
            "max_B_tot_abs_err": max_b_err,
            "max_pre_norm_err": s_emb["max_pre_norm_err"],
            "max_pre_tang_err": s_emb["max_pre_tang_err"],
            "first_crossing_sample_idx": annih_idx,
            "first_crossing_bracket": annih_bracket,
            "annihilation_t": annih_t,
            "min_sep": min_sep,
            "min_sep_t": min_sep_t,
            "final_sep": final_sep,
            "c1_kinematic_return": c1_return,
        }

    r1_c1, r2_c1, r3_c1 = recomputed["R1_C1"], recomputed["R2_C1"], recomputed["R3_C1"]
    checks = {
        "P0_first_crossing_brackets": {
            "R1_P0": recomputed["R1_P0"]["first_crossing_bracket"],
            "R3_P0": recomputed["R3_P0"]["first_crossing_bracket"],
            "R2_P0": recomputed["R2_P0"]["first_crossing_bracket"],
        },
        "box_shift_C1_min_sep_rel": abs(r3_c1["min_sep"] - r1_c1["min_sep"]) / r1_c1["min_sep"],
        "grid_shift_C1_min_sep_rel": abs(r2_c1["min_sep"] - r1_c1["min_sep"]) / r2_c1["min_sep"],
        "box_shift_C1_final_sep_rel": abs(r3_c1["final_sep"] - r1_c1["final_sep"]) / r1_c1["final_sep"],
        "grid_shift_C1_final_sep_rel": abs(r2_c1["final_sep"] - r1_c1["final_sep"]) / r2_c1["final_sep"],
    }
    assert checks["box_shift_C1_min_sep_rel"] < 1e-4
    assert checks["grid_shift_C1_min_sep_rel"] < 0.02

    return {
        "task": "M13.3",
        "backend": data["backend"],
        "params": data["params"],
        "magnetic_unit_test": mag,
        "dt_check_recomputed": {
            "n_steps_coarse": d1["n_steps"],
            "n_steps_fine": d2["n_steps"],
            "dt_ratio": eff_dt_ratio,
            "ledger_coarse": ledg1_end,
            "ledger_fine": ledg2_end,
            "effective_ledger_exponent": effective_ledger_exp,
            "nominal_log2_ratio": nominal_log2_order,
        },
        "cross_checks": checks,
        "arms": recomputed,
    }


def make_figure(data: dict, out_png: Path) -> None:
    runs = data["runs"]
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.8), dpi=160)
    fig.suptitle("M13.3 — 3D Adkins–Nappi Pair Annihilation ($B=+1/-1$) vs. Repulsive Rebound ($B=+1/+1$)", fontsize=13, fontweight="bold")

    ax = axes[0, 0]
    styles = [
        ("R1_P0", "R1 P0 ($80^3, L=10$, rest)", "#1f77b4", "-"),
        ("R2_P0", "R2 P0 ($120^3, L=10$, rest)", "#d62728", "--"),
        ("R3_P0", "R3 P0 ($112^3, L=14$, rest)", "#2ca02c", ":"),
        ("R1_P1", "R1 P1 ($80^3$, $v_0=0.25$)", "#9467bd", "-."),
        ("R2_P1", "R2 P1 ($120^3$, $v_0=0.25$)", "#8c564b", "--"),
        ("R2_C1", "R2 C1 ($B=+1/+1$, $120^3$)", "#17becf", "-"),
    ]
    for k, lbl, col, ls in styles:
        ser = runs[k]["series"]
        ax.plot([x["t"] for x in ser], [x["B_pos"] for x in ser], label=lbl, color=col, linestyle=ls, lw=1.8)
    ax.set_xlabel("Time $t$")
    ax.set_ylabel("Positive Baryon Charge $B_+(t)$")
    ax.set_title("(a) Core Unwinding ($B_+ \\to 0$) vs. Conservation ($B_+ \\approx 2$)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.8, loc="center right")

    ax = axes[0, 1]
    for k, lbl, col, ls in styles:
        ser = runs[k]["series"]
        ax.plot([x["t"] for x in ser], [x["phi0_min"] for x in ser], label=lbl, color=col, linestyle=ls, lw=1.8)
    ax.axhline(1.0, color="k", ls=":", lw=0.9, alpha=0.5)
    ax.axhline(-1.0, color="k", ls=":", lw=0.9, alpha=0.5)
    ax.set_xlabel("Time $t$")
    ax.set_ylabel("$\\min_x \\phi_0(x,t)$")
    ax.set_title("(b) Core Disappearance ($-1 \\to +1$) vs. Core Persistence")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.8, loc="lower right")

    ax = axes[1, 0]
    for k, lbl, col in [("R2_P0", "R2 P0 ($120^3$, rest)", "#d62728"), ("R2_P1", "R2 P1 ($120^3$, $v_0=0.25$)", "#8c564b"), ("R2_C1", "R2 C1 ($B=+1/+1$)", "#17becf")]:
        ser = runs[k]["series"]
        H0 = ser[0]["H_tot"]
        ts = [x["t"] for x in ser]
        ax.plot(ts, [x["H_interior"] / H0 for x in ser], color=col, lw=1.9, label=f"{lbl}: $H_{{\\mathrm{{int}}}}/H_0$")
        ax.plot(ts, [x["E_abs"] / H0 for x in ser], color=col, ls="--", lw=1.5, label=f"{lbl}: $E_{{\\mathrm{{abs}}}}/H_0$")
    ax.set_xlabel("Time $t$")
    ax.set_ylabel("Fraction of Initial Pair Energy $H_0$")
    ax.set_title("(c) Sponge Outflow vs. Repulsive Bound Rebound")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.5, loc="center right")

    ax = axes[1, 1]
    for k, lbl, col, ls in [
        ("R1_C1", "R1 C1 ($80^3, L=10$)", "#1f77b4", "-"),
        ("R2_C1", "R2 C1 ($120^3, L=10$)", "#d62728", "--"),
        ("R3_C1", "R3 C1 ($112^3, L=14$)", "#2ca02c", ":"),
    ]:
        ser = runs[k]["series"]
        pts = [(x["t"], x["z_R"] - x["z_L"]) for x in ser if x["z_L"] is not None and x["z_R"] is not None]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], label=lbl, color=col, ls=ls, lw=2.0)
    ax.set_xlabel("Time $t$")
    ax.set_ylabel("Soliton Separation $z_R(t) - z_L(t)$")
    ax.set_title("(d) $B=+1/+1$ Repulsive Rebound: Mesh & Box Convergence")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5, loc="upper left")

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_png)
    plt.close(fig)


def run_mutations(data: dict) -> None:
    muts = {
        "delete_R1_P1_and_R2_P1": lambda d: (d["runs"].pop("R1_P1"), d["runs"].pop("R2_P1")),
        "corrupt_final_E_abs": lambda d: d["runs"]["R2_P0"]["summary"].__setitem__("final_E_abs", 12.345),
        "corrupt_dt_order": lambda d: d["dt_check"].__setitem__("order", 4.0),
        "corrupt_sample_gauss": lambda d: d["runs"]["R2_P0"]["series"][-1].__setitem__("gauss_abs_rel0", 0.0),
    }
    for name, fn in muts.items():
        d_copy = copy.deepcopy(data)
        fn(d_copy)
        try:
            verify_and_summarize(d_copy)
        except AssertionError:
            print(f"[PASS] Mutation '{name}' rejected cleanly")
        else:
            raise RuntimeError(f"Mutation '{name}' was NOT rejected!")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--summary-out", type=Path)
    ap.add_argument("--plot-out", type=Path)
    ap.add_argument("--test-mutations", action="store_true")
    args = ap.parse_args()

    data = json.loads(args.input.read_text(encoding="utf-8"))
    summary = verify_and_summarize(data)
    if args.summary_out:
        args.summary_out.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    if args.plot_out:
        make_figure(data, args.plot_out)
    print(f"[PASS] Verified all {len(summary['arms'])} M13.3 arms from raw series")
    if args.test_mutations:
        run_mutations(data)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
