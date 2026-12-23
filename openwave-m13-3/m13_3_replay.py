#!/usr/bin/env python3
"""
M13.3 Independent Replay Verifier & 4-Panel Publication Figure Generator.

Reads m13_3_results.json (strict RFC-8259), independently recomputes all arm
metrics from the recorded series (rejecting any summary/series mismatch),
builds a compact m13_3_summary.json, and generates m13_3_annihilation.png.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def verify_and_summarize(data: dict) -> dict:
    assert data.get("task") == "M13.3", f"Unexpected task: {data.get('task')}"
    mag = data["magnetic_unit_test"]
    assert mag.get("pass") is True, f"Magnetic unit test failed: {mag}"

    dt_chk = data["dt_check"]
    assert dt_chk["order"] > 3.5, f"dt-halving order too low: {dt_chk}"

    recomputed = {}
    for label, arm in data["runs"].items():
        s_emb = arm["summary"]
        ser = arm["series"]
        assert len(ser) >= 10, f"{label}: too few samples"
        assert s_emb["complete"] is True, f"{label}: incomplete run"
        assert abs(ser[-1]["t"] - s_emb["T"]) <= 1e-9, f"{label}: final t mismatch"

        H0 = ser[0]["H_tot"]
        B0 = ser[0]["B_tot"]
        B0_pos = ser[0]["B_pos"]
        sign_B2 = s_emb["sign_B2"]

        max_ledg = max(abs(x["H_tot"] + x["E_abs"] - H0) / abs(H0) for x in ser)
        max_g0 = max(x["gauss_abs_rel0"] for x in ser)
        E_abs_frac = ser[-1]["E_abs"] / H0

        assert abs(max_ledg - s_emb["max_ledger_rel"]) <= 1e-12, f"{label}: ledger mismatch"
        assert abs(max_g0 - s_emb["max_gauss_abs_rel0"]) <= 1e-12, f"{label}: gauss mismatch"

        # Pre-shock ledger (t <= 3.0) for clean conservation check before singular unwinding
        pre_ledg = max(abs(x["H_tot"] + x["E_abs"] - H0) / abs(H0) for x in ser if x["t"] <= 3.0 + 1e-9)

        annih_t = None
        if sign_B2 == -1:
            for x in ser[1:]:
                if x["B_pos"] < 0.05 * B0_pos and x["phi0_min"] > 0.5:
                    annih_t = x["t"]
                    break
            assert annih_t is not None, f"{label}: pair did not annihilate"
            assert abs(annih_t - s_emb["annihilation_t"]) <= 1e-12, f"{label}: annih_t mismatch"
            assert ser[-1]["B_pos"] < 1e-3, f"{label}: residual B_pos too large: {ser[-1]['B_pos']}"
            assert ser[-1]["phi0_min"] > 0.99, f"{label}: vacuum not restored: {ser[-1]['phi0_min']}"
            assert abs(ser[-1]["B_tot"]) < 1e-4, f"{label}: net B_tot not zero: {ser[-1]['B_tot']}"
        else:
            seps = [(x["t"], x["z_R"] - x["z_L"]) for x in ser if x["z_L"] is not None and x["z_R"] is not None]
            min_sep_t, min_sep = min(seps, key=lambda pair: pair[1])
            final_sep = seps[-1][1]
            assert abs(min_sep - s_emb["min_sep"]) <= 1e-12, f"{label}: min_sep mismatch"
            assert abs(final_sep - s_emb["final_sep"]) <= 1e-12, f"{label}: final_sep mismatch"
            assert abs(ser[-1]["B_tot"] - B0) / abs(B0) < 5e-3, f"{label}: B=+1/+1 charge drifted"
            assert final_sep > 4.0 and min_sep < 1.5, f"{label}: elastic bounce did not occur"
            assert max_ledg < 1e-6, f"{label}: C1 control ledger too large: {max_ledg}"

        recomputed[label] = {
            **s_emb,
            "n_samples": len(ser),
            "pre_shock_ledger_t3": pre_ledg,
            "E_abs_over_H0": E_abs_frac,
            "B_end": ser[-1]["B_tot"],
            "B_pos_end": ser[-1]["B_pos"],
            "phi0_min_end": ser[-1]["phi0_min"],
            "H_int_end_over_H0": ser[-1]["H_interior"] / H0,
        }

    # Cross-resolution & cross-box checks
    r1_p0 = recomputed["R1_P0"]
    r2_p0 = recomputed["R2_P0"]
    r3_p0 = recomputed["R3_P0"]
    r1_c1 = recomputed["R1_C1"]
    r2_c1 = recomputed["R2_C1"]
    r3_c1 = recomputed["R3_C1"]

    checks = {
        "box_shift_P0_annih_t": abs(r3_p0["annihilation_t"] - r1_p0["annihilation_t"]),
        "grid_shift_P0_annih_t_rel": abs(r2_p0["annihilation_t"] - r1_p0["annihilation_t"]) / r2_p0["annihilation_t"],
        "box_shift_C1_min_sep_rel": abs(r3_c1["min_sep"] - r1_c1["min_sep"]) / r1_c1["min_sep"],
        "grid_shift_C1_min_sep_rel": abs(r2_c1["min_sep"] - r1_c1["min_sep"]) / r2_c1["min_sep"],
        "box_shift_C1_final_sep_rel": abs(r3_c1["final_sep"] - r1_c1["final_sep"]) / r1_c1["final_sep"],
        "grid_shift_C1_final_sep_rel": abs(r2_c1["final_sep"] - r1_c1["final_sep"]) / r2_c1["final_sep"],
    }
    assert checks["box_shift_P0_annih_t"] < 1e-9
    assert checks["grid_shift_P0_annih_t_rel"] < 0.02
    assert checks["box_shift_C1_min_sep_rel"] < 1e-4
    assert checks["grid_shift_C1_min_sep_rel"] < 0.02

    return {
        "task": "M13.3",
        "backend": data["backend"],
        "params": data["params"],
        "magnetic_unit_test": mag,
        "dt_check": dt_chk,
        "cross_checks": checks,
        "arms": recomputed,
    }


def make_figure(data: dict, out_png: Path) -> None:
    runs = data["runs"]
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.8), dpi=160)
    fig.suptitle("M13.3 — 3D Adkins–Nappi Pair Annihilation ($B=+1/-1$) vs. Elastic Repulsion ($B=+1/+1$)", fontsize=13, fontweight="bold")

    # Panel A: Positive baryon charge B_+(t) across annihilation & control arms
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
        if k not in runs:
            continue
        ser = runs[k]["series"]
        ax.plot([x["t"] for x in ser], [x["B_pos"] for x in ser], label=lbl, color=col, linestyle=ls, lw=1.8)
    ax.set_xlabel("Time $t$")
    ax.set_ylabel("Positive Baryon Charge $B_+(t)$")
    ax.set_title("(a) Topological Unwinding ($B_+ \\to 0$) vs. Conservation ($B_+ \\approx 2$)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.8, loc="center right")

    # Panel B: Core vacuum restoration min(phi_0)
    ax = axes[0, 1]
    for k, lbl, col, ls in styles:
        if k not in runs:
            continue
        ser = runs[k]["series"]
        ax.plot([x["t"] for x in ser], [x["phi0_min"] for x in ser], label=lbl, color=col, linestyle=ls, lw=1.8)
    ax.axhline(1.0, color="k", ls=":", lw=0.9, alpha=0.5)
    ax.axhline(-1.0, color="k", ls=":", lw=0.9, alpha=0.5)
    ax.set_xlabel("Time $t$")
    ax.set_ylabel("$\\min_x \\phi_0(x,t)$")
    ax.set_title("(b) Core Vacuum Restoration ($-1 \\to +1$) vs. Core Persistence")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.8, loc="lower right")

    # Panel C: Radiative Energy Conversion H_int(t)/H_0 and E_abs(t)/H_0
    ax = axes[1, 0]
    for k, lbl, col in [("R2_P0", "R2 P0 ($120^3$, rest)", "#d62728"), ("R2_P1", "R2 P1 ($120^3$, $v_0=0.25$)", "#8c564b"), ("R2_C1", "R2 C1 ($B=+1/+1$)", "#17becf")]:
        if k not in runs:
            continue
        ser = runs[k]["series"]
        H0 = ser[0]["H_tot"]
        ts = [x["t"] for x in ser]
        ax.plot(ts, [x["H_interior"] / H0 for x in ser], color=col, lw=1.9, label=f"{lbl}: $H_{{\\mathrm{{int}}}}/H_0$")
        ax.plot(ts, [x["E_abs"] / H0 for x in ser], color=col, ls="--", lw=1.5, label=f"{lbl}: $E_{{\\mathrm{{abs}}}}/H_0$")
    ax.set_xlabel("Time $t$")
    ax.set_ylabel("Fraction of Initial Energy $H_0$")
    ax.set_title("(c) Annihilation Radiation Outflow vs. Bound Elastic Scatter")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.5, loc="center right")

    # Panel D: B=+1/+1 Repulsive Bounce Separation z_R - z_L across R1, R2, R3
    ax = axes[1, 1]
    for k, lbl, col, ls in [
        ("R1_C1", "R1 C1 ($80^3, L=10$)", "#1f77b4", "-"),
        ("R2_C1", "R2 C1 ($120^3, L=10$)", "#d62728", "--"),
        ("R3_C1", "R3 C1 ($112^3, L=14$)", "#2ca02c", ":"),
    ]:
        if k not in runs:
            continue
        ser = runs[k]["series"]
        pts = [(x["t"], x["z_R"] - x["z_L"]) for x in ser if x["z_L"] is not None and x["z_R"] is not None]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], label=lbl, color=col, ls=ls, lw=2.0)
    ax.set_xlabel("Time $t$")
    ax.set_ylabel("Soliton Separation $z_R(t) - z_L(t)$")
    ax.set_title("(d) $B=+1/+1$ Repulsive Control: Mesh & Box Convergence")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5, loc="upper left")

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_png)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--summary-out", type=Path, required=True)
    ap.add_argument("--plot-out", type=Path, required=True)
    args = ap.parse_args()

    data = json.loads(args.input.read_text(encoding="utf-8"))
    summary = verify_and_summarize(data)
    args.summary_out.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    make_figure(data, args.plot_out)
    print(f"[PASS] Verified all {len(summary['arms'])} M13.3 arms from raw series; wrote {args.summary_out} and {args.plot_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
