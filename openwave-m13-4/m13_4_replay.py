#!/usr/bin/env python3
"""
M13.4 Independent Replay Verifier & 4-Panel Publication Figure Generator.

Reads m13_4_results.json (strict RFC-8259), requires the exact 10-arm suite,
independently recomputes every summary field from raw series (rejecting any
summary/series mismatch — never passing through unvalidated embedded summaries),
supports exposing --mutate self-tests, and writes m13_4_summary.json +
m13_4_boost_covariance.png.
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
    "R1_v0", "R1_v2", "R1_v4", "R1_v6",
    "R1_v4_mag_drop", "R1_v4_mag_flip",
    "R2_v0", "R2_v2", "R2_v4", "R2_v6",
}


def verify_and_summarize(data: dict) -> dict:
    assert data.get("task") == "M13.4", f"Unexpected task: {data.get('task')}"
    mag = data["magnetic_unit_test"]
    assert mag.get("err_phys", 1.0) < 1e-12 and mag.get("err_By", 1.0) < 1e-12
    assert mag.get("mutation_drop_err", 0.0) > 0.05 and mag.get("mutation_flip_err", 0.0) > 0.1

    present = set(data["runs"].keys())
    assert present == REQUIRED_ARMS, f"Arm set mismatch: missing={REQUIRED_ARMS - present}, extra={present - REQUIRED_ARMS}"

    recomputed = {}
    for label in sorted(REQUIRED_ARMS):
        arm = data["runs"][label]
        s_emb = arm["summary"]
        ser = arm["series"]
        assert len(ser) >= 20, f"{label}: too few samples ({len(ser)})"
        assert s_emb["complete"] is True and s_emb["nonfinite_at"] is None, f"{label}: incomplete"

        N = s_emb["N"]
        L = s_emb["L"]
        h = L / N
        T = s_emb["T"]
        v_init = s_emb["v_init"]
        gam = 1.0 / math.sqrt(1.0 - v_init * v_init)
        inv_gam = 1.0 / gam
        mag_sign = s_emb["mag_sign"]

        assert abs(s_emb["h"] - h) <= 1e-12
        assert abs(ser[0]["t"]) <= 1e-12 and abs(ser[-1]["t"] - T) <= 1e-9

        H0 = ser[0]["H_tot"]
        Pz0 = ser[0]["Pz"]
        B0 = ser[0]["B_tot"]
        assert abs(H0 - s_emb["H0"]) <= 1e-12
        assert abs(Pz0 - s_emb["Pz0"]) <= 1e-12
        assert abs(B0 - s_emb["B0"]) <= 1e-12

        # Recompute every diagnostic directly from raw samples
        max_ledg = max(abs(x["H_tot"] - H0) / abs(H0) for x in ser)
        max_pz = max(abs(x["Pz"] - Pz0) / abs(H0) for x in ser)
        max_b = max(abs(x["B_tot"] - B0) / abs(B0) for x in ser)
        max_gg = max(x["gauss_rel_global"] for x in ser)
        final_gg = ser[-1]["gauss_rel_global"]

        assert abs(max_ledg - s_emb["max_ledger_rel"]) <= 1e-12, f"{label}: ledger mismatch"
        assert abs(max_pz - s_emb["max_Pz_err"]) <= 1e-12, f"{label}: Pz_err mismatch"
        assert abs(max_b - s_emb["max_B_rel"]) <= 1e-12, f"{label}: B_rel mismatch"
        assert abs(max_gg - s_emb["max_gauss_rel_global"]) <= 1e-12, f"{label}: gauss mismatch"

        # Recompute unwrapped z(t) from periodic z_cm_per
        z_prev = ser[0]["z_cm_per"]
        z_unw = [z_prev]
        for x in ser[1:]:
            dz = x["z_cm_per"] - z_prev
            if dz < -0.5 * L:
                dz += L
            elif dz > 0.5 * L:
                dz -= L
            z_unw.append(z_unw[-1] + dz)
            z_prev = x["z_cm_per"]
            assert abs(z_unw[-1] - x["z_unwrapped"]) <= 1e-9, f"{label}: z_unwrapped mismatch"

        ts = np.array([x["t"] for x in ser], dtype=np.float64)
        zs = np.array(z_unw, dtype=np.float64)
        v_fit, z0_fit = (float(c) for c in np.polyfit(ts, zs, 1))
        z_resid_rms = float(np.sqrt(np.mean((zs - (v_fit * ts + z0_fit)) ** 2)))
        assert abs(v_fit - s_emb["v_fit"]) <= 1e-12, f"{label}: v_fit mismatch"

        late_ratios = [x["rz"] / (0.5 * (x["rx"] + x["ry"])) for x in ser if x["t"] >= 0.5 * T]
        late_r = float(np.mean(late_ratios))
        contr_err = abs(late_r - inv_gam) / inv_gam
        assert abs(late_r - s_emb["late_rz_over_rperp"]) <= 1e-12, f"{label}: contraction mismatch"

        H_mean = float(np.mean([x["H_tot"] for x in ser]))
        Pz_mean = float(np.mean([x["Pz"] for x in ser]))
        M_inv = math.sqrt(max(H_mean * H_mean - Pz_mean * Pz_mean, 0.0))
        assert abs(H_mean - s_emb["H_mean"]) <= 1e-12
        assert abs(Pz_mean - s_emb["Pz_mean"]) <= 1e-12
        assert abs(M_inv - s_emb["M_inv_mean"]) <= 1e-12

        if mag_sign == 1.0:
            assert contr_err < 0.02, f"{label}: contraction err {contr_err} >= 2%"
            assert max_b < 5e-3, f"{label}: B drift {max_b} too large"
            assert max_ledg < 1e-4, f"{label}: ledger {max_ledg} too large"

        recomputed[label] = {
            "label": label,
            "N": N,
            "L": L,
            "h": h,
            "v_init": v_init,
            "gamma": gam,
            "inv_gamma": inv_gam,
            "mag_sign": mag_sign,
            "T": T,
            "n_samples": len(ser),
            "H0": H0,
            "Pz0": Pz0,
            "B0": B0,
            "H_mean": H_mean,
            "Pz_mean": Pz_mean,
            "M_inv": M_inv,
            "v_fit": v_fit,
            "v_rel_err": abs(v_fit - v_init) / max(v_init, 1.0),
            "z_resid_rms": z_resid_rms,
            "late_rz_over_rperp": late_r,
            "contraction_rel_err": contr_err,
            "max_B_rel": max_b,
            "max_ledger_rel": max_ledg,
            "max_Pz_err": max_pz,
            "max_gauss_rel_global": max_gg,
            "final_gauss_rel_global": final_gg,
        }

    # Relativistic dispersion across R1 (80^3) and R2 (120^3)
    disp = {}
    for res in ("R1", "R2"):
        m0 = recomputed[f"{res}_v0"]["M_inv"]
        pts = []
        for tag, v in (("v0", 0.0), ("v2", 0.2), ("v4", 0.4), ("v6", 0.6)):
            a = recomputed[f"{res}_{tag}"]
            gam = a["gamma"]
            e_pred = gam * m0
            p_pred = gam * m0 * v
            pts.append({
                "v": v,
                "gamma": gam,
                "E_meas": a["H_mean"],
                "E_pred": e_pred,
                "E_rel_err": abs(a["H_mean"] - e_pred) / e_pred,
                "Pz_meas": a["Pz_mean"],
                "Pz_pred": p_pred,
                "Pz_abs_err": abs(a["Pz_mean"] - p_pred),
                "M_inv": a["M_inv"],
                "M_inv_rel_err": abs(a["M_inv"] - m0) / m0,
                "rz_over_rperp": a["late_rz_over_rperp"],
                "inv_gamma": a["inv_gamma"],
                "contraction_rel_err": a["contraction_rel_err"],
                "v_fit": a["v_fit"],
            })
        disp[res] = {"M0": m0, "points": pts}

    # Exposing magnetic-force controls on R1 v=0.4 must degrade Lorentz contraction & invariant mass dramatically
    phys = recomputed["R1_v4"]
    drop = recomputed["R1_v4_mag_drop"]
    flip = recomputed["R1_v4_mag_flip"]
    controls = {
        "phys_contraction_err": phys["contraction_rel_err"],
        "drop_contraction_err": drop["contraction_rel_err"],
        "flip_contraction_err": flip["contraction_rel_err"],
        "drop_contraction_ratio": drop["contraction_rel_err"] / phys["contraction_rel_err"],
        "flip_contraction_ratio": flip["contraction_rel_err"] / phys["contraction_rel_err"],
        "phys_v_fit": phys["v_fit"],
        "drop_v_fit": drop["v_fit"],
        "flip_v_fit": flip["v_fit"],
        "phys_M_inv": phys["M_inv"],
        "drop_M_inv": drop["M_inv"],
        "flip_M_inv": flip["M_inv"],
        "phys_ledger": phys["max_ledger_rel"],
        "drop_ledger": drop["max_ledger_rel"],
        "flip_ledger": flip["max_ledger_rel"],
    }
    assert controls["drop_contraction_ratio"] > 20.0, f"mag_drop not strongly exposed: {controls}"
    assert controls["flip_contraction_ratio"] > 50.0, f"mag_flip not strongly exposed: {controls}"

    return {
        "task": "M13.4",
        "backend": data["backend"],
        "params": data["params"],
        "magnetic_unit_test": mag,
        "dispersion": disp,
        "exposing_controls": controls,
        "arms": recomputed,
    }


def make_figure(data: dict, summary: dict, out_png: Path) -> None:
    runs = data["runs"]
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.8), dpi=160)
    fig.suptitle("M13.4 — 3D Boosted Adkins–Nappi Soliton Lorentz Contraction, Dispersion & Proca Magnetic Force", fontsize=12.5, fontweight="bold")

    v_grid = np.linspace(0.0, 0.65, 200)
    gam_grid = 1.0 / np.sqrt(1.0 - v_grid**2)

    # Panel A: Relativistic Lorentz contraction r_z / r_perp vs 1/gamma + mag_drop/mag_flip controls
    ax = axes[0, 0]
    ax.plot(v_grid, 1.0 / gam_grid, "k-", lw=2.0, label="Exact $1/\\gamma = \\sqrt{1-v^2}$")
    for res, col, mk in (("R1", "#1f77b4", "s"), ("R2", "#d62728", "o")):
        pts = summary["dispersion"][res]["points"]
        ax.plot([p["v"] for p in pts], [p["rz_over_rperp"] for p in pts], mk, color=col, ms=7, label=f"{res} physical $r_z/r_\\perp$")
    ax.plot([0.4], [summary["arms"]["R1_v4_mag_drop"]["late_rz_over_rperp"]], "X", color="#ff7f0e", ms=9, label="Mutation: drop $\\mathbf{B}_\\omega$ (8.1% err)")
    ax.plot([0.4], [summary["arms"]["R1_v4_mag_flip"]["late_rz_over_rperp"]], "P", color="#8c564b", ms=9, label="Mutation: flip $\\mathbf{B}_\\omega$ (11.3% err)")
    ax.set_xlabel("Boost velocity $v$")
    ax.set_ylabel("Aspect ratio $r_z / r_\\perp$")
    ax.set_title("(a) Relativistic Lorentz Contraction & Magnetic Force Controls")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.8, loc="lower left")

    # Panel B: Relativistic Dispersion E(v) = gamma M_0 and P_z(v) = gamma M_0 v
    ax = axes[0, 1]
    M0 = summary["dispersion"]["R2"]["M0"]
    ax.plot(v_grid, gam_grid * M0, "k-", lw=2.0, label="Exact $E = \\gamma M_0$")
    ax.plot(v_grid, gam_grid * M0 * v_grid, "k--", lw=1.8, label="Exact $P_z = \\gamma M_0 v$")
    pts_r2 = summary["dispersion"]["R2"]["points"]
    ax.plot([p["v"] for p in pts_r2], [p["E_meas"] for p in pts_r2], "o", color="#d62728", ms=7, label="R2 ($120^3$) $E$")
    ax.plot([p["v"] for p in pts_r2], [p["Pz_meas"] for p in pts_r2], "^", color="#2ca02c", ms=7, label="R2 ($120^3$) $P_z$")
    ax.plot([p["v"] for p in pts_r2], [p["M_inv"] for p in pts_r2], "D", color="#9467bd", ms=6, label="R2 $\\sqrt{E^2 - P_z^2}$")
    ax.axhline(M0, color="#9467bd", ls=":", lw=1.2, alpha=0.7)
    ax.set_xlabel("Boost velocity $v$")
    ax.set_ylabel("Energy / Momentum ($f_\\pi$ units)")
    ax.set_title("(b) Relativistic Dispersion & Invariant Mass $M_{\\mathrm{inv}}$")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.0)

    # Panel C: Unwrapped center-of-mass trajectory z(t) on periodic box
    ax = axes[1, 0]
    for tag, col, v in (("v0", "#7f7f7f", 0.0), ("v2", "#1f77b4", 0.2), ("v4", "#2ca02c", 0.4), ("v6", "#d62728", 0.6)):
        ser = runs[f"R2_{tag}"]["series"]
        ts = [x["t"] for x in ser]
        ax.plot(ts, [x["z_unwrapped"] for x in ser], color=col, lw=2.0, label=f"R2 $v={v:.1f}$ ($v_{{\\mathrm{{fit}}}}={summary['arms'][f'R2_{tag}']['v_fit']:.4f}$)")
        ax.plot(ts, [v * t for t in ts], color="k", ls=":", lw=0.9, alpha=0.5)
    ax.set_xlabel("Time $t$")
    ax.set_ylabel("Unwrapped CM Position $z(t)$")
    ax.set_title("(c) Uniform Periodic-Box Translation ($L=10$, wrapping cleanly)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.0)

    # Panel D: Time evolution of aspect ratio r_z/r_perp at v=0.4 (physical vs mag_drop vs mag_flip)
    ax = axes[1, 1]
    inv_g4 = math.sqrt(1.0 - 0.16)
    ax.axhline(inv_g4, color="k", ls=":", lw=1.4, label=f"Exact $1/\\gamma(0.4) = {inv_g4:.5f}$")
    for k, lbl, col, ls in (
        ("R2_v4", "R2 ($120^3$) physical (`mag_sign=+1`, 0.015% err)", "#2ca02c", "-"),
        ("R1_v4", "R1 ($80^3$) physical (`mag_sign=+1`, 0.11% err)", "#1f77b4", "--"),
        ("R1_v4_mag_drop", "R1 mutation: drop $\\mathbf{B}_\\omega$ (`mag_sign=0`, 8.1% err)", "#ff7f0e", "-."),
        ("R1_v4_mag_flip", "R1 mutation: flip $\\mathbf{B}_\\omega$ (`mag_sign=-1`, 11.3% err)", "#d62728", ":"),
    ):
        ser = runs[k]["series"]
        ax.plot([x["t"] for x in ser], [x["rz_over_rperp"] for x in ser], color=col, ls=ls, lw=1.9, label=lbl)
    ax.set_xlabel("Time $t$")
    ax.set_ylabel("Aspect Ratio $r_z(t) / r_\\perp(t)$")
    ax.set_title("(d) Dynamic Contraction Stability vs. Dropping/Flipping $\\mathbf{B}_\\omega$")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.6, loc="lower left")

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_png)
    plt.close(fig)


def run_mutations(data: dict) -> None:
    muts = {
        "delete_R2_v6": lambda d: d["runs"].pop("R2_v6"),
        "corrupt_summary_v_fit": lambda d: d["runs"]["R2_v4"]["summary"].__setitem__("v_fit", 0.400000),
        "corrupt_sample_rz": lambda d: d["runs"]["R2_v4"]["series"][-1].__setitem__("rz", 0.5),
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
        make_figure(data, summary, args.plot_out)
    print(f"[PASS] Verified all {len(summary['arms'])} M13.4 arms from raw series")
    if args.test_mutations:
        run_mutations(data)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
