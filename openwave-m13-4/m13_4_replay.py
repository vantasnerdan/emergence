#!/usr/bin/env python3
"""
M13.4 Independent Replay Verifier & 4-Panel Publication Figure Generator.

Reads m13_4_results.json (strict RFC-8259), enforces the exact 10-arm suite
AND matches each arm's declared (N, L, T, v_init, mag_sign) parameters against
EXPECTED_ARMS (preventing drop/flip swap attribution errors), recomputes every
summary field directly from raw series (never passing through unvalidated
**s_emb fields), validates every cached rz_over_rperp sample against
2*rz/(rx+ry), reports both late-mean AND pointwise worst-sampled contraction &
invariant-mass errors plus transverse vs. longitudinal widths, derives plot
labels dynamically from recomputed metrics, supports --test-mutations, and
writes m13_4_summary.json + m13_4_boost_covariance.png.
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

EXPECTED_ARMS = {
    "R1_v0": (80, 10.0, 15.0, 0.0, 1.0),
    "R1_v2": (80, 10.0, 15.0, 0.2, 1.0),
    "R1_v4": (80, 10.0, 15.0, 0.4, 1.0),
    "R1_v6": (80, 10.0, 15.0, 0.6, 1.0),
    "R1_v4_mag_drop": (80, 10.0, 15.0, 0.4, 0.0),
    "R1_v4_mag_flip": (80, 10.0, 15.0, 0.4, -1.0),
    "R2_v0": (120, 10.0, 15.0, 0.0, 1.0),
    "R2_v2": (120, 10.0, 15.0, 0.2, 1.0),
    "R2_v4": (120, 10.0, 15.0, 0.4, 1.0),
    "R2_v6": (120, 10.0, 15.0, 0.6, 1.0),
}


def verify_and_summarize(data: dict) -> dict:
    assert data.get("task") == "M13.4", f"Unexpected task: {data.get('task')}"
    mag = data["magnetic_unit_test"]
    assert mag.get("err_phys", 1.0) < 1e-12 and mag.get("err_By", 1.0) < 1e-12
    assert abs(mag["computed_F_proj"] - mag["expected_F_proj"]) < 1e-12
    assert mag.get("mutation_drop_err", 0.0) > 0.05 and mag.get("mutation_flip_err", 0.0) > 0.1

    present = set(data["runs"].keys())
    expected = set(EXPECTED_ARMS.keys())
    assert present == expected, f"Arm set mismatch: missing={expected - present}, extra={present - expected}"

    recomputed = {}
    for label in sorted(expected):
        exp_N, exp_L, exp_T, exp_v, exp_ms = EXPECTED_ARMS[label]
        arm = data["runs"][label]
        s_emb = arm["summary"]
        ser = arm["series"]
        assert len(ser) >= 20, f"{label}: too few samples ({len(ser)})"
        assert s_emb["complete"] is True and s_emb["nonfinite_at"] is None, f"{label}: incomplete"

        # Match declared arm parameters strictly (prevents drop/flip swap attribution)
        assert s_emb["N"] == exp_N, f"{label}: N mismatch"
        assert abs(s_emb["L"] - exp_L) <= 1e-12, f"{label}: L mismatch"
        assert abs(s_emb["T"] - exp_T) <= 1e-12, f"{label}: T mismatch"
        assert abs(s_emb["v_init"] - exp_v) <= 1e-12, f"{label}: v_init mismatch"
        assert abs(s_emb["mag_sign"] - exp_ms) <= 1e-12, f"{label}: mag_sign mismatch"

        N, L, T, v_init, mag_sign = exp_N, exp_L, exp_T, exp_v, exp_ms
        h = L / N
        gam = 1.0 / math.sqrt(1.0 - v_init * v_init)
        inv_gam = 1.0 / gam

        assert abs(s_emb["h"] - h) <= 1e-12
        assert abs(ser[0]["t"]) <= 1e-12 and abs(ser[-1]["t"] - T) <= 1e-9

        H0 = ser[0]["H_tot"]
        Pz0 = ser[0]["Pz"]
        B0 = ser[0]["B_tot"]
        assert abs(H0 - s_emb["H0"]) <= 1e-12
        assert abs(Pz0 - s_emb["Pz0"]) <= 1e-12
        assert abs(B0 - s_emb["B0"]) <= 1e-12

        # Verify every cached rz_over_rperp against raw rx, ry, rz
        ratios_all = []
        rperp_late = []
        rz_late = []
        ratios_late = []
        for x in ser:
            rp = 0.5 * (x["rx"] + x["ry"])
            ratio = x["rz"] / rp
            assert abs(ratio - x["rz_over_rperp"]) <= 1e-12, f"{label}: cached rz_over_rperp mismatch at t={x['t']}"
            ratios_all.append((x["t"], ratio))
            if x["t"] >= 0.5 * T:
                rperp_late.append(rp)
                rz_late.append(x["rz"])
                ratios_late.append(ratio)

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

        inv_gam_fit = math.sqrt(max(1.0 - v_fit * v_fit, 0.0))
        late_r = float(np.mean(ratios_late))
        late_rperp = float(np.mean(rperp_late))
        late_rz = float(np.mean(rz_late))
        contr_err_late_vs_vinit = abs(late_r - inv_gam) / inv_gam
        contr_err_late_vs_vfit = abs(late_r - inv_gam_fit) / inv_gam_fit
        max_err_pt = max(ratios_all, key=lambda pr: abs(pr[1] - inv_gam))
        max_contr_err_vs_vinit = abs(max_err_pt[1] - inv_gam) / inv_gam
        min_ratio_pt = min(ratios_all, key=lambda pr: pr[1])
        assert abs(late_r - s_emb["late_rz_over_rperp"]) <= 1e-12, f"{label}: contraction mismatch"

        H_mean = float(np.mean([x["H_tot"] for x in ser]))
        Pz_mean = float(np.mean([x["Pz"] for x in ser]))
        M_inv_mean = math.sqrt(max(H_mean * H_mean - Pz_mean * Pz_mean, 0.0))
        M_inv_samples = [math.sqrt(max(x["H_tot"] ** 2 - x["Pz"] ** 2, 0.0)) for x in ser]
        assert abs(H_mean - s_emb["H_mean"]) <= 1e-12
        assert abs(Pz_mean - s_emb["Pz_mean"]) <= 1e-12
        assert abs(M_inv_mean - s_emb["M_inv_mean"]) <= 1e-12

        if mag_sign == 1.0:
            assert contr_err_late_vs_vinit < 0.02, f"{label}: contraction err {contr_err_late_vs_vinit} >= 2%"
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
            "M_inv_from_means": M_inv_mean,
            "M_inv_min_sampled": min(M_inv_samples),
            "M_inv_max_sampled": max(M_inv_samples),
            "v_fit": v_fit,
            "v_abs_err": abs(v_fit - v_init),
            "v_rel_err": abs(v_fit - v_init) / abs(v_init) if abs(v_init) > 1e-12 else 0.0,
            "z_resid_rms": z_resid_rms,
            "late_rperp": late_rperp,
            "late_rz": late_rz,
            "late_rz_over_rperp": late_r,
            "contraction_late_err_vs_vinit": contr_err_late_vs_vinit,
            "contraction_late_err_vs_vfit": contr_err_late_vs_vfit,
            "contraction_max_sampled_err_vs_vinit": max_contr_err_vs_vinit,
            "contraction_max_sampled_err_t": max_err_pt[0],
            "min_rz_over_rperp": min_ratio_pt[1],
            "min_rz_over_rperp_t": min_ratio_pt[0],
            "max_B_rel": max_b,
            "max_ledger_rel": max_ledg,
            "max_Pz_err": max_pz,
            "max_gauss_rel_global": max_gg,
            "final_gauss_rel_global": final_gg,
        }

    # Relativistic dispersion across R1 (80^3) and R2 (120^3)
    disp = {}
    for res in ("R1", "R2"):
        m0 = recomputed[f"{res}_v0"]["M_inv_from_means"]
        pts = []
        for tag, v in (("v0", 0.0), ("v2", 0.2), ("v4", 0.4), ("v6", 0.6)):
            a = recomputed[f"{res}_{tag}"]
            gam = a["gamma"]
            e_pred = gam * m0
            p_pred = gam * m0 * v
            m_worst_rel = max(abs(a["M_inv_min_sampled"] - m0), abs(a["M_inv_max_sampled"] - m0)) / m0
            pts.append({
                "v": v,
                "gamma": gam,
                "E_meas": a["H_mean"],
                "E_pred": e_pred,
                "E_rel_err": abs(a["H_mean"] - e_pred) / e_pred,
                "Pz_meas": a["Pz_mean"],
                "Pz_pred": p_pred,
                "Pz_abs_err": abs(a["Pz_mean"] - p_pred),
                "M_inv_from_means": a["M_inv_from_means"],
                "M_inv_means_rel_err": abs(a["M_inv_from_means"] - m0) / m0,
                "M_inv_worst_sampled_rel_err": m_worst_rel,
                "rz_over_rperp": a["late_rz_over_rperp"],
                "inv_gamma": a["inv_gamma"],
                "contraction_late_err_vs_vinit": a["contraction_late_err_vs_vinit"],
                "contraction_late_err_vs_vfit": a["contraction_late_err_vs_vfit"],
                "contraction_max_sampled_err_vs_vinit": a["contraction_max_sampled_err_vs_vinit"],
                "v_fit": a["v_fit"],
            })
        disp[res] = {"M0": m0, "points": pts}

    # Exposing magnetic-force controls on R1 v=0.4 (transverse broadening + aspect distortion)
    phys = recomputed["R1_v4"]
    drop = recomputed["R1_v4_mag_drop"]
    flip = recomputed["R1_v4_mag_flip"]
    controls = {
        "phys_late_rperp": phys["late_rperp"],
        "drop_late_rperp": drop["late_rperp"],
        "flip_late_rperp": flip["late_rperp"],
        "drop_rperp_broadening_rel": (drop["late_rperp"] - phys["late_rperp"]) / phys["late_rperp"],
        "flip_rperp_broadening_rel": (flip["late_rperp"] - phys["late_rperp"]) / phys["late_rperp"],
        "phys_late_rz": phys["late_rz"],
        "drop_late_rz": drop["late_rz"],
        "flip_late_rz": flip["late_rz"],
        "drop_rz_change_rel": (drop["late_rz"] - phys["late_rz"]) / phys["late_rz"],
        "flip_rz_change_rel": (flip["late_rz"] - phys["late_rz"]) / phys["late_rz"],
        "phys_contraction_err_vinit": phys["contraction_late_err_vs_vinit"],
        "drop_contraction_err_vinit": drop["contraction_late_err_vs_vinit"],
        "flip_contraction_err_vinit": flip["contraction_late_err_vs_vinit"],
        "phys_contraction_err_vfit": phys["contraction_late_err_vs_vfit"],
        "drop_contraction_err_vfit": drop["contraction_late_err_vs_vfit"],
        "flip_contraction_err_vfit": flip["contraction_late_err_vs_vfit"],
        "drop_contraction_ratio": drop["contraction_late_err_vs_vinit"] / phys["contraction_late_err_vs_vinit"],
        "flip_contraction_ratio": flip["contraction_late_err_vs_vinit"] / phys["contraction_late_err_vs_vinit"],
        "drop_min_rz_over_rperp": drop["min_rz_over_rperp"],
        "drop_min_rz_over_rperp_t": drop["min_rz_over_rperp_t"],
    }
    assert controls["drop_rperp_broadening_rel"] > 0.05 and controls["flip_rperp_broadening_rel"] > 0.10
    assert controls["flip_rperp_broadening_rel"] > controls["drop_rperp_broadening_rel"]
    assert controls["drop_contraction_ratio"] > 20.0 and controls["flip_contraction_ratio"] > 50.0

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
    arms = summary["arms"]
    ctrl = summary["exposing_controls"]
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.8), dpi=160)
    fig.suptitle("M13.4 — 3D Boosted Adkins–Nappi Soliton Lorentz Contraction, Dispersion & Proca Magnetic Force", fontsize=12.5, fontweight="bold")

    v_grid = np.linspace(0.0, 0.65, 200)
    gam_grid = 1.0 / np.sqrt(1.0 - v_grid**2)

    # Panel A: Relativistic Lorentz contraction r_z / r_perp vs 1/gamma + mag_drop/mag_flip controls
    ax = axes[0, 0]
    ax.plot(v_grid, 1.0 / gam_grid, "k-", lw=2.0, label="Exact $1/\\gamma = \\sqrt{1-v^2}$")
    for res, col, mk in (("R1", "#1f77b4", "s"), ("R2", "#d62728", "o")):
        pts = summary["dispersion"][res]["points"]
        ax.plot([p["v"] for p in pts], [p["rz_over_rperp"] for p in pts], mk, color=col, ms=7, label=f"{res} physical late mean $r_z/r_\\perp$")
    ax.plot([0.4], [arms["R1_v4_mag_drop"]["late_rz_over_rperp"]], "X", color="#ff7f0e", ms=9,
            label=f"Drop $\\mathbf{{B}}_\\omega$ force ({ctrl['drop_contraction_err_vinit']*100:.2f}% err, +{ctrl['drop_rperp_broadening_rel']*100:.1f}% $r_\\perp$)")
    ax.plot([0.4], [arms["R1_v4_mag_flip"]["late_rz_over_rperp"]], "P", color="#8c564b", ms=9,
            label=f"Flip $\\mathbf{{B}}_\\omega$ force ({ctrl['flip_contraction_err_vinit']*100:.2f}% err, +{ctrl['flip_rperp_broadening_rel']*100:.1f}% $r_\\perp$)")
    ax.set_xlabel("Boost velocity $v$")
    ax.set_ylabel("Aspect ratio $r_z / r_\\perp$")
    ax.set_title("(a) Relativistic Lorentz Contraction & Magnetic Pinch Controls")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.4, loc="lower left")

    # Panel B: Relativistic Dispersion E(v) = gamma M_0 and P_z(v) = gamma M_0 v
    ax = axes[0, 1]
    M0 = summary["dispersion"]["R2"]["M0"]
    ax.plot(v_grid, gam_grid * M0, "k-", lw=2.0, label="Exact $E = \\gamma M_0$")
    ax.plot(v_grid, gam_grid * M0 * v_grid, "k--", lw=1.8, label="Exact $P_z = \\gamma M_0 v$")
    pts_r2 = summary["dispersion"]["R2"]["points"]
    ax.plot([p["v"] for p in pts_r2], [p["E_meas"] for p in pts_r2], "o", color="#d62728", ms=7, label="R2 ($120^3$) $\\langle E\\rangle$")
    ax.plot([p["v"] for p in pts_r2], [p["Pz_meas"] for p in pts_r2], "^", color="#2ca02c", ms=7, label="R2 ($120^3$) $\\langle P_z\\rangle$")
    ax.plot([p["v"] for p in pts_r2], [p["M_inv_from_means"] for p in pts_r2], "D", color="#9467bd", ms=6, label="R2 $\\sqrt{\\langle E\\rangle^2 - \\langle P_z\\rangle^2}$")
    ax.axhline(M0, color="#9467bd", ls=":", lw=1.2, alpha=0.7)
    ax.set_xlabel("Boost velocity $v$")
    ax.set_ylabel("Energy / Momentum ($f_\\pi$ units)")
    ax.set_title("(b) Relativistic Dispersion & Invariant Mass")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.0)

    # Panel C: Unwrapped center-of-mass trajectory z(t) on periodic box
    ax = axes[1, 0]
    for tag, col, v in (("v0", "#7f7f7f", 0.0), ("v2", "#1f77b4", 0.2), ("v4", "#2ca02c", 0.4), ("v6", "#d62728", 0.6)):
        ser = runs[f"R2_{tag}"]["series"]
        ts = [x["t"] for x in ser]
        ax.plot(ts, [x["z_unwrapped"] for x in ser], color=col, lw=2.0, label=f"R2 $v={v:.1f}$ ($v_{{\\mathrm{{fit}}}}={arms[f'R2_{tag}']['v_fit']:.4f}$)")
        ax.plot(ts, [v * t for t in ts], color="k", ls=":", lw=0.9, alpha=0.5)
    ax.set_xlabel("Time $t$")
    ax.set_ylabel("Unwrapped CM Position $z(t)$")
    ax.set_title("(c) Uniform Periodic-Box Translation ($L=10$, wrapping cleanly)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.0)

    # Panel D: Plot 2*rz/(rx+ry) directly (never cached rz_over_rperp), legend from recomputed metrics
    ax = axes[1, 1]
    inv_g4 = math.sqrt(1.0 - 0.16)
    ax.axhline(inv_g4, color="k", ls=":", lw=1.4, label=f"Exact $1/\\gamma(0.4) = {inv_g4:.5f}$")
    for k, prefix, col, ls in (
        ("R2_v4", "R2 ($120^3$) physical (`mag_sign=+1`", "#2ca02c", "-"),
        ("R1_v4", "R1 ($80^3$) physical (`mag_sign=+1`", "#1f77b4", "--"),
        ("R1_v4_mag_drop", "R1 drop $\\mathbf{B}_\\omega$ force (`mag_sign=0`", "#ff7f0e", "-."),
        ("R1_v4_mag_flip", "R1 flip $\\mathbf{B}_\\omega$ force (`mag_sign=-1`", "#d62728", ":"),
    ):
        ser = runs[k]["series"]
        ts = [x["t"] for x in ser]
        ratios = [2.0 * x["rz"] / (x["rx"] + x["ry"]) for x in ser]
        err_pct = arms[k]["contraction_late_err_vs_vinit"] * 100.0
        ax.plot(ts, ratios, color=col, ls=ls, lw=1.9, label=f"{prefix}, {err_pct:.3f}% late err)")
    ax.set_xlabel("Time $t$")
    ax.set_ylabel("Aspect Ratio $2 r_z(t) / (r_x(t) + r_y(t))$")
    ax.set_title("(d) Dynamic Aspect Ratio vs. Dropping/Flipping $\\mathbf{B}_\\omega$ Force")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.3, loc="lower left")

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_png)
    plt.close(fig)


def run_mutations(data: dict) -> None:
    def _swap_drop_flip(d):
        d["runs"]["R1_v4_mag_drop"], d["runs"]["R1_v4_mag_flip"] = (
            d["runs"]["R1_v4_mag_flip"],
            d["runs"]["R1_v4_mag_drop"],
        )

    muts = {
        "delete_R2_v6": lambda d: d["runs"].pop("R2_v6"),
        "swap_drop_and_flip": _swap_drop_flip,
        "corrupt_summary_v_fit": lambda d: d["runs"]["R2_v4"]["summary"].__setitem__("v_fit", 0.400000),
        "corrupt_cached_rz_over_rperp": lambda d: d["runs"]["R2_v4"]["series"][-1].__setitem__("rz_over_rperp", 0.5),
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
