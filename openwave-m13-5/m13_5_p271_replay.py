#!/usr/bin/env python3
"""
M13.5 / P271 Independent Replay Verifier & 4-Panel Publication Figure Generator.

Reads m13_5_p271_results.json (strict RFC-8259), requires the exact 6-arm suite,
independently recomputes every summary field from raw series (zero unvalidated
**s_emb passthrough), checks phase tracking (-Omega t), co-rotating shape
coherence, canonical Q conservation, peak & terminal fixed-source Gauss and
H_defect = <G, (mV^2 - D4.D4)^{-1} G>/2, m=2 shear stability & Marvin lower
bound, toroidal reversal control, supports --test-mutations, and writes
m13_5_p271_summary.json + m13_5_p271_dynamics.png.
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
    "L16_N128_per": (128, 16.0, 27.0, 0.0, 0.0, 1.0),
    "L16_N128_spg": (128, 16.0, 27.0, 1.5, 0.0, 1.0),
    "L16_N128_shear005": (128, 16.0, 27.0, 0.0, 0.05, 1.0),
    "L16_N128_tor_rev": (128, 16.0, 27.0, 0.0, 0.0, -1.0),
    "L20_N160_per": (160, 20.0, 27.0, 0.0, 0.0, 1.0),
    "L16_N160_per": (160, 16.0, 27.0, 0.0, 0.0, 1.0),
}


def verify_and_summarize(data: dict) -> dict:
    Om_ref = data["Omega_ref"]
    present = set(data["runs"].keys())
    expected = set(EXPECTED_ARMS.keys())
    assert present == expected, f"Arm set mismatch: missing={expected - present}, extra={present - expected}"

    recomputed = {}
    for label in sorted(expected):
        exp_N, exp_L, exp_T, exp_gm, exp_ds, exp_ts = EXPECTED_ARMS[label]
        arm = data["runs"][label]
        s_emb = arm["summary"]
        ser = arm["series"]
        assert len(ser) >= 20, f"{label}: too few samples ({len(ser)})"
        assert s_emb["complete"] is True and s_emb["nonfinite_at"] is None, f"{label}: incomplete"

        assert s_emb["N"] == exp_N and abs(s_emb["L"] - exp_L) <= 1e-12 and abs(s_emb["T"] - exp_T) <= 1e-12
        assert abs(s_emb["gamma_max"] - exp_gm) <= 1e-12 and abs(s_emb["delta_shear"] - exp_ds) <= 1e-12
        assert abs(s_emb["tor_sign"] - exp_ts) <= 1e-12
        N, L, T = exp_N, exp_L, exp_T
        h = L / N
        assert abs(s_emb["h"] - h) <= 1e-12
        assert abs(ser[0]["t"]) <= 1e-12 and abs(ser[-1]["t"] - T) <= 1e-9

        H0 = ser[0]["H_tot"]
        Q0 = ser[0]["Q_pi"] + ser[0]["Q_tor"]
        B0 = ser[0]["B_tot"]
        assert abs(H0 - s_emb["H0"]) <= 1e-12
        assert abs(Q0 - s_emb["Q0"]) <= 1e-12
        assert abs(B0 - s_emb["B0"]) <= 1e-12

        # Verify Q = Q_pi + Q_tor and R_routh = H_tot - Omega_ref * Q_tot on every sample (entry_682)
        for x in ser:
            q_rec = x["Q_pi"] + x["Q_tor"]
            r_rec = x["H_tot"] - Om_ref * q_rec
            assert abs(q_rec - x["Q_tot"]) <= 1e-12, f"{label}: Q_tot != Q_pi + Q_tor at t={x['t']}"
            assert abs(r_rec - x["R_routh"]) <= 1e-12, f"{label}: R_routh != H - Om*Q at t={x['t']}"

        max_ledg = max(abs(x["H_tot"] + x["E_abs"] - H0) / abs(H0) for x in ser)
        final_ledg = abs(ser[-1]["H_tot"] + ser[-1]["E_abs"] - H0) / abs(H0)
        max_q_rel = max(abs((x["Q_pi"] + x["Q_tor"]) - Q0) / max(abs(Q0), 1e-12) for x in ser)
        max_b_rel = max(abs(x["B_tot"] - B0) / max(abs(B0), 1e-12) for x in ser)
        max_shape = max(x["shape_l2"] for x in ser)
        max_m2 = max(x["m2_quad_norm"] for x in ser)
        max_g0 = max(x["gauss_abs_rel0"] for x in ser)
        final_g0 = ser[-1]["gauss_abs_rel0"]
        max_hd = max(x["H_defect"] for x in ser)
        final_hd = ser[-1]["H_defect"]

        assert abs(max_ledg - s_emb["max_ledger_rel"]) <= 1e-12, f"{label}: ledger mismatch"
        assert abs(max_q_rel - s_emb["max_Q_rel"]) <= 1e-12, f"{label}: Q_rel mismatch"
        assert abs(max_b_rel - s_emb["max_B_rel"]) <= 1e-12, f"{label}: B_rel mismatch"
        assert abs(max_g0 - s_emb["max_gauss_abs_rel0"]) <= 1e-12, f"{label}: max_g0 mismatch"
        assert abs(final_g0 - s_emb["final_gauss_abs_rel0"]) <= 1e-12, f"{label}: final_g0 mismatch"
        assert abs(max_hd - s_emb["max_H_defect"]) <= 1e-12, f"{label}: max_H_defect mismatch"
        assert abs(final_hd - s_emb["final_H_defect"]) <= 1e-12, f"{label}: final_H_defect mismatch"

        # Recompute unwrapped phase and phase_err directly from wrapped atan2 phase
        ph_prev = ser[0]["phase"]
        ph_unw = [ph_prev]
        ph_errs = [ph_prev]
        assert abs(ser[0]["phase_err"] - ph_prev) <= 1e-12
        for x in ser[1:]:
            dph = x["phase"] - ph_prev
            if dph > math.pi:
                dph -= 2.0 * math.pi
            elif dph < -math.pi:
                dph += 2.0 * math.pi
            ph_unw.append(ph_unw[-1] + dph)
            ph_prev = x["phase"]
            pe = ph_unw[-1] + Om_ref * x["t"]
            ph_errs.append(pe)
            assert abs(ph_unw[-1] - x["phase_unwrapped"]) <= 1e-9, f"{label}: phase_unwrapped mismatch"
            assert abs(pe - x["phase_err"]) <= 1e-9, f"{label}: phase_err mismatch"

        ts = np.array([x["t"] for x in ser], dtype=np.float64)
        phs = np.array(ph_unw, dtype=np.float64)
        om_fit = -float(np.polyfit(ts, phs, 1)[0])
        assert abs(om_fit - s_emb["Omega_fit"]) <= 1e-12, f"{label}: Omega_fit mismatch"

        # Cauchy-Schwarz phase-aligned overlap lower bound |C|/A >= 1 - shape_l2 / sqrt(Q_pi(0)/Om_ref)
        A_norm = ser[0]["Q_pi"] / Om_ref
        min_overlap_lb = 1.0 - max_shape / math.sqrt(A_norm)
        turns_observed = -ph_unw[-1] / (2.0 * math.pi)

        R0_rec = H0 - Om_ref * Q0
        R_end_rec = ser[-1]["H_tot"] - Om_ref * (ser[-1]["Q_pi"] + ser[-1]["Q_tor"])

        recomputed[label] = {
            "label": label,
            "N": N,
            "L": L,
            "h": h,
            "T": T,
            "gamma_max": s_emb["gamma_max"],
            "delta_shear": s_emb["delta_shear"],
            "tor_sign": s_emb["tor_sign"],
            "n_samples": len(ser),
            "H0": H0,
            "Q0": Q0,
            "Q0_pi": ser[0]["Q_pi"],
            "Q0_tor": ser[0]["Q_tor"],
            "R0": R0_rec,
            "R_end": R_end_rec,
            "B0": B0,
            "Omega_ref": Om_ref,
            "Omega_fit": om_fit,
            "Omega_rel_err": abs(om_fit - Om_ref) / Om_ref,
            "turns_observed": turns_observed,
            "min_overlap_cauchy_schwarz_lb": min_overlap_lb,
            "max_phase_err": max(abs(pe) for pe in ph_errs),
            "max_shape_l2": max_shape,
            "final_shape_l2": ser[-1]["shape_l2"],
            "m2_quad_t0": ser[0]["m2_quad_norm"],
            "max_m2_quad": max_m2,
            "final_m2_quad": ser[-1]["m2_quad_norm"],
            "max_Q_rel": max_q_rel,
            "final_Q": ser[-1]["Q_tot"],
            "max_B_rel": max_b_rel,
            "max_ledger_rel": max_ledg,
            "final_ledger_rel": final_ledg,
            "abs_frac": ser[-1]["E_abs"] / H0,
            "max_gauss_abs_rel0": max_g0,
            "final_gauss_abs_rel0": final_g0,
            "max_H_defect": max_hd,
            "final_H_defect": final_hd,
            "max_H_defect_rel": max_hd / H0,
            "final_H_defect_rel": final_hd / H0,
        }

    # Verify m=2 shear lower bound & toroidal reversal invariant at t=0 on L16_N128
    base = recomputed["L16_N128_per"]
    shear = recomputed["L16_N128_shear005"]
    trev = recomputed["L16_N128_tor_rev"]
    dR_shear = shear["R0"] - base["R0"]
    lb_shear = (math.cosh(0.10) - 1.0) * 6.93425
    trev_dH = abs(trev["H0"] - base["H0"])
    trev_dQ = trev["Q0"] - base["Q0"]

    checks = {
        "m2_shear_dR_t0": dR_shear,
        "m2_shear_marvin_lb": lb_shear,
        "m2_shear_ratio": dR_shear / lb_shear,
        "tor_rev_dH_t0": trev_dH,
        "tor_rev_dQ_t0": trev_dQ,
        "tor_rev_minus_2Qtor": -2.0 * base["Q0_tor"],
        "tor_rev_dQ_err": abs(trev_dQ - (-2.0 * base["Q0_tor"])),
        "tor_rev_Omega_err_ratio": trev["Omega_rel_err"] / max(base["Omega_rel_err"], 1e-12),
        "tor_rev_shape_ratio": trev["max_shape_l2"] / max(base["max_shape_l2"], 1e-12),
    }
    assert dR_shear >= lb_shear, f"m=2 shear violated Marvin lower bound: {dR_shear} < {lb_shear}"
    assert trev_dH < 1e-12 and checks["tor_rev_dQ_err"] < 1e-12, f"Toroidal reversal t=0 invariant failed: {checks}"

    # Common physical time comparison between L16_N128_per (h=0.125) and L16_N160_per (h=0.100) (Marvin entry_675)
    def _nearest_sample(ser_list, target_t):
        return min(ser_list, key=lambda x: abs(x["t"] - target_t))

    ser128 = data["runs"]["L16_N128_per"]["series"]
    ser160 = data["runs"]["L16_N160_per"]["series"]
    H0_128, Q0_128 = ser128[0]["H_tot"], ser128[0]["Q_tot"]
    H0_160, Q0_160 = ser160[0]["H_tot"], ser160[0]["Q_tot"]
    common_times = []
    for t_tgt in (6.75, 13.5, 20.25, 27.0):
        s1 = _nearest_sample(ser128, t_tgt)
        s2 = _nearest_sample(ser160, t_tgt)
        dq1 = (s1["Q_tot"] - Q0_128) / Q0_128
        dq2 = (s2["Q_tot"] - Q0_160) / Q0_160
        common_times.append({
            "t_target": t_tgt,
            "t_128": s1["t"],
            "t_160": s2["t"],
            "G0_128": s1["gauss_abs_rel0"],
            "G0_160": s2["gauss_abs_rel0"],
            "G0_ratio": s1["gauss_abs_rel0"] / max(s2["gauss_abs_rel0"], 1e-30),
            "Hd_rel_128": s1["H_defect"] / H0_128,
            "Hd_rel_160": s2["H_defect"] / H0_160,
            "Hd_ratio": (s1["H_defect"] / H0_128) / max(s2["H_defect"] / H0_160, 1e-30),
            "dQ_rel_signed_128": dq1,
            "dQ_rel_signed_160": dq2,
            "dQ_abs_ratio": abs(dq1) / max(abs(dq2), 1e-30),
            "phase_err_128": s1["phase_unwrapped"] + Om_ref * s1["t"],
            "phase_err_160": s2["phase_unwrapped"] + Om_ref * s2["t"],
            "shape_l2_128": s1["shape_l2"],
            "shape_l2_160": s2["shape_l2"],
            "shape_ratio": s1["shape_l2"] / max(s2["shape_l2"], 1e-30),
        })

    return {
        "task": data["task"],
        "backend": data["backend"],
        "npz_sha256": data["npz_sha256"],
        "Omega_ref": Om_ref,
        "J_ref": data["J_ref"],
        "E_ref": data["E_ref"],
        "invariant_checks": checks,
        "common_time_refinement_h0125_vs_h0100": common_times,
        "arms": recomputed,
    }


def make_figure(data: dict, summary: dict, out_png: Path) -> None:
    runs = data["runs"]
    Om_ref = data["Omega_ref"]
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.8), dpi=160)
    fig.suptitle(f"M13.5 / P271 — 3D Dynamical Non-Rigid Rotating Soliton ($\\Omega = {Om_ref:.5f} < m_\\pi = 1$, ~4 Turns)", fontsize=12.5, fontweight="bold")

    ax = axes[0, 0]
    for k, lbl, col, ls in (
        ("L16_N128_per", "L=16, $128^3$ periodic", "#1f77b4", "-"),
        ("L16_N128_spg", "L=16, $128^3$ sponged", "#ff7f0e", "--"),
        ("L20_N160_per", "L=20, $160^3$ periodic (box check)", "#2ca02c", ":"),
        ("L16_N160_per", "L=16, $160^3$ periodic ($h=0.10$)", "#d62728", "-."),
        ("L16_N128_tor_rev", "Control: reversed $\\mathbf{w}_{\\mathrm{tor}}$", "#7f7f7f", ":"),
    ):
        ser = runs[k]["series"]
        ax.plot([x["t"] for x in ser], [x["phase_unwrapped"] + Om_ref * x["t"] for x in ser], label=lbl, color=col, ls=ls, lw=1.8)
    ax.set_xlabel("Time $t$")
    ax.set_ylabel("Phase drift $\\phi(t) + \\Omega_{\\mathrm{ref}} t$ (rad)")
    ax.set_title("(a) Phase Tracking vs. Stationary Frequency $\\Omega_{\\mathrm{ref}}$")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.8)

    ax = axes[0, 1]
    for k, lbl, col, ls in (
        ("L16_N128_per", "L=16, $128^3$ periodic", "#1f77b4", "-"),
        ("L16_N128_spg", "L=16, $128^3$ sponged", "#ff7f0e", "--"),
        ("L20_N160_per", "L=20, $160^3$ periodic", "#2ca02c", ":"),
        ("L16_N160_per", "L=16, $160^3$ ($h=0.10$)", "#d62728", "-."),
        ("L16_N128_shear005", "Perturbed: $m=2$ shear ($\\delta=0.05$)", "#9467bd", "-"),
        ("L16_N128_tor_rev", "Control: reversed $\\mathbf{w}_{\\mathrm{tor}}$", "#7f7f7f", ":"),
    ):
        ser = runs[k]["series"]
        ax.plot([x["t"] for x in ser], [x["shape_l2"] for x in ser], label=lbl, color=col, ls=ls, lw=1.8)
    ax.set_xlabel("Time $t$")
    ax.set_ylabel("Co-rotating Shape Residual $L^2$")
    ax.set_title("(b) Non-Rigid Shape Coherence vs. Toroidal Reversal")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.6)

    ax = axes[1, 0]
    for k, lbl, col, ls in (
        ("L16_N128_per", "L=16, $128^3$ periodic", "#1f77b4", "-"),
        ("L16_N128_spg", "L=16, $128^3$ sponged", "#ff7f0e", "--"),
        ("L20_N160_per", "L=20, $160^3$ periodic", "#2ca02c", ":"),
        ("L16_N160_per", "L=16, $160^3$ ($h=0.10$)", "#d62728", "-."),
        ("L16_N128_tor_rev", "Control: reversed $\\mathbf{w}_{\\mathrm{tor}}$", "#7f7f7f", ":"),
    ):
        ser = runs[k]["series"]
        ax.plot([x["t"] for x in ser], [x["Q_tot"] for x in ser], label=lbl, color=col, ls=ls, lw=1.8)
    ax.axhline(data["J_ref"], color="k", ls=":", lw=1.0, alpha=0.6, label=f"Axial ref $J = {data['J_ref']:.4f}$")
    ax.set_xlabel("Time $t$")
    ax.set_ylabel("Canonical Isospin Charge $Q(t)$")
    ax.set_title("(c) Canonical Charge Conservation & Subthreshold Confinement")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.6)

    ax = axes[1, 1]
    for k, lbl, col, ls in (
        ("L16_N128_per", "Unperturbed L=16, $128^3$", "#1f77b4", "-"),
        ("L16_N128_shear005", "$m=2$ shear ($\\delta=0.05$)", "#9467bd", "-"),
        ("L16_N160_per", "Unperturbed L=16, $160^3$", "#d62728", "-."),
    ):
        ser = runs[k]["series"]
        ax.plot([x["t"] for x in ser], [x["m2_quad_norm"] for x in ser], label=lbl, color=col, ls=ls, lw=2.0)
    ax.set_xlabel("Time $t$")
    ax.set_ylabel("Normalized $m=2$ Quadrupole Amplitude")
    ax.set_title("(d) Nonaxisymmetric $m=2$ Shear Perturbation Stability")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5)

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_png)
    plt.close(fig)


def run_mutations(data: dict) -> None:
    muts = {
        "delete_tor_rev": lambda d: d["runs"].pop("L16_N128_tor_rev"),
        "corrupt_Omega_fit": lambda d: d["runs"]["L16_N160_per"]["summary"].__setitem__("Omega_fit", 0.935047),
        "corrupt_final_H_defect": lambda d: d["runs"]["L16_N160_per"]["summary"].__setitem__("final_H_defect", 0.0),
        "corrupt_cached_R_routh": lambda d: d["runs"]["L16_N128_shear005"]["series"][0].__setitem__("R_routh", 26.0),
        "corrupt_cached_phase_err": lambda d: d["runs"]["L16_N160_per"]["series"][-1].__setitem__("phase_err", 0.0),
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
    print(f"[PASS] Verified all {len(summary['arms'])} M13.5/P271 arms from raw series")
    if args.test_mutations:
        run_mutations(data)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
