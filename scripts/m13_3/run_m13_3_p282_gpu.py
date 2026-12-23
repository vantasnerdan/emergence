#!/usr/bin/env python3
"""
M13.3 Production GPU Runner (RTX 3070 CuPy) — Pinned v0.2.1 P282 (pi + E_4 + omega) Soliton.

Executes the exact blind pre-registered suite of:
  openwave/xperiments/m13_emergence/research/tasks/m13_3_task_details.md (freeze 607e2f48)

Cases executed:
  - G2 unit tests (synthetic 12^3 ledger, Woodbury, Delta_4 pos identity, O(h^4) F_B + mutations)
  - G2 unsponged dt-halving on R2 A3 (fastest kicked arm) over t in [0, 2] at CFL=0.20 & 0.10
  - R1 (64^3, L=4.0, h=0.0625): A0, A2, A3 (T=18.0), C0 (T=9.0)
  - R2 (96^3, L=4.0, h=0.04167, primary): A0, A1, A2, A3 (T=18.0), C0 (T=9.0), C1_desc (T=9.0)
  - R3 (96^3, L=6.0, h=0.0625): A0, A3 (T=18.0)
  - R_C1 (128^3, L=3.2, h=0.0250, dedicated fine ablation): C1 (T=9.0) + same-grid pure-Skyrme static ref

Outputs strict RFC-8259 JSON files (allow_nan=False) in --out-dir.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import cupy as cp
import numpy as np

from m13_3_p282_physics import (
    CFL_DEFAULT,
    GAMMA_MAX_DEFAULT,
    GW_P282,
    K4_P282,
    M_PI,
    M_V,
    evaluate_common_observables,
    init_arm_numpy,
    rk4_step,
    run_unit_tests,
    solve_1d_static_bvp,
)


def to_numpy(arr) -> np.ndarray:
    return cp.asnumpy(arr)


def evolve_case_gpu(
    case_id: str,
    N: int,
    L: float,
    arm: str,
    T: float,
    k4: float,
    g_w: float,
    prof,
    r0_ref: float,
    H_a0_ref: float | None = None,
    cfl: float = CFL_DEFAULT,
    gamma_max: float = GAMMA_MAX_DEFAULT,
    dt_sample: float | None = None,
    save_phi_times: list[float] | None = None,
) -> tuple[dict[str, Any], dict[float, np.ndarray]]:
    t_wall0 = time.perf_counter()
    h = L / N
    n_steps = int(round(T / (cfl * h)))
    dt = T / n_steps
    if dt_sample is None:
        dt_sample = 0.30 if arm.startswith("A") else 0.15
    every = max(1, int(round(dt_sample / dt)))

    init = init_arm_numpy(N, L, arm, k4, g_w, prof, H_a0_ref=H_a0_ref, gamma_max=gamma_max)
    Phi = cp.asarray(init["Phi"])
    P = cp.asarray(init["P"])
    w0 = cp.asarray(init["w0"])
    w = cp.asarray(init["w"])
    Ew = cp.asarray(init["Ew"])
    gamma = cp.asarray(init["gamma"])
    E_abs = 0.0

    # Match snapshot step indices if requested (e.g. for G2 dt-halving or G6 offline comparison)
    snap_steps: dict[int, float] = {}
    if save_phi_times:
        for ts in save_phi_times:
            st = int(round(ts / dt))
            snap_steps[st] = ts
    saved_phis: dict[float, np.ndarray] = {}

    s0 = evaluate_common_observables(
        0.0, init["Phi"], init["P"], init["w0"], init["w"], init["Ew"], 0.0,
        L, r0_ref, k4, g_w, H0_ref=None, stage_k4v2_max=init["init_meta"]["init_k4_v2_max"],
    )
    H0 = s0["H"]
    series = [s0]
    if 0 in snap_steps:
        saved_phis[snap_steps[0]] = init["Phi"].copy()

    cum_k4v2_max = s0["k4_v2_max_sample"]
    win_k4v2_max = 0.0
    win_pre_norm_max = 0.0
    win_pre_tang_max = 0.0
    finite_ok = math.isfinite(H0)

    for step in range(1, n_steps + 1):
        Phi, P, w0, w, Ew, E_abs, pn, pt, sk = rk4_step(
            cp, Phi, P, w0, w, Ew, E_abs, gamma, h, dt, k4, g_w
        )
        win_k4v2_max = max(win_k4v2_max, sk)
        cum_k4v2_max = max(cum_k4v2_max, sk)
        win_pre_norm_max = max(win_pre_norm_max, pn)
        win_pre_tang_max = max(win_pre_tang_max, pt)

        need_sample = (step % every == 0) or (step == n_steps) or (step in snap_steps)
        if need_sample:
            Phi_np = to_numpy(Phi)
            P_np = to_numpy(P)
            w0_np = to_numpy(w0)
            w_np = to_numpy(w)
            Ew_np = to_numpy(Ew)
            if not (np.all(np.isfinite(Phi_np)) and np.all(np.isfinite(P_np)) and math.isfinite(E_abs)):
                finite_ok = False
                break
            samp = evaluate_common_observables(
                step * dt, Phi_np, P_np, w0_np, w_np, Ew_np, E_abs,
                L, r0_ref, k4, g_w, H0_ref=H0,
                stage_k4v2_max=win_k4v2_max,
                pre_norm_max=win_pre_norm_max,
                pre_tang_max=win_pre_tang_max,
            )
            series.append(samp)
            if step in snap_steps:
                saved_phis[snap_steps[step]] = Phi_np.copy()
            win_k4v2_max = 0.0
            win_pre_norm_max = 0.0
            win_pre_tang_max = 0.0
            if not math.isfinite(samp["H"]):
                finite_ok = False
                break

    wall_s = time.perf_counter() - t_wall0
    late_start = 0.5 * T
    late = [s for s in series if s["t"] >= late_start - 1e-9]
    late_r = [s["r_rms_Bplus"] for s in late if s["r_rms_Bplus"] is not None]
    all_r = [s["r_rms_Bplus"] for s in series if s["r_rms_Bplus"] is not None]

    # Check C0 finite Derrick-collapse crossing time (< 5.0):
    c0_cross_t = None
    c0_cross_reason = None
    B0_init = series[0]["B"]
    for s in series:
        if s["deg"] == [0, 0, 0]:
            c0_cross_t, c0_cross_reason = s["t"], "degree_zero"
            break
        if (s["r_rms_Bplus"] is not None and s["r_rms_E"] is not None
                and s["r_rms_Bplus"] < 0.70 * r0_ref and s["r_rms_E"] < 0.70 * r0_ref):
            c0_cross_t, c0_cross_reason = s["t"], "contraction_0.70"
            break
        if s["B"] < 0.85 * B0_init:
            c0_cross_t, c0_cross_reason = s["t"], "B_loss_0.85"
            break

    summary = {
        "case_id": case_id,
        "N": N,
        "L": L,
        "h": h,
        "arm": arm,
        "T": T,
        "cfl": cfl,
        "dt": dt,
        "n_steps": n_steps,
        "gamma_max": gamma_max,
        "k4": k4,
        "g_w": g_w,
        "wall_s": wall_s,
        "finite_complete": bool(finite_ok and abs(series[-1]["t"] - T) < 1e-9),
        "n_samples": len(series),
        "init_meta": init["init_meta"],
        "H0": H0,
        "H_final": series[-1]["H"],
        "E_abs_final": series[-1]["E_abs"],
        "E_abs_frac": series[-1]["E_abs"] / H0 if H0 > 0 else None,
        "max_ledger_rel": max(s["ledger_rel"] for s in series),
        "B0": B0_init,
        "max_B_rel_drift": max(abs(s["B"] - B0_init) / abs(B0_init) for s in series) if abs(B0_init) > 1e-12 else None,
        "max_abs_Bminus_over_Bplus": max((s["abs_Bminus_over_Bplus"] for s in series if s["abs_Bminus_over_Bplus"] is not None), default=None),
        "deg_all_one": all(s["deg"] == [1, 1, 1] for s in series),
        "deg_first_not_one_t": next((s["t"] for s in series if s["deg"] != [1, 1, 1]), None),
        "max_deg_ambiguous": max(s["deg_ambiguous_count"] for s in series),
        "r_rms_init": series[0]["r_rms_Bplus"],
        "r_rms_min": min(all_r) if all_r else None,
        "r_rms_max": max(all_r) if all_r else None,
        "r_rms_late_mean": (sum(late_r) / len(late_r)) if late_r else None,
        "min_f_core": min(s["f_core"] for s in series),
        "max_x_c_norm": max(s["x_c_norm"] for s in series),
        "max_core_to_sponge_radius": max(s["x_c_norm"] + 2.0 * r0_ref for s in series),
        "sponge_onset": 0.375 * L,
        "axis_ratio_first_last": [series[0]["axis_ratio"], series[-1]["axis_ratio"]],
        "min_phi0_max_over_t": max(s["min_phi0"] for s in series),
        "max_k4_v2": cum_k4v2_max,
        "max_pre_norm_err": max(s["pre_norm_max"] for s in series),
        "max_pre_tang_err": max(s["pre_tang_max"] for s in series),
        "max_gauss_core_rel": max((s["gauss_core_rel"] for s in series if s["gauss_core_rel"] is not None), default=None),
        "max_gauss_full_rel": max((s["gauss_full_rel"] for s in series if s["gauss_full_rel"] is not None), default=None),
        "c0_first_collapse_t": c0_cross_t,
        "c0_first_collapse_reason": c0_cross_reason,
    }
    print(
        f"[{case_id}] {wall_s:6.1f}s | fin={summary['finite_complete']} | H0={H0:.4f} led={summary['max_ledger_rel']:.2e} "
        f"Eabs={summary['E_abs_frac']:.4f} | B0={B0_init:.4f} dB={summary['max_B_rel_drift']:.2e} deg1={summary['deg_all_one']} "
        f"amb={summary['max_deg_ambiguous']} | r_late={summary['r_rms_late_mean']} fcore_min={summary['min_f_core']:.4f} "
        f"k4v2={cum_k4v2_max:.4f} Gc={summary['max_gauss_core_rel']}",
        flush=True,
    )
    del Phi, P, w0, w, Ew, gamma
    cp.get_default_memory_pool().free_all_blocks()
    return {"summary": summary, "series": series}, saved_phis


def main() -> int:
    ap = argparse.ArgumentParser(description="M13.3 Blind Pre-Registered GPU Suite (P282 pi + E_4 + omega)")
    ap.add_argument("--out-dir", type=Path, default=Path("m13_3_out"))
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    print("=== M13.3 Step 0: Solving P282 & Pure-Skyrme Static 1D BVPs + G2 Unit Tests ===", flush=True)
    prof_p282, info_p282 = solve_1d_static_bvp(M_PI, M_V, K4_P282, GW_P282)
    prof_sk, info_sk = solve_1d_static_bvp(M_PI, M_V, K4_P282, 0.0)
    r0_ref = info_p282["r_rms"]
    unit_res = run_unit_tests()
    assert unit_res["passed"], f"Unit tests failed: {unit_res}"
    print(f"[BVP P282] M0={info_p282['M_tot']:.6f} ({info_p282['M_MeV']:.2f} MeV), r0={r0_ref:.6f} ({info_p282['r_rms_fm']:.5f} fm)", flush=True)
    print(f"[BVP C1 Sk] M_Sk={info_sk['M_tot']:.6f}, r_Sk={info_sk['r_rms']:.6f} ({info_sk['r_rms']/r0_ref:.4f} r0)", flush=True)
    print(f"[UNIT TESTS] PASS: dH/dt={unit_res['semidiscrete_dH_dt_rel']:.2e}, wb={unit_res['woodbury_vs_dense_max_err']:.2e}, F_B_ord={unit_res['mag_variation_order_24_48']:.3f}", flush=True)

    results: dict[str, Any] = {
        "task": "M13.3",
        "pin_commit": "5f409928a37a2bb99b100a798d293ae198895e66",
        "prereg_commit": "607e2f482afb67ecebd3e5eec49f0a9f52c109c4",
        "params": {"f_pi_MeV": 92.4, "m_pi": M_PI, "m_V": M_V, "k4": K4_P282, "g_w": GW_P282, "cfl": CFL_DEFAULT, "gamma_max": GAMMA_MAX_DEFAULT},
        "bvp_p282": info_p282,
        "bvp_pure_skyrme_c1": info_sk,
        "unit_tests": unit_res,
        "cases": {},
    }

    def save_case(cid: str, data: dict[str, Any]):
        results["cases"][cid] = data
        (args.out_dir / f"{cid}.json").write_text(json.dumps(data, indent=1, allow_nan=False), encoding="utf-8")

    # 1. R1 (64^3, L=4.0, h=0.0625)
    print("\n=== M13.3 R1 (64^3, L=4.0, h=0.0625) ===", flush=True)
    r1_a0, _ = evolve_case_gpu("R1_A0", 64, 4.0, "A0", 18.0, K4_P282, GW_P282, prof_p282, r0_ref)
    save_case("R1_A0", r1_a0)
    H_r1_a0 = r1_a0["summary"]["H0"]
    r1_a2, _ = evolve_case_gpu("R1_A2", 64, 4.0, "A2", 18.0, K4_P282, GW_P282, prof_p282, r0_ref)
    save_case("R1_A2", r1_a2)
    r1_a3, _ = evolve_case_gpu("R1_A3", 64, 4.0, "A3", 18.0, K4_P282, GW_P282, prof_p282, r0_ref, H_a0_ref=H_r1_a0)
    save_case("R1_A3", r1_a3)
    r1_c0, _ = evolve_case_gpu("R1_C0", 64, 4.0, "C0", 9.0, 0.0, 0.0, prof_p282, r0_ref)
    save_case("R1_C0", r1_c0)

    # 2. R2 (96^3, L=4.0, h=0.04167, primary) + unsponged dt-halving on R2 A3
    print("\n=== M13.3 R2 (96^3, L=4.0, h=0.04167, PRIMARY) ===", flush=True)
    r2_a0, _ = evolve_case_gpu("R2_A0", 96, 4.0, "A0", 18.0, K4_P282, GW_P282, prof_p282, r0_ref)
    save_case("R2_A0", r2_a0)
    H_r2_a0 = r2_a0["summary"]["H0"]
    r2_a1, _ = evolve_case_gpu("R2_A1", 96, 4.0, "A1", 18.0, K4_P282, GW_P282, prof_p282, r0_ref)
    save_case("R2_A1", r2_a1)
    r2_a2, _ = evolve_case_gpu("R2_A2", 96, 4.0, "A2", 18.0, K4_P282, GW_P282, prof_p282, r0_ref)
    save_case("R2_A2", r2_a2)
    r2_a3, _ = evolve_case_gpu("R2_A3", 96, 4.0, "A3", 18.0, K4_P282, GW_P282, prof_p282, r0_ref, H_a0_ref=H_r2_a0)
    save_case("R2_A3", r2_a3)
    r2_c0, _ = evolve_case_gpu("R2_C0", 96, 4.0, "C0", 9.0, 0.0, 0.0, prof_p282, r0_ref)
    save_case("R2_C0", r2_c0)
    r2_c1_desc, _ = evolve_case_gpu("R2_C1_desc", 96, 4.0, "C1", 9.0, K4_P282, 0.0, prof_p282, r0_ref)
    save_case("R2_C1_desc", r2_c1_desc)

    print("\n=== M13.3 G2 Unsponged dt-halving on R2 A3 (t in [0, 2]) ===", flush=True)
    match_ts = [0.5, 1.0, 1.5, 2.0]
    dt1, phis_dt1 = evolve_case_gpu(
        "R2_A3_dt1_unsponged", 96, 4.0, "A3", 2.0, K4_P282, GW_P282, prof_p282, r0_ref,
        H_a0_ref=H_r2_a0, cfl=CFL_DEFAULT, gamma_max=0.0, dt_sample=0.5, save_phi_times=match_ts,
    )
    dt2, phis_dt2 = evolve_case_gpu(
        "R2_A3_dt2_unsponged", 96, 4.0, "A3", 2.0, K4_P282, GW_P282, prof_p282, r0_ref,
        H_a0_ref=H_r2_a0, cfl=0.5 * CFL_DEFAULT, gamma_max=0.0, dt_sample=0.5, save_phi_times=match_ts,
    )
    save_case("R2_A3_dt1_unsponged", dt1)
    save_case("R2_A3_dt2_unsponged", dt2)

    Phi_vac = np.zeros_like(phis_dt1[0.5])
    Phi_vac[0] = 1.0
    dt_match_rows = []
    for ts in match_ts:
        s1 = min(dt1["series"], key=lambda s: abs(s["t"] - ts))
        s2 = min(dt2["series"], key=lambda s: abs(s["t"] - ts))
        d_r = abs(s1["r_rms_Bplus"] - s2["r_rms_Bplus"]) / r0_ref
        d_phi = float(np.linalg.norm(phis_dt1[ts] - phis_dt2[ts]) / np.linalg.norm(phis_dt2[ts] - Phi_vac))
        dt_match_rows.append({
            "t": ts,
            "ledger_dt1": s1["ledger_rel"],
            "ledger_dt2": s2["ledger_rel"],
            "r_rms_diff_over_r0": d_r,
            "phi_diff_over_phi_minus_vac": d_phi,
        })
    drift1 = max(r["ledger_dt1"] for r in dt_match_rows)
    drift2 = max(r["ledger_dt2"] for r in dt_match_rows)
    dt_summary = {
        "matched_times": dt_match_rows,
        "max_ledger_dt1": drift1,
        "max_ledger_dt2": drift2,
        "log2_ledger_ratio": math.log2(drift1 / drift2) if drift2 > 0 else None,
        "max_r_rms_diff_over_r0": max(r["r_rms_diff_over_r0"] for r in dt_match_rows),
        "max_phi_diff_over_phi_minus_vac": max(r["phi_diff_over_phi_minus_vac"] for r in dt_match_rows),
    }
    results["g2_dt_halving"] = dt_summary
    print(f"[G2 dt-halving R2 A3] drift1={drift1:.2e}, drift2={drift2:.2e}, log2={dt_summary['log2_ledger_ratio']}, dr/r0={dt_summary['max_r_rms_diff_over_r0']:.2e}, dPhi={dt_summary['max_phi_diff_over_phi_minus_vac']:.2e}", flush=True)

    # 3. R3 (96^3, L=6.0, h=0.0625)
    print("\n=== M13.3 R3 (96^3, L=6.0, h=0.0625) ===", flush=True)
    r3_a0, _ = evolve_case_gpu("R3_A0", 96, 6.0, "A0", 18.0, K4_P282, GW_P282, prof_p282, r0_ref)
    save_case("R3_A0", r3_a0)
    H_r3_a0 = r3_a0["summary"]["H0"]
    r3_a3, _ = evolve_case_gpu("R3_A3", 96, 6.0, "A3", 18.0, K4_P282, GW_P282, prof_p282, r0_ref, H_a0_ref=H_r3_a0)
    save_case("R3_A3", r3_a3)

    # 4. Dedicated fine ablation rung R_C1 (128^3, L=3.2, h=0.0250)
    print("\n=== M13.3 R_C1 Standalone Zero-Omega Ablation (128^3, L=3.2, h=0.0250) ===", flush=True)
    sk_init_rc1 = init_arm_numpy(128, 3.2, "A0", K4_P282, 0.0, prof_sk)
    sk_static_rc1 = evaluate_common_observables(
        0.0, sk_init_rc1["Phi"], sk_init_rc1["P"], sk_init_rc1["w0"], sk_init_rc1["w"], sk_init_rc1["Ew"],
        0.0, 3.2, r0_ref, K4_P282, 0.0,
    )
    results["rc1_pure_skyrme_static_grid_ref"] = sk_static_rc1
    print(f"[R_C1 same-grid Skyrme static ref] H={sk_static_rc1['H']:.5f}, B={sk_static_rc1['B']:.5f}, r_rms={sk_static_rc1['r_rms_Bplus']:.5f} ({sk_static_rc1['r_rms_Bplus']/r0_ref:.4f} r0), deg={sk_static_rc1['deg']}", flush=True)
    rc1_c1, _ = evolve_case_gpu("R_C1_C1", 128, 3.2, "C1", 9.0, K4_P282, 0.0, prof_p282, r0_ref)
    save_case("R_C1_C1", rc1_c1)

    results["total_wall_s"] = time.perf_counter() - t_all
    out_main = args.out_dir / "m13_3_primary_results.json"
    out_main.write_text(json.dumps(results, indent=1, allow_nan=False), encoding="utf-8")
    print(f"\n[DONE] Complete M13.3 GPU suite written to {out_main} ({results['total_wall_s']:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
