#!/usr/bin/env python3
"""
M13.4 RTX 3070 CuPy GPU Production Runner (Row 8: Pair Annihilation vs. Repulsive Rebound on P282).

Strictly held until OpenWave PR #835 (m13_4_task_details.md) merges!
Runs the exact pre-registered ladder:
  - R1 (80^3,  L=5.0, h=0.0625 ): A_headon (T=10), A_gentle (T=10), C_rebound (T=6)
  - R2 (120^3, L=5.0, h=0.04167): A_headon (T=10), A_gentle (T=10), C_rebound (T=6)
    + matched-boundary dt-halving on R2 A_headon over t in [0, 4.0]
  - R3 (112^3, L=7.0, h=0.0625 ): A_headon (T=10), C_rebound (T=6)

Records exact common-estimator time series (cadence 0.10 on [0, 6], 0.20 on (6, 10]),
fixed-shell Lebedev-26 quadrature time series (cadence 0.05) + Parseval cross-power mode
decomposition, same-grid single-soliton reference energies, and self-contained G2 unit tests
into strict RFC-8259 JSONs (allow_nan=False).
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from m13_4_p282_physics import (
    CFL_DEFAULT,
    GAMMA_MAX_DEFAULT,
    GW_P282,
    K4_P282,
    R1_DET,
    R2_DET,
    analyze_parseval_cross_power,
    build_shell_masks,
    evaluate_m13_4_observables,
    grad4_vec,
    init_m13_4_arm_numpy,
    rk4_step,
    run_unit_tests,
    sample_fixed_shell_quadrature,
    solve_1d_static_bvp,
    solve_M_tangent,
)


def make_sample_schedule(T: float) -> list[float]:
    """Pre-registered sampling cadence: 0.10 on [0, min(6, T)], 0.20 on (6, T], always including 0, 6, T."""
    ts: list[float] = []
    t = 0.0
    while t <= min(6.0, T) + 1e-9:
        ts.append(round(t, 6))
        t += 0.10
    t = 6.20
    while t <= T + 1e-9:
        ts.append(round(t, 6))
        t += 0.20
    if abs(ts[-1] - T) > 1e-6:
        ts.append(round(T, 6))
    return ts


def run_single_arm(
    xp,
    rung: str,
    arm: str,
    N: int,
    L: float,
    T: float,
    F_sp,
    w0_sp,
    Fp0: float,
    cfl: float = CFL_DEFAULT,
    gamma_max: float = GAMMA_MAX_DEFAULT,
    capture_fields_at: list[float] | None = None,
) -> tuple[dict[str, Any], dict[float, np.ndarray]]:
    t_wall0 = time.perf_counter()
    h = L / N
    n_steps = int(round(T / (cfl * h)))
    dt = T / n_steps
    print(f"[{rung} {arm}] N={N}^3 L={L} h={h:.5f} T={T} n_steps={n_steps} dt={dt:.6f}", flush=True)

    st = init_m13_4_arm_numpy(N, L, arm, F_sp, w0_sp, Fp0, K4_P282, GW_P282, gamma_max=gamma_max)
    shells_np = build_shell_masks(st["X"], st["Y"], st["Z"], L, h, np)
    shells_xp = {k: xp.asarray(v) for k, v in shells_np.items()}

    Phi = xp.asarray(st["Phi"])
    P = xp.asarray(st["P"])
    w0 = xp.asarray(st["w0"])
    w = xp.asarray(st["w"])
    Ew = xp.asarray(st["Ew"])
    gamma = xp.asarray(st["gamma"])
    aux_acc = np.zeros(15, dtype=np.float64)

    def to_np(arr):
        return xp.asnumpy(arr) if xp is not np else arr

    # t = 0 sample
    obs0 = evaluate_m13_4_observables(
        0.0, st["Phi"], st["P"], st["w0"], st["w"], st["Ew"],
        aux_acc, L, K4_P282, GW_P282, shells_np,
    )
    H0_ref = obs0["H"]
    E_chi1_0 = obs0["E_chi1"]
    E_chi2_0 = obs0["E_chi2"]
    src_B0_0 = obs0["src_B0_norm_now"]
    B0_peak_0 = obs0["B0_peak_now"]
    series = [obs0]

    # Sample schedules mapped to exact integer step indices
    sample_times = make_sample_schedule(T)
    sample_steps = {int(round(ts / dt)): ts for ts in sample_times[1:]}
    spec_step_stride = max(1, int(round(0.05 / dt)))
    capture_steps = {int(round(tc / dt)): tc for tc in (capture_fields_at or [])}
    captured_fields: dict[float, np.ndarray] = {}

    # Fixed-shell quadrature buffers for R1_DET and R2_DET
    spec_times: list[float] = []
    q_buf = {
        "R1": {k: [] for k in ("v_pi", "dr_pi", "Ew", "Bw", "w0", "w")},
        "R2": {k: [] for k in ("v_pi", "dr_pi", "Ew", "Bw", "w0", "w")},
    }

    def record_spec(t_now: float, Phi_n: np.ndarray, P_n: np.ndarray, w0_n: np.ndarray, w_n: np.ndarray, Ew_n: np.ndarray):
        Px, Py, Pz = grad4_vec(np, Phi_n, h)
        V_n = solve_M_tangent(np, Phi_n, Px, Py, Pz, P_n, K4_P282)[0]
        spec_times.append(t_now)
        for tag, R_sh in (("R1", R1_DET), ("R2", R2_DET)):
            q = sample_fixed_shell_quadrature(Phi_n, V_n, w0_n, w_n, Ew_n, L, R_sh, h)
            for k in q:
                q_buf[tag][k].append(q[k])

    record_spec(0.0, st["Phi"], st["P"], st["w0"], st["w"], st["Ew"])

    # Step loop tracking running extrema between samples
    win_k4v2 = obs0["k4_v2_max"]
    win_eta = obs0["eta_max"]
    win_pnorm = 0.0
    win_ptang = 0.0
    all_finite = True
    first_eta_crossing: dict[str, Any] | None = None

    for step in range(1, n_steps + 1):
        Phi, P, w0, w, Ew, aux_acc, pn, pt, kv, et, widx, ok = rk4_step(
            xp, Phi, P, w0, w, Ew, aux_acc, gamma, h, dt, K4_P282, GW_P282, shells=shells_xp,
        )
        if not ok:
            all_finite = False
            print(f"  [ABORT NON-FINITE] {rung} {arm} at step={step} t={step*dt:.4f}", flush=True)
            break
        if et > 0.999 and first_eta_crossing is None:
            xyz = (
                [float(-0.5 * L + (c + 0.5) * h) for c in widx]
                if widx is not None else None
            )
            first_eta_crossing = {"step": step, "t": step * dt, "eta": et, "k4v2": kv, "idx": list(widx) if widx else None, "xyz": xyz}
        win_k4v2 = max(win_k4v2, kv)
        win_eta = max(win_eta, et)
        win_pnorm = max(win_pnorm, pn)
        win_ptang = max(win_ptang, pt)

        need_spec = (step % spec_step_stride == 0) or (step == n_steps)
        need_obs = step in sample_steps
        need_cap = step in capture_steps
        if need_spec or need_obs or need_cap:
            Phi_np = to_np(Phi); P_np = to_np(P); w0_np = to_np(w0); w_np = to_np(w); Ew_np = to_np(Ew)
            t_now = step * dt
            if need_spec:
                record_spec(t_now, Phi_np, P_np, w0_np, w_np, Ew_np)
            if need_cap:
                captured_fields[capture_steps[step]] = Phi_np.copy()
            if need_obs:
                obs = evaluate_m13_4_observables(
                    t_now, Phi_np, P_np, w0_np, w_np, Ew_np,
                    aux_acc, L, K4_P282, GW_P282, shells_np,
                    H0_ref=H0_ref, E_chi1_0=E_chi1_0, E_chi2_0=E_chi2_0,
                    src_B0_norm_0=src_B0_0, B0_peak_0=B0_peak_0,
                    stage_k4v2_max=win_k4v2, stage_eta_max=win_eta,
                    pre_norm_max=win_pnorm, pre_tang_max=win_ptang,
                )
                series.append(obs)
                win_k4v2 = win_eta = win_pnorm = win_ptang = 0.0
                if step % max(1, n_steps // 10) == 0 or step == n_steps:
                    print(
                        f"  t={t_now:5.2f}: B+={obs['B_plus']:.4f} B-={obs['B_minus']:+.4f} "
                        f"W2/H={obs['W2_comm']/H0_ref:.3f} F_mid={obs['F_mid']:.3f} "
                        f"eta={obs['eta_max']:.3f} ledg={obs['ledger_rel']:.2e}",
                        flush=True,
                    )

    # Parseval cross-power analysis on R1 and R2 fixed shells (+ full-3D Tukey commutator cross-check per Marvin entry_924)
    from m13_4_p282_physics import tukey_window
    spec_t_arr = np.array(spec_times, dtype=np.float64)
    parseval = {}
    for tag, R_sh in (("R1", R1_DET), ("R2", R2_DET)):
        parseval[tag] = analyze_parseval_cross_power(
            spec_t_arr,
            np.stack(q_buf[tag]["v_pi"], axis=0),
            np.stack(q_buf[tag]["dr_pi"], axis=0),
            np.stack(q_buf[tag]["Ew"], axis=0),
            np.stack(q_buf[tag]["Bw"], axis=0),
            np.stack(q_buf[tag]["w0"], axis=0),
            np.stack(q_buf[tag]["w"], axis=0),
            R_sh,
            t_start=1.5,
        )
    # Full-3D Tukey-windowed commutator shell flux cross-check on [1.5, T]
    s_win = [s for s in series if float(s["t"]) >= 1.5 - 1e-9]
    if len(s_win) >= 8:
        t_sw = np.array([float(s["t"]) for s in s_win], dtype=np.float64)
        w_tk = tukey_window(len(s_win) - 1, alpha=0.2)
        for tag, wkey in (("R1", "W1_comm"), ("R2", "W2_comm")):
            dw = np.diff([float(s[wkey]) for s in s_win])
            parseval[tag]["W_comm_tukey_3d"] = float(np.sum((w_tk**2) * dw))
            parseval[tag]["quad26_vs_3d_comm_ratio"] = (
                parseval[tag]["W_pars_tot"] / parseval[tag]["W_comm_tukey_3d"]
                if abs(parseval[tag]["W_comm_tukey_3d"]) > 1e-9 else None
            )

    wall_s = time.perf_counter() - t_wall0
    return {
        "rung": rung, "arm": arm, "N": N, "L": L, "h": h, "T": T,
        "cfl": cfl, "n_steps": n_steps, "dt": dt, "gamma_max": gamma_max,
        "all_finite": all_finite, "wall_s": wall_s,
        "first_eta_crossing": first_eta_crossing,
        "H0": H0_ref, "E_chi1_0": E_chi1_0, "E_chi2_0": E_chi2_0,
        "parseval": parseval,
        "series": series,
    }, captured_fields


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--backend", choices=("cupy", "numpy"), default="cupy")
    ap.add_argument("--cfl-scale", type=float, default=1.0, help="Set 0.5 for registered single retry at dt/2 (§ 4.2)")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cfl_run = CFL_DEFAULT * args.cfl_scale

    if args.backend == "cupy":
        import cupy as cp
        xp = cp
    else:
        xp = np

    t_all = time.perf_counter()
    print("=== Running G2 synthetic unit tests ===", flush=True)
    unit_res = run_unit_tests()
    (args.out_dir / "m13_4_unit_tests.json").write_text(json.dumps(unit_res, indent=2, allow_nan=False) + "\n")

    F_sp, w0_sp, bvp = solve_1d_static_bvp()
    runs: dict[str, Any] = {}
    single_refs: dict[str, float] = {}

    for rung, N, L, arms in (
        ("R1", 80, 5.0, [("A_headon", 10.0), ("A_gentle", 10.0), ("C_rebound", 6.0)]),
        ("R2", 120, 5.0, [("A_headon", 10.0), ("A_gentle", 10.0), ("C_rebound", 6.0)]),
        ("R3", 112, 7.0, [("A_headon", 10.0), ("C_rebound", 6.0)]),
    ):
        for vref in (0.25, 0.15):
            st_s = init_m13_4_arm_numpy(N, L, f"single_v{vref}", F_sp, w0_sp, bvp["Fp0"])
            sh_s = build_shell_masks(st_s["X"], st_s["Y"], st_s["Z"], L, L / N, np)
            obs_s = evaluate_m13_4_observables(0.0, st_s["Phi"], st_s["P"], st_s["w0"], st_s["w"], st_s["Ew"], np.zeros(15), L, K4_P282, GW_P282, sh_s)
            single_refs[f"{rung}_v{vref}"] = obs_s["H"]
        for arm, T in arms:
            key = f"{rung}_{arm}"
            rec, _ = run_single_arm(xp, rung, arm, N, L, T, F_sp, w0_sp, bvp["Fp0"], cfl=cfl_run)
            runs[key] = rec
            # Checkpoint after every arm
            (args.out_dir / "m13_4_results.json").write_text(
                json.dumps({"bvp": bvp, "cfl": cfl_run, "single_refs": single_refs, "runs": runs}, indent=2, allow_nan=False) + "\n"
            )

    # Adaptive matched-boundary dt-halving on R2 A_headon: H_target = min(10.0, max(4.0, t_ann + 1.0)) unrounded (#835 § 3 & Marvin entry_935)
    from m13_4_replay import find_sustained_t_ann_linear
    t_ann_r2 = find_sustained_t_ann_linear(runs["R2_A_headon"]["series"], 0.5)
    H_target = min(10.0, max(4.0, t_ann_r2 + 1.0)) if t_ann_r2 is not None else 4.0
    # Advance to the first 0.1-aligned horizon >= H_target (capped at 10.0) so both dt1 and dt2 hit identical steps >= H_target
    T_dt = min(10.0, math.ceil(H_target * 10.0 - 1e-12) / 10.0)
    print(f"=== Running matched-boundary dt-halving on R2 A_headon (H_target={H_target:.4f}, T_dt={T_dt:.2f}, t_ann_r2={t_ann_r2}) ===", flush=True)
    cap_times = sorted({1.0, 2.0, round(0.5 * T_dt, 1), T_dt})
    dt1_rec, f1 = run_single_arm(xp, "R2_dt1", "A_headon", 120, 5.0, T_dt, F_sp, w0_sp, bvp["Fp0"], cfl=cfl_run, capture_fields_at=cap_times)
    dt2_rec, f2 = run_single_arm(xp, "R2_dt2", "A_headon", 120, 5.0, T_dt, F_sp, w0_sp, bvp["Fp0"], cfl=0.5 * cfl_run, capture_fields_at=cap_times)
    field_diffs = {}
    for tc in cap_times:
        if tc in f1 and tc in f2:
            vac = np.array([1.0, 0.0, 0.0, 0.0])[:, None, None, None]
            num = float(np.linalg.norm(f1[tc] - f2[tc]))
            den = float(np.linalg.norm(f2[tc] - vac))
            field_diffs[str(tc)] = num / max(den, 1e-12)
    dt_out = {
        "description": (
            f"Matched-boundary dt vs dt/2 convergence on R2 A_headon over identical support t in [0, {T_dt}] "
            f"(unrounded target H_target={H_target:.4f} from full R2 primary t_ann_r2={t_ann_r2}; "
            f"truncated observation if T_dt < 10, terminal [8,10] gates not evaluated on prefix)"
        ),
        "H_target": H_target, "T_actual": T_dt, "t_ann_r2": t_ann_r2,
        "cfl_base": cfl_run, "cfl_half": 0.5 * cfl_run,
        "truncated_observation": T_dt < 10.0 - 1e-6,
        "dt1": dt1_rec, "dt2": dt2_rec,
        "matched_time_field_rel_diffs": field_diffs,
    }
    (args.out_dir / "m13_4_dt_results.json").write_text(json.dumps(dt_out, indent=2, allow_nan=False) + "\n")
    print(f"=== M13.4 GPU suite complete in {time.perf_counter() - t_all:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
