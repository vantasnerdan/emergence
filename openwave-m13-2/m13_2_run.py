#!/usr/bin/env python3
"""
M13.2 primary GPU/CPU driver (v2, incorporating all pre-registration gate tightenings):
executes unsponged dt-halving check, P268 nonzero magnetic-force unit test, R1/R2/R3
free-evolution arms (A0, A1, A2), and exposing Derrick-collapse control (C0).

Fails closed on any non-finite observable, incomplete time coverage, or gate failure.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from m13_2_physics import (
    init_3d_soliton,
    measure_observables,
    rk4_step,
    solve_static_hedgehog_bvp,
    verify_magnetic_force_p268,
)


def get_xp(use_gpu: bool):
    if use_gpu:
        import cupy as cp
        return cp, f"cupy-{cp.__version__} ({cp.cuda.runtime.getDeviceProperties(0)['name'].decode()})"
    return np, f"numpy-{np.__version__} (CPU)"


def _all_finite_sample(obs: dict) -> bool:
    for k in ("H_tot", "H_pos_tot", "B_tot", "B_pos", "B_neg", "phi0_min", "E_abs", "ledger_rel"):
        v = obs.get(k)
        if v is None or not math.isfinite(v):
            return False
    for k in ("r_rms_B", "r_rms_E", "f_core", "r_peak", "gauss_rel_core", "gauss_rel_global"):
        v = obs.get(k)
        if v is not None and not math.isfinite(v):
            return False
    return True


def run_evolution(
    sol,
    N: int,
    L: float,
    arm: str,
    T: float,
    cfl: float,
    gamma_max: float,
    xp,
    sample_dt: float = 0.5,
):
    m_pi = 1.0
    mV = math.sqrt(3.0)
    g_w = 0.0 if arm == "C0" else 15.0
    h = L / N
    n_steps = int(round(T / (cfl * h)))
    dt = T / n_steps
    sample_every = max(1, int(round(sample_dt / dt)))

    t0_wall = time.perf_counter()
    Phi, dPhi, w0, w_vec, E_vec, gamma, coords_xp = init_3d_soliton(
        sol, N=N, L=L, arm=arm, mV=mV, g_w=g_w, gamma_max=gamma_max, xp=xp
    )
    obs0 = measure_observables(Phi, dPhi, w0, w_vec, E_vec, h, m_pi, mV, g_w, coords_xp, None, xp)
    r0_ref = obs0["r_rms_B"]
    obs0["t"] = 0.0
    obs0["E_abs"] = 0.0
    obs0["ledger_rel"] = 0.0
    obs0["max_pre_norm_err_interval"] = 0.0
    obs0["max_pre_tang_err_interval"] = 0.0
    series = [obs0]

    E_abs = 0.0
    H0 = obs0["H_tot"]
    B0 = obs0["B_tot"]
    r0_E = obs0["r_rms_E"]
    max_pre_norm_err = 0.0
    max_pre_tang_err = 0.0
    int_pre_norm = 0.0
    int_pre_tang = 0.0

    nonfinite_at = None
    c0_inward_at = None
    c0_charge_loss_at = None
    c0_first_collapse_at = None

    for step in range(1, n_steps + 1):
        Phi, dPhi, w0, w_vec, E_vec, dE_abs, p_norm, p_tang = rk4_step(
            Phi, dPhi, w0, w_vec, E_vec, gamma, dt, h, m_pi, mV, g_w, xp
        )
        E_abs += dE_abs
        if p_norm > max_pre_norm_err:
            max_pre_norm_err = p_norm
        if p_tang > max_pre_tang_err:
            max_pre_tang_err = p_tang
        if p_norm > int_pre_norm:
            int_pre_norm = p_norm
        if p_tang > int_pre_tang:
            int_pre_tang = p_tang

        if step % sample_every == 0 or step == n_steps:
            obs = measure_observables(Phi, dPhi, w0, w_vec, E_vec, h, m_pi, mV, g_w, coords_xp, r0_ref, xp)
            t_cur = step * dt
            obs["t"] = t_cur
            obs["E_abs"] = E_abs
            obs["ledger_rel"] = abs(obs["H_tot"] + E_abs - H0) / max(abs(H0), 1e-30)
            obs["max_pre_norm_err_interval"] = int_pre_norm
            obs["max_pre_tang_err_interval"] = int_pre_tang
            int_pre_norm = 0.0
            int_pre_tang = 0.0
            series.append(obs)

            if not _all_finite_sample(obs):
                nonfinite_at = t_cur
                break

            if arm == "C0":
                inward = (
                    obs["r_rms_B"] is not None
                    and obs["r_rms_E"] is not None
                    and r0_ref is not None
                    and r0_E is not None
                    and obs["r_rms_B"] < 0.70 * r0_ref
                    and obs["r_rms_E"] < 0.70 * r0_E
                )
                charge_loss = obs["B_tot"] < 0.85 * B0
                if inward and c0_inward_at is None:
                    c0_inward_at = t_cur
                if charge_loss and c0_charge_loss_at is None:
                    c0_charge_loss_at = t_cur
                if (inward or charge_loss) and c0_first_collapse_at is None:
                    c0_first_collapse_at = t_cur

    if hasattr(xp, "cuda"):
        xp.cuda.Stream.null.synchronize()
    wall_s = time.perf_counter() - t0_wall

    complete = (nonfinite_at is None) and (abs(series[-1]["t"] - T) <= 1e-9)
    valid_samples = [s for s in series if _all_finite_sample(s)]
    r_vals = [s["r_rms_B"] for s in valid_samples if s["r_rms_B"] is not None]
    f_vals = [s["f_core"] for s in valid_samples if s["f_core"] is not None]
    g_core_vals = [s["gauss_rel_core"] for s in valid_samples if s["gauss_rel_core"] is not None]
    g_glob_vals = [s["gauss_rel_global"] for s in valid_samples if s["gauss_rel_global"] is not None]
    neg_ratios = [abs(s["B_neg"]) / s["B_pos"] for s in valid_samples if s["B_pos"] > 1e-12]
    late = [s["r_rms_B"] for s in valid_samples if s["t"] >= 0.5 * T and s["r_rms_B"] is not None]

    summary = {
        "N": N,
        "L": L,
        "h": h,
        "dt": dt,
        "n_steps": n_steps,
        "sample_every": sample_every,
        "T": T,
        "arm": arm,
        "g_w": g_w,
        "gamma_max": gamma_max,
        "wall_s": wall_s,
        "complete": complete,
        "nonfinite_at": nonfinite_at,
        "H0": H0,
        "H0_pos": obs0["H_pos_tot"],
        "B0": B0,
        "r0_B": r0_ref,
        "r0_E": r0_E,
        "max_B_rel": max(abs(s["B_tot"] - B0) / abs(B0) for s in valid_samples) if valid_samples else None,
        "max_B_neg_over_pos": max(neg_ratios) if neg_ratios else None,
        "min_r_ratio": (min(r_vals) / r0_ref) if (r_vals and r0_ref) else None,
        "max_r_ratio": (max(r_vals) / r0_ref) if (r_vals and r0_ref) else None,
        "min_r_in_h": (min(r_vals) / h) if r_vals else None,
        "min_f_core": min(f_vals) if f_vals else None,
        "late_r_mean": float(np.mean(late)) if late else None,
        "max_phi0_min": max(s["phi0_min"] for s in valid_samples) if valid_samples else None,
        "abs_frac": E_abs / H0 if (complete and H0 > 0) else None,
        "max_ledger_rel": max(s["ledger_rel"] for s in valid_samples) if valid_samples else None,
        "max_pre_norm_err": max_pre_norm_err,
        "max_pre_tang_err": max_pre_tang_err,
        "max_gauss_rel_core": max(g_core_vals) if g_core_vals else None,
        "max_gauss_rel_global": max(g_glob_vals) if g_glob_vals else None,
        "c0_inward_at": c0_inward_at,
        "c0_charge_loss_at": c0_charge_loss_at,
        "c0_first_collapse_at": c0_first_collapse_at,
        "final": series[-1],
    }
    print(
        f"[{arm} N={N} L={L:4.1f} T={T:4.1f} gam={gamma_max:.1f}] "
        f"ok={complete} H0={H0:.4f} B0={B0:.5f} dB={summary['max_B_rel']:.3e} "
        f"r=[{summary['min_r_ratio']:.3f},{summary['max_r_ratio']:.3f}] "
        f"fcore>={summary['min_f_core']:.3f} ledg={summary['max_ledger_rel']:.3e} "
        f"preN={max_pre_norm_err:.2e} Gc={summary['max_gauss_rel_core']} Gg={summary['max_gauss_rel_global']} "
        f"({wall_s:.1f}s)",
        flush=True,
    )
    return {"summary": summary, "series": series}


def check_g1_arm(s: dict) -> bool:
    if not s["complete"] or s["nonfinite_at"] is not None:
        return False
    if any(
        s[k] is None
        for k in (
            "B0",
            "max_B_rel",
            "max_B_neg_over_pos",
            "min_r_ratio",
            "max_r_ratio",
            "min_f_core",
            "late_r_mean",
            "r0_B",
            "max_phi0_min",
            "abs_frac",
        )
    ):
        return False
    return (
        0.98 <= s["B0"] <= 1.02
        and s["max_B_rel"] < 0.05
        and s["max_B_neg_over_pos"] < 0.02
        and s["min_r_ratio"] >= 0.65
        and s["max_r_ratio"] <= 1.50
        and s["min_f_core"] >= 0.85
        and abs(s["late_r_mean"] - s["r0_B"]) / s["r0_B"] < 0.10
        and s["max_phi0_min"] < -0.90
        and s["abs_frac"] < 0.10
    )


def check_g2_arm(s: dict) -> bool:
    if not s["complete"] or s["nonfinite_at"] is not None:
        return False
    if s["max_gauss_rel_core"] is None or s["max_gauss_rel_global"] is None:
        return False
    return (
        s["max_ledger_rel"] < 1e-2
        and s["max_pre_norm_err"] < 1e-5
        and s["max_pre_tang_err"] < 1e-5
        and s["max_gauss_rel_core"] < 0.05
        and s["max_gauss_rel_global"] < 0.05
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--cfl", type=float, default=0.22)
    ap.add_argument("--gamma-max", type=float, default=1.5)
    ap.add_argument("--out", type=Path, default=Path("m13_2_results.json"))
    args = ap.parse_args()

    xp, backend = get_xp(not args.cpu)
    print(f"M13.2 primary runner v2 | backend: {backend}", flush=True)

    mag_test = verify_magnetic_force_p268()
    print(f"[P268 magnetic-force unit test] pass={mag_test['pass']} err_phys={mag_test['err_phys']:.2e} "
          f"drop_err={mag_test['mutation_drop_err']:.3e} flip_err={mag_test['mutation_flip_err']:.3e}", flush=True)

    sol = solve_static_hedgehog_bvp()

    # 1. Unsponged short dt-halving convergence check on R2 (N=96, L=8.0, T=4.0, A0) at matched sample times
    dt_check_1 = run_evolution(sol, 96, 8.0, "A0", T=4.0, cfl=args.cfl, gamma_max=0.0, xp=xp, sample_dt=0.5)
    dt_check_2 = run_evolution(sol, 96, 8.0, "A0", T=4.0, cfl=0.5 * args.cfl, gamma_max=0.0, xp=xp, sample_dt=0.5)
    d1 = dt_check_1["summary"]["max_ledger_rel"]
    d2 = dt_check_2["summary"]["max_ledger_rel"]
    dt_order = math.log2(d1 / max(d2, 1e-30)) if (d1 and d1 > 0) else 0.0
    print(f"[dt-halving unsponged R2 T=4] drift(dt)={d1:.3e}, drift(dt/2)={d2:.3e}, ratio_order={dt_order:.2f}", flush=True)

    runs = {}
    # 2. R1 coarse (N=64, L=8.0): A0, A2, C0
    runs["R1_A0"] = run_evolution(sol, 64, 8.0, "A0", T=30.0, cfl=args.cfl, gamma_max=args.gamma_max, xp=xp)
    runs["R1_A2"] = run_evolution(sol, 64, 8.0, "A2", T=30.0, cfl=args.cfl, gamma_max=args.gamma_max, xp=xp)
    runs["R1_C0"] = run_evolution(sol, 64, 8.0, "C0", T=15.0, cfl=args.cfl, gamma_max=args.gamma_max, xp=xp, sample_dt=0.25)

    # 3. R2 primary fine (N=96, L=8.0): A0, A1, A2, C0
    runs["R2_A0"] = run_evolution(sol, 96, 8.0, "A0", T=30.0, cfl=args.cfl, gamma_max=args.gamma_max, xp=xp)
    runs["R2_A1"] = run_evolution(sol, 96, 8.0, "A1", T=30.0, cfl=args.cfl, gamma_max=args.gamma_max, xp=xp)
    runs["R2_A2"] = run_evolution(sol, 96, 8.0, "A2", T=30.0, cfl=args.cfl, gamma_max=args.gamma_max, xp=xp)
    runs["R2_C0"] = run_evolution(sol, 96, 8.0, "C0", T=15.0, cfl=args.cfl, gamma_max=args.gamma_max, xp=xp, sample_dt=0.25)

    # 4. R3 larger box (N=96, L=12.0, h=0.125): A0, A2
    runs["R3_A0"] = run_evolution(sol, 96, 12.0, "A0", T=30.0, cfl=args.cfl, gamma_max=args.gamma_max, xp=xp)
    runs["R3_A2"] = run_evolution(sol, 96, 12.0, "A2", T=30.0, cfl=args.cfl, gamma_max=args.gamma_max, xp=xp)

    g1_per_arm = {k: check_g1_arm(runs[k]["summary"]) for k in ("R1_A0", "R1_A2", "R2_A0", "R2_A1", "R2_A2", "R3_A0", "R3_A2")}
    g1_ok = all(g1_per_arm[k] for k in ("R2_A0", "R2_A1", "R2_A2"))
    g2_ok = (
        all(check_g2_arm(runs[k]["summary"]) for k in ("R2_A0", "R2_A1", "R2_A2"))
        and dt_check_1["summary"]["complete"]
        and dt_check_2["summary"]["complete"]
        and (dt_order >= 1.8)
        and mag_test["pass"]
    )

    M_cont_A0 = 26.75167515
    e_r1_a0 = abs(runs["R1_A0"]["summary"]["H0"] - M_cont_A0)
    e_r2_a0 = abs(runs["R2_A0"]["summary"]["H0"] - M_cont_A0)
    a2_above_a0 = runs["R2_A2"]["summary"]["H0"] > runs["R2_A0"]["summary"]["H0"]
    same_g1_r1_r2 = (g1_per_arm["R1_A0"] == g1_per_arm["R2_A0"]) and (g1_per_arm["R1_A2"] == g1_per_arm["R2_A2"])
    r_shift_a0 = abs(runs["R2_A0"]["summary"]["late_r_mean"] - runs["R1_A0"]["summary"]["late_r_mean"]) / runs["R2_A0"]["summary"]["late_r_mean"]
    r_shift_a2 = abs(runs["R2_A2"]["summary"]["late_r_mean"] - runs["R1_A2"]["summary"]["late_r_mean"]) / runs["R2_A2"]["summary"]["late_r_mean"]
    g3_ok = (
        (e_r2_a0 < e_r1_a0)
        and a2_above_a0
        and same_g1_r1_r2
        and ((not g1_per_arm["R2_A0"]) or r_shift_a0 < 0.05)
        and ((not g1_per_arm["R2_A2"]) or r_shift_a2 < 0.05)
    )

    same_g1_r1_r3 = (g1_per_arm["R1_A0"] == g1_per_arm["R3_A0"]) and (g1_per_arm["R1_A2"] == g1_per_arm["R3_A2"])
    box_shift_a0 = abs(runs["R3_A0"]["summary"]["late_r_mean"] - runs["R1_A0"]["summary"]["late_r_mean"]) / runs["R3_A0"]["summary"]["late_r_mean"]
    box_shift_a2 = abs(runs["R3_A2"]["summary"]["late_r_mean"] - runs["R1_A2"]["summary"]["late_r_mean"]) / runs["R3_A2"]["summary"]["late_r_mean"]
    g4_ok = (
        same_g1_r1_r3
        and ((not g1_per_arm["R3_A0"]) or box_shift_a0 < 0.05)
        and ((not g1_per_arm["R3_A2"]) or box_shift_a2 < 0.05)
    )

    def check_c0_finite_collapse(s: dict) -> bool:
        return (
            s["complete"]
            and s["nonfinite_at"] is None
            and s["c0_first_collapse_at"] is not None
            and s["c0_first_collapse_at"] < 10.0
        )

    g5_ok = check_c0_finite_collapse(runs["R1_C0"]["summary"]) and check_c0_finite_collapse(runs["R2_C0"]["summary"])

    gates = {
        "G1_free_persistence": g1_ok,
        "G1_per_arm": g1_per_arm,
        "G2_conservation_constraints_and_magnetic": g2_ok,
        "G3_grid_refinement": g3_ok,
        "G4_box_isolation": g4_ok,
        "G5_derrick_collapse_control": g5_ok,
        "G6_independent_audit": "PENDING_SEPARATE_AUDIT",
        "magnetic_unit_test": mag_test,
        "dt_order": dt_order,
        "dt_drift_1": d1,
        "dt_drift_2": d2,
        "H0_err_R1_A0": e_r1_a0,
        "H0_err_R2_A0": e_r2_a0,
        "H0_R2_A2_minus_A0": runs["R2_A2"]["summary"]["H0"] - runs["R2_A0"]["summary"]["H0"],
        "r_shift_R1_R2_A0": r_shift_a0,
        "r_shift_R1_R2_A2": r_shift_a2,
        "r_shift_R1_R3_A0": box_shift_a0,
        "r_shift_R1_R3_A2": box_shift_a2,
    }
    print("\n=== PRIMARY GATE SUMMARY (G1-G5; G6 EVALUATED SEPARATELY) ===", flush=True)
    for k in ("G1_free_persistence", "G2_conservation_constraints_and_magnetic", "G3_grid_refinement", "G4_box_isolation", "G5_derrick_collapse_control"):
        print(f"  {'PASS' if gates[k] else 'FAIL'}  {k}", flush=True)

    payload = {
        "backend": backend,
        "params": {"f_pi": 1.0, "m_pi": 1.0, "m_V": math.sqrt(3.0), "g_omega": 15.0, "cfl": args.cfl, "gamma_max": args.gamma_max},
        "magnetic_unit_test": mag_test,
        "dt_check": {"dt": dt_check_1["summary"], "dt_half": dt_check_2["summary"], "order": dt_order},
        "gates": gates,
        "runs": runs,
    }
    args.out.write_text(json.dumps(payload, indent=2))
    print(f"Saved results to {args.out}", flush=True)
    # Exit 0 only if all primary numerical + control gates (G2-G5) and G1 pass; physical verdict still requires G6
    return 0 if all((g1_ok, g2_ok, g3_ok, g4_ok, g5_ok)) else 1


if __name__ == "__main__":
    raise SystemExit(main())
