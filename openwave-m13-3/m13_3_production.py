#!/usr/bin/env python3
"""
M13.3 Production GPU Driver: 3D B=+1/B=-1 Adkins-Nappi pair annihilation & B=+1/+1 repulsive control.

Runs on pinned v0.1.0 Set A parameters (f_pi=1, m_pi=1, m_V=sqrt(3), g_omega=15):
  - P268 nonzero magnetic-force unit test (with drop/flip exposing mutations)
  - Unsponged dt-halving check (R1 P0 pre-shock T=3.0)
  - R1 (N=80, L=10, h=0.125):  P0 (rest d=1.8, v0=0), P1 (head-on d=2.4, v0=0.25), C1 (B=+1/+1 d=2.4, v0=0.25)
  - R2 (N=120, L=10, h=0.0833): P0 (rest d=1.8, v0=0), C1 (B=+1/+1 d=2.4, v0=0.25)
  - R3 (N=112, L=14, h=0.125):  P0 (rest d=1.8, v0=0), C1 (B=+1/+1 d=2.4, v0=0.25)

Outputs strict RFC-8259 JSON (allow_nan=False).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import cupy as cp
import numpy as np

from m13_2_physics import (
    baryon_density,
    d1_4th,
    div_4th,
    rk4_step,
    solve_static_hedgehog_bvp,
    verify_magnetic_force_p268,
)
from m13_3_4_physics import init_pair_3d, measure_pair_and_boost_observables


def _all_finite(obs: dict) -> bool:
    for k in ("H_tot", "H_interior", "Pz", "B_tot", "B_pos", "B_neg", "phi0_min", "E_abs", "ledger_rel", "gauss_abs_rel0"):
        v = obs.get(k)
        if v is None or not math.isfinite(v):
            return False
    return True


def run_pair_arm(
    sol,
    label: str,
    N: int,
    L: float,
    d: float,
    v0: float,
    sign_B2: int,
    T: float,
    cfl: float,
    gamma_max: float,
    sample_dt: float = 0.5,
):
    m_pi, mV, g_w = 1.0, math.sqrt(3.0), 15.0
    h = L / N
    n_steps = int(round(T / (cfl * h)))
    dt = T / n_steps
    sample_every = max(1, int(round(sample_dt / dt)))

    t0_wall = time.perf_counter()
    Phi, dPhi, w0, w_vec, E_vec, gamma, coords_xp = init_pair_3d(
        sol, N=N, L=L, d=d, v0=v0, sign_B2=sign_B2, mV=mV, g_w=g_w, gamma_max=gamma_max, xp=cp
    )
    dV = h**3
    dxP0 = d1_4th(Phi, -3, h, cp)
    dyP0 = d1_4th(Phi, -2, h, cp)
    dzP0 = d1_4th(Phi, -1, h, cp)
    B0_init = baryon_density(Phi, dxP0, dyP0, dzP0, cp)
    src0_norm = math.sqrt(float(cp.sum((g_w * B0_init) ** 2) * dV))

    def _enrich(obs: dict, t_cur: float, E_abs_val: float, H0_val: float, p_n: float, p_t: float):
        dxP = d1_4th(Phi, -3, h, cp)
        dyP = d1_4th(Phi, -2, h, cp)
        dzP = d1_4th(Phi, -1, h, cp)
        B0_cur = baryon_density(Phi, dxP, dyP, dzP, cp)
        G = div_4th(E_vec, h, cp) + (mV**2) * w0 - g_w * B0_cur
        g_l2 = math.sqrt(float(cp.sum(G * G) * dV))
        obs["gauss_abs_rel0"] = g_l2 / max(src0_norm, 1e-12)
        obs["t"] = t_cur
        obs["E_abs"] = E_abs_val
        obs["ledger_rel"] = abs(obs["H_tot"] + E_abs_val - H0_val) / max(abs(H0_val), 1e-30)
        obs["max_pre_norm_err_interval"] = p_n
        obs["max_pre_tang_err_interval"] = p_t
        return obs

    obs0 = measure_pair_and_boost_observables(Phi, dPhi, w0, w_vec, E_vec, h, L, m_pi, mV, g_w, coords_xp, cp)
    H0 = obs0["H_tot"]
    obs0 = _enrich(obs0, 0.0, 0.0, H0, 0.0, 0.0)
    series = [obs0]

    E_abs = 0.0
    max_pn = 0.0
    max_pt = 0.0
    int_pn = 0.0
    int_pt = 0.0
    nonfinite_at = None

    for step in range(1, n_steps + 1):
        Phi, dPhi, w0, w_vec, E_vec, dE_abs, p_norm, p_tang = rk4_step(
            Phi, dPhi, w0, w_vec, E_vec, gamma, dt, h, m_pi, mV, g_w, cp
        )
        E_abs += dE_abs
        if p_norm > max_pn:
            max_pn = p_norm
        if p_tang > max_pt:
            max_pt = p_tang
        if p_norm > int_pn:
            int_pn = p_norm
        if p_tang > int_pt:
            int_pt = p_tang

        if step % sample_every == 0 or step == n_steps:
            t_cur = step * dt
            obs = measure_pair_and_boost_observables(Phi, dPhi, w0, w_vec, E_vec, h, L, m_pi, mV, g_w, coords_xp, cp)
            obs = _enrich(obs, t_cur, E_abs, H0, int_pn, int_pt)
            int_pn = 0.0
            int_pt = 0.0
            series.append(obs)
            if not _all_finite(obs):
                nonfinite_at = t_cur
                break

    cp.cuda.Stream.null.synchronize()
    wall_s = time.perf_counter() - t0_wall
    complete = (nonfinite_at is None) and (abs(series[-1]["t"] - T) <= 1e-9)

    B0_tot = obs0["B_tot"]
    B0_pos = obs0["B_pos"]
    annih_t = None
    if sign_B2 == -1:
        for s in series[1:]:
            if s["B_pos"] < 0.05 * B0_pos and s["phi0_min"] > 0.5:
                annih_t = s["t"]
                break

    min_sep = None
    min_sep_t = None
    final_sep = None
    if sign_B2 == +1:
        seps = [(s["t"], s["z_R"] - s["z_L"]) for s in series if s["z_L"] is not None and s["z_R"] is not None]
        if seps:
            min_sep_t, min_sep = min(seps, key=lambda x: x[1])
            final_sep = seps[-1][1]

    summary = {
        "label": label,
        "N": N,
        "L": L,
        "h": h,
        "d": d,
        "v0": v0,
        "sign_B2": sign_B2,
        "T": T,
        "cfl": cfl,
        "dt": dt,
        "n_steps": n_steps,
        "sample_every": sample_every,
        "gamma_max": gamma_max,
        "wall_s": wall_s,
        "complete": complete,
        "nonfinite_at": nonfinite_at,
        "H0": H0,
        "B0_tot": B0_tot,
        "B0_pos": B0_pos,
        "B0_neg": obs0["B_neg"],
        "final_B_tot": series[-1]["B_tot"],
        "final_B_pos": series[-1]["B_pos"],
        "final_B_neg": series[-1]["B_neg"],
        "final_phi0_min": series[-1]["phi0_min"],
        "final_H_tot": series[-1]["H_tot"],
        "final_H_interior": series[-1]["H_interior"],
        "final_E_abs": series[-1]["E_abs"],
        "rad_absorbed_frac": series[-1]["E_abs"] / H0 if H0 > 0 else None,
        "max_B_tot_abs_err": max(abs(s["B_tot"] - B0_tot) for s in series),
        "max_ledger_rel": max(s["ledger_rel"] for s in series),
        "max_pre_norm_err": max_pn,
        "max_pre_tang_err": max_pt,
        "max_gauss_abs_rel0": max(s["gauss_abs_rel0"] for s in series),
        "annihilation_t": annih_t,
        "min_sep": min_sep,
        "min_sep_t": min_sep_t,
        "final_sep": final_sep,
    }
    print(
        f"[{label}] ok={complete} H0={H0:.3f} B0={B0_tot:+.4f}->{summary['final_B_tot']:+.4f} "
        f"B+:{B0_pos:.4f}->{summary['final_B_pos']:.4f} phi0_end={summary['final_phi0_min']:+.3f} "
        f"ledg={summary['max_ledger_rel']:.3e} G0={summary['max_gauss_abs_rel0']:.3e} "
        f"Eabs/H0={summary['rad_absorbed_frac']:.3f} annih_t={annih_t} sep={min_sep}->{final_sep} ({wall_s:.1f}s)",
        flush=True,
    )
    return {"summary": summary, "series": series}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("m13_3_results.json"))
    ap.add_argument("--cfl", type=float, default=0.14)
    args = ap.parse_args()

    m_pi, mV, g_w = 1.0, math.sqrt(3.0), 15.0
    sol = solve_static_hedgehog_bvp(m_pi=m_pi, mV=mV, g_w=g_w)
    mag_test = verify_magnetic_force_p268()
    dev = cp.cuda.runtime.getDeviceProperties(0)["name"].decode()
    backend = f"cupy-{cp.__version__} ({dev})"
    print(f"M13.3 Production Suite on {backend}, cfl={args.cfl}, mag_pass={mag_test['pass']}", flush=True)

    # 1. Unsponged dt-halving check on R1 P0 pre-shock (T=3.0)
    dt1 = run_pair_arm(sol, "dt_check_1", 80, 10.0, 1.8, 0.0, -1, T=3.0, cfl=args.cfl, gamma_max=0.0, sample_dt=0.5)
    dt2 = run_pair_arm(sol, "dt_check_2", 80, 10.0, 1.8, 0.0, -1, T=3.0, cfl=0.5 * args.cfl, gamma_max=0.0, sample_dt=0.5)
    dt_order = math.log2(dt1["summary"]["max_ledger_rel"] / max(dt2["summary"]["max_ledger_rel"], 1e-30))
    print(f"dt-halving order = {dt_order:.2f} ({dt1['summary']['max_ledger_rel']:.3e} -> {dt2['summary']['max_ledger_rel']:.3e})", flush=True)

    runs = {}
    # 2. R1 (N=80, L=10, h=0.125): P0 (rest), P1 (head-on), C1 (repulsive +1/+1)
    runs["R1_P0"] = run_pair_arm(sol, "R1_P0", 80, 10.0, 1.8, 0.0, -1, T=16.0, cfl=args.cfl, gamma_max=1.5)
    runs["R1_P1"] = run_pair_arm(sol, "R1_P1", 80, 10.0, 2.4, 0.25, -1, T=16.0, cfl=args.cfl, gamma_max=1.5)
    runs["R1_C1"] = run_pair_arm(sol, "R1_C1", 80, 10.0, 2.4, 0.25, +1, T=12.0, cfl=args.cfl, gamma_max=1.5)

    # 3. R3 box isolation (N=112, L=14, h=0.125): P0 & C1
    runs["R3_P0"] = run_pair_arm(sol, "R3_P0", 112, 14.0, 1.8, 0.0, -1, T=16.0, cfl=args.cfl, gamma_max=1.5)
    runs["R3_C1"] = run_pair_arm(sol, "R3_C1", 112, 14.0, 2.4, 0.25, +1, T=12.0, cfl=args.cfl, gamma_max=1.5)

    # 4. R2 fine grid (N=120, L=10, h=0.0833): P0, P1, C1
    runs["R2_P0"] = run_pair_arm(sol, "R2_P0", 120, 10.0, 1.8, 0.0, -1, T=16.0, cfl=args.cfl, gamma_max=1.5)
    runs["R2_P1"] = run_pair_arm(sol, "R2_P1", 120, 10.0, 2.4, 0.25, -1, T=16.0, cfl=args.cfl, gamma_max=1.5)
    runs["R2_C1"] = run_pair_arm(sol, "R2_C1", 120, 10.0, 2.4, 0.25, +1, T=12.0, cfl=args.cfl, gamma_max=1.5)

    payload = {
        "task": "M13.3",
        "backend": backend,
        "params": {"f_pi": 1.0, "m_pi": 1.0, "m_V": mV, "g_omega": 15.0, "cfl": args.cfl, "gamma_max": 1.5},
        "magnetic_unit_test": mag_test,
        "dt_check": {"dt": dt1["summary"], "dt_half": dt2["summary"], "order": dt_order},
        "runs": runs,
    }
    args.out.write_text(json.dumps(payload, indent=2, allow_nan=False))
    print(f"Saved strict RFC-8259 JSON to {args.out}", flush=True)


if __name__ == "__main__":
    main()
