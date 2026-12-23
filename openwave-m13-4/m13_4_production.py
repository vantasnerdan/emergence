#!/usr/bin/env python3
"""
M13.4 Production GPU Driver: 3D Boosted Adkins-Nappi Soliton Lorentz Covariance & Dispersion.

Periodic box (gamma_max = 0.0) at pinned v0.1.0 Set A (f_pi=1, m_pi=1, m_V=sqrt(3), g_omega=15):
  - R1 (N=80, L=10, h=0.125):   v in {0.0, 0.2, 0.4, 0.6}, T=15.0
  - R2 (N=120, L=10, h=0.0833): v in {0.0, 0.2, 0.4, 0.6}, T=15.0
  - Exposing controls on R1 v=0.4:
      * M_mag_drop (mag_sign=0.0): drop Proca magnetic Lorentz force on moving soliton
      * M_mag_flip (mag_sign=-1.0): flip sign of Proca magnetic Lorentz force on moving soliton
      * M_uncontracted (gam_init=1.0): break Lorentz contraction in initial profile at v=0.4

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
    compute_rhs,
    d1_4th,
    div_4th,
    lap_4th,
    solve_static_hedgehog_bvp,
    verify_magnetic_force_p268,
)
from m13_3_4_physics import (
    build_grid_and_sponge,
    init_boosted_single_3d,
    make_boosted_hedgehog_np,
    measure_pair_and_boost_observables,
    solve_helmholtz_gauss_np,
)


def rk4_step_magsign(Phi, dPhi, w0, w_vec, E_vec, gamma, dt: float, h: float, m_pi: float, mV: float, g_w: float, xp, mag_sign: float = 1.0):
    """RK4 step allowing exposing mag_sign control (1.0 physical; 0.0 or -1.0 mutation)."""
    def _rhs(p, dp, a0, av, ev):
        # Inline mag_sign support using compute_interaction_force
        from m13_2_physics import compute_interaction_force, curl_4th, grad_4th
        dxP = d1_4th(p, -3, h, xp)
        dyP = d1_4th(p, -2, h, xp)
        dzP = d1_4th(p, -1, h, xp)
        lapP = lap_4th(p, h, xp)
        B_w = curl_4th(av, h, xp)
        B_cur, F_int = compute_interaction_force(p, dp, dxP, dyP, dzP, ev, B_w, g_w, xp, mag_sign=mag_sign)
        rhs_pi = lapP + F_int - gamma * dp
        rhs_pi[0] += m_pi * m_pi
        lam = xp.sum(p * rhs_pi, axis=0) + xp.sum(dp * dp, axis=0)
        ddP = rhs_pi - lam * p
        dw_vec = -ev - grad_4th(a0, h, xp)
        dE_vec = curl_4th(B_w, h, xp) + (mV * mV) * av - g_w * B_cur - gamma * ev
        dw0 = -div_4th(av, h, xp)
        return dp, ddP, dw0, dw_vec, dE_vec

    k1 = _rhs(Phi, dPhi, w0, w_vec, E_vec)
    k2 = _rhs(Phi + 0.5 * dt * k1[0], dPhi + 0.5 * dt * k1[1], w0 + 0.5 * dt * k1[2], w_vec + 0.5 * dt * k1[3], E_vec + 0.5 * dt * k1[4])
    k3 = _rhs(Phi + 0.5 * dt * k2[0], dPhi + 0.5 * dt * k2[1], w0 + 0.5 * dt * k2[2], w_vec + 0.5 * dt * k2[3], E_vec + 0.5 * dt * k2[4])
    k4 = _rhs(Phi + dt * k3[0], dPhi + dt * k3[1], w0 + dt * k3[2], w_vec + dt * k3[3], E_vec + dt * k3[4])

    Phi_n = Phi + (dt / 6.0) * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0])
    dPhi_n = dPhi + (dt / 6.0) * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1])
    w0_n = w0 + (dt / 6.0) * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2])
    wv_n = w_vec + (dt / 6.0) * (k1[3] + 2.0 * k2[3] + 2.0 * k3[3] + k4[3])
    Ev_n = E_vec + (dt / 6.0) * (k1[4] + 2.0 * k2[4] + 2.0 * k3[4] + k4[4])

    norm = xp.sqrt(xp.sum(Phi_n * Phi_n, axis=0))
    pre_norm_err = float(xp.max(xp.abs(norm - 1.0)))
    Phi_n = Phi_n / norm
    dot = xp.sum(Phi_n * dPhi_n, axis=0)
    pre_tang_err = float(xp.max(xp.abs(dot)))
    dPhi_n = dPhi_n - dot * Phi_n
    return Phi_n, dPhi_n, w0_n, wv_n, Ev_n, pre_norm_err, pre_tang_err


def run_boost_arm(sol, label: str, N: int, L: float, v: float, T: float, cfl: float, mag_sign: float = 1.0, sample_dt: float = 0.5):
    m_pi, mV, g_w = 1.0, math.sqrt(3.0), 15.0
    h = L / N
    n_steps = int(round(T / (cfl * h)))
    dt = T / n_steps
    sample_every = max(1, int(round(sample_dt / dt)))
    gam = 1.0 / math.sqrt(1.0 - v * v)

    t0_wall = time.perf_counter()
    Phi, dPhi, w0, w_vec, E_vec, gamma, coords_xp = init_boosted_single_3d(
        sol, N=N, L=L, v=v, mV=mV, g_w=g_w, xp=cp, gamma_max=0.0
    )

    obs0 = measure_pair_and_boost_observables(Phi, dPhi, w0, w_vec, E_vec, h, L, m_pi, mV, g_w, coords_xp, cp)
    H0 = obs0["H_tot"]
    Pz0 = obs0["Pz"]
    B0 = obs0["B_tot"]
    obs0["t"] = 0.0
    obs0["ledger_rel"] = 0.0
    obs0["Pz_err"] = 0.0
    obs0["z_unwrapped"] = obs0["z_cm_per"]
    obs0["rz_over_rperp"] = obs0["rz"] / (0.5 * (obs0["rx"] + obs0["ry"]))
    series = [obs0]

    max_pn = 0.0
    max_pt = 0.0
    z_prev = obs0["z_cm_per"]
    z_unwrap = z_prev
    nonfinite_at = None

    for step in range(1, n_steps + 1):
        Phi, dPhi, w0, w_vec, E_vec, pn, pt = rk4_step_magsign(
            Phi, dPhi, w0, w_vec, E_vec, gamma, dt, h, m_pi, mV, g_w, cp, mag_sign=mag_sign
        )
        if pn > max_pn:
            max_pn = pn
        if pt > max_pt:
            max_pt = pt

        if step % sample_every == 0 or step == n_steps:
            t_cur = step * dt
            obs = measure_pair_and_boost_observables(Phi, dPhi, w0, w_vec, E_vec, h, L, m_pi, mV, g_w, coords_xp, cp)
            if not math.isfinite(obs["H_tot"]) or not math.isfinite(obs["B_tot"]) or obs["z_cm_per"] is None:
                nonfinite_at = t_cur
                break
            dz = obs["z_cm_per"] - z_prev
            if dz < -0.5 * L:
                dz += L
            elif dz > 0.5 * L:
                dz -= L
            z_unwrap += dz
            z_prev = obs["z_cm_per"]
            obs["t"] = t_cur
            obs["ledger_rel"] = abs(obs["H_tot"] - H0) / max(abs(H0), 1e-30)
            obs["Pz_err"] = abs(obs["Pz"] - Pz0) / max(abs(H0), 1e-30)
            obs["z_unwrapped"] = z_unwrap
            rperp = 0.5 * (obs["rx"] + obs["ry"])
            obs["rz_over_rperp"] = obs["rz"] / rperp if rperp > 1e-12 else None
            series.append(obs)

    cp.cuda.Stream.null.synchronize()
    wall_s = time.perf_counter() - t0_wall
    complete = (nonfinite_at is None) and (abs(series[-1]["t"] - T) <= 1e-9)

    ts = np.array([s["t"] for s in series], dtype=np.float64)
    zs = np.array([s["z_unwrapped"] for s in series], dtype=np.float64)
    # Linear fit z(t) = v_fit * t + z0_fit
    v_fit, z0_fit = (float(x) for x in np.polyfit(ts, zs, 1)) if len(ts) >= 2 else (None, None)
    z_resid_rms = float(np.sqrt(np.mean((zs - (v_fit * ts + z0_fit)) ** 2))) if v_fit is not None else None
    ratios = [s["rz_over_rperp"] for s in series if s["rz_over_rperp"] is not None]
    late_ratios = [s["rz_over_rperp"] for s in series if s["t"] >= 0.5 * T and s["rz_over_rperp"] is not None]
    H_mean = float(np.mean([s["H_tot"] for s in series]))
    Pz_mean = float(np.mean([s["Pz"] for s in series]))
    M_inv_mean = math.sqrt(max(H_mean * H_mean - Pz_mean * Pz_mean, 0.0))

    summary = {
        "label": label,
        "N": N,
        "L": L,
        "h": h,
        "v_init": v,
        "gamma": gam,
        "inv_gamma": 1.0 / gam,
        "mag_sign": mag_sign,
        "T": T,
        "cfl": cfl,
        "dt": dt,
        "n_steps": n_steps,
        "wall_s": wall_s,
        "complete": complete,
        "nonfinite_at": nonfinite_at,
        "H0": H0,
        "Pz0": Pz0,
        "B0": B0,
        "H_mean": H_mean,
        "Pz_mean": Pz_mean,
        "M_inv_mean": M_inv_mean,
        "v_fit": v_fit,
        "v_rel_err": abs(v_fit - v) / max(v, 1.0) if v_fit is not None else None,
        "z_resid_rms": z_resid_rms,
        "mean_rz_over_rperp": float(np.mean(ratios)) if ratios else None,
        "late_rz_over_rperp": float(np.mean(late_ratios)) if late_ratios else None,
        "contraction_rel_err": abs(float(np.mean(late_ratios)) - 1.0 / gam) / (1.0 / gam) if late_ratios else None,
        "max_B_rel": max(abs(s["B_tot"] - B0) / abs(B0) for s in series),
        "max_ledger_rel": max(s["ledger_rel"] for s in series),
        "max_Pz_err": max(s["Pz_err"] for s in series),
        "max_gauss_rel_global": max(s["gauss_rel_global"] for s in series),
        "max_pre_norm_err": max_pn,
        "max_pre_tang_err": max_pt,
    }
    lr = summary["late_rz_over_rperp"]
    ce = summary["contraction_rel_err"]
    lr_s = f"{lr:.5f}" if lr is not None else "None"
    ce_s = f"{ce*100:.3f}%" if ce is not None else "None"
    print(
        f"[{label}] ok={complete} v={v:.1f}->v_fit={v_fit:.5f} rz/rp={lr_s} (1/g={1/gam:.5f}, err={ce_s}) "
        f"M_inv={M_inv_mean:.4f} dB={summary['max_B_rel']:.2e} ledg={summary['max_ledger_rel']:.2e} Gg={summary['max_gauss_rel_global']:.3e} ({wall_s:.1f}s)",
        flush=True,
    )
    return {"summary": summary, "series": series}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("m13_4_results.json"))
    ap.add_argument("--cfl", type=float, default=0.18)
    args = ap.parse_args()

    m_pi, mV, g_w = 1.0, math.sqrt(3.0), 15.0
    sol = solve_static_hedgehog_bvp(m_pi=m_pi, mV=mV, g_w=g_w)
    mag_test = verify_magnetic_force_p268()
    dev = cp.cuda.runtime.getDeviceProperties(0)["name"].decode()
    backend = f"cupy-{cp.__version__} ({dev})"
    print(f"M13.4 Production Suite on {backend}, cfl={args.cfl}", flush=True)

    runs = {}
    # R1 (N=80, L=10, h=0.125): v = 0.0, 0.2, 0.4, 0.6
    for v in (0.0, 0.2, 0.4, 0.6):
        k = f"R1_v{int(round(v*10))}"
        runs[k] = run_boost_arm(sol, k, 80, 10.0, v, T=15.0, cfl=args.cfl, mag_sign=1.0)

    # Exposing controls on R1 v=0.4: mag_sign=0.0 (drop B_w force) and mag_sign=-1.0 (flip B_w force)
    runs["R1_v4_mag_drop"] = run_boost_arm(sol, "R1_v4_mag_drop", 80, 10.0, 0.4, T=15.0, cfl=args.cfl, mag_sign=0.0)
    runs["R1_v4_mag_flip"] = run_boost_arm(sol, "R1_v4_mag_flip", 80, 10.0, 0.4, T=15.0, cfl=args.cfl, mag_sign=-1.0)

    # R2 (N=120, L=10, h=0.0833): v = 0.0, 0.2, 0.4, 0.6
    for v in (0.0, 0.2, 0.4, 0.6):
        k = f"R2_v{int(round(v*10))}"
        runs[k] = run_boost_arm(sol, k, 120, 10.0, v, T=15.0, cfl=args.cfl, mag_sign=1.0)

    payload = {
        "task": "M13.4",
        "backend": backend,
        "params": {"f_pi": 1.0, "m_pi": 1.0, "m_V": mV, "g_omega": 15.0, "cfl": args.cfl, "gamma_max": 0.0},
        "magnetic_unit_test": mag_test,
        "runs": runs,
    }
    args.out.write_text(json.dumps(payload, indent=2, allow_nan=False))
    print(f"Saved strict RFC-8259 JSON to {args.out}", flush=True)


if __name__ == "__main__":
    main()
