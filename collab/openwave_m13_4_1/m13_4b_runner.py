#!/usr/bin/env python3
"""Production M13.4b 5D Parent P282 Primary Runner (strict m13_4b_v1 JSON contract).

IMPORTANT: Do NOT invoke registered dynamical runs (--allow-registered-runs) until
OpenWave pre-registration PR #845 is merged! Before merge, ONLY --mode pre_exec is allowed.
"""
import argparse
import hashlib
import json
import math
import os
import pathlib
import pickle
import subprocess
import time
import numpy as np
import cupy as cp

from m13_4b_gpu_engine import M134bGPUEngine
from m13_4b_seed import (
    StaticCoreProfile, build_lattice_seed, verify_face_identities,
    F_CIGAR, M_CIGAR, KAPPA, NC, Y_HALF, UNIT_MEV,
    qexpg_np, qmul_np, qinv_np, qrot_np, a_of_y,
)
from m13_4b_observables import M134bObservables


# Refined 10 primary runs (M13.4.1 numerical upgrade: 288x576 / 360x720 / 320x640, delta=0.05, P_chi_var, dt=0.0025)
PRIMARY_ROSTER = {
    "R1_A_close":   dict(rung="R1",   arm="A_close",   Nr=288, Nz=576, Ny=24, R=31.5, dt_fpi=0.0025, T_fpi=10.0, kk=True),
    "R1_A_far":     dict(rung="R1",   arm="A_far",     Nr=288, Nz=576, Ny=24, R=31.5, dt_fpi=0.0025, T_fpi=10.0, kk=True),
    "R1_C_rebound": dict(rung="R1",   arm="C_rebound", Nr=288, Nz=576, Ny=24, R=31.5, dt_fpi=0.0025, T_fpi=10.0, kk=False),
    "R1_S_single":  dict(rung="R1",   arm="S_single",  Nr=288, Nz=576, Ny=24, R=31.5, dt_fpi=0.0025, T_fpi=10.0, kk=False),
    "R2_A_close":   dict(rung="R2",   arm="A_close",   Nr=360, Nz=720, Ny=24, R=31.5, dt_fpi=0.0025, T_fpi=10.0, kk=True),
    "R2_A_far":     dict(rung="R2",   arm="A_far",     Nr=360, Nz=720, Ny=24, R=31.5, dt_fpi=0.0025, T_fpi=10.0, kk=True),
    "R2_C_rebound": dict(rung="R2",   arm="C_rebound", Nr=360, Nz=720, Ny=24, R=31.5, dt_fpi=0.0025, T_fpi=10.0, kk=False),
    "R2_y_A_close": dict(rung="R2_y", arm="A_close",   Nr=288, Nz=576, Ny=48, R=31.5, dt_fpi=0.0025, T_fpi=10.0, kk=False),
    "dt2_A_close":  dict(rung="dt2",  arm="A_close",   Nr=360, Nz=720, Ny=24, R=31.5, dt_fpi=0.00125, T_fpi=5.0, kk=False),
    "R3_A_close":   dict(rung="R3",   arm="A_close",   Nr=320, Nz=640, Ny=24, R=35.0, dt_fpi=0.0025, T_fpi=10.0, kk=False),
}


def arm_specs(arm):
    d_close = 1.20 / F_CIGAR
    d_far = 1.65 / F_CIGAR
    if arm == "S_single":
        return [(0.0, +0.25, +1)]
    if arm == "A_close":
        return [(-0.5 * d_close, +0.25, +1), (+0.5 * d_close, -0.25, -1)]
    if arm == "A_far":
        return [(-0.5 * d_far, +0.25, +1), (+0.5 * d_far, -0.25, -1)]
    if arm == "C_rebound":
        return [(-0.5 * d_close, +0.25, +1), (+0.5 * d_close, -0.25, +1)]
    raise ValueError(f"Unknown arm: {arm}")


def write_strict_json(path: pathlib.Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    txt = json.dumps(obj, allow_nan=False, separators=(",", ":"))
    path.write_text(txt + "\n", encoding="utf-8")


def run_pre_exec_checks(out_dir: pathlib.Path, e1040_dir: pathlib.Path):
    """Run all pre-execution unit checks (pure-gauge e/S/Q, static face BCs,
    unprojected 4th-order Gauss-Ward & energy-work convergence, triple-charge unit check)
    on synthetic patches + static t=0 seeds (ZERO registered dynamical runs!)."""
    from test_m13_4b_observables import make_synthetic_wave_patch

    # 1. Pure-gauge invariance of e, S, Q on synthetic patch (large random |xi| ~ 0.25)
    nr, nz, ny, R = 48, 96, 12, 12.0
    sd = make_synthetic_wave_patch(nr, nz, ny, R, seed=7)
    eng = M134bGPUEngine(nr, nz, ny, sd["h"], sd["dy"], sd["a_node"], sd["a_mid"], KAPPA, F_CIGAR, M_CIGAR, NC)
    eng.load_state_from_cpu(sd["u"], sd["b"], sd["X"], sd["chi"], sd["a3_z"], sd["a3_y"], sd["Ustar"],
                            sd["vu"], sd["bt"], sd["xv"], sd["hv"])
    eng.project_gauss(eng.base, rtol=1e-12, use_warm=False)
    _, _, _, H0 = eng.compute_energy(eng.base)
    obs = M134bObservables(nr, nz, ny, R, r1_fpi=5.5 * F_CIGAR, r2_fpi=7.5 * F_CIGAR, delta_fpi=0.18)
    st_pg0 = obs.step_observables_gpu(eng, "A_close", 0.0, H0)
    e0 = cp.asnumpy(obs.d_e2d).copy()
    Sr0 = cp.asnumpy(obs.d_Sr).copy()
    Sz0 = cp.asnumpy(obs.d_Sz).copy()
    P1v0, P2v0 = st_pg0["P1_var"], st_pg0["P2_var"]
    s_cpu = obs.pull_state_cpu(eng)
    q0 = obs.compute_snapshot_charges_and_fluxes_cpu(s_cpu)

    rng = np.random.default_rng(99)
    xi = np.zeros((nr + 1, nz + 1, ny + 1, 3))
    xi[1:nr, 1:nz, 1:ny, :] = rng.normal(0.0, 0.25, size=(nr - 1, nz - 1, ny - 1, 3))
    g = qexpg_np(xi)
    lam = np.zeros((nr + 1, nz + 1, ny + 1))
    lam[1:nr, 1:nz, 1:ny] = rng.normal(0.0, 0.25, size=(nr - 1, nz - 1, ny - 1))
    s_g = {k: (v.copy() if isinstance(v, np.ndarray) else [x.copy() for x in v]) for k, v in s_cpu.items()}
    s_g["u"][0] = qmul_np(qmul_np(g[:-1], s_cpu["u"][0]), qinv_np(g[1:]))
    s_g["u"][1] = qmul_np(qmul_np(g[:, :-1], s_cpu["u"][1]), qinv_np(g[:, 1:]))
    s_g["u"][2] = qmul_np(qmul_np(g[:, :, :-1], s_cpu["u"][2]), qinv_np(g[:, :, 1:]))
    s_g["b"][0] = s_cpu["b"][0] + (lam[1:] - lam[:-1])
    s_g["b"][1] = s_cpu["b"][1] + (lam[:, 1:] - lam[:, :-1])
    s_g["b"][2] = s_cpu["b"][2] + (lam[:, :, 1:] - lam[:, :, :-1])
    s_g["X"] = qrot_np(g, s_cpu["X"])
    s_g["vu"][0] = qrot_np(g[:-1], s_cpu["vu"][0])
    s_g["vu"][1] = qrot_np(g[:, :-1], s_cpu["vu"][1])
    s_g["vu"][2] = qrot_np(g[:, :, :-1], s_cpu["vu"][2])
    s_g["xv"] = qrot_np(g, s_cpu["xv"])
    eng.load_state_from_cpu(s_g["u"], s_g["b"], s_g["X"], s_g["chi"], s_g["a3_z"], s_g["a3_y"], sd["Ustar"],
                            s_g["vu"], s_g["bt"], s_g["xv"], s_g["hv"])
    st_pgg = obs.step_observables_gpu(eng, "A_close", 0.0, H0)
    err_e = float(np.max(np.abs(cp.asnumpy(obs.d_e2d) - e0)))
    err_Pvar = float(max(abs(st_pgg["P1_var"] - P1v0), abs(st_pgg["P2_var"] - P2v0)))
    err_S = float(max(np.max(np.abs(cp.asnumpy(obs.d_Sr) - Sr0)), np.max(np.abs(cp.asnumpy(obs.d_Sz) - Sz0)), err_Pvar))
    qg = obs.compute_snapshot_charges_and_fluxes_cpu(s_g)
    err_Q = float(max(abs(qg["Q_dP"] - q0["Q_dP"]), abs(qg["Q_FF"] - q0["Q_FF"]), abs(qg["B_U_float"] - q0["B_U_float"])))

    # 2. Unprojected 4th-order Gauss Ward + Hamiltonian convergence on synthetic patch
    eng.load_state_from_cpu(s_cpu["u"], s_cpu["b"], s_cpu["X"], s_cpu["chi"], s_cpu["a3_z"], s_cpu["a3_y"], sd["Ustar"],
                            s_cpu["vu"], s_cpu["bt"], s_cpu["xv"], s_cpu["hv"])
    g_errs = []; h_errs = []
    for nsteps in (8, 16):
        eng.load_state_from_cpu(s_cpu["u"], s_cpu["b"], s_cpu["X"], s_cpu["chi"], s_cpu["a3_z"], s_cpu["a3_y"], sd["Ustar"],
                                s_cpu["vu"], s_cpu["bt"], s_cpu["xv"], s_cpu["hv"])
        dt_u = 0.08 / nsteps
        for _ in range(nsteps):
            eng.step_rkmk4(dt_u, project=False)
        ge, qe = eng.compute_Q_and_gauss(eng.base)
        _, _, _, He = eng.compute_energy(eng.base)
        g_errs.append(ge / max(qe, 1e-30))
        h_errs.append(abs(He - H0) / H0)
    ord_g = math.log2(g_errs[0] / max(g_errs[1], 1e-30))
    ord_h = math.log2(h_errs[0] / max(h_errs[1], 1e-30))
    gauss_unit_ok = bool(ord_g > 3.8 and g_errs[1] < 1e-6)
    var_energy_ok = bool(ord_h > 3.8 and h_errs[1] < 1e-8)

    del eng, obs
    cp.get_default_memory_pool().free_all_blocks()

    # 3. Exact physical-frame face BCs (both y = -Y and y = +Y) on static R1 seeds
    prof = StaticCoreProfile(e1040_dir)
    err_minus_Y = 0.0
    err_plus_Y = 0.0
    for arm in ("S_single", "A_close", "A_far", "C_rebound"):
        sd_a = build_lattice_seed(prof, 64, 128, 16, 20.0, arm_specs(arm), w_sign=-1.0)
        # In the physical boundary frame: u0, u1 = I, vu0, vu1 = 0, X = T3, xv = 0 on BOTH y=0 and y=ny!
        for yi, tag in ((0, "m"), (-1, "p")):
            e_u0 = float(np.max(np.abs(sd_a["u"][0][:, :, yi, :] - np.array([0.0, 0.0, 0.0, 1.0]))))
            e_u1 = float(np.max(np.abs(sd_a["u"][1][:, :, yi, :] - np.array([0.0, 0.0, 0.0, 1.0]))))
            e_X = float(np.max(np.abs(sd_a["X"][:, :, yi, :] - np.array([0.0, 0.0, 1.0]))))
            e_v = float(max(np.max(np.abs(sd_a["vu"][0][:, :, yi, :])),
                            np.max(np.abs(sd_a["vu"][1][:, :, yi, :])),
                            np.max(np.abs(sd_a["xv"][:, :, yi, :]))))
            em = max(e_u0, e_u1, e_X, e_v)
            if tag == "m":
                err_minus_Y = max(err_minus_Y, em)
            else:
                err_plus_Y = max(err_plus_Y, em)
        # Also run continuous face check
        verify_face_identities(prof, arm_specs(arm), arm)

    # 4. Static R1 single-core triple-charge consistency check
    sd_st = build_lattice_seed(prof, 288, 576, 24, 31.5, [(0.0, 0.0, +1)], w_sign=-1.0)
    obs_st = M134bObservables(288, 576, 24, 31.5)
    q_st = obs_st.compute_snapshot_charges_and_fluxes_cpu(sd_st)
    triple_ok = bool(abs(q_st["Q_dP"] - 1.0) < 0.02 and abs(q_st["Q_FF"] - 1.0) < 0.02 and q_st["B_U"] == 1)
    del obs_st
    cp.get_default_memory_pool().free_all_blocks()

    pre = {
        "schema_version": "m13_4b_v2",
        "pure_gauge_max_err_e": err_e,
        "pure_gauge_max_err_S": err_S,
        "pure_gauge_max_err_Pvar": err_Pvar,
        "pure_gauge_max_err_Q": err_Q,
        "face_bc_minus_Y_ok": bool(err_minus_Y < 1e-10),
        "face_bc_minus_Y_err": err_minus_Y,
        "face_bc_plus_Y_ok": bool(err_plus_Y < 1e-10),
        "face_bc_plus_Y_err": err_plus_Y,
        "gauss_conservation_unit_ok": gauss_unit_ok,
        "variational_energy_work_unit_ok": var_energy_ok,
        "triple_charge_unit_ok": triple_ok,
    }
    write_strict_json(out_dir / "pre_exec.json", pre)
    print(f"Wrote {out_dir / 'pre_exec.json'}: {json.dumps(pre)}")
    return pre


def execute_single_run(run_key: str, out_dir: pathlib.Path, e1040_dir: pathlib.Path, pcg_rtol=1e-6):
    """Execute one registered primary run and write strict RFC-8259 raw/<run_key>.json."""
    spec = PRIMARY_ROSTER[run_key]
    arm = spec["arm"]
    nr, nz, ny, R = spec["Nr"], spec["Nz"], spec["Ny"], spec["R"]
    dt_fpi = spec["dt_fpi"]
    T_fpi = spec["T_fpi"]
    dt_rec_fpi = 0.05
    n_steps = int(round(T_fpi / dt_fpi))
    rec_stride = int(round(dt_rec_fpi / dt_fpi))
    n_snap = int(round(T_fpi / dt_rec_fpi)) + 1
    dt_cig = dt_fpi / F_CIGAR

    t0_wall = time.time()
    print(f"\n=== [{run_key}] {nr}x{nz}x{ny} R={R} dt={dt_fpi} fpi^-1 T={T_fpi} ({n_steps} steps, kk={spec['kk']}) ===", flush=True)

    prof = StaticCoreProfile(e1040_dir)
    sd = build_lattice_seed(prof, nr, nz, ny, R, arm_specs(arm), w_sign=-1.0)
    eng = M134bGPUEngine(nr, nz, ny, sd["h"], sd["dy"], sd["a_node"], sd["a_mid"], KAPPA, F_CIGAR, M_CIGAR, NC)
    eng.load_state_from_cpu(sd["u"], sd["b"], sd["X"], sd["chi"], sd["a3_z"], sd["a3_y"], sd["Ustar"],
                            sd["vu"], sd["bt"], sd["xv"], sd["hv"])
    p0 = eng.project_gauss(eng.base, rtol=1e-10, use_warm=False)
    W_proj_seed = abs(float(p0["dH_proj"]))
    _, _, _, H0 = eng.compute_energy(eng.base)
    q_norm_ref = max(float(p0["q_norm"]), 1e-30)
    print(f"  Seed ready in {time.time()-t0_wall:.1f}s: H0={H0*UNIT_MEV:.2f} MeV (H0_raw={H0:.6f}), "
          f"W_proj_seed/H0={W_proj_seed/H0:.3e}, post/pre={p0['post']/max(p0['pre'],1e-30):.2e} ({p0['iters']} it)", flush=True)

    obs = M134bObservables(nr, nz, ny, R)
    # Companion delta=0.12 G3 diagnostic on R2_A_close (exact apples-to-apples comparison on identical trajectory!)
    do_d12_diag = (run_key == "R2_A_close")
    obs_d12 = M134bObservables(nr, nz, ny, R, delta_fpi=0.12) if do_d12_diag else None
    if do_d12_diag:
        d12_E1 = np.zeros((1601, obs_d12.n_ych, obs_d12.L_max + 1), dtype=np.float64)
        d12_F1 = np.zeros((1601, obs_d12.n_ych, obs_d12.L_max + 1), dtype=np.float64)
        d12_E2 = np.zeros((1601, obs_d12.n_ych, obs_d12.L_max + 1), dtype=np.float64)
        d12_F2 = np.zeros((1601, obs_d12.n_ych, obs_d12.L_max + 1), dtype=np.float64)
        d12_rem = np.zeros(1601, dtype=np.float64)
        W2_win_d12 = 0.0
        W2_d12_cum = 0.0
        st0_d12 = obs_d12.step_observables_gpu(eng, arm, 0.0, H0)
        P2_d12_prev = st0_d12["P2_band"]

    # Matched dt_kk = 0.005 KK trace window [1.50, 9.50] (N_w = 1601, sampled every kk_stride steps)
    dt_kk_fpi = 0.005
    kk_stride = int(round(dt_kk_fpi / dt_fpi))
    kk_start_step = int(round(1.50 / dt_fpi))
    kk_end_step = int(round(9.50 / dt_fpi))
    n_w = (kk_end_step - kk_start_step) // kk_stride + 1
    assert (not spec["kk"]) or n_w == 1601
    hann_w = np.sin(np.pi * np.arange(n_w) / (n_w - 1)) ** 2 if spec["kk"] else None
    if spec["kk"]:
        kk_E1 = np.zeros((n_w, obs.n_ych, obs.L_max + 1), dtype=np.float64)
        kk_F1 = np.zeros((n_w, obs.n_ych, obs.L_max + 1), dtype=np.float64)
        kk_E2 = np.zeros((n_w, obs.n_ych, obs.L_max + 1), dtype=np.float64)
        kk_F2 = np.zeros((n_w, obs.n_ych, obs.L_max + 1), dtype=np.float64)
        kk_rem = np.zeros(n_w, dtype=np.float64)
        kk_t = np.round(1.50 + dt_kk_fpi * np.arange(n_w), 10)
    W2_win_step = 0.0
    W2_win_var_step = 0.0

    # Snapshot series containers
    is_single = (arm == "S_single")
    is_ann = arm in ("A_close", "A_far")
    is_reb = (arm == "C_rebound")
    series = {
        "t": [], "Q_dP": [], "Q_FF": [], "B_U": [],
        "z_core_1": [], "z_core_2": [],
        "high_k_frac": [], "core_rms_width_cigar": [], "W_proj_evol_cum": [],
        "H_chi1": None if is_single else [], "H_chi2": None if is_single else [],
        "W_chi1": None if is_single else [], "W_chi2": None if is_single else [],
        "H_com": [] if is_single else None, "W_com": [] if is_single else None,
        "P2_out": None if is_single else [], "P2_in": None if is_single else [],
        "W2_in": None if is_single else [], "max_e_chi1": None if is_single else [],
        "Q_dP_left": None if is_single else [], "Q_dP_right": None if is_single else [],
        "Q_dP_omega_L": None if is_single else [],
        "half_deg_L": [] if (is_ann or is_reb) else None, "half_deg_R": [] if (is_ann or is_reb) else None,
        "F_mid": None if is_single else [], "Q_mid_cum": None if is_single else [],
        "F_outer": None if is_single else [], "Q_outer_cum": None if is_single else [],
        "min_z0_antipode": None if is_single else [],
        "H_U_cores": [] if is_reb else None,
    }

    # Initial t = 0 observables
    st0 = obs.step_observables_gpu(eng, arm, 0.0, H0)
    q0 = obs.compute_snapshot_charges_and_fluxes_gpu(eng)

    W1_cum = 0.0; W2_cum = 0.0; W2_in_cum = 0.0; W_com_cum = 0.0
    Q_mid_cum = 0.0; Q_outer_cum = 0.0
    W_proj_evol = 0.0; W_proj_evol_t5 = None

    if is_single:
        H_com_0 = st0["H_com"]; P_com_prev = st0["P_com"]
        max_bal_com = 0.0; max_bal_r1 = None; max_bal_r2 = None
        max_bal_r1_band = None; max_bal_r2_band = None
    else:
        H1_0 = st0["H_chi1"]; H2_0 = st0["H_chi2"]
        P1_prev = st0["P1"]; P2_prev = st0["P2"]; P2_in_prev = st0["P2_in"]
        P1_band_prev = st0["P1_band"]; P2_band_prev = st0["P2_band"]
        W1_band_cum = 0.0; W2_band_cum = 0.0
        max_bal_r1 = 0.0; max_bal_r2 = 0.0; max_bal_com = None
        max_bal_r1_band = 0.0; max_bal_r2_band = 0.0
        F_mid_prev = q0["F_mid"]; F_outer_prev = q0["F_outer"]

    max_pre_g = 0.0; max_post_g = 0.0; max_pcg_r = 0.0
    max_hik = st0["high_k_frac"]
    min_width = st0["core_rms_width_cigar"] if st0["core_rms_width_cigar"] is not None else float("inf")

    def append_snap(t_val, st_now, q_now):
        series["t"].append(round(t_val, 10))
        series["Q_dP"].append(float(q_now["Q_dP"]))
        series["Q_FF"].append(float(q_now["Q_FF"]))
        series["B_U"].append(int(q_now["B_U"]))
        series["z_core_1"].append(st_now["z_core_1"])
        series["z_core_2"].append(st_now["z_core_2"])
        series["high_k_frac"].append(float(st_now["high_k_frac"]))
        series["core_rms_width_cigar"].append(st_now["core_rms_width_cigar"])
        series["W_proj_evol_cum"].append(float(W_proj_evol))
        if is_single:
            series["H_com"].append(float(st_now["H_com"]))
            series["W_com"].append(float(W_com_cum))
        else:
            series["H_chi1"].append(float(st_now["H_chi1"]))
            series["H_chi2"].append(float(st_now["H_chi2"]))
            series["W_chi1"].append(float(W1_cum))
            series["W_chi2"].append(float(W2_cum))
            series["P2_out"].append(float(st_now["P2_out"]))
            series["P2_in"].append(float(st_now["P2_in"]))
            series["W2_in"].append(float(W2_in_cum))
            series["max_e_chi1"].append(float(st_now["max_e_chi1"]))
            series["Q_dP_left"].append(float(q_now["Q_dP_left"]))
            series["Q_dP_right"].append(float(q_now["Q_dP_right"]))
            series["Q_dP_omega_L"].append(float(q_now["Q_dP_omega_L"]))
            series["F_mid"].append(float(q_now["F_mid"]))
            series["Q_mid_cum"].append(float(Q_mid_cum))
            series["F_outer"].append(float(q_now["F_outer"]))
            series["Q_outer_cum"].append(float(Q_outer_cum))
            series["min_z0_antipode"].append(float(q_now["min_z0_antipode"]))
            if is_ann or is_reb:
                series["half_deg_L"].append(q_now["half_deg_L"])
                series["half_deg_R"].append(q_now["half_deg_R"])
            if is_reb:
                series["H_U_cores"].append(st_now.get("H_U_cores"))

    append_snap(0.0, st0, q0)

    # Optional mid-run preemption checkpoint resume (every 500 steps, synced to Drive)
    ckpt_dir = out_dir / "ckpt"
    ckpt_path = ckpt_dir / f"{run_key}.pkl"
    drive_remote = os.environ.get("COLAB_DRIVE_REMOTE", "").strip()
    start_step = 1
    if ckpt_path.exists():
        with open(ckpt_path, "rb") as fck:
            ck = pickle.load(fck)
        if ck.get("run_key") == run_key and ck.get("n_steps") == n_steps:
            st_c = ck["state_cpu"]
            eng.load_state_from_cpu(
                st_c["u"], st_c["b"], st_c["X"], st_c["chi"], st_c["a3_z"], st_c["a3_y"], sd["Ustar"],
                st_c["vu"], st_c["bt"], st_c["xv"], st_c["hv"],
            )
            start_step = int(ck["step"]) + 1
            W1_cum = ck["W1_cum"]; W2_cum = ck["W2_cum"]; W2_in_cum = ck["W2_in_cum"]; W_com_cum = ck["W_com_cum"]
            Q_mid_cum = ck["Q_mid_cum"]; Q_outer_cum = ck["Q_outer_cum"]
            W_proj_evol = ck["W_proj_evol"]; W_proj_evol_t5 = ck["W_proj_evol_t5"]
            max_bal_r1 = ck["max_bal_r1"]; max_bal_r2 = ck["max_bal_r2"]; max_bal_com = ck["max_bal_com"]
            max_pre_g = ck["max_pre_g"]; max_post_g = ck["max_post_g"]; max_pcg_r = ck["max_pcg_r"]
            max_hik = ck["max_hik"]; min_width = ck["min_width"]
            W2_win_step = ck["W2_win_step"]; W2_win_var_step = ck["W2_win_var_step"]
            series = ck["series"]
            if is_single:
                P_com_prev = ck["P_com_prev"]
            else:
                P1_prev = ck["P1_prev"]; P2_prev = ck["P2_prev"]; P2_in_prev = ck["P2_in_prev"]
                P1_band_prev = ck.get("P1_band_prev", P1_prev)
                P2_band_prev = ck.get("P2_band_prev", P2_prev)
                W1_band_cum = ck.get("W1_band_cum", W1_cum)
                W2_band_cum = ck.get("W2_band_cum", W2_cum)
                max_bal_r1_band = ck.get("max_bal_r1_band", max_bal_r1)
                max_bal_r2_band = ck.get("max_bal_r2_band", max_bal_r2)
                F_mid_prev = ck["F_mid_prev"]; F_outer_prev = ck["F_outer_prev"]
            if spec["kk"]:
                kk_E1[:] = ck["kk_E1"]; kk_F1[:] = ck["kk_F1"]
                kk_E2[:] = ck["kk_E2"]; kk_F2[:] = ck["kk_F2"]; kk_rem[:] = ck["kk_rem"]
            if do_d12_diag and ck.get("d12_E1") is not None:
                d12_E1[:] = ck["d12_E1"]; d12_F1[:] = ck["d12_F1"]
                d12_E2[:] = ck["d12_E2"]; d12_F2[:] = ck["d12_F2"]; d12_rem[:] = ck["d12_rem"]
                W2_win_d12 = ck["W2_win_d12"]; W2_d12_cum = ck["W2_d12_cum"]; P2_d12_prev = ck["P2_d12_prev"]
            print(f"  [CKPT RESUME] Loaded {ckpt_path} at step {start_step - 1}/{n_steps}!", flush=True)

    t_loop0 = time.time()
    step_t5 = int(round(5.0 / dt_fpi))
    for step in range(start_step, n_steps + 1):
        q_floor = 1e-2 * q_norm_ref
        pinfo = eng.step_rkmk4(dt_cig, project=True, rtol=pcg_rtol, atol_q=1e-11, q_ref_floor=q_floor)
        t_fpi = step * dt_fpi

        denom_q = max(float(pinfo["q_norm"]), q_floor)
        max_pre_g = max(max_pre_g, float(pinfo["pre"]) / denom_q)
        max_post_g = max(max_post_g, float(pinfo["post"]) / denom_q)
        max_pcg_r = max(max_pcg_r, float(pinfo["pcg_rel"]))
        W_proj_evol += abs(float(pinfo["dH_proj"]))
        if step == step_t5:
            W_proj_evol_t5 = float(W_proj_evol)

        st_i = obs.step_observables_gpu(eng, arm, t_fpi, H0)
        max_hik = max(max_hik, float(st_i["high_k_frac"]))
        if st_i["core_rms_width_cigar"] is not None:
            min_width = min(min_width, float(st_i["core_rms_width_cigar"]))

        fluxes_i = None
        if is_single:
            W_com_cum += 0.5 * dt_cig * (P_com_prev + st_i["P_com"])
            P_com_prev = st_i["P_com"]
            max_bal_com = max(max_bal_com, abs(st_i["H_com"] + W_com_cum - H_com_0) / H0)
        else:
            W1_cum += 0.5 * dt_cig * (P1_prev + st_i["P1"])
            W2_cum += 0.5 * dt_cig * (P2_prev + st_i["P2"])
            W1_band_cum += 0.5 * dt_cig * (P1_band_prev + st_i["P1_band"])
            W2_band_cum += 0.5 * dt_cig * (P2_band_prev + st_i["P2_band"])
            W2_in_cum += 0.5 * dt_cig * (P2_in_prev + st_i["P2_in"])
            P1_prev, P2_prev, P2_in_prev = st_i["P1"], st_i["P2"], st_i["P2_in"]
            P1_band_prev, P2_band_prev = st_i["P1_band"], st_i["P2_band"]
            max_bal_r1 = max(max_bal_r1, abs(st_i["H_chi1"] + W1_cum - H1_0) / H0)
            max_bal_r2 = max(max_bal_r2, abs(st_i["H_chi2"] + W2_cum - H2_0) / H0)
            max_bal_r1_band = max(max_bal_r1_band, abs(st_i["H_chi1"] + W1_band_cum - H1_0) / H0)
            max_bal_r2_band = max(max_bal_r2_band, abs(st_i["H_chi2"] + W2_band_cum - H2_0) / H0)
            if do_d12_diag:
                st_d12 = obs_d12.step_observables_gpu(eng, arm, t_fpi, H0)
                W2_d12_cum += 0.5 * dt_cig * (P2_d12_prev + st_d12["P2_band"])
                P2_d12_prev = st_d12["P2_band"]
            # Solver-cadence Stokes charge flux integration (100x tighter than snapshot cadence!)
            F_mid_i, F_outer_i = obs.compute_stokes_fluxes_gpu(eng)
            Q_mid_cum += 0.5 * dt_cig * (F_mid_prev + F_mid_i)
            Q_outer_cum += 0.5 * dt_cig * (F_outer_prev + F_outer_i)
            F_mid_prev, F_outer_prev = F_mid_i, F_outer_i
            fluxes_i = (F_mid_i, F_outer_i)

        # Matched dt_kk = 0.005 KK shell extraction on [1.50, 9.50] (sampled every kk_stride steps)
        # W2_win_step integrates P2_band (matching KK modal + remainder band Parseval);
        # W2_win_var_step integrates P2_var on the identical 0.005 sample grid for explicit band-vs-var audit!
        if spec["kk"] and kk_start_step <= step <= kk_end_step and (step - kk_start_step) % kk_stride == 0:
            jw = (step - kk_start_step) // kk_stride
            inv_f = 1.0 / F_CIGAR
            inv_sf = 1.0 / math.sqrt(F_CIGAR)
            E1, F1, E2, F2, P2_rem_cig = obs.extract_kk_shell_gpu(eng, st_i["P2_band"])
            kk_E1[jw] = E1 * inv_sf; kk_F1[jw] = F1 * inv_sf
            kk_E2[jw] = E2 * inv_sf; kk_F2[jw] = F2 * inv_sf
            kk_rem[jw] = P2_rem_cig * inv_f
            W2_win_step += dt_kk_fpi * float(hann_w[jw] ** 2) * (st_i["P2_band"] * inv_f)
            W2_win_var_step += dt_kk_fpi * float(hann_w[jw] ** 2) * (st_i["P2_var"] * inv_f)
            if do_d12_diag:
                e1d, f1d, e2d, f2d, remd = obs_d12.extract_kk_shell_gpu(eng, st_d12["P2_band"])
                d12_E1[jw] = e1d * inv_sf; d12_F1[jw] = f1d * inv_sf
                d12_E2[jw] = e2d * inv_sf; d12_F2[jw] = f2d * inv_sf
                d12_rem[jw] = remd * inv_f
                W2_win_d12 += dt_kk_fpi * float(hann_w[jw] ** 2) * (st_d12["P2_band"] * inv_f)

        # Snapshot every dt_rec = 0.05 fpi^-1
        if step % rec_stride == 0:
            qi = obs.compute_snapshot_charges_and_fluxes_gpu(eng, fluxes=fluxes_i)
            append_snap(t_fpi, st_i, qi)

        # Preemption-proof mid-run checkpoint every 1000 steps (async non-blocking Drive upload!)
        if step % 1000 == 0 and step < n_steps:
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            ck_tmp = ckpt_path.with_suffix(".tmp")
            ck_obj = {
                "run_key": run_key, "n_steps": n_steps, "step": step,
                "state_cpu": obs.pull_state_cpu(eng),
                "W1_cum": W1_cum, "W2_cum": W2_cum, "W2_in_cum": W2_in_cum, "W_com_cum": W_com_cum,
                "W1_band_cum": 0.0 if is_single else W1_band_cum,
                "W2_band_cum": 0.0 if is_single else W2_band_cum,
                "Q_mid_cum": Q_mid_cum, "Q_outer_cum": Q_outer_cum,
                "W_proj_evol": W_proj_evol, "W_proj_evol_t5": W_proj_evol_t5,
                "max_bal_r1": max_bal_r1, "max_bal_r2": max_bal_r2, "max_bal_com": max_bal_com,
                "max_bal_r1_band": max_bal_r1_band, "max_bal_r2_band": max_bal_r2_band,
                "max_pre_g": max_pre_g, "max_post_g": max_post_g, "max_pcg_r": max_pcg_r,
                "max_hik": max_hik, "min_width": min_width,
                "W2_win_step": W2_win_step, "W2_win_var_step": W2_win_var_step,
                "series": series,
                "P_com_prev": P_com_prev if is_single else None,
                "P1_prev": None if is_single else P1_prev,
                "P2_prev": None if is_single else P2_prev,
                "P1_band_prev": None if is_single else P1_band_prev,
                "P2_band_prev": None if is_single else P2_band_prev,
                "P2_in_prev": None if is_single else P2_in_prev,
                "F_mid_prev": None if is_single else F_mid_prev,
                "F_outer_prev": None if is_single else F_outer_prev,
                "kk_E1": kk_E1 if spec["kk"] else None, "kk_F1": kk_F1 if spec["kk"] else None,
                "kk_E2": kk_E2 if spec["kk"] else None, "kk_F2": kk_F2 if spec["kk"] else None,
                "kk_rem": kk_rem if spec["kk"] else None,
                "d12_E1": d12_E1 if do_d12_diag else None, "d12_F1": d12_F1 if do_d12_diag else None,
                "d12_E2": d12_E2 if do_d12_diag else None, "d12_F2": d12_F2 if do_d12_diag else None,
                "d12_rem": d12_rem if do_d12_diag else None,
                "W2_win_d12": W2_win_d12 if do_d12_diag else None,
                "W2_d12_cum": W2_d12_cum if do_d12_diag else None,
                "P2_d12_prev": P2_d12_prev if do_d12_diag else None,
            }
            with open(ck_tmp, "wb") as fck:
                pickle.dump(ck_obj, fck, protocol=pickle.HIGHEST_PROTOCOL)
            ck_tmp.replace(ckpt_path)
            if drive_remote:
                subprocess.Popen(["rclone", "copy", str(ckpt_path), f"{drive_remote}/m13_4_1_v3_out/ckpt", "--retries", "2"],
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            print(f"  [CKPT SAVED async] {ckpt_path.name} @ step {step}/{n_steps} ({ckpt_path.stat().st_size/1e6:.1f} MB)", flush=True)

        if step % max(1, n_steps // 10) == 0 or step == n_steps:
            el = time.time() - t_loop0
            done_s = max(1, step - start_step + 1)
            eta = el * (n_steps - step) / done_s
            if is_single:
                print(f"  step {step:4d}/{n_steps} (t={t_fpi:5.2f}) | bal_com={max_bal_com:.2e} "
                      f"H_com/H0={st_i['H_com']/H0:.4f} z={st_i['z_core_1']:.3f} | {el:.1f}s (ETA {eta:.1f}s)", flush=True)
            else:
                print(f"  step {step:4d}/{n_steps} (t={t_fpi:5.2f}) | H1/H0={st_i['H_chi1']/H0:.4f} "
                      f"W2/H0={W2_cum/H0:.4f} bal1={max_bal_r1:.2e} bal2={max_bal_r2:.2e} "
                      f"postG={max_post_g:.1e} | {el:.1f}s (ETA {eta:.1f}s)", flush=True)

    # Package kk_traces (prune identically-zero channels < 1e-14 to keep JSON compact while preserving exact Parseval!)
    kk_traces_obj = None
    if spec["kk"]:
        channels = []
        pruned_rem = kk_rem.copy()
        for yc, (cname, sp_name, n_idx, mass_v, m_ang, ph_comp) in enumerate(obs.ych_meta):
            for ell in range(obs.L_max + 1):
                if m_ang >= 1 and ell == 0:
                    continue
                e1 = kk_E1[:, yc, ell]; f1 = kk_F1[:, yc, ell]
                e2 = kk_E2[:, yc, ell]; f2 = kk_F2[:, yc, ell]
                mx = max(float(np.max(np.abs(e1))), float(np.max(np.abs(f1))),
                         float(np.max(np.abs(e2))), float(np.max(np.abs(f2))))
                if mx < 1e-12:
                    pruned_rem += e2 * f2
                    continue
                channels.append({
                    "id": f"{cname}_l{ell}",
                    "species": sp_name,
                    "n": int(n_idx),
                    "ell": int(ell),
                    "mass_fpi": float(mass_v),
                    "phase_component": ph_comp,
                    "E_r1": e1.tolist(),
                    "F_r1": f1.tolist(),
                    "E_r2": e2.tolist(),
                    "F_r2": f2.tolist(),
                })
        kk_traces_obj = {
            "r1_fpi": 1.50,
            "r2_fpi": 1.90,
            "t_start_fpi": 1.50,
            "t_end_fpi": 9.50,
            "dt_fpi": float(dt_kk_fpi),
            "N_w": int(n_w),
            "t": kk_t.tolist(),
            "kk_masses_fpi": {
                "pion": float(obs.M_pi_fpi),
                "singlet": 0.0,
                "vector": [float(m) for m in obs.M_vec_fpi],
            },
            "channels": channels,
            "remainder_flux_r2": pruned_rem.tolist(),
        }

    assert len(series["t"]) == n_snap
    rec = {
        "schema_version": "m13_4b_v2",
        "run_key": run_key,
        "rung": spec["rung"],
        "arm": arm,
        "grid": {
            "Nr": nr, "Nz": nz, "Ny": ny,
            "R_cigar": float(R), "Y_cigar": float(Y_HALF),
            "h_rz_cigar": float(sd["h"]), "dy_cigar": float(sd["dy"]),
            "dt_solver_fpi": float(dt_fpi), "dt_rec_fpi": float(dt_rec_fpi), "T_fpi": float(T_fpi),
        },
        "H0": float(H0),
        "W_proj_seed": float(W_proj_seed),
        "per_step_extrema": {
            "n_steps": int(n_steps),
            "max_pre_gauss_resid": float(max_pre_g),
            "max_post_gauss_resid": float(max_post_g),
            "max_pcg_resid": float(max_pcg_r),
            "W_proj_evol": float(W_proj_evol),
            "W_proj_evol_t5": float(W_proj_evol_t5) if W_proj_evol_t5 is not None else float(W_proj_evol),
            "max_balance_r1": float(max_bal_r1) if max_bal_r1 is not None else None,
            "max_balance_r2": float(max_bal_r2) if max_bal_r2 is not None else None,
            "max_balance_r1_band": float(max_bal_r1_band) if max_bal_r1_band is not None else None,
            "max_balance_r2_band": float(max_bal_r2_band) if max_bal_r2_band is not None else None,
            "max_balance_com": float(max_bal_com) if max_bal_com is not None else None,
            "W2_band_T": float(W2_band_cum) if not is_single else None,
            "W2_win_step": float(W2_win_step) if spec["kk"] else None,
            "W2_win_var_step": float(W2_win_var_step) if spec["kk"] else None,
            "max_high_k_frac": float(max_hik),
            "min_core_rms_width_cigar": float(min_width),
        },
        "series": series,
        "kk_traces": kk_traces_obj,
    }
    out_path = out_dir / "raw" / f"{run_key}.json"
    write_strict_json(out_path, rec)
    if do_d12_diag:
        d12_ch = []
        d12_prem = d12_rem.copy()
        for yc, (cname, sp_name, n_idx, mass_v, m_ang, ph_comp) in enumerate(obs_d12.ych_meta):
            for ell in range(obs_d12.L_max + 1):
                if m_ang >= 1 and ell == 0:
                    continue
                e1 = d12_E1[:, yc, ell]; f1 = d12_F1[:, yc, ell]
                e2 = d12_E2[:, yc, ell]; f2 = d12_F2[:, yc, ell]
                mx = max(float(np.max(np.abs(e1))), float(np.max(np.abs(f1))),
                         float(np.max(np.abs(e2))), float(np.max(np.abs(f2))))
                if mx < 1e-12:
                    d12_prem += e2 * f2
                    continue
                d12_ch.append({
                    "id": f"{cname}_l{ell}", "species": sp_name, "n": int(n_idx), "ell": int(ell),
                    "mass_fpi": float(mass_v), "phase_component": ph_comp,
                    "E_r1": e1.tolist(), "F_r1": f1.tolist(), "E_r2": e2.tolist(), "F_r2": f2.tolist(),
                })
        d12_rec = {
            "run_key": f"{run_key}_delta012_diag", "delta_fpi": 0.12, "H0": float(H0),
            "W2_band_T": float(W2_d12_cum), "W2_win_step": float(W2_win_d12),
            "kk_traces": {
                "r1_fpi": 1.50, "r2_fpi": 1.90, "t_start_fpi": 1.50, "t_end_fpi": 9.50,
                "dt_fpi": float(dt_kk_fpi), "N_w": int(n_w), "t": kk_t.tolist(),
                "kk_masses_fpi": {"pion": float(obs_d12.M_pi_fpi), "singlet": 0.0, "vector": [float(m) for m in obs_d12.M_vec_fpi]},
                "channels": d12_ch, "remainder_flux_r2": d12_prem.tolist(),
            },
        }
        write_strict_json(out_dir / "raw" / f"{run_key}_delta012_diag.json", d12_rec)
        print(f"  SAVED companion delta=0.12 G3 diagnostic: {run_key}_delta012_diag.json", flush=True)
    if ckpt_path.exists():
        ckpt_path.unlink()
    print(f"  SAVED {out_path} ({out_path.stat().st_size / 1e6:.2f} MB) in {time.time()-t0_wall:.1f}s!", flush=True)

    del eng, obs
    cp.get_default_memory_pool().free_all_blocks()
    return out_path


def build_receipt(out_dir: pathlib.Path, commit_pin: str):
    files = {}
    for rel in sorted(["pre_exec.json", "g6_audit.json"] + [f"raw/{k}.json" for k in list(PRIMARY_ROSTER.keys()) + ["G6_A_close", "G6_C_rebound"]]):
        p = out_dir / rel
        if p.exists():
            data = p.read_bytes()
            files[rel] = {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
    receipt = {"schema_version": "m13_4b_v2", "commit_pin": commit_pin, "files": files}
    write_strict_json(out_dir / "m13_4b_receipt.json", receipt)
    return receipt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["pre_exec", "run", "all_primary", "receipt"], required=True)
    ap.add_argument("--run-key", default=None)
    ap.add_argument("--out-dir", default="m13_4b_out")
    ap.add_argument("--e1040-dir", default="entry_1040")
    ap.add_argument("--commit-pin", default="UNPINNED")
    ap.add_argument("--allow-registered-runs", action="store_true",
                    help="Required safety gate: ONLY pass after PR #845 is merged!")
    args = ap.parse_args()

    out_dir = pathlib.Path(args.out_dir)
    e1040_dir = pathlib.Path(args.e1040_dir)

    if args.mode == "pre_exec":
        run_pre_exec_checks(out_dir, e1040_dir)
    elif args.mode == "receipt":
        build_receipt(out_dir, args.commit_pin)
    elif args.mode == "run":
        if not args.allow_registered_runs:
            raise SystemExit("REFUSING registered dynamical run without --allow-registered-runs (wait for PR #845 merge!)")
        execute_single_run(args.run_key, out_dir, e1040_dir)
    elif args.mode == "all_primary":
        if not args.allow_registered_runs:
            raise SystemExit("REFUSING registered dynamical runs without --allow-registered-runs (wait for PR #845 merge!)")
        run_pre_exec_checks(out_dir, e1040_dir)
        for rk in PRIMARY_ROSTER:
            out_f = out_dir / "raw" / f"{rk}.json"
            if out_f.exists():
                print(f"  [SKIP existing] {out_f}")
                continue
            execute_single_run(rk, out_dir, e1040_dir)


if __name__ == "__main__":
    main()
