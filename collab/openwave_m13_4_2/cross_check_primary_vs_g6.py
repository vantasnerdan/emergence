#!/usr/bin/env python3
"""Internal cross-solver verification (Primary RKMK4 vs Clean-Room Independent G6)
STRICTLY on already-known A_close (v=+/-0.25, d0=1.20) — ZERO A_fast runs!"""
from __future__ import annotations

import json
import pathlib
import sys
import numpy as np
import cupy as cp

from m13_4b_gpu_engine import M134bGPUEngine
from m13_4b_seed import StaticCoreProfile, build_lattice_seed, F_CIGAR, M_CIGAR, KAPPA, NC
from m13_4b_observables import M134bObservables
import m13_4_2_g6_indep as G6
import m13_4_2_replay as R2


def run_cross_check(e1040_dir: pathlib.Path, g6_cal_dir: pathlib.Path):
    prof = StaticCoreProfile(e1040_dir)
    g_prof = G6.StaticCoreProfile(e1040_dir)
    d_c = 1.20 / F_CIGAR
    specs = [(-0.5 * d_c, +0.25, +1), (+0.5 * d_c, -0.25, -1)]
    dt_fpi = 0.0025
    dt_cig = dt_fpi / F_CIGAR

    for label, nr, nz, ny, nsteps, do_prim in (
        ("cal_84x168x24", 84, 168, 24, 20, True),
        ("med_168x336x24", 168, 336, 24, 10, True),
        ("R1_288x576x24_G6_vs_852ref", 288, 576, 24, 5, False),
    ):
        R = 31.5
        print(f"\n=== Cross-Check [{label}] A_close ({nsteps} steps @ dt={dt_fpi}) ===", flush=True)
        # Archived #852 R1_A_close primary reference H0 (not a fresh paired run on local 8GB GPU)
        H0_p = 6.035552233691531
        st0_p = q0_p = qT_p = None
        HT_p = H1T_p = max_b1_p = max_b2_p = 0.0
        if do_prim:
            sd = build_lattice_seed(prof, nr, nz, ny, R, specs, w_sign=-1.0)
            eng = M134bGPUEngine(nr, nz, ny, sd["h"], sd["dy"], sd["a_node"], sd["a_mid"], KAPPA, F_CIGAR, M_CIGAR, NC)
            eng.load_state_from_cpu(sd["u"], sd["b"], sd["X"], sd["chi"], sd["a3_z"], sd["a3_y"], sd["Ustar"],
                                    sd["vu"], sd["bt"], sd["xv"], sd["hv"])
            p0 = eng.project_gauss(eng.base, rtol=1e-11, use_warm=False)
            _, _, _, H0_p = eng.compute_energy(eng.base)
            q_fl = 1e-2 * max(float(p0["q_norm"]), 1e-30)
            obs = M134bObservables(nr, nz, ny, R, delta_fpi=0.05)
            st0_p = obs.step_observables_gpu(eng, "A_close", 0.0, H0_p)
            q0_p = obs.compute_snapshot_charges_and_fluxes_gpu(eng)
            W1_p = W2_p = 0.0
            P1p, P2p = st0_p["P1_var"], st0_p["P2_var"]
            for s in range(1, nsteps + 1):
                eng.step_rkmk4(dt_cig, project=True, rtol=1e-6, atol_q=1e-11, q_ref_floor=q_fl)
                st = obs.step_observables_gpu(eng, "A_close", s * dt_fpi, H0_p)
                W1_p += 0.5 * dt_cig * (P1p + st["P1_var"])
                W2_p += 0.5 * dt_cig * (P2p + st["P2_var"])
                P1p, P2p = st["P1_var"], st["P2_var"]
                max_b1_p = max(max_b1_p, abs(st["H_chi1"] + W1_p - st0_p["H_chi1"]) / H0_p)
                max_b2_p = max(max_b2_p, abs(st["H_chi2"] + W2_p - st0_p["H_chi2"]) / H0_p)
            _, _, _, HT_p = eng.compute_energy(eng.base)
            qT_p = obs.compute_snapshot_charges_and_fluxes_gpu(eng)
            H1T_p = st["H_chi1"]
            del eng, obs
            cp.get_default_memory_pool().free_all_blocks()

        # Clean-Room Independent Spatial-Operator G6 (2x2 SU(2) matrices + Verlet-Midpoint-CS)
        sol = G6.CleanRoomG6Solver(nr, nz, ny, R_cig=R, r1_fpi=1.50, r2_fpi=1.90, delta_fpi=0.05)
        init_g = sol.init_boosted_pair(g_prof, d0_fpi=1.20, v0=0.25, sign_B2=-1)
        H0_g = float(init_g["H0"])
        gq_fl = 1e-2 * float(init_g["Q_scale0"])
        ep0 = sol.compute_energy_and_pvar()
        sq0 = sol.compute_stokes_and_q()
        H1_0g, H2_0g = float(ep0["H_chi1"]), float(ep0["H_chi2"])
        W1_g = W2_g = 0.0
        P1g, P2g = float(ep0["P1_var"]), float(ep0["P2_var"])
        max_b1_g = max_b2_g = 0.0
        for s in range(1, nsteps + 1):
            sol.step_verlet_midpoint_cs(dt_cig, Q_scale_floor=gq_fl, project=True, fsal_cs=True)
            sol.compute_cs_forces(sol.Er, sol.Ez, sol.Ey, sol.er, sol.ez, sol.ey, sol.Eph, sol.eph)
            ep = sol.compute_energy_and_pvar()
            W1_g += 0.5 * dt_cig * (P1g + float(ep["P1_var"]))
            W2_g += 0.5 * dt_cig * (P2g + float(ep["P2_var"]))
            P1g, P2g = float(ep["P1_var"]), float(ep["P2_var"])
            max_b1_g = max(max_b1_g, abs(float(ep["H_chi1"]) + W1_g - H1_0g) / H0_g)
            max_b2_g = max(max_b2_g, abs(float(ep["H_chi2"]) + W2_g - H2_0g) / H0_g)
        HT_g = float(ep["H"])
        H1T_g = float(ep["H_chi1"])
        sqT = sol.compute_stokes_and_q()
        del sol
        cp.get_default_memory_pool().free_all_blocks()

        ref_note = " (archived #852 R1_A_close ref)" if not do_prim else ""
        print(f"  t=0  H0    : prim={H0_p:.8f}{ref_note}  G6={H0_g:.8f}  rel_diff={abs(H0_p-H0_g)/H0_p:.3e}")
        if do_prim:
            print(f"  t=0  H1/H0 : prim={st0_p['H_chi1']/H0_p:.8f}  G6={H1_0g/H0_g:.8f}  diff={abs(st0_p['H_chi1']/H0_p-H1_0g/H0_g):.3e}")
            print(f"  t=0  Q_L   : prim={q0_p['Q_dP_left']:.6f}  G6={float(sq0['Q_left']):.6f}  diff={abs(q0_p['Q_dP_left']-float(sq0['Q_left'])):.3e}")
            print(f"  t=T  HT/H0 : prim={HT_p/H0_p:.8f}  G6={HT_g/H0_g:.8f}  diff={abs(HT_p/H0_p-HT_g/H0_g):.3e}")
            print(f"  t=T  H1/H0 : prim={H1T_p/H0_p:.8f}  G6={H1T_g/H0_g:.8f}  diff={abs(H1T_p/H0_p-H1T_g/H0_g):.3e}")
            print(f"  t=T  bal1/2: prim=({max_b1_p:.2e},{max_b2_p:.2e})  G6=({max_b1_g:.2e},{max_b2_g:.2e})")
            print(f"  t=T  Q_dP  : prim={qT_p['Q_dP']:.3e}  G6={float(sqT['Q_dP']):.3e}")
        else:
            print(f"  t=0  H1/H0 : G6={H1_0g/H0_g:.8f}  Q_L={float(sq0['Q_left']):.6f}")
            print(f"  t=T  HT/H0 : G6={HT_g/H0_g:.8f}  bal1/2=({max_b1_g:.2e},{max_b2_g:.2e})  Q_dP={float(sqT['Q_dP']):.3e}")

    # Validate G6_cal_A_close.json + g6_audit.json schema fields against m13_4_2_replay.py
    cal_g6a = json.loads((g6_cal_dir / "g6_audit.json").read_text())
    cal_run = json.loads((g6_cal_dir / "raw" / "G6_cal_A_close.json").read_text())
    print("\n=== G6 Calibration Schema Audit ===")
    print("  g6_audit keys:", sorted(cal_g6a.keys()))
    print("  g6_audit errs:", R2.validate_g6_audit(cal_g6a, {"H0": cal_run["H0"], "Q_dP_T": cal_run["series"]["Q_dP"][-1]}))
    print("  cal_run top keys:", sorted(cal_run.keys()))
    print("  cal_run instrument:", cal_run.get("instrument"))
    print("  cal_run step_series len:", {k: len(v) for k, v in (cal_run.get("step_series") or {}).items()})


if __name__ == "__main__":
    run_cross_check(pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]))
