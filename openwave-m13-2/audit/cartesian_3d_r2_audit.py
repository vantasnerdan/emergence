"""
Independent Solver 1 (R2 refinement check): N=96, L=8.0, h=0.08333, dt=0.008.
Uses the exact same 2nd-order central FD + 2nd-order geodesic Velocity-Verlet solver
from cartesian_3d_audit.py to test whether the R1 coarse-grid O(h^2) borderline
misses (phi0_min, B_err, gauss_rel) vanish cleanly under mesh refinement R1 -> R2.
"""
import json
import os
from cartesian_3d_audit import G_OMEGA, solve_static_bvp, run_3d_arm


def main():
    print("=" * 72)
    print("INDEPENDENT SOLVER 1 (R2): N=96, L=8.0, h=0.08333, 2nd-order FD + VV")
    print("=" * 72)
    sol_bvp = solve_static_bvp()
    results = {"solver": "3D_2nd_order_central_FD_geodesic_velocity_verlet_R2", "runs": {}}

    configs = [
        ("R2_A0", G_OMEGA, 96, 8.0, 30.0, 0.008, 1.5, 0.0,  1.0, 0.5),
        ("R2_A2", G_OMEGA, 96, 8.0, 30.0, 0.008, 1.5, 0.05, 1.0, 0.5),
        ("R2_C0", 0.0,     96, 8.0, 15.0, 0.008, 1.5, 0.0,  1.0, 0.1),
    ]

    for name, gw, N, L, Tend, dt, gmax, shear, rscale, sdt in configs:
        print(f"\n--- Running {name} (N={N}, L={L}, g_w={gw}, shear={shear}, T={Tend}, dt={dt}) ---")
        summ, hist = run_3d_arm(
            sol_bvp, name, gw, N=N, L=L, T_end=Tend, dt=dt,
            gamma_max=gmax, shear_eps=shear, radial_scale=rscale, sample_dt=sdt
        )
        print(f"  Done in {summ['wall_seconds']}s | H0={summ['H0']:.4f} (cent {summ['H0_cent']:.4f}), "
              f"E_abs/H0={summ['E_abs_frac']:.4e}, ledger_drift={summ['max_ledger_drift_rel']:.3e}")
        print(f"  B: {summ['B0']:.5f} -> {summ['B_final']:.5f} (min {summ['B_min']:.5f}, max_err={summ['max_B_rel_err']:.4f})")
        print(f"  r_rms: {summ['r_rms_0']:.5f} -> [{summ['r_rms_min']:.5f} ({summ['r_rms_min_ratio']:.3f}), "
              f"{summ['r_rms_max']:.5f} ({summ['r_rms_max_ratio']:.3f})], final={summ['r_rms_final']:.5f}, "
              f"mean[15,30]={summ['r_mean_15_30']}")
        print(f"  phi0_min: init={summ['phi0_min_initial']:.5f}, worst={summ['phi0_min_worst']:.5f} | "
              f"gauss_rel={summ['max_gauss_rel']:.3e}, norm_err={summ['max_norm_err']:.3e}")
        print(f"  collapse_t(<0.5 r0)={summ['collapse_time_half_r0']}, unwind_t(>15% B)={summ['unwind_time_15pct_B']}")
        print(f"  G1_checks = {summ['G1_checks']}")
        results["runs"][name] = {"summary": summ, "history": hist}

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cartesian_3d_r2_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved R2 3D audit results to {out_path}")


if __name__ == "__main__":
    main()
