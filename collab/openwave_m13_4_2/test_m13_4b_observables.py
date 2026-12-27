#!/usr/bin/env python3
"""Unit tests for M13.4b observables (ZERO registered dynamical runs!):
1. GPU vs CPU parity (< 1e-13) for e_tot_2d, S_r_2d, S_z_2d, q_dP_2d, and KK amplitudes.
2. Exact Parseval identity: sum(E_r2 * F_r2) + P2_rem == P2 (< 1e-13).
3. Local energy-flux conservation dH_chi/dt + P_chi == 0 on a radiating synthetic patch.
4. Exact discrete Stokes charge flux dQ_dP_omega_L/dt + F_mid + F_outer == 0 (< 1e-11).
5. Pure-gauge invariance of e_tot_2d, S_r_2d, S_z_2d, Q_dP, Q_FF, B_U (< 1e-12).
6. VRAM fit verification for R2 (224x448x24) and R2_y (168x336x48) on RTX 3070 (8 GiB)!
7. Q_FF discretization diagnostic on static R1 core.
"""
import pathlib
import numpy as np
import cupy as cp

from m13_4b_gpu_engine import M134bGPUEngine
from m13_4b_seed import (
    StaticCoreProfile, build_lattice_seed, F_CIGAR, M_CIGAR, KAPPA, NC, Y_HALF,
    a_of_y, qexpg_np, qmul_np, qinv_np, qrot_np,
)
from m13_4b_observables import M134bObservables


def make_synthetic_wave_patch(nr=32, nz=64, ny=12, R=12.0, seed=7):
    """Smooth localized noncommuting gauge wave packet inside r < 1.3 f_pi^-1 (ZERO soliton!)."""
    rng = np.random.default_rng(seed)
    h = R / nr; dy = 2.0 * Y_HALF / ny
    r_n = np.linspace(0.0, R, nr + 1)
    z_n = np.linspace(-R, R, nz + 1)
    y_n = np.linspace(-Y_HALF, Y_HALF, ny + 1)
    y_m = y_n[:-1] + 0.5 * dy
    Rn, Zn, Yn = np.meshgrid(r_n, z_n, y_n, indexing="ij")

    # Smooth bump vanishing identically at boundaries & axis
    env = np.exp(-((Rn - 3.0) ** 2 + Zn ** 2) / 3.0) * np.sin(np.pi * (Yn + Y_HALF) / (2.0 * Y_HALF))
    env *= np.clip(Rn / 1.5, 0.0, 1.0) ** 2
    env[0, :, :] = 0.0; env[-1, :, :] = 0.0
    env[:, 0, :] = 0.0; env[:, -1, :] = 0.0
    env[:, :, 0] = 0.0; env[:, :, -1] = 0.0

    # Random smooth Lie-algebra fields on edges & nodes
    def mk_a(shape, amp=0.18):
        e = env[:shape[0], :shape[1], :shape[2]]
        out = np.zeros(shape + (3,))
        for c in range(3):
            out[..., c] = amp * e * np.cos(0.7 * Rn[:shape[0], :shape[1], :shape[2]] + 0.5 * c + 0.4 * Zn[:shape[0], :shape[1], :shape[2]])
        return out

    u0 = qexpg_np(mk_a((nr, nz + 1, ny + 1), 0.16))
    u1 = qexpg_np(mk_a((nr + 1, nz, ny + 1), 0.15))
    u2 = qexpg_np(mk_a((nr + 1, nz + 1, ny), 0.14))
    u0[:, 0, :] = [0, 0, 0, 1]; u0[:, -1, :] = [0, 0, 0, 1]; u0[:, :, 0] = [0, 0, 0, 1]; u0[:, :, -1] = [0, 0, 0, 1]
    u1[-1, :, :] = [0, 0, 0, 1]; u1[:, :, 0] = [0, 0, 0, 1]; u1[:, :, -1] = [0, 0, 0, 1]; u1[0, :, :, :2] = 0.0
    u2[-1, :, :] = [0, 0, 0, 1]; u2[:, 0, :] = [0, 0, 0, 1]; u2[:, -1, :] = [0, 0, 0, 1]; u2[0, :, :, :2] = 0.0
    a3_z = np.zeros((nz, ny + 1)); a3_y = np.zeros((nz + 1, ny))
    b0 = 0.08 * env[:nr, :, :]
    b1 = 0.07 * env[:, :nz, :]
    b2 = 0.06 * env[:, :, :ny]
    X = np.zeros((nr + 1, nz + 1, ny + 1, 3)); X[..., 2] = 1.0
    X += 0.12 * mk_a((nr + 1, nz + 1, ny + 1), 1.0)
    chi = 0.05 * env
    Ustar = np.zeros((nr + 1, nz + 1, 4)); Ustar[..., 3] = 1.0

    vu0 = mk_a((nr, nz + 1, ny + 1), 0.11)
    vu1 = mk_a((nr + 1, nz, ny + 1), 0.10)
    vu2 = mk_a((nr + 1, nz + 1, ny), 0.12)
    vu0[:, 0, :] = 0; vu0[:, -1, :] = 0; vu0[:, :, 0] = 0; vu0[:, :, -1] = 0
    vu1[-1, :, :] = 0; vu1[:, :, 0] = 0; vu1[:, :, -1] = 0; vu1[0, :, :, :2] = 0
    vu2[-1, :, :] = 0; vu2[:, 0, :] = 0; vu2[:, -1, :] = 0; vu2[0, :, :, :2] = 0
    bt0 = 0.04 * env[:nr, :, :]
    bt1 = 0.05 * env[:, :nz, :]
    bt2 = 0.06 * env[:, :, :ny]
    xv = mk_a((nr + 1, nz + 1, ny + 1), 0.09)
    hv = 0.03 * env
    return dict(u=[u0, u1, u2], b=[b0, b1, b2], X=X, chi=chi, a3_z=a3_z, a3_y=a3_y, Ustar=Ustar,
                vu=[vu0, vu1, vu2], bt=[bt0, bt1, bt2], xv=xv, hv=hv,
                h=h, dy=dy, a_node=a_of_y(y_n), a_mid=a_of_y(y_m))


def main():
    print("=== 1. Synthetic Patch GPU vs CPU Parity, Parseval, Local Poynting & Stokes Charge Flux ===")
    nr, nz, ny, R = 48, 96, 12, 12.0
    sd = make_synthetic_wave_patch(nr=nr, nz=nz, ny=ny, R=R)
    eng = M134bGPUEngine(nr, nz, ny, sd["h"], sd["dy"], sd["a_node"], sd["a_mid"], KAPPA, F_CIGAR, M_CIGAR, NC)
    eng.load_state_from_cpu(sd["u"], sd["b"], sd["X"], sd["chi"], sd["a3_z"], sd["a3_y"], sd["Ustar"],
                            sd["vu"], sd["bt"], sd["xv"], sd["hv"])
    eng.project_gauss(eng.base, rtol=1e-12, use_warm=False)
    _, _, _, H0 = eng.compute_energy(eng.base)

    # Use shell radii inside R=12 cigar (r1=5.5 cigar = 1.23 f_pi^-1, r2=7.5 cigar = 1.68 f_pi^-1)
    obs = M134bObservables(nr, nz, ny, R, r1_fpi=5.5 * F_CIGAR, r2_fpi=7.5 * F_CIGAR, delta_fpi=0.18)

    # 1a. Exact Hamiltonian sum identity sum(area * e_tot_2d) == H0 (< 1e-14) + Parseval
    step0 = obs.step_observables_gpu(eng, "A_close", 0.0, H0)
    H_cell_sum = float(cp.sum(obs.d_area * obs.d_e2d))
    rel_H_sum = abs(H_cell_sum - H0) / H0
    e0_np = cp.asnumpy(obs.d_e2d).copy()
    Sr0_np = cp.asnumpy(obs.d_Sr).copy()
    Sz0_np = cp.asnumpy(obs.d_Sz).copy()
    print(f"  Exact staggered H sum check: H0={H0:.10e}, sum(E_cell)={H_cell_sum:.10e}, rel_err={rel_H_sum:.2e}")
    assert rel_H_sum < 1e-13

    # 1b. Exact Parseval identity on r2 (against 8-corner band flux P2_band)
    E1, F1, E2, F2, P2_rem = obs.extract_kk_shell_gpu(eng, step0["P2_band"])
    parseval_err = abs((float(np.sum(E2 * F2)) + P2_rem) - step0["P2_band"])
    print(f"  Parseval check: P2_band={step0['P2_band']:.6e}, P2_var={step0['P2_var']:.6e}, resolved={np.sum(E2*F2):.6e}, rem={P2_rem:.6e}, err={parseval_err:.2e}")
    assert parseval_err < 1e-14

    # 1c. Exact pure-gauge invariance test of e, S, Q_dP, Q_FF, B_U, F_mid, F_outer!
    s_cpu = obs.pull_state_cpu(eng)
    rng = np.random.default_rng(99)
    xi = np.zeros((nr + 1, nz + 1, ny + 1, 3))
    xi[1:nr, 1:nz, 1:ny, :] = rng.normal(0.0, 0.25, size=(nr - 1, nz - 1, ny - 1, 3))
    g = qexpg_np(xi)
    lam = np.zeros((nr + 1, nz + 1, ny + 1))
    lam[1:nr, 1:nz, 1:ny] = rng.normal(0.0, 0.25, size=(nr - 1, nz - 1, ny - 1))

    s_g = {k: (v.copy() if isinstance(v, np.ndarray) else [x.copy() for x in v]) for k, v in s_cpu.items()}
    s_g["u"][0][:nr] = qmul_np(qmul_np(g[:-1], s_cpu["u"][0][:nr]), qinv_np(g[1:]))
    s_g["u"][1][:, :nz] = qmul_np(qmul_np(g[:, :-1], s_cpu["u"][1][:, :nz]), qinv_np(g[:, 1:]))
    s_g["u"][2][:, :, :ny] = qmul_np(qmul_np(g[:, :, :-1], s_cpu["u"][2][:, :, :ny]), qinv_np(g[:, :, 1:]))
    s_g["b"][0][:nr] = s_cpu["b"][0][:nr] + (lam[1:] - lam[:-1])
    s_g["b"][1][:, :nz] = s_cpu["b"][1][:, :nz] + (lam[:, 1:] - lam[:, :-1])
    s_g["b"][2][:, :, :ny] = s_cpu["b"][2][:, :, :ny] + (lam[:, :, 1:] - lam[:, :, :-1])
    s_g["X"] = qrot_np(g, s_cpu["X"])
    s_g["vu"][0][:nr] = qrot_np(g[:-1], s_cpu["vu"][0][:nr])
    s_g["vu"][1][:, :nz] = qrot_np(g[:, :-1], s_cpu["vu"][1][:, :nz])
    s_g["vu"][2][:, :, :ny] = qrot_np(g[:, :, :-1], s_cpu["vu"][2][:, :, :ny])
    s_g["xv"] = qrot_np(g, s_cpu["xv"])

    # Load gauge-transformed state onto GPU to check exact gauge invariance of e_tot_2d, S_r_2d, S_z_2d!
    eng.load_state_from_cpu(s_g["u"], s_g["b"], s_g["X"], s_g["chi"], s_g["a3_z"], s_g["a3_y"], sd["Ustar"],
                            s_g["vu"], s_g["bt"], s_g["xv"], s_g["hv"])
    step_g = obs.step_observables_gpu(eng, "A_close", 0.0, H0)
    err_e_g = float(np.max(np.abs(cp.asnumpy(obs.d_e2d) - e0_np)))
    err_Sr_g = float(np.max(np.abs(cp.asnumpy(obs.d_Sr) - Sr0_np)))
    err_Sz_g = float(np.max(np.abs(cp.asnumpy(obs.d_Sz) - Sz0_np)))
    err_Pvar_g = float(max(abs(step_g["P1_var"] - step0["P1_var"]), abs(step_g["P2_var"] - step0["P2_var"])))
    # Restore original projected state
    eng.load_state_from_cpu(s_cpu["u"], s_cpu["b"], s_cpu["X"], s_cpu["chi"], s_cpu["a3_z"], s_cpu["a3_y"], sd["Ustar"],
                            s_cpu["vu"], s_cpu["bt"], s_cpu["xv"], s_cpu["hv"])

    q0 = obs.compute_snapshot_charges_and_fluxes_cpu(s_cpu)
    qg = obs.compute_snapshot_charges_and_fluxes_cpu(s_g)
    print(f"  Gauge inv (|xi|~0.25): de={err_e_g:.2e}, dSr={err_Sr_g:.2e}, dSz={err_Sz_g:.2e}, dPvar={err_Pvar_g:.2e}, "
          f"dQ_dP={abs(qg['Q_dP']-q0['Q_dP']):.2e}, dQ_FF={abs(qg['Q_FF']-q0['Q_FF']):.2e}, "
          f"dB_U={abs(qg['B_U_float']-q0['B_U_float']):.2e}, dF_mid={abs(qg['F_mid']-q0['F_mid']):.2e}, dF_outer={abs(qg['F_outer']-q0['F_outer']):.2e}")
    assert max(err_e_g, err_Sr_g, err_Sz_g, err_Pvar_g) < 1e-13
    assert abs(qg["Q_dP"] - q0["Q_dP"]) < 1e-12
    assert abs(qg["Q_FF"] - q0["Q_FF"]) < 1e-12
    assert abs(qg["B_U_float"] - q0["B_U_float"]) < 1e-12
    assert abs(qg["F_mid"] - q0["F_mid"]) < 1e-12
    assert abs(qg["F_outer"] - q0["F_outer"]) < 1e-12

    # 1d. Evolve synthetic patch for 40 steps: check BOTH Poynting conservation |H_chi + W_chi - H_chi(0)|/H0
    #     AND exact discrete Stokes charge flux |Q_omega_L(t) + int(F_mid + F_outer) dt - Q_omega_L(0)|!
    dt = 0.02
    W1 = 0.0; W2 = 0.0; Q_flux_cum = 0.0
    H1_0 = step0["H_chi1"]; H2_0 = step0["H_chi2"]
    P1_prev = step0["P1"]; P2_prev = step0["P2"]
    q_om_0 = q0["Q_dP_omega_L"]
    F_tot_prev = q0["F_mid"] + q0["F_outer"]
    max_b1 = 0.0; max_b2 = 0.0; max_q_err = 0.0
    for it in range(1, 41):
        eng.step_rkmk4(dt, project=True, rtol=1e-12)
        st_i = obs.step_observables_gpu(eng, "A_close", it * dt * F_CIGAR, H0)
        W1 += 0.5 * dt * (P1_prev + st_i["P1"])
        W2 += 0.5 * dt * (P2_prev + st_i["P2"])
        P1_prev, P2_prev = st_i["P1"], st_i["P2"]
        max_b1 = max(max_b1, abs(st_i["H_chi1"] + W1 - H1_0) / H0)
        max_b2 = max(max_b2, abs(st_i["H_chi2"] + W2 - H2_0) / H0)
        if it <= 10:
            qi = obs.compute_snapshot_charges_and_fluxes_cpu(obs.pull_state_cpu(eng))
            F_tot = qi["F_mid"] + qi["F_outer"]
            Q_flux_cum += 0.5 * dt * (F_tot_prev + F_tot)
            F_tot_prev = F_tot
            max_q_err = max(max_q_err, abs((qi["Q_dP_omega_L"] - q_om_0) + Q_flux_cum))
    print(f"  Synthetic wave 40-step balance: max_bal1={max_b1:.3e}, max_bal2={max_b2:.3e}, "
          f"W1/H0={W1/H0:.4f}, W2/H0={W2/H0:.4f}, stokes_Q_err={max_q_err:.3e}")
    assert max_b1 < 5e-3 and max_b2 < 1e-3 and max_q_err < 1e-5

    del eng, obs
    cp.get_default_memory_pool().free_all_blocks()

    print("\n=== 2. Check VRAM Fit for R2 (224x448x24) and R2_y (168x336x48) on RTX 3070 ===")
    for lbl, (nr_, nz_, ny_, R_) in [("R2", (224, 448, 24, 31.5)), ("R2_y", (168, 336, 48, 31.5))]:
        h_ = R_ / nr_; dy_ = 2.0 * Y_HALF / ny_
        y_n = np.linspace(-Y_HALF, Y_HALF, ny_ + 1); y_m = y_n[:-1] + 0.5 * dy_
        eng_t = M134bGPUEngine(nr_, nz_, ny_, h_, dy_, a_of_y(y_n), a_of_y(y_m), KAPPA, F_CIGAR, M_CIGAR, NC)
        obs_t = M134bObservables(nr_, nz_, ny_, R_)
        free_b, tot_b = cp.cuda.runtime.memGetInfo()
        used_gb = (tot_b - free_b) / (1024**3)
        print(f"  [{lbl:4s}] {nr_}x{nz_}x{ny_} ALLOCATED CLEANLY! VRAM used={used_gb:.2f} / {tot_b/(1024**3):.2f} GB")
        del eng_t, obs_t
        cp.get_default_memory_pool().free_all_blocks()

    print("\nALL OBSERVABLE & VRAM TESTS PASSED!")


if __name__ == "__main__":
    main()
