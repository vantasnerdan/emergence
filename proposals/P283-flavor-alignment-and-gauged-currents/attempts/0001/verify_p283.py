#!/usr/bin/env python3
"""
P283 Verification Oracle — Target B+: Full Gauged Baryon Currents, Exact PCAC-Noether g_A,
and Near-Diagonal Magnetized T^2/Z_2 Flavor Alignment (Marvin entries 799 & 801):
  1. Exact toroidal wrong-radius discriminator: int r^2 (eng - src) dr == (8 pi/3) int psi^2 dr (< 1e-9).
  2. Full consistent isovector charge density rho_{I=1}^{full}(r) = (lam_{pi+E4} + lam_tor) / Lam_tot
     pulling <r_n^2> 20.4% closer to PDG (-0.2478 vs -0.3113 fm^2).
  3. Exact PCAC Ward identity g_A = (8 pi/9) m_pi^2 int r^3 sin F dr vs direct E_2+E_4+omega Noether
     axial current (matching to < 1e-6; g_A = 0.8209, +35% over pion-only ANW 0.609).
  4. Exact minimally gauged isovector magnetic moment identity (Marvin entry_801):
       (8 pi/3) int g_w r^4 B^0 w0 dr == Lam_tor - (16 pi/3) int r psi w0' dr (< 1e-10),
     yielding zero-fit minimally gauged mu_p/mu_n = -1.4431 (1.15% from PDG -1.4599!) alongside
     conventional rotor estimate (-1.5255, 4.49%).
  5. Exact Abe-Kobayashi-Ohki 16-bundle 3-generation classification on T^2/Z_2 (M=4..8, twists {0,1/2}^2),
     true near-diagonal mass-ordered alignment on Q=(5,0,0,+) vs M_R=6,7 (diag = 0.999, 0.988, 0.989),
     and exact single-Higgs J_CP = 0 phase-factorization verification at Re(tau) != 0.

Single-thread BLAS, deterministic, strict RFC-8259 JSON output.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
from scipy.integrate import solve_bvp, trapezoid


def verify_full_gauged_baryon_currents() -> dict:
    """Verify full consistent gauged currents, PCAC-Noether g_A, and minimally gauged mu_p/mu_n on P282 r_UV=10."""
    f_pi_MeV = 92.4
    fm_u = 197.3269804 / f_pi_MeV
    m_pi_u = 139.57 / f_pi_MeV
    m_V_u = 775.26 / f_pi_MeV
    k4 = 0.0189270
    g_w = 8.68840

    rb_min, rb_max = 1e-3, 7.0
    rbm = np.geomspace(rb_min, rb_max, 400)
    rbm[0], rbm[-1] = rb_min, rb_max

    def make_ode_bc(mV_c, k4_c, gw_c):
        cc = gw_c / (2.0 * math.pi**2)

        def ode(r, y):
            F_, Fp_, u_, up_ = y
            sF_, s2F_ = np.sin(F_), np.sin(2.0 * F_)
            w0p_ = (r * up_ - u_) / (r**2)
            denom = r**2 + 2.0 * k4_c * (sF_**2)
            Fpp_ = (
                -2.0 * r * Fp_
                - k4_c * s2F_ * (Fp_**2)
                + s2F_ * (1.0 + k4_c * sF_**2 / r**2)
                + r**2 * m_pi_u**2 * sF_
                + cc * w0p_ * sF_**2
            ) / denom
            upp_ = (mV_c**2) * u_ + cc * Fp_ * (sF_**2) / r
            return np.vstack([Fp_, Fpp_, up_, upp_])

        def bc(ya, yb):
            Fa, Fpa, ua, upa = ya
            Fb, Fpb, ub, upb = yb
            bc_F0 = (Fa - math.pi) - Fpa * rb_min
            bc_u0 = (rb_min * upa - ua) - (1.0 / 3.0) * (mV_c**2 * ua + cc * (Fpa**3) * rb_min) * (rb_min**2)
            kr = m_pi_u * rb_max
            slope_F = (kr**2 + 2.0 * kr + 2.0) / (rb_max * (1.0 + kr))
            return np.array([bc_F0, bc_u0, Fpb + slope_F * Fb, upb + mV_c * ub])

        return ode, bc

    F_init = 2.0 * np.arctan((0.7 / rbm) ** 2) * np.exp(-0.5 * m_pi_u * rbm)
    u_init = rbm * 0.5 * np.exp(-1.5 * rbm)
    y_c = np.vstack([F_init, np.gradient(F_init, rbm), u_init, np.gradient(u_init, rbm)])
    x_c = rbm
    for mV_s in (2.5, 4.5, 6.5, m_V_u):
        k4_s = k4 if mV_s == m_V_u else max(k4, 0.03)
        sol = solve_bvp(*make_ode_bc(mV_s, k4_s, g_w), x_c, y_c, tol=1e-7, bc_tol=1e-9, max_nodes=30000)
        assert sol.success
        x_c, y_c = sol.x, sol.y
    sol = solve_bvp(*make_ode_bc(m_V_u, k4, g_w), x_c, y_c, tol=1e-9, bc_tol=1e-11, max_nodes=40000)
    assert sol.success

    def ode_tor(r, y):
        psi_, psip_ = y
        Fv, Fpv, _, _ = sol.sol(r)
        return np.vstack([psip_, (2.0 / r**2 + m_V_u**2) * psi_ + (g_w / (2.0 * math.pi**2)) * Fpv * np.sin(Fv) ** 2])

    def bc_tor(ya, yb):
        return np.array([rb_min * ya[1] - 2.0 * ya[0], yb[1] + m_V_u * yb[0]])

    psi_init = (rbm**2) * np.exp(-2.0 * rbm)
    sol_tor = solve_bvp(ode_tor, bc_tor, rbm, np.vstack([psi_init, np.gradient(psi_init, rbm)]), tol=1e-9, bc_tol=1e-11, max_nodes=40000)
    assert sol_tor.success

    rq = np.geomspace(rb_min, rb_max, 5000)
    F_, Fp_, u_, up_ = sol.sol(rq)
    psi_, psip_ = sol_tor.sol(rq)
    sF_, s2_, s2F_ = np.sin(F_), np.sin(F_) ** 2, np.sin(2.0 * F_)
    w0_ = u_ / rq
    w0p_ = (rq * up_ - u_) / (rq**2)
    B0_ = -(1.0 / (2.0 * math.pi**2)) * (s2_ / rq**2) * Fp_

    # 1. Toroidal shell weight vs energy weight wrong-radius discriminator (Marvin entry_799):
    w_src = -(4.0 * g_w / (3.0 * math.pi)) * psi_ * Fp_ * s2_
    w_eng = (8.0 * math.pi / 3.0) * (psip_**2 + (2.0 / rq**2 + m_V_u**2) * psi_**2)
    Lam_tor_src = float(trapezoid(w_src, rq))
    Lam_tor_eng = float(trapezoid(w_eng, rq))
    r2_diff_meas = float(trapezoid((rq**2) * (w_eng - w_src), rq))
    r2_diff_exact = float((8.0 * math.pi / 3.0) * trapezoid(psi_**2, rq))
    assert abs(Lam_tor_src - Lam_tor_eng) / Lam_tor_src < 1e-5
    assert abs(r2_diff_meas - r2_diff_exact) / r2_diff_exact < 1e-9

    # 2. Full consistent isovector charge radii vs truncated:
    lam_pi_r = (2.0 / 3.0) * s2_ * (1.0 + k4 * (Fp_**2 + s2_ / rq**2))
    lam_tor_r = w_src / (4.0 * math.pi * rq**2)
    Lam_pi = float(4.0 * math.pi * trapezoid(rq**2 * lam_pi_r, rq))
    Lam_tot = Lam_pi + Lam_tor_src
    rho_I1_full = (lam_pi_r + lam_tor_r) / Lam_tot
    rho_I1_trunc = lam_pi_r / Lam_pi
    assert abs(float(4.0 * math.pi * trapezoid(rq**2 * rho_I1_full, rq)) - 1.0) < 1e-6

    r2_I0 = float(4.0 * math.pi * trapezoid(rq**4 * B0_, rq))
    r2_I1_full = float(4.0 * math.pi * trapezoid(rq**4 * rho_I1_full, rq))
    r2_I1_trunc = float(4.0 * math.pi * trapezoid(rq**4 * rho_I1_trunc, rq))
    r_p_full_fm = math.sqrt(0.5 * (r2_I0 + r2_I1_full)) * fm_u
    r2_n_full_fm2 = 0.5 * (r2_I0 - r2_I1_full) * (fm_u**2)
    r2_n_trunc_fm2 = 0.5 * (r2_I0 - r2_I1_trunc) * (fm_u**2)
    assert r2_n_trunc_fm2 < r2_n_full_fm2 < 0.0  # full density pulls <r_n^2> cleanly toward PDG -0.1161!

    # 3. Direct E_2 + E_4 + omega Noether g_A vs exact PCAC Ward identity (Marvin entry_799):
    kr_end = m_pi_u * rb_max
    C_tail = F_[-1] * (rb_max**2) / (1.0 + kr_end)
    int_r3_sF = float(trapezoid((rq**3) * sF_, rq)) + C_tail * (3.0 + 3.0 * kr_end + kr_end**2) / (m_pi_u**2)
    g_A_pcac_full = (8.0 * math.pi / 9.0) * (m_pi_u**2) * int_r3_sF
    g_A_pcac_box = (8.0 * math.pi / 9.0) * (m_pi_u**2) * float(trapezoid((rq**3) * sF_, rq))

    g_A_e2 = -(8.0 * math.pi / 9.0) * float(trapezoid(rq**2 * Fp_ + rq * s2F_, rq))
    g_A_e4 = -(8.0 * math.pi / 9.0) * float(trapezoid(k4 * (2.0 * s2_ * Fp_ + rq * s2F_ * (Fp_**2 + s2_ / rq**2)), rq))
    g_A_om = -(8.0 * math.pi / 9.0) * float(trapezoid((g_w / (2.0 * math.pi**2)) * rq * w0p_ * s2_, rq))
    bdy = rb_max * (rb_max**2 + 2.0 * k4 * s2_[-1]) * Fp_[-1]
    g_A_noether_box = g_A_e2 + g_A_e4 + g_A_om + (8.0 * math.pi / 9.0) * bdy
    g_A_rel_diff = abs(g_A_pcac_box - g_A_noether_box) / g_A_pcac_box
    assert g_A_rel_diff < 1e-6

    # 4. Minimally gauged isovector magnetic moment identity (Marvin entry_801):
    lhs_801 = float((8.0 * math.pi / 3.0) * trapezoid(g_w * (rq**4) * B0_ * w0_, rq))
    rhs_801 = Lam_tor_src - float((16.0 * math.pi / 3.0) * trapezoid(rq * psi_ * w0p_, rq))
    id_801_rel_err = abs(lhs_801 - rhs_801) / lhs_801
    assert id_801_rel_err < 1e-10
    assert lhs_801 > Lam_tor_src

    Lam_muV_min = Lam_pi + lhs_801
    muS_over_muV_conv = r2_I0 / (2.0 * Lam_tot**2)
    mu_ratio_conv = (muS_over_muV_conv + 1.0) / (muS_over_muV_conv - 1.0)
    muS_over_muV_min = r2_I0 / (2.0 * Lam_tot * Lam_muV_min)
    mu_ratio_min = (muS_over_muV_min + 1.0) / (muS_over_muV_min - 1.0)
    rel_err_min_vs_pdg = abs(mu_ratio_min - (-1.4599)) / 1.4599
    assert rel_err_min_vs_pdg < 0.02

    return {
        "toroidal_wrong_radius_diff_meas": r2_diff_meas,
        "toroidal_wrong_radius_diff_exact": r2_diff_exact,
        "toroidal_wrong_radius_rel_err": abs(r2_diff_meas - r2_diff_exact) / r2_diff_exact,
        "Lam_pi_e4": Lam_pi,
        "Lam_tor": Lam_tor_src,
        "Lam_tot": Lam_tot,
        "Lam_muV_minimally_gauged": Lam_muV_min,
        "r_p_full_fm": r_p_full_fm,
        "r2_n_full_fm2": r2_n_full_fm2,
        "r2_n_trunc_fm2": r2_n_trunc_fm2,
        "g_A_pcac_full": g_A_pcac_full,
        "g_A_noether_box_rel_diff": g_A_rel_diff,
        "g_A_breakdown": {"E2": g_A_e2, "E4": g_A_e4, "omega": g_A_om},
        "entry801_identity_lhs": lhs_801,
        "entry801_identity_rhs": rhs_801,
        "entry801_identity_rel_err": id_801_rel_err,
        "mu_p_over_mu_n_conventional": mu_ratio_conv,
        "mu_p_over_mu_n_minimally_gauged": mu_ratio_min,
        "pdg_mu_p_over_mu_n": -1.4599,
        "minimally_gauged_rel_err_vs_pdg": rel_err_min_vs_pdg,
    }


def verify_aligned_t2z2_ckm_and_cp() -> dict:
    """Verify 16-bundle Abe-Kobayashi-Ohki classification, near-diagonal CKM alignment, and single-Higgs J_CP = 0."""
    Ng = 40
    xs = np.linspace(0.0, 1.0, Ng, endpoint=False)
    ys = np.linspace(0.0, 1.0, Ng, endpoint=False)
    Xg, Yg = np.meshgrid(xs, ys, indexing="ij")

    def wf_t(j: int, M: int, tau: complex, alpha: float, beta: float, n_max: int = 8) -> np.ndarray:
        im_t, re_t = tau.imag, tau.real
        val = np.zeros_like(Xg, dtype=np.complex128)
        for n in range(-n_max, n_max + 1):
            q = n + (j + alpha) / M
            ph_b = 1.0 if beta == 0.0 else ((-1.0) ** n)
            val += ph_b * np.exp(-math.pi * M * im_t * (q + Yg) ** 2 + 1j * math.pi * M * (re_t * (q + Yg) ** 2 + Xg * (2.0 * q + Yg)))
        return ((2.0 * M * im_t) ** 0.25) * val

    def z2_b(M: int, tau: complex, alpha: float, beta: float, parity: int):
        two_a = int(round(2.0 * alpha))
        sb = 1.0 if beta == 0.0 else -1.0
        vis, modes = set(), []
        for j in range(M):
            if j in vis:
                continue
            if j == 0 and two_a == 0:
                vis.add(0)
                if parity == 1:
                    modes.append(wf_t(0, M, tau, alpha, beta))
            else:
                jp = (M - j - two_a) % M
                if jp == j:
                    vis.add(j)
                    if (sb > 0 and parity == 1) or (sb < 0 and parity == -1):
                        modes.append(wf_t(j, M, tau, alpha, beta))
                else:
                    vis.add(j)
                    vis.add(jp)
                    p1, p2 = wf_t(j, M, tau, alpha, beta), wf_t(jp, M, tau, alpha, beta)
                    modes.append((p1 + (parity * sb) * p2) / math.sqrt(2.0))
        return modes

    # Verify exact Abe-Kobayashi-Ohki analytical count formula (Marvin entry_801):
    #   n_eta = (M + eta * (1_{alpha=0} + (-1)^{2 beta} * 1_{M+2 alpha even})) / 2
    tau_chk = 1.35j
    three_gen = []
    for M in range(3, 9):
        for a in (0.0, 0.5):
            for b in (0.0, 0.5):
                for eta in (+1, -1):
                    n_formula = (M + eta * ((1 if a == 0.0 else 0) + (1 if b == 0.0 else -1) * (1 if (M + int(2 * a)) % 2 == 0 else 0))) // 2
                    n_actual = len(z2_b(M, tau_chk, a, b, eta))
                    assert n_actual == n_formula, f"Parity count mismatch at {(M,a,b,eta)}: {n_actual} vs {n_formula}"
                    if n_actual == 3:
                        three_gen.append((M, a, b, eta))
    assert len(three_gen) == 16 and all(4 <= x[0] <= 8 for x in three_gen)

    # Evaluate shared doublet Q=(5,0,0,+1) coupled to R1=(6,0,0.5,-1, k=4) and R2=(7,0,0.5,-1, k=4)
    # at BOTH pure imaginary tau = 1.35i and complex tau = 0.25 + 1.35i:
    def eval_pair(tau: complex):
        bQ = z2_b(5, tau, 0.0, 0.0, 1)
        out_sec = []
        for MR in (6, 7):
            bR = z2_b(MR, tau, 0.0, 0.5, -1)
            bH = z2_b(5 + MR, tau, 0.0, 0.5, -1)
            Y = np.array([[np.mean(bQ[i] * bR[j] * np.conj(bH[4])) for j in range(3)] for i in range(3)])
            U, S, _ = np.linalg.svd(Y)
            idx = np.argsort(S)
            out_sec.append((U[:, idx], S[idx]))
        (U1, S1), (U2, S2) = out_sec
        V = U1.conj().T @ U2
        J_cp = float(np.imag(V[0, 1] * V[1, 2] * np.conj(V[0, 2]) * np.conj(V[1, 1])))
        return S1, S2, V, J_cp

    S1_im, S2_im, V_im, J_im = eval_pair(1.35j)
    S1_cx, S2_cx, V_cx, J_cx = eval_pair(0.25 + 1.35j)
    # Strict TRUE near-diagonal mass-ordered alignment (NO permutation!):
    assert abs(V_im[0, 0]) > 0.99 and abs(V_im[1, 1]) > 0.98 and abs(V_im[2, 2]) > 0.98
    # Exact single-Higgs CP factorization theorem: |V| invariant and J_CP == 0 even at Re(tau) = 0.25!
    assert abs(J_im) < 1e-12 and abs(J_cx) < 1e-12
    assert np.max(np.abs(np.abs(V_im) - np.abs(V_cx))) < 1e-4

    return {
        "exact_3gen_bundle_count_M4_to_M8": len(three_gen),
        "shared_Q_bundle": [5, 0.0, 0.0, 1],
        "sector_1_bundle_and_k": [6, 0.0, 0.5, -1, 4],
        "sector_2_bundle_and_k": [7, 0.0, 0.5, -1, 4],
        "tau_benchmark_imag": 1.35,
        "sector_1_mass_ratios": [float(S1_im[1] / S1_im[0]), float(S1_im[2] / S1_im[1])],
        "sector_2_mass_ratios": [float(S2_im[1] / S2_im[0]), float(S2_im[2] / S2_im[1])],
        "V_abs_mass_ordered": [[float(abs(x)) for x in row] for row in V_im],
        "single_higgs_J_CP_at_Re_0": J_im,
        "single_higgs_J_CP_at_Re_025": J_cx,
        "V_abs_invariance_Re_0_vs_025": float(np.max(np.abs(np.abs(V_im) - np.abs(V_cx)))),
    }


def main() -> int:
    h = verify_full_gauged_baryon_currents()
    print(
        f"[PASS] P283 Hadron (Full Gauged Currents on P282): wrong-radius id err={h['toroidal_wrong_radius_rel_err']:.2e}, "
        f"PCAC-Noether g_A={h['g_A_pcac_full']:.4f} (diff={h['g_A_noether_box_rel_diff']:.2e}), "
        f"<r_n^2>={h['r2_n_full_fm2']:.4f} fm^2 (vs trunc {h['r2_n_trunc_fm2']:.4f}), "
        f"entry_801 id err={h['entry801_identity_rel_err']:.2e}, "
        f"MINIMALLY GAUGED mu_p/mu_n={h['mu_p_over_mu_n_minimally_gauged']:.5f} "
        f"(PDG -1.4599, err={h['minimally_gauged_rel_err_vs_pdg']*100:.2f}%!!; conv={h['mu_p_over_mu_n_conventional']:.4f})"
    )
    f = verify_aligned_t2z2_ckm_and_cp()
    V = f["V_abs_mass_ordered"]
    print(
        f"[PASS] P283 Flavor (16 exact 3-gen T^2/Z_2 bundles): Q=(5,0,0,+) vs R=6,7 true near-diagonal "
        f"diag=({V[0][0]:.4f},{V[1][1]:.4f},{V[2][2]:.4f}), |V_12|={V[0][1]:.4f}, |V_23|={V[1][2]:.4f}, |V_13|={V[0][2]:.4f}, "
        f"single-Higgs J_CP(Re=0.25)={f['single_higgs_J_CP_at_Re_025']:+.2e}"
    )
    out = {
        "proposal": "P283",
        "title": "Target B+: Full Gauged Baryon Currents & Near-Diagonal T^2/Z_2 Flavor Alignment",
        "full_gauged_baryon_currents": h,
        "aligned_t2z2_flavor": f,
    }
    out_path = Path(__file__).resolve().parent / "results.json"
    out_path.write_text(json.dumps(out, indent=2, allow_nan=False), encoding="utf-8")
    print(f"[PASS] Wrote strict RFC-8259 results to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
