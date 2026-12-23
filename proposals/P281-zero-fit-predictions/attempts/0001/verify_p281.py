#!/usr/bin/env python3
"""
P281 Verification Oracle — Target B: Genuine Zero-Fit & Overconstrained Physical Predictions
(Incorporating Marvin entries 756 & 758):
  1. Target B1 (Hadron/Soliton):
     - Exact chiral-limit pion-only E2+E4 BVP (ANW 1983 benchmark: E_dim=72.91, D_asymp=2.16, g_A(5.45)=0.609)
       and Marvin's exact kappa-independent invariants:
         m_rho * r_I0 = 1.2217,  g_A^2 * (mu_p + mu_n)/(mu_p - mu_n) = 0.06985 (vs PDG 0.3041).
     - Consistent Target A 5D U(2) CS B=1 BVP (kappa4=0.018940, g_omega=8.7194, zero inherited P272 params!)
       PLUS exact toroidal omega-inertia BVP (P268/Adkins-Nappi 1984) yielding zero-fit predictions for
       M_cl, r_p, <r_n^2> < 0, Delta - N, and mu_p / mu_n (contrasted against g_omega = 0 control!).
  2. Target B2 (Magnetized T^2 / T^2/Z_2 3-Generation Flavor):
     - Exact verification of all three Marvin negative discriminators:
         (i)  (+3, -3, 0) flat Higgs -> identity matrix I_3;
         (ii) (+3, +3, -6) single Higgs mode -> two degenerate singular values at generic tau;
         (iii)(+3, +3, -6) free 6-component Higgs -> rank-6 isomorphism Sym^2 H^0(L) -> H^0(L^2).
     - Genuinely overconstrained coprime Z_2-even sector (M_L=4, M_R=5, M_H=-9), single Higgs mode k=4:
         (a) 1-parameter calibration (Re tau = 0, T* = 1.24297155 fixed ONLY to m_mu/m_e = 206.768)
             predicting m_tau/m_mu = 19.115 (+13.7%), Koide Q = 0.6795, & cross-sector mixing (0.258, 0.081, 0.021).
         (b) 0-continuous-parameter algebraic modulus tau = i*sqrt(3/2) (converged across Ng=32, 48, 64)
             predicting m_mu/m_e = 189.14, m_tau/m_mu = 18.45, m_tau/m_e = 3489.1 (+0.34% vs PDG!), Koide Q = 0.6751.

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
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import brentq


def verify_target_b1_hadron_zero_fit() -> dict:
    """Target B1: exact kappa-independent pion-only tests + consistent 5D CS + toroidal-inertia B=1 BVP."""
    # 1. Exact chiral-limit pion-only E2+E4 BVP (ANW 1983 benchmark & Marvin entry_756 invariants):
    r_min, r_max = 1e-3, 18.0
    rm = np.geomspace(r_min, r_max, 500)
    rm[0], rm[-1] = r_min, r_max

    def ode_skyrme(x, y):
        F, Fp = y
        sF = np.sin(F)
        s2F = np.sin(2.0 * F)
        denom = x**2 + 2.0 * sF**2
        Fpp = (-2.0 * x * Fp - s2F * (Fp**2) + s2F * (1.0 + sF**2 / x**2)) / denom
        return np.vstack([Fp, Fpp])

    def bc_skyrme(ya, yb):
        return np.array([(ya[0] - math.pi) - ya[1] * r_min, yb[1] + (2.0 / r_max) * yb[0]])

    F0 = 2.0 * np.arctan((1.2 / rm) ** 2)
    sol_sk = solve_bvp(ode_skyrme, bc_skyrme, rm, np.vstack([F0, np.gradient(F0, rm)]), tol=1e-9, bc_tol=1e-11, max_nodes=40000)
    assert sol_sk.success, sol_sk.message

    xq = np.geomspace(r_min, r_max, 5000)
    F, Fp = sol_sk.sol(xq)
    sF = np.sin(F)
    s2 = sF**2
    E2 = float(2.0 * math.pi * trapezoid(xq**2 * Fp**2 + 2.0 * s2, xq))
    E4 = float(2.0 * math.pi * trapezoid(s2 * (2.0 * Fp**2 + s2 / xq**2), xq))
    E_dim = E2 + E4
    I_dim = float((8.0 * math.pi / 3.0) * trapezoid(xq**2 * s2 * (1.0 + Fp**2 + s2 / xq**2), xq))
    B0 = -(1.0 / (2.0 * math.pi**2)) * (s2 / xq**2) * Fp
    B_sk = float(4.0 * math.pi * trapezoid(xq**2 * B0, xq))
    r2_I0_dim = float(4.0 * math.pi * trapezoid(xq**4 * B0, xq))
    D_asymp = float(xq[-1] ** 2 * F[-1])

    assert abs(B_sk - 1.0) < 1e-4
    assert abs(E2 / E4 - 1.0) < 1e-3
    assert abs(E_dim - 72.92) < 0.1

    # Marvin's exact kappa-independent pion-only invariants:
    gA_e2 = (8.0 * math.pi / 3.0) * D_asymp
    muS_over_muV_e4 = r2_I0_dim / (2.0 * I_dim**2)
    kappa_indep_gA2_mu = (gA_e2**2) * muS_over_muV_e4  # 100% independent of f_pi, e_Sk, kappa, w!
    pdg_gA2_mu = (1.2754**2) * ((2.79285 - 1.91304) / (2.79285 + 1.91304))
    m_rho_r_I0_cosh = math.sqrt(r2_I0_dim) / (math.sqrt(3.0) / 2.0)

    # 2. Consistent Target A 5D U(2) CS B=1 BVP + exact toroidal omega inertia (P268/Adkins-Nappi 1984):
    f_pi_MeV = 92.4
    fm_u = 197.3269804 / f_pi_MeV
    m_pi_u = 139.57 / f_pi_MeV
    m_V_u = 775.26 / f_pi_MeV
    kappa4 = 4.0 / (3.0 * m_V_u**2)                # 0.0189397 (exact Target A!)
    g_w_cs = (math.sqrt(3.0) / 5.0) * 3.0 * m_V_u  # 8.71940   (exact 5D U(2) CS at N_c=3!)

    def solve_full_b1_with_toroidal(k4: float, g_w: float) -> dict:
        rb_min, rb_max = 1e-3, 7.0
        rbm = np.geomspace(rb_min, rb_max, 400)
        rbm[0], rbm[-1] = rb_min, rb_max

        def make_ode_bc(mV_c, k4_c, gw_c):
            cc = gw_c / (2.0 * math.pi**2)

            def ode(r, y):
                F_, Fp_, u_, up_ = y
                sF_ = np.sin(F_)
                s2F_ = np.sin(2.0 * F_)
                w0p_ = (r * up_ - u_) / (r**2)
                denom = r**2 + 2.0 * k4_c * (sF_**2)
                Fpp_ = (
                    -2.0 * r * Fp_
                    - k4_c * s2F_ * (Fp_**2)
                    + s2F_ * (1.0 + k4_c * (sF_**2) / (r**2))
                    + (r**2) * (m_pi_u**2) * sF_
                    + cc * w0p_ * (sF_**2)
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
            ode_s, bc_s = make_ode_bc(mV_s, k4_s, g_w)
            sol = solve_bvp(ode_s, bc_s, x_c, y_c, tol=1e-7, bc_tol=1e-9, max_nodes=30000)
            assert sol.success, sol.message
            x_c, y_c = sol.x, sol.y
        ode_f, bc_f = make_ode_bc(m_V_u, k4, g_w)
        sol = solve_bvp(ode_f, bc_f, x_c, y_c, tol=1e-8, bc_tol=1e-10, max_nodes=40000)
        assert sol.success, sol.message

        rq = np.geomspace(rb_min, rb_max, 4000)
        F_, Fp_, u_, _ = sol.sol(rq)
        sF_ = np.sin(F_)
        s2_ = sF_**2
        w0_ = u_ / rq
        B0_ = -(1.0 / (2.0 * math.pi**2)) * (s2_ / rq**2) * Fp_
        B_tot = float(4.0 * math.pi * trapezoid(rq**2 * B0_, rq))
        E2_ = float(4.0 * math.pi * trapezoid(0.5 * rq**2 * (Fp_**2 + 2.0 * s2_ / rq**2), rq))
        E0_ = float(4.0 * math.pi * trapezoid((m_pi_u**2) * rq**2 * (1.0 - np.cos(F_)), rq))
        E4_ = float(0.5 * k4 * 4.0 * math.pi * trapezoid(2.0 * Fp_**2 * s2_ + s2_**2 / rq**2, rq))
        Ew_ = float(4.0 * math.pi * trapezoid(0.5 * g_w * rq**2 * w0_ * B0_, rq))
        E_tot = E2_ + E0_ + E4_ + Ew_

        lam_d = (2.0 / 3.0) * s2_ * (1.0 + k4 * (Fp_**2 + s2_ / rq**2))
        Lam_pi_e4 = float(4.0 * math.pi * trapezoid(rq**2 * lam_d, rq))

        # Exact linear toroidal omega BVP (P268 eq 114):
        #   -psi'' + (2/r^2 + m_V^2) psi + (g_w / (2 pi^2)) F' sin^2 F = 0
        # Regular BC at r -> 0: psi ~ c r^2 => r psi' - 2 psi = 0; at r -> oo: psi' + m_V psi = 0.
        if g_w > 0.0:
            def ode_tor(r, y):
                psi_, psip_ = y
                Fv, Fpv, _, _ = sol.sol(r)
                src = (g_w / (2.0 * math.pi**2)) * Fpv * (np.sin(Fv) ** 2)
                psipp_ = (2.0 / (r**2) + m_V_u**2) * psi_ + src
                return np.vstack([psip_, psipp_])

            def bc_tor(ya, yb):
                return np.array([rb_min * ya[1] - 2.0 * ya[0], yb[1] + m_V_u * yb[0]])

            psi_init = (rbm**2) * np.exp(-2.0 * rbm)
            sol_tor = solve_bvp(
                ode_tor, bc_tor, rbm, np.vstack([psi_init, np.gradient(psi_init, rbm)]),
                tol=1e-8, bc_tol=1e-10, max_nodes=30000,
            )
            assert sol_tor.success, sol_tor.message
            psi_q, psip_q = sol_tor.sol(rq)
            # On-shell toroidal inertia Lambda_tor = -(4 g_w / (3 pi)) int psi F' sin^2 F dr > 0!
            Lam_tor = float(-(4.0 * g_w / (3.0 * math.pi)) * trapezoid(psi_q * Fp_ * s2_, rq))
            # Cross-check against direct quadratic integral (8 pi / 3) int [psi'^2 + (2/r^2 + m_V^2) psi^2] dr:
            Lam_tor_quad = float((8.0 * math.pi / 3.0) * trapezoid(psip_q**2 + (2.0 / rq**2 + m_V_u**2) * psi_q**2, rq))
            assert abs(Lam_tor - Lam_tor_quad) / Lam_tor < 1e-3, f"Toroidal on-shell mismatch: {Lam_tor} vs {Lam_tor_quad}"
        else:
            Lam_tor = 0.0

        Lam_tot = Lam_pi_e4 + Lam_tor
        r2_I0 = float(4.0 * math.pi * trapezoid(rq**4 * B0_, rq))
        r2_I1 = float(4.0 * math.pi * trapezoid(rq**4 * lam_d, rq)) / Lam_pi_e4
        r_p_fm = math.sqrt(0.5 * (r2_I0 + r2_I1)) * fm_u
        r2_n_fm2 = 0.5 * (r2_I0 - r2_I1) * (fm_u**2)
        delta_N_MeV = (3.0 / (2.0 * Lam_tot)) * f_pi_MeV
        # Conventional rotor magnetic moments (isoscalar = r2_I0 / (6 Lam_tot), isovector = Lam_tot / 3):
        muS_over_muV = r2_I0 / (2.0 * Lam_tot**2)
        mu_p_over_mu_n = (muS_over_muV + 1.0) / (muS_over_muV - 1.0)
        return {
            "B_tot": B_tot,
            "M_cl_MeV": E_tot * f_pi_MeV,
            "r_B_fm": math.sqrt(r2_I0) * fm_u,
            "r_p_fm": r_p_fm,
            "r2_n_fm2": r2_n_fm2,
            "Lam_pi_e4": Lam_pi_e4,
            "Lam_tor_omega": Lam_tor,
            "Lam_tot": Lam_tot,
            "toroidal_boost_pct": (Lam_tor / Lam_pi_e4) * 100.0,
            "Delta_N_MeV": delta_N_MeV,
            "muS_over_muV": muS_over_muV,
            "mu_p_over_mu_n": mu_p_over_mu_n,
        }

    full_targetA = solve_full_b1_with_toroidal(kappa4, g_w_cs)
    ctrl_no_omega = solve_full_b1_with_toroidal(kappa4, 0.0)

    # Exact finite-b = 2.0 matched soliton check (Marvin entry_768: never silently mix finite-b photon with b->oo soliton!):
    b_fin = 2.0
    t_fin = math.tanh(b_fin)
    N_sl = 800
    zg = np.linspace(-t_fin, t_fin, N_sl + 2)
    dz = zg[1] - zg[0]
    zi = zg[1:-1]
    inv_sw = np.sqrt(1.0 - zi**2)
    ev_b, vec_b = eigh_tridiagonal((2.0 / dz**2) * (inv_sw**2), (-1.0 / dz**2) * inv_sw[:-1] * inv_sw[1:], select="i", select_range=(0, 1))
    lam1_b = float(ev_b[0])
    psi1_b = vec_b[:, 0] * inv_sw
    if psi1_b[N_sl // 2] < 0:
        psi1_b = -psi1_b
    kappa_b = lam1_b * t_fin / (2.0 * m_V_u**2)
    psi1_b = psi1_b / math.sqrt(kappa_b * float(trapezoid(psi1_b**2 / (1.0 - zi**2), zi)))
    X_b = 1.0 - (zi / t_fin) ** 2
    kappa4_b = kappa_b * float(trapezoid(X_b**2 / (1.0 - zi**2), zi))
    g_w_b = 1.5 * float(trapezoid((3.0 / (4.0 * t_fin)) * X_b * psi1_b, zi))
    finite_b2_targetA = solve_full_b1_with_toroidal(kappa4_b, g_w_b)

    assert full_targetA["r2_n_fm2"] < 0.0
    assert finite_b2_targetA["r2_n_fm2"] < 0.0
    assert full_targetA["Lam_tor_omega"] > 0.0
    assert abs(full_targetA["Delta_N_MeV"] - 293.7) < abs(ctrl_no_omega["Delta_N_MeV"] - 293.7)
    assert abs(full_targetA["mu_p_over_mu_n"] - (-1.4599)) < abs(ctrl_no_omega["mu_p_over_mu_n"] - (-1.4599))

    return {
        "chiral_pion_only_anw_benchmark": {
            "E_dim": E_dim,
            "I_dim": I_dim,
            "D_asymp": D_asymp,
            "gA_at_e545": gA_e2 / (5.45**2),
            "kappa_indep_m_rho_r_I0": m_rho_r_I0_cosh,
            "kappa_indep_gA2_muS_over_muV": kappa_indep_gA2_mu,
            "pdg_gA2_muS_over_muV": pdg_gA2_mu,
        },
        "targetA_full_5d_cs_toroidal_zero_fit": full_targetA,
        "targetA_finite_b2_matched_soliton": {
            "b": b_fin,
            "lam1": lam1_b,
            "kappa_b": kappa_b,
            "kappa4_b": kappa4_b,
            "g_omega_b": g_w_b,
            **finite_b2_targetA,
        },
        "control_pion_only_g_omega_zero": ctrl_no_omega,
    }


def verify_target_b2_magnetized_t2z2_flavor() -> dict:
    """Target B2: Marvin's three negative T^2 discriminators + overconstrained coprime (4,5,-9) Z_2-even flavor."""
    def make_grid(Ng: int):
        xs = np.linspace(0.0, 1.0, Ng, endpoint=False)
        ys = np.linspace(0.0, 1.0, Ng, endpoint=False)
        return np.meshgrid(xs, ys, indexing="ij")

    def wf_grid(j: int, M: int, tau: complex, Xg: np.ndarray, Yg: np.ndarray, n_max: int = 12) -> np.ndarray:
        im_t, re_t = tau.imag, tau.real
        val = np.zeros_like(Xg, dtype=np.complex128)
        for n in range(-n_max, n_max + 1):
            q = n + j / M
            val += np.exp(-math.pi * M * im_t * (q + Yg) ** 2 + 1j * math.pi * M * (re_t * (q + Yg) ** 2 + Xg * (2.0 * q + Yg)))
        return ((2.0 * M * im_t) ** 0.25) * val

    def z2_even_basis(M: int, tau: complex, Xg: np.ndarray, Yg: np.ndarray):
        ms = [wf_grid(0, M, tau, Xg, Yg)]
        for j in range(1, (M + 1) // 2):
            ms.append((wf_grid(j, M, tau, Xg, Yg) + wf_grid(M - j, M, tau, Xg, Yg)) / math.sqrt(2.0))
        if M % 2 == 0:
            ms.append(wf_grid(M // 2, M, tau, Xg, Yg))
        return ms

    Xg, Yg = make_grid(48)
    tau_disc = 0.2 + 1.4j

    # Discriminator (i): (+3, -3, 0) flat Higgs -> identity by orthonormality!
    m3 = [wf_grid(j, 3, tau_disc, Xg, Yg) for j in range(3)]
    Y_3m3 = np.array([[np.mean(m3[i] * np.conj(m3[j])) for j in range(3)] for i in range(3)])
    disc1_err = float(np.max(np.abs(Y_3m3 - np.eye(3))))
    assert disc1_err < 1e-13

    # Discriminator (ii): (+3, +3, -6) single Higgs mode k -> two equal singular values at generic tau!
    m6 = [wf_grid(k, 6, tau_disc, Xg, Yg) for k in range(6)]
    Y_336_k0 = np.array([[np.mean(m3[i] * m3[j] * np.conj(m6[0])) for j in range(3)] for i in range(3)])
    sv_336 = np.sort(np.linalg.svd(Y_336_k0, compute_uv=False))
    disc2_degen_diff = float(abs(sv_336[0] - sv_336[1]))
    assert disc2_degen_diff < 1e-13

    # Discriminator (iii): (+3, +3, -6) free 6-component Higgs -> 6x6 matrix from Sym^2 H^0(L) -> H^0(L^2) has FULL rank 6!
    sym_pairs = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]
    M_iso = np.zeros((6, 6), dtype=np.complex128)
    for r_idx, (i, j) in enumerate(sym_pairs):
        for k in range(6):
            M_iso[r_idx, k] = np.mean(m3[i] * m3[j] * np.conj(m6[k]))
    iso_svals = np.linalg.svd(M_iso, compute_uv=False)
    assert int(np.sum(iso_svals > 1e-6)) == 6, f"Expected full rank 6 isomorphism, got {iso_svals}"

    # Overconstrained coprime Z_2-even sector (M_L=4, M_R=5, M_H=-9), single Higgs mode k=4:
    def eval_459(tau: complex, Ng: int = 48):
        X_, Y_ = make_grid(Ng)
        b4 = z2_even_basis(4, tau, X_, Y_)
        b5 = z2_even_basis(5, tau, X_, Y_)
        b9 = z2_even_basis(9, tau, X_, Y_)
        assert len(b4) == 3 and len(b5) == 3 and len(b9) == 5
        return [np.array([[np.mean(b4[i] * b5[j] * np.conj(b9[k])) for j in range(3)] for i in range(3)]) for k in range(5)]

    # (a) 1-parameter overconstrained calibration: Re(tau)=0, fix T* ONLY to m_mu/m_e = 206.76828!
    def res_m2_m1(T: float) -> float:
        Y4 = eval_459(1j * T, Ng=48)[4]
        sv = np.sort(np.linalg.svd(Y4, compute_uv=False))
        return float(sv[1] / sv[0] - 206.76828)

    T_star = float(brentq(res_m2_m1, 1.15, 1.35, xtol=1e-9))
    Ys_star = eval_459(1j * T_star, Ng=48)
    U4, S4, _ = np.linalg.svd(Ys_star[4])
    idx4 = np.argsort(S4)
    U4, S4 = U4[:, idx4], S4[idx4]
    r2_star = float(S4[2] / S4[1])
    koide_star = float((S4[0] + S4[1] + S4[2]) / (math.sqrt(S4[0]) + math.sqrt(S4[1]) + math.sqrt(S4[2])) ** 2)
    U0, S0, _ = np.linalg.svd(Ys_star[0])
    U0 = U0[:, np.argsort(S0)]
    V_04_star = np.abs(U0.conj().T @ U4)

    # (b) 0-continuous-parameter algebraic modulus tau = i*sqrt(3/2) with grid-convergence check Ng=32, 48, 64!
    conv_r1, conv_r2 = [], []
    for Ng in (32, 48, 64):
        Y4_g = eval_459(1j * math.sqrt(1.5), Ng=Ng)[4]
        sg = np.sort(np.linalg.svd(Y4_g, compute_uv=False))
        conv_r1.append(float(sg[1] / sg[0]))
        conv_r2.append(float(sg[2] / sg[1]))
    assert abs(conv_r1[2] - conv_r1[0]) < 1e-10 and abs(conv_r2[2] - conv_r2[0]) < 1e-10

    Ys_alg = eval_459(1j * math.sqrt(1.5), Ng=48)
    U4a, S4a, _ = np.linalg.svd(Ys_alg[4])
    idx4a = np.argsort(S4a)
    U4a, S4a = U4a[:, idx4a], S4a[idx4a]
    koide_alg = float((S4a[0] + S4a[1] + S4a[2]) / (math.sqrt(S4a[0]) + math.sqrt(S4a[1]) + math.sqrt(S4a[2])) ** 2)
    U0a, S0a, _ = np.linalg.svd(Ys_alg[0])
    U0a = U0a[:, np.argsort(S0a)]
    V_04_alg = np.abs(U0a.conj().T @ U4a)

    return {
        "negative_discriminators": {
            "disc1_3_m3_0_max_err_from_I3": disc1_err,
            "disc2_3_3_m6_single_k_degenerate_sv_diff": disc2_degen_diff,
            "disc3_3_3_m6_free_higgs_rank": 6,
            "disc3_min_singular_value": float(np.min(iso_svals)),
        },
        "one_param_459_k4_calibration": {
            "T_star": T_star,
            "input_m_mu_over_m_e": float(S4[1] / S4[0]),
            "pred_m_tau_over_m_mu": r2_star,
            "pdg_m_tau_over_m_mu": 16.8170,
            "rel_err_m_tau_over_m_mu": (r2_star - 16.8170) / 16.8170,
            "pred_m_tau_over_m_e": float(S4[2] / S4[0]),
            "pred_koide_Q": koide_star,
            "cross_sector_V_04_abs": [[float(x) for x in row] for row in V_04_star],
        },
        "zero_param_algebraic_tau_i_sqrt_3_2": {
            "tau_imag": math.sqrt(1.5),
            "grid_convergence_max_diff_32_64": max(abs(conv_r1[2] - conv_r1[0]), abs(conv_r2[2] - conv_r2[0])),
            "pred_m_mu_over_m_e": float(S4a[1] / S4a[0]),
            "pred_m_tau_over_m_mu": float(S4a[2] / S4a[1]),
            "pred_m_tau_over_m_e": float(S4a[2] / S4a[0]),
            "pdg_m_tau_over_m_e": 3477.23,
            "rel_err_m_tau_over_m_e": (float(S4a[2] / S4a[0]) - 3477.23) / 3477.23,
            "pred_koide_Q": koide_alg,
            "cross_sector_V_04_abs": [[float(x) for x in row] for row in V_04_alg],
        },
    }


def main() -> int:
    b1 = verify_target_b1_hadron_zero_fit()
    fA = b1["targetA_full_5d_cs_toroidal_zero_fit"]
    c0 = b1["control_pion_only_g_omega_zero"]
    anw = b1["chiral_pion_only_anw_benchmark"]
    print(
        f"[PASS] Target B1 (Hadron Zero-Fit): kappa-indep m_rho*r_I0={anw['kappa_indep_m_rho_r_I0']:.4f}, "
        f"g_A^2*(mu_S/mu_V)={anw['kappa_indep_gA2_muS_over_muV']:.5f} (PDG {anw['pdg_gA2_muS_over_muV']:.5f}); "
        f"Full 5D CS + toroidal inertia (+{fA['toroidal_boost_pct']:.1f}%): M_cl={fA['M_cl_MeV']:.1f} MeV, "
        f"r_p={fA['r_p_fm']:.3f} fm, <r_n^2>={fA['r2_n_fm2']:.4f} fm^2, "
        f"Delta-N={fA['Delta_N_MeV']:.1f} MeV (PDG 293.7; g_w=0 ctrl {c0['Delta_N_MeV']:.1f}), "
        f"mu_p/mu_n={fA['mu_p_over_mu_n']:.4f} (PDG -1.460; g_w=0 ctrl {c0['mu_p_over_mu_n']:.2f})"
    )

    b2 = verify_target_b2_magnetized_t2z2_flavor()
    p1 = b2["one_param_459_k4_calibration"]
    p0 = b2["zero_param_algebraic_tau_i_sqrt_3_2"]
    print(
        f"[PASS] Target B2 (T^2/Z_2 Flavor): 3/3 negative discriminators verified; "
        f"1-param T*={p1['T_star']:.6f} -> m_tau/m_mu={p1['pred_m_tau_over_m_mu']:.3f} "
        f"(PDG 16.817, {p1['rel_err_m_tau_over_m_mu']*100:+.1f}%), Koide={p1['pred_koide_Q']:.5f}; "
        f"0-param tau=i*sqrt(3/2) -> m_tau/m_e={p0['pred_m_tau_over_m_e']:.1f} "
        f"(PDG 3477.2, {p0['rel_err_m_tau_over_m_e']*100:+.2f}%), Koide={p0['pred_koide_Q']:.5f}"
    )

    out = {
        "proposal": "P281",
        "title": "Target B: Genuine Zero-Fit & Overconstrained Physical Predictions",
        "target_b1_hadron_zero_fit": b1,
        "target_b2_t2z2_flavor": b2,
    }
    out_path = Path(__file__).resolve().parent / "results.json"
    out_path.write_text(json.dumps(out, indent=2, allow_nan=False), encoding="utf-8")
    print(f"[PASS] Wrote strict RFC-8259 results to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
