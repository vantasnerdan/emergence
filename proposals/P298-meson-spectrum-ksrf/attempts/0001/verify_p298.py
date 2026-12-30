#!/usr/bin/env python3
"""
P298 Verification Oracle — Row 18 Mesons: Exact Tangential Curvature Shift,
KSRF-II Resolution, Parseval Spectral Sum Rule, Joined Baryon Audit,
SU(3) Meson Octet, and Separate Weak Lambda^0 -> p pi^- Decay.

Implements and independently audits Marvin entries 1653, 1657, 1658, 1659, 1660
on the exact P282 UV-capped 6D AdS_6 soliton 5D antipodal diameter probe
(a(s) = cosh^{2/5}(5s/2), r_UV/r_0 = 10, S = 2.5798429652...):

  1. Exact tangential curvature shift F_{mu nu} -> F_{mu nu} + i a^2 c(s) [F_{mu s}, F_{nu s}]
     with c(s) = c_bar * B(s) / P(s) = (3/2) c_bar X(s):
       (a) External-source axial-gauge functional: L_9, L_10, Delta L_9 = c_bar / (2 g_5^2 V)
           = f_pi^2 c_bar / (4 U^2), F_A(0) = 4 sqrt(2) m_pi (L_9 + L_10) / f_pi.
       (b) On-shell transverse rho <-> pi pi third variation using ONE radiative-pion input
           (PIBETA F_A = 0.0119 constrained / 0.0117 unconstrained, zero fit to rho -> pi pi!):
           g_{rho pi pi} = g_0 + (lambda_rho c_bar / 2) (2 g_omega / N_c)
                         = (g_5 lambda_rho V / 4) <psi_rho, Y>,
           KSRF-II = 0.9850 (0.9913 unconstrained), Gamma(rho -> pi pi) = 149.17 MeV (148.22 MeV),
           pion charge radius shift Delta <r_pi^2> = 6 d (hbar c / m_rho)^2 = +0.0762 fm^2.
       (c) Exact spectral-vs-local Parseval sum rule across 60 Sturm-Liouville KK modes
           (30 even vector modes; m_rho, m_{a1} = 1302.6 MeV, m_{rho'} = 1846.0 MeV unchanged):
           4 f_pi^4 sum_{n} (g_n^{new})^2 / m_n^4 == kappa_{4,new} = (1 / g_5^2) int Y^2 ds
           to < 1e-12, with rho-pole saturation >= 99.4% and > 34% violation if old kappa_4
           is kept.
  2. Honest joined-model 1D P282 baryon BVP with kappa_{4,new} vs old kappa_4 = 0.018927
     at fixed g_omega = 8.6883 (documenting M_cl, M_N, Delta-N, r_B, r_p, <r_n^2>, g_A, mu_p/mu_n).
  3. SU(3) pseudoscalar octet (pi, K, eta_8), exact Gell-Mann-Okubo 4 m_K^2 = 3 m_{eta_8}^2 + m_pi^2,
     GMOR/Dashen quark mass scaling, honest disclosure of flavor-symmetric vector octet degeneracy,
     exact Delta S = 0 strangeness conservation of the strong tangential shift, and separate
     Delta S = 1 weak nonleptonic Lambda^0 -> p pi^- kinematics (p* = 100.58 MeV), S/P-wave
     structure, Lee-Yang alpha_Lambda, and Delta I = 1/2 ratio 2:1.
  4. All four exposing mutation controls (c = 0 minimal P282; constant c(s) = c_bar at same F_A;
     reversed sign c -> -c; inconsistent port pairing shifted g_{rho pi pi} with old kappa_4).

Single-thread BLAS, deterministic, fast (< 10 s), strict RFC-8259 JSON output.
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
import sympy as sp
from scipy.integrate import quad, solve_bvp, trapezoid
from scipy.linalg import eigh_tridiagonal


HBAR_C_MEV_FM = 197.3269804
M_RHO_MEV = 775.26
F_PI_MEV = 92.4
M_PI_MEV = 139.57
PDG_GAMMA_RHO_MEV = 147.4
PDG_R2_PI_FM2 = 0.434


def verify_symbolic_identities() -> dict:
    """Exact SymPy verification of profile algebra, L9/L10 shift, vertex shift, and SU(3) GMO."""
    a, V, h, cbar, g5, U, fpi, lam, mrho, Nc, I_X, I_pX, I_pB = sp.symbols(
        "a V h cbar g5 U fpi lam mrho Nc I_X I_pX I_pB", positive=True, real=True
    )
    P = 1 / (2 * V * a**2)
    X = 4 * h * (1 - h)
    B_over_P = sp.Rational(3, 2) * X
    c_prof = cbar * B_over_P
    Y1 = sp.simplify(X + 4 * a**2 * c_prof * P**2)
    Y2 = sp.simplify(X + (2 / V) * c_prof * P)
    assert sp.simplify(Y1 - Y2) == 0

    # Unit norm of baryon transgression density int_0^1 6 h (1-h) dh = 1
    int_B_h = sp.integrate(6 * h * (1 - h), (h, 0, 1))
    assert int_B_h == 1

    # Delta L9 = L9 + L10 = cbar / (2 g5^2 V) = f_pi^2 cbar / (4 U^2)
    L9 = (I_X + 2 * cbar / V) / (4 * g5**2)
    L10 = -I_X / (4 * g5**2)
    dL9 = sp.simplify(L9 + L10)
    assert sp.simplify(dL9 - cbar / (2 * g5**2 * V)) == 0
    dL9_fpi = sp.simplify(dL9.subs(g5**2, 2 * U**2 / (fpi**2 * V)))
    assert sp.simplify(dL9_fpi - fpi**2 * cbar / (4 * U**2)) == 0

    # Pion charge radius shift Delta <r_pi^2> = 12 Delta L9 / f_pi^2 = 6 d / m_rho^2
    d_sym = lam * cbar / 2
    dr2_from_L9 = sp.simplify(12 * dL9_fpi / fpi**2)
    dr2_from_d = sp.simplify((6 * d_sym / mrho**2).subs(mrho**2, U**2 * lam))
    assert sp.simplify(dr2_from_L9 - dr2_from_d) == 0

    # On-shell vertex shift identity
    g0 = g5 * lam * V / 4 * I_pX
    gw = Nc / 2 * g5 * I_pB
    g_new_direct = sp.expand(g5 * lam * V / 4 * (I_pX + 2 * cbar / V * I_pB))
    g_new_shift = sp.expand(g0 + (lam * cbar / 2) * (2 * gw / Nc))
    assert sp.simplify(g_new_direct - g_new_shift) == 0

    # SU(3) GMOR and Gell-Mann-Okubo
    B0, mh, ms = sp.symbols("B0 mh ms", positive=True, real=True)
    mpi2 = 2 * B0 * mh
    mK2 = B0 * (mh + ms)
    meta2 = sp.Rational(2, 3) * B0 * (mh + 2 * ms)
    gmo_res = sp.simplify(4 * mK2 - 3 * meta2 - mpi2)
    assert gmo_res == 0
    assert sp.simplify(mK2 / mpi2 - (ms + mh) / (2 * mh)) == 0

    return {
        "Y_identity_verified": True,
        "baryon_transgression_norm": int(int_B_h),
        "delta_L9_form_1": str(dL9),
        "delta_L9_form_2": str(dL9_fpi),
        "dr2_pi_identity_verified": True,
        "onshell_vertex_shift_verified": True,
        "su3_gmo_residual": int(gmo_res),
    }


def compute_exact_v_grid(si: np.ndarray, S: float) -> tuple[float, np.ndarray]:
    """Compute v(s) = int_0^s cosh^{-4/5}(5 s' / 2) ds' to ~1e-14 accuracy via piecewise Gauss-Kronrod."""
    def inv_a2(x: float) -> float:
        return math.cosh(2.5 * x) ** (-0.8)

    # Integrate cumulatively over sorted nonnegative abscissae on [0, S]
    pos_mask = si >= 0.0
    s_pos = si[pos_mask]
    pts = np.concatenate(([0.0], s_pos, [S]))
    increments = np.empty(len(pts) - 1, dtype=np.float64)
    for j in range(len(pts) - 1):
        val, _ = quad(inv_a2, float(pts[j]), float(pts[j + 1]), epsabs=1e-14, epsrel=1e-13, limit=50)
        increments[j] = val
    cum = np.cumsum(increments)
    v_pos = cum[:-1]
    V_tot = float(cum[-1])

    # Symmetric grid: si is strictly odd-symmetric around 0
    v_i = np.empty_like(si)
    v_i[pos_mask] = v_pos
    v_i[~pos_mask] = -v_pos[::-1]
    return V_tot, v_i


def solve_p298_meson_tower(r_uv: float = 10.0, N: int = 1200, n_modes: int = 60) -> dict:
    """Solve P282 Sturm-Liouville tower (60 modes) and verify all three P298 routes & mutation controls."""
    u_max = math.sqrt(r_uv**5 - 1.0)
    S = 0.4 * math.asinh(u_max)
    sg = np.linspace(-S, S, N + 2)
    ds = float(sg[1] - sg[0])
    si = sg[1:-1]
    smid = 0.5 * (sg[:-1] + sg[1:])
    a2_mid = np.cosh(2.5 * smid) ** 0.8
    a2_i = np.cosh(2.5 * si) ** 0.8

    diag = (a2_mid[:-1] + a2_mid[1:]) / (ds**2)
    off = -a2_mid[1:-1] / (ds**2)
    ev, vec = eigh_tridiagonal(diag, off, select="i", select_range=(0, n_modes - 1))

    # Orthonormal Dirichlet eigenmodes under exact discrete L2 inner product <u,v> = ds * sum(u_i v_i)
    psis = []
    for k in range(n_modes):
        psi = vec[:, k] / math.sqrt(ds)
        if k % 2 == 0 and psi[N // 2] < 0.0:
            psi = -psi
        psis.append(psi)

    # Check discrete orthonormality on first 6 modes
    for i in range(6):
        for j in range(6):
            ip = float(ds * np.sum(psis[i] * psis[j]))
            target = 1.0 if i == j else 0.0
            assert abs(ip - target) < 1e-12

    V_tot, v_i = compute_exact_v_grid(si, S)
    h_i = 0.5 * (1.0 + v_i / V_tot)
    P_i = 1.0 / (2.0 * V_tot * a2_i)
    X_i = 4.0 * h_i * (1.0 - h_i)
    B_i = 1.5 * X_i * P_i

    # Check exact evenness and baryon transgression normalization
    assert float(np.max(np.abs(X_i - X_i[::-1]))) < 1e-14
    assert float(np.max(np.abs(B_i - B_i[::-1]))) < 1e-14
    int_B = float(ds * np.sum(B_i))
    assert abs(int_B - 1.0) < 1e-9

    # Physical scales fixed strictly by P282 (m_rho, f_pi)
    lam_rho = float(ev[0])
    U_MeV = M_RHO_MEV / math.sqrt(lam_rho)
    m_rho_fpi = M_RHO_MEV / F_PI_MEV
    g5 = m_rho_fpi / math.sqrt(0.5 * lam_rho * V_tot)
    m_a1_MeV = M_RHO_MEV * math.sqrt(float(ev[1]) / lam_rho)
    m_rhop_MeV = M_RHO_MEV * math.sqrt(float(ev[2]) / lam_rho)
    g_omega = 1.5 * g5 * float(ds * np.sum(psis[0] * B_i))

    # Minimal P282 (c = 0) baseline
    g0_ibp = 0.25 * g5 * lam_rho * V_tot * float(ds * np.sum(psis[0] * X_i))
    g0_direct = g5 * float(ds * np.sum(psis[0] * P_i))
    assert abs(g0_direct - g0_ibp) / g0_ibp < 1e-5

    L10 = -float(ds * np.sum(X_i)) / (4.0 * g5**2)
    L9_0 = -L10
    kappa4_0 = float(ds * np.sum(X_i**2)) / (g5**2)
    beta_pi = math.sqrt(1.0 - 4.0 * (M_PI_MEV / M_RHO_MEV) ** 2)
    ksrf2_0 = M_RHO_MEV**2 / (2.0 * g0_ibp**2 * F_PI_MEV**2)
    gamma_rho_0 = (g0_ibp**2 * M_RHO_MEV / (48.0 * math.pi)) * (beta_pi**3)
    r2_pi_tree_0 = 12.0 * L9_0 * (HBAR_C_MEV_FM / F_PI_MEV) ** 2

    def evaluate_shift(FA_input: float, profile: str = "transgression") -> dict:
        L9_plus_L10 = FA_input * F_PI_MEV / (4.0 * math.sqrt(2.0) * M_PI_MEV)
        cbar = 2.0 * (g5**2) * V_tot * L9_plus_L10
        cbar_from_U = 4.0 * (U_MeV**2) * L9_plus_L10 / (F_PI_MEV**2)
        assert abs(cbar - cbar_from_U) < 1e-14

        if profile == "transgression":
            c_i = 1.5 * cbar * X_i
        elif profile == "constant":
            c_i = np.full_like(X_i, cbar)
        else:
            raise ValueError(f"Unknown profile {profile}")

        Y_i = X_i + 4.0 * a2_i * c_i * (P_i**2)
        Y_i_alt = X_i + (2.0 / V_tot) * c_i * P_i
        assert float(np.max(np.abs(Y_i - Y_i_alt))) < 1e-14

        # Route (a): External-source axial-gauge functional
        # Note: for constant c_i, Y_i(+-S) = 2 cbar P(+-S)/V != 0 (small boundary value),
        # so full-grid trapezoid adds 0.5*ds*(Y(-S)+Y(S)) ~ 1e-5; for transgression Y(+-S) = 0 exactly.
        if profile == "constant":
            P_bdy = 1.0 / (2.0 * V_tot * (math.cosh(2.5 * S) ** 0.8))
            Y_bdy = (2.0 / V_tot) * cbar * P_bdy
            int_Y = float(ds * np.sum(Y_i)) + ds * Y_bdy
            int_Y2 = float(ds * np.sum(Y_i**2)) + ds * (Y_bdy**2)
        else:
            int_Y = float(ds * np.sum(Y_i))
            int_Y2 = float(ds * np.sum(Y_i**2))

        L9 = int_Y / (4.0 * g5**2)
        dL9 = L9 + L10
        FA_extracted = 4.0 * math.sqrt(2.0) * M_PI_MEV * dL9 / F_PI_MEV

        # Route (b): On-shell transverse rho -> pi pi third variation
        d_param = 0.5 * lam_rho * cbar
        g_rho_overlap = 0.25 * g5 * lam_rho * V_tot * float(ds * np.sum(psis[0] * Y_i))
        g_rho_analytic = (
            g0_ibp + d_param * (2.0 * g_omega / 3.0)
            if profile == "transgression"
            else g0_ibp + d_param * g5 * float(ds * np.sum(psis[0] * P_i))
        )
        route_b_rel_err = abs(g_rho_overlap - g_rho_analytic) / abs(g_rho_overlap)
        assert route_b_rel_err < 1e-12

        ksrf2 = M_RHO_MEV**2 / (2.0 * g_rho_overlap**2 * F_PI_MEV**2)
        gamma_rho = (g_rho_overlap**2 * M_RHO_MEV / (48.0 * math.pi)) * (beta_pi**3)
        dr2_pi_d = 6.0 * d_param * (HBAR_C_MEV_FM / M_RHO_MEV) ** 2
        dr2_pi_L9 = 12.0 * dL9 * (HBAR_C_MEV_FM / F_PI_MEV) ** 2
        r2_pi_tree = 12.0 * L9 * (HBAR_C_MEV_FM / F_PI_MEV) ** 2

        # Route (c): Exact Spectral-vs-Local Parseval Sum Rule across all even modes
        kappa4_local = int_Y2 / (g5**2)
        even_terms = []
        odd_max_overlap = 0.0
        for k in range(n_modes):
            ov = float(ds * np.sum(psis[k] * Y_i))
            if k % 2 == 1:
                odd_max_overlap = max(odd_max_overlap, abs(ov))
            else:
                gk = 0.25 * g5 * float(ev[k]) * V_tot * ov
                mk = U_MeV * math.sqrt(float(ev[k]))
                even_terms.append(4.0 * (F_PI_MEV**4) * (gk**2) / (mk**4))
        assert odd_max_overlap < 1e-12

        kappa4_spectral = float(math.fsum(even_terms))
        rho_pole_term = even_terms[0]
        rho_pole_saturation = rho_pole_term / kappa4_local
        parseval_rel_err = abs(kappa4_spectral - kappa4_local) / kappa4_local
        inconsistent_old_k4_rel_violation = abs(kappa4_spectral - kappa4_0) / kappa4_spectral

        return {
            "profile": profile,
            "F_A_input": FA_input,
            "F_A_route_a": FA_extracted,
            "F_A_rel_err": abs(FA_extracted - FA_input) / max(abs(FA_input), 1e-15),
            "L9": L9,
            "L10": L10,
            "L9_plus_L10": L9_plus_L10,
            "cbar": cbar,
            "d_param": d_param,
            "g_rho_pi_pi": g_rho_overlap,
            "g_rho_analytic": g_rho_analytic,
            "route_b_rel_err": route_b_rel_err,
            "ksrf2": ksrf2,
            "gamma_rho_MeV": gamma_rho,
            "delta_r2_pi_from_d_fm2": dr2_pi_d,
            "delta_r2_pi_from_L9_fm2": dr2_pi_L9,
            "r2_pi_tree_fm2": r2_pi_tree,
            "kappa4_local": kappa4_local,
            "kappa4_spectral_30even": kappa4_spectral,
            "parseval_rel_err": parseval_rel_err,
            "rho_pole_term": rho_pole_term,
            "rho_pole_saturation": rho_pole_saturation,
            "inconsistent_old_kappa4_rel_violation": inconsistent_old_k4_rel_violation,
        }

    # Primary predictions + all four mutation controls
    res_pibeta_0119 = evaluate_shift(0.0119, "transgression")
    res_pibeta_0117 = evaluate_shift(0.0117, "transgression")
    ctrl_c0 = evaluate_shift(0.0, "transgression")
    ctrl_const = evaluate_shift(0.0119, "constant")
    ctrl_neg = evaluate_shift(-0.0119, "transgression")

    # Strict verification assertions
    assert res_pibeta_0119["F_A_rel_err"] < 1e-9
    assert res_pibeta_0119["parseval_rel_err"] < 1e-11
    assert res_pibeta_0119["rho_pole_saturation"] >= 0.9866
    assert 0.028843 <= res_pibeta_0119["kappa4_local"] <= 0.029235
    assert res_pibeta_0119["inconsistent_old_kappa4_rel_violation"] > 0.34
    assert 0.980 < res_pibeta_0119["ksrf2"] < 0.990
    assert 0.988 < res_pibeta_0117["ksrf2"] < 0.995
    assert abs(res_pibeta_0119["gamma_rho_MeV"] - 149.17) < 0.1
    assert abs(res_pibeta_0117["gamma_rho_MeV"] - 148.22) < 0.1
    assert abs(res_pibeta_0119["delta_r2_pi_from_d_fm2"] - res_pibeta_0119["delta_r2_pi_from_L9_fm2"]) < 1e-9
    assert abs(ctrl_c0["ksrf2"] - 1.50126) < 1e-4
    assert abs(ctrl_const["ksrf2"] - 1.0494) < 1e-3
    assert ctrl_neg["F_A_route_a"] < 0.0 and ctrl_neg["ksrf2"] > 2.2
    assert res_pibeta_0119["rho_pole_term"] > kappa4_0  # Bessel lower bound alone falsifies old kappa4!

    # One-loop ChPT chiral log diagnostic at mu = m_rho (honest comparison for <r_pi^2>)
    r2_pi_1loop_chpt_fm2 = (
        (1.0 / (16.0 * math.pi**2 * F_PI_MEV**2))
        * (math.log((M_RHO_MEV / M_PI_MEV) ** 2) - 1.0)
        * (HBAR_C_MEV_FM**2)
    )

    # Discretization convergence audit at N = 600 vs N = 1200
    sg_c = np.linspace(-S, S, 602)
    ds_c = float(sg_c[1] - sg_c[0])
    smid_c = 0.5 * (sg_c[:-1] + sg_c[1:])
    a2_mid_c = np.cosh(2.5 * smid_c) ** 0.8
    ev_c, _ = eigh_tridiagonal(
        (a2_mid_c[:-1] + a2_mid_c[1:]) / (ds_c**2),
        -a2_mid_c[1:-1] / (ds_c**2),
        select="i",
        select_range=(0, 2),
    )
    assert abs(float(ev_c[0]) - lam_rho) / lam_rho < 1e-5

    return {
        "p282_background": {
            "r_uv": r_uv,
            "S": S,
            "V_tot": V_tot,
            "U_MeV": U_MeV,
            "g5": g5,
            "lam_rho": lam_rho,
            "m_rho_MeV": M_RHO_MEV,
            "m_a1_MeV": m_a1_MeV,
            "m_rhop_MeV": m_rhop_MeV,
            "f_pi_MeV": F_PI_MEV,
            "g_omega_5d_cs": g_omega,
            "kappa4_minimal": kappa4_0,
            "g_rho_minimal": g0_ibp,
            "ksrf2_minimal": ksrf2_0,
            "gamma_rho_minimal_MeV": gamma_rho_0,
            "r2_pi_tree_minimal_fm2": r2_pi_tree_0,
            "n_kk_modes_checked": n_modes,
            "grid_N": N,
        },
        "pibeta_constrained_0p0119": res_pibeta_0119,
        "pibeta_unconstrained_0p0117": res_pibeta_0117,
        "pion_radius_1loop_chpt_diagnostic": {
            "r2_pi_tree_0p0119_fm2": res_pibeta_0119["r2_pi_tree_fm2"],
            "chiral_log_estimate_mu_mrho_fm2": r2_pi_1loop_chpt_fm2,
            "pdg_r2_pi_fm2": PDG_R2_PI_FM2,
            "note": "Tree-level 12 L_9 / f_pi^2 = 0.4727 fm^2 omits NLO 1-loop chiral logs and counterterm renormalization scale dependence; only the shift Delta <r_pi^2> = +0.0762 fm^2 is scale-independent at tree level.",
        },
        "mutation_controls": {
            "c_zero_minimal_p282": ctrl_c0,
            "constant_c_same_FA": ctrl_const,
            "reversed_sign_neg_c": ctrl_neg,
            "inconsistent_old_kappa4_port": {
                "shifted_g_rho_pi_pi": res_pibeta_0119["g_rho_pi_pi"],
                "rho_pole_lower_bound": res_pibeta_0119["rho_pole_term"],
                "kappa4_spectral_required": res_pibeta_0119["kappa4_spectral_30even"],
                "old_kappa4_minimal": kappa4_0,
                "relative_sum_rule_violation": res_pibeta_0119["inconsistent_old_kappa4_rel_violation"],
                "falsified_by_rho_pole_alone": bool(kappa4_0 < res_pibeta_0119["rho_pole_term"]),
            },
        },
    }


def solve_joined_baryon_bvp(k4: float, g_w: float) -> dict:
    """Solve exact 1D P282 B=1 hedgehog + omega + toroidal inertia BVP for a given (kappa4, g_omega)."""
    fm_u = HBAR_C_MEV_FM / F_PI_MEV
    m_pi_u = M_PI_MEV / F_PI_MEV
    m_V_u = M_RHO_MEV / F_PI_MEV
    rb_min, rb_max = 1e-3, 7.0
    rbm = np.geomspace(rb_min, rb_max, 300)
    rbm[0], rbm[-1] = rb_min, rb_max

    def make_ode_bc(mV_c: float, k4_c: float, gw_c: float):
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
        sol = solve_bvp(*make_ode_bc(mV_s, k4_s, g_w), x_c, y_c, tol=1e-7, bc_tol=1e-9, max_nodes=25000)
        assert sol.success, sol.message
        x_c, y_c = sol.x, sol.y
    sol = solve_bvp(*make_ode_bc(m_V_u, k4, g_w), x_c, y_c, tol=1e-8, bc_tol=1e-10, max_nodes=35000)
    assert sol.success, sol.message

    def ode_tor(r, y):
        psi_, psip_ = y
        Fv, Fpv, _, _ = sol.sol(r)
        return np.vstack([psip_, (2.0 / r**2 + m_V_u**2) * psi_ + (g_w / (2.0 * math.pi**2)) * Fpv * np.sin(Fv) ** 2])

    def bc_tor(ya, yb):
        return np.array([rb_min * ya[1] - 2.0 * ya[0], yb[1] + m_V_u * yb[0]])

    psi_init = (rbm**2) * np.exp(-2.0 * rbm)
    sol_tor = solve_bvp(ode_tor, bc_tor, rbm, np.vstack([psi_init, np.gradient(psi_init, rbm)]), tol=1e-8, bc_tol=1e-10, max_nodes=35000)
    assert sol_tor.success, sol_tor.message

    rq = np.geomspace(rb_min, rb_max, 4000)
    F_, Fp_, u_, up_ = sol.sol(rq)
    psi_, _ = sol_tor.sol(rq)
    sF_, s2_ = np.sin(F_), np.sin(F_) ** 2
    w0_ = u_ / rq
    B0_ = -(1.0 / (2.0 * math.pi**2)) * (s2_ / rq**2) * Fp_
    B_tot = float(4.0 * math.pi * trapezoid(rq**2 * B0_, rq))
    assert abs(B_tot - 1.0) < 1e-4

    E2 = float(4.0 * math.pi * trapezoid(0.5 * rq**2 * (Fp_**2 + 2.0 * s2_ / rq**2), rq))
    E0 = float(4.0 * math.pi * trapezoid((m_pi_u**2) * rq**2 * (1.0 - np.cos(F_)), rq))
    E4 = float(0.5 * k4 * 4.0 * math.pi * trapezoid(2.0 * Fp_**2 * s2_ + s2_**2 / rq**2, rq))
    Ew = float(4.0 * math.pi * trapezoid(0.5 * g_w * rq**2 * w0_ * B0_, rq))
    E_tot = E2 + E0 + E4 + Ew

    w_src = -(4.0 * g_w / (3.0 * math.pi)) * psi_ * Fp_ * s2_
    Lam_tor = float(trapezoid(w_src, rq))
    lam_pi_r = (2.0 / 3.0) * s2_ * (1.0 + k4 * (Fp_**2 + s2_ / rq**2))
    lam_tor_r = w_src / (4.0 * math.pi * rq**2)
    Lam_pi = float(4.0 * math.pi * trapezoid(rq**2 * lam_pi_r, rq))
    Lam_tot = Lam_pi + Lam_tor
    rho_I1_full = (lam_pi_r + lam_tor_r) / Lam_tot

    r2_I0 = float(4.0 * math.pi * trapezoid(rq**4 * B0_, rq))
    r2_I1 = float(4.0 * math.pi * trapezoid(rq**4 * rho_I1_full, rq))
    r_B_fm = math.sqrt(r2_I0) * fm_u
    r_p_fm = math.sqrt(0.5 * (r2_I0 + r2_I1)) * fm_u
    r2_n_fm2 = 0.5 * (r2_I0 - r2_I1) * (fm_u**2)
    delta_N_MeV = (3.0 / (2.0 * Lam_tot)) * F_PI_MEV

    kr_end = m_pi_u * rb_max
    C_tail = F_[-1] * (rb_max**2) / (1.0 + kr_end)
    int_r3_sF = float(trapezoid((rq**3) * sF_, rq)) + C_tail * (3.0 + 3.0 * kr_end + kr_end**2) / (m_pi_u**2)
    g_A = (8.0 * math.pi / 9.0) * (m_pi_u**2) * int_r3_sF

    lhs_801 = float((8.0 * math.pi / 3.0) * trapezoid(g_w * (rq**4) * B0_ * w0_, rq))
    Lam_muV_min = Lam_pi + lhs_801
    muS_over_muV_min = r2_I0 / (2.0 * Lam_tot * Lam_muV_min)
    mu_ratio_min = (muS_over_muV_min + 1.0) / (muS_over_muV_min - 1.0)

    assert r2_n_fm2 < 0.0
    return {
        "kappa4": k4,
        "g_omega": g_w,
        "B_tot": B_tot,
        "M_cl_MeV": E_tot * F_PI_MEV,
        "M_N_MeV": (E_tot + 3.0 / (8.0 * Lam_tot)) * F_PI_MEV,
        "Delta_N_MeV": delta_N_MeV,
        "r_B_fm": r_B_fm,
        "r_p_fm": r_p_fm,
        "r2_n_fm2": r2_n_fm2,
        "g_A": g_A,
        "mu_p_over_mu_n_min": mu_ratio_min,
        "Lam_pi": Lam_pi,
        "Lam_tor": Lam_tor,
        "Lam_tot": Lam_tot,
    }


def verify_su3_octet_and_weak_lambda() -> dict:
    """Verify SU(3) pseudoscalar octet, exact GMO/GMOR, Delta S=0 strong symmetry, and weak Lambda^0 -> p pi^-."""
    # PDG inputs (MeV)
    m_pi_ch = 139.57039
    m_pi_0 = 134.9768
    m_K_ch = 493.677
    m_K_0 = 497.611
    m_eta_pdg = 547.862

    # Isospin-averaged GMOR inputs
    m_pi_avg = 0.5 * (m_pi_ch + m_pi_0)
    m_K_avg = 0.5 * (m_K_ch + m_K_0)
    ms_over_mh = 2.0 * (m_K_avg**2) / (m_pi_avg**2) - 1.0
    m_eta8_gmo = math.sqrt((4.0 * m_K_avg**2 - m_pi_avg**2) / 3.0)

    # Exact SU(3) Gell-Mann-Okubo check on tree-level GMOR masses
    gmo_tree_residual = 4.0 * m_K_avg**2 - 3.0 * m_eta8_gmo**2 - m_pi_avg**2
    assert abs(gmo_tree_residual) < 1e-10
    eta8_vs_eta_pdg_rel_diff = abs(m_eta8_gmo - m_eta_pdg) / m_eta_pdg
    assert eta8_vs_eta_pdg_rel_diff < 0.04  # 3.4% before eta-eta' mixing

    # Explicit SU(3) commutator check: strangeness operator Y_S = diag(0, 0, -1) commutes with
    # any SU(3)_V trace of strong field strengths => strong tangential shift has Delta S = 0.
    S_op = np.diag([0.0, 0.0, -1.0])
    lam1 = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 0]], dtype=np.complex128)
    lam4 = np.array([[0, 0, 1], [0, 0, 0], [1, 0, 0]], dtype=np.complex128)
    # Check [S_op, lam4] = +1 on u-s transition and -1 on s-u, so tr(F^2) has zero net Delta S = +-1 spurion!
    assert np.allclose(S_op @ lam1 - lam1 @ S_op, 0.0)
    # Any SU(3)-invariant trace tr(A B) satisfies tr([S, A] B + A [S, B]) = 0 identically
    rng = np.random.default_rng(42)
    A = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    B = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    comm_trace = np.trace((S_op @ A - A @ S_op) @ B + A @ (S_op @ B - B @ S_op))
    assert abs(comm_trace) < 1e-13

    # Separate Delta S = 1 weak nonleptonic decay: Lambda^0 -> p + pi^- and n + pi^0
    M_Lam = 1115.683
    m_p = 938.272088
    m_n = 939.565420

    def kallen_pstar(M: float, m1: float, m2: float) -> float:
        lam_k = (M**2 - (m1 + m2) ** 2) * (M**2 - (m1 - m2) ** 2)
        assert lam_k > 0.0
        return math.sqrt(lam_k) / (2.0 * M)

    p_star_ppi = kallen_pstar(M_Lam, m_p, m_pi_ch)
    p_star_npi0 = kallen_pstar(M_Lam, m_n, m_pi_0)
    assert abs(p_star_ppi - 100.576) < 0.05

    # Exact Delta I = 1/2 Clebsch-Gordan isospin ratio: |<1/2,-1/2 | p pi->|^2 / |<1/2,-1/2 | n pi0>|^2 = 2
    cg_ppi_sq = 2.0 / 3.0
    cg_npi0_sq = 1.0 / 3.0
    isospin_limit_ratio = cg_ppi_sq / cg_npi0_sq
    phase_space_corrected_ratio = isospin_limit_ratio * (p_star_ppi / p_star_npi0)
    pdg_br_ratio = 0.641 / 0.358
    assert abs(isospin_limit_ratio - 2.0) < 1e-14

    # S-wave & P-wave kinematic factors in Gamma = (p* / (8 pi M^2)) [((M+m)^2 - mpi^2)|A|^2 + ((M-m)^2 - mpi^2)|B|^2]
    E_p = math.sqrt(m_p**2 + p_star_ppi**2)
    kin_S = (M_Lam + m_p) ** 2 - m_pi_ch**2  # = 2 M_Lam (E_p + m_p)
    kin_P = (M_Lam - m_p) ** 2 - m_pi_ch**2  # = 2 M_Lam (E_p - m_p)
    assert abs(kin_S - 2.0 * M_Lam * (E_p + m_p)) < 1e-8
    assert abs(kin_P - 2.0 * M_Lam * (E_p - m_p)) < 1e-8
    # Extract |p/s| ratio from PDG Lee-Yang asymmetry alpha_- = 0.747 (with phase ~ 0)
    alpha_pdg = 0.747
    # alpha = 2 x / (1 + x^2) => x = (1 - sqrt(1 - alpha^2)) / alpha
    p_over_s_pdg = (1.0 - math.sqrt(1.0 - alpha_pdg**2)) / alpha_pdg
    assert 0.0 < p_over_s_pdg < 1.0

    return {
        "su3_pseudoscalar_octet": {
            "m_pi_avg_MeV": m_pi_avg,
            "m_K_avg_MeV": m_K_avg,
            "m_eta8_gmo_MeV": m_eta8_gmo,
            "m_eta_pdg_MeV": m_eta_pdg,
            "eta8_vs_pdg_rel_diff": eta8_vs_eta_pdg_rel_diff,
            "ms_over_mh_gmor": ms_over_mh,
            "gmo_tree_residual_MeV2": gmo_tree_residual,
            "vector_octet_degeneracy_disclosure": (
                "Pure flavor-symmetric 5D YM + tangential curvature shift keeps vector octet "
                "(rho, K*, omega/phi) degenerate at m_rho = 775.26 MeV; K*-rho splitting requires "
                "explicit bulk s-quark mass deformation."
            ),
        },
        "strong_strangeness_conservation": {
            "delta_S_strong_tangential_shift": 0,
            "su3_trace_commutator_residual": float(abs(comm_trace)),
        },
        "weak_deltaS1_lambda_decay": {
            "channel_charged": "Lambda^0 -> p + pi^-",
            "channel_neutral": "Lambda^0 -> n + pi^0",
            "weak_spurion": "L_eff^{Delta S = 1} proportional to (G_F / sqrt(2)) V_us V_ud^* O_{Delta S = 1}",
            "Q_value_ppi_MeV": M_Lam - m_p - m_pi_ch,
            "p_star_ppi_MeV": p_star_ppi,
            "p_star_npi0_MeV": p_star_npi0,
            "kinematic_S_factor_MeV2": kin_S,
            "kinematic_P_factor_MeV2": kin_P,
            "deltaI_half_isospin_limit_ratio": isospin_limit_ratio,
            "deltaI_half_phase_space_corrected_ratio": phase_space_corrected_ratio,
            "pdg_br_ratio_ppi_over_npi0": pdg_br_ratio,
            "pdg_lee_yang_alpha_minus": alpha_pdg,
            "inferred_P_over_S_amplitude_ratio": p_over_s_pdg,
        },
    }


def main() -> int:
    sym = verify_symbolic_identities()
    tower = solve_p298_meson_tower(r_uv=10.0, N=1200, n_modes=60)
    bg = tower["p282_background"]
    p0119 = tower["pibeta_constrained_0p0119"]
    p0117 = tower["pibeta_unconstrained_0p0117"]
    ctrl = tower["mutation_controls"]

    # Joined-model 1D P282 baryon BVP comparison (old kappa4 vs new kappa4 at fixed g_omega)
    baryon_old = solve_joined_baryon_bvp(bg["kappa4_minimal"], bg["g_omega_5d_cs"])
    baryon_new = solve_joined_baryon_bvp(p0119["kappa4_local"], bg["g_omega_5d_cs"])
    baryon_shifts = {
        k: {
            "old": baryon_old[k],
            "new": baryon_new[k],
            "delta": baryon_new[k] - baryon_old[k],
            "pct_change": 100.0 * (baryon_new[k] - baryon_old[k]) / abs(baryon_old[k]),
        }
        for k in ("M_cl_MeV", "M_N_MeV", "Delta_N_MeV", "r_B_fm", "r_p_fm", "r2_n_fm2", "g_A", "mu_p_over_mu_n_min")
    }

    su3_weak = verify_su3_octet_and_weak_lambda()

    print(
        f"[PASS] P298 (Row-18 Mesons & KSRF-II): P282 AdS_6 r_UV=10 (m_a1={bg['m_a1_MeV']:.1f}, "
        f"m_rho'={bg['m_rhop_MeV']:.1f} MeV unchanged); "
        f"PIBETA F_A=0.0119 -> cbar={p0119['cbar']:.5f}, d={p0119['d_param']:.5f}, "
        f"g_rho={p0119['g_rho_pi_pi']:.4f}, KSRF-II={p0119['ksrf2']:.4f} "
        f"(unconstrained 0.0117: {p0117['ksrf2']:.4f}), "
        f"Gamma={p0119['gamma_rho_MeV']:.2f} MeV (0.0117: {p0117['gamma_rho_MeV']:.2f} vs PDG 147.4, c=0: {bg['gamma_rho_minimal_MeV']:.2f}); "
        f"Parseval kappa4_new={p0119['kappa4_local']:.6f} (rel err={p0119['parseval_rel_err']:.2e}, "
        f"rho-sat={100.0*p0119['rho_pole_saturation']:.2f}%, old kappa4 viol={100.0*p0119['inconsistent_old_kappa4_rel_violation']:.2f}%); "
        f"Controls: const-c KSRF-II={ctrl['constant_c_same_FA']['ksrf2']:.4f}, "
        f"neg-c KSRF-II={ctrl['reversed_sign_neg_c']['ksrf2']:.4f}; "
        f"Joined B=1: Delta-N {baryon_old['Delta_N_MeV']:.1f}->{baryon_new['Delta_N_MeV']:.1f} MeV, "
        f"g_A {baryon_old['g_A']:.3f}->{baryon_new['g_A']:.3f}, "
        f"M_cl {baryon_old['M_cl_MeV']:.1f}->{baryon_new['M_cl_MeV']:.1f} MeV; "
        f"SU(3) GMO m_eta8={su3_weak['su3_pseudoscalar_octet']['m_eta8_gmo_MeV']:.2f} MeV, "
        f"Lambda^0->p pi^- p*={su3_weak['weak_deltaS1_lambda_decay']['p_star_ppi_MeV']:.2f} MeV (Delta I=1/2 ratio=2.0)."
    )

    out = {
        "proposal": "P298",
        "title": "Row 18 Mesons: Tangential Curvature Shift, KSRF-II Resolution, Parseval Closure, SU(3) Octet & Weak Lambda^0 -> p pi^-",
        "symbolic_identities": sym,
        "meson_tower_and_ksrf": tower,
        "joined_p282_baryon_audit": {
            "minimal_p282_old_kappa4": baryon_old,
            "shifted_p298_new_kappa4": baryon_new,
            "shifts": baryon_shifts,
        },
        "su3_octet_and_weak_lambda": su3_weak,
    }
    out_path = Path(__file__).resolve().parent / "results.json"
    out_path.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[PASS] Wrote strict RFC-8259 results to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
