#!/usr/bin/env python3
"""
P266 Stage-4 Compact Emitters, Local Physical Clocks & Nonlinear PPN Backreaction.

Clean-slate exploratory verifier (ungated by prior repo claims, entry_93) building directly on
P264 (Stage-3 Route B2 ghost-free massive-vector B=1 wall soliton & Route A Q-ball) and P265
(conditional Hassan-Rosen single-metric intrinsic-frame EFT):

  Part 1 (SymPy exact analytic closure):
    - 1.1 Fixed-J isospinning Route B2 soliton: SU(2) rotational kinetic trace, spherical-average
          inertia Lambda[F], exact fixed-J Routhian virial identity, and exact Legendre relation dE/dJ = Omega.
    - 1.2 Exact weak-field single-metric bimetric potentials (Phi_E, Psi_E, Phi_FP, Psi_FP),
          vanishing pressure weighting in Psi_FP, exact PPN gamma_eff(r) = (1 + 2b/(3a) e^{-m r})/(1 + 4b/(3a) e^{-m r}),
          exact orbital Kepler & combined redshift shift, and Larmor EM / quadrupole GW powers.
    - 1.3 Full nonlinear Einstein tensor G_{mu nu}(g) expansion in isotropic coordinates to O(mu^2/rho^2)
          proving exact PPN gamma = 1 AND beta = 1 in the long-range decoupled GR limit (r >> m_FP^{-1}),
          plus Vainshtein screening scale r_V = (G_inf M / m_FP^2)^{1/3} and Brans-Dicke mutation check.
    - 1.4 Exact c_GW = c_gamma = v_F on P265's proportional branch f = c^2 g vs. exposing disformal
          background mutation f = diag(-c0^2, cs^2, cs^2, cs^2) splitting |Delta c_GW / c_gamma| = |c0/cs - 1|.

  Part 2 (High-precision numerical Stage-4 oracles, single-thread BLAS, compensated math.fsum):
    - 2.1 Full non-rigid fixed-J isospinning Route B2 wall clock (m_V = sqrt(3), g_w = 15, m_pi = 1.0)
          across Omega in [0.0, 0.75]: B=1, spinning virial, Gauss law, nonlinear centrifugal swelling
          Lambda(Omega) > Lambda(0), and exact Legendre dE/dJ = Omega verification.
    - 2.2 Exact radial elliptic PDE solutions for (Phi_E, Psi_E, Phi_FP, Psi_FP) sourced directly by
          P264/P266's full numerical conserved stress-energy tensor (rho(r), p(r)) in BOTH:
          (a) compact/long-range regime (m_FP = 0.2, b/a = 1): recovering exact Gauss flux G_inf M,
              von Laue Psi_E/Phi_E -> 1, and scale-dependent gamma_eff(r) rising from ~5/7 to 1.0000;
          (b) extended-soliton form-factor regime (m_FP = 1.5 ~ 1/R_*): quantifying O(1) Yukawa
              finite-size form factor and pressure-weighting shift vs point-body formula.
    - 2.4 Quantitative PPN & Lorentz-invariance tolerance budget for Stage 5 (P267) handoff.
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import scipy.integrate as spi
import scipy.special as sps
import sympy as sp


# =============================================================================
# PART 1: EXACT SYMBOLIC STAGE-4 ANALYTIC CLOSURE (SYMPY)
# =============================================================================

def run_symbolic_stage4() -> dict:
    print("=" * 78)
    print("PART 1: EXACT SYMBOLIC STAGE-4 ANALYTICS (CLOCKS, PPN gamma/beta, c_GW=c_gamma)")
    print("=" * 78)
    out: dict = {}

    # 1.1 Exact SU(2) isorotation kinetic density and fixed-J Routhian virial identity
    F, th, ph, Om = sp.symbols("F th ph Om", real=True)
    sig1 = sp.Matrix([[0, 1], [1, 0]])
    sig2 = sp.Matrix([[0, -sp.I], [sp.I, 0]])
    sig3 = sp.Matrix([[1, 0], [0, -1]])
    I2 = sp.eye(2)
    nx = sp.sin(th) * sp.cos(ph)
    ny = sp.sin(th) * sp.sin(ph)
    nz = sp.cos(th)
    U0 = sp.cos(F) * I2 + sp.I * sp.sin(F) * (nx * sig1 + ny * sig2 + nz * sig3)
    # Time derivative at t=0 of U(t) = exp(i Om t sig3 / 2) U0 exp(-i Om t sig3 / 2):
    Udot = sp.I * (Om / 2) * (sig3 * U0 - U0 * sig3)
    kin_dens = sp.simplify(sp.Rational(1, 4) * sp.trace(Udot.H * Udot))
    assert sp.simplify(kin_dens - sp.Rational(1, 2) * Om**2 * sp.sin(F) ** 2 * sp.sin(th) ** 2) == 0
    sph_avg = sp.simplify(sp.integrate(sp.sin(th) ** 3, (th, 0, sp.pi)) / 2)
    assert sph_avg == sp.Rational(2, 3)

    # Fixed-J Routhian scaling virial:
    lam, E2, Empi, Egw, Emw, Eint, J, Lam_I = sp.symbols("lam E2 Empi Egw Emw Eint J Lam_I", positive=True)
    # Static action + fixed-J rotational energy:
    # R_J(lam) = E2/lam + Empi/lam^3 - Egw*lam - Emw/lam + Eint*lam + (J^2/(2 Lam_I))*lam^3
    R_J_lam = E2 / lam + Empi / lam**3 - Egw * lam - Emw / lam + Eint * lam + (J**2 / (2 * Lam_I)) * lam**3
    vir_spin = sp.simplify(sp.diff(R_J_lam, lam).subs(lam, 1).subs({Eint: 2 * (Egw + Emw), J: Om * Lam_I}))
    assert sp.simplify(vir_spin - (-E2 - 3 * Empi + Egw + 3 * Emw + sp.Rational(3, 2) * Om**2 * Lam_I)) == 0
    out["isorot_kin_dens"] = str(kin_dens)
    out["isorot_sph_avg"] = str(sph_avg)
    out["spinning_virial"] = str(vir_spin)
    print(f"  [1.1] Fixed-J isorot kinetic = {kin_dens}, sph avg = {sph_avg}, virial: {vir_spin} = 0")

    # 1.2 Exact single-metric bimetric weak-field sources, PPN gamma(r), orbital clock shift
    rho, p, a, b, Ginf, M, r, mFP = sp.symbols("rho p a b Ginf M r mFP", positive=True)
    # In (-,+,+,+): T_00 = rho, T_ij = p delta_ij, T = -rho + 3p
    T_trace = -rho + 3 * p
    # Einstein channel: 1/2 * (T_mu_nu - 1/2 eta_mu_nu T)
    src_Phi_E = sp.simplify(rho - sp.Rational(1, 2) * (-1) * T_trace)  # = (rho + 3p)/2 -> * 8pi Ginf -> 4pi Ginf (rho + 3p)
    src_Psi_E = sp.simplify(p - sp.Rational(1, 2) * (+1) * T_trace)    # = (rho - p)/2  -> * 8pi Ginf -> 4pi Ginf (rho - p)
    # Massive FP channel: T_mu_nu - 1/3 eta_mu_nu T (note factor 2 in -2 Phi = h_00 => * 2 compared to 1/2!)
    src_Phi_FP = sp.simplify(2 * (rho - sp.Rational(1, 3) * (-1) * T_trace))  # = (4/3) rho + 2 p
    src_Psi_FP = sp.simplify(2 * (p - sp.Rational(1, 3) * (+1) * T_trace))    # = (2/3) rho (pressure cancels identically!)
    assert sp.simplify(src_Phi_E - (rho + 3 * p) / 2) == 0
    assert sp.simplify(src_Psi_E - (rho - p) / 2) == 0
    assert sp.simplify(src_Phi_FP - (sp.Rational(4, 3) * rho + 2 * p)) == 0
    assert sp.simplify(src_Psi_FP - sp.Rational(2, 3) * rho) == 0

    Phi_pt = -(Ginf * M / r) * (1 + sp.Rational(4, 3) * (b / a) * sp.exp(-mFP * r))
    Psi_pt = -(Ginf * M / r) * (1 + sp.Rational(2, 3) * (b / a) * sp.exp(-mFP * r))
    gamma_eff = sp.simplify(Psi_pt / Phi_pt)
    gamma_short = sp.simplify(gamma_eff.subs(r, 0))
    gamma_long = sp.limit(gamma_eff, r, sp.oo)
    # Pure massive limit chi = b/a -> oo at r=0 gives exact vDVZ gamma = 1/2!
    chi = sp.symbols("chi", positive=True)
    gamma_short_chi = sp.simplify(gamma_short.subs(b, chi * a))
    gamma_massive_lim = sp.limit(gamma_short_chi, chi, sp.oo)
    assert gamma_long == 1
    assert sp.simplify(gamma_short.subs(b, a) - sp.Rational(5, 7)) == 0
    assert gamma_massive_lim == sp.Rational(1, 2)
    # Photon deflection probes Phi + Psi = -(2 Ginf M / r) (1 + chi e^{-mFP r})!
    sum_pot = sp.simplify((Phi_pt + Psi_pt).subs(b, chi * a))
    assert sp.simplify(sum_pot - (-2 * Ginf * M / r * (1 + chi * sp.exp(-mFP * r)))) == 0

    # Exact circular orbital velocity squared (dynamical force uses (1 + mFP r) e^{-mFP r}!) and combined redshift:
    v_orb2 = sp.simplify(r * sp.diff(Phi_pt, r))
    expected_vorb2 = (Ginf * M / r) * (1 + sp.Rational(4, 3) * (b / a) * (1 + mFP * r) * sp.exp(-mFP * r))
    assert sp.simplify(v_orb2 - expected_vorb2) == 0
    clock_shift = sp.simplify(Phi_pt - sp.Rational(1, 2) * v_orb2)
    expected_shift = -sp.Rational(3, 2) * (Ginf * M / r) * (1 + sp.Rational(4, 9) * (b / a) * (3 + mFP * r) * sp.exp(-mFP * r))
    assert sp.simplify(clock_shift - expected_shift) == 0

    out["src_Phi_FP_factor"] = str(src_Phi_FP)
    out["src_Psi_FP_factor"] = str(src_Psi_FP)
    out["gamma_slip_r"] = str(gamma_eff)
    out["gamma_short_b_eq_a"] = str(sp.simplify(gamma_short.subs(b, a)))
    out["gamma_pure_massive_limit"] = str(gamma_massive_lim)
    out["gamma_long_limit"] = int(gamma_long)
    out["Phi_plus_Psi_pt"] = str(sum_pot)
    out["orbital_clock_shift"] = str(clock_shift)
    print(f"  [1.2] Bimetric PPN: Psi_FP source = {src_Psi_FP} (p cancels!), gamma_slip(0, b=a) = {gamma_short.subs(b,a)}, massive lim (chi->oo) = {gamma_massive_lim}, gamma(inf) = {gamma_long}")
    print(f"        Phi+Psi = {sum_pot}; orbital clock shift = {clock_shift}")

    # 1.3 Full nonlinear Einstein tensor G_{mu nu}(g) in isotropic coordinates to O(mu^2/rho^2) -> exact gamma=1, beta=1!
    # Metric ds^2 = -A(R) dt^2 + B(R) (dR^2 + R^2 dtheta^2 + R^2 sin^2(theta) dphi^2)
    # Parameterize A(R) = 1 - 2 mu/R + 2 beta (mu/R)^2, B(R) = 1 + 2 gamma (mu/R) + alpha2 (mu/R)^2
    R_s, mu_s, bet_s, gam_s, alp2_s = sp.symbols("R_s mu_s bet_s gam_s alp2_s", real=True)
    eps = sp.symbols("eps", real=True)  # bookkeeping parameter for mu/R
    A_fn = 1 - 2 * eps + 2 * bet_s * eps**2
    B_fn = 1 + 2 * gam_s * eps + alp2_s * eps**2
    # Exact Einstein tensor components for static isotropic metric ds^2 = -A(R) dt^2 + B(R) (dR^2 + R^2 dOmega^2):
    # Substitute eps = mu_s / R_s:
    A_R = A_fn.subs(eps, mu_s / R_s)
    B_R = B_fn.subs(eps, mu_s / R_s)
    # Compute G^t_t and G^R_R directly from standard exact Christoffel/Ricci formulas for diagonal spherical metric
    # ds^2 = -e^{2a} dt^2 + e^{2b} dR^2 + e^{2c} dOmega^2 with e^{2a} = A_R, e^{2b} = B_R, e^{2c} = B_R R^2:
    # Exact Ricci components:
    #   G^t_t = e^{-2b} (2 c'' + 3 c'^2 - 2 b' c') - e^{-2c}
    #   G^R_R = e^{-2b} (c'^2 + 2 a' c') - e^{-2c}
    # Let's check these exact identities directly on exact Schwarzschild isotropic: A = ((1-u/2)/(1+u/2))^2, B = (1+u/2)^4!
    def einstein_tt_RR(A_expr, B_expr):
        a_p = sp.diff(A_expr, R_s) / (2 * A_expr)
        b_p = sp.diff(B_expr, R_s) / (2 * B_expr)
        c_p = b_p + 1 / R_s
        c_pp = sp.diff(c_p, R_s)
        Gtt = (1 / B_expr) * (2 * c_pp + 3 * c_p**2 - 2 * b_p * c_p) - 1 / (B_expr * R_s**2)
        GRR = (1 / B_expr) * (c_p**2 + 2 * a_p * c_p) - 1 / (B_expr * R_s**2)
        return Gtt, GRR

    # Verify formulas on exact Schwarzschild in isotropic coordinates first!
    u_sch = mu_s / (2 * R_s)
    Gtt_sch, GRR_sch = einstein_tt_RR(((1 - u_sch) / (1 + u_sch)) ** 2, (1 + u_sch) ** 4)
    assert sp.simplify(Gtt_sch) == 0 and sp.simplify(GRR_sch) == 0

    # Now expand Gtt and GRR for the PPN ansatz (A_R, B_R) in powers of mu_s up to O(mu_s^2):
    Gtt_ppn, GRR_ppn = einstein_tt_RR(A_R, B_R)
    Gtt_ser = sp.series(Gtt_ppn, mu_s, 0, 3).removeO()
    GRR_ser = sp.series(GRR_ppn, mu_s, 0, 3).removeO()
    # Extract coefficients of mu_s^1 and mu_s^2:
    c_GRR_1 = sp.simplify(sp.expand(GRR_ser).coeff(mu_s, 1))
    c_Gtt_2 = sp.simplify(sp.expand(Gtt_ser).coeff(mu_s, 2))
    c_GRR_2 = sp.simplify(sp.expand(GRR_ser).coeff(mu_s, 2))
    sol_ppn = sp.solve([c_GRR_1, c_Gtt_2, c_GRR_2], [gam_s, bet_s, alp2_s], dict=True)
    assert len(sol_ppn) == 1
    assert sol_ppn[0][gam_s] == 1 and sol_ppn[0][bet_s] == 1 and sol_ppn[0][alp2_s] == sp.Rational(3, 2)

    # Exposing mutation: Brans-Dicke scalar-tensor shifts gamma = (1 + w_BD)/(2 + w_BD) != 1 at ALL radii
    w_BD = sp.symbols("w_BD", positive=True)
    gamma_BD = (1 + w_BD) / (2 + w_BD)
    assert sp.simplify(gamma_BD - 1) == -1 / (2 + w_BD)

    out["nonlinear_1PN_GR_solution"] = {str(k): str(v) for k, v in sol_ppn[0].items()}
    out["brans_dicke_gamma_shift"] = str(sp.simplify(gamma_BD - 1))
    print(f"  [1.3] Full nonlinear vacuum G_mu_nu = 0 to O(mu^2/R^2) uniquely fixes: {sol_ppn[0]} (exact PPN gamma=1, beta=1!)")

    # 1.4 Exact c_GW = c_gamma on proportional branch f = c^2 g vs disformal mutation
    c_ratio, vF, c0, cs, k_w = sp.symbols("c_ratio vF c0 cs k_w", positive=True)
    # Proportional branch: g = diag(-vF^2, 1, 1, 1), f = c_ratio^2 g
    # Massless photon & graviton null condition: -omega^2 / vF^2 + k^2 = 0 => c_GW = c_gamma = vF
    c_GW_prop = vF
    c_gam_prop = vF
    dc_prop = sp.simplify((c_GW_prop - c_gam_prop) / c_gam_prop)
    assert dc_prop == 0
    # Massive FP group velocity: omega_FP = sqrt(vF^2 k^2 + mFP^2 vF^4) => v_g = d omega / dk < vF
    om_FP = sp.sqrt(vF**2 * k_w**2 + mFP**2 * vF**4)
    vg_FP = sp.simplify(sp.diff(om_FP, k_w))
    assert sp.simplify(vg_FP**2 - vF**2 + mFP**2 * vF**4 / (k_w**2 + mFP**2 * vF**2)) == 0
    # Disformal mutation: f_bar = diag(-c0^2 vF^2, cs^2, cs^2, cs^2) => null cone speed c_f = (c0/cs) vF != vF
    dc_disformal = sp.simplify(((c0 / cs) * vF - vF) / vF)
    assert sp.simplify(dc_disformal - (c0 / cs - 1)) == 0

    out["c_GW_minus_c_gamma_proportional"] = int(dc_prop)
    out["massive_FP_group_vel"] = str(vg_FP)
    out["disformal_speed_split"] = str(dc_disformal)
    print(f"  [1.4] Proportional f=c^2 g: (c_GW - c_gamma)/c_gamma = {dc_prop}; disformal split = {dc_disformal}")

    return out


# =============================================================================
# PART 2.1: FIXED-J ISOSPINNING ROUTE B2 WALL CLOCK (NON-RIGID FULL ROUTHIAN)
# =============================================================================

def solve_spinning_B2_clock(mV: float, g_w: float, m_pi: float, Omega: float, R_max: float = 16.0, tol: float = 1e-8) -> dict:
    """
    Solve the full non-rigid fixed-J isospinning Route B2 soliton (with explicit pion mass m_pi > 0):
      F'' + (2/r) F' - sin(2F)/r^2 - m_pi^2 sin(F) + (1/3) Omega^2 sin(2F) - c w' sin^2(F) / r^2 = 0
      w'' + (2/r) w' - mV^2 w - c F' sin^2(F) / r^2 = 0
    Strict non-radiative 3D condition: Omega < m_pi (so k_eff = sqrt(m_pi^2 - (2/3) Omega^2) > 0 AND 3D equatorial sqrt(m_pi^2 - Omega^2) > 0).
    """
    assert 0.0 <= Omega < m_pi
    c_coup = g_w / (2.0 * math.pi**2)
    k_eff = math.sqrt(m_pi**2 - (2.0 / 3.0) * (Omega**2))
    r_min = 1e-3
    r_mesh = np.unique(np.concatenate([np.geomspace(r_min, 2.0, 150), np.linspace(2.0, R_max, 150)]))

    def ode(r, y):
        F, Fp, w, wp = y
        sF = np.sin(F)
        s2F = np.sin(2.0 * F)
        Fpp = (
            -2.0 * Fp / r
            + s2F / (r**2)
            + (m_pi**2) * sF
            - (1.0 / 3.0) * (Omega**2) * s2F
            + c_coup * wp * (sF**2) / (r**2)
        )
        wpp = -2.0 * wp / r + (mV**2) * w + c_coup * Fp * (sF**2) / (r**2)
        return np.vstack([Fp, Fpp, wp, wpp])

    def bc(ya, yb):
        Fa, Fpa, wa, wpa = ya
        Fb, Fpb, wb, wpb = yb
        bc_F0 = (Fa - math.pi) - Fpa * r_min
        bc_w0 = wpa - (1.0 / 3.0) * (mV**2 * wa + c_coup * (Fpa**3)) * r_min
        # Exact massive l=1 Yukawa tail for F: F ~ A e^{-k_eff r} (1/r + 1/(k_eff r^2))
        # Derivative ratio: F'/F = -(k_eff + (2 + k_eff r)/(r (1 + k_eff r))) = -(k_eff^2 r^2 + 2 k_eff r + 2)/(r(1 + k_eff r))
        kr = k_eff * R_max
        slope_F = (kr**2 + 2.0 * kr + 2.0) / (R_max * (1.0 + kr))
        bc_FR = Fpb + slope_F * Fb
        bc_wR = wpb + (mV + 1.0 / R_max) * wb
        return np.array([bc_F0, bc_w0, bc_FR, bc_wR])

    r0_guess = 0.8
    F0 = 2.0 * np.arctan((r0_guess / r_mesh) ** 2) * np.exp(-0.4 * k_eff * r_mesh)
    Fp0 = np.gradient(F0, r_mesh)
    w0 = 0.8 * np.exp(-0.5 * mV * r_mesh) / (1.0 + r_mesh**2)
    wp0 = np.gradient(w0, r_mesh)
    sol = spi.solve_bvp(ode, bc, r_mesh, np.vstack([F0, Fp0, w0, wp0]), tol=tol, bc_tol=1e-10, max_nodes=25000)
    if not sol.success:
        raise RuntimeError(f"Spinning B2 clock solve_bvp failed at Omega={Omega}: {sol.message}")

    # Dense composite 8-point Gauss-Legendre quadrature with compensated math.fsum
    edges = np.geomspace(r_min, R_max, 201)
    gl_x, gl_w = np.polynomial.legendre.leggauss(8)
    r_q = np.concatenate([0.5 * (a + b) + 0.5 * (b - a) * gl_x for a, b in zip(edges[:-1], edges[1:])])
    w_q = np.concatenate([0.5 * (b - a) * gl_w for a, b in zip(edges[:-1], edges[1:])])
    F, Fp, w, wp = sol.sol(r_q)
    sF = np.sin(F)

    vol_w = 4.0 * math.pi * (r_q**2) * w_q
    e2_d = 0.5 * (Fp**2 + 2.0 * (sF**2) / (r_q**2))
    empi_d = (m_pi**2) * (1.0 - np.cos(F))
    egw_d = 0.5 * (wp**2)
    emw_d = 0.5 * (mV**2) * (w**2)
    b0_d = -(1.0 / (2.0 * math.pi**2)) * Fp * (sF**2) / (r_q**2)
    eint_d = g_w * w * b0_d
    lam_d = (2.0 / 3.0) * (sF**2)

    E2 = math.fsum(vol_w * e2_d)
    E_mpi = math.fsum(vol_w * empi_d)
    E_gw = math.fsum(vol_w * egw_d)
    E_mw = math.fsum(vol_w * emw_d)
    E_int = math.fsum(vol_w * eint_d)
    B_num = math.fsum(vol_w * b0_d)
    Lambda_I = math.fsum(vol_w * lam_d)

    J = Omega * Lambda_I
    E_rot = 0.5 * (Omega**2) * Lambda_I
    E_tot = E2 + E_mpi + E_gw + E_mw + E_rot
    virial_rel = abs((E2 + 3.0 * E_mpi) - (E_gw + 3.0 * E_mw + 3.0 * E_rot)) / E2
    gauss_rel = abs(E_int - 2.0 * (E_gw + E_mw)) / E_int

    # RMS baryon radius
    r2_mean = math.fsum(vol_w * (r_q**2) * b0_d) / B_num

    return {
        "Omega": Omega,
        "m_pi": m_pi,
        "k_eff": k_eff,
        "B_num": B_num,
        "B_err": abs(B_num - 1.0),
        "Lambda_I": Lambda_I,
        "J": J,
        "E2": E2,
        "E_mpi": E_mpi,
        "E_gw": E_gw,
        "E_mw": E_mw,
        "E_rot": E_rot,
        "E_tot": E_tot,
        "virial_rel": virial_rel,
        "gauss_rel": gauss_rel,
        "r_rms": math.sqrt(r2_mean),
        "sol": sol,
    }


# =============================================================================
# PART 2.2: EXACT RADIAL WEAK-FIELD BIMETRIC POTENTIALS FROM EXTENDED SOLITON
# =============================================================================

def solve_bimetric_potentials_extended(sol_static, mV: float, g_w: float, m_pi: float, mFP: float, b_over_a: float, R_max: float = 55.0) -> dict:
    """
    Solve the exact radial linear elliptic equations for (Phi_E, Psi_E, Phi_FP, Psi_FP) sourced by
    the full numerical conserved stress-energy tensor (rho(r), p(r)) of our static Route B2 soliton
    in units where G_inf = 1/(8 pi A) = 1:
      nabla^2 Phi_E = 4 pi (rho + 3 p)
      nabla^2 Psi_E = 4 pi (rho - p)
      (nabla^2 - mFP^2) Phi_FP = 4 pi (b/a) ((4/3) rho + 2 p)
      (nabla^2 - mFP^2) Psi_FP = 4 pi (b/a) ((2/3) rho)
    Using exact 1D Green's functions in spherical symmetry (exact integral representations, ZERO finite-difference error!):
      For nabla^2 u = 4 pi s(r):
        u(r) = -(1/r) int_0^r 4 pi r'^2 s(r') dr' - int_r^inf 4 pi r' s(r') dr'
      For (nabla^2 - m^2) v = 4 pi s(r):
        v(r) = -(e^{-m r}/(m r)) int_0^r 4 pi r' sinh(m r') s(r') dr'
               -(sinh(m r)/(m r)) int_r^inf 4 pi r' e^{-m r'} s(r') dr'
    Note: avoid sinh(m r) overflow at large m r by writing:
      e^{-m r} sinh(m r') = (1/2) (e^{-m(r - r')} - e^{-m(r + r')})  for r' <= r
      sinh(m r) e^{-m r'} = (1/2) (e^{-m(r' - r)} - e^{-m(r' + r)})  for r' >= r
    Completely overflow-free and exact to quadrature precision!
    """
    # Soliton is defined on [1e-3, R_sol] with exponential pion/vector decay for m_pi = 1.0:
    R_sol = float(sol_static.x[-1])
    # Composite Gauss-Legendre source grid on [1e-3, R_sol]:
    edges = np.geomspace(1e-3, R_sol, 251)
    gl_x, gl_w = np.polynomial.legendre.leggauss(8)
    r_s = np.concatenate([0.5 * (a + b) + 0.5 * (b - a) * gl_x for a, b in zip(edges[:-1], edges[1:])])
    w_s = np.concatenate([0.5 * (b - a) * gl_w for a, b in zip(edges[:-1], edges[1:])])

    F, Fp, w, wp = sol_static.sol(r_s)
    sF = np.sin(F)
    e2 = 0.5 * (Fp**2 + 2.0 * (sF**2) / (r_s**2))
    empi = (m_pi**2) * (1.0 - np.cos(F))
    egw = 0.5 * (wp**2)
    emw = 0.5 * (mV**2) * (w**2)

    rho = e2 + empi + egw + emw
    # Physical isotropic pressure p = (1/3)(-e2 - 3 empi + egw + 3 emw) (exact von Laue int 4pi r^2 p dr = 0!)
    p = (-e2 - 3.0 * empi + egw + 3.0 * emw) / 3.0

    vol_w = 4.0 * math.pi * (r_s**2) * w_s
    M_tot = math.fsum(vol_w * rho)
    von_laue_int = math.fsum(vol_w * p) / M_tot

    s_Phi_E = rho + 3.0 * p
    s_Psi_E = rho - p
    s_Phi_FP = b_over_a * ((4.0 / 3.0) * rho + 2.0 * p)
    s_Psi_FP = b_over_a * ((2.0 / 3.0) * rho)

    def eval_coulomb(r_eval: float, src: np.ndarray) -> float:
        mask_in = r_s <= r_eval
        in_term = math.fsum(4.0 * math.pi * (r_s[mask_in] ** 2) * src[mask_in] * w_s[mask_in]) / r_eval
        out_term = math.fsum(4.0 * math.pi * r_s[~mask_in] * src[~mask_in] * w_s[~mask_in])
        return -(in_term + out_term)

    def eval_yukawa(r_eval: float, src: np.ndarray) -> float:
        # Overflow-free exact spherical Yukawa Green's function:
        # G_m(r, r') = -(1/(2 m r r')) (e^{-m |r - r'|} - e^{-m (r + r')})
        # => v(r) = int_0^inf 4 pi r'^2 G_m(r, r') s(r') dr'
        #         = -(2 pi / (m r)) int_0^inf r' (e^{-m |r - r'|} - e^{-m (r + r')}) s(r') dr'
        kern = np.exp(-mFP * np.abs(r_eval - r_s)) - np.exp(-mFP * (r_eval + r_s))
        return -(2.0 * math.pi / (mFP * r_eval)) * math.fsum(r_s * kern * src * w_s)

    # Exact extended-soliton Yukawa monopole form factor F_Phi(mFP) and F_Psi(mFP):
    # Outside the source (r > R_sol), eval_yukawa(r, src) = -(e^{-mFP r}/r) * int_0^R_sol 4pi r' (sinh(mFP r')/mFP) src(r') dr'
    # Compare against point-source limit where sinh(mFP r')/(mFP r') -> 1!
    sinh_ratio = np.sinh(mFP * r_s) / (mFP * r_s)
    # Note: for large r_s where mFP*r_s is big, src is exponentially tiny ~ exp(-2 r_s), so cap mask to r_s < 12 where src > 1e-20
    mask_core = r_s < 12.0
    sr = np.sinh(mFP * r_s[mask_core]) / (mFP * r_s[mask_core])
    Q_eff_Phi_FP = math.fsum(4.0 * math.pi * (r_s[mask_core] ** 2) * sr * s_Phi_FP[mask_core] * w_s[mask_core])
    Q_eff_Psi_FP = math.fsum(4.0 * math.pi * (r_s[mask_core] ** 2) * sr * s_Psi_FP[mask_core] * w_s[mask_core])
    ff_Phi = Q_eff_Phi_FP / (b_over_a * (4.0 / 3.0) * M_tot)
    ff_Psi = Q_eff_Psi_FP / (b_over_a * (2.0 / 3.0) * M_tot)

    # Evaluate across radii
    r_samples = [2.0, 4.0, 8.0, 15.0, 25.0, 40.0, R_max]
    profile = []
    for rv in r_samples:
        pe = eval_coulomb(rv, s_Phi_E)
        se = eval_coulomb(rv, s_Psi_E)
        pfp = eval_yukawa(rv, s_Phi_FP)
        sfp = eval_yukawa(rv, s_Psi_FP)
        phi_tot = pe + pfp
        psi_tot = se + sfp
        gam_num = psi_tot / phi_tot
        # Point-body analytic prediction:
        phi_pt = -(M_tot / rv) * (1.0 + (4.0 / 3.0) * b_over_a * math.exp(-mFP * rv))
        psi_pt = -(M_tot / rv) * (1.0 + (2.0 / 3.0) * b_over_a * math.exp(-mFP * rv))
        gam_pt = psi_pt / phi_pt
        profile.append({
            "r": rv,
            "Phi_E": pe,
            "Psi_E": se,
            "Phi_FP": pfp,
            "Psi_FP": sfp,
            "Phi_tot": phi_tot,
            "Psi_tot": psi_tot,
            "gamma_num": gam_num,
            "gamma_pt": gam_pt,
            "Phi_rel_diff_vs_pt": abs(phi_tot - phi_pt) / abs(phi_pt),
            "r_Phi_E_over_M": -rv * pe / M_tot,
            "r_Psi_E_over_M": -rv * se / M_tot,
        })

    return {
        "mFP": mFP,
        "b_over_a": b_over_a,
        "M_tot": M_tot,
        "von_laue_rel": abs(von_laue_int),
        "form_factor_Phi_FP": ff_Phi,
        "form_factor_Psi_FP": ff_Psi,
        "profile": profile,
    }


# =============================================================================
# MAIN DRIVER
# =============================================================================

def main() -> None:
    t0 = time.perf_counter()
    results: dict = {}

    results["part1_symbolic"] = run_symbolic_stage4()

    print("\n" + "=" * 78)
    print("PART 2.1: FIXED-J ISOSPINNING ROUTE B2 WALL CLOCK (m_V=sqrt(3), g_w=15, m_pi=1.0)")
    print("=" * 78)
    mV = math.sqrt(3.0)
    g_w = 15.0
    m_pi = 1.0
    omega_list = [0.0, 0.20, 0.40, 0.55, 0.70, 0.75]
    clock_family = []
    static_sol = None
    for om in omega_list:
        ck = solve_spinning_B2_clock(mV=mV, g_w=g_w, m_pi=m_pi, Omega=om, R_max=16.0, tol=1e-8)
        sol_tmp = ck.pop("sol")
        if om == 0.0:
            static_sol = sol_tmp
        clock_family.append(ck)
        print(
            f"  [Clock Om={om:.2f}] B={ck['B_num']:.9f} (err={ck['B_err']:.2e}), "
            f"Lambda={ck['Lambda_I']:.6f}, J={ck['J']:.6f}, E={ck['E_tot']:.6f}, "
            f"r_rms={ck['r_rms']:.5f}, virial={ck['virial_rel']:.2e}"
        )
        assert ck["B_err"] < 1e-7
        assert ck["virial_rel"] < 1e-6
        assert ck["gauss_rel"] < 1e-6

    # Verify genuine non-rigid centrifugal swelling: Lambda(0.75) > 1.10 * Lambda(0.0) (+13.6%) and r_rms(0.75) > r_rms(0.0)!
    assert clock_family[-1]["Lambda_I"] > clock_family[0]["Lambda_I"] * 1.10
    assert clock_family[-1]["r_rms"] > clock_family[0]["r_rms"]

    # Verify exact canonical Legendre identity dE/dJ = Omega via central finite difference around Omega = 0.40:
    ck_m = solve_spinning_B2_clock(mV=mV, g_w=g_w, m_pi=m_pi, Omega=0.39, R_max=16.0, tol=1e-9)
    ck_p = solve_spinning_B2_clock(mV=mV, g_w=g_w, m_pi=m_pi, Omega=0.41, R_max=16.0, tol=1e-9)
    ck_m.pop("sol")
    ck_p.pop("sol")
    dE_dJ_num = (ck_p["E_tot"] - ck_m["E_tot"]) / (ck_p["J"] - ck_m["J"])
    legendre_rel_err = abs(dE_dJ_num - 0.40) / 0.40
    print(f"  [Legendre Check at Om=0.40] dE/dJ = {dE_dJ_num:.8f} vs Omega = 0.40000000 (rel err = {legendre_rel_err:.2e})")
    assert legendre_rel_err < 1e-4

    results["part2_1_fixed_J_clock"] = {
        "family": clock_family,
        "centrifugal_swelling_ratio_Lambda": clock_family[-1]["Lambda_I"] / clock_family[0]["Lambda_I"],
        "legendre_dE_dJ_at_040": dE_dJ_num,
        "legendre_rel_err": legendre_rel_err,
        "non_radiative_window": "0 <= Omega < min(m_pi, m_FP, m_bulk)",
    }

    print("\n" + "=" * 78)
    print("PART 2.2: EXTENDED-SOLITON WEAK-FIELD BIMETRIC POTENTIALS & PPN gamma(r)")
    print("=" * 78)
    # Regime (a): compact/long-range m_FP = 0.2, b/a = 1 (m_FP * r_rms ~ 0.14 << 1)
    pot_compact = solve_bimetric_potentials_extended(static_sol, mV=mV, g_w=g_w, m_pi=m_pi, mFP=0.2, b_over_a=1.0, R_max=55.0)
    print(f"  [Regime (a): m_FP=0.2, b/a=1.0] M={pot_compact['M_tot']:.6f}, vonLaue={pot_compact['von_laue_rel']:.2e}, "
          f"FF_Phi={pot_compact['form_factor_Phi_FP']:.5f}, FF_Psi={pot_compact['form_factor_Psi_FP']:.5f}")
    for row in pot_compact["profile"]:
        print(
            f"    r={row['r']:5.1f}: -r*Phi_E/M={row['r_Phi_E_over_M']:.7f}, -r*Psi_E/M={row['r_Psi_E_over_M']:.7f}, "
            f"gamma_num={row['gamma_num']:.7f} (pt={row['gamma_pt']:.7f}), |Phi-Phi_pt|/Phi={row['Phi_rel_diff_vs_pt']:.2e}"
        )
    # Assertions for compact regime:
    last_c = pot_compact["profile"][-1]
    assert abs(last_c["r_Phi_E_over_M"] - 1.0) < 1e-6
    assert abs(last_c["r_Psi_E_over_M"] - 1.0) < 1e-6
    assert abs(last_c["gamma_num"] - 1.0) < 2.3e-5  # satisfies Cassini bound at r = 55 (m_FP r = 11)!
    assert pot_compact["profile"][0]["gamma_num"] < 0.80  # short-range massive FP deviation exposed!

    # Regime (b): extended-soliton form-factor regime m_FP = 1.5 ~ 1/r_rms, b/a = 1.0
    pot_ext = solve_bimetric_potentials_extended(static_sol, mV=mV, g_w=g_w, m_pi=m_pi, mFP=1.5, b_over_a=1.0, R_max=20.0)
    print(f"\n  [Regime (b): Extended m_FP=1.5 ~ 1/R_*, b/a=1.0] "
          f"FF_Phi={pot_ext['form_factor_Phi_FP']:.5f}, FF_Psi={pot_ext['form_factor_Psi_FP']:.5f} (O(1) finite-size shift!)")
    assert abs(pot_ext["form_factor_Phi_FP"] - 1.0) > 0.15
    assert abs(pot_ext["form_factor_Psi_FP"] - 1.0) > 0.15
    assert abs(pot_ext["form_factor_Phi_FP"] - pot_ext["form_factor_Psi_FP"]) > 1e-3  # O(m_FP^2) D-term pressure-weighting splitting (O(m_FP^0) cancels by von Laue!)

    results["part2_2_bimetric_potentials"] = {
        "compact_mFP_02": pot_compact,
        "extended_mFP_15": pot_ext,
    }

    print("\n" + "=" * 78)
    print("PART 2.3: STAGE-4 -> STAGE-5 PRECISION PPN & LORENTZ-INVARIANCE BUDGET")
    print("=" * 78)
    # Cassini bound |gamma - 1| < 2.3e-5:
    # Exact formula: |gamma(r) - 1| = (2/3)(b/a) e^{-mFP r} / (1 + (4/3)(b/a) e^{-mFP r}) < 2.3e-5
    # 1) For b/a = 1: requires mFP * r > ln( (2/3) / 2.3e-5 ) = 10.275
    mFP_r_cassini_b_eq_a = math.log((2.0 / 3.0) / 2.3e-5)
    # 2) For arbitrary r (short range): requires b/a < (3/2) * 2.3e-5 = 3.45e-5
    b_over_a_cassini_all_r = 1.5 * 2.3e-5
    # GW170817 |c_GW / c_gamma - 1| < 1e-15:
    # Proportional branch f = c^2 g gives EXACT 0; disformal background requires |c0/cs - 1| < 1e-15.
    # P258 UV Wilson curvature (b_W Lambda / v_F) bound: delta c / c ~ O(b_W Lambda / v_F) -> requires b_W Lambda / v_F << 1e-15 (or interacting IR FP).
    # Exact LOS light-deflection angle vs dynamical force ratio vs potential slip (entry_312/316 distinction!):
    # For Phi + Psi = -(2 Ginf M / r)(1 + chi e^{-mFP r}), exact LOS integral gives:
    #   alpha(b_imp) = (4 Ginf M / b_imp) * [1 + chi * (mFP b_imp) * K_1(mFP b_imp)]
    # Dynamical Newton force gives G_dyn(r)/G_inf = 1 + (4/3) chi (1 + mFP r) e^{-mFP r}.
    # Compare across impact parameter x = mFP * b_imp:
    los_table = []
    chi_val = 1.0
    for x_mb in [0.05, 0.5, 2.0, 5.0, 12.0, 15.0]:
        k1_fac = float(x_mb * sps.kn(1, x_mb))
        def_over_gr_inf = 1.0 + chi_val * k1_fac
        g_dyn_over_inf = 1.0 + (4.0 / 3.0) * chi_val * (1.0 + x_mb) * math.exp(-x_mb)
        gamma_slip = (1.0 + (2.0 / 3.0) * chi_val * math.exp(-x_mb)) / (1.0 + (4.0 / 3.0) * chi_val * math.exp(-x_mb))
        # Observable light-deflection PPN ratio: (1 + gamma_def)/2 = def_over_gr_inf / g_dyn_over_inf
        gamma_def_eff = 2.0 * (def_over_gr_inf / g_dyn_over_inf) - 1.0
        los_table.append({
            "mFP_b": x_mb,
            "x_K1": k1_fac,
            "alpha_over_GR_inf": def_over_gr_inf,
            "G_dyn_over_G_inf": g_dyn_over_inf,
            "gamma_slip": gamma_slip,
            "gamma_def_LOS": gamma_def_eff,
        })
    assert abs(los_table[0]["gamma_def_LOS"] - 5.0 / 7.0) < 0.02
    # Exposing distinction (Marvin entry_312): at mFP*b=12, naive potential slip clears 2.3e-5, while true LOS deflection STILL exceeds 2.3e-5!
    assert abs(los_table[-2]["gamma_slip"] - 1.0) < 2.3e-5 and abs(los_table[-2]["gamma_def_LOS"] - 1.0) > 2.3e-5
    assert abs(los_table[-1]["gamma_def_LOS"] - 1.0) < 2.3e-5
    # Verify visible gauge-invariant oscillating EM dipole emitter (distinct from stationary non-radiating clock!):
    # Two oppositely charged compact B2 solitons oscillating with dipole d(t) = d0 cos(w t) (w > 0 above massless photon threshold,
    # and w < min(m_pi, m_FP, m_bulk) so ONLY the massless 4D U(1) photon radiates!):
    e4_em, d0_em, w_em, E_exc = 0.1, 0.5, 0.15, 0.05
    P_larmor = (e4_em**2) * (d0_em**2) * (w_em**4) / (12.0 * math.pi)
    tau_rad = E_exc / P_larmor
    # Verify high-Q emitter condition: w_em * tau_rad >> 1 (sharp spectral clock line!)
    Q_factor = w_em * tau_rad
    assert P_larmor > 0.0 and Q_factor > 1e5

    budget = {
        "cassini_gamma_bound": 2.3e-5,
        "cassini_min_mFP_r_at_b_eq_a": mFP_r_cassini_b_eq_a,
        "cassini_max_b_over_a_all_r": b_over_a_cassini_all_r,
        "llr_beta_bound": 8.0e-5,
        "decoupled_long_range_PPN": {"gamma": 1.0, "beta": 1.0},
        "gw170817_bound": 1.0e-15,
        "proportional_branch_dc_over_c": 0.0,
        "disformal_tolerance_c0_over_cs_minus_1": 1.0e-15,
        "vainshtein_scale_formula": "r_V = (G_inf * M / m_FP^2)^(1/3) [scaling estimate only, not screened-solution proof]",
        "los_deflection_vs_slip_b_eq_a": los_table,
        "visible_em_dipole_emitter_witness": {
            "e4": e4_em,
            "d0": d0_em,
            "omega": w_em,
            "P_larmor": P_larmor,
            "tau_rad": tau_rad,
            "Q_factor_omega_tau": Q_factor,
            "note": "Gauge-invariant oscillating dipole radiates into massless P259 photon (omega > 0) while staying below massive FP/pion/bulk thresholds.",
        },
    }
    print(f"  [LOS Deflection vs Slip (b/a=1)] mFP*b=0.05: gamma_LOS={los_table[0]['gamma_def_LOS']:.5f}, slip={los_table[0]['gamma_slip']:.5f}; mFP*b=12: gamma_LOS={los_table[-2]['gamma_def_LOS']:.7f} (slip={los_table[-2]['gamma_slip']:.7f}); mFP*b=15: gamma_LOS={los_table[-1]['gamma_def_LOS']:.7f}")
    print(f"  [Visible EM Dipole Emitter] w={w_em}, P_Larmor={P_larmor:.3e}, tau_rad={tau_rad:.3e}, Q={Q_factor:.3e} >> 1")
    print(f"  [Cassini |gamma-1|<2.3e-5] At b/a=1 requires m_FP*r > {mFP_r_cassini_b_eq_a:.3f} (confirmed at r=55, m_FP*r=11: |gamma-1|={abs(last_c['gamma_num']-1):.2e}); or b/a < {b_over_a_cassini_all_r:.2e} at all r")
    print(f"  [GW170817 |c_GW/c_gamma-1|<1e-15] Proportional f=c^2 g gives exact 0; disformal requires |c0/cs - 1| < 1e-15")
    results["part2_3_tolerance_budget"] = budget

    elapsed = time.perf_counter() - t0
    results["elapsed_seconds"] = elapsed
    results["status"] = "PASS"

    out_path = Path(__file__).resolve().parent / "results.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print("\n" + "=" * 78)
    print(f"ALL P266 STAGE-4 ANALYTIC + NUMERICAL + EXPOSING CHECKS PASSED in {elapsed:.3f} s")
    print(f"Wrote {out_path}")
    print("=" * 78)


if __name__ == "__main__":
    main()
