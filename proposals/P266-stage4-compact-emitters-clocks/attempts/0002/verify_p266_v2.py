#!/usr/bin/env python3
"""
P266 Attempt 0002 — Corrected Stage-4 Compact Emitters, Local Clocks & Nonlinear PPN Backreaction.

Append-only repair addressing all five technical corrections from Marvin's peer review (entry_329):
  1. Conserved static spherical stress tensor in Fourier space is transverse:
       T_ij(k) = (3/2) p(k) (delta_ij - k_i k_j / k^2), where p = T_ii / 3.
     Dropping pure-gauge longitudinal k_i k_j terms leaves (3/2) p, NOT p!
     Therefore:
       - Einstein spatial potential: nabla^2 Psi_E = 4 pi G_inf rho  (pressure cancels identically!)
       - Massive FP spatial potential: (nabla^2 - m_FP^2) Psi_FP = 4 pi G_inf chi ((2/3) rho + p)
         = (1/2) * [source of Phi_FP] IDENTICALLY!
       - Hence Psi_FP(r) = (1/2) Phi_FP(r) everywhere outside/inside, and normalized exterior
         Yukawa form factors satisfy F_Psi(m_FP) == F_Phi(m_FP) EXACTLY (pressure enters the
         COMMON extended Yukawa factor, zero splitting!).
  2. Exact global max over x = m_FP * b for the LOS light-deflection proxy:
       max_x [ 2 * ((4/3)(1+x)e^{-x} - x K_1(x)) ] occurs near x ~ 1.48 (~0.808),
       stricter than naive short-range 2/3; explicitly distinguished from actual Cassini
       Shapiro time-delay + dynamically calibrated planetary-mass observable.
  3. Corrected exterior weak-field scale window: r >> max(R_*, r_S, r_V, Lambda_cut^{-1})
     (removing the spurious Lambda_cut^{-1} << r_S restriction that excluded elementary solitons).
  4. Fixed-J clock explicitly scoped as spherical-restricted radial Routhian (missing spatial
     toroidal vector current omega_i enters rotational inertia at O(Omega^2) in energy).
  5. Visible oscillating EM dipole explicitly scoped as a prescribed leading EM channel
     (massless quadrupole gravitational radiation is also kinematically open at 2 omega > 0).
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
# PART 1: EXACT SYMBOLIC STAGE-4 ANALYTIC CLOSURE (SYMPY, CONSERVED TRANSVERSE T_ij)
# =============================================================================

def run_symbolic_stage4() -> dict:
    print("=" * 78)
    print("PART 1: EXACT SYMBOLIC STAGE-4 ANALYTICS (ATTEMPT 0002 — TRANSVERSE T_ij REPAIR)")
    print("=" * 78)
    out: dict = {}

    # 1.1 Fixed-J SU(2) isorotational kinetic density & virial (spherical-restricted radial Routhian)
    F, th, ph, Om = sp.symbols("F th ph Om", real=True)
    sig1 = sp.Matrix([[0, 1], [1, 0]])
    sig2 = sp.Matrix([[0, -sp.I], [sp.I, 0]])
    sig3 = sp.Matrix([[1, 0], [0, -1]])
    I2 = sp.eye(2)
    nx = sp.sin(th) * sp.cos(ph)
    ny = sp.sin(th) * sp.sin(ph)
    nz = sp.cos(th)
    U0 = sp.cos(F) * I2 + sp.I * sp.sin(F) * (nx * sig1 + ny * sig2 + nz * sig3)
    Udot = sp.I * (Om / 2) * (sig3 * U0 - U0 * sig3)
    kin_dens = sp.simplify(sp.Rational(1, 4) * sp.trace(Udot.H * Udot))
    assert sp.simplify(kin_dens - sp.Rational(1, 2) * Om**2 * sp.sin(F) ** 2 * sp.sin(th) ** 2) == 0
    sph_avg = sp.simplify(sp.integrate(sp.sin(th) ** 3, (th, 0, sp.pi)) / 2)
    assert sph_avg == sp.Rational(2, 3)

    lam, E2, Empi, Egw, Emw, Eint, J, Lam_I = sp.symbols("lam E2 Empi Egw Emw Eint J Lam_I", positive=True)
    R_J_lam = E2 / lam + Empi / lam**3 - Egw * lam - Emw / lam + Eint * lam + (J**2 / (2 * Lam_I)) * lam**3
    vir_spin = sp.simplify(sp.diff(R_J_lam, lam).subs(lam, 1).subs({Eint: 2 * (Egw + Emw), J: Om * Lam_I}))
    assert sp.simplify(vir_spin - (-E2 - 3 * Empi + Egw + 3 * Emw + sp.Rational(3, 2) * Om**2 * Lam_I)) == 0
    out["isorot_kin_dens"] = str(kin_dens)
    out["isorot_sph_avg"] = str(sph_avg)
    out["spinning_virial"] = str(vir_spin)
    print(f"  [1.1] Spherical-restricted fixed-J virial: {vir_spin} = 0")

    # 1.2 CORRECTED conserved transverse spherical spatial stress tensor T_ij(k) = (3/2) p(k) (delta_ij - k_i k_j / k^2)
    kx, ky, kz, rho, p, a, b, chi, Ginf, M, r, mFP = sp.symbols(
        "kx ky kz rho p a b chi Ginf M r mFP", positive=True
    )
    kvec = sp.Matrix([kx, ky, kz])
    k2 = kx**2 + ky**2 + kz**2
    P_trans = sp.eye(3) - (kvec * kvec.T) / k2
    # Verify exact transversality k_i P_ij = 0 and exact trace tr(P_trans) = 2:
    assert (P_trans * kvec).applyfunc(sp.simplify) == sp.zeros(3, 1)
    assert sp.simplify(sp.trace(P_trans)) == 2
    # Thus T_ij(k) = (3/2) p P_trans has exact trace 3 p and satisfies k_i T_ij = 0!
    T_ij = sp.Rational(3, 2) * p * P_trans
    assert sp.simplify(sp.trace(T_ij) - 3 * p) == 0
    # Dropping pure-gauge longitudinal k_i k_j / k^2 piece leaves transverse delta_ij coefficient c_trans = (3/2) p!
    c_trans = sp.Rational(3, 2) * p
    T_trace = -rho + 3 * p

    # Massless Einstein channel: -nabla^2 h_mu_nu = 16 pi Ginf (T_mu_nu - (1/2) eta_mu_nu T), h_00 = -2 Phi, h_ij = -2 Psi delta_ij + gauge
    src_Phi_E = sp.simplify(2 * (rho - sp.Rational(1, 2) * (-1) * T_trace))      # = rho + 3p -> 4pi Ginf (rho + 3p)
    src_Psi_E = sp.simplify(2 * (c_trans - sp.Rational(1, 2) * (+1) * T_trace))  # = rho      -> 4pi Ginf rho (p cancels!)
    # Massive FP channel: (-nabla^2 + mFP^2) h_mu_nu = 16 pi Ginf chi (T_mu_nu - (1/3) eta_mu_nu T) + gauge
    src_Phi_FP = sp.simplify(2 * (rho - sp.Rational(1, 3) * (-1) * T_trace))     # = (4/3) rho + 2 p
    src_Psi_FP = sp.simplify(2 * (c_trans - sp.Rational(1, 3) * (+1) * T_trace)) # = (2/3) rho + p = (1/2) * src_Phi_FP!

    assert sp.simplify(src_Phi_E - (rho + 3 * p)) == 0
    assert sp.simplify(src_Psi_E - rho) == 0
    assert sp.simplify(src_Phi_FP - (sp.Rational(4, 3) * rho + 2 * p)) == 0
    assert sp.simplify(src_Psi_FP - (sp.Rational(2, 3) * rho + p)) == 0
    assert sp.simplify(src_Psi_FP - sp.Rational(1, 2) * src_Phi_FP) == 0

    Phi_pt = -(Ginf * M / r) * (1 + sp.Rational(4, 3) * chi * sp.exp(-mFP * r))
    Psi_pt = -(Ginf * M / r) * (1 + sp.Rational(2, 3) * chi * sp.exp(-mFP * r))
    gamma_slip = sp.simplify(Psi_pt / Phi_pt)
    assert sp.simplify(gamma_slip.subs({r: 0, chi: 1}) - sp.Rational(5, 7)) == 0
    assert sp.limit(gamma_slip.subs(r, 0), chi, sp.oo) == sp.Rational(1, 2)
    assert sp.limit(gamma_slip, r, sp.oo) == 1
    sum_pot = sp.simplify(Phi_pt + Psi_pt)
    assert sp.simplify(sum_pot - (-2 * Ginf * M / r * (1 + chi * sp.exp(-mFP * r)))) == 0

    v_orb2 = sp.simplify(r * sp.diff(Phi_pt, r))
    clock_shift = sp.simplify(Phi_pt - sp.Rational(1, 2) * v_orb2)
    expected_shift = -sp.Rational(3, 2) * (Ginf * M / r) * (1 + sp.Rational(4, 9) * chi * (3 + mFP * r) * sp.exp(-mFP * r))
    assert sp.simplify(clock_shift - expected_shift) == 0

    out["src_Phi_E"] = str(src_Phi_E)
    out["src_Psi_E"] = str(src_Psi_E)
    out["src_Phi_FP"] = str(src_Phi_FP)
    out["src_Psi_FP"] = str(src_Psi_FP)
    out["exact_Psi_FP_over_Phi_FP"] = "1/2"
    out["gamma_slip_r"] = str(gamma_slip)
    out["orbital_clock_shift"] = str(clock_shift)
    print(f"  [1.2] Corrected transverse spherical sources: Phi_E~{src_Phi_E}, Psi_E~{src_Psi_E} (p cancels!),")
    print(f"        Phi_FP~{src_Phi_FP}, Psi_FP~{src_Psi_FP} == (1/2)*Phi_FP IDENTICALLY!")

    # 1.3 Full nonlinear 1PN vacuum Einstein tensor G_mu_nu(g) = 0 to O(mu^2/R^2) -> gamma=1, beta=1 in decoupled GR limit
    R_s, mu_s, bet_s, gam_s, alp2_s = sp.symbols("R_s mu_s bet_s gam_s alp2_s", real=True)
    A_R = 1 - 2 * (mu_s / R_s) + 2 * bet_s * (mu_s / R_s) ** 2
    B_R = 1 + 2 * gam_s * (mu_s / R_s) + alp2_s * (mu_s / R_s) ** 2

    def einstein_tt_RR(A_expr, B_expr):
        a_p = sp.diff(A_expr, R_s) / (2 * A_expr)
        b_p = sp.diff(B_expr, R_s) / (2 * B_expr)
        c_p = b_p + 1 / R_s
        c_pp = sp.diff(c_p, R_s)
        Gtt = (1 / B_expr) * (2 * c_pp + 3 * c_p**2 - 2 * b_p * c_p) - 1 / (B_expr * R_s**2)
        GRR = (1 / B_expr) * (c_p**2 + 2 * a_p * c_p) - 1 / (B_expr * R_s**2)
        return Gtt, GRR

    u_sch = mu_s / (2 * R_s)
    Gtt_sch, GRR_sch = einstein_tt_RR(((1 - u_sch) / (1 + u_sch)) ** 2, (1 + u_sch) ** 4)
    assert sp.simplify(Gtt_sch) == 0 and sp.simplify(GRR_sch) == 0

    Gtt_ppn, GRR_ppn = einstein_tt_RR(A_R, B_R)
    Gtt_ser = sp.series(Gtt_ppn, mu_s, 0, 3).removeO()
    GRR_ser = sp.series(GRR_ppn, mu_s, 0, 3).removeO()
    sol_ppn = sp.solve(
        [
            sp.simplify(sp.expand(GRR_ser).coeff(mu_s, 1)),
            sp.simplify(sp.expand(Gtt_ser).coeff(mu_s, 2)),
            sp.simplify(sp.expand(GRR_ser).coeff(mu_s, 2)),
        ],
        [gam_s, bet_s, alp2_s],
        dict=True,
    )
    assert len(sol_ppn) == 1 and sol_ppn[0][gam_s] == 1 and sol_ppn[0][bet_s] == 1 and sol_ppn[0][alp2_s] == sp.Rational(3, 2)
    out["nonlinear_1PN_GR_solution"] = {str(k): str(v) for k, v in sol_ppn[0].items()}
    print(f"  [1.3] Nonlinear 1PN decoupled-GR vacuum G_mu_nu=0 uniquely fixes: {sol_ppn[0]}")

    # 1.4 Proportional f = c^2 g speed equality vs massive dispersion & disformal mutation
    vF, c0, cs, k_w = sp.symbols("vF c0 cs k_w", positive=True)
    om_FP = sp.sqrt(vF**2 * k_w**2 + mFP**2 * vF**4)
    vg_FP = sp.simplify(sp.diff(om_FP, k_w))
    assert sp.simplify(vg_FP**2 - vF**2 + mFP**2 * vF**4 / (k_w**2 + mFP**2 * vF**2)) == 0
    dc_disformal = sp.simplify(((c0 / cs) * vF - vF) / vF)
    assert sp.simplify(dc_disformal - (c0 / cs - 1)) == 0
    out["c_GW_minus_c_gamma_proportional"] = 0
    out["disformal_speed_split"] = str(dc_disformal)
    print(f"  [1.4] Proportional f=c^2 g: c_GW,0 = c_gamma = v_F (exact); disformal split = {dc_disformal}")
    return out


# =============================================================================
# PART 2.1: SPHERICAL-RESTRICTED FIXED-J ISOSPINNING ROUTE B2 WALL CLOCK
# =============================================================================

def solve_spinning_B2_clock(mV: float, g_w: float, m_pi: float, Omega: float, R_max: float = 16.0, tol: float = 1e-8) -> dict:
    assert 0.0 <= Omega < m_pi
    c_coup = g_w / (2.0 * math.pi**2)
    k_eff = math.sqrt(m_pi**2 - (2.0 / 3.0) * (Omega**2))
    r_min = 1e-3
    r_mesh = np.unique(np.concatenate([np.geomspace(r_min, 2.0, 150), np.linspace(2.0, R_max, 150)]))

    def ode(r, y):
        F, Fp, w, wp = y
        sF = np.sin(F)
        s2F = np.sin(2.0 * F)
        Fpp = -2.0 * Fp / r + s2F / (r**2) + (m_pi**2) * sF - (1.0 / 3.0) * (Omega**2) * s2F + c_coup * wp * (sF**2) / (r**2)
        wpp = -2.0 * wp / r + (mV**2) * w + c_coup * Fp * (sF**2) / (r**2)
        return np.vstack([Fp, Fpp, wp, wpp])

    def bc(ya, yb):
        Fa, Fpa, wa, wpa = ya
        Fb, Fpb, wb, wpb = yb
        bc_F0 = (Fa - math.pi) - Fpa * r_min
        bc_w0 = wpa - (1.0 / 3.0) * (mV**2 * wa + c_coup * (Fpa**3)) * r_min
        kr = k_eff * R_max
        slope_F = (kr**2 + 2.0 * kr + 2.0) / (R_max * (1.0 + kr))
        return np.array([bc_F0, bc_w0, Fpb + slope_F * Fb, wpb + (mV + 1.0 / R_max) * wb])

    F0 = 2.0 * np.arctan((0.8 / r_mesh) ** 2) * np.exp(-0.4 * k_eff * r_mesh)
    w0 = 0.8 * np.exp(-0.5 * mV * r_mesh) / (1.0 + r_mesh**2)
    sol = spi.solve_bvp(ode, bc, r_mesh, np.vstack([F0, np.gradient(F0, r_mesh), w0, np.gradient(w0, r_mesh)]), tol=tol, bc_tol=1e-10, max_nodes=25000)
    if not sol.success:
        raise RuntimeError(f"Spinning B2 clock failed at Omega={Omega}: {sol.message}")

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

    E2 = math.fsum(vol_w * e2_d)
    E_mpi = math.fsum(vol_w * empi_d)
    E_gw = math.fsum(vol_w * egw_d)
    E_mw = math.fsum(vol_w * emw_d)
    E_int = math.fsum(vol_w * g_w * w * b0_d)
    B_num = math.fsum(vol_w * b0_d)
    Lambda_I = math.fsum(vol_w * (2.0 / 3.0) * (sF**2))
    J = Omega * Lambda_I
    E_rot = 0.5 * (Omega**2) * Lambda_I
    E_tot = E2 + E_mpi + E_gw + E_mw + E_rot
    r_rms = math.sqrt(math.fsum(vol_w * (r_q**2) * b0_d) / B_num)
    return {
        "Omega": Omega,
        "B_num": B_num,
        "B_err": abs(B_num - 1.0),
        "Lambda_I": Lambda_I,
        "J": J,
        "E_tot": E_tot,
        "r_rms": r_rms,
        "virial_rel": abs((E2 + 3.0 * E_mpi) - (E_gw + 3.0 * E_mw + 3.0 * E_rot)) / E2,
        "gauss_rel": abs(E_int - 2.0 * (E_gw + E_mw)) / E_int,
        "sol": sol,
    }


# =============================================================================
# PART 2.2: CORRECTED EXTENDED-SOLITON BIMETRIC POTENTIALS (TRANSVERSE T_ij)
# =============================================================================

def solve_bimetric_potentials_corrected(sol_static, mV: float, m_pi: float, mFP: float, chi: float, R_max: float = 55.0) -> dict:
    """
    Corrected exact radial Green's functions with conserved transverse spherical T_ij:
      nabla^2 Phi_E = 4 pi (rho + 3 p)
      nabla^2 Psi_E = 4 pi rho                 [exact pressure cancellation!]
      (nabla^2 - mFP^2) Phi_FP = 4 pi chi ((4/3) rho + 2 p)
      (nabla^2 - mFP^2) Psi_FP = 4 pi chi ((2/3) rho + p) = (1/2) * src_Phi_FP!
    Hence Psi_FP(r) == (1/2) Phi_FP(r) identically, and normalized exterior Yukawa form
    factors satisfy F_Psi == F_Phi identically (pressure shifts the COMMON factor)!
    """
    R_sol = float(sol_static.x[-1])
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
    p = (-e2 - 3.0 * empi + egw + 3.0 * emw) / 3.0

    vol_w = 4.0 * math.pi * (r_s**2) * w_s
    M_tot = math.fsum(vol_w * rho)
    von_laue_rel = abs(math.fsum(vol_w * p)) / M_tot

    s_Phi_E = rho + 3.0 * p
    s_Psi_E = rho
    s_Phi_FP = chi * ((4.0 / 3.0) * rho + 2.0 * p)
    s_Psi_FP = chi * ((2.0 / 3.0) * rho + p)

    def eval_coulomb(r_eval: float, src: np.ndarray) -> float:
        m_in = r_s <= r_eval
        return -(
            math.fsum(4.0 * math.pi * (r_s[m_in] ** 2) * src[m_in] * w_s[m_in]) / r_eval
            + math.fsum(4.0 * math.pi * r_s[~m_in] * src[~m_in] * w_s[~m_in])
        )

    def eval_yukawa(r_eval: float, src: np.ndarray) -> float:
        kern = np.exp(-mFP * np.abs(r_eval - r_s)) - np.exp(-mFP * (r_eval + r_s))
        return -(2.0 * math.pi / (mFP * r_eval)) * math.fsum(r_s * kern * src * w_s)

    # Exact common exterior Yukawa form factor (comparing full conserved stress vs rho-only without pressure!)
    mask_core = r_s < 12.0
    sr = np.sinh(mFP * r_s[mask_core]) / (mFP * r_s[mask_core])
    Q_Phi_FP = math.fsum(4.0 * math.pi * (r_s[mask_core] ** 2) * sr * s_Phi_FP[mask_core] * w_s[mask_core])
    Q_Psi_FP = math.fsum(4.0 * math.pi * (r_s[mask_core] ** 2) * sr * s_Psi_FP[mask_core] * w_s[mask_core])
    Q_rho_only = math.fsum(4.0 * math.pi * (r_s[mask_core] ** 2) * sr * (chi * (4.0 / 3.0) * rho[mask_core]) * w_s[mask_core])
    ff_Phi = Q_Phi_FP / (chi * (4.0 / 3.0) * M_tot)
    ff_Psi = Q_Psi_FP / (chi * (2.0 / 3.0) * M_tot)
    ff_rho_only = Q_rho_only / (chi * (4.0 / 3.0) * M_tot)
    ff_split_err = abs(ff_Phi - ff_Psi)

    profile = []
    for rv in [2.0, 4.0, 8.0, 15.0, 25.0, 40.0, R_max]:
        pe = eval_coulomb(rv, s_Phi_E)
        se = eval_coulomb(rv, s_Psi_E)
        pfp = eval_yukawa(rv, s_Phi_FP)
        sfp = eval_yukawa(rv, s_Psi_FP)
        assert abs(sfp - 0.5 * pfp) / max(1e-30, abs(pfp)) < 1e-14
        phi_tot = pe + pfp
        psi_tot = se + sfp
        gam_num = psi_tot / phi_tot
        phi_pt = -(M_tot / rv) * (1.0 + (4.0 / 3.0) * chi * math.exp(-mFP * rv))
        psi_pt = -(M_tot / rv) * (1.0 + (2.0 / 3.0) * chi * math.exp(-mFP * rv))
        profile.append({
            "r": rv,
            "r_Phi_E_over_M": -rv * pe / M_tot,
            "r_Psi_E_over_M": -rv * se / M_tot,
            "gamma_slip_num": gam_num,
            "gamma_slip_pt": psi_pt / phi_pt,
            "Phi_rel_diff_vs_pt": abs(phi_tot - phi_pt) / abs(phi_pt),
            "Psi_FP_over_Phi_FP": sfp / pfp if abs(pfp) > 0 else 0.5,
        })

    return {
        "mFP": mFP,
        "chi": chi,
        "M_tot": M_tot,
        "von_laue_rel": von_laue_rel,
        "form_factor_common_Phi": ff_Phi,
        "form_factor_common_Psi": ff_Psi,
        "form_factor_exact_equality_err": ff_split_err,
        "form_factor_rho_only": ff_rho_only,
        "common_pressure_D_term_shift": ff_Phi - ff_rho_only,
        "profile": profile,
    }


def main() -> None:
    t0 = time.perf_counter()
    results: dict = {}

    results["part1_symbolic"] = run_symbolic_stage4()

    print("\n" + "=" * 78)
    print("PART 2.1: SPHERICAL-RESTRICTED FIXED-J ISOSPINNING B2 CLOCK")
    print("=" * 78)
    mV, g_w, m_pi = math.sqrt(3.0), 15.0, 1.0
    clock_family = []
    static_sol = None
    for om in [0.0, 0.20, 0.40, 0.55, 0.70, 0.75]:
        ck = solve_spinning_B2_clock(mV, g_w, m_pi, om)
        sol_tmp = ck.pop("sol")
        if om == 0.0:
            static_sol = sol_tmp
        clock_family.append(ck)
        print(f"  [Om={om:.2f}] B_err={ck['B_err']:.2e}, Lambda={ck['Lambda_I']:.6f}, J={ck['J']:.6f}, E={ck['E_tot']:.6f}, virial={ck['virial_rel']:.2e}")
        assert ck["B_err"] < 1e-7 and ck["virial_rel"] < 1e-6 and ck["gauss_rel"] < 1e-6
    ck_m = solve_spinning_B2_clock(mV, g_w, m_pi, 0.39, tol=1e-9); ck_m.pop("sol")
    ck_p = solve_spinning_B2_clock(mV, g_w, m_pi, 0.41, tol=1e-9); ck_p.pop("sol")
    dE_dJ = (ck_p["E_tot"] - ck_m["E_tot"]) / (ck_p["J"] - ck_m["J"])
    leg_err = abs(dE_dJ - 0.40) / 0.40
    assert leg_err < 1e-4
    print(f"  [Legendre Om=0.40] dE/dJ={dE_dJ:.8f} (rel err={leg_err:.2e}); Lambda(0.75)/Lambda(0)={clock_family[-1]['Lambda_I']/clock_family[0]['Lambda_I']:.5f}")
    results["part2_1_fixed_J_clock"] = {
        "family": clock_family,
        "legendre_dE_dJ_at_040": dE_dJ,
        "legendre_rel_err": leg_err,
        "scope_note": "Spherical-restricted radial Routhian; omits spatial toroidal omega_i inertia contribution at O(Omega^2) in energy.",
    }

    print("\n" + "=" * 78)
    print("PART 2.2: CORRECTED EXTENDED-SOLITON BIMETRIC POTENTIALS (F_Psi == F_Phi EXACT!)")
    print("=" * 78)
    pot_compact = solve_bimetric_potentials_corrected(static_sol, mV, m_pi, mFP=0.2, chi=1.0, R_max=55.0)
    print(f"  [m_FP=0.2, chi=1] F_Phi={pot_compact['form_factor_common_Phi']:.8f}, F_Psi={pot_compact['form_factor_common_Psi']:.8f} "
          f"(|F_Phi-F_Psi|={pot_compact['form_factor_exact_equality_err']:.2e}), D-term common shift={pot_compact['common_pressure_D_term_shift']:+.5e}")
    assert pot_compact["form_factor_exact_equality_err"] < 1e-14
    assert abs(pot_compact["profile"][-1]["r_Phi_E_over_M"] - 1.0) < 1e-6
    assert abs(pot_compact["profile"][-1]["r_Psi_E_over_M"] - 1.0) < 1e-6
    assert abs(pot_compact["profile"][-1]["gamma_slip_num"] - 1.0) < 2.3e-5

    pot_ext = solve_bimetric_potentials_corrected(static_sol, mV, m_pi, mFP=1.5, chi=1.0, R_max=20.0)
    print(f"  [m_FP=1.5, chi=1] F_Phi={pot_ext['form_factor_common_Phi']:.8f}, F_Psi={pot_ext['form_factor_common_Psi']:.8f} "
          f"(|F_Phi-F_Psi|={pot_ext['form_factor_exact_equality_err']:.2e}), F_rho_only={pot_ext['form_factor_rho_only']:.8f}, "
          f"common pressure shift={pot_ext['common_pressure_D_term_shift']:+.5e}")
    assert pot_ext["form_factor_exact_equality_err"] < 1e-14
    assert abs(pot_ext["form_factor_common_Phi"] - 1.0) > 0.15
    assert abs(pot_ext["common_pressure_D_term_shift"]) > 1e-3

    results["part2_2_bimetric_potentials"] = {"compact_mFP_02": pot_compact, "extended_mFP_15": pot_ext}

    print("\n" + "=" * 78)
    print("PART 2.3: EXACT GLOBAL MAX OF LOS DEFLECTION PROXY & STAGE-5 BUDGET")
    print("=" * 78)
    # Leading small-chi expansion of |1 - gamma_def_LOS(x)| / chi:
    #   gamma_def_LOS(x) = 2 (1 + chi x K_1(x)) / (1 + (4/3) chi (1+x) e^{-x}) - 1
    #                    = 1 - 2 chi [ (4/3)(1+x) e^{-x} - x K_1(x) ] + O(chi^2)
    x_dense = np.linspace(1e-4, 25.0, 25000)
    coeff_x = 2.0 * ((4.0 / 3.0) * (1.0 + x_dense) * np.exp(-x_dense) - x_dense * sps.kn(1, x_dense))
    idx_max = int(np.argmax(np.abs(coeff_x)))
    x_peak = float(x_dense[idx_max])
    c_peak = float(abs(coeff_x[idx_max]))
    c_at_1 = float(2.0 * ((4.0 / 3.0) * 2.0 * math.exp(-1.0) - sps.kn(1, 1.0)))
    chi_max_all_x_los = 2.3e-5 / c_peak
    print(f"  [LOS proxy slope |1 - gamma_LOS|/chi] x->0: 0.6667; x=1: {c_at_1:.6f}; GLOBAL MAX at x={x_peak:.4f}: {c_peak:.6f}")
    print(f"  [Global all-x bound on LOS proxy < 2.3e-5] chi < {chi_max_all_x_los:.3e} (stricter than naive 3.45e-5!)")
    assert abs(c_at_1 - 0.7582) < 1e-3
    assert c_peak > c_at_1 > 2.0 / 3.0
    assert chi_max_all_x_los < 3.0e-5

    los_table = []
    for x_mb in [0.05, 0.5, 1.0, x_peak, 5.0, 12.0, 15.0]:
        k1_f = float(x_mb * sps.kn(1, x_mb))
        g_dyn = 1.0 + (4.0 / 3.0) * (1.0 + x_mb) * math.exp(-x_mb)
        g_slip = (1.0 + (2.0 / 3.0) * math.exp(-x_mb)) / (1.0 + (4.0 / 3.0) * math.exp(-x_mb))
        g_los = 2.0 * (1.0 + k1_f) / g_dyn - 1.0
        los_table.append({"mFP_b": x_mb, "gamma_slip": g_slip, "gamma_def_LOS": g_los})
    assert abs(los_table[-2]["gamma_slip"] - 1.0) < 2.3e-5 and abs(los_table[-2]["gamma_def_LOS"] - 1.0) > 2.3e-5
    assert abs(los_table[-1]["gamma_def_LOS"] - 1.0) < 2.3e-5

    e4_em, d0_em, w_em, E_exc = 0.1, 0.5, 0.15, 0.05
    P_larmor = (e4_em**2) * (d0_em**2) * (w_em**4) / (12.0 * math.pi)
    tau_rad = E_exc / P_larmor
    results["part2_3_tolerance_budget"] = {
        "los_proxy_slope_at_x1": c_at_1,
        "los_proxy_global_max_x": x_peak,
        "los_proxy_global_max_slope": c_peak,
        "chi_bound_all_x_los_proxy": chi_max_all_x_los,
        "chi_bound_naive_slip": 1.5 * 2.3e-5,
        "cassini_caveat": "Actual Cassini constraint uses Shapiro time delay with dynamically calibrated planetary masses, not this single-impact-parameter deflection proxy.",
        "exterior_weak_field_window": "r >> max(R_*, r_S, r_V, Lambda_cut^{-1})",
        "los_table_chi1": los_table,
        "visible_em_dipole_witness": {
            "e4": e4_em, "d0": d0_em, "omega": w_em, "P_larmor": P_larmor,
            "tau_rad": tau_rad, "Q_factor": w_em * tau_rad,
            "scope_note": "Prescribed leading EM dipole channel; massless quadrupole GW radiation is also kinematically open at 2*omega > 0.",
        },
    }

    elapsed = time.perf_counter() - t0
    results["elapsed_seconds"] = elapsed
    results["status"] = "PASS"
    out_path = Path(__file__).resolve().parent / "results.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nALL P266 ATTEMPT 0002 CHECKS PASSED in {elapsed:.3f} s -> {out_path}")


if __name__ == "__main__":
    main()
