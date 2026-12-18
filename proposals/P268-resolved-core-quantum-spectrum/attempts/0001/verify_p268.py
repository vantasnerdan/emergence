#!/usr/bin/env python3
"""
P268: toroidal inertia, static grand-spin spectrum, and leading rotor radiation.

Preserves the exact convective current, toroidal ODE/backreaction, finite-Omega
virial and Legendre checks, SU(2) M1 matrix element, and Kroll-Wada integral.
The finite-Omega six-ODE family is non-rigid only within its spherical pion /
toroidal-vector ansatz. Part 3 audits the Omega=0 constrained static Hessian in
K=0..3 on three meshes and two boxes, not rotating dynamical normal modes.
Its two independent K=1 radial symmetry profiles each have angular multiplicity
three. Their O(h^2) defects and the continuum box scaling are finite numerical
evidence, not a proof of all-sector stability or absence of shallow bound states.

Part 4 uses leading rigid-rotor quantization at Lambda_full(0), omitting
centrifugal O([J(J+1)]^2) and quantum-loop shifts. The sub-pion-threshold gap,
leading M1 rate and resolution-cut Dalitz rate do not establish a bound clock
or an inclusive lifetime. The mass-quadrupole estimate includes M0^2,
O(Omega^2) deformation, and P267's reduced M_Pl=2e9 f_pi; its transition
coefficient is not calculated. The isoscalar graviton transition vanishes
between different exact isospins at this leading order.
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import cast

# Unconditional pins must precede numpy/scipy imports, including direct replay.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import scipy.integrate as spi
import scipy.linalg as sla
from scipy.optimize import brentq
from scipy.special import spherical_jn
import sympy as sp


# =============================================================================
# PART 1: EXACT SYMPY ANALYTIC CLOSURE (TOROIDAL CURRENT, VIRIAL, SU(2) CG)
# =============================================================================

def run_symbolic_closure() -> dict:
    print("=" * 78)
    print("PART 1: SYMPY ANALYTIC CLOSURE (TOROIDAL VECTOR, VIRIAL, SU(2) M1, DALITZ)")
    print("=" * 78)
    out: dict = {}

    # 1.1 Exact convective baryon current B = (Omega x x) B^0(r) and toroidal curl/norm integrals
    r, th, Om, gw, mV, Fv, Fpv = sp.symbols("r theta Omega g_omega m_V F Fp", real=True, positive=True)
    F = sp.Function("F")(r)
    psi = sp.Function("psi")(r)

    # Orthonormal spherical basis derivatives of U = cos(F) + i sin(F) (n . tau) at phi = 0:
    t1 = sp.Matrix([[0, 1], [1, 0]])
    t2 = sp.Matrix([[0, -sp.I], [sp.I, 0]])
    t3 = sp.Matrix([[1, 0], [0, -1]])
    sF, cF, st, ct = sp.sin(Fv), sp.cos(Fv), sp.sin(th), sp.cos(th)
    n_t = st * t1 + ct * t3
    dn_dth_t = ct * t1 - st * t3
    dn_dph_t = st * t2
    U = cF * sp.eye(2) + sp.I * sF * n_t
    Udag = cF * sp.eye(2) - sp.I * sF * n_t

    Lr = sp.expand(Udag * ((-sF * sp.eye(2) + sp.I * cF * n_t) * Fpv))
    Lth = sp.expand(Udag * (sp.I * sF * dn_dth_t / r))
    Lph = sp.expand(Udag * (sp.I * sF * dn_dph_t / (r * st)))
    Udot = sp.I * sp.Rational(1, 2) * Om * (t3 * U - U * t3)
    L0 = sp.expand(Udag * Udot)

    def eps_tr(A, B, C) -> sp.Expr:
        # A matrix trace is a scalar expression; SymPy's generic stub also lists non-scalars.
        return cast(sp.Expr, sp.trigsimp(sp.expand((A * B * C + B * C * A + C * A * B - A * C * B - C * B * A - B * A * C).trace())))

    # Orientation convention matching P264/P266 (F(0)=pi, F(inf)=0, F'<0 -> B^0 > 0):
    B0 = sp.simplify(-eps_tr(Lr, Lth, Lph) / (24 * sp.pi**2))
    Br = sp.simplify(+eps_tr(L0, Lth, Lph) / (24 * sp.pi**2))
    Bth = sp.simplify(-eps_tr(L0, Lr, Lph) / (24 * sp.pi**2))
    Bph = sp.simplify(+eps_tr(L0, Lr, Lth) / (24 * sp.pi**2))

    assert sp.simplify(B0 + sF**2 * Fpv / (2 * sp.pi**2 * r**2)) == 0
    assert Br == 0 and Bth == 0
    assert sp.simplify(Bph - Om * r * st * B0) == 0
    Bph_func = Bph.subs({Fv: F, Fpv: sp.diff(F, r)})
    print(f"  [1.1] Exact baryon 4-current verified: B^0 = {B0}, B_phi = Omega*r*sin(th)*B^0 (exact convective B = (Omega x x) B^0)")

    # Toroidal vector field omega_phi = Om * (psi(r)/r) * sin(th) (div(omega) == 0 identically)
    w_ph = Om * (psi / r) * sp.sin(th)
    curl_r = sp.simplify(sp.diff(sp.sin(th) * w_ph, th) / (r * sp.sin(th)))
    curl_th = sp.simplify(-sp.diff(r * w_ph, r) / r)
    curl2 = sp.trigsimp(curl_r**2 + curl_th**2)
    I_curl2 = sp.simplify(2 * sp.pi * r**2 * sp.integrate(curl2 * sp.sin(th), (th, 0, sp.pi)))
    I_w2 = sp.simplify(2 * sp.pi * r**2 * sp.integrate(w_ph**2 * sp.sin(th), (th, 0, sp.pi)))
    I_wB = sp.simplify(2 * sp.pi * r**2 * sp.integrate(w_ph * Bph_func * sp.sin(th), (th, 0, sp.pi)))

    # Spatial toroidal Lagrangian density per unit dr:
    #   L_tor_rad = -0.5 * I_curl2 - 0.5 * mV^2 * I_w2 + gw * I_wB
    L_tor_rad = sp.simplify(-sp.Rational(1, 2) * I_curl2 - sp.Rational(1, 2) * mV**2 * I_w2 + gw * I_wB)
    expected_L_tor = sp.Rational(4, 3) * sp.pi * Om**2 * (
        -sp.diff(psi, r)**2 - (2 / r**2 + mV**2) * psi**2 - (gw / sp.pi**2) * psi * sp.diff(F, r) * sp.sin(F)**2
    )
    assert sp.simplify(L_tor_rad - expected_L_tor) == 0

    # Euler-Lagrange equation for psi(r): d/dr(dL/dpsi') - dL/dpsi = 0
    el_psi = sp.simplify(sp.diff(sp.diff(L_tor_rad, sp.diff(psi, r)), r) - sp.diff(L_tor_rad, psi))
    psi_ode_res = sp.simplify(
        el_psi / (sp.Rational(8, 3) * sp.pi * Om**2)
        - (-sp.diff(psi, r, 2) + (2 / r**2 + mV**2) * psi + (gw / (2 * sp.pi**2)) * sp.diff(F, r) * sp.sin(F)**2)
    )
    assert psi_ode_res == 0

    # Euler-Lagrange backreaction of L_tor_rad on F(r) (exact cancellation of sin(F)cos(F)F' terms!)
    el_F_tor = sp.simplify(sp.diff(sp.diff(L_tor_rad, sp.diff(F, r)), r) - sp.diff(L_tor_rad, F))
    expected_el_F_tor = -sp.Rational(4, 3) * (gw / sp.pi) * Om**2 * sp.diff(psi, r) * sp.sin(F)**2
    assert sp.simplify(el_F_tor - expected_el_F_tor) == 0
    print("  [1.2] Exact toroidal ODE & F(r) backreaction E-L identities certified (zero residual).")

    # 1.2 Exact scaling virial identity under F(lam r), w0(lam r), psi(lam r):
    lam = sp.Symbol("lam", positive=True)
    E2, Empi, Egw, Emw, Eint, Lpi, Ltk, Ltm, Lti = sp.symbols(
        "E2 E_mpi E_gw E_mw E_int L_pi L_tk L_tm L_ti", real=True
    )
    L_scaled = (
        -E2 / lam - Empi / lam**3 + Egw / lam + Emw / lam**3 - Eint
        + sp.Rational(1, 2) * Om**2 * (Lpi / lam**3 - Ltk * lam - Ltm / lam + 2 * Lti)
    )
    virial_expr = sp.simplify(sp.diff(L_scaled, lam).subs(lam, 1))
    expected_virial = E2 + 3 * Empi - Egw - 3 * Emw - sp.Rational(3, 2) * Om**2 * Lpi - sp.Rational(1, 2) * Om**2 * (Ltk - Ltm)
    assert sp.simplify(virial_expr - expected_virial) == 0
    print(f"  [1.3] Exact finite-Omega toroidal scaling virial certified: {virial_expr} == 0")

    # 1.3 Exact SU(2) Wigner D-function M1 matrix element on S^3 (Euler angles beta in [0, pi]):
    # Normalized Finkelstein-Rubinstein states with I = J, m_I = +1/2 (proton / Delta^+), m_J = +1/2:
    #   D^{1/2}_{-1/2, 1/2}(beta) = -sin(beta/2) (wait: use standard d^J_{m', m}(beta) with norm int_0^pi (sin(beta)/2) |d^J|^2 dbeta = 1/(2J+1))
    # Exact Wigner small-d matrices for J = 1/2 and J = 3/2 (m' = -1/2, m = +1/2, or m' = +1/2, m = +1/2):
    beta = sp.Symbol("beta", real=True)
    d_half = sp.cos(beta / 2)  # d^{1/2}_{1/2, 1/2}(beta)
    # d^{3/2}_{1/2, 1/2}(beta) = (1/2)*(3*cos(beta) - 1)*cos(beta/2)
    d_3half = sp.Rational(1, 2) * (3 * sp.cos(beta) - 1) * sp.cos(beta / 2)
    # Check exact orthogonality & normalization under Haar measure (1/2) sin(beta) dbeta:
    n1 = sp.integrate(sp.Rational(1, 2) * sp.sin(beta) * d_half**2, (beta, 0, sp.pi))
    n3 = sp.integrate(sp.Rational(1, 2) * sp.sin(beta) * d_3half**2, (beta, 0, sp.pi))
    ov = sp.integrate(sp.Rational(1, 2) * sp.sin(beta) * d_half * d_3half, (beta, 0, sp.pi))
    assert n1 == sp.Rational(1, 2) and n3 == sp.Rational(1, 4) and ov == 0
    # Exact matrix element <1/2, +1/2 | D^{(1)}_{00} | 3/2, +1/2> where D^{(1)}_{00} = cos(beta):
    psi_half = sp.sqrt(2) * d_half
    psi_3half = sp.sqrt(4) * d_3half
    me_diag = sp.simplify(sp.integrate(sp.Rational(1, 2) * sp.sin(beta) * psi_half * sp.cos(beta) * psi_half, (beta, 0, sp.pi)))
    me_trans = sp.simplify(sp.integrate(sp.Rational(1, 2) * sp.sin(beta) * psi_half * sp.cos(beta) * psi_3half, (beta, 0, sp.pi)))
    assert me_diag == sp.Rational(1, 3)
    assert me_trans == sp.sqrt(2) / 3
    print(f"  [1.4] Exact SU(2) Haar integrals: <1/2|D00|1/2> = {me_diag}, <1/2|D00|3/2> = {me_trans} (sqrt(2)/3 exact)")

    # 1.4 Exact Kroll-Wada Dalitz integral int_{x_min}^1 (dx/x) (1 - x)^3:
    x, xmin = sp.symbols("x x_min", positive=True)
    dalitz_int = sp.simplify(sp.integrate((1 - x)**3 / x, (x, xmin, 1)))
    dalitz_asymp = sp.simplify(sp.series(dalitz_int, xmin, 0, 1).removeO())
    assert sp.simplify(dalitz_asymp - (-sp.log(xmin) - sp.Rational(11, 6))) == 0
    print(f"  [1.5] Exact Kroll-Wada Dalitz phase-space integral: ln(1/x_min) - 11/6 + O(x_min) verified.")

    out["baryon_current_convective"] = "B_i = (Omega x x)_i B^0(r)"
    out["toroidal_virial"] = str(expected_virial)
    out["su2_me_diagonal_D00"] = str(me_diag)
    out["su2_me_transition_D00"] = str(me_trans)
    out["dalitz_asymptotic_integral"] = "ln(omega^2/s_min) - 11/6"
    return out


# =============================================================================
# PART 2: FULL COUPLED 6-ODE NON-RIGID TOROIDAL ADKINS-NAPPI CLOCK
# =============================================================================

def solve_toroidal_B2_clock(
    mV: float,
    g_w: float,
    m_pi: float,
    Omega: float,
    include_toroidal: bool = True,
    R_max: float = 16.0,
    tol: float = 1e-8,
) -> dict:
    assert 0.0 <= Omega < m_pi
    c_coup = g_w / (2.0 * math.pi**2)
    k_eff = math.sqrt(m_pi**2 - (2.0 / 3.0) * (Omega**2))
    r_min = 1e-3
    r_mesh = np.unique(np.concatenate([np.geomspace(r_min, 2.0, 150), np.linspace(2.0, R_max, 150)]))
    tor_flag = 1.0 if include_toroidal else 0.0

    def ode(r, y):
        F, Fp, w, wp, psi, psip = y
        sF = np.sin(F)
        s2F = np.sin(2.0 * F)
        Fpp = (
            -2.0 * Fp / r
            + s2F / (r**2)
            + (m_pi**2) * sF
            - (1.0 / 3.0) * (Omega**2) * s2F
            + c_coup * wp * (sF**2) / (r**2)
            - tor_flag * (2.0 / 3.0) * c_coup * (Omega**2) * psip * (sF**2) / (r**2)
        )
        wpp = -2.0 * wp / r + (mV**2) * w + c_coup * Fp * (sF**2) / (r**2)
        psipp = (2.0 / (r**2) + mV**2) * psi + tor_flag * c_coup * Fp * (sF**2)
        return np.vstack([Fp, Fpp, wp, wpp, psip, psipp])

    def bc(ya, yb):
        Fa, Fpa, wa, wpa, psia, psipa = ya
        Fb, Fpb, wb, wpb, psib, psipb = yb
        bc_F0 = (Fa - math.pi) - Fpa * r_min
        bc_w0 = wpa - (1.0 / 3.0) * (mV**2 * wa + c_coup * (Fpa**3)) * r_min
        bc_psi0 = psipa - (2.0 / r_min) * psia - 0.2 * (mV**2 * psia + tor_flag * c_coup * (Fpa**3) * (r_min**2)) * r_min
        kr = k_eff * R_max
        slope_F = (kr**2 + 2.0 * kr + 2.0) / (R_max * (1.0 + kr))
        slope_psi = mV + 1.0 / (R_max * (1.0 + mV * R_max))
        return np.array([
            bc_F0,
            bc_w0,
            bc_psi0,
            Fpb + slope_F * Fb,
            wpb + (mV + 1.0 / R_max) * wb,
            psipb + slope_psi * psib,
        ])

    F0 = 2.0 * np.arctan((0.8 / r_mesh) ** 2) * np.exp(-0.4 * k_eff * r_mesh)
    w0 = 0.8 * np.exp(-0.5 * mV * r_mesh) / (1.0 + r_mesh**2)
    psi0 = (0.2 if include_toroidal else 0.0) * (r_mesh**2) * np.exp(-mV * r_mesh) / (1.0 + r_mesh**2)
    y0 = np.vstack([F0, np.gradient(F0, r_mesh), w0, np.gradient(w0, r_mesh), psi0, np.gradient(psi0, r_mesh)])
    sol = spi.solve_bvp(ode, bc, r_mesh, y0, tol=tol, bc_tol=1e-10, max_nodes=25000)
    if not sol.success:
        raise RuntimeError(f"Toroidal B2 BVP failed at Omega={Omega}: {sol.message}")

    edges = np.geomspace(r_min, R_max, 251)
    gl_x, gl_w = np.polynomial.legendre.leggauss(8)
    r_q = np.concatenate([0.5 * (a + b) + 0.5 * (b - a) * gl_x for a, b in zip(edges[:-1], edges[1:])])
    w_q = np.concatenate([0.5 * (b - a) * gl_w for a, b in zip(edges[:-1], edges[1:])])
    F, Fp, w, wp, psi, psip = sol.sol(r_q)
    sF = np.sin(F)
    vol_w = 4.0 * math.pi * (r_q**2) * w_q

    E2 = math.fsum(vol_w * 0.5 * (Fp**2 + 2.0 * (sF**2) / (r_q**2)))
    E_mpi = math.fsum(vol_w * (m_pi**2) * (1.0 - np.cos(F)))
    E_gw = math.fsum(vol_w * 0.5 * (wp**2))
    E_mw = math.fsum(vol_w * 0.5 * (mV**2) * (w**2))
    b0_d = -(1.0 / (2.0 * math.pi**2)) * Fp * (sF**2) / (r_q**2)
    E_int = math.fsum(vol_w * g_w * w * b0_d)
    B_num = math.fsum(vol_w * b0_d)
    r_rms = math.sqrt(math.fsum(vol_w * (r_q**2) * b0_d) / B_num)

    Lam_pi = math.fsum(vol_w * (2.0 / 3.0) * (sF**2))
    Lam_tor_kin = (8.0 * math.pi / 3.0) * math.fsum(w_q * (psip**2 + 2.0 * (psi**2) / (r_q**2)))
    Lam_tor_mass = (8.0 * math.pi / 3.0) * math.fsum(w_q * (mV**2) * (psi**2))
    Lam_tor_int = (8.0 * math.pi / 3.0) * math.fsum(w_q * g_w * (r_q**2) * b0_d * psi)
    Lam_tor = Lam_tor_kin + Lam_tor_mass
    Lam_full = Lam_pi + Lam_tor

    virial = (E2 + 3.0 * E_mpi) - (
        E_gw + 3.0 * E_mw + 1.5 * (Omega**2) * Lam_pi + 0.5 * (Omega**2) * (Lam_tor_kin - Lam_tor_mass)
    )
    E_stat = E2 + E_mpi + E_gw + E_mw
    E_tot = E_stat + 0.5 * (Omega**2) * Lam_full
    J = Omega * Lam_full
    return {
        "Omega": Omega,
        "include_toroidal": include_toroidal,
        "B_err": abs(B_num - 1.0),
        "r_rms": r_rms,
        "M_stat": E_stat,
        "E_tot": E_tot,
        "J": J,
        "Lambda_pi": Lam_pi,
        "Lambda_toroidal": Lam_tor,
        "Lambda_full": Lam_full,
        "gauss_w0_rel": abs(E_int - 2.0 * (E_gw + E_mw)) / E_int,
        "gauss_tor_rel": abs(Lam_tor - Lam_tor_int) / max(1e-30, Lam_tor_int) if include_toroidal else 0.0,
        "virial_rel": abs(virial) / E2,
        "sol": sol,
    }


# =============================================================================
# PART 3: STATIC GRAND-SPIN K = 0..3 MESH / BOX AUDIT (NAT + MAG + SCHUR)
# =============================================================================

def _static_grand_spin_mesh(sol_static, mV, g_w, m_pi, N, R_box) -> dict:
    """Lowest eigenpairs of the static constrained Hessian; Dirichlet outer box."""
    assert R_box <= sol_static.x[-1]  # Never extrapolate the background BVP.
    c_coup = g_w / (2.0 * math.pi**2)
    R0 = 0.4
    xi_max = math.asinh(R_box / R0)
    dxi = xi_max / (N + 1)
    xi = np.arange(1, N + 1) * dxi
    xi_half = (np.arange(N + 1) + 0.5) * dxi
    rg = R0 * np.sinh(xi)
    rp = R0 * np.cosh(xi)
    rp_half = R0 * np.cosh(xi_half)
    inv_rp_h = 1.0 / (rp_half * dxi)
    T_mat = (
        np.diag(inv_rp_h[:-1] + inv_rp_h[1:])
        + np.diag(-inv_rp_h[1:-1], 1) + np.diag(-inv_rp_h[1:-1], -1)
    )
    W_vec = rp * dxi
    W2 = np.tile(W_vec, 2)
    D_skew = (np.diag(np.ones(N - 1), 1) - np.diag(np.ones(N - 1), -1)) * 0.5
    F, Fp, _, wp, _, _ = sol_static.sol(rg)
    sF, cF, s2F, c2F = np.sin(F), np.cos(F), np.sin(2.0 * F), np.cos(2.0 * F)

    def spectrum(H, weights, K, symmetry_profile=None):
        # No symmetry-restoring modification: inspect the assembled operator.
        skew_rel = float(np.max(np.abs(H - H.T)) / np.max(np.abs(H)))
        assert skew_rel < 1e-12
        ev, vec = sla.eigh(H, np.diag(weights), subset_by_index=(0, 2), check_finite=False)
        residual = (H @ vec - weights[:, None] * vec * ev) / np.sqrt(weights[:, None])
        residuals = np.linalg.norm(residual, axis=0)
        assert np.max(residuals) < 1e-7
        out = {
            "eval0": float(ev[0]), "eval1": float(ev[1]), "eval2": float(ev[2]),
            "eigenpair_residuals_mass_norm": residuals.tolist(),
            "assembly_skew_relative": skew_rel,
            "angular_multiplicity": 2 * K + 1,
        }
        if symmetry_profile is not None:
            q = symmetry_profile / math.sqrt(math.fsum(weights * symmetry_profile**2))
            Hq = H @ q
            rayleigh = math.fsum(q * Hq)
            out["symmetry_mode"] = {
                "analytic_rayleigh": rayleigh,
                "analytic_residual_mass_norm": float(np.linalg.norm((Hq - rayleigh * weights * q) / np.sqrt(weights))),
                "eigenpair_residual_mass_norm": float(residuals[0]),
                "mass_overlap_abs": abs(math.fsum(weights * q * vec[:, 0])),
                "radial_eigenvalue_count": 1,
                "angular_multiplicity": 3,
            }
        return out

    mag_results, nat_results = {}, {}
    B_u = -c_coup * ((1.0 / rg)[:, None] * D_skew * ((sF**2) / rg)[None, :])
    mutations = {}
    for K in range(4):
        kap = K * (K + 1)
        sk = math.sqrt(kap)
        V_mag = kap / rg**2 - Fp**2 - 2.0 * sF**2 / rg**2 + m_pi**2 * cF + c_coup * wp * sF * cF / rg**2
        if K:
            H_mag = T_mat + np.diag(W_vec * V_mag)
            mag_results[f"K{K}"] = spectrum(H_mag, W_vec, K, rg * sF if K == 1 else None)
        V_uu = kap / rg**2 + 2.0 * c2F / rg**2 + m_pi**2 * cF + c_coup * wp * s2F / rg**2
        G_K = T_mat + np.diag(W_vec * (kap / rg**2 + mV**2))
        if K == 0:
            H_loc = T_mat + np.diag(W_vec * V_uu)
            schur = B_u.T @ sla.solve(G_K, B_u, assume_a="pos", check_finite=False)
            H_tot = H_loc + schur
            nat_results["K0"] = spectrum(H_tot, W_vec, K)
            if N == 300 and R_box == 14.0:
                ev_wrong = sla.eigh(H_loc - schur, np.diag(W_vec), subset_by_index=(0, 0), eigvals_only=True)
                vol_w = 4.0 * math.pi * rg**2 * W_vec
                E2 = math.fsum(vol_w * 0.5 * (Fp**2 + 2.0 * sF**2 / rg**2))
                Empi = math.fsum(vol_w * m_pi**2 * (1.0 - cF))
                mutations = {
                    "g_omega_0_derrick_force_over_E2": -(E2 + 3.0 * Empi) / E2,
                    "wrong_sign_vector_K0_eval0": float(ev_wrong[0]),
                }
                assert mutations["g_omega_0_derrick_force_over_E2"] < -1.0
                assert mutations["wrong_sign_vector_K0_eval0"] < 0.0
        else:
            V_uw = -2.0 * sk * cF / rg**2 - sk * c_coup * wp * sF / rg**2
            H_loc = np.block([
                [T_mat + np.diag(W_vec * V_uu), np.diag(W_vec * V_uw)],
                [np.diag(W_vec * V_uw), T_mat + np.diag(W_vec * V_mag)],
            ])
            B_w = c_coup * sk * np.diag(W_vec * Fp * sF / rg**2)
            B_K = np.hstack([B_u, B_w])
            H_tot = H_loc + B_K.T @ sla.solve(G_K, B_K, assume_a="pos", check_finite=False)
            translation = np.concatenate([rg * Fp, math.sqrt(2.0) * sF]) if K == 1 else None
            nat_results[f"K{K}"] = spectrum(H_tot, W2, K, translation)

    for parity, sectors in (("magnetic", mag_results), ("natural", nat_results)):
        for key, rec in sectors.items():
            nonzero_index = 1 if key == "K1" else 0
            assert rec[f"eval{nonzero_index}"] > m_pi**2
            print(f"  [N={N}, R={R_box:g}, {parity} {key}] "
                  f"eval0={rec['eval0']:+.7e}, eval1={rec['eval1']:.7f}", flush=True)
    return {
        "N": N, "R_box": R_box, "dxi": dxi,
        "magnetic_K1_K3": mag_results, "natural_K0_K3": nat_results,
        "mutations": mutations,
    }


def run_3d_grand_spin_stability(sol_static, mV: float, g_w: float, m_pi: float) -> dict:
    print("\n" + "=" * 78)
    print("PART 3: STATIC OMEGA=0 K=0..3 HESSIAN: MESH, SYMMETRY MODES, BOX SCALING")
    print("=" * 78)
    meshes = [_static_grand_spin_mesh(sol_static, mV, g_w, m_pi, N, 14.0) for N in (150, 300, 600)]
    second_box = _static_grand_spin_mesh(sol_static, mV, g_w, m_pi, 600, 20.0)
    convergence = {}
    for parity, name in (("magnetic_K1_K3", "rotations"), ("natural_K0_K3", "translations")):
        records = [mesh[parity]["K1"] for mesh in meshes]
        orders, rayleigh_orders = [], []
        for a, b, ma, mb in zip(records[:-1], records[1:], meshes[:-1], meshes[1:]):
            step_ratio = ma["dxi"] / mb["dxi"]
            orders.append(math.log(abs(a["eval0"] / b["eval0"])) / math.log(step_ratio))
            rayleigh_orders.append(math.log(abs(a["symmetry_mode"]["analytic_rayleigh"] / b["symmetry_mode"]["analytic_rayleigh"])) / math.log(step_ratio))
        assert all(1.7 < p < 2.3 for p in orders + rayleigh_orders)
        assert abs(records[-1]["eval0"]) < 4e-4
        assert records[-1]["symmetry_mode"]["mass_overlap_abs"] > 0.999
        assert records[-1]["symmetry_mode"]["analytic_residual_mass_norm"] < records[0]["symmetry_mode"]["analytic_residual_mass_norm"]
        h0, h1 = meshes[-2]["dxi"], meshes[-1]["dxi"]
        extrap = (h0**2 * records[-1]["eval0"] - h1**2 * records[-2]["eval0"]) / (h0**2 - h1**2)
        convergence[name] = {
            "radial_profile": "r sin(F)" if name == "rotations" else "(r F', sqrt(2) sin(F))",
            "angular_multiplicity": 3,
            "eigenvalue_orders": orders,
            "rayleigh_orders": rayleigh_orders,
            "two_finest_h2_extrapolated_eigenvalue": extrap,
        }
        print(f"  [{name}] eigenvalue orders={orders}, h^2 extrapolation={extrap:+.3e}", flush=True)

    # Asymptotic angular momenta: magnetic l=K; natural l=K+-1 (K=0 only l=1).
    # The K=1 natural continuum is l=0, not the K=0 natural continuum.
    free_zeros = {0: math.pi}
    for ell in (1, 2, 3):
        # full_output=False returns a scalar; SciPy's inferred annotation keeps both branches.
        free_zeros[ell] = cast(float, brentq(lambda x: spherical_jn(ell, x), (ell + 1) * math.pi / 2, (ell + 2) * math.pi / 2))
    box_scaling = {}
    for parity in ("magnetic_K1_K3", "natural_K0_K3"):
        for key, rec in meshes[-1][parity].items():
            K = int(key[1:])
            ell = K if parity.startswith("magnetic") else (1 if K == 0 else K - 1)
            index = 1 if K == 1 else 0
            small = rec[f"eval{index}"]
            large = second_box[parity][key][f"eval{index}"]
            scaled_small = (small - m_pi**2) * 14.0**2
            scaled_large = (large - m_pi**2) * 20.0**2
            assert m_pi**2 < large < small
            drift = abs(scaled_large / scaled_small - 1.0)
            assert drift < 0.2
            box_scaling[f"{parity}:{key}"] = {
                "continuum_eigenvalue_index": index, "asymptotic_l": ell,
                "eval_R14": small, "eval_R20": large,
                "R2_gap_R14": scaled_small, "R2_gap_R20": scaled_large,
                "relative_scaled_drift": drift,
                "free_dirichlet_R2_gap": free_zeros[ell]**2,
            }

    baseline = meshes[1]
    return {
        "background_Omega": 0.0, "background_R_max": float(sol_static.x[-1]),
        "outer_boundary": "Dirichlet on mass-normalized radial pion variables",
        "magnetic_K1_K3": baseline["magnetic_K1_K3"],
        "natural_K0_K3": baseline["natural_K0_K3"],
        "mesh_refinement_R14": meshes,
        "second_box_R20": second_box,
        "symmetry_mode_convergence": convergence,
        "continuum_box_scaling": box_scaling,
        "mutation_g_omega_0_derrick_force_over_E2": baseline["mutations"]["g_omega_0_derrick_force_over_E2"],
        "mutation_wrong_sign_vector_K0_eval0": baseline["mutations"]["wrong_sign_vector_K0_eval0"],
        "zero_mode_count_verified": 6,
        "zero_mode_count_meaning": "Two independent radial K=1 modes, each with exact angular multiplicity 3.",
        "scope_note": (
            "Finite K=0..3 static constrained-Hessian audit, not a continuum proof or a finite-Omega "
            "dynamical spectrum including delta omega_i. All resolved nonsymmetry modes are above the "
            "pion threshold; a shallower bound state or an unexamined K sector is not excluded by proof."
        ),
    }


# =============================================================================
# PART 4: LEADING RIGID-ROTOR SPECTRUM AND RESOLUTION-CUT RADIATION
# =============================================================================

def run_quantum_spectrum_and_radiation(static_res: dict) -> dict:
    print("\n" + "=" * 78)
    print("PART 4: LEADING RIGID-ROTOR SPECTRUM, M1, CUT DALITZ, CONDITIONAL GW SCALING")
    print("=" * 78)
    M0 = static_res["M_stat"]
    Lam_pi = static_res["Lambda_pi"]
    Lam_full = static_res["Lambda_full"]
    m_pi = 1.0

    # Leading rigid rotor at Lambda_full(Omega=0); non-rigid O([J(J+1)]^2)
    # centrifugal shifts and quantum loops are not inferred from the BVP family.
    levels = {}
    for twoJ in [1, 3, 5]:
        J = 0.5 * twoJ
        levels[f"J_{twoJ}over2"] = {
            "J": J,
            "E_full": M0 + J * (J + 1.0) / (2.0 * Lam_full),
            "E_no_toroidal": M0 + J * (J + 1.0) / (2.0 * Lam_pi),
            "rigid_spin_norm_over_Lambda": math.sqrt(J * (J + 1.0)) / Lam_full,
        }

    dE_full = 1.5 / Lam_full
    dE_notor = 1.5 / Lam_pi
    dE_52_32 = 2.5 / Lam_full
    assert abs(levels["J_3over2"]["E_full"] - levels["J_1over2"]["E_full"] - dE_full) < 1e-12
    assert dE_notor > m_pi and dE_full < m_pi
    assert dE_52_32 > m_pi

    print(f"  [Threshold Crossing] Delta E(3/2 -> 1/2): no-toroidal = {dE_notor:.6f} f_pi (> m_pi: strong decay!)")
    print(f"                       full toroidal = {dE_full:.6f} f_pi (< m_pi at leading rigid-rotor order)")
    print(f"  [Higher Rotor Level] Delta E(5/2 -> 3/2) = {dE_52_32:.6f} f_pi (> m_pi: strong pion emission opens above J=3/2)")

    # Leading M1 width, not an inclusive lifetime, at P267's e=0.1.
    # Isovector magnetic moment operator: mu_a^{(I=1)} = -(e/2) Lambda_pi D^{(1)}_{3 a}(A)
    #   (omega_mu is isoscalar I=0, so it shifts Lambda_full & omega_0 but does NOT contribute to I=1 M1 vertex!)
    # Standard M1 transition rate summed over final m_f and polarizations:
    #   For J_i=3/2 -> J_f=1/2, sum_{m_f, a} |<1/2, m_f | D^{(1)}_{3a} | 3/2, m_i>|^2 = 3 * (sqrt(2)/3)^2 / 2?
    #   Check exact Wigner-Eckart: sum_{m_f=-1/2}^{1/2} sum_{q=-1}^{1} |<1/2 m_f | D^{(1)}_{0 q} | 3/2 m_i>|^2:
    #   By rotational invariance independent of m_i; sum over m_i = -3/2..+3/2 is (2*1/2 + 1)/(2*1 + 1)?
    #   Use exact CG: |<1/2, +1/2 | D_{0, 0} | 3/2, +1/2>|^2 = 2/9.
    #   And by Wigner-Eckart <1/2, m_f | T^{(1)}_q | 3/2, m_i> = C(3/2, m_i; 1, q | 1/2, m_f) * R,
    #   with C(3/2, 1/2; 1, 0 | 1/2, 1/2) = -sqrt(1/3), so |R|^2 = (2/9) / (1/3) = 2/3!
    #   Sum over m_f, q for fixed m_i: sum_{m_f, q} |C(3/2, m_i; 1, q | 1/2, m_f)|^2 = (2*1/2 + 1) / (2*3/2 + 1) = 2/4 = 1/2!
    #   Therefore sum_{m_f, a} |<1/2, m_f | D^{(1)}_{3a} | 3/2, m_i>|^2 = (1/2) * (2/3) = 1/3!
    #   Wait: check the direct sum for m_i = +1/2:
    #     q=0 (m_f=+1/2): |C|^2 = 1/3 -> 1/3 * 2/3 = 2/9
    #     q=-1 (m_f=-1/2): C(3/2, 1/2; 1, -1 | 1/2, -1/2) = sqrt(1/6) -> 1/6 * 2/3 = 1/9
    #     q=+1: impossible (m_f=3/2 > 1/2) -> 0. Total = 2/9 + 1/9 = 3/9 = 1/3! EXACT!
    #   Therefore sum_{m_f, a} |<1/2, m_f | mu_a | 3/2, m_i>|^2 = (e * Lambda_pi / 2)^2 * (1/3) = (e^2 Lambda_pi^2) / 12.
    #   Standard Heaviside-Lorentz M1 spontaneous emission rate: Gamma_M1 = (omega^3 / (3 pi)) * sum_{m_f, a} |<f|mu_a|i>|^2
    #     = (omega^3 / (3 pi)) * (e^2 Lambda_pi^2 / 12) = (alpha / 9) * Lambda_pi^2 * omega^3!
    e_em = 0.1
    alpha = (e_em**2) / (4.0 * math.pi)
    omega = dE_full
    Gamma_M1 = (alpha / 9.0) * (Lam_pi**2) * (omega**3)
    Q_M1 = omega / Gamma_M1

    # Virtual-photon Dalitz decay into P267's 5 massless chiral Weyls {1, 5, -7, -8, 9} (sum q_i^2 = 220):
    # Each massless LH Weyl = 1/2 Dirac fermion in Im Pi(s) = (alpha / 6) sum q_i^2 -> exact Kroll-Wada prefactor:
    #   (1/Gamma_M1) dGamma_Dalitz/ds = (alpha * sum q_i^2 / (6 pi)) * (1/s) * (1 - s/omega^2)^3
    sum_q2 = sum(q**2 for q in [1, 5, -7, -8, 9])
    assert sum_q2 == 220
    kw_pref = alpha * sum_q2 / (6.0 * math.pi)
    dalitz_table = []
    for res_ratio in [1e-1, 1e-2, 1e-3, 1e-4]:
        # s_min = (res_ratio * omega)^2 -> x_min = res_ratio^2
        xmin = res_ratio**2
        # Exact integral int_{xmin}^1 ((1-x)^3 / x) dx = -ln(xmin) - 11/6 + 3*xmin - 1.5*xmin^2 + (1/3)*xmin^3
        I_kw = -math.log(xmin) - 11.0 / 6.0 + 3.0 * xmin - 1.5 * (xmin**2) + (xmin**3) / 3.0
        br = kw_pref * I_kw
        dalitz_table.append({"mu_res_over_omega": res_ratio, "I_KW": I_kw, "Gamma_Dalitz_over_Gamma_M1": br})

    # Verify monotonic logarithmic collinear growth as resolution threshold drops:
    assert dalitz_table[-1]["Gamma_Dalitz_over_Gamma_M1"] > dalitz_table[0]["Gamma_Dalitz_over_Gamma_M1"] > 0.0

    # Q_ij = integral rho (x_i x_j - delta_ij r^2/3) d^3x has units mass^-1.
    # The static spherical density gives Q_ij=0. A centrifugal quadrupole begins
    # at O(Omega_def^2); its coefficient and the transition matrix element have
    # NOT been computed. Define Q_eff = C_tr M0 r_rms^2 (Omega_def/m_pi)^2,
    # with the tensor/angular convention absorbed in C_tr, so
    # Gamma_GW ~ (G_N/5) omega^5 M0^2 r_rms^4 (Omega_def/m_pi)^4 |C_tr|^2.
    # This has units mass. C_tr=0 for the exact-isospin I=3/2 -> 1/2 transition,
    # since the mass quadrupole is isoscalar. Isospin breaking is not matched here.
    eps = 1e-3
    Mrel_over_fpi = (1.0 / eps)**3
    Mpl_over_fpi = 2.0 * Mrel_over_fpi  # Reduced Planck mass in P267.
    G_N_f2 = 1.0 / (8.0 * math.pi * Mpl_over_fpi**2)
    r_rms = static_res["r_rms"]
    Omega_def_over_fpi = 0.40  # Illustrative classical BVP point, not a quantum spin assignment.
    deformation = (Omega_def_over_fpi / m_pi)**2
    Q_eff_fpi_per_C = M0 * r_rms**2 * deformation
    Gamma_GW_per_C2 = (G_N_f2 / 5.0) * omega**5 * Q_eff_fpi_per_C**2
    gw_over_m1_per_C2 = Gamma_GW_per_C2 / Gamma_M1

    print(f"  [M1 Photon (e=0.1)]  Gamma_M1 = {Gamma_M1:.6e} f_pi | Q_M1 = {Q_M1:.3e}")
    print(f"  [5-Weyl cut Dalitz]  Prefactor (110 alpha)/(3 pi) = {kw_pref:.6f};")
    print(f"                       BR(mu_res/w=1e-2) = {dalitz_table[1]['Gamma_Dalitz_over_Gamma_M1']:.4f}, "
          f"BR(1e-4) = {dalitz_table[3]['Gamma_Dalitz_over_Gamma_M1']:.4f} (collinear log; no inclusive rate computed)")
    print(f"  [GW scaling / C^2]  Gamma_GW/Gamma_M1 ~ {gw_over_m1_per_C2:.3e} "
          "(M_Pl=2e9 f_pi, Omega_def=0.4 f_pi); exact-isospin transition is zero")

    return {
        "levels": levels,
        "DeltaE_32_to_12_full": dE_full,
        "DeltaE_32_to_12_no_toroidal": dE_notor,
        "DeltaE_52_to_32_full": dE_52_32,
        "sub_pion_threshold_with_toroidal": bool(dE_full < m_pi),
        "above_pion_threshold_without_toroidal": bool(dE_notor > m_pi),
        "e_em": e_em,
        "alpha": alpha,
        "Gamma_M1_fpi": Gamma_M1,
        "Q_M1": Q_M1,
        "dalitz_5weyl_prefactor": kw_pref,
        "dalitz_resolution_scan": dalitz_table,
        "rotor_approximation": "Leading rigid E_J=M0+J(J+1)/(2 Lambda_full(0)); non-rigid O([J(J+1)]^2) shifts omitted.",
        "quadrupole_GW_scaling": {
            "P267_eps": eps, "Mrel_over_fpi": Mrel_over_fpi, "reduced_Mpl_over_fpi": Mpl_over_fpi,
            "fpi_over_Mpl": 1.0 / Mpl_over_fpi, "G_N_fpi2": G_N_f2,
            "M0_over_fpi": M0, "r_rms_times_fpi": r_rms,
            "Omega_def_over_fpi": Omega_def_over_fpi, "deformation_beta": deformation,
            "Q_eff_times_fpi_per_C_transition": Q_eff_fpi_per_C,
            "Gamma_GW_fpi_per_C_transition_squared": Gamma_GW_per_C2,
            "Gamma_GW_over_Gamma_M1_per_C_transition_squared": gw_over_m1_per_C2,
            "P267_Lambda_IR_over_fpi": 0.5,
            "transition_over_P267_Lambda_IR": omega / 0.5,
            "Einstein_IR_validity_note": "The transition exceeds P267 Lambda_IR=0.5 f_pi; its Planck scale is only a normalization benchmark, not controlled matched-IR GW dynamics.",
            "static_spherical_quadrupole": 0.0,
            "exact_isospin_transition_Gamma_GW_fpi": 0.0,
            "assumption": "Q_eff=C_transition M0 r_rms^2 (Omega_def/m_pi)^2; C_transition is uncomputed, not bounded, and vanishes at exact isospin.",
        },
        "scope_note": (
            "Leading rigid-rotor M1 and resolution-cut Kroll-Wada Dalitz rates, plus conditional deformed "
            "mass-quadrupole scaling, not a bound-clock lifetime. The massless-Weyl collinear logarithm "
            "requires a physically defined inclusive/collinear-safe observable and virtual/degenerate "
            "contributions; neither their KLN cancellation nor an inclusive width is computed here. "
            "The gap exceeds P267's matched-IR cutoff 0.5 f_pi, independent of epsilon; the "
            "Planck-normalized Einstein quadrupole is only conditional scaling outside that IR witness."
        ),
    }


def main() -> None:
    t0 = time.perf_counter()
    results: dict = {}

    results["part1_symbolic"] = run_symbolic_closure()

    print("\n" + "=" * 78)
    print("PART 2: FULL COUPLED 6-ODE NON-RIGID TOROIDAL ADKINS-NAPPI CLOCK")
    print("=" * 78)
    mV, g_w, m_pi = math.sqrt(3.0), 15.0, 1.0
    family = []
    static_rec = {}
    for om in [0.0, 0.20, 0.40, 0.55, 0.70]:
        rec = solve_toroidal_B2_clock(mV, g_w, m_pi, om, include_toroidal=True)
        rec.pop("sol")
        if om == 0.0:
            static_rec = dict(rec)
        family.append(rec)
        print(
            f"  [Om={om:.2f}] E={rec['E_tot']:.6f}, Lam_pi={rec['Lambda_pi']:.6f}, "
            f"Lam_tor={rec['Lambda_toroidal']:.6f}, Lam_full={rec['Lambda_full']:.6f}, "
            f"J={rec['J']:.6f}, gauss_tor={rec['gauss_tor_rel']:.2e}, virial={rec['virial_rel']:.2e}"
        )
        assert rec["B_err"] < 1e-7
        assert rec["gauss_w0_rel"] < 1e-6
        assert rec["gauss_tor_rel"] < 1e-6
        assert rec["virial_rel"] < 1e-7

    # Exact Legendre check dE/dJ = Omega at Omega = 0.40
    rm = solve_toroidal_B2_clock(mV, g_w, m_pi, 0.39, include_toroidal=True); rm.pop("sol")
    rp = solve_toroidal_B2_clock(mV, g_w, m_pi, 0.41, include_toroidal=True); rp.pop("sol")
    dE_dJ = (rp["E_tot"] - rm["E_tot"]) / (rp["J"] - rm["J"])
    leg_err = abs(dE_dJ - 0.40) / 0.40
    assert leg_err < 1e-4

    # Exposing mutation M1: disable toroidal coupling -> exact recovery of P266 Attempt 0002's Lambda_pi!
    notor0 = solve_toroidal_B2_clock(mV, g_w, m_pi, 0.0, include_toroidal=False); notor0.pop("sol")
    notor04 = solve_toroidal_B2_clock(mV, g_w, m_pi, 0.40, include_toroidal=False); notor04.pop("sol")
    assert abs(notor0["Lambda_full"] - static_rec["Lambda_pi"]) < 1e-6
    assert abs(notor04["Lambda_full"] - 0.9497477837) < 1e-5
    inertia_boost_pct = 100.0 * static_rec["Lambda_toroidal"] / static_rec["Lambda_pi"]
    print(f"  [Legendre Om=0.40] dE/dJ = {dE_dJ:.8f} (rel err = {leg_err:.2e})")
    print(f"  [Mutation M1: tor=0] Lam(0.40) = {notor04['Lambda_full']:.8f} == P266 Attempt0002 (0.94974778)!")
    print(f"  [Toroidal Boost]   Lambda_toroidal / Lambda_pi = +{inertia_boost_pct:.2f}% (0.9192 -> 1.6208)")

    results["part2_toroidal_clock"] = {
        "family": family,
        "legendre_dE_dJ_at_040": dE_dJ,
        "legendre_rel_err": leg_err,
        "toroidal_inertia_boost_percent": inertia_boost_pct,
        "mutation_no_toroidal_Om040_Lambda": notor04["Lambda_full"],
    }

    # A separate static background covers both Hessian boxes without BVP extrapolation.
    stability_background = solve_toroidal_B2_clock(mV, g_w, m_pi, 0.0, R_max=24.0)
    assert stability_background["virial_rel"] < 1e-7
    results["part3_3d_stability"] = run_3d_grand_spin_stability(stability_background["sol"], mV, g_w, m_pi)
    results["part4_quantum_spectrum_radiation"] = run_quantum_spectrum_and_radiation(static_rec)

    elapsed = time.perf_counter() - t0
    results["status"] = "PASS"
    out_path = Path(__file__).resolve().parent / "results.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nALL P268 ATTEMPT 0001 CHECKS PASSED in {elapsed:.3f} s -> {out_path}")


if __name__ == "__main__":
    main()
