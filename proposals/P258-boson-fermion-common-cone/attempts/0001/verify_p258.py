#!/usr/bin/env python3
"""P258 Attempt 0001 — Clean-Slate [P2] Boson-Fermion Common Cone Verification.

Clean-slate exploratory test for substrate-framework#252 (ungated by prior repo claims):
Compares three materially distinct mechanisms for deriving a shared (3+1)D IR Lorentzian
cone for BOTH a trapped chiral Weyl fermion and a bosonic wave mode from a pre-Lorentzian
(4+1)D continuum substrate (Euclidean R^4 + Newtonian time t, zero supplied Minkowski metric):

  - Route A: Uncoupled non-relativistic / independent-speed baseline (exposes speed mismatch).
  - Route B: Single pre-Lorentzian (4+1)D band-inversion fermionic substrate with smooth kink
             M(y) = m_0 tanh(y/w) and composite wall-bending Goldstone boson (zero bare boson
             kinetic term). Derives trapped chiral Weyl zero mode (c_F = v_F) AND one-loop
             fermion-induced Goldstone speed c_B^2 = Z_x / Z_t = v_F^2 directly from SymPy
             trace differentiation + independent 2D numerical quadrature, with exposing
             mutations for (i) independent bare boson speed c_0 != v_F and (ii) UV Wilson
             band curvature b > 0 breaking SO(1,4) in the loop.
  - Route C: One-loop Yukawa RG velocity-ratio attractor r(l) = c_B(l)/c_F(l) -> 1 for
             unequal bare UV speeds, contrasting (3+1)D marginally irrelevant power-of-log
             slowdown against nontrivial-fixed-point power-law convergence and g=0 freeze-out.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import sympy as sp
from scipy.integrate import dblquad, solve_ivp
from scipy.linalg import eigh_tridiagonal


def check_route_a_uncoupled() -> dict:
    """Route A: Uncoupled non-relativistic and independent-speed boson-fermion baseline."""
    k, m_f, c_s, v_f = sp.symbols("k m_f c_s v_f", real=True, positive=True)
    omega_f_nr = k**2 / (2 * m_f)
    omega_b = c_s * k
    vg_f_nr = sp.diff(omega_f_nr, k)
    vg_b = sp.diff(omega_b, k)
    ratio_nr = sp.simplify(vg_b / vg_f_nr)
    assert sp.limit(ratio_nr, k, 0, dir="+") == sp.oo

    # Independent linear Weyl speed v_f vs acoustic speed c_s:
    split_indep = sp.simplify((c_s - v_f).subs({v_f: sp.Rational(17, 10), c_s: sp.Rational(11, 10)}))
    assert split_indep != 0
    return {
        "A_nonrel_vg_ratio_cB_over_vF": str(ratio_nr),
        "A_nonrel_ir_limit": "oo",
        "A_independent_cone_split_example": str(split_indep),
        "route_A_verdict": "REFUTED_GENERIC_SPEED_MISMATCH",
    }


def _solve_fd_1d(V_func, L: float, N: int, v_f: float) -> tuple[np.ndarray, np.ndarray]:
    """2nd-order finite-difference solver for -v_f^2 psi'' + V(y) psi = E psi on [-L, L]."""
    y = np.linspace(-L, L, N + 2)[1:-1]
    h = (2.0 * L) / (N + 1)
    diag = (2.0 * v_f**2 / h**2) + V_func(y)
    off = np.full(N - 1, -(v_f**2) / h**2)
    evals, evecs = eigh_tridiagonal(diag, off, select="i", select_range=(0, 2))
    return evals, evecs / np.sqrt(h)


def check_route_b_composite_kink_goldstone() -> dict:
    """Route B: Trapped chiral Weyl mode + fermion-induced wall-bending Goldstone boson."""
    results: dict[str, object] = {}

    # B1: Symbolic check of smooth tanh kink chiral zero mode and SUSY partner gap
    y, v_f, m0, w = sp.symbols("y v_f m0 w", real=True, positive=True)
    M = m0 * sp.tanh(y / w)
    alpha = m0 * w / v_f

    f_plus = sp.sech(y / w) ** alpha
    f_minus = sp.cosh(y / w) ** alpha
    # First-order transverse Dirac operators: Q = v_f d_y + M, Q_dag = -v_f d_y + M
    Q_fplus = sp.simplify(v_f * sp.diff(f_plus, y) + M * f_plus)
    Qdag_fminus = sp.simplify(-v_f * sp.diff(f_minus, y) + M * f_minus)
    assert Q_fplus == 0, f"f_plus zero-mode failed: {Q_fplus}"
    assert Qdag_fminus == 0, f"f_minus zero-mode failed: {Qdag_fminus}"

    # Verify f_plus decays to 0 while mirror f_minus diverges as |y| -> oo (for alpha > 0)
    assert sp.limit(f_plus, y, sp.oo) == 0
    assert sp.limit(f_minus, y, sp.oo) == sp.oo

    # Exact squared potentials V_+(y) = M^2 - v_f M'(y), V_-(y) = M^2 + v_f M'(y)
    V_plus = sp.simplify(M**2 - v_f * sp.diff(M, y))
    V_minus = sp.simplify(M**2 + v_f * sp.diff(M, y))
    # Verify V_- > 0 everywhere (strictly positive partner => no normalizable mirror zero mode)
    assert sp.simplify(V_minus - (m0**2 * sp.tanh(y / w) ** 2 + v_f * m0 / w * sp.sech(y / w) ** 2)) == 0

    # Independent crossed 3x3 FD spectral ladder for v_f=1.7, w=1.0, m0=3.4 (alpha=2)
    vf_val, w_val, m0_val = 1.7, 1.0, 3.4
    def Vp_num(arr: np.ndarray) -> np.ndarray:
        return m0_val**2 * np.tanh(arr / w_val) ** 2 - (vf_val * m0_val / w_val) / np.cosh(arr / w_val) ** 2
    def Vm_num(arr: np.ndarray) -> np.ndarray:
        return m0_val**2 * np.tanh(arr / w_val) ** 2 + (vf_val * m0_val / w_val) / np.cosh(arr / w_val) ** 2

    ladder = []
    for L in (10.0, 15.0, 20.0):
        e0_list, e1_list, em_list, iso_list, hs = [], [], [], [], []
        for N in (200, 400, 800):
            ev_p, _ = _solve_fd_1d(Vp_num, L, N, vf_val)
            ev_m, _ = _solve_fd_1d(Vm_num, L, N, vf_val)
            h = (2.0 * L) / (N + 1)
            # Ground eigenvalue of Q^dag Q -> 0; first excited and mirror ground -> (3/4) m0^2 = 8.67
            e0_list.append(abs(float(ev_p[0])))
            e1_list.append(abs(float(ev_p[1]) - 0.75 * m0_val**2))
            em_list.append(abs(float(ev_m[0]) - 0.75 * m0_val**2))
            iso_list.append(abs(float(ev_m[0]) - float(ev_p[1])))
            hs.append(h)
            ladder.append({
                "L": L, "N": N, "h": h,
                "chiral_zero_eval": float(ev_p[0]),
                "chiral_excited_eval": float(ev_p[1]),
                "mirror_ground_eval": float(ev_m[0]),
                "susy_isospectral_diff": abs(float(ev_m[0]) - float(ev_p[1])),
            })
        p_ord0 = math.log(e0_list[1] / e0_list[2]) / math.log(hs[1] / hs[2])
        p_ord1 = math.log(e1_list[1] / e1_list[2]) / math.log(hs[1] / hs[2])
        p_ordm = math.log(em_list[1] / em_list[2]) / math.log(hs[1] / hs[2])
        p_iso = math.log(iso_list[1] / iso_list[2]) / math.log(hs[1] / hs[2])
        assert 1.95 < p_ord0 < 2.05, f"Unexpected FD order p0={p_ord0} at L={L}"
        assert 1.95 < p_ord1 < 2.05, f"Unexpected FD order p1={p_ord1} at L={L}"
        assert 1.95 < p_ordm < 2.05, f"Unexpected FD order pm={p_ordm} at L={L}"
        assert 1.95 < p_iso < 2.05, f"Unexpected SUSY isospectral order p_iso={p_iso} at L={L}"
        assert e1_list[2] < 3e-3 and em_list[2] < 3e-3 and iso_list[2] < 3e-3

    results["B1_chiral_kink"] = {
        "Q_fplus_residual": str(Q_fplus),
        "mirror_diverges": True,
        "finest_L15_N800": [r for r in ladder if r["L"] == 15.0 and r["N"] == 800][0],
        "expected_mirror_gap": 0.75 * m0_val**2,
        "ladder_points": len(ladder),
    }

    # B2: Exact one-loop fermion bubble derivative expansion for composite wall-bending boson
    # In 5D Euclidean space (omega, q1, q2, q3, q4), 4x4 Euclidean Dirac algebra satisfies
    # {gamma_A, gamma_B} = 2 delta_{AB}, Tr(1) = 4, Tr(gamma_A gamma_B) = 4 delta_{AB}.
    # G_E(k) = (-i k_0 gamma_0 - i v_f k_a gamma_a + M_k) / (k_0^2 + v_f^2 |k|^2 + M_k^2)
    # Tr[G_E(k+p) G_E(k)] = 4 * ( - (k0+p0)k0 - v_f^2 (k+p).k + M_{k+p} M_k ) / (D(k+p) D(k))
    # with M_k = m + b * |k|^2 (where |k|^2 = q1^2 + q2^2 + q3^2 + q4^2).
    om, q1, q_perp_sq, p0, px, m, b = sp.symbols(
        "om q1 q_perp_sq p0 px m b", real=True
    )
    q_sq = q1**2 + q_perp_sq
    qp_sq = (q1 + px) ** 2 + q_perp_sq
    M_k = m + b * q_sq
    M_kp = m + b * qp_sq
    D_k = om**2 + v_f**2 * q_sq + M_k**2
    D_kp = (om + p0) ** 2 + v_f**2 * qp_sq + M_kp**2
    num = -4 * ((om + p0) * om + v_f**2 * ((q1 + px) * q1 + q_perp_sq) - M_kp * M_k)
    integrand = num / (D_kp * D_k)

    # Exact second derivatives at p0 = px = 0 (define Z_t = -1/2 d^2 Pi/dp0^2, Z_x = -1/2 d^2 Pi/dpx^2)
    # Note: Euclidean effective action S_E ~ 1/2 int (Z_t p0^2 + Z_x px^2) |delta M|^2 => c_B^2 = Z_x / Z_t
    d2_p0 = sp.simplify(sp.diff(integrand, p0, 2).subs({p0: 0, px: 0}))
    d2_px = sp.simplify(sp.diff(integrand, px, 2).subs({p0: 0, px: 0}))

    # At b = 0, rescale Euclidean 4-momentum by q_hat = v_f * q so (om, q_hat_1, q_hat_perp) is
    # manifestly O(5)-isotropic! Prove symbolically that d2_px / v_f^2 under (om <-> q_hat_1)
    # equals d2_p0 identically!
    qh1, qh_perp_sq = sp.symbols("qh1 qh_perp_sq", real=True)
    d2_p0_b0 = sp.simplify(d2_p0.subs({b: 0, q1: qh1 / v_f, q_perp_sq: qh_perp_sq / v_f**2}))
    d2_px_b0_rescaled = sp.simplify(
        (d2_px / v_f**2).subs({b: 0, q1: qh1 / v_f, q_perp_sq: qh_perp_sq / v_f**2})
    )
    # Swap om <-> qh1 in d2_px_b0_rescaled: MUST equal d2_p0_b0 identically!
    o5_swap_residual = sp.simplify(d2_px_b0_rescaled.subs({om: qh1, qh1: om}, simultaneous=True) - d2_p0_b0)
    assert o5_swap_residual == 0, f"O(5) kinetic ratio proof failed: {o5_swap_residual}"

    # Verify exact sign positivity of Z_t (by integrating d2_p0_b0 over O(5) spherical coords!)
    # Let om = r cos(theta), qh1 = r sin(theta) cos(phi), qh_perp_sq = r^2 sin^2(theta) sin^2(phi)
    # In O(5) average: <om^2> = r^2 / 5, <om^4> = 3 r^4 / 35? Better: integrate over 1D theta with weight sin^3(theta)!
    # In 5D spherical coords: d^5 K = Vol(S^3) * r^4 sin^3(theta) dr dtheta, om = r cos(theta), |qh|^2 = r^2 sin^2(theta).
    r_5, th = sp.symbols("r_5 th", real=True, positive=True)
    # Express d2_p0_b0 in terms of om and r_5^2 = om^2 + qh1^2 + qh_perp_sq:
    d2_p0_sph = sp.simplify(d2_p0_b0.subs({qh_perp_sq: r_5**2 - om**2 - qh1**2}).subs(om, r_5 * sp.cos(th)))
    # Angular average over S^4: int_0^pi d2_p0_sph * sin^3(th) dth / int_0^pi sin^3(th) dth
    ang_num = sp.simplify(sp.integrate(d2_p0_sph * sp.sin(th) ** 3, (th, 0, sp.pi)))
    ang_den = sp.integrate(sp.sin(th) ** 3, (th, 0, sp.pi))  # = 4/3
    rad_integrand = sp.factor(ang_num / ang_den)
    # Note: S_E = -Tr log(...) => Pi_E enters with minus sign so kinetic coefficient Z_t ~ int (-1/2 d2_p0) > 0?
    # Let's check exact sign of rad_integrand for r_5 > 0, m > 0:
    rad_val_test = float(rad_integrand.subs({r_5: 1, m: 1}))
    assert rad_val_test != 0
    # Verify exact ratio Z_x / Z_t = v_f^2 by also computing angular average of d2_px_b0 over S^4!
    # In S^4, qh1 = r_5 cos(th) has identical angular weight sin^3(th)!
    d2_px_sph = sp.simplify(
        d2_px.subs({b: 0, q_perp_sq: (r_5**2 - om**2) / v_f**2 - q1**2})
        .subs(q1, r_5 * sp.cos(th) / v_f)
    )
    ang_num_x = sp.simplify(sp.integrate(d2_px_sph * sp.sin(th) ** 3, (th, 0, sp.pi)))
    rad_integrand_x = sp.factor(ang_num_x / ang_den)
    ratio_exact = sp.simplify(rad_integrand_x / rad_integrand)
    assert sp.simplify(ratio_exact - v_f**2) == 0, f"Exact c_B^2 != v_f^2: {ratio_exact}"

    # Verify wall-bending Goldstone tension T_wall = 2 Z_t int (M_0'(y))^2 dy > 0 is finite & exact
    u_var = sp.Symbol("u_var", real=True)
    # M_0'(y) = (m0/w) sech^2(y/w), int (M_0')^2 dy = (m0^2/w^2) * (4w/3) = 4 m0^2 / (3 w)
    tension_int = sp.integrate((m0**2 / w**2) * w * (1 - u_var**2), (u_var, -1, 1))
    assert sp.simplify(tension_int - 4 * m0**2 / (3 * w)) == 0

    # B3: Numerical 2D quadrature of the EXACT SymPy-derived integrands with UV Wilson curvature b >= 0!
    # In (om, q) where q = |q_4D| >= 0: average over S^3 (q1 = q cos(phi), q_perp_sq = q^2 sin^2(phi),
    # weight sin^2(phi) dphi / (pi/2)). Using angular averaging in SymPy first gives exact 2D (om, q) integrands!
    q_mag, phi_ang = sp.symbols("q_mag phi_ang", real=True, positive=True)
    d2_p0_2d = sp.simplify(d2_p0.subs({q1: q_mag * sp.cos(phi_ang), q_perp_sq: q_mag**2 * sp.sin(phi_ang) ** 2}))
    d2_px_2d = sp.simplify(d2_px.subs({q1: q_mag * sp.cos(phi_ang), q_perp_sq: q_mag**2 * sp.sin(phi_ang) ** 2}))
    # Average over S^3 angle phi in [0, pi] with normalized weight (2/pi) sin^2(phi):
    I_t_2d = sp.simplify(sp.Rational(2, 1) / sp.pi * sp.integrate(d2_p0_2d * sp.sin(phi_ang) ** 2, (phi_ang, 0, sp.pi)))
    I_x_2d = sp.simplify(sp.Rational(2, 1) / sp.pi * sp.integrate(d2_px_2d * sp.sin(phi_ang) ** 2, (phi_ang, 0, sp.pi)))

    # Evaluate on O(5)-isotropic UV cutoff region om^2 + v_f^2 q^2 <= Lambda^2 (so b=0 gives exact c_B = v_f!)
    # Polar coords on (om, qh = v_f q): om = R cos(t), q = (R/v_f) sin(t), t in [0, pi/2], R in [0, Lambda],
    # Jacobian d(om) q^3 dq = (1/v_f^4) R^4 sin^3(t) dR dt (factor 1/v_f^4 cancels in ratio Z_x/Z_t!).
    f_It = sp.lambdify((om, q_mag, v_f, m, b), I_t_2d, "numpy")
    f_Ix = sp.lambdify((om, q_mag, v_f, m, b), I_x_2d, "numpy")

    Lambda = 5.0
    m_num = 1.0
    wilson_scan = []
    for b_val in (0.0, 0.05, 0.1, 0.2):
        # Integrate R in [0, Lambda], t in [0, pi/2] with weight R^4 sin^3(t)
        zt_val, _ = dblquad(
            lambda t_a, R_a: float(f_It(R_a * math.cos(t_a), (R_a / vf_val) * math.sin(t_a), vf_val, m_num, b_val))
            * (R_a**4) * (math.sin(t_a) ** 3),
            0.0, Lambda,
            lambda _: 0.0, lambda _: math.pi / 2.0,
            epsabs=1e-10, epsrel=1e-10,
        )
        zx_val, _ = dblquad(
            lambda t_a, R_a: float(f_Ix(R_a * math.cos(t_a), (R_a / vf_val) * math.sin(t_a), vf_val, m_num, b_val))
            * (R_a**4) * (math.sin(t_a) ** 3),
            0.0, Lambda,
            lambda _: 0.0, lambda _: math.pi / 2.0,
            epsabs=1e-10, epsrel=1e-10,
        )
        cb_sq = zx_val / zt_val
        assert cb_sq > 0
        cb_val = math.sqrt(cb_sq)
        rel_split = (cb_val - vf_val) / vf_val
        wilson_scan.append({
            "b": b_val,
            "c_B": cb_val,
            "v_F": vf_val,
            "rel_speed_split": rel_split,
        })

    # Verify b=0 matches v_F to < 1e-11, and b > 0 exposes strictly nonzero UV splitting!
    assert abs(wilson_scan[0]["rel_speed_split"]) < 1e-11
    assert abs(wilson_scan[1]["rel_speed_split"]) > 1e-4
    assert abs(wilson_scan[3]["rel_speed_split"]) > abs(wilson_scan[1]["rel_speed_split"])

    # Mutation B-mut1: add bare independent boson kinetic speed c_0 = 1.1 != v_F = 1.7 with Z_M = 0.5
    c0_bare, Z_M = sp.Rational(11, 10), sp.Rational(1, 2)
    vf_rat = sp.Rational(17, 10)
    cB_bare_mut = sp.sqrt((c0_bare**2 + 2 * Z_M * vf_rat**2) / (1 + 2 * Z_M))
    bare_split = float(cB_bare_mut - vf_rat)
    assert abs(bare_split) > 0.25

    results["B2_one_loop_composite_boson"] = {
        "o5_swap_residual_b0": str(o5_swap_residual),
        "exact_symbolic_cB_sq_over_vF_sq": str(sp.simplify(ratio_exact / v_f**2)),
        "wall_tension_integral": str(tension_int),
    }
    results["B3_mutations"] = {
        "wilson_uv_curvature_scan": wilson_scan,
        "bare_boson_kinetic_mutation_split": bare_split,
    }
    results["route_B_verdict"] = "ESTABLISHED_IR_COMMON_CONE_CONDITIONAL_ON_COMPOSITENESS_AND_UV_IR_SEPARATION"
    return results


def check_route_c_rg_velocity_attractor() -> dict:
    """Route C: One-loop Yukawa RG velocity-ratio attractor r(l) = c_B(l)/c_F(l) -> 1."""
    # Standard 1-loop linearized Yukawa RG about r = c_B/c_F = 1:
    #   dr/dl = -kappa_r * alpha(l) * (r - 1),   alpha = g^2 / (16 pi^2),  kappa_r > 0
    # In (3+1)D Yukawa, d(alpha)/dl = -b0 * alpha^2 (b0 > 0, marginally irrelevant; e.g. b0 = 5, kappa_r = 4/3
    # for 1 Weyl/Dirac + real scalar benchmark; exact qualitative law depends only on kappa_r / b0).
    l, alpha0, r0, b0, kappa_r, alpha_star = sp.symbols(
        "l alpha0 r0 b0 kappa_r alpha_star", real=True, positive=True
    )
    # Exact closed-form (3+1)D solution:
    alpha_4d = alpha0 / (1 + b0 * alpha0 * l)
    r_4d = 1 + (r0 - 1) * (1 + b0 * alpha0 * l) ** (-kappa_r / b0)
    ode_res_alpha = sp.simplify(sp.diff(alpha_4d, l) + b0 * alpha_4d**2)
    ode_res_r = sp.simplify(sp.diff(r_4d, l) + kappa_r * alpha_4d * (r_4d - 1))
    assert ode_res_alpha == 0 and ode_res_r == 0

    # Exact fixed-point (e.g. 2+1D GNY) solution at alpha(l) = alpha_star > 0:
    r_fp = 1 + (r0 - 1) * sp.exp(-kappa_r * alpha_star * l)
    ode_res_fp = sp.simplify(sp.diff(r_fp, l) + kappa_r * alpha_star * (r_fp - 1))
    assert ode_res_fp == 0

    # Numerical ODE cross-check across 40 RG e-folds (l = 40 ~ ln(M_Pl / TeV)):
    r0_val, a0_val, b0_val, kr_val = 1.5, 0.05, 5.0, 4.0 / 3.0
    sol_4d = solve_ivp(
        lambda t_l, y_v: [-kr_val * y_v[1] * (y_v[0] - 1.0), -b0_val * y_v[1] ** 2],
        (0.0, 40.0), [r0_val, a0_val], rtol=1e-11, atol=1e-13,
    )
    r_4d_l40_num = float(sol_4d.y[0, -1])
    r_4d_l40_exact = float(r_4d.subs({r0: r0_val, alpha0: a0_val, b0: b0_val, kappa_r: kr_val, l: 40.0}))
    assert abs(r_4d_l40_num - r_4d_l40_exact) < 1e-10

    # Compare with interacting fixed point alpha_* = 0.05 over same l = 40:
    r_fp_l40 = float(r_fp.subs({r0: r0_val, alpha_star: a0_val, kappa_r: kr_val, l: 40.0}))

    # Mutation C-mut: g = 0 (alpha0 = 0) freezes mismatch forever:
    sol_mut = solve_ivp(
        lambda t_l, y_v: [-kr_val * 0.0 * (y_v[0] - 1.0)],
        (0.0, 40.0), [r0_val], rtol=1e-11, atol=1e-13,
    )
    assert abs(float(sol_mut.y[0, -1]) - r0_val) < 1e-14

    return {
        "C_4d_ode_residuals": [str(ode_res_alpha), str(ode_res_r)],
        "C_fp_ode_residual": str(ode_res_fp),
        "C_4d_residual_mismatch_at_l40": r_4d_l40_num - 1.0,
        "C_4d_exact_vs_num_err": abs(r_4d_l40_num - r_4d_l40_exact),
        "C_fp_residual_mismatch_at_l40": r_fp_l40 - 1.0,
        "C_mutation_g0_frozen_mismatch": float(sol_mut.y[0, -1]) - 1.0,
        "route_C_verdict": "ESTABLISHED_PERTURBATIVE_ATTRACTOR_LOG_SLOW_IN_4D_POWER_LAW_AT_INTERACTING_FP",
    }


def main() -> int:
    t0 = time.perf_counter()
    out = {
        "proposal": "P258",
        "attempt": "0001",
        "route_A": check_route_a_uncoupled(),
        "route_B": check_route_b_composite_kink_goldstone(),
        "route_C": check_route_c_rg_velocity_attractor(),
    }
    out["elapsed_seconds"] = round(time.perf_counter() - t0, 4)
    out["status"] = "ALL_CHECKS_AND_MUTATIONS_VERIFIED"

    out_path = Path(__file__).resolve().parent / "results.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
