#!/usr/bin/env python3
"""
P269: conditional one-loop custodial symmetry and assumed conformal-RG controls.

Part 1 derives the Collins integrals (Gaussian 1/2, exponential 1/4, rational 1/3).
Part 2 preserves the exact Wess-Zumino kernel cancellation, evaluates the full
two-leg Leibniz derivative for Gaussian and rational cutoffs, and retains both
the fermion and mass-dependent trilinear terms in the component-cutoff mutation.
Absolute soft shifts use the Collins normalization including its universal term:
Delta_c=-gY^2 I_raw/(4 pi^3). The Gaussian 1e-6 soft benchmark is about 1.97e-17.
Part 3 uses the charge-weighted five-Weyl-plus-photon one-loop speed system,
not a common fermion speed. Its conformal trajectories assume gamma_* and eta_A:
they are a phenomenological fixed-point template, not a derived microscopic CFT.
All numerical masses and momenta in Part 2 are in units Lambda=1.
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

# Override inherited settings before importing numerical libraries.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import scipy.integrate as spi
import scipy.linalg as spl
import scipy.special as sps
import sympy as sp


# =============================================================================
# PART 1: EXACT MULTI-REGULATOR COLLINS OBSTRUCTION & DUAL-KINETIC BASELINE
# =============================================================================

def run_collins_baseline() -> dict:
    print("=" * 78)
    print("PART 1: MULTI-REGULATOR COLLINS OBSTRUCTION & P267 DUAL-KINETIC BASELINE")
    print("=" * 78)
    x = sp.symbols("x", real=True, positive=True)
    regulators = {
        "gaussian": sp.exp(-(x**2)),
        "exponential": sp.exp(-x),
        "rational_pv": 1 / (1 + x**2),
    }
    expected_I = {
        "gaussian": sp.Rational(1, 2),
        "exponential": sp.Rational(1, 4),
        "rational_pv": sp.Rational(1, 3),
    }
    gY_val = 0.01
    reg_out = {}
    for name, fx in regulators.items():
        dfx = sp.diff(fx, x)
        I_val = sp.simplify(sp.integrate(x * (dfx**2), (x, 0, sp.oo)))
        assert I_val == expected_I[name]
        # Collins et al., gr-qc/0403053v4 Eq. (A.2), also used by P267:
        # xi = g_Y^2*(1+2*I_f)/(6*pi^2), Delta_c=xi/4. The universal
        # term cannot be dropped: the old formula agreed only for the Gaussian.
        xi_val = gY_val**2 * (1 + 2 * float(I_val)) / (6 * math.pi**2)
        dc_val = 0.25 * xi_val
        reg_out[name] = {
            "I_f_exact": str(I_val),
            "I_f_float": float(I_val),
            "xi_at_gY_001": xi_val,
            "Delta_c_at_gY_001": dc_val,
        }
        print(f"  [{name:11s}] I_f = {str(I_val):4s} | xi(0.01) = {xi_val:.6e} | Delta_c(0.01) = {dc_val:.6e} (UV-cutoff independent!)")

    # Exact replay of P267 Gaussian Collins benchmark:
    assert abs(reg_out["gaussian"]["Delta_c_at_gY_001"] - 8.44343e-7) < 1e-11

    # Dual-kinetic mixing identity from P267:
    ZA, ZF, cA2, vF2 = sp.symbols("Z_A Z_F c_A2 v_F2", real=True, positive=True)
    c_gam2 = (ZA * cA2 + ZF * vF2) / (ZA + ZF)
    diff_id = sp.simplify((c_gam2 - vF2) - (ZA / (ZA + ZF)) * (cA2 - vF2))
    assert diff_id == 0
    print("  [Dual-Kinetic] Exact P267 identity c_gamma^2 - v_F^2 = [Z_A/(Z_A+Z_F)](c_A^2 - v_F^2) verified.")

    return {
        "regulators": reg_out,
        "dual_kinetic_identity_verified": True,
        "collins_gaussian_benchmark_Delta_c": reg_out["gaussian"]["Delta_c_at_gY_001"],
    }


# =============================================================================
# PART 2: MECHANISM A -- GROOT NIBBELINK-POSPELOV CUSTODIAL N=1 SUSY
# =============================================================================

def run_custodial_susy_mechanism() -> dict:
    print("\n" + "=" * 78)
    print("PART 2: MECHANISM A -- CUSTODIAL N=1 WESS-ZUMINO SUSY & SOFT BREAKING")
    print("=" * 78)
    p0, q0, qx, qy, qz, px, py, pz = sp.symbols("p0 q0 qx qy qz px py pz", real=True)
    r, m, ms = sp.symbols("r m m_s", real=True, positive=True)

    r_p2 = px**2 + py**2 + pz**2
    r_plus2 = (px + qx / 2) ** 2 + (py + qy / 2) ** 2 + (pz + qz / 2) ** 2
    r_minus2 = (px - qx / 2) ** 2 + (py - qy / 2) ** 2 + (pz - qz / 2) ** 2
    p2_plus = (p0 + q0 / 2) ** 2 + r_plus2
    p2_minus = (p0 - q0 / 2) ** 2 + r_minus2
    q2 = q0**2 + qx**2 + qy**2 + qz**2

    # Equal-denominator WZ kernels: regulate the quadratic Kahler AND mass
    # terms with K=1/f (W_mass=m*Phi2*K*Phi3); keep W_cubic local. The soft
    # scalar quadratic term also carries K, so m_s^2=m^2+m_soft^2 in D_s.
    # A Kahler-only regulator with an unmodified local mass has different
    # momentum-dependent masses and is NOT the massive model audited here.
    K_F = -(p0**2 + r_p2 - q2 / 4) / ((p2_plus + m**2) * (p2_minus + m**2))
    K_Q_susy = sp.Rational(1, 2) * (1 / (p2_plus + m**2) + 1 / (p2_minus + m**2))
    K_T_susy = -(m**2) / ((p2_plus + m**2) * (p2_minus + m**2))
    K_WZ = sp.simplify(K_F + K_Q_susy + K_T_susy)
    K_WZ_expected = q2 / (2 * (p2_plus + m**2) * (p2_minus + m**2))
    assert sp.simplify(K_WZ - K_WZ_expected) == 0
    print("  [2.1] EXACT N=1 SUSY identity verified: K_F + K_Q + K_T == (q^2 / 2) / ((p+^2 + m^2)(p-^2 + m^2))")

    # Verify pointwise vanishing of (d^2/dq0^2 - (1/3) nabla_q^2)[F_cut(q_vec) * K_WZ] at q=0 for ARBITRARY f(r):
    Fcut = sp.Function("f")(sp.sqrt(r_plus2)) * sp.Function("f")(sp.sqrt(r_minus2))
    expr_susy = Fcut * K_WZ_expected
    d2_t = sp.diff(expr_susy, q0, 2).subs({q0: 0, qx: 0, qy: 0, qz: 0, px: r, py: 0, pz: 0})
    d2_s = sum(
        sp.diff(expr_susy, qi, 2).subs({q0: 0, qx: 0, qy: 0, qz: 0, px: r, py: 0, pz: 0}) for qi in (qx, qy, qz)
    ) / 3
    susy_pointwise_diff = sp.simplify(d2_t - d2_s)
    assert susy_pointwise_diff == 0
    print("  [2.2] Pointwise (d^2/dq0^2 - (1/3) nabla_q^2)[F_cut * K_WZ]|_{q=0} == 0 for ALL f(|p|/Lambda) and ALL m >= 0!")

    # 2. Exact soft-SUSY-breaking integral (m_f = m, m_s^2 = m^2 + m_soft^2):
    K_soft = (
        K_F
        + sp.Rational(1, 2) * (1 / (p2_plus + ms**2) + 1 / (p2_minus + ms**2))
        - (m**2) / ((p2_plus + ms**2) * (p2_minus + ms**2))
    )
    K0_s = sp.simplify(K_soft.subs({q0: 0, qx: 0, qy: 0, qz: 0, px: r, py: 0, pz: 0}))
    I_K0_s = sp.simplify(sp.integrate(K0_s, (p0, -sp.oo, sp.oo)))
    d2_t_s = sp.diff(K_soft, q0, 2).subs({q0: 0, qx: 0, qy: 0, qz: 0, px: r, py: 0, pz: 0})
    d2_s_s = sum(
        sp.diff(K_soft, qi, 2).subs({q0: 0, qx: 0, qy: 0, qz: 0, px: r, py: 0, pz: 0}) for qi in (qx, qy, qz)
    ) / 3
    I_Kd_s = sp.simplify(sp.integrate(sp.simplify(d2_t_s - d2_s_s), (p0, -sp.oo, sp.oo)))

    # Verify exact cancellation of both I_K0_s and I_Kd_s when ms == m:
    assert sp.simplify(I_K0_s.subs(ms, m)) == 0
    assert sp.simplify(I_Kd_s.subs(ms, m)) == 0

    # Integrate p0 analytically, then evaluate differences without subtracting
    # nearly equal O(1) numbers when m_soft^2 << m_f^2.
    Ef, Es = sp.sqrt(r**2 + m**2), sp.sqrt(r**2 + ms**2)
    I0_exact = sp.pi * (1 / Es - 1 / Ef - m**2 / 2 * (1 / Es**3 - 1 / Ef**3))
    Id_exact = sp.pi * (
        ms**2 / (4 * Es**5)
        + m**2 * (2 * r**2 - 3 * ms**2) / (24 * Es**7)
        - m**2 * (8 * r**2 + 3 * m**2) / (24 * Ef**7)
    )
    assert sp.simplify(I_K0_s - I0_exact) == 0
    assert sp.simplify(I_Kd_s - Id_exact) == 0
    # r^2*Id=P'; integrating by parts removes the near-cancelling IR
    # Lorentz-invariant contribution before binary64 quadrature.
    P_exact = sp.pi * r**3 / 24 * (
        2 * (1 / Es**3 - 1 / Ef**3) - m**2 * (1 / Es**5 - 1 / Ef**5)
    )
    assert sp.simplify(sp.diff(P_exact, r) - r**2 * Id_exact) == 0

    # F(q)=f(|p+q/2|)f(|p-q/2|), grad_q F(0)=0. Both legs contribute:
    # H_f=-(1/3) lap_q F(0)=-(f f''+2 f f'/r-f'^2)/6 (Lambda=1).
    radial_f = sp.Function("f")(r)
    H_general = -(radial_f * sp.diff(radial_f, r, 2)
                  + 2 * radial_f * sp.diff(radial_f, r) / r
                  - sp.diff(radial_f, r)**2) / 6
    H_direct = -sum(
        sp.diff(Fcut, qi, 2).subs(
            {qx: 0, qy: 0, qz: 0, px: r, py: 0, pz: 0}
        ) for qi in (qx, qy, qz)
    ) / 3
    assert sp.simplify(H_direct - H_general) == 0
    cutoffs = {
        "gaussian": (sp.exp(-r**2), sp.exp(-2 * r**2), sp.Rational(1, 2)),
        "rational_pv": (
            1 / (1 + r**2), (3 + r**2) / (3 * (1 + r**2)**4), sp.Rational(1, 3)
        ),
    }
    mf_bench = 1e-4
    soft_values = [0.0, 1e-6, 5e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1]

    def radial_quad(integrand, scales: list[float]) -> tuple[float, float]:
        cuts = sorted({0.0, 1.0, *(min(1.0, 10 * scale) for scale in scales)})
        values, errors = [], []
        for a, b in zip(cuts, [*cuts[1:], math.inf]):
            value, error = spi.quad(
                integrand, a, b, limit=200, epsabs=1e-16, epsrel=2e-10
            )
            values.append(value)
            errors.append(error)
        return math.fsum(values), math.fsum(errors)

    regulator_out = {}
    for name, (fx, H_expected, I_f) in cutoffs.items():
        H_expr = sp.simplify(H_general.subs(radial_f, fx).doit())
        assert sp.simplify(H_expr - H_expected) == 0
        f2_num = sp.lambdify(r, fx**2, "math")
        derivative_f2_num = sp.lambdify(r, sp.diff(fx**2, r), "math")
        H_num = sp.lambdify(r, H_expr, "math")

        def fermion_integrand(rv: float) -> float:
            a = rv**2 + mf_bench**2
            I0_F = -math.pi * (mf_bench**2 + 2 * rv**2) / (2 * a**1.5)
            Id_F = -math.pi * mf_bench**2 * (8 * rv**2 + 3 * mf_bench**2) / (24 * a**3.5)
            return rv**2 * (H_num(rv) * I0_F + f2_num(rv) * Id_F)

        ref, ref_error = radial_quad(fermion_integrand, [mf_bench])
        # The radial p0-first kernel retains Collins's universal contact term:
        # lim_m->0 I_F=-pi*(1+2*I_f)/6. Therefore the SAME loop prefactor
        # -gY^2/(4*pi^3) gives Delta_c=gY^2*(1+2*I_f)/(24*pi^2) for every f.
        ref_limit = -math.pi * (1 + 2 * float(I_f)) / 6
        assert abs(ref - ref_limit) < 1e-5
        shift_prefactor = -0.01**2 / (4 * math.pi**3)
        dc_collins = shift_prefactor * ref_limit

        def eval_raw_soft_integral(
            msoft: float, gaussian_shortcut: bool = False, integrate_by_parts: bool = True
        ):
            d = msoft**2

            def integrand(rv: float) -> float:
                a = rv**2 + mf_bench**2
                ell = math.log1p(d / a)
                I0 = math.pi / math.sqrt(a) * (
                    math.expm1(-0.5 * ell)
                    - mf_bench**2 / (2 * a) * math.expm1(-1.5 * ell)
                )
                H = f2_num(rv) if gaussian_shortcut else H_num(rv)
                if integrate_by_parts:
                    P = math.pi * rv**3 / (24 * a**1.5) * (
                        2 * math.expm1(-1.5 * ell)
                        - mf_bench**2 / a * math.expm1(-2.5 * ell)
                    )
                    return rv**2 * H * I0 - derivative_f2_num(rv) * P
                N0 = mf_bench**2 * (8 * rv**2 + 3 * mf_bench**2)
                Id = math.pi / (24 * a**3.5) * (
                    N0 * math.expm1(-3.5 * ell)
                    + d * (6 * rv**2 + 9 * mf_bench**2 + 6 * d) * math.exp(-3.5 * ell)
                )
                return rv**2 * (H * I0 + f2_num(rv) * Id)

            return radial_quad(integrand, [mf_bench, math.sqrt(mf_bench**2 + d)])

        scan = []
        for msoft in soft_values:
            raw, error = eval_raw_soft_integral(msoft)
            ratio = raw / ref_limit
            dc = shift_prefactor * raw
            dc_error = abs(shift_prefactor) * error
            scan.append({
                "m_soft_over_Lambda": msoft,
                "raw_integral": raw,
                "Delta_c_over_Delta_c_Collins": ratio,
                "Delta_c_at_gY_001": dc,
                "Delta_c_quad_error_estimate": dc_error,
            })
            print(f"  [{name}, m_soft/Lambda={msoft:.1e}] ratio={ratio:+.7e}, Delta_c={dc:+.7e}")
        assert scan[0]["raw_integral"] == 0.0
        assert scan[1]["Delta_c_at_gY_001"] + scan[1]["Delta_c_quad_error_estimate"] < 1e-15
        assert scan[2]["Delta_c_at_gY_001"] + scan[2]["Delta_c_quad_error_estimate"] < 1e-15
        assert scan[3]["Delta_c_at_gY_001"] > 1e-15
        assert scan[-1]["Delta_c_at_gY_001"] > 1e-8

        raw_decoupled, _ = eval_raw_soft_integral(100.0)
        ratio_decoupled = raw_decoupled / ref_limit
        assert abs(ratio_decoupled - 1.0) < 1e-2

        # M1b changes ONLY K_Q's two-leg cutoff to f(r)^2. K_F and K_T
        # retain F(q). Since D K_total(0)=0, the residue is H*(K_F0+K_T0)
        # = -pi*H/E after p0 integration, including the O(m^2) K_T term.
        def mutant_F(rv: float) -> float:
            a = rv**2 + mf_bench**2
            return -math.pi * rv**2 * H_num(rv) * (mf_bench**2 + 2 * rv**2) / (2 * a**1.5)

        def mutant_T(rv: float) -> float:
            return -math.pi * mf_bench**2 * rv**2 * H_num(rv) / (2 * (rv**2 + mf_bench**2)**1.5)

        raw_F, err_F = radial_quad(mutant_F, [mf_bench])
        raw_T, err_T = radial_quad(mutant_T, [mf_bench])
        raw_mutant, err_mutant = radial_quad(
            lambda rv: -math.pi * rv**2 * H_num(rv) / math.sqrt(rv**2 + mf_bench**2),
            [mf_bench],
        )
        assert abs(raw_mutant - math.fsum([raw_F, raw_T])) < 1e-13
        ratio_mutant = raw_mutant / ref_limit
        assert ratio_mutant > 0.69
        shortcut_raw, _ = eval_raw_soft_integral(1e-4, gaussian_shortcut=True)
        correct_raw = scan[4]["raw_integral"]
        direct_raw, direct_error = eval_raw_soft_integral(1e-4, integrate_by_parts=False)
        assert abs(direct_raw - correct_raw) < 1e-13
        shortcut_relative_error = abs((shortcut_raw - correct_raw) / correct_raw)
        if name == "rational_pv":
            assert shortcut_relative_error > 0.01
        regulator_out[name] = {
            "H_f_exact_Lambda1": str(H_expr),
            "Collins_Delta_c_at_gY_001": dc_collins,
            "pure_fermion_raw_integral": ref,
            "pure_fermion_massless_limit_exact": str(-sp.pi * (sp.Rational(1, 6) + I_f / 3)),
            "pure_fermion_quad_error_estimate": ref_error,
            "soft_breaking_scan": scan,
            "mutation_M1a_msoft_over_Lambda": 100.0,
            "mutation_M1a_decoupled_superpartner_ratio": ratio_decoupled,
            "mutation_M1b": {
                "fermion_raw_integral": raw_F,
                "trilinear_mass_raw_integral": raw_T,
                "trilinear_mass_quad_error_estimate": err_T,
                "trilinear_mass_contribution_over_Collins": raw_T / ref_limit,
                "full_raw_integral": raw_mutant,
                "full_ratio_over_Collins": ratio_mutant,
                "raw_quad_error_estimate": err_mutant,
                "component_quad_error_estimate": err_F + err_T,
            },
            "gaussian_shortcut_relative_error_at_msoft_1e_minus4": shortcut_relative_error,
            "direct_vs_integrated_by_parts_difference_at_msoft_1e_minus4": direct_raw - correct_raw,
            "direct_quad_error_estimate_at_msoft_1e_minus4": direct_error,
        }
        print(f"  [{name}] M1a={ratio_decoupled:.8f}, M1b={ratio_mutant:.8f}, M1b K_T/Collins={raw_T/ref_limit:.7e}")

    return {
        "scope": "one-loop specified kernels; Delta_c=-gY^2*I_raw/(4*pi^3), including the universal Collins term",
        "quadratic_regulation": "K multiplies Kahler, supersymmetric mass and soft scalar quadratic terms; cubic superpotential is local",
        "exact_WZ_cancellation_verified": True,
        "two_leg_Leibniz_identity_verified": True,
        "mf_over_Lambda_benchmark": mf_bench,
        "regulators": regulator_out,
        "quadrature_error_scope": "QUADPACK estimates only, not rigorous enclosures or model errors",
    }


# =============================================================================
# PART 3: MECHANISM B -- INTERACTING CONFORMAL IR FIXED POINT VS WEAK RG
# =============================================================================

def run_conformal_rg_mechanism() -> dict:
    print("\n" + "=" * 78)
    print("PART 3: MECHANISM B -- INTERACTING CONFORMAL IR FIXED POINT VS WEAK RG")
    print("=" * 78)
    # Linearize the Dirac QED speed beta functions of Anber--Donoghue,
    # arXiv:1110.0132 Eq. (1): fermion coefficient 16/3, photon 8/3.
    # A Weyl loop contributes half a Dirac photon loop, while an external
    # Weyl self-energy has the same coefficient as one Dirac chirality.
    # t=ln(mu/Lambda), x_i=delta_i-delta_gamma:
    # d delta_i/dt=(e^2/16pi^2)*(16/3)*q_i^2*x_i
    # d delta_gamma/dt=-(e^2/16pi^2)*(4/3)*sum_i q_i^2*x_i.
    # s=-t: dx/ds=-(e^2/16pi^2)*M*x, de/ds=-b0*e^3/16pi^2.
    charges = np.array([1, 5, -7, -8, 9], dtype=float)
    q2 = charges**2
    assert np.sum(charges) == 0 and np.sum(charges**3) == 0
    b0 = (2 / 3) * float(np.sum(q2))
    a_f, a_gamma_weyl = 16 / 3, 4 / 3
    M = a_f * np.diag(q2) + a_gamma_weyl * np.outer(np.ones(5), q2)
    # D M D^-1 is symmetric positive definite: no ambiguous nonsymmetric eigensolve.
    D = np.abs(charges)
    C = a_f * np.diag(q2) + a_gamma_weyl * np.outer(D, D)
    assert np.allclose(D[:, None] * M / D[None, :], C)
    assert np.min(np.linalg.eigvalsh(C)) > 0
    dc_uv = 0.01**2 / (12 * math.pi**2)
    e0 = 0.1  # UV initial datum for this control, not an inferred IR datum.
    L = 19 * math.log(10)
    running_factor = 1 + b0 * e0**2 * L / (8 * math.pi**2)
    tau = math.log(running_factor) / (2 * b0)
    normalized_initial = np.r_[np.ones(5), 0.0]  # five fermions then photon

    def rhs_weak(s, y):
        x = y[:5] - y[5]
        pref = y[6]**2 / (16 * math.pi**2)
        dfermions = -pref * a_f * q2 * x
        dphoton = pref * a_gamma_weyl * float(q2 @ x)
        return np.r_[dfermions, dphoton, -b0 * y[6]**3 / (16 * math.pi**2)]

    sol_weak = spi.solve_ivp(
        rhs_weak, [0.0, L], np.r_[normalized_initial, e0], rtol=2e-12, atol=1e-14
    )
    assert sol_weak.success
    final = sol_weak.y[:, -1]
    x_exact = (spl.expm(-tau * C) @ D) / D
    x_numerical = final[:5] - final[5]
    assert np.max(np.abs(x_numerical - x_exact)) < 2e-11
    assert abs(final[6] - e0 / math.sqrt(running_factor)) < 1e-12
    # Exact invariant sum delta_i + 4 delta_gamma; a common shift is a null mode.
    invariant_error = abs(float(np.sum(final[:5]) + 4 * final[5]) - 5.0)
    assert invariant_error < 1e-12
    assert np.max(np.abs(rhs_weak(0.0, np.r_[np.ones(6), e0])[:6])) == 0
    assert np.ptp(x_exact) > 0.1  # common UV fermion speeds do NOT remain common
    assert np.min(x_exact * dc_uv) > 1e-8
    weak_rows = []
    for i, charge in enumerate(charges):
        weak_rows.append({
            "charge": int(charge),
            "q_squared": int(q2[i]),
            "fermion_speed_offset_IR": float(final[i] * dc_uv),
            "fermion_minus_photon_IR": float(x_exact[i] * dc_uv),
            "retained_initial_mismatch_fraction": float(x_exact[i]),
        })
        print(f"  [Weak q={charge:+.0f}] retained={x_exact[i]:.8f}, c_i-c_gamma={x_exact[i]*dc_uv:.8e}")
    weak_result = {
        "scope": "linear-in-speed-mismatch, one-loop, massless anomaly-free U(1); no thresholds or other interactions",
        "coefficient_source": "https://arxiv.org/html/1110.0132v1#S2.E1",
        "fermion_coefficient": a_f,
        "photon_coefficient_per_Weyl": a_gamma_weyl,
        "charges": [int(q) for q in charges],
        "sum_q_squared": int(np.sum(q2)),
        "b0": b0,
        "e_UV": e0,
        "e_IR": float(e0 / math.sqrt(running_factor)),
        "decades": 19,
        "initial_fermion_speed_offsets": [dc_uv] * 5,
        "initial_photon_speed_offset": 0.0,
        "photon_speed_offset_IR": float(final[5] * dc_uv),
        "species": weak_rows,
        "max_mismatch_IR": float(np.max(x_exact) * dc_uv),
        "min_mismatch_IR": float(np.min(x_exact) * dc_uv),
        "speed_matrix": M.tolist(),
        "mismatch_matrix_eigenvalues": np.linalg.eigvalsh(C).tolist(),
        "integrated_loop_time_tau": tau,
        "normalized_ODE_vs_matrix_max_error": float(np.max(np.abs(x_numerical - x_exact))),
        "normalized_weighted_invariant_error": invariant_error,
        "max_UV_q2_e2_over_16pi2": float(np.max(q2) * e0**2 / (16 * math.pi**2)),
        "UV_sum_q2_e2_over_16pi2": float(np.sum(q2) * e0**2 / (16 * math.pi**2)),
    }

    # Assumed phenomenological fixed-point model, NOT a microscopic 4D CFT
    # derivation or a fixed point of the preceding IR-free five-Weyl theory.
    # dg/ds=.5*g^3*(1-g^2), dJ/ds=g^2, delta(s)=delta(0)*exp(-gamma_* J).
    # For u=g^2, v=1/u-1: v=W(v0*exp(v0-s)), J=s+v-v0.
    g0, v0 = 0.8, 1 / 0.8**2 - 1

    def exposure(s: float) -> float:
        return s + float(sps.lambertw(v0 * math.exp(v0 - s)).real) - v0

    def rhs_conf(s, y):
        g = y[0]
        return [0.5 * g**3 * (1 - g**2), g**2]

    sol_conf = spi.solve_ivp(rhs_conf, [0, L], [g0, 0.0], rtol=2e-12, atol=1e-13)
    assert sol_conf.success
    J = exposure(L)
    assert abs(float(sol_conf.y[1, -1]) - J) < 2e-10
    conformal_scan = []
    for gamma_star in [0.25, 0.50, 1.00, 1.50]:
        factor = math.exp(-gamma_star * J)
        required_o1 = math.log(0.1 / 1e-15) / gamma_star
        required_col = math.log(dc_uv / 1e-15) / gamma_star
        # J=ln(v0/v) implies s(J)=J+v0*(1-exp(-J)): exact crossing,
        # including the approach-to-fixed-point delay, without a root solve.
        trajectory_dec_o1 = (required_o1 - v0 * math.expm1(-required_o1)) / math.log(10)
        trajectory_dec_col = (required_col - v0 * math.expm1(-required_col)) / math.log(10)
        row = {
            "assumed_gamma_LV_star": gamma_star,
            "g_IR": float(sol_conf.y[0, -1]),
            "Delta_c_IR_from_0p1_19dec": 0.1 * factor,
            "Delta_c_IR_from_Collins_19dec": dc_uv * factor,
            "fixed_point_decades_from_0p1_to_1e15": required_o1 / math.log(10),
            "fixed_point_decades_from_Collins_to_1e15": required_col / math.log(10),
            "trajectory_decades_from_0p1_to_1e15": trajectory_dec_o1,
            "trajectory_decades_from_Collins_to_1e15": trajectory_dec_col,
        }
        conformal_scan.append(row)
        print(f"  [Assumed gamma*={gamma_star:.2f}] from 0.1={0.1*factor:.8e}, from Collins={dc_uv*factor:.8e}, trajectory decades={trajectory_dec_col:.5f}")
    assert conformal_scan[2]["Delta_c_IR_from_0p1_19dec"] < 1e-15
    assert conformal_scan[1]["Delta_c_IR_from_Collins_19dec"] < 1e-15

    # A SEPARATE assumed photon wavefunction scaling, with ZA=ZF(UV)=1.
    eta_A = 1.0
    Z_ratio = 1 / (1 + 10**(16 * eta_A))
    assert Z_ratio < 1e-15
    return {
        "weak_P267_5weyl_control": weak_result,
        "conformal_model_scope": "assumed beta(g), gamma_LV(g)=gamma_* g^2 and separate eta_A; no microscopic CFT constructed",
        "conformal_initial_g": g0,
        "conformal_integrated_g_squared_19dec": J,
        "conformal_exposure_ODE_vs_analytic_error": abs(float(sol_conf.y[1, -1]) - J),
        "conformal_fixed_point_scan": conformal_scan,
        "assumed_photon_eta_A": eta_A,
        "assumed_photon_ZA_and_initial_ZF": [1.0, 1.0],
        "conformal_dual_kinetic_16dec_ratio": Z_ratio,
    }


def main() -> None:
    t0 = time.perf_counter()
    results: dict[str, object] = {
        "part1_collins_baseline": run_collins_baseline(),
        "part2_custodial_susy": run_custodial_susy_mechanism(),
        "part3_conformal_rg": run_conformal_rg_mechanism(),
    }
    elapsed = time.perf_counter() - t0
    results["status"] = "PASS"
    out_path = Path(__file__).resolve().parent / "results.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nALL P269 ATTEMPT 0001 CHECKS PASSED in {elapsed:.3f} s -> {out_path}")


if __name__ == "__main__":
    main()
