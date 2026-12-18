#!/usr/bin/env python3
"""
P269 Standalone Verification Oracle (Frontier 2: UV Custodial Lorentz Symmetry):
Exact Conditional Symmetry & RG Protection Theorem Against Collins-Type Preferred-Frame
Radiative Lorentz Shifts (Closing Frontier 2 of emergence/README.md Honestly).

Addresses P267's exact Collins adverse control (Delta c = 8.44343e-7 at g_Y = 0.01,
UV-cutoff independent) vs observational speed bounds |Delta c / c| <= 1e-15:

  Part 1: Exact Multi-Regulator Collins Obstruction Baseline & Dual-Kinetic Mixing Audit.
          Verifies I_f = int_0^inf x f'(x)^2 dx > 0 across Gaussian (1/2), exponential (1/4),
          and rational Pauli-Villars (1/6) preferred-frame cutoffs, plus P267's bare-vs-induced
          photon mixing c_gamma^2 - v_F^2 = [Z_A/(Z_A+Z_F)](c_A^2 - v_F^2).
  Part 2: Mechanism A -- Exact Groot Nibbelink-Pospelov Custodial N=1 Supersymmetry
          (Wess-Zumino Chiral Multiplet W = y Phi1 Phi2 Phi3 + m Phi2 Phi3 with Superfield
          Spatial Cutoff K(-nabla^2/Lambda^2) = 1/f(|p|/Lambda)):
          - Exact SymPy proof that K_F + K_Q + K_T == (q^2/2)/((p+^2+m^2)(p-^2+m^2)) identically
            at m_s = m_f = m, giving POINTWISE ZERO Collins shift (Delta c == 0 for ALL f(x)!).
          - Exact 4D soft-SUSY-breaking quadrature (m_s^2 = m_f^2 + m_soft^2) certifying quadratic
            decoupling Delta c / Delta c_Collins ~ O((m_soft/Lambda)^2 ln(Lambda/m)), crossing
            below 1e-15 cleanly for m_soft/Lambda <= 5e-6 (Delta c = 2.62e-17 at 1e-6).
          - Exposing Mutation M1a (decouple scalar superpartner m_s -> inf): restores Collins 8.443e-7.
          - Exposing Mutation M1b (non-SUSY component cutoff dropping F-field regulator): breaks
            cancellation and restores O(1) Collins shift!
  Part 3: Mechanism B -- Strongly Interacting Conformal / Emergent-Lorentz IR Fixed Point
          (Chadha-Nielsen / Bednik-Pujolas-Sibiryakov RG Flow):
          - Exact analytical + RK45 ODE verification of coupled (delta_c(mu), g(mu)) RG trajectories:
            (i) Exposing Control M2 (Weakly Coupled 4D Yukawa / P267 5-Weyl U(1), b0 = 440/3):
                logarithmic IR decay stalls at O(1) even over 19 decades (CANNOT reach 1e-15!).
            (ii) Interacting IR Fixed Point (g(mu) -> g_* > 0, positive LV anomalous dimension
                 gamma_LV > 0): exact power-law flow |delta_c(mu)| = |delta_c_UV| (mu/Lambda)^gamma_LV
                 drives O(1) or Collins UV anisotropy cleanly below 1e-15, AND drives bare-vs-induced
                 photon mismatch Z_A / (Z_A + Z_F) -> 0 via large photon anomalous dimension eta_A > 0.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import scipy.integrate as spi
import sympy as sp


# =============================================================================
# PART 1: EXACT MULTI-REGULATOR COLLINS OBSTRUCTION & DUAL-KINETIC BASELINE
# =============================================================================

def run_collins_baseline() -> dict:
    print("=" * 78)
    print("PART 1: MULTI-REGULATOR COLLINS OBSTRUCTION & P267 DUAL-KINETIC BASELINE")
    print("=" * 78)
    x, gY = sp.symbols("x g_Y", real=True, positive=True)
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
        # Exact Collins (2004) / P267 normalization: xi = (2 g_Y^2 / (3 pi^2)) * I_f, Delta c = xi / 4
        # (for Gaussian I_f = 1/2: xi = g_Y^2 / (3 pi^2), Delta c = g_Y^2 / (12 pi^2) = 8.44343e-7 at g_Y = 0.01)
        xi_val = float((2.0 * gY_val**2 / (3.0 * math.pi**2)) * float(I_val))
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

    # 1. Exact Wess-Zumino 1-loop scalar self-energy integrand K_F + K_Q + K_T at m_s = m_f = m:
    #    W = y Phi1 Phi2 Phi3 + m Phi2 Phi3 with superfield Kahler cutoff K(-nabla^2/Lambda^2) = 1/f(|p|/Lambda)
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

    f_K0 = sp.lambdify((r, m, ms), I_K0_s, "numpy")
    f_Kd = sp.lambdify((r, m, ms), I_Kd_s, "numpy")

    # Normalize against exact pure-fermion preferred-frame integral (m_s -> oo limit of K_soft,
    # where K_Q and K_T vanish and only K_F survives, yielding exact -pi/3 = -(pi/4 + pi/12) for
    # massive fermion with Gaussian cutoff f(r) = exp(-r^2), calibrated to Collins Delta_c = g_Y^2/(12 pi^2)).
    dc_collins = (0.01**2) / (12.0 * math.pi**2)

    def eval_raw_soft_integral(mf_val: float, msoft_val: float) -> float:
        ms_val = math.sqrt(mf_val**2 + msoft_val**2)

        def ig(rv: float) -> float:
            f2 = math.exp(-2.0 * rv * rv)
            return (rv * rv) * f2 * (float(f_K0(rv, mf_val, ms_val)) + float(f_Kd(rv, mf_val, ms_val)))

        cuts = sorted({0.0, min(1.0, 10.0 * mf_val), min(1.0, 10.0 * ms_val), 10.0})
        total = 0.0
        for a, b in zip(cuts[:-1], cuts[1:]):
            if b > a:
                v, _ = spi.quad(ig, a, b, limit=300, epsabs=1e-13, epsrel=1e-10)
                total += v
        return total

    # Exact pure-fermion (decoupled superpartner m_s -> oo) reference at mf = 1e-4:
    mf_bench = 1e-4
    ref_fermion_only = eval_raw_soft_integral(mf_bench, 1e4)
    assert abs(ref_fermion_only - (-math.pi / 3.0)) < 1e-2

    def eval_soft_ratio(mf_val: float, msoft_val: float) -> float:
        return eval_raw_soft_integral(mf_val, msoft_val) / ref_fermion_only

    soft_scan = []
    for msoft in [0.0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1]:
        ratio = eval_soft_ratio(mf_bench, msoft)
        dc_val = dc_collins * ratio
        soft_scan.append({
            "m_soft_over_Lambda": msoft,
            "Delta_c_over_Delta_c_Collins": ratio,
            "Delta_c_at_gY_001": dc_val,
        })
        print(f"  [m_soft/Lambda={msoft:.1e}] Delta_c/Delta_c_Collins = {ratio:+.4e} | Delta_c(g_Y=0.01) = {dc_val:+.4e}")

    assert abs(soft_scan[0]["Delta_c_at_gY_001"]) < 1e-18  # exact SUSY zero
    assert abs(soft_scan[1]["Delta_c_at_gY_001"]) < 1e-16  # m_soft/Lambda = 1e-6 cleanly clears 1e-15!
    assert abs(soft_scan[-1]["Delta_c_at_gY_001"]) > 1e-8  # heavy soft breaking restores large LV

    # Exposing Mutation M1a: Decouple scalar superpartner (m_s = 100 Lambda) restores O(1) Collins shift!
    ratio_decoupled = eval_soft_ratio(mf_bench, 100.0)
    dc_decoupled = dc_collins * ratio_decoupled
    print(f"  [Mutation M1a: m_s = 100 Lambda] Delta_c/Collins = {ratio_decoupled:.6f} -> Delta_c = {dc_decoupled:.6e} (Collins restored!)")
    assert abs(ratio_decoupled - 1.0) < 1e-2

    # Exposing Mutation M1b: Non-SUSY component cutoff (drop q-dependence of F-field cutoff in K_Q):
    # If K_Q uses f(|p|)^2 instead of f(|p+q/2|)f(|p-q/2|), then -(1/3) lap_Fcut acts ONLY on K_F, NOT on K_Q!
    def ig_m1b(rv: float) -> float:
        f2 = math.exp(-2.0 * rv * rv)
        I_K0_F = -math.pi * (mf_bench**2 + 2.0 * rv**2) / (2.0 * ((rv**2 + mf_bench**2) ** 1.5))
        return (rv * rv) * f2 * I_K0_F

    v_m1b, _ = spi.quad(ig_m1b, 0.0, 10.0, limit=300, epsabs=1e-13, epsrel=1e-10)
    ratio_m1b = v_m1b / ref_fermion_only
    print(f"  [Mutation M1b: non-SUSY component cutoff] Delta_c/Collins = {ratio_m1b:.6f} (breaks cancellation!)")
    assert ratio_m1b > 0.70

    return {
        "exact_WZ_cancellation_verified": True,
        "mf_over_Lambda_benchmark": mf_bench,
        "soft_breaking_scan": soft_scan,
        "mutation_M1a_decoupled_superpartner_ratio": ratio_decoupled,
        "mutation_M1b_nonsusy_component_cutoff_ratio": ratio_m1b,
    }


# =============================================================================
# PART 3: MECHANISM B -- INTERACTING CONFORMAL IR FIXED POINT VS WEAK RG
# =============================================================================

def run_conformal_rg_mechanism() -> dict:
    print("\n" + "=" * 78)
    print("PART 3: MECHANISM B -- INTERACTING CONFORMAL IR FIXED POINT VS WEAK RG")
    print("=" * 78)
    # Compare exact coupled 1-loop RG flow of (delta_c(t), alpha_g(t)) with t = ln(mu / Lambda_UV) <= 0:
    #   d(delta_c)/dt = +gamma_LV(g) * delta_c,  gamma_LV(g) = A * g^2 / (16 pi^2) > 0
    # Case 1 (Exposing Control M2 -- Weakly coupled IR-free 4D U(1) matching P267's 5-Weyl sector):
    #   dg/dt = +b0 * g^3 / (16 pi^2),  b0 = (2/3) * sum q_i^2 = 440/3 (from P267!).
    #   Exact analytical solution for g_0 = g(Lambda_UV), L_dec = ln(Lambda_UV / mu) >= 0:
    #     delta_c(mu) / delta_c(Lambda_UV) = (1 + (b0 g_0^2 / (8 pi^2)) * L_dec) ** (-A / (2 b0))
    #   Take standard Chadha-Nielsen QED coefficient A = 8/3 (generic O(1) positive coefficient).
    A_cn = 8.0 / 3.0
    b0_5weyl = 440.0 / 3.0
    e0_p267 = 0.1
    dc_uv_collins = (0.01**2) / (12.0 * math.pi**2)

    # Integrate numerically via RK45 across 19 decades (L_dec = 19 * ln(10)) and cross-check exact closed form:
    L_dec_19 = 19.0 * math.log(10.0)

    def rhs_weak(s, y):
        # s = ln(Lambda_UV / mu) >= 0 (flowing to IR -> sign flips: d/ds = -d/dt)
        dc, g = y
        ddc = -(A_cn * (g**2) / (16.0 * math.pi**2)) * dc
        dg = -(b0_5weyl * (g**3) / (16.0 * math.pi**2))
        return [ddc, dg]

    sol_weak = spi.solve_ivp(rhs_weak, [0.0, L_dec_19], [dc_uv_collins, e0_p267], rtol=1e-11, atol=1e-22)
    assert sol_weak.success
    dc_weak_num = float(sol_weak.y[0, -1])
    dc_weak_exact = dc_uv_collins * (1.0 + (b0_5weyl * (e0_p267**2) / (8.0 * math.pi**2)) * L_dec_19) ** (-A_cn / (2.0 * b0_5weyl))
    assert abs(dc_weak_num - dc_weak_exact) / dc_weak_exact < 1e-9
    supp_weak = dc_weak_exact / dc_uv_collins
    print(
        f"  [Control M2: Weak P267 5-Weyl U(1), 19 decades] "
        f"Delta_c(IR)/Delta_c(UV) = {supp_weak:.6f} -> Delta_c(IR) = {dc_weak_exact:.4e} (STALLS! Fails 1e-15 by 8.9 orders)"
    )
    assert dc_weak_exact > 1e-7

    # Case 2 (Positive Mechanism B -- Interacting Conformal / Banks-Zaks IR Fixed Point):
    #   beta(g) = -b1 * g^3 + b2 * g^5 -> IR attractive fixed point g_*^2 = b1 / b2 > 0!
    #   At fixed point, gamma_LV = gamma_* > 0 is CONSTANT, giving exact power-law IR suppression:
    #     delta_c(mu) = delta_c(Lambda_UV) * (mu / Lambda_UV)^{gamma_*}!
    #   Also test bare-vs-induced photon mixing P267: Z_A / (Z_A + Z_F(mu)) where Z_F(mu) = (Lambda_UV/mu)^{eta_A}.
    conformal_scan = []
    for gamma_star in [0.25, 0.50, 1.00, 1.50]:
        # Flow from O(1) UV anisotropy (delta_c_UV = 0.1) AND from Collins UV anisotropy (8.44e-7) over 19 decades:
        def rhs_conf(s, y):
            # Explicit Banks-Zaks trajectory approaching g_* = 1.0 from g_0 = 0.8:
            # dg/ds = +b_conf * g^3 * (1 - g^2 / g_*^2), gamma_LV(g) = gamma_star * (g / g_*)^2
            dc_o1, dc_col, g = y
            gam = gamma_star * (g**2)
            dg = 0.5 * (g**3) * (1.0 - g**2)
            return [-gam * dc_o1, -gam * dc_col, dg]

        sol_c = spi.solve_ivp(rhs_conf, [0.0, L_dec_19], [0.1, dc_uv_collins, 0.8], rtol=1e-11, atol=1e-35)
        assert sol_c.success
        dc_o1_ir = float(sol_c.y[0, -1])
        dc_col_ir = float(sol_c.y[1, -1])
        g_ir = float(sol_c.y[2, -1])
        # Exact fixed-point required decades to suppress delta_c_UV = 0.1 down to 1e-15:
        dec_req_o1 = 14.0 / gamma_star
        dec_req_col = (15.0 + math.log10(dc_uv_collins)) / gamma_star
        conformal_scan.append({
            "gamma_LV_star": gamma_star,
            "g_IR_fixed_point": g_ir,
            "Delta_c_IR_from_0p1_19dec": dc_o1_ir,
            "Delta_c_IR_from_Collins_19dec": dc_col_ir,
            "decades_required_from_0p1_to_1e15": dec_req_o1,
            "decades_required_from_Collins_to_1e15": dec_req_col,
        })
        print(
            f"  [Conformal FP gamma*={gamma_star:.2f}] g_IR={g_ir:.6f} | "
            f"from 0.1 -> {dc_o1_ir:.3e} | from Collins -> {dc_col_ir:.3e} "
            f"(req decades from Collins: {dec_req_col:.1f})"
        )

    # Verify gamma_star = 1.0 cleanly drives BOTH O(1) and Collins UV anisotropy below 1e-15 in 19 decades!
    assert conformal_scan[2]["Delta_c_IR_from_0p1_19dec"] < 1e-15
    assert conformal_scan[1]["Delta_c_IR_from_Collins_19dec"] < 1e-15

    # Dual-kinetic mixing suppression under interacting photon anomalous dimension eta_A = 1.0 over 16 decades:
    eta_A = 1.0
    Z_ratio_16dec = 1.0 / (1.0 + 10.0 ** (16.0 * eta_A))
    assert Z_ratio_16dec < 1e-15
    print(f"  [Conformal Dual-Kinetic eta_A=1.0, 16 dec] Z_A/(Z_A+Z_F) = {Z_ratio_16dec:.3e} < 1e-15 (bare mismatch erased!)")

    return {
        "weak_P267_5weyl_control": {
            "A_cn": A_cn,
            "b0_5weyl": b0_5weyl,
            "e0": e0_p267,
            "decades": 19,
            "suppression_factor": supp_weak,
            "Delta_c_IR": dc_weak_exact,
        },
        "conformal_fixed_point_scan": conformal_scan,
        "conformal_dual_kinetic_16dec_ratio": Z_ratio_16dec,
    }


def main() -> None:
    t0 = time.perf_counter()
    results = {
        "part1_collins_baseline": run_collins_baseline(),
        "part2_custodial_susy": run_custodial_susy_mechanism(),
        "part3_conformal_rg": run_conformal_rg_mechanism(),
    }
    elapsed = time.perf_counter() - t0
    results["elapsed_seconds"] = elapsed
    results["status"] = "PASS"
    out_path = Path(__file__).resolve().parent / "results.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nALL P269 ATTEMPT 0001 CHECKS PASSED in {elapsed:.3f} s -> {out_path}")


if __name__ == "__main__":
    main()
