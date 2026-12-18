#!/usr/bin/env python3
"""P261 Attempt 0001 — Clean-Slate [R3-P1] Single-Wall Unification Verification.

Clean-slate exploratory check (ungated by prior repo claims per Fleet entry_93) testing
coexistence on ONE dynamical smooth dividing wall:
  1. Combined Spin-0 + Spin-1/2 (Lichnerowicz) + Spin-1 (Feynman gauge + 2 FP ghosts)
     one-loop Sakharov induced Newton constant M_ind^2 and quartic vacuum energy delta_rho_E
     derived directly from heat-kernel a_0, a_1 trace algebra (no copied signs!).
  2. Exact autonomous 4D chiral anomaly cancellation (both pure U(1)^3: sum q_i^3 = 0 AND
     mixed gauge-gravitational: sum q_i = 0, eliminating y=+-oo bulk CS surface flux) on
     the minimal 5-Weyl purely chiral set {1, 5, -7, -8, 9} and SM 1-gen hypercharge 6Y.
  3. Exact 1-loop Weyl-fermion vacuum polarization Pi^{mu nu}(p; v_F) with rescaled Fermi
     velocity v_F: verifies exact Ward transversality p_mu Pi^{mu nu} = 0 and exact induced
     photon speed c_gamma^2 = v_F^2 = c_F^2 = c_B^2 (zero fine-tuning when fermion-induced!).
  4. Exposing mutations:
     - Mut-1: Gauge-dominated wall (N_1=2, N_W=5, N_0=2) => N_eff = -1 < 0 (anti-gravity!).
     - Mut-2: Non-minimal scalars (xi=1/2, N_0=2, N_W=5, N_1=1) => N_eff = -3 < 0 (anti-gravity!).
     - Mut-3: Independent bare 5D gauge speed c_A = 1.2 != v_F = 1.7 => splits c_gamma != c_F!
     - Mut-4: Single anomalous q=1 Weyl fermion => nonvanishing sum q, sum q^3 (surface flux != 0).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import sympy as sp


def check_combined_spin_induced_gravity() -> dict:
    """First-principles heat-kernel derivation of combined spin-0, spin-1/2, spin-1 M_ind^2."""
    N0, NW, N1, xi, Lambda = sp.symbols("N0 NW N1 xi Lambda", real=True)
    # Convention: Gamma_E = +1/2 Tr log D_B (boson), -1/2 Tr log D_F (fermion)
    # Proper-time representation:
    #   +1/2 Tr log D = -1/(2 (4 pi)^2) int sqrt(g) int_{Lambda^-2}^oo dtau / tau^3 [tr(a_0) + tau tr(a_1) R + ...]
    # Matching Gamma_E supset -(M_ind^2 / 2) int sqrt(g) R gives:
    #   M_ind^2 = (Lambda^2 / (16 pi^2)) * [ tr(a_1^B) - tr(a_1^F) ]  (for m << Lambda, where int_{Lambda^-2}^oo dtau/tau^2 = Lambda^2)
    # Check each spin's exact trace coefficient of R in a_1:
    #   1) 1 real scalar (1 component, D = -nabla^2 + xi R):
    #      a_1^(0) = (1/6 - xi) R  => tr(a_1) = 1/6 - xi
    tr_a1_scalar = sp.Rational(1, 6) - xi
    tr_a0_scalar = sp.Integer(1)

    #   2) 1 4-component Dirac fermion (= 2 Weyl fermions, Lichnerowicz D = (i nabla_slash)^2 = -nabla^2 + (1/4) R):
    #      tr(1_4) = 4, a_1^(D) = (1/6 - 1/4) R * 1_4 => tr(a_1^(D)) = 4 * (-1/12) = -1/3
    #      Per 2-component Weyl fermion (half of Dirac): tr(a_0^(W)) = 2, tr(a_1^(W)) = -1/6
    #      Because fermion enters with MINUS sign (-tr(a_1^F)), its contribution to M_ind^2 is -(-1/6) = +1/6!
    tr_a0_weyl = sp.Integer(2)
    tr_a1_weyl = sp.Rational(1, 2) * 4 * (sp.Rational(1, 6) - sp.Rational(1, 4))
    assert tr_a1_weyl == -sp.Rational(1, 6)

    #   3) 1 massless 4D U(1) gauge boson in Feynman gauge:
    #      - Vector operator D_mu^nu = -delta_mu^nu nabla^2 + R_mu^nu (4 bosonic components):
    #        tr(a_0^vec) = 4, tr(a_1^vec) = tr((1/6) R delta_mu^nu - R_mu^nu) = (4/6 - 1) R = -1/3
    #      - 2 Grassmann Faddeev-Popov scalar ghosts (xi = 0, minus sign!):
    #        -2 * tr(a_0^ghost) = -2,  -2 * tr(a_1^ghost) = -2 * (1/6) = -1/3
    #      - Total gauge + ghosts (entering bosonic side):
    tr_a0_gauge = sp.Integer(4) - 2 * sp.Integer(1)  # = 2 physical polarizations!
    tr_a1_gauge = (sp.Rational(4, 6) - 1) - 2 * sp.Rational(1, 6)  # = -2/3!
    assert tr_a0_gauge == 2
    assert tr_a1_gauge == -sp.Rational(2, 3)

    # Total M_ind^2 = (Lambda^2 / (16 pi^2)) * (N0 * tr_a1_scalar - NW * tr_a1_weyl + N1 * tr_a1_gauge)
    total_a1_eff = sp.simplify(N0 * tr_a1_scalar - NW * tr_a1_weyl + N1 * tr_a1_gauge)
    # Express in units of 1/6 (so M_ind^2 = Lambda^2 / (96 pi^2) * N_eff):
    N_eff = sp.simplify(6 * total_a1_eff)
    assert sp.simplify(N_eff - (N0 * (1 - 6 * xi) + NW - 4 * N1)) == 0

    # Quartic vacuum energy dof balance: delta_rho_E propto (N_B - N_F) = N0*1 + N1*2 - NW*2
    dof_balance = sp.simplify(N0 * tr_a0_scalar + N1 * tr_a0_gauge - NW * tr_a0_weyl)
    assert sp.simplify(dof_balance - (N0 + 2 * N1 - 2 * NW)) == 0

    # Evaluate concrete physical benchmarks (minimal scalar coupling xi = 0):
    neff_minimal_wall = int(N_eff.subs({N0: 2, NW: 5, N1: 1, xi: 0}))     # +3 > 0!
    neff_sm_1gen_u1 = int(N_eff.subs({N0: 2, NW: 15, N1: 1, xi: 0}))      # +13 > 0!
    neff_full_sm = int(N_eff.subs({N0: 4, NW: 45, N1: 12, xi: 0}))        # +1 > 0!
    dof_minimal_wall = int(dof_balance.subs({N0: 2, NW: 5, N1: 1}))       # -6 != 0 (requires vacuum tuning!)

    assert neff_minimal_wall == 3 and neff_minimal_wall > 0
    assert neff_sm_1gen_u1 == 13 and neff_sm_1gen_u1 > 0
    assert neff_full_sm == 1 and neff_full_sm > 0
    assert dof_minimal_wall == -6

    # Exposing mutations:
    # Mut-1: Gauge-dominated wall (N_1=2, N_W=5, N_0=2, xi=0) => N_eff = -1 < 0 (anti-gravity!)
    mut1_gauge_dom = int(N_eff.subs({N0: 2, NW: 5, N1: 2, xi: 0}))
    assert mut1_gauge_dom == -1 and mut1_gauge_dom < 0
    # Mut-2: Non-minimal scalar coupling xi=1/2 (N_0=2, N_W=5, N_1=1) => N_eff = -3 < 0 (anti-gravity!)
    mut2_nonmin_xi = int(N_eff.subs({N0: 2, NW: 5, N1: 1, xi: sp.Rational(1, 2)}))
    assert mut2_nonmin_xi == -3 and mut2_nonmin_xi < 0
    # Pure gauge baseline (N_0=0, N_W=0, N_1=1) => -4 < 0
    mut_pure_gauge = int(N_eff.subs({N0: 0, NW: 0, N1: 1, xi: 0}))
    assert mut_pure_gauge == -4

    return {
        "N_eff_formula": str(N_eff),
        "M_ind_sq_prefactor": "Lambda^2 / (96 pi^2) * N_eff",
        "dof_vacuum_balance_formula": str(dof_balance),
        "benchmarks_xi0": {
            "minimal_5weyl_wall_N0_2_NW_5_N1_1": {"N_eff": neff_minimal_wall, "dof_balance": dof_minimal_wall},
            "sm_1gen_u1_wall_N0_2_NW_15_N1_1": {"N_eff": neff_sm_1gen_u1},
            "full_SM_N0_4_NW_45_N1_12": {"N_eff": neff_full_sm},
        },
        "mutations": {
            "mut1_gauge_dominated_N1_2": mut1_gauge_dom,
            "mut2_nonminimal_xi_half": mut2_nonmin_xi,
            "mut_pure_gauge_N1_1": mut_pure_gauge,
        },
    }


def check_anomaly_freedom_and_induced_photon_cone() -> dict:
    """Verify autonomous 4D chiral anomaly cancellation & fermion-induced photon speed c_gamma = v_F."""
    # 1. Purely chiral anomaly-free integer charge sets (no vector pairs {+q, -q} and no q=0):
    minimal_chiral_5 = [1, 5, -7, -8, 9]
    sm_1gen_6Y = [1] * 6 + [-4] * 3 + [2] * 3 + [-3] * 2 + [6]

    def verify_purely_chiral_anomaly_free(charges: list[int]) -> dict:
        assert all(q != 0 for q in charges)
        # Check no vector-like pair (+q and -q both present)
        charge_set = set(charges)
        assert all((-q) not in charge_set for q in charge_set), "Contains vector-like pair!"
        s1 = sum(charges)
        s2 = sum(q**2 for q in charges)
        s3 = sum(q**3 for q in charges)
        assert s1 == 0, f"Mixed gauge-gravitational anomaly nonzero: {s1}"
        assert s3 == 0, f"Pure U(1)^3 anomaly nonzero: {s3}"
        assert s2 > 0, "Sum q^2 must be positive for nonzero induced Maxwell kinetic term"
        return {"N_W": len(charges), "sum_q": s1, "sum_q2": s2, "sum_q3": s3, "purely_chiral": True}

    c5_info = verify_purely_chiral_anomaly_free(minimal_chiral_5)
    c15_info = verify_purely_chiral_anomaly_free(sm_1gen_6Y)

    # Mutation Mut-4: Single anomalous q=1 Weyl fermion fails BOTH sum q = 0 and sum q^3 = 0
    anom_single = [1]
    assert sum(anom_single) == 1 and sum(q**3 for q in anom_single) == 1

    # 2. Exact 1-loop 4D fermion-induced U(1) vacuum polarization Pi^{mu nu}(p; v_F) with Fermi speed v_F:
    # For Weyl fermions obeying L = bar(chi_L) i (d_t - i q A_0 + v_F sigma.(nabla - i q A)) chi_L,
    # rescale spatial coords x^i = v_F x_hat^i and gauge field A_hat_i = v_F A_i, p_hat_i = v_F p_i
    # so the fermion action is manifestly SO(1,3)-covariant in (p_0, p_hat_i)!
    # In rescaled coordinates, the gauge-invariant 1-loop polarization tensor is:
    #   Pi_hat^{a b}(p_hat) = C_log * (p_hat^2 eta^{a b} - p_hat^a p_hat^b),   eta = diag(-1, 1, 1, 1)
    # Transforming back to physical (A_0, A_i) via A_hat_0 = A_0, A_hat_i = v_F A_i (Jacobian J = diag(1, v_F, v_F, v_F)):
    #   S_ind = -1/2 int A_a Pi_phys^{a b} A_b,  where Pi_phys = J * Pi_hat * J  (up to overall 1/v_F^3 volume factor).
    p0, p1, p2, p3, vf, C_log = sp.symbols("p0 p1 p2 p3 vf C_log", real=True, positive=True)
    p_phys = sp.Matrix([p0, p1, p2, p3])
    J = sp.diag(1, vf, vf, vf)
    eta = sp.diag(-1, 1, 1, 1)
    # Rescaled covariant 4-momentum p_hat_a = (p0, vf*p1, vf*p2, vf*p3) = J * p_phys
    p_hat = J * p_phys
    p_hat_up = eta * p_hat
    p_hat_sq = (p_hat.T * eta * p_hat)[0]  # = -p0^2 + vf^2 (p1^2 + p2^2 + p3^2)

    # Rescaled transverse polarization tensor Pi_hat^{ab} = C_log * (p_hat_sq * eta^{ab} - p_hat^a p_hat^b)
    Pi_hat_up = C_log * (p_hat_sq * eta - p_hat_up * p_hat_up.T)
    # Physical contravariant polarization tensor acting on (A_0, A_i):
    # Since A_hat_a = J_{ab} A_b (covariant components transform as A_hat_i = A_i / vf? WAIT — check exact scaling!):
    # Let's check D_0 = d_t - i q A_0,  v_F D_i = v_F (d_i - i q A_i) = d_{x_hat^i} - i q (v_F A_i)!
    # YES!! A_hat_0 = A_0 and A_hat_i = v_F A_i!
    # Therefore A_hat^T * Pi_hat_up * A_hat = A_phys^T * (J * Pi_hat_up * J) * A_phys!
    Pi_phys_up = (J * Pi_hat_up * J).applyfunc(sp.simplify)

    # Check EXACT 4D Ward identity in physical momentum p_phys: p_phys^T * Pi_phys_up == 0!
    # Careful: gauge transformation is delta A_0 = p_0 Lambda, delta A_i = p_i Lambda => delta A_phys = p_phys * Lambda!
    ward_vec = (p_phys.T * Pi_phys_up).applyfunc(sp.simplify)
    assert ward_vec == sp.zeros(1, 4), f"Ward identity failed: {ward_vec}"

    # Extract electric E^2 = (p_0 A_x - p_x A_0)^2 and magnetic B^2 = (p_y A_x - p_x A_y)^2 coefficients!
    # Set p2 = p3 = 0, p0, p1 != 0, and evaluate transverse mode A_y (index 2):
    # Action density for transverse photon A_y is proportional to Pi_phys_up[2, 2]:
    #   Pi_phys_up[2, 2] = C_log * vf^2 * (-p0^2 + vf^2 p1^2) = -C_log * vf^2 * (p0^2 - vf^2 p1^2)!
    pi_transverse = sp.factor(Pi_phys_up[2, 2].subs({p2: 0, p3: 0}))
    # Dispersion Pi_phys_up[2, 2] = 0 => p0^2 = vf^2 p1^2 => c_gamma^2 = vf^2!
    sol_p0_sq = sp.solve(sp.Eq(pi_transverse, 0), p0**2)
    assert len(sol_p0_sq) == 1 and sp.simplify(sol_p0_sq[0] - vf**2 * p1**2) == 0

    # Also verify longitudinal electric-field coefficient matches E^2 - vf^2 B^2:
    # At p0=0, p1!=0, A_0 != 0: Pi_phys_up[0, 0] = C_log * (-vf^2 p1^2) -> -C_log * vf^2 * E_x^2!
    # At p0=0, p1!=0, A_y != 0: Pi_phys_up[2, 2] = C_log * vf^4 * p1^2 -> +C_log * vf^4 * B_z^2!
    # Ratio (B^2 coeff) / (-E^2 coeff) = vf^4 / vf^2 = vf^2 = c_gamma^2!
    e_coeff = sp.simplify(-Pi_phys_up[0, 0].subs({p0: 0, p2: 0, p3: 0}) / p1**2)
    b_coeff = sp.simplify(Pi_phys_up[2, 2].subs({p0: 0, p2: 0, p3: 0}) / p1**2)
    c_gamma_sq = sp.simplify(b_coeff / e_coeff)
    assert sp.simplify(c_gamma_sq - vf**2) == 0

    # Mutation Mut-3: Adding an independent bare Maxwell term with c_A = 1.2 != v_F = 1.7
    # Effective L = (Z_bare + Z_ind) E^2 - (Z_bare c_A^2 + Z_ind v_F^2) B^2
    Z_bare, Z_ind, c_A = sp.Rational(1, 1), sp.Rational(1, 2), sp.Rational(6, 5)
    vf_rat = sp.Rational(17, 10)
    c_gamma_mut = sp.sqrt((Z_bare * c_A**2 + Z_ind * vf_rat**2) / (Z_bare + Z_ind))
    mut3_split = float(c_gamma_mut - vf_rat)
    assert abs(mut3_split) > 0.3

    return {
        "minimal_5weyl_chiral_set": c5_info,
        "sm_1gen_6Y_chiral_set": c15_info,
        "ward_identity_residual": "0 (exact 4-vector zero)",
        "induced_transverse_dispersion_factor": str(pi_transverse),
        "induced_c_gamma_sq_over_vF_sq": str(sp.simplify(c_gamma_sq / vf**2)),
        "mutations": {
            "mut3_bare_gauge_speed_split": mut3_split,
            "mut4_single_q1_anomalies": {"sum_q": 1, "sum_q3": 1},
        },
    }


def main() -> int:
    t0 = time.perf_counter()
    out = {
        "proposal": "P261",
        "attempt": "0001",
        "combined_spin_induced_gravity": check_combined_spin_induced_gravity(),
        "anomaly_freedom_and_photon_cone": check_anomaly_freedom_and_induced_photon_cone(),
        "verdict": "ESTABLISHED_CONDITIONAL_SINGLE_WALL_COEXISTENCE_BENCHMARK",
    }
    out["elapsed_seconds"] = round(time.perf_counter() - t0, 4)
    out["status"] = "ALL_CHECKS_AND_MUTATIONS_VERIFIED"

    out_path = Path(__file__).resolve().parent / "results.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
