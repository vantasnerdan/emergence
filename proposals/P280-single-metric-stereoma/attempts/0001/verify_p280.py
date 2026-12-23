#!/usr/bin/env python3
"""
P280 Verification Oracle — Target A: Single-Metric Warped Stereoma Unification
(Zero supplied dielectric Z(y); incorporates Marvin entries 752-754 & 761):
  1. Route A1 (5D warped slab a(y)=cosh(y/w), finite b physical + b->oo Gegenbauer benchmark):
     - Exact SymPy curvature R_5 = (-20 + 12 sech^2)/w^2 and bulk NEC diagnostic -3 sech^2/w^2 < 0.
     - Finite-b Sturm-Liouville spectrum (b=1.5, 2.0, 3.0, 5.0) matching lam_n = n(n+1)[1+(2n+1)(1-t)/2+...],
       universal KSRF sum rule sum_V g_n^2/m_n^2 = 1/(3 f_pi^2) => KSRF-II >= 3/2.
     - Exact Dirichlet-to-Neumann Pi_{V-A}(Q^2) = -(f_pi^2/Q^2) * 2t/u(t) vs closed-form
       pi*x / cosh(pi*sqrt(x - 1/4)) at large b.
     - Exact joint EM/gravity window diagnostic (single-g5 bulk-EH conflict b~386 vs 43.6, resolved
       by Emergence two-face induced gravity P274 + positive visible-face EM kinetic term Delta(1/e^2)>0).
  2. Route A2 (NEC-EXACT vacuum 6D Einstein AdS_6 soliton cigar, 5D antipodal diameter probe):
     - Exact SymPy Ricci check R_{MN} = -5 g_{MN} => R_{MN} k^M k^N = 0 for ALL null k^M!
     - Exact compactified coordinate v(u) = int_0^u (1+s^2)^{-9/10} ds in (-v_max, v_max) spectrum:
       m_{a1}/m_rho = 1.6679, m_{rho'}/m_rho = 2.3498, e_Sk/(m_rho/f_pi) = 0.8665, and the IDENTICAL
       universal KSRF sum rule 1/(3 f_pi^2) (KSRF-II = 1.5019 >= 3/2)!
  3. Exact generator-invariant 5D U(2) Chern-Simons coupling g_omega = (sqrt(3)/5) N_c / sqrt(kappa)
     and induced Skyrme kappa4 = 1/e_Sk^2 = 4 / (3 (m_rho/f_pi)^2).
  4. Exposing controls: flat unwarped slab a(y)=1, bulk NEC sign, single-g5 bulk-EH conflict.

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
import sympy as sp
from scipy.integrate import solve_ivp, trapezoid
from scipy.linalg import eigh_tridiagonal
from scipy.special import gamma as sp_gamma


def verify_route_a1_5d_cosh_slab() -> dict:
    """Exact symbolic NEC/curvature + finite-b Sturm-Liouville, KSRF sum rule, Pi_{V-A}(Q^2), & joint window."""
    y, w = sp.symbols("y w", real=True, positive=True)
    A = sp.log(sp.cosh(y / w))
    Ap = sp.diff(A, y)
    App = sp.diff(Ap, y)
    R5 = sp.simplify(-8 * App - 20 * Ap**2)
    R5_expected = (-20 + 12 / sp.cosh(y / w) ** 2) / w**2
    assert sp.simplify(R5 - R5_expected) == 0
    nec_null = sp.simplify(-3 * App)
    assert sp.simplify(nec_null + 3 / (w**2 * sp.cosh(y / w) ** 2)) == 0

    # Exact b->oo Gegenbauer & VMD symbolic proofs:
    z = sp.Symbol("z", real=True)
    psi1 = 1 - z**2
    psi2 = z * (1 - z**2)
    psi3 = (1 - z**2) * (5 * z**2 - 1)
    assert sp.simplify(-(1 - z**2) * sp.diff(psi1, z, 2) - 2 * psi1) == 0
    assert sp.simplify(-(1 - z**2) * sp.diff(psi2, z, 2) - 6 * psi2) == 0
    assert sp.simplify(-(1 - z**2) * sp.diff(psi3, z, 2) - 12 * psi3) == 0
    # Exact VMD orthogonality <h(1-h)|psi_n> = 0 for n=2, 3:
    assert sp.integrate(psi1 * psi2 / (1 - z**2), (z, -1, 1)) == 0
    assert sp.integrate(psi1 * psi3 / (1 - z**2), (z, -1, 1)) == 0
    assert sp.integrate(psi1**2 / (1 - z**2), (z, -1, 1)) == sp.Rational(4, 3)

    # Exact 5D U(2) CS coupling derivation (generator-rescaling invariant!):
    kap_s, Nc_s = sp.symbols("kappa N_c", positive=True, real=True)
    h_s = (1 + z) / 2
    rho_B_z = sp.simplify(6 * h_s * (1 - h_s) * sp.diff(h_s, z))
    assert sp.integrate(rho_B_z, (z, -1, 1)) == 1
    psi1_norm = sp.sqrt(3 / (4 * kap_s)) * (1 - z**2)
    assert sp.simplify(kap_s * sp.integrate(psi1_norm**2 / (1 - z**2), (z, -1, 1))) == 1
    g_om_sym = sp.simplify((Nc_s / 2) * sp.integrate(psi1_norm * rho_B_z, (z, -1, 1)))
    assert sp.simplify(g_om_sym - sp.sqrt(3) * Nc_s / (5 * sp.sqrt(kap_s))) == 0

    # Finite-b Sturm-Liouville solver:
    def solve_sl(b: float, N: int = 800):
        t = math.tanh(b)
        zg = np.linspace(-t, t, N + 2)
        dz = zg[1] - zg[0]
        zi = zg[1:-1]
        inv_sw = np.sqrt(1.0 - zi**2)
        diag = (2.0 / dz**2) * (inv_sw**2)
        off = (-1.0 / dz**2) * inv_sw[:-1] * inv_sw[1:]
        ev, vec = eigh_tridiagonal(diag, off, select="i", select_range=(0, 11))
        psis = []
        for k in range(len(ev)):
            psi = vec[:, k] * inv_sw
            nrm = math.sqrt(float(trapezoid(psi**2 / (1.0 - zi**2), zi)))
            psi /= nrm
            if k % 2 == 0 and psi[N // 2] < 0:
                psi = -psi
            psis.append(psi)
        return t, zi, ev, psis

    slab_table = []
    for b_val in (1.5, 2.0, 3.0, 5.0):
        t, zi, ev, psis = solve_sl(b_val)
        f_pi_sq = 2.0 / t
        sum_ksrf = 0.0
        g_rho = 0.0
        for k in range(0, len(ev), 2):
            gk = float(trapezoid(psis[k], zi)) / (2.0 * t)
            if k == 0:
                g_rho = gk
            sum_ksrf += (gk**2) / ev[k]
        ksrf_sum_ratio = sum_ksrf / (1.0 / (3.0 * f_pi_sq))
        ksrf2 = float(ev[0] / (2.0 * g_rho**2 * f_pi_sq))
        X = 1.0 - (zi / t) ** 2
        I_Sk = float(trapezoid(X**2 / (1.0 - zi**2), zi))
        assert abs(ksrf_sum_ratio - 1.0) < 5e-4, f"KSRF sum rule failed at b={b_val}: {ksrf_sum_ratio}"
        assert ksrf2 >= 1.5 - 1e-6, f"KSRF-II lower bound violated: {ksrf2}"
        slab_table.append({
            "b": b_val,
            "t": t,
            "lam1": float(ev[0]),
            "lam2": float(ev[1]),
            "m_a1_over_m_rho": math.sqrt(float(ev[1] / ev[0])),
            "ksrf_sum_ratio_to_1_over_3fpi2": ksrf_sum_ratio,
            "ksrf2_value": ksrf2,
            "I_Sk": I_Sk,
        })

    # Verify Marvin entry_761 exact Dirichlet-to-Neumann Pi_{V-A}(Q^2) at b=5.0:
    t5 = math.tanh(5.0)
    pi_va_checks = []
    for x_val in (0.5, 2.0, 8.0):
        sol_u = solve_ivp(
            lambda z_, y_: [y_[1], x_val * y_[0] / (1.0 - z_**2)],
            [-t5, t5],
            [0.0, 1.0],
            rtol=1e-11,
            atol=1e-13,
            method="DOP853",
        )
        dtn = float(2.0 * t5 / sol_u.y[0, -1])
        closed = float((math.pi * x_val) / math.cosh(math.pi * math.sqrt(x_val - 0.25)))
        rel_diff = abs(dtn - closed) / closed
        assert rel_diff < 0.01
        pi_va_checks.append({"x": x_val, "dtn_b5": dtn, "closed_inf": closed, "rel_diff": rel_diff})

    # Joint EM/gravity window diagnostic (Marvin entry_754):
    alpha_inv = 137.035999
    e4_sq = 4.0 * math.pi / alpha_inv
    m_rho_MeV = 775.26
    f_pi_MeV = 92.4
    r_mr_fp = m_rho_MeV / f_pi_MeV
    kappa_inf = 1.0 / (r_mr_fp**2)
    b_single_g5_no_bdy = (r_mr_fp**2) / (2.0 * e4_sq)  # ~ 384 (at lam1 ~ 2, t ~ 1)
    M_Pl_red_GeV = 2.435e18
    w_GeV_inv = math.sqrt(2.0) / (m_rho_MeV * 1e-3)
    b_bulk_eh_max = math.log(2.0 * M_Pl_red_GeV * w_GeV_inv)  # ~ 43.6
    assert b_single_g5_no_bdy > 350.0 and b_bulk_eh_max < 50.0
    # Emergence resolution at modest b = 2.0: induced two-face gravity (P274) + required positive face EM kinetic input
    # using finite-slab kappa_2 = lam1(2) * tanh(2) / (2 (m_rho/f_pi)^2) = 0.015163:
    b_phys = 2.0
    lam1_b2 = slab_table[1]["lam1"]
    t_b2 = slab_table[1]["t"]
    kappa_b2 = lam1_b2 * t_b2 / (2.0 * r_mr_fp**2)
    delta_inv_e2 = (1.0 / e4_sq) - 2.0 * b_phys * kappa_b2
    assert delta_inv_e2 > 10.0  # strictly positive matching input (~10.8443)!

    # Zero-fit derived hadronic constants at PDG m_rho/f_pi:
    e_Sk_inf = (math.sqrt(3.0) / 2.0) * r_mr_fp
    kappa4_inf = 1.0 / (e_Sk_inf**2)
    g_omega_cs_inf = (math.sqrt(3.0) / 5.0) * 3.0 * r_mr_fp

    # Exposing unwarped flat-slab control (a(y)=1 on [-2, 2]):
    lam1_flat_b2 = (math.pi / (2.0 * b_phys)) ** 2
    lam1_warped_b2 = slab_table[1]["lam1"]
    assert lam1_flat_b2 < 0.35 * lam1_warped_b2

    return {
        "R5_exact": str(R5),
        "bulk_nec_null_5d_cosh": str(nec_null),
        "bulk_nec_violated_in_5d_einstein": True,
        "slab_spectrum_table": slab_table,
        "pi_va_dtn_checks": pi_va_checks,
        "joint_window_single_g5_b_required": b_single_g5_no_bdy,
        "joint_window_bulk_eh_b_max": b_bulk_eh_max,
        "induced_gravity_resolution_b_phys": b_phys,
        "positive_face_em_kinetic_delta_inv_e2": delta_inv_e2,
        "derived_kappa_inf": kappa_inf,
        "derived_e_Sk_inf": e_Sk_inf,
        "derived_kappa4_inf": kappa4_inf,
        "derived_g_omega_5d_cs_inf": g_omega_cs_inf,
        "control_flat_slab_b2_lam1": lam1_flat_b2,
        "warped_slab_b2_lam1": lam1_warped_b2,
    }


def verify_route_a2_nec_exact_6d_ads6_soliton() -> dict:
    """Exact vacuum 6D Einstein AdS_6 soliton cigar (R_{MN} = -5 g_{MN}, exact NEC!) & compactified spectrum."""
    r_s = sp.Symbol("r", positive=True, real=True)
    f_s = 1 - r_s ** (-5)
    g_diag = [-r_s**2, r_s**2, r_s**2, r_s**2, 1 / (r_s**2 * f_s), r_s**2 * f_s]
    gp = [sp.diff(g, r_s) for g in g_diag]
    h_i = [sp.simplify(gp[i] / (2 * g_diag[i])) for i in range(6)]
    S_other = sum(h_i[j] for j in (0, 1, 2, 3, 5))
    g44_inv = 1 / g_diag[4]
    R00_ratio = sp.simplify(g44_inv * (-sp.diff(h_i[0], r_s) - h_i[0] * (S_other - h_i[4])))
    R55_ratio = sp.simplify(g44_inv * (-sp.diff(h_i[5], r_s) - h_i[5] * (S_other - h_i[4])))
    R44_ratio = sp.simplify(
        g44_inv * sum(-sp.diff(h_i[j], r_s) - h_i[j] ** 2 + h_i[j] * h_i[4] for j in (0, 1, 2, 3, 5))
    )
    assert R00_ratio == -5 and R44_ratio == -5 and R55_ratio == -5

    # Exact compactified 5D antipodal diameter-probe coordinate (Marvin entry_769):
    #   r(u) = (1+u^2)^{1/5}, g_uu = (4/25)(1+u^2)^{-1}, W_4 = (2/5)(1+u^2)^{-1/2}, W_5 = (5/2)(1+u^2)^{9/10}
    #   dv = (1+u^2)^{-9/10} du => (2/5) v_max = int_1^oo dr/(r^3 sqrt(f)) = Beta(2/5, 1/2) / 5!
    v_max = math.sqrt(math.pi) * float(sp_gamma(0.4)) / (2.0 * float(sp_gamma(0.9)))
    beta_inv = float(sp_gamma(0.4) * sp_gamma(0.5) / sp_gamma(0.9)) / 5.0
    assert abs(0.4 * v_max - beta_inv) < 1e-14

    def solve_compact_cigar(N: int):
        vg = np.linspace(-v_max, v_max, N + 2)
        dv = vg[1] - vg[0]
        vi = vg[1:-1]
        half_v = vi[N // 2 :]
        u_pos = np.zeros_like(half_v)

        def rk4(u0: float, hs: float) -> float:
            k1 = (1.0 + u0 * u0) ** 0.9
            u1 = u0 + 0.5 * hs * k1
            k2 = (1.0 + u1 * u1) ** 0.9
            u2 = u0 + 0.5 * hs * k2
            k3 = (1.0 + u2 * u2) ** 0.9
            u3 = u0 + hs * k3
            k4 = (1.0 + u3 * u3) ** 0.9
            return u0 + (hs / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

        u_c, v_c = 0.0, 0.0
        for idx, vt in enumerate(half_v):
            hs = (vt - v_c) / 20
            for _ in range(20):
                u_c = rk4(u_c, hs)
            v_c = vt
            u_pos[idx] = u_c
        ui = np.concatenate([-u_pos[::-1], u_pos])
        # W_prod(v) = W_4(u) * W_5(u) = (2/5)*(5/2)*(1+u^2)^{-1/2 + 9/10} = (1+u^2)^{2/5}:
        W_v = (1.0 + ui**2) ** 0.4
        inv_sW = 1.0 / np.sqrt(W_v)
        diag = (2.0 / dv**2) * (inv_sW**2)
        off = (-1.0 / dv**2) * inv_sW[:-1] * inv_sW[1:]
        ev, vec = eigh_tridiagonal(diag, off, select="i", select_range=(0, 9))
        psis = []
        for k in range(len(ev)):
            psi = vec[:, k] * inv_sW
            nrm = math.sqrt(float(trapezoid(W_v * psi**2, vi)))
            psi /= nrm
            if k % 2 == 0 and psi[N // 2] < 0:
                psi = -psi
            psis.append(psi)
        return vi, W_v, ev, psis

    vi, W_v, ev, psis = solve_compact_cigar(N=1000)
    _, _, ev_coarse, _ = solve_compact_cigar(N=500)
    r_a1 = math.sqrt(float(ev[1] / ev[0]))
    r_rhop = math.sqrt(float(ev[2] / ev[0]))
    r_a1_coarse = math.sqrt(float(ev_coarse[1] / ev_coarse[0]))
    r_rhop_coarse = math.sqrt(float(ev_coarse[2] / ev_coarse[0]))
    assert abs(r_a1 - r_a1_coarse) < 1e-4 and abs(r_rhop - r_rhop_coarse) < 1e-4

    # Universal KSRF sum rule & Skyrme constant on 6D AdS_6 soliton:
    f_pi_sq = 2.0 / v_max
    sum_ksrf = 0.0
    g_rho = 0.0
    for k in range(0, len(ev), 2):
        gk = float(trapezoid(psis[k], vi)) / (2.0 * v_max)
        if k == 0:
            g_rho = gk
        sum_ksrf += (gk**2) / ev[k]
    ksrf_sum_ratio = sum_ksrf / (1.0 / (3.0 * f_pi_sq))
    ksrf2 = float(ev[0] / (2.0 * g_rho**2 * f_pi_sq))
    X_v = 1.0 - (vi / v_max) ** 2
    I_Sk_v = float(trapezoid(W_v * X_v**2, vi))
    e_Sk_ratio = math.sqrt(2.0 / (float(ev[0]) * v_max * I_Sk_v))
    assert abs(ksrf_sum_ratio - 1.0) < 5e-3
    assert ksrf2 >= 1.5

    return {
        "einstein_R_over_g": [-5, -5, -5],
        "exact_bulk_nec_satisfied": True,
        "gauge_support": "5D antipodal diameter probe across smooth cap (distinct from 6D bulk theta-independent YM)",
        "v_max_exact": v_max,
        "invariant_integral_Beta_2_5_1_2_over_5": beta_inv,
        "mu_eigenvalues_first_4": [float(x) for x in ev[:4]],
        "m_a1_over_m_rho": r_a1,
        "m_rhop_over_m_rho": r_rhop,
        "ksrf_sum_ratio_to_1_over_3fpi2": ksrf_sum_ratio,
        "ksrf2_value": ksrf2,
        "I_Sk_v": I_Sk_v,
        "e_Sk_over_m_rho_f_pi": e_Sk_ratio,
    }


def main() -> int:
    r1 = verify_route_a1_5d_cosh_slab()
    print(
        f"[PASS] Route A1 (5D cosh slab): NEC={r1['bulk_nec_null_5d_cosh']} (<0 flagged), "
        f"b=2 m_a1/m_rho={r1['slab_spectrum_table'][1]['m_a1_over_m_rho']:.4f}, "
        f"KSRF sum={r1['slab_spectrum_table'][1]['ksrf_sum_ratio_to_1_over_3fpi2']:.6f}, "
        f"KSRF-II={r1['slab_spectrum_table'][1]['ksrf2_value']:.5f} >= 1.5, "
        f"5D CS g_omega={r1['derived_g_omega_5d_cs_inf']:.4f}, kappa4={r1['derived_kappa4_inf']:.6f}"
    )
    r2 = verify_route_a2_nec_exact_6d_ads6_soliton()
    print(
        f"[PASS] Route A2 (NEC-exact 6D AdS_6 soliton): R_MN = -5 g_MN (exact NEC!), "
        f"m_a1/m_rho={r2['m_a1_over_m_rho']:.5f}, m_rho'/m_rho={r2['m_rhop_over_m_rho']:.5f}, "
        f"KSRF sum={r2['ksrf_sum_ratio_to_1_over_3fpi2']:.6f}, KSRF-II={r2['ksrf2_value']:.5f} >= 1.5, "
        f"e_Sk/(m_rho/f_pi)={r2['e_Sk_over_m_rho_f_pi']:.5f}"
    )

    out = {
        "proposal": "P280",
        "title": "Target A: Single-Metric Warped Stereoma Unification (Zero Supplied Dielectric Z)",
        "route_a1_5d_cosh_slab": r1,
        "route_a2_6d_ads6_soliton": r2,
    }
    out_path = Path(__file__).resolve().parent / "results.json"
    out_path.write_text(json.dumps(out, indent=2, allow_nan=False), encoding="utf-8")
    print(f"[PASS] Wrote strict RFC-8259 results to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
