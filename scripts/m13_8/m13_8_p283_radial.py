#!/usr/bin/env python3
"""
M13.8 P283 1D Radial Gauged Baryon Currents & Uneliminated External-Field Source Variations
===========================================================================================

Targets OpenWave M13.8 Rows 13 & 14 on the pinned v0.2.1 P282/P283 action:
  f_pi = 92.4 MeV, m_pi = 139.57/92.4, m_V = 775.26/92.4,
  kappa_4 = 0.0189270, g_omega = 8.68840 (zero fitted baryon parameters).

Capabilities:
  - Exact 1D radial BVP (F(r), u(r)=r*omega_0(r), psi(r)) at r_max = 7.0 and r_max = 9.0
    (tol = 1e-9, bc_tol = 1e-11, N_q = 5000 geometric nodes)
  - Fresh pure-Skyrme mutation BVP (mut_no_omega: g_omega = 0)
  - Independent uneliminated external-field source variations:
      * Temporal isovector source v_0^3(r) = delta * f(r) for f = 1, r^2, localized core,
        and localized shell probes, re-solving the stationary vector response Psi(r) anew
        at +/- delta (verifying < 1e-6 match to analytic rho_{I=1}^{full} integrals)
      * Spatial magnetic probe A^3 = 1/2 delta (e_z x r) on the uneliminated minimally
        gauged action, re-solving stationary L=0 and L=2 omega_0 responses anew at +/- delta
        (verifying < 1e-6 match to Lam_{mu_V}^{min} = Lam_pi + (8 pi/3) int g_w r^4 B^0 w0 dr)
  - Strict governance gate: full M13.8 registered output dump requires --allow-registered-runs.

Single-thread BLAS, deterministic, strict RFC-8259 JSON (allow_nan=False).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
from scipy.integrate import solve_bvp, trapezoid

# Pinned v0.2.1 P282/P283 constants (f_pi = 1 units)
F_PI_MEV = 92.4
HBAR_C_MEV_FM = 197.3269804
FM_PER_UNIT = HBAR_C_MEV_FM / F_PI_MEV
M_PI_P282 = 139.57 / F_PI_MEV
M_V_P282 = 775.26 / F_PI_MEV
KAPPA4_P282 = 0.0189270
G_OMEGA_P282 = 8.68840
ALPHA_EM = 1.0 / 137.0350228963814
PDG_MU_RATIO = -1.4599
PDG_R2_N_FM2 = -0.1161
TWO_PI2 = 2.0 * math.pi**2


def solve_p283_radial_bvp(
    r_max: float = 7.0,
    n_q: int = 5000,
    m_pi: float = M_PI_P282,
    m_v: float = M_V_P282,
    k4: float = KAPPA4_P282,
    g_w: float = G_OMEGA_P282,
    r_min: float = 1e-3,
) -> tuple[dict[str, Any], Any, Any]:
    """Solve exact coupled P283 1D radial BVP (F, u=r*w0, psi) on [r_min, r_max]."""
    rbm = np.geomspace(r_min, r_max, 400)
    rbm[0], rbm[-1] = r_min, r_max

    if g_w == 0.0:
        def make_ode_bc_sk(k4_c: float):
            def ode(r, y):
                f_, fp_ = y
                sf_, s2f_ = np.sin(f_), np.sin(2.0 * f_)
                denom = r * r + 2.0 * k4_c * (sf_ * sf_)
                fpp_ = (
                    -2.0 * r * fp_
                    - k4_c * s2f_ * (fp_ * fp_)
                    + s2f_ * (1.0 + k4_c * sf_ * sf_ / (r * r))
                    + r * r * (m_pi * m_pi) * sf_
                ) / denom
                return np.vstack([fp_, fpp_])

            def bc(ya, yb):
                kr = m_pi * r_max
                slope_f = (kr * kr + 2.0 * kr + 2.0) / (r_max * (1.0 + kr))
                return np.array([(ya[0] - math.pi) - ya[1] * r_min, yb[1] + slope_f * yb[0]])

            return ode, bc

        f_init = 2.0 * np.arctan((0.35 / rbm) ** 2) * np.exp(-0.5 * m_pi * rbm)
        y_c = np.vstack([f_init, np.gradient(f_init, rbm)])
        x_c = rbm
        for k4_s in (0.10, 0.04, k4):
            sol = solve_bvp(*make_ode_bc_sk(k4_s), x_c, y_c, tol=1e-7, bc_tol=1e-9, max_nodes=30000)
            if not sol.success:
                raise RuntimeError(f"Pure-Skyrme BVP failed at k4={k4_s}: {sol.message}")
            x_c, y_c = sol.x, sol.y
        sol = solve_bvp(*make_ode_bc_sk(k4), x_c, y_c, tol=1e-9, bc_tol=1e-11, max_nodes=40000)
        if not sol.success:
            raise RuntimeError(f"Pure-Skyrme BVP polish failed: {sol.message}")

        rq = np.geomspace(r_min, r_max, n_q)
        rq[0], rq[-1] = r_min, r_max
        f_, fp_ = sol.sol(rq)
        z = np.zeros_like(rq)
        prof = {
            "r": [float(v) for v in rq],
            "F": [float(v) for v in f_],
            "Fp": [float(v) for v in fp_],
            "w0": [float(v) for v in z],
            "w0p": [float(v) for v in z],
            "psi": [float(v) for v in z],
            "psip": [float(v) for v in z],
        }
        return prof, sol, None

    def make_ode_bc(mv_c: float, k4_c: float, gw_c: float):
        cc = gw_c / TWO_PI2

        def ode(r, y):
            f_, fp_, u_, up_ = y
            sf_, s2f_ = np.sin(f_), np.sin(2.0 * f_)
            w0p_ = (r * up_ - u_) / (r * r)
            denom = r * r + 2.0 * k4_c * (sf_ * sf_)
            fpp_ = (
                -2.0 * r * fp_
                - k4_c * s2f_ * (fp_ * fp_)
                + s2f_ * (1.0 + k4_c * sf_ * sf_ / (r * r))
                + r * r * (m_pi * m_pi) * sf_
                + cc * w0p_ * sf_ * sf_
            ) / denom
            upp_ = (mv_c * mv_c) * u_ + cc * fp_ * (sf_ * sf_) / r
            return np.vstack([fp_, fpp_, up_, upp_])

        def bc(ya, yb):
            fa, fpa, ua, upa = ya
            fb, fpb, ub, upb = yb
            bc_f0 = (fa - math.pi) - fpa * r_min
            bc_u0 = (r_min * upa - ua) - (1.0 / 3.0) * (mv_c * mv_c * ua + cc * (fpa**3) * r_min) * (r_min**2)
            kr = m_pi * r_max
            slope_f = (kr * kr + 2.0 * kr + 2.0) / (r_max * (1.0 + kr))
            return np.array([bc_f0, bc_u0, fpb + slope_f * fb, upb + mv_c * ub])

        return ode, bc

    f_init = 2.0 * np.arctan((0.7 / rbm) ** 2) * np.exp(-0.5 * m_pi * rbm)
    u_init = rbm * 0.5 * np.exp(-1.5 * rbm)
    y_c = np.vstack([f_init, np.gradient(f_init, rbm), u_init, np.gradient(u_init, rbm)])
    x_c = rbm
    for mv_s in (2.5, 4.5, 6.5, m_v):
        k4_s = k4 if mv_s == m_v else max(k4, 0.03)
        sol = solve_bvp(*make_ode_bc(mv_s, k4_s, g_w), x_c, y_c, tol=1e-7, bc_tol=1e-9, max_nodes=30000)
        if not sol.success:
            raise RuntimeError(f"P283 BVP continuation failed at m_V={mv_s}: {sol.message}")
        x_c, y_c = sol.x, sol.y
    sol = solve_bvp(*make_ode_bc(m_v, k4, g_w), x_c, y_c, tol=1e-9, bc_tol=1e-11, max_nodes=40000)
    if not sol.success:
        raise RuntimeError(f"P283 BVP polish failed: {sol.message}")

    def ode_tor(r, y):
        psi_, psip_ = y
        fv, fpv, _, _ = sol.sol(r)
        return np.vstack([psip_, (2.0 / (r * r) + m_v * m_v) * psi_ + (g_w / TWO_PI2) * fpv * (np.sin(fv) ** 2)])

    def bc_tor(ya, yb):
        return np.array([r_min * ya[1] - 2.0 * ya[0], yb[1] + m_v * yb[0]])

    psi_init = (rbm**2) * np.exp(-2.0 * rbm)
    sol_tor = solve_bvp(
        ode_tor, bc_tor, rbm, np.vstack([psi_init, np.gradient(psi_init, rbm)]),
        tol=1e-9, bc_tol=1e-11, max_nodes=40000,
    )
    if not sol_tor.success:
        raise RuntimeError(f"Toroidal BVP failed: {sol_tor.message}")

    rq = np.geomspace(r_min, r_max, n_q)
    rq[0], rq[-1] = r_min, r_max
    f_, fp_, u_, up_ = sol.sol(rq)
    psi_, psip_ = sol_tor.sol(rq)
    w0_ = u_ / rq
    w0p_ = (rq * up_ - u_) / (rq * rq)

    prof = {
        "r": [float(v) for v in rq],
        "F": [float(v) for v in f_],
        "Fp": [float(v) for v in fp_],
        "w0": [float(v) for v in w0_],
        "w0p": [float(v) for v in w0p_],
        "psi": [float(v) for v in psi_],
        "psip": [float(v) for v in psip_],
    }
    return prof, sol, sol_tor


def compute_radial_observables(
    prof: dict[str, Any],
    m_pi: float = M_PI_P282,
    m_v: float = M_V_P282,
    k4: float = KAPPA4_P282,
    g_w: float = G_OMEGA_P282,
) -> dict[str, float]:
    """Compute exact P283 baryon observables by direct trapezoidal quadrature from raw profile."""
    r = np.asarray(prof["r"], dtype=np.float64)
    f_arr = np.asarray(prof["F"], dtype=np.float64)
    fp = np.asarray(prof["Fp"], dtype=np.float64)
    w0 = np.asarray(prof["w0"], dtype=np.float64)
    w0p = np.asarray(prof["w0p"], dtype=np.float64)
    psi = np.asarray(prof["psi"], dtype=np.float64)
    psip = np.asarray(prof["psip"], dtype=np.float64)

    sf = np.sin(f_arr)
    s2 = sf * sf
    s2f = np.sin(2.0 * f_arr)
    b0 = -(1.0 / TWO_PI2) * (s2 / (r * r)) * fp
    b_tot = float(4.0 * math.pi * trapezoid(r * r * b0, r))

    w_src = -(4.0 * g_w / (3.0 * math.pi)) * psi * fp * s2
    w_eng = (8.0 * math.pi / 3.0) * (psip * psip + (2.0 / (r * r) + m_v * m_v) * psi * psi)
    lam_tor_src = float(trapezoid(w_src, r))
    lam_tor_eng = float(trapezoid(w_eng, r))
    r2_diff_meas = float(trapezoid((r * r) * (w_eng - w_src), r))
    r2_diff_exact = float((8.0 * math.pi / 3.0) * trapezoid(psi * psi, r))

    lam_pi_r = (2.0 / 3.0) * s2 * (1.0 + k4 * (fp * fp + s2 / (r * r)))
    lam_pi = float(4.0 * math.pi * trapezoid(r * r * lam_pi_r, r))
    lam_tor_r = w_src / (4.0 * math.pi * r * r)
    lam_tot = lam_pi + lam_tor_src

    rho_i1_full = (lam_pi_r + lam_tor_r) / lam_tot
    rho_i1_trunc = lam_pi_r / lam_pi
    rho_p = 0.5 * (b0 + rho_i1_full)
    rho_n = 0.5 * (b0 - rho_i1_full)
    q_p = float(4.0 * math.pi * trapezoid(r * r * rho_p, r))
    q_n = float(4.0 * math.pi * trapezoid(r * r * rho_n, r))

    r2_i0 = float(4.0 * math.pi * trapezoid((r**4) * b0, r))
    r2_i1_full = float(4.0 * math.pi * trapezoid((r**4) * rho_i1_full, r))
    r2_i1_trunc = float(4.0 * math.pi * trapezoid((r**4) * rho_i1_trunc, r))
    r_p_fm = math.sqrt(max(0.5 * (r2_i0 + r2_i1_full), 0.0)) * FM_PER_UNIT
    r2_n_full_fm2 = 0.5 * (r2_i0 - r2_i1_full) * (FM_PER_UNIT**2)
    r2_n_trunc_fm2 = 0.5 * (r2_i0 - r2_i1_trunc) * (FM_PER_UNIT**2)

    sign_idx = np.where((rho_n[:-1] > 0.0) & (rho_n[1:] <= 0.0))[0]
    k_flip = int(sign_idx[0])
    r_flip_fm = float(r[k_flip]) * FM_PER_UNIT
    q_core = float(4.0 * math.pi * trapezoid((r[: k_flip + 1] ** 2) * rho_n[: k_flip + 1], r[: k_flip + 1]))
    q_shell = float(4.0 * math.pi * trapezoid((r[k_flip:] ** 2) * rho_n[k_flip:], r[k_flip:]))

    dr = np.diff(r)
    r_max = float(r[-1])

    def _coulomb_mev(rho_arr: np.ndarray) -> float:
        integ = 4.0 * math.pi * (r * r) * rho_arr
        q_enc = np.concatenate(([0.0], np.cumsum(0.5 * (integ[:-1] + integ[1:]) * dr)))
        e_in = float(trapezoid((q_enc * q_enc) / (r * r), r))
        e_tail = float((q_enc[-1] ** 2) / r_max)
        return 0.5 * ALPHA_EM * (e_in + e_tail) * F_PI_MEV

    delta_e_em = _coulomb_mev(rho_p) - _coulomb_mev(rho_n)

    kr_end = m_pi * r_max
    c_tail = float(f_arr[-1]) * (r_max**2) / (1.0 + kr_end)
    g_a_pcac_box = float((8.0 * math.pi / 9.0) * (m_pi**2) * trapezoid((r**3) * sf, r))
    m_ball = r <= 1.80
    g_a_pcac_ball = float((8.0 * math.pi / 9.0) * (m_pi**2) * trapezoid((r[m_ball] ** 3) * sf[m_ball], r[m_ball]))
    g_a_pcac_full = g_a_pcac_box + (8.0 * math.pi / 9.0) * c_tail * (3.0 + 3.0 * kr_end + kr_end**2)
    g_a_e2 = -float((8.0 * math.pi / 9.0) * trapezoid(r * r * fp + r * s2f, r))
    g_a_e4 = -float((8.0 * math.pi / 9.0) * trapezoid(k4 * (2.0 * s2 * fp + r * s2f * (fp * fp + s2 / (r * r))), r))
    g_a_om = -float((8.0 * math.pi / 9.0) * trapezoid((g_w / TWO_PI2) * r * w0p * s2, r))
    bdy = r_max * (r_max**2 + 2.0 * k4 * float(s2[-1])) * float(fp[-1])
    g_a_noether_box = g_a_e2 + g_a_e4 + g_a_om + (8.0 * math.pi / 9.0) * bdy
    g_a_rel_diff = abs(g_a_pcac_box - g_a_noether_box) / max(abs(g_a_pcac_box), 1e-30)

    lhs_801 = float((8.0 * math.pi / 3.0) * trapezoid(g_w * (r**4) * b0 * w0, r))
    rhs_801 = lam_tor_src - float((16.0 * math.pi / 3.0) * trapezoid(r * psi * w0p, r))
    id_801_err = abs(lhs_801 - rhs_801) / max(abs(lhs_801), 1e-30) if g_w > 0.0 else 0.0
    lam_muv_min = lam_pi + lhs_801
    mu_s_over_v_conv = r2_i0 / (2.0 * lam_tot * lam_tot)
    mu_ratio_conv = (mu_s_over_v_conv + 1.0) / (mu_s_over_v_conv - 1.0)
    mu_s_over_v_min = r2_i0 / (2.0 * lam_tot * lam_muv_min)
    mu_ratio_min = (mu_s_over_v_min + 1.0) / (mu_s_over_v_min - 1.0)
    delta_n_mev = (3.0 / (2.0 * lam_tot)) * F_PI_MEV

    return {
        "B_tot": b_tot,
        "Q_p": q_p,
        "Q_n": q_n,
        "Lam_pi": lam_pi,
        "Lam_tor_src": lam_tor_src,
        "Lam_tor_eng": lam_tor_eng,
        "Lam_tot": lam_tot,
        "Lam_muV_min": lam_muv_min,
        "r2_I0": r2_i0,
        "r2_I1_full": r2_i1_full,
        "r2_I1_full_fm2": r2_i1_full * (FM_PER_UNIT**2),
        "tor_src_eng_err": abs(lam_tor_src - lam_tor_eng) / max(abs(lam_tor_src), 1e-30) if g_w > 0.0 else 0.0,
        "wrong_rad_err": abs(r2_diff_meas - r2_diff_exact) / max(abs(r2_diff_exact), 1e-30) if g_w > 0.0 else 0.0,
        "r_p_fm": r_p_fm,
        "r2_n_full_fm2": r2_n_full_fm2,
        "r2_n_trunc_fm2": r2_n_trunc_fm2,
        "r_flip_fm": r_flip_fm,
        "Q_core": q_core,
        "Q_shell": q_shell,
        "delta_E_em_MeV": delta_e_em,
        "g_A_pcac_full": g_a_pcac_full,
        "g_A_pcac_ball": g_a_pcac_ball,
        "g_A_rel_diff": g_a_rel_diff,
        "id_801_err": id_801_err,
        "mu_ratio_min": mu_ratio_min,
        "mu_ratio_conv": mu_ratio_conv,
        "Delta_N_MeV": delta_n_mev,
    }


def verify_external_field_variations(
    sol: Any,
    sol_tor: Any,
    prof: dict[str, Any],
    obs: dict[str, float],
    m_v: float = M_V_P282,
    k4: float = KAPPA4_P282,
    g_w: float = G_OMEGA_P282,
    r_min: float = 1e-3,
    delta_t: float = 1e-4,
    delta_m: float = 1e-4,
) -> dict[str, float]:
    """
    Independent external-field source variations on the UNELIMINATED P283 radial action:
      1. Temporal isovector source v_0^3(r) = delta * f(r) added to axis-3 isorotation
         Omega_eff(r) = 1 + delta * f(r), solving the stationary spatial vector response
         Psi(r; +/- delta) ANEW via BVP at each +/- delta, and evaluating the uneliminated
         Lagrangian L_tot = L_{pi+E4}(Omega_eff) + L_omega[Psi; Omega_eff].
         Checks f(r) = 1, r^2, localized core probe, and localized shell probe against
         analytic integrals of rho_{I=1}^{full}(r).
      2. Spatial magnetic probe A^3 = 1/2 delta (e_z x r) on the uneliminated minimally
         gauged static energy E_unelim[omega_0; delta], re-solving BOTH L=0 (monopole)
         and L=2 (quadrupole) stationary omega_0 responses ANEW at +/- delta.
         Checks 2 * dE_unelim/d(delta)|_0 against Lam_{mu_V}^{min}.
    """
    rq = np.asarray(prof["r"], dtype=np.float64)
    r_max = float(rq[-1])
    f_arr = np.asarray(prof["F"], dtype=np.float64)
    fp_arr = np.asarray(prof["Fp"], dtype=np.float64)
    psi_arr = np.asarray(prof["psi"], dtype=np.float64)
    sf = np.sin(f_arr)
    s2 = sf * sf

    lam_pi_r = (2.0 / 3.0) * s2 * (1.0 + k4 * (fp_arr * fp_arr + s2 / (rq * rq)))
    w_src = -(4.0 * g_w / (3.0 * math.pi)) * psi_arr * fp_arr * s2
    lam_tor_r = w_src / (4.0 * math.pi * rq * rq)
    lam_tot = obs["Lam_tot"]
    rho_i1_full = (lam_pi_r + lam_tor_r) / lam_tot

    rbm = np.geomspace(r_min, r_max, 400)
    rbm[0], rbm[-1] = r_min, r_max
    psi_base = sol_tor.sol(rbm)

    def eval_uneliminated_temporal_L(probe_fn: Callable[[np.ndarray], np.ndarray], eps: float) -> float:
        def ode_psi(r, y):
            psi_, psip_ = y
            fv, fpv, _, _ = sol.sol(r)
            om_eff = 1.0 + eps * probe_fn(r)
            return np.vstack([
                psip_,
                (2.0 / (r * r) + m_v * m_v) * psi_ + (g_w / TWO_PI2) * fpv * (np.sin(fv) ** 2) * om_eff,
            ])

        def bc_psi(ya, yb):
            return np.array([r_min * ya[1] - 2.0 * ya[0], yb[1] + m_v * yb[0]])

        sol_p = solve_bvp(ode_psi, bc_psi, rbm, psi_base, tol=1e-10, bc_tol=1e-12, max_nodes=40000)
        if not sol_p.success:
            raise RuntimeError(f"Temporal probe vector BVP failed (eps={eps}): {sol_p.message}")
        psi_q, psip_q = sol_p.sol(rq)
        om_q = 1.0 + eps * probe_fn(rq)

        l_pi = 0.5 * 4.0 * math.pi * trapezoid((rq * rq) * lam_pi_r * (om_q * om_q), rq)
        l_om = trapezoid(
            -(4.0 * math.pi / 3.0) * (psip_q * psip_q + (2.0 / (rq * rq) + m_v * m_v) * (psi_q * psi_q))
            - (4.0 * g_w / (3.0 * math.pi)) * psi_q * fp_arr * s2 * om_q,
            rq,
        )
        return float(l_pi + l_om)

    def temporal_probe(probe_fn: Callable[[np.ndarray], np.ndarray]) -> tuple[float, float, float]:
        lp = eval_uneliminated_temporal_L(probe_fn, +delta_t)
        lm = eval_uneliminated_temporal_L(probe_fn, -delta_t)
        num_val = (lp - lm) / (2.0 * delta_t * lam_tot)
        ana_val = float(4.0 * math.pi * trapezoid((rq * rq) * rho_i1_full * probe_fn(rq), rq))
        rel_err = abs(num_val - ana_val) / max(abs(ana_val), 1e-12)
        return num_val, ana_val, rel_err

    q_i1_num, q_i1_ana, q_i1_err = temporal_probe(lambda r: np.ones_like(r))
    r2_i1_num, r2_i1_ana, r2_i1_err = temporal_probe(lambda r: r * r)
    core_num, core_ana, core_err = temporal_probe(lambda r: np.exp(-((r / 0.25) ** 2)))
    shell_num, shell_ana, shell_err = temporal_probe(lambda r: np.exp(-(((r - 0.50) / 0.18) ** 2)))

    # Spatial magnetic probe A^3 = 1/2 delta (e_z x r) on the uneliminated minimally gauged static action:
    #   B^0_min(A^3) = (1 + 1/2 delta r^2 sin^2 theta) B^0(r)
    #                = [1 + (1/3) delta r^2] B^0(r)  -  [(1/3) delta r^2] B^0(r) P_2(cos theta).
    # Stationary vector response omega_0(r, theta) = u_0(r)/r + (u_2(r)/r) P_2(cos theta), solved ANEW at +/- delta.
    _, _, u_base, up_base = sol.sol(rbm)
    y0_guess = np.vstack([u_base, up_base])
    y2_guess = np.zeros_like(y0_guess)

    def eval_uneliminated_magnetic_E(eps: float) -> float:
        cc = g_w / TWO_PI2

        def ode_u0(r, y):
            u_, up_ = y
            fv, fpv, _, _ = sol.sol(r)
            s2v = np.sin(fv) ** 2
            # u_0'' - m_V^2 u_0 = -g_w r B^0 (1 + (eps/3) r^2) = +cc * fpv * s2v / r * (1 + (eps/3) r^2)
            upp_ = (m_v * m_v) * u_ + cc * fpv * (s2v / r) * (1.0 + (eps / 3.0) * (r * r))
            return np.vstack([up_, upp_])

        def bc_u0(ya, yb):
            # Regularity u_0(r) = c1 r + c3 r^3 + ... => r u_0' - u_0 = 2 c3 r^3
            fv0, fpv0, _, _ = sol.sol(np.array([r_min]))
            src0 = cc * (fpv0[0] ** 3) * r_min * (1.0 + (eps / 3.0) * (r_min * r_min))
            bc_a = (r_min * ya[1] - ya[0]) - (1.0 / 3.0) * ((m_v * m_v) * ya[0] + src0) * (r_min**2)
            return np.array([bc_a, yb[1] + m_v * yb[0]])

        sol_u0 = solve_bvp(ode_u0, bc_u0, rbm, y0_guess, tol=1e-10, bc_tol=1e-12, max_nodes=40000)
        if not sol_u0.success:
            raise RuntimeError(f"Magnetic probe L=0 omega_0 BVP failed (eps={eps}): {sol_u0.message}")

        def ode_u2(r, y):
            u_, up_ = y
            fv, fpv, _, _ = sol.sol(r)
            s2v = np.sin(fv) ** 2
            # B^0_{L=2} = -(eps/3) r^2 B^0 => -g_w r B^0_{L=2} = -(eps/3) cc * fpv * s2v * r
            upp_ = (6.0 / (r * r) + m_v * m_v) * u_ - (eps / 3.0) * cc * fpv * s2v * r
            return np.vstack([up_, upp_])

        def bc_u2(ya, yb):
            # Regularity u_2(r) ~ c r^3 near r=0 => r u_2' - 3 u_2 = 0
            return np.array([r_min * ya[1] - 3.0 * ya[0], yb[1] + m_v * yb[0]])

        sol_u2 = solve_bvp(ode_u2, bc_u2, rbm, y2_guess, tol=1e-10, bc_tol=1e-12, max_nodes=40000)
        if not sol_u2.success:
            raise RuntimeError(f"Magnetic probe L=2 omega_0 BVP failed (eps={eps}): {sol_u2.message}")

        u0_q, u0p_q = sol_u0.sol(rq)
        u2_q, u2p_q = sol_u2.sol(rq)
        b0_q = -(1.0 / TWO_PI2) * (s2 / (rq * rq)) * fp_arr

        # Exact angularly-integrated E_2(A^3) and E_4(A^3) on the minimally gauged hedgehog:
        e2_d = 2.0 * math.pi * trapezoid(
            (rq * rq) * (fp_arr * fp_arr + (s2 / (rq * rq)) * (2.0 + (2.0 / 3.0) * eps * (rq * rq) + (2.0 / 15.0) * (eps**2) * (rq**4))),
            rq,
        )
        e4_d = 2.0 * math.pi * k4 * trapezoid(
            (rq * rq) * (
                (s2 / (rq * rq)) * (fp_arr * fp_arr + s2 / (rq * rq))
                * (1.0 + (2.0 / 3.0) * eps * (rq * rq) + (2.0 / 15.0) * (eps**2) * (rq**4))
                + (s2 / (rq * rq)) * (fp_arr * fp_arr)
            ),
            rq,
        )
        # Exact uneliminated static omega_0 energy:
        #   E_omega[u_0, u_2; eps] = int [ g_w omega_0 B^0_min - 1/2 |grad omega_0|^2 - 1/2 m_V^2 omega_0^2 ] d^3x
        # Note: int d^3x |grad(u_0/r)|^2 = 4 pi int (r w_0')^2 dr, and
        #       int d^3x |grad((u_2/r) P_2)|^2 = (4 pi / 5) int [ (u_2' - u_2/r)^2 + 6 (u_2/r)^2 ] dr.
        w0p_0 = (rq * u0p_q - u0_q) / (rq * rq)
        e_om_0 = 4.0 * math.pi * trapezoid(
            g_w * rq * u0_q * b0_q * (1.0 + (eps / 3.0) * (rq * rq))
            - 0.5 * ((rq * w0p_0) ** 2 + (m_v * u0_q) ** 2),
            rq,
        )
        w2p = u2p_q - u2_q / rq
        e_om_2 = (4.0 * math.pi / 5.0) * trapezoid(
            g_w * rq * u2_q * b0_q * (-(eps / 3.0) * (rq * rq))
            - 0.5 * (w2p * w2p + (6.0 / (rq * rq) + m_v * m_v) * (u2_q * u2_q)),
            rq,
        )
        return float(e2_d + e4_d + e_om_0 + e_om_2)

    ep = eval_uneliminated_magnetic_E(+delta_m)
    em = eval_uneliminated_magnetic_E(-delta_m)
    lam_muv_num = 2.0 * (ep - em) / (2.0 * delta_m)
    lam_muv_ana = obs["Lam_muV_min"]
    mag_a3_err = abs(lam_muv_num - lam_muv_ana) / max(abs(lam_muv_ana), 1e-12)

    return {
        "f1_Q_I1": q_i1_num,
        "f1_Q_I1_rel_err": q_i1_err,
        "fr2_r2_I1_fm2": r2_i1_num * (FM_PER_UNIT**2),
        "fr2_r2_I1_rel_err": r2_i1_err,
        "core_probe_num": core_num,
        "core_probe_ana": core_ana,
        "core_probe_rel_err": core_err,
        "shell_probe_num": shell_num,
        "shell_probe_ana": shell_ana,
        "shell_probe_rel_err": shell_err,
        "mag_A3_Lam_muV_num": lam_muv_num,
        "mag_A3_Lam_muV_ana": lam_muv_ana,
        "mag_A3_rel_err": mag_a3_err,
    }


def run_unit_test() -> dict[str, Any]:
    """Fast pre-merge CPU unit test of P283 radial BVP + uneliminated external-field variations."""
    t0 = time.perf_counter()
    prof7, sol7, sol_tor7 = solve_p283_radial_bvp(r_max=7.0, n_q=5000)
    obs7 = compute_radial_observables(prof7)
    ext7 = verify_external_field_variations(sol7, sol_tor7, prof7, obs7)

    prof_sk, _, _ = solve_p283_radial_bvp(r_max=7.0, n_q=5000, g_w=0.0)
    obs_sk = compute_radial_observables(prof_sk, g_w=0.0)
    ga_drop = (obs7["g_A_pcac_full"] - obs_sk["g_A_pcac_full"]) / obs7["g_A_pcac_full"]

    passed = (
        abs(obs7["B_tot"] - 1.0) < 1e-5
        and abs(obs7["Q_p"] - 1.0) < 1e-5
        and abs(obs7["Q_n"]) < 1e-5
        and obs7["tor_src_eng_err"] < 1e-5
        and obs7["wrong_rad_err"] < 1e-8
        and obs7["g_A_rel_diff"] < 1e-6
        and obs7["id_801_err"] < 1e-8
        and ext7["f1_Q_I1_rel_err"] < 1e-6
        and ext7["fr2_r2_I1_rel_err"] < 1e-6
        and ext7["core_probe_rel_err"] < 1e-6
        and ext7["shell_probe_rel_err"] < 1e-6
        and ext7["mag_A3_rel_err"] < 1e-6
        and ga_drop >= 0.15
        and abs(obs_sk["Lam_tor_src"]) < 1e-12
    )
    return {
        "mode": "unit_test",
        "passed": passed,
        "wall_s": time.perf_counter() - t0,
        "obs_rmax7": obs7,
        "external_field_variations": ext7,
        "mut_no_omega_gA_drop": ga_drop,
        "mut_no_omega_gA": obs_sk["g_A_pcac_full"],
    }


def run_production(out_path: Path) -> dict[str, Any]:
    """Full registered M13.8 Rows 13 & 14 radial payload (r_max=7.0, 9.0, mut_no_omega, ext vars)."""
    t0 = time.perf_counter()
    prof7, sol7, sol_tor7 = solve_p283_radial_bvp(r_max=7.0, n_q=5000)
    obs7 = compute_radial_observables(prof7)
    ext7 = verify_external_field_variations(sol7, sol_tor7, prof7, obs7)

    prof9, _, _ = solve_p283_radial_bvp(r_max=9.0, n_q=5000)
    obs9 = compute_radial_observables(prof9)

    prof_no_om, _, _ = solve_p283_radial_bvp(r_max=7.0, n_q=5000, g_w=0.0)
    obs_no_om = compute_radial_observables(prof_no_om, g_w=0.0)

    payload = {
        "radial_rmax7": prof7,
        "radial_rmax9": prof9,
        "mut_no_omega_profile": prof_no_om,
        "external_field_variations": {
            "f1_Q_I1": ext7["f1_Q_I1"],
            "fr2_r2_I1_fm2": ext7["fr2_r2_I1_fm2"],
            "core_probe_rel_err": ext7["core_probe_rel_err"],
            "shell_probe_rel_err": ext7["shell_probe_rel_err"],
            "mag_A3_rel_err": ext7["mag_A3_rel_err"],
        },
        "diagnostics": {
            "wall_s": time.perf_counter() - t0,
            "obs_rmax7": obs7,
            "obs_rmax9": obs9,
            "obs_mut_no_omega": obs_no_om,
            "external_field_variations_detail": ext7,
        },
        "embedded_summary": {
            "mu_ratio_min": obs7["mu_ratio_min"],
            "g_A_pcac_full": obs7["g_A_pcac_full"],
            "r2_n_full_fm2": obs7["r2_n_full_fm2"],
            "r_p_fm": obs7["r_p_fm"],
            "Delta_N_MeV": obs7["Delta_N_MeV"],
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=1, allow_nan=False), encoding="utf-8")
    return payload["diagnostics"]


def main() -> int:
    ap = argparse.ArgumentParser(description="M13.8 P283 1D radial BVP & external-field variations.")
    ap.add_argument("--mode", choices=("unit_test", "production"), default="unit_test")
    ap.add_argument(
        "--allow-registered-runs",
        action="store_true",
        help="Required safety interlock for registered M13.8 production output (post-PR-#851 merge ONLY).",
    )
    ap.add_argument("--out", type=Path, default=Path("m13_8_p283_radial.json"))
    args = ap.parse_args()

    if args.mode == "unit_test":
        res = run_unit_test()
        print(json.dumps(res, indent=2, allow_nan=False))
        return 0 if res["passed"] else 1

    if not args.allow_registered_runs:
        print(
            "[ABORT] Registered M13.8 production runs require --allow-registered-runs "
            "(strictly forbidden prior to PR #851 merge).",
            file=sys.stderr,
        )
        return 2

    diag = run_production(args.out)
    print(json.dumps(diag, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
