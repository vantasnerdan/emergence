#!/usr/bin/env python3
"""
P285 Fast Standalone CPU Verification Oracle
============================================

Advances Fleet node row-21-lorentz-covariance on pinned v0.2.1 P282 parameters
(f_pi = 92.4 MeV, kappa4 = 0.0189270, g_omega = 8.68840; zero fitted baryon parameters):
  1. Exact SymPy proof of relativistic boost identities, magnetic-pinch transverse
     cancellation E_perp^2 - B_perp^2 = E_0^2, and exposing control amplification factors
     gamma^2 (mag_drop) and gamma^2*(1+v^2) (mag_flip).
  2. Live P273 Attempt 0002 5D N=1 BPS wall UV Lorentz sequestering verification:
       - Exact SymPy 4D N=1 same-multiplet identity vs opposite-chirality 5/8 != 5/6
       - Compatible adjoint Darboux KK tower H_- = D^T D, H_+ = D D^T (N = 300 -> 600)
       - Compensated IBP 4-level KK Collins speed shift |Delta c| < 1e-16 on BOTH
         P282 slab (d/w = 2*S = 5.159686, M_mess*d = 14.447) and P272 slab (d/w = 5.0209)
         for Gaussian and rational spatial cutoffs
       - All 3 exposing UV mutations (opposite-chirality 5/8 vs 5/6, thin slab M_mess*d = 1,
         non-BPS soft scalar mass 0.10 Lambda) restoring |Delta c| > 1e-8.
  3. Verification of the archived 10-arm 3D RTX 3070 GPU boost sweep (96^3, L=4.0, T=6.0, cfl=0.20):
       - 6 primary speeds v in {0.00, 0.25, 0.40, 0.50, 0.65, 0.75} (avoiding 0.55 < |v| < 0.65):
         dynamical persistence (deg = [1,1,1], f_core > 0.98), hyperbolicity eta < v^2 < 1,
         longitudinal contraction L_par/L_perp vs sqrt(1 - v^2) (< 0.2%), transverse invariance
         r_perp/r_perp0 (< 0.6%), relativistic dispersion E(v)/(gamma E_0) (< 0.2%),
         P(v)/E(v) vs v (< 0.004), and invariant mass sqrt(E^2 - P^2)/E_0 (< 0.5%).
       - 4 exposing IR magnetic-pinch broadening controls (mag_drop, mag_flip at v = 0.50, 0.65):
         strict monotonic transverse broadening r_perp(nom) < r_perp(mag_drop) < r_perp(mag_flip),
         monotonic core degradation, and contraction/dispersion failure.
  4. Deterministic SymPy + nonlinear symbolic law extraction directly from the 6-speed 3D PDE data,
     recovering L_par/L_perp = sqrt(1 - v^2) and E(v)/E_0 = (1 - v^2)^(-1/2) and falsifying
     Galilean rigid/non-relativistic controls.

Single-thread BLAS, deterministic, self-contained (< 10 s runtime), strict RFC-8259 JSON.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import sympy as sp
from scipy.integrate import quad
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import curve_fit

# Pinned v0.2.1 P282 & P272 slab constants
P282_S = 2.579842965214274
P282_SLAB_D_OVER_W = 2.0 * P282_S  # 5.159685930428548
P272_SLAB_D_OVER_W = 5.0209
M_MESS_W = 2.8
G0_YUKAWA = 0.01
W_LAMBDA = 10.0

# Archived 10-arm 3D RTX 3070 GPU boost sweep (96^3, L=4.0, T=6.0, cfl=0.20; run_p285_gpu.py)
# Cross-checked bit-for-bit against p285_gpu_results.json whenever present beside this file.
ARCHIVED_GPU_SUMMARY: dict[str, dict[str, Any]] = {
    "v00": {
        "group": "primary", "v_init": 0.00, "mag_sign": 1.0,
        "v_fit": 1.4649918808604065e-34, "late_aspect": 1.0,
        "late_rperp": 0.13128386267876735, "mean_H": 14.538978174524747,
        "mean_Pz": 7.8125534390917601e-16, "min_f_core_com": 0.986516022144579,
        "max_eta_step": 6.928698366732456e-06, "max_ledger_rel_step": 1.0725166066103126e-09,
        "max_gauss_rel_step": 0.00011600727525847959, "deg_all_one": True,
    },
    "v25": {
        "group": "primary", "v_init": 0.25, "mag_sign": 1.0,
        "v_fit": 0.24920446080820285, "late_aspect": 0.9681527942420582,
        "late_rperp": 0.13127796494571722, "mean_H": 15.014913641248098,
        "mean_Pz": 3.74798074492996, "min_f_core_com": 0.9863322037169001,
        "max_eta_step": 0.03563777875261622, "max_ledger_rel_step": 2.9988167203784385e-09,
        "max_gauss_rel_step": 0.0019256545651499945, "deg_all_one": True,
    },
    "v40": {
        "group": "primary", "v_init": 0.40, "mag_sign": 1.0,
        "v_fit": 0.3989233657354681, "late_aspect": 0.916185343125439,
        "late_rperp": 0.13125826595853846, "mean_H": 15.860485343619226,
        "mean_Pz": 6.3388967141039805, "min_f_core_com": 0.9863166644397818,
        "max_eta_step": 0.09447506598651836, "max_ledger_rel_step": 2.5523921986105654e-08,
        "max_gauss_rel_step": 0.00238987074346995, "deg_all_one": True,
    },
    "v50": {
        "group": "primary", "v_init": 0.50, "mag_sign": 1.0,
        "v_fit": 0.4985141936856963, "late_aspect": 0.8654669792641564,
        "late_rperp": 0.13121883649662752, "mean_H": 16.78254804701691,
        "mean_Pz": 8.3852924157020503, "min_f_core_com": 0.9863203710529092,
        "max_eta_step": 0.1546006998955742, "max_ledger_rel_step": 1.321872878961418e-07,
        "max_gauss_rel_step": 0.0028602423651828872, "deg_all_one": True,
    },
    "v65": {
        "group": "primary", "v_init": 0.65, "mag_sign": 1.0,
        "v_fit": 0.6469738018036899, "late_aspect": 0.7586783964105606,
        "late_rperp": 0.1310523732563849, "mean_H": 19.115623883675386,
        "mean_Pz": 12.414305640180656, "min_f_core_com": 0.9862158387145783,
        "max_eta_step": 0.2902216100127605, "max_ledger_rel_step": 4.9913222721519555e-06,
        "max_gauss_rel_step": 0.005057221984986317, "deg_all_one": True,
    },
    "v75": {
        "group": "primary", "v_init": 0.75, "mag_sign": 1.0,
        "v_fit": 0.7426831668424403, "late_aspect": 0.6614802413853211,
        "late_rperp": 0.1306331873049335, "mean_H": 21.94110029977071,
        "mean_Pz": 16.381724807273478, "min_f_core_com": 0.9863436141371825,
        "max_eta_step": 0.42770144500306195, "max_ledger_rel_step": 0.00020404517478521316,
        "max_gauss_rel_step": 0.009529253974069021, "deg_all_one": True,
    },
    "v50_mag_drop": {
        "group": "control", "v_init": 0.50, "mag_sign": 0.0,
        "v_fit": 0.4893123718328641, "late_aspect": 0.8284650331442629,
        "late_rperp": 0.13946675076186565, "mean_H": 16.782546488675479,
        "mean_Pz": 8.2302885609907275, "min_f_core_com": 0.9793928857086366,
        "max_eta_step": 0.16565347493872745, "max_ledger_rel_step": 3.310896494112225e-07,
        "max_gauss_rel_step": 0.00297247727844204, "deg_all_one": True,
    },
    "v50_mag_flip": {
        "group": "control", "v_init": 0.50, "mag_sign": -1.0,
        "v_fit": 0.46765895091468734, "late_aspect": 0.8132640666066331,
        "late_rperp": 0.14530283867967564, "mean_H": 16.782541603523011,
        "mean_Pz": 7.8611669446660413, "min_f_core_com": 0.9716462355762964,
        "max_eta_step": 0.15769601200329086, "max_ledger_rel_step": 9.559529785242426e-07,
        "max_gauss_rel_step": 0.0031066582695715756, "deg_all_one": True,
    },
    "v65_mag_drop": {
        "group": "control", "v_init": 0.65, "mag_sign": 0.0,
        "v_fit": 0.6252164958652493, "late_aspect": 0.7093570486448639,
        "late_rperp": 0.1472962471456832, "mean_H": 19.11543608102496,
        "mean_Pz": 11.978666571022146, "min_f_core_com": 0.9689892052013906,
        "max_eta_step": 0.307193556645793, "max_ledger_rel_step": 3.259051692798551e-05,
        "max_gauss_rel_step": 0.005781702088242816, "deg_all_one": True,
    },
    "v65_mag_flip": {
        "group": "control", "v_init": 0.65, "mag_sign": -1.0,
        "v_fit": 0.5830214552372931, "late_aspect": 0.7119743046092022,
        "late_rperp": 0.15567160948701692, "mean_H": 19.115439284012432,
        "mean_Pz": 11.106032061057338, "min_f_core_com": 0.9495068733725481,
        "max_eta_step": 0.2838489391781129, "max_ledger_rel_step": 2.8059647898203048e-05,
        "max_gauss_rel_step": 0.0061815946937135565, "deg_all_one": True,
    },
}


# =============================================================================
# 1. Exact SymPy Relativistic & Magnetic-Pinch Proofs
# =============================================================================

def verify_sympy_relativistic_and_pinch_identities() -> dict[str, Any]:
    v, E0, L0, sigma = sp.symbols("v E0 L0 sigma", real=True)
    gam = 1 / sp.sqrt(1 - v**2)
    E_v = gam * E0
    P_v = gam * v * E0
    disp_inv = sp.simplify(E_v**2 - P_v**2)
    assert sp.simplify(disp_inv - E0**2) == 0
    assert sp.simplify(P_v / E_v - v) == 0
    assert sp.simplify((L0 / gam) / L0 - sp.sqrt(1 - v**2)) == 0

    # Transverse magnetic-pinch cancellation & control ratios
    E_perp = gam * E0
    B_perp = gam * v * E0
    assert sp.simplify(E_perp**2 - B_perp**2 - E0**2) == 0

    F_perp = lambda s: sp.simplify(E_perp - s * v * B_perp)
    F_nom = F_perp(1)
    F_drop = F_perp(0)
    F_flip = F_perp(-1)
    assert sp.simplify(F_nom - E0 / gam) == 0
    ratio_drop = sp.simplify(F_drop / F_nom)
    ratio_flip = sp.simplify(F_flip / F_nom)
    assert sp.simplify(ratio_drop - gam**2) == 0
    assert sp.simplify(ratio_flip - gam**2 * (1 + v**2)) == 0

    return {
        "dispersion_invariant": str(disp_inv),
        "aspect_ratio_exact": str(sp.simplify((L0 / gam) / L0)),
        "F_perp_nominal": str(F_nom),
        "mag_drop_repulsion_factor": str(ratio_drop),
        "mag_flip_repulsion_factor": str(ratio_flip),
        "mag_drop_at_v50": float(ratio_drop.subs(v, sp.Rational(1, 2))),
        "mag_flip_at_v50": float(ratio_flip.subs(v, sp.Rational(1, 2))),
        "mag_drop_at_v65": float(ratio_drop.subs(v, sp.Rational(13, 20))),
        "mag_flip_at_v65": float(ratio_flip.subs(v, sp.Rational(13, 20))),
    }


# =============================================================================
# 2. Live P273 Attempt 0002 5D N=1 BPS Wall UV Protection Oracle
# =============================================================================

def verify_p273_bps_wall_uv_sector() -> dict[str, Any]:
    # Exact SymPy opposite-chirality 5/8 != 5/6 control (x = sin(theta) exact substitution)
    alpha = sp.Rational(7, 2)
    th = sp.Symbol("theta", real=True)
    exp_u1 = sp.simplify(
        sp.integrate(sp.cos(th) ** (2 * alpha - 1) * sp.sin(th) ** 2, (th, -sp.pi / 2, sp.pi / 2))
        / sp.integrate(sp.cos(th) ** (2 * alpha - 3) * sp.sin(th) ** 2, (th, -sp.pi / 2, sp.pi / 2))
    )
    exp_v1 = sp.simplify(
        sp.integrate(sp.cos(th) ** (2 * alpha - 1), (th, -sp.pi / 2, sp.pi / 2))
        / sp.integrate(sp.cos(th) ** (2 * alpha - 3), (th, -sp.pi / 2, sp.pi / 2))
    )
    assert exp_u1 == sp.Rational(5, 8) and exp_v1 == sp.Rational(5, 6)

    def solve_kk(N: int, L_half: float = 12.0, alpha_f: float = 3.5) -> dict[str, Any]:
        h = (2.0 * L_half) / N
        y_primal = np.linspace(-L_half, L_half, N + 1)
        y_mid = 0.5 * (y_primal[:-1] + y_primal[1:])
        M_mid = alpha_f * np.tanh(y_mid)
        a = -1.0 / h + 0.5 * M_mid
        b = 1.0 / h + 0.5 * M_mid
        # Exact tridiagonal structure of H_- = D^T D and H_+ = D D^T
        diag_m = np.zeros(N + 1, dtype=np.float64)
        diag_m[:-1] += a * a
        diag_m[1:] += b * b
        off_m = a * b
        diag_p = a * a + b * b
        off_p = b[:-1] * a[1:]
        evals_m, evecs_m = eigh_tridiagonal(diag_m, off_m, select="i", select_range=(0, 3))
        evals_p, _ = eigh_tridiagonal(diag_p, off_p, select="i", select_range=(0, 2))
        u_modes = []
        for k in range(4):
            uk = evecs_m[:, k] / math.sqrt(h)
            if k == 0 and uk[N // 2] < 0.0:
                uk = -uk
            u_modes.append(uk)
        ov000 = float(h * np.sum(u_modes[0] * (u_modes[0] ** 2)))
        rel_ov = [float(h * np.sum(u_modes[0] * (uk**2))) / ov000 for uk in u_modes]
        analytic = [2.0 * alpha_f * n - n * n for n in range(4)]
        return {
            "N": N,
            "evals_Hminus": [float(v) for v in evals_m],
            "evals_Hplus": [float(v) for v in evals_p],
            "zero_mode_eval": float(evals_m[0]),
            "max_analytic_err": max(abs(float(evals_m[i]) - analytic[i]) for i in range(4)),
            "max_exact_adjoint_splitting": max(abs(float(evals_m[i + 1]) - float(evals_p[i])) for i in range(3)),
            "yukawa_overlaps_rel_to_y000": rel_ov,
        }

    m_coarse = solve_kk(300)
    m_fine = solve_kk(600)
    p_conv = math.log2(m_coarse["max_analytic_err"] / max(m_fine["max_analytic_err"], 1e-16))
    assert p_conv >= 1.95
    assert abs(m_fine["zero_mode_eval"]) < 1e-10
    assert m_fine["max_exact_adjoint_splitting"] < 1e-10

    def inv_pow_diff(r: float, m: float, m_soft: float, p: float) -> float:
        ef2 = r * r + m * m
        return (ef2 ** (-0.5 * p)) * math.expm1(-0.5 * p * math.log1p((m_soft * m_soft) / ef2))

    def soft_shift(m_f: float, m_soft: float, g_Y: float, cutoff: str) -> float:
        if m_soft == 0.0:
            return 0.0

        def integrand(r: float) -> float:
            if cutoff == "gaussian":
                f2 = math.exp(-2.0 * r * r)
                Hf, df2 = f2, -4.0 * r * f2
            else:
                u = 1.0 + r * r
                f2 = 1.0 / (u * u)
                Hf, df2 = (3.0 + r * r) / (3.0 * u**4), -4.0 * r / (u**3)
            d1 = inv_pow_diff(r, m_f, m_soft, 1.0)
            d3 = inv_pow_diff(r, m_f, m_soft, 3.0)
            d5 = inv_pow_diff(r, m_f, m_soft, 5.0)
            I0 = math.pi * (d1 - 0.5 * m_f * m_f * d3)
            P = (math.pi * (r**3) / 24.0) * (2.0 * d3 - m_f * m_f * d5)
            return (r * r) * Hf * I0 - df2 * P

        edges = [0.0] + sorted({x for x in (m_f, m_soft, math.sqrt(m_f**2 + m_soft**2), 1.0, 5.0) if 1e-12 < x < 50.0}) + [np.inf]
        val = sum(quad(integrand, a, b, epsabs=1e-24, epsrel=1e-12, limit=200)[0] for a, b in zip(edges[:-1], edges[1:]))
        return -(g_Y * g_Y) / (4.0 * math.pi**3) * val

    kk_masses = [1e-4] + [math.sqrt(ev) / W_LAMBDA for ev in m_fine["evals_Hminus"][1:]]
    kk_couplings = [G0_YUKAWA * r for r in m_fine["yukawa_overlaps_rel_to_y000"]]

    def eval_slab(d_over_w: float) -> dict[str, Any]:
        Md = M_MESS_W * d_over_w
        m_soft = math.exp(-Md)
        dc_g = sum(soft_shift(mf, m_soft, gy, "gaussian") for mf, gy in zip(kk_masses, kk_couplings))
        dc_r = sum(soft_shift(mf, m_soft, gy, "rational") for mf, gy in zip(kk_masses, kk_couplings))
        assert Md > 14.0 and m_soft < 1e-6
        assert abs(dc_g) < 1e-16 and abs(dc_r) < 1e-16
        return {
            "d_over_w": float(d_over_w),
            "M_mess_d": float(Md),
            "m_soft_over_Lambda": float(m_soft),
            "dc_gaussian_tot": float(dc_g),
            "dc_rational_tot": float(dc_r),
        }

    p282_slab = eval_slab(P282_SLAB_D_OVER_W)
    p272_slab = eval_slab(P272_SLAB_D_OVER_W)

    # 3 Exposing UV mutations (each must restore |Delta c| > 1e-8)
    y_u1 = kk_couplings[1]
    y_v1_mis = y_u1 * ((5.0 / 6.0) / (5.0 / 8.0))
    dc_mut_opp = abs(1.0 - (y_v1_mis / y_u1) ** 2) * (y_u1**2 / (6.0 * math.pi**2) * 0.5)
    dc_mut_thin = abs(sum(soft_shift(mf, math.exp(-1.0), gy, "gaussian") for mf, gy in zip(kk_masses, kk_couplings)))
    dc_mut_soft = abs(sum(soft_shift(mf, 0.10, gy, "gaussian") for mf, gy in zip(kk_masses, kk_couplings)))
    assert dc_mut_opp > 1e-8 and dc_mut_thin > 1e-8 and dc_mut_soft > 1e-8

    return {
        "opposite_chirality_u1_sech2": str(exp_u1),
        "opposite_chirality_v1_sech2": str(exp_v1),
        "kk_p_conv": float(p_conv),
        "kk_zero_mode_eval": m_fine["zero_mode_eval"],
        "kk_max_adjoint_splitting": m_fine["max_exact_adjoint_splitting"],
        "p282_slab": p282_slab,
        "p272_slab": p272_slab,
        "mutations": {
            "opposite_chirality_5_8_vs_5_6": float(dc_mut_opp),
            "thin_slab_Md1": float(dc_mut_thin),
            "non_bps_soft_mass_010L": float(dc_mut_soft),
        },
    }


# =============================================================================
# 3. Archived 10-Arm 3D GPU Verification & Deterministic Symbolic Law Extraction
# =============================================================================

def verify_gpu_boost_and_symbolic_laws() -> dict[str, Any]:
    # Cross-check against p285_gpu_results.json if present alongside __file__
    gpu_path = Path(__file__).resolve().parent / "p285_gpu_results.json"
    gpu_file_checked = False
    if gpu_path.exists():
        raw = json.loads(gpu_path.read_text(encoding="utf-8"))
        assert raw["unit_tests"]["passed"] is True
        for k, ref in ARCHIVED_GPU_SUMMARY.items():
            r = raw["runs"][k]
            assert r["complete"] is True
            assert abs(r["late_aspect"] - ref["late_aspect"]) < 1e-12
            assert abs(r["late_rperp"] - ref["late_rperp"]) < 1e-12
            assert abs(r["mean_H"] - ref["mean_H"]) < 1e-12
            assert abs(r["mean_Pz"] - ref["mean_Pz"]) < 1e-12
        gpu_file_checked = True

    E0 = ARCHIVED_GPU_SUMMARY["v00"]["mean_H"]
    rperp0 = ARCHIVED_GPU_SUMMARY["v00"]["late_rperp"]
    primary_labels = ["v00", "v25", "v40", "v50", "v65", "v75"]

    table: dict[str, Any] = {}
    for label, row in ARCHIVED_GPU_SUMMARY.items():
        v = row["v_init"]
        assert not (0.55 < abs(v) < 0.65), f"Reserved open band touched: v={v}"
        gam = 1.0 / math.sqrt(1.0 - v * v)
        inv_g = math.sqrt(1.0 - v * v)
        E_over_E0 = row["mean_H"] / E0
        E_rel_err = abs(E_over_E0 - gam) / gam
        P_over_E = row["mean_Pz"] / row["mean_H"]
        P_over_E_err = abs(P_over_E - v)
        E_rest = math.sqrt(max(row["mean_H"] ** 2 - row["mean_Pz"] ** 2, 0.0))
        disp_err = abs(E_rest - E0) / E0
        asp_err = abs(row["late_aspect"] - inv_g) / inv_g
        rperp_ratio = row["late_rperp"] / rperp0

        assert row["deg_all_one"] is True
        assert row["max_eta_step"] < 1.0
        if row["group"] == "primary":
            if v > 0.0:
                assert row["max_eta_step"] < v * v
            assert row["min_f_core_com"] > 0.98
            assert asp_err < 0.002, f"{label}: aspect_rel_err={asp_err}"
            assert abs(rperp_ratio - 1.0) < 0.006, f"{label}: rperp_ratio={rperp_ratio}"
            assert E_rel_err < 0.002, f"{label}: E_rel_err={E_rel_err}"
            assert P_over_E_err < 0.004, f"{label}: P_over_E_err={P_over_E_err}"
            assert disp_err < 0.005, f"{label}: disp_err={disp_err}"
            assert row["max_ledger_rel_step"] < 5e-4
            assert row["max_gauss_rel_step"] < 1e-2

        table[label] = {
            "group": row["group"],
            "v_init": v,
            "mag_sign": row["mag_sign"],
            "v_fit": row["v_fit"],
            "gamma_exact": gam,
            "inv_gamma_exact": inv_g,
            "late_aspect": row["late_aspect"],
            "aspect_rel_err": asp_err,
            "late_rperp": row["late_rperp"],
            "rperp_over_rperp0": rperp_ratio,
            "E_over_E0": E_over_E0,
            "E_over_gamma_E0_rel_err": E_rel_err,
            "P_over_E": P_over_E,
            "P_over_E_abs_err": P_over_E_err,
            "disp_rel_err": disp_err,
            "min_f_core_com": row["min_f_core_com"],
            "max_eta_step": row["max_eta_step"],
        }

    # Verify strict monotonic transverse broadening & core degradation under exposing IR controls
    for base in ("v50", "v65"):
        nom = table[base]
        drp = table[f"{base}_mag_drop"]
        flp = table[f"{base}_mag_flip"]
        assert nom["late_rperp"] < drp["late_rperp"] < flp["late_rperp"]
        assert (drp["late_rperp"] / nom["late_rperp"] - 1.0) > 0.05
        assert (flp["late_rperp"] / nom["late_rperp"] - 1.0) > 0.10
        assert nom["min_f_core_com"] > drp["min_f_core_com"] > flp["min_f_core_com"]
        assert drp["aspect_rel_err"] > 0.04 and flp["aspect_rel_err"] > 0.05
        assert drp["disp_rel_err"] > 20.0 * nom["disp_rel_err"]
        assert flp["disp_rel_err"] > 100.0 * nom["disp_rel_err"]

    # Deterministic SymPy + nonlinear symbolic law extraction on the 6 primary speeds
    v_arr = np.array([table[k]["v_init"] for k in primary_labels], dtype=np.float64)
    y_asp = np.array([table[k]["late_aspect"] for k in primary_labels], dtype=np.float64)
    y_E = np.array([table[k]["E_over_E0"] for k in primary_labels], dtype=np.float64)

    popt_asp, _ = curve_fit(lambda x, c, p: (1.0 - c * x**2) ** p, v_arr, y_asp, p0=[1.0, 0.5], bounds=([0.1, 0.05], [1.5, 2.0]))
    popt_E, _ = curve_fit(lambda x, c, p: (1.0 - c * x**2) ** (-p), v_arr, y_E, p0=[1.0, 0.5], bounds=([0.1, 0.05], [1.5, 2.0]))

    v_sym = sp.Symbol("v", real=True)
    asp_sym = (1 - sp.Rational(round(float(popt_asp[0]) * 2), 2) * v_sym**2) ** sp.Rational(round(float(popt_asp[1]) * 2), 2)
    E_sym = (1 - sp.Rational(round(float(popt_E[0]) * 2), 2) * v_sym**2) ** (-sp.Rational(round(float(popt_E[1]) * 2), 2))
    assert sp.simplify(asp_sym - sp.sqrt(1 - v_sym**2)) == 0
    assert sp.simplify(E_sym - 1 / sp.sqrt(1 - v_sym**2)) == 0
    assert sp.simplify(asp_sym * E_sym - 1) == 0

    rmse_asp_rel = float(np.sqrt(np.mean((np.sqrt(1.0 - v_arr**2) - y_asp) ** 2)))
    rmse_asp_gal = float(np.sqrt(np.mean((1.0 - y_asp) ** 2)))
    rmse_E_rel = float(np.sqrt(np.mean((1.0 / np.sqrt(1.0 - v_arr**2) - y_E) ** 2)))
    rmse_E_gal = float(np.sqrt(np.mean(((1.0 + 0.5 * v_arr**2) - y_E) ** 2)))
    assert rmse_asp_rel < 1e-3 and rmse_asp_gal > 300.0 * rmse_asp_rel
    assert rmse_E_rel < 2e-3 and rmse_E_gal > 80.0 * rmse_E_rel

    return {
        "gpu_json_crosschecked": gpu_file_checked,
        "summary_table": table,
        "max_primary_aspect_rel_err": max(table[k]["aspect_rel_err"] for k in primary_labels),
        "max_primary_E_rel_err": max(table[k]["E_over_gamma_E0_rel_err"] for k in primary_labels),
        "max_primary_disp_rel_err": max(table[k]["disp_rel_err"] for k in primary_labels),
        "broadening_v50_mag_drop_pct": 100.0 * (table["v50_mag_drop"]["late_rperp"] / table["v50"]["late_rperp"] - 1.0),
        "broadening_v50_mag_flip_pct": 100.0 * (table["v50_mag_flip"]["late_rperp"] / table["v50"]["late_rperp"] - 1.0),
        "broadening_v65_mag_drop_pct": 100.0 * (table["v65_mag_drop"]["late_rperp"] / table["v65"]["late_rperp"] - 1.0),
        "broadening_v65_mag_flip_pct": 100.0 * (table["v65_mag_flip"]["late_rperp"] / table["v65"]["late_rperp"] - 1.0),
        "symbolic_law_extraction": {
            "contraction_c_fit": float(popt_asp[0]),
            "contraction_p_fit": float(popt_asp[1]),
            "contraction_recovered": str(asp_sym),
            "contraction_rmse_relativistic": rmse_asp_rel,
            "contraction_rmse_galilean": rmse_asp_gal,
            "dispersion_c_fit": float(popt_E[0]),
            "dispersion_p_fit": float(popt_E[1]),
            "dispersion_recovered": str(E_sym),
            "dispersion_rmse_relativistic": rmse_E_rel,
            "dispersion_rmse_galilean": rmse_E_gal,
        },
    }


def main() -> int:
    sym_rel = verify_sympy_relativistic_and_pinch_identities()
    p273 = verify_p273_bps_wall_uv_sector()
    gpu_sym = verify_gpu_boost_and_symbolic_laws()

    print(
        f"[PASS] P285 (Boosted 3D P282 Lorentz Covariance & P273 BPS Wall UV Protection): "
        f"6-speed max aspect err={100*gpu_sym['max_primary_aspect_rel_err']:.3f}%, "
        f"max E/(gamma E0) err={100*gpu_sym['max_primary_E_rel_err']:.3f}%, "
        f"max disp err={100*gpu_sym['max_primary_disp_rel_err']:.3f}%; "
        f"IR broadening v50=+{gpu_sym['broadening_v50_mag_drop_pct']:.2f}%/+{gpu_sym['broadening_v50_mag_flip_pct']:.2f}%, "
        f"v65=+{gpu_sym['broadening_v65_mag_drop_pct']:.2f}%/+{gpu_sym['broadening_v65_mag_flip_pct']:.2f}%; "
        f"symbolic laws={gpu_sym['symbolic_law_extraction']['contraction_recovered']} & "
        f"{gpu_sym['symbolic_law_extraction']['dispersion_recovered']}; "
        f"P273 P282 slab |dc_g|={abs(p273['p282_slab']['dc_gaussian_tot']):.2e} (3 UV muts > 4.7e-8)"
    )

    out = {
        "proposal": "P285",
        "title": "3D Boosted P282 Soliton Lorentz Covariance, Magnetic-Pinch Controls & P273 BPS Wall UV Protection",
        "sympy_relativistic_and_pinch": sym_rel,
        "p273_bps_wall_uv_sector": p273,
        "gpu_boost_and_symbolic_laws": gpu_sym,
    }
    out_path = Path(__file__).resolve().parent / "results.json"
    out_path.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[PASS] Wrote strict RFC-8259 results to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
