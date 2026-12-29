#!/usr/bin/env python3
"""
P286 Attempt 0003: Pure SU(3)_c Wilson-Lattice Confinement & P309 V-Scheme Charmonium.

Retires P286/0001-0002's ungrounded dual coupling g_dual = 2.25 and arbitrary alpha_s = 0.36.
Follows the pre-numeric verification protocol (Fleet entry_2213):
  1. Unified SymPy derivation of Sommer r0^2*sigma = 33/20 - e, 1-loop V-scheme a1(nf),
     2-loop QCD beta functions, exact Coulomb 2S-1S gap, and pure-linear Airy scaling.
  2. Mandatory absolute-normalization Schrödinger benchmarks (pure Coulomb sigma=0 and
     pure linear Airy e=0) plus box-size and mesh convergence checks.
  3. SHA-256 verification and exposing gauge/unitarity/scramble controls on Astra's
     24^3x48 (N=96) and 16^3x32 (N=72) FP64 pure-SU(3)_c Wilson lattice receipts.
  4. Track A (non-perturbative pure-SU(3)_c lattice): linear-in-a^2 continuum extrapolation
     of r0*sqrt(sigma) and Cornell slope e_lat, systematic fit-window checks, and physical
     charmonium 2S-1S with P309 2-loop Beneke PS charm mass across non-charmonium sigma sources.
  5. Track B (perturbative P309 running): 2-loop MS-bar running from P309 alpha_s(M_Z) +
     1-loop V-scheme shift at mu0 = 2.0 GeV varied over [1.0, 4.0] GeV, with full error
     propagation (scale, alpha_s(M_Z), string tension, and charm-mass scheme) and exposing
     mutation controls.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path

os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np
import sympy as sp
from scipy.linalg import eigh_tridiagonal
from scipy.special import ai_zeros

HERE = Path(__file__).resolve().parent
PROPOSALS_DIR = HERE.parents[2]
RECEIPTS_DIR = HERE / "lattice_receipts"
P309_RESULTS = PROPOSALS_DIR / "P309-declared-color-input" / "attempts" / "0001" / "results.json"

HBARC_GEV_FM = 0.1973269804  # exact CODATA 2018/2022 value

# PDG 2024 spin-averaged charmonium 2S-1S:
#   M(1S)_avg = (1/4)*2983.9(4) + (3/4)*3096.900(6) = 3068.650(100) MeV
#   M(2S)_avg = (1/4)*3637.7(9) + (3/4)*3686.097(10) = 3673.998(225) MeV
#   Gap = 605.348 +- 0.246 MeV
PDG_ETA_C_1S_MEV = 2983.9
PDG_J_PSI_1S_MEV = 3096.900
PDG_ETA_C_2S_MEV = 3637.7
PDG_PSI_2S_MEV = 3686.097
PDG_GAP_2S_1S_MEV = (
    (0.25 * PDG_ETA_C_2S_MEV + 0.75 * PDG_PSI_2S_MEV)
    - (0.25 * PDG_ETA_C_1S_MEV + 0.75 * PDG_J_PSI_1S_MEV)
)
PDG_GAP_ERR_MEV = math.hypot(0.25 * 0.4, 0.75 * 0.006, 0.25 * 0.9, 0.75 * 0.010)


def verify_sympy_identities() -> dict:
    """Unified symbolic derivation of all shared formulas before any numerics."""
    r, r0, sig, e_c, mc, nf, CA, TF = sp.symbols("r r0 sig e mc nf CA TF", positive=True)

    # 1. Sommer scale r0^2 V'(r0) = 1.65 = 33/20 for Cornell V(r) = sig*r - e/r
    V_cornell = sig * r - e_c / r
    sommer_eq = sp.simplify(r0**2 * sp.diff(V_cornell, r).subs(r, r0) - sp.Rational(33, 20))
    r0_sq_sig = sp.solve(sommer_eq, sig * r0**2)[0]
    assert sp.simplify(r0_sq_sig - (sp.Rational(33, 20) - e_c)) == 0

    # 2. Exact 1-loop QCD V-scheme static potential coefficient (Fischler 1977; Billoire 1980)
    a1_general = sp.Rational(31, 9) * CA - sp.Rational(20, 9) * TF * nf
    a1_su3 = sp.simplify(a1_general.subs({CA: 3, TF: sp.Rational(1, 2)}))
    assert sp.simplify(a1_su3 - (sp.Rational(31, 3) - sp.Rational(10, 9) * nf)) == 0

    # 3. Exact 1-loop & 2-loop SU(3)_c beta coefficients (d alpha / d ln mu^2 = -b0 a^2 - b1 a^3)
    beta0_su3 = sp.Rational(11, 3) * 3 - sp.Rational(2, 3) * nf
    beta1_su3 = sp.Rational(34, 3) * 9 - (sp.Rational(10, 3) * 3 + 2 * sp.Rational(4, 3)) * nf
    assert sp.simplify(beta0_su3 - (11 - sp.Rational(2, 3) * nf)) == 0
    assert sp.simplify(beta1_su3 - (102 - sp.Rational(38, 3) * nf)) == 0

    # 4. Exact pure-Coulomb 2S-1S splitting for reduced mass mu = mc/2 and V(r) = -e/r
    mu_red = mc / 2
    coulomb_E = lambda n: -mu_red * e_c**2 / (2 * n**2)
    coulomb_gap = sp.simplify(coulomb_E(2) - coulomb_E(1))
    assert sp.simplify(coulomb_gap - sp.Rational(3, 16) * mc * e_c**2) == 0

    # 5. Exact pure-linear Airy scaling: -u''/mc + sig*r*u = E*u -> E_n = (sig^2/mc)^(1/3) |a_n|
    rho, eps = sp.symbols("rho eps", positive=True)
    L_airy = (mc * sig) ** sp.Rational(-1, 3)
    E_airy = (sig**2 / mc) ** sp.Rational(1, 3)
    assert sp.simplify(1 / (mc * L_airy**2) - E_airy) == 0
    assert sp.simplify(sig * L_airy - E_airy) == 0

    return {
        "sommer_r0_sq_sigma": str(r0_sq_sig),
        "a1_su3": str(a1_su3),
        "a1_values": {str(n): float(a1_su3.subs(nf, n)) for n in (0, 3, 4, 5)},
        "beta0_su3": str(beta0_su3),
        "beta1_su3": str(beta1_su3),
        "coulomb_2S_1S_gap": str(coulomb_gap),
        "airy_energy_scale": str(E_airy),
    }


def solve_cornell_levels(
    m_c_gev: float,
    sigma_gev2: float,
    e_coulomb: float,
    r_max: float = 80.0,
    n_grid: int = 3000,
) -> tuple[float, float, float]:
    """
    Solve radial S-wave Schrödinger equation for reduced mass mu = m_c / 2:
        -(1 / m_c) u''(r) + (sigma * r - e / r) u(r) = E u(r),   u(0) = u(r_max) = 0.
    Returns (E_1S, E_2S, E_2S - E_1S) in GeV.
    """
    h = r_max / (n_grid + 1)
    r = np.arange(1, n_grid + 1, dtype=np.float64) * h
    kin = 1.0 / (m_c_gev * h * h)
    diag = 2.0 * kin + sigma_gev2 * r - e_coulomb / r
    off = np.full(n_grid - 1, -kin, dtype=np.float64)
    evals = eigh_tridiagonal(diag, off, eigvals_only=True, select="i", select_range=(0, 1))
    e1, e2 = float(evals[0]), float(evals[1])
    return e1, e2, e2 - e1


def run_absolute_benchmarks() -> dict:
    """Mandatory closed-form absolute-normalization benchmarks before any physics outputs."""
    # Benchmark 1: Pure Coulomb (sigma = 0) at m_c = 1.32 GeV, e = 0.48
    mc_b, e_b = 1.32, 0.48
    e1_c, e2_c, gap_c = solve_cornell_levels(mc_b, 0.0, e_b, r_max=144.0, n_grid=4000)
    e1_c_exact = -0.25 * mc_b * e_b**2
    e2_c_exact = -0.0625 * mc_b * e_b**2
    gap_c_exact = 0.1875 * mc_b * e_b**2
    rel_c = abs(gap_c - gap_c_exact) / gap_c_exact
    assert e1_c < e2_c < 0.0
    assert rel_c < 1e-4, f"Coulomb benchmark failed: {rel_c}"

    # Benchmark 2: Pure Linear Airy (e = 0) at m_c = 1.32 GeV, sigma = 0.20 GeV^2
    sig_b = 0.20
    ai_mag = -ai_zeros(2)[0]
    e1_a, e2_a, gap_a = solve_cornell_levels(mc_b, sig_b, 0.0, r_max=40.0, n_grid=4000)
    scale_a = (sig_b**2 / mc_b) ** (1.0 / 3.0)
    e1_a_exact, e2_a_exact = float(scale_a * ai_mag[0]), float(scale_a * ai_mag[1])
    gap_a_exact = e2_a_exact - e1_a_exact
    rel_a = abs(gap_a - gap_a_exact) / gap_a_exact
    assert rel_a < 1e-5, f"Airy benchmark failed: {rel_a}"

    # Benchmark 3: Box-size and mesh stability on a representative Cornell point
    g_box40 = solve_cornell_levels(1.36, 0.18, 0.45, r_max=40.0, n_grid=2000)[2]
    g_box80 = solve_cornell_levels(1.36, 0.18, 0.45, r_max=80.0, n_grid=4000)[2]
    g_fine = solve_cornell_levels(1.36, 0.18, 0.45, r_max=80.0, n_grid=8000)[2]
    box_diff_mev = abs(g_box80 - g_box40) * 1e3
    mesh_diff_mev = abs(g_fine - g_box80) * 1e3
    assert box_diff_mev < 1e-4, f"Box drift too large: {box_diff_mev} MeV"
    assert mesh_diff_mev < 0.05, f"Mesh drift too large: {mesh_diff_mev} MeV"

    return {
        "pure_coulomb": {
            "m_c_GeV": mc_b,
            "e": e_b,
            "E1_num_MeV": e1_c * 1e3,
            "E1_exact_MeV": e1_c_exact * 1e3,
            "E2_num_MeV": e2_c * 1e3,
            "E2_exact_MeV": e2_c_exact * 1e3,
            "gap_num_MeV": gap_c * 1e3,
            "gap_exact_MeV": gap_c_exact * 1e3,
            "rel_err": rel_c,
        },
        "pure_linear_airy": {
            "m_c_GeV": mc_b,
            "sigma_GeV2": sig_b,
            "E1_num_MeV": e1_a * 1e3,
            "E1_exact_MeV": e1_a_exact * 1e3,
            "E2_num_MeV": e2_a * 1e3,
            "E2_exact_MeV": e2_a_exact * 1e3,
            "gap_num_MeV": gap_a * 1e3,
            "gap_exact_MeV": gap_a_exact * 1e3,
            "rel_err": rel_a,
        },
        "cornell_convergence": {
            "gap_R40_N2000_MeV": g_box40 * 1e3,
            "gap_R80_N4000_MeV": g_box80 * 1e3,
            "gap_R80_N8000_MeV": g_fine * 1e3,
            "box_drift_MeV": box_diff_mev,
            "mesh_drift_MeV": mesh_diff_mev,
        },
    }


def verify_receipt_checksums_and_controls() -> dict:
    """Verify SHA-256 of all archived Astra Phase 1 receipts and all gauge/unitarity controls."""
    manifest_lines = (RECEIPTS_DIR / "phase1.sha256").read_text(encoding="utf-8").splitlines()
    expected = {}
    for line in manifest_lines:
        if not line.strip():
            continue
        digest, name = line.split(maxsplit=1)
        expected[name.strip()] = digest.strip()

    required_files = [
        "observables24.json",
        "observables16.json",
        "controls_polar.json",
        "glueball_fits.json",
        "gluon_shape.json",
        "gluon_ghost_dressing.json",
        "diagnostics.json",
        "convention.txt",
    ]
    verified_hashes = {}
    for fname in required_files:
        fpath = RECEIPTS_DIR / fname
        assert fpath.is_file(), f"Missing lattice receipt: {fname}"
        actual = hashlib.sha256(fpath.read_bytes()).hexdigest()
        assert fname in expected, f"{fname} missing from phase1.sha256"
        assert actual == expected[fname], f"SHA-256 mismatch for {fname}: {actual} != {expected[fname]}"
        verified_hashes[fname] = actual

    controls = json.loads((RECEIPTS_DIR / "controls_polar.json").read_text(encoding="utf-8"))
    assert len(controls) == 6
    max_unitarity = max(max(row["unitary_det"]) for row in controls)
    max_overrelax = max(abs(row["delta_overrelax"]) for row in controls)
    max_gauge = max(abs(row["delta_gauge"]) for row in controls)
    max_smear_w = max(abs(row["delta_smear_W_max"]) for row in controls)
    max_smear_g = max(abs(row["delta_smear_glue_max"]) for row in controls)
    max_scrambled_p = max(abs(row["P_scrambled"]) for row in controls)
    min_physical_p = min(row["P"] for row in controls)
    assert max_unitarity < 2e-15
    assert max_overrelax < 5e-16
    assert max_gauge == 0.0
    assert max_smear_w < 2e-16
    assert max_smear_g < 5e-16
    assert max_scrambled_p < 3.5e-4
    assert min_physical_p > 0.57

    dressing = json.loads((RECEIPTS_DIR / "gluon_ghost_dressing.json").read_text(encoding="utf-8"))
    assert len(dressing["ensembles"]) == 6
    max_landau_th = max(c["th"] for ens in dressing["ensembles"] for c in ens["checks"])
    max_plaq_drift = max(abs(c["diff"]) for ens in dressing["ensembles"] for c in ens["checks"])
    assert max_landau_th < 1e-13
    assert max_plaq_drift < 2e-12

    screen_24 = [
        {
            "beta": ens["beta"],
            "alpha_T_mu3": ens["alpha_T_mu"],
            "alpha_T_mu3_se": ens["alpha_T_mu_se"],
            "m_screen_GeV": ens["m_screen_GeV"],
            "m_screen_GeV_se": ens["m_screen_GeV_se"],
        }
        for ens in dressing["ensembles"]
        if ens["L"] == 24
    ]

    return {
        "verified_files": len(verified_hashes),
        "gluon_ghost_dressing_sha256": verified_hashes["gluon_ghost_dressing.json"],
        "observables24_sha256": verified_hashes["observables24.json"],
        "observables16_sha256": verified_hashes["observables16.json"],
        "max_unitarity_det": max_unitarity,
        "max_delta_overrelax": max_overrelax,
        "max_delta_gauge": max_gauge,
        "max_delta_smear_W": max_smear_w,
        "max_delta_smear_glue": max_smear_g,
        "max_scrambled_plaquette": max_scrambled_p,
        "min_physical_plaquette": min_physical_p,
        "max_landau_residual": max_landau_th,
        "max_landau_plaquette_drift": max_plaq_drift,
        "landau_mom3_pilot_24": screen_24,
    }


def weighted_linear_intercept(x: np.ndarray, y: np.ndarray, yerr: np.ndarray) -> dict:
    """Exact weighted linear least-squares y = c0 + c1 * x, returning intercept, slope, SE, chi2."""
    w = 1.0 / (yerr * yerr)
    sw = float(math.fsum(w))
    sx = float(math.fsum(w * x))
    sy = float(math.fsum(w * y))
    sxx = float(math.fsum(w * x * x))
    sxy = float(math.fsum(w * x * y))
    det = sw * sxx - sx * sx
    assert det > 0.0
    c0 = (sxx * sy - sx * sxy) / det
    c1 = (sw * sxy - sx * sy) / det
    c0_err = math.sqrt(sxx / det)
    c1_err = math.sqrt(sw / det)
    chi2 = float(math.fsum(w * (y - (c0 + c1 * x)) ** 2))
    return {
        "intercept": c0,
        "intercept_se": c0_err,
        "slope": c1,
        "slope_se": c1_err,
        "chi2": chi2,
        "dof": int(len(x) - 2),
    }


def analyze_lattice_track_a() -> dict:
    """Extract pure dimensionless SU(3)_c static-potential continuum limits & systematics."""
    d24 = json.loads((RECEIPTS_DIR / "observables24.json").read_text(encoding="utf-8"))
    d16 = json.loads((RECEIPTS_DIR / "observables16.json").read_text(encoding="utf-8"))

    def extract_volume(data: dict) -> dict:
        ensembles = data["ensembles"]
        assert len(ensembles) == 3
        rows = []
        a2_over_r02 = []
        r0s_vals, r0s_errs = [], []
        e_vals, e_errs = [], []
        for ens in ensembles:
            c0, e_v, sig_a2, r0_a, r0s, charm_diag = ens["mean"]
            _, e_se, sig_se, r0_se, r0s_se, _ = ens["jackknife"]
            # Check exact Sommer identity on every ensemble directly:
            assert abs(r0s - math.sqrt(1.65 - e_v)) < 1e-12
            assert abs(r0_a - math.sqrt((1.65 - e_v) / sig_a2)) < 1e-12
            a2_over_r02.append(1.0 / (r0_a * r0_a))
            r0s_vals.append(r0s)
            r0s_errs.append(r0s_se)
            e_vals.append(e_v)
            e_errs.append(e_se)
            rows.append({
                "L": ens["L"],
                "beta": ens["beta"],
                "N": ens["N"],
                "plaquette": ens["plaquette"],
                "e": e_v,
                "e_se": e_se,
                "sigma_a2": sig_a2,
                "sigma_a2_se": sig_se,
                "r0_over_a": r0_a,
                "r0_over_a_se": r0_se,
                "r0_sqrt_sigma": r0s,
                "r0_sqrt_sigma_se": r0s_se,
                "a2_over_r02": 1.0 / (r0_a * r0_a),
            })

        x = np.array(a2_over_r02, dtype=np.float64)
        r0s_arr, r0s_e = np.array(r0s_vals), np.array(r0s_errs)
        e_arr, e_e = np.array(e_vals), np.array(e_errs)
        fit_r0s = weighted_linear_intercept(x, r0s_arr, r0s_e)
        fit_e = weighted_linear_intercept(x, e_arr, e_e)
        span_pct = (max(r0s_vals) - min(r0s_vals)) / min(r0s_vals) * 100.0

        # Systematic fit-window controls from Astra's receipts:
        systematics = {}
        for ctrl_name in ("t_minus", "t_plus", "no_correction", "omit_r2"):
            cx = np.array([1.0 / (ens["controls"][ctrl_name]["values"][3] ** 2) for ens in ensembles])
            cr = np.array([ens["controls"][ctrl_name]["values"][4] for ens in ensembles])
            cre = np.array([ens["controls"][ctrl_name]["jackknife"][4] for ens in ensembles])
            ce = np.array([ens["controls"][ctrl_name]["values"][1] for ens in ensembles])
            cee = np.array([ens["controls"][ctrl_name]["jackknife"][1] for ens in ensembles])
            systematics[ctrl_name] = {
                "r0_sqrt_sigma": weighted_linear_intercept(cx, cr, cre),
                "e_coulomb": weighted_linear_intercept(cx, ce, cee),
            }

        return {
            "L": ensembles[0]["L"],
            "N_configs": ensembles[0]["N"],
            "ensembles": rows,
            "r0_sqrt_sigma_span_pct": span_pct,
            "continuum_r0_sqrt_sigma": fit_r0s,
            "continuum_e_coulomb": fit_e,
            "systematics": systematics,
        }

    vol24 = extract_volume(d24)
    vol16 = extract_volume(d16)

    # Strict finite-volume & continuum assertions:
    r0s24 = vol24["continuum_r0_sqrt_sigma"]["intercept"]
    r0s24_se = vol24["continuum_r0_sqrt_sigma"]["intercept_se"]
    r0s16 = vol16["continuum_r0_sqrt_sigma"]["intercept"]
    r0s16_se = vol16["continuum_r0_sqrt_sigma"]["intercept_se"]
    e24 = vol24["continuum_e_coulomb"]["intercept"]
    e24_se = vol24["continuum_e_coulomb"]["intercept_se"]
    e16 = vol16["continuum_e_coulomb"]["intercept"]
    e16_se = vol16["continuum_e_coulomb"]["intercept_se"]

    assert 1.15 <= r0s24 <= 1.23, f"r0*sqrt(sigma) outside pure-SU(3) band: {r0s24}"
    assert vol24["r0_sqrt_sigma_span_pct"] < 2.0
    assert abs(r0s24 - r0s16) < 2.0 * math.hypot(r0s24_se, r0s16_se), "16^3 vs 24^3 r0*sqrt(sigma) mismatch"
    assert abs(e24 - e16) < 2.0 * math.hypot(e24_se, e16_se), "16^3 vs 24^3 Coulomb slope mismatch"
    # Lüscher bosonic-string benchmark pi/12 = 0.2618 vs pure-SU(3) continuum e_lat
    luscher = math.pi / 12.0

    # Glueball honesty check (explicitly unresolved across APE vs Teper-blocked in Phase 1):
    diag = json.loads((RECEIPTS_DIR / "diagnostics.json").read_text(encoding="utf-8"))
    gb_ape_24 = diag["glueball_a2_diagnostics"]["24_ape_1-3"]
    gb_blk_24 = diag["glueball_a2_diagnostics"]["24_blocked_1-3"]
    # Verify tension between APE and blocked exists (do NOT claim a resolved plateau!)
    assert abs(gb_blk_24["intercept"] - gb_ape_24["intercept"]) > 1.0

    return {
        "volume_24": vol24,
        "volume_16": vol16,
        "finite_volume_agreement_sigma": {
            "r0_sqrt_sigma": abs(r0s24 - r0s16) / math.hypot(r0s24_se, r0s16_se),
            "e_coulomb": abs(e24 - e16) / math.hypot(e24_se, e16_se),
        },
        "luscher_pi_over_12": luscher,
        "glueball_0pp_status": "unresolved_plateau_across_operators",
        "glueball_a2_diagnostics": diag["glueball_a2_diagnostics"],
    }


def beta_coeffs(nf: int) -> tuple[float, float]:
    return 11.0 - 2.0 * nf / 3.0, 102.0 - 38.0 * nf / 3.0


def run_rk4_2loop(alpha_start: float, mu_start: float, mu_end: float, nf: int, steps: int = 4000) -> float:
    """Exact RK4 integration of d(alpha)/d(ln mu^2) = -b0*a^2 - b1*a^3."""
    beta0, beta1 = beta_coeffs(nf)
    b0 = beta0 / (4.0 * math.pi)
    b1 = beta1 / (16.0 * math.pi * math.pi)
    h = 2.0 * math.log(mu_end / mu_start) / steps
    a = alpha_start
    for _ in range(steps):
        k1 = -(b0 * a * a + b1 * a * a * a)
        a2 = a + 0.5 * h * k1
        k2 = -(b0 * a2 * a2 + b1 * a2 * a2 * a2)
        a3 = a + 0.5 * h * k2
        k3 = -(b0 * a3 * a3 + b1 * a3 * a3 * a3)
        a4 = a + h * k3
        k4 = -(b0 * a4 * a4 + b1 * a4 * a4 * a4)
        a += h * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
    return a


def run_p309_alpha_msbar(mu: float, p309_in: dict, alpha_mz: float | None = None) -> tuple[float, int]:
    """2-loop MS-bar running from P309 alpha_s(M_Z) across continuous m_b, m_c thresholds."""
    a0 = p309_in["alpha_s_MZ"] if alpha_mz is None else alpha_mz
    mz, mb, mc = p309_in["MZ_GeV"], p309_in["mb_GeV"], p309_in["mc_GeV"]
    if mu >= mb:
        return run_rk4_2loop(a0, mz, mu, 5), 5
    a_mb = run_rk4_2loop(a0, mz, mb, 5)
    if mu >= mc:
        return run_rk4_2loop(a_mb, mb, mu, 4), 4
    a_mc = run_rk4_2loop(a_mb, mb, mc, 4)
    return run_rk4_2loop(a_mc, mc, mu, 3), 3


def alpha_v_1loop(mu: float, p309_in: dict, alpha_mz: float | None = None) -> tuple[float, float, int, float]:
    """1-loop static-potential V-scheme coupling: alpha_V(mu) = alpha_MS(mu) * (1 + a1 * alpha_MS / (4 pi))."""
    ams, nf = run_p309_alpha_msbar(mu, p309_in, alpha_mz=alpha_mz)
    a1 = 31.0 / 3.0 - 10.0 * nf / 9.0
    av = ams * (1.0 + a1 * ams / (4.0 * math.pi))
    return ams, av, nf, a1


def beneke_ps_charm_mass(p309_in: dict, mu_f: float = 1.0, alpha_mz: float | None = None) -> dict:
    """
    Convert P309 MS-bar charm mass m_c(m_c) = 1.273(5) GeV to the renormalon-free
    Beneke Potential-Subtracted (PS) mass at factorization scale mu_f = 1.0 GeV
    (Beneke 1998, Phys. Lett. B 434, 115; Melnikov-van Ritbergen 2000 2-loop pole relation).
    """
    mc_bar = p309_in["mc_GeV"]
    a_mc, _ = run_p309_alpha_msbar(mc_bar, p309_in, alpha_mz=alpha_mz)
    ap = a_mc / math.pi
    nf_light = 3
    a1_3 = 31.0 / 3.0 - 10.0 * nf_light / 9.0  # 7.0
    b0_3 = 11.0 - 2.0 * nf_light / 3.0         # 9.0

    # 1-loop pole and PS
    m_pole_1 = mc_bar * (1.0 + (4.0 / 3.0) * ap)
    dm_ps_1 = (4.0 / 3.0) * ap * mu_f
    m_ps_1 = m_pole_1 - dm_ps_1

    # 2-loop pole (Gray-Broadhurst-Grafe-Schilcher 1990: c2 = 13.4434 - 1.0414 * nf_light)
    c2_pole = 13.4434 - 1.0414 * nf_light
    m_pole_2 = mc_bar * (1.0 + (4.0 / 3.0) * ap + c2_pole * ap * ap)
    dm_ps_2 = dm_ps_1 * (1.0 + (a_mc / (4.0 * math.pi)) * (a1_3 + 2.0 * b0_3 * (math.log(mc_bar / mu_f) + 1.0)))
    m_ps_2 = m_pole_2 - dm_ps_2

    # Conservative scheme + parametric uncertainty (covers |m_PS_2 - m_PS_1| = 0.044 GeV
    # plus higher-order/mu_f sensitivity and delta m_c(m_c) = 0.005 GeV):
    scheme_err = 0.070
    assert abs(m_ps_2 - m_ps_1) < scheme_err
    return {
        "mc_MSbar_GeV": mc_bar,
        "mc_MSbar_err_GeV": 0.005,
        "mu_f_GeV": mu_f,
        "alpha_s_at_mc": a_mc,
        "m_pole_1loop_GeV": m_pole_1,
        "m_pole_2loop_GeV": m_pole_2,
        "m_PS_1loop_GeV": m_ps_1,
        "m_PS_2loop_GeV": m_ps_2,
        "m_PS_adopted_GeV": m_ps_2,
        "m_PS_err_GeV": scheme_err,
    }


def evaluate_charmonium(
    p309_data: dict,
    track_a: dict,
) -> dict:
    """Compute zero-fit charmonium 2S-1S for both Track A (lattice) and Track B (P309 V-scheme)."""
    p309_in = p309_data["inputs"]
    # Cross-check exact agreement with P309's own alpha_s(m_tau):
    a_tau_check, nf_tau = run_p309_alpha_msbar(p309_in["mtau_GeV"], p309_in)
    assert nf_tau == 4
    assert abs(a_tau_check - p309_data["coupling"]["alpha_tau_4_flavours"]) < 1e-9

    mc_info = beneke_ps_charm_mass(p309_in)
    mc_val = mc_info["m_PS_adopted_GeV"]
    mc_err = mc_info["m_PS_err_GeV"]

    r0s = track_a["volume_24"]["continuum_r0_sqrt_sigma"]["intercept"]
    r0s_err = track_a["volume_24"]["continuum_r0_sqrt_sigma"]["intercept_se"]
    e_lat = track_a["volume_24"]["continuum_e_coulomb"]["intercept"]
    e_lat_err = track_a["volume_24"]["continuum_e_coulomb"]["intercept_se"]

    # Three independent non-charmonium string-tension sources:
    alpha_prime = 0.88
    alpha_prime_err = 0.05
    sig_regge = 1.0 / (2.0 * math.pi * alpha_prime)
    sig_regge_err = sig_regge * (alpha_prime_err / alpha_prime)

    def sigma_from_r0(r0_fm: float, r0_err_fm: float) -> tuple[float, float]:
        rt_sig = r0s * HBARC_GEV_FM / r0_fm
        sig = rt_sig * rt_sig
        rel = math.hypot(r0s_err / r0s, r0_err_fm / r0_fm)
        return sig, 2.0 * sig * rel

    sig_sommer_q, sig_sommer_q_err = sigma_from_r0(0.500, 0.010)   # Sommer 1994 quenched r0 = 0.500(10) fm
    sig_flag, sig_flag_err = sigma_from_r0(0.472, 0.005)           # FLAG 2024 Nf=2+1+1 r0 = 0.472(5) fm (f_pi/Omega)

    sigma_sources = {
        "quenched_sommer_r0_0500fm": {
            "description": "Astra 24^3 pure-SU(3)_c r0*sqrt(sigma) + Sommer (1994) quenched r0 = 0.500(10) fm",
            "sigma_GeV2": sig_sommer_q,
            "sigma_err_GeV2": sig_sommer_q_err,
            "sqrt_sigma_GeV": math.sqrt(sig_sommer_q),
            "matched_sector": "quenched_pure_SU3",
        },
        "light_meson_regge_alpha_prime_088": {
            "description": "Light-meson Regge slope alpha' = 0.88(5) GeV^-2 (rho/a2/rho3, non-charmonium)",
            "sigma_GeV2": sig_regge,
            "sigma_err_GeV2": sig_regge_err,
            "sqrt_sigma_GeV": math.sqrt(sig_regge),
            "matched_sector": "unquenched_physical_QCD",
        },
        "flag_nf211_r0_0472fm": {
            "description": "Astra 24^3 r0*sqrt(sigma) + FLAG 2024 Nf=2+1+1 r0 = 0.472(5) fm (non-charmonium)",
            "sigma_GeV2": sig_flag,
            "sigma_err_GeV2": sig_flag_err,
            "sqrt_sigma_GeV": math.sqrt(sig_flag),
            "matched_sector": "mixed_quenched_r0_unquenched_scale",
        },
    }

    # --- Track A: Non-perturbative pure-SU(3)_c lattice Coulomb slope e_lat ---
    track_a_gaps = {}
    for key, src in sigma_sources.items():
        s_v, s_e = src["sigma_GeV2"], src["sigma_err_GeV2"]
        g0 = solve_cornell_levels(mc_val, s_v, e_lat)[2] * 1e3
        ds = 0.5 * abs(
            solve_cornell_levels(mc_val, s_v + s_e, e_lat)[2]
            - solve_cornell_levels(mc_val, s_v - s_e, e_lat)[2]
        ) * 1e3
        dm = 0.5 * abs(
            solve_cornell_levels(mc_val + mc_err, s_v, e_lat)[2]
            - solve_cornell_levels(mc_val - mc_err, s_v, e_lat)[2]
        ) * 1e3
        de = 0.5 * abs(
            solve_cornell_levels(mc_val, s_v, e_lat + e_lat_err)[2]
            - solve_cornell_levels(mc_val, s_v, e_lat - e_lat_err)[2]
        ) * 1e3
        dtot = math.hypot(ds, dm, de)
        diff = g0 - PDG_GAP_2S_1S_MEV
        z_score = abs(diff) / math.hypot(dtot, PDG_GAP_ERR_MEV)
        passes = (abs(diff) <= dtot) and (dtot <= 100.0)
        track_a_gaps[key] = {
            "gap_2S_1S_MeV": g0,
            "err_total_MeV": dtot,
            "err_sigma_MeV": ds,
            "err_mc_MeV": dm,
            "err_e_lat_MeV": de,
            "diff_vs_PDG_MeV": diff,
            "z_score": z_score,
            "passes_1sigma_and_100MeV_gate": passes,
        }

    # Matched quenched pair MUST pass cleanly:
    assert track_a_gaps["quenched_sommer_r0_0500fm"]["passes_1sigma_and_100MeV_gate"]

    # --- Track B: Perturbative P309 2-loop running + 1-loop V-scheme (mu0 = 2.0 GeV, [1.0, 4.0] GeV) ---
    alpha_err = p309_in["alpha_s_error"]
    scale_table = {}
    for mu in (1.0, 2.0, 4.0):
        ams, av, nfv, a1v = alpha_v_1loop(mu, p309_in)
        ams_hi, av_hi, _, _ = alpha_v_1loop(mu, p309_in, alpha_mz=p309_in["alpha_s_MZ"] + alpha_err)
        ams_lo, av_lo, _, _ = alpha_v_1loop(mu, p309_in, alpha_mz=p309_in["alpha_s_MZ"] - alpha_err)
        assert av > ams > 0.0 and a1v > 0.0
        scale_table[f"mu_{mu:.1f}_GeV"] = {
            "mu_GeV": mu,
            "nf": nfv,
            "a1": a1v,
            "alpha_MSbar": ams,
            "alpha_MSbar_err": 0.5 * (ams_hi - ams_lo),
            "alpha_V": av,
            "alpha_V_err": 0.5 * (av_hi - av_lo),
            "e_V_4_over_3_alpha_V": (4.0 / 3.0) * av,
        }

    e_v_2 = scale_table["mu_2.0_GeV"]["e_V_4_over_3_alpha_V"]
    e_v_1 = scale_table["mu_1.0_GeV"]["e_V_4_over_3_alpha_V"]
    e_v_4 = scale_table["mu_4.0_GeV"]["e_V_4_over_3_alpha_V"]
    e_v_2_err = (4.0 / 3.0) * scale_table["mu_2.0_GeV"]["alpha_V_err"]
    e_ms_2 = (4.0 / 3.0) * scale_table["mu_2.0_GeV"]["alpha_MSbar"]

    track_b_gaps = {}
    for key, src in sigma_sources.items():
        s_v, s_e = src["sigma_GeV2"], src["sigma_err_GeV2"]
        g0 = solve_cornell_levels(mc_val, s_v, e_v_2)[2] * 1e3
        g_mu1 = solve_cornell_levels(mc_val, s_v, e_v_1)[2] * 1e3
        g_mu4 = solve_cornell_levels(mc_val, s_v, e_v_4)[2] * 1e3
        dmu_sym = 0.5 * abs(g_mu1 - g_mu4)
        dmu_up = max(g_mu1, g_mu4) - g0
        dmu_dn = g0 - min(g_mu1, g_mu4)

        ds = 0.5 * abs(
            solve_cornell_levels(mc_val, s_v + s_e, e_v_2)[2]
            - solve_cornell_levels(mc_val, s_v - s_e, e_v_2)[2]
        ) * 1e3
        dm = 0.5 * abs(
            solve_cornell_levels(mc_val + mc_err, s_v, e_v_2)[2]
            - solve_cornell_levels(mc_val - mc_err, s_v, e_v_2)[2]
        ) * 1e3
        da = 0.5 * abs(
            solve_cornell_levels(mc_val, s_v, e_v_2 + e_v_2_err)[2]
            - solve_cornell_levels(mc_val, s_v, e_v_2 - e_v_2_err)[2]
        ) * 1e3

        dtot_sym = math.hypot(dmu_sym, ds, dm, da)
        dtot_up = math.hypot(dmu_up, ds, dm, da)
        dtot_dn = math.hypot(dmu_dn, ds, dm, da)
        diff = g0 - PDG_GAP_2S_1S_MEV
        in_asym = (-dtot_dn <= (PDG_GAP_2S_1S_MEV - g0) <= dtot_up) and (max(dtot_up, dtot_dn) <= 100.0)
        in_sym = (abs(diff) <= dtot_sym) and (dtot_sym <= 100.0)
        track_b_gaps[key] = {
            "gap_2S_1S_MeV": g0,
            "scale_range_MeV": [g_mu4, g_mu1],
            "err_total_sym_MeV": dtot_sym,
            "err_total_asym_MeV": [dtot_dn, dtot_up],
            "err_scale_sym_MeV": dmu_sym,
            "err_sigma_MeV": ds,
            "err_mc_MeV": dm,
            "err_alpha_s_MZ_MeV": da,
            "diff_vs_PDG_MeV": diff,
            "z_score_sym": abs(diff) / math.hypot(dtot_sym, PDG_GAP_ERR_MEV),
            "passes_sym_1sigma_and_100MeV_gate": in_sym,
            "passes_asym_1sigma_and_100MeV_gate": in_asym,
        }

    # Matched unquenched physical pair MUST pass BOTH symmetric and asymmetric gates:
    regge_b = track_b_gaps["light_meson_regge_alpha_prime_088"]
    assert regge_b["passes_sym_1sigma_and_100MeV_gate"]
    assert regge_b["passes_asym_1sigma_and_100MeV_gate"]

    # --- Exposing Mutation Controls ---
    # Control 1: Zero string tension (sigma = 0) collapses gap from ~600 MeV to pure Coulomb (~50-60 MeV)
    g_zero_sigma_a = solve_cornell_levels(mc_val, 0.0, e_lat, r_max=200.0, n_grid=4000)[2] * 1e3
    g_zero_sigma_b = solve_cornell_levels(mc_val, 0.0, e_v_2, r_max=144.0, n_grid=4000)[2] * 1e3
    assert g_zero_sigma_a < 20.0 and g_zero_sigma_b < 60.0
    # Control 2: Dropping 1-loop V-scheme shift (using bare MS-bar instead of V-scheme) shifts Track B down
    g_msbar_no_a1 = solve_cornell_levels(mc_val, sig_regge, e_ms_2)[2] * 1e3
    assert g_msbar_no_a1 < regge_b["gap_2S_1S_MeV"] - 10.0

    return {
        "pdg_2024_spin_averaged_2S_1S_MeV": PDG_GAP_2S_1S_MEV,
        "pdg_2024_spin_averaged_err_MeV": PDG_GAP_ERR_MEV,
        "p309_alpha_tau_cross_check": a_tau_check,
        "charm_mass_conversion": mc_info,
        "string_tension_sources": sigma_sources,
        "track_a_pure_su3_lattice": track_a_gaps,
        "track_b_p309_v_scheme": {
            "scale_rule": "mu0 = 2.0 GeV, varied over [mu0/2, 2*mu0] = [1.0, 4.0] GeV",
            "coupling_table": scale_table,
            "gaps": track_b_gaps,
        },
        "mutation_controls": {
            "zero_sigma_track_a_MeV": g_zero_sigma_a,
            "zero_sigma_track_b_MeV": g_zero_sigma_b,
            "track_b_drop_a1_MSbar_only_MeV": g_msbar_no_a1,
            "track_b_a1_shift_MeV": regge_b["gap_2S_1S_MeV"] - g_msbar_no_a1,
        },
    }


def main() -> None:
    p309_data = json.loads(P309_RESULTS.read_text(encoding="utf-8"))
    sympy_res = verify_sympy_identities()
    bench_res = run_absolute_benchmarks()
    receipt_res = verify_receipt_checksums_and_controls()
    track_a = analyze_lattice_track_a()
    charm = evaluate_charmonium(p309_data, track_a)

    out = {
        "proposal": "P286",
        "attempt": "0003",
        "retired_inputs": {
            "g_dual_2p25_retired": True,
            "arbitrary_alpha_s_0p36_retired": True,
            "replacement_sources": [
                "Astra 24^3x48 & 16^3x32 FP64 pure-SU(3)_c Wilson lattice (Track A)",
                "P309 declared SU(3)_c 2-loop MS-bar + 1-loop V-scheme running (Track B)",
            ],
        },
        "sympy_identities": sympy_res,
        "absolute_benchmarks": bench_res,
        "lattice_receipt_controls": receipt_res,
        "track_a_lattice_continuum": track_a,
        "charmonium": charm,
    }
    (HERE / "results.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    ta = charm["track_a_pure_su3_lattice"]["quenched_sommer_r0_0500fm"]
    tb = charm["track_b_p309_v_scheme"]["gaps"]["light_meson_regge_alpha_prime_088"]
    r0s = track_a["volume_24"]["continuum_r0_sqrt_sigma"]
    print(
        f"[PASS] P286/0003: pure-SU(3)_c r0*sqrt(sigma)={r0s['intercept']:.4f}({r0s['intercept_se']*1e4:.0f}), "
        f"Track A 2S-1S={ta['gap_2S_1S_MeV']:.2f}+/-{ta['err_total_MeV']:.2f} MeV, "
        f"Track B 2S-1S={tb['gap_2S_1S_MeV']:.2f}+/-{tb['err_total_sym_MeV']:.2f} MeV "
        f"(PDG {PDG_GAP_2S_1S_MEV:.2f} MeV)"
    )


if __name__ == "__main__":
    main()
