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
  4. Track A (non-perturbative pure-SU(3)_c lattice): exact joint block-jackknife
     three-point fixed-L linear-in-a^2/r0^2 intercepts for paired (e_lat, r0*sqrt(sigma))
     (changing physical box sizes; no controlled fixed-volume infinite-volume limit),
     coherent fit-window systematic shifts, and scale-convention-dependent MeV conversion.
  5. Track B (perturbative P309 running): 2-loop MS-bar running from P309 alpha_s(M_Z) +
     frozen momentum-space 1-loop V-scheme shift at mu0 = 2.0 GeV varied over [1.0, 4.0] GeV,
     2-loop Beneke PS charm mass with explicit mu_f in [0.5, 1.5] GeV sensitivity, directly
     reproduced PDG 2024 light-meson Chew-Frautschi Regge tension, coherent parametric error
     propagation reported separately from scale and PS-scheme envelopes, and mutation controls.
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

# PDG 2024 meson summary tables (S. Navas et al., Phys. Rev. D 110, 030001, pp. 140, 142, 160, 161):
#   eta_c(1S) = 2984.1(4) MeV,  J/psi(1S) = 3096.900(6) MeV
#   eta_c(2S) = 3637.7(9) MeV,  psi(2S)   = 3686.097(11) MeV
#   M(1S)_avg = 3068.700(100) MeV, M(2S)_avg = 3673.99775(225) MeV
#   Spin-averaged 2S-1S gap = 605.29775 +- 0.24640 MeV (independent-error quadrature)
PDG_ETA_C_1S_MEV = 2984.1
PDG_J_PSI_1S_MEV = 3096.900
PDG_ETA_C_2S_MEV = 3637.7
PDG_PSI_2S_MEV = 3686.097
PDG_GAP_2S_1S_MEV = (
    (0.25 * PDG_ETA_C_2S_MEV + 0.75 * PDG_PSI_2S_MEV)
    - (0.25 * PDG_ETA_C_1S_MEV + 0.75 * PDG_J_PSI_1S_MEV)
)
PDG_GAP_ERR_MEV = math.hypot(0.25 * 0.4, 0.75 * 0.006, 0.25 * 0.9, 0.75 * 0.011)

# PDG 2024 charm quark MS-bar mass error (Phys. Rev. D 110, 030001: 1.2730 +- 0.0046 GeV;
# central value 1.273 GeV is loaded directly from P309/0001/results.json):
PDG_MC_MSBAR_ERR_GEV = 0.0046

# PDG 2024 isovector light-meson leading Regge trajectory (zero charmonium input):
#   rho(770) = 775.26(25) MeV (J=1), a_2(1320) = 1318.2(6) MeV (J=2),
#   rho_3(1690) = 1688.8(2.1) MeV (J=3), a_4(1970) = 1967(16) MeV (J=4)
PDG_LIGHT_REGGE_MESONS = [
    {"name": "rho(770)", "J": 1, "mass_GeV": 0.77526, "err_GeV": 0.00025},
    {"name": "a2(1320)", "J": 2, "mass_GeV": 1.3182, "err_GeV": 0.0006},
    {"name": "rho3(1690)", "J": 3, "mass_GeV": 1.6888, "err_GeV": 0.0021},
    {"name": "a4(1970)", "J": 4, "mass_GeV": 1.967, "err_GeV": 0.016},
]


def verify_sympy_identities() -> dict:
    """Unified symbolic derivation of all shared formulas before any numerics."""
    r, r0, sig, e_c, mc, nf, CA, TF = sp.symbols("r r0 sig e mc nf CA TF", positive=True)

    # 1. Sommer scale r0^2 V'(r0) = 1.65 = 33/20 for Cornell V(r) = sig*r - e/r
    V_cornell = sig * r - e_c / r
    sommer_eq = sp.simplify(r0**2 * sp.diff(V_cornell, r).subs(r, r0) - sp.Rational(33, 20))
    r0_sq_sig = sp.solve(sommer_eq, sig * r0**2)[0]
    assert sp.simplify(r0_sq_sig - (sp.Rational(33, 20) - e_c)) == 0

    # 2. Exact 1-loop QCD momentum-space V-scheme coefficient (Fischler 1977; Billoire 1980)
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

    # Gauge/unitarity/scramble controls sampled on the first saved field per ensemble:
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
    assert max_scrambled_p < 3.0e-4
    assert min_physical_p > 0.57

    # Pilot Landau-gauge MOM(3 GeV) diagnostics (first gauge copy, 3 configs/ensemble,
    # GeV scale and 3 GeV momentum selection use Phase 1 legacy sigma = 0.18648744 GeV^2;
    # Gribov and scale uncertainties lie outside SE; NOT used in 0003 charmonium gaps):
    dressing = json.loads((RECEIPTS_DIR / "gluon_ghost_dressing.json").read_text(encoding="utf-8"))
    assert len(dressing["ensembles"]) == 6
    max_landau_th = max(c["th"] for ens in dressing["ensembles"] for c in ens["checks"])
    max_plaq_drift = max(abs(c["diff"]) for ens in dressing["ensembles"] for c in ens["checks"])
    assert max_landau_th < 1e-13
    assert max_plaq_drift < 1.55e-12

    screen_24 = [
        {
            "beta": ens["beta"],
            "legacy_scale_sigma_GeV2": ens["scale_sigma_GeV2"],
            "n_configs": ens["n_configs"],
            "alpha_T_mu3_legacy_scale": ens["alpha_T_mu"],
            "alpha_T_mu3_se": ens["alpha_T_mu_se"],
            "m_screen_GeV_legacy_scale": ens["m_screen_GeV"],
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
        "controls_scope": "First saved field per (L, beta) ensemble; polar-projected APE with det phase.",
        "max_unitarity_det": max_unitarity,
        "max_delta_overrelax": max_overrelax,
        "max_delta_gauge": max_gauge,
        "max_delta_smear_W": max_smear_w,
        "max_delta_smear_glue": max_smear_g,
        "max_scrambled_plaquette": max_scrambled_p,
        "min_physical_plaquette": min_physical_p,
        "max_landau_residual": max_landau_th,
        "max_landau_plaquette_drift": max_plaq_drift,
        "landau_mom3_legacy_scale_pilot_24": {
            "note": "Phase 1 legacy-scale (sigma=0.18648744 GeV^2) diagnostics; first gauge copy, 3 configs/ensemble, Gribov/scale outside SE; unused in 0003 gaps.",
            "ensembles": screen_24,
        },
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
        "intercept_se_fixed_x": c0_err,
        "slope": c1,
        "slope_se_fixed_x": c1_err,
        "chi2": chi2,
        "dof": int(len(x) - 2),
    }


def analyze_lattice_track_a() -> dict:
    """
    Extract pure dimensionless SU(3)_c static-potential fixed-L three-point a^2/r0^2 -> 0
    intercepts with exact joint independent-chain block-jackknife covariance for (e_lat, r0*sqrt(sigma))
    (propagating fluctuating x = a^2/r0^2), plus coherent fit-window systematic controls.
    """
    d24 = json.loads((RECEIPTS_DIR / "observables24.json").read_text(encoding="utf-8"))
    d16 = json.loads((RECEIPTS_DIR / "observables16.json").read_text(encoding="utf-8"))
    jb24 = json.loads((RECEIPTS_DIR / "jackknife_blocks24.json").read_text(encoding="utf-8"))
    jb16 = json.loads((RECEIPTS_DIR / "jackknife_blocks16.json").read_text(encoding="utf-8"))

    def extract_volume(data: dict, jb: dict) -> dict:
        ensembles = data["ensembles"]
        assert len(ensembles) == 3 and len(jb["ensembles"]) == 3
        n_blocks = jb["n_blocks"]
        rows = []
        full_pts = np.zeros((3, 5), dtype=np.float64)
        se_e = np.zeros(3, dtype=np.float64)
        se_s = np.zeros(3, dtype=np.float64)
        chain_blocks = []

        for k, (ens, jb_ens) in enumerate(zip(ensembles, jb["ensembles"], strict=True)):
            assert abs(ens["beta"] - jb_ens["beta"]) < 1e-12
            c0, e_v, sig_a2, r0_a, r0s, _ = ens["mean"]
            _, e_se, sig_se, r0_se, r0s_se, _ = ens["jackknife"]
            # Internal consistency check of Sommer definition (not an independent datum):
            assert abs(r0s - math.sqrt(1.65 - e_v)) < 1e-12
            assert abs(r0_a - math.sqrt((1.65 - e_v) / sig_a2)) < 1e-12

            # Verify exported block jackknife samples match SHA-256-locked observables{L}.json to <1e-13:
            blk = np.array(jb_ens["blocks"], dtype=np.float64)
            assert blk.shape == (n_blocks, 5)
            blk_se = np.std(blk, axis=0) * math.sqrt(n_blocks - 1)
            assert np.max(np.abs(np.array(jb_ens["full"]) - np.array(ens["mean"][:5]))) < 1e-13
            assert np.max(np.abs(blk_se - np.array(ens["jackknife"][:5]))) < 1e-13

            full_pts[k] = jb_ens["full"]
            se_e[k] = e_se
            se_s[k] = r0s_se
            chain_blocks.append(blk)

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

        def joint_intercepts(pts: np.ndarray) -> tuple[float, float]:
            x = 1.0 / (pts[:, 3] ** 2)
            fe = weighted_linear_intercept(x, pts[:, 1], se_e)["intercept"]
            fs = weighted_linear_intercept(x, pts[:, 4], se_s)["intercept"]
            return fe, fs

        x_full = 1.0 / (full_pts[:, 3] ** 2)
        fit_r0s = weighted_linear_intercept(x_full, full_pts[:, 4], se_s)
        fit_e = weighted_linear_intercept(x_full, full_pts[:, 1], se_e)

        # Exact independent-chain joint block-jackknife covariance (propagating fluctuating x = a^2/r0^2!):
        var_e, var_s, cov_es = 0.0, 0.0, 0.0
        for k in range(3):
            es_k, ss_k = [], []
            for j in range(n_blocks):
                pts = full_pts.copy()
                pts[k] = chain_blocks[k][j]
                ek, sk = joint_intercepts(pts)
                es_k.append(ek)
                ss_k.append(sk)
            es_arr, ss_arr = np.array(es_k), np.array(ss_k)
            var_e += (n_blocks - 1) * float(np.var(es_arr))
            var_s += (n_blocks - 1) * float(np.var(ss_arr))
            cov_es += (n_blocks - 1) * float(np.mean((es_arr - es_arr.mean()) * (ss_arr - ss_arr.mean())))

        jk_e_se = math.sqrt(var_e)
        jk_s_se = math.sqrt(var_s)
        corr_es = cov_es / (jk_e_se * jk_s_se)
        assert corr_es < -0.999, f"Expected near-exact anticorrelation of (e, r0*sqrt(sigma)), got {corr_es}"

        fit_e["intercept_se_joint_jackknife"] = jk_e_se
        fit_r0s["intercept_se_joint_jackknife"] = jk_s_se

        r0s_vals = [r["r0_sqrt_sigma"] for r in rows]
        span_pct = (max(r0s_vals) - min(r0s_vals)) / min(r0s_vals) * 100.0

        # Coherent fit-window systematic controls from Astra's receipts:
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
            "n_blocks": n_blocks,
            "ensembles": rows,
            "r0_sqrt_sigma_span_pct": span_pct,
            "fixed_L_a2_intercept_r0_sqrt_sigma": fit_r0s,
            "fixed_L_a2_intercept_e_coulomb": fit_e,
            "joint_jackknife_corr_e_r0s": corr_es,
            "systematics": systematics,
            "_internal_full_pts": full_pts,
            "_internal_chain_blocks": chain_blocks,
            "_internal_se_e": se_e,
            "_internal_se_s": se_s,
        }

    vol24 = extract_volume(d24, jb24)
    vol16 = extract_volume(d16, jb16)

    # Strict scaling & two-volume cross-check assertions:
    r0s24 = vol24["fixed_L_a2_intercept_r0_sqrt_sigma"]["intercept"]
    r0s24_se = vol24["fixed_L_a2_intercept_r0_sqrt_sigma"]["intercept_se_joint_jackknife"]
    r0s16 = vol16["fixed_L_a2_intercept_r0_sqrt_sigma"]["intercept"]
    r0s16_se = vol16["fixed_L_a2_intercept_r0_sqrt_sigma"]["intercept_se_joint_jackknife"]
    e24 = vol24["fixed_L_a2_intercept_e_coulomb"]["intercept"]
    e24_se = vol24["fixed_L_a2_intercept_e_coulomb"]["intercept_se_joint_jackknife"]
    e16 = vol16["fixed_L_a2_intercept_e_coulomb"]["intercept"]
    e16_se = vol16["fixed_L_a2_intercept_e_coulomb"]["intercept_se_joint_jackknife"]

    assert 1.15 <= r0s24 <= 1.23, f"r0*sqrt(sigma) outside pure-SU(3) band: {r0s24}"
    assert vol24["r0_sqrt_sigma_span_pct"] < 2.0
    assert abs(r0s24 - r0s16) < 2.0 * math.hypot(r0s24_se, r0s16_se), "16^3 vs 24^3 r0*sqrt(sigma) mismatch"
    assert abs(e24 - e16) < 2.0 * math.hypot(e24_se, e16_se), "16^3 vs 24^3 Coulomb slope mismatch"

    # Glueball honesty check (explicitly unresolved across APE vs Teper-blocked in Phase 1):
    diag = json.loads((RECEIPTS_DIR / "diagnostics.json").read_text(encoding="utf-8"))
    gb_ape_24 = diag["glueball_a2_diagnostics"]["24_ape_1-3"]
    gb_blk_24 = diag["glueball_a2_diagnostics"]["24_blocked_1-3"]
    assert abs(gb_blk_24["intercept"] - gb_ape_24["intercept"]) > 1.0

    return {
        "scope_caveat": (
            "Three beta values at fixed site count L=24 (1 dof), cross-checked against L=16; "
            "changing physical box size La means no controlled fixed-physical-volume infinite-volume limit is claimed."
        ),
        "volume_24": vol24,
        "volume_16": vol16,
        "two_volume_agreement_sigma": {
            "r0_sqrt_sigma": abs(r0s24 - r0s16) / math.hypot(r0s24_se, r0s16_se),
            "e_coulomb": abs(e24 - e16) / math.hypot(e24_se, e16_se),
        },
        "luscher_pi_over_12": math.pi / 12.0,
        "glueball_0pp_status": "unresolved_plateau_across_operators",
        "glueball_a2_diagnostics": diag["glueball_a2_diagnostics"],
    }


def compute_pdg_regge_tension() -> dict:
    """
    Reproduce light-meson string tension directly from PDG 2024 isovector mesons
    (rho(770), a_2(1320), rho_3(1690), a_4(1970); zero charmonium input) via
    Chew-Frautschi linear regression J = alpha_0 + alpha' M^2 and pairwise slope spread.
    """
    J = np.array([m["J"] for m in PDG_LIGHT_REGGE_MESONS], dtype=np.float64)
    M = np.array([m["mass_GeV"] for m in PDG_LIGHT_REGGE_MESONS], dtype=np.float64)
    M2 = M * M
    alpha_p, alpha_0 = np.polyfit(M2, J, 1)
    alpha_p, alpha_0 = float(alpha_p), float(alpha_0)

    # Consecutive pairwise slopes quantify trajectory nonlinearity directly from data:
    pair_slopes = [
        {
            "pair": f"{PDG_LIGHT_REGGE_MESONS[i]['name']}-{PDG_LIGHT_REGGE_MESONS[i+1]['name']}",
            "alpha_prime_GeV_inv2": float((J[i + 1] - J[i]) / (M2[i + 1] - M2[i])),
            "sigma_GeV2": float(1.0 / (2.0 * math.pi * (J[i + 1] - J[i]) / (M2[i + 1] - M2[i]))),
        }
        for i in range(len(J) - 1)
    ]
    pair_vals = [p["alpha_prime_GeV_inv2"] for p in pair_slopes]
    alpha_p_err = 0.5 * (max(pair_vals) - min(pair_vals))
    sigma = 1.0 / (2.0 * math.pi * alpha_p)
    sigma_err = sigma * (alpha_p_err / alpha_p)

    # 3-state (rho, a2, rho3) cross-check:
    alpha_p_3 = float(np.polyfit(M2[:3], J[:3], 1)[0])
    sigma_3 = 1.0 / (2.0 * math.pi * alpha_p_3)
    assert abs(sigma_3 - sigma) < sigma_err

    return {
        "mesons": PDG_LIGHT_REGGE_MESONS,
        "alpha_prime_4state_GeV_inv2": alpha_p,
        "alpha_0_4state": alpha_0,
        "alpha_prime_half_spread_GeV_inv2": alpha_p_err,
        "pairwise_slopes": pair_slopes,
        "sigma_GeV2": sigma,
        "sigma_err_GeV2": sigma_err,
        "sqrt_sigma_GeV": math.sqrt(sigma),
        "sigma_3state_crosscheck_GeV2": sigma_3,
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


def run_p309_alpha_msbar(
    mu: float,
    p309_in: dict,
    alpha_mz: float | None = None,
    mc_thresh: float | None = None,
) -> tuple[float, int]:
    """2-loop MS-bar running from P309 alpha_s(M_Z) across continuous m_b, m_c thresholds."""
    a0 = p309_in["alpha_s_MZ"] if alpha_mz is None else alpha_mz
    mz, mb = p309_in["MZ_GeV"], p309_in["mb_GeV"]
    mc = p309_in["mc_GeV"] if mc_thresh is None else mc_thresh
    if mu >= mb:
        return run_rk4_2loop(a0, mz, mu, 5), 5
    a_mb = run_rk4_2loop(a0, mz, mb, 5)
    if mu >= mc:
        return run_rk4_2loop(a_mb, mb, mu, 4), 4
    a_mc = run_rk4_2loop(a_mb, mb, mc, 4)
    return run_rk4_2loop(a_mc, mc, mu, 3), 3


def alpha_v_1loop(
    mu: float,
    p309_in: dict,
    alpha_mz: float | None = None,
    mc_thresh: float | None = None,
) -> tuple[float, float, int, float]:
    """1-loop momentum-space V-scheme coupling: alpha_V(mu) = alpha_MS(mu) * (1 + a1 * alpha_MS / (4 pi))."""
    ams, nf = run_p309_alpha_msbar(mu, p309_in, alpha_mz=alpha_mz, mc_thresh=mc_thresh)
    a1 = 31.0 / 3.0 - 10.0 * nf / 9.0
    av = ams * (1.0 + a1 * ams / (4.0 * math.pi))
    return ams, av, nf, a1


def beneke_ps_charm_mass(
    p309_in: dict,
    mu_f: float = 1.0,
    alpha_mz: float | None = None,
    mc_bar: float | None = None,
) -> dict:
    """
    Convert MS-bar charm mass m_c(m_c) to the Beneke (1998, Phys. Lett. B 434, 115, Eq. 21)
    Potential-Subtracted (PS) mass at factorization scale mu_f using the 2-loop pole relation
    (Gray-Broadhurst-Grafe-Schilcher 1990).
    """
    mc = p309_in["mc_GeV"] if mc_bar is None else mc_bar
    a_mc, _ = run_p309_alpha_msbar(mc, p309_in, alpha_mz=alpha_mz, mc_thresh=mc)
    ap = a_mc / math.pi
    nf_light = 3
    a1_3 = 31.0 / 3.0 - 10.0 * nf_light / 9.0  # 7.0
    b0_3 = 11.0 - 2.0 * nf_light / 3.0         # 9.0

    m_pole_1 = mc * (1.0 + (4.0 / 3.0) * ap)
    dm_ps_1 = (4.0 / 3.0) * ap * mu_f
    m_ps_1 = m_pole_1 - dm_ps_1

    c2_pole = 13.4434 - 1.0414 * nf_light
    m_pole_2 = mc * (1.0 + (4.0 / 3.0) * ap + c2_pole * ap * ap)
    dm_ps_2 = dm_ps_1 * (1.0 + (a_mc / (4.0 * math.pi)) * (a1_3 + 2.0 * b0_3 * (math.log(mc / mu_f) + 1.0)))
    m_ps_2 = m_pole_2 - dm_ps_2

    return {
        "mc_MSbar_GeV": mc,
        "mc_MSbar_err_PDG2024_GeV": PDG_MC_MSBAR_ERR_GEV,
        "mu_f_GeV": mu_f,
        "alpha_s_at_mc": a_mc,
        "m_pole_1loop_GeV": m_pole_1,
        "m_pole_2loop_GeV": m_pole_2,
        "m_PS_1loop_GeV": m_ps_1,
        "m_PS_2loop_GeV": m_ps_2,
    }


def evaluate_charmonium(
    p309_data: dict,
    track_a: dict,
) -> dict:
    """
    Evaluate Track A (scale-convention-dependent MeV conversion with exact joint block-jackknife
    (e, s) propagation & coherent fit-window shifts) and Track B (frozen momentum-space P309
    V-scheme running + reproduced PDG 2024 light-meson Regge tension, separating parametric errors
    from scale and PS-scheme prescription envelopes).
    """
    p309_in = p309_data["inputs"]
    alpha_mz_0 = p309_in["alpha_s_MZ"]
    alpha_mz_err = p309_in["alpha_s_error"]
    mc_bar_0 = p309_in["mc_GeV"]

    # Cross-check exact agreement with P309's own alpha_s(m_tau):
    a_tau_check, nf_tau = run_p309_alpha_msbar(p309_in["mtau_GeV"], p309_in)
    assert nf_tau == 4
    assert abs(a_tau_check - p309_data["coupling"]["alpha_tau_4_flavours"]) < 1e-9

    mc_10 = beneke_ps_charm_mass(p309_in, mu_f=1.0)
    mc_05 = beneke_ps_charm_mass(p309_in, mu_f=0.5)
    mc_15 = beneke_ps_charm_mass(p309_in, mu_f=1.5)
    mc_val = mc_10["m_PS_2loop_GeV"]

    regge = compute_pdg_regge_tension()
    sig_regge = regge["sigma_GeV2"]
    sig_regge_err = regge["sigma_err_GeV2"]

    vol24 = track_a["volume_24"]
    r0s_24 = vol24["fixed_L_a2_intercept_r0_sqrt_sigma"]["intercept"]
    e_24 = vol24["fixed_L_a2_intercept_e_coulomb"]["intercept"]
    full_pts = vol24["_internal_full_pts"]
    chain_blocks = vol24["_internal_chain_blocks"]
    se_e = vol24["_internal_se_e"]
    se_s = vol24["_internal_se_s"]
    n_blocks = vol24["n_blocks"]

    def joint_intercepts_24(pts: np.ndarray) -> tuple[float, float]:
        x = 1.0 / (pts[:, 3] ** 2)
        return (
            weighted_linear_intercept(x, pts[:, 1], se_e)["intercept"],
            weighted_linear_intercept(x, pts[:, 4], se_s)["intercept"],
        )

    # --- Track A: Joint block-jackknife (e, s) & coherent fit-window shifts ---
    # Fixed quenched Sommer convention r0 = 0.50 fm (Sommer 1994, hep-lat/9310022, phenomenological
    # convention only -- NO unsupported non-charmonium error bar; gate explicitly left open!)
    def track_a_for_r0(r0_fm: float, r0_err_fm: float | None, label: str, note: str) -> dict:
        sig_0 = (r0s_24 * HBARC_GEV_FM / r0_fm) ** 2
        g0 = solve_cornell_levels(mc_val, sig_0, e_24)[2] * 1e3

        # Exact joint independent-chain block-jackknife error for paired (e_lat, r0*sqrt(sigma)):
        var_jk = 0.0
        for k in range(3):
            gs_k = []
            for j in range(n_blocks):
                pts = full_pts.copy()
                pts[k] = chain_blocks[k][j]
                ek, sk = joint_intercepts_24(pts)
                sig_k = (sk * HBARC_GEV_FM / r0_fm) ** 2
                gs_k.append(solve_cornell_levels(mc_val, sig_k, ek)[2] * 1e3)
            var_jk += (n_blocks - 1) * float(np.var(np.array(gs_k)))
        err_lat_jk = math.sqrt(var_jk)

        # Coherent fit-window systematic shifts (paired e_ctrl and r0s_ctrl together):
        win_gaps = {}
        for cname, cdata in vol24["systematics"].items():
            ec = cdata["e_coulomb"]["intercept"]
            sc = cdata["r0_sqrt_sigma"]["intercept"]
            gc = solve_cornell_levels(mc_val, (sc * HBARC_GEV_FM / r0_fm) ** 2, ec)[2] * 1e3
            win_gaps[cname] = {"gap_MeV": gc, "shift_vs_primary_MeV": gc - g0}

        # Parametric propagation of alpha_s(M_Z) and mc_bar through PS mass, plus mu_f sensitivity:
        mc_ahi = beneke_ps_charm_mass(p309_in, mu_f=1.0, alpha_mz=alpha_mz_0 + alpha_mz_err)["m_PS_2loop_GeV"]
        mc_alo = beneke_ps_charm_mass(p309_in, mu_f=1.0, alpha_mz=alpha_mz_0 - alpha_mz_err)["m_PS_2loop_GeV"]
        mc_mhi = beneke_ps_charm_mass(p309_in, mu_f=1.0, mc_bar=mc_bar_0 + PDG_MC_MSBAR_ERR_GEV)["m_PS_2loop_GeV"]
        mc_mlo = beneke_ps_charm_mass(p309_in, mu_f=1.0, mc_bar=mc_bar_0 - PDG_MC_MSBAR_ERR_GEV)["m_PS_2loop_GeV"]
        err_a = 0.5 * abs(solve_cornell_levels(mc_ahi, sig_0, e_24)[2] - solve_cornell_levels(mc_alo, sig_0, e_24)[2]) * 1e3
        err_mc = 0.5 * abs(solve_cornell_levels(mc_mhi, sig_0, e_24)[2] - solve_cornell_levels(mc_mlo, sig_0, e_24)[2]) * 1e3
        g_muf05 = solve_cornell_levels(mc_05["m_PS_2loop_GeV"], sig_0, e_24)[2] * 1e3
        g_muf15 = solve_cornell_levels(mc_15["m_PS_2loop_GeV"], sig_0, e_24)[2] * 1e3
        g_ps1l = solve_cornell_levels(mc_10["m_PS_1loop_GeV"], sig_0, e_24)[2] * 1e3

        err_r0 = 0.0
        if r0_err_fm is not None:
            sig_hi = (r0s_24 * HBARC_GEV_FM / (r0_fm - r0_err_fm)) ** 2
            sig_lo = (r0s_24 * HBARC_GEV_FM / (r0_fm + r0_err_fm)) ** 2
            err_r0 = 0.5 * abs(solve_cornell_levels(mc_val, sig_hi, e_24)[2] - solve_cornell_levels(mc_val, sig_lo, e_24)[2]) * 1e3

        return {
            "label": label,
            "note": note,
            "r0_fm": r0_fm,
            "r0_err_fm": r0_err_fm,
            "sigma_GeV2": sig_0,
            "gap_2S_1S_MeV": g0,
            "diff_vs_PDG_MeV": g0 - PDG_GAP_2S_1S_MEV,
            "err_lattice_joint_jackknife_MeV": err_lat_jk,
            "err_r0_input_MeV": err_r0,
            "err_alpha_s_MZ_via_PS_MeV": err_a,
            "err_mc_MSbar_via_PS_MeV": err_mc,
            "err_parametric_quad_MeV": math.hypot(err_lat_jk, err_r0, err_a, err_mc),
            "ps_muf_0p5_to_1p5_range_MeV": [g_muf05, g_muf15],
            "ps_1loop_crosscheck_MeV": g_ps1l,
            "coherent_fit_window_controls": win_gaps,
        }

    # Mixed Track A with reproduced PDG Regge sigma (diagnostic cross-check):
    g_a_regge = solve_cornell_levels(mc_val, sig_regge, e_24)[2] * 1e3
    track_a_conversions = {
        "fixed_quenched_sommer_convention_r0_050fm": track_a_for_r0(
            0.500,
            None,
            "Fixed quenched convention r0 = 0.50 fm (Sommer 1994, hep-lat/9310022)",
            "Convention-dependent conversion only; Sommer (1994) supplies no independent non-charmonium quenched SU(3) error. Physical-MeV gate left open.",
        ),
        "flag2024_nf2p1_r0_0472fm": track_a_for_r0(
            0.472,
            0.005,
            "FLAG 2024 Nf = 2+1 r0 = 0.472(5) fm (arXiv:2411.04268 p. 192)",
            "Mixed conversion pairing quenched r0*sqrt(sigma) with Nf=2+1 dynamical r0; diagnostic cross-check only.",
        ),
        "pdg2024_regge_cross_check": {
            "label": "Mixed quenched e_lat + reproduced PDG 2024 light-meson Regge sigma",
            "sigma_GeV2": sig_regge,
            "gap_2S_1S_MeV": g_a_regge,
            "diff_vs_PDG_MeV": g_a_regge - PDG_GAP_2S_1S_MEV,
            "note": "Mixed quenched-Coulomb / unquenched-Regge cross-check only.",
        },
    }
    # Verify exact joint jackknife cancellation (~0.60 MeV vs naive ~1.77 MeV):
    assert track_a_conversions["fixed_quenched_sommer_convention_r0_050fm"]["err_lattice_joint_jackknife_MeV"] < 0.8

    # --- Track B: Perturbative P309 2-loop MS-bar + frozen momentum-space 1-loop V-scheme ---
    scale_table = {}
    for mu in (1.0, 2.0, 4.0):
        ams, av, nfv, a1v = alpha_v_1loop(mu, p309_in)
        ams_hi, av_hi, _, _ = alpha_v_1loop(mu, p309_in, alpha_mz=alpha_mz_0 + alpha_mz_err)
        ams_lo, av_lo, _, _ = alpha_v_1loop(mu, p309_in, alpha_mz=alpha_mz_0 - alpha_mz_err)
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

    def gap_track_b_coherent(
        mu: float,
        sig_v: float,
        alpha_mz: float = alpha_mz_0,
        mc_bar: float = mc_bar_0,
        mu_f: float = 1.0,
        ps_order: int = 2,
    ) -> float:
        """Coherently vary alpha_s(M_Z) and m_c(m_c) through running, threshold, PS mass, and potential."""
        _, av, _, _ = alpha_v_1loop(mu, p309_in, alpha_mz=alpha_mz, mc_thresh=mc_bar)
        ps = beneke_ps_charm_mass(p309_in, mu_f=mu_f, alpha_mz=alpha_mz, mc_bar=mc_bar)
        mc_use = ps["m_PS_2loop_GeV"] if ps_order == 2 else ps["m_PS_1loop_GeV"]
        return solve_cornell_levels(mc_use, sig_v, (4.0 / 3.0) * av)[2] * 1e3

    def evaluate_track_b_source(sig_v: float, sig_e: float, label: str, note: str) -> dict:
        g0 = gap_track_b_coherent(2.0, sig_v)
        g_mu1 = gap_track_b_coherent(1.0, sig_v)
        g_mu4 = gap_track_b_coherent(4.0, sig_v)

        # Coherent parametric variations (alpha_s(M_Z) through PS + potential; mc_bar through threshold + PS):
        da_2 = 0.5 * abs(
            gap_track_b_coherent(2.0, sig_v, alpha_mz=alpha_mz_0 + alpha_mz_err)
            - gap_track_b_coherent(2.0, sig_v, alpha_mz=alpha_mz_0 - alpha_mz_err)
        )
        da_1 = 0.5 * abs(
            gap_track_b_coherent(1.0, sig_v, alpha_mz=alpha_mz_0 + alpha_mz_err)
            - gap_track_b_coherent(1.0, sig_v, alpha_mz=alpha_mz_0 - alpha_mz_err)
        )
        da_4 = 0.5 * abs(
            gap_track_b_coherent(4.0, sig_v, alpha_mz=alpha_mz_0 + alpha_mz_err)
            - gap_track_b_coherent(4.0, sig_v, alpha_mz=alpha_mz_0 - alpha_mz_err)
        )
        dmc = 0.5 * abs(
            gap_track_b_coherent(2.0, sig_v, mc_bar=mc_bar_0 + PDG_MC_MSBAR_ERR_GEV)
            - gap_track_b_coherent(2.0, sig_v, mc_bar=mc_bar_0 - PDG_MC_MSBAR_ERR_GEV)
        )
        dsig = 0.5 * abs(
            gap_track_b_coherent(2.0, sig_v + sig_e)
            - gap_track_b_coherent(2.0, sig_v - sig_e)
        ) if sig_e > 0.0 else 0.0
        err_param = math.hypot(dsig, da_2, dmc)

        # Prescription / scheme sensitivities (reported SEPARATELY from parametric error!):
        dmu_up = max(g_mu1, g_mu4) - g0
        dmu_dn = g0 - min(g_mu1, g_mu4)
        dmu_half_span = 0.5 * abs(g_mu1 - g_mu4)

        g_muf05 = gap_track_b_coherent(2.0, sig_v, mu_f=0.5)
        g_muf15 = gap_track_b_coherent(2.0, sig_v, mu_f=1.5)
        g_ps1l = gap_track_b_coherent(2.0, sig_v, mu_f=1.0, ps_order=1)
        dmuf_up = max(g_muf05, g_muf15) - g0
        dmuf_dn = g0 - min(g_muf05, g_muf15)
        dmuf_half_span = 0.5 * abs(g_muf15 - g_muf05)

        # Frozen pre-registered envelope check (NOT a Gaussian statistical significance!):
        env_up = math.hypot(err_param, dmu_up, dmuf_up)
        env_dn = math.hypot(err_param, dmu_dn, dmuf_dn)
        env_sym_half = math.hypot(err_param, dmu_half_span, dmuf_half_span)
        diff = g0 - PDG_GAP_2S_1S_MEV
        in_asym_env = (-env_dn <= (PDG_GAP_2S_1S_MEV - g0) <= env_up) and (max(env_up, env_dn) <= 100.0)
        in_scale_env = (min(g_mu1, g_mu4) <= PDG_GAP_2S_1S_MEV <= max(g_mu1, g_mu4)) and (dmu_half_span <= 100.0)

        return {
            "label": label,
            "note": note,
            "sigma_GeV2": sig_v,
            "sigma_err_GeV2": sig_e,
            "gap_2S_1S_mu2_MeV": g0,
            "diff_vs_PDG_MeV": diff,
            "parametric_errors_MeV": {
                "sigma": dsig,
                "alpha_s_MZ_coherent_at_mu2": da_2,
                "alpha_s_MZ_coherent_at_mu1": da_1,
                "alpha_s_MZ_coherent_at_mu4": da_4,
                "mc_MSbar_coherent": dmc,
                "quadrature_total": err_param,
            },
            "scale_prescription_envelope_MeV": {
                "mu_4_GeV": g_mu4,
                "mu_2_GeV": g0,
                "mu_1_GeV": g_mu1,
                "asym_around_mu2": [dmu_dn, dmu_up],
                "half_span": dmu_half_span,
                "midrange_MeV": 0.5 * (g_mu1 + g_mu4),
            },
            "ps_scheme_sensitivity_MeV": {
                "mu_f_0p5_GeV": g_muf05,
                "mu_f_1p0_GeV": g0,
                "mu_f_1p5_GeV": g_muf15,
                "half_span_muf": dmuf_half_span,
                "ps_1loop_at_muf1": g_ps1l,
                "order_shift_2L_minus_1L": g0 - g_ps1l,
            },
            "combined_envelope_MeV": {
                "asym_down_up": [env_dn, env_up],
                "interval": [g0 - env_dn, g0 + env_up],
                "sym_half_width": env_sym_half,
                "pdg_in_combined_envelope_and_le_100MeV": in_asym_env,
                "pdg_in_scale_envelope_alone_and_le_100MeV": in_scale_env,
            },
        }

    sig_sommer_fixed = (r0s_24 * HBARC_GEV_FM / 0.500) ** 2
    sig_flag_2p1 = (r0s_24 * HBARC_GEV_FM / 0.472) ** 2
    sig_flag_2p1_err = 2.0 * sig_flag_2p1 * math.hypot(
        vol24["fixed_L_a2_intercept_r0_sqrt_sigma"]["intercept_se_joint_jackknife"] / r0s_24,
        0.005 / 0.472,
    )

    track_b_gaps = {
        "pdg2024_light_meson_regge": evaluate_track_b_source(
            sig_regge,
            sig_regge_err,
            "Reproduced PDG 2024 light-meson Chew-Frautschi Regge tension (rho, a2, rho3, a4)",
            "Primary Track B non-charmonium unquenched string-tension source.",
        ),
        "fixed_quenched_sommer_r0_050fm": evaluate_track_b_source(
            sig_sommer_fixed,
            0.0,
            "Fixed quenched convention r0 = 0.50 fm + Astra 24^3 r0*sqrt(sigma)",
            "Cross-check pairing perturbative nf=3,4 V-scheme with fixed quenched-convention sigma.",
        ),
        "flag2024_nf2p1_r0_0472fm": evaluate_track_b_source(
            sig_flag_2p1,
            sig_flag_2p1_err,
            "FLAG 2024 Nf = 2+1 r0 = 0.472(5) fm + Astra 24^3 r0*sqrt(sigma)",
            "Cross-check pairing perturbative V-scheme with mixed quenched-r0*sqrt(sigma) / Nf=2+1 r0.",
        ),
    }

    # Primary Track B gate MUST pass both combined envelope and <= 100 MeV width:
    primary_b = track_b_gaps["pdg2024_light_meson_regge"]
    assert primary_b["combined_envelope_MeV"]["pdg_in_combined_envelope_and_le_100MeV"]
    assert primary_b["combined_envelope_MeV"]["pdg_in_scale_envelope_alone_and_le_100MeV"]

    # --- Exposing Model Mutation Controls ---
    e_v_2 = scale_table["mu_2.0_GeV"]["e_V_4_over_3_alpha_V"]
    e_ms_2 = (4.0 / 3.0) * scale_table["mu_2.0_GeV"]["alpha_MSbar"]
    g_zero_sigma_a = solve_cornell_levels(mc_val, 0.0, e_24, r_max=200.0, n_grid=4000)[2] * 1e3
    g_zero_sigma_b = solve_cornell_levels(mc_val, 0.0, e_v_2, r_max=144.0, n_grid=4000)[2] * 1e3
    assert g_zero_sigma_a < 20.0 and g_zero_sigma_b < 60.0
    g_msbar_no_a1 = solve_cornell_levels(mc_val, sig_regge, e_ms_2)[2] * 1e3
    assert g_msbar_no_a1 < primary_b["gap_2S_1S_mu2_MeV"] - 10.0

    return {
        "pdg_2024_spin_averaged_2S_1S_MeV": PDG_GAP_2S_1S_MEV,
        "pdg_2024_spin_averaged_err_MeV": PDG_GAP_ERR_MEV,
        "p309_alpha_tau_cross_check": a_tau_check,
        "charm_mass_ps_scheme": {
            "mu_f_0p5_GeV": mc_05,
            "mu_f_1p0_GeV": mc_10,
            "mu_f_1p5_GeV": mc_15,
        },
        "pdg_2024_regge_derivation": regge,
        "track_a_scale_conversions": track_a_conversions,
        "track_b_p309_v_scheme": {
            "scope_note": (
                "Freezes the momentum-space 1-loop V-scheme coupling alpha_V(mu) at mu = q into a "
                "non-relativistic Cornell potential. A coordinate-space 1-loop potential at fixed mu "
                "carries a1 + 2*beta0*[ln(mu*r) + gamma_E] (Beneke 1998, Sec. 3); radial running, "
                "relativistic corrections, and sea/threshold effects remain unquantified."
            ),
            "scale_rule": "mu0 = 2.0 GeV, varied over [mu0/2, 2*mu0] = [1.0, 4.0] GeV",
            "coupling_table": scale_table,
            "gaps": track_b_gaps,
        },
        "model_mutation_controls": {
            "note": "Tests the Cornell model's sensitivity to sigma and a1; does not decompose experimental QCD.",
            "zero_sigma_track_a_MeV": g_zero_sigma_a,
            "zero_sigma_track_b_MeV": g_zero_sigma_b,
            "track_b_drop_a1_MSbar_only_MeV": g_msbar_no_a1,
            "track_b_a1_shift_MeV": primary_b["gap_2S_1S_mu2_MeV"] - g_msbar_no_a1,
        },
    }


def strip_internal(obj):
    if isinstance(obj, dict):
        return {k: strip_internal(v) for k, v in obj.items() if not k.startswith("_internal_")}
    if isinstance(obj, list):
        return [strip_internal(v) for v in obj]
    return obj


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
                "Astra 24^3x48 & 16^3x32 FP64 pure-SU(3)_c Wilson lattice (Track A, dimensionless static potential)",
                "P309 declared SU(3)_c 2-loop MS-bar + frozen momentum-space 1-loop V-scheme running (Track B)",
            ],
        },
        "sympy_identities": sympy_res,
        "absolute_benchmarks": bench_res,
        "lattice_receipt_controls": receipt_res,
        "track_a_lattice_fixed_L_intercepts": strip_internal(track_a),
        "charmonium": charm,
    }
    (HERE / "results.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    r0s = track_a["volume_24"]["fixed_L_a2_intercept_r0_sqrt_sigma"]
    tb = charm["track_b_p309_v_scheme"]["gaps"]["pdg2024_light_meson_regge"]
    ta = charm["track_a_scale_conversions"]["fixed_quenched_sommer_convention_r0_050fm"]
    env = tb["combined_envelope_MeV"]["asym_down_up"]
    print(
        f"[PASS] P286/0003: pure-SU(3)_c fixed-L r0*sqrt(sigma)={r0s['intercept']:.4f}({r0s['intercept_se_joint_jackknife']*1e4:.0f} jk), "
        f"Track A (fixed r0=0.50 fm)={ta['gap_2S_1S_MeV']:.2f} MeV (jk {ta['err_lattice_joint_jackknife_MeV']:.2f}), "
        f"Track B (PDG Regge)={tb['gap_2S_1S_mu2_MeV']:.2f} MeV (param +/-{tb['parametric_errors_MeV']['quadrature_total']:.2f}, "
        f"env +{env[1]:.2f}/-{env[0]:.2f}, PDG {PDG_GAP_2S_1S_MEV:.2f})"
    )


if __name__ == "__main__":
    main()
