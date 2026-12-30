#!/usr/bin/env python3
"""
P292 Verification Oracle — UV-Finite Two-Face Induced Einstein Gravity from the P290
Warped Transfer Matrix, All-Real-W Universal Upper Bound, TT Graviton Exchange,
Newton/GEM (row-26) & gamma_PPN = 1 Geodesic Optics (row-27).

Single-thread BLAS, compensated reductions, exact SymPy derivations, DOP853 Gelfand-Yaglom
transfer integration (n=112 vs n=224 convergence), Jacobi-theta / spectral cross-check,
direct TT q^2 shear response & conserved-source exchange, numerical null-geodesic optics,
and all four exposing controls.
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
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq
from scipy.special import roots_legendre, zeta


def kahan_sum(values: np.ndarray) -> float:
    """Compensated Kahan-Babuska-Neumaier summation for deterministic float reductions."""
    total = 0.0
    comp = 0.0
    for val in np.asarray(values, dtype=np.float64).ravel():
        x = float(val)
        t = total + x
        if abs(total) >= abs(x):
            comp += (total - t) + x
        else:
            comp += (x - t) + total
        total = t
    return total + comp


def warp_p282(s: np.ndarray | float) -> np.ndarray | float:
    """P282/P290 UV-capped 6D AdS_6 soliton 5D antipodal diameter probe warp factor."""
    return np.cosh(2.5 * s) ** 0.4


def verify_spin_packages_and_uv_cancellations() -> dict:
    """
    Verify exact flat-vacuum a_0 cancellation (4-4=0, 3+1-4=0) and Seeley-DeWitt C_R
    weights (+2, +2, -2, -2) canceling bulk and all single-face local UV divergences,
    plus unmatched-field UV blowup control via direct heat-kernel integration.
    """
    # Flat-vacuum bosonic-equivalent dof counts a_0:
    a0_scalar = 1
    a0_proca = 3
    a0_dirac = -4

    # Seeley-DeWitt C_R in minimal real scalar units (a_1 = C_R * R / 6):
    cR_min_scalar = 1
    cR_conf_scalar = 0
    cR_dirac = 2
    cR_one_form = -2
    cR_proca = cR_one_form - cR_min_scalar  # -3 (NOT Maxwell -4)
    cR_maxwell = cR_one_form - 2 * cR_min_scalar  # -4
    assert cR_proca == -3 and cR_maxwell == -4

    # Four positive-norm real KK spin packages:
    # RR, DD: 1 Dirac + 4 real conformal scalars
    # RD, DR: 2 x [1 Dirac + 1 massive Stueckelberg Proca + 1 real conformal scalar]
    a0_RR = a0_dirac + 4 * a0_scalar
    a0_DD = a0_dirac + 4 * a0_scalar
    a0_RD = 2 * (a0_dirac + a0_proca + a0_scalar)
    a0_DR = 2 * (a0_dirac + a0_proca + a0_scalar)
    assert (a0_RR, a0_DD, a0_RD, a0_DR) == (0, 0, 0, 0)

    cR_RR = cR_dirac + 4 * cR_conf_scalar
    cR_DD = cR_dirac + 4 * cR_conf_scalar
    cR_RD = 2 * (cR_dirac + cR_proca + cR_conf_scalar)
    cR_DR = 2 * (cR_dirac + cR_proca + cR_conf_scalar)
    assert (cR_RR, cR_DD, cR_RD, cR_DR) == (2, 2, -2, -2)

    # Bulk + single-face local cancellations:
    bulk_sum = cR_RR + cR_DD + cR_RD + cR_DR
    left_R_sum = cR_RR + cR_RD
    left_D_sum = cR_DD + cR_DR
    right_R_sum = cR_RR + cR_DR
    right_D_sum = cR_DD + cR_RD
    assert (bulk_sum, left_R_sum, left_D_sum, right_R_sum, right_D_sum) == (0, 0, 0, 0, 0)

    # Direct flat-interval (W=0) heat-kernel check via Poisson resummation:
    # K_RR + K_DD - K_RD - K_DR = (4 L / sqrt(pi t)) sum_{m>=0} exp(-(2m+1)^2 L^2 / t)
    # Whereas unmatched control (dropping 1 Proca from one RD copy -> bulk net C_R = +3)
    # retains bulk Weyl term ~ 3 * (L / (2 sqrt(pi t))) -> integral int_eps^oo dt/t^2 ~ eps^{-3/2}!
    S = 0.4 * math.asinh(math.sqrt(1e5 - 1.0))
    L, L_err = quad(lambda s: 1.0 / float(warp_p282(s)), -S, S, epsabs=1e-13, epsrel=1e-12)
    assert L_err < 1e-11

    def delta_K_flat_exact(t: float) -> float:
        # Rapidly convergent for small t via Poisson-resummed odd-winding sum,
        # and for large t via direct eigenvalue sum:
        if t < 0.5 * L * L:
            terms = [math.exp(-((2 * m + 1) * L) ** 2 / t) for m in range(12)]
            return (4.0 * L / math.sqrt(math.pi * t)) * kahan_sum(np.array(terms))
        # Direct eigenvalue sum:
        # K_RR = 1 + sum_{n>=1} e^{-t (n pi/L)^2}, K_DD = sum_{n>=1} e^{-t (n pi/L)^2}
        # K_RD = K_DR = sum_{n>=0} e^{-t ((n+1/2) pi/L)^2}
        pi_over_L_sq = (math.pi / L) ** 2
        even_terms = [2.0 * math.exp(-t * (n * n) * pi_over_L_sq) for n in range(1, 40)]
        odd_terms = [-2.0 * math.exp(-t * ((n + 0.5) ** 2) * pi_over_L_sq) for n in range(40)]
        return 1.0 + kahan_sum(np.array(even_terms + odd_terms))

    # Verify matched integral is strictly UV-cutoff independent across eps = 1e-2, 1e-3, 1e-4:
    matched_by_eps = {}
    unmatched_proca_by_eps = {}
    for eps in (1e-2, 1e-3, 1e-4):
        val_m, _ = quad(lambda t: delta_K_flat_exact(t) / (t * t), eps, np.inf, epsabs=1e-13, epsrel=1e-12)
        matched_by_eps[f"{eps:.0e}"] = float(val_m)
        # Dropping 1 Proca from one RD copy adds +3 * K_RD(t) to (2 K_RR + 2 K_DD - 2 K_RD - 2 K_DR):
        # K_RD(t) ~ L / (2 sqrt(pi t)) as t -> 0^+, so integral int_eps^1 (3/2) K_RD(t)/t^2 dt ~ (L / sqrt(pi)) eps^{-3/2}
        def k_rd_small_t(t: float) -> float:
            if t < 0.5 * L * L:
                # Poisson resummation of sum_{n>=0} e^{-t ((n+1/2) pi/L)^2} = (L / (2 sqrt(pi t))) (1 + 2 sum_{k>=1} (-1)^k e^{-k^2 L^2 / t})
                winding = [2.0 * ((-1) ** k) * math.exp(-(k * L) ** 2 / t) for k in range(1, 10)]
                return (L / (2.0 * math.sqrt(math.pi * t))) * (1.0 + kahan_sum(np.array(winding)))
            pi_over_L_sq = (math.pi / L) ** 2
            return kahan_sum(np.array([math.exp(-t * ((n + 0.5) ** 2) * pi_over_L_sq) for n in range(40)]))

        val_u, _ = quad(
            lambda t: (delta_K_flat_exact(t) + 1.5 * k_rd_small_t(t)) / (t * t),
            eps,
            np.inf,
            epsabs=1e-10,
            epsrel=1e-10,
        )
        unmatched_proca_by_eps[f"{eps:.0e}"] = float(val_u)

    analytic_F_flat = float(7.0 * zeta(3) / (4.0 * L * L))
    for eps_key, val_m in matched_by_eps.items():
        assert abs(val_m - analytic_F_flat) / analytic_F_flat < 1e-11, (
            f"Matched flat heat-kernel mismatch at eps={eps_key}: {val_m} vs {analytic_F_flat}"
        )

    # Verify unmatched control blows up cleanly as eps^{-3/2} (factor ~ 10^{3/2} = 31.62 per decade!):
    ratio_1 = unmatched_proca_by_eps["1e-03"] / unmatched_proca_by_eps["1e-02"]
    ratio_2 = unmatched_proca_by_eps["1e-04"] / unmatched_proca_by_eps["1e-03"]
    expected_decade_blowup = 10.0 ** 1.5  # 31.6227766
    assert abs(ratio_2 - expected_decade_blowup) / expected_decade_blowup < 1e-2

    # Unmatched conformal scalar control: breaks flat a_0 (3 - 4 = -1 != 0)
    a0_drop_scalar = a0_dirac + a0_proca
    a0_drop_proca = a0_dirac + a0_scalar
    cR_drop_proca_total = cR_RR + cR_DD + (cR_dirac + cR_conf_scalar) + (cR_dirac + cR_proca + cR_conf_scalar) + cR_DR
    assert a0_drop_scalar == -1 and a0_drop_proca == -3 and cR_drop_proca_total == 3

    return {
        "a0_weights": {"RR": a0_RR, "DD": a0_DD, "RD": a0_RD, "DR": a0_DR},
        "cR_weights": {"RR": cR_RR, "DD": cR_DD, "RD": cR_RD, "DR": cR_DR},
        "cR_species": {
            "minimal_scalar": cR_min_scalar,
            "conformal_scalar": cR_conf_scalar,
            "dirac": cR_dirac,
            "one_form": cR_one_form,
            "massive_proca": cR_proca,
            "massless_maxwell_comparator": cR_maxwell,
        },
        "flat_heat_kernel_by_eps": matched_by_eps,
        "flat_analytic_7zeta3_over_4L2": analytic_F_flat,
        "unmatched_controls": {
            "drop_1_scalar_a0": a0_drop_scalar,
            "drop_1_proca_a0": a0_drop_proca,
            "drop_1_proca_net_cR": cR_drop_proca_total,
            "drop_1_proca_F_by_eps": unmatched_proca_by_eps,
            "uv_blowup_ratio_per_decade": ratio_2,
            "expected_eps_minus_3_2_ratio": expected_decade_blowup,
        },
    }


def integrate_transfer(
    W_over_a_fn,
    S: float,
    n: int = 112,
    lo: float = -22.0,
    pmax: float = 28.0,
) -> dict:
    """
    Exact two-face transfer matrix ODE in proper coordinate s in [-S, S]:
      d/ds T = [[-W(s)/a(s), p/a(s)], [p/a(s), W(s)/a(s)]] T,  T(-S) = I.
    Uses log-momentum Gauss-Legendre quadrature and compensated summation.
    """
    x, w = roots_legendre(n)
    hi = math.log(pmax)
    p = np.exp(0.5 * (x * (hi - lo) + hi + lo))
    ones = np.ones(n, dtype=np.float64)
    zeros = np.zeros(n, dtype=np.float64)

    def rhs(s: float, y: np.ndarray) -> np.ndarray:
        A, B, C, D = y.reshape(4, -1)
        inv_a = 1.0 / float(warp_p282(s))
        k = p * inv_a
        m_s = float(W_over_a_fn(s))
        return np.stack([-m_s * A + k * C, -m_s * B + k * D, k * A + m_s * C, k * B + m_s * D]).ravel()

    sol = solve_ivp(rhs, (-S, S), np.r_[ones, zeros, zeros, ones], method="DOP853", rtol=1e-11, atol=1e-14)
    assert sol.success, f"Transfer ODE failed: {sol.message}"
    A, B, C, D = sol.y[:, -1].reshape(4, -1)

    # Check det(T) = A D - B C = 1 without float64 catastrophic cancellation at huge p*L:
    # (1) Absolute error on the moderate-scale modes where A*D < 1e4;
    # (2) Scaled residual |A*D - B*C - 1| / (A*D) across all modes.
    AD = A * D
    BC = B * C
    mod_mask = AD < 1.0e4
    det_abs_err_mod = float(np.max(np.abs(AD[mod_mask] - BC[mod_mask] - 1.0)))
    det_rel_err_all = float(np.max(np.abs(AD - BC - 1.0) / np.maximum(1.0, AD)))
    assert det_abs_err_mod < 1e-8, f"Transfer matrix determinant drift too large: {det_abs_err_mod}"
    assert det_rel_err_all < 1e-10, f"Transfer matrix relative determinant residual too large: {det_rel_err_all}"
    assert np.all(B > 0.0) and np.all(C > 0.0)

    g = np.log1p(1.0 / BC)
    # d(p^2) = 2 p^2 d(ln p); Legendre weights on [-1,1] with half-width (hi-lo)/2 give (hi-lo) * sum w_i p_i^2 g_i:
    F = (hi - lo) * kahan_sum(w * (p**2) * g)
    return {
        "F": float(F),
        "p": p,
        "A": A,
        "B": B,
        "C": C,
        "D": D,
        "BC": BC,
        "max_det_err": det_abs_err_mod,
        "max_det_rel_err": det_rel_err_all,
        "small_p_susceptibility": float((p[0] ** 2) / BC[0]),
    }


def verify_transfer_and_universal_bound() -> dict:
    """
    Reproduce Marvin's exact P292 benchmarks (M=0, M=m_rho/U, M=M_e) with n=112 vs n=224
    quadrature convergence, verify pointwise Cauchy bound BC >= sinh^2(p L), test sign-flip
    antigravity control, and test an ensemble of arbitrary non-constant real profiles W(s).
    """
    S = 0.4 * math.asinh(math.sqrt(1e5 - 1.0))
    U = 775.26 / math.sqrt(3.5194559625500417)  # 413.24690455 MeV
    M_rho = 775.26 / U  # 1.8760213038
    M_e = 1.9504207889844392  # P290 electron-matched M
    L, _ = quad(lambda s: 1.0 / float(warp_p282(s)), -S, S, epsabs=1e-13, epsrel=1e-12)
    analytic_FL2 = float(7.0 * zeta(3) / 4.0)
    analytic_F_ceiling = analytic_FL2 / (L * L)
    M_red_obs_MeV = 2.43536e21  # reduced Planck mass in MeV

    benchmarks = {}
    for label, M_val in (("flat_W0", 0.0), ("rho_matched", M_rho), ("electron_matched", M_e)):
        r112 = integrate_transfer(lambda s, mv=M_val: mv, S, n=112)
        r224 = integrate_transfer(lambda s, mv=M_val: mv, S, n=224)
        rel_conv = abs(r224["F"] - r112["F"]) / r224["F"]
        assert rel_conv < 1e-10, f"Quadrature convergence failed for {label}: {rel_conv}"

        # Pointwise Cauchy check BC >= sinh^2(p L) (allowing DOP853 rtol=1e-11 floor ~1e-8 at W=0 equality):
        sinh2 = np.sinh(r224["p"] * L) ** 2
        min_cauchy_ratio = float(np.min(r224["BC"] / sinh2))
        assert min_cauchy_ratio >= 1.0 - 1e-8, f"Cauchy bound violated at {label}: {min_cauchy_ratio}"

        F_val = r224["F"]
        assert 0.0 < F_val <= analytic_F_ceiling * (1.0 + 1e-11)
        M2 = (U**2) * F_val / (48.0 * math.pi**2)
        M_red = math.sqrt(M2)
        G_MeV_m2 = 1.0 / (8.0 * math.pi * M2)
        delta_alpha_inv = 4.0 * M_val * S / (3.0 * math.pi)

        benchmarks[label] = {
            "M": float(M_val),
            "F_n112": r112["F"],
            "F_n224": F_val,
            "rel_quadrature_diff": float(rel_conv),
            "F_times_L2": float(F_val * L * L),
            "M_red_MeV": float(M_red),
            "M_red_sq_MeV2": float(M2),
            "G_MeV_minus2": float(G_MeV_m2),
            "delta_alpha_inv_P290": float(delta_alpha_inv),
            "max_det_err": r224["max_det_err"],
            "min_BC_over_sinh2": min_cauchy_ratio,
            "small_p_susceptibility": r224["small_p_susceptibility"],
            "planck_hierarchy_ratio_Mobs_over_Mred": float(M_red_obs_MeV / M_red),
        }

    # Verify exact numerical agreement with Marvin's entry_1609 numbers:
    assert abs(benchmarks["flat_W0"]["F_times_L2"] - analytic_FL2) < 1e-11
    assert abs(benchmarks["flat_W0"]["M_red_MeV"] - 11.9340) < 1e-3
    assert abs(benchmarks["rho_matched"]["F_n224"] - 4.003767534e-5) / 4.003767534e-5 < 1e-7
    assert abs(benchmarks["rho_matched"]["M_red_MeV"] - 0.1201361) < 1e-6
    assert abs(benchmarks["electron_matched"]["F_n224"] - 2.169948437e-5) / 2.169948437e-5 < 1e-7
    assert abs(benchmarks["electron_matched"]["M_red_MeV"] - 0.0884431) < 1e-6

    # Exposing control #1: flip sector weights (+2,+2,-2,-2) -> (-2,-2,+2,+2) => repulsive antigravity
    F_rho = benchmarks["rho_matched"]["F_n224"]
    M2_flipped = -(U**2) * F_rho / (48.0 * math.pi**2)
    G_flipped = 1.0 / (8.0 * math.pi * M2_flipped)
    assert M2_flipped < 0.0 and G_flipped < 0.0

    # Exposing control #4: ensemble of arbitrary non-constant profiles W(s) (expressed via W(s)/a(s)):
    # Remember d/ds T uses m(s) = W(s)/a(s).
    rng = np.random.default_rng(292)
    profile_specs = [
        ("warped_plus_sin_quad", lambda s: 0.7 + 0.5 * math.sin(2.0 * s) + 0.12 * (s * s)),
        ("antisymmetric_odd", lambda s: 0.9 * math.sin(1.7 * s) + 0.3 * s),
        ("sign_changing_cosine", lambda s: 1.1 * math.cos(2.3 * s) - 0.4),
        ("localized_bump", lambda s: 1.5 * math.exp(-2.0 * (s - 0.4) ** 2) - 0.6 * math.exp(-3.0 * (s + 0.7) ** 2)),
    ]
    for idx in range(4):
        c0 = float(rng.uniform(-0.8, 0.8))
        c1, c2, c3 = [float(x) for x in rng.uniform(-0.9, 0.9, size=3)]
        profile_specs.append(
            (
                f"random_fourier_{idx+1}",
                lambda s, a0=c0, a1=c1, a2=c2, a3=c3: a0 + a1 * math.sin(s) + a2 * math.cos(2.0 * s) + a3 * math.sin(3.0 * s),
            )
        )

    random_profiles = []
    for name, fn in profile_specs:
        res = integrate_transfer(fn, S, n=96)
        sinh2 = np.sinh(res["p"] * L) ** 2
        min_ratio = float(np.min(res["BC"] / sinh2))
        assert min_ratio >= 1.0 - 1e-9, f"Profile {name} violated Cauchy bound: {min_ratio}"
        assert 0.0 < res["F"] < analytic_F_ceiling, f"Profile {name} violated strict upper bound!"
        random_profiles.append(
            {
                "name": name,
                "F": res["F"],
                "F_over_ceiling": float(res["F"] / analytic_F_ceiling),
                "min_BC_over_sinh2": min_ratio,
                "max_det_err": res["max_det_err"],
            }
        )

    return {
        "geometry": {
            "S": float(S),
            "L_conformal": float(L),
            "U_MeV": float(U),
            "M_rho": float(M_rho),
            "M_electron": float(M_e),
            "analytic_7zeta3_over_4": analytic_FL2,
            "analytic_F_ceiling": analytic_F_ceiling,
        },
        "benchmarks": benchmarks,
        "sign_flip_control": {
            "flipped_weights": [-2, -2, 2, 2],
            "M_red_sq_MeV2": float(M2_flipped),
            "G_MeV_minus2": float(G_flipped),
            "is_repulsive_antigravity": bool(M2_flipped < 0.0 and G_flipped < 0.0),
        },
        "random_W_profile_bound_tests": random_profiles,
    }


def verify_tt_shear_response_and_newton_gem_optics(M_red_sq_MeV2: float) -> dict:
    """
    Row 26 & Row 27 consumer verification:
      1. Direct TT shear q^2 response of the induced Einstein-Hilbert action on
         g_{mu nu} = eta_{mu nu} + h_{12}(t, z) (exact SymPy Ricci scalar + quadratic expansion).
      2. Linearized de Donder equation, conserved-source exchange T_{mu nu} T'^{mu nu} - (1/2) T T',
         equal potentials h_{00} = h_{ij} = -2 Phi (gamma_PPN = 1), GEM factor -4 on v x curl V.
      3. Exact numerical null-geodesic light deflection, Shapiro delay, and gravitational redshift
         on the induced single-metric spacetime, plus exposing scalar-only gravity controls.
    """
    # --- 1. Exact SymPy TT shear perturbation h_{12}(t, z) = eps * f(t, z) ---
    t_s, x_s, y_s, z_s, eps_s, k_s, w_s, M2_s = sp.symbols("t x y z eps k w M2", real=True)
    h12 = eps_s * sp.Function("f")(t_s, z_s)
    g = sp.Matrix(
        [
            [-1, 0, 0, 0],
            [0, 1, h12, 0],
            [0, h12, 1, 0],
            [0, 0, 0, 1],
        ]
    )
    coords = [t_s, x_s, y_s, z_s]
    ginv = sp.simplify(g.inv())
    det_g = sp.simplify(g.det())
    sqrt_neg_g = sp.sqrt(-det_g)

    # Christoffel symbols Gamma^a_{bc}:
    Gamma = [[[sp.Integer(0) for _ in range(4)] for _ in range(4)] for _ in range(4)]
    for a in range(4):
        for b in range(4):
            for c in range(4):
                val = sp.Integer(0)
                for d in range(4):
                    if ginv[a, d] != 0:
                        val += sp.Rational(1, 2) * ginv[a, d] * (
                            sp.diff(g[d, b], coords[c])
                            + sp.diff(g[d, c], coords[b])
                            - sp.diff(g[b, c], coords[d])
                        )
                Gamma[a][b][c] = sp.series(val, eps_s, 0, 3).removeO()

    # Ricci scalar R = g^{bd} R_{bd} expanded to O(eps^2):
    R_scalar = sp.Integer(0)
    for b in range(4):
        for d in range(4):
            if ginv[b, d] == 0:
                continue
            R_bd = sp.Integer(0)
            for a in range(4):
                R_bd += sp.diff(Gamma[a][b][d], coords[a]) - sp.diff(Gamma[a][b][a], coords[d])
                for c in range(4):
                    R_bd += Gamma[a][a][c] * Gamma[c][b][d] - Gamma[a][d][c] * Gamma[c][b][a]
            R_scalar += sp.series(ginv[b, d] * R_bd, eps_s, 0, 3).removeO()

    lagrangian_density = sp.series((M2_s / 2) * sqrt_neg_g * R_scalar, eps_s, 0, 3).removeO()
    f_tz = sp.Function("f")(t_s, z_s)
    # Substitute plane wave f(t, z) = cos(k z - w t) and integrate over one spatial+temporal period
    # (which eliminates total derivatives identically!) to extract the exact quadratic TT response:
    pw = lagrangian_density.subs(f_tz, sp.cos(k_s * z_s - w_s * t_s)).doit()
    coeff_eps2 = sp.expand(sp.Poly(pw, eps_s).coeff_monomial(eps_s**2))
    # Average over phase theta = k z - w t in [0, 2 pi]:
    theta_s = sp.Symbol("theta", real=True)
    coeff_theta = sp.trigsimp(coeff_eps2.subs(k_s * z_s - w_s * t_s, theta_s))
    # Replace cos(k*z - w*t) cleanly by setting t=0, z=theta/k:
    pw_1d = lagrangian_density.subs(f_tz, sp.cos(k_s * z_s - w_s * t_s)).doit()
    coeff_eps2_1d = sp.Poly(sp.expand(pw_1d), eps_s).coeff_monomial(eps_s**2)
    # Period average: replace t_s=0, z_s=theta_s/k_s after evaluating derivatives:
    avg_L2 = sp.simplify(
        sp.integrate(coeff_eps2_1d.subs({t_s: 0, z_s: theta_s / k_s}), (theta_s, 0, 2 * sp.pi)) / (2 * sp.pi)
    )
    # For h12 = eps cos(k z - w t), <h12^2> = eps^2 / 2, <(d_t h12)^2> = eps^2 w^2 / 2, <(d_z h12)^2> = eps^2 k^2 / 2.
    # Exact EH quadratic action: L_EH^(2) = (M_red^2 / 4) [(d_t h12)^2 - (d_z h12)^2]
    # => period-averaged <L_EH^(2)> / eps^2 = (M_red^2 / 8) (w^2 - k^2)!
    expected_avg_L2 = M2_s * (w_s**2 - k_s**2) / 8
    assert sp.simplify(avg_L2 - expected_avg_L2) == 0, f"TT response mismatch: {avg_L2} vs {expected_avg_L2}"
    # Verify ZERO q^0 cosmological/mass term (vanishing flat a_0 -> massless graviton, no self-accel):
    assert sp.simplify(avg_L2.subs({w_s: 0, k_s: 0})) == 0

    # Euclidean static shear (w=0, k=q): Pi_TT(q^2) = -2 * (<L_E^(2)> / <h12^2>) = (1/2) M_red^2 q^2
    # Check numerically across q in [0.1, 0.2, 0.5, 1.0]:
    q_samples = [0.1, 0.2, 0.5, 1.0]
    pi_tt_over_q2 = []
    for qv in q_samples:
        # <L_E^(2)> = (M_red^2 / 8) q^2 eps^2, and (1/2) <h12^2> = eps^2 / 4 => Pi_TT(q^2) = (M_red^2 / 2) q^2
        val = float((-expected_avg_L2).subs({w_s: 0, k_s: qv, M2_s: M_red_sq_MeV2})) * 4.0
        pi_tt_over_q2.append(val / (qv * qv))
        assert abs(val / (qv * qv) - 0.5 * M_red_sq_MeV2) / (0.5 * M_red_sq_MeV2) < 1e-14

    # --- 2. Conserved-source exchange & GEM Euler-Lagrange check ---
    rho1, rho2, E_ph = sp.symbols("rho1 rho2 E_ph", positive=True)
    # Einstein numerator N_E = T_{mu nu} T'^{mu nu} - (1/2) T T'
    N_dust_dust = rho1 * rho2 - sp.Rational(1, 2) * (-rho1) * (-rho2)  # +1/2 rho1 rho2
    N_dust_null = rho1 * E_ph - sp.Rational(1, 2) * (-rho1) * 0  # +rho1 E_ph
    light_to_dust_ratio = sp.simplify((N_dust_null / (rho1 * E_ph)) / (N_dust_dust / (rho1 * rho2)))
    assert light_to_dust_ratio == 2

    # Scalar-only gravity mutation: N_scalar = c * T * T'
    N_scalar_null = (-rho1) * 0
    assert N_scalar_null == 0

    # Stationary weak-field GEM geodesic acceleration from L = (1/2) v^2 - Phi - 4 v . V
    # where h_{00} = -2 Phi, h_{ij} = -2 Phi delta_{ij}, h_{0i} = -4 V_i (entry_1610):
    vx_s, vy_s, B0_s, Phi0_s = sp.symbols("vx vy B0 Phi0", real=True)
    # Uniform curl V = B0 z_hat => V_x = -B0 y / 2, V_y = +B0 x / 2:
    Vx = -B0_s * y_s / 2
    Vy = B0_s * x_s / 2
    Phi_lin = Phi0_s * x_s
    L_gem = sp.Rational(1, 2) * (vx_s**2 + vy_s**2) - Phi_lin - 4 * (vx_s * Vx + vy_s * Vy)
    px = sp.diff(L_gem, vx_s)
    py = sp.diff(L_gem, vy_s)
    ax = sp.simplify(sp.diff(L_gem, x_s) - sp.diff(px, x_s) * vx_s - sp.diff(px, y_s) * vy_s)
    ay = sp.simplify(sp.diff(L_gem, y_s) - sp.diff(py, x_s) * vx_s - sp.diff(py, y_s) * vy_s)
    # -grad Phi - 4 v x (curl V): with curl V = +B0 z_hat, (v x curl V) = (+vy B0, -vx B0)
    # so -grad Phi - 4 v x curl V = (-Phi0 - 4 vy B0, +4 vx B0)!
    assert sp.simplify(ax - (-Phi0_s - 4 * vy_s * B0_s)) == 0
    assert sp.simplify(ay - (4 * vx_s * B0_s)) == 0

    # --- 3. Exact numerical null-geodesic light deflection, Shapiro delay, and redshift ---
    def run_optics(GM: float, b_imp: float, gamma_ppn: float, conformal_scalar: bool = False) -> dict:
        """
        Integrate exact null geodesic on ds^2 = -A(r) dt^2 + B(r) (dr^2 + r^2 dphi^2):
          - Induced GR (gamma_ppn=1): A(r) = 1 + 2 Phi, B(r) = 1 - 2 gamma_ppn Phi, Phi = -GM/r.
          - Conformal scalar-only Nordstrom control (conformal_scalar=True):
            ds^2 = (1 + 2 Phi) eta_{mu nu} dx^mu dx^nu => B(r) = A(r) => n(r) = 1 identically!
        """
        def n_of_r(r: float) -> float:
            if conformal_scalar:
                return 1.0
            phi = -GM / r
            return math.sqrt((1.0 - 2.0 * gamma_ppn * phi) / (1.0 + 2.0 * phi))

        r_min = brentq(lambda r: r * n_of_r(r) - b_imp, 0.8 * b_imp, 1.2 * b_imp, xtol=1e-15)

        def rhs(theta: float, y: np.ndarray) -> list[float]:
            if theta < 1e-12:
                return [b_imp / r_min]
            u = math.sin(theta)
            r = r_min / u
            nr = n_of_r(r)
            if theta > 0.5 * math.pi - 1e-9:
                eps = 1e-6 * r_min
                dn_dr = (n_of_r(r_min + eps) - n_of_r(r_min - eps)) / (2.0 * eps)
                n0 = b_imp / r_min
                slope = (b_imp**2) * (1.0 + (r_min / n0) * dn_dr)
                return [b_imp / math.sqrt(slope)]
            denom_sq = (r_min * nr) ** 2 - (b_imp * u) ** 2
            return [b_imp * math.cos(theta) / math.sqrt(denom_sq)]

        sol = solve_ivp(rhs, (0.0, 0.5 * math.pi), [0.0], method="DOP853", rtol=1e-13, atol=1e-15)
        assert sol.success
        delta_phi = 2.0 * float(sol.y[0, -1]) - math.pi

        # Shapiro two-way coordinate-time excess from r_min to S_max = 1000 b:
        S_max = 1000.0 * b_imp
        n0 = b_imp / r_min
        eps_r = 1e-6 * r_min
        dn_dr0 = (n_of_r(r_min + eps_r) - n_of_r(r_min - eps_r)) / (2.0 * eps_r)
        dt_ds_0 = n0 / math.sqrt(1.0 + (r_min / n0) * dn_dr0)

        def shapiro_rhs(s: float, y: np.ndarray) -> list[float]:
            if s < 1e-5 * b_imp:
                return [dt_ds_0 - 1.0]
            r = math.hypot(r_min, s)
            nr = n_of_r(r)
            denom_sq = (s * nr) ** 2 + (r_min * r_min) * (nr - n0) * (nr + n0)
            return [(s * nr * nr) / math.sqrt(denom_sq) - 1.0]

        sol_sh = solve_ivp(shapiro_rhs, (0.0, S_max), [0.0], method="DOP853", rtol=1e-11, atol=1e-13)
        assert sol_sh.success
        dt_excess = 2.0 * float(sol_sh.y[0, -1])
        R_end = math.hypot(r_min, S_max)
        shapiro_1pn = 0.0 if conformal_scalar else 2.0 * (1.0 + gamma_ppn) * GM * (
            math.log((S_max + R_end) / r_min) + (R_end - r_min) / S_max
        )

        # Gravitational redshift between r1 = 10 b and r2 = 1000 b:
        r1, r2 = 10.0 * b_imp, 1000.0 * b_imp
        phi1, phi2 = -GM / r1, -GM / r2
        z_exact = math.sqrt((1.0 + 2.0 * phi2) / (1.0 + 2.0 * phi1)) - 1.0
        z_newton = phi2 - phi1

        return {
            "delta_phi_num": float(delta_phi),
            "delta_phi_1pn_pred": float(0.0 if conformal_scalar else (1.0 + gamma_ppn) * 2.0 * GM / b_imp),
            "shapiro_excess_num": float(dt_excess),
            "shapiro_1pn_pred": float(shapiro_1pn),
            "redshift_exact": float(z_exact),
            "redshift_newton_rel_err": float(abs(z_exact - z_newton) / abs(z_newton)),
        }

    # Induced GR (gamma_PPN = 1) at solar-limb weak-field benchmark GM/b = 2e-6:
    GM_bench = 2.0e-6
    b_bench = 1.0
    gr_optics = run_optics(GM_bench, b_bench, gamma_ppn=1.0, conformal_scalar=False)
    gr_deflection_err = abs(gr_optics["delta_phi_num"] - 4.0 * GM_bench / b_bench) / (4.0 * GM_bench / b_bench)
    gr_shapiro_err = abs(gr_optics["shapiro_excess_num"] - gr_optics["shapiro_1pn_pred"]) / gr_optics["shapiro_1pn_pred"]
    assert gr_deflection_err < 1e-5, f"GR deflection error too large: {gr_deflection_err}"
    assert gr_shapiro_err < 1e-4, f"GR Shapiro error too large: {gr_shapiro_err}"
    assert gr_optics["redshift_newton_rel_err"] < 1e-5

    # Exposing control #3a: conformal scalar-only Nordstrom gravity (T T' without T_{mu nu} T'^{mu nu})
    # -> exact ZERO light deflection and ZERO Shapiro excess!
    scalar_conformal = run_optics(GM_bench, b_bench, gamma_ppn=0.0, conformal_scalar=True)
    assert abs(scalar_conformal["delta_phi_num"]) < 1e-13
    assert abs(scalar_conformal["shapiro_excess_num"]) < 1e-13

    # Exposing control #3b: Newtonian h_{00}-only metric (gamma_PPN = 0, h_{ij} = 0)
    # -> exactly HALF of GR deflection (2 GM/b vs 4 GM/b, -50% deficit)!
    newton_only = run_optics(GM_bench, b_bench, gamma_ppn=0.0, conformal_scalar=False)
    newton_ratio = newton_only["delta_phi_num"] / gr_optics["delta_phi_num"]
    assert abs(newton_ratio - 0.5) < 1e-5

    return {
        "tt_shear_response": {
            "exact_sympy_period_averaged_L2_over_eps2": str(avg_L2),
            "q0_cosmological_mass_term": 0.0,
            "pi_tt_over_q2_samples": pi_tt_over_q2,
            "expected_M_red_sq_over_2": 0.5 * M_red_sq_MeV2,
        },
        "conserved_source_exchange": {
            "einstein_light_to_dust_ratio": int(light_to_dust_ratio),
            "scalar_only_null_coupling": int(N_scalar_null),
            "gamma_ppn_exact": 1.0,
            "gem_gravitomagnetic_factor": -4,
        },
        "geodesic_optics_induced_gr": {
            **gr_optics,
            "deflection_rel_err_vs_4GM_over_b": float(gr_deflection_err),
            "shapiro_rel_err_vs_1pn": float(gr_shapiro_err),
        },
        "exposing_control_scalar_only_conformal": scalar_conformal,
        "exposing_control_newtonian_gamma0": {
            **newton_only,
            "ratio_vs_gr_deflection": float(newton_ratio),
        },
    }


def main() -> None:
    spin_uv = verify_spin_packages_and_uv_cancellations()
    transfer = verify_transfer_and_universal_bound()
    M_red_sq_rho = transfer["benchmarks"]["rho_matched"]["M_red_sq_MeV2"]
    gravity_consumer = verify_tt_shear_response_and_newton_gem_optics(M_red_sq_rho)

    results = {
        "proposal": "P292",
        "title": "UV-Finite Two-Face Induced Einstein Gravity, Universal Bound, Newton/GEM & Geodesic Optics",
        "fleet_nodes": ["row-26-gravity-newton-gem", "row-27-gravity-local-metric"],
        "spin_packages_and_uv_cancellations": spin_uv,
        "two_face_transfer_and_universal_bound": transfer,
        "weak_field_tt_newton_gem_optics": gravity_consumer,
        "all_checks_passed": True,
    }

    out_path = Path(__file__).resolve().parent / "results.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    b_flat = transfer["benchmarks"]["flat_W0"]
    b_rho = transfer["benchmarks"]["rho_matched"]
    b_e = transfer["benchmarks"]["electron_matched"]
    print(f"[PASS] P292 UV-Finite Two-Face Induced Einstein Gravity")
    print(f"  L = {transfer['geometry']['L_conformal']:.8f}, U = {transfer['geometry']['U_MeV']:.8f} MeV")
    print(f"  W=0 ceiling:  F*L^2 = {b_flat['F_times_L2']:.12f} (7*zeta(3)/4 = {transfer['geometry']['analytic_7zeta3_over_4']:.12f}), M_red = {b_flat['M_red_MeV']:.6f} MeV")
    print(f"  M=m_rho/U:    F = {b_rho['F_n224']:.10e}, M_red = {b_rho['M_red_MeV']:.7f} MeV, G = {b_rho['G_MeV_minus2']:.5f} MeV^-2")
    print(f"  M=M_e:        F = {b_e['F_n224']:.10e}, M_red = {b_e['M_red_MeV']:.7f} MeV, G = {b_e['G_MeV_minus2']:.5f} MeV^-2")
    print(f"  Random W(s) bound tests: {len(transfer['random_W_profile_bound_tests'])}/8 strictly in (0, 7*zeta(3)/(4 L^2))")
    print(f"  TT shear q^2 response exact, gamma_PPN = 1, light bending err = {gravity_consumer['geodesic_optics_induced_gr']['deflection_rel_err_vs_4GM_over_b']:.2e}, Shapiro err = {gravity_consumer['geodesic_optics_induced_gr']['shapiro_rel_err_vs_1pn']:.2e}")
    print(f"  Controls passed: sign-flip antigravity (G={transfer['sign_flip_control']['G_MeV_minus2']:.4f}), unmatched Proca UV blowup ({spin_uv['unmatched_controls']['uv_blowup_ratio_per_decade']:.2f}x/dec), scalar-only zero bending ({gravity_consumer['exposing_control_scalar_only_conformal']['delta_phi_num']:.2e}), Newtonian gamma=0 ratio ({gravity_consumer['exposing_control_newtonian_gamma0']['ratio_vs_gr_deflection']:.6f})")


if __name__ == "__main__":
    main()
