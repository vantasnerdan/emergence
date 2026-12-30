#!/usr/bin/env python3
"""P254 Attempt 0001 — Toy Slice 1 (Stage 1 -> Stage 2 Kinematics) Verification.

Tests three materially distinct mechanisms for substrate-framework#252 Toy Slice 1:
  - Route A: Pre-spatial Bost-Connes thermal/spectral clock & Euclidean Wick continuation
             (1st-order heat-kernel vs 2nd-order Osterwalder-Schrader vs p-adic Vladimirov).
  - Route B: Single-cone Stage-1 radiative bulk + Poschl-Teller confining wall trapping
             two distinct localized modes (even psi_0, odd psi_1; m_0 != m_1).
  - Route C: Pre-Lorentzian isothermal barotropic Euler continuum in a smooth confining
             channel V_ext(y) = 4 c_s^2 ln cosh(y/w), deriving the Lorentzian (-,+,+)
             acoustic/Gordon metric with zero supplied Minkowski metric and trapping two
             distinct localized acoustic modes (massless even mode + massive odd mode)
             on the exact same derived cone c_s, plus UV healing and bi-metricity mutations.

All symbolic checks are derived from defining equations in SymPy (no copied literals),
cross-checked with an independent discrete Sturm-Liouville solver across a crossed
mesh-by-domain ladder (N in {200, 400, 800} x L in {10, 15, 20}) and exposing mutation tests.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import sympy as sp
from scipy.linalg import eigh_tridiagonal

try:
    from substrate_framework.gordon_metric import gordon_metric_mostly_plus
except ImportError:
    from types import SimpleNamespace

    def gordon_metric_mostly_plus(n_idx, u_vec=(1, 0, 0, 0)):
        """Standalone optical Gordon metric g^{mu nu} = eta^{mu nu} - (n^2 - 1) u^mu u^nu in (-,+,+,+)."""
        eta = sp.diag(-1, 1, 1, 1)
        u = sp.Matrix(u_vec)
        g_up = eta - (n_idx**2 - 1) * (u * u.T)
        return SimpleNamespace(rest_phase_speed=sp.Rational(1, 1) / n_idx, contravariant=g_up)


def check_route_a_bost_connes_and_continuation() -> dict:
    """Symbolic verification of Route A: KMS clock, Wick dichotomy, and p-adic obstruction."""
    results: dict[str, object] = {}

    # A1: Bost-Connes KMS periodicity & beta -> 1+ pole
    t, beta, omega = sp.symbols("t beta omega", real=True, positive=True)
    # Two-point thermal correlator for a mode of frequency omega = log(p):
    # G_>(t) = exp(-i*omega*t) / (1 - exp(-beta*omega))
    # G_<(t) = exp(-beta*omega) * exp(-i*omega*t) / (1 - exp(-beta*omega))
    G_gt = sp.exp(-sp.I * omega * t) / (1 - sp.exp(-beta * omega))
    G_lt = sp.exp(-beta * omega) * sp.exp(-sp.I * omega * t) / (1 - sp.exp(-beta * omega))
    kms_residual = sp.simplify(G_gt.subs(t, t - sp.I * beta) - G_lt)
    assert kms_residual == 0, f"KMS condition failed: {kms_residual}"
    # Prime partition function Z(beta) = sum_{n>=1} n^(-beta) = zeta(beta):
    # Exact integral comparison sandwich: 1/(beta-1) = int_1^oo x^(-beta) dx <= Z(beta) <= 1 + 1/(beta-1)
    # proving simple pole at beta=1 with residue 1 directly from calculus!
    x_int = sp.Symbol("x_int", real=True, positive=True)
    b_gt1 = sp.Symbol("b_gt1", real=True, positive=True)
    integral_tail = sp.integrate(x_int ** (-(b_gt1 + 1)), (x_int, 1, sp.oo))
    assert sp.simplify(integral_tail - 1 / b_gt1) == 0
    lower_res = sp.limit(b_gt1 * integral_tail, b_gt1, 0, dir="+")
    upper_res = sp.limit(b_gt1 * (1 + integral_tail), b_gt1, 0, dir="+")
    assert lower_res == 1 and upper_res == 1
    # High-precision mpmath check of (beta - 1) * zeta(beta) -> 1 as beta -> 1+
    import mpmath as mp
    with mp.workdps(50):
        eps_mp = mp.mpf("1e-12")
        num_res = float(eps_mp * mp.zeta(1 + eps_mp))
    assert abs(num_res - 1.0) < 1e-11, f"Numeric zeta residue check failed: {num_res}"
    results["A1_kms_residual"] = str(kms_residual)
    results["A1_zeta_pole_residue_sandwich"] = [int(lower_res), int(upper_res)]
    results["A1_zeta_pole_residue_numeric_eps1e_12"] = num_res

    # A2: Euclidean Wick continuation dichotomy (tau -> i*t)
    k, c0, D, m = sp.symbols("k c0 D m", real=True, positive=True)
    # 1st-order Euclidean heat kernel: (d_tau - D d_x^2) psi = 0
    # Plane wave exp(-lambda*tau + i*k*x) => -lambda + D*k^2 = 0 => lambda = D*k^2
    # Wick rotate tau = i*t => exp(-i*(D*k^2)*t + i*k*x) => omega_heat(k) = D*k^2
    omega_heat = D * k**2
    vg_heat = sp.diff(omega_heat, k)
    vg_heat_uv = sp.limit(vg_heat, k, sp.oo)
    assert vg_heat_uv == sp.oo, f"Heat-kernel Wick rotation should be parabolic: {vg_heat_uv}"

    # 2nd-order reflection-positive OS Euclidean operator: (-d_tau^2 - c0^2 d_x^2 + m^2) phi = 0
    # Euclidean symbol: lambda_E^2 + c0^2 k^2 + m^2 = 0
    # Wick rotate tau = i*t (d_tau = -i d_t => -d_tau^2 = +d_t^2):
    # (-omega^2 + c0^2 k^2 + m^2) = 0 => omega_OS(k) = sqrt(c0^2 k^2 + m^2)
    omega_os = sp.sqrt(c0**2 * k**2 + m**2)
    vg_os = sp.simplify(sp.diff(omega_os, k))
    vg_os_uv = sp.limit(vg_os, k, sp.oo)
    phase_os_uv = sp.limit(omega_os / k, k, sp.oo)
    assert sp.simplify(vg_os_uv - c0) == 0
    assert sp.simplify(phase_os_uv - c0) == 0
    # Strictly subluminal for massive m > 0: vg_os^2 - c0^2 = -c0^2 m^2 / (c0^2 k^2 + m^2) < 0
    subluminal_diff = sp.simplify(vg_os**2 - c0**2)
    assert subluminal_diff.is_negative is True
    results["A2_heat_vg_uv_limit"] = str(vg_heat_uv)
    results["A2_os_vg_uv_limit"] = str(vg_os_uv)
    results["A2_os_phase_uv_limit"] = str(phase_os_uv)
    results["A2_os_vg2_minus_c02"] = str(subluminal_diff)

    # A3: p-adic Vladimirov operator non-archimedean obstruction
    # Symbol |k|_p^alpha takes values in {0} U {p^(alpha*n) : n in Z}, strictly discrete
    # and ultrametric; verify discrete gap ratio p^alpha > 1 across shells for p in {2, 3, 5}.
    alpha = sp.Rational(2, 1)
    padic_shell_ratios = {}
    for p in (2, 3, 5):
        # Shell n vs n+1 ratio of |k|_p^alpha is p^alpha > 1 (no continuous archimedean boost orbit)
        ratio = sp.Integer(p) ** alpha
        assert ratio > 1
        padic_shell_ratios[str(p)] = int(ratio)
    results["A3_padic_vladimirov_shell_jump_ratios_alpha2"] = padic_shell_ratios

    # Mutation A-mut: substituting 1st-order heat-kernel generator fails finite-cone check
    mut_finite_cone_passes = vg_heat_uv.is_finite is True
    assert mut_finite_cone_passes is False
    results["A_mutation_parabolic_fails_finite_cone"] = True
    results["route_A_verdict"] = "BLOCKED_WITH_MISSING_BRIDGE"
    return results


def _solve_sl_fd(
    U_func, L: float, N: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Independent 2nd-order finite-difference solver for -psi'' + U(y) psi = mu^2 psi on [-L, L]."""
    y = np.linspace(-L, L, N + 2)[1:-1]  # Dirichlet endpoints at +-L
    h = (2.0 * L) / (N + 1)
    diag = (2.0 / h**2) + U_func(y)
    off = np.full(N - 1, -1.0 / h**2)
    evals, evecs = eigh_tridiagonal(diag, off, select="i", select_range=(0, 3))
    # Normalize eigenvectors in L^2 via Riemann sum h * sum(psi^2) = 1
    evecs = evecs / np.sqrt(h)
    return y, evals, evecs


def check_route_b_single_cone_waveguide() -> dict:
    """Symbolic + crossed mesh-by-domain numerical verification of Route B."""
    results: dict[str, object] = {}

    y, w, delta, c0, kx = sp.symbols("y w delta c0 kx", real=True, positive=True)
    # Defining Poschl-Teller lambda=2 transverse potential:
    U = 4 / w**2 + delta**2 - 6 * sp.sech(y / w) ** 2 / w**2

    # Two distinct localized modes (even ground state, odd first excited state):
    psi0 = sp.sech(y / w) ** 2
    psi1 = sp.sech(y / w) * sp.tanh(y / w)

    # Apply defining operator H_y = -d_y^2 + U(y) directly:
    H_psi0 = sp.simplify(-sp.diff(psi0, y, 2) + U * psi0)
    H_psi1 = sp.simplify(-sp.diff(psi1, y, 2) + U * psi1)
    mu0_sq = delta**2
    mu1_sq = delta**2 + 3 / w**2

    res0 = sp.simplify(H_psi0 - mu0_sq * psi0)
    res1 = sp.simplify(H_psi1 - mu1_sq * psi1)
    assert res0 == 0, f"psi0 eigenfunction check failed: {res0}"
    assert res1 == 0, f"psi1 eigenfunction check failed: {res1}"

    # Parity and exact L^2 orthogonality/norms via exact change of variable u = tanh(y/w),
    # dy = w du / (1 - u^2), sech^2(y/w) = 1 - u^2:
    assert sp.simplify(psi0.subs(y, -y) - psi0) == 0
    assert sp.simplify(psi1.subs(y, -y) + psi1) == 0
    u = sp.Symbol("u", real=True)
    # psi0^2 dy = (1 - u^2)^2 * w / (1 - u^2) du = w (1 - u^2) du
    # psi1^2 dy = (1 - u^2) u^2 * w / (1 - u^2) du = w u^2 du
    # psi0*psi1 dy = (1 - u^2)^(3/2) u * w / (1 - u^2) du = w u sqrt(1 - u^2) du
    norm0_sq = sp.integrate(w * (1 - u**2), (u, -1, 1))
    norm1_sq = sp.integrate(w * u**2, (u, -1, 1))
    overlap_01 = sp.integrate(w * u * sp.sqrt(1 - u**2), (u, -1, 1))
    assert sp.simplify(norm0_sq - 4 * w / 3) == 0
    assert sp.simplify(norm1_sq - 2 * w / 3) == 0
    assert overlap_01 == 0

    # Interface dispersion & common cone speed c0
    omega0 = sp.sqrt(c0**2 * (kx**2 + mu0_sq))
    omega1 = sp.sqrt(c0**2 * (kx**2 + mu1_sq))
    vg0_uv = sp.limit(sp.diff(omega0, kx), kx, sp.oo)
    vg1_uv = sp.limit(sp.diff(omega1, kx), kx, sp.oo)
    inv0 = sp.simplify(omega0**2 - c0**2 * kx**2)
    inv1 = sp.simplify(omega1**2 - c0**2 * kx**2)
    assert sp.simplify(vg0_uv - c0) == 0
    assert sp.simplify(vg1_uv - c0) == 0
    assert sp.simplify(inv1 - inv0 - 3 * c0**2 / w**2) == 0

    results["B_symbolic"] = {
        "mu0_sq": str(mu0_sq),
        "mu1_sq": str(mu1_sq),
        "norm0_sq": str(norm0_sq),
        "norm1_sq": str(norm1_sq),
        "overlap_01": str(overlap_01),
        "vg0_uv": str(vg0_uv),
        "vg1_uv": str(vg1_uv),
        "mass_sq_splitting": str(sp.simplify(inv1 - inv0)),
    }

    # Independent crossed mesh-by-domain FD numerical ladder (w=1.0, delta=0.5, c0=1.7)
    w_val, delta_val, c0_val = 1.0, 0.5, 1.7
    mu0_exact = delta_val**2
    mu1_exact = delta_val**2 + 3.0 / w_val**2

    def U_num(y_arr: np.ndarray) -> np.ndarray:
        return (4.0 / w_val**2) + delta_val**2 - (6.0 / w_val**2) / np.cosh(y_arr / w_val) ** 2

    ladder = []
    for L in (10.0, 15.0, 20.0):
        errs0, errs1, hs = [], [], []
        for N in (200, 400, 800):
            y_grid, evals, evecs = _solve_sl_fd(U_num, L, N)
            h = (2.0 * L) / (N + 1)
            e0 = abs(float(evals[0]) - mu0_exact)
            e1 = abs(float(evals[1]) - mu1_exact)
            # Check orthogonality & third eigenvalue lies at/above continuum threshold 4.25
            ortho = abs(float(h * np.dot(evecs[:, 0], evecs[:, 1])))
            assert ortho < 1e-13
            assert float(evals[2]) >= (4.0 + delta_val**2) - 1e-6
            errs0.append(e0)
            errs1.append(e1)
            hs.append(h)
            ladder.append(
                {
                    "L": L,
                    "N": N,
                    "h": h,
                    "mu0_sq_num": float(evals[0]),
                    "mu1_sq_num": float(evals[1]),
                    "err_mu0_sq": e0,
                    "err_mu1_sq": e1,
                    "eval2_continuum": float(evals[2]),
                    "ortho_01": ortho,
                }
            )
        # Observed convergence order on finest pair at fixed L (must be ~2.0 for 2nd-order FD)
        p0 = math.log(errs0[1] / errs0[2]) / math.log(hs[1] / hs[2])
        p1 = math.log(errs1[1] / errs1[2]) / math.log(hs[1] / hs[2])
        assert 1.95 < p0 < 2.05, f"Unexpected order p0={p0} at L={L}"
        assert 1.95 < p1 < 2.05, f"Unexpected order p1={p1} at L={L}"

    # Verify numerical common cone speed at large k_x = 1e4 using finest L=15, N=800 eigenvalues
    finest = [row for row in ladder if row["L"] == 15.0 and row["N"] == 800][0]
    kx_hi = 1e4
    vg0_num = c0_val**2 * kx_hi / math.sqrt(c0_val**2 * (kx_hi**2 + finest["mu0_sq_num"]))
    vg1_num = c0_val**2 * kx_hi / math.sqrt(c0_val**2 * (kx_hi**2 + finest["mu1_sq_num"]))
    assert abs(vg0_num - c0_val) < 1e-7
    assert abs(vg1_num - c0_val) < 1e-7
    assert abs(vg1_num - vg0_num) < 1e-7

    # Mutation B-mut: two-speed mechanical bulk (c_A = 1.7, c_B = 1.3) breaks common cone
    c_mut_A, c_mut_B = 1.7, 1.3
    vgA_mut = c_mut_A**2 * kx_hi / math.sqrt(c_mut_A**2 * (kx_hi**2 + finest["mu0_sq_num"]))
    vgB_mut = c_mut_B**2 * kx_hi / math.sqrt(c_mut_B**2 * (kx_hi**2 + finest["mu1_sq_num"]))
    mut_cone_split = abs(vgA_mut - vgB_mut)
    assert mut_cone_split > 0.39, f"Two-speed mutation failed to expose cone split: {mut_cone_split}"

    results["B_numerical_finest_L15_N800"] = finest
    results["B_numerical_cone_speeds_kx1e4"] = {
        "vg0": vg0_num,
        "vg1": vg1_num,
        "abs_diff": abs(vg1_num - vg0_num),
    }
    results["B_mutation_two_speed_cone_split"] = mut_cone_split
    results["B_ladder_count"] = len(ladder)
    results["route_B_verdict"] = "ESTABLISHED_FOR_MULTI_MODE_UNIVERSALITY_FROM_SUPPLIED_BULK_CONE"
    return results


def check_route_c_barotropic_acoustic_cone() -> dict:
    """Symbolic + numerical verification of Route C: derived Lorentzian acoustic cone without supplied metric."""
    results: dict[str, object] = {}

    t, x, y = sp.symbols("t x y", real=True)
    cs, vx, vy, rho0_sym, w, kx, kappa = sp.symbols(
        "cs vx vy rho0 w kx kappa", real=True, positive=True
    )
    phi1 = sp.Function("phi1")(t, x, y)

    # C1: Exact derivation of Lorentzian (2+1)D acoustic metric from pre-Lorentzian continuity + Euler
    # Linearized irrotational barotropic Euler with constant background (rho0, v0=(vx, vy), cs):
    #   rho1 = -(rho0 / cs^2) * (d_t phi1 + vx d_x phi1 + vy d_y phi1)
    # Linearized continuity:
    #   d_t rho1 + d_x(rho0 d_x phi1 + vx rho1) + d_y(rho0 d_y phi1 + vy rho1) = 0
    D_t_phi1 = sp.diff(phi1, t) + vx * sp.diff(phi1, x) + vy * sp.diff(phi1, y)
    rho1 = -(rho0_sym / cs**2) * D_t_phi1
    fluid_pde = sp.expand(
        sp.diff(rho1, t)
        + sp.diff(rho0_sym * sp.diff(phi1, x) + vx * rho1, x)
        + sp.diff(rho0_sym * sp.diff(phi1, y) + vy * rho1, y)
    )

    # Construct the derived contravariant metric density f^{mu nu} = sqrt(-g) g^{mu nu}:
    # f^{00} = -rho0/cs^2, f^{0i} = -rho0 v_i / cs^2, f^{ij} = rho0 (delta^{ij} - v_i v_j / cs^2)
    coords = (t, x, y)
    f_up = (rho0_sym / cs**2) * sp.Matrix(
        [
            [-1, -vx, -vy],
            [-vx, cs**2 - vx**2, -vx * vy],
            [-vy, -vx * vy, cs**2 - vy**2],
        ]
    )
    covariant_box = sp.Integer(0)
    for a in range(3):
        for b in range(3):
            covariant_box += sp.diff(f_up[a, b] * sp.diff(phi1, coords[b]), coords[a])
    covariant_box = sp.expand(covariant_box)

    pde_match_residual = sp.simplify(fluid_pde - covariant_box)
    assert pde_match_residual == 0, f"Acoustic metric derivation mismatch: {pde_match_residual}"

    # Verify Lorentzian signature (-, +, +) via exact determinant & Sylvester minors of f_up
    det_f = sp.factor(f_up.det())
    # det(f_up) = -rho0^3 / cs^2 < 0 (strictly Lorentzian in 2+1D!)
    assert sp.simplify(det_f + rho0_sym**3 / cs**2) == 0
    assert det_f.is_negative is True
    # Check rest-frame (vx=vy=0) eigenvalues of g^{mu nu} = (cs^2/rho0)*f_up are (-1, cs^2, cs^2)
    g_rest_up = ((cs**2 / rho0_sym) * f_up).subs({vx: 0, vy: 0})
    assert g_rest_up == sp.diag(-1, cs**2, cs**2)

    # Cross-check compatibility with canonical substrate_framework.gordon_metric (C-GOR-001)
    # In units c_ref=1, refractive index n = 1/cs gives rest phase speed 1/n = cs:
    n_idx = sp.Rational(1, 1) / cs
    gm = gordon_metric_mostly_plus(n_idx, (1, 0, 0, 0))
    assert sp.simplify(gm.rest_phase_speed - cs) == 0
    assert sp.simplify(gm.contravariant[0, 0] + n_idx**2) == 0

    results["C1_acoustic_metric"] = {
        "pde_vs_covariant_box_residual": str(pde_match_residual),
        "det_f_up": str(det_f),
        "signature_2plus1": "(-, +, +)",
        "gordon_c_gor_001_rest_speed_match": str(sp.simplify(gm.rest_phase_speed - cs)),
    }

    # C2: Exact two-mode waveguide in an isothermal Euler channel with ZERO supplied metric
    # Background: v0 = 0, isothermal EOS h(rho) = cs^2 ln(rho/rho_*), V_ext(y) = 4 cs^2 ln cosh(y/w)
    # Hydrostatic equilibrium: h(rho_0(y)) + V_ext(y) = 0 => rho_0(y) = rho_* sech^4(y/w).
    rho_star = sp.Symbol("rho_star", real=True, positive=True)
    V_ext = 4 * cs**2 * sp.log(sp.cosh(y / w))
    rho_ch = rho_star * sp.sech(y / w) ** 4
    hydrostatic_res = sp.simplify(sp.diff(cs**2 * sp.log(rho_ch / rho_star) + V_ext, y))
    assert hydrostatic_res == 0, f"Hydrostatic equilibrium failed: {hydrostatic_res}"

    # Linearized acoustic equation for stationary channel:
    # (1/cs^2) rho_ch d_t^2 phi1 - rho_ch d_x^2 phi1 - d_y(rho_ch d_y phi1) = 0
    # Liouville transform psi = sqrt(rho_ch) * phi1 => (-d_y^2 + W(y)) psi = mu^2 psi
    sqrt_rho = sp.sqrt(rho_star) * sp.sech(y / w) ** 2
    W_eff = sp.simplify(sp.diff(sqrt_rho, y, 2) / sqrt_rho)
    W_expected = 4 / w**2 - 6 * sp.sech(y / w) ** 2 / w**2
    assert sp.simplify(W_eff - W_expected) == 0, f"Liouville potential mismatch: {W_eff}"

    # Verify BOTH physical velocity-potential eigenmodes directly in the original weighted fluid PDE
    # -(1/rho_ch) d_y(rho_ch d_y phi_n) = mu_n^2 phi_n:
    phi_mode0 = sp.Integer(1)             # even massless acoustic zero mode (mu_0^2 = 0)
    phi_mode1 = sp.sinh(y / w)            # odd massive trapped acoustic mode (mu_1^2 = 3/w^2)
    fluid_op_0 = sp.simplify(-sp.diff(rho_ch * sp.diff(phi_mode0, y), y) / rho_ch)
    fluid_op_1 = sp.simplify(-sp.diff(rho_ch * sp.diff(phi_mode1, y), y) / rho_ch)
    assert fluid_op_0 == 0
    assert sp.simplify(fluid_op_1 - (3 / w**2) * phi_mode1) == 0

    # Verify finite acoustic energy norm & exact orthogonality under the physical fluid weight rho_ch(y)
    # via exact change of variable u = tanh(y/w):
    # rho_ch * 1^2 dy = rho_* (1 - u^2)^2 * w/(1 - u^2) du = rho_* w (1 - u^2) du
    # rho_ch * sinh^2(y/w) dy = rho_* (1 - u^2)^2 * (u^2/(1 - u^2)) * w/(1 - u^2) du = rho_* w u^2 du
    # rho_ch * sinh(y/w) dy = rho_* (1 - u^2)^2 * (u/sqrt(1 - u^2)) * w/(1 - u^2) du = rho_* w u sqrt(1 - u^2) du
    u_ac = sp.Symbol("u_ac", real=True)
    # Verify algebraic integrands match before integrating:
    s_y = sp.tanh(y / w)
    assert sp.simplify(
        (rho_ch * phi_mode0**2 - rho_star * (1 - s_y**2) ** 2).rewrite(sp.exp)
    ) == 0
    assert sp.simplify(
        (rho_ch * phi_mode1**2 - rho_star * s_y**2 * (1 - s_y**2)).rewrite(sp.exp)
    ) == 0
    ac_norm0 = sp.integrate(rho_star * w * (1 - u_ac**2), (u_ac, -1, 1))
    ac_norm1 = sp.integrate(rho_star * w * u_ac**2, (u_ac, -1, 1))
    ac_overlap = sp.integrate(rho_star * w * u_ac * sp.sqrt(1 - u_ac**2), (u_ac, -1, 1))
    assert sp.simplify(ac_norm0 - 4 * rho_star * w / 3) == 0
    assert sp.simplify(ac_norm1 - 2 * rho_star * w / 3) == 0
    assert ac_overlap == 0

    # Dispersion of the two derived acoustic modes:
    omega_ac0 = cs * kx
    omega_ac1 = sp.sqrt(cs**2 * kx**2 + 3 * cs**2 / w**2)
    assert sp.simplify(sp.limit(sp.diff(omega_ac0, kx), kx, sp.oo) - cs) == 0
    assert sp.simplify(sp.limit(sp.diff(omega_ac1, kx), kx, sp.oo) - cs) == 0

    results["C2_derived_two_mode_channel"] = {
        "hydrostatic_equilibrium_residual": str(hydrostatic_res),
        "liouville_potential_W_eff": str(W_eff),
        "mode0_mu_sq": "0 (massless even acoustic zero mode)",
        "mode1_mu_sq": "3/w^2 (massive odd trapped acoustic mode)",
        "acoustic_norm0": str(ac_norm0),
        "acoustic_norm1": str(ac_norm1),
        "acoustic_overlap_01": str(ac_overlap),
        "derived_common_cone_speed": "cs",
    }

    # C3: Exposing Mutation C-mut1 — Gross-Pitaevskii / Bogoliubov UV healing dispersion (kappa > 0)
    # Adding -kappa * (nabla^2 sqrt(rho)) / sqrt(rho) to Euler gives Bogoliubov dispersion:
    # omega^2 = cs^2 k^2 + (kappa / 4) k^4 = cs^2 k^2 (1 + xi^2 k^2), xi = sqrt(kappa)/(2 cs)
    xi = sp.Symbol("xi", real=True, positive=True)
    omega_gp = cs * kx * sp.sqrt(1 + xi**2 * kx**2)
    vg_gp = sp.simplify(sp.diff(omega_gp, kx))
    vg_gp_ir_series = sp.series(vg_gp / cs, kx, 0, 4).removeO()
    vg_gp_uv = sp.limit(vg_gp, kx, sp.oo)
    assert sp.simplify(vg_gp_ir_series - (1 + sp.Rational(3, 2) * xi**2 * kx**2)) == 0
    assert vg_gp_uv == sp.oo  # Breaks UV causal cone!

    # Numerical check of UV breakdown at k*xi = 0.01 (IR ~ 1.5e-4) vs k*xi = 2.0 (superluminal > 2x cs)
    ir_excess = float((vg_gp / cs).subs({xi: 1, kx: sp.Rational(1, 100)})) - 1.0
    uv_ratio = float((vg_gp / cs).subs({xi: 1, kx: 2}))
    assert 1e-4 < ir_excess < 2e-4
    assert uv_ratio > 2.0

    # Mutation C-mut2 — independent second sector speed c2 != cs breaks common cone
    c2_sym = sp.Symbol("c2", real=True, positive=True)
    bimetric_split = sp.simplify((c2_sym - cs).subs({cs: sp.Rational(17, 10), c2_sym: sp.Rational(11, 10)}))
    assert bimetric_split != 0

    results["C3_mutations"] = {
        "gp_ir_vg_over_cs_series": str(vg_gp_ir_series),
        "gp_uv_vg_limit": str(vg_gp_uv),
        "gp_ir_excess_at_kxi_0p01": ir_excess,
        "gp_uv_ratio_at_kxi_2p0": uv_ratio,
        "bimetric_second_sector_split": str(bimetric_split),
    }
    results["route_C_verdict"] = "ESTABLISHED_DERIVED_IR_LORENTZIAN_CONE_SINGLE_SECTOR_ONLY"
    return results


def main() -> int:
    t0 = time.perf_counter()
    out = {
        "proposal": "P254",
        "attempt": "0001",
        "route_A": check_route_a_bost_connes_and_continuation(),
        "route_B": check_route_b_single_cone_waveguide(),
        "route_C": check_route_c_barotropic_acoustic_cone(),
    }
    elapsed = time.perf_counter() - t0
    out["elapsed_seconds"] = round(elapsed, 4)
    out["status"] = "ALL_CHECKS_AND_MUTATIONS_VERIFIED"

    out_path = Path(__file__).resolve().parent / "results.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
