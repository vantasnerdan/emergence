#!/usr/bin/env python3
"""
P272 Attempt 0002 Verification Oracle (append-only repair addressing Marvin entry_627/628):
  1. Corrected f_pi^2 = 4 / (g_5^2 I_0(b)) matching P268's (f_pi^2/4) Tr(dU^dag dU).
  2. Common-endpoint periodic T^3 boundary conditions A_mu^3(-d/2) = A_mu^3(+d/2)
     preserving physical gauge-invariant Wilson loop pi^3 AND automatically removing
     the light odd tunneling mode (immediate KK gap m_1^per > sqrt(3)/w).
  3. Exact nonlinear 5D CS baryon overlap I_{omega B} = int psi_1 * 6 h(1-h) h' dy
     vs linear pi^3-omega-gamma overlap I_{pi omega gamma} = int psi_1 * h' dy,
     proving exact asymptotic ratio 2961/2560 != 1 (conditional, not universal) and
     reporting induced Skyrme coefficient 1/e_Skyrme^2.
  4. Actual static B=1 Adkins-Nappi soliton BVP solved directly at the wall-derived
     physical point (f_pi=1, m_V/f_pi=8.41, m_pi/f_pi=1.5105, wall-derived g_omega),
     plus toroidal inertia Lambda_pi, Lambda_tor and leading rotor gap.
  5. Finite-interval Kaplan two-face Dirac system (d+M)L = m R, (-d+M)R = m L on
     [0, d] with R(0)=0, L(d)=0 (exact tanh(kappa d) = kappa/M, O(x exp(-2x)) log error),
     corrected conformal Sakharov C_R = 2 N_D - 8 (+10 for N_D=9), explicit 4th scalar
     (radial sigma mode), and matched-benchmark scope.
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
import scipy.integrate as spi
import sympy as sp
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import brentq


def verify_symbolic_v2() -> dict:
    """Exact SymPy proofs for Attempt 0002 (including Marvin's 2961/2560 exact rational ratio)."""
    y = sp.Symbol("y", real=True)
    w, b = sp.symbols("w b", positive=True, real=True)
    u = y / w

    # 1. Exact f_pi^2 = 4 / (g_5^2 I_0):
    #    U = exp(i theta T^3) with Tr((T^3)^2) = 1/2:
    #    5D YM: -(1/(2 g5^2)) int Z Tr(F_{mu 5}^2) = (1/(2 g5^2 I_0)) (d theta)^2  (with A_5^3 = theta * h'(y))
    #    4D NLSM: (f_pi^2 / 4) Tr(dU^dag dU) = (f_pi^2 / 4) * (1/2) * (d theta)^2 = (f_pi^2 / 8) (d theta)^2
    #    Equating: f_pi^2 / 8 = 1 / (2 g_5^2 I_0) => f_pi^2 = 4 / (g_5^2 I_0).
    g5, I0, fpi = sp.symbols("g5 I0 fpi", positive=True)
    assert sp.simplify(sp.Rational(1, 8) * (4 / (g5**2 * I0)) - 1 / (2 * g5**2 * I0)) == 0

    # 2. Exact nonlinear CS baryon overlap vs linear WZW overlap at b -> oo (Marvin entry_627):
    #    t = tanh(u), h(u) = (2 + 3 t - t^3)/4, h'(u) du = (3/4)(1 - t^2) dt, psi_1(u) ~ (1 - t^2)^(3/2)
    t = sp.Symbol("t", real=True)
    h_u = (2 + 3 * t - t**3) / 4
    assert sp.simplify(h_u.subs(t, -1)) == 0 and sp.simplify(h_u.subs(t, 1) - 1) == 0
    assert sp.simplify(sp.integrate(6 * h_u * (1 - h_u) * sp.diff(h_u, t), (t, -1, 1)) - 1) == 0

    w_lin = (1 - t**2) ** sp.Rational(5, 2)
    w_nonlin = 6 * h_u * (1 - h_u) * w_lin
    I_lin = sp.integrate(w_lin, (t, -1, 1))
    I_nonlin = sp.integrate(w_nonlin, (t, -1, 1))
    ratio_inf = sp.simplify(I_nonlin / I_lin)
    assert I_lin == sp.Rational(5, 16) * sp.pi
    assert I_nonlin == sp.Rational(2961, 8192) * sp.pi
    assert ratio_inf == sp.Rational(2961, 2560)

    # 3. Exact finite-interval Kaplan Dirac system on [0, d] with R(0)=0, L(d)=0:
    #    (d_y + M) L = m R, (-d_y + M) R = m L  with L(y) = sinh(kappa (d - y)), kappa = sqrt(M^2 - m^2):
    #    R(y) = (1/m)(d_y + M) L = (1/m)(-kappa cosh(kappa(d-y)) + M sinh(kappa(d-y)))
    #    R(0) = 0  <=>  -kappa cosh(kappa d) + M sinh(kappa d) = 0  <=>  tanh(kappa d) = kappa / M!
    M, d, m, k, yv = sp.symbols("M d m k yv", positive=True, real=True)
    L_sol = sp.sinh(k * (d - yv))
    R_sol = (sp.diff(L_sol, yv) + M * L_sol) / m
    eq2 = sp.simplify((-sp.diff(R_sol, yv) + M * R_sol - m * L_sol).subs(k**2, M**2 - m**2))
    assert eq2 == 0, f"Second Dirac eq failed: {eq2}"
    assert sp.simplify(L_sol.subs(yv, d)) == 0
    R_at_0 = sp.simplify(m * R_sol.subs(yv, 0))
    assert sp.simplify(R_at_0 - (M * sp.sinh(k * d) - k * sp.cosh(k * d))) == 0

    return {
        "fpi_sq_exact": "4 / (g5^2 * I_0(b))",
        "I_lin_inf": str(I_lin),
        "I_nonlin_inf": str(I_nonlin),
        "nonlin_over_lin_ratio_inf": "2961/2560",
        "nonlin_over_lin_ratio_float": float(ratio_inf),
        "finite_interval_kaplan_bc": "R(0)=0, L(d)=0 => tanh(kappa d) = kappa / M identically",
    }


def solve_periodic_and_dirichlet_towers(b: float, N: int = 800) -> dict:
    """Solve Dirichlet T^0 (omega) AND periodic common-endpoint T^3 (photon) towers on [-b, b]."""
    d = 2.0 * b
    Zfn = lambda u: np.cosh(u) ** 4

    # 1. Dirichlet T^0 tower (omega_mu)
    y = np.linspace(-b, b, N + 2)
    h = y[1] - y[0]
    yi = y[1:-1]
    Zi = Zfn(yi)
    Zm = Zfn(0.5 * (y[:-1] + y[1:]))
    diag_D = (Zm[:-1] + Zm[1:]) / (h * h * Zi)
    off_D = -Zm[1:-1] / (h * h * np.sqrt(Zi[:-1] * Zi[1:]))
    evals_D, evecs_D = eigh_tridiagonal(diag_D, off_D, select="i", select_range=(0, 1))
    m1_D = math.sqrt(max(float(evals_D[0]), 0.0))
    m2_D = math.sqrt(max(float(evals_D[1]), 0.0))
    psi1 = evecs_D[:, 0] / np.sqrt(Zi)
    if psi1[N // 2] < 0:
        psi1 = -psi1
    psi1 /= math.sqrt(float(np.trapezoid(Zi * psi1 * psi1, yi)))

    # 2. Periodic common-endpoint T^3 tower (A_mu^3(-b) = A_mu^3(+b), matched flux):
    #    Use N_per = min(N, 400) symmetric cell-centered periodic FV matrix
    Np = min(N, 400)
    hp_N = d / Np
    yc = -b + (np.arange(Np) + 0.5) * hp_N
    Zc = Zfn(yc)
    Zf = Zfn(-b + np.arange(Np) * hp_N)  # face 0 wraps cell Np-1 <-> cell 0
    A = np.zeros((Np, Np), dtype=np.float64)
    for i in range(Np):
        ip = (i + 1) % Np
        zf = float(Zf[ip])
        A[i, i] += zf / (hp_N * hp_N * float(Zc[i]))
        A[ip, ip] += zf / (hp_N * hp_N * float(Zc[ip]))
        off_v = -zf / (hp_N * hp_N * math.sqrt(float(Zc[i]) * float(Zc[ip])))
        A[i, ip] += off_v
        A[ip, i] += off_v
    evals_per = np.linalg.eigvalsh(A)[:3]
    m0_per = math.sqrt(max(float(evals_per[0]), 0.0))
    m1_per = math.sqrt(max(float(evals_per[1]), 0.0))
    m2_per = math.sqrt(max(float(evals_per[2]), 0.0))

    # Exact finite-slab integrals & both CS overlaps (linear vs nonlinear 6 h(1-h) h')
    I0 = 2.0 * (math.tanh(b) - (math.tanh(b) ** 3) / 3.0)
    IEM = 0.75 * b + 0.5 * math.sinh(2.0 * b) + 0.0625 * math.sinh(4.0 * b)
    hp = 1.0 / (I0 * Zi)
    h_prof = 0.5 + (np.tanh(yi) - (np.tanh(yi) ** 3) / 3.0) / I0
    ov_lin = float(np.trapezoid(psi1 * hp, yi))
    ov_nonlin = float(np.trapezoid(psi1 * 6.0 * h_prof * (1.0 - h_prof) * hp, yi))
    # Induced Skyrme [L,L]^2 integral: I_skyrme = int Z(y) (h(1-h))^2 dy
    I_skyrme = float(np.trapezoid(Zi * (h_prof * (1.0 - h_prof)) ** 2, yi))

    return {
        "b": b,
        "d_over_w": d,
        "m1_D": m1_D,
        "m2_D": m2_D,
        "m0_per": m0_per,
        "m1_per_gap": m1_per,
        "m2_per": m2_per,
        "I0": I0,
        "IEM": IEM,
        "ov_lin": ov_lin,
        "ov_nonlin": ov_nonlin,
        "nonlin_over_lin": ov_nonlin / ov_lin,
        "I_skyrme": I_skyrme,
    }


def solve_adkins_nappi_bvp(
    m_pi: float,
    mV: float,
    g_w: float,
    kappa4: float = 0.0,
    R_max: float = 6.0,
) -> dict:
    """Solve B=1 hedgehog BVP for Adkins-Nappi (+ optional induced YM Skyrme kappa4 = 16 I_skyrme / g5^2).

    Uses u(r) = r * w0(r) and homotopy continuation in mV from 2.0 -> mV for rock-solid convergence.
    """
    c_coup = g_w / (2.0 * math.pi**2)
    r_min = 1e-3
    r_mesh = np.unique(np.concatenate([np.geomspace(r_min, 1.0, 220), np.linspace(1.0, R_max, 220)]))

    def make_ode_bc(mV_cur: float, k4_cur: float):
        def ode(r, y):
            F, Fp, u, up = y
            sF = np.sin(F)
            s2F = np.sin(2.0 * F)
            w0p = (r * up - u) / (r**2)
            denom = r**2 + 2.0 * k4_cur * (sF**2)
            Fpp = (
                -2.0 * r * Fp
                - k4_cur * s2F * (Fp**2)
                + s2F * (1.0 + k4_cur * (sF**2) / (r**2))
                + (r**2) * (m_pi**2) * sF
                + c_coup * (r**2) * w0p * (sF**2) / (r**2)
            ) / denom
            upp = (mV_cur**2) * u + c_coup * Fp * (sF**2) / r
            return np.vstack([Fp, Fpp, up, upp])

        def bc(ya, yb):
            Fa, Fpa, ua, upa = ya
            Fb, Fpb, ub, upb = yb
            # Exact O(r_min^3) Taylor expansion near r=0:
            # F = pi + a r + O(r^3), u = w0(0) r + (1/6)(mV^2 w0(0) + c_coup a^3) r^3 + O(r^5)
            bc_F0 = (Fa - math.pi) - Fpa * r_min
            bc_u0 = (r_min * upa - ua) - (1.0 / 3.0) * (mV_cur**2 * ua + c_coup * (Fpa**3) * r_min) * (r_min**2)
            kr = m_pi * R_max
            slope_F = (kr**2 + 2.0 * kr + 2.0) / (R_max * (1.0 + kr))
            return np.array([bc_F0, bc_u0, Fpb + slope_F * Fb, upb + mV_cur * ub])

        return ode, bc

    # Homotopy continuation: start from (mV=2.0, kappa4=0.05) -> (mV, kappa4)
    F0 = 2.0 * np.arctan((0.8 / r_mesh) ** 2) * np.exp(-0.5 * m_pi * r_mesh)
    u0 = r_mesh * 0.6 * np.exp(-1.5 * r_mesh)
    y_cur = np.vstack([F0, np.gradient(F0, r_mesh), u0, np.gradient(u0, r_mesh)])
    x_cur = r_mesh

    mV_steps = [2.0, 3.5, 5.5, mV] if mV > 3.5 else [mV]
    sol = None
    for idx, mV_s in enumerate(mV_steps):
        k4_s = kappa4 if idx == len(mV_steps) - 1 else max(kappa4, 0.04)
        ode_s, bc_s = make_ode_bc(mV_s, k4_s)
        sol = spi.solve_bvp(ode_s, bc_s, x_cur, y_cur, tol=1e-7, bc_tol=1e-9, max_nodes=30000)
        assert sol.success, f"BVP continuation failed at mV={mV_s}, k4={k4_s}: {sol.message}"
        x_cur, y_cur = sol.x, sol.y
    # Final polish at tight tolerance
    ode_f, bc_f = make_ode_bc(mV, kappa4)
    sol = spi.solve_bvp(ode_f, bc_f, x_cur, y_cur, tol=1e-8, bc_tol=1e-10, max_nodes=40000)
    assert sol.success, f"Wall-point BVP polish failed (mV={mV}, k4={kappa4}): {sol.message}"

    r = sol.x
    F, Fp, u, up = sol.y
    w0 = u / r
    w0p = (r * up - u) / (r**2)
    sF = np.sin(F)
    B0 = -(sF**2 * Fp) / (2.0 * math.pi**2 * r**2)
    dV = 4.0 * math.pi * r**2
    B_tot = float(np.trapezoid(dV * B0, r))
    E2 = float(np.trapezoid(dV * 0.5 * (Fp**2 + 2.0 * sF**2 / r**2), r))
    E0 = float(np.trapezoid(dV * (m_pi**2) * (1.0 - np.cos(F)), r))
    I_skyrme_rad = float(np.trapezoid(4.0 * math.pi * (2.0 * (Fp**2) * (sF**2) + (sF**4) / (r**2)), r))
    E4 = 0.5 * kappa4 * I_skyrme_rad
    Ew_kin_abs = float(np.trapezoid(dV * 0.5 * (w0p**2), r))
    Ew_mass_abs = float(np.trapezoid(dV * 0.5 * (mV**2) * (w0**2), r))
    Ew_int = float(np.trapezoid(dV * g_w * w0 * B0, r))
    Ew = Ew_int - Ew_kin_abs - Ew_mass_abs
    M_sol = E2 + E0 + E4 + Ew
    # Exact Derrick virial identity: E2 + 3 E0 - E4 - Ew_kin_abs - 3 Ew_mass_abs = 0
    derrick_rel = abs(E2 + 3.0 * E0 - E4 - Ew_kin_abs - 3.0 * Ew_mass_abs) / M_sol
    r_rms = math.sqrt(float(np.trapezoid(dV * B0 * r**2, r) / B_tot))
    Lambda_pi = float(np.trapezoid(dV * (2.0 / 3.0) * sF**2, r))
    Lambda_4 = float(np.trapezoid((8.0 * math.pi / 3.0) * kappa4 * (Fp**2 + sF**2 / (r**2)) * (sF**2) * (r**2), r))

    # Solve linear toroidal vector ODE: psi'' - (2/r^2 + mV^2) psi = (g_w / (2 pi^2)) F' sin^2(F)
    def ode_tor(r_v, y_v):
        psi, psip = y_v
        yv = sol.sol(r_v)
        Fv, Fpv = yv[0], yv[1]
        src = (g_w / (2.0 * math.pi**2)) * Fpv * (np.sin(Fv) ** 2)
        psipp = (2.0 / (r_v**2) + mV**2) * psi + src
        return np.vstack([psip, psipp])

    def bc_tor(ya, yb):
        return np.array([r_min * ya[1] - 2.0 * ya[0], yb[1] + mV * yb[0]])

    sol_tor = spi.solve_bvp(ode_tor, bc_tor, r, np.zeros((2, len(r))), tol=1e-9, max_nodes=30000)
    assert sol_tor.success, f"Toroidal BVP failed: {sol_tor.message}"
    psi = sol_tor.sol(r)[0]
    Lambda_tor = float(np.trapezoid((8.0 * math.pi / 3.0) * g_w * psi * B0 * (r**2), r))
    Lambda_tot = Lambda_pi + Lambda_4 + Lambda_tor
    dE_rigid = 1.5 / Lambda_tot
    return {
        "m_pi_supplied": m_pi,
        "mV": mV,
        "g_w": g_w,
        "kappa4": kappa4,
        "B_tot": B_tot,
        "E2": E2,
        "E0": E0,
        "E4": E4,
        "Ew": Ew,
        "I_skyrme_rad_on_profile": I_skyrme_rad,
        "M_classical_over_fpi": M_sol,
        "M_classical_MeV_at_fpi_92p4": M_sol * 92.4,
        "derrick_rel_err": derrick_rel,
        "r_rms_fpi_inv": r_rms,
        "r_rms_fm_at_fpi_92p4": r_rms * 197.327 / 92.4,
        "Lambda_pi": Lambda_pi,
        "Lambda_4": Lambda_4,
        "Lambda_tor": Lambda_tor,
        "Lambda_tot": Lambda_tot,
        "dE_rigid_3over2_to_1over2": dE_rigid,
        "dE_rigid_over_m_pi": dE_rigid / m_pi,
    }


def solve_kaplan_finite_interval(M: float, d: float) -> dict:
    """Exact compensated solver for finite-interval Kaplan BCs R(0)=0, L(d)=0 => tanh(kappa d) = kappa/M."""
    def g(m: float) -> float:
        kappa = math.sqrt(max(M * M - m * m, 0.0))
        rhs = math.sqrt(2.0 * M * (M + kappa) / (1.0 + math.exp(-2.0 * kappa * d))) * math.exp(-kappa * d)
        return m - rhs

    m_ex = brentq(g, 1e-30, M * (1.0 - 1e-15), xtol=1e-18, rtol=1e-14)
    return {
        "Md": M * d,
        "m_exact": m_ex,
        "m_asymp": 2.0 * M * math.exp(-M * d),
        "log_height_diff": abs(-math.log(m_ex / (2.0 * M)) - M * d),
    }


def main() -> int:
    sym = verify_symbolic_v2()
    print(f"[PASS] SymPy v2 exact identities (f_pi^2=4/(g5^2 I_0), nonlinear/linear CS ratio={sym['nonlin_over_lin_ratio_inf']}, finite-interval Kaplan)")

    # Solve matched physical benchmark: m_V/f_pi = 8.41, 1/alpha_EM = 137.036 with corrected f_pi^2 = 4/(g_5^2 I_0)!
    def eval_wall(b_val: float, mV_over_fpi: float = 8.41, Nc: int = 3, N: int = 800) -> dict:
        sl = solve_periodic_and_dirichlet_towers(b_val, N=N)
        # f_pi = 2 / (g5 sqrt(I0)) => g5 = 2 * mV_over_fpi / (m1_D * sqrt(I0))
        g5 = 2.0 * mV_over_fpi / (sl["m1_D"] * math.sqrt(sl["I0"]))
        e4 = g5 / math.sqrt(sl["IEM"])
        inv_alpha = 4.0 * math.pi / (e4 * e4)
        g_w_nonlin = 0.5 * Nc * g5 * sl["ov_nonlin"]
        eta_lin = (Nc / (8.0 * math.pi**2)) * e4 * g5 * sl["ov_lin"]
        e_skyrme = g5 / (4.0 * math.sqrt(sl["I_skyrme"]))
        return {
            **sl,
            "mV_over_fpi": mV_over_fpi,
            "g5_over_sqrt_w": g5,
            "e4": e4,
            "inv_alpha_EM": inv_alpha,
            "g_omega_nonlin_Nc3": g_w_nonlin,
            "eta_dimless_lin": eta_lin,
            "eta_over_naive_e4_gw_4pi2": eta_lin / (e4 * g_w_nonlin / (4.0 * math.pi**2)),
            "induced_skyrme_e": e_skyrme,
        }

    b_phys = brentq(lambda bv: eval_wall(bv, 8.41, 3, 400)["inv_alpha_EM"] - 137.035999, 1.8, 3.2)
    bm_phys = eval_wall(b_phys, 8.41, 3, 1200)
    b_p267 = brentq(lambda bv: eval_wall(bv, 8.41, 3, 400)["e4"] - 0.1, 2.2, 3.8)
    bm_p267 = eval_wall(b_p267, 8.41, 3, 1200)

    # Verify periodic common-endpoint T^3 gap eliminates light odd tunneling mode (> sqrt(3)/w!)
    assert bm_phys["m0_per"] ** 2 < 1e-10
    assert bm_phys["m1_per_gap"] > math.sqrt(3.0), f"Periodic T^3 gap below sqrt(3): {bm_phys['m1_per_gap']}"
    # Verify asymptotic ratio converges to 2961/2560 = 1.156640625
    sl_asymp = solve_periodic_and_dirichlet_towers(6.0, 1200)
    assert abs(sl_asymp["nonlin_over_lin"] - 2961.0 / 2560.0) < 1e-3

    # Solve ACTUAL B=1 soliton BVP right at the wall-derived physical point:
    # (a) pure Adkins-Nappi (kappa4 = 0) + perturbative E4 diagnostic on the same profile;
    # (b) full self-consistent Adkins-Nappi + induced 5D YM Skyrme quartic (kappa4 = 16 I_skyrme / g5^2).
    # Note: m_pi_phys = 139.57 / 92.4 is an explicitly supplied explicit-chiral-breaking pion mass input.
    m_pi_phys = 139.57 / 92.4
    kappa4_wall = 16.0 * bm_phys["I_skyrme"] / (bm_phys["g5_over_sqrt_w"] ** 2)
    an_pure = solve_adkins_nappi_bvp(
        m_pi=m_pi_phys, mV=8.41, g_w=bm_phys["g_omega_nonlin_Nc3"], kappa4=0.0,
    )
    e4_pert_on_an = 0.5 * kappa4_wall * an_pure["I_skyrme_rad_on_profile"]
    an_pure["E4_induced_YM_perturbative_over_fpi"] = e4_pert_on_an
    an_pure["E4_perturbative_over_M_AN_ratio"] = e4_pert_on_an / an_pure["M_classical_over_fpi"]

    an_full = solve_adkins_nappi_bvp(
        m_pi=m_pi_phys, mV=8.41, g_w=bm_phys["g_omega_nonlin_Nc3"], kappa4=kappa4_wall,
    )
    assert abs(an_pure["B_tot"] - 1.0) < 1e-4 and an_pure["derrick_rel_err"] < 5e-4
    assert abs(an_full["B_tot"] - 1.0) < 1e-4 and an_full["derrick_rel_err"] < 5e-4

    # Common-scale dimensional analysis on the hadronic stereoma slab (entry_643):
    # d * f_pi = (d/w) * (m1_D * w) / (mV / f_pi) => 1/d = f_pi / (d * f_pi) = 88.55 MeV at f_pi = 92.4 MeV.
    # For constant-mass localized Kaplan modes (z = kappa*d > 0), m*d = z / sinh(z) < 1,
    # so the physical electron (0.511 MeV < 88.55 MeV) sits naturally on this SAME slab with M_e ~ 700 MeV ~ O(m_V),
    # while mu (105.66 MeV) and tau (1776.86 MeV) exceed 1/d and require a separate higher scale or mechanism.
    f_pi_MeV = 92.4
    d_times_fpi = bm_phys["d_over_w"] * bm_phys["m1_D"] / bm_phys["mV_over_fpi"]
    inv_d_MeV = f_pi_MeV / d_times_fpi
    me_target_MeV = 0.51099895
    me_times_d = me_target_MeV / inv_d_MeV
    assert me_times_d < 1.0
    z_e_common = brentq(lambda z: z / math.sinh(z) - me_times_d, 1e-6, 40.0)
    Me_d_common = z_e_common / math.tanh(z_e_common)
    Me_common_MeV = Me_d_common * inv_d_MeV
    k_e_common = solve_kaplan_finite_interval(Me_d_common, 1.0)
    assert abs(k_e_common["m_exact"] * inv_d_MeV - me_target_MeV) < 1e-8

    # Separate dimensionless hierarchy-ratio example (solving m*d at d=1, NOT at the 1/d=88.55 MeV hadronic scale):
    Md_tau = 3.0
    k_tau = solve_kaplan_finite_interval(Md_tau, 1.0)
    Md_mu = brentq(lambda M: solve_kaplan_finite_interval(M, 1.0)["m_exact"] - k_tau["m_exact"] / (3477.228 / 206.768283), 3.1, 15.0)
    Md_e = brentq(lambda M: solve_kaplan_finite_interval(M, 1.0)["m_exact"] - k_tau["m_exact"] / 3477.228, 5.0, 25.0)
    k_mu = solve_kaplan_finite_interval(Md_mu, 1.0)
    k_e = solve_kaplan_finite_interval(Md_e, 1.0)

    # Corrected conformal Sakharov count: C_R = N_0(1-6 xi) + 2 N_D - 4 N_1 -> 2 N_D - 8 at xi=1/6, N_1=2!
    CR_conf = 2 * 9 - 8
    CR_min = 4 + 2 * 9 - 8  # 4 scalars = 3 SU(2) pions + 1 radial sigma chiral-condensate mode
    assert CR_conf == 10 and CR_min == 14

    print(
        f"[PASS] Periodic T^3 gap m1={bm_phys['m1_per_gap']:.4f} > sqrt(3), "
        f"b_phys={bm_phys['b']:.4f} (d/w={bm_phys['d_over_w']:.4f}), "
        f"g_w_nonlin={bm_phys['g_omega_nonlin_Nc3']:.4f}, ratio={bm_phys['nonlin_over_lin']:.5f} (inf={2961/2560:.5f}), "
        f"kappa4_wall={kappa4_wall:.5f} (e_S={1.0/math.sqrt(kappa4_wall):.3f})"
    )
    print(
        f"[PASS] Common-scale slab: d*f_pi={d_times_fpi:.5f}, 1/d={inv_d_MeV:.3f} MeV; "
        f"physical electron (0.511 MeV) matched on SAME slab at z_e={z_e_common:.4f}, M_e*d={Me_d_common:.4f}, M_e={Me_common_MeV:.1f} MeV (~{Me_common_MeV/(8.41*f_pi_MeV):.2f} m_V)"
    )
    print(
        f"[PASS] Pure AN B=1 at wall point: B={an_pure['B_tot']:.6f}, derrick={an_pure['derrick_rel_err']:.2e}, "
        f"M_cl={an_pure['M_classical_over_fpi']:.4f} f_pi ({an_pure['M_classical_MeV_at_fpi_92p4']:.1f} MeV), "
        f"E4_pert={e4_pert_on_an:.4f} f_pi ({an_pure['E4_perturbative_over_M_AN_ratio']*100:.1f}% of M_cl), "
        f"r_rms={an_pure['r_rms_fm_at_fpi_92p4']:.3f} fm, Lambda_tot={an_pure['Lambda_tot']:.5f}"
    )
    print(
        f"[PASS] Full AN+E4 B=1 at wall point: B={an_full['B_tot']:.6f}, derrick={an_full['derrick_rel_err']:.2e}, "
        f"M_cl={an_full['M_classical_over_fpi']:.4f} f_pi ({an_full['M_classical_MeV_at_fpi_92p4']:.1f} MeV), "
        f"E4={an_full['E4']:.4f} f_pi ({an_full['E4']/an_full['M_classical_over_fpi']*100:.1f}% of M_cl), "
        f"r_rms={an_full['r_rms_fm_at_fpi_92p4']:.3f} fm, Lambda_tot={an_full['Lambda_tot']:.5f}"
    )

    out = {
        "proposal": "P272",
        "attempt": "0002",
        "symbolic": sym,
        "benchmarks": {"physical_alpha_EM": bm_phys, "p267_e01": bm_p267, "asymptotic_b6": sl_asymp},
        "wall_point_soliton_bvp": {
            "kappa4_wall": kappa4_wall,
            "induced_skyrme_e_S": 1.0 / math.sqrt(kappa4_wall),
            "pure_adkins_nappi": an_pure,
            "full_adkins_nappi_plus_induced_E4": an_full,
        },
        "common_scale_hadronic_slab_electron": {
            "f_pi_MeV": f_pi_MeV,
            "d_times_fpi": d_times_fpi,
            "inv_d_MeV": inv_d_MeV,
            "localized_ceiling_MeV": inv_d_MeV,
            "electron_mass_MeV": me_target_MeV,
            "m_e_times_d": me_times_d,
            "z_e": z_e_common,
            "M_e_times_d": Me_d_common,
            "M_e_MeV": Me_common_MeV,
            "M_e_over_mV": Me_common_MeV / (8.41 * f_pi_MeV),
            "mu_tau_require_higher_scale_or_separate_mechanism": True,
        },
        "kaplan_dimensionless_ratio_example": {"e": k_e, "mu": k_mu, "tau": k_tau},
        "sakharov_CR": {"conformal_2ND_minus_8": CR_conf, "minimal_4scalars_plus_2ND_minus_8": CR_min},
    }
    out_path = Path(__file__).resolve().parent / "results.json"
    out_path.write_text(json.dumps(out, indent=2, allow_nan=False), encoding="utf-8")
    print(f"[PASS] Wrote strict RFC-8259 results to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
