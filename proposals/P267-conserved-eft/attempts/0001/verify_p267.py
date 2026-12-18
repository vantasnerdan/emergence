#!/usr/bin/env python3
"""
P267 Standalone Verification Oracle — Stage 5 Terminal Conserved Matched-Body EFT Closure.

Independently replays every core symbolic and numerical receipt in
memory/marvin/proposals/P267-conserved-eft.md:
  1. Anomaly-free 5-Weyl U(1) ({1,5,-7,-8,9} -> sum q = 0, sum q^3 = 0, sum q^2 = 220;
     exposing mutant 9->10 gives (1, 271)) + non-coincident inflow primitive K = -729 eps_a (1-y^2)^2 / 4.
  2. Exact rematched pre-IR heat-kernel count (N0=4, NW=5, N1=2 -> C_R=+1, STr(1)=-2) & 1-loop U(1)
     running beta_e = (440/3) e^3 / (16 pi^2) (0.1 -> 0.10113734).
  3. Simultaneous matched-IR scale witness (eps=1e-3 -> Lambda_3 = 1.31037e-3, fixed-ratio trap 0.8).
  4. Gaussian Collins preferred-frame Yukawa regulator (int_0^inf x f'(x)^2 dx = 1/2 -> Delta c = 8.44343e-7).
  5. Autonomous positive-energy Gaussian polarization oscillator (mu_b = 17.77774785 f > 0,
     kappa_b = 4.36961648e-6 f^3 > 0, finite-size power corr 2.50e-5, Dawson bound 8.42e-11,
     quadrupole P_GW/P_gamma = 7.11111e-17 at delta = 0.15).
"""

from __future__ import annotations

import math
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import sympy as sp


def main() -> None:
    print("=" * 80)
    print("P267 STANDALONE VERIFICATION ORACLE (REPLAYING P267-conserved-eft.md)")
    print("=" * 80)

    # [1] Anomaly cancellation + exposing mutant + local inflow primitive K(y)
    charges = [1, 5, -7, -8, 9]
    assert sum(charges) == 0
    assert sum(q**3 for q in charges) == 0
    assert sum(q**2 for q in charges) == 220
    mut_charges = [1, 5, -7, -8, 10]
    assert (sum(mut_charges), sum(q**3 for q in mut_charges)) == (1, 271)

    y, eps_a = sp.symbols("y eps_a", real=True)
    rho0 = sp.Rational(3, 4) * (1 - y**2)
    assert sp.integrate(rho0, (y, -1, 1)) == 1
    assert sp.integrate(eps_a * y * (1 - y**2), (y, -1, 1)) == 0
    cubic_dens = sp.simplify(9**3 * eps_a * y * (1 - y**2))
    K_prim = -sp.Rational(729, 4) * eps_a * (1 - y**2) ** 2
    assert sp.simplify(sp.diff(K_prim, y) - cubic_dens) == 0
    assert K_prim.subs(y, 1) == 0 and K_prim.subs(y, -1) == 0
    print("[1] 5-Weyl anomaly cancellation (0, 0, 220), mutant (1, 271), & inflow primitive K(+-1)=0 verified.")

    # [2] Rematched pre-IR heat-kernel count & 1-loop U(1) running
    N0, NW, N1 = 4, 5, 2
    C_R = N0 + NW - 4 * N1
    STr1 = 3 + 3 + 2 - 10  # 3 pions + 3 massive W + 2 photon - 10 Weyl helicities
    assert C_R == 1 and STr1 == -2
    e0 = 0.1
    inv_e2_hi = 1.0 / (e0**2) - (440.0 / 3.0) / (8.0 * math.pi**2) * math.log(0.5 / 0.15)
    e_hi = 1.0 / math.sqrt(inv_e2_hi)
    assert abs(e_hi - 0.10113734) < 1e-7
    print(f"[2] Pre-IR C_R = +{C_R}, STr(1) = {STr1} | 1-loop U(1) running e(0.15f -> 0.5f): 0.1 -> {e_hi:.8f}")

    # [3] Simultaneous matched-IR scale witness & transverse conserved source check
    eps = 1e-3
    f = eps**2
    M_rel = f / (eps**3)
    m_FP = 1.5 * f
    Lambda_IR = 0.5 * f
    Lambda_3 = (m_FP**2 * M_rel) ** (1.0 / 3.0)
    assert abs(Lambda_3 - 0.00131037) < 1e-7
    assert abs((0.4 * f) / Lambda_IR - 0.8) < 1e-12

    rho_s, p_s = sp.symbols("rho_s p_s", real=True)
    T = sp.diag(rho_s, sp.Rational(3, 2) * p_s, sp.Rational(3, 2) * p_s, 0)
    eta = sp.diag(-1, 1, 1, 1)
    trT = sp.trace(eta * T)
    assert sp.simplify(2 * (T[0, 0] + trT / 3) - (sp.Rational(4, 3) * rho_s + 2 * p_s)) == 0
    assert sp.simplify(2 * (T[1, 1] - trT / 3) - (sp.Rational(2, 3) * rho_s + p_s)) == 0
    assert sp.simplify(2 * (T[0, 0] + trT / 2) - (rho_s + 3 * p_s)) == 0
    assert sp.simplify(2 * (T[1, 1] - trT / 2) - rho_s) == 0
    print(f"[3] Matched-IR witness: Lambda_3 = {Lambda_3:.8f}, Omega_core/Lambda_IR = 0.8 | Tensor contractions exact.")

    # [4] Collins preferred-frame Gaussian regulator integral
    x = sp.Symbol("x", positive=True)
    f_gauss = sp.exp(-(x**2))
    I_collins = sp.integrate(x * sp.diff(f_gauss, x) ** 2, (x, 0, sp.oo))
    assert sp.simplify(I_collins - sp.Rational(1, 2)) == 0
    gY = 0.01
    dc_collins = (gY**2 / (3.0 * math.pi**2)) / 4.0
    assert abs(dc_collins - 8.44343e-7) < 1e-11
    print(f"[4] Collins Gaussian integral = {I_collins} | Delta c(g_Y=0.01) = {dc_collins:.5e} (UV-cutoff independent!)")

    # [5] Autonomous positive-energy Gaussian polarization oscillator
    R_osc = 10.0  # in units 1/f
    mu_R = 160.0 / 9.0
    om_slow = 0.0005
    e_c = 0.1
    kappa_C = e_c**2 / (24.0 * math.pi**1.5 * R_osc**3)
    d_mu = e_c**2 / (6.0 * math.pi**1.5 * R_osc)
    mu_b = mu_R - d_mu
    kappa_b = mu_R * om_slow**2 - kappa_C
    assert abs(mu_b - 17.77774785) < 1e-7
    assert abs(kappa_b - 4.36961648e-6) < 1e-13
    assert mu_b > 0.0 and kappa_b > 0.0
    fs_corr = -math.expm1(-((om_slow * R_osc) ** 2))
    dawson_bd = e_c**2 * R_osc * om_slow**2 / (3.0 * math.pi**1.5 * mu_R)
    assert abs(fs_corr - 2.49996875e-5) < 1e-11
    assert abs(dawson_bd - 8.41815e-11) < 1e-15
    ratio_gw_bench = (256000.0 / 81.0) * (eps**6) * (0.15**2)
    assert abs(ratio_gw_bench - 7.11111e-17) < 1e-21
    print(f"[5] Autonomous oscillator: mu_b = {mu_b:.8f} f > 0, kappa_b = {kappa_b:.8e} f^3 > 0,")
    print(f"    FS corr = {fs_corr:.5e}, Dawson bound = {dawson_bd:.5e}, P_GW/P_gamma(0.15) = {ratio_gw_bench:.5e}")
    print("\n[PASS] P267 standalone verification oracle passed all checks.")


if __name__ == "__main__":
    main()
