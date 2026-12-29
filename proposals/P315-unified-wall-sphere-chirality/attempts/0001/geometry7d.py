"""Symbolic identities, closed-form benchmarks, and 7D backreacted wall-sphere geometry engine for P315.

Unifies P312's 5D dynamical gravity wall with a positively curved S^2 carrying quantized U(1)_M
monopole flux (n = 3, or primitive flux n_0 = 1 with SM charge q_M = 3), resolving:
  (1) Build J's integrated 7D anisotropic Einstein sum-rule obstruction at tree level (with
      strictly positive-kinetic UV 6D Einstein-Hilbert and IR 6D gauge-kinetic face terms);
  (2) The 3-way unlinked handedness debt via 7D Clifford algebra Gamma^y = gamma_5 (x) sigma_3;
  (3) P305's photon-GS mixing (sum Y q^2 = 2 -> 0) and cubic color-flux anomaly (-3 -> 0);
  (4) Global Wu-Yang Spin^c bundle lift & Dirac intertwiners for CP_0, P, and P*CP_0.
"""
import os, sys
from pathlib import Path
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np
import sympy as sp
from scipy.integrate import solve_bvp, solve_ivp
from scipy.interpolate import CubicSpline
from scipy.linalg import eigh, solveh_banded
from scipy.special import iv, kv, jv

HERE = Path(__file__).resolve().parent
PROPOSALS = HERE.parents[2]
P312_DIR = PROPOSALS / "P312-dynamical-gravity-wall/attempts/0001"
if str(P312_DIR) not in sys.path:
    sys.path.insert(0, str(P312_DIR))
import wall  # noqa: E402

G2_EW = 2.0 * 80.37 / 246.22


def symbolic_identities():
    """Verify all exact 7D Einstein, Gauss-Bonnet, 5D reduction, Mukhanov-Sasaki, Clifford,
    global Wu-Yang Spin^c intertwiner, and 6D/4D anomaly identities in SymPy."""
    # --- 1. 7D Einstein anisotropy & 7D Gauss-Bonnet flat-torus total-derivative theorem ---
    t, x1, x2, x3, y, th1, th2 = sp.symbols("t x1 x2 x3 y th1 th2", real=True)
    coords = [t, x1, x2, x3, y, th1, th2]
    H, kappa = sp.symbols("H kappa", real=True)
    A = sp.Function("A")(y)
    B = sp.Function("B")(y)

    a4 = sp.exp(2 * A)
    s4 = sp.exp(2 * H * t)
    om = 1 + kappa * (th1**2 + th2**2) / 4
    b2 = sp.exp(2 * B) / om**2
    g = sp.diag(-a4, a4 * s4, a4 * s4, a4 * s4, 1, b2, b2)
    gi = g.inv()
    n = 7

    Gam = [[[sp.Integer(0) for _ in range(n)] for _ in range(n)] for _ in range(n)]
    for a in range(n):
        for b_ in range(n):
            for c in range(b_, n):
                val = sp.simplify(
                    sp.Rational(1, 2)
                    * gi[a, a]
                    * (sp.diff(g[a, b_], coords[c]) + sp.diff(g[a, c], coords[b_]) - sp.diff(g[b_, c], coords[a]))
                )
                Gam[a][b_][c] = Gam[a][c][b_] = val

    orig = {th1: 0, th2: 0}
    g0, gi0 = g.subs(orig), gi.subs(orig)

    Riem_up = {}
    for a in range(n):
        for b_ in range(n):
            for c in range(n):
                for d in range(c + 1, n):
                    val = sp.diff(Gam[a][b_][d], coords[c]) - sp.diff(Gam[a][b_][c], coords[d])
                    for e in range(n):
                        val += Gam[a][c][e] * Gam[e][b_][d] - Gam[a][d][e] * Gam[e][b_][c]
                    val = sp.simplify(val.subs(orig))
                    if val != 0:
                        Riem_up[(a, b_, c, d)] = val
                        Riem_up[(a, b_, d, c)] = -val

    R_dn = {k: sp.simplify(g0[k[0], k[0]] * v) for k, v in Riem_up.items()}
    R_up = {k: sp.simplify(gi0[k[0], k[0]] * gi0[k[1], k[1]] * gi0[k[2], k[2]] * gi0[k[3], k[3]] * v) for k, v in R_dn.items()}

    Ric = sp.zeros(n, n)
    for b_ in range(n):
        for d in range(n):
            Ric[b_, d] = sp.simplify(sum(Riem_up.get((a, b_, a, d), 0) for a in range(n)))
    Ric_mix = sp.simplify(gi0 * Ric)
    R_sc = sp.simplify(sum(Ric_mix[a, a] for a in range(n)))
    G_mix = sp.simplify(Ric_mix - sp.Rational(1, 2) * R_sc * sp.eye(n))

    w = sp.exp(4 * A + 2 * B)
    Ap, Bp = sp.diff(A, y), sp.diff(B, y)
    aniso_res = sp.simplify(G_mix[5, 5] - G_mix[1, 1] - (sp.diff(w * (Ap - Bp), y) / w - 3 * H**2 * sp.exp(-2 * A) + kappa * sp.exp(-2 * B)))
    assert aniso_res == 0

    Ric2 = sp.simplify(sum(Ric_mix[a, a] ** 2 for a in range(n)))
    Kret = sp.simplify(sum(R_dn[k] * R_up[k] for k in R_dn))
    GB = sp.simplify(R_sc**2 - 4 * Ric2 + Kret)

    def H_mix_diag(m):
        t1 = R_sc * Ric_mix[m, m]
        t2 = Ric_mix[m, m] ** 2
        t3 = sum(gi0[m, m] * R_dn.get((m, p, m, p), 0) * gi0[p, p] * Ric_mix[p, p] for p in range(n))
        t4 = sum(R_up[(m, p, q, r)] * R_dn[(m, p, q, r)] for (a, p, q, r) in R_dn if a == m)
        return sp.simplify(2 * (t1 - 2 * t2 - 2 * t3 + t4) - sp.Rational(1, 2) * GB)

    k_s = sp.symbols("k_s", positive=True)
    H_mu, H_th = H_mix_diag(1), H_mix_diag(5)
    ads7_subs = {H: 0, kappa: 0, sp.diff(A, y, 2): 0, sp.diff(B, y, 2): 0, Ap: k_s, Bp: k_s}
    assert sp.simplify(H_mu.subs(ads7_subs) + 180 * k_s**4) == 0
    assert sp.simplify(H_th.subs(ads7_subs) + 180 * k_s**4) == 0

    diff_H_flat = sp.simplify((H_th - H_mu).subs({H: 0, kappa: 0}))
    J_gb = -12 * (Ap - Bp) * (Ap + Bp) * Ap
    gb_td_res = sp.simplify(w * diff_H_flat - sp.diff(w * J_gb, y))
    assert gb_td_res == 0

    # --- 2. 5D Einstein-frame reduction on S^2, Astra 64/5 benchmark, Robin-BC tachyon theorem ---
    Bs, r_s, kap_s = sp.symbols("Bs r_s kap_s", positive=True)
    Fh_s = r_s * kap_s
    Lam_s = (sp.Rational(5, 2) - 4 * r_s) * kap_s
    V5 = Lam_s * sp.exp(-sp.Rational(4, 3) * Bs) - kap_s * sp.exp(-sp.Rational(10, 3) * Bs) + Fh_s * sp.exp(-sp.Rational(16, 3) * Bs)
    assert sp.simplify(sp.diff(V5, Bs).subs(Bs, 0)) == 0
    k5_sq = sp.simplify(-V5.subs(Bs, 0) / 6)
    assert sp.simplify(k5_sq - kap_s * (2 * r_s - 1) / 4) == 0
    mB2_k2 = sp.simplify((sp.diff(V5, Bs, 2).subs(Bs, 0) / sp.Rational(10, 3)) / k5_sq)
    assert sp.simplify(mB2_k2 - sp.Rational(8, 5) * (16 * r_s - 5) / (2 * r_s - 1)) == 0
    assert sp.limit(mB2_k2, r_s, sp.oo) == sp.Rational(64, 5)

    # Exact UV/IR face solutions and second derivatives
    tUV, m6UV, tIR, cIR = sp.symbols("tUV m6UV tIR cIR", real=True)
    k5 = sp.sqrt(k5_sq)
    V_UV = tUV * sp.exp(-sp.Rational(2, 3) * Bs) - m6UV * kap_s * sp.exp(-sp.Rational(8, 3) * Bs)
    V_IR = tIR * sp.exp(-sp.Rational(2, 3) * Bs) + cIR * Fh_s * sp.exp(-sp.Rational(14, 3) * Bs)
    sol_UV = sp.solve([V_UV.subs(Bs, 0) - 6 * k5, sp.diff(V_UV, Bs).subs(Bs, 0)], [tUV, m6UV])
    sol_IR = sp.solve([V_IR.subs(Bs, 0) + 6 * k5, sp.diff(V_IR, Bs).subs(Bs, 0)], [tIR, cIR])
    assert sp.simplify(sol_UV[m6UV] * k5 - (r_s - sp.Rational(1, 2))) == 0
    assert sp.simplify(sol_IR[cIR] * k5 - (2 * r_s - 1) / (4 * r_s)) == 0
    s_UV = sp.simplify(sp.Rational(3, 20) * sp.diff(V_UV, Bs, 2).subs(Bs, 0).subs(sol_UV) / k5)
    s_IR = sp.simplify(-sp.Rational(3, 20) * sp.diff(V_IR, Bs, 2).subs(Bs, 0).subs(sol_IR) / k5)
    assert s_UV == sp.Rational(-8, 5) and s_IR == sp.Rational(-14, 5)

    # --- 3. 7D Clifford algebra (Gamma^y == gamma_5 (x) sigma_3) ---
    I2 = sp.eye(2)
    sx = sp.Matrix([[0, 1], [1, 0]])
    sy = sp.Matrix([[0, -sp.I], [sp.I, 0]])
    sz = sp.Matrix([[1, 0], [0, -1]])
    g4s = [sp.I * sp.kronecker_product(sx, I2), sp.kronecker_product(sy, sx), sp.kronecker_product(sy, sy), sp.kronecker_product(sy, sz)]
    g5_4 = sp.simplify(sp.I * g4s[0] * g4s[1] * g4s[2] * g4s[3])
    G7 = [sp.kronecker_product(gm, I2) for gm in g4s] + [
        sp.kronecker_product(g5_4, sz),
        sp.kronecker_product(g5_4, sx),
        sp.kronecker_product(g5_4, sy),
    ]
    eta7 = [-1, 1, 1, 1, 1, 1, 1]
    for i in range(7):
        for j in range(7):
            assert sp.simplify(G7[i] * G7[j] + G7[j] * G7[i] - 2 * (eta7[i] if i == j else 0) * sp.eye(8)) == sp.zeros(8)
    G_torus_chir = sp.simplify(-sp.I * G7[5] * G7[6])
    assert sp.simplify(G7[4] - sp.kronecker_product(g5_4, I2) * G_torus_chir) == sp.zeros(8)

    # --- 4. Global Wu-Yang Spin^c cocycles (-2 and -4 lines), Dirac intertwiners, and 9 harmonics ---
    th, ph = sp.symbols("th ph", real=True)
    for k_wind in (-2, -4):
        g_ns = lambda phi, kw=k_wind: sp.exp(kw * sp.I * phi)
        assert sp.simplify(sp.conjugate(g_ns(-ph)) / g_ns(ph)) == 1
        assert sp.simplify(sp.conjugate(1 / g_ns(ph + sp.pi)) / g_ns(ph)) == 1
        assert sp.simplify((1 / g_ns(sp.pi - ph)) / g_ns(ph)) == 1
    # Mutation control M4: even n=2 gives odd winding k = -(2-1) = -1 -> I o C cocycle = -1!
    g_even = lambda phi: sp.exp(-1 * sp.I * phi)
    even_n_cocycle = int(sp.simplify(sp.conjugate(1 / g_even(ph + sp.pi)) / g_even(ph)))
    assert even_n_cocycle == -1

    def D_pm(expr):
        return sp.diff(expr, th) - sp.cot(th) * expr - (sp.I / sp.sin(th)) * sp.diff(expr, ph)

    def D_mp(expr):
        return sp.diff(expr, th) + 2 * sp.cot(th) * expr + (sp.I / sp.sin(th)) * sp.diff(expr, ph)

    f_test = sp.sin(th) ** 2 * sp.cos(th) * sp.exp(sp.I * ph) + sp.Rational(1, 3) * sp.sin(th) ** 3 * sp.exp(2 * sp.I * ph)
    for op, sgn in [
        (lambda e: sp.conjugate(e).subs(ph, -ph), +1),
        (lambda e: sp.conjugate(e).subs({th: sp.pi - th, ph: ph + sp.pi}), -1),
        (lambda e: e.subs({th: sp.pi - th, ph: sp.pi - ph}), -1),
    ]:
        assert sp.simplify((op(D_pm(f_test)) - sgn * D_pm(op(f_test))).rewrite(sp.exp)) == 0
        assert sp.simplify((op(D_mp(f_test)) - sgn * D_mp(op(f_test))).rewrite(sp.exp)) == 0

    c2, s2 = sp.cos(th / 2), sp.sin(th / 2)
    psi_p1 = -sp.sqrt(sp.Rational(3, 4) / sp.pi) * c2**2 * sp.exp(sp.I * ph)
    psi_0 = sp.sqrt(sp.Rational(3, 2) / sp.pi) * s2 * c2
    psi_m1 = sp.sqrt(sp.Rational(3, 4) / sp.pi) * s2**2 * sp.exp(-sp.I * ph)
    e1 = sp.simplify((psi_m1 - psi_p1) / sp.sqrt(2))
    e2 = sp.simplify(sp.I * (psi_m1 + psi_p1) / sp.sqrt(2))
    us = [e2, -e1, sp.I * psi_0]
    xh, yh, zh = sp.sin(th) * sp.cos(ph), sp.sin(th) * sp.sin(ph), sp.cos(th)
    P_mat = sp.diag(-1, 1, -1)
    harms = [
        (sp.Integer(1), 1, 1),
        (xh, -1, 1),
        (yh, -1, -1),
        (zh, -1, 1),
        (xh * yh, 1, -1),
        (xh * zh, 1, 1),
        (yh * zh, 1, -1),
        (xh**2 - yh**2, 1, 1),
        (3 * zh**2 - 1, 1, 1),
    ]
    for Yh, s_I, s_R2 in harms:
        M = sp.zeros(3, 3)
        for i in range(3):
            for j in range(3):
                I_ph = sp.integrate(sp.simplify(sp.conjugate(us[i]) * Yh * us[j] * sp.sin(th)), (ph, 0, 2 * sp.pi))
                M[i, j] = sp.simplify(sp.integrate(I_ph, (th, 0, sp.pi)))
        assert sp.simplify(M.conjugate() - s_I * M) == sp.zeros(3, 3)
        assert sp.simplify(P_mat * M * P_mat - (s_I * s_R2) * M) == sp.zeros(3, 3)
        assert sp.simplify(P_mat * M.conjugate() * P_mat - s_R2 * M) == sp.zeros(3, 3)

    # --- 5. Complete 6D & 4D anomaly comparison (P305 torus vs Unified S^2) ---
    # 4D LH Weyl charges per generation (with T_2 = 1/2 for SU(2)^2 U(1)):
    p305_lh = [(3, 2, sp.Rational(1, 6), 5), (3, 1, sp.Rational(-2, 3), 6), (3, 1, sp.Rational(1, 3), 7), (1, 2, sp.Rational(-1, 2), 6), (1, 1, sp.Rational(1, 1), 6)]
    s2_lh = [(3, 2, sp.Rational(1, 6), 1), (3, 1, sp.Rational(-2, 3), -1), (3, 1, sp.Rational(1, 3), -1), (1, 2, sp.Rational(-1, 2), 1), (1, 1, sp.Rational(1, 1), -1), (1, 1, sp.Rational(0, 1), -1)]

    def anom_4d(flist):
        return dict(
            Y_M2=str(sum(d3 * d2 * Y * q**2 for d3, d2, Y, q in flist)),
            SU3_2_M=str(sum((1 if d3 == 3 else 0) * d2 * q for d3, d2, Y, q in flist) * sp.Rational(1, 2)),
            SU2_2_M=str(sum((1 if d2 == 2 else 0) * d3 * q for d3, d2, Y, q in flist) * sp.Rational(1, 2)),
            Y2_M=str(sum(d3 * d2 * Y**2 * q for d3, d2, Y, q in flist)),
            M3=str(sum(d3 * d2 * q**3 for d3, d2, Y, q in flist)),
            Grav2_M=str(sum(d3 * d2 * q for d3, d2, Y, q in flist)),
        )

    a_p305 = anom_4d(p305_lh)
    a_s2 = anom_4d(s2_lh)
    assert a_s2["Y_M2"] == "0" and a_s2["SU3_2_M"] == "0" and a_s2["M3"] == "0" and a_s2["Grav2_M"] == "0"
    assert a_s2["SU2_2_M"] == "2" and a_s2["Y2_M"] == "-2"
    assert a_p305["Y_M2"] == "2"

    # 6D bulk irreducible anomalies (fields as 6D Weyl: chi6 = Gamma^y in {+1, -1})
    fields_6d = [(+1, 3, 2, sp.Rational(1, 6), 1), (+1, 1, 2, sp.Rational(-1, 2), 1), (-1, 3, 1, sp.Rational(2, 3), 1), (-1, 3, 1, sp.Rational(-1, 3), 1), (-1, 1, 1, sp.Rational(-1, 1), 1), (-1, 1, 1, sp.Rational(0, 1), 1)]
    grav4_6d = sum(c6 * d3 * d2 for c6, d3, d2, Y, q in fields_6d)
    su3_cub_M = sum(c6 * (1 if d3 == 3 else 0) * d2 * q for c6, d3, d2, Y, q in fields_6d)
    p305_su3_cub = 2 * 5 - 6 - 7
    assert grav4_6d == 0 and su3_cub_M == 0 and p305_su3_cub == -3

    return dict(
        anisotropy_residual=0,
        gauss_bonnet_ads7_benchmark="-180*k^4",
        gauss_bonnet_flat_torus_total_derivative_residual=0,
        flat_torus_mB2_over_k5_sq="64/5",
        s_UV="-8/5",
        s_IR="-14/5",
        clifford_7d_Gamma_y_equals_6d_chirality=True,
        global_spinc_cocycles_n3=dict(line_m2=1, line_m4=1),
        even_n2_cocycle_control=even_n_cocycle,
        dirac_intertwiners_verified=True,
        nine_harmonics_covariance_verified=True,
        anomalies_4d_per_gen_s2=a_s2,
        anomalies_4d_per_gen_p305=a_p305,
        anomalies_6d_s2=dict(Grav4=int(grav4_6d), SU3_3_M=int(su3_cub_M)),
        anomalies_6d_p305_SU3_3_X=int(p305_su3_cub),
    )


def solve_7d_wall(row, r_val=1.50, tol=1e-9, n_init=300):
    """Solve the exact 7D backreacted 2-scalar (x, B) BVP on [0, 1] for one P312 wall row."""
    u, v, dL, t_ir, kM5, d0 = row
    b = v * v
    x0_bc, xL_bc = -1.0 + d0, 1.0 - dL
    kap = 4.0 / (2.0 * r_val - 1.0)
    Fh = r_val * kap
    Lam7 = (2.5 - 4.0 * r_val) * kap
    m6_UV = r_val - 0.5
    c_IR = t_ir / Fh
    t_IR6 = -7.0 * t_ir

    S0, x0_p, R0_p = wall.profile(row[None, :], n=200, top=5.0, m=600)
    Smax0 = float(S0[-1, 0])

    def V5_d(xv, Bv):
        dU = wall.U(xv, u, b) + 6.0
        e43, e10, e16 = np.exp(-4.0 * Bv / 3.0), np.exp(-10.0 * Bv / 3.0), np.exp(-16.0 * Bv / 3.0)
        V = (Lam7 + dU) * e43 - kap * e10 + Fh * e16
        Vx = wall.Ux(xv, u, b) * e43
        VB = -(4.0 / 3.0) * (Lam7 + dU) * e43 + (10.0 / 3.0) * kap * e10 - (16.0 / 3.0) * Fh * e16
        return V, Vx, VB

    def ode(tau, Y, p):
        S_tot = p[0]
        xv, qv, Bv, pBv = Y
        V, Vx, VB = V5_d(xv, Bv)
        R = np.sqrt(np.maximum((0.5 * b * qv**2 + (5.0 / 3.0) * pBv**2 - V) / 6.0, 1e-30))
        return np.vstack([
            -S_tot * qv / R,
            -S_tot * (4.0 * R * qv + Vx / b) / R,
            -S_tot * pBv / R,
            -S_tot * (4.0 * R * pBv + 0.3 * VB) / R,
        ])

    def bc(Ya, Yb, p):
        xa, qa, Ba, pBa = Ya
        xb, qb, Bb, pBb = Yb
        Va, _, _ = V5_d(xa, Ba)
        Vb, _, _ = V5_d(xb, Bb)
        Ra = np.sqrt(np.maximum((0.5 * b * qa**2 + (5.0 / 3.0) * pBa**2 - Va) / 6.0, 1e-30))
        Rb = np.sqrt(np.maximum((0.5 * b * qb**2 + (5.0 / 3.0) * pBb**2 - Vb) / 6.0, 1e-30))
        e23a, e14a = np.exp(-2.0 * Ba / 3.0), np.exp(-14.0 * Ba / 3.0)
        vir = t_IR6 * e23a + (c_IR * Fh) * e14a
        vir_p = -(2.0 / 3.0) * t_IR6 * e23a - (14.0 / 3.0) * (c_IR * Fh) * e14a
        vuv_p = -4.0 * Rb + 2.0 * m6_UV * kap * np.exp(-8.0 * Bb / 3.0)
        return np.array([xa - xL_bc, xb - x0_bc, Ra + vir / 6.0, pBa + 0.15 * vir_p, pBb - 0.15 * vuv_p])

    tau_m = np.linspace(0.0, 1.0, n_init)
    xg = np.interp(tau_m * Smax0, S0[:, 0], x0_p[:, 0])
    Rg = np.interp(tau_m * Smax0, S0[:, 0], R0_p[:, 0])
    qg = np.sqrt(np.maximum(2.0 * (6.0 * Rg**2 + wall.U(xg, u, b)) / b, 1e-12))
    V5_2 = (4.0 / 3.0) * (16.0 * r_val - 5.0) * kap
    Bg = np.clip((4.0 / 3.0) * (wall.U(xg, u, b) + 6.0) / V5_2, -0.25, 0.25)
    with np.errstate(all="ignore"):
        sol = solve_bvp(ode, bc, tau_m, np.vstack([xg, qg, Bg, np.zeros_like(tau_m)]), p=[Smax0], tol=tol, max_nodes=12000)
    return sol, dict(kap=kap, Fh=Fh, Lam7=Lam7, m6_UV=m6_UV, c_IR=c_IR, t_IR6=t_IR6, V5_d=V5_d)


def coupled_2x2_stability(sol, row, meta, n_ir=301):
    """Exact self-adjoint 2x2 coupled Mukhanov-Sasaki FEM solver on S in [0, 12]."""
    u, v, dL, t_ir, kM5, d0 = row
    b = v * v
    S_tot = float(sol.p[0])
    kap, Fh, Lam7, c_IR, t_IR6 = meta["kap"], meta["Fh"], meta["Lam7"], meta["c_IR"], meta["t_IR6"]
    S_ir = np.linspace(0.0, 12.0, n_ir)
    ndof = 2 * n_ir
    Sm = 0.5 * (S_ir[:-1] + S_ir[1:])
    xm, qm, Bm, pBm = sol.sol(Sm / S_tot)
    dUm = wall.U(xm, u, b) + 6.0
    e43, e10, e16 = np.exp(-4.0 * Bm / 3.0), np.exp(-10.0 * Bm / 3.0), np.exp(-16.0 * Bm / 3.0)
    Vm = (Lam7 + dUm) * e43 - kap * e10 + Fh * e16
    Rm = np.sqrt((0.5 * b * qm**2 + (5.0 / 3.0) * pBm**2 - Vm) / 6.0)
    Ap = -Rm
    p1p = np.sqrt(b) * qm
    p2p = np.sqrt(10.0 / 3.0) * pBm
    V1 = (wall.Ux(xm, u, b) / np.sqrt(b)) * e43
    VB = -(4.0 / 3.0) * (Lam7 + dUm) * e43 + (10.0 / 3.0) * kap * e10 - (16.0 / 3.0) * Fh * e16
    p1pp = 4.0 * Rm * p1p + V1
    p2pp = 4.0 * Rm * p2p + np.sqrt(0.3) * VB
    w_m = wall.w(xm, u, b)
    wp_m = (u * b / 6.0) * (1.0 - xm**2)
    wpp_m = -(u * b / 3.0) * xm
    Uxx_m = -0.5 * u * u * b * (1.0 - 3.0 * xm**2) - 12.0 * (wp_m**2 + w_m * wpp_m)
    V11 = (Uxx_m / b) * e43
    V12 = (-4.0 / 3.0) * np.sqrt(0.3 / b) * wall.Ux(xm, u, b) * e43
    V22 = 0.3 * ((16.0 / 9.0) * (Lam7 + dUm) * e43 - (100.0 / 9.0) * kap * e10 + (256.0 / 9.0) * Fh * e16)
    M11 = V11 + (2.0 / 9.0) * (12.0 * Ap**2 * p1p + 6.0 * Ap * p1pp + p1p**3 + p1p * p2p**2) * p1p / (Ap**2)
    M12 = V12 + (2.0 / 9.0) * (12.0 * Ap**2 * p1p * p2p + 3.0 * Ap * (p1p * p2pp + p1pp * p2p) + p1p * p2p * (p1p**2 + p2p**2)) / (Ap**2)
    M22 = V22 + (2.0 / 9.0) * (12.0 * Ap**2 * p2p + 6.0 * Ap * p2pp + p2p**3 + p2p * p1p**2) * p2p / (Ap**2)

    K_mat = np.zeros((ndof, ndof))
    M_mat = np.zeros((ndof, ndof))
    for i in range(n_ir - 1):
        h = S_ir[i + 1] - S_ir[i]
        i1, i2 = [2 * i, 2 * (i + 1)], [2 * i + 1, 2 * (i + 1) + 1]
        for gp in (-1.0 / np.sqrt(3.0), +1.0 / np.sqrt(3.0)):
            xi = 0.5 * (1.0 + gp)
            sq = S_ir[i] + xi * h
            phi = np.array([1.0 - xi, xi])
            dphi = np.array([-1.0 / h, 1.0 / h])
            gv = dphi - 2.0 * phi
            Ppp, Pgg = np.outer(phi, phi), np.outer(gv, gv)
            K_mat[np.ix_(i1, i1)] += 0.5 * h * (Rm[i] * Pgg + (M11[i] / Rm[i]) * Ppp)
            K_mat[np.ix_(i2, i2)] += 0.5 * h * (Rm[i] * Pgg + (M22[i] / Rm[i]) * Ppp)
            K_mat[np.ix_(i1, i2)] += 0.5 * h * (M12[i] / Rm[i]) * Ppp
            K_mat[np.ix_(i2, i1)] += 0.5 * h * (M12[i] / Rm[i]) * Ppp
            M_mat[np.ix_(i1, i1)] += 0.5 * h * (np.exp(-2.0 * sq) / Rm[i]) * Ppp
            M_mat[np.ix_(i2, i2)] += 0.5 * h * (np.exp(-2.0 * sq) / Rm[i]) * Ppp

    def bdry(s_pos, include_vir):
        xs, qs, Bs, pBs = sol.sol(s_pos / S_tot)
        dUs = wall.U(xs, u, b) + 6.0
        e43s, e10s, e16s = np.exp(-4.0 * Bs / 3.0), np.exp(-10.0 * Bs / 3.0), np.exp(-16.0 * Bs / 3.0)
        Vs = (Lam7 + dUs) * e43s - kap * e10s + Fh * e16s
        Rs = np.sqrt((0.5 * b * qs**2 + (5.0 / 3.0) * pBs**2 - Vs) / 6.0)
        Aps = -Rs
        p1ps = np.sqrt(b) * qs
        p2ps = np.sqrt(10.0 / 3.0) * pBs
        A2s = -(1.0 / 3.0) * (p1ps**2 + p2ps**2)
        V1s = (wall.Ux(xs, u, b) / np.sqrt(b)) * e43s
        VBs = -(4.0 / 3.0) * (Lam7 + dUs) * e43s + (10.0 / 3.0) * kap * e10s - (16.0 / 3.0) * Fh * e16s
        p1pps = 4.0 * Rs * p1ps + V1s
        p2pps = 4.0 * Rs * p2ps + np.sqrt(0.3) * VBs
        vir22 = 0.3 * ((4.0 / 9.0) * t_IR6 * np.exp(-2.0 * Bs / 3.0) + (196.0 / 9.0) * (c_IR * Fh) * np.exp(-14.0 * Bs / 3.0)) if include_vir else 0.0
        c22 = (p2ps**2) / (3.0 * Aps) - 0.5 * vir22
        L_b = np.array([[p1ps, p2ps], [0.0, 1.0]])
        R_b = np.array([[p1pps - A2s * p1ps / Aps, p2pps - A2s * p2ps / Aps], [(p2pps - A2s * p2ps / Aps) / p1ps - c22 * (p2ps / p1ps), c22]])
        M_b = np.array([[3.0 * Rs / p1ps * np.exp(-2.0 * s_pos), 0.0], [0.0, 0.0]])
        return np.linalg.solve(L_b, R_b), np.linalg.solve(L_b, M_b), (p1ps, p2ps, Aps)

    A_ir, B_ir, ir_tup = bdry(0.0, True)
    A_uv, B_uv, _ = bdry(12.0, False)
    asym_A = float(max(abs(A_ir[0, 1] - A_ir[1, 0]), abs(A_uv[0, 1] - A_uv[1, 0])))
    asym_B = float(max(abs(B_ir[0, 1] - B_ir[1, 0]), abs(B_uv[0, 1] - B_uv[1, 0])))
    K_mat[:2, :2] -= 0.5 * (A_ir + A_ir.T)
    M_mat[:2, :2] += 0.5 * (B_ir + B_ir.T)
    K_mat[-2:, -2:] += 0.5 * (A_uv + A_uv.T)
    M_mat[-2:, -2:] -= 0.5 * (B_uv + B_uv.T)

    min_K = float(np.linalg.eigvalsh(K_mat)[0])
    inv_ev, vecs = eigh(M_mat, K_mat, subset_by_index=[ndof - 4, ndof - 1])
    ev = (1.0 / inv_ev)[::-1]
    v_rad = vecs[:, -1]
    p1p_ir, p2p_ir, Ap_ir = ir_tup
    F_ir = (Ap_ir / p1p_ir) * v_rad[0]
    dB_over_F = float(np.sqrt(0.3) * (v_rad[1] - (p2p_ir / p1p_ir) * v_rad[0]) / F_ir)
    return dict(
        min_K=min_K,
        asym_A=asym_A,
        asym_B=asym_B,
        m_over_mu5=[float(np.sqrt(e)) for e in ev],
        dB_over_F_IR=dB_over_F,
    )


def closed_form_benchmarks(D928):
    """Run mandatory closed-form Bessel & 1-scalar Mukhanov-Sasaki absolute benchmarks."""
    pb = np.array([0.01, 0.5, 2.0, 5.0, 12.0])
    # 1. Pure AdS5 gauge Bessel benchmark (Smax = 20)
    Smax_b = 20.0
    np_ = len(pb)

    def rhs_g(s, y):
        Y = y.reshape(np_, 2, 2)
        return np.stack([np.exp(-2.0 * s) * Y[:, 1, :], (pb[:, None] ** 2) * Y[:, 0, :]], axis=1).reshape(-1)

    Mb = solve_ivp(rhs_g, (0.0, Smax_b), np.broadcast_to(np.eye(2), (np_, 2, 2)).copy().reshape(-1), method="DOP853", rtol=1e-12, atol=1e-14).y[:, -1].reshape(np_, 2, 2)
    zUV = np.exp(-Smax_b)
    VN_ex = pb * zUV * (kv(0, pb) * iv(1, pb * zUV) + iv(0, pb) * kv(1, pb * zUV))
    VD_ex = zUV * (iv(1, pb) * kv(1, pb * zUV) - kv(1, pb) * iv(1, pb * zUV))
    gauge_rel = float(max(np.max(np.abs(Mb[:, 0, 0] / VN_ex - 1.0)), np.max(np.abs(Mb[:, 0, 1] / VD_ex - 1.0))))
    assert gauge_rel < 1e-10

    # 2. Pure AdS5 Euclidean Dirac Bessel benchmark (Smax = 10, c = 0.3)
    Smax_f, c_f = 10.0, 0.3
    Tf = np.broadcast_to(np.eye(2), (np_, 2, 2)).copy()
    lsf = np.zeros(np_)
    for a, c in zip(np.linspace(0.0, Smax_f, 5)[:-1], np.linspace(0.0, Smax_f, 5)[1:]):
        def rhs_f(s, y):
            Y = y.reshape(np_, 2, 2)
            c2 = np.exp(-s) * pb[:, None]
            return np.stack([-c_f * Y[:, 0, :] + c2 * Y[:, 1, :], c2 * Y[:, 0, :] + c_f * Y[:, 1, :]], axis=1).reshape(-1)

        Tf = solve_ivp(rhs_f, (float(a), float(c)), Tf.reshape(-1), method="DOP853", rtol=1e-12, atol=1e-14).y[:, -1].reshape(np_, 2, 2)
        mx = np.max(np.abs(Tf), axis=(1, 2))
        lsf += np.log(mx)
        Tf /= mx[:, None, None]
    Tf_full = Tf * np.exp(lsf[:, None, None])
    zf = np.exp(-Smax_f)
    Ip_p, Kp_p, Im_p, Km_p = iv(c_f + 0.5, pb), kv(c_f + 0.5, pb), iv(c_f - 0.5, pb), kv(c_f - 0.5, pb)
    Ip_z, Kp_z, Im_z, Km_z = iv(c_f + 0.5, pb * zf), kv(c_f + 0.5, pb * zf), iv(c_f - 0.5, pb * zf), kv(c_f - 0.5, pb * zf)
    T_ex = np.zeros_like(Tf_full)
    T_ex[:, 0, 0] = pb * np.sqrt(zf) * (Kp_p * Im_z + Ip_p * Km_z)
    T_ex[:, 1, 0] = pb * np.sqrt(zf) * (-Kp_p * Ip_z + Ip_p * Kp_z)
    T_ex[:, 0, 1] = pb * np.sqrt(zf) * (-Km_p * Im_z + Im_p * Km_z)
    T_ex[:, 1, 1] = pb * np.sqrt(zf) * (Km_p * Ip_z + Im_p * Kp_z)
    dirac_rel = float(np.max(np.abs(Tf_full - T_ex) / np.maximum(np.abs(T_ex), 1e-12)))
    assert dirac_rel < 1e-10

    # 3. 1-scalar Mukhanov-Sasaki FEM O(h^2) convergence vs P312 wall.lowest on wall #928
    u, v, dL, t_ir, kM5, d0 = D928[0]
    b = v * v
    lam_p312, _, _, _ = wall.lowest(D928, wall.slope(D928))
    m_fk = float(np.sqrt(lam_p312[0]))
    Xc, Qc = wall.climb(D928, wall.slope(D928)[:, None], 2000, 12.0, keep=True)
    Sc = np.linspace(0.0, 12.0, 2001)
    xsp, qsp = CubicSpline(Sc, Xc[:, 0, 0]), CubicSpline(Sc, Qc[:, 0, 0])

    def ms_1s(N):
        Sg = np.linspace(0.0, 12.0, N)
        Sm = 0.5 * (Sg[:-1] + Sg[1:])
        xm, qm = xsp(Sm), qsp(Sm)
        Rm = np.sqrt((0.5 * b * qm**2 - wall.U(xm, u, b)) / 6.0)
        p1p = np.sqrt(b) * qm
        Ap = -Rm
        p1pp = 4.0 * Rm * p1p + wall.Ux(xm, u, b) / np.sqrt(b)
        wm, wpm, wppm = wall.w(xm, u, b), (u * b / 6.0) * (1.0 - xm**2), -(u * b / 3.0) * xm
        Uxx = -0.5 * u * u * b * (1.0 - 3.0 * xm**2) - 12.0 * (wpm**2 + wm * wppm)
        M11 = Uxx / b + (2.0 / 9.0) * (12.0 * Ap**2 * p1p + 6.0 * Ap * p1pp + p1p**3) * p1p / (Ap**2)
        Km, Mm = np.zeros((N, N)), np.zeros((N, N))
        for i in range(N - 1):
            h = Sg[i + 1] - Sg[i]
            for gp in (-1.0 / np.sqrt(3.0), +1.0 / np.sqrt(3.0)):
                xi = 0.5 * (1.0 + gp)
                sq = Sg[i] + xi * h
                phi = np.array([1.0 - xi, xi])
                dphi = np.array([-1.0 / h, 1.0 / h])
                gv = dphi - 2.0 * phi
                Km[i : i + 2, i : i + 2] += 0.5 * h * (Rm[i] * np.outer(gv, gv) + (M11[i] / Rm[i]) * np.outer(phi, phi))
                Mm[i : i + 2, i : i + 2] += 0.5 * h * (np.exp(-2.0 * sq) / Rm[i]) * np.outer(phi, phi)
        for s_pt, sgn in ((0.0, -1.0), (12.0, +1.0)):
            xs, qs = float(xsp(s_pt)), float(qsp(s_pt))
            Rs = float(np.sqrt((0.5 * b * qs**2 - wall.U(xs, u, b)) / 6.0))
            p1ps, Aps = np.sqrt(b) * qs, -Rs
            A2s = -(1.0 / 3.0) * p1ps**2
            p1pps = 4.0 * Rs * p1ps + wall.Ux(xs, u, b) / np.sqrt(b)
            idx = 0 if s_pt == 0.0 else -1
            Km[idx, idx] += sgn * (p1pps / p1ps - A2s / Aps)
            Mm[idx, idx] += -sgn * (3.0 * Rs / p1ps**2) * np.exp(-2.0 * s_pt)
        inv_ev = eigh(Mm, Km, eigvals_only=True, subset_by_index=[N - 2, N - 1])
        return float(np.sqrt(1.0 / inv_ev[-1]))

    e301 = abs(ms_1s(301) / m_fk - 1.0)
    e601 = abs(ms_1s(601) / m_fk - 1.0)
    ratio_h2 = e301 / e601
    assert e601 < 2e-3 and 3.8 < ratio_h2 < 4.2

    return dict(
        ads5_gauge_bessel_rel_err=gauge_rel,
        ads5_dirac_bessel_rel_err=dirac_rel,
        ms_1s_vs_p312_N301_rel_err=e301,
        ms_1s_vs_p312_N601_rel_err=e601,
        ms_1s_Oh2_convergence_ratio=ratio_h2,
    )
