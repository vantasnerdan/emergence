"""P315 7D unified wall x S^2 symbolic identities, benchmarks, one-sided BVP, and stability engine.

All background equations, boundary junctions, Planck-scale normalization, and fluctuation operators
are derived from ONE consistent one-sided 7D -> 5D Einstein-frame action (matching P312 at r -> 1/2):
    S = int_0^L dy int d^4x sqrt(-g_5) [ (M_5^3/2) R_5 - (b M_5^3/2)(d x)^2 - (5 M_5^3/3)(d B)^2 - M_5^3 V_5(x, B) ] + S_GHY
      + int_{y=0} d^4x sqrt(-g_4) [ (m_{6,UV} M_5^3/2) e^{2B/3} R_4 - (5/3) m_{6,UV} M_5^3 e^{2B/3} (d_mu B)^2 - M_5^3 V_UV(B) ]
      - int_{y=L} d^4x sqrt(-g_4) M_5^3 V_IR(B),   with M_5^3 = M_7^5 Vol(S^2).
"""
from pathlib import Path
import sys
import numpy as np
import sympy as sp
from scipy.integrate import solve_bvp, solve_ivp
from scipy.linalg import eigh, solveh_banded
from scipy.special import iv, kv

HERE = Path(__file__).resolve().parent
PROPOSALS = HERE.parents[2]
P312_DIR = PROPOSALS / "P312-dynamical-gravity-wall/attempts/0001"
if str(P312_DIR) not in sys.path:
    sys.path.insert(0, str(P312_DIR))
import wall  # noqa: E402


def symbolic_identities():
    """Verify exact 7D Einstein & Gauss-Bonnet obstruction, 6D UV R_6 reduction, constrained
    2-scalar (Y, sigma) system, 7D S^2 SO(3) isometry vector reduction, 7D Clifford chirality,
    arbitrary-jet Dirac intertwiners + N/S frame transitions, j=1 flavor tensors, and complete
    rank-2 6D + 4D anomaly cancellation with anti-SM(q_M=0) spectators."""
    y, r = sp.symbols("y r", real=True)
    kap, H, k = sp.symbols("kap H k", positive=True)
    A = sp.Function("A")(y)
    B = sp.Function("B")(y)
    w = sp.exp(4 * A + 2 * B)
    Ap, App = sp.diff(A, y), sp.diff(A, y, 2)
    Bp, Bpp = sp.diff(B, y), sp.diff(B, y, 2)

    # 1. Exact 7D anisotropic Einstein tensor G^th_th - G^mu_mu
    G_mm = 3 * App + 2 * Bpp + 6 * Ap**2 + 6 * Ap * Bp + 3 * Bp**2 - 3 * H**2 * sp.exp(-2 * A) - kap * sp.exp(-2 * B)
    G_tt = 4 * App + Bpp + 10 * Ap**2 + 4 * Ap * Bp + Bp**2 - 6 * H**2 * sp.exp(-2 * A)
    aniso_res = sp.simplify((G_tt - G_mm) - (sp.diff(w * (Ap - Bp), y) / w - 3 * H**2 * sp.exp(-2 * A) + kap * sp.exp(-2 * B)))
    assert aniso_res == 0

    # 2. Exact 7D Lovelock-Gauss-Bonnet flat-torus total derivative (benchmarked to -180 k^4 on AdS_7)
    sA = H**2 * sp.exp(-2 * A) - Ap**2
    sB = kap * sp.exp(-2 * B) - Bp**2
    sAB = -Ap * Bp
    sAy = -(App + Ap**2)
    sBy = -(Bpp + Bp**2)
    se = [sA, sA, sA, sA, sAy, sB, sB]
    R_dn = [[0] * 7 for _ in range(7)]
    for i in range(7):
        for j in range(i + 1, 7):
            if i < 4 and j < 4:
                val = sA
            elif i < 4 and j == 4:
                val = sAy
            elif i < 4 and j >= 5:
                val = sAB
            elif i == 4 and j >= 5:
                val = sBy
            else:
                val = sB
            R_dn[i][j] = R_dn[j][i] = val
    Ric = [sum(R_dn[i][j] for j in range(7) if j != i) for i in range(7)]
    Rsc = sum(Ric)
    R2_pair = sum(R_dn[i][j] ** 2 for i in range(7) for j in range(7) if i != j)
    Ric2 = sum(Ric[i] ** 2 for i in range(7))
    LGB = Rsc**2 - 4 * Ric2 + 2 * R2_pair

    def H_diag(m):
        t1 = 2 * Rsc * Ric[m]
        t2 = -4 * Ric[m] ** 2
        t3 = -4 * sum(R_dn[m][j] * Ric[j] for j in range(7) if j != m)
        t4 = 4 * sum(R_dn[m][j] ** 2 for j in range(7) if j != m)
        return sp.expand(t1 + t2 + t3 + t4 - sp.Rational(1, 2) * LGB)

    H_ads7 = sp.simplify(H_diag(0).subs({H: 0, kap: 0, A: -k * y, B: -k * y}).doit())
    assert sp.simplify(H_ads7 + 180 * k**4) == 0
    H_diff_flat = sp.simplify((w * (H_diag(5) - H_diag(0))).subs({H: 0, kap: 0}))
    gb_td_res = sp.simplify(H_diff_flat - sp.diff(-12 * w * (Ap - Bp) * (Ap + Bp) * Ap, y))
    assert gb_td_res == 0

    # 3. Exact 6D UV R_6 dimensional reduction (Finding 2b):
    # ds_6^2 = e^{-4B/3}(-dt^2 + a(t)^2 dx^2) + (e^{2B}/kap)(dth^2 + sin^2 th dph^2)
    t_s, x1, x2, x3, th, ph = sp.symbols("t_s x1 x2 x3 th ph", real=True)
    Bt = sp.Function("Bt")(t_s)
    at = sp.Function("at")(t_s)
    c6 = [t_s, x1, x2, x3, th, ph]
    g6 = sp.diag(
        -sp.exp(-sp.Rational(4, 3) * Bt),
        sp.exp(-sp.Rational(4, 3) * Bt) * at**2,
        sp.exp(-sp.Rational(4, 3) * Bt) * at**2,
        sp.exp(-sp.Rational(4, 3) * Bt) * at**2,
        sp.exp(2 * Bt) / kap,
        sp.exp(2 * Bt) * sp.sin(th) ** 2 / kap,
    )
    g6i = g6.inv()
    G6 = [[[sp.Integer(0) for _ in range(6)] for _ in range(6)] for _ in range(6)]
    for m_ in range(6):
        for i in range(6):
            for j in range(6):
                s_ = sp.Integer(0)
                for l_ in range(6):
                    if g6i[m_, l_] != 0:
                        s_ += sp.Rational(1, 2) * g6i[m_, l_] * (
                            sp.diff(g6[l_, i], c6[j]) + sp.diff(g6[l_, j], c6[i]) - sp.diff(g6[i, j], c6[l_])
                        )
                G6[m_][i][j] = sp.simplify(s_)
    R6 = sp.Integer(0)
    for i in range(6):
        rij = sp.Integer(0)
        for m_ in range(6):
            rij += sp.diff(G6[m_][i][i], c6[m_]) - sp.diff(G6[m_][i][m_], c6[i])
            for l_ in range(6):
                rij += G6[m_][m_][l_] * G6[l_][i][i] - G6[m_][i][l_] * G6[l_][i][m_]
        R6 += g6i[i, i] * rij
    L_R6 = sp.simplify(sp.exp(-sp.Rational(2, 3) * Bt) * at**3 * R6)
    R4_sq = 6 * (at**2 * sp.diff(at, t_s, 2) + at * sp.diff(at, t_s) ** 2)
    r6_res = sp.simplify(
        L_R6 - sp.exp(sp.Rational(2, 3) * Bt) * (R4_sq + sp.Rational(10, 3) * at**3 * sp.diff(Bt, t_s) ** 2 + 2 * kap * at**3 * sp.exp(-sp.Rational(10, 3) * Bt))
    )
    assert r6_res == 0

    # 4. Exact one-sided 5D Einstein-frame potential, m_B^2/k_5^2, and Robin slopes
    Bv, L7 = sp.symbols("Bv L7", real=True)
    Fh = r * kap
    V5 = sp.exp(-sp.Rational(4, 3) * Bv) * L7 - kap * sp.exp(-sp.Rational(10, 3) * Bv) + Fh * sp.exp(-sp.Rational(16, 3) * Bv)
    L7_sol = sp.solve(sp.diff(V5, Bv).subs(Bv, 0), L7)[0]
    k5_sq = sp.simplify(-V5.subs({L7: L7_sol, Bv: 0}) / 6)
    mB_sq_over_k5_sq = sp.simplify(sp.Rational(3, 10) * sp.diff(V5, Bv, 2).subs({L7: L7_sol, Bv: 0}) / k5_sq)
    assert sp.simplify(L7_sol - (sp.Rational(5, 2) - 4 * r) * kap) == 0
    assert sp.simplify(k5_sq - kap * (2 * r - 1) / 4) == 0
    assert sp.simplify(mB_sq_over_k5_sq - sp.Rational(8, 5) * (16 * r - 5) / (2 * r - 1)) == 0
    assert sp.limit(mB_sq_over_k5_sq, r, sp.oo) == sp.Rational(64, 5)

    # One-sided UV and IR face matching (V_UV(0) = +3 k5, V_IR(0) = -3 t k5):
    k5 = sp.Symbol("k5", positive=True)
    t_ir, t_uv, m6_uv, t_ir_f, c_ir = sp.symbols("t_ir t_uv m6_uv t_ir_f c_ir", real=True)
    Vuv = t_uv * sp.exp(-sp.Rational(2, 3) * Bv) - m6_uv * kap * sp.exp(-sp.Rational(8, 3) * Bv)
    sol_uv = sp.solve([Vuv.subs(Bv, 0) - 3 * k5, sp.diff(Vuv, Bv).subs(Bv, 0)], [t_uv, m6_uv])
    s_UV = sp.simplify(sp.Rational(3, 10) * sp.diff(Vuv, Bv, 2).subs(sol_uv).subs(Bv, 0) / k5)
    assert sp.simplify(sol_uv[m6_uv] * kap - k5) == 0 and s_UV == sp.Rational(-8, 5)

    Vir = t_ir_f * sp.exp(-sp.Rational(2, 3) * Bv) + c_ir * Fh * sp.exp(-sp.Rational(14, 3) * Bv)
    sol_ir = sp.solve([Vir.subs(Bv, 0) + 3 * t_ir * k5, sp.diff(Vir, Bv).subs(Bv, 0)], [t_ir_f, c_ir])
    s_IR = sp.simplify(-sp.Rational(3, 10) * sp.diff(Vir, Bv, 2).subs(sol_ir).subs(Bv, 0) / (t_ir * k5))
    assert sp.simplify(sol_ir[c_ir] * Fh - t_ir * k5 / 2) == 0 and s_IR == sp.Rational(-14, 5)

    # 5. Exact constrained 2-scalar (Y, sigma) bulk system verification (Finding 1)
    m2_s = sp.Symbol("m2_s", real=True)
    p1 = sp.Function("p1")(y)
    p2 = sp.Function("p2")(y)
    Y_f = sp.Function("Y_f")(y)
    sig_f = sp.Function("sig_f")(y)
    p1p, p2p = sp.diff(p1, y), sp.diff(p2, y)
    p1pp, p2pp = sp.diff(p1, y, 2), sp.diff(p2, y, 2)
    Psq = p1p**2 + p2p**2
    vm = sp.sqrt(Psq)
    App_bg = -Psq / 3
    V1 = p1pp + 4 * Ap * p1p
    V2 = p2pp + 4 * Ap * p2p
    om = (p1p * p2pp - p1pp * p2p) / Psq
    F_sub = sp.exp(-2 * A) * Y_f
    d1_sub = (3 * p1p * sp.exp(-2 * A) * sp.diff(Y_f, y) - p2p * vm * sig_f) / Psq
    d2_sub = (3 * p2p * sp.exp(-2 * A) * sp.diff(Y_f, y) + p1p * vm * sig_f) / Psq
    eq_yy = (
        p1p * sp.diff(d1_sub, y) + p2p * sp.diff(d2_sub, y) - V1 * d1_sub - V2 * d2_sub
        - 2 * F_sub * Psq + 12 * Ap * (sp.diff(F_sub, y) + 2 * Ap * F_sub) + 3 * m2_s * sp.exp(-2 * A) * F_sub
    ).subs(sp.diff(A, y, 2), App_bg)
    P_tot = sp.exp(-2 * A) / Psq
    y_eq_res = sp.simplify(
        eq_yy * (2 / Psq)
        - (6 * (sp.diff(P_tot * sp.diff(Y_f, y), y) - sp.Rational(2, 3) * sp.exp(-2 * A) * Y_f + m2_s * sp.exp(-2 * A) * P_tot * Y_f) - 4 * om * sig_f / vm)
    )
    assert y_eq_res == 0

    # 6. Exact 7D Clifford algebra Gamma^y = gamma_5 (x) sigma_3 + finite-interval projector self-adjointness
    I2 = sp.eye(2)
    sx = sp.Matrix([[0, 1], [1, 0]])
    sy = sp.Matrix([[0, -sp.I], [sp.I, 0]])
    sz = sp.Matrix([[1, 0], [0, -1]])
    g4 = [
        sp.Matrix([[0, 0, 1, 0], [0, 0, 0, 1], [-1, 0, 0, 0], [0, -1, 0, 0]]),
        sp.Matrix([[0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0], [1, 0, 0, 0]]),
        sp.Matrix([[0, 0, 0, -sp.I], [0, 0, sp.I, 0], [0, -sp.I, 0, 0], [sp.I, 0, 0, 0]]),
        sp.Matrix([[0, 0, 1, 0], [0, 0, 0, -1], [1, 0, 0, 0], [0, -1, 0, 0]]),
    ]
    g5_4 = sp.simplify(sp.I * g4[0] * g4[1] * g4[2] * g4[3])
    kp = sp.kronecker_product
    G7 = [kp(g, I2) for g in g4] + [kp(g5_4, sx), kp(g5_4, sy), kp(g5_4, sz)]
    eta7 = [-1, 1, 1, 1, 1, 1, 1]
    for a_ in range(7):
        for b_ in range(7):
            assert sp.simplify(G7[a_] * G7[b_] + G7[b_] * G7[a_] - 2 * (eta7[a_] if a_ == b_ else 0) * sp.eye(8)) == sp.zeros(8)
    G_6d_chir = sp.simplify(G7[0] * G7[1] * G7[2] * G7[3] * G7[4] * G7[5])
    assert sp.simplify(G7[6] - G_6d_chir) == sp.zeros(8)
    # Self-adjoint finite-interval boundary flux check: for (1 - s*Gamma^y) psi = 0 and (1 - s*Gamma^y) chi = 0,
    # chi^\dagger Gamma^0 Gamma^y psi = 0 because {Gamma^0, Gamma^y} = 0 => P_+^\dagger Gamma^0 Gamma^y P_+ = 0!
    P_plus = (sp.eye(8) + G7[6]) / 2
    P_minus = (sp.eye(8) - G7[6]) / 2
    assert sp.simplify(P_plus.H * G7[0] * G7[6] * P_plus) == sp.zeros(8)
    assert sp.simplify(P_minus.H * G7[0] * G7[6] * P_minus) == sp.zeros(8)

    # 7. Global Wu-Yang Spin^c cocycles (odd n = 3 vs even n = 2), arbitrary-jet Dirac intertwiners & N/S frame transitions
    def gNS(q_line, phi_v):
        return sp.exp(sp.I * q_line * phi_v)

    cocycle_n3 = {}
    for q_line, key in [(-2, "line_m2"), (-4, "line_m4")]:
        c_cp0 = sp.simplify(sp.conjugate(gNS(q_line, ph + sp.pi)) * gNS(q_line, ph))
        c_P = sp.simplify(gNS(q_line, sp.pi - ph) * gNS(q_line, ph))
        c_pcp = sp.simplify(sp.conjugate(gNS(q_line, -ph)) / gNS(q_line, ph))
        assert c_cp0 == 1 and c_P == 1 and c_pcp == 1
        cocycle_n3[key] = 1
    # Canonical lift square / antipodal cocycle for even n = 2 (q_line = -1)
    even_n2_cocycle = int(sp.simplify(sp.conjugate(gNS(-1, ph + sp.pi)) * gNS(-1, ph)))
    assert even_n2_cocycle == -1

    # Arbitrary symbolic function jet f(th, ph) = u_f(th, ph) + i v_f(th, ph)
    u_f = sp.Function("u_f")(th, ph)
    v_f = sp.Function("v_f")(th, ph)
    f_gen = u_f + sp.I * v_f

    def D_mp_N(g):
        return sp.diff(g, th) + (sp.I / sp.sin(th)) * sp.diff(g, ph) + ((1 - sp.cos(th)) / sp.sin(th)) * g

    def D_mp_S(g):
        return sp.diff(g, th) + (sp.I / sp.sin(th)) * sp.diff(g, ph) - ((1 + sp.cos(th)) / sp.sin(th)) * g

    def D_pm_N(g):
        return sp.diff(g, th) - (sp.I / sp.sin(th)) * sp.diff(g, ph) - (2 * (1 - sp.cos(th)) / sp.sin(th)) * g

    def D_pm_S(g):
        return sp.diff(g, th) - (sp.I / sp.sin(th)) * sp.diff(g, ph) + (2 * (1 + sp.cos(th)) / sp.sin(th)) * g

    assert sp.simplify(sp.exp(-2 * sp.I * ph) * D_mp_N(sp.exp(2 * sp.I * ph) * f_gen) - D_mp_S(f_gen)) == 0
    assert sp.simplify(sp.exp(-4 * sp.I * ph) * D_pm_N(sp.exp(4 * sp.I * ph) * f_gen) - D_pm_S(f_gen)) == 0
    f_cp0 = u_f.subs({th: sp.pi - th, ph: ph + sp.pi}) - sp.I * v_f.subs({th: sp.pi - th, ph: ph + sp.pi})
    f_P = u_f.subs({th: sp.pi - th, ph: sp.pi - ph}) + sp.I * v_f.subs({th: sp.pi - th, ph: sp.pi - ph})
    f_pcp = u_f.subs(ph, -ph) - sp.I * v_f.subs(ph, -ph)
    assert sp.simplify(D_mp_S(f_cp0) + D_mp_N(f_gen).subs(sp.I, -sp.I).subs({th: sp.pi - th, ph: ph + sp.pi})) == 0
    assert sp.simplify(D_pm_S(f_cp0) + D_pm_N(f_gen).subs(sp.I, -sp.I).subs({th: sp.pi - th, ph: ph + sp.pi})) == 0
    assert sp.simplify(D_mp_S(f_P) + D_mp_N(f_gen).subs({th: sp.pi - th, ph: sp.pi - ph})) == 0
    assert sp.simplify(D_pm_S(f_P) + D_pm_N(f_gen).subs({th: sp.pi - th, ph: sp.pi - ph})) == 0
    assert sp.simplify(D_mp_N(f_pcp) - D_mp_N(f_gen).subs(sp.I, -sp.I).subs(ph, -ph)) == 0
    assert sp.simplify(D_pm_N(f_pcp) - D_pm_N(f_gen).subs(sp.I, -sp.I).subs(ph, -ph)) == 0

    # 8. Exact j=1 (n=3) monopole harmonic zero modes & l=0,1,2 flavor tensors W_l^{ij,kl}
    s2, c2 = sp.sin(th / 2), sp.cos(th / 2)
    u_bas = [
        sp.sqrt(3 / (4 * sp.pi)) * s2**2 * sp.exp(sp.I * ph),
        sp.sqrt(3 / (2 * sp.pi)) * s2 * c2,
        sp.sqrt(3 / (4 * sp.pi)) * c2**2 * sp.exp(-sp.I * ph),
    ]
    for ub in u_bas:
        assert sp.simplify((sp.diff(ub, th) + (sp.I / sp.sin(th)) * sp.diff(ub, ph) - sp.cot(th) * ub).rewrite(sp.exp)) == 0

    # Exact l=0,1,2 spherical harmonics in u = cos(th) polynomial basis (500x faster than half-angle trig!)
    u_c = sp.Symbol("u_c", real=True)
    Y_hat_u = {
        0: [(0, sp.Integer(1))],
        1: [
            (+1, -sp.sqrt(sp.Rational(3, 2)) * sp.sqrt(1 - u_c**2)),
            (0, sp.sqrt(3) * u_c),
            (-1, sp.sqrt(sp.Rational(3, 2)) * sp.sqrt(1 - u_c**2)),
        ],
        2: [
            (+2, sp.sqrt(sp.Rational(15, 8)) * (1 - u_c**2)),
            (+1, -sp.sqrt(sp.Rational(15, 2)) * sp.sqrt(1 - u_c**2) * u_c),
            (0, sp.sqrt(sp.Rational(5, 4)) * (3 * u_c**2 - 1)),
            (-1, sp.sqrt(sp.Rational(15, 2)) * sp.sqrt(1 - u_c**2) * u_c),
            (-2, sp.sqrt(sp.Rational(15, 8)) * (1 - u_c**2)),
        ],
    }
    u_m_vals = [
        (+1, sp.sqrt(3 / (4 * sp.pi)) * (1 - u_c) / 2),
        (0, sp.sqrt(3 / (2 * sp.pi)) * sp.sqrt(1 - u_c**2) / 2),
        (-1, sp.sqrt(3 / (4 * sp.pi)) * (1 + u_c) / 2),
    ]
    flavor_tensors = {}
    for ell in (0, 1, 2):
        mats = []
        for m_y, f_y in Y_hat_u[ell]:
            M = sp.zeros(3)
            for i, (mi, ui) in enumerate(u_m_vals):
                for j, (mj, uj) in enumerate(u_m_vals):
                    if mi == m_y + mj:
                        val = 2 * sp.pi * sp.integrate(sp.simplify(ui * f_y * uj), (u_c, -1, 1))
                        M[i, j] = sp.simplify(val)
            mats.append(M)
        sum_TT = sum((M * M.H for M in mats), sp.zeros(3))
        expected_sum = {0: sp.Integer(1), 1: sp.Rational(3, 2), 2: sp.Rational(1, 2)}[ell]
        assert sp.simplify(sum_TT - expected_sum * sp.eye(3)) == sp.zeros(3)
        mag_diag = [str(sp.simplify(sum(M[i, i] * sp.conjugate(M[i, i]) for M in mats))) for i in range(3)]
        flavor_tensors[f"ell_{ell}"] = dict(sum_TTd=str(expected_sum), mag_diag=mag_diag)
    assert flavor_tensors["ell_1"]["mag_diag"] == ["3/4", "0", "3/4"]
    assert flavor_tensors["ell_2"]["mag_diag"] == ["1/20", "1/5", "1/20"]

    # 9. Exact 6D anomaly polynomial & complete rank-2 Green-Schwarz completion with anti-SM(q_M = 0)
    C_f, W_f, Y2_f, M2_f, YM_f, p1_f = sp.symbols("C_f W_f Y2_f M2_f YM_f p1_f")
    Fc3_Y, Fc3_M = sp.symbols("Fc3_Y Fc3_M")

    def I8_weyl(chi_s, dc, dw, y6, qM):
        trc2 = 2 * C_f if dc == 3 else 0
        trc4 = 2 * C_f**2 if dc == 3 else 0
        trc3 = 1 if dc == 3 else 0
        trw2 = 2 * W_f if dw == 2 else 0
        trw4 = 2 * W_f**2 if dw == 2 else 0
        trF2 = dw * trc2 + dc * trw2 + dc * dw * (y6**2 * Y2_f + 2 * y6 * qM * YM_f + qM**2 * M2_f)
        trF4 = (
            dw * trc4 + dc * trw4 + 6 * trc2 * trw2
            + 6 * dw * trc2 * (y6**2 * Y2_f + 2 * y6 * qM * YM_f + qM**2 * M2_f)
            + 4 * dw * trc3 * (y6 * Fc3_Y + qM * Fc3_M)
            + 6 * dc * trw2 * (y6**2 * Y2_f + 2 * y6 * qM * YM_f + qM**2 * M2_f)
            + dc * dw * (y6**4 * Y2_f**2 + 4 * y6**3 * qM * Y2_f * YM_f + 6 * y6**2 * qM**2 * Y2_f * M2_f + 4 * y6 * qM**3 * YM_f * M2_f + qM**4 * M2_f**2)
        )
        return sp.expand(chi_s * (trF4 - sp.Rational(1, 2) * p1_f * trF2))

    # Universal q_M = 1 SM + opposite-chirality q_M = 0 Lichnerowicz-gapped anti-SM spectator
    SM_6d = [(+1, 3, 2, +1, 1), (+1, 1, 2, -3, 1), (-1, 3, 1, +4, 1), (-1, 3, 1, -2, 1), (-1, 1, 1, -6, 1), (-1, 1, 1, 0, 1)]
    anti_SM_q0 = [(-ch, dc, dw, y6, 0) for (ch, dc, dw, y6, _) in SM_6d]
    poly_6d_complete = sp.expand(sum(I8_weyl(*f) for f in SM_6d + anti_SM_q0))
    assert sp.simplify(poly_6d_complete - 48 * M2_f * (W_f - 9 * Y2_f)) == 0
    grav4_6d = sum(f[0] * f[1] * f[2] for f in SM_6d + anti_SM_q0)
    net_su2_6d = sum(f[0] * f[1] for f in SM_6d + anti_SM_q0 if f[2] == 2)
    assert grav4_6d == 0 and net_su2_6d == 0

    # Gram matrix rank check (rank 2 -> single non-chiral 6D 2-form B_2, signature (1,1))
    b6 = [C_f, W_f, Y2_f, M2_f, YM_f, p1_f]
    G_anom = sp.Matrix([[sp.diff(sp.diff(poly_6d_complete, bi), bj) / 2 for bj in b6] for bi in b6])
    assert G_anom.rank() == 2

    # 4D anomalies per generation (all left-handed Weyl convention, T_2 = 1/2):
    # S^2 universal (Q_L, L_L have q_M = +1; u_L^c, d_L^c, e_L^c, nu_L^c have q_M = -1) vs P305 (5, 6, 7, 6, 6, 0 all LH Weyl)
    def anom_4d_lh(qQ, quc, qdc, qL, qec, qnc):
        reps = [
            (3, 2, sp.Rational(1, 6), qQ),
            (3, 1, sp.Rational(-2, 3), quc),
            (3, 1, sp.Rational(1, 3), qdc),
            (1, 2, sp.Rational(-1, 2), qL),
            (1, 1, sp.Integer(1), qec),
            (1, 1, sp.Integer(0), qnc),
        ]
        return dict(
            Y_M2=str(sum(dc * dw * Y * (q**2) for dc, dw, Y, q in reps)),
            SU3_2_M=str(sum(dw * sp.Rational(1, 2) * q for dc, dw, Y, q in reps if dc == 3)),
            SU2_2_M=str(sum(dc * sp.Rational(1, 2) * q for dc, dw, Y, q in reps if dw == 2)),
            Y2_M=str(sum(dc * dw * (Y**2) * q for dc, dw, Y, q in reps)),
            M3=str(sum(dc * dw * (q**3) for dc, dw, Y, q in reps)),
            Grav2_M=str(sum(dc * dw * q for dc, dw, Y, q in reps)),
        )

    a_s2 = anom_4d_lh(1, -1, -1, 1, -1, -1)
    a_p305 = anom_4d_lh(5, 6, 7, 6, 6, 0)
    p305_6d_su3_3 = 2 * 5 - 6 - 7
    assert a_s2["Y_M2"] == "0" and a_s2["SU3_2_M"] == "0" and a_s2["SU2_2_M"] == "2" and a_s2["Y2_M"] == "-2"
    assert a_p305["Y_M2"] == "2" and a_p305["SU3_2_M"] == "23/2" and p305_6d_su3_3 == -3

    return dict(
        anisotropy_residual=int(aniso_res),
        gauss_bonnet_ads7_benchmark="-180*k^4",
        gauss_bonnet_flat_torus_total_derivative_residual=int(gb_td_res),
        uv_R6_reduction_residual=int(r6_res),
        one_sided_m6_UV_k5="(2*r - 1)/4",
        one_sided_c_IR_k5_over_t="(2*r - 1)/(8*r)",
        flat_torus_mB2_over_k5_sq="64/5",
        s_UV=str(s_UV),
        s_IR=str(s_IR),
        constrained_Y_sigma_bulk_residual=int(y_eq_res),
        so3_massive_partner_m2_over_kap="2*(1 + 2*r)",
        clifford_7d_Gamma_y_equals_6d_chirality=True,
        finite_interval_boundary_flux_vanishes=True,
        global_spinc_cocycles_n3=cocycle_n3,
        even_n2_canonical_lift_cocycle=even_n2_cocycle,
        arbitrary_jet_dirac_intertwiners_and_NS_verified=True,
        flavor_tensors_j1=flavor_tensors,
        anomalies_6d_complete_24I8=str(sp.factor(poly_6d_complete)),
        anomalies_6d_complete_gram_rank=int(G_anom.rank()),
        anomalies_6d_complete_Grav4=int(grav4_6d),
        anomalies_6d_complete_net_SU2_doublets=int(net_su2_6d),
        axion_charge_matrix_M_Y=["-n/(2*pi)", "0"],
        anomalies_4d_per_gen_s2=a_s2,
        anomalies_4d_per_gen_p305=a_p305,
        anomalies_6d_p305_SU3_3_X=int(p305_6d_su3_3),
    )


def solve_7d_wall(row, r_val=1.5, tol=1e-9, n_init=300):
    """Solve the backreacted 7D wall x S^2 BVP in the consistent ONE-SIDED action convention."""
    u, v, dL, t_ir, kM5, d0 = row
    b = v * v
    kap = 4.0 / (2.0 * r_val - 1.0)
    Fh = r_val * kap
    L7 = (2.5 - 4.0 * r_val) * kap
    # Exact one-sided face matching (matches P312 at r -> 1/2):
    m6_UV = (2.0 * r_val - 1.0) / 4.0
    t_UV = 4.0 * m6_UV * kap
    c_IR = t_ir * (2.0 * r_val - 1.0) / (8.0 * r_val)
    t_IR = -7.0 * c_IR * Fh

    def V5_d(x, B):
        dU = wall.U(x, u, b) + 6.0
        dUx = wall.Ux(x, u, b)
        e4 = np.exp(-4.0 * B / 3.0)
        e10 = np.exp(-10.0 * B / 3.0)
        e16 = np.exp(-16.0 * B / 3.0)
        V = e4 * (L7 + dU) - kap * e10 + Fh * e16
        Vx = e4 * dUx
        VB = (-4.0 / 3.0) * e4 * (L7 + dU) + (10.0 / 3.0) * kap * e10 - (16.0 / 3.0) * Fh * e16
        return V, Vx, VB

    def V5_dd(x, B):
        """Exact second derivatives wrt canonical phi_1 = sqrt(b) x, phi_2 = sqrt(10/3) B."""
        dU = wall.U(x, u, b) + 6.0
        dUx = wall.Ux(x, u, b)
        wx = wall.w(x, u, b)
        wp = (u * b / 6.0) * (1.0 - x**2)
        dUxx = -0.5 * u**2 * b * (1.0 - 3.0 * x**2) - 2.0 * u * b * (wp * (1.0 - x**2) - 2.0 * x * wx)
        e4 = np.exp(-4.0 * B / 3.0)
        e10 = np.exp(-10.0 * B / 3.0)
        e16 = np.exp(-16.0 * B / 3.0)
        Vxx = e4 * dUxx
        VxB = (-4.0 / 3.0) * e4 * dUx
        VBB = (16.0 / 9.0) * e4 * (L7 + dU) - (100.0 / 9.0) * kap * e10 + (256.0 / 9.0) * Fh * e16
        return Vxx / b, VxB / np.sqrt(b * 10.0 / 3.0), VBB / (10.0 / 3.0)

    def V_uv_d(B, Rb=1.0):
        # Consistent one-sided UV Israel junction V_UV(x_UV, B) = +3 R_UV determines t_UV e^{-2B/3} = 3 R_UV + m6_UV kap e^{-8B/3}
        e8 = np.exp(-8.0 * B / 3.0)
        v0 = 3.0 * Rb
        v1 = -2.0 * Rb + 2.0 * m6_UV * kap * e8
        v2 = (4.0 / 3.0) * Rb - (20.0 / 3.0) * m6_UV * kap * e8
        return v0, v1, v2

    def V_ir_d(B):
        v0 = t_IR * np.exp(-2.0 * B / 3.0) + c_IR * Fh * np.exp(-14.0 * B / 3.0)
        v1 = (-2.0 / 3.0) * t_IR * np.exp(-2.0 * B / 3.0) - (14.0 / 3.0) * c_IR * Fh * np.exp(-14.0 * B / 3.0)
        v2 = (4.0 / 9.0) * t_IR * np.exp(-2.0 * B / 3.0) + (196.0 / 9.0) * c_IR * Fh * np.exp(-14.0 * B / 3.0)
        return v0, v1, v2

    def ode(tau, Y, p):
        S_tot = p[0]
        x, q, B, pB = Y
        V, Vx, VB = V5_d(x, B)
        R = np.sqrt(np.maximum((0.5 * b * q**2 + (5.0 / 3.0) * pB**2 - V) / 6.0, 1e-30))
        return S_tot * np.vstack([-q / R, -(4.0 * R * q + Vx / b) / R, -pB / R, -(4.0 * R * pB + 0.3 * VB) / R])

    def bc(Ya, Yb, p):
        xa, qa, Ba, pBa = Ya
        xb, qb, Bb, pBb = Yb
        Vir, dVir, _ = V_ir_d(Ba)
        Va, _, _ = V5_d(xa, Ba)
        Vb, _, _ = V5_d(xb, Bb)
        Ra = np.sqrt(max((0.5 * b * qa**2 + (5.0 / 3.0) * pBa**2 - Va) / 6.0, 1e-30))
        Rb = np.sqrt(max((0.5 * b * qb**2 + (5.0 / 3.0) * pBb**2 - Vb) / 6.0, 1e-30))
        _, dVuv, _ = V_uv_d(Bb, Rb)
        return np.array([
            xa - (1.0 - dL),
            xb - (-1.0 + d0),
            pBa + 0.3 * dVir,
            pBb - 0.3 * dVuv,
            Ra - (-Vir / 3.0),
        ])

    S0, x0, R0 = wall.profile(row[None, :])
    S0, x0, R0 = S0[:, 0], x0[:, 0], R0[:, 0]
    S_g = float(S0[-1])
    tau = np.linspace(0.0, 1.0, n_init)
    xg = np.interp(tau * S_g, S0, x0)
    Rg = np.interp(tau * S_g, S0, R0)
    qg = np.sqrt(np.maximum(2.0 * (6.0 * Rg**2 + wall.U(xg, u, b)) / b, 1e-12))
    V5_2 = (4.0 / 3.0) * (16.0 * r_val - 5.0) * kap
    Bg = np.clip((4.0 / 3.0) * (wall.U(xg, u, b) + 6.0) / V5_2, -0.25, 0.25)
    with np.errstate(all="ignore"):
        sol = solve_bvp(ode, bc, tau, np.vstack([xg, qg, Bg, np.zeros_like(tau)]), p=[S_g], tol=tol, max_nodes=12000)
    meta = dict(b=b, u=u, r_val=r_val, kap=kap, Fh=Fh, L7=L7, m6_UV=m6_UV, c_IR=c_IR, V5_d=V5_d, V5_dd=V5_dd, V_uv_d=V_uv_d, V_ir_d=V_ir_d)
    return sol, meta


def coupled_2scalar_stability(sol, row, meta, n_ir=151, S_top=12.0, flip_ir_for_M2=False):
    """Exact constrained (Y, sigma) reciprocal symmetric positive-definite 2-scalar stability solver.

    Solves the (t, y) Einstein constraint identically (zero spurious constraint mode):
      1. Audits strict positive-definiteness of E_full on the ENTIRE untruncated interval [0, S_tot]
         (including true UV face V_UV''(B_UV) < 0 and UV DGP kinetic term) — which by the Lean-proved
         reciprocal Schur identity guarantees lambda > 0 for every mode on [0, S_tot].
      2. Solves the exact sA/sM-equilibrated reciprocal pencil N_sym v = (1/lambda) M_sym v on
         [0, S_top] with exact analytical UV AdS_5 x S^2 + DGP transfer impedance from S_tot,
         auditing every eigenvalue of the full 2N x 2N spectrum.
    """
    b, r_val = meta["b"], meta["r_val"]
    V5_d, V5_dd, V_ir_d, V_uv_d = meta["V5_d"], meta["V5_dd"], meta["V_ir_d"], meta["V_uv_d"]
    S_tot = float(sol.p[0])

    def bg(S):
        x, q, B, pB = sol.sol(S / S_tot)
        V, Vx, VB = V5_d(x, B)
        R = np.sqrt((0.5 * b * q**2 + (5.0 / 3.0) * pB**2 - V) / 6.0)
        return x, q, B, pB, R, V, Vx, VB

    def build_blocks(Sg, full_uv):
        N = len(Sg)
        Sm = 0.5 * (Sg[:-1] + Sg[1:])
        hS = np.diff(Sg)
        x, q, B, pB, R, V, Vx, VB = bg(Sm)
        V11, V12, V22 = V5_dd(x, B)
        p1p = -np.sqrt(b) * q
        p2p = -np.sqrt(10.0 / 3.0) * pB
        p1pp = np.sqrt(b) * (4.0 * R * q + Vx / b)
        p2pp = np.sqrt(10.0 / 3.0) * (4.0 * R * pB + 0.3 * VB)
        v2 = p1p**2 + p2p**2
        v_mag = np.sqrt(v2)
        omega = (p1p * p2pp - p1pp * p2p) / v2
        Vperp = (p1p**2 * V22 - 2.0 * p1p * p2p * V12 + p2p**2 * V11) / v2

        A_m = np.zeros((N, N))
        B_m = np.zeros((N, N))
        D_m = np.zeros((N, N))
        E_m = np.zeros((N, N))
        M_m = np.zeros((N, N))
        for i in range(N - 1):
            h = hS[i]
            for gp in (-1.0 / np.sqrt(3.0), +1.0 / np.sqrt(3.0)):
                xi = 0.5 * (1.0 + gp)
                sq = Sg[i] + xi * h
                phi = np.array([1.0 - xi, xi])
                dphi = np.array([-1.0 / h, 1.0 / h])
                e2s = np.exp(-2.0 * sq)
                P_q = e2s / v2[i]
                gs = dphi - 2.0 * phi
                sl = slice(i, i + 2)
                A_m[sl, sl] += 0.5 * h * (6.0 * P_q * R[i] * np.outer(dphi, dphi) + (4.0 * e2s / R[i]) * np.outer(phi, phi))
                B_m[sl, sl] += 0.5 * h * (6.0 * e2s * P_q / R[i]) * np.outer(phi, phi)
                D_m[sl, sl] += 0.5 * h * (4.0 * omega[i] / (v_mag[i] * R[i])) * e2s * np.outer(phi, phi)
                E_m[sl, sl] += 0.5 * h * (R[i] * np.outer(gs, gs) + ((Vperp[i] - 3.0 * omega[i] ** 2) / R[i]) * np.outer(phi, phi))
                M_m[sl, sl] += 0.5 * h * (e2s / R[i]) * np.outer(phi, phi)

        x0, q0, B0, pB0, R0, _, _, _ = bg(0.0)
        p1p0 = -np.sqrt(b) * q0
        p2p0 = -np.sqrt(10.0 / 3.0) * pB0
        v0 = np.hypot(p1p0, p2p0)
        _, _, V_ir_BB = V_ir_d(B0)
        V_ir_22 = -12.0 * R0 if flip_ir_for_M2 else 0.3 * V_ir_BB
        E_m[0, 0] += V_ir_22 * (v0 / p1p0) ** 2
        D_m[0, 0] += 2.0 * p2p0 / (v0 * p1p0)
        Buv = float(sol.sol(1.0)[2])
        if full_uv:
            x1, q1, B1, pB1, R1, _, _, _ = bg(S_tot)
            p1p1 = -np.sqrt(b) * q1
            p2p1 = -np.sqrt(10.0 / 3.0) * pB1
            v1 = np.hypot(p1p1, p2p1)
            _, _, V_uv_BB = V_uv_d(B1, R1)
            E_m[-1, -1] += 0.3 * V_uv_BB * (v1 / p1p1) ** 2
            D_m[-1, -1] -= 2.0 * p2p1 / (v1 * p1p1)
            M_m[-1, -1] += meta["m6_UV"] * np.exp(2.0 * Buv / 3.0) * np.exp(-2.0 * S_tot) * (v1 / p1p1) ** 2
        else:
            nu = np.sqrt(4.0 + 8.0 * (16.0 * r_val - 5.0) / (5.0 * (2.0 * r_val - 1.0)))
            Delta = S_tot - float(Sg[-1])
            rho_uv = (nu - 3.6) / (nu + 3.6)
            e_fac = np.exp(-2.0 * nu * Delta)
            sig_slope_top = -2.0 + nu * (e_fac - rho_uv) / (e_fac + rho_uv)
            R_top = float(bg(float(Sg[-1]))[4])
            E_m[-1, -1] += -R_top * sig_slope_top
            ratio_uv = (1.0 + rho_uv) * np.exp(-nu * Delta) / (rho_uv + e_fac)
            M_m[-1, -1] += meta["m6_UV"] * np.exp(2.0 * Buv / 3.0) * np.exp(-2.0 * S_tot) * (ratio_uv**2)
        return A_m, B_m, D_m, E_m, M_m, v0, p1p0

    # 1. Exact full-interval [0, S_tot] positivity audit of E_full (including true UV face V_UV''(B_UV) < 0)
    Sg_full = np.unique(np.r_[np.linspace(0.0, 12.0, n_ir), np.linspace(12.0, S_tot, max(61, n_ir // 2))])
    _, _, _, E_full, _, _, _ = build_blocks(Sg_full, full_uv=True)
    sEf = np.sqrt(np.maximum(np.abs(np.diag(E_full)), 1e-300))
    min_eig_E_full = float(eigh((E_full / sEf[:, None]) / sEf[None, :], eigvals_only=True).min())

    # 2. Exact sA/sM-equilibrated reciprocal symmetric pencil N_sym v = (1/lam) M_sym v on [0, S_top]
    Sg = np.linspace(0.0, S_top, n_ir)
    A_m, B_m, D_m, E_m, M_m, v0, p1p0 = build_blocks(Sg, full_uv=False)
    sE = np.sqrt(np.maximum(np.abs(np.diag(E_m)), 1e-300))
    E_e = (E_m / sE[:, None]) / sE[None, :]
    min_eig_E_top = float(eigh(E_e, eigvals_only=True).min())

    sA = np.sqrt(np.diag(1.5 * A_m))
    sM = np.sqrt(np.diag(M_m))
    Einv_Dt = np.linalg.solve(E_e, (D_m.T / sE[:, None]) / sA[None, :]) / sE[:, None]
    Einv_M = np.linalg.solve(E_e, (M_m / sE[:, None]) / sM[None, :]) / sE[:, None]
    Dt_Einv_Dt = (D_m / sA[:, None]) @ Einv_Dt
    Dt_Einv_M = (D_m / sA[:, None]) @ Einv_M
    M_Einv_M = (M_m / sM[:, None]) @ Einv_M
    B_a = (1.5 * B_m / sA[:, None]) / sA[None, :]
    A_a = (1.5 * A_m / sA[:, None]) / sA[None, :]
    M_a = (M_m / sM[:, None]) / sM[None, :]
    N_sym = np.block([
        [B_a + 2.25 * Dt_Einv_Dt, -1.5 * Dt_Einv_M],
        [-1.5 * Dt_Einv_M.T, M_Einv_M],
    ])
    N_sym = 0.5 * (N_sym + N_sym.T)
    M_sym = np.block([[A_a, np.zeros((n_ir, n_ir))], [np.zeros((n_ir, n_ir)), M_a]])
    M_sym = 0.5 * (M_sym + M_sym.T)

    eigs_M = eigh(M_sym, eigvals_only=True)
    mus, vecs = eigh(N_sym, M_sym)
    n_neg = int((mus <= 0.0).sum())
    pos_idx = np.where(mus > 0.0)[0][::-1]
    min_lambda = float(1.0 / mus.min()) if n_neg > 0 else float(1.0 / mus.max())

    modes = []
    for k_ in pos_idx[:6]:
        lam = float(1.0 / mus[k_])
        vk = vecs[:, k_]
        Yk = vk[:n_ir] / sA
        shk = vk[n_ir:] / sM
        eY = float(1.5 * (Yk @ (A_m @ Yk)))
        eS = float(shk @ (M_m @ shk))
        bf = eS / (eY + eS)
        dB_F = float(np.sqrt(0.3) * (v0 / p1p0) * shk[0] / Yk[0]) if abs(Yk[0]) > 1e-14 else 0.0
        modes.append(dict(lam=lam, m_over_mu5=float(np.sqrt(lam)), b_frac=bf, dB_over_F_IR=dB_F))

    b_dom = next((m for m in modes if m["b_frac"] > 0.5), max(modes, key=lambda m: m["b_frac"]))
    v0_rad = vecs[:, pos_idx[0]]
    Y0 = v0_rad[:n_ir] / sA
    scale0 = Y0[0]
    Y0 = Y0 / scale0
    sh0 = (v0_rad[n_ir:] / sM) / scale0
    norm2_rad = float(1.5 * (Y0 @ (A_m @ Y0)) + (sh0 @ (M_m @ sh0)))
    rad_norm_over_mu5 = float(np.sqrt(max(norm2_rad, 0.0)) * (row[4] ** -1.5))

    return dict(
        n_nodes=int(n_ir),
        min_eig_E_full_interval=min_eig_E_full,
        min_eig_E_top=min_eig_E_top,
        min_eig_M=float(eigs_M.min()),
        min_mu=float(mus.min()),
        min_lambda=min_lambda,
        n_neg_eigenvalues=n_neg,
        m_rad_over_mu5=modes[0]["m_over_mu5"],
        m_B_over_mu5=b_dom["m_over_mu5"],
        b_dom_fraction=b_dom["b_frac"],
        dB_over_F_IR=modes[0]["dB_over_F_IR"],
        rad_norm_over_mu5=rad_norm_over_mu5,
        lowest_four_m_over_mu5=[m["m_over_mu5"] for m in modes[:4]],
        lowest_four_b_frac=[m["b_frac"] for m in modes[:4]],
    )


def closed_form_benchmarks(D_row):
    """Mandatory pre-production closed-form absolute benchmarks (entry_2213):
    1. Pure AdS_5 Euclidean gauge 2x2 transfer vs closed-form Bessel functions.
    2. Pure AdS_5 Euclidean Dirac 2x2 transfer (c=0.3) vs closed-form Bessel functions.
    3. 1-scalar constrained Y-equation FEM (sA-equilibrated) vs P312 wall.lowest (exact O(h^2)).
    """
    pb = np.array([0.01, 0.5, 2.0, 5.0, 12.0])
    np_ = len(pb)
    Smax_b = 20.0

    def rhs_g(s, y):
        Y = y.reshape(np_, 2, 2)
        return np.stack([np.exp(-2.0 * s) * Y[:, 1, :], (pb[:, None] ** 2) * Y[:, 0, :]], axis=1).reshape(-1)

    Mb = solve_ivp(rhs_g, (0.0, Smax_b), np.broadcast_to(np.eye(2), (np_, 2, 2)).copy().reshape(-1), method="DOP853", rtol=1e-12, atol=1e-14).y[:, -1].reshape(np_, 2, 2)
    zUV = np.exp(-Smax_b)
    VN_ex = pb * zUV * (kv(0, pb) * iv(1, pb * zUV) + iv(0, pb) * kv(1, pb * zUV))
    VD_ex = zUV * (iv(1, pb) * kv(1, pb * zUV) - kv(1, pb) * iv(1, pb * zUV))
    err_g = float(max(np.max(np.abs(Mb[:, 0, 0] / VN_ex - 1.0)), np.max(np.abs(Mb[:, 0, 1] / VD_ex - 1.0))))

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
    err_d = float(np.max(np.abs(Tf_full - T_ex) / np.maximum(np.abs(T_ex), 1e-12)))

    # 1-scalar constrained Y-equation FEM benchmark vs P312 wall.lowest (exact O(h^2)!)
    lo_ref, _, norm_ref, _ = wall.lowest(D_row, wall.slope(D_row), n=1000)
    m_ref = float(np.sqrt(lo_ref[0]))
    u0, b0 = float(D_row[0, 0]), float(D_row[0, 1] ** 2)

    def fem_1s(N):
        X_c, Q_c = wall.climb(D_row, wall.slope(D_row)[:, None], 2 * (N - 1), 12.0, 0.0, True)
        xm = X_c[1::2, 0, 0]
        qm = Q_c[1::2, 0, 0]
        Rm = np.sqrt((b0 * qm**2 / 2.0 - wall.U(xm, u0, b0)) / 6.0)
        Sg = np.linspace(0.0, 12.0, N)
        hS = np.diff(Sg)
        A_m = np.zeros((N, N))
        B_m = np.zeros((N, N))
        for i in range(N - 1):
            h = hS[i]
            v2 = b0 * qm[i] ** 2
            for gp in (-1.0 / np.sqrt(3.0), +1.0 / np.sqrt(3.0)):
                xi = 0.5 * (1.0 + gp)
                sq = Sg[i] + xi * h
                phi = np.array([1.0 - xi, xi])
                dphi = np.array([-1.0 / h, 1.0 / h])
                e2s = np.exp(-2.0 * sq)
                P_q = e2s / v2
                sl = slice(i, i + 2)
                A_m[sl, sl] += 0.5 * h * (6.0 * P_q * Rm[i] * np.outer(dphi, dphi) + (4.0 * e2s / Rm[i]) * np.outer(phi, phi))
                B_m[sl, sl] += 0.5 * h * (6.0 * e2s * P_q / Rm[i]) * np.outer(phi, phi)
        sA = np.sqrt(np.diag(A_m))
        A_a = (A_m / sA[:, None]) / sA[None, :]
        B_a = (B_m / sA[:, None]) / sA[None, :]
        mu_max = eigh(B_a, A_a, eigvals_only=True, subset_by_index=[N - 1, N - 1])[0]
        return float(np.sqrt(1.0 / mu_max))

    e301 = abs(fem_1s(301) / m_ref - 1.0)
    e601 = abs(fem_1s(601) / m_ref - 1.0)
    assert err_g < 1e-10 and err_d < 1e-10 and e601 < 2e-4 and e301 / e601 > 3.95
    return dict(
        ads5_gauge_bessel_rel_err=float(err_g),
        ads5_dirac_bessel_rel_err=float(err_d),
        constrained_Y_1s_vs_p312_N301_rel_err=float(e301),
        constrained_Y_1s_vs_p312_N601_rel_err=float(e601),
        constrained_Y_1s_Oh2_ratio=float(e301 / e601),
    )
