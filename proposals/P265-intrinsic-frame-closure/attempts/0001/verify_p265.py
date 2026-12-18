#!/usr/bin/env python3
"""
P265 Standalone Verification Oracle — Free Embedding Boundary & Conditional Hassan-Rosen EFT.

Independently replays every core symbolic and numerical receipt in
memory/marvin/proposals/P265-intrinsic-frame-closure.md:
  1. Explicit 24D flat free embedding: metric-Jacobian rank = 10 (det = 1), exact induced flat
     metric g = eta, Lorentz null moment c(k) = 22 eps^2/ell^2 > 0, mean-curvature norm 16 eps^2/ell^2 != 0.
  2. Noncommuting traceful HR expansion (c=2, b1=1, b2=2, b3=3 -> b0=-54, b4=-49/8): zero tadpole,
     exact FP combination with B = 42 (witness 189/2).
  3. Exact two-vacuum proportional family: (0,0) flat, (4,4) healthy dS, (7,7) Higuchi ghost (-2/3),
     (1,2) asymmetric curved branch (c^2 = 5/4).
  4. Nonlinear cubic lapse mutant delta V = nu sqrt(-g) (tr S - 4 c0)^3 breaking HR lapse linearity.
  5. Full 20x20 single-metric exchange A_g = N_E/(A s) + [b/(aA)] N_FP/(s + m_FP^2) (r_u = -1/2, -1/3).
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import sympy as sp

ETA = np.diag([-1.0, 1.0, 1.0, 1.0])
SYM_PAIRS = [(0, 0), (1, 1), (2, 2), (3, 3), (0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]


def check_part1_free_embedding() -> None:
    print("[1] Explicit 24D Flat Free Embedding (Rank-10 Kinematics vs. Lorentz & Saddle Obstructions):")
    vecs = []
    for mu in range(4):
        e = np.zeros(4); e[mu] = 1.0
        vecs.append(e)
    for mu in range(4):
        for nu in range(mu + 1, 4):
            e = np.zeros(4); e[mu] = 1.0; e[nu] = 1.0
            vecs.append(e)
    assert len(vecs) == 10

    C = sum(np.outer(v, v) for v in vecs)
    assert np.allclose(C, 3.0 * np.eye(4) + np.ones((4, 4)))

    eps = 0.1
    B = ETA - (eps ** 2) * C
    evals_B = np.linalg.eigvalsh(B)
    assert np.sum(evals_B < 0) == 1 and np.sum(evals_B > 0) == 3

    # 10x10 spanning matrix of v_A v_A^T in Sym^2(R^4)
    M10 = np.zeros((10, 10))
    for A, v in enumerate(vecs):
        vv = np.outer(v, v)
        for idx, (i, j) in enumerate(SYM_PAIRS):
            M10[idx, A] = vv[i, j]
    det10 = float(np.linalg.det(M10))
    assert abs(abs(det10) - 1.0) < 1e-12

    # Lorentz null moment at k = (1, 1, 0, 0): sum_A (v_A . k)^4 = 22
    k_null = np.array([1.0, 1.0, 0.0, 0.0])
    lorentz_moment = sum(float(v @ k_null) ** 4 for v in vecs)
    assert abs(lorentz_moment - 22.0) < 1e-12

    # Mean-curvature norm: sum_A (v_A^T eta v_A)^2 = 16
    mean_curv = sum(float(v @ ETA @ v) ** 2 for v in vecs)
    assert abs(mean_curv - 16.0) < 1e-12
    print(f"    |det(M10)| = {abs(det10):.1f} (rank 10) | Lorentz moment = {lorentz_moment:.1f}*eps^2/ell^2 | mean_curv = {mean_curv:.1f}*eps^2/ell^2")


def check_part2_hr_expansion_and_vacua() -> None:
    print("[2] Exact Hassan-Rosen Tadpoles, Noncommuting Traceful FP Expansion, & Two-Vacuum Family:")
    c, b0, b1, b2, b3, b4 = sp.symbols("c b0 b1 b2 b3 b4", real=True)
    # Flat tadpoles with rho_g = rho_f = 0 at c=2, b1=1, b2=2, b3=3
    vals = {c: 2, b1: 1, b2: 2, b3: 3}
    b0_val = sp.simplify(-(3 * c * b1 + 3 * c**2 * b2 + c**3 * b3).subs(vals))
    b4_val = sp.simplify(-(3 * b3 / c + 3 * b2 / c**2 + b1 / c**3).subs(vals))
    B_val = sp.simplify((c * b1 + 2 * c**2 * b2 + c**3 * b3).subs(vals))
    assert b0_val == -54 and b4_val == sp.Rational(-49, 8) and B_val == 42

    # Full noncommuting matrix check up to O(eps^2) using concrete noncommuting traceful H, L
    eps = sp.Symbol("eps")
    H = sp.Matrix([[1, 2, 0, 0], [2, 3, 1, 0], [0, 1, 0, 1], [0, 0, 1, -1]])
    L = sp.Matrix([[0, 1, 1, 0], [1, 2, 0, 1], [1, 0, -1, 2], [0, 1, 2, 1]])
    assert (H * L - L * H) != sp.zeros(4, 4)  # strictly noncommuting!
    c0 = 2
    I4 = sp.eye(4)
    # Exact S = sqrt(g^{-1} f) = c0 * [I + (eps/2)(L-H) + eps^2((H^2 - H*L)/2 - (L-H)^2/8)] + O(eps^3)
    D = L - H
    S = c0 * (I4 + (eps / 2) * D + eps**2 * ((H * H - H * L) / 2 - (D * D) / 8))
    # Verify S^2 = c0^2 (I - eps H + eps^2 H^2)(I + eps L) + O(eps^3)
    g_inv_f = c0**2 * (I4 - eps * H + eps**2 * H * H) * (I4 + eps * L)
    diff_S2 = (S * S - g_inv_f).applyfunc(lambda z: sp.series(z, eps, 0, 3).removeO())
    assert diff_S2 == sp.zeros(4, 4)

    # sqrt(-g) = 1 + (eps/2) tr(H) + (eps^2/8)(tr(H)^2 - 2 tr(H^2))
    trH = sp.trace(H)
    trH2 = sp.trace(H * H)
    sqrt_g = 1 + (eps / 2) * trH + (eps**2 / 8) * (trH**2 - 2 * trH2)

    t1 = sp.trace(S)
    t2 = sp.trace(S * S)
    t3 = sp.trace(S * S * S)
    t4 = sp.trace(S * S * S * S)
    e0 = sp.Integer(1)
    e1 = t1
    e2 = (t1**2 - t2) / 2
    e3 = (t1**3 - 3 * t1 * t2 + 2 * t3) / 6
    e4 = (t1**4 - 6 * t1**2 * t2 + 8 * t1 * t3 + 3 * t2**2 - 6 * t4) / 24
    V_expr = sp.series(sqrt_g * (b0_val * e0 + 1 * e1 + 2 * e2 + 3 * e3 + b4_val * e4), eps, 0, 3).removeO()
    V0 = sp.simplify(V_expr.subs(eps, 0))
    V1 = sp.simplify(sp.diff(V_expr, eps).subs(eps, 0))
    V2 = sp.simplify(sp.diff(V_expr, eps, 2).subs(eps, 0) / 2)
    expected_V2 = sp.Rational(42, 8) * (sp.trace(D * D) - sp.trace(D) ** 2)
    assert V0 == 0 and V1 == 0 and sp.simplify(V2 - expected_V2) == 0

    # Exact two-vacuum proportional family (u = M^2 = 1):
    # c^2 = (6 - rg)/(6 - rf), Lam = (3(rg+rf) - rg*rf)/(6 - rf), mFP^2 = 2(1+c^2), gap = 2(6 - rg)/3
    cases = [
        ((0, 0), sp.Integer(1), sp.Integer(0), sp.Integer(4), sp.Integer(4)),
        ((4, 4), sp.Integer(1), sp.Integer(4), sp.Integer(4), sp.Rational(4, 3)),
        ((7, 7), sp.Integer(1), sp.Integer(7), sp.Integer(4), sp.Rational(-2, 3)),
        ((1, 2), sp.Rational(5, 4), sp.Rational(7, 4), sp.Rational(9, 2), sp.Rational(10, 3)),
    ]
    for (rg, rf), exp_c2, exp_L, exp_m2, exp_gap in cases:
        c2_v = sp.Rational(6 - rg, 6 - rf)
        L_v = sp.Rational(3 * (rg + rf) - rg * rf, 6 - rf)
        m2_v = 2 * (1 + c2_v)
        gap_v = m2_v - sp.Rational(2, 3) * L_v
        assert c2_v == exp_c2 and L_v == exp_L and m2_v == exp_m2 and gap_v == exp_gap

    # Nonlinear cubic lapse mutant: dV = nu * N * (L/N - c0)^3 -> d^2(dV)/dL^2 = 6 nu (L - c0 N)/N^2 != 0
    nu, N_l, L_l, c0_s = sp.symbols("nu N_l L_l c0_s", positive=True)
    dV_mut = nu * N_l * (L_l / N_l - c0_s) ** 3
    d2_mut = sp.simplify(sp.diff(dV_mut, L_l, 2))
    assert sp.simplify(d2_mut - 6 * nu * (L_l - c0_s * N_l) / N_l**2) == 0
    print(f"    Flat witness: b0={b0_val}, b4={b4_val}, B={B_val}, V0=V1=0, V2==exact FP ({V2})")
    print("    Two-vacuum family verified: (0,0) flat, (4,4) healthy dS, (7,7) Higuchi -2/3, (1,2) c^2=5/4")
    print(f"    Nonlinear cubic mutant d^2(dV)/dL^2 = {d2_mut} != 0 (breaks HR lapse linearity)")


def check_part3_single_metric_exchange() -> None:
    print("[3] Single-Metric Two-Frame 20x20 Exchange Quotient (r_u = -1/2 Diagonal, -1/3 Relative):")
    def sym_mat(v):
        M = np.zeros((4, 4))
        for idx, (i, j) in enumerate(SYM_PAIRS):
            M[i, j] = M[j, i] = v[idx]
        return M

    k = np.array([0.0, 0.0, 0.0, 0.7])
    k_up = ETA @ k
    k2 = float(k_up @ k)
    basis = [sym_mat(np.eye(10)[i]) for i in range(10)]
    K10 = np.zeros((10, 10))
    M10 = np.zeros((10, 10))
    for i in range(10):
        for j in range(i, 10):
            h1, h2 = basis[i], basis[j]
            h1u = ETA @ h1 @ ETA
            tr1, tr2 = float(np.trace(ETA @ h1)), float(np.trace(ETA @ h2))
            kh1, kh2 = k_up @ h1, k_up @ h2
            val_k = 0.5 * (
                k2 * float(np.sum(h1u * h2))
                - 2.0 * float((ETA @ kh1) @ kh2)
                + float(k_up @ h1 @ k_up) * tr2 + tr1 * float(k_up @ h2 @ k_up)
                - k2 * tr1 * tr2
            )
            val_m = 0.5 * (float(np.sum(h1u * h2)) - tr1 * tr2)
            K10[i, j] = K10[j, i] = val_k
            M10[i, j] = M10[j, i] = val_m

    a, b, m2_eff = 1.0, 1.5, 0.312
    K20 = np.block([[a * K10, np.zeros((10, 10))], [np.zeros((10, 10)), b * K10]]) + m2_eff * np.block([[M10, -M10], [-M10, M10]])
    ev = np.sort(np.abs(np.linalg.eigvalsh(K20)))
    assert np.sum(ev < 1e-12) == 4 and ev[4] > 0.1
    Ginv = np.linalg.pinv(K20, rcond=1e-10)

    def src(T):
        j = np.zeros(10)
        for idx, (p, q) in enumerate(SYM_PAIRS):
            j[idx] = (1.0 if p == q else 2.0) * ETA[p, p] * ETA[q, q] * T[p, q]
        return j

    j1 = src(np.diag([1.0, 0.0, 0.0, 0.0]))
    j2 = src(np.diag([0.0, 1.0, 0.0, 0.0]))

    # Single-metric source on g only: J = (j, 0)
    J1_g = np.concatenate([j1, np.zeros(10)])
    J2_g = np.concatenate([j2, np.zeros(10)])
    A11_g = float(J1_g @ Ginv @ J1_g)
    A12_g = float(J1_g @ Ginv @ J2_g)
    A_tot = a + b
    m_fp2 = m2_eff * A_tot / (a * b)
    # Exact formula: A_g = 2 * [N_E/(A*k2) + (b/(a*A))*N_FP/(k2 + m_fp2)]
    A11_exact = 2.0 * (0.5 / (A_tot * k2) + (b / (a * A_tot)) * (2.0 / 3.0) / (k2 + m_fp2))
    A12_exact = 2.0 * (0.5 / (A_tot * k2) + (b / (a * A_tot)) * (1.0 / 3.0) / (k2 + m_fp2))
    assert abs(A11_g - A11_exact) < 1e-11 and abs(A12_g - A12_exact) < 1e-11
    print(f"    Null kernel dim = 4 | A11_g = {A11_g:.8f} (exact {A11_exact:.8f}) | A12_g = {A12_g:.8f} (exact {A12_exact:.8f})")


def main() -> None:
    print("=" * 80)
    print("P265 STANDALONE VERIFICATION ORACLE (REPLAYING P265-intrinsic-frame-closure.md)")
    print("=" * 80)
    check_part1_free_embedding()
    check_part2_hr_expansion_and_vacua()
    check_part3_single_metric_exchange()
    print("\n[PASS] P265 standalone verification oracle passed all checks.")


if __name__ == "__main__":
    main()
