#!/usr/bin/env python3
"""
P270: conditional flat saddle for a two-reservoir composite tetrad ansatz.

1. Check the P261/P267 heat-kernel reference counts, sample the polynomial
   wedge identity and derive the linear trace-detuning pole with SymPy.
2. Supply positive second-order Einstein-Hilbert kinetic terms as EFT inputs.
   Check the 20D symmetric block (four diagonal diffeomorphisms, exchange
   ratios -1/2 and -1/3) and the signed 12D local-Lorentz Hessian of V
   (relative rotations, diagonal gauge modes, relative boosts). These are
   tetrad variables, not independent Palatini torsion.
3. Mutate the flat model: fixed-reference FP term eps = 1e-3, trace coefficient
   c_trace = 0.75 (c_trace > 1 is tachyonic), and beta_0 shifted by +0.1.
4. Apply the pole formula to a positive detuning scenario at P267 eps = 1e-3.
   Neither loop matching nor the composite measure, kinetic terms, nonlinear
   branch equivalence or UV completion is derived by this calculation.
"""

from __future__ import annotations

import itertools
import json
import math
import os
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import sympy as sp


ETA = np.diag([-1.0, 1.0, 1.0, 1.0])
SYM_PAIRS = [(0, 0), (1, 1), (2, 2), (3, 3), (0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
ANTISYM_PAIRS = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]


def sym_vec_to_mat(v: np.ndarray) -> np.ndarray:
    M = np.zeros((4, 4), dtype=np.float64)
    for idx, (i, j) in enumerate(SYM_PAIRS):
        M[i, j] = v[idx]
        M[j, i] = v[idx]
    return M


def antisym_vec_to_mat(v: np.ndarray) -> np.ndarray:
    M = np.zeros((4, 4), dtype=np.float64)
    for idx, (i, j) in enumerate(ANTISYM_PAIRS):
        M[i, j] = v[idx]
        M[j, i] = -v[idx]
    return M


def metric_contract(A: np.ndarray, B: np.ndarray) -> float:
    return float(np.trace(ETA @ A @ ETA @ B))


def metric_trace(A: np.ndarray) -> float:
    return float(np.trace(ETA @ A))


def eh_quadratic_form(h1: np.ndarray, h2: np.ndarray, k: np.ndarray) -> float:
    k_up = ETA @ k
    k2 = float(k_up @ k)
    h1_up = ETA @ h1 @ ETA
    tr1 = metric_trace(h1)
    tr2 = metric_trace(h2)
    kh1 = k_up @ h1
    kh2 = k_up @ h2
    kkh1 = float(k_up @ h1 @ k_up)
    kkh2 = float(k_up @ h2 @ k_up)
    return 0.5 * (
        k2 * float(np.sum(h1_up * h2))
        - 2.0 * float((ETA @ kh1) @ kh2)
        + kkh1 * tr2
        + tr1 * kkh2
        - k2 * tr1 * tr2
    )


def build_eh_matrix_10(k: np.ndarray) -> np.ndarray:
    K = np.zeros((10, 10), dtype=np.float64)
    basis = [sym_vec_to_mat(np.eye(10)[i]) for i in range(10)]
    for i in range(10):
        for j in range(i, 10):
            v = eh_quadratic_form(basis[i], basis[j], k)
            K[i, j] = v
            K[j, i] = v
    return K


def build_fp_mass_matrix_10(c_trace: float = 1.0) -> np.ndarray:
    M = np.zeros((10, 10), dtype=np.float64)
    basis = [sym_vec_to_mat(np.eye(10)[i]) for i in range(10)]
    for i in range(10):
        for j in range(i, 10):
            v = 0.5 * (metric_contract(basis[i], basis[j]) - c_trace * metric_trace(basis[i]) * metric_trace(basis[j]))
            M[i, j] = v
            M[j, i] = v
    return M


def sym_mat_to_source_vec(T: np.ndarray) -> np.ndarray:
    j = np.zeros(10)
    for idx, (a, b) in enumerate(SYM_PAIRS):
        mult = 1.0 if a == b else 2.0
        j[idx] = mult * ETA[a, a] * ETA[b, b] * T[a, b]
    return j


def wedge_4form_direct(Ep: np.ndarray, Em: np.ndarray, n: int) -> float:
    """Direct 4-form Levi-Civita contraction:
       W_n = (1/(n! (4-n)!)) eps_{a0 a1 a2 a3} eps^{m0 m1 m2 m3} E_+^{a0}_{m0} ... E_-^{a3}_{m3}
       Uses zero inverse matrices and zero square roots (pure degree-4 polynomial in E_+, E_-!).
    """
    perms = list(itertools.permutations(range(4)))

    def perm_sign(p: tuple[int, ...]) -> int:
        inv = 0
        for i in range(4):
            for j in range(i + 1, 4):
                if p[i] > p[j]:
                    inv += 1
        return -1 if (inv % 2) else 1

    signs = [perm_sign(p) for p in perms]
    mats = [Ep] * (4 - n) + [Em] * n
    total = 0.0
    for pa, sa in zip(perms, signs):
        for pm, sm in zip(perms, signs):
            prod = 1.0
            for k in range(4):
                prod *= mats[k][pa[k], pm[k]]
            total += (sa * sm) * prod
    return total / (math.factorial(n) * math.factorial(4 - n))


def hassan_rosen_tetrad_potential(Ep: np.ndarray, Em: np.ndarray, betas: list[float]) -> float:
    """Exact polynomial Hassan-Rosen tetrad potential det(E_+) * sum_{n=0}^4 beta_n e_n(E_+^{-1} E_-)."""
    det_p = float(np.linalg.det(Ep))
    X = np.linalg.solve(Ep, Em)
    t1 = float(np.trace(X))
    X2 = X @ X
    t2 = float(np.trace(X2))
    t3 = float(np.trace(X2 @ X))
    e0 = 1.0
    e1 = t1
    e2 = 0.5 * (t1 * t1 - t2)
    e3 = (t1**3 - 3.0 * t1 * t2 + 2.0 * t3) / 6.0
    e4 = float(np.linalg.det(X))
    return det_p * (betas[0] * e0 + betas[1] * e1 + betas[2] * e2 + betas[3] * e3 + betas[4] * e4)


def _flat_potential(cp: float, cm: float, betas: list[float]):
    def eval_V(vec20_sym: np.ndarray, vec12_anti: np.ndarray) -> float:
        hp = sym_vec_to_mat(vec20_sym[:10])
        hm = sym_vec_to_mat(vec20_sym[10:])
        ap = antisym_vec_to_mat(vec12_anti[:6])
        am = antisym_vec_to_mat(vec12_anti[6:])
        Ep = cp * (np.eye(4) + 0.5 * (ETA @ hp) + (ETA @ ap))
        Em = cm * (np.eye(4) + 0.5 * (ETA @ hm) + (ETA @ am))
        return hassan_rosen_tetrad_potential(Ep, Em, betas)

    return eval_V


def _tadpoles(eval_V) -> np.ndarray:
    z12 = np.zeros(12)
    eps_g = 1e-5

    grad20 = np.zeros(20)
    for i in range(20):
        e = np.zeros(20)
        e[i] = eps_g
        grad20[i] = (eval_V(e, z12) - eval_V(-e, z12)) / (2.0 * eps_g)
    return grad20


def extract_hr_tadpoles_and_hessian(cp: float, cm: float, betas: list[float]):
    eval_V = _flat_potential(cp, cm, betas)
    z20 = np.zeros(20)
    z12 = np.zeros(12)
    eps = 5e-4
    H20 = np.zeros((20, 20))
    V0 = eval_V(z20, z12)
    for i in range(20):
        ei = np.zeros(20)
        ei[i] = eps
        H20[i, i] = (eval_V(ei, z12) - 2.0 * V0 + eval_V(-ei, z12)) / (eps * eps)
        for j in range(i + 1, 20):
            ej = np.zeros(20)
            ej[j] = eps
            v = (eval_V(ei + ej, z12) - eval_V(ei - ej, z12) - eval_V(-ei + ej, z12) + eval_V(-ei - ej, z12)) / (
                4.0 * eps * eps
            )
            H20[i, j] = v
            H20[j, i] = v

    H12 = np.zeros((12, 12))
    for i in range(12):
        ei = np.zeros(12)
        ei[i] = eps
        H12[i, i] = (eval_V(z20, ei) - 2.0 * V0 + eval_V(z20, -ei)) / (eps * eps)
        for j in range(i + 1, 12):
            ej = np.zeros(12)
            ej[j] = eps
            v = (eval_V(z20, ei + ej) - eval_V(z20, ei - ej) - eval_V(z20, -ei + ej) + eval_V(z20, -ei - ej)) / (
                4.0 * eps * eps
            )
            H12[i, j] = v
            H12[j, i] = v

    cross_max = 0.0
    for i in range(20):
        ei = np.zeros(20)
        ei[i] = eps
        for j in range(12):
            ej = np.zeros(12)
            ej[j] = eps
            v = (eval_V(ei, ej) - eval_V(ei, -ej) - eval_V(-ei, ej) + eval_V(-ei, -ej)) / (4.0 * eps * eps)
            cross_max = max(cross_max, abs(v))

    return _tadpoles(eval_V), H20, H12, cross_max


# =============================================================================
# PART 1: REFERENCE COUNTS, 4-FORM IDENTITY, LINEAR TRACE POLE
# =============================================================================

def run_symbolic_part() -> dict:
    print("=" * 78)
    print("PART 1: HEAT-KERNEL COUNTS, WEDGE IDENTITY AND LINEAR TRACE POLE")
    print("=" * 78)
    # 1.1 Free minimal heat-kernel reference C_R = N_0 + N_W - 4 N_1.
    # This sign check does not integrate out chi_pm or fix the EH weights.
    C_R_wall = 2 + 5 - 4 * 1
    C_R_preIR = 4 + 5 - 4 * 2
    assert C_R_wall == 3 and C_R_preIR == 1
    print(f"  [1.1] Heat-kernel counts: C_R(P261 wall) = +{C_R_wall}, C_R(P267 pre-IR) = +{C_R_preIR}")

    # 1.2 Compare the two expressions for [t^n] det(E_+ + t E_-) on one seeded pair.
    rng = np.random.default_rng(270)
    Ep_rand = np.eye(4) + 0.25 * rng.standard_normal((4, 4))
    Em_rand = 1.1 * np.eye(4) + 0.25 * rng.standard_normal((4, 4))
    max_4form_err = 0.0
    for n in range(5):
        betas_unit = [1.0 if k == n else 0.0 for k in range(5)]
        w_direct = wedge_4form_direct(Ep_rand, Em_rand, n)
        w_esym = hassan_rosen_tetrad_potential(Ep_rand, Em_rand, betas_unit)
        max_4form_err = max(max_4form_err, abs(w_direct - w_esym))
    assert max_4form_err < 1e-12
    print(f"  [1.2] Sampled wedge identity, max error = {max_4form_err:.2e}")

    # 1.3 Factor the diagonal 4x4 block at k = (0, 0, 0, q), then continue
    # to s = -q^2. This diagnoses linear non-FP detuning, not a nonlinear
    # Boulware-Deser constraint analysis.
    q, m2, ct = sp.symbols("q m2 c_t", real=True, positive=True)
    eta_s = sp.diag(-1, 1, 1, 1)
    k_s = sp.Matrix([0, 0, 0, q])
    ku = eta_s * k_s
    k2_s = (ku.T * k_s)[0]
    h_vars = sp.symbols("h0 h1 h2 h3")
    H_mat = sp.diag(*h_vars)
    tr_H = (eta_s * H_mat).trace()
    kh = ku.T * H_mat  # row
    kkh = (ku.T * H_mat * ku)[0]
    h_up = eta_s * H_mat * eta_s
    Q_eh = sp.Rational(1, 2) * (
        k2_s * sum(h_up[i, i] * H_mat[i, i] for i in range(4))
        - 2 * sum(eta_s[i, i] * kh[i] ** 2 for i in range(4))
        + 2 * kkh * tr_H
        - k2_s * tr_H**2
    )
    Q_fp = sp.Rational(1, 2) * m2 * (sum(h_up[i, i] * H_mat[i, i] for i in range(4)) - ct * tr_H**2)
    Q_tot = sp.expand(Q_eh + Q_fp)
    M4 = sp.hessian(Q_tot, h_vars)
    det_M4 = sp.factor(M4.det())
    # The spin-2 root is double in this block; FP tuning removes the scalar root.
    s_sym = sp.Symbol("s")
    det_s = sp.factor(det_M4.subs(q**2, -s_sym))
    bd_roots = sp.solve(det_s, s_sym)
    assert sp.simplify(det_s.subs(ct, 1) + 3 * m2**2 * (m2 - s_sym)**2) == 0
    assert sp.simplify(det_s.subs(s_sym, m2)) == 0
    bd_pole = [sp.simplify(rt) for rt in bd_roots if sp.simplify(rt - m2) != 0]
    assert len(bd_pole) == 1
    m2_BD_exact = sp.simplify(bd_pole[0])
    # For c_t = 1 - dc the extra scalar is timelike only for 0 < dc < 3/4.
    dc = sp.Symbol("dc", positive=True)
    m2_BD_dc = sp.simplify(m2_BD_exact.subs(ct, 1 - dc))
    # Exact formula: m_BD^2(c_t = 1 - dc) = m^2 * (3 - 4*dc) / (2*dc) -> 3 m^2 / (2 dc)!
    assert sp.simplify(m2_BD_dc - m2 * (3 - 4 * dc) / (2 * dc)) == 0
    assert sp.simplify(m2_BD_exact.subs(ct, 1 + dc) + m2 * (3 + 4 * dc) / (2 * dc)) == 0
    print(f"  [1.3] Linear scalar m_BD^2(c_t = 1 - dc) = {m2_BD_dc}; c_t > 1 is tachyonic")

    return {
        "sakharov_CR_wall": C_R_wall,
        "sakharov_CR_preIR": C_R_preIR,
        "wedge_4form_max_err": max_4form_err,
        "m2_BD_exact_formula": str(m2_BD_dc),
    }


# =============================================================================
# PART 2 & 3: FLAT 20D+12D TETRAD SADDLE AND MUTATIONS
# =============================================================================

def run_tetrad_saddle_and_mutations() -> dict:
    print("\n" + "=" * 78)
    print("PART 2 & 3: FLAT 20D+12D TETRAD SADDLE AND MUTATIONS")
    print("=" * 78)
    cp, cm = 1.0, 1.2
    b1, b2, b3 = 1.0, -0.2, 0.0
    b0 = -(3.0 * b1 * cp * cp * cm + 3.0 * b2 * cp * cm * cm + b3 * cm**3) / (cp**3)
    b4 = -(b1 * cp**3 + 3.0 * b2 * cp * cp * cm + 3.0 * b3 * cp * cm * cm) / (cm**3)
    betas = [b0, b1, b2, b3, b4]

    grad20, H20_mass, H12_anti, cross_max = extract_hr_tadpoles_and_hessian(cp, cm, betas)
    max_tadpole = float(np.max(np.abs(grad20)))
    assert max_tadpole < 1e-9 and cross_max < 1e-7
    print(f"  [2.1] Flat-saddle tadpole = {max_tadpole:.3e} | sym-antisym cross Hessian = {cross_max:.3e}")

    # The analytic quadratic potential fixes the normalization independently
    # of the finite-difference Hessian. m2_eff is before kinetic normalization.
    B = cp * cm * (cp**2 * b1 + 2.0 * cp * cm * b2 + cm**2 * b3)
    M_fp_unit = build_fp_mass_matrix_10(c_trace=1.0)
    m2_eff = B / 2.0
    expected_H20 = m2_eff * np.block([[M_fp_unit, -M_fp_unit], [-M_fp_unit, M_fp_unit]])
    hr_block_err = float(np.max(np.abs(H20_mass - expected_H20)))
    assert m2_eff > 0.0 and hr_block_err < 1e-7
    print(f"  [2.2] FP block coefficient = {m2_eff:.6f} | max |H20 - analytic_FP_block| = {hr_block_err:.3e}")

    # Supply two positive EH weights in local saddle units (not the P267 hierarchy).
    a_kin, b_kin = 1.0, 1.5
    k_vec = np.array([0.0, 0.0, 0.0, 0.7])
    K10 = build_eh_matrix_10(k_vec)
    weights = np.diag([a_kin, b_kin])
    K20_tot = np.kron(weights, K10) + H20_mass

    evals20, vectors20 = np.linalg.eigh(K20_tot)
    support = np.abs(evals20) >= 1e-7
    n_null = int(np.count_nonzero(~support))
    assert n_null == 4 and np.min(np.abs(evals20[support])) > 0.1

    # Explicitly check all 4 diagonal diffeomorphism gauge vectors (k_mu xi_nu + k_nu xi_mu) lie in ker(K20_tot)
    max_diff_res = 0.0
    for mu in range(4):
        xi = np.zeros(4)
        xi[mu] = 1.0
        dh = np.outer(k_vec, xi) + np.outer(xi, k_vec)
        v10 = np.array([dh[i, j] for (i, j) in SYM_PAIRS])
        v20 = np.concatenate([v10, v10])
        max_diff_res = max(max_diff_res, float(np.linalg.norm(K20_tot @ v20)))
    assert max_diff_res < 1e-7
    print(f"  [2.3] Diagonal Diff(M) null kernel dim = {n_null} | max ||K20 * v_diff|| = {max_diff_res:.3e}")

    # Project the two exchange channels separately, not their single-metric sum.
    # Conserved sources for k = (0, 0, 0, q): T_A = diag(1, 0, 0, 0) (dust), T_B = diag(0, 1, 0, 0) (transverse pressure)
    # Note: for T_1 = diag(1, 0, 0, 0), T_2 = diag(0, 1, 0, 0):
    #   T_1^{mn} T_{2 mn} = 0, Tr(T_1) Tr(T_2) = (-1)(+1) = -1!
    #   T_1^{mn} T_{1 mn} = 1, Tr(T_1)^2 = 1!
    #   In A(T, T') ~ T^{mn} T'_{mn} + r_u Tr(T) Tr(T'):
    #     A(T_1, T_1) ~ 1 + r_u,  A(T_1, T_2) ~ -r_u -> r_u = -A12 / (A11 + A12)!
    T1 = np.diag([1.0, 0.0, 0.0, 0.0])
    T2 = np.diag([0.0, 1.0, 0.0, 0.0])
    j1 = sym_mat_to_source_vec(T1)
    j2 = sym_mat_to_source_vec(T2)

    # Pseudoinverse on 16D quotient orthogonal to the 4 diagonal diff zero modes:
    basis = vectors20[:, support]
    K20_pinv = (basis / evals20[support]) @ basis.T

    def extract_ru(K_inv_mat: np.ndarray, w_plus: float, w_minus: float) -> float:
        J1 = np.concatenate([w_plus * j1, w_minus * j1])
        J2 = np.concatenate([w_plus * j2, w_minus * j2])
        A11 = float(J1 @ K_inv_mat @ J1)
        A12 = float(J1 @ K_inv_mat @ J2)
        return -A12 / (A11 + A12)

    # Diagonal channel source: T_+ / a = T_- / b -> proportional to (a, b) so it decouples completely from relative mode!
    # h_r = h_+ - h_-, h_c = (a h_+ + b h_-)/(a + b).
    # Coupling j_+ h_+ + j_- h_- = (j_+ + j_-) h_c + ((b j_+ - a j_-)/(a + b)) h_r!
    # So pure diagonal channel has b j_+ - a j_- = 0 -> (w_+, w_-) = (a, b)!
    # Pure relative channel has j_+ + j_- = 0 -> (w_+, w_-) = (1, -1)!
    ru_diag = extract_ru(K20_pinv, a_kin, b_kin)
    ru_rel = extract_ru(K20_pinv, 1.0, -1.0)
    assert abs(ru_diag - (-0.5)) < 1e-7
    assert abs(ru_rel - (-1.0 / 3.0)) < 1e-7
    print(f"  [2.4] Exchange ratios: diagonal r_u = {ru_diag:+.8f}, relative r_u = {ru_rel:+.8f}")

    # The signed eigenvalues alone would not detect interchanged boost and
    # rotation subspaces. Check the full block in the a_{mu nu} basis as well.
    # For V (not -V), tr((eta a)^2) = 2(sum a_0i^2 - sum a_ij^2).
    evals12 = np.linalg.eigvalsh(H12_anti)
    np.testing.assert_allclose(evals12, [-2.496] * 3 + [0.0] * 6 + [2.496] * 3, atol=1e-8, rtol=0)
    lorentz_block = np.diag([2.0 * B if i == 0 else -2.0 * B for i, _ in ANTISYM_PAIRS])
    expected_H12 = np.block([[lorentz_block, -lorentz_block], [-lorentz_block, lorentz_block]])
    lorentz_err = float(np.max(np.abs(H12_anti - expected_H12)))
    assert lorentz_err < 1e-8
    print(
        f"  [2.5] Local Lorentz Hessian of V: 3 relative rotations ({evals12[0]:+.4f}), "
        f"6 diagonal gauge zeros, 3 relative boosts ({evals12[-1]:+.4f}); block error = {lorentz_err:.3e}"
    )

    # M1: A fixed-reference FP term breaks the common gauge symmetry.
    # FP tuning lifts longitudinal h_33 only at order eps_ref^2 / k^2.
    eps_ref = 1e-3
    fixed_term = eps_ref * np.kron(np.eye(2), M_fp_unit)
    fixed_evals = np.abs(np.linalg.eigvalsh(K20_tot + fixed_term))
    min_eval_ref = float(np.min(fixed_evals))
    n_null_ref = int(np.count_nonzero(fixed_evals < 1e-8))
    k_ir = np.array([0.0, 0.0, 0.0, 1e-4])
    K20_ref_ir = np.kron(weights, build_eh_matrix_10(k_ir)) + H20_mass + fixed_term
    ru_ref_ir = extract_ru(np.linalg.inv(K20_ref_ir), a_kin, b_kin)
    assert n_null_ref == 0 and min_eval_ref > 1e-7 and abs(ru_ref_ir + 1.0 / 3.0) < 1e-3
    print(f"  [M1: fixed-eta eps={eps_ref:g}] n_null = {n_null_ref} (min |ev|={min_eval_ref:.2e}), IR r_u = {ru_ref_ir:+.6f}")

    # M2: c_trace = 0.75 gives a timelike linear scalar at m_BD^2 = 4 m_rel^2.
    c_det = 0.75
    dc_det = 1.0 - c_det
    m2_rel = m2_eff * (1.0 / a_kin + 1.0 / b_kin)
    m2_bd_pred = m2_rel * (3.0 - 4.0 * dc_det) / (2.0 * dc_det)
    w_r = (a_kin * b_kin) / (a_kin + b_kin)
    K10_unit = build_eh_matrix_10(np.array([0.0, 0.0, 0.0, 1.0]))
    M_fp_det = build_fp_mass_matrix_10(c_trace=c_det)
    # Probe residue of A(T_1, T_1) = j1^T [ -s * w_r * K10_unit + m2_eff * M_fp_det ]^{-1} j1 across s = m2_bd_pred:
    # Standard healthy pole has A(s) ~ +R / (m^2 - s) -> (m^2 - s) A(s) > 0; ghost has R < 0!
    ds = 1e-4 * m2_bd_pred
    A_below = float(j1 @ np.linalg.inv(-(m2_bd_pred - ds) * w_r * K10_unit + m2_eff * M_fp_det) @ j1)
    A_above = float(j1 @ np.linalg.inv(-(m2_bd_pred + ds) * w_r * K10_unit + m2_eff * M_fp_det) @ j1)
    R_bd_num = 0.5 * ds * (A_below - A_above)
    # Compare against healthy spin-2 pole at s = m2_rel:
    ds_h = 1e-4 * m2_rel
    Ah_below = float(j1 @ np.linalg.inv(-(m2_rel - ds_h) * w_r * K10_unit + m2_eff * M_fp_det) @ j1)
    Ah_above = float(j1 @ np.linalg.inv(-(m2_rel + ds_h) * w_r * K10_unit + m2_eff * M_fp_det) @ j1)
    R_spin2_num = 0.5 * ds_h * (Ah_below - Ah_above)
    assert R_spin2_num > 0.0 and R_bd_num < 0.0
    print(
        f"  [Mutation M2: BD detuning c_t=0.75] healthy spin-2 residue R_2 = {R_spin2_num:+.4f} > 0 | "
        f"BD ghost at m_BD^2={m2_bd_pred:.4f} has R_BD = {R_bd_num:+.4f} < 0 (GHOST EXPOSED!)"
    )

    # M3: beta_0 multiplies det(E_+). Its gradient changes only the h_+
    # trace; a nonzero tadpole does not construct a curved solution.
    detuned = [b0 + 0.1, b1, b2, b3, b4]
    grad_detuned = _tadpoles(_flat_potential(cp, cm, detuned))
    expected_shift = np.zeros(20)
    expected_shift[:4] = 0.05 * cp**4 * np.diag(ETA)
    np.testing.assert_allclose(grad_detuned - grad20, expected_shift, atol=1e-9, rtol=0)
    max_tad_detuned = float(np.max(np.abs(grad_detuned)))
    assert max_tad_detuned > 0.04
    print(f"  [M3: beta_0+0.1] max |tadpole| = {max_tad_detuned:.5f} (not stationary at this flat point)")

    return {
        "max_flat_tadpole": max_tadpole,
        "sym_antisym_cross_max": cross_max,
        "m2_eff_FP": m2_eff,
        "hr_block_err": hr_block_err,
        "diff_null_kernel_dim": n_null,
        "max_diff_vector_residual": max_diff_res,
        "ru_diagonal_einstein": ru_diag,
        "ru_relative_fierz_pauli": ru_rel,
        "lorentz_V_eigenvalues": evals12.tolist(),
        "lorentz_block_max_error": lorentz_err,
        "relative_rotation_negative": int(np.count_nonzero(evals12 < -1e-8)),
        "diagonal_lorentz_zero": int(np.count_nonzero(np.abs(evals12) <= 1e-8)),
        "relative_boost_positive": int(np.count_nonzero(evals12 > 1e-8)),
        "mutation_M1_fixed_reference_eps": eps_ref,
        "mutation_M1_n_null": n_null_ref,
        "mutation_M1_min_abs_eval": min_eval_ref,
        "mutation_M1_ru_ir": ru_ref_ir,
        "mutation_M2_c_trace": c_det,
        "mutation_M2_bd_mass_sq": m2_bd_pred,
        "mutation_M2_healthy_spin2_residue": R_spin2_num,
        "mutation_M2_bd_ghost_residue": R_bd_num,
        "mutation_M3_max_flat_tadpole": max_tad_detuned,
    }


# =============================================================================
# PART 4: P267 SCALE COMPARISON, NOT A LOOP CALCULATION
# =============================================================================

def run_nonperturbative_remainder_audit() -> dict:
    print("\n" + "=" * 78)
    print("PART 4: P267 POSITIVE DETUNING SCENARIO AND OPEN MICROSCOPIC INPUTS")
    print("=" * 78)
    # P267: f = eps^2 Delta. Express all masses in f units, not Delta units.
    eps = 1e-3
    Mrel_over_f = eps**-3
    MPl_over_f = 2.0 * Mrel_over_f  # reduced Planck mass
    mFP_over_f, LIR_over_f = 1.5, 0.5
    mFP_over_LIR = mFP_over_f / LIR_over_f
    mFP_over_MPl = mFP_over_f / MPl_over_f
    L3_over_LIR = (mFP_over_f**2 * Mrel_over_f) ** (1.0 / 3.0) / LIR_over_f
    assert math.isclose(mFP_over_MPl, 7.5e-10, rel_tol=1e-14)

    # Only for dc = 1 - c_trace > 0. Carry dc directly: 1 - dc rounds to
    # one for this illustrative estimate, erasing the pole in binary64.
    dc_max_10x = 3.0 / (2.0 * (10.0 / mFP_over_LIR) ** 2 + 4.0)
    dc_grav_loop = mFP_over_MPl**2
    mBD_over_LIR_grav = mFP_over_LIR * math.sqrt(1.5 / dc_grav_loop - 2.0)
    assert math.isclose(dc_max_10x, 27.0 / 236.0)
    assert 0.0 < dc_grav_loop < dc_max_10x and mBD_over_LIR_grav > L3_over_LIR

    print(f"  [4.1] P267 m_FP/M_Pl = {mFP_over_MPl:.3e}; m_BD >= 10 Lambda_IR requires 0 < dc <= {dc_max_10x:.6f}")
    print(f"  [4.2] Assuming dc = {dc_grav_loop:.3e}: formal m_BD/Lambda_IR = {mBD_over_LIR_grav:.6e}, beyond Lambda_3")
    print("  [4.3] Composite measure, EH induction, nonlinear branches and UV protection remain open.")

    return {
        "P267_eps": eps,
        "P267_Mrel_over_f": Mrel_over_f,
        "P267_reduced_MPl_over_f": MPl_over_f,
        "P267_mFP_over_MPl": mFP_over_MPl,
        "P267_mFP_over_Lambda_IR": mFP_over_LIR,
        "P267_Lambda_3_over_Lambda_IR": L3_over_LIR,
        "positive_dc_max_for_mBD_10x_Lambda_IR": dc_max_10x,
        "assumed_positive_dc": dc_grav_loop,
        "formal_mBD_over_Lambda_IR": mBD_over_LIR_grav,
        "open_microscopic_inputs": [
            "Composite measure D chi_pm -> D E_pm, saddle dominance and origin of local Lorentz symmetry",
            "Induction and matching of the supplied Einstein-Hilbert kinetic terms",
            "Nonlinear symmetric-vielbein branch and radiative protection of the potential above Lambda_3",
        ],
    }


def main() -> None:
    t0 = time.perf_counter()
    results = {
        "part1_symbolic": run_symbolic_part(),
        "part2_3_tetrad_saddle_and_mutations": run_tetrad_saddle_and_mutations(),
        "part4_nonperturbative_remainder": run_nonperturbative_remainder_audit(),
        "status": "PASS",
    }
    elapsed = time.perf_counter() - t0
    out_path = Path(__file__).resolve().parent / "results.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nALL P270 ATTEMPT 0001 CHECKS PASSED in {elapsed:.3f} s -> {out_path}")


if __name__ == "__main__":
    main()
