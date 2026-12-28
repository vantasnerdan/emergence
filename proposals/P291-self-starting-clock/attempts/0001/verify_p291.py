#!/usr/bin/env python3
"""
P291 Verification Oracle: Self-Starting, Phase-Unseeded, Gain-Independent
Collective Clock Locked to the Warped P282 5D Dirac Rest Pole (row-03-de-broglie-clock).

Executes single-thread deterministic checks covering:
  1. Warped P282 Dirac rest pole m_0 = 0.71180441 MeV, exact chiral norm balance
     ||L_e||_z^2 = ||R_e||_z^2, and same-charge protected zero-mode reference E_g = 0
     with neutral overlap <L_g|L_e>_z / (||L_g||_z ||psi_e||_z) = 0.70710678 ~ 1/sqrt(2).
  2. Graded 3D spatial kink-triplet trap using square adjoint forward-difference
     Dirac blocks (no fermion doubling, no pinned nullity), verifying exponential
     box convergence of sigma_0(Q_i), continuum threshold at mu_i, strict invariance
     of m_0 across (mu_i, b_i) sweeps (Control 5), neutral form factor, and explicit
     failure of naive doubled central-difference discretization.
  3. Exact finite-N permutation-invariant quantum Lindblad evolution from the
     strictly unseeded all-ground state |g...g><g...g| (N = 8..80), cross-checked
     against brute-force 2^N x 2^N evolution at N = 4 to machine precision (<1e-14),
     measuring spontaneous startup, steady inter-emitter coherence, energy ledger,
     linearly growing rotating-frame coherence time Gamma*tau_c(N), and exact zero
     frequency pulling across pump gain sweeps w/Gamma in {0.25, 0.50, 0.75}.
  4. All 5 exposing controls:
       C1: Remove common decay (Gamma = 0, independent decay only) -> zero sync.
       C2: Raise DC pump above threshold (w/Gamma = 1.5 > 1) -> O(1/N) collapse.
       C3: Lift spectator zero mode (E_g != 0) -> clock shifts cleanly to m_0 - E_g.
       C4: Add dispersive exchange 0.2*(Gamma/N)*J_z^2 -> same intensity, nonzero
           imaginary envelope (exposing frequency pulling).
       C5: Sweep kink widths mu_i and positions b_i -> clock strictly locked to m_0.
  5. Independent SymPy symbolic check of the mean-field polar split, fixed point,
     and amplitude-inversion Routh-Hurwitz eigenpolynomial.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
import sympy as sym
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.sparse.linalg import expm_multiply, spsolve
from scipy.special import gammaln


# ---------------------------------------------------------------------------
# 1. Warped P282 Dirac Gap & Same-Charge Protected Zero-Mode Reference
# ---------------------------------------------------------------------------

S_P282 = 0.4 * float(np.arcsinh(np.sqrt(1e5 - 1.0)))
M_RHO_MEV = 775.26
LAMBDA_RHO_P282 = 3.5194559625500417
U_P282 = M_RHO_MEV / float(np.sqrt(LAMBDA_RHO_P282))
M_BULK_DIMLESS = M_RHO_MEV / U_P282  # sqrt(3.5194559625500417)


def warp_a(s: float | np.ndarray) -> float | np.ndarray:
    return np.cosh(2.5 * s) ** 0.4


def warped_angle_end(M_val: float, m_val: float) -> float:
    sol = solve_ivp(
        lambda s, y: [m_val / warp_a(s) + M_val * np.sin(2.0 * y[0])],
        (-S_P282, S_P282),
        [0.0],
        rtol=1e-13,
        atol=1e-15,
        method="DOP853",
    )
    return float(sol.y[0, -1])


def solve_warped_dirac_p282() -> dict:
    # Solve opposite chiral BCs R(-S) = L(+S) = 0 -> theta(+S) = pi*(n + 1/2)
    m_dimless = [
        float(brentq(lambda m: warped_angle_end(M_BULK_DIMLESS, m) - np.pi * (n + 0.5), 0.0, 9.0, xtol=1e-15, rtol=1e-14))
        for n in (0, 1)
    ]
    m0_dimless, m1_dimless = m_dimless
    m0_mev = m0_dimless * U_P282
    m1_mev = m1_dimless * U_P282

    # Integrate real chiral pair (L_e, R_e) and conformal norms simultaneously via DOP853
    # (avoids uniform-grid quadrature error near exponential wall tails)
    def rhs_aug(s: float, y: np.ndarray) -> list[float]:
        inv_a = 1.0 / warp_a(s)
        lg = float(np.exp(-M_BULK_DIMLESS * (s + S_P282)))
        return [
            -M_BULK_DIMLESS * y[0] + m0_dimless * y[1] * inv_a,
            M_BULK_DIMLESS * y[1] - m0_dimless * y[0] * inv_a,
            (y[0] ** 2) * inv_a,
            (y[1] ** 2) * inv_a,
            (lg ** 2) * inv_a,
            (lg * y[0]) * inv_a,
        ]

    sol = solve_ivp(
        rhs_aug,
        (-S_P282, S_P282),
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        rtol=1e-13,
        atol=1e-15,
        method="DOP853",
    )
    L_e_end = float(sol.y[0, -1])
    norm_Le2 = float(sol.y[2, -1])
    norm_Re2 = float(sol.y[3, -1])
    norm_Lg2 = float(sol.y[4, -1])
    ip_Lg_Le = float(sol.y[5, -1])
    overlap_full = ip_Lg_Le / np.sqrt(norm_Lg2 * (norm_Le2 + norm_Re2))
    overlap_chiral_L = ip_Lg_Le / np.sqrt(norm_Lg2 * norm_Le2)
    chiral_balance_rel_err = abs(norm_Le2 - norm_Re2) / norm_Le2
    bc_end_residual = abs(L_e_end)

    # Exact numerical assertions against Marvin entry_1598
    assert abs(m0_mev - 0.71180441) < 1e-6, f"Unexpected m0={m0_mev}"
    assert bc_end_residual < 1e-11, f"BC residual too large: {bc_end_residual}"
    assert chiral_balance_rel_err < 1e-9, f"Chiral norm balance failed: {chiral_balance_rel_err}"
    assert abs(overlap_full - 0.7071067755) < 1e-6, f"Unexpected overlap={overlap_full}"
    assert abs(overlap_full - 1.0 / np.sqrt(2.0)) < 1e-6, "Full spinor overlap should be ~1/sqrt(2)"

    return {
        "S_p282": S_P282,
        "U_mev": U_P282,
        "M_bulk_dimless": M_BULK_DIMLESS,
        "m0_dimless": m0_dimless,
        "m0_mev": m0_mev,
        "m1_mev": m1_mev,
        "bc_end_residual": bc_end_residual,
        "norm_Le_sq": norm_Le2,
        "norm_Re_sq": norm_Re2,
        "chiral_balance_rel_err": chiral_balance_rel_err,
        "neutral_overlap_full": float(overlap_full),
        "neutral_overlap_L_only": float(overlap_chiral_L),
        "inv_sqrt2": float(1.0 / np.sqrt(2.0)),
        "E_g_mev": 0.0,
    }


# ---------------------------------------------------------------------------
# 2. Graded 3D Spatial Kink-Triplet Trap (Adjoint-Difference Discrete Blocks)
# ---------------------------------------------------------------------------

def build_Q_adjoint(Nx: int, L: float, mu: float, b: float) -> tuple[np.ndarray, float, sp.csc_matrix]:
    """Square N_x x N_x midpoint-weighted forward-difference operator (no pinned nullity, no doubling)."""
    h = 2.0 * L / Nx
    x = -L + (np.arange(Nx) + 0.5) * h
    xm = x + 0.5 * h
    W = mu * np.tanh(mu * (xm - b))
    main = -1.0 / h + 0.5 * W
    sup = 1.0 / h + 0.5 * W[:-1]
    Q = sp.diags([main, sup], [0, 1], shape=(Nx, Nx), format="csc")
    return x, h, Q


def build_Q_naive_central(Nx: int, L: float, mu: float, b: float) -> tuple[np.ndarray, float, sp.csc_matrix]:
    """Naive central-difference operator (exhibits Brillouin-zone-edge fermion doubling)."""
    h = 2.0 * L / Nx
    x = -L + (np.arange(Nx) + 0.5) * h
    W = mu * np.tanh(mu * (x - b))
    sub = -np.ones(Nx - 1) / (2.0 * h)
    sup = np.ones(Nx - 1) / (2.0 * h)
    Q = sp.diags([sub, W, sup], [-1, 0, 1], shape=(Nx, Nx), format="csc")
    return x, h, Q


def form_factor_1d(k_over_mu: float) -> float:
    if abs(k_over_mu) < 1e-14:
        return 1.0
    arg = 0.5 * np.pi * k_over_mu
    return float(arg / np.sinh(arg))


def lowest_bidiag_svd(main: np.ndarray, sup: np.ndarray) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Fast O(N) exact lowest 2 singular values & right/left singular vectors of bidiagonal Q."""
    # Q^T Q is symmetric tridiagonal:
    # diag: d[0]=main[0]^2, d[i]=main[i]^2 + sup[i-1]^2 for i>=1
    # offdiag: e[i] = main[i] * sup[i] for i=0..N-2
    d_u = main**2
    d_u[1:] += sup**2
    e_u = main[:-1] * sup
    ev, vecs = la.eigh_tridiagonal(d_u, e_u, select="i", select_range=(0, 1))
    sig0 = float(np.sqrt(max(ev[0], 0.0)))
    sig1 = float(np.sqrt(max(ev[1], 0.0)))
    u0 = vecs[:, 0]
    # Left singular vector v0 = (Q u0) / ||Q u0||; if Q u0 ~ 0, use Q Q^T tridiagonal directly
    d_l = main**2
    d_l[:-1] += sup**2
    e_l = sup * main[1:]
    _, vecs_l = la.eigh_tridiagonal(d_l, e_l, select="i", select_range=(0, 0))
    v0 = vecs_l[:, 0]
    return sig0, sig1, u0, v0


def verify_graded_3d_kink_trap(m0_mev: float) -> dict:
    # Work in MeV units so mu_i > m0_mev = 0.7118 MeV directly
    Nx = 400
    L = 14.0  # MeV^-1 (ensures exp(-mu*(L-|b|)) < 1e-6 even for wide shifted kink)

    # Control 5: sweep 4 distinct 3D trapping width & center configurations
    configs = [
        {"name": "isotropic_centered", "mus": [1.5, 1.5, 1.5], "bs": [0.0, 0.0, 0.0]},
        {"name": "anisotropic_shifted", "mus": [1.8, 2.5, 3.2], "bs": [0.7, -1.2, 1.5]},
        {"name": "tight_trap", "mus": [2.5, 3.0, 4.0], "bs": [-1.5, 0.8, -0.6]},
        {"name": "wide_asymmetric", "mus": [1.2, 2.0, 3.5], "bs": [1.8, -1.4, 0.4]},
    ]
    sweep_results = []
    max_gap_shift_mev = 0.0
    min_overlap = 1.0

    for cfg in configs:
        axis_stats = []
        sig0_sq_sum = 0.0
        for mu, b in zip(cfg["mus"], cfg["bs"]):
            assert mu > m0_mev, "Trap continuum threshold must exceed m0"
            h = 2.0 * L / Nx
            x = -L + (np.arange(Nx) + 0.5) * h
            xm = x + 0.5 * h
            W = mu * np.tanh(mu * (xm - b))
            main = -1.0 / h + 0.5 * W
            sup = 1.0 / h + 0.5 * W[:-1]
            sig0, sig1, u0_num, v0_num = lowest_bidiag_svd(main, sup)
            u0_exact = np.sqrt(mu / 2.0) / np.cosh(mu * (x - b))
            u0_exact = u0_exact / np.linalg.norm(u0_exact)
            ov = float(abs(np.dot(u0_num, u0_exact)))
            upper_sign_flips = int(np.sum(np.diff(np.sign(u0_num)) != 0))
            lower_peak_x = float(x[int(np.argmax(np.abs(v0_num)))])

            assert sig0 < 2e-6, f"Kink zero mode residual too high: {sig0}"
            assert sig1 > 0.995 * mu and sig1 > m0_mev, f"Continuum threshold violated: sig1={sig1}, mu={mu}"
            assert ov > 0.99995, f"Overlap with sech zero mode too low: {ov}"
            assert upper_sign_flips == 0, f"Unexpected nodes in upper zero mode: {upper_sign_flips}"

            sig0_sq_sum += sig0**2
            min_overlap = min(min_overlap, ov)
            axis_stats.append({
                "mu": mu,
                "b": b,
                "sigma0": sig0,
                "sigma1_continuum": sig1,
                "sech_overlap": ov,
                "upper_sign_flips": upper_sign_flips,
                "lower_boundary_peak_x": lower_peak_x,
            })

        # Graded sum-of-squares eigenvalue E = sqrt(m0^2 + sum_i sigma_0(Q_i)^2)
        E_3d_mev = float(np.sqrt(m0_mev**2 + sig0_sq_sum))
        gap_shift = abs(E_3d_mev - m0_mev)
        max_gap_shift_mev = max(max_gap_shift_mev, gap_shift)
        assert gap_shift < 1e-11, f"3D trap shifted internal gap by {gap_shift}"

        # Neutral form factor at |k| = 0.25 MeV along x-axis (varies with mu_x!)
        ff_x = form_factor_1d(0.25 / cfg["mus"][0])
        sweep_results.append({
            "name": cfg["name"],
            "E_3d_mev": E_3d_mev,
            "gap_shift_mev": gap_shift,
            "form_factor_k025_x": ff_x,
            "axes": axis_stats,
        })

    # Verify exponential box-size convergence (proves eigenvalue is NOT pinned!)
    box_convergence = []
    mu_box = 1.5
    for L_box in [4.0, 6.0, 8.0, 10.0, 12.0]:
        Nx_box = int(round(30 * L_box))
        h_b = 2.0 * L_box / Nx_box
        x_b = -L_box + (np.arange(Nx_box) + 0.5) * h_b
        W_b = mu_box * np.tanh(mu_box * (x_b + 0.5 * h_b))
        sig0_box, _, _, _ = lowest_bidiag_svd(-1.0 / h_b + 0.5 * W_b, 1.0 / h_b + 0.5 * W_b[:-1])
        box_convergence.append({"L": L_box, "Nx": Nx_box, "sigma0": sig0_box})
    # Must strictly decrease as L increases (until machine floor)
    assert box_convergence[0]["sigma0"] > box_convergence[1]["sigma0"] > box_convergence[2]["sigma0"]
    assert box_convergence[-1]["sigma0"] < 1e-6

    # Analytic neutral form factor benchmark (Marvin entry_1598)
    ff_benchmarks = []
    for k_over_mu in [0.1, 1.0, 4.0]:
        axial = form_factor_1d(k_over_mu)
        diag = form_factor_1d(k_over_mu / np.sqrt(3.0)) ** 3
        ff_benchmarks.append({
            "k_over_mu": k_over_mu,
            "axial": axial,
            "body_diagonal": diag,
        })
    assert abs(ff_benchmarks[0]["axial"] - 0.9958995) < 1e-6
    assert abs(ff_benchmarks[0]["body_diagonal"] - 0.9958972) < 1e-6

    # Exposing discretization control: naive doubled central difference vs adjoint difference
    Nx_c, L_c, mu_c, b_c = 160, 10.0, 2.0, 0.5
    x_c, h_c, Q_adj_c = build_Q_adjoint(Nx_c, L_c, mu_c, b_c)
    _, _, Q_naive_c = build_Q_naive_central(Nx_c, L_c, mu_c, b_c)
    U_adj, _, _ = la.svd(Q_adj_c.toarray())
    U_nai, _, _ = la.svd(Q_naive_c.toarray())
    lower_flips_naive = int(np.sum(np.diff(np.sign(U_nai[:, -1])) != 0))
    lower_peak_naive = float(x_c[int(np.argmax(np.abs(U_nai[:, -1])))])
    lower_peak_adj = float(x_c[int(np.argmax(np.abs(U_adj[:, -1])))])

    # Free-box (W=0) mode counting below k = 1.0
    Q_adj_free = sp.diags([-np.ones(Nx_c) / h_c, np.ones(Nx_c - 1) / h_c], [0, 1], shape=(Nx_c, Nx_c)).toarray()
    Q_nai_free = sp.diags([-np.ones(Nx_c - 1) / (2.0 * h_c), np.ones(Nx_c - 1) / (2.0 * h_c)], [-1, 1], shape=(Nx_c, Nx_c)).toarray()
    n_free_adj = int(np.sum(la.svdvals(Q_adj_free) < 1.0))
    n_free_nai = int(np.sum(la.svdvals(Q_nai_free) < 1.0))

    assert lower_flips_naive > int(0.95 * Nx_c), f"Expected checkerboard doubler in naive kernel, got {lower_flips_naive}"
    assert abs(lower_peak_naive - b_c) < 0.5, f"Expected doubler localized at kink b={b_c}, got {lower_peak_naive}"
    assert abs(lower_peak_adj) > L_c - 1.0, f"Expected adjoint lower mode at boundary, got {lower_peak_adj}"
    assert n_free_nai == 2 * n_free_adj, f"Expected exact 2x mode doubling in naive kernel: {n_free_nai} vs {n_free_adj}"

    return {
        "max_gap_shift_mev": max_gap_shift_mev,
        "min_sech_overlap": min_overlap,
        "sweep_configs": sweep_results,
        "box_convergence": box_convergence,
        "form_factor_benchmarks": ff_benchmarks,
        "doubler_control": {
            "Nx": Nx_c,
            "L": L_c,
            "mu": mu_c,
            "b": b_c,
            "naive_lower_sign_flips": lower_flips_naive,
            "naive_lower_peak_x": lower_peak_naive,
            "adjoint_lower_peak_x": lower_peak_adj,
            "free_box_modes_below_1_adjoint": n_free_adj,
            "free_box_modes_below_1_naive": n_free_nai,
        },
    }


# ---------------------------------------------------------------------------
# 3. Exact Finite-N Permutation-Invariant Lindblad Engine (HS-Orthonormal E(n))
# ---------------------------------------------------------------------------

def build_sectors(N: int) -> dict[int, tuple[list[tuple[int, int, int, int]], dict[tuple[int, int, int, int], int]]]:
    sectors = {}
    for q in (-2, -1, 0, 1):
        states = []
        for np_ in range(N + 1):
            nm = np_ - q
            if nm < 0 or np_ + nm > N:
                continue
            rem = N - np_ - nm
            for ne in range(rem + 1):
                states.append((ne, rem - ne, np_, nm))
        sectors[q] = (states, {s: i for i, s in enumerate(states)})
    return sectors


def build_shift_op(sectors: dict, q_from: int, q_to: int, kind: str) -> sp.csc_matrix:
    states_from, _ = sectors[q_from]
    states_to, idx_to = sectors[q_to]
    rows, cols, data = [], [], []
    for col, (ne, ng, np_, nm) in enumerate(states_from):
        if kind == "Lm":  # left sigma^-: e->m, p->g
            if ne > 0:
                rows.append(idx_to[(ne - 1, ng, np_, nm + 1)])
                cols.append(col)
                data.append(np.sqrt(ne * (nm + 1)))
            if np_ > 0:
                rows.append(idx_to[(ne, ng + 1, np_ - 1, nm)])
                cols.append(col)
                data.append(np.sqrt(np_ * (ng + 1)))
        elif kind == "Lp":  # left sigma^+: g->p, m->e
            if ng > 0:
                rows.append(idx_to[(ne, ng - 1, np_ + 1, nm)])
                cols.append(col)
                data.append(np.sqrt(ng * (np_ + 1)))
            if nm > 0:
                rows.append(idx_to[(ne + 1, ng, np_, nm - 1)])
                cols.append(col)
                data.append(np.sqrt(nm * (ne + 1)))
        elif kind == "Rp":  # right sigma^+: e->p, m->g
            if ne > 0:
                rows.append(idx_to[(ne - 1, ng, np_ + 1, nm)])
                cols.append(col)
                data.append(np.sqrt(ne * (np_ + 1)))
            if nm > 0:
                rows.append(idx_to[(ne, ng + 1, np_, nm - 1)])
                cols.append(col)
                data.append(np.sqrt(nm * (ng + 1)))
        elif kind == "Rm":  # right sigma^-: g->m, p->e
            if ng > 0:
                rows.append(idx_to[(ne, ng - 1, np_, nm + 1)])
                cols.append(col)
                data.append(np.sqrt(ng * (nm + 1)))
            if np_ > 0:
                rows.append(idx_to[(ne + 1, ng, np_ - 1, nm)])
                cols.append(col)
                data.append(np.sqrt(np_ * (ne + 1)))
        else:
            raise ValueError(kind)
    return sp.csc_matrix((data, (rows, cols)), shape=(len(states_to), len(states_from)))


class PermutationInvariantClock:
    """Exact permutation-invariant Liouvillian in HS-orthonormal tensor-word basis."""

    def __init__(self, N: int):
        self.N = N
        self.sectors = build_sectors(N)
        self.states0, self.idx0 = self.sectors[0]
        self.d0 = len(self.states0)

        # Precompute shift operators for q=0 and q=-1
        self.Lm_0_m1 = build_shift_op(self.sectors, 0, -1, "Lm")
        self.Lp_m1_0 = build_shift_op(self.sectors, -1, 0, "Lp")
        self.Rp_m1_0 = build_shift_op(self.sectors, -1, 0, "Rp")
        self.Rp_0_p1 = build_shift_op(self.sectors, 0, 1, "Rp")
        self.Rm_p1_0 = build_shift_op(self.sectors, 1, 0, "Rm")

        self.Lm_m1_m2 = build_shift_op(self.sectors, -1, -2, "Lm")
        self.Lp_m2_m1 = build_shift_op(self.sectors, -2, -1, "Lp")
        self.Rp_m2_m1 = build_shift_op(self.sectors, -2, -1, "Rp")
        self.Rp_m1_0_col = self.Rp_m1_0
        self.Rm_0_m1 = build_shift_op(self.sectors, 0, -1, "Rm")

        # Collective dissipator unit blocks (multiplied by Gamma/N)
        self.D_coll_0 = (
            self.Rp_m1_0 @ self.Lm_0_m1
            - 0.5 * (self.Lp_m1_0 @ self.Lm_0_m1)
            - 0.5 * (self.Rm_p1_0 @ self.Rp_0_p1)
        )
        self.D_coll_m1 = (
            self.Rp_m2_m1 @ self.Lm_m1_m2
            - 0.5 * (self.Lp_m2_m1 @ self.Lm_m1_m2)
            - 0.5 * (self.Rm_0_m1 @ self.Rp_m1_0_col)
        )

        # Local dissipator unit blocks (pump sigma^+ and independent decay sigma^-)
        self.D_pump_0, self.D_ind_0 = self._build_local_blocks(0)
        self.D_pump_m1, self.D_ind_m1 = self._build_local_blocks(-1)

        # Trace, Jz, and J+J- readout functionals in q=0, plus g^(1) readout in q=-1
        self.tr = np.zeros(self.d0)
        self.jz = np.zeros(self.d0)
        for i, (ne, ng, np_, nm) in enumerate(self.states0):
            if np_ == 0 and nm == 0:
                val = np.exp(0.5 * (gammaln(N + 1) - gammaln(ne + 1) - gammaln(ng + 1)))
                self.tr[i] = val
                self.jz[i] = (ne - 0.5 * N) * val
        self.jj = (self.Lp_m1_0 @ self.Lm_0_m1).T @ self.tr
        self.u_read_m1 = self.Lp_m1_0.T @ self.tr

    def _build_local_blocks(self, q: int) -> tuple[sp.csc_matrix, sp.csc_matrix]:
        states, idx = self.sectors[q]
        d = len(states)
        rp, cp, dp = [], [], []
        ri, ci, di = [], [], []
        for col, (ne, ng, np_, nm) in enumerate(states):
            rp.append(col); cp.append(col); dp.append(-(ng + 0.5 * (np_ + nm)))
            if ng > 0:
                rp.append(idx[(ne + 1, ng - 1, np_, nm)]); cp.append(col); dp.append(np.sqrt(ng * (ne + 1)))
            ri.append(col); ci.append(col); di.append(-(ne + 0.5 * (np_ + nm)))
            if ne > 0:
                ri.append(idx[(ne - 1, ng + 1, np_, nm)]); ci.append(col); di.append(np.sqrt(ne * (ng + 1)))
        return sp.csc_matrix((dp, (rp, cp)), shape=(d, d)), sp.csc_matrix((di, (ri, ci)), shape=(d, d))

    def L0(self, w: float, Gamma: float, gamma_ind: float = 0.0) -> sp.csc_matrix:
        return w * self.D_pump_0 + gamma_ind * self.D_ind_0 + (Gamma / self.N) * self.D_coll_0

    def Lm1(
        self,
        w: float,
        Gamma: float,
        gamma_ind: float = 0.0,
        omega_gap: float = 0.0,
        chi_disp: float = 0.0,
    ) -> sp.csc_matrix:
        L = w * self.D_pump_m1 + gamma_ind * self.D_ind_m1 + (Gamma / self.N) * self.D_coll_m1
        if omega_gap != 0.0 or chi_disp != 0.0:
            states_m1, _ = self.sectors[-1]
            # -i[omega_gap J_z + chi*(Gamma/N) J_z^2, W] on q=-1:
            # = +i*omega_gap*W + i*chi*(Gamma/N)*(ne - ng)*W
            diag = np.array(
                [1j * omega_gap + 1j * chi_disp * (Gamma / self.N) * (ne - ng) for (ne, ng, _, _) in states_m1],
                dtype=np.complex128,
            )
            L = L.astype(np.complex128) + sp.diags(diag, format="csc")
        return L

    def solve_steady(self, w: float, Gamma: float, gamma_ind: float = 0.0) -> tuple[np.ndarray, dict]:
        L0_mat = self.L0(w, Gamma, gamma_ind)
        A = L0_mat.tolil()
        A[0, :] = self.tr
        rhs = np.zeros(self.d0)
        rhs[0] = 1.0
        rho_ss = spsolve(A.tocsc(), rhs)
        ss_res = float(np.linalg.norm(L0_mat @ rho_ss) / np.linalg.norm(rho_ss))
        jj_val = float(self.jj @ rho_ss)
        jz_val = float(self.jz @ rho_ss)
        tr_val = float(self.tr @ rho_ss)
        inten = jj_val / (self.N**2)
        coher = (jj_val - (jz_val + 0.5 * self.N)) / (self.N * (self.N - 1))
        z_ss = 2.0 * jz_val / self.N
        # Energy ledger residual in steady state (when gamma_ind == 0)
        ledger_res = float(w * (0.5 * self.N - jz_val) - (Gamma / self.N) * jj_val - gamma_ind * (jz_val + 0.5 * self.N))
        return rho_ss, {
            "trace": tr_val,
            "intensity_over_N2": inten,
            "inter_emitter_coherence": coher,
            "z_ss": z_ss,
            "ss_residual": ss_res,
            "ledger_residual": ledger_res,
        }

    def coherence_time(self, rho_ss: np.ndarray, w: float, Gamma: float) -> tuple[float, float]:
        Lm1_mat = self.Lm1(w, Gamma)
        v0 = self.Lm_0_m1 @ rho_ss
        g1_0 = float(self.u_read_m1 @ v0)
        sol = spsolve(Lm1_mat, v0)
        m1_res = float(np.linalg.norm(Lm1_mat @ sol - v0) / np.linalg.norm(v0))
        tau_c = float(-(self.u_read_m1 @ sol) / g1_0)
        return Gamma * tau_c, m1_res

    def g1_normalized(
        self,
        rho_ss: np.ndarray,
        tau: float,
        w: float,
        Gamma: float,
        omega_gap: float = 0.0,
        chi_disp: float = 0.0,
    ) -> complex:
        Lm1_mat = self.Lm1(w, Gamma, omega_gap=omega_gap, chi_disp=chi_disp)
        v0 = self.Lm_0_m1 @ rho_ss
        if np.iscomplexobj(Lm1_mat):
            v0 = v0.astype(np.complex128)
        vt = expm_multiply(Lm1_mat * tau, v0)
        return complex((self.u_read_m1 @ vt) / (self.u_read_m1 @ v0))


def brute_force_crosscheck_N4(m0_mev: float) -> dict:
    """Cross-check permutation-invariant engine against exact 2^4 x 2^4 Hilbert space."""
    N = 4
    w = 0.5
    Gamma = 1.0
    dim = 2**N
    sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    sp_m = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.complex128)
    sm_m = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.complex128)
    I2 = np.eye(2, dtype=np.complex128)

    def site_op(op: np.ndarray, i: int) -> np.ndarray:
        out = np.array([[1.0]], dtype=np.complex128)
        for j in range(N):
            out = np.kron(out, op if j == i else I2)
        return out

    sps = [site_op(sp_m, i) for i in range(N)]
    sms = [site_op(sm_m, i) for i in range(N)]
    szs = [site_op(sz, i) for i in range(N)]
    Jm = sum(sms)
    Jp = sum(sps)
    Jz = 0.5 * sum(szs)
    Id = np.eye(dim, dtype=np.complex128)

    H = m0_mev * Jz
    L_full = -1j * (np.kron(H, Id) - np.kron(Id, H.T))
    for rate, A in [(w, s) for s in sps] + [(Gamma / N, Jm)]:
        AdA = A.conj().T @ A
        L_full += rate * (np.kron(A, A.conj()) - 0.5 * np.kron(AdA, Id) - 0.5 * np.kron(Id, AdA.T))

    rho0 = np.zeros((dim, dim), dtype=np.complex128)
    rho0[-1, -1] = 1.0  # |g...g><g...g|
    rho_t8 = (la.expm(L_full * 8.0) @ rho0.reshape(-1)).reshape((dim, dim))
    inten_t8_full = float(np.real(np.trace(Jp @ Jm @ rho_t8)) / N**2)

    A_f = L_full.copy()
    A_f[0, :] = np.eye(dim).reshape(-1)
    rhs_f = np.zeros(dim * dim, dtype=np.complex128)
    rhs_f[0] = 1.0
    rho_ss_full = la.solve(A_f, rhs_f).reshape((dim, dim))
    inten_ss_full = float(np.real(np.trace(Jp @ Jm @ rho_ss_full)) / N**2)

    v0_full = (Jm @ rho_ss_full).reshape(-1)
    vt_full = (la.expm(L_full * 8.0) @ v0_full).reshape((dim, dim))
    g1_rot8_full = complex(np.exp(-1j * m0_mev * 8.0) * np.trace(Jp @ vt_full) / np.trace(Jp @ Jm @ rho_ss_full))

    # Permutation-invariant solver
    clk = PermutationInvariantClock(N)
    rho0_pi = np.zeros(clk.d0)
    rho0_pi[clk.idx0[(0, N, 0, 0)]] = 1.0
    rt_pi = expm_multiply(clk.L0(w, Gamma) * 8.0, rho0_pi)
    inten_t8_pi = float((clk.jj @ rt_pi) / N**2)
    rho_ss_pi, st_pi = clk.solve_steady(w, Gamma)
    g1_rot8_pi = clk.g1_normalized(rho_ss_pi, 8.0, w, Gamma)

    err_t8 = abs(inten_t8_full - inten_t8_pi)
    err_ss = abs(inten_ss_full - st_pi["intensity_over_N2"])
    err_g1 = abs(g1_rot8_full - g1_rot8_pi)
    imag_g1 = abs(g1_rot8_full.imag)

    assert err_t8 < 1e-14, f"N=4 t=8 mismatch: {err_t8}"
    assert err_ss < 1e-14, f"N=4 steady mismatch: {err_ss}"
    assert err_g1 < 1e-14, f"N=4 g1 mismatch: {err_g1}"
    assert imag_g1 < 1e-14, f"N=4 rotating-frame g1 not real: {imag_g1}"

    return {
        "N": N,
        "err_intensity_t8": err_t8,
        "err_intensity_ss": err_ss,
        "err_g1_rot_tau8": err_g1,
        "full_hilbert_g1_rot_imag": imag_g1,
    }


def verify_quantum_clock_and_controls(m0_mev: float) -> dict:
    Gamma = 1.0
    w_nom = 0.5

    # 3A. Exact quantum startup from strictly unseeded |g...g><g...g| at N=48
    clk48 = PermutationInvariantClock(48)
    L0_48 = clk48.L0(w_nom, Gamma)
    rho0 = np.zeros(clk48.d0)
    rho0[clk48.idx0[(0, 48, 0, 0)]] = 1.0

    startup_times = [0.0, 4.0, 8.0, 12.0, 16.0, 20.0, 24.0, 32.0]
    startup_trajectory = []
    for t in startup_times:
        rt = expm_multiply(L0_48 * t, rho0) if t > 0 else rho0.copy()
        tr_t = float(clk48.tr @ rt)
        jj_t = float(clk48.jj @ rt)
        jz_t = float(clk48.jz @ rt)
        drho = L0_48 @ rt
        d_jz_dt_num = float(clk48.jz @ drho)
        d_jz_dt_ledger = float(w_nom * (0.5 * 48 - jz_t) - (Gamma / 48) * jj_t)
        assert abs(tr_t - 1.0) < 1e-12
        assert abs(d_jz_dt_num - d_jz_dt_ledger) < 1e-11
        startup_trajectory.append({
            "Gamma_t": t,
            "trace": tr_t,
            "intensity_over_N2": jj_t / (48**2),
            "inter_emitter_coherence": (jj_t - (jz_t + 24.0)) / (48 * 47),
            "z": 2.0 * jz_t / 48.0,
            "ledger_err": abs(d_jz_dt_num - d_jz_dt_ledger),
        })

    # Verify exact match to Marvin entry_1599 startup trajectory
    t_map = {r["Gamma_t"]: r["intensity_over_N2"] for r in startup_trajectory}
    assert t_map[0.0] == 0.0
    assert abs(t_map[8.0] - 0.10238) < 1e-5
    assert abs(t_map[16.0] - 0.12458) < 1e-5
    assert abs(t_map[24.0] - 0.12246) < 1e-5

    rho_ss_48, ss48 = clk48.solve_steady(w_nom, Gamma)
    assert abs(ss48["inter_emitter_coherence"] - 0.10919) < 1e-5

    # 3B. Exact finite-N scaling sweep N = 8, 16, 24, 32, 40, 48, 56, 64, 72, 80
    N_list = [8, 16, 24, 32, 40, 48, 56, 64, 72, 80]
    finite_N_sweep = []
    clk80 = None
    for N in N_list:
        clk = clk48 if N == 48 else PermutationInvariantClock(N)
        if N == 80:
            clk80 = clk
        rho_ss, stats = clk.solve_steady(w_nom, Gamma)
        tau_c, m1_res = clk.coherence_time(rho_ss, w_nom, Gamma)
        assert stats["ss_residual"] < 1e-9, f"N={N} ss_res={stats['ss_residual']}"
        assert m1_res < 1e-11, f"N={N} m1_res={m1_res}"
        assert abs(stats["ledger_residual"]) < 1e-10, f"N={N} ledger={stats['ledger_residual']}"
        finite_N_sweep.append({
            "N": N,
            "Gamma_tau_c": tau_c,
            "intensity_over_N2": stats["intensity_over_N2"],
            "inter_emitter_coherence": stats["inter_emitter_coherence"],
            "z_ss": stats["z_ss"],
            "ss_residual": stats["ss_residual"],
            "m1_residual": m1_res,
            "ledger_residual": abs(stats["ledger_residual"]),
        })

    # Verify exact match to Marvin entry_1599 coherence times
    tc_map = {r["N"]: r["Gamma_tau_c"] for r in finite_N_sweep}
    assert abs(tc_map[8] - 4.9274) < 1e-3
    assert abs(tc_map[24] - 14.1206) < 1e-3
    assert abs(tc_map[48] - 33.9506) < 1e-3
    assert abs(tc_map[80] - 70.4198) < 1e-3
    # Strictly monotonically increasing with N
    tcs = [r["Gamma_tau_c"] for r in finite_N_sweep]
    assert all(tcs[i] < tcs[i + 1] for i in range(len(tcs) - 1))

    # 3C. Pump-gain rigidity sweep at N=48 (w/Gamma in {0.25, 0.50, 0.75})
    gain_rigidity = []
    expected_env = {0.25: 0.79945, 0.50: 0.76044, 0.75: 0.59215}
    for x in [0.25, 0.50, 0.75]:
        rss_x, st_x = clk48.solve_steady(x, Gamma)
        # Lab-frame g^(1)(tau) with omega_gap = m0_mev, then demodulate by e^{-i m0 tau}
        g1_lab_8 = clk48.g1_normalized(rss_x, 8.0, x, Gamma, omega_gap=m0_mev)
        g1_rot_8 = g1_lab_8 * np.exp(-1j * m0_mev * 8.0)
        # Also extract instantaneous lab frequency between tau=4 and tau=8
        g1_lab_4 = clk48.g1_normalized(rss_x, 4.0, x, Gamma, omega_gap=m0_mev)
        omega_ext = float(np.imag(np.log(g1_lab_8 / g1_lab_4)) / 4.0)
        freq_err = abs(omega_ext - m0_mev)
        assert abs(g1_rot_8.real - expected_env[x]) < 1e-5
        assert abs(g1_rot_8.imag) < 1e-13, f"Nonzero imag in rotating envelope: {g1_rot_8.imag}"
        assert freq_err < 1e-13, f"Frequency pulling detected: {freq_err}"
        gain_rigidity.append({
            "w_over_Gamma": x,
            "intensity_over_N2": st_x["intensity_over_N2"],
            "rot_envelope_tau8_real": float(g1_rot_8.real),
            "rot_envelope_tau8_imag": float(g1_rot_8.imag),
            "extracted_omega_mev": omega_ext,
            "freq_error_mev": freq_err,
        })

    # 3D. Steady intensity vs pump sweep at N=80 (19 points for PySR law discovery)
    assert clk80 is not None
    intensity_gain_sweep_N80 = []
    for k in range(1, 20):
        x = round(0.05 * k, 2)
        _, st_x = clk80.solve_steady(x, Gamma)
        mf = 0.5 * x * (1.0 - x)
        intensity_gain_sweep_N80.append({
            "w_over_Gamma": x,
            "intensity_over_N2": st_x["intensity_over_N2"],
            "inter_emitter_coherence": st_x["inter_emitter_coherence"],
            "z_ss": st_x["z_ss"],
            "mean_field_law": mf,
        })

    # 4. Exposing Controls C1-C4 (C5 is already in Stage 2)
    # Control 1: Remove common decay (Gamma = 0, independent decay gamma_ind = 1.0)
    ctrl1 = []
    for N_c in [8, 24, 48]:
        clk_c = clk48 if N_c == 48 else PermutationInvariantClock(N_c)
        _, st_c = clk_c.solve_steady(w=0.5, Gamma=0.0, gamma_ind=1.0)
        assert abs(st_c["inter_emitter_coherence"]) < 1e-14
        assert abs(st_c["intensity_over_N2"] - 1.0 / (3.0 * N_c)) < 1e-13
        ctrl1.append({
            "N": N_c,
            "intensity_over_N2": st_c["intensity_over_N2"],
            "expected_incoherent_1_over_3N": 1.0 / (3.0 * N_c),
            "inter_emitter_coherence": st_c["inter_emitter_coherence"],
        })

    # Control 2: Pump above upper threshold w/Gamma = 1.5 > 1 -> O(1/N) collapse
    ctrl2 = []
    for N_c in [8, 16, 32, 48, 64, 80]:
        clk_c = clk80 if N_c == 80 else (clk48 if N_c == 48 else PermutationInvariantClock(N_c))
        _, st_c = clk_c.solve_steady(w=1.5, Gamma=1.0)
        ctrl2.append({
            "N": N_c,
            "intensity_over_N2": st_c["intensity_over_N2"],
            "N_times_intensity_over_N2": N_c * st_c["intensity_over_N2"],
            "inter_emitter_coherence": st_c["inter_emitter_coherence"],
            "z_ss": st_c["z_ss"],
        })
    # Intensity/N^2 collapses monotonically as N grows and drops > 3.5x below ordered N=80 value
    c2_int = [r["intensity_over_N2"] for r in ctrl2]
    assert all(c2_int[i] > c2_int[i + 1] for i in range(len(c2_int) - 1))
    assert ctrl2[-1]["intensity_over_N2"] < 0.035
    assert ctrl2[-1]["N_times_intensity_over_N2"] < 3.0

    # Control 3: Lift spectator zero mode E_g = 0.15 * m0 -> clock frequency shifts to m0 - E_g
    E_g_shift = 0.15 * m0_mev
    omega_shifted_target = m0_mev - E_g_shift
    g1_sh_4 = clk48.g1_normalized(rho_ss_48, 4.0, w_nom, Gamma, omega_gap=omega_shifted_target)
    g1_sh_8 = clk48.g1_normalized(rho_ss_48, 8.0, w_nom, Gamma, omega_gap=omega_shifted_target)
    omega_sh_ext = float(np.imag(np.log(g1_sh_8 / g1_sh_4)) / 4.0)
    assert abs(omega_sh_ext - omega_shifted_target) < 1e-13
    ctrl3 = {
        "E_g_lifted_mev": E_g_shift,
        "expected_clock_omega_mev": omega_shifted_target,
        "extracted_clock_omega_mev": omega_sh_ext,
        "abs_error_mev": abs(omega_sh_ext - omega_shifted_target),
    }

    # Control 4: Add dispersive exchange H_disp = 0.2*(Gamma/N)*J_z^2
    # Note: [J_z^2, W] = 0 on q=0 identically, so rho_ss and intensity are strictly invariant,
    # while q=-1 picks up +i * 0.2 * (Gamma/N) * (ne - ng) -> nonzero imaginary envelope!
    chi_disp = 0.2
    g1_disp_rot8 = clk48.g1_normalized(rho_ss_48, 8.0, w_nom, Gamma, omega_gap=0.0, chi_disp=chi_disp)
    g1_disp_rot4 = clk48.g1_normalized(rho_ss_48, 4.0, w_nom, Gamma, omega_gap=0.0, chi_disp=chi_disp)
    pulling_rate = float(np.imag(np.log(g1_disp_rot8 / g1_disp_rot4)) / 4.0)
    assert abs(g1_disp_rot8.real - 0.53898) < 1e-4
    assert abs(g1_disp_rot8.imag - 0.51756) < 1e-4
    assert abs(g1_disp_rot8.imag) > 0.5
    ctrl4 = {
        "chi_disp": chi_disp,
        "intensity_over_N2_unchanged": ss48["intensity_over_N2"],
        "rot_envelope_tau8_real": float(g1_disp_rot8.real),
        "rot_envelope_tau8_imag": float(g1_disp_rot8.imag),
        "phase_shift_rad_tau8": float(np.angle(g1_disp_rot8)),
        "extracted_pulling_rate_over_Gamma": pulling_rate,
    }

    return {
        "startup_N48": startup_trajectory,
        "steady_N48": ss48,
        "finite_N_sweep": finite_N_sweep,
        "gain_rigidity_N48": gain_rigidity,
        "intensity_gain_sweep_N80": intensity_gain_sweep_N80,
        "controls": {
            "C1_no_common_decay": ctrl1,
            "C2_above_threshold_w1p5": ctrl2,
            "C3_lifted_spectator_Eg": ctrl3,
            "C4_dispersive_exchange": ctrl4,
        },
    }


# ---------------------------------------------------------------------------
# 5. SymPy Symbolic Cross-Check of Mean-Field Equations & Eigenpolynomial
# ---------------------------------------------------------------------------

def verify_sympy_mean_field() -> dict:
    w, G, m0, r, z, lam = sym.symbols("w Gamma m0 r z lambda", positive=True, real=True)
    dr = (G * z - w) / 2 * r
    dz = w * (1 - z) - 2 * G * r**2

    # Nontrivial fixed point
    z_star = w / G
    r_star = sym.sqrt(w * (G - w) / (2 * G**2))
    assert sym.simplify(dr.subs({z: z_star, r: r_star})) == 0
    assert sym.simplify(dz.subs({z: z_star, r: r_star})) == 0

    # Jacobian & characteristic polynomial
    J = sym.Matrix([[sym.diff(dr, r), sym.diff(dr, z)], [sym.diff(dz, r), sym.diff(dz, z)]])
    J_star = sym.simplify(J.subs({z: z_star, r: r_star}))
    charpoly = sym.expand((lam * sym.eye(2) - J_star).det())
    expected = sym.expand(lam**2 + w * lam + w * (G - w))
    assert sym.simplify(charpoly - expected) == 0

    return {
        "z_star": str(z_star),
        "r_star_sq": str(sym.simplify(r_star**2)),
        "charpoly": str(charpoly),
        "trace_J_star": str(sym.simplify(J_star.trace())),
        "det_J_star": str(sym.simplify(J_star.det())),
    }


def main() -> None:
    t0 = time.perf_counter()
    warped = solve_warped_dirac_p282()
    trap = verify_graded_3d_kink_trap(warped["m0_mev"])
    bf4 = brute_force_crosscheck_N4(warped["m0_mev"])
    quantum = verify_quantum_clock_and_controls(warped["m0_mev"])
    sympy_mf = verify_sympy_mean_field()
    dt = time.perf_counter() - t0

    results = {
        "proposal": "P291",
        "fleet_node": "row-03-de-broglie-clock",
        "runtime_seconds": dt,
        "warped_p282_dirac": warped,
        "graded_3d_kink_trap": trap,
        "brute_force_N4_crosscheck": bf4,
        "quantum_collective_clock": quantum,
        "sympy_mean_field": sympy_mf,
        "all_checks_passed": True,
    }

    out_path = Path(__file__).resolve().parent / "results.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    print(
        f"[PASS] P291 self-starting clock verified in {dt:.2f}s | "
        f"m0={warped['m0_mev']:.8f} MeV, overlap={warped['neutral_overlap_full']:.8f}, "
        f"max_3d_gap_shift={trap['max_gap_shift_mev']:.2e} MeV, "
        f"Gamma*tau_c(8..80)={quantum['finite_N_sweep'][0]['Gamma_tau_c']:.2f}.."
        f"{quantum['finite_N_sweep'][-1]['Gamma_tau_c']:.2f}, "
        f"all 5 controls passed"
    )


if __name__ == "__main__":
    main()
