#!/usr/bin/env python3
"""
High-resolution 4D Brillouin-torus vacuum polarization, two-polarization curl-curl
Euclidean pole extraction, anisotropic hopping wave-speed mutation, deleted-contact
Ward violation control, and finite-N pure-scalar plaquette observable checks for P288.

Uses the exact 11-FFT real-space bubble decomposition of the 4D lattice scalar loop
(verified against direct 4D Brillouin-zone summation on L=10^4 to < 1e-14).
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

# Pin single-thread BLAS before importing NumPy/SciPy
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
from scipy.integrate import quad
from scipy.special import i0, i1


def compute_pi_fft(L: int, kappas: list[float] | np.ndarray, include_contact: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact 4D Brillouin-torus Pi_{mu,nu}(q)/N for all q in L^4 via 11 FFTs.

    Exact identity derived via Parseval's theorem on the discrete 4-torus:
      G(x) = (1/L^4) sum_p exp(i p.x) / D(p),  D(p) = 1 - 2 sum_mu kappa_mu cos(p_mu),
      Pi_{mu,nu}(q)/N = 2 kappa_mu delta_{mu,nu} G(hat_mu)
        + 2 kappa_mu kappa_nu exp(i(q_mu - q_nu)/2) sum_y exp(-i q.y)
          [G(y - hat_mu) G(y + hat_nu) - G(y - hat_mu + hat_nu) G(y)].
    """
    kappas_arr = np.asarray(kappas, dtype=np.float64)
    p1d = 2.0 * np.pi * np.arange(L, dtype=np.float64) / L
    c1d = np.cos(p1d)
    D = (
        1.0
        - 2.0 * kappas_arr[0] * c1d[:, None, None, None]
        - 2.0 * kappas_arr[1] * c1d[None, :, None, None]
        - 2.0 * kappas_arr[2] * c1d[None, None, :, None]
        - 2.0 * kappas_arr[3] * c1d[None, None, None, :]
    )
    G = np.fft.ifftn(1.0 / D).real
    half_phase = np.exp(0.5j * p1d)

    Pi = np.zeros((4, 4, L, L, L, L), dtype=np.float64)
    for mu in range(4):
        idx = [0, 0, 0, 0]
        idx[mu] = 1
        contact = (2.0 * kappas_arr[mu] * G[tuple(idx)]) if include_contact else 0.0
        G_m = np.roll(G, shift=1, axis=mu)
        for nu in range(mu, 4):
            G_p = np.roll(G, shift=-1, axis=nu)
            G_mp = np.roll(G_m, shift=-1, axis=nu)
            Fk = np.fft.fftn(G_m * G_p - G_mp * G)
            if mu != nu:
                sh_mu = [1, 1, 1, 1]
                sh_mu[mu] = L
                sh_nu = [1, 1, 1, 1]
                sh_nu[nu] = L
                phase = half_phase.reshape(sh_mu) * np.conj(half_phase).reshape(sh_nu)
                prod = 2.0 * kappas_arr[mu] * kappas_arr[nu] * (Fk * phase)
                assert np.max(np.abs(prod.imag)) < 1e-12
                val = prod.real
            else:
                assert np.max(np.abs(Fk.imag)) < 1e-12
                val = 2.0 * kappas_arr[mu] * kappas_arr[nu] * Fk.real + contact
            Pi[mu, nu] = val
            if mu != nu:
                Pi[nu, mu] = val
    return Pi, G


def compute_exact_stiffness_integral(L: int, kappas: list[float] | np.ndarray) -> dict[str, float]:
    """Exact q->0 stiffness beta_{mu,nu}/N = 8 kappa_mu^2 kappa_nu^2 <sin^2 p_mu sin^2 p_nu / D(p)^4>."""
    kappas_arr = np.asarray(kappas, dtype=np.float64)
    p1d = 2.0 * np.pi * np.arange(L, dtype=np.float64) / L
    c1d = np.cos(p1d)
    s2 = np.sin(p1d) ** 2
    D = (
        1.0
        - 2.0 * kappas_arr[0] * c1d[:, None, None, None]
        - 2.0 * kappas_arr[1] * c1d[None, :, None, None]
        - 2.0 * kappas_arr[2] * c1d[None, None, :, None]
        - 2.0 * kappas_arr[3] * c1d[None, None, None, :]
    )
    invD4 = D ** (-4)
    beta_01 = float(8.0 * (kappas_arr[0] ** 2) * (kappas_arr[1] ** 2) * np.mean(s2[:, None, None, None] * s2[None, :, None, None] * invD4))
    beta_12 = float(8.0 * (kappas_arr[1] ** 2) * (kappas_arr[2] ** 2) * np.mean(s2[None, :, None, None] * s2[None, None, :, None] * invD4))
    return {
        "beta_01_over_N": beta_01,
        "beta_12_over_N": beta_12,
        "c_gamma_exact_stiffness": float(np.sqrt(beta_12 / beta_01)),
    }


def cross_check_fft_vs_direct(L: int = 10) -> dict[str, float]:
    """Direct 4D Brillouin-zone sum cross-check on L=10^4 for isotropic and anisotropic kappas."""
    p1d = 2.0 * np.pi * np.arange(L, dtype=np.float64) / L
    P0, P1, P2, P3 = np.meshgrid(p1d, p1d, p1d, p1d, indexing="ij")
    Ps = [P0, P1, P2, P3]
    test_qs = [(0, 0, 0, 0), (1, 0, 0, 0), (1, 2, 0, 0), (2, 1, 3, 4), (5, 3, 2, 1)]

    results = {}
    for name, kappas in [("isotropic", [0.03, 0.03, 0.03, 0.03]), ("anisotropic", [0.045, 0.03, 0.03, 0.03])]:
        Pi_fft, _ = compute_pi_fft(L, kappas)
        D0 = 1.0 - 2.0 * sum(kappas[m] * np.cos(Ps[m]) for m in range(4))
        contact = [2.0 * kappas[m] * float(np.mean(np.cos(Ps[m]) / D0)) for m in range(4)]
        max_abs_err = 0.0
        for q_idx in test_qs:
            q = [2.0 * np.pi * i / L for i in q_idx]
            Dq = 1.0 - 2.0 * sum(kappas[m] * np.cos(Ps[m] + q[m]) for m in range(4))
            S = [np.sin(Ps[m] + 0.5 * q[m]) for m in range(4)]
            Pi_dir = np.zeros((4, 4), dtype=np.float64)
            for mu in range(4):
                for nu in range(4):
                    Pi_dir[mu, nu] = (contact[mu] if mu == nu else 0.0) - 4.0 * kappas[mu] * kappas[nu] * float(
                        np.mean(S[mu] * S[nu] / (D0 * Dq))
                    )
            err = float(np.max(np.abs(Pi_dir - Pi_fft[:, :, q_idx[0], q_idx[1], q_idx[2], q_idx[3]])))
            max_abs_err = max(max_abs_err, err)
        results[f"max_abs_err_{name}"] = max_abs_err
    return results


def ward_residual_summary(Pi: np.ndarray, L: int) -> dict[str, float]:
    """Global lattice Ward residual |qhat . Pi| / ||Pi|| across the entire L^4 torus."""
    q1d = 2.0 * np.pi * np.arange(L, dtype=np.float64) / L
    qh = 2.0 * np.sin(0.5 * q1d)
    w = (
        qh[:, None, None, None] * Pi[0]
        + qh[None, :, None, None] * Pi[1]
        + qh[None, None, :, None] * Pi[2]
        + qh[None, None, None, :] * Pi[3]
    )
    pi_max = float(np.max(np.abs(Pi)))
    w_max = float(np.max(np.abs(w)))
    # Also check ratio at lowest nonzero momentum q=(1,0,0,0)
    M1 = Pi[:, :, 1, 0, 0, 0]
    qvec = np.array([qh[1], 0.0, 0.0, 0.0])
    low_q_rel = float(np.linalg.norm(qvec @ M1) / (np.linalg.norm(qvec) * np.linalg.norm(M1)))
    # And zero-momentum photon mass Pi_{11}(0)
    m_sq_zero = float(Pi[1, 1, 0, 0, 0, 0])
    return {
        "global_max_rel_ward": w_max / pi_max,
        "low_q_rel_ward": low_q_rel,
        "pi_11_at_q0": m_sq_zero,
    }


def extract_curl_curl_modes(Pi: np.ndarray, L: int, k_int: tuple[int, int, int], tau_eval: int = 6) -> dict[str, float]:
    """Invert Pi on qhat_perp, contract with two orthogonal spatial curls + longitudinal electric mode,
    inverse-FFT q0 -> tau, and extract exact periodic cosh effective energies E1, E2."""
    q1d = 2.0 * np.pi * np.arange(L, dtype=np.float64) / L
    qh1d = 2.0 * np.sin(0.5 * q1d)
    k1, k2, k3 = k_int
    k_cont = np.array([q1d[k1], q1d[k2], q1d[k3]], dtype=np.float64)
    # Fold to [-pi, pi) for continuum |k|
    k_cont = np.where(k_cont > np.pi, k_cont - 2.0 * np.pi, k_cont)
    k_norm_cont = float(np.linalg.norm(k_cont))
    khat = np.array([qh1d[k1], qh1d[k2], qh1d[k3]], dtype=np.float64)
    khat_norm = float(np.linalg.norm(khat))

    # Orthonormal transverse basis {e1, e2} perpendicular to khat
    ref = np.array([1.0, 0.0, 0.0]) if abs(khat[0] / khat_norm) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(khat, ref)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(khat, e1)
    e2 /= np.linalg.norm(e2)

    # Spatial curl vectors v^(a) = (0, e^(a) x khat), manifestly orthogonal to qhat for all q0
    v1 = np.zeros(4, dtype=np.float64)
    v1[1:] = np.cross(e1, khat)
    v2 = np.zeros(4, dtype=np.float64)
    v2[1:] = np.cross(e2, khat)
    V = np.stack([v1, v2], axis=1)

    G_tr = np.zeros((2, 2, L), dtype=np.float64)
    G_long = np.zeros(L, dtype=np.float64)
    max_ward_eig_misalign = 0.0

    for n0 in range(L):
        qhat = np.array([qh1d[n0], khat[0], khat[1], khat[2]], dtype=np.float64)
        M = Pi[:, :, n0, k1, k2, k3]
        evals, evecs = np.linalg.eigh(M)
        q_unit = qhat / np.linalg.norm(qhat)
        overlaps = np.abs(evecs.T @ q_unit)
        zero_idx = int(np.argmax(overlaps))
        max_ward_eig_misalign = max(max_ward_eig_misalign, float(1.0 - overlaps[zero_idx]))
        inv_evals = np.zeros(4, dtype=np.float64)
        for j in range(4):
            if j != zero_idx:
                inv_evals[j] = 1.0 / evals[j]
        Mpinv = (evecs * inv_evals) @ evecs.T
        G_tr[:, :, n0] = V.T @ Mpinv @ V
        v0 = np.array([-khat_norm**2, qhat[0] * khat[0], qhat[0] * khat[1], qhat[0] * khat[2]], dtype=np.float64) / khat_norm
        G_long[n0] = float(v0 @ Mpinv @ v0)

    C_tr = np.fft.ifft(G_tr, axis=2).real
    C_long = np.fft.ifft(G_long).real

    ev_m = np.linalg.eigvalsh(C_tr[:, :, tau_eval - 1])
    ev_0 = np.linalg.eigvalsh(C_tr[:, :, tau_eval])
    ev_p = np.linalg.eigvalsh(C_tr[:, :, tau_eval + 1])
    E1 = float(np.arccosh(0.5 * (ev_p[0] + ev_m[0]) / ev_0[0]))
    E2 = float(np.arccosh(0.5 * (ev_p[1] + ev_m[1]) / ev_0[1]))
    # Also check tau plateau stability between tau_eval and tau_eval + 2
    ev_m2 = np.linalg.eigvalsh(C_tr[:, :, tau_eval + 1])
    ev_02 = np.linalg.eigvalsh(C_tr[:, :, tau_eval + 2])
    ev_p2 = np.linalg.eigvalsh(C_tr[:, :, tau_eval + 3])
    E1_shift = float(np.arccosh(0.5 * (ev_p2[0] + ev_m2[0]) / ev_02[0]))

    return {
        "k_int": list(k_int),
        "k_norm_cont": k_norm_cont,
        "khat_norm": khat_norm,
        "E_pol1": E1,
        "E_pol2": E2,
        "pol_split_rel": abs(E1 - E2) / (0.5 * (E1 + E2)),
        "plateau_drift_rel": abs(E1 - E1_shift) / E1,
        "longitudinal_contact_ratio_tau": float(abs(C_long[tau_eval] / C_long[0])),
        "max_ward_eig_misalign": max_ward_eig_misalign,
    }


def run_scalar_only_checks() -> dict:
    """Verify E[U|z] conditional-mean identity, pure-scalar 4-cycle plaquette vs exact HS,
    and finite-N link-disjoint opposite cube-face plaquette correlator."""
    rng = np.random.default_rng(288)

    # 1. Exact conditional-mean quadrature check
    kap_q = 0.06
    max_cond_err = 0.0
    for _ in range(12):
        s = rng.normal() + 1j * rng.normal()
        num_re, _ = quad(lambda th: np.cos(th) * np.exp(2.0 * kap_q * np.real(np.exp(1j * th) * s)), 0.0, 2.0 * np.pi, epsabs=1e-13, epsrel=1e-13)
        num_im, _ = quad(lambda th: np.sin(th) * np.exp(2.0 * kap_q * np.real(np.exp(1j * th) * s)), 0.0, 2.0 * np.pi, epsabs=1e-13, epsrel=1e-13)
        den, _ = quad(lambda th: np.exp(2.0 * kap_q * np.real(np.exp(1j * th) * s)), 0.0, 2.0 * np.pi, epsabs=1e-13, epsrel=1e-13)
        eu_quad = (num_re + 1j * num_im) / den
        eu_exact = (np.conj(s) / abs(s)) * (i1(2.0 * kap_q * abs(s)) / i0(2.0 * kap_q * abs(s)))
        max_cond_err = max(max_cond_err, float(abs(eu_quad - eu_exact)))

    # 2. Pure-scalar (ZERO gauge variables in sampler!) 4-cycle plaquette vs exact HS flux integral
    N_cyc = 4
    kap_cyc = 0.12
    ms = np.arange(4, dtype=np.float64)

    def det_4cycle(F: float) -> float:
        return float(np.prod(1.0 - 2.0 * kap_cyc * np.cos((F + 2.0 * np.pi * ms) / 4.0)))

    Z_ex, _ = quad(lambda F: det_4cycle(F) ** (-N_cyc), 0.0, 2.0 * np.pi, epsabs=1e-13, epsrel=1e-13)
    cosF_ex, _ = quad(lambda F: np.cos(F) * det_4cycle(F) ** (-N_cyc), 0.0, 2.0 * np.pi, epsabs=1e-13, epsrel=1e-13)
    cosF_ex /= Z_ex
    beta_cyc = 2.0 * N_cyc * (kap_cyc ** 4)
    cosF_lead = float(i1(beta_cyc) / i0(beta_cyc))

    n_mc = 400000
    z = (rng.normal(size=(n_mc, 4, N_cyc)) + 1j * rng.normal(size=(n_mc, 4, N_cyc))) / np.sqrt(2.0)
    cyc_edges = [(0, 1), (1, 2), (2, 3), (3, 0)]
    w = np.ones(n_mc, dtype=np.float64)
    W_plaq = np.ones(n_mc, dtype=np.complex128)
    for a, b in cyc_edges:
        se = np.sum(np.conj(z[:, a, :]) * z[:, b, :], axis=1)
        ase = np.abs(se)
        i0_v = i0(2.0 * kap_cyc * ase)
        i1_v = i1(2.0 * kap_cyc * ase)
        w *= i0_v
        safe_ase = np.where(ase > 0.0, ase, 1.0)
        ratio = np.where(ase > 0.0, i1_v / (i0_v * safe_ase), kap_cyc)
        W_plaq *= np.conj(se) * ratio
    w_norm = w / np.sum(w)
    reW_mean = float(np.sum(w_norm * W_plaq.real))
    reW_se = float(np.sqrt(np.sum((w_norm ** 2) * ((W_plaq.real - reW_mean) ** 2))))
    ess = float(1.0 / np.sum(w_norm ** 2))

    # 3. Finite-N exact Gibbs check on 2x2x2 cube: opposite link-disjoint & site-disjoint plaquettes
    def sid(x: int, y: int, zc: int) -> int:
        return x + 2 * y + 4 * zc

    cube_edges = []
    for x in range(2):
        for y in range(2):
            for zc in range(2):
                if x == 0:
                    cube_edges.append((sid(0, y, zc), sid(1, y, zc)))
                if y == 0:
                    cube_edges.append((sid(x, 0, zc), sid(x, 1, zc)))
                if zc == 0:
                    cube_edges.append((sid(x, y, 0), sid(x, y, 1)))
    edge_idx = {e: i for i, e in enumerate(cube_edges)}

    def face_edges(fz: int) -> list[tuple[int, int]]:
        verts = [(0, 0, fz), (1, 0, fz), (1, 1, fz), (0, 1, fz)]
        out = []
        for k in range(4):
            u = sid(*verts[k])
            v = sid(*verts[(k + 1) % 4])
            if (u, v) in edge_idx:
                out.append((edge_idx[(u, v)], 1))
            else:
                out.append((edge_idx[(v, u)], -1))
        return out

    f0 = face_edges(0)
    f1 = face_edges(1)
    assert set(i for i, _ in f0).isdisjoint(set(i for i, _ in f1))

    N_cube = 64
    kap_cube = 0.28
    n_burn = 1000
    n_meas = 20000
    theta = np.zeros(len(cube_edges), dtype=np.float64)
    imU01 = np.empty(n_meas, dtype=np.float64)
    imW01 = np.empty(n_meas, dtype=np.float64)
    reU0 = np.empty(n_meas, dtype=np.float64)
    reW0 = np.empty(n_meas, dtype=np.float64)

    for step in range(n_burn + n_meas):
        M = np.eye(8, dtype=np.complex128)
        for ie, (u, v) in enumerate(cube_edges):
            U = np.exp(1j * theta[ie])
            M[u, v] -= kap_cube * U
            M[v, u] -= kap_cube * np.conj(U)
        L_chol = np.linalg.cholesky(M)
        eta = (rng.normal(size=(8, N_cube)) + 1j * rng.normal(size=(8, N_cube))) / np.sqrt(2.0)
        z_s = np.linalg.solve(L_chol.conj().T, eta)
        s_e = np.array([np.vdot(z_s[u], z_s[v]) for (u, v) in cube_edges])
        ase = np.abs(s_e)
        W_e = (np.conj(s_e) / np.where(ase > 0.0, ase, 1.0)) * (i1(2.0 * kap_cube * ase) / i0(2.0 * kap_cube * ase))
        theta = rng.vonmises(-np.angle(s_e), 2.0 * kap_cube * ase)
        U_e = np.exp(1j * theta)
        if step >= n_burn:
            idx_m = step - n_burn
            U0 = np.prod([U_e[i] if sg == 1 else np.conj(U_e[i]) for i, sg in f0])
            U1 = np.prod([U_e[i] if sg == 1 else np.conj(U_e[i]) for i, sg in f1])
            W0 = np.prod([W_e[i] if sg == 1 else np.conj(W_e[i]) for i, sg in f0])
            W1 = np.prod([W_e[i] if sg == 1 else np.conj(W_e[i]) for i, sg in f1])
            imU01[idx_m] = U0.imag * U1.imag
            imW01[idx_m] = W0.imag * W1.imag
            reU0[idx_m] = U0.real
            reW0[idx_m] = W0.real

    def block_stats(arr: np.ndarray, n_blocks: int = 50) -> tuple[float, float]:
        bl = arr.reshape(n_blocks, -1).mean(axis=1)
        return float(np.mean(arr)), float(np.std(bl, ddof=1) / np.sqrt(n_blocks))

    m_reU, se_reU = block_stats(reU0)
    m_reW, se_reW = block_stats(reW0)
    m_imU, se_imU = block_stats(imU01)
    m_imW, se_imW = block_stats(imW01)

    return {
        "conditional_mean_quadrature_max_err": max_cond_err,
        "pure_scalar_4cycle": {
            "N": N_cyc,
            "kappa": kap_cyc,
            "n_samples": n_mc,
            "ess": ess,
            "ReW_scalar_mc": reW_mean,
            "ReW_scalar_se": reW_se,
            "cosF_exact_hs": float(cosF_ex),
            "cosF_leading_2Nk4": cosF_lead,
            "z_score": (reW_mean - float(cosF_ex)) / reW_se,
        },
        "link_disjoint_cube_gibbs": {
            "N": N_cube,
            "kappa": kap_cube,
            "beta_leading_2Nk4": float(2.0 * N_cube * kap_cube**4),
            "n_meas": n_meas,
            "ReU0_mean": m_reU,
            "ReU0_se": se_reU,
            "ReW0_mean": m_reW,
            "ReW0_se": se_reW,
            "Re_z_diff": (m_reU - m_reW) / float(np.hypot(se_reU, se_reW)),
            "ImU0_ImU1_mean": m_imU,
            "ImU0_ImU1_se": se_imU,
            "ImU0_ImU1_snr": m_imU / se_imU,
            "ImW0_ImW1_mean": m_imW,
            "ImW0_ImW1_se": se_imW,
            "ImW0_ImW1_snr": m_imW / se_imW,
            "Im_z_diff": (m_imU - m_imW) / float(np.hypot(se_imU, se_imW)),
        },
    }


def main() -> None:
    t_start = time.perf_counter()
    L_main = 32
    L_sweep = 24

    # 1. Direct vs FFT cross-check on L=10^4
    fft_check = cross_check_fft_vs_direct(L=10)
    print(f"[CHECK] L=10^4 FFT vs direct: iso={fft_check['max_abs_err_isotropic']:.3e}, aniso={fft_check['max_abs_err_anisotropic']:.3e}")

    # 2. High-res L=32^4 isotropic Ward identity + deleted-contact mutation
    kap_main = 0.03
    Pi_32_iso, _ = compute_pi_fft(L_main, [kap_main] * 4, include_contact=True)
    Pi_32_nocontact, _ = compute_pi_fft(L_main, [kap_main] * 4, include_contact=False)
    ward_exact = ward_residual_summary(Pi_32_iso, L_main)
    ward_deleted = ward_residual_summary(Pi_32_nocontact, L_main)
    print(f"[CHECK] L=32^4 Ward residual: exact={ward_exact['global_max_rel_ward']:.3e}, deleted_contact={ward_deleted['global_max_rel_ward']:.3e}")

    # 3. Kappa sweep of normalized transverse eigenvalue & exact q->0 stiffness (for PySR & convergence check)
    kappas_sweep = sorted(set([
        0.002, 0.003, 0.004, 0.005, 0.006, 0.0075, 0.009, 0.011, 0.013, 0.015,
        0.018, 0.021, 0.024, 0.027, 0.030, 0.034, 0.038, 0.042, 0.046, 0.050,
        0.055, 0.060,
    ]))
    qhat1_24 = 2.0 * np.sin(np.pi / L_sweep)
    kappa_sweep_rows = []
    for kap in kappas_sweep:
        Pi_s, _ = compute_pi_fft(L_sweep, [kap] * 4)
        stiff = compute_exact_stiffness_integral(L_sweep, [kap] * 4)
        beta_lowq = float(Pi_s[1, 1, 1, 0, 0, 0] / (qhat1_24 ** 2))
        beta_exact = stiff["beta_01_over_N"]
        kappa_sweep_rows.append({
            "kappa": kap,
            "beta_lowq_over_N": beta_lowq,
            "beta_exact_over_N": beta_exact,
            "ratio_lowq_to_2k4": beta_lowq / (2.0 * kap**4),
            "ratio_exact_to_2k4": beta_exact / (2.0 * kap**4),
            "c6_exact": (beta_exact - 2.0 * kap**4) / (kap**6),
            "remainder_bound_per_site_over_N": float(2.0 * ((8.0 * kap) ** 6) / (6.0 * (1.0 - (8.0 * kap) ** 2))),
        })
    key_kappas = [r for r in kappa_sweep_rows if r["kappa"] in (0.06, 0.03, 0.015, 0.0075)]
    for r in key_kappas:
        print(f"  kap={r['kappa']:.4f}: beta_exact/(2k^4)={r['ratio_exact_to_2k4']:.8f}, c6={r['c6_exact']:.4f}")

    # 4. Two-polarization curl-curl Euclidean dispersion on L=32^4 across axial, oblique & withheld k
    # Training/primary k vectors + withheld oblique k vectors
    k_modes = [
        ((1, 0, 0), "axial"),
        ((2, 0, 0), "axial"),
        ((3, 0, 0), "axial"),
        ((1, 1, 0), "oblique"),
        ((1, 2, 0), "oblique"),
        ((1, 1, 1), "oblique"),
        ((1, 2, 1), "withheld_oblique"),
        ((2, 1, 3), "withheld_oblique"),
        ((1, 3, 2), "withheld_oblique"),
    ]
    dispersion_isotropic_003 = []
    for k_int, kind in k_modes:
        m = extract_curl_curl_modes(Pi_32_iso, L_main, k_int, tau_eval=6)
        E_lat = float(2.0 * np.arcsinh(0.5 * m["khat_norm"]))
        m["kind"] = kind
        m["E_lattice_maxwell"] = E_lat
        m["rel_err_pol1"] = (m["E_pol1"] - E_lat) / E_lat
        m["rel_err_pol2"] = (m["E_pol2"] - E_lat) / E_lat
        dispersion_isotropic_003.append(m)

    # Also run at smaller kappa=0.015 on L=32^4 to demonstrate O(kappa^2) sharpening
    Pi_32_iso_small, _ = compute_pi_fft(L_main, [0.015] * 4, include_contact=True)
    dispersion_isotropic_0015 = []
    for k_int, kind in k_modes:
        m = extract_curl_curl_modes(Pi_32_iso_small, L_main, k_int, tau_eval=6)
        E_lat = float(2.0 * np.arcsinh(0.5 * m["khat_norm"]))
        m["kind"] = kind
        m["E_lattice_maxwell"] = E_lat
        m["rel_err_pol1"] = (m["E_pol1"] - E_lat) / E_lat
        m["rel_err_pol2"] = (m["E_pol2"] - E_lat) / E_lat
        dispersion_isotropic_0015.append(m)

    # 5. Anisotropic hopping speed mutation (c_gamma = kappa_s / kappa_0) across ratios & k vectors
    # Generate clean long-wavelength + oblique dataset for both verification and PySR speed discovery!
    aniso_cases = []
    pysr_dispersion_table = []
    ks_aniso = 0.015
    for ratio_k0_ks in [0.60, 0.75, 0.90, 1.00, 1.25, 1.50, 1.80]:
        k0 = ratio_k0_ks * ks_aniso
        kappas_a = [k0, ks_aniso, ks_aniso, ks_aniso]
        c_leading = ks_aniso / k0
        stiff_a = compute_exact_stiffness_integral(L_main, kappas_a)
        c_exact = stiff_a["c_gamma_exact_stiffness"]
        c_o2 = c_leading * np.sqrt(1.0 + 10.0 * (k0**2 - ks_aniso**2))
        Pi_a, _ = compute_pi_fft(L_main, kappas_a, include_contact=True)
        ward_a = ward_residual_summary(Pi_a, L_main)

        mode_list = []
        for k_int, kind in [((1, 0, 0), "axial"), ((2, 0, 0), "axial"), ((1, 1, 0), "oblique"), ((1, 2, 0), "oblique"), ((1, 1, 1), "oblique"), ((1, 2, 1), "withheld_oblique")]:
            m = extract_curl_curl_modes(Pi_a, L_main, k_int, tau_eval=6)
            E_lat_lead = float(2.0 * np.arcsinh(0.5 * c_leading * m["khat_norm"]))
            E_lat_exact = float(2.0 * np.arcsinh(0.5 * c_exact * m["khat_norm"]))
            m["kind"] = kind
            m["E_lat_leading"] = E_lat_lead
            m["E_lat_exact_stiff"] = E_lat_exact
            m["rel_err_vs_leading"] = (m["E_pol1"] - E_lat_lead) / E_lat_lead
            m["rel_err_vs_exact_stiff"] = (m["E_pol1"] - E_lat_exact) / E_lat_exact
            mode_list.append(m)
            # Record for PySR dispersion discovery
            pysr_dispersion_table.append({
                "kappa_0": k0,
                "kappa_s": ks_aniso,
                "c_gamma_leading": c_leading,
                "c_gamma_exact": c_exact,
                "k_int": list(k_int),
                "k_norm_cont": m["k_norm_cont"],
                "khat_norm": m["khat_norm"],
                "E_extracted": 0.5 * (m["E_pol1"] + m["E_pol2"]),
            })

        # Extract effective speed from lowest mode (1,0,0) via 2 sinh(E/2) / khat
        m0 = mode_list[0]
        c_extracted = float(2.0 * np.sinh(0.5 * m0["E_pol1"]) / m0["khat_norm"])
        aniso_cases.append({
            "kappa_0": k0,
            "kappa_s": ks_aniso,
            "ratio_k0_over_ks": ratio_k0_ks,
            "c_leading": c_leading,
            "c_o2_analytic": float(c_o2),
            "c_exact_stiffness": c_exact,
            "c_extracted_pole": c_extracted,
            "rel_err_pole_vs_leading": (c_extracted - c_leading) / c_leading,
            "rel_err_pole_vs_exact_stiff": (c_extracted - c_exact) / c_exact,
            "global_max_rel_ward": ward_a["global_max_rel_ward"],
            "modes": mode_list,
        })
        print(
            f"[ANISO] k0/ks={ratio_k0_ks:.2f}: c_lead={c_leading:.6f}, c_o2={c_o2:.6f}, "
            f"c_exact={c_exact:.6f}, c_pole={c_extracted:.6f}, ward={ward_a['global_max_rel_ward']:.2e}"
        )

    # 6. Scalar-only E[U|z] + pure-scalar 4-cycle + finite-N cube link-disjoint correlator
    scalar_checks = run_scalar_only_checks()
    print(
        f"[SCALAR] E[U|z] err={scalar_checks['conditional_mean_quadrature_max_err']:.2e}, "
        f"4-cycle z={scalar_checks['pure_scalar_4cycle']['z_score']:+.2f}, "
        f"cube ImW SNR={scalar_checks['link_disjoint_cube_gibbs']['ImW0_ImW1_snr']:.1f}sigma"
    )

    dt_total = time.perf_counter() - t_start
    payload = {
        "proposal": "P288",
        "lattice_main_L": L_main,
        "lattice_sweep_L": L_sweep,
        "runtime_seconds": dt_total,
        "fft_vs_direct_L10": fft_check,
        "ward_L32_kap003": {
            "exact": ward_exact,
            "deleted_contact_mutation": ward_deleted,
        },
        "kappa_sweep": kappa_sweep_rows,
        "dispersion_L32_kap003": dispersion_isotropic_003,
        "dispersion_L32_kap0015": dispersion_isotropic_0015,
        "anisotropic_speed_mutation": aniso_cases,
        "pysr_dispersion_table": pysr_dispersion_table,
        "scalar_only_checks": scalar_checks,
    }

    out_path = Path(__file__).resolve().parent / "p288_hessian_results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] Wrote {out_path} in {dt_total:.2f}s")


if __name__ == "__main__":
    main()
