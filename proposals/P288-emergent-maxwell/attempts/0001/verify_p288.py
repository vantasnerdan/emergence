#!/usr/bin/env python3
"""
Fast deterministic CPU verifier for P288 (Genuinely Emergent Maxwell & Two Transverse
c-Waves from a Pure Scalar-Only Wall Measure with ZERO bare F_{mu nu}^2).

Self-contained for standalone replay by scripts/verify_all.py (which runs a copy of this
script in an isolated TemporaryDirectory). When the companion high-resolution L=32^4 and
PySR 2.7.3 artifacts exist alongside this file, they are also validated.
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
from scipy.integrate import quad
from scipy.special import i0, i1


def compute_pi_fft(L: int, kappas: list[float] | np.ndarray, include_contact: bool = True) -> np.ndarray:
    """Exact 11-FFT 4D Brillouin-torus vacuum polarization Pi_{mu,nu}(q)/N for all q in L^4."""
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
    return Pi


def exact_stiffness_integral(L: int, kappas: list[float]) -> tuple[float, float]:
    """Exact q->0 stiffnesses (beta_01/N, beta_12/N) = 8 kappa_mu^2 kappa_nu^2 <sin^2 p_mu sin^2 p_nu / D^4>."""
    p1d = 2.0 * np.pi * np.arange(L, dtype=np.float64) / L
    c1d = np.cos(p1d)
    s2 = np.sin(p1d) ** 2
    D = (
        1.0
        - 2.0 * kappas[0] * c1d[:, None, None, None]
        - 2.0 * kappas[1] * c1d[None, :, None, None]
        - 2.0 * kappas[2] * c1d[None, None, :, None]
        - 2.0 * kappas[3] * c1d[None, None, None, :]
    )
    invD4 = D ** (-4)
    b01 = float(8.0 * kappas[0] ** 2 * kappas[1] ** 2 * np.mean(s2[:, None, None, None] * s2[None, :, None, None] * invD4))
    b12 = float(8.0 * kappas[1] ** 2 * kappas[2] ** 2 * np.mean(s2[None, :, None, None] * s2[None, None, :, None] * invD4))
    return b01, b12


def ward_residual(Pi: np.ndarray, L: int) -> float:
    q1d = 2.0 * np.pi * np.arange(L, dtype=np.float64) / L
    qh = 2.0 * np.sin(0.5 * q1d)
    w = (
        qh[:, None, None, None] * Pi[0]
        + qh[None, :, None, None] * Pi[1]
        + qh[None, None, :, None] * Pi[2]
        + qh[None, None, None, :] * Pi[3]
    )
    return float(np.max(np.abs(w)) / np.max(np.abs(Pi)))


def extract_curl_curl(Pi: np.ndarray, L: int, k_int: tuple[int, int, int], tau_eval: int = 4) -> dict[str, float]:
    q1d = 2.0 * np.pi * np.arange(L, dtype=np.float64) / L
    qh1d = 2.0 * np.sin(0.5 * q1d)
    k1, k2, k3 = k_int
    khat = np.array([qh1d[k1], qh1d[k2], qh1d[k3]], dtype=np.float64)
    khat_norm = float(np.linalg.norm(khat))

    ref = np.array([1.0, 0.0, 0.0]) if abs(khat[0] / khat_norm) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(khat, ref)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(khat, e1)
    e2 /= np.linalg.norm(e2)

    v1 = np.zeros(4)
    v1[1:] = np.cross(e1, khat)
    v2 = np.zeros(4)
    v2[1:] = np.cross(e2, khat)
    V = np.stack([v1, v2], axis=1)

    G_tr = np.zeros((2, 2, L), dtype=np.float64)
    G_long = np.zeros(L, dtype=np.float64)
    for n0 in range(L):
        qhat = np.array([qh1d[n0], khat[0], khat[1], khat[2]], dtype=np.float64)
        M = Pi[:, :, n0, k1, k2, k3]
        evals, evecs = np.linalg.eigh(M)
        q_unit = qhat / np.linalg.norm(qhat)
        zero_idx = int(np.argmax(np.abs(evecs.T @ q_unit)))
        assert abs(evecs[:, zero_idx] @ q_unit) > 1.0 - 1e-10
        inv_evals = np.array([0.0 if j == zero_idx else 1.0 / evals[j] for j in range(4)])
        Mpinv = (evecs * inv_evals) @ evecs.T
        G_tr[:, :, n0] = V.T @ Mpinv @ V
        v0 = np.array([-khat_norm**2, qhat[0] * khat[0], qhat[0] * khat[1], qhat[0] * khat[2]]) / khat_norm
        G_long[n0] = float(v0 @ Mpinv @ v0)

    C_tr = np.fft.ifft(G_tr, axis=2).real
    C_long = np.fft.ifft(G_long).real
    ev_m = np.linalg.eigvalsh(C_tr[:, :, tau_eval - 1])
    ev_0 = np.linalg.eigvalsh(C_tr[:, :, tau_eval])
    ev_p = np.linalg.eigvalsh(C_tr[:, :, tau_eval + 1])
    E1 = float(np.arccosh(0.5 * (ev_p[0] + ev_m[0]) / ev_0[0]))
    E2 = float(np.arccosh(0.5 * (ev_p[1] + ev_m[1]) / ev_0[1]))
    return {
        "khat_norm": khat_norm,
        "E_pol1": E1,
        "E_pol2": E2,
        "long_ratio": float(abs(C_long[tau_eval] / C_long[0])),
    }


def main() -> None:
    t0 = time.perf_counter()

    # 1. Exact 11-FFT vs direct 4D Brillouin-zone sum on L=10^4 (anisotropic)
    L_chk = 10
    kappas_chk = [0.045, 0.03, 0.03, 0.03]
    Pi_fft_10 = compute_pi_fft(L_chk, kappas_chk)
    p1d = 2.0 * np.pi * np.arange(L_chk) / L_chk
    P0, P1, P2, P3 = np.meshgrid(p1d, p1d, p1d, p1d, indexing="ij")
    Ps = [P0, P1, P2, P3]
    D0 = 1.0 - 2.0 * sum(kappas_chk[m] * np.cos(Ps[m]) for m in range(4))
    contact = [2.0 * kappas_chk[m] * float(np.mean(np.cos(Ps[m]) / D0)) for m in range(4)]
    fft_direct_err = 0.0
    for q_idx in [(1, 0, 0, 0), (1, 2, 0, 0), (2, 1, 3, 4)]:
        q = [2.0 * np.pi * i / L_chk for i in q_idx]
        Dq = 1.0 - 2.0 * sum(kappas_chk[m] * np.cos(Ps[m] + q[m]) for m in range(4))
        S = [np.sin(Ps[m] + 0.5 * q[m]) for m in range(4)]
        Pi_dir = np.zeros((4, 4))
        for mu in range(4):
            for nu in range(4):
                Pi_dir[mu, nu] = (contact[mu] if mu == nu else 0.0) - 4.0 * kappas_chk[mu] * kappas_chk[nu] * float(
                    np.mean(S[mu] * S[nu] / (D0 * Dq))
                )
        fft_direct_err = max(fft_direct_err, float(np.max(np.abs(Pi_dir - Pi_fft_10[:, :, q_idx[0], q_idx[1], q_idx[2], q_idx[3]]))))
    assert fft_direct_err < 1e-13, f"FFT vs direct error too large: {fft_direct_err}"

    # 2. L=16^4 exact lattice Ward identity + deleted-contact Ward violation mutation
    L = 16
    kap = 0.03
    Pi_iso = compute_pi_fft(L, [kap] * 4, include_contact=True)
    Pi_nocontact = compute_pi_fft(L, [kap] * 4, include_contact=False)
    ward_exact = ward_residual(Pi_iso, L)
    ward_mutated = ward_residual(Pi_nocontact, L)
    assert ward_exact < 1e-11, f"Exact Ward residual failed: {ward_exact}"
    assert ward_mutated > 1.0, f"Deleted-contact mutation did not produce O(1) Ward violation: {ward_mutated}"

    # 3. Kappa convergence sweep (0.06, 0.03, 0.015, 0.0075) -> 2*N*kappa^4 + 120*N*kappa^6
    kappa_ratios = {}
    c6_vals = {}
    for k_val in [0.06, 0.03, 0.015, 0.0075]:
        b01, _ = exact_stiffness_integral(L, [k_val] * 4)
        kappa_ratios[f"{k_val:.4f}"] = b01 / (2.0 * k_val**4)
        c6_vals[f"{k_val:.4f}"] = (b01 - 2.0 * k_val**4) / (k_val**6)
    assert abs(kappa_ratios["0.0075"] - 1.0) < 0.004
    assert abs(c6_vals["0.0075"] - 120.0) < 0.5
    assert kappa_ratios["0.0600"] > kappa_ratios["0.0300"] > kappa_ratios["0.0150"] > kappa_ratios["0.0075"] > 1.0

    # 4. Two-polarization curl-curl Euclidean dispersion across axial + oblique + withheld k
    k_tests = [(1, 0, 0), (2, 0, 0), (1, 1, 0), (1, 2, 0), (1, 1, 1), (1, 2, 1)]
    disp_results = []
    max_disp_rel_err = 0.0
    max_pol_split = 0.0
    max_long_ratio = 0.0
    for k_int in k_tests:
        m = extract_curl_curl(Pi_iso, L, k_int, tau_eval=4)
        E_lat = float(2.0 * np.arcsinh(0.5 * m["khat_norm"]))
        err1 = abs(m["E_pol1"] - E_lat) / E_lat
        err2 = abs(m["E_pol2"] - E_lat) / E_lat
        split = abs(m["E_pol1"] - m["E_pol2"]) / E_lat
        max_disp_rel_err = max(max_disp_rel_err, err1, err2)
        max_pol_split = max(max_pol_split, split)
        max_long_ratio = max(max_long_ratio, m["long_ratio"])
        disp_results.append({
            "k_int": list(k_int),
            "E_lat": E_lat,
            "E_pol1": m["E_pol1"],
            "E_pol2": m["E_pol2"],
            "rel_err_pol1": (m["E_pol1"] - E_lat) / E_lat,
            "long_ratio_tau4": m["long_ratio"],
        })
    assert max_disp_rel_err < 1e-3, f"Isotropic dispersion rel err too large: {max_disp_rel_err}"
    assert max_pol_split < 1e-5, f"Two transverse polarizations split: {max_pol_split}"
    assert max_long_ratio < 1e-7, f"Longitudinal electric channel not pure contact: {max_long_ratio}"

    # 5. Anisotropic hopping speed mutation (kappa_0/kappa_s = 1.5 and 0.75 at kappa_s = 0.015)
    aniso_summary = {}
    for label, ratio in [("k0_1p5_ks", 1.5), ("k0_0p75_ks", 0.75)]:
        ks = 0.015
        k0 = ratio * ks
        kappas_a = [k0, ks, ks, ks]
        Pi_a = compute_pi_fft(L, kappas_a, include_contact=True)
        w_a = ward_residual(Pi_a, L)
        b01, b12 = exact_stiffness_integral(L, kappas_a)
        c_exact = float(np.sqrt(b12 / b01))
        c_lead = ks / k0
        m_a = extract_curl_curl(Pi_a, L, (1, 0, 0), tau_eval=4)
        c_pole = float(2.0 * np.sinh(0.5 * m_a["E_pol1"]) / m_a["khat_norm"])
        assert w_a < 1e-11
        assert abs(c_pole - c_lead) / c_lead < 0.003
        assert abs(c_pole - c_exact) / c_exact < 2e-4
        aniso_summary[label] = {
            "c_leading": c_lead,
            "c_exact_stiff": c_exact,
            "c_pole_extracted": c_pole,
            "rel_err_vs_leading": (c_pole - c_lead) / c_lead,
            "rel_err_vs_exact_stiff": (c_pole - c_exact) / c_exact,
            "ward_residual": w_a,
        }

    # 6. Exact conditional-mean identity E[U|z] + pure-scalar 4-cycle Monte Carlo (ZERO U variables)
    rng = np.random.default_rng(288)
    max_cond_err = 0.0
    for _ in range(6):
        s = rng.normal() + 1j * rng.normal()
        num_re, _ = quad(lambda th: np.cos(th) * np.exp(2.0 * 0.06 * np.real(np.exp(1j * th) * s)), 0.0, 2.0 * np.pi, epsabs=1e-13, epsrel=1e-13)
        num_im, _ = quad(lambda th: np.sin(th) * np.exp(2.0 * 0.06 * np.real(np.exp(1j * th) * s)), 0.0, 2.0 * np.pi, epsabs=1e-13, epsrel=1e-13)
        den, _ = quad(lambda th: np.exp(2.0 * 0.06 * np.real(np.exp(1j * th) * s)), 0.0, 2.0 * np.pi, epsabs=1e-13, epsrel=1e-13)
        eu_quad = (num_re + 1j * num_im) / den
        eu_exact = (np.conj(s) / abs(s)) * (i1(2.0 * 0.06 * abs(s)) / i0(2.0 * 0.06 * abs(s)))
        max_cond_err = max(max_cond_err, float(abs(eu_quad - eu_exact)))
    assert max_cond_err < 1e-14

    N_cyc = 4
    kap_cyc = 0.12
    ms = np.arange(4, dtype=np.float64)
    det_cyc = lambda F: float(np.prod(1.0 - 2.0 * kap_cyc * np.cos((F + 2.0 * np.pi * ms) / 4.0)))
    Z_ex, _ = quad(lambda F: det_cyc(F) ** (-N_cyc), 0.0, 2.0 * np.pi, epsabs=1e-13, epsrel=1e-13)
    cosF_ex, _ = quad(lambda F: np.cos(F) * det_cyc(F) ** (-N_cyc), 0.0, 2.0 * np.pi, epsabs=1e-13, epsrel=1e-13)
    cosF_ex /= Z_ex
    n_mc = 120000
    z = (rng.normal(size=(n_mc, 4, N_cyc)) + 1j * rng.normal(size=(n_mc, 4, N_cyc))) / np.sqrt(2.0)
    w = np.ones(n_mc)
    W_plaq = np.ones(n_mc, dtype=np.complex128)
    for a, b in [(0, 1), (1, 2), (2, 3), (3, 0)]:
        se = np.sum(np.conj(z[:, a, :]) * z[:, b, :], axis=1)
        ase = np.abs(se)
        i0_v = i0(2.0 * kap_cyc * ase)
        i1_v = i1(2.0 * kap_cyc * ase)
        w *= i0_v
        W_plaq *= np.conj(se) * np.where(ase > 0.0, i1_v / (i0_v * np.where(ase > 0.0, ase, 1.0)), kap_cyc)
    w_norm = w / np.sum(w)
    reW_mean = float(np.sum(w_norm * W_plaq.real))
    reW_se = float(np.sqrt(np.sum((w_norm**2) * ((W_plaq.real - reW_mean) ** 2))))
    z_cyc = (reW_mean - float(cosF_ex)) / reW_se
    assert abs(z_cyc) < 3.0, f"Pure-scalar 4-cycle z-score out of range: {z_cyc}"

    # 7. Optional validation of companion archived L=32^4 & PySR 2.7.3 artifacts when present
    here = Path(__file__).resolve().parent
    archived_checks = {}
    hess_path = here / "p288_hessian_results.json"
    if hess_path.is_file():
        hd = json.loads(hess_path.read_text(encoding="utf-8"))
        assert hd["ward_L32_kap003"]["exact"]["global_max_rel_ward"] < 1e-11
        assert hd["ward_L32_kap003"]["deleted_contact_mutation"]["global_max_rel_ward"] > 1.0
        assert hd["scalar_only_checks"]["link_disjoint_cube_gibbs"]["ImW0_ImW1_snr"] > 5.0
        assert abs(hd["scalar_only_checks"]["link_disjoint_cube_gibbs"]["Im_z_diff"]) < 3.0
        archived_checks["hessian_L32_verified"] = True
        archived_checks["hessian_L32_ward"] = hd["ward_L32_kap003"]["exact"]["global_max_rel_ward"]
        archived_checks["cube_ImW_snr"] = hd["scalar_only_checks"]["link_disjoint_cube_gibbs"]["ImW0_ImW1_snr"]

    pysr_path = here / "p288_pysr_results.json"
    if pysr_path.is_file():
        pd = json.loads(pysr_path.read_text(encoding="utf-8"))
        assert pd["task_A1_beta_eff_vs_kappa"]["max_rel_err"] < 0.02
        assert pd["task_A2_reduced_stiffness_vs_kappa"]["max_rel_err"] < 0.01
        assert pd["task_B_dispersion_E_vs_k_cgamma"]["max_rel_err"] < 0.03
        archived_checks["pysr_verified"] = True
        archived_checks["pysr_A1_best"] = pd["task_A1_beta_eff_vs_kappa"]["best_sympy"]
        archived_checks["pysr_A2_best"] = pd["task_A2_reduced_stiffness_vs_kappa"]["best_sympy"]
        archived_checks["pysr_B_best"] = pd["task_B_dispersion_E_vs_k_cgamma"]["best_sympy"]

    dt = time.perf_counter() - t0
    results = {
        "proposal": "P288",
        "status": "PASS",
        "runtime_seconds": dt,
        "L_verifier": L,
        "fft_vs_direct_L10_max_err": fft_direct_err,
        "ward_L16_exact": ward_exact,
        "ward_L16_deleted_contact_mutation": ward_mutated,
        "kappa_sweep_ratio_to_2k4": kappa_ratios,
        "kappa_sweep_c6_exact": c6_vals,
        "dispersion_L16_kap003": disp_results,
        "max_disp_rel_err": max_disp_rel_err,
        "max_pol_split": max_pol_split,
        "max_long_contact_ratio": max_long_ratio,
        "anisotropic_speed_mutation": aniso_summary,
        "conditional_mean_quadrature_err": max_cond_err,
        "pure_scalar_4cycle_check": {
            "ReW_scalar_mc": reW_mean,
            "ReW_scalar_se": reW_se,
            "cosF_exact_hs": float(cosF_ex),
            "z_score": z_cyc,
        },
        "archived_artifacts": archived_checks,
    }
    (here / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"[PASS] P288 verified in {dt:.2f}s (ward={ward_exact:.2e}, mut={ward_mutated:.2f}, max_disp_err={max_disp_rel_err:.2e}, long={max_long_ratio:.2e})")


if __name__ == "__main__":
    main()
