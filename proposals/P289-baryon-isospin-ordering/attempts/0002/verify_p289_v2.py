"""Rotor sensitivity and electric covariance in the finite Yabu–Ando subspace."""
import json
import math
import os
import sys
from pathlib import Path

os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "0001"))

import numpy as np
from scipy.integrate import cumulative_trapezoid, trapezoid
from scipy.linalg import eigh
import verify_p289 as old
from verify_p289 import ALPHA_EM, E_S, FM_U, FP, QN_MAT, QP_MAT, T, TAU


def projected_variance(mats, shells, r, eig):
    """Sum transitions before squaring, retaining the whole projected charge operator."""
    transitions = np.stack([eig[:, 1:].conj().T @ mat @ eig[:, 0] for mat in mats])
    densities = transitions.T @ np.stack(shells)
    charges = cumulative_trapezoid(densities, r, axis=1, initial=0.0)
    variance = np.sum(np.abs(charges)**2, axis=0)
    # Q(infinity) acts as a scalar in each charge sector.
    assert variance[-1] < 1e-8
    energy = 0.5 * ALPHA_EM * FP * (
        trapezoid(variance / r**2, r) + variance[-1] / r[-1]
    )
    assert energy > 0
    return float(energy)


# Rotor assembly from 0001, extended here because the old API discards all
# transition matrices. The old scalar outputs remain a regression control.
def eval_rotor_and_em(
    prof: dict,
    mp: dict,
    I2_factor: float = 2.0,
    L: int = 4,
    Nt: int = 16,
    Ny: int = 4,
    mode: str = "haar",
) -> dict:
    """Finite rotor with distinct mean, mixed and projected prescriptions."""
    K4, G_W = old.K4, old.G_W
    r, F, Fp, w0, psi = prof["r"], prof["F"], prof["Fp"], prof["w0"], prof["psi"]
    sF = np.sin(F)
    s2 = sF**2
    cF = np.cos(F)
    G = Fp**2 + 2.0 * s2 / r**2
    B0 = -s2 * Fp / (2.0 * math.pi**2 * r**2)

    def it(y: np.ndarray) -> float:
        return float(trapezoid(y, r))

    # Electric shells (integrate to MeV^-1, except w_B -> 1)
    w_B = 4.0 * math.pi * r**2 * B0
    w_lam_pi = (8.0 * math.pi / 3.0 / FP) * r**2 * s2 * (1.0 + K4 * (Fp**2 + s2 / r**2))
    w_lam_tor = -(4.0 * G_W / (3.0 * math.pi * FP)) * psi * Fp * s2
    w_I1 = w_lam_pi + w_lam_tor
    w_I2 = (I2_factor * math.pi / FP) * r**2 * (1.0 - cF) * (1.0 + 0.25 * K4 * G)
    w_s2 = (4.0 * math.pi / FP) * r**2 * s2
    w_s2c = (4.0 * math.pi / FP) * r**2 * s2 * cF
    w_1mc = (4.0 * math.pi / FP) * r**2 * (1.0 - cF)
    w_1mcc = (4.0 * math.pi / FP) * r**2 * (1.0 - cF) * cF
    w_1mc2 = (4.0 * math.pi / FP) * r**2 * (1.0 - cF) * (2.0 - cF)

    Lam_tot = it(w_I1)
    I2_bare = it(w_I2)
    AF = it(w_1mc)
    J_sin2 = it(w_s2)
    J_sin2c = it(w_s2c)
    J_1mc_c = it(w_1mcc)
    J_1mc_2mc = it(w_1mc2)
    Hc = (FP / 2.0) * it(4.0 * math.pi * r**2 * G * cF)

    # Spatial magnetic dipole shells (in f_pi=1 units)
    s_mag = [
        (s2 / r) * (1.0 + K4 * (Fp**2 + s2 / r**2)) + G_W * r * B0 * w0,
        s2 / r,
        s2 * cF / r,
        r * B0,
    ]
    mu_shell = [(4.0 * math.pi / 3.0) * it(r**3 * sm) for sm in s_mag]
    M_mag = np.zeros((4, 4))
    for i_m in range(4):
        enc_i = cumulative_trapezoid(r**3 * s_mag[i_m], r, initial=0.0)
        for j_m in range(4):
            val = (16.0 * math.pi**2 * ALPHA_EM / 9.0) * FP * it(s_mag[j_m] * enc_i)
            M_mag[i_m, j_m] += val
            M_mag[j_m, i_m] += val

    ell, a, b, beta, delta = mp["ell"], mp["a"], mp["b"], mp["beta"], mp["delta"]

    def delta_I_lin(M: np.ndarray) -> np.ndarray:
        out = np.zeros((7, 7), dtype=float)
        M_ll = M[:2, :2]
        M_ls = M[:2, 2]
        xs = M[2, 2].real
        x0 = 0.5 * (M_ll[0, 0] + M_ll[1, 1]).real
        M_tl = M_ll - x0 * np.eye(2)
        out[0, 0] = out[1, 1] = out[2, 2] = ell * (2.0 / 3.0) * x0 * J_sin2c
        c_ls = ell * (1.0 / 6.0) * J_sin2
        for i in range(3):
            v = TAU[i] @ M_ls
            for al in range(4):
                val = c_ls * np.vdot(E_S[al], v).real
                out[i, 3 + al] = val
                out[3 + al, i] = val
        diag_ss = ell * 0.25 * (xs * AF + x0 * J_1mc_c)
        c_tl = -ell * (1.0 / 12.0) * J_1mc_2mc
        for al in range(4):
            out[3 + al, 3 + al] += diag_ss
            for be in range(4):
                out[3 + al, 3 + be] += c_tl * np.vdot(E_S[al], M_tl @ E_S[be]).real
        return out

    def I_mat(X_A: np.ndarray) -> np.ndarray:
        I0 = np.diag([Lam_tot - ell * a * (2.0 / 3.0) * J_sin2] * 3 + [I2_bare - ell * a * 0.5 * AF] * 4)
        return I0 + delta_I_lin(X_A)

    def I_shell_coeffs(X_A: np.ndarray) -> list[np.ndarray]:
        M_ll = X_A[:2, :2]
        M_ls = X_A[:2, 2]
        xs = X_A[2, 2].real
        x0 = 0.5 * (M_ll[0, 0] + M_ll[1, 1]).real
        M_tl = M_ll - x0 * np.eye(2)
        mats = [np.zeros((7, 7), dtype=float) for _ in range(7)]
        for i in range(3):
            mats[0][i, i] = 1.0
        for al in range(4):
            mats[1][3 + al, 3 + al] = 1.0
        for i in range(3):
            mats[2][i, i] = -ell * a * (2.0 / 3.0)
            v = TAU[i] @ M_ls
            for al in range(4):
                val = ell * (1.0 / 6.0) * np.vdot(E_S[al], v).real
                mats[2][i, 3 + al] = val
                mats[2][3 + al, i] = val
        for i in range(3):
            mats[3][i, i] = ell * (2.0 / 3.0) * x0
        for al in range(4):
            mats[4][3 + al, 3 + al] = ell * (0.25 * xs - 0.5 * a)
            mats[5][3 + al, 3 + al] = ell * 0.25 * x0
            for be in range(4):
                mats[6][3 + al, 3 + be] = -ell * (1.0 / 12.0) * np.vdot(E_S[al], M_tl @ E_S[be]).real
        return mats

    def V_stat(X_A: np.ndarray) -> float:
        X_ll = X_A[:2, :2]
        X_ls = X_A[:2, 2]
        tr1 = np.trace(X_ll).real
        tr2 = np.trace(X_ll @ X_ll).real
        ls2 = np.vdot(X_ls, X_ls).real
        return float(0.5 * (AF + ell * Hc) * tr1 + beta * ((1.0 / 12.0) * J_sin2 * (tr2 + tr1**2) + 0.25 * AF * ls2))

    def dV_stat(X0: np.ndarray, dX: np.ndarray) -> float:
        X0_ll = X0[:2, :2]
        X0_ls = X0[:2, 2]
        dX_ll = dX[:2, :2]
        dX_ls = dX[:2, 2]
        tr1_0 = np.trace(X0_ll).real
        d_tr1 = np.trace(dX_ll).real
        return float(
            0.5 * (AF + ell * Hc) * d_tr1
            + beta
            * (
                (1.0 / 12.0) * J_sin2 * (2.0 * np.trace(X0_ll @ dX_ll).real + 2.0 * tr1_0 * d_tr1)
                + 0.25 * AF * 2.0 * np.vdot(X0_ls, dX_ls).real
            )
        )

    dim = 2 * L + 1

    def eval_basis_and_R(A: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        t = (A[2, 2] * A[2, 2].conj()).real
        X = A[0, :2] * A[2, 2].conj()
        Z = -A[0, 2] * A[2, :2] * (A[2, 2].conj() ** 2)
        psi_b = np.zeros((dim, 2), dtype=complex)
        for i in range(L + 1):
            psi_b[i] = X * (t**i)
        for j in range(L):
            psi_b[L + 1 + j] = Z * (t**j)
        Rpsi = np.zeros((7, dim, 2), dtype=complex)
        for a_i in range(7):
            AT = A @ T[a_i]
            Rt = AT[2, 2] * A[2, 2].conj() - A[2, 2] * AT[2, 2].conj()
            RX = AT[0, :2] * A[2, 2].conj() - A[0, :2] * AT[2, 2].conj()
            RZ = (
                -AT[0, 2] * A[2, :2] * (A[2, 2].conj() ** 2)
                - A[0, 2] * AT[2, :2] * (A[2, 2].conj() ** 2)
                + 2.0 * A[0, 2] * A[2, :2] * A[2, 2].conj() * AT[2, 2].conj()
            )
            for i in range(L + 1):
                Rpsi[a_i, i] = RX * (t**i) + (i * X * (t ** (i - 1)) * Rt if i > 0 else 0.0)
            for j in range(L):
                Rpsi[a_i, L + 1 + j] = RZ * (t**j) + (j * Z * (t ** (j - 1)) * Rt if j > 0 else 0.0)
        return psi_b, Rpsi

    def make_A(t: float, y: float) -> np.ndarray:
        st = math.sqrt(max(0.0, 1.0 - t))
        rt = math.sqrt(max(0.0, t))
        sy = math.sqrt(max(0.0, y))
        cy = math.sqrt(max(0.0, 1.0 - y))
        return np.array([[cy, -sy * rt, sy * st], [sy, cy * rt, -cy * st], [0.0, st, rt]], dtype=complex)

    G_mat = np.zeros((dim, dim), dtype=complex)
    H_mat = np.zeros((dim, dim), dtype=complex)
    dV_mat = np.zeros((dim, dim), dtype=complex)
    dT_mat = np.zeros((dim, dim), dtype=complex)
    Qp_mats = [np.zeros((dim, dim), dtype=complex) for _ in range(8)]
    Qn_mats = [np.zeros((dim, dim), dtype=complex) for _ in range(8)]
    Mp_mean = [np.zeros((dim, dim), dtype=complex) for _ in range(4)]
    Mn_mean = [np.zeros((dim, dim), dtype=complex) for _ in range(4)]
    Mp_op = np.zeros((4, 4, dim, dim), dtype=complex)
    Mn_op = np.zeros((4, 4, dim, dim), dtype=complex)

    X0_diag = np.diag([a, a, 2.0 * b - a])
    dX_diag = np.diag([-1.0, 1.0, 0.0])
    xt, wt = np.polynomial.legendre.leggauss(Nt)
    xt = 0.5 * (xt + 1.0)
    wt *= 0.5
    xy, wy = np.polynomial.legendre.leggauss(Ny)
    xy = 0.5 * (xy + 1.0)
    wy *= 0.5

    for it_i, t in enumerate(xt):
        for iy_i, y in enumerate(xy):
            w = 2.0 * (1.0 - t) * wt[it_i] * wy[iy_i]
            A = make_A(float(t), float(y))
            psi_b, Rpsi = eval_basis_and_R(A)
            X_A0 = A.conj().T @ X0_diag @ A
            dX_A = A.conj().T @ dX_diag @ A
            I0 = I_mat(X_A0)
            I0_inv = np.linalg.inv(I0)
            dI = delta_I_lin(dX_A)
            dI_inv = -I0_inv @ dI @ I0_inv

            if mode == "lb":
                da_ld = np.zeros(7)
                d_da_ld = np.zeros(7)
                for a_i in range(7):
                    da_I0 = delta_I_lin(1j * (X_A0 @ T[a_i] - T[a_i] @ X_A0))
                    da_dI = delta_I_lin(1j * (dX_A @ T[a_i] - T[a_i] @ dX_A))
                    da_ld[a_i] = np.trace(I0_inv @ da_I0).real
                    d_da_ld[a_i] = np.trace(dI_inv @ da_I0 + I0_inv @ da_dI).real
                Qpsi = Rpsi + (0.25j * da_ld[:, None, None]) * psi_b[None, :, :]
                dQpsi = (0.25j * d_da_ld[:, None, None]) * psi_b[None, :, :]
            else:
                Qpsi = Rpsi
                dQpsi = None

            G_loc = psi_b.conj() @ psi_b.T
            G_mat += w * G_loc
            H_mat += w * V_stat(X_A0) * G_loc
            dV_mat += w * dV_stat(X_A0, dX_A) * G_loc
            IQ = np.einsum("ab,bjs->ajs", I0_inv, Qpsi)
            H_mat += w * 0.5 * np.einsum("ais,ajs->ij", Qpsi.conj(), IQ)
            dIQ = np.einsum("ab,bjs->ajs", dI_inv, Qpsi)
            dT_loc = 0.5 * np.einsum("ais,ajs->ij", Qpsi.conj(), dIQ)
            if dQpsi is not None:
                dT_loc += 0.5 * (
                    np.einsum("ais,ajs->ij", dQpsi.conj(), IQ) + np.einsum("ais,ajs->ij", IQ.conj(), dQpsi)
                )
            dT_mat += w * dT_loc

            shell_mats = I_shell_coeffs(X_A0)
            x0_A = 0.5 * (X_A0[0, 0] + X_A0[1, 1]).real
            X_ls_A = X_A0[:2, 2]

            for Q_op_mat, acc_e, acc_m_mean, acc_m_op in (
                (QP_MAT, Qp_mats, Mp_mean, Mp_op),
                (QN_MAT, Qn_mats, Mn_mean, Mn_op),
            ):
                AQ = A.conj().T @ Q_op_mat @ A
                D_Q = np.array([2.0 * np.trace(AQ @ T[a_i]).real for a_i in range(8)])
                acc_e[0] += w * (D_Q[7] * math.sqrt(3.0) / 2.0) * G_loc
                for k_s in range(7):
                    coeff_b = D_Q[:7] @ shell_mats[k_s]
                    rhs = np.einsum("b,bjs->js", coeff_b, IQ)
                    loc = psi_b.conj() @ rhs.T
                    acc_e[1 + k_s] += w * 0.5 * (loc + loc.conj().T)

                C_psi = np.zeros((4, 3, dim, 2), dtype=complex)
                for m in range(3):
                    C_psi[0, m] = D_Q[m] * psi_b
                    v_m = TAU[m] @ X_ls_A
                    ls_term = sum(D_Q[3 + al] * np.vdot(E_S[al], v_m).real for al in range(4))
                    C_psi[1, m] = ell * (-a * D_Q[m] + 0.25 * ls_term) * psi_b
                    C_psi[2, m] = (ell * x0_A * D_Q[m]) * psi_b
                    C_psi[3, m] = (D_Q[7] * math.sqrt(3.0) / (2.0 * FP)) * IQ[m]

                for mu in range(4):
                    loc = np.einsum("mis,mjs->ij", C_psi[mu].conj(), Qpsi[:3])
                    acc_m_mean[mu] += w * (2.0 / 3.0) * 0.5 * (loc + loc.conj().T)
                for mu in range(4):
                    for nu in range(mu, 4):
                        loc = np.einsum("mis,mjs->ij", C_psi[mu].conj(), C_psi[nu])
                        acc_m_op[mu, nu] += w * loc
                        if nu != mu:
                            acc_m_op[nu, mu] += w * loc.conj().T

    evals, evecs = eigh(H_mat.real, G_mat.real)
    v0 = evecs[:, 0]
    v0 = v0 / math.sqrt(float(v0 @ G_mat.real @ v0))
    dE_stat = -2.0 * delta * float(v0 @ dV_mat.real @ v0)
    dE_kin = -2.0 * delta * float(v0 @ dT_mat.real @ v0)
    strong = dE_stat + dE_kin

    shells = [w_B, w_I1, w_I2, w_s2, w_s2c, w_1mc, w_1mcc, w_1mc2]
    cp = [float(v0 @ m.real @ v0) for m in Qp_mats]
    cn = [float(v0 @ m.real @ v0) for m in Qn_mats]
    rho_p_w = sum(c * sh for c, sh in zip(cp, shells))
    rho_n_w = sum(c * sh for c, sh in zip(cn, shells))
    Qp_tot = it(rho_p_w)
    Qn_tot = it(rho_n_w)
    assert abs(Qp_tot - 1.0) < 1e-4
    assert abs(Qn_tot) < 1e-4

    Qp_enc = cumulative_trapezoid(rho_p_w, r, initial=0.0)
    Qn_enc = cumulative_trapezoid(rho_n_w, r, initial=0.0)
    dE_elec = float(
        0.5
        * ALPHA_EM
        * FP
        * (trapezoid((Qp_enc**2 - Qn_enc**2) / (r**2), r) + (Qp_enc[-1] ** 2 - Qn_enc[-1] ** 2) / r[-1])
    )
    r2_n_fm2 = it(r**2 * rho_n_w) * (FM_U**2)
    r_p_fm = math.sqrt(max(0.0, it(r**2 * rho_p_w))) * FM_U
    rho_n_r = rho_n_w / (4.0 * math.pi * r**2)
    idx_neg = np.where(rho_n_r < 0.0)[0]
    assert len(idx_neg) > 0 and idx_neg[0] > 0
    i0 = int(idx_neg[0]) - 1
    r_flip = float(r[i0] + (r[i0 + 1] - r[i0]) * rho_n_r[i0] / (rho_n_r[i0] - rho_n_r[i0 + 1]))
    Q_core = float(np.interp(r_flip, r, Qn_enc))
    Q_shell = Qn_tot - Q_core
    r_flip_fm = r_flip * FM_U
    assert Q_core > 0.0 and Q_shell < 0.0 and r2_n_fm2 < 0.0

    mp_c = np.array([float(v0 @ m.real @ v0) for m in Mp_mean])
    mn_c = np.array([float(v0 @ m.real @ v0) for m in Mn_mean])
    mu_p = float(np.dot(mp_c, mu_shell))
    mu_n = float(np.dot(mn_c, mu_shell))
    conv_uN = 2.0 * (938.272 / FP)
    Em_mean_p = -float(mp_c @ M_mag @ mp_c)
    Em_mean_n = -float(mn_c @ M_mag @ mn_c)
    dEm_mean = Em_mean_n - Em_mean_p

    Cp_op = np.array([[float(v0 @ Mp_op[i, j].real @ v0) for j in range(4)] for i in range(4)])
    Cn_op = np.array([[float(v0 @ Mn_op[i, j].real @ v0) for j in range(4)] for i in range(4)])
    Em_op_p = -float(np.sum(Cp_op * M_mag))
    Em_op_n = -float(np.sum(Cn_op * M_mag))
    dEm_op = Em_op_n - Em_op_p
    assert dEm_mean > 0.0 and dEm_op > 0.0

    vp = projected_variance(Qp_mats, shells, r, evecs)
    vn = projected_variance(Qn_mats, shells, r, evecs)
    return {
        "projected_variance_p_MeV": vp,
        "projected_variance_n_MeV": vn,
        "projected_electric_plus_mag_op_MeV": math.fsum([strong, -dE_elec, dEm_op, vn, -vp]),
        "stat_MeV": dE_stat,
        "kin_MeV": dE_kin,
        "strong_MeV": strong,
        "elec_MeV": -dE_elec,
        "mag_mean_MeV": dEm_mean,
        "mag_op_MeV": dEm_op,
        "net_elec_only_MeV": strong - dE_elec,
        "net_elec_plus_mag_mean_MeV": strong - dE_elec + dEm_mean,
        "net_elec_plus_mag_op_MeV": strong - dE_elec + dEm_op,
        "Q_p": Qp_tot,
        "Q_n": Qn_tot,
        "r_p_fm": r_p_fm,
        "r2_n_fm2": r2_n_fm2,
        "Q_core": Q_core,
        "Q_shell": Q_shell,
        "r_flip_fm": r_flip_fm,
        "mu_p_uN": mu_p * conv_uN,
        "mu_n_uN": mu_n * conv_uN,
        "mu_p_over_mu_n": mu_p / mu_n,
    }


def branches():
    original = old.K4, old.G_W
    mp = old.solve_meson_matching(0.4529, 6144.587)
    a = mp["a"]
    results = {}
    try:
        for label, pair in (("P282", original), ("P298_couplings_only", (0.028995256547870378, 8.688334832198107))):
            old.K4, old.G_W = pair
            bare = old.solve_radial_bvp(0., old.M_PI_U**2, 0., rmax=9.)
            runs = {}
            for radius in (9, 7):
                x = bare["sol_xy"][0]
                x = np.r_[x[x < radius - 0.001], radius]
                prof = old.solve_radial_bvp(
                    mp["ell"]*a, a/FP**2, mp["beta"]*a**2/FP**2,
                    rmax=radius, warm_start=(x, bare["sol_fn"](x)),
                )
                for mode in ("lb", "haar"):
                    for order, nt, ny in ((4, 14, 3), (5, 22, 4)):
                        row = eval_rotor_and_em(prof, mp, L=order, Nt=nt, Ny=ny, mode=mode)
                        runs[f"{mode}_{radius}_{order}"] = row
                        if radius == 9 and order == 4:
                            baseline = old.eval_rotor_and_em(prof, mp, L=order, Nt=nt, Ny=ny, mode=mode)
                            for key, value in baseline.items():
                                assert abs(row[key] - value) < 1e-9
            for mode in ("lb", "haar"):
                for key in ("net_elec_plus_mag_op_MeV", "projected_electric_plus_mag_op_MeV"):
                    values = [v[key] for k, v in runs.items() if k.startswith(mode)]
                    assert max(values) - min(values) < 1e-4, (label, mode, key, values)
            results[label] = dict(k4=pair[0], g_omega=pair[1], runs=runs)
    finally:
        old.K4, old.G_W = original

    lb = results["P282"]["runs"]["lb_9_4"]
    shifted = results["P298_couplings_only"]["runs"]
    assert lb["net_elec_plus_mag_mean_MeV"] < 0 < lb["net_elec_plus_mag_op_MeV"]
    assert results["P282"]["runs"]["haar_9_4"]["net_elec_plus_mag_op_MeV"] < 0
    assert abs(shifted["lb_9_4"]["net_elec_plus_mag_op_MeV"] - 0.075112) < 1e-5
    assert shifted["haar_9_4"]["net_elec_plus_mag_op_MeV"] > 0
    return results


if __name__ == "__main__":
    output = dict(branches=branches(), full_source_matched=False, physical_ordering="open")
    (HERE / "results.json").write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    print("[PASS] P289 finite rotor covariance and coupling sensitivity")
