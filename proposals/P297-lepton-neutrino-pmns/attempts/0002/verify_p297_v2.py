"""Matrix rows 09 neutrinos, 10 PMNS, 11 charged leptons."""
import json
import math
import os
import sys
from pathlib import Path

os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "0001"))

import numpy as np
import verify_p297 as old


def overlap(tau):
    # Independent torus quadrature of the left and Higgs modes with a flat singlet.
    x, y = np.meshgrid(np.arange(48)/48, np.arange(48)/48)
    modes = []
    for terms in old.z2_coeffs(6, 0.5, 0, 1):
        mode = np.zeros_like(x, dtype=complex)
        for j, amp in terms:
            for n in range(-8, 9):
                q = n + (j + 0.5) / 6
                mode += amp * (12*tau)**0.25 * np.exp(
                    6 * math.pi * (-tau * (q+y)**2 + 1j*x*(2*q+y))
                )
        modes.append(mode.ravel())
    basis = np.stack(modes)
    return basis @ basis.conj().T / x.size


def seesaw(D, R):
    return -D @ np.linalg.solve(R, D.T)


def evaluate():
    charged, raw, ue = old.verify_row09_charged_leptons()
    del charged["mutation_control_flat_flux_M0_koide_Q"]
    flat = np.ones((3, 48 * 48))
    flat_y = flat @ flat.T / flat.shape[1]
    s = np.linalg.svd(flat_y, compute_uv=False)
    q = float(s.sum() / np.sqrt(s).sum()**2)
    assert np.linalg.matrix_rank(flat_y) == 1 and abs(q - 1) < 1e-6
    charged["flat_copy_common_coupling_Q"] = q

    # Hypothesis: three sterile copies, three Higgs modes with equal VEVs,
    # and an additional copy-to-Higgs locking rule. No rule follows from q=0.
    tau = charged["im_tau_opt"]
    O = overlap(tau)
    error = float(np.max(np.abs(O - np.eye(3))))
    assert error < 1e-12
    D = np.einsum("ik,k,kj->ij", O, np.ones(3), np.eye(3))
    D_free = np.einsum("ik,k,kj->ij", O, np.ones(3), np.ones((3, 3)))
    assert np.linalg.matrix_rank(D) == 3 and np.linalg.matrix_rank(D_free) == 1
    assert np.allclose(abs(raw[::-1]), abs(ue), atol=1e-12, rtol=0)

    fit = old.verify_row10_and_row11_neutrinos_pmns(raw, ue)["warped_seesaw_and_pmns"]
    params = fit["mu_tau_reflection_params"]

    def majorana(phi):
        z = params["b"] * np.exp(1j*phi)
        return np.array([[params["a"], z, z.conjugate()],
                         [z, 1, params["d"]], [z.conjugate(), params["d"], 1]])

    R = majorana(params["phi_rad"])
    null = seesaw(D_free, R)
    assert np.linalg.matrix_rank(null) == 1
    branches = {}
    for sign in (1, -1, 0):
        m, u, err = old.takagi_diag(seesaw(D, majorana(sign*params["phi_rad"])))
        assert err < 1e-12
        scale = math.sqrt(old.PDG_DM31_SQ / (m[2]**2 - m[0]**2))
        obs = old.extract_pmns_observables(ue.conj().T @ u, m*scale)
        if sign:
            assert np.allclose(m*scale, fit["neutrino_masses_eV"], atol=0, rtol=1e-10)
            if sign == 1:
                masses = (m*scale).tolist()
                mixing = abs(ue.conj().T @ u)
            for key in ("r_nu", "sin2_theta12", "sin2_theta23", "sin2_theta13"):
                assert abs(obs[key] - fit["observables"][key]) < 1e-10
            assert abs(obs["J_CP"] - sign*fit["observables"]["J_CP"]) < 1e-10
        else:
            assert abs(obs["J_CP"]) < 1e-12
            # Avoid comparing 0 and 360 degrees across round-off at the branch cut.
            assert abs(math.remainder(obs["delta_CP_deg"], 360.0)) < 1e-9
            obs["delta_CP_deg"] = 0.0
        branches[str(sign)] = obs

    # Work in the ordered weak basis on both sides for both Dirac textures.
    flux = old.yukawa_exact((6, 0.5, 0., 1), (7, 0.5, 0., -1), 1, 1j*tau)[::-1, ::-1]
    contrasts = {}
    # A nondegenerate diagonal control avoids attributing angles to an
    # arbitrary choice of eigenvectors of an exactly degenerate mass matrix.
    for label, matrix in (("flat_locked", D), ("flux7", flux)):
        for case, heavy in (("fit", R), ("diagonal", np.diag([3., 2., 1.]))):
            M = seesaw(matrix, heavy)
            u, vals, _ = np.linalg.svd(M.conj().T)
            assert np.all(np.diff(vals) < 0)
            contrasts[label + "_" + case] = abs(ue.conj().T @ u[:, ::-1]).tolist()
    assert np.allclose(contrasts["flat_locked_fit"], mixing, atol=1e-10, rtol=0)
    return {
        "row_09_conditional_masses_eV": masses,
        "row_10_conditional_pmns": branches, "row_11_fixed_texture": charged,
        "fit_inputs": params, "fitted_M_R0_TeV": fit["shadow_face_M_R0_TeV"],
        "overlap_max_error": error, "unlocked_singular_values": np.linalg.svd(null, compute_uv=False).tolist(),
        "factorial_abs_U": contrasts,
    }


if __name__ == "__main__":
    (HERE / "results.json").write_text(json.dumps(evaluate(), indent=2, allow_nan=False) + "\n")
    print("[PASS] P297 rank obstruction, conditional fit, CP pair, fixed texture")
