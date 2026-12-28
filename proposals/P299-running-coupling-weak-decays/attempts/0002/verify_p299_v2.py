"""Rows 23–25: residual envelopes and branch-resolved weak kinematics."""
import json
import math
import os
import sys
from pathlib import Path

os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "0001"))

import numpy as np
from scipy.linalg import eigh
import verify_p299 as old


def evidence(proposal):
    src = HERE.parents[2] / proposal / "attempts" / "0002" / "results.json"
    return json.loads(src.read_text())


def norm_sweep(me, kernel):
    # Reconstruct all bath amplitudes at every Volterra comparison time.
    n = kernel["N_E_modes"]
    energies = 0.5 + (np.arange(n) + 0.5) / n
    ratio = me / old.M_MU_PDG
    f0 = old.muon_f(ratio**2)
    shape = np.array([e**5 * old.muon_f((ratio/e)**2) / f0 for e in energies])
    H = np.diag(np.r_[0., energies - 1])
    H[1:, 0] = H[0, 1:] = np.sqrt(kernel["fgr_exact_2pi_J"] * shape / (2*math.pi*n))
    vals, vectors = eigh(H)
    t = np.linspace(0., 120., 1201)
    states = (np.exp(-1j*np.outer(t, vals))*vectors[0]) @ vectors.T
    err = max(abs(math.fsum(abs(row)**2) - 1) for row in states)
    assert err < 1e-12
    # A terminal-only check misses a nonunitary excursion.
    states[len(t)//2] *= 0.99
    assert abs(math.fsum(abs(states[-1])**2) - 1) < 1e-12
    assert max(abs(math.fsum(abs(row)**2) - 1) for row in states) > 0.01
    return err


def rate(me, delta, ga, masses, weights):
    mp = old.M_P_PDG
    mu = mp*me/(mp+me)
    b = old.ALPHA_EM**2*mu/2
    mh, mn = mp + me - b, mp + delta
    q = me - b - delta
    moment = []
    for mass, w in zip(masses, weights, strict=True):
        e = (q*(mh+mn) + mass**2) / (2*mh)
        moment.append(w*e*math.sqrt(max(0, (e-mass)*(e+mass))) if q > mass else 0.)
    prefactor = (old.G_MU_PHYS**2 * old.V_UD_SQ_ILLUST * (old.ALPHA_EM*mu)**3
                 * math.fsum(moment) / (2*math.pi**2*old.HBAR_MEV_S))
    return {
        "delta_np_MeV": delta, "Q_H_MeV_before_neutrino": q,
        "delta_gS_close": (q - min(masses)) / old.DM_MSBAR_MEV,
        "H_capture": [q > m for m in masses],
        "n_to_H": [-q > m for m in masses],
        "free_beta_minus": [delta - me > m for m in masses],
        "free_beta_plus": [-delta - me > m for m in masses],
        "singlet_s_inv": prefactor*(1+3*ga)**2,
        "triplet_s_inv": prefactor*(1-ga)**2,
    }


def weak(me):
    branches = evidence("P289-baryon-isospin-ordering")["branches"]
    nu = evidence("P297-lepton-neutrino-pmns")
    masses = [m*1e-6 for m in nu["row_09_conditional_masses_eV"]]
    weights = [v**2 for v in nu["factorial_abs_U"]["flat_locked_fit"][0]]
    assert abs(math.fsum(weights) - 1) < 1e-12 and min(weights) > 0
    assert not any(rate(me, me + masses[0]/2, 1, masses, weights)["free_beta_minus"])
    assert rate(me, me + (masses[0]+masses[1])/2, 1, masses, weights)["free_beta_minus"] == [True, False, False]
    mp = old.solve_meson_matching_em6144()
    a = mp["a"]
    out = {}
    for label, (k4, gw) in {
        "P282": (old.K4_P282, old.G_W),
        "P298_couplings_only": (old.K4_P298, old.G_W_P298),
    }.items():
        branch = branches[label]
        assert (branch["k4"], branch["g_omega"]) == (k4, gw)
        bvp = old.solve_baryon_bvp_and_gA(k4, gw, mp["ell"]*a, a/old.FP**2,
                                          mp["beta"]*a**2/old.FP**2, rmax=9.)
        ga = bvp["g_A_pcac_full"]
        assert 0 < ga < 1
        out[label] = {"g_A_L5L8": ga, "A_beta": 2*ga*(1-ga)/(1+3*ga**2)}
        for mode in ("lb", "haar"):
            row = branch["runs"][mode+"_9_4"]
            fh = old.eval_feynman_hellmann_gS(bvp, mp, L=4, Nt=14, Ny=3, mode=mode)
            assert abs(fh["Delta_QCD_MeV"] - row["strong_MeV"]) < 1e-4
            results = {"scalar": fh}
            for key in ("net_elec_plus_mag_mean_MeV", "net_elec_plus_mag_op_MeV",
                        "projected_electric_plus_mag_op_MeV"):
                result = rate(me, row[key], ga, masses, weights)
                assert all(result["H_capture"]) and not any(result["free_beta_minus"])
                assert result["singlet_s_inv"] > result["triplet_s_inv"] > 0
                results[key] = result
            out[label][mode] = results
    mixed = "net_elec_plus_mag_op_MeV"
    assert abs(out["P282"]["lb"][mixed]["delta_gS_close"] - 0.252005) < 1e-5
    assert abs(out["P298_couplings_only"]["lb"][mixed]["delta_gS_close"] - 0.247540) < 1e-5
    return out


if __name__ == "__main__":
    run, poles, spectrum, _ = old.verify_row23_running_coupling()
    muon = old.verify_row24_weak_muon_decay(poles, spectrum)
    me = float(spectrum[0])
    envelope = {
        "kk_max_relative": max(r["rel_err"] for r in run["kk_vs_transfer_checks"]),
        "residue_max_relative": max(r["rel_err"] for r in muon["wronskian_endpoint_residues"]),
        "norm_max_1201_samples": norm_sweep(me, muon["retarded_3body_evolution"]),
    }
    output = {"envelope": envelope, "m_e_MeV": me, "conditional_rates": weak(me)}
    (HERE / "results.json").write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    print("[PASS] P299 residual envelopes and branch-specific weak rates")
