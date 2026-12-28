"""P306/0003. One-loop weak comparator, custodial cancellations and inferred CKM."""
import os

os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")

import json
import sys
from math import fsum, isclose
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path[:0] = [str(HERE.parent/"0001"), str(ROOT/"scripts")]
import verify_p306 as first
from frontier_inputs import ALPHA_Z_INV, MZ_GEV, SIN2_W, baseline
from frontier_limits import infinite_strip

import custodial
import loops

# PDG 2026 electroweak review: Eq. (10.41), (10.30), (10.33), Sec. 10.5, Table 10.4.
PDG = dict(alpha_s=(.1177, .0009), Gamma_Z_GeV=(2.4955, .0023), Gamma_W_GeV=(2.14, .05),
           M_W_GeV=(80.3625, .0077), Gamma_inv_MeV=(500.5, 1.5), Gamma_inv_SM_MeV=501.605)
# Inputs to P305/0002's individual comparisons.
CKM = dict(Vud=(.97367, .00032), Vus_Kl3=(.2233, .0005))


def inferred_ckm(ckm, p):
    """Semileptonic amplitudes carry one W3 lepton vertex, muon decay carries two."""
    row = np.asarray(ckm)[0]
    assert abs(fsum(row**2)-1) < 1e-10
    seen = row/p
    out = dict(direct=row.tolist(), inferred=seen.tolist(), row_sum=fsum(seen**2))
    assert isclose(out["row_sum"], 1/p**2, rel_tol=1e-10) and out["row_sum"] > 1
    for i, (name, (value, error)) in enumerate(CKM.items()):
        before, after = [(x[i]-value)/error for x in (row, seen)]
        assert after > before > 0  # The common factor worsens both residuals.
        out[name] = dict(shift=seen[i]-row[i], pull_before=before, pull_after=after)
    return out


def evaluate():
    higgs, weak = baseline("P305"), baseline("P306")
    transfer, strip = higgs["transfer"], weak["W3"]
    v, gmax, mw = transfer["v_GeV"], strip["G_max_GeV_m2"], strip["M_W_GeV"]
    alpha, gref = 1/ALPHA_Z_INV, first.old.G_MU_PHYS*1e6
    # Reuse the infinite-tower resolvent. Its input checks bind it to the receipt.
    p = 1-infinite_strip(strip)["leg"]
    assert isclose(1-p**4, strip["rate_leakage"], rel_tol=1e-6)

    _, (_, _, mt), (_, _, mb) = higgs["flavor"]["charged_u_d_GeV"]
    mh = transfer["masses_GeV"][0]
    assert abs(mt-173) < 1e-6 and abs(mb-4.18) < 1e-6 and abs(mh-125.25) < 1e-6
    args = SIN2_W, alpha, MZ_GEV, gmax, p, gref
    tail = mb, mh, PDG["alpha_s"][0]
    running = loops.scale_test(SIN2_W, MZ_GEV, mt, mb, mh)
    nominal = loops.comparator(*args, mt, *tail)
    lighter = loops.comparator(*args, 172.7, *tail)
    tree = p*p*gmax/gref-1
    assert abs(nominal["G_mu_over_ref_minus_1"]) < .25*tree
    assert abs(tree-(weak["current_closure"]["tree_Gmu_over_Gref"]-1)) < 1e-9

    qcd = loops.widths(strip["pole_widths"], mw, MZ_GEV, PDG["alpha_s"][0])
    shifts = loops.leakage(p, SIN2_W, nominal["M_W_GeV"], PDG["Gamma_inv_SM_MeV"]/1000)
    assert abs(shifts["fixed_couplings_Gamma_inv_GeV"])*1000 < PDG["Gamma_inv_MeV"][1]
    assert shifts["measured_Gmu_M_W_shift_GeV"] < PDG["M_W_GeV"][1]

    masses, b2, _ = first.strip(v, strip["m_ref_GeV"])
    amplitudes = first.channel(masses, b2, v)[:len(masses), 0]
    towers = custodial.lepton_towers(strip["charged_GeV"], np.asarray(transfer["neutrino_eV"])*1e-9,
                                     np.asarray(transfer["pmns_abs2"]), masses, amplitudes, gmax)
    scalars = custodial.scalar_sector(ROOT, transfer, gmax, mw, MZ_GEV)
    return dict(
        inputs=dict(alpha_Z_inv=ALPHA_Z_INV, sin2_W=SIN2_W, M_Z_GeV=MZ_GEV, G_max_GeV_m2=gmax,
                    G_ref_GeV_m2=gref, v_GeV=v, m_t_GeV=mt, m_b_GeV=mb, m_h_GeV=mh, PDG_2026=PDG),
        projection=dict(p=p, one_minus_p2=1-p*p, one_minus_p4=1-p**4),
        loops=dict(published_benchmark=loops.benchmark(), scale_derivatives=running,
                   tree_G_mu_over_ref_minus_1=tree, nominal=nominal, m_t_172_7=lighter),
        widths=qcd, leakage=shifts,
        custodial=dict(scalars=scalars, lepton_towers=towers),
        inferred_ckm=inferred_ckm(higgs["flavor"]["ckm_abs"], p))


if __name__ == "__main__":
    result = evaluate()
    (HERE/"results.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print("[PASS] P306/0003 one-loop comparator, custodial sums and inferred CKM")
