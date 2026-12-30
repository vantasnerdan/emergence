"""Joined source, quark core, and GPU fluctuation tests."""
import argparse
import json
import math
import os
from pathlib import Path
import sys

os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "proposals/P299-running-coupling-weak-decays/attempts/0002"))

import numpy as np
from scipy.integrate import trapezoid
from frontier_inputs import HADRONS, U_MEV, P282_EXACT, MESON_INPUT, baseline as evidence
import verify_p299_v2 as weak
from rotor import eval_rotor_and_em, old, FP, FM_U
import arm

NET = "projected_electric_plus_mag_op_MeV"


def radial_checks(p, d9):
    # Differentiate canonical densities directly on the interpolated BVP.
    r = np.linspace(.03, 2., 501)
    h = 1.e-5
    def shells(x):
        f = p["sol_fn"](x)[0]
        return np.array([np.sin(f)**2, 1-np.cos(f), np.sin(f)**2/x])
    lo, at, hi = [shells(r+t) for t in (-h, 0, h)]
    F, g = p["sol_fn"](r)[:2]
    gp = p["sol_fn"](r, 1)[1]
    exact = np.array([np.sin(2*F)*g, np.sin(F)*g])
    grad_error = np.max(abs((hi-lo)[:2]/(2*h)-exact))
    magnetic = (hi-2*at+lo)[2]/h**2+(hi-lo)[2]/(r*h)-2*at[2]/r**2
    exact_mag = (np.sin(2*F)*gp+2*np.cos(2*F)*g*g-2*at[0]/r**2)/r
    lap_error = np.max(abs(d9*(magnetic-exact_mag)))
    assert grad_error < 1.e-6 and lap_error < 1.e-5
    # Full source four-projector, including nonconserved axial sources.
    q = np.array([.1, .2, .3, .4])
    def projector(k):
        dual = k*np.array([1,-1,-1,-1])
        return d9*((dual@k)*np.eye(4)-np.outer(k,dual))
    assert np.linalg.norm(projector(q)) > 0
    assert np.linalg.norm(projector(q)@q) < 1.e-15
    assert not projector(0*q).any()
    return dict(electric_gradient_error=grad_error, magnetic_laplacian_error=lap_error)


def profile(mp):
    a = mp["a"]
    bare = old.solve_radial_bvp()
    relaxed = old.solve_radial_bvp(mp["ell"]*a, a/FP**2, mp["beta"]*a*a/FP**2,
                                   warm_start=bare["sol_xy"])
    return bare, relaxed


def axial(p, mp):
    r, F, Fp = (p[k] for k in ("r", "F", "Fp"))
    a = mp["a"]
    G = Fp**2+2*(np.sin(F)/r)**2
    pcac = np.sin(F)*(a*(1+mp["beta"]*a*np.cos(F))/FP**2 - .5*mp["ell"]*a*G)
    x = old.M_PI_U*r[-1]
    tail = F[-1]*r[-1]**2*(3+3*x+x*x)/(1+x)
    return 8*math.pi/9 * math.fsum([trapezoid(r**3*pcac, r), tail])


def rotor(label, p, mp, d9):
    shifts = {}
    ga = axial(p, mp)
    old_label = label if label == "P282" else "P298_couplings_only"
    reg = evidence("P289")["branches"][old_label]["runs"]
    prior = evidence("P299")["conditional_rates"][old_label]
    assert abs(ga-prior["g_A_L5L8"]) < 1.e-5
    for mode in ("lb", "haar"):
        z, plus, minus = runs = [
            eval_rotor_and_em(p, mp, d, mode=mode, Nt=14, Ny=3)
            for d in (0., d9, -d9)
        ]
        assert abs(z[NET]-reg[mode+"_9_4"][NET]) < 1.e-9
        gs = z["strong_MeV"]/arm.DM
        assert abs(gs-prior[mode]["scalar"]["g_S_model_MSbar2GeV"]) < 1.e-5
        assert all(r["strong_MeV"] == z["strong_MeV"] for r in runs)
        assert all(abs(r["mu_p_uN"]-z["mu_p_uN"]) < 1.e-6 for r in runs)
        linear, quadratic = {}, {}
        for k in ("elec_MeV", "mag_op_MeV", "projected_variance_p_MeV",
                  "projected_variance_n_MeV", NET):
            linear[k] = (plus[k]-minus[k])/2
            quadratic[k] = math.fsum([plus[k], minus[k], -2*z[k]])/2
            assert abs(linear[k]) > 1.e-7
        assert quadratic["projected_variance_p_MeV"] > 0
        shifts[mode] = dict(zero=z, plus=plus, minus=minus,
                            gS=prior[mode]["scalar"]["g_S_model_MSbar2GeV"],
                            gA=prior["g_A_L5L8"], gS_check=gs, gA_check=ga,
                            capture_increment_zero={k: prior[mode][k]["delta_gS_close"]
                               for k in (NET, "net_elec_plus_mag_op_MeV")},
                            interference=linear, quadratic=quadratic)
    shifts["FD"] = radial_checks(p,d9)
    return shifts


def cpu():
    mesons = evidence("P298")
    assert HADRONS["P298"] == (mesons["kappa4"], mesons["g_omega"])
    d9 = mesons["delta_radius_sq_fm2"]/(6*FM_U**2)
    # F_pi(Q²)=1-d9 Q²/f_pi² to first order in the added vertex.
    slope = ((1+d9*1.e-3)-(1-d9*1.e-3))/.002
    assert abs(6*slope*FM_U**2-.0762188) < 1.e-8
    me = evidence("P299")["m_e_MeV"]
    mp = old.solve_meson_matching(MESON_INPUT["r_ud"], MESON_INPUT["dK2_strong_MeV2"])
    for key in ("a", "b", "beta", "ell", "delta"):
        assert math.isclose(mp[key],MESON_INPUT[key],rel_tol=1.e-9)
    rotors, joined, profiles = {}, {}, {}
    for label, pair in HADRONS.items():
        old.K4, old.G_W = pair
        bare, relaxed = profiles[label] = profile(mp)
        result = rotors[label] = rotor(label, relaxed, mp, d9)
        lb = result["lb"]
        # Minimal P282 is the null-shift comparator.
        row = lb["plus" if label == "P298" else "zero"]
        joined[label] = dict(delta_np_MeV=row[NET], gA=lb["gA"], m_e_MeV=me)
    b = arm.check(me, profiles["P298"][1])
    joined["core"] = dict(delta_np_MeV=b["arm"]["delta_np_MeV"],
                          gA=b["arm"]["gA"], m_e_MeV=me)
    nu = evidence("P297")
    masses = [m*1.e-6 for m in nu["row_09_conditional_masses_eV"]]
    weights = [u*u for u in nu["factorial_abs_U"]["flat_locked_fit"][0]]
    rates, releases = {}, {}
    for key, row in joined.items():
        rate = weak.rate(me, row["delta_np_MeV"], row["gA"], masses, weights)
        assert all(rate["free_beta_minus"]) == (key == "core")
        assert all(rate["H_capture"]) == (key != "core")
        release = me-.5*weak.old.ALPHA_EM**2*me*weak.old.M_P_PDG/(me+weak.old.M_P_PDG)
        qh = release-row["delta_np_MeV"]-min(masses)
        assert (qh>0) == any(rate["H_capture"])
        releases[key] = dict(Q_H_MeV=qh, gA=row["gA"],
                             A_beta=arm.asymmetry(row["gA"]),
                             delta_gS_free=(me+min(masses)-row["delta_np_MeV"])/arm.DM)
        rates[key] = rate
    return (dict(U_MeV=U_MEV, d9=d9, pion_radius_shift_fm2=6*slope*FM_U**2,
                 rotors=rotors, core=b, weak_inputs=joined, P299_rates=rates,
                 P302_releases=releases, couplings=HADRONS, P282_original=P282_EXACT),
            profiles["P298"], mp)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=HERE / "results.json")
    args = parser.parse_args()
    data, (bare, relaxed), mp = cpu()
    from response import check
    data["gpu"] = check(bare, relaxed, mp, data["rotors"]["P298"]["lb"]["plus"]["I1_MeV_inv"])
    args.out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print("[PASS] P304", data["weak_inputs"], data["gpu"]["device"])


if __name__ == "__main__":
    main()
