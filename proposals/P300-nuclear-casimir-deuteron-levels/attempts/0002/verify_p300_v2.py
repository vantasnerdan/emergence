#!/usr/bin/env python3
"""Rows 15–17. Diagnose the truncated spectrum and test calibrated nuclear observables."""
import json
import math
import os
import sys
from pathlib import Path

os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
import numpy as np
from scipy.linalg import eig_banded

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "0001"))
import verify_p300 as original
import alpha_n
import omega


def electric_pair(solution, radius, h):
    """Lowest two omega² values for the K=1 electric system, in f_pi²."""
    n = round(radius / h)
    r = h * np.arange(1, n)
    if solution is None:
        F = G = np.zeros_like(r)
    else:
        F, G, *_ = solution.sol(r)
    s = (np.sin(F)/r)**2
    c = np.cos(F)
    d = 2/h**2 + original.M_PI_U**2 * c
    # Interleave radial and electric amplitudes. Dirichlet boundaries on reduced waves.
    ab = np.zeros((3, 2*len(r)))
    ab[0, ::2] = d + 4/r**2 - 4*s
    ab[0, 1::2] = d + 2/r**2 - G**2 - 2*s
    ab[1, ::2] = -2*math.sqrt(2)*c/r**2
    ab[2, :] = -1/h**2
    return eig_banded(ab, lower=True, eigvals_only=True, select="i", select_range=(0, 1))


def check_spectrum(kappa):
    sol, _ = original.solve_baryon_hedgehog(kappa)
    rows = []
    threshold = original.M_PI_U**2
    for radius, h in [(5, .005), (7, .01), (7, .005), (7, .0025), (8, .005)]:
        free = electric_pair(None, radius, h)
        pair = electric_pair(sol, radius, h)
        floor = threshold + (2*math.sin(math.pi*h/(2*radius))/h)**2
        assert abs(free[0] - floor) < 1e-7
        assert pair[0] < -6 and pair[1] > threshold
        rows.append({"radius": radius, "h": h, "vacuum_lowest": float(free[0]),
                     "free_box_floor": floor, "omega2": pair.tolist()})
    low, high = zip(*(row["omega2"] for row in rows))
    assert abs(low[0] - low[4]) < 1e-5 and high[0] > high[2] > high[4]
    assert 3.8 < (low[1] - low[2]) / (low[2] - low[3]) < 4.2
    return {"kappa4": kappa, "threshold_omega2": threshold, "K1_electric": rows,
            "real_one_loop_mass_MeV": None, "reason": "negative mode in truncated operator"}


def deuteron():
    # Retain distinct recalibrations and perturb the scalar strength without refitting.
    cases = original.verify_row16_deuteron()["benchmarks"]
    output = {}
    for label, row in cases.items():
        solution = row["solution"]
        gs = row["g_sigma_sq_4pi_calibrated"]
        weaker = original.solve_deuteron_channel(row["g_A"], .9*gs)
        assert weaker["B_d_MeV"] < original.B_D_PDG_MEV - .01
        output[label] = {"g_A": row["g_A"], "g_sigma_sq_4pi_fitted": gs,
                         "B_d_fit_residual_MeV": solution["B_d_MeV"] - original.B_D_PDG_MEV,
                         "E0_at_90pct_scalar_strength_MeV": weaker["E0_MeV"],
                         "Q_d_fm2": solution["Q_d_fm2"], "eta_d": solution["eta_d"],
                         "singlet_box_E0_MeV": row["controls"]["singlet_1S0"]["E0_MeV"]}
    assert output["p282_gA"]["Q_d_fm2"] < output["p298_gA"]["Q_d_fm2"] < .20
    assert output["p298_gA"]["eta_d"] < .02 < output["pdg_gA"]["eta_d"]
    assert output["pdg_gA"]["Q_d_fm2"] > .25
    return {"M_N_input_MeV": original.M_N_PDG_MEV, "B_d_input_MeV": original.B_D_PDG_MEV,
            "conditional_observables": output}


def separation(e1, e4, e5):
    return math.fsum((e1, e4, -e5))


def triangle(r_alpha, side_ratio):
    """Use one equilateral side for both the rms radius and the rotor."""
    d2 = (side_ratio*r_alpha)**2 / 3
    i_intrinsic = (2/3)*r_alpha**2
    return {"side_over_r_alpha": side_ratio, "r_rms_fm": math.sqrt(r_alpha**2 + d2),
            "I1_over_I3": (.5*d2 + i_intrinsic) / (d2 + i_intrinsic)}


def nuclear_channels(kappa):
    maps = original.compute_rational_map_integrals()
    energies = {}
    for key in ("1", "2", "3", "4", "4_axial", "5"):
        model = original.solve_rmap_bvp(maps[key]["B"], maps[key]["I_B"], kappa)
        energies[key] = model["E_MeV"]
        if key == "4":
            r_alpha = model["r_rms_fm"]
    e1, e4, e5 = (energies[k] for k in ("1", "4", "5"))
    assert energies["4_axial"] - e4 > 340
    s = separation(e1, e4, e5)
    # All proper integer partitions of five in the same classical ansatz.
    channels = ("4+1", "3+2", "3+1+1", "2+2+1", "2+1+1+1", "1+1+1+1+1")
    costs = {key: math.fsum([energies[i] for i in key.split("+")] + [-e5])
             for key in channels}
    assert 0 < s == costs["4+1"] == min(costs.values())
    if kappa == original.KAPPA4_P298:
        assert e5/5 > e4/4 and abs(s - 142.055235) < .01
    # Both signs and the threshold, with an identical per-particle comparison.
    assert [separation(10., 32., e) for e in (41., 42., 43.)] == [1., 0., -1.]
    geometry = [triangle(r_alpha, ratio) for ratio in (2.4, 1.65*math.sqrt(3))]
    assert geometry[0]["I1_over_I3"] > geometry[1]["I1_over_I3"]
    assert geometry[0]["r_rms_fm"] < geometry[1]["r_rms_fm"]
    return {"energies_MeV": energies, "S_5_against_4_plus_1_MeV": s,
            "separation_energies_MeV": costs, "above_4_plus_1": s < 0,
            "triangle_sensitivity_only": geometry}


if __name__ == "__main__":
    models = {"p282": original.KAPPA4_P282, "p298": original.KAPPA4_P298}
    out = {"proposal": "P300", "attempt": "0002",
           "row15": {name: check_spectrum(k) for name, k in models.items()},
           "row16": deuteron(),
           "row17": {name: nuclear_channels(k) for name, k in models.items()}}
    out["row17_angular_omega"] = omega.check()
    out["row17_alpha_N"] = alpha_n.check(out["row16"])
    (HERE / "results.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    print("[PASS] P300 negative-mode diagnosis, fitted deuteron and total breakup thresholds")
