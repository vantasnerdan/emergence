"""Replay P285 scope corrections against the preserved first attempt."""
import json
import math
import os
from pathlib import Path

os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")

import statistics

import sympy as sp

here = Path(__file__).resolve().parent
old = here.parent / "0001"
archive = json.loads((old / "p285_gpu_results.json").read_text())
runs = archive["runs"]
assert archive["unit_tests"]["passed"] and len(runs) == 10
assert archive["p282_params"]["kappa4"] == 0.018927
assert archive["p282_params"]["g_omega"] == 8.6884

# Scale the velocity by t. The coefficient of its derivative at t=1 is v.p.
t, vv, tr, tr2, vx, k = sp.symbols("t vv tr tr2 vx k")
quartic = -k * ((t**2 * vv - tr)**2 - (t**4 * vv**2 - 2 * t**2 * vx + tr2)) / 4
vp = sp.diff(quartic, t).subs(t, 1)
static = k * (tr**2 - tr2) / 4
assert sp.expand(vp - k * (vv * tr - vx)) == 0
assert sp.expand(vp - quartic.subs(t, 1) - vp / 2 - static) == 0
assert (-static).subs({tr: 2, tr2: 2, k: 1}) < 0


def reduce_run(r):
    series = r["series"]
    assert r["complete"] and r["deg_all_one"] and len(series) == 31
    assert 0 <= r["max_eta_step"] < 1 and 0 <= r["max_gauss_rel_step"] < 0.01
    z = [series[0]["z_cm_per"]]
    for i, sample in enumerate(series):
        assert abs(sample["t"] - i / 5) < 1e-8 and sample["deg"] == [1, 1, 1]
        assert 0 <= sample["gauss_rel_global"] < 0.01 and 0 <= sample["eta_max"] < 1
        if i:
            z.append(z[-1] + math.remainder(sample["z_cm_per"] - series[i-1]["z_cm_per"], r["L"]))
    times = [s["t"] for s in series]
    fit = statistics.linear_regression(times, z).slope
    late = series[15:]
    measured = dict(v_fit=fit, late_aspect=statistics.fmean(s["rz"]/s["rperp"] for s in late),
                    late_rperp=statistics.fmean(s["rperp"] for s in late),
                    min_f_core_com=min(s["f_core_com"] for s in series),
                    mean_H=statistics.fmean(s["H_tot"] for s in series),
                    mean_Pz=statistics.fmean(s["Pz"] for s in series))
    for key, val in measured.items():
        assert abs(val - r[key]) < 1e-11, key
    return measured


reduced = {name: reduce_run(row) for name, row in runs.items()}
report = {}
for speed in [0, 25, 40, 50, 65, 75]:
    label = f"v{speed:02}"
    original, row = runs[label], reduced[label]
    v = speed / 100
    assert original["v_init"] == v and original["mag_sign"] == 1
    assert original["max_ledger_rel_step"] < 5e-4 and row["min_f_core_com"] > 0.98
    init_err = abs(row["late_aspect"] / math.sqrt(1-v*v) - 1)
    fit_err = abs(row["late_aspect"] / math.sqrt(1-row["v_fit"]**2) - 1)
    assert init_err < 0.002 and abs(row["mean_Pz"]/row["mean_H"] - v) < 0.004
    assert abs(row["mean_H"]/reduced["v00"]["mean_H"] * math.sqrt(1-v*v) - 1) < 0.002
    report[label] = dict(launch_error=init_err, centroid_error=fit_err, fitted_speed=row["v_fit"])
    if speed in (50, 65):
        drop, flip = label + "_mag_drop", label + "_mag_flip"
        assert runs[drop]["mag_sign"] == 0 and runs[flip]["mag_sign"] == -1
        assert runs[drop]["v_init"] == runs[flip]["v_init"] == v
        assert row["late_rperp"] < reduced[drop]["late_rperp"] < reduced[flip]["late_rperp"]
        assert row["min_f_core_com"] > reduced[drop]["min_f_core_com"] > reduced[flip]["min_f_core_com"]

report["subpercent_centroid_criterion_met"] = all(r["centroid_error"] < 0.01 for r in report.values())
for field, value in [("deg_all_one", False), ("max_gauss_rel_step", 1.0),
                     ("max_eta_step", 10.0), ("v_fit", 0.0)]:
    try:
        reduce_run(dict(runs["v75"], **{field: value}))
    except AssertionError:
        continue
    raise AssertionError(f"archive mutation escaped: {field}")

here.joinpath("results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
print("[PASS] P285 attempt 0002", report)
