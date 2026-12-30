"""Replay P287 scope corrections against the preserved first attempt."""
import json
import math
import os
from pathlib import Path

os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")

import re
import sys

here = Path(__file__).resolve().parent
old = here.parent / "0001"
sys.path.insert(0, str(old))
from verify_p287 import verify_archived_4p1d_and_pysr

assert verify_archived_4p1d_and_pysr()["checked_archived_files"]
wall = json.loads((old / "p287_nonlinear_wall_results.json").read_text())
fit = json.loads((old / "p287_pysr_results.json").read_text())["pysr_2d_kw"]
assert fit["train_widths"] == [1, 1.5] and fit["n_train"] == 9
coefficient = float(re.fullmatch(r"sqrt\(k_eff\*\*2 \+ ([\d.]+)/w\*\*2\)", fit["sympy_expression"])[1])
held = {tuple(r["n_vec"]): r for r in fit["heldout_width_05_eval"]}
assert len(held) == 4
errors = []
for row in wall["dispersion_w1"] + wall["dispersion_multi_w"]:
    mode, w = tuple(row["n_vec"]), row["w"]
    if w == 1 and mode == (3, 1, 2):
        k, measured = row["omega_0_e005"], row["omega_1_e005"]
        pred = fit["heldout_oblique_312_w1_pred"]
    elif w == 0.5:
        k, measured = row["omega_0"], row["omega_1"]
        pred = held.pop(mode)["pred_omega1"]
    else:
        continue
    assert abs(pred - math.sqrt(k*k + coefficient/w**2)) < 1e-12
    errors.append(abs(pred / measured - 1))
assert not held and len(errors) == 5 and max(errors) < 1e-3
report = dict(fitted_coefficient=coefficient, max_holdout_relative_error=max(errors))

here.joinpath("results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
print("[PASS] P287 attempt 0002", report)
