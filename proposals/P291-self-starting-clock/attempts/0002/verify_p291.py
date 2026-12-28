"""Replay P291 scope corrections against the preserved first attempt."""
import json
import math
import os
from pathlib import Path

os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")

import sys

import scipy.linalg as la

here = Path(__file__).resolve().parent
old = here.parent / "0001"
sys.path.insert(0, str(old))
from verify_p291 import build_Q_adjoint

data = json.loads((old / "results.json").read_text())
mass = data["warped_p282_dirac"]["m0_mev"]


def transition(axes, length, n):
    sigmas = []
    for axis in axes:
        _, _, q = build_Q_adjoint(n, length, axis["mu"], axis["b"])
        sv = la.svd(q.toarray(), compute_uv=False, lapack_driver="gesvd")
        assert sv[-2] > mass
        sigmas.append(float(sv[-1]))
    s = math.hypot(*sigmas)
    carrier = math.hypot(mass, s)
    pinned = s**2 / (carrier + mass)
    return dict(L=length, n=n, reference_MeV=s, transition_MeV=carrier - s,
                shift_MeV=pinned - s, pinned_reference_shift_MeV=pinned)


configs = {c["name"]: c["axes"] for c in data["graded_3d_kink_trap"]["sweep_configs"]}
assert len(configs) == 4
sweep = {name: transition(axes, 14, 400) for name, axes in configs.items()}
wide = configs["wide_asymmetric"]
refinement = [transition(wide, 10.5, 300), sweep["wide_asymmetric"], transition(wide, 17.5, 500)]
shifts = [abs(r["shift_MeV"]) for r in refinement]
assert shifts[0] > shifts[1] > shifts[2] > 0
assert 1e-7 < shifts[1] < 2e-6
assert refinement[1]["pinned_reference_shift_MeV"] < 1e-5 * shifts[1]
report = {"finite_box": sweep, "wide_fixed_h": refinement}

here.joinpath("results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
print("[PASS] P291 attempt 0002", report)
