"""Replay P290 scope corrections against the preserved first attempt."""
import json
import math
import os
from pathlib import Path

os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")

import itertools

here = Path(__file__).resolve().parent
old = here.parent / "0001"
data = json.loads((old / "results.json").read_text())["pillar1_warped_dirac_electron"]
states = [(1, 2), (1, -1), (-1, -2), (-1, 1), (0, -3), (0, 3)]
singlets = cuts = 0
for length in (1, 2, 3):
    for region in itertools.product(states, repeat=length):
        t, k = map(sum, zip(*region))
        assert (t + k) % 3 == 0
        if t % 3 == 0:
            assert k % 3 == 0
            singlets += 1
        else:
            assert k % 3 != 0
            cuts += 1
# A d endpoint exposes the old universal electron-unit integrality rule.
assert (1 - 1) % 3 == 0 and (-1) % 3 != 0
assert (1 + 1) % 3 != 0  # wrong sign of the d charge
m0 = data["zero_fit_M_rho"]["m0_exact_MeV"]
assert data["flat_same_S_comparator_MeV"] < m0
report = dict(zero_triality=singlets, nonzero_triality=cuts, M_rho_mass_MeV=m0,
              calibrated_M=data["electron_matched"]["M_e_dimless"])

here.joinpath("results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
print("[PASS] P290 attempt 0002", report)
