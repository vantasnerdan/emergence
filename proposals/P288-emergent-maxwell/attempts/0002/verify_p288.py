"""Replay P288 scope corrections against the preserved first attempt."""
import json
import math
import os
from pathlib import Path

os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")

here = Path(__file__).resolve().parent
old = here.parent / "0001"
data = json.loads((old / "p288_hessian_results.json").read_text())
ward = data["ward_L32_kap003"]
assert ward["exact"]["global_max_rel_ward"] < 1e-11
assert ward["deleted_contact_mutation"]["global_max_rel_ward"] > 1
assert data["lattice_main_L"] == 32
report = {}
for tag, bound in [("003", 4e-4), ("0015", 9e-5)]:
    rows = data["dispersion_L32_kap" + tag]
    assert len({tuple(row["k_int"]) for row in rows}) == 9
    errors = []
    for row in rows:
        k = math.hypot(*(2 * math.sin(math.pi * n / 32) for n in row["k_int"]))
        expected = 2 * math.asinh(k/2)
        assert abs(expected - row["E_lattice_maxwell"]) < 1e-12
        assert abs(row["longitudinal_contact_ratio_tau"]) < 1e-10
        for channel in ("E_pol1", "E_pol2"):
            errors.append(abs(row[channel]/expected - 1))
    assert max(errors) < bound
    report[tag] = dict(max_relative_discrepancy=max(errors), min_relative_discrepancy=min(errors))

here.joinpath("results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
print("[PASS] P288 attempt 0002", report)
