"""One charge, two momentum projection tests. Replay on a CUDA host."""
import os
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
import json
from pathlib import Path
import numpy as np

import mit
import mit_pair
import spin
import project
from project import beta


def evaluate():
    benchmarks = mit.evaluate()
    pair = mit_pair.evaluate()
    core = pair["state"]
    dm = benchmarks["inputs"]["delta"]
    impulse = benchmarks["projected"]
    assert abs(core["D"]-impulse["D"])<1e-10
    delta = dm*impulse["gS"]+core["EM_MeV"]
    assert delta>project.P290>beta.me
    checks = dict(impulse=beta.decay(delta,impulse["gA"]),
                  with_color_slope=beta.decay(delta+dm*core["gS_OGE"],impulse["gA"]),
                  finite_color_and_EM=beta.decay(dm*impulse["gS"]+core["strong_OGE_mixed_MeV"]
                                                 +core["EM_mixed_MeV"],impulse["gA"]))
    return dict(MIT=benchmarks, pair=pair, impulse_checks=checks,spin=spin.evaluate(),
                flavor=spin.flavor(),weak_controls=beta.evaluate(), projected=project.evaluate())


def convert(item):
    if isinstance(item, np.ndarray):
        return item.tolist()
    if isinstance(item, np.generic):
        return item.item()
    raise TypeError(type(item))


if __name__ == "__main__":
    Path(__file__).with_name("results.json").write_text(
        json.dumps(evaluate(),indent=2,allow_nan=False,default=convert)+"\n")
