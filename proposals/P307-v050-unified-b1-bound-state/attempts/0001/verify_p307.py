"""Two independent single-charge solves, evaluated by one weak consumer."""
import os
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
import sys
from pathlib import Path
import json
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[4]/"scripts"))
import bag
import beta
import bulk
import full_crank
import sea


def evaluate():
    controls = beta.evaluate()
    spectrum = sea.evaluate()
    a = bag.evaluate()
    response = full_crank.evaluate(a)
    b = bulk.evaluate()
    for name in ("raw","matched","bare_color_control"):
        row = a[name]
        row["weak"] = beta.decay(row["delta_np"],row["gA"])
        if name != "bare_color_control":
            row["flow"] = sea.charge(row["R_fm"],row["theta"])
            final = response[name]["restationary"]
            final["weak"] = beta.decay(final["delta_np"], final["gA"])
            final["flow"] = sea.charge(row["R_fm"],final["theta"])
    for name in ("state","coarse","relaxed_no_shift"):
        row = b[name]
        row["weak"] = beta.decay(row["delta_np_MeV"],row["g_A"])
    return dict(controls=controls, spectrum=spectrum, bag=a, sea_crank=response, bulk=b)


if __name__ == "__main__":
    Path(__file__).with_name("results.json").write_text(
        json.dumps(evaluate(), indent=2, allow_nan=False,
                   default=lambda x: x.tolist() if isinstance(x,np.ndarray) else x.item())+"\n")
