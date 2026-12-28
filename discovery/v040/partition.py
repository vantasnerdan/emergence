"""Export an anonymized single-target search queue. Keep calibration train-only."""
import os
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
import hashlib
import json
from pathlib import Path
import sys
import numpy as np


def export(name, offset):
    data = np.load(Path("data") / (name+".npz"), allow_pickle=False)
    split, groups = data["split"], data["group"]
    X, Y = data["X"], data["y"]
    assert X.shape == (len(groups), len(data["features"]))
    assert Y.shape == (len(groups), len(data["targets"]))
    assert np.isfinite(X).all() and np.isfinite(Y).all()
    assert len(set(split)) >= 3
    assert all(len(set(split[groups == g])) == 1 for g in set(groups))
    assert len(set(groups[split=="val"])) and len(set(groups[split=="train"]))
    rng = np.random.default_rng(4130+offset)
    train, val = [rng.permutation(np.where(split == key)[0]) for key in ("train","val")]
    # Random row permutation is the ID. Original rows and parent labels stay private.
    divisor = np.sqrt(np.mean(X[train]**2, axis=0))
    divisor[divisor == 0] = 1.
    for j, (target, kind) in enumerate(zip(data["targets"],data["kinds"],strict=True)):
        y = Y[:,j]
        assert kind in ("log","signed","positive")
        if kind == "positive":
            assert min(y) > 0
            y = np.log(y)
        center = float(np.mean(y[train]))
        spread = float(np.std(y[train])) or 1.
        code = f"{offset+j:03}"
        meta = dict(dataset=name, target=target, column=j, kind=kind, features=data["features"].tolist(),
                    divisor=divisor.tolist(), center=center, spread=spread,
                    signed_scale=float(max(abs(y[train]))) or 1.,
                    n_train=len(train), n_val=len(val))
        path = Path("fit") / (code+".npz")
        assert not path.exists()
        # The fit process receives no labels for the problem, groups, or units.
        with path.with_suffix(".pending").open("wb") as f:
            np.savez(f, X=X[train]/divisor, y=(y[train]-center)/spread)
        meta["train_sha256"] = hashlib.sha256(path.with_suffix(".pending").read_bytes()).hexdigest()
        Path(f"dev/{code}.json").write_text(json.dumps(meta))
        np.savez(f"dev/{code}.npz", X=X[val]/divisor, y=(y[val]-center)/spread)
        path.with_suffix(".pending").replace(path)
    print(name, len(train), len(val), offset, offset+j)


if __name__ == "__main__":
    for folder in ("fit","dev"):
        Path(folder).mkdir(exist_ok=True)
    export(sys.argv[1], int(sys.argv[2]))
