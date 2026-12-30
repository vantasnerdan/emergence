"""Integral PySINDy search and autonomous-in-Y replay. No proposal imports or labels."""
import os

os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")

import hashlib
import json
import sys
import warnings
from math import fsum
from pathlib import Path

import numpy as np
import pysindy as ps

UNIT = 1e-10
SEEDS = (17, 53, 89)
THRESHOLDS = (.002, .01, .04, .12, .3, .65, 1.5, 3.)
FLOOR = 1.e-3


def load(path):
    with np.load(path) as archive:
        data = archive["data"]
    assert data.shape[2] == 7 and np.all(np.isfinite(data))
    return data


def spacing(x):
    du = np.diff(x[:, :, 0], axis=1)
    if x.shape[1] == 146:
        assert np.max(abs(du[:, 32])) < 1e-12
        du[:, 32] = 0.
    assert np.all(du >= 0)
    return du


def library(x, mode):
    """Return exogenous terms and coefficients multiplying Z = Y / UNIT."""
    u, t, v, s, r, m = np.moveaxis(x, -1, 0)
    one = np.ones_like(t)
    if mode == "constant":
        return {"1": one}, {}
    if mode == "loglinear":
        return {"1": one, "ln(t)": np.log(t), "ln(1+v)": np.log1p(v),
                "ln(s)": np.log(s), "ln(r)": np.log(r), "ln(m)": np.log(m)}, {}
    if mode == "time":
        return {"1": one} | {f"u^{i}": u**i for i in range(1, 7)}, {}
    assert mode in ("driven", "shuffle")
    bath = {"1": one, "t": t, "v": v, "s": s, "r": r, "m": m}
    state = {"Z*"+name: term for name, term in bath.items()}
    for k in (-3, -2, -1, 0, 1, 2):
        bath[f"b{k}"] = np.exp(-2*(np.log(t)-k/2)**2)
    return bath, state


def design(data, mode):
    """Test against box functions on disjoint four-step windows in each phase."""
    assert data.shape[1] == 146
    x, z = data[:, :, :-1], data[:, :, -1]/UNIT
    bath, state = library(x, mode)
    terms = bath | {k: z*v for k, v in state.items()}
    phi = np.stack(list(terms.values()), axis=2)
    du = spacing(x)
    keep = du[0] > 0

    def integrate(values):
        return values[:, keep].reshape(len(x), -1, 4, values.shape[-1]).sum(axis=2)

    matrix = integrate(.5*(phi[:, :-1]+phi[:, 1:])*du[:, :, None])
    start = np.r_[np.arange(0, 32, 4), np.arange(33, 145, 4)]
    target = z[:, start+4]-z[:, start]
    assert matrix.shape[1] == target.shape[1] == 36
    return list(terms), matrix, target


def replay(x, initial, model):
    """Implicit trapezoid for Z' = A(x) + B(x) Z. Only Z(0) is supplied."""
    mode, coef = model["mode"], model["coef"]
    bath, state = library(x, mode)
    a = np.zeros(x.shape[:2])
    b = np.zeros_like(a)
    for name, weight in coef.items():
        if name in bath:
            a += weight*bath[name]
        else:
            b += weight*state[name]
    if mode == "loglinear":
        a = np.exp(a)-FLOOR
    z = np.empty_like(a)
    z[:, 0] = initial/UNIT
    for j, step in enumerate(spacing(x).T):
        half = .5*step
        z[:, j+1] = ((1+half*b[:, j])*z[:, j]+half*(a[:, j]+a[:, j+1]))/(1-half*b[:, j+1])
    return UNIT*z


def candidates(train, mode, rng):
    names, x, y = design(train, mode)
    if mode == "shuffle":
        # A random cycle has no fixed histories and preserves intra-history order.
        order = rng.permutation(len(y))
        y[order] = y[np.roll(order, 1)]
    x, y = x.reshape(-1, len(names)), y.ravel()
    if mode in ("constant", "loglinear"):
        if mode == "loglinear":
            widths = x[:, 0].copy()
            x = x/widths[:, None]
            y = np.log(FLOOR+np.maximum(0., y)/widths)
        weights = np.linalg.lstsq(x, y, rcond=None)[0]
        yield dict(mode=mode, coef=dict(zip(names, weights, strict=True)))
        return
    for threshold in THRESHOLDS:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Sparsity parameter is too big.*")
            fit = ps.STLSQ(threshold=threshold, alpha=.002, normalize_columns=True,
                           unbias=False, max_iter=40).fit(x, y[:, None])
        coef = {k: w for k, w in zip(names, fit.coef_[0], strict=True) if w != 0}
        yield dict(mode=mode, threshold=threshold, coef=coef)


def select(train, valid, mode, rng):
    by_size = {}
    for model in candidates(train, mode, rng):
        prediction = replay(valid[:, :, :-1], valid[:, 0, -1], model)
        error = ((prediction-valid[:, :, -1])/UNIT)**2
        loss = (fsum(error.ravel())/error.size)**.5
        size = len(model["coef"])
        if np.isfinite(loss) and (size not in by_size or loss < by_size[size][0]):
            by_size[size] = (loss, model)
    frontier = []
    for size, (loss, model) in sorted(by_size.items()):
        if not frontier or loss < frontier[-1]["validation_rmse_Z"]:
            frontier.append(dict(terms=size, validation_rmse_Z=loss, **model))
    winner = next(item for item in frontier
                  if item["validation_rmse_Z"] <= 1.01*frontier[-1]["validation_rmse_Z"])
    return winner | {"pareto": [[item["terms"], item["validation_rmse_Z"],
                                 item.get("threshold")] for item in frontier]}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(root):
    train = sorted((root/"train").glob("*.npz"))
    valid = sorted((root/"validation").glob("*.npz"))
    assert len(train) == 20 and len(valid) == 8
    assert not {p.stem for p in train} & {p.stem for p in valid}
    assert not (root/"unseen").exists()
    validation = np.concatenate([load(p) for p in valid])
    models = {}
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        subset = rng.choice(len(train), 18, replace=False)
        data = np.concatenate([load(train[i]) for i in subset])
        models[seed] = {mode: select(data, validation, mode, rng)
                        for mode in ("time", "driven", "shuffle", "constant", "loglinear")}
    result = dict(pysindy=ps.__version__, numpy=np.__version__, models=models,
                  search_sha256=digest(Path(__file__)),
                  generator_sha256=digest(Path(__file__).with_name("p306_thermal_generate.py")))
    with (root/"frozen.json").open("x") as file:
        json.dump(result, file, indent=2, allow_nan=False)
    print("Frozen", digest(root/"frozen.json"))


if __name__ == "__main__":
    freeze(Path(sys.argv[1]))
