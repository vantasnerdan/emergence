"""Finite Robin spectra only. No resolvent, tail formula, or fitted area in X."""
import os
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
from math import fsum, tanh, sinh, pi
from pathlib import Path
import numpy as np
from scipy.optimize import brentq


def spectral(x, a, modes=2048):
    y = brentq(lambda u: u/tanh(u)-x, 1e-7, x, xtol=1e-14)
    light = (y/sinh(y))**2
    b = 2*y*y/(x-light)
    pole = (np.arange(1, modes)+.5)*pi
    k = pole.copy()
    for _ in range(24):
        k = pole - np.arctan(x/k)
    assert np.max(np.abs(k+np.arctan(x/k)-pole)) < 1e-12
    heavy = 2*k*k/(k*k+x*x-x)
    numerator = fsum(heavy/(k*k+x*x+a*a)**2)
    return numerator/(numerator + b/(light+a*a)**2)


def generate():
    rng = np.random.default_rng(30617)
    rows = []
    # One parent spectrum per x. No x reused across development and test.
    for name, count, xrange in (("train", 178, (1.2,10)), ("val", 48, (1.2,10)),
                                ("large", 62, (10,12)), ("band", 54, (1.2,10))):
        for x in rng.uniform(*xrange, count):
            group = f"W{len(rows)}"
            intervals = [(3.,5.)]*4 if name == "band" else [(.5,3.), (5.,10.)]*2
            for lo, hi in intervals:
                a = np.exp(rng.uniform(np.log(lo), np.log(hi)))
                rows.append((x, a, spectral(x,a), group, name))
    x,a,y,group,split = zip(*rows, strict=True)
    Path("data").mkdir(exist_ok=True)
    np.savez("data/p306_strip.npz", X=np.column_stack((x,a)), y=np.array(y)[:,None],
             features=["x","resolution_over_v"], targets=["leg_loss"], kinds=["positive"],
             group=group, split=split)


if __name__ == "__main__":
    generate()
