"""Zero-momentum custodial splitting from scalars and the W3 lepton towers."""
from math import fsum, pi, sqrt
from pathlib import Path
import sys

import mpmath as mp
import numpy as np


def split(x, y):
    """F(x,y)=(x+y)/2-xy ln(x/y)/(x-y) for positive squared masses.

    With u=ln(x/y)/2 this is sqrt(xy)(cosh u-u/sinh u). The textbook form
    loses every digit between the nearly degenerate PeV scalars.
    """
    x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
    ratio = x/y
    near = abs(ratio-1) < .5
    u = np.where(near, np.log1p(np.where(near, (x-y)/y, 0.)), np.log(ratio))/2
    small = abs(u) < .02
    v = np.where(small, 1., u)
    series = u**2*(2/3+u**2*(1/45+u**2*13/3780))
    return np.sqrt(x*y)*np.where(small, series, np.cosh(v)-v/np.sinh(v))


def split_check():
    """Compare both branches of the kernel with 60-digit arithmetic."""
    worst = 0.
    with mp.workdps(60):
        for y in (1e-24, 3., 7e13):
            for ratio in (1e-30, .3, .96, .97, 1-1e-9, 1+1e-12, 1.03, 1.05, 40., 1e25):
                x = y*ratio
                a, b = mp.mpf(x), mp.mpf(y)
                exact = (a+b)/2-a*b*mp.log(a/b)/(a-b)
                worst = max(worst, abs(float(split(x, y)/exact)-1))
    assert worst < 1e-12 and split(2., 2.) == 0
    a, b = 7e13, 7e13*(1+1e-9)
    textbook = (a+b)/2-a*b*np.log(a/b)/(a-b)
    assert abs(textbook/split(a, b)-1) > 1  # The usual form fails here.


def vector_difference(y, z, w):
    """F(z,y)-F(w,y), removing y/2 before evaluation."""
    y = np.asarray(y, float)
    return (z-w)/2-y*(z*np.log(z/y)/(z-y)-w*np.log(w/y)/(w-y))


def norm(gmax):
    return gmax/(8*sqrt(2)*pi**2)


def rebuild(root):
    """Solve P305 again, because its receipt omits the odd eigenvectors."""
    path, = root.glob("proposals/P305-*/attempts/0002")
    sys.path.insert(0, str(path))
    import verify_p305_v2 as p305
    a = p305.a
    C, R, O, _ = a.sterile()
    tensors, _ = a.yukawas(C, O)
    z = p305.phasor(C, R, np.eye(3))
    link = p305.axes(tensors[1][4])@p305.ckm(z)@p305.axes(tensors[2][4]).T
    model, g, solution, _, _ = p305.match(tensors, R, link)
    return a, model, g, solution


def energy(model, base, lam, loop, fields):
    """Gauge-invariant real-bilinear potential on neutral and charged components."""
    pairs = fields@fields.T
    quadratic = fsum(y@base@y for y in fields)/2+lam*np.trace(pairs)**2/4
    bilinear = sum((model.D@y)@y for y in fields)
    density = sum(abs(wave@y[ix])**2 for y in fields for ix, wave in model.groups)
    return quadratic+loop*(fsum(bilinear**2)+np.mean(density**2))/4


def scalar_sector(root, transfer, gmax, mw, mz):
    a, model, g, (x, mu, lam, H, G, E) = rebuild(root)
    v = transfer["v_GeV"]
    even, W = a.spectrum(H)
    odd, O = a.spectrum(G+np.outer(x, x))
    gold = int(np.argmax(abs(O.T@x)))
    assert abs(abs(O[:, gold]@x)-1) < 1e-10 and np.linalg.norm(G@x) < 1e-12
    keep = np.arange(len(x)) != gold
    assert np.allclose(even, transfer["masses_GeV"], rtol=1e-9)
    assert np.allclose(odd[keep], transfer["odd_charged_masses_GeV"], rtol=1e-9)
    projection = abs(np.asarray(transfer["mixing"]).T@transfer["vevs_GeV"])/v
    assert np.max(abs(projection-abs(W.T@x))) < 1e-10

    # Read off the charged mass from the full potential, along each light
    # eigenvector and a mixed one. It is quadratic plus quartic along this ray.
    base = model.quadratic(1, g)+mu*np.eye(len(x))
    vacuum = np.array([x, 0*x, 0*x, 0*x])
    assert abs(energy(model, base, lam, a.LOOP, vacuum)/E-1) < 1e-10
    lights = O[:, :3]
    worst = 0.
    for u in [*lights.T, lights@np.array([.6, -.48, .64])]:
        curves = []
        for component in (1, 2, 3):
            def change(t):
                f = vacuum.copy()
                f[component] = t*u
                return energy(model, base, lam, a.LOOP, f)-E
            curves.append(2*(16*change(.5)-change(1.))/3)
        worst = max(worst, max(abs(c/(u@G@u)-1) for c in curves))
        assert abs(u@H@u/(u@G@u)-1) > 1e-4  # The even curvature is different.
    assert worst < 1e-9

    m2, c2 = even**2, odd[keep]**2
    k = norm(gmax)
    # Physical charged rows, and neutral columns with the odd fields imaginary.
    U = O[:, keep]
    V = np.hstack([W, 1j*U])
    neutral = np.r_[m2, c2]
    goldstone = abs(1j*O[:, gold].conj()@V)**2
    reference = vector_difference(even[0]**2, mz**2, mw**2)

    def terms(charged2):
        """Every term of Grimus et al. Eq. (25), from the mixing matrices alone."""
        charged = fsum((abs(U.T@V)**2*split(charged2[:, None], neutral[None])).flat)
        pairs = np.triu(abs(V.conj().T@V)**2, 1)*split(neutral[:, None], neutral[None])
        gauge = 3*fsum(goldstone*(vector_difference(neutral, mz**2, mw**2)-reference))
        # The projections sum to one, so this includes the Higgs subtraction.
        return k*charged, -k*fsum(pairs.flat), k*gauge

    r2 = projection**2
    remainder = 3*k*fsum(r2*(vector_difference(m2, mz**2, mw**2)-reference))
    charged, pairs, gauge = terms(c2)
    assert charged > 4*abs(remainder) and abs(charged+pairs) < 1e-9*charged
    assert abs(gauge/remainder-1) < 1e-9
    detuned = c2.copy()
    detuned[np.argsort(c2)[:3]] *= 1.01**2
    control = fsum(terms(detuned)[:2])
    assert abs(control) > abs(remainder) > 0
    return dict(doublets=len(x), delta_rho=remainder, charged_neutral_pairs_alone=charged,
                light_even_masses_GeV=even[:4].tolist(), light_projection_squared=r2[:4].tolist(),
                charged_curvature_relative_error_below=1e-9,
                three_light_charged_masses_plus_1_percent=control)


def tower(charged, neutral, pmns2, masses, weights, heavy_neutral=None, currents=True):
    """Sum CC minus off-diagonal NC over every finite level, in units of norm(Gmax)."""
    w = weights
    other = masses[1:] if heavy_neutral is None else heavy_neutral
    e = [np.r_[m, masses[1:]]**2 for m in charged]
    n = [np.r_[m, other]**2 for m in neutral]

    def pair(a, b):
        return 2*fsum((w[:, None]*w*split(a[:, None], b[None])).flat)

    cc = fsum(pmns2[i, j]*pair(e[i], n[j]) for i in range(3) for j in range(3))
    nc = fsum(pair(a, a) for a in (*e, *n))/2 if currents else 0.
    return cc-nc


def lepton_towers(charged, neutral, pmns2, masses, amplitudes, gmax):
    split_check()
    k = norm(gmax)
    light = fsum(pmns2[i, j]*2*float(split(charged[i]**2, neutral[j]**2))
                 for i in range(3) for j in range(3))
    levels = {}
    for cut in (8, 64, len(masses)):
        w = amplitudes[:cut]**2
        w = w/fsum(w)
        total = tower(charged, neutral, pmns2, masses[:cut], w)
        assert abs(total/(w[0]**2*light)-1) < 1e-10
        levels[str(cut)] = k*(w[0]**2-1)*light
    # Controls share the first 64 levels, where the direct sum is cheap.
    w = amplitudes[:64]**2
    w = w/fsum(w)
    exact = w[0]**2*light
    shifted = masses[1:64].copy()
    shifted[0] *= 1.1
    moved = k*(tower(charged, neutral, pmns2, masses[:64], w, heavy_neutral=shifted)-exact)
    dropped = k*(tower(charged, neutral, pmns2, masses[:64], w, currents=False)-exact)
    assert abs(moved) > 1e-2*abs(levels["64"]) and dropped > 1e3*abs(levels["64"])
    return dict(SM_light_leptons=k*light, delta_rho_by_levels=levels,
                first_heavy_neutral_plus_10_percent=moved, without_neutral_currents=dropped)
