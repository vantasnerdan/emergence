"""Isospectral RR portal test using the selected P306/0002 plasma."""
import os
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")

import json
from math import exp, fsum, isclose, log, pi, sqrt
from pathlib import Path
import sys

import numpy as np
import sympy as sp
from scipy.integrate import quad
from scipy.special import k1e, roots_genlaguerre, roots_legendre

from frontier_inputs import baseline, B_CHI

HERE = Path(__file__).resolve().parent
P306, = HERE.parent.glob("proposals/P306-*/attempts/0002")
sys.path.insert(0, str(P306))
import verify_p306_v2 as th


def _static():
    X, L, p2, a, c, v, b, M2, s = sp.symbols("X L p2 a c v b M2 s", positive=True)
    Z = sp.exp(2*c*sp.exp(-b*L/2)*(X-v**2/2)/M2)
    # Divide by the constant-background measure factor per real mode.
    pole = sp.cancel(Z*(p2+a)/Z)
    assert pole == p2+a and sp.diff(pole, L) == 0
    # Identical-leg vertex in the original fields, p1.p2 = (s-2a)/2.
    vertex = sp.simplify(sp.diff(Z, X)/Z*((s-2*a)/2+a))
    assert vertex == c*s*sp.exp(-b*L/2)/M2
    detuned = (Z*p2+a)/Z
    assert sp.diff(detuned, L).subs({X: v**2}) != 0


class _Moment(th.PairCut):
    """Compute zeroth and second moments plus exact lower limits on tail integrals."""
    def __init__(self, order):
        super().__init__(order)
        self.tail = roots_genlaguerre(order, 0.)

    def pair(self, i, j, z, proj, strength, threshold):
        a, b = z[i], z[j]
        low = (a+b)**2
        assert low > max(threshold, max(z[:4])**2)
        n, m = np.mgrid[1:int(46/a)+1, 1:int(46/b)+1]
        start = n*a+m*b
        valid = start < 46
        if not np.any(valid):
            return np.zeros(4)
        v0 = start[valid, None]
        nm = (n*m)[valid, None]

        def integral(cut2):
            # v²=(na+mb)² + nm[s/T² - (a+b)²]. Shift v at the cut.
            if cut2 > low:
                t, w = self.tail
                vmin = np.sqrt(v0**2 + nm*(cut2-low))
            else:
                t, w = self.t, self.weights/np.sqrt(self.t)
                vmin = v0
            v = vmin+t
            d = (v-v0)*(v+v0)/nm
            u = low+d
            phase = np.sqrt(d*(d+4*a*b)*(1-threshold/u))
            if i == j:
                amp = 1.
                if strength:
                    for k, r in enumerate(proj):
                        amp += strength*r*r*(1+2*(i == k))/(u-z[k]**2)
            else:
                amp = strength*proj[i]*proj[j]*(1/(u-z[i]**2)+1/(u-z[j]**2))
            kernel = phase*amp**2*k1e(v)*np.exp(-vmin)/(8*pi**4*nm)
            second = fsum((kernel*u*u)@w)
            return (fsum(kernel@w), second) if not cut2 else second

        return np.array([*integral(0.), *(integral(q) for q in self.cuts)])


def _thermal(plasma, D, vacuum, h, mh, order):
    cut = _Moment(2*order)
    x, w = roots_legendre(order)

    def source(T, restored):
        _, entropy, rho, jac, shift, frac = plasma.state(T, restored)
        H = sqrt((rho+vacuum)/(3*D))
        poles = np.sqrt(plasma.scalars**2+shift)
        assert max(poles) < 2000.
        dd = [m*m*T/pi**2*th.bose_decay(m/T)*th.width(m, sqrt(plasma.v2*frac)*h*r)
              for m, r in zip(poles[:4], plasma.proj, strict=True)]
        cut.cuts = [(q/T)**2 for q in (2000., th.CUTOFF)]
        raw, weighted, two, ten = cut(poles/T, plasma.proj, frac*plasma.radial2/T**2,
                                      (2*th.MX/T)**2, restored)
        base = 3*h*h*T**4/(64*pi)
        scaled = base*(T/mh)**4
        return th.EXPANSION*jac/(entropy*H)*np.array([
            fsum(dd*(poles[:4]/mh)**4), scaled*weighted, scaled*two, scaled*ten,
            fsum(dd)+base*raw])

    result = {}
    lo = 2.
    total = np.zeros(5)
    for hi in (20., 120., plasma.tc, th.TR, 300.):
        assert hi > lo
        interval = log(hi/lo)/2
        total += interval*(w@np.array([source(lo*exp((1+t)*interval), lo >= plasma.tc)
                                       for t in x]))
        lo = hi
        if hi in (120., th.TR, 300.):
            dec, hh, two, ten, control = total
            assert 0 < ten < two < hh
            result[int(hi)] = dict(decays_c1=dec, scatter_c1=hh, one_real_control=control,
                                   c_10TeV=sqrt(th.TARGET/(dec+hh-ten)),
                                   c_2TeV=sqrt(th.TARGET/(dec+hh-two)),
                                   fraction_above_2TeV=two/(dec+hh),
                                   fraction_above_10TeV=ten/(dec+hh))
    return result


def check_isospectral():
    _static()
    # At zero outgoing mass integrate the s² weight directly over the angle.
    z = 1.3
    def moment(power):
        def integrand(p):
            e = sqrt(p*p+z*z)
            return p*p*e**power/(exp(e)-1)
        return quad(integrand, 0., 60.)[0]/(2*pi*pi)
    a, b, d = map(moment, (-1, 0, 1))
    direct = 4*(z**4*a*a + 2*z*z*b*b + d*d + (d-z*z*a)**2/3)
    test = _Moment(56)
    test.cuts = []
    assert isclose(test.pair(0, 0, [z], [1.], 0., 0.)[1], direct, rel_tol=1e-8)
    g = baseline("P303")["transfer"]
    selected = baseline("P306")
    assert selected["upstream"]["P303"] == g
    h = exp(-B_CHI*g["L_chi"]/2)
    assert isclose(h, selected["upstream"]["P303_partners"]["h_b"], rel_tol=1e-12)
    higgs = baseline("P305")["transfer"] | selected["upstream"]["P305"]
    tower = th.first.strip(higgs["v_GeV"], selected["W3"]["m_ref_GeV"])[0]
    plasma = th.Plasma(higgs, tower, 1.)
    args = plasma, g["D_GeV2"], g["V_swap_GeV4"], h, higgs["masses_GeV"][0]
    coarse, full = (_thermal(*args, n) for n in (16, 28))
    nominal = full[int(th.TR)]
    ref = selected["paired"]["thermal"]
    assert isclose(plasma.tc, ref["Tc_GeV"], rel_tol=1e-11)
    assert isclose(nominal["one_real_control"], ref["one_real_triplet"], rel_tol=1e-6)
    for T, record in full.items():
        for key in record:
            assert isclose(coarse[T][key], record[key], rel_tol=2e-5, abs_tol=1e-25), (T, key)
    assert full[300]["c_10TeV"] < nominal["c_10TeV"] < full[120]["c_10TeV"]
    assert full[300]["fraction_above_10TeV"] < 1.e-5
    return {"TR_GeV": full}


if __name__ == "__main__":
    print(json.dumps(check_isospectral(), indent=2, allow_nan=False))
