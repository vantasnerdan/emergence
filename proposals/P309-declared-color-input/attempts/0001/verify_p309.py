"""P309: consequences of a declared SU(3) colour sector. Exact algebra, plus one two-loop running check."""
import os
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
from math import log, pi, sqrt
from pathlib import Path
import json

import numpy as np
import sympy as sp

# Inputs. PDG 2025 QCD review eq. 9.25. Masses in GeV: M_Z as in scripts/frontier_inputs.py, m_c as in P305/0002.
ALPHA_S, ALPHA_ERR, MZ, MB, MC, MTAU = 0.1180, 0.0009, 91.1876, 4.18, 1.273, 1.77693
GENERATIONS = 3                                   # P283, from a chosen flux
N = sp.symbols("N", positive=True)
HALF = sp.Rational(1, 2)


def anomalies(n, yq, yu, yd, yl=-HALF, ye=sp.Integer(1), ynu=sp.Integer(0)):
    """One generation, all fields left-handed: Q, u^c, d^c, L, e^c, nu^c."""
    return dict(
        su3_cubed=sp.Integer(2 - 1 - 1),
        su3_su3_y=sp.simplify(2*yq + yu + yd),
        su2_su2_y=sp.simplify(n*yq + yl),
        gravity_y=sp.simplify(n*(2*yq + yu + yd) + 2*yl + ye + ynu),
        y_cubed=sp.simplify(n*(2*yq**3 + yu**3 + yd**3) + 2*yl**3 + ye**3 + ynu**3))


def charges():
    yq, yu, yd = sp.symbols("yq yu yd")
    eqs = list(anomalies(N, yq, yu, yd).values())[1:]
    found = sp.solve(eqs, [yq, yu, yd], dict=True)
    expect = {yq: 1/(2*N), yu: -(N+1)/(2*N), yd: (N-1)/(2*N)}
    swap = {yq: expect[yq], yu: expect[yd], yd: expect[yu]}
    same = lambda a, b: all(sp.simplify(a[k]-b[k]) == 0 for k in b)
    assert len(found) == 2 and any(same(s, expect) for s in found) and any(same(s, swap) for s in found)
    general = anomalies(N, *expect.values())
    assert all(v == 0 for v in general.values())          # every N passes: these conditions do not select three
    at3 = [e.subs(N, 3) for e in expect.values()]
    qu, qd = at3[0]+HALF, at3[0]-HALF
    assert (qu, qd) == (sp.Rational(2, 3), -sp.Rational(1, 3)) and at3[1] == -qu and at3[2] == -qd
    # Controls: the three-colour charges with two colours, and quarks without leptons.
    two = anomalies(2, *at3)
    alone = anomalies(3, *at3, yl=sp.Integer(0), ye=sp.Integer(0))
    assert two["su2_su2_y"] != 0 and two["y_cubed"] != 0 and alone["su2_su2_y"] != 0 and alone["y_cubed"] != 0
    # The SU(2) global anomaly counts all left-handed doublets, so parity depends on the number of generations.
    witten = {g: [n for n in range(2, 10) if g*(n+1) % 2 == 0] for g in (2, GENERATIONS)}
    assert witten[3] == [3, 5, 7, 9] and witten[2] == list(range(2, 10))
    # A state of triality t has charge -t/3 modulo one, for quarks and antiquarks in any number.
    for nu in range(5):
        for nd in range(5):
            for abar in range(5):
                t, q = nu+nd-abar, nu*qu+nd*qd-abar*qu
                assert sp.Rational(q+sp.Rational(t, 3)).q == 1
    return dict(quark=[str(qu), str(qd)], solutions=2, general_N_residuals=[str(v) for v in general.values()],
                control_two_colours=[str(v) for v in two.values()], control_no_leptons=[str(v) for v in alone.values()],
                colors_allowed_by_global_anomaly={f"{g} generations": v for g, v in witten.items()})


def generators(n):
    out = []
    for i in range(n):
        for j in range(i):
            a = np.zeros((n, n), complex); a[i, j] = a[j, i] = .5; out.append(a)
            b = np.zeros((n, n), complex); b[i, j] = .5j; b[j, i] = -.5j; out.append(b)
    for k in range(1, n):
        d = np.diag([1.]*k+[-float(k)]+[0.]*(n-k-1)).astype(complex); out.append(d/sqrt(2*k*(k+1)))
    return out


def singlets(n, kinds):
    """Number of colour singlets in a product of fundamentals (+1) and antifundamentals (-1)."""
    dim = n**len(kinds); casimir = np.zeros((dim, dim), complex)
    for t in generators(n):
        total = np.zeros((dim, dim), complex)
        for slot, kind in enumerate(kinds):
            m = np.eye(1)
            for other in range(len(kinds)):
                m = np.kron(m, (t if kind > 0 else -t.conj()) if other == slot else np.eye(n))
            total += m
        casimir += total@total
    return int((np.linalg.eigvalsh(casimir) < 1e-9).sum())


def binding():
    out = {f"SU({n}) {name}": singlets(n, k) for n in (2, 3) for name, k in
           (("q", [1]), ("qq", [1, 1]), ("q qbar", [1, -1]), ("qqq", [1, 1, 1]))}
    assert [out[f"SU(3) {k}"] for k in ("q", "qq", "q qbar", "qqq")] == [0, 0, 1, 1]
    assert out["SU(2) qq"] == 1 and out["SU(2) qqq"] == 0      # control: two colours would bind quark pairs
    return out


def beta(nf):
    return 11-2*nf/3, 102-38*nf/3


def run(alpha, start, stop, nf, steps=2000):
    b0, b1 = beta(nf); h = 2*log(stop/start)/steps
    f = lambda a: -a*a*(b0/(4*pi)+b1*a/(16*pi**2))
    for _ in range(steps):
        k1 = f(alpha); k2 = f(alpha+h*k1/2); k3 = f(alpha+h*k2/2); k4 = f(alpha+h*k3)
        alpha += h*(k1+2*k2+2*k3+k4)/6
    return alpha


def coupling():
    def at_tau(a, steps=2000):
        return run(run(a, MZ, MB, 5, steps), MB, MTAU, 4, steps)
    mid = at_tau(ALPHA_S); assert abs(mid-at_tau(ALPHA_S, 4000)) < 1e-10
    lo, hi = at_tau(ALPHA_S-ALPHA_ERR), at_tau(ALPHA_S+ALPHA_ERR)
    assert beta(16)[0] > 0 > beta(17)[0] and beta(6)[0] == 7
    assert run(.1, 1000., 100., 6) > .1 and run(.1, 1000., 100., 17) < .1       # control: 17 flavours reverse the running
    three = run(run(mid, MTAU, MC, 4), MC, MTAU, 3)               # continuous matching at m_c, then back up
    return dict(b0_six_flavours=7, largest_nf_asymptotically_free=16, alpha_tau_4_flavours=mid,
                alpha_tau_4_flavours_range=[lo, hi], alpha_tau_3_flavours=three)


def scale():
    """Bound on a color excitation from one exchange, and the quark profile for which that exchange vanishes."""
    q, eps = 1.0, .01
    need = q*sqrt(1/eps-1)                       # r q^2/(q^2+m^2) = eps for coupling ratio squared r = 1
    # P259 wall in units of w: -(Z x')' = m^2 Z x with Z = sech^4, on a box with free ends.
    n, box = 1600, 8.0
    h = 2*box/n; y = -box+h*(np.arange(n)+.5); z = np.cosh(y)**-4; mid = np.cosh(y[:-1]+h/2)**-4/h**2
    k = np.diag(np.r_[mid, 0]+np.r_[0, mid])-np.diag(mid, 1)-np.diag(mid, -1)
    root = np.sqrt(z); m2, v = np.linalg.eigh(k/np.outer(root, root))
    chi = v/root[:, None]/sqrt(h); chi *= np.sign(chi[-1])         # normalized with weight Z
    def ratios(density):
        g = h*(density/(h*density.sum()))@chi; return (g[1:7]/g[0])**2
    matched, narrow = ratios(z), ratios(np.cosh(y)**-12)
    assert abs(m2[0]) < 1e-6 and abs(m2[1]-3) < 1e-3              # massless gluon, then sqrt(3)/w
    assert matched.max() < 1e-12 and narrow[1:].max() > 1e-2      # matched profile decouples, a narrower one does not
    assert need > 9.9
    return dict(equal_coupling_first_excitation_GeV=need, coupling_ratio_squared_allowed_at_770_MeV=eps*(1+.77**2),
                matched_profile_decouples=True, narrow_profile_largest_ratio_squared=float(narrow.max()))


if __name__ == "__main__":
    results = dict(inputs=dict(colours=3, alpha_s_MZ=ALPHA_S, alpha_s_error=ALPHA_ERR, theta_bar_bound=1e-10, generations=GENERATIONS,
                               MZ_GeV=MZ, mb_GeV=MB, mc_GeV=MC, mtau_GeV=MTAU, tolerance_at_1GeV=.01),
                   charges=charges(), binding=binding(), coupling=coupling(), scale=scale())
    text = json.dumps(results, indent=2, allow_nan=False)
    Path(__file__).with_name("results.json").write_text(text+"\n"); print(text)
