"""P307 W3 consumer and external SU(6) comparator (Fleet 1871–79).
Harmonic spectator response adapted from Marvin's 1877 spectator_b1.py.
"""
import os
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
from math import expm1, fsum, pi, sqrt, isclose
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import roots_legendre

from frontier_inputs import baseline, DELTA_M_MEV

w = baseline("P306")
W,h = w['W3'],w['upstream']['P305']
alpha = 1/137.035999084
pion,rho = (2*139.57039+134.9768)/3,(2*775.11+775.26)/3
ml = (3*rho+pion)/8
ms = (3*(891.88+895.56)/2+(493.677+497.611)/2)/4-ml
sig = (1189.37+1192.642+1197.449)/3
lam = 1115.683
als = ((1382.83+1383.8+1387.2)/3-sig)/6
allight = (sig-lam)/4+als
M = lam-(ms-ml)
A = (3*.718+.340)/2
me = W['charged_GeV'][0]*1e3
vud = h["ckm_abs"][0][0]
weights = W["electron_neutrino_weights"]


def phase(delta, m, gaussian):
    span = delta-me-m
    if span <= 0:
        return 0.
    def density(E):
        c = 2*pi*alpha*E
        p = sqrt(max(0., (E-me)*(E+me)))
        return E*c/(-expm1(-c/p) if p else 1.)*(delta-E)*sqrt(max(0., (delta-E)**2-m*m))
    if gaussian:
        x, wgt = roots_legendre(256)
        # Integrate in neutrino kinetic energy = span*sin²(t), smoothing both endpoints.
        return span*pi/4*fsum(u*np.sin(2*t)*density(delta-m-span*np.sin(t)**2)
                              for u,t in zip(wgt,(1+x)*pi/4))
    return quad(density, me, delta-m, epsabs=1e-15, epsrel=1e-11)[0]


def decay(delta, ratio, gv=1.):
    assert 0 < gv <= 1
    def inverse(gaussian):
        J = fsum(a*phase(delta,b*1e-6,gaussian)
                 for a,b in zip(weights,h["neutrino_eV"],strict=True))
        return (W["G_max_GeV_m2"]*1e-6*vud)**2*(1+3*ratio**2)*J/(2*pi**3*6.582119569e-22)
    unit = inverse(False)
    assert isclose(unit,inverse(True),rel_tol=2e-8,abs_tol=1e-17)
    rate = unit*gv**2
    assert (rate == unit if gv == 1 else rate < unit or unit == 0)
    return dict(delta_np=delta, gA_over_gV=ratio, gV=gv, rate_s_inv=rate,
                A_beta=2*ratio*(1-ratio)/(1+3*ratio**2),
                capture_Q_MeV=me-13.6e-6-delta, tau_s=1/rate if rate else None)


# Harmonic intrinsic orbitals: unit K per pair. Mass-scaled CM null drops out of all edges.
edge = np.array([[1,-1,0],[1,0,-1],[0,1,-1.]])
def lengths(mass):
    E = edge/np.sqrt(mass)
    d,U = np.linalg.eigh(E.T@E)
    return np.sqrt(np.sum((E@U[:,1:])**2/(2*np.sqrt(d[1:])),axis=1))

ref = lengths([ml,ml,ms])
iso2 = 1189.37+1197.449-2*1192.642
spins = np.array([1.,-2.,-2.])

def probe(magnetic):
    # Sigma isotensor isolates the like-light pair; use the diffuse solution.
    def like(x):
        return alpha*sqrt(2/pi)*x*(1-magnetic*x*x/(6*ml*ml))-iso2
    width = brentq(like,1.,sqrt(2)*ml)
    def parts(pair,single,dm):
        # Pair has identical flavors in all six octet states.
        tags = [pair,pair,single]
        mass = np.array([{'u':ml-dm/2,'d':ml+dm/2,'s':ms}[i] for i in tags])
        charge = np.array([2/3 if i=='u' else -1/3 for i in tags])
        l = lengths(mass)
        a,b = np.triu_indices(3,1)
        x = width*ref[0]/l
        em = alpha*sqrt(2/pi)*np.sum(charge[a]*charge[b]*x*(1-magnetic*x*x*spins/(6*mass[a]*mass[b])))
        # Only isovector change of the matched hyperfine strengths. No second binding term.
        mass0 = np.array([ms if i=='s' else ml for i in tags])
        ratios = (lengths(mass0)/l)**3*mass0[a]*mass0[b]/(mass[a]*mass[b])
        hf = sum(spins*(ratios-1)*np.where((mass0[a]==ml)&(mass0[b]==ml),allight,als))
        return np.array([sum(mass-mass0),hf,em])
    def response(dm):
        return np.array([parts(n[0],n[1],dm)-parts(p[0],p[1],dm)
                         for n,p in [('du','ud'),('ds','us'),('sd','su')]])
    # First order only in alpha and delta, keeping all spectator derivatives.
    E = response(0.)[:,2]
    B = (response(.001)-response(-.001))[:,:2].sum(axis=1)/.002
    obs = np.array([1197.449-1189.37,6.85])
    err = np.array([np.hypot(.07,.029),.21])
    delta = np.sum(B[1:]*(obs-E[1:])/err**2)/np.sum((B[1:]/err)**2)
    pred = E+B*delta
    violation = pred[0]-pred[1]+pred[2]
    return dict(magnetic=magnetic, width=width, slopes=B.tolist(), EM=E.tolist(),
                constituent_delta=delta, predicted=pred.tolist(), CG_remainder=violation,
                direct=decay(pred[0], A), hyperon_corrected=decay(obs[0]-obs[1]+violation,A))


def evaluate():
    check = decay(1.29333236,1.275)
    rounded = decay(1.293,1.275)
    sm = 4903.1/(vud**2*(1+3*1.275**2))
    assert abs(check["tau_s"]-899.662)<.001 and abs(rounded["tau_s"]-901.171)<.001
    assert abs(sm-878.8)<.1 and abs(fsum(weights)-.999964244)<1e-9
    assert decay(me,1)["rate_s_inv"] == 0
    assert isclose(decay(1.293,1.275,.9)["rate_s_inv"],.81*rounded["rate_s_inv"])
    c8, c10 = 1197.449-1189.37-6.85, 1.17
    cg = decay(c8,A)
    assert abs(M-937.36180)<1e-4 and abs(cg["tau_s"]-1307.52)<.02
    controls = [probe(b) for b in (False,True)]
    assert all(.0048 < p["CG_remainder"] < .0051 for p in controls)
    gs = (1.275*9/5-1)/2
    return dict(physical_endpoint=check, rounded=rounded, SM_on_shell_s=sm, Vud=vud,
                sum_weights=fsum(weights), one_body_gS=gs, required_EM=1.29333236-DELTA_M_MEV*gs,
                hyperon=dict(mass=M, gA_sigma=.024, splitting_sigma=.223, weak=cg,
                             C10=c10, C10_sigma=.91, delta_h=(c10-c8)/6,
                             zero_delta_v=(c8+2*c10)/3, spectator=controls))
