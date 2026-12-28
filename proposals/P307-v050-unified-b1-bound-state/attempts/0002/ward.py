"""Axial first moments in the projected, one-pion linear-sigma ansatz."""
import os
os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
from math import pi,sqrt
import numpy as np
from scipy.special import roots_hermite,roots_legendre,spherical_jn
import sources
from wall import MQ,FP,MPI,SP


def quark(q,w):
    # Integrate the derivative of the transition density against -x_j.
    x,wg = roots_hermite(5)
    X = np.array(np.meshgrid(x,x,x)).reshape(3,-1)
    prob = np.einsum('i,j,k->ijk',wg,wg,wg).ravel()/pi**1.5
    d = q['D']
    t = q['t']
    r2 = np.sum(X**2,axis=0)
    base = 6*t*t-2*(1+t*t*(r2[None,:]+d[:,None]**2/4))
    perp = -base@(prob*X[0]**2)
    para = -(base+t*t*d[:,None]**2)@(prob*X[2]**2)
    mu,wt = roots_legendre(88)
    phase = np.cos(q['k'][:,None,None]*d[:,None]*mu)
    ave = phase@(wt/2)
    z2 = phase@(mu**2*wt/2)
    m = w.dmu*q['O']**2*q['W']*q['f']
    # Rotate to k as polar axis.
    a = ave@(m*perp)+(ave-z2)@(m*(para-perp)/2)
    b = ave@(m*perp)+z2@(m*(para-perp))
    amp = q['psi']/np.sqrt(q['N'])
    def insert(mat):
        return np.sum((mat@amp)*amp,axis=0)
    pp = 5/3*q['Z']/q['N0']
    axial = pp*m@((2*perp+para)/3)
    axial += insert(SP['axial'])@a+insert(SP['longitudinal'])@(b-a)
    # P^3 = -2t X.sigma tau^3 in a Gaussian orbital.
    ps = pp*sum(m)+insert(SP['axial'])@(ave@m)
    return axial,2*MQ*q['L']*t*ps


def meson(q,w):
    # Matrix element of pi Laplacian(chi) - chi Laplacian(pi).
    R,L = q['R'],q['L']
    p = q['k']/L
    x,wt = roots_legendre(144)
    r = 6*R*(1+x)
    chi = -q['a']*FP*np.exp(-.5*(r/R)**2)
    shell = 4*pi*r*r*chi*6*R*wt
    lap = ((r/R)**2-3)/R**2
    kr = p[:,None]*r
    source = shell*(lap+p[:,None]**2)
    moment = np.sum(source*r*spherical_jn(1,kr),axis=1)
    monopole = np.sum(source*spherical_jn(0,kr),axis=1)
    assert max(abs(monopole))<1.e-10
    # Each coherent translate contributes half, with different phases.
    S = w.dmu*q['W']*q['O']**3
    phase = np.sinc(q['k'][:,None]*q['D']/pi)
    overlap = .5*(1+phase)@S
    amp = SP['offdiag']@q['F']
    return (4*sqrt(q['Z']/q['N0'])*np.sum(
        w.kmu*amp*moment*overlap/np.sqrt(2*q['omega']*L**3)))


def pion_source(q,w):
    L = q['L']
    wt = w.dmu*q['W']*q['O']**2*q['f']
    g = w.cloud*w.gap/FP
    a0 = sqrt(q['Z']/q['N0'])
    norm = sqrt(2*MPI*L**3)
    slope = (-a0*sqrt(SP['vertex2'][0])*g*q['t']*sum(wt)/
             (norm*q['N0']*(q['core']+MPI-q['E'])))
    # Independent extrapolation of the solved amplitudes at nonzero k.
    k = q['k'][:5]
    fit = np.polynomial.polynomial.polyfit(k*k,q['F'][0,:5]/k,len(k)-1)[0]
    factor = -4*FP*MPI**2*a0*q['N0']*L**4*3*SP['offdiag'][0]/norm
    return slope*factor,fit*factor


def evaluate(w,q):
    current = sources.axial(w,q)
    aq,mq = quark(q,w)
    am = meson(q,w)
    pion,soft = pion_source(q,w)
    assert abs(aq-current['quark'])<1.e-10 and abs(am-current['PQ'])<1.e-10
    assert abs(soft-pion)<1.e-4
    return dict(gA=current['total'],moment=aq+am,quark_moment=aq,meson_moment=am,
                current_defect=aq+am-current['total'],omit_transition_defect=aq-current['total'],
                explicit_quark=mq,explicit_pion=pion,pion_extrapolated=soft,
                pcac=mq+pion,pcac_defect=aq+am-mq-pion)
