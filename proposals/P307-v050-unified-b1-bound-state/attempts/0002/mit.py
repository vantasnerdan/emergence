"""MIT benchmark and projected impulse observables. Natural units except fm and MeV."""
import os
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
from functools import lru_cache
from math import fsum, hypot, sqrt
from pathlib import Path
import sys

import numpy as np
from scipy.special import spherical_jn, roots_legendre
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT/"scripts"))
from frontier_inputs import baseline


def params(R=.9):
    u,d = baseline("P305")["transfer"]["ud_MSbar_2GeV_MeV"]
    v = baseline("P286","0001")["ano_dual_superconductor"]["p282_physical_match"]
    mbar = (u+d)/2
    hc = 197.3269804
    return dict(R=R,hc=hc,mu=mbar*R/hc,mu_u=u*R/hc,mu_d=d*R/hc,
                alpha=1/137.035999084,alpha_s=v["alpha_s_dirac_dual"],
                delta=d-u,mbar=mbar)


@lru_cache(None)
def grid(n):
    x,w = roots_legendre(n)
    return (x+1)/2,w/2


@lru_cache(None)
def orbital(mu):
    def bc(k):
        return (hypot(k,mu)+mu)*spherical_jn(0,k)-k*spherical_jn(1,k)
    k = brentq(bc,1.,3.14,xtol=1e-15)
    omega = hypot(k,mu)
    r,w = grid(40)
    g,f = spherical_jn(0,k*r),k*spherical_jn(1,k*r)/(omega+mu)
    return k,omega,fsum(w*r*r*(g*g+f*f))


def fields(mu,r):
    k,omega,_ = orbital(mu)
    return spherical_jn(0,k*r),k*spherical_jn(1,k*r)/(omega+mu)


def overlap(mu,d,n=20):
    # Cylindrical coordinates about the midpoint. Half lens, u=r_perp^2.
    d = np.asarray(d)[:,None,None]
    t,w = grid(n)
    z = (1-d/2)*t[:,None]
    top = 1-(z+d/2)**2
    u = top*t
    r,s = np.sqrt(u+(z+d/2)**2),np.sqrt(u+(z-d/2)**2)
    G,F = fields(mu,r)
    g,f = fields(mu,s)
    weight = (1-d/2)*top*(w[:,None]*w)/(2*orbital(mu)[2])
    return np.sum(weight*g*G,axis=(1,2)),np.sum(weight*f*F*(u+z*z-d*d/4)/(r*s),axis=(1,2))


def lens(mu,n=20):
    t,w = grid(n)
    d = np.r_[t,1+t]
    return d,d*d*np.tile(w,2),*overlap(mu,d,n)


def split_overlap(mu,d,n):
    # Independent two-centre coordinates. Split where either radial endpoint kinks.
    x,w = grid(n)
    def piece(q):
        edges = sorted(set([max(0.,q-1),1.]+([q,1-q] if q<1 else [])))
        a,b = [],[]
        for lo,hi in zip(edges,edges[1:]):
            r = lo+(hi-lo)*x[:,None]
            bot = abs(r-q)
            span = np.minimum(r+q,1)-bot
            s = bot+span*x
            G,F = fields(mu,r)
            g,f = fields(mu,s)
            wt = w[:,None]*w*(hi-lo)*span/(2*q*orbital(mu)[2])
            a.append(fsum((wt*r*s*g*G).ravel()))
            b.append(fsum((wt*(r*r+s*s-q*q)*f*F/2).ravel()))
        return fsum(a),fsum(b)
    return np.asarray([piece(q) for q in d]).T


def fh(mu):
    _,o,_ = orbital(mu)
    return (o/2+mu*(o-1))/(o*(o-1)+mu/2)


def differentiated_overlap(mu,d,n):
    t,w = grid(n)
    k,o,N = orbital(mu)
    op = fh(mu)
    kp = (o*op-mu)/k
    def deriv(r):
        g,f = fields(mu,r)
        gp = -kp*r*spherical_jn(1,k*r)
        fp = (kp/k-(op+1)/(o+mu))*f+kp*r*k*spherical_jn(1,k*r,derivative=True)/(o+mu)
        return g,f,gp,fp
    g,f,gp,fp = deriv(t)
    dn = 2*fsum(w*t*t*(g*gp+f*fp))
    q = d[:,None,None]
    z = (1-q/2)*t[:,None]
    top = 1-(z+q/2)**2
    u = top*t
    r,s = np.sqrt(u+(z+q/2)**2),np.sqrt(u+(z-q/2)**2)
    G,F,Gp,Fp = deriv(r)
    g,f,gp,fp = deriv(s)
    weight = (1-q/2)*top*(w[:,None]*w)/(2*N)
    c = (u+z*z-q*q/4)/(r*s)
    return np.sum(weight*(Gp*g+G*gp+c*(Fp*f+F*fp)-(G*g+c*F*f)*dn/N),axis=(1,2))


def ratios(w,a,b):
    O = a+b
    D = fsum(w*O**3)
    return np.array([D,fsum(w*O**2*(a-b))/D,(5/3)*fsum(w*O**2*(a-b/3))/D,
                     fsum(w*O**2*(a+b))/D])


def fd(f,mu,h=.0005):
    return (f(mu-2*h)-8*f(mu-h)+8*f(mu+h)-f(mu+2*h))/(12*h)


def projected(mu):
    d,w,a,b = lens(mu)
    O = a+b
    base = ratios(w,a,b)
    d2,w2,a2,b2 = lens(mu,36)
    ar,br = split_overlap(mu,d2,36)
    err = max(max(abs(ar-a2)),max(abs(br-b2)),max(abs(base-ratios(w2,ar,br))))
    D,S,A,V = base
    assert err < 1e-13 and abs(V-1)<1e-14
    assert abs(A-5*(1+2*S)/9)<1e-13
    Op = differentiated_overlap(mu,d,20)
    Op_fd = fd(lambda m:sum(overlap(m,d)),mu,h=.0025)
    der_err = max(abs(Op_fd-Op))
    assert der_err < 1e-10
    Dp = 3*fsum(w*O**2*Op)
    # Deliberate eigenvalue-times-overlap ansatz H=omega*O^3.
    # The norm derivative cancels, giving the unprojected scalar instead of S_PY.
    o = orbital(mu)[1]
    frozen_norm = fh(mu)+o*Dp/D
    quotient = frozen_norm-o*Dp/D
    assert abs(quotient-S)>.1 and abs(frozen_norm-quotient)>.01
    return dict(D=D,gS=S,gA=A,gV=1.,vector_error=abs(V-1),lens_error=err,dD_dmu=Dp,
                max_abs_dO_dmu=max(abs(Op)),derivative_error=der_err,
                diagonal_energy_slope=quotient,frozen_norm_slope=frozen_norm)


def pair(mu,n=36):
    r,w = grid(n)
    s = r[:,None]*r
    N = orbital(mu)[2]
    def currents(t):
        g,f = fields(mu,t)
        return t*t*(g*g+f*f)/N,2*t*t*g*f/N
    rho,j = currents(r)
    rho2,j2 = currents(s)
    J = 2*fsum(w*rho*(rho2@w))
    K = 4/9*fsum(w*j/r*((s*j2)@w))
    return np.array([J,K])


def radial(R):
    p = params(R)
    mu = p['mu']
    k,o,N = orbital(mu)
    r,w = grid(36)
    g,f = fields(mu,r)
    S = fsum(w*r*r*(g*g-f*f))/N
    A = 5/3*fsum(w*r*r*(g*g-f*f/3))/N
    slope = fd(lambda m:orbital(m)[1],mu)
    assert abs(S-fh(mu))<1e-13 and abs(slope-S)<1e-10
    assert abs(A-5*(1+2*S)/9)<1e-13
    J,K = pair(mu)
    assert max(abs(pair(mu,20)-pair(mu)))<1e-13
    Jp,Kp = fd(pair,mu)
    oge = -2*p['alpha_s']*(Jp-Kp)/3
    wrong = -2*p['alpha_s']*(Jp+Kp)/3
    assert abs(wrong-oge)>.01
    unit = p['hc']/R
    direct = unit*(orbital(p['mu_d'])[1]-orbital(p['mu_u'])[1])
    dJ,dK = pair(p['mu_d'])-pair(p['mu_u'])
    oge_shift = -2*unit*p['alpha_s']*(dJ-dK)/3
    assert abs(oge_shift/p['delta']-oge)<1e-6
    em = -p['alpha']*unit*(J-K)/3
    delta = direct+em
    B = sum(v*v for v in fields(mu,1.))/N
    x = 138/unit
    L = 2+x*x/(1+x)
    outside = 5*B/(9*L)
    return dict(R_fm=R,k=k,omega=o,N=N,three_E_MeV=3*unit*o,
                gS=S,FH=slope,gA=A,J=J,K=K,dJ_dmu=Jp,dK_dmu=Kp,
                gS_OGE=oge,OGE_shift_MeV=oge_shift,wrong_spin_slope=wrong,
                d_minus_u_MeV=direct,EM_MeV=em,delta_MeV=delta,
                scalar_deficit=(1.29333236-delta)/p['delta'],
                cloud=dict(B=B,L=L,m_pi_MeV=138.,gAout=outside,total=A+outside))


def evaluate():
    p = params()
    massless = projected(0.)
    py = projected(p['mu'])
    scans = [radial(R) for R in (.8,.9,1.)]
    m = scans[1]
    assert abs(fh(0.)-.4794843)<1e-7
    assert abs(massless['gS']-.683530963)<1e-9
    assert abs(py['gS']-.6852216682)<1e-9 and abs(py['gA']-1.316912965)<1e-9
    assert abs(m['delta_MeV']-.629260)<1e-6 and abs(m['gS_OGE']+.02548)<1e-5
    assert abs(m['cloud']['gAout']-.481714)<1e-6
    sig = fsum([1189.37,1192.642,1197.449])/3
    star = fsum([1382.83,1383.8,1387.2])/3
    a = (sig-1115.683)/4+(star-sig)/6
    return dict(inputs=p,unprojected=scans,massless_gS=fh(0.),
                projected_massless=massless,projected=py,
                required_EM_MeV=1.29333236-p['delta']*py['gS'],
                hyperon=dict(Sigma=sig,Sigma_star=star,Lambda=1115.683,
                             a_ll_MeV=a,gap_MeV=6*a))
