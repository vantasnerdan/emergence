"""Interior chiral spectrum. Dimensionless energies x = ER, eta per color."""
import os
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
from functools import lru_cache
from math import pi, sin, cos, sqrt, fsum
import numpy as np
from scipy.special import spherical_jn, erfc, hyp0f1
from scipy.optimize.elementwise import find_root
from scipy.interpolate import RectBivariateSpline

HC = 197.3269804
from frontier_inputs import baseline
MQ = .5*sum(baseline("P305")["transfer"]["ud_MSbar_2GeV_MeV"])


def low(x, m, a):
    z = (m*m-x*x)/4
    return (x-m)*hyp0f1(2.5,z)*np.cos(a)/3 - hyp0f1(1.5,z)*np.sin(a)


def high(x, m, c, s, k, branch):
    p = np.sqrt(x*x-m*m)
    u = spherical_jn(k,p)
    v = (k+.5)*u-p*spherical_jn(k+1,p)
    d = x+m
    b = d + np.copysign(np.hypot(s*d+.5*c,c*np.sqrt(k*(k+1))),d)
    return np.where(branch,c*v+b*u,b*v+(c*(d*d-(k+.5)**2)-s*d)*u)


def brackets(x,f):
    i = np.nonzero(np.signbit(f[1:])!=np.signbit(f[:-1]))[0]
    return x[i],x[i+1]


def roots(fn,a,b,args):
    res = find_root(fn,(a,b),args=args,tolerances={"xatol":2e-13,"xrtol":1e-14})
    assert np.all(res.success)
    return res.x


def levels(m,theta,lim=32,step=.28):
    # Both parities from x -> -x, theta -> -theta in the upper-l=K determinant.
    grid = np.linspace(-lim,lim,2*int(lim/step)+2)
    a = pi/4-theta/2
    lo = []
    for h,angle in [(1,a),(-1,pi/2-a)]:
        r = roots(low,*brackets(grid,low(grid,m,angle)),(m,angle))
        if h==1:
            crossing = r[abs(r).argmin()]
        lo.extend(h*r)
    packs = []
    for k in range(1,int(2*lim)):
        x = np.linspace(.5*k,lim,1+int((lim-.5*k)/step))
        p = np.sqrt(x*x-m*m)
        u = spherical_jn(k,p)
        v = (k+.5)*u-p*spherical_jn(k+1,p)
        for sign in (1,-1):
            d = sign*x+m
            for h in (1,-1):
                c,s = cos(theta),h*sin(theta)
                b = d+sign*np.hypot(s*d+c/2,c*sqrt(k*(k+1)))
                for branch,f in enumerate([b*v+(c*(d*d-(k+.5)**2)-s*d)*u,c*v+b*u]):
                    left,right = brackets(sign*x,f)
                    if len(left):
                        packs.append(np.array(np.broadcast_arrays(left,right,c,s,k,branch,h)))
    left,right,c,s,k,branch,h = np.column_stack(packs)
    hi = h*roots(high,left,right,(m,c,s,k.astype(int),branch))
    return np.r_[lo,hi],np.r_[np.ones(len(lo)),2*k+1],crossing


def traces(spec,scale):
    x,w,_ = spec
    q = abs(x)/scale
    reg = np.abs(x)*erfc(q)-scale/np.sqrt(pi)*np.exp(-q*q)
    return -1.5*fsum(w*reg),fsum(w*np.sign(x)*np.exp(-q*q))


def sample(R,t):
    unit = HC/R
    spectrum = levels(MQ/unit,t)
    ref = levels(MQ/unit,0.)
    return unit*(traces(spectrum,775/unit)[0]-traces(ref,775/unit)[0]), spectrum[2]*unit


def valence(R,t):
    mu=MQ*R/HC
    return float(roots(low,-2.6,2.6,(mu,pi/4-t/2)))*HC/R


@lru_cache(None)
def table():
    # Remove the one cusp before interpolating. Reinsert it at the signed root.
    radii = np.linspace(.3,1.,11)
    angles = np.linspace(0,pi,29)
    rows = []
    for R in radii:
        u = HC/R
        ref = traces(levels(MQ/u,0),775/u)[0]
        def smooth(t):
            spec=levels(MQ/u,t)
            return traces(spec,775/u)[0]-ref+1.5*abs(spec[2])
        rows.append([smooth(t) for t in angles])
    return RectBivariateSpline(radii,angles,rows,kx=5,ky=5)


def energy(R_fm, theta, matched=False):
    r = float(R_fm)
    assert .3-1e-8 <= r <= 1.+1e-8 and -1e-8 <= theta <= pi+1e-8, (r,theta)
    def raw(a):
        return HC/r*float(table().ev(r,a))-1.5*abs(valence(r,a))
    value = raw(theta)
    if matched:
        ep = raw(pi)
        step = .025
        b = (16*raw(pi-step/2)-raw(pi-step)-15*ep)/(3*step**2)
        value -= ep + b*sin(theta)**2
    return value


def tail_bound(cut, scale):
    # Absolute normalized residual in a sign-weighted heat sum.
    assert cut/scale >= 6
    return 64*(1+cut)*(2*cut+3)**2*np.exp(-(cut/scale)**2)


def charge(R,t,cut=164,step=.28,zero=False):
    u = HC/R
    spec = levels(MQ/u,t,cut,step)
    z = np.arange(8.,24.)
    sign = np.sign(spec[2])
    if zero:
        assert abs(spec[2]) < 2e-12
    # Remove the flowing state, then include its physical occupation minus 1/2.
    eta = np.array([traces(spec,j)[1]-sign*np.exp(-(spec[2]/j)**2) for j in z])
    intercepts = [np.polynomial.polynomial.polyfit(1/z,eta,d)[0] for d in (4,5,6)]
    sea = -.5*(intercepts[1]+(0 if zero else sign))
    occ = .5 if zero else float(sign>0)
    out = (t-.5*sin(2*t))/pi
    assert abs(out+sea+occ-1)<1e-4
    assert max(intercepts)-min(intercepts)<1.e-4
    return dict(R_fm=R,theta=t,valence_MeV=spec[2]*u,exterior=out,
                occupation=occ,sea=sea,net=out+sea+occ,eta_regular=intercepts)


def evaluate():
    r=.6
    mu=MQ*r/HC
    crossing = pi/2+2*np.arctan(1/np.tanh(mu)-1/mu)
    for t,expect in [(0.,2.04278694),(pi/2,0.)]:
        assert abs(roots(low,-2.6,2.6,(0.,pi/4-t/2))-expect)<1.e-8
    assert abs(valence(r,crossing))<1.e-9 and abs(valence(r,pi/2)-MQ)<1.e-10
    rows = [charge(R,t,zero=(t==crossing)) for R,t in
            [(.4,.6),(.6,1.2),(.6,pi/2),(.6,crossing),(.6,1.6),(.8,2.),(.8,2.8)]]
    test = charge(.6,1.2,176,.15)
    assert abs(test["net"]-rows[1]["net"]) < 1e-7
    errors=[]
    for R,t in [(.3,.6),(.42,1.4),(.6,crossing),(.775,2.13),(.97,1.11)]:
        direct,_=sample(R,t)
        u = HC/R
        full=u*(traces(levels(MQ/u,t,40,.15),775/u)[0]-traces(levels(MQ/u,0.,40,.15),775/u)[0])
        errors.append([abs(direct-full),abs(energy(R,t)-direct)])
    assert np.max(errors,axis=0)[0] < 1.e-6 and np.max(errors,axis=0)[1] < .05
    def occupied(t):
        return energy(r,t)+3*max(valence(r,t),0.)
    d = 1e-5
    cusp = abs(occupied(crossing+d)+occupied(crossing-d)-2*occupied(crossing))/d
    assert cusp < .2
    return dict(crossing_rad=crossing,magic_MeV=valence(r,pi/2),charges=rows,
                wrong_fixed_occupation_net_after=rows[4]["net"]+1,
                eta_heat_tail_bound=tail_bound(164,23),energy_heat_tail_bound_MeV=3*775*tail_bound(32,775/HC)/sqrt(pi),
                max_grid_and_table_error_MeV=np.max(errors,axis=0).tolist(),
                slope_jump_test=cusp,MIT_subtracted_magic_MeV=energy(r,pi/2),
                defect_matched_magic_MeV=energy(r,pi/2,True))
