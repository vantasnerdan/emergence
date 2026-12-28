"""Scalar-only radial Dirac shooting and projection of an orbital seed."""
import os
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
import sys
from pathlib import Path
from math import atan, cos, exp, fsum, sin, sqrt, pi

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.special import roots_legendre
sys.path.insert(0,str(Path(__file__).resolve().parents[4]/"scripts"))
from frontier_inputs import baseline


HC = 197.3269804
MPI = 138.
FP = baseline("P298","0001")["meson_tower_and_ksrf"]["p282_background"]["f_pi_MeV"]
MQ = fsum(baseline("P305")["transfer"]["ud_MSbar_2GeV_MeV"])/2
G = 1000*sqrt(baseline("P286","0001")["ano_dual_superconductor"]["p282_physical_match"]["sigma_GeV2"])


class Dirac:
    def __init__(self,R,a=1.,outer=10.,tol=2e-11,m=MQ):
        self.R = R
        self.a = a
        self.outer = outer
        self.tol = tol
        self.mu = (G+m)*R/HC
        self.g = a*G*R/HC
        self.x0 = 1.e-6
        self.mid = 1.25

    def mass(self,x):
        return self.mu-self.g*exp(-x*x/2)

    def shoot(self,e,inward=False,dense=False):
        # Epsilon and M measured in hbar c/R, x=r/R.
        if inward:
            start = self.outer
            kappa = sqrt((self.mu-e)*(self.mu+e))
            angle = atan((kappa+1/start)/(e+self.mu))
        else:
            start = self.x0
            angle = (e-self.mass(0))*start/3
        def rhs(x,y):
            m = self.mass(x)
            s,c = sin(2*y[0]),cos(2*y[0])
            return [e-m*c-s/x,-m*s-(1-c)/x]
        sol = solve_ivp(rhs,(start,self.mid),[angle,0.],rtol=self.tol,
                        atol=self.tol*.01,method="DOP853",dense_output=dense)
        assert sol.success
        return sol if dense else sol.y[0,-1]

    def mismatch(self,e):
        return self.shoot(e)-self.shoot(e,True)

    def root(self):
        if self.mismatch(self.mu)<=0:
            return None
        return brentq(self.mismatch,0.,self.mu,xtol=1.e-13)

    def waves(self,e,n):
        # Log-amplitude matching avoids subtraction of a growing solution.
        inner = self.shoot(e,dense=True)
        outer = self.shoot(e,inward=True,dense=True)
        shift = inner.y[1,-1]-outer.y[1,-1]
        g,w = roots_legendre(n)
        kappa = sqrt(self.mu**2-e*e)
        points = [self.x0,self.mid,self.outer]
        points.extend(self.outer+z/kappa for z in (1,4,12,32))
        xs,weights,us,vs = [],[],[],[]
        for i,(lo,hi) in enumerate(zip(points,points[1:])):
            x = lo+(hi-lo)*(g+1)/2
            xs.append(x)
            weights.append(w*(hi-lo)/2*x*x)
            if i < 2:
                th,log_amp = (inner if i==0 else outer).sol(x)
                amp = np.exp(log_amp+(shift if i else 0.))
                us.append(amp*np.cos(th))
                vs.append(amp*np.sin(th))
            else:
                u0 = exp(shift)*cos(outer.y[0,0])
                u = u0*(self.outer/x)*np.exp(-kappa*(x-self.outer))
                us.append(u)
                vs.append(u*(kappa+1/x)/(e+self.mu))
        x,w,u,v = map(np.concatenate,(xs,weights,us,vs))
        norm = sqrt(fsum(w*(u*u+v*v)))
        assert min(u)>0 and min(v)>0
        return x,w,u/norm,v/norm

    def projection(self,e,n=64):
        x,w,u,v = self.waves(e,n)
        def project(width):
            y = x/width
            p = 2*np.exp(-y*y/2)/(pi**.25*width**1.5)
            A,B = fsum(w*p*u),fsum(w*y*p*v)
            t = (2/3)*B/A
            dA,dB = fsum(w*p*u*(y*y-1.5)),fsum(w*y*p*v*(y*y-2.5))
            return A*A+(2/3)*B*B,t,A*dA+(2/3)*B*dB
        width = brentq(lambda h:project(h)[2],.1,8.,xtol=1.e-13)
        overlap,t,_ = project(width)
        assert overlap > max(project(h)[0] for h in np.geomspace(.1,8.,61))
        return [width*self.R,t,self.R,self.a],overlap

    def check(self,e,seed):
        x,w,u,v = self.waves(e,96)
        profile = self.g*np.exp(-x*x/2)
        M = self.mu-profile
        def axial(a,b):
            direct = fsum(w*(a*a-b*b/3))
            divergence = (4/3)*fsum(w*x*M*a*b)
            return dict(current=direct,source=divergence,defect=direct-divergence)
        exact = axial(u,v)
        virial = fsum(w*(u*u-v*v)*(M+x*x*profile))
        scalar = fsum(w*(u*u-v*v))
        dm = .005
        slope = (Dirac(self.R,m=MQ+dm).root()-Dirac(self.R,m=MQ-dm).root())*HC/(2*dm*self.R)
        L,t = seed[0]/self.R,seed[1]
        y = x/L
        a = 2*np.exp(-y*y/2)/(pi**.25*L**1.5*sqrt(1+1.5*t*t))
        b = a*t*y
        fit = axial(a,b)
        assert abs(exact['defect'])<1.e-8 and abs(fit['defect'])>.001
        assert abs(e-virial)<1.e-8 and abs(scalar-slope)<1.e-7
        return dict(radial_axial=exact,gaussian_axial=fit,virial_error=abs(e-virial),
                    scalar=scalar,FH=slope)


def solve(R):
    s = Dirac(R)
    e = s.root()
    assert e is not None and 0 < e < s.mu
    seed,overlap = s.projection(e)
    fine = Dirac(R,outer=12.,tol=1e-12)
    e1 = fine.root()
    other,ov = fine.projection(e1,n=96)
    de = abs(e1-e)*HC/R
    ds = max(abs(np.array(seed)-other))
    assert max(ds,abs(ov-overlap))<1.e-8 and de<1.e-7
    return dict(seed=seed,E_MeV=e*HC/R,binding_MeV=(s.mu-e)*HC/R,
                kappa_inv_fm=sqrt(s.mu**2-e**2)/R,overlap2=overlap,
                missed_norm2=1-overlap,stationary_match=s.mismatch(e),
                threshold_mismatch=s.mismatch(s.mu),refinement_MeV=de,
                seed_change=ds,overlap2_change=abs(ov-overlap),**s.check(e,seed))


def evaluate():
    old = solve(.496733)
    long = solve(HC/MPI)
    unbound = []
    for R,a in ((.496733,0.),(.496733/2,1.)):
        s = Dirac(R,a)
        assert s.root() is None
        unbound.append(dict(R_fm=R,a=a,threshold_mismatch=s.mismatch(s.mu)))
    return dict(m_MeV=MQ,G_MeV=G,f_pi_MeV=FP,g=G/FP,threshold_MeV=MQ+G,
                seed=old['seed'],pion_seed=long['seed'],reference=old,
                pion_scale=long,unbound=unbound)
