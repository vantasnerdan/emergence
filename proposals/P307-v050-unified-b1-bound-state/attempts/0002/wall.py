"""Projected Gaussian quarks with a coherent linear-sigma wall and one pion."""
import os
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
import sys
from pathlib import Path
from math import pi, sqrt, comb
import numpy as np
import cupy as cp
from scipy.special import roots_legendre, spherical_jn
from scipy.optimize import brentq

sys.path.insert(0, str(Path(__file__).resolve().parents[4]/"scripts"))
from frontier_inputs import baseline
import spin

SP = {k:np.array(v) for k,v in spin.evaluate().items() if isinstance(v,list)}
HC = 197.3269804
FP = baseline("P298","0001")["meson_tower_and_ksrf"]["p282_background"]["f_pi_MeV"]
MU, MD = baseline("P305")["transfer"]["ud_MSbar_2GeV_MeV"]
MQ, DM = (MD+MU)/2, MD-MU
TUBE = baseline("P286","0001")["ano_dual_superconductor"]["p282_physical_match"]
AS = TUBE["alpha_s_dirac_dual"]
MPI = 138.
CENTROID = (3*(2*775.11+775.26)/3+(2*139.57039+134.9768)/3)/8
ALPHA = 1/137.035999084
OMEGA = baseline("P298")["g_omega"]**2/(36*pi)
MV = 1000*TUBE["m_V_anchor_GeV"]


def grid(n,x):
    z,w = roots_legendre(n)
    return (z+1)*x/2,w*x/2


def poly(power,r,D,xp):
    # Integral of the power of the mean of two unit Gaussians, in R³.
    return (2*pi/power)**1.5*sum(comb(power,i)*xp.exp(
        -i*(power-i)/(2*power)*(D/r)**2) for i in range(power+1))/2**power


def pair(t,D,xp=np):
    # Fourier q integral including the transverse Breit projector.
    # Return C0, isotropic and longitudinal spin coefficients in units 1/L.
    w = sqrt(2/pi)*xp.exp(-D**2/2)/(1+1.5*t*t)**2
    a = 1+t*t*(1.25-D**2/4)
    return (w*(a*a+t**4/8+2*t*t*D**2/3),
            -w*(2*t*t/3+t**4*D**2/12),w*t**4*D**2/12)


def vector_pair(t,D,I):
    # Static Yukawa current-current kernel in the metric (+---).
    a,b,c = I
    p = 1+t*t*(1.5-D**2/4)
    return (a*(p*p+t*t*D**2)-.5*b*p*t*t+c*t**4/16,
            -b*(2*t*t/3+t**4*D**2/12),b*t**4*D**2/12)


def wave(t,D,xp=np):
    return xp.exp(-D**2/4)/(1+1.5*t*t)


def overlap(t,D,xp=np):
    return wave(t,D,xp)*(1+t*t*(1.5-D**2/4))


class Wall:
    def __init__(self, gap=CENTROID-MQ, color=AS, cloud=1., nd=72, nk=48,
                 nw=80, xp=cp, stop=6.5, local=False, vector=False):
        self.gap, self.color, self.cloud = gap, color, cloud
        self.ms = sqrt(4*gap**2+MPI**2)
        self.local = local
        self.vector = vector
        self.xp = xp
        self.D,w = grid(nd,10)
        self.dmu = w*self.D**2
        self.k,self.wk = grid(nk,stop)
        self.kmu = self.wk*self.k**2/(2*pi*pi)
        y,u = grid(nw,9)
        self.y = xp.asarray(y)
        self.w = xp.asarray(4*pi*y*y*u*np.exp(-y*y))
        self.proca = xp.asarray(2/pi*u*np.exp(-y*y/2)*y*y)
        v = np.outer(np.r_[0.,self.k],self.D)
        self.j = spherical_jn(0,v)
        self.j2 = spherical_jn(2,v)
        self.jh = spherical_jn(0,v[1:]/2)
        self.transforms = xp.asarray(np.vstack((self.j,self.j2,self.jh))*self.dmu)

    def kernels(self, X):
        # X is a batch of [width in fm, lower slope, radius in fm, depth/v].
        xp = self.xp
        L,t,R,a = xp.asarray(X).T[:,:,None]
        L,R = L/HC,R/HC
        D = xp.asarray(self.D)
        r = R/L
        s = D/r
        e = xp.exp(-s*s/4)
        norm = (a*FP)**2 * R**3
        y = self.y
        omega = xp.sqrt((y/R)**2+self.ms**2)
        if self.local:
            exponent = self.ms*pi**1.5*(1-e)
        else:
            exponent = xp.sum((omega*self.w)[:,None,:]*
                              (1-xp.sinc(s[:,:,None]*y/pi)),axis=2)
        W = xp.exp(-.5*norm*exponent)
        free = .5*norm*pi**1.5*e*(self.ms**2+(1.5-s*s/4)/R**2)
        lam = (self.ms**2-MPI**2)/(2*FP**2)
        wall = free+lam*FP**4*R**3*(-a**3*poly(3,r,D,xp)+.25*a**4*poly(4,r,D,xp))
        b = 1+.5/r**2
        shape = xp.exp(-s*s/(8*b))/b**1.5
        x = 1.5-D**2/4
        xx = 1.5/b+(D/(4*r**2*b))**2-D**2/4
        f = wave(t,D,xp)
        o = overlap(t,D,xp)
        mass = self.gap+MQ
        h = f*(2*t*x/L+mass*(1-t*t*x) - a*self.gap*shape*(1-t*t*xx))
        c,u,l = pair(t,D,xp)
        # Total N and Delta spin sums -3,+3. At nonzero recoil both
        # intermediate cores have helicity 1/2, hence longitudinal sum -1.
        norm3 = o**3
        base = 3*h*o**2+wall*norm3
        attr = -2*self.color/(3*L)
        c,u,l = attr*c,attr*u,attr*l
        if self.vector:
            I = self.proca/(y*y+(L*MV)**2)
            moments = [xp.sum(I*y**p,axis=1,keepdims=True) for p in (0,2,4)]
            ca,ua,la = vector_pair(t,D,moments)
            fac = OMEGA*f**2/L
            c,u,l = c+ca*fac,u+ua*fac,l+la*fac
        common = base+3*o*c
        coeff = o*(3*u+l)
        vals = xp.stack([norm3,common,coeff,o*l,f*o**2],axis=1)*W[:,None,:]
        moments = vals@self.transforms.T
        other = xp.stack([W,wall,h,o,f,base,free],axis=1)
        if xp is cp:
            return moments.get(),other.get()
        return moments,other

    def solve(self, X, moments, other):
        L,t,R,a = X
        L,R = L/HC,R/HC
        k = self.k
        n = len(k)+1
        nc,h,s,u,v = moments[:,:n]
        N0,N = nc[0],nc[1:]
        assert np.all(nc>0), (X,min(nc))
        H0 = h[0]-s[0]
        # Quadrupole angular average gives (j0+j2)S/3-j2 S_parallel.
        H = np.array([h[1:]-s[1:],h[1:]+s[1:]+2*moments[3,n+1:2*n]])
        omega = np.hypot(MPI,k/L)
        Q = H/N+omega
        core = H0/N0
        v0 = self.cloud*self.gap/FP*t*k*np.exp(-k*k/4)/np.sqrt(2*omega*L**3)
        Vraw = np.sqrt(SP["vertex2"])[:,None]*v0*moments[4,2*n:]
        V = Vraw*np.sqrt(self.kmu/(N0*N))
        if min(Q.flat) <= core and self.cloud==0:
            raise ValueError("embedded core")
        def pole(x):
            return x-core+np.sum(V**2/(Q-x))
        E = brentq(pole, min(core,Q.min())-np.linalg.norm(V)-10,
                   min(core,Q.min()-1e-9),xtol=1.e-11) if self.cloud else core
        z = 1/(1+np.sum((V/(Q-E))**2))
        psi = -sqrt(z)*V/(Q-E)
        F = psi/np.sqrt(N*self.kmu)
        W,wall,hq,O,f,base,free = other
        return dict(E=E,Z=z,N0=N0,N=N,H0=H0,H=H,V=V,Vraw=Vraw,Q=Q,core=core,
                    Ppi=np.sum(psi**2,axis=1),F=F,psi=psi,omega=omega,
                    direct_gap=2*s[0]/N0,anis=moments[3,n+1:2*n],
                    L=L,t=t,R=R,a=a,k=k,wk=self.wk,D=self.D,dmu=self.dmu,W=W,
                    O=O,hq=hq,wall=wall,f=f,free=free,base=base)

    def batch(self,X):
        mom,arr = self.kernels(X)
        return [self.solve(x,y,z) for x,y,z in zip(X,mom,arr,strict=True)]

    def state(self,x):
        return self.batch(np.array([x]))[0]

    def gradient(self,x,h=.00002):
        basis = np.eye(4)*h
        rows = self.batch(np.vstack([x+basis,x-basis]))
        return (np.array([s['E'] for s in rows[:4]])-np.array([s['E'] for s in rows[4:]]))/(2*h)
