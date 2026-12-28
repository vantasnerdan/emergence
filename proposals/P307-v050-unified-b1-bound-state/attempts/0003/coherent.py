"""Hedgehog generator coordinates, projected before varying the energy."""
import os
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
from pathlib import Path
import sys
from math import sqrt, pi, comb
import numpy as np
import cupy as cp
from scipy.special import roots_chebyu
from scipy.linalg import eigh
sys.path.append(str(Path(__file__).resolve().parent.parent/"0002"))
from wall import AS, TUBE, MPI, MQ, DM, FP, HC, MV, OMEGA, grid, pair, vector_pair, wave, overlap

G = sqrt(TUBE["sigma_GeV2"])*1000
MS = np.hypot(2*G, MPI)
LAM = 2*(G/FP)**2


def gaussian(xp, widths, shifts, D):
    """Integrated product, longitudinal mean and covariance in units of L."""
    v = 1/sum(1/r**2 for r in widths)
    mu = -v*sum(s/r**2 for s,r in zip(shifts,widths))
    amp = (2*pi*v)**1.5*xp.exp(-.5*sum(((s+mu)*D/r)**2 for s,r in zip(shifts,widths)))
    return amp, mu*D, v


class Project:
    def __init__(self, nd=30, nw=8, nz=5, nk=72, xp=cp, delta=False, vector=True, gap=G, string=0.):
        self.gap, self.string = gap, string
        self.xp, self.delta, self.vector = xp, delta, vector
        D,wd = grid(nd,9)
        w,ww = roots_chebyu(2*nw)
        z,wz = grid(nz,1)
        self.nodes = D, np.repeat(w[nw:],nz), np.tile(z,nw)
        self.D,self.w,self.z = map(xp.asarray,self.nodes)
        self.D = self.D[:,None]
        self.weights = xp.asarray((D**2*wd)[:,None]*np.repeat(ww[nw:],nz)*4/pi*np.tile(wz,nw))
        self.zz = (1-self.w**2)*self.z**2
        self.T,self.Z = 4*self.w**2-1, 2*self.w**2-1+2*self.zz
        self.char = self.w*(2*self.w**2-1) if delta else self.w
        k,dk = grid(nk,10)
        self.k = xp.asarray(k)
        self.domega = xp.asarray(4*pi*k**2*dk*np.exp(-k*k))
        self.massive = xp.asarray(2/pi*k**2*dk*np.exp(-k*k/2))

    def field(self,L,width,amp,mass,pion):
        xp,k = self.xp,self.k
        r,u = width
        h,g = [2*a for a in amp]
        s = xp.sqrt((r*r+u*u)/2)
        y = k*self.D/s
        freq = xp.sqrt((mass*L)**2+(k/s)**2)
        fac = self.domega*(r*u/s)**3*L**2
        j0 = xp.sinc(y/pi)
        if pion:
            fac = fac*k*k*r*u/s**2
            j2 = xp.where(y<.01,y*y/15*(1-y*y/14),3*(j0-xp.cos(y))/y**2-j0)

        def integrate(f):
            return xp.sum(f,axis=-1,keepdims=True)

        def transform(f):
            if pion:
                return integrate(f*(j0+j2))*self.T/3-integrate(f*j2)*self.Z
            return integrate(f*j0)

        diag = sum((2*a)**2*integrate(self.domega*d**3*L**2*
                   xp.sqrt((mass*L)**2+(k/d)**2)*(k*k if pion else 1))
                   for a,d in zip(amp,width))
        return .25*(2*h*g*transform(fac*freq)-diag), .5*h*g*transform(fac*freq**2/L)

    def potential(self,L,R,A,P,B):
        xp,D = self.xp,self.D
        s = [.5,-.5]
        V = 0.
        for n,factor in ((3,FP),(4,.25)):
            for i in range(n+1):
                ids = [0]*i+[1]*(n-i)
                vol,_,_ = gaussian(xp,[R[j] for j in ids],[s[j] for j in ids],D)
                V = V+factor*comb(n,i)*A[0]**i*A[1]**(n-i)*vol
        pairs = [(i,j,c*B[i]*B[j]/(P[i]*P[j])) for i,j,c in ((0,0,1),(0,1,2),(1,1,1))]
        for i,j,f in pairs:
            t1,z1 = (3,1) if i==j else (self.T,self.Z)
            for ids,h in (([0],FP*A[0]),([1],FP*A[1]),([0,0],.5*A[0]**2),
                          ([1,1],.5*A[1]**2),([0,1],A[0]*A[1])):
                vol,m,v = gaussian(xp,[P[i],P[j]]+[R[l] for l in ids],
                                   [s[i],s[j]]+[s[l] for l in ids],D)
                V = V+vol*f*h*(v*t1+(m+s[i]*D)*(m+s[j]*D)*z1)
            for l,n,g in pairs:
                ids = i,j,l,n
                vol,m,v = gaussian(xp,[P[k] for k in ids],[s[k] for k in ids],D)
                a,b,c,d = [m+s[k]*D for k in ids]
                t2,z2 = (3,1) if l==n else (self.T,self.Z)
                if i==j or l==n:
                    trace = 2*(t2 if i==j else t1)
                    lin = (a+b)*(c+d)*(z2 if i==j else z1)
                else:
                    trace = 3+self.T**2-2*self.T
                    lin = a*c+b*d+(a*d+b*c)*(1+4*self.w**2*(self.Z-1))
                V = V+.25*vol*f*g*((v*t1+a*b*z1)*(v*t2+c*d*z2)+v*lin+v*v*trace)
        return 2*(self.gap/FP)**2*L**3*V

    def kernels(self,X,s=0.,detail=False):
        xp,D,w = self.xp,self.D,self.w
        x = xp.asarray(X)
        L,t = x[:,:2].T[:,:,None,None,None]
        L = L/HC
        r,a,p,b = x[:,2:].reshape(len(X),-1,4).transpose(2,0,1)
        n = r.shape[1]
        i,j = np.triu_indices(n)

        def both(v):
            return [v[:,l,None,None] for l in (i,j)]

        R,A,P,B = both(r/HC),both(-a*FP/2),both(p/HC),both(b*FP/2)
        R,P = [v/L for v in R],[v/L for v in P]
        logs,Es = self.field(L,R,A,np.hypot(2*self.gap,MPI),False)
        logp,Ep = self.field(L,P,B,MPI,True)
        W = xp.exp(logs+logp)
        V = self.potential(L,R,A,P,B)
        X2 = 1.5-D**2/4
        f0,o = wave(t,D,xp),overlap(t,D,xp)
        scalar = f0*(1-t*t*X2)
        h = f0*2*t*X2/L+(MQ+self.gap)*scalar
        for side,offset in enumerate((.5,-.5)):
            for radius,height,pion in ((R[side],A[side],False),(P[side],B[side],True)):
                vol,m,v = gaussian(xp,[1/sqrt(2),radius],[0.,offset],D)
                value = vol/pi**1.5*height*self.gap/FP
                fac = (2*t/radius)*(3*v+m*(m+offset*D)) if pion else 1-t*t*(3*v+m*m-D*D/4)
                h = h+f0*value*fac
        one = 3*w*h*(w*o)**2
        c,u,l = [-2*AS*x/(3*L) for x in pair(t,D,xp)]
        if self.vector:
            proj = self.massive/(self.k**2+(L*MV)**2)
            moments = [xp.sum(proj*self.k**m,axis=-1,keepdims=True) for m in (0,2,4)]
            c,u,l = [x+OMEGA*f0*f0/L*y for x,y in zip((c,u,l),vector_pair(t,D,moments))]
        qq = 3*w*o*(w*w*c-(1-w*w)*u-self.zz*l)
        if self.string:
            # Distinct density pairs, one spectator. Gaussian relative
            # coordinate has unit variance and |r|-weighted moments 4,24.
            a0 = 1-t*t*D**2/4
            radial = a0**2+3.5*a0*t*t+47*t**4/16
            spin = t**4*D**2*(1-w*w-self.zz)/12
            distances = 3*w*o*f0*f0*2*sqrt(2/pi)*L*(w*w*radial-spin)
            qq = qq+self.string*G**2/2*distances
        norm = self.char*(w*o)**3
        H = self.char*(one+qq)+norm*(Es+Ep+V)
        source = (1-w*w)*scalar*(w*o)**2
        vals = [norm,H+s*source] if not detail else [
            norm,H,source,one*self.char,qq*self.char,Es*norm,Ep*norm,V*norm]
        values = xp.stack([xp.sum(k*W*self.weights,axis=(-2,-1)) for k in vals],axis=1)
        mats = np.empty((len(X),len(vals),n,n))
        mats[:,:,i,j] = mats[:,:,j,i] = cp.asnumpy(values)
        return (mats[0],cp.asnumpy(W[0])) if detail else mats

    def energies(self,X,s=0.):
        return np.array([eigh(h,n,eigvals_only=True)[0] for n,h in self.kernels(X,s)])

    def solve(self,x):
        mats,W = self.kernels(np.array([x]),detail=True)
        N,H,S = mats[:3]
        e,c = eigh(H,N)
        u = c[:,0]
        n = len(u)
        i,j = np.triu_indices(n)
        weight = np.empty((n,n,*W.shape[1:]))
        weight[i,j] = weight[j,i] = W
        weight *= cp.asnumpy(self.weights)*u[:,None,None,None]*u[None,:,None,None]
        D,w,z = self.nodes
        R,A,P,B = np.array(x[2:]).reshape(-1,4).T
        return dict(L=x[0]/HC,t=x[1],R=R/HC,a=A,P=P/HC,b=B,D=np.repeat(D,len(w)),
                    w=np.tile(w,len(D)),z=np.tile(z,len(D)),weight=weight.reshape(n,n,-1),
                    E=e[0],gS=u@S@u,contributions=[u@v@u for v in mats[3:]],
                    N=N,H=H,c=u,levels=e)
