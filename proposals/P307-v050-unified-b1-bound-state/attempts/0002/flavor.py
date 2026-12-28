"""Independent finite u,d source, with exact mixed-orbit norm and pair kernels."""
import os
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
from functools import lru_cache
from math import pi, sqrt
import numpy as np
from scipy.optimize import brentq
from scipy.special import spherical_jn

from wall import MQ, MV, OMEGA, FP, wave, overlap, grid
import spin


@lru_cache(None)
def weights():
    return {k:np.asarray(v,float) for k,v in spin.flavor().items()}


@lru_cache(None)
def yukawa(L):
    y,u = grid(96,11)
    w = 2/pi*u*np.exp(-y*y/2)*y*y/(y*y+(L*MV)**2)
    return tuple(w@y**l for l in (0,2,4))


def solve(w,q,s,details=False):
    """Proton at m_u=m+s, m_d=m-s. Reflect s to obtain the neutron."""
    rec = weights()
    L,t,R,a,k,D = (q[x] for x in ('L','t','R','a','k','D'))
    x = 1.5-.25*D*D
    r = (L/R)**2
    b = 1+r/2
    y = 1.5/b+(r*D/(4*b))**2-.25*D*D
    profile = w.gap*a*np.exp(-D*D*r/(8*b))/b**1.5
    m = MQ+w.gap
    def spinor(u):
        z = t*(np.hypot(m,sqrt(1.5)/L)+m)/(np.hypot(u,sqrt(1.5)/L)+u)
        g = wave(z,D)
        return (z,g,overlap(z,D),g*(2*z*x/L+u*(1-z*z*x)-profile*(1-z*z*y)))
    orbit = [spinor(m-s),spinor(m+s)]
    wt = q["W"]*w.dmu
    phase = spherical_jn(0,np.outer(k,D))*wt
    tensor = spherical_jn(2,np.outer(k,D))*wt
    o = [item[2] for item in orbit]
    def pair(i,j):
        ti,fi = orbit[i][:2]
        tj,fj = orbit[j][:2]
        p = ti*tj
        ai,aj = 1+ti*ti*x,1+tj*tj*x
        def kernel(I0,I2,I4,trans):
            c = (I0*(ai*aj+trans*p*D**2)-.25*I2*(ai*tj**2+aj*ti**2)+I4*p*p/16)
            l = I2*p*p*D**2/12
            return np.array([c,-2*I2*p/3-l,l])
        vals = -2*w.color/3*sqrt(2/pi)*kernel(1,1,3,2/3)
        if w.vector:
            vals += OMEGA*kernel(*yukawa(L),1)
        return vals*(fi*fj/L)
    pairs = [pair(0,0),pair(0,1),pair(1,1)]
    # The sectors of definite baryon charge are orthogonal before projection.
    G = np.zeros((len(k),2,2))
    H = G.copy()
    for n in range(4):
        d = 3-n
        prob = rec["prob"][n]
        norm = o[0]**d*o[1]**n
        energy = q["wall"]*norm
        if d:
            energy += d*orbit[0][3]*o[0]**(d-1)*o[1]**n
        if n:
            energy += n*orbit[1][3]*o[0]**d*o[1]**(n-1)
        if n==2:
            pp = wt@energy
            g0 = wt@norm
        for j,count in enumerate((d*(d-1)//2,d*n,n*(n-1)//2)):
            if not count:
                continue
            c,u,l = pairs[j]*o[n-j]
            energy += count*c
            mag = rec['spin'][n,j]
            para = rec['long'][n,j]
            if n==2:
                pp += wt@(count*c+(1 if j==2 else -4)*(u+l/3))
            H += np.outer(phase@(u+l/3)+tensor@(l/3),mag).reshape(H.shape)
            H -= np.outer(tensor@l,para).reshape(H.shape)
        H += np.outer(phase@energy,prob).reshape(H.shape)
        G += np.outer(phase@norm,prob).reshape(H.shape)
    H += G*q['omega'][:,None,None]
    # Reconstruct the vertex from all four struck flavors independently.
    P = spherical_jn(1,np.outer(k,D)/2)
    V = np.zeros((2,len(k)))
    for i in range(2):
        for j in range(2):
            ti,fi = orbit[i][:2]
            tj,fj = orbit[j][:2]
            spec = wt*np.sqrt(fi*fj)*o[1]**(2-j)*o[0]**j
            amp = .5*((ti+tj)*k*(w.jh@spec)+(ti-tj)*(P@(spec*D)))
            V += rec["vertex"][2+i-j,i,j,:,None]*amp
    V *= w.cloud*w.gap/FP*np.exp(-k*k/4)/np.sqrt(2*q["omega"]*L**3)
    assert np.linalg.eigvalsh(G).min()>0
    def pole(E):
        x = np.linalg.solve(H-E*G,V.T[:,:,None])[:,:,0]
        return pp-E*g0-w.kmu@np.sum(V.T*x,axis=1)
    E = brentq(pole,q["E"]-10,q["E"]+10,xtol=2e-12)
    if details:
        return E,g0,pp,G,H,V
    return E
