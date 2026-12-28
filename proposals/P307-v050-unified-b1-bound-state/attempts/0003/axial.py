"""Breit axial probes on the coherent projected state before gauged response."""
import os
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
from math import fsum, pi
import numpy as np
from scipy.special import roots_legendre, roots_chebyu
from dirac import FP, MQ, MPI


def host(x):
    return np.asarray(x.get() if hasattr(x,'get') else x,dtype=float)


def reduce(state):
    L,t = float(state['L']),float(state['t'])
    D,w,z = [host(state[k]).ravel() for k in ('D','w','z')]
    P,b,R,a = [host(state[k]).ravel() for k in ('P','b','R','a')]
    weight = host(state['weight'])
    f = np.exp(-D*D/4)/(1+1.5*t*t)
    O = f*(1+t*t*(1.5-D*D/4))
    # Sum common quadrature weights over the relative orientation first.
    d,index = np.unique(D,return_inverse=True)
    def group(c):
        return np.bincount(index,weights=c,minlength=len(d))
    N = np.empty((len(P),len(P),len(d)))
    assert weight.shape==(len(P),len(P),len(D))
    for i,j in np.ndindex(N.shape[:2]):
        N[i,j] = group(weight[i,j]*w*(w*O)**3)
    norm = fsum(N.ravel())
    assert abs(norm-1.)<1.e-7
    q = weight.sum(axis=(0,1))*f*(w*O)**2
    Z = group(q*(1-(1-w*w)*z*z))
    T = group(q*(1-.5*(1-w*w)*(1-z*z)))
    return L,t,d,T,Z,N,[(P[:,None,None],b[:,None,None],R[:,None,None],a[:,None,None],-L*d/2),
                        (P[None,:,None],b[None,:,None],R[None,:,None],a[None,:,None], L*d/2)]


def moments(data):
    L,t,D,T,Z,N,fields = data
    norm = fsum(N.ravel())
    aq = fsum(((1-t*t/2+t*t*D*D/4)*(2*T+Z)-t*t*D*D/2*Z)/3)
    eq = 2*MQ*t*L*fsum(2*T+Z)/3
    am,ep = [],[]
    for P,b,_,_,p in fields:
        ep.append(-FP**2*MPI**2/3*fsum((N*b*P*(2*pi*P*P)**1.5).ravel()))
        for _,_,R,a,s in fields:
            v = R*R*P*P/(R*R+P*P)
            x = (s-p)**2/(R*R+P*P)
            am.append(-FP**2/9*fsum((N*a*b*v*(2*pi*v)**1.5*np.exp(-x/2)
                                     *(3-x)/(R*R*P)).ravel()))
    return np.array([aq,fsum(am),eq,fsum(ep)])/norm


def breit(data,q,n=10):
    # e is the longitudinal spin and transfer direction in the intrinsic frame.
    # Average analytically in azimuth, then by Legendre quadrature in e.Dhat.
    L,t,D,T,Z,N,fields = data
    Q = q*L
    gauss = np.exp(-Q*Q/4)
    norm = fsum((N*np.sinc(Q*D/(2*pi))).ravel())
    result = np.zeros(4)
    u,w = roots_legendre(n)
    for c,weight in zip(u,w/2):
        C = T*(1-c*c)+Z*c*c
        aq = gauss*fsum((1-t*t/2+t*t*(D*D-Q*Q)/4)*C-t*t*D*D*c*c*Z/2)
        eq = gauss*fsum(C)*2*MQ*t*L
        am,ep = [],[]
        for P,b,_,_,p in fields:
            pion = (N*b*P*(2*pi*P*P)**1.5*np.cos(q*c*p)*np.exp(-q*q*P*P/2))
            ep.append(-FP**2*MPI**2/3*fsum(pion.ravel()))
            am.append(FP**2*q*q/3*fsum(pion.ravel()))
            for _,_,R,a,s in fields:
                h = R*R+P*P
                v = R*R*P*P/h
                center = (s*P*P+p*R*R)/h
                # Complex Gaussian first moments along e for each local factor.
                X = c*(center-p)+1j*q*v
                Y = c*(center-s)+1j*q*v
                tensor = 1-(v+X*X)/(P*P)+(v+X*Y)/(R*R)
                phase = np.exp(1j*q*c*center)
                kernel = (2*pi*v)**1.5*np.exp(-.5*((s-p)**2/h+q*q*v))
                term = N*a*b/P*kernel*(phase*tensor).real
                am.append(-FP**2/6*fsum(term.ravel()))
        result += weight*np.array([aq,fsum(am),eq,fsum(ep)])
    return result/norm


def zero_cloud(t):
    # Coincident translates with the SU(2) Haar measure and no pion.
    w,h = roots_chebyu(12)
    z,k = roots_legendre(8)
    weight = np.outer(h,k)
    weight /= fsum((weight*w[:,None]**4).ravel())
    w,z = (a.ravel() for a in np.broadcast_arrays(w[:,None],z))
    state = dict(D=np.zeros_like(w),L=.003,t=t,w=w,z=z,
                 weight=weight.reshape(1,1,-1),P=[.003],b=[0.],R=[.003],a=[0.])
    aq,am,eq,ep = moments(reduce(state))
    expected = 5*(1-t*t/2)/(3*(1+1.5*t*t))
    assert abs(aq-expected)<1.e-13 and am==ep==0.
    return aq


def evaluate(state):
    data = reduce(state)
    exact = moments(data)
    aq,am,eq,ep = exact
    # Symmetric Breit frame, extrapolate q^2 to zero with two nonzero probes.
    a,b = breit(data,1.),breit(data,.5)
    limit = (4*b-a)/3
    error = float(max(abs(limit-exact)))
    assert error<1.e-7
    return dict(gA=aq+am,current_quark=aq,current_meson=am,
                explicit_quark=eq,explicit_pion=ep,defect=aq+am-eq-ep,
                controls=dict(norm=fsum(data[5].ravel()),zero_cloud_static=zero_cloud(0.),
                              zero_cloud_relativistic=zero_cloud(data[1]),
                              omit_meson_defect=aq-eq-ep,
                              reverse_pion_source_defect=aq+am-eq+ep,
                              breit_1MeV=a.tolist(),breit_half_MeV=b.tolist(),
                              extrapolated=limit.tolist(),max_component_error=error))
