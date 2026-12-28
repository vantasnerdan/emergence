"""Reduced axial orbit. Coordinate-space first variations and soft response."""
import os
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
from math import pi, fsum
import numpy as np
from scipy.special import roots_legendre, roots_hermite
from coherent import MQ, MPI, FP
import axial


def torque(data,q):
    """Directional energy variation on the local axial orbit, sin(q x)/q.

    Integrate real Gaussians along the spin axis. Cancellation of the
    invariant local interactions precedes the coherent matrix element.
    """
    L,t,D,T,Z,N,fields = data
    x,wx = roots_hermite(16)
    x,wx = x[:,None,None,None],wx[:,None,None,None]/np.sqrt(pi)
    c,w = roots_legendre(8)
    def profile(r):
        return np.cos(q*r),r*np.sinc(q*r/pi)

    def average(value):
        return fsum((wx*value).ravel())

    cos,sin = profile(L*x)
    # Dirac gradient, lower Pauli sandwich, explicit mass rotation.
    # The two transverse quark coordinates have combined variance one.
    pieces = []
    for mu,wt in zip(c,w/2):
        spin = (1-mu**2)*T+mu**2*Z
        kin = (1+t*t*(x*x-1+D*D/4))*spin-t*t*mu**2*D**2*Z/2
        v = average(kin*cos-4*MQ*t*x*spin*sin)
        for P,b,_,_,p in fields:
            # Axial variation of the vacuum gradient and -h sigma.
            offset = np.sqrt(2)*P*x
            r = mu*p+offset
            C,S = profile(r)
            v += FP**2/3*average(N*b/P*(2*pi*P*P)**1.5*
                                 ((1-offset**2/P**2)*C+MPI**2*offset*S))
            for _,_,R,a,s in fields:
                h = R*R+P*P
                var = R*R*P*P/h
                r = mu*(s*P*P+p*R*R)/h+np.sqrt(2*var)*x
                u,y = r-mu*p,r-mu*s
                # Bilinear spatial gradient of the rotated mean fields.
                density = (1-u*u/P**2+u*y/R**2)*np.cos(q*r)
                v -= FP**2/6*average(N*a*b/P*(2*pi*var)**1.5*
                                     np.exp(-.5*(p-s)**2/h)*density)
        pieces.append(wt*v)
    return fsum(pieces)/fsum((N*np.sinc(q*L*D/(2*pi))).ravel())


def evaluate(state):
    data = axial.reduce(state)
    def probe(q):
        # Fourier transfer reverses under exchange of the Breit legs.
        forward,reverse = torque(data,q),torque(data,-q)
        drive = .5*(forward+reverse)
        # Static tree curvature on the axial orbit of the vacuum.
        # Use r = f² times the volume-normalized rotation coefficient.
        stiffness = q*q+MPI**2
        r = -drive/stiffness
        aq,am,eq,ep = axial.breit(data,q)
        direct = aq+am+q*q*r
        source = eq+ep-MPI**2*r
        legs = [.5*(v+stiffness*r) for v in (forward,reverse)]
        assert abs(direct-source)<1.e-9 and max(map(abs,legs))<1.e-11
        return dict(q_MeV=q,drive=drive,rotation=r,soft_residuals=legs,
                    direct=direct,source=source,defect=direct-source,
                    omit_incoming=aq+am-eq-ep+.5*stiffness*r,
                    omit_gradient=aq+am-source,freeze=aq+am-eq-ep)
    tests = [probe(q) for q in (50.,1.,.5)]
    assert abs(tests[0]['omit_gradient'])>.01 and abs(tests[0]['omit_incoming'])>.01
    limit = {k:(4*tests[2][k]-tests[1][k])/3 for k in ('direct','source','defect')}
    return dict(soft_tree_limit=limit,probes=tests)
