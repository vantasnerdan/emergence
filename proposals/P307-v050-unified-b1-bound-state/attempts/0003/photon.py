"""Projected instantaneous photon. Coordinates in units of the orbital width L."""
import os
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
from math import sqrt,pi,fsum
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import erf,roots_legendre,spherical_jn
from dirac import FP,MPI

ALPHA = 1/137.035999084
SP = sqrt(pi)


def grid(n,hi):
    x,w=roots_legendre(n)
    return .5*(1+x)*hi,.5*w*hi


def qq(t,d):
    """Distinct quark pair. The displacement is bra to ket."""
    factor=sqrt(2/pi)*np.exp(-d*d/2)/(1+1.5*t*t)**2
    p=1+t*t*(1.25-d*d/4)
    return (factor*(p*p+t**4/8+2*t*t*d*d/3),
            -factor*(2*t*t/3+t**4*d*d/12),factor*t**4*d*d/12)


def potentials(t,d,r):
    """Coulomb scalar, spin dipole, transverse monopole coefficients."""
    r2=r*r
    e=np.exp(-r2)/SP
    U=erf(r)/r
    G=((.5*r2-.25)*U+.5*e)/r2
    B=(.5*U-e)/r2
    b=(3*G-U)/r2
    small=r<.025
    G=np.where(small,2/SP*(1/3-r2/15+r2**2/70-r2**3/378),G)
    B=np.where(small,2/SP*(1/3-r2/5+r2**2/14-r2**3/54),B)
    b=np.where(small,2/SP*(2/15-2*r2/35+r2**2/63),b)
    V=(1+t*t*(1.5-d*d/4))*U-t*t*e
    return V,B,U-G,b


def momentum(a,m,zmax,step):
    """Apply sqrt(-laplacian + m^2) to x exp(-x^2/(2a^2)), return radial coefficient."""
    z=np.arange(0,zmax+2*step,step)
    gauss=np.exp(-.5*z*z)
    y,w=grid(96,pi/2)
    y=np.tan(y)
    H=(1+y*y)**-2.5*np.exp(-.5*z[:,None]**2/(1+y*y))
    result=m*gauss+sqrt(2/pi)/a*((gauss[:,None]-H)@(
        w*(1+y*y)*np.exp(-.5*(m*a*y)**2)/y**2))
    # Independent spherical transform at a set of probes, including the origin.
    points=np.unique(np.r_[np.arange(0,min(len(z),900),47),len(z)-1])
    k,q=grid(max(160,int(5*zmax)),11.)
    phase=z[points,None]*k
    j=spherical_jn(1,phase)/np.where(phase==0.,1.,phase)
    ref=np.where(phase==0.,1/3,j)@(q*sqrt(2/pi)*k**4*np.hypot(k/a,m)*np.exp(-.5*k*k))
    err=max(abs(ref-result[points]))
    assert err < 1.e-8,err
    return CubicSpline(z,result),float(err)


def angular(weights,ix,d,w,z):
    # Return integrals of (u^2,u_z^2), also weighted by w^2.
    u2=1-w*w
    return np.asarray([np.bincount(ix,weights*L,minlength=len(d))
                       for L in (u2,u2*z*z,w*w*u2,w*w*u2*z*z)])[:,:,None,None]


def fields(d,x,mu,a,b,canonical):
    z=np.sqrt(np.maximum(0.,x*x+d*d/4+d*x*mu))/a
    return b*np.exp(-.5*z*z),b*canonical(z)


def cross(state,n):
    L,t=state['L'],state['t']
    widths=np.asarray(state['P'])/L
    amps=np.asarray(state['b'])*FP*L/widths
    W,D,w,z=[np.asarray(state[k]) for k in ('weight','D','w','z')]
    d,ix=np.unique(D,return_inverse=True)
    ix=ix.ravel()
    maxr=9*max(widths)+max(d)
    coeff=[momentum(a,MPI*L,maxr/a,.8/n) for a in widths]
    errors=[row[1] for row in coeff]
    # Pairwise product of two three-vectors represented by T(a,b) =
    # (u x a).(u x b). All remaining integrands are axially symmetric.
    ds=d[:,None,None]
    mu,h=roots_legendre(n)
    mu=mu[None,None,:]
    f=np.exp(-D**2/4)/(1+1.5*t*t)
    O=f*(1+t*t*(1.5-D**2/4))
    scale=ALPHA/(3*L)*f*(w*O)**2
    parts=np.zeros((len(widths),len(widths),4))
    for i,ai in enumerate(widths):
        for j,aj in enumerate(widths):
            if not (amps[i] or amps[j]):
                continue
            u,v,u2,v2=angular(W[i,j]*scale,ix,d,w,z)
            uQ,vQ=angular(W[i,j]*(2/3)*w**4*O**3,ix,d,w,z)[:2]
            r,s=grid(n,1.)
            R=ds/2+9*max(ai,aj)
            x=R*r[None,:,None]
            measure=.5*pi*x*x*s[None,:,None]*R*h
            V,B,A,C=potentials(t,ds,x)
            Fl,Hl=fields(ds,x,mu,ai,amps[i],coeff[i][0])
            Fr,Hr=fields(-ds,x,mu,aj,amps[j],coeff[j][0])
            dot=ds*x*mu
            rho2=x*x*(1-mu*mu)
            def T(U,Z):
                xx=U*x*x-Z*(mu*x)**2-(U-Z)*rho2/2
                dd=(U-Z)*ds**2
                xd=(U-Z)*dot
                return xx,dd,xd
            xx,dd,xd=T(u,v)
            xxw,ddw,xdw=T(u2,v2)
            xxQ,ddQ,_=T(uQ,vQ)
            xxh,ddh=2*xxw-xx,2*ddw-dd
            Th=xxw-ddw/4
            q2=ddh*rho2/2
            e=(Fl*Hr+Fr*Hl)*(-2*V*Th+t*t*B*q2)
            charge=-2*(Fl*Hr+Fr*Hl)*(xxQ-ddQ/4)
            # Magnetic current contains the two self curls and both cross terms.
            c=1/ai**2-1/aj**2
            b=.5*(1/ai**2+1/aj**2)
            spin=2*B*(Fl*Fl*(xx+xd/2)+Fr*Fr*(xx-xd/2)+Fl*Fr*(2*xxh-b*q2))
            conv=-2*Fl*Fr*(A*ddw+C*dot*xdw+
                    Th*(A*(c*dot+b*ds**2)+C*dot*(c*x*x+b*dot)))
            parts[i,j]=[np.sum(measure*y) for y in (e,t*spin,t*conv,charge)]
    return parts,max(errors)


def pair_sum(state):
    D,w,z,W=[np.asarray(state[k]) for k in ('D','w','z','weight')]
    t,L=state['t'],state['L']
    O=np.exp(-D**2/4)*(1-t*t*D**2/(4*(1+1.5*t*t)))
    c,s,b=qq(t,D)
    h=np.sum(W,axis=(0,1))
    wt=-ALPHA/(3*L)*h*w*w*(1-w*w)*O
    return fsum(wt*(c+s+b*z*z)),fsum(h*w**4*O**3),-fsum(h*w*w*(1-w*w)*O**3)


def probe(D,w,z):
    """Unreduced vector contractions at one orientation, including canonical charge."""
    t,a,L,b=.39,.83,.003,.8
    state=dict(L=L,t=t,D=np.array([D]),w=np.array([w]),z=np.array([z]),
               P=np.array([L*a]),b=np.array([b]),weight=np.ones((1,1,1)))
    reduced,_=cross(state,48)
    e,m1,m2,q=reduced[0,0]
    pair=pair_sum(state)[0]
    f=np.exp(-D*D/4)/(1+1.5*t*t)
    O=f*(1+t*t*(1.5-D*D/4))
    r,wr=grid(52,10.)
    mu,wm=roots_legendre(32)
    az=np.arange(8)*pi/4
    rr,cos,phi=np.meshgrid(r,mu,az,indexing='ij')
    xy=rr*np.sqrt(1-cos**2)
    X=np.stack([xy*np.cos(phi),xy*np.sin(phi),rr*cos],axis=-1).reshape(-1,3)
    r2=np.sum(X**2,axis=1)
    wt=(wr[:,None,None]*wm[None,:,None]*rr**2*pi/4).ravel()
    d=np.array([0.,0.,D])
    u=np.array([sqrt(1-z*z),0.,z])*sqrt(1-w*w)
    R=(2*w*w-1)*np.eye(3)+2*np.outer(u,u)+2*w*np.cross(u,np.eye(3))
    assert np.max(abs(R@R.T-np.eye(3)))<2.e-14
    H,_=momentum(a,MPI*L,18.,.008)
    def profile(Y,B):
        r=np.linalg.norm(Y,axis=1)
        c=b*FP*L/a
        g=c*np.exp(-.5*(r/a)**2)
        h=c*H(r/a)
        y=Y@B.T
        grad=g[:,None,None]*(B.T-Y[:,:,None]*y[:,None,:]/a**2)
        return g[:,None]*y,h[:,None]*y,grad
    l,A,dl=profile(X+d/2,np.eye(3))
    r,B,dr=profile(X-d/2,R)
    P=(l+r)/2
    rho=-(np.cross(P,(A-B)/2)@u)
    j=-(np.cross(P[:,None,:],(dl+dr)/2)@u)
    V,S,U,T=potentials(t,D,np.sqrt(r2))
    Q=np.cross(d,X)@u
    Y=np.cross(u,X)
    Ad=U[:,None]*d+(T*(X@d))[:,None]*X
    Phi=w*V+t*t*Q*S
    Avec=t*(w*Ad+2*S[:,None]*Y)
    scale=ALPHA/(3*L)*f*(w*O)**2
    E=scale*(wt@(Phi*rho))
    M=-scale*(wt@np.sum(Avec*j,axis=1))
    charge=(2/3)*(w*O)**3*(wt@rho)
    # A separate test of distinct quarks convolves the isoscalar density
    # and current with potentials of the contracted isovector insertion.
    uu=u@u
    phi_tau=-uu*V+t*t*w*Q*S
    A_tau=t*(-uu*Ad+2*w*S[:,None]*Y)
    rho0=w*(1+t*t*(r2-D*D/4))+t*t*Q
    j0=t*(w*d+2*Y)
    kernel=rho0*phi_tau+np.sum(j0*A_tau,axis=1)
    direct=ALPHA/(3*L)*w*O*f**2*(wt@(np.exp(-r2)*kernel))/pi**1.5
    return np.abs([E-e,M-m1-m2,charge-q,direct-pair])


def host(state):
    def array(k):
        a=state[k]
        return np.asarray(a.get() if hasattr(a,'get') else a,dtype=float)
    data=dict(L=float(state['L']),t=float(state['t']),weight=array('weight'))
    data.update({k:array(k).ravel() for k in ('P','b','D','w','z')})
    assert data['weight'].shape==(len(data['P']),len(data['P']),len(data['D']))
    return data


def controls(t,L):
    # No pion and no translational separation: recover the SU(6)
    # distinct-pair result with vector charge exactly one per proton.
    from scipy.special import roots_chebyu
    w,ww=roots_chebyu(12)
    z,wz=roots_legendre(8)
    W=np.outer(ww,wz)
    W/=fsum((W*w[:,None]**4).ravel())
    w,z=[v.ravel() for v in np.broadcast_arrays(w[:,None],z)]
    data=dict(D=np.zeros_like(w),L=L,t=t,w=w,z=z,weight=W.reshape(1,1,-1))
    pair,N,charge=pair_sum(data)
    c,s,_=qq(t,0.)
    assert abs(N-1)+abs(charge+1)+abs(pair+ALPHA/(3*L)*(c+s))<1.e-12
    # A separate nonzero-cloud charge test. For D=0 the coherent
    # overlap is exp[-lambda*(1-w^2)] from one scalar Fourier integral.
    a,b=1.,.7
    k,r=grid(96,10.)
    lam=8*pi/3*(b*FP*L)**2*a**3*fsum(
        r*k**4*np.exp(-k*k)*np.hypot(k/a,MPI*L))
    h=W.ravel()*np.exp(-lam*(1-w*w))
    data.update(weight=(h/fsum(h*w**4))[None,None,:],P=[a*L],b=[b])
    q=pair_sum(data)[2]
    pion=cross(data,48)[0][0,0,3]
    assert abs(1+q+pion)<1.e-8 and abs(1+q)>1.e-5
    err=np.max([probe(*row) for row in [(0.,.7,.4),(1.18,.58,.15),
                                         (.4,.98,.75),(1.,1.,0.)]],axis=0)
    assert max(err)<1.e-9,err
    return dict(untranslated_no_cloud_MeV=pair,angular_vector_check=err.tolist(),
                untranslated_cloud_charge=q+pion,drop_cloud_charge=q)


def evaluate(state):
    data=host(state)
    pair,N,charge=pair_sum(data)
    assert abs(N-1.)<1.e-7
    coarse,_=cross(data,48)
    fine,err=cross(data,80)
    E,S,C,Q=[fsum(v.ravel()) for v in fine.transpose(2,0,1)]
    change=np.sum(abs(fine-coarse),axis=(0,1))
    assert max(change)<2.e-5,change
    assert abs(charge+Q+1)<1.e-5,(charge,Q)
    total=fsum([pair,E,S,C])
    return dict(delta_MeV=total,qq_MeV=pair,qpi_MeV=fsum([E,S,C]),
                qpi_electric_MeV=E,qpi_magnetic_MeV=S+C,
                qpi_spin_MeV=S,qpi_convection_MeV=C,
                omit_canonical_momentum_MeV=total-E,omit_transverse_cross_MeV=pair+E,
                normalized=N,quark_charge_np=charge,pion_charge_np=Q,
                total_charge_np=charge+Q,charge_defect=charge+Q+1,
                kernel_change=change.tolist(),canonical_transform_error=err,
                controls=controls(data['t'],data['L']))
