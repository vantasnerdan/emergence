"""P307.2 translated bare SU(6) pair kernels. All radii in bag units."""
import os
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")

from math import fsum
import cupy as cp
import numpy as np
import mit


# x=cos(theta)>0. Negative hemisphere included by exact even/odd parity.
MOMENTS = cp.RawKernel(r"""
extern "C" __global__ void moments(const int n, const int nt, const int L,
    const double k, const double b, const double norm, const double* r,
    const double* d, const double* X, const double* W, double* out){
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i>=n) return;
    const double R=r[i], D=d[i], a=0.5*D;
    const bool surface=R>1.-a && D>0.;
    const double edge=surface ? fmin(1., (1.-a*a-R*R)/(R*D)) : 1.;
    for(int m=0;m<nt+surface;++m){
        const bool wall=m==nt;
        const double x=wall ? edge : edge*X[m];
        const double weight=wall ? 2./(R*D*norm) : edge*W[m]/norm;
        const double s=sqrt(fmax(0.,1.-x*x));
        const double z=R*x, y=R*s;
        const double p=y*y+(z+a)*(z+a), q=y*y+(z-a)*(z-a);
        const double kp=k*sqrt(p), kq=k*sqrt(q);
        const double g=sin(kp)/kp, h=sin(kq)/kq;
        // f and j here are lower components divided by their local radii.
        const double f=b*(g-cos(kp))/p, j=b*(h-cos(kq))/q;
        const double rho=g*h+f*j*(R*R-a*a);
        const double hz=g*j*(z-a)-f*h*(z+a), hy=(g*j-f*h)*y;
        const double vz=g*j*(z-a)+f*h*(z+a), vy=(g*j+f*h)*y;
        const double spin=f*j*D*y;
        double previous=0., P=1.;
        for(int l=0;l<L;++l){
            // Scalar zonal and transverse m=1 addition-theorem coefficients.
            const double p0=weight*P;
            const double p1=(l && s>0.) ? weight*sqrt(double(l)/(l+1))*(previous-x*P)/s : 0.;
            double* aL=out+(l*8)*n+i;
            if(wall){
                if(l%2){
                    aL[6*n]=p0*((z+a)*hz+y*hy);
                } else {
                    aL[7*n]=p1*((z+a)*vy-y*vz);
                }
            } else if(l%2){
                aL[3*n]+=p0*vz;
                aL[4*n]+=p1*vy;
                aL[5*n]+=p1*spin;
            } else {
                aL[0]+=p0*rho;
                aL[n]+=p0*hz;
                aL[2*n]+=p1*hy;
            }
            const double next=((2*l+1)*x*P-l*previous)/(l+1);
            previous=P; P=next;
        }
    }
}
""","moments")


def radial(d,n):
    """Split each integral at the lens break and at r'=r."""
    d = cp.asarray(d,dtype=cp.float64)[:,None]
    x,w = map(cp.asarray,mit.grid(n))
    p,q = 1.-d/2,cp.sqrt(1.-d*d/4)
    r = cp.hstack((p*x,p+(q-p)*x))
    wr = cp.hstack((p*w,(q-p)*w))*r*r
    a = cp.minimum(p,r)[:,:,None]
    b = (r-cp.minimum(p,r))[:,:,None]
    y = cp.concatenate((a*x,a+b*x),axis=2)
    wy = cp.concatenate((a*w,b*w),axis=2)*y*y
    return r,wr,y,wy


def moments(mu,d,r,L,nt):
    k,omega,norm = mit.orbital(mu)
    x,w = map(cp.asarray,mit.grid(nt))
    D = cp.ascontiguousarray(cp.broadcast_to(cp.asarray(d,dtype=cp.float64).reshape(
        (len(d),)+(1,)*(r.ndim-1)),r.shape))
    out = cp.zeros((L,8)+r.shape)
    MOMENTS(((r.size+127)//128,),(128,),(
        np.int32(r.size),np.int32(nt),np.int32(L),np.float64(k),
        np.float64(1/(omega+mu)),np.float64(norm),r,D,x,w,out))
    return out


def kernels(d,mus,n,L):
    """Return overlap and pair terms for each active flavor combination."""
    r,wr,y,wy = radial(d,n)
    nt = L//2+10
    a = [moments(mu,d,r,L,nt) for mu in mus]
    b = [moments(mu,d,y,L,nt) for mu in mus]
    overlaps = cp.stack([(f[0,0]*wr).sum(axis=1) for f in a])
    l = cp.arange(L)[:,None,None,None]
    t = y/r[:,:,None]
    power = t**l
    w = power*wy*wr[:,:,None]/r[:,:,None]
    # Half-square r'<=r. For unequal masses include both triangular orderings.
    w1 = w*r[:,:,None]**2*(t**2/(2*l+3)-1/(2*l-1))
    pairs = []
    for i,j in [(k,k) for k in range(len(mus))]+[(1,2)]:
        def contract(k):
            v = a[i][:,k,:,:,None]*b[j][:,k]
            if i == j:
                v *= 2
            else:
                v += a[j][:,k,:,:,None]*b[i][:,k]
            return cp.sum(v*(w if k<6 else w1),axis=(0,2,3))
        u,hz,hy,vz,vy,spin,dh,dj = [contract(k) for k in range(8)]
        pairs.append(cp.stack([u,hz+hy,dh/2,-spin/3,-2*(vz+vy)/3,-dj/6]))
    return overlaps.get(),cp.stack(pairs).get()


def radial_control(mu):
    """At zero shift the current is transverse. Integrate the two shells."""
    x,w = mit.grid(32)
    N = mit.orbital(mu)[2]
    def shells(t):
        g,f = mit.fields(mu,t)
        return (g*g+f*f)/N,2*g*f/N
    a,b = shells(x)
    y = x[:,None]*x
    u,v = shells(y)
    return (2*fsum(w*x*x*a*((y*y*u)@w)),
            (4/9)*fsum(w*x*b*((y**3*v)@w)))


def project(p,n,L,nd):
    x,w = mit.grid(nd)
    d = np.r_[0.,x,1+x]
    weights = d*d*np.r_[0.,w,w]
    h = (p["mu_d"]-p["mu_u"])/2
    mus = [p["mu"],p["mu_u"],p["mu_d"],p["mu"]-h/2,p["mu"]+h/2]
    groups = [kernels(d[j:j+2],mus,n,L) for j in range(0,len(d),2)]
    overlap,terms = [np.concatenate(a,axis=-1) for a in zip(*groups)]
    projected = np.stack((terms[:,:3].sum(axis=1),terms[:,3:].sum(axis=1)),axis=1)
    O = overlap[0]
    D = fsum(weights*O**3)
    A,B = mit.overlap(p["mu"],d)
    assert np.max(abs(O-A-B)) < 1.e-10
    J,K = radial_control(p["mu"])
    d0 = projected[0,:,0]
    assert max(abs(d0-[J,-K])) < 1.e-8
    for i,mu in enumerate(mus):
        j,k = radial_control(mu)
        assert max(abs(projected[i,:,0]-[j,-k])) < 1.e-8

    def average(mat,measure):
        return np.array([fsum(v*measure) for v in mat])

    pieces = average(terms[0],weights*O)/D
    C0,Cs = average(projected[0],weights*O)/D
    scale = p["hc"]/p["R"]
    color = -2*p["alpha_s"]/3
    alpha = p["alpha"]
    em = -alpha*scale*(C0+Cs)/3
    oge = color*scale*3*(C0-Cs)
    hf = color*scale*6*Cs
    magnetic = color*scale*(-3)*Cs
    delta = 3*color*scale*(C0+Cs)
    assert abs(delta-oge-hf)<1.e-10 and abs(magnetic+hf/2)<1.e-10

    # Treat aab and bba exactly. Like pair spin contraction +1, unlike
    # pair -2. The mixed kernel is the last row. No reduced-mass proxy.
    def nucleon(a,b,qa,qb):
        oa,ob = overlap[a],overlap[b]
        den = fsum(weights*oa**2*ob)
        like = fsum(weights*ob*(projected[a,0]+projected[a,1]))/den
        unlike = fsum(weights*oa*(projected[-1,0]-2*projected[-1,1]))/den
        return (color*scale*(like+2*unlike),
                alpha*scale*(qa**2*like+2*qa*qb*unlike))
    pn,pe = nucleon(1,2,2/3,-1/3)
    nn,ne = nucleon(2,1,-1/3,2/3)
    # Split d/d(mu) into one active orbital, one spectator, and the
    # denominator of the normalized quotient per flavor.
    def derivative(left,right,step):
        dO = (overlap[right]-overlap[left])/(2*step)
        dT = (projected[right]-projected[left])/(2*step)
        act = .5*average(dT,weights*O)/D
        spectator = average(projected[0],weights*dO)/D
        norm = -np.array([C0,Cs])*fsum(weights*O*O*dO)/D
        return np.array([act,spectator,norm,dT[:,0]])
    full = derivative(1,2,h)
    half = derivative(3,4,h/2)
    act,spectator,norm,local = (4*half-full)/3
    da,ds = act+norm,spectator+norm
    common = 2*da+ds
    def scalar(a,s):
        return color*(2*(a[0]+a[1])+s[0]-5*s[1])
    gS = scalar(da,ds)
    no_overlap = scalar(act,np.zeros(2))
    unprojected = color*sum(local)
    assert abs(unprojected+.02548)<1.e-5
    assert abs(gS-(nn-pn)/p["delta"]) < 5.e-6
    assert abs(no_overlap-gS)>1.e-3
    assert abs(scalar(act,spectator)-gS)>.05
    assert abs(pieces[2])>.1 and abs(pieces[5])>.001
    # Replacing the second transition by its conjugate reverses the
    # imaginary scalar-current and spin-density terms.
    bad = [C0-2*(pieces[1]+pieces[2]),Cs-2*pieces[3]]
    assert abs(bad[0]-C0)>.4 and abs(bad[1]-Cs)>.005
    return dict(radial=n,multipoles=L,separation_per_half=nd,D=D,
                d0=dict(J=d0[0],K=-d0[1],J_radial=J,K_radial=K,
                        gS_OGE=unprojected),
                C0=C0,Csigma=Cs,pieces=pieces.tolist(),
                conjugated_control=bad,omitted_surface_control=[C0-pieces[2],Cs-pieces[5]],
                EM_MeV=em,OGE_MeV=oge,hyperfine_MeV=hf,
                magnetic_N_MeV=magnetic,OGE_Delta_MeV=delta,
                EM_mixed_MeV=ne-pe,strong_OGE_mixed_MeV=nn-pn,
                OGE_p_MeV=pn,OGE_n_MeV=nn,EM_p_MeV=pe,EM_n_MeV=ne,
                gS_OGE=gS,gS_OGE_frozen_overlap=no_overlap,
                gS_OGE_no_norm=scalar(act,spectator),
                derivatives=dict(active=act.tolist(),spectator=spectator.tolist(),
                                 denominator_per_orbital=norm.tolist(),
                                 central_difference_change=float(abs(half-full).max()),
                                 dC_dmu=common.tolist(),
                                 dOGE_dm=3*color*(common[0]-common[1]),
                                 dEM_dm=-alpha*sum(common)/3,
                                 dhyperfine_dm=6*color*common[1],
                                 dOGE_dR_MeV_per_fm=(p['mbar']*3*color*
                                     (common[0]-common[1])-oge)/p['R']))


def evaluate():
    p = mit.params(.9)
    trials = [project(p,*args) for args in ((28,40,14),(36,40,18),(36,64,18))]
    coarse,radial,state = trials
    for row in trials:
        assert abs(row["D"]-.0396414727232) < 1.e-10
        assert row["derivatives"]["central_difference_change"] < 2.e-7
        assert abs(row["C0"]-1.743)<.002 and abs(row["Csigma"]+.163)<.002
    keys = ("C0","Csigma","EM_MeV","hyperfine_MeV","OGE_MeV","gS_OGE")
    changes = {}
    for tag,a,b in [("radial_and_separation",coarse,radial),
                    ("multipole_and_polar",radial,state)]:
        changes[tag] = {k:b[k]-a[k] for k in keys}
        for k,tol in zip(keys,(1.e-6,1.e-6,1.e-6,2.e-4,2.e-4,1.e-7),strict=True):
            assert abs(changes[tag][k])<tol
    device = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["name"].decode()
    return dict(device=device,cupy=cp.__version__,R_fm=p["R"],
                terms=["rho_scalar","j_imaginary","div_j_imaginary",
                       "rho_spin","j_real","div_j_real"],
                changes=changes,coarse=coarse,refined_radial=radial,state=state)
