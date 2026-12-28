"""Constituent-pion exchange within the projected one-pion sectors."""
import os
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
from math import pi, fsum
import numpy as np
import cupy as cp
from scipy.special import roots_legendre, spherical_jn
from scipy.interpolate import BarycentricInterpolator
from mit import params

# Moments of q-independent spectator/wall weights for P=|k+k'|.
# Use a small-argument series for j1(x)/x at antiparallel momenta.
MOMENTS = cp.RawKernel(r"""
extern "C" __global__ void radial(const int n, const int nd, const double* P,
    const double* D, const double* wt, double* out){
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    double a=0., b=0., c=0.;
    for(int j=0;j<nd;j++){
        const double x=0.5*P[i]*D[j];
        const double s=sin(x), z=x*x;
        const double j0=(x==0.?1.:s/x);
        const double j1x=(x<.003 ? 1./3.-z*(1./30.-z/840.) : (j0-cos(x))/z);
        const double d2=D[j]*D[j];
        a+=wt[j]*j0;
        b+=wt[j]*d2*j0;
        c+=wt[j]*0.5*d2*j1x;
    }
    out[i]=a;
    out[n+i]=b;
    out[2*n+i]=c;
}
""","radial")


def grid(n):
    x,w = roots_legendre(n)
    return (x+1)/2,w/2


def moments(P,D,weight):
    P = cp.ascontiguousarray(P)
    out = cp.empty((3,*P.shape),dtype=cp.float64)
    MOMENTS(((P.size+127)//128,),(128,),(
        np.int32(P.size),np.int32(len(D)),P,cp.asarray(D),cp.asarray(weight),out))
    return out


def angular_check(t):
    # Direct Fourier phases for a noncollinear transition at fixed D.
    # Set both reduced spin factors to one and take the spin vector
    # parallel to the normal as selected by the D-angle average.
    d = 1.3
    k,h,c = .73,1.21,-.4
    n = np.array([0.,0.,1.])
    m = np.array([np.sqrt(1-c*c),0.,c])
    sigma = -1j*np.cross(m,n)
    q,p = h*m-k*n,h*m+k*n
    pT = p-q*(q@p)/(q@q)
    z,w = grid(20)
    z = 2*z-1
    r = np.sqrt(1-z*z)
    phi = np.arange(40)*pi/20
    D = d*np.stack([np.outer(r,np.cos(phi)),np.outer(r,np.sin(phi)),
                    np.outer(z,np.ones_like(phi))],axis=-1)
    phase = np.exp(-.5j*(D@p))
    A = 1+t*t*(1.5-(d*d+q@q)/4)
    rho = c*A-t*t*(np.cross(q,D)@sigma)/2
    j = 1j*t*(-c*D+np.cross(q,sigma))
    direct = np.array([w@(phase*a).mean(axis=1) for a in (rho,-j@pT)])
    P = np.linalg.norm(p)
    j0 = spherical_jn(0,d*P/2)
    H = d*spherical_jn(1,d*P/2)/P
    reduced = np.array([c*A*j0+t*t*h*k*(1-c*c)*H,
                        t*c*H*(pT@pT)+2*t*h*k*(1-c*c)*j0])
    error = float(max(abs(direct-reduced)))
    assert error < 1e-12
    return error


def integrate(state,spin,n):
    L,t = float(state['L']),float(state['t'])
    D,W,dmu,k,wk,F = [np.ascontiguousarray(cp.asnumpy(state[name]),dtype=float)
                      for name in ('D','W','dmu','k','wk','F')]
    norm = 1+1.5*t*t
    O = np.exp(-D*D/4)*(1-t*t*D*D/(4*norm))
    weights = dmu*W*O*O*np.exp(-D*D/4)/norm
    charge,magnetic = [np.asarray(spin[name],dtype=float)
                       for name in ('charge_cross','magnetic_cross')]
    assert np.allclose(charge,charge.T) and np.allclose(magnetic,magnetic.T)
    # Legendre-grid barycentric weights are known up to an overall sign.
    kmax = fsum(wk)
    assert np.allclose(k,kmax*grid(len(k))[0])
    wi = (-1.)**np.arange(len(k))*np.sqrt(wk*k*(kmax-k))
    amp = BarycentricInterpolator(k,F.T,wi=wi)
    x,w = grid(n)
    r = kmax*x
    a = amp(r)
    # Variables z = 1 - min(k,k')/r and y = sin(angle/2). Two triangles
    # remove the Coulomb corner before any quadrature node is placed.
    u,v = x[:,None],x[None,:]
    z = np.stack(np.broadcast_arrays(u,u*v))
    y = z[::-1].copy()
    qsq = z*z+4*(1-z)*y*y
    psq = z*z+4*(1-z)*(1-y*y)
    jac = 2*y*u/qsq
    # Exact unit-radius Coulomb test: without form factors and with
    # both radial orderings, the angular and radial integral is 1/4.
    test = 2*fsum(w*x**3)*w[:,None]*w*jac*(1-z)**2
    test_error = abs(fsum(test.ravel())-.25)
    assert test_error < 1e-12 and sum(test[0].ravel()) < .24
    r2 = r[:,None,None,None]**2
    l = r[:,None,None,None]*(1-z)
    # Symmetrize k <-> k'. The second triangle has l dependent on both u and v.
    b = np.stack([amp(block) for block in l])
    C = np.einsum('ri,ij,r...j->r...',a,charge,b)
    S = np.einsum('ri,ij,r...j->r...',a,magnetic,b)
    P,Q2 = np.sqrt(r2*psq),r2*qsq
    A,B,H = moments(cp.asarray(P),D,weights)
    # Compare the three GPU moments against independent CPU Bessels.
    take = np.linspace(0,P.size-1,35,dtype=int)
    vals = np.array([cp.asnumpy(arr.ravel()[take]) for arr in (A,B,H)])
    knots = P.ravel()[take,None]
    j0 = spherical_jn(0,knots*D/2)
    ref = np.array([j0@weights,j0@(D*D*weights),
                    (spherical_jn(1,knots*D/2)/knots)@(D*weights)])
    err = float(np.max(abs(vals-ref)))
    assert err < 1e-10
    wm = np.sqrt(r2+(138*L)**2)
    wp = np.sqrt(l*l+(138*L)**2)
    factor = (params()['alpha']/(pi**3*L))*2*kmax
    weight = (factor*w[:,None,None,None]*w[:,None]*w*jac*r2*r[:,None,None,None]
              *(1-z)**2*np.exp(-Q2/4)/(2*np.sqrt(wm*wp)))
    scalar = weight*C*(1-2*y*y)
    spinor = weight*S*4*y*y*(1-y*y)*r2*(1-z)
    PT2 = 16*r2*(1-z)**2*y*y*(1-y*y)/qsq
    def dot(array,coeff):
        # GPU sum with a compensated final block reduction.
        parts = cp.sum(array*cp.asarray(coeff),axis=(1,2,3))
        return fsum(cp.asnumpy(parts))
    rho = dot(A,scalar*(wm+wp)*(norm-t*t*Q2/4))-dot(B,scalar*(wm+wp)*t*t/4)
    rho_spin = dot(H,spinor*(wm+wp)*t*t)
    conv = dot(H,scalar*PT2*t)
    spin_current = dot(A,spinor*2*t)
    return dict(n=n,rho=rho,rho_spin=rho_spin,convection=conv,spin_current=spin_current,
                delta_MeV=fsum([rho,rho_spin,conv,spin_current]),moment_check=err,
                coulomb_cell_error=test_error)


def evaluate(state,spin):
    coarse = integrate(state,spin,32)
    fine = integrate(state,spin,52)
    change = abs(fine['delta_MeV']-coarse['delta_MeV'])
    assert change < 2e-5
    return dict(**fine,coarse=coarse,change_MeV=change,
                direct_phase_error=angular_check(float(state['t'])),
                GPU=cp.cuda.runtime.getDeviceProperties(0)['name'].decode())
