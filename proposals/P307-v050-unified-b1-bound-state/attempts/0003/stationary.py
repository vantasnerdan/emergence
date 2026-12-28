"""Stationary Ritz pairs on the positive-curvature reduced Dirac branch."""
import os
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
import numpy as np
import cupy as cp
from scipy.optimize import root
from coherent import Project, DM


def stationary(p,seed,s=0.):
    h = 1.e-5
    I = np.eye(len(seed))*h

    def gradient(x):
        plus,minus = p.energies(np.vstack([x+I,x-I]),s).reshape(2,-1)
        return (plus-minus)/(2*h)

    res = root(gradient,seed,tol=1.e-8)
    err = np.max(abs(res.fun))
    assert err<2.e-5,(err,res.x)
    return res.x,err


def curvature(p,x):
    h = 5.e-5
    I = np.eye(len(x))*h
    i,j = np.triu_indices(len(x))
    points = np.vstack([x+a*I[i]+b*I[j] for a,b in ((1,1),(-1,-1),(1,-1),(-1,1))])
    a,b,c,d = np.concatenate([p.energies(t) for t in np.array_split(points,11)]).reshape(4,-1)
    H = np.empty((len(x),len(x)))
    H[i,j] = H[j,i] = ((a-c)+(b-d))/(4*h*h)
    m = np.arange(len(x))!=1
    reduced = H-np.outer(H[1],H[1])/H[1,1]
    spectrum = np.linalg.eigvalsh(reduced[m][:,m])
    assert H[1,1]<0 and min(spectrum)>0
    return dict(lower_spinor=H[1,1],schur=spectrum)


def sector(seed,delta=False):
    # Continue the Gaussian overlap seed to a deep, regular dipole and
    # restart from two dilations, then release every field coordinate.
    L,t,R,a = seed
    start = [L/2,t+.275,.90*R,2.65*a,1.11*R,-1.8]
    coarse = Project(27,7,5,58,xp=np,delta=delta)
    one,_ = stationary(coarse,start)
    y = np.r_[one[:2],one[2:]*[.8,1.15,.9,1],one[2:]*[1.27,.97,1.2,.98]]
    base,_ = stationary(coarse,y)
    p = Project(36,10,6,84,delta=delta)
    x,err = stationary(p,base)
    state = p.solve(x)
    E,N,H,u = [state[k] for k in ('E','N','H','c')]
    eigerr = np.linalg.norm((H-E*N)@u)
    norm = u@N@u
    assert abs(norm-1)<1.e-12 and eigerr<1.e-9 and min(np.linalg.eigvalsh(N))>0
    refined = Project(46,12,8,108,xp=np,delta=delta)
    E2 = refined.energies(x[None])[0]
    assert abs(E2-E)<1.e-5 and E<coarse.solve(one)['E']
    out = dict(single_x=one,single_E=coarse.solve(one)['E'],x=x,energy_MeV=E,
               quadrature_shift=E2-E,gradient_inf=err,eigen_residual=eigerr,norm=norm,
               curvature=curvature(p,x),**{k:state[k] for k in ('N','H','c','levels','contributions')})
    return p,state,out


def flavor(p,x,gs):
    def mirror(dm):
        out = []
        for s in (-dm/2,dm/2):
            y,err = stationary(p,x,s)
            out.append(dict(orbit=y,energy=p.energies(y[None],s)[0],gradient_inf=err))
        return dict(proton=out[0],neutron=out[1],gap=out[1]['energy']-out[0]['energy'])
    small,full = mirror(.02),mirror(DM)
    slope = small['gap']/.02
    assert abs(gs-slope)<1.e-7
    return dict(gS=gs,small=small,full=full,slope=slope,linear_MeV=DM*gs)
