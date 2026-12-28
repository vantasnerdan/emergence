"""Second variation of the two-source proper-time chiral bag trace."""
import os
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
from math import pi, sin, cos, sqrt
from functools import lru_cache
import numpy as np
from scipy.special import spherical_jn, erfc, roots_legendre

import bag
import sea


def half(j,J,M,s):
    """CG(j,M-s/2; 1/2,s/2 | J,M), s = ±1."""
    if abs(M-s/2)>j or abs(M)>J:
        return 0.
    return (sqrt((j+.5+s*M)/(2*j+1)) if J>j
            else -s*sqrt((j+.5-s*M)/(2*j+1)))


def angular(k):
    # D = (sigma.tau + sigma_r (sigma.tau) sigma_r)/2.
    # Only l=K can contain the spin-isospin singlet.
    j = np.arange(abs(k-.5),k+1.,1.)
    u = np.array([sum(s*half(k,i,k+s/2,s)*half(i,k,k,-s)
                      for s in (-1,1))/sqrt(2) for i in j])
    assert abs(u@u-1)<1.e-13
    return j,np.eye(len(j))-2*np.outer(u,u)


def eigenvalues(k,h,t,m,cut,step):
    a = pi/4-t/2
    out = []
    if k == 0:
        grid = np.arange(-cut,cut+step,step)
        args = (m,a if h==1 else pi/2-a)
        out.extend(h*sea.roots(sea.low,*sea.brackets(grid,sea.low(grid,*args)),args))
    else:
        for sign in (-1,1):
            grid = sign*np.arange(.5*k,cut+step,step)
            for branch in (0,1):
                args = (m,cos(t),h*sin(t),k,branch)
                l,r = sea.brackets(grid,sea.high(grid,*args))
                out.extend(h*sea.roots(sea.high,l,r,args))
    return np.sort([e for e in out if abs(e)<cut])


def modes(k,h,t,m,cut,step,n):
    j,D = angular(k)
    e = eigenvalues(k,h,t,m,cut,step)
    p = np.sqrt(e*e-m*m)
    z,w = nodes(n)
    pq = p[:,None]*np.r_[z,1.]
    g,f = [],[]
    for i in j:
        l = k if h==1 else int(2*i-k)
        sign = int(2*(i-l))
        g.append(spherical_jn(l,pq))
        f.append(sign*(p/(e+m))[:,None]*spherical_jn(l+sign,pq))
    g,f = np.stack(g,axis=-1),np.stack(f,axis=-1)
    a = pi/4-t/2
    C = (cos(a)+sin(a))*np.eye(len(j))
    S = (cos(a)-sin(a))*D
    bc = (C-S)*f[:,-1,None,:]-(C+S)*g[:,-1,None,:]
    _,s,Q = np.linalg.svd(bc)
    assert s[:,-1].max()<1.e-9,(k,h,s[:,-1].max(),e[np.argmax(s[:,-1])])
    g,f = [v[:,:-1,:]*Q[:,None,-1,:]*w[None,:,None] for v in (g,f)]
    norm = np.sum(g*g+f*f,axis=(1,2))**.5
    g,f = [v/norm[:,None,None] for v in (g,f)]
    overlap = sum(v.reshape(len(e),-1)@v.reshape(len(e),-1).T for v in (g,f))
    assert np.max(abs(overlap-np.eye(len(e)))) < 1.e-8
    return j,e,g,f


@lru_cache(None)
def nodes(n):
    x,w = roots_legendre(n)
    z = (x+1)/2
    return z,z*np.sqrt(w/2)


def response(k,h,block,other,unit,flow,potential):
    j,e,g,f = block
    J,r,G,F = other
    l = k+int(block is not other)
    u,v = np.nonzero(j[:,None]==J)
    transfer = np.array([
        [sum(s*half(a,k,m,s)*half(a,l,m,s) for s in (-1,1)) for a in j[u]]
        for m in range(-k,k+1)])
    gram = transfer.T@transfer
    U = np.array([g[:,:,a]@G[:,:,b].T for a,b in zip(u,v)])
    L = np.array([f[:,:,a]@F[:,:,b].T for a,b in zip(u,v)])
    vtx = U+L
    mixed = U-L
    electric = np.array([(g[:,:,a]*potential)@G[:,:,b].T+
                         (f[:,:,a]*potential)@F[:,:,b].T for a,b in zip(u,v)])
    products = np.array([np.einsum('ab,aij,bij->ij',gram,vtx,X)
                         for X in (vtx,mixed,electric)])
    scale = 775/unit
    def weight(z):
        return -.5*np.sign(z)*erfc(abs(z)/scale)
    we = weight(e)
    occupied = k == 0 and h == 1 and flow
    line = np.argmin(abs(e))
    if occupied and e[line] > 0:
        we[line] += 1
    diff = r-e[:,None]
    distinct = abs(diff)>1.e-8
    kernel = np.where(distinct,(we[:,None]-weight(r))/np.where(distinct,diff,1.),
                      -np.exp(-(e[:,None]/scale)**2)/(sqrt(pi)*scale))
    pair = (1 if k==l else 2)*.75/unit*products*kernel
    return pair.sum(axis=(1,2)),pair[:,line,:].sum(axis=1) if occupied else np.zeros(3)


def coulomb(R,t,n):
    x = np.linspace(0,1,1025)
    m = sea.MQ*R/sea.HC
    g,f = bag.solutions(bag.eigen(m,t),m,x)[:2]
    rho = x*x*(g*g+f*f)
    rho /= bag.integ(rho,x)
    r = np.where(x==0,1.,x)
    u = bag.primitive(rho/r,x)
    return np.interp(nodes(n)[0],x,bag.primitive(rho,x)/r+u[-1]-u)


def total(R,t,cut,kmax,step=.17,n=128,flow=True,potential=None):
    unit = sea.HC/R
    sectors = np.zeros((kmax+1,3))
    line = np.zeros(3)
    if potential is None:
        potential = coulomb(R,t,n)
    for parity in (-1,1):
        prev = None
        for k in range(kmax+1):
            h = parity*(-1)**k
            cur = modes(k,h,t,sea.MQ/unit,cut,step,n)
            sectors[k] += response(k,h,cur,cur,unit,flow,potential)[0]
            if prev is not None:
                q,w = response(k-1,-h,prev,cur,unit,flow,potential)
                sectors[k] += q
                line += w
            prev = cur
    return sectors,line


def calculate(row,cut,kmax,n,step):
    R,t = row['R_fm'],row['theta']
    potential = coulomb(R,t,n)
    sectors,line = total(R,t,cut,kmax,step,n,True,potential)
    ref,_ = total(R,0.,cut,kmax,step,n,False,potential)
    # At MIT the spatially constant isospin generator commutes with H.
    # Its degenerate block is an independent heat-trace normalization.
    unit = sea.HC/R
    scale = 775/unit
    z,d,_ = sea.levels(sea.MQ/unit,0.,lim=18)
    expected = -.75/(unit*sqrt(pi)*scale)*np.dot(d,np.exp(-(z/scale)**2))
    assert abs(ref[:,0].sum()-expected)<1.e-12 and abs(ref[:,1].sum())<1.e-12
    out = sectors-ref
    return out,line,ref.sum(axis=0)


def update(row,polar):
    I,C,J = polar
    b = row['B_in']
    lam = row['I_out']+I
    assert lam > 0
    q,w = bag.profile(row['R_fm'],row['theta'])
    em,pn = bag.electromagnetic(dict(q,I=I/b,Jmix=J/b),w,row['R_fm'],b,lam)
    dem = sum(em.values())
    dm = .375*(1/lam-1/row['I'])
    return dict(M_N=row['M_N']+dm,rotor_change_MeV=dm,delta_N=row['delta_N']+4*dm,
                I=lam,I_in=I,scalar_in=C,weighted_coulomb=J,vector_charge_pn=pn,
                gS=C/lam,gA=row['gA'],EM=dem,em_terms=em,
                delta_np=(bag.md-bag.mu)*C/lam+dem)


def restore(row,state):
    """Fixed radius, re-optimize the angle with full PT response."""
    from scipy.optimize import minimize_scalar
    R,t,scheme = row['R_fm'],row['theta'],row['matched']
    @lru_cache(None)
    def mit(r):
        return total(r,0.,64,7,.19,96,False)[0][:,0].sum()
    @lru_cache(None)
    def corrected(angle,r=R):
        sectors,_ = total(r,angle,64,7,.19,96)
        q,w = bag.profile(r,angle)
        oldI = w['I']+(1-bag.fraction(angle))*q['I']
        newI = w['I']+sectors[:,0].sum()-mit(r)
        return bag.mass(r,angle,scheme)+.375*(1/newI-1/oldI)
    step = .0002
    def torque(angle):
        return (corrected(angle+step)-corrected(angle-step))/(2*step)
    state['flux'] = torque(t)
    state['gA_unbalanced'] = state['gA']-2*R/(9*bag.HBAR)*state['flux']
    opt = minimize_scalar(corrected,bounds=(t-.15,t+.15),method='bounded',
                          options=dict(xatol=1.e-6))
    theta = float(opt.x)
    assert opt.success and abs(theta-t)<.14
    shifted = bag.state(R,theta,scheme)
    polar = calculate(shifted,144,9,192,.11)[0].sum(axis=0)
    result = update(shifted,polar)
    assert abs(result['M_N']-opt.fun)<.001
    slope = (corrected(theta,R+.0001)-opt.fun)/.0001
    result.update(theta=theta,flux=torque(theta),radial_MeV_per_fm=slope,
                  B_in=shifted['B_in'],B_out=shifted['B_out'])
    assert abs(result['flux'])<.01 and abs(state['flux'])>1.
    return result


def evaluate(bag_results):
    results = {}
    for name in ('raw','matched'):
        row = bag_results[name]
        coarse = calculate(row,64,7,96,.19)[0]
        fine,line,ref = calculate(row,144,9,192,.11)
        polar = fine.sum(axis=0)
        error = abs(polar-coarse.sum(axis=0))
        assert max(error)<1.e-8 and np.max(abs(fine[7:]))<1.e-19
        control = row['regulated_crank_control']
        assert max(abs(line[0]-control['I']),abs(line[1]-control['mixed'])) < 1.e-9
        state = update(row,polar)
        state['restationary'] = restore(row,state)
        state.update(coarse=update(row,coarse.sum(axis=0)),
                     cut_error=error.tolist(),K_blocks=fine.tolist(),MIT=ref.tolist(),
                     flowing_line=line.tolist(),omit_MIT=update(row,polar+ref))
        results[name] = state
    return results
