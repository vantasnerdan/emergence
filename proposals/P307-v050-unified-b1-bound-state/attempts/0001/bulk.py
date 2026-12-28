"""P307 bulk axial-gauge minimization, on the same finite antipodal strip."""
import os
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")

from math import pi, fsum
from pathlib import Path
import sys
import numpy as np
import cupy as cp
from scipy.interpolate import BSpline
from scipy.linalg import eigh, solve_triangular
from scipy.optimize import minimize
from scipy.special import beta, betaincinv, roots_legendre, eval_legendre

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "scripts"))
from frontier_inputs import baseline, U_MEV as U, MESON_INPUT as mp, DELTA_M_MEV

p = baseline("P298","0001")["meson_tower_and_ksrf"]
V = p["p282_background"]["V_tot"]
G2 = p["p282_background"]["g5"]**2
FP = p["p282_background"]["f_pi_MeV"]
CBAR = p["pibeta_constrained_0p0119"]["cbar"]
N = 3
A = mp["a"]/U**2
BETA = mp["beta"]*mp["a"]
ELL = mp["ell"]*mp["a"]
CH = 4*pi*(FP/U)**2


def quad_grid(edges,order):
    x,w = roots_legendre(order)
    d = np.diff(edges)/2
    return (np.repeat(edges[:-1],order)+np.kron(d,x+1), np.kron(d,w))


def basis(edges,r):
    k = np.r_[[0.]*3,edges,[edges[-1]]*3]
    b = BSpline(k,np.eye(len(k)-4),3)
    return b(r)[:,:-1], b(r,1)[:,:-1]


def angular(u,n,odd):
    orders = np.arange(odd,2*n,2)
    b = np.array([eval_legendre(j,u) for j in orders]).T
    f = np.array([eval_legendre(j-1,u) if j else 0*u for j in orders]).T
    return (1-u*u)[:,None]*b,(f-u[:,None]*b)*orders-2*u[:,None]*b


def product(b,c):
    return np.einsum('ij,kl->ikjl',b,c).reshape(len(b)*len(c),-1)


def mixed_modes(E,F,w):
    lam, v = eigh(F.T@(w[:,None]*F),E.T@(w[:,None]*E))
    return lam,E@v


class Grid:
    def __init__(self,n,m,R,shift=1.,cs=1.):
        self.cs = cs
        edges = np.expm1(np.linspace(0.,np.log1p(R/2),n+1))*2
        r, wr = quad_grid(edges,5)
        u, wu = quad_grid([0.,.75,.98,1.],m*2+2)
        self.r, self.wr, self.u, self.wu = r,wr,u,wu
        self.R,self.m,self.n = R,m,n
        # u=v/V; the derivative P=du/ds is taken on the positive half.
        self.P = P = (1-betaincinv(.5,.4,5*V*u/beta(.5,.4)))**.4/V
        w = wr[:,None]*wu
        self.w = w
        self.l = (1.5*shift*CBAR*(1-u*u)*P/V)[None,:]
        self.t = 4*pi/G2/P
        self.RB,self.DR = b,d = basis(edges,r)
        b0,d0 = b[:,1:],d[:,1:]
        bn,dn = b0.copy(),d0.copy()
        bn[:,0] += b[:,0]
        dn[:,0] += d[:,0]
        self.bn,self.dn = bn,dn
        self.odd,self.even = [angular(u,m,i) for i in (1,0)]
        o,duo = self.odd
        e,due = self.even
        # Independent normalizable fields I,J,B, with B(0)=-I'(0).
        F, Fp = b0,d0
        self.nF = F.shape[1]
        I, Ir, Iu = product(b0,o),product(d0,o),product(b0,duo)
        J, Jr, Ju = product(b[:,2:],e),product(d[:,2:],e),product(b[:,2:],due)
        H, Hu = I.copy(),Iu.copy()
        Ib,Ibu = np.zeros_like(I),np.zeros_like(I)
        Ib[:,:m] = -product(b[:,:1],o)*3/edges[1]
        Ibu[:,:m] = -product(b[:,:1],duo)*3/edges[1]
        sh = [I.shape[1],J.shape[1],H.shape[1]]
        def rows(k,*pieces):
            return np.column_stack([np.zeros((len(I),count)) if q is None else q
                                    for count,q in zip(sh,pieces,strict=True)])
        self.mat = np.vstack([rows(0,t,None,None) for t in (I,Ir,Iu)] +
                             [rows(1,None,t,None) for t in (J,Jr,Ju)] +
                             [rows(2,Ib,None,H),rows(2,Ibu,None,Hu)])
        self.Fmat = np.vstack([F,Fp])
        self.base = np.r_[pi*b[:,0],pi*d[:,0]]
        self.R0 = np.array([2*np.arctan((1.95/x)**2)*np.exp(-.12*x) for x in r])
        self.f0 = np.linalg.lstsq(F,self.R0-self.base[:len(r)],rcond=None)[0]
        # Independent inverse for the electrostatic source with vanishing UV value.
        g, gp = angular(u,m+3,0)
        lm, rb = mixed_modes(bn,dn,wr*r**2)
        ln, v = eigh(gp.T@(wu[:,None]*gp/V),g.T@((wu/P)[:,None]*g))
        self.poisson = (rb, g@v, G2/(8*pi)/(lm[:,None]+ln))
        self.pref = (wr*CH)
        self.scale_basis()
        self.copy_gpu()

    def scale_basis(self):
        # Basis whitening by a fixed positive reference quadratic form.
        r,w = self.r[:,None],self.w
        i,ir,iu,j,jr,ju,b,bu = np.split(self.mat,8)
        w1 = (w*self.t).ravel()[:,None]
        w2 = (w*4*pi/(G2*V)).ravel()[:,None]
        rad = np.repeat(r,len(self.u))[:,None]
        lin = ir-b
        M = lin.T@(w1*lin) + jr.T@(w1*jr) + iu.T@(w2*iu) + ju.T@(w2*ju)
        M += bu.T@((rad**2*w2)*bu)/2+j.T@((w1/rad**2)*j)*2
        M += b.T@(w1*b)*.2
        self.mat = solve_triangular(np.linalg.cholesky(M),self.mat.T,lower=True).T
        F,Fp = np.split(self.Fmat,2)
        w = self.pref[:,None]
        M = F.T@(w*(2+A*r*r)*F) + Fp.T@(w*(r*r+1)*Fp)
        self.Fwh = np.linalg.cholesky(M)
        self.Fmat = solve_triangular(self.Fwh,self.Fmat.T,lower=True).T
        self.f0 = self.Fwh.T@self.f0

    def copy_gpu(self):
        self.gmat, self.gfmat, self.gbase = map(cp.asarray, (self.mat,self.Fmat,self.base))
        self.gr,self.gu = cp.asarray(self.r[:,None]),cp.asarray(self.u)
        self.gw,self.gt,self.gl,self.gpref = map(cp.asarray,(self.w,self.t,self.l,self.pref[:,None]))
        self.gpoisson = tuple(map(cp.asarray,self.poisson))

    def energy(self,x,detail=False):
        X = cp.asarray(x)
        r, u, l = self.gr, self.gu, self.gl
        w = self.gw
        w1 = w*self.gt
        w2 = w*(4*pi/(G2*V))
        F,Fp = (self.gbase+self.gfmat@X[:self.nF]).reshape(2,-1,1)
        sf,cf = cp.sin(F), cp.cos(F)
        i,ir,iu,j,jr,ju,b,bu = (self.gmat@X[self.nF:]).reshape(8,len(r),len(u))
        i, ir, iu = i+sf*u, ir+cf*Fp*u, iu+sf
        j, jr = j+cf,jr-sf*Fp
        b, bu = b+Fp*u, bu+Fp
        a0,c0 = ir-b*j, jr+b*i
        a,c = a0+l*bu*ju, c0-l*bu*iu
        t0 = i*i+j*j-1
        t = t0-l*(iu*iu+ju*ju)
        ym = cp.sum(w1*(t*t/r**2+2*(a*a+c*c)) + w2*(2*(iu*iu+ju*ju)+r*r*bu*bu))
        q = w/pi*(t0*bu - 2*(a0*ju-c0*iu))
        rb, g, inverse = self.gpoisson
        phi = rb@(inverse*(rb.T@q@g))@g.T * (self.cs*N/2)**2
        coul = cp.sum(phi*q)/2
        mass = cp.sum(self.gpref*r*r*A*((1-cf)+.5*BETA*sf**2))
        L5 = .5*self.gpref*ELL
        v5 = cp.sum(L5*(cf-1)*(r*r*Fp**2+2*sf**2))
        total = ym+coul+mass+v5
        h = w*phi/pi
        ga,gc = 4*w1*a,4*w1*c
        gt = 2*w1*t/(r*r)
        da,dc,dt = ga-2*h*ju,gc+2*h*iu,gt+h*bu
        di,dj,db = 2*i*dt+b*dc,2*j*dt-b*da,i*dc-j*da
        diu = 4*w2*iu+2*h*c0-l*(2*gt*iu+bu*gc)
        dju = 4*w2*ju-2*h*a0+l*(bu*ga-2*gt*ju)
        dbu = 2*w2*r*r*bu+h*t0+l*(ga*ju-gc*iu)
        gradx = self.gmat.T@cp.stack([di,da,diu,dj,dc,dju,db,dbu]).ravel()
        df = cp.sum(di*cf*u-da*sf*Fp*u+diu*cf-dj*sf-dc*cf*Fp,axis=1,keepdims=True)
        df += self.gpref*r*r*A*sf*(1+BETA*cf)+L5*sf*(4*(cf-1)*cf-r*r*Fp**2-2*sf**2)
        dfp = cp.sum(da*cf*u-dc*sf+db*u+dbu,axis=1,keepdims=True)
        dfp += 2*L5*(cf-1)*r*r*Fp
        gradf = self.gfmat.T@cp.vstack([df,dfp]).ravel()
        if detail:
            return [cp.asnumpy(v) for v in (F,Fp,i,j,b,iu,ju,bu,a0,c0,t0,q,phi)], [float(v)*U for v in (ym,coul,mass,v5)]
        vals = cp.concatenate((total[None],gradf,gradx)).get()
        return vals[0],vals[1:]

    def fit(self):
        x = np.r_[self.f0,np.zeros(self.mat.shape[1])]
        rng = np.random.default_rng(307)
        p = rng.normal(size=len(x))
        p /= np.linalg.norm(p)
        y = x+.02*p
        def fd(step):
            return (self.energy(y+step*p)[0]-self.energy(y-step*p)[0])/(2*step)
        assert abs(fd(1.e-6)-self.energy(y)[1]@p) < 1.e-6
        fit = minimize(self.energy,x,jac=True,method='L-BFGS-B',
                       options=dict(ftol=3.e-14,gtol=2e-8,maxiter=1500,maxcor=18))
        return fit


def bpst(n,m):
    # Rational compactification integrates the whole pion tail.
    edges = np.linspace(0,1,n+1)
    x,wr = quad_grid(edges,6)
    r = 2*x/(1-x)
    dx = (1-x)**2/2
    wr /= dx
    f,fp = basis(edges,x)
    f[:,1] += f[:,0]
    fp[:,1] += fp[:,0]
    f,fp = f[:,1:-1],fp[:,1:-1]*dx[:,None]
    S = p["p282_background"]["S"]
    t,wt = quad_grid([0,.33,.7,1.],m+4)
    s = t*S
    a2 = np.cosh(2.5*s)**.8
    wt *= S
    gs,dg = angular(t,m,0)
    lm,rb = mixed_modes(f,fp,wr*r*r)
    ln,VN = eigh(dg.T@((wt*a2)[:,None]*dg)/S**2,gs.T@(wt[:,None]*gs))
    inv = G2/(8*pi)/(lm[:,None]+ln)
    measure = 8*pi*wr*r*r
    def cost(y,details=False):
        rho,L = np.exp(y)
        z = L*np.tan(t*pi/2)
        dz = (1+(z/L)**2)*L*pi/(2*S)
        B = 4*rho**2/(r[:,None]**2+z**2+rho**2)**2
        ym = 1.5/G2*measure@(B**2@(wt*(1+a2*dz**2)))
        q = measure[:,None]*wt*dz*3*B**2/(8*pi*pi)
        cs = np.sum((rb.T@q@gs@VN)**2*inv)*(N/2)**2/2
        F = pi*(1-r/np.hypot(r,rho))
        dF = -pi*rho**2/np.hypot(r,rho)**3
        mass = CH*(wr*r**2)@(A*(2*np.sin(F/2)**2+BETA*np.sin(F)**2/2))
        l5 = CH*ELL/2*wr@((np.cos(F)-1)*(r*r*dF**2+2*np.sin(F)**2))
        pieces = np.array([ym,cs,mass,l5])*U
        if details:
            return dict(rho=rho,L=L,B=q.sum(),terms_MeV=pieces.tolist(),
                        total_MeV=sum(pieces))
        return sum(pieces)
    sol = minimize(cost,np.log([1.,1.]),method="BFGS",jac='3-point',tol=1e-5)
    row = cost(sol.x,True)
    row["stationary_log_gradient"] = float(np.linalg.norm(sol.jac))
    return row


def crank(grid, state, modes, anomaly=0.):
    """Body-frame linear response with the U(1) holonomy free on the faces."""
    F,Fp,i,j,b,iu,ju,bu,a0,c0,t0,_,phi = state
    sf,cf = np.sin(F),np.cos(F)
    u,wu = grid.u,grid.wu
    r = grid.r[:,None]
    ns = len(u)*len(r)
    Ga = Fp**2+2*sf**2/r**2
    gA = 2*CH/9*np.sum(grid.wr[:,None]*r**3*sf*(A*(1+BETA*cf)-.5*ELL*Ga))
    dI5 = 2*CH*ELL/3*np.sum(grid.wr[:,None]*r**2*(cf-1)*sf**2)

    # Scalar SU(2) compensator and spatial U(1). Derivatives are analytic.
    B,Dr = grid.RB,grid.DR
    even,de = angular(u,modes,0)
    odd,do = angular(u,modes,1)
    nr = B.shape[1]
    nsu = 1 + modes*(3*nr-4)
    nw = modes*(3*nr-4)
    def tensor(cols,start,terms,base=0.):
        out = np.zeros((ns,cols))
        if start:
            out[:,0] = np.broadcast_to(base,grid.w.shape).ravel()
        for index,radial,angle in terms:
            t = product(radial,angle)
            h = start + index*modes
            out[:,h:h+t.shape[1]] = t
        return out
    def su(r1,r2,e,o,f,g,h):
        return (tensor(nsu,1,[(0,r1,e)],f),
                tensor(nsu,1,[(0,-r1,e),(nr-1,r2[:,2:],e)],g),
                tensor(nsu,1,[(2*nr-3,r2[:,1:],o)],h))
    f,g,h = su(grid.bn,B,even,odd,1.,cf,-u*sf)
    fr,gr,hr = su(grid.dn,Dr,even,odd,0.,-sf*Fp,-u*cf*Fp)
    fu,gu,hu = su(grid.bn,B,de,do,0.,0.,-sf)
    L = np.array([eval_legendre(2*j,u) for j in range(modes)]).T
    v,vu = (tensor(nw,0,[(0,B[:,2:],o)]) for o in (odd,do))
    t,tr,tu = (tensor(nw,0,[(nr-2,y[:,1:],o)])
               for y,o in [(B,even),(Dr,even),(B,de)])
    w,wr = (tensor(nw,0,[(2*nr-3,y[:,1:],L)]) for y in (B,Dr))
    def flatten(x):
        return np.broadcast_to(x,grid.w.shape).reshape(-1,1)
    i,j,b,iu,ju,bu,a0,c0,t0,W0 = map(flatten,(i,j,b,iu,ju,bu,a0,c0,t0,phi/(N/2)))
    r,l = map(flatten,(r,grid.l))
    weight = 8*pi/(3*G2)*flatten(grid.w)
    wp = weight/flatten(grid.P)
    def form(x,y,d):
        return x.T@(d*y)
    def norm(d,*xs):
        return sum(form(x,x,d) for x in xs)
    S = norm(wp*r**2,fr)+norm(weight*r**2/V,fu)
    S += norm(2*wp*r**2,gr-b*h+l*hu*bu,hr+b*g-l*gu*bu)
    S += norm(2*wp,j*f-g-l*fu*ju,-h-i*f+l*fu*iu,
              f-j*g+i*h+l*(gu*ju-hu*iu),j*h+i*g-l*(hu*ju+gu*iu))
    S += norm(2*r**2*weight/V,gu,hu)
    S[0,0] += dI5
    dt,dw = r*tr+t,wr-vu
    W = norm(4*wp,t)+norm(2*wp,v,dt)+norm(weight/V,r*dw)+norm(2*weight/V,w,r*tu)
    cs = N*grid.cs/(6*pi)*flatten(grid.w)
    C = form(f,t0*dw+2*r*bu*t,cs)
    C += form(c0*g-a0*h,w,2*cs)+form(-c0*h-a0*g,r*tu,2*cs)
    C += form(iu*g+ju*h,dt,2*cs)+form(iu*h-ju*g,v,2*cs)
    cubic = form(w,-dt,2*cs*W0)+form(v,r*tu,2*cs*W0)+form(t,-r*dw,2*cs*W0)
    W -= cubic+cubic.T
    r = grid.r[:,None]
    psi,dp = (-np.einsum("ijk,j->ik",x.reshape(len(r),len(u),-1),wu) for x in (w,wr))
    d = CH/3*grid.wr[:,None]*r*r
    W += norm(d*(A*(cf+BETA*np.cos(2*F))+(anomaly/U)**2-.5*ELL*cf*Ga),psi)
    W += norm(d*ELL*(cf-1),dp,np.sqrt(2)*psi/r)
    p5 = form(psi,dp,d*ELL*sf*Fp)
    W -= p5+p5.T
    np.linalg.cholesky(W)
    invC = np.linalg.solve(W,C.T)
    I = S+C@invC
    np.linalg.cholesky(I)
    def result(orientation,mat):
        x = np.r_[1.,-np.linalg.solve(mat[1:,1:],mat[1:,0])]*orientation
        y = invC@x
        return x,y,float(x@mat@x)
    x,y,Irot = result(1.,I)
    xm,ym,Iminus = result(-1.,I)
    no_cs = result(1.,S)[2]
    strong = (d*(-(sf+BETA*np.sin(2*F))*psi
                 + ELL/2*(sf*psi*Ga-2*cf*Fp*dp-4*sf*psi/r**2))).sum(axis=0)@y
    dnp = -strong*mp["delta"]/U/Irot
    # Currents from the normal field strengths on the two UV faces.
    # Extrapolation is exact for the finite polynomial Galerkin spaces.
    def boundary(field,order,derivative=False):
        coeff = np.linalg.lstsq(
            np.polynomial.legendre.legvander(2*u-1,order),
            field.reshape(len(r),len(u)).T,rcond=None)[0]
        k = np.arange(order+1)
        return ((k*(k+1) if derivative else np.ones_like(k))@coeff)[:,None]
    iu1,ju1,bu1 = (boundary(field,2*grid.m) for field in (iu,ju,bu))
    gau = -2*CH/9*fsum((grid.wr[:,None]*(r*r*bu1+2*r*(iu1*cf-ju1*sf)
                           +ELL*(cf-1)*(r*r*Fp+2*r*sf*cf))).ravel())
    fu1,gu1,hu1,tu1 = (boundary(field,2*modes)
                       for field in (fu@x,gu@x,hu@x,tu@y))
    qB = -CH*boundary(phi,2*grid.m+6,True)/(N/2)**2
    qV = CH/(3*Irot)*(fu1+2*(cf*gu1-sf*hu1)+2*ELL*(cf-1)*sf**2)
    # Elastic spin-up matrix elements only. Isoscalar EM carries B/2.
    mB = CH*tu1/(4*(N/2)*Irot)
    mV = CH*(sf*iu1+cf*ju1+ELL*(cf-1)*sf**2)/(3*r)
    Qb,Qv,Mb,Mv = ((grid.wr[:,None]*r**2*field).ravel() for field in (qB,qV,mB,mV))
    big = np.maximum(r,r.T)
    small = np.minimum(r,r.T)
    alpha = 1/137.035999084
    el = -alpha*U/2*((Qb/Qb.sum())@(1/big)@(Qv/Qv.sum()))
    mag = 4*alpha*U/9*(Mb@(small/big**2)@Mv)
    return dict(I=Irot,I_no_mixed_cs=no_cs,delta_N_MeV=1.5*U/Irot,
                g_A_UV=gau, charge_B=Qb.sum(),charge_V=Qv.sum(),
                electric_MeV=el,magnetic_MeV=mag,delta_EM_MeV=el+mag,delta_np_MeV=dnp+el+mag,
                g_A=float(gA),g_S=float(dnp/DELTA_M_MEV),strong_MeV=float(dnp),
                crank_residual=float(max(abs(W@y-C.T@x).max(),abs((S@x+C@y)[1:]).max())),
                odd_residual=float(max(abs(x+xm).max(),abs(y+ym).max(),abs(Iminus-Irot))))



def relaxed(n,m,R,k,shift=1.):
    grid = Grid(n,m,R,shift=shift)
    z = grid.fit()
    state,terms = grid.energy(z.x,True)
    B = fsum(state[-2].ravel())
    norm = float(np.linalg.norm(z.jac))
    assert z.success and norm < 1.e-5 and abs(B-1.) < 1.e-8
    answer = crank(grid,state,k)
    assert answer["odd_residual"] < 1.e-10 and answer["crank_residual"] < 1.e-10
    assert abs(answer["charge_B"]-1.) < 1.e-4 and abs(answer["charge_V"]-1.) < .01
    assert abs(answer["g_A_UV"]-answer["g_A"]) < .005
    answer.update(radial_cells=n,angular_modes=m,crank_modes=k,box=R,
                  B=B,gradient=norm,coefficients=len(z.x),iterations=int(z.nit),
                  terms_MeV=terms,M_classical_MeV=fsum(terms),
                  M_N_MeV=fsum(terms)+.25*answer["delta_N_MeV"])
    if shift and k == 4:
        answer["singlet_mass_900_MeV"] = crank(grid,state,3,900.)
    return answer


def evaluate():
    gpu = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["name"].decode()
    trial = bpst(88,26)
    assert abs(trial["total_MeV"]-1460.50) < .15 and abs(trial["B"]-1.) < 1.e-8
    assert trial["stationary_log_gradient"] < 1.e-3
    unshifted = relaxed(22,4,32,3,shift=0.)
    coarse = relaxed(24,4,32,3)
    best = relaxed(30,5,46,4)
    assert best["M_classical_MeV"] > unshifted["M_classical_MeV"]+100
    for key,tol in (("M_N_MeV",.2),("g_S",.002),("g_A",.003),("delta_EM_MeV",.003)):
        assert abs(best[key]-coarse[key]) < tol
    assert best["I"] > best["I_no_mixed_cs"] and best["g_S"] < 0
    assert abs(best["singlet_mass_900_MeV"]["g_S"]) < .5*abs(best["g_S"])
    return dict(device=gpu,cupy=cp.__version__,terms_order=["YM","CS","mass","L5"],
                BPST_no_shift=trial,relaxed_no_shift=unshifted,coarse=coarse,state=best)
