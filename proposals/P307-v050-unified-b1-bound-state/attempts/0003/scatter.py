"""The normal-ordered one-pion block on P307.2's translating scalar wall."""
import os
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
from math import fsum, sqrt, pi
from pathlib import Path
import json
import sys
import numpy as np
from scipy.special import roots_legendre, spherical_jn
from scipy.optimize import brentq
from scipy.linalg import eigh

OLD = Path(__file__).resolve().parent.parent/"0002"
sys.path.insert(0,str(OLD))
import wall
import ward
import sources

BRANCHES = json.loads((OLD/"results.json").read_text())["projected"]["branches"]
G = 1000*sqrt(wall.TUBE["sigma_GeV2"])
FP,MPI,SP = wall.FP,wall.MPI,wall.SP


def fixed(name,nk=72,stop=8.,nd=96,nw=112):
    row = BRANCHES[name]["stationary"]
    x = np.array([row[k] for k in ("L_fm","t","R_fm","depth")])
    gap = G if "tension" in name else wall.CENTROID-wall.MQ
    w = wall.Wall(gap=gap,vector="vector" in name,xp=np,nk=nk,stop=stop,nd=nd,nw=nw)
    return w,w.state(x)


def profile(q,w):
    s = q["R"]/q["L"]
    d = w.D
    shell = w.dmu*q["W"]*q["O"]**3
    cross = shell*np.exp(-.25*(d/s)**2)
    a = q["a"]
    return s, cross, -2*a*(2*pi)**1.5, .5*a*a*pi**1.5


def kernel(q,w,nt,reverse=False):
    """Bare QQ matrix in both spin channels, before division by N(k)."""
    s,cross,c1,c2 = profile(q,w)
    k,N,E = (q[key] for key in ("k","N","omega"))
    A = (N[:,None]+N)/2
    x,wt = roots_legendre(nt)
    r2 = k[:,None]**2+k**2
    kk = 2*k[:,None]*k
    V = np.zeros_like(kk)
    for u,y in zip(x,wt,strict=True):
        minus = r2-u*kk
        p = .5*np.sqrt(minus if reverse else r2+u*kk)
        C = np.sinc(p[:,:,None]*w.D/pi)@cross
        t = np.exp(-.25*s*s*minus)
        V += .5*y*u*t*(c1*t*A+c2*(A+C))
    return w.gap**2*s**3*V/np.sqrt(E[:,None]*E)


def soft_row(q,w):
    """Analytic derivative of the l=1 transfer kernel at zero external k."""
    s,cross,c1,c2 = profile(q,w)
    k = q["k"]
    A = .5*(q["N0"]+q["N"])
    C = np.sinc(k[:,None]*w.D/(2*pi))@cross
    slope = -.5*spherical_jn(1,k[:,None]*w.D/2)@(w.D*cross)
    t = np.exp(-.25*(s*k)**2)
    d = c1*t*A*s*s*k+c2*(.5*s*s*k*(A+C)+slope)
    return w.gap**2*s**3*t*d/(3*np.sqrt(MPI*q["omega"]))


def pole(q,w,U):
    """Two continuum resolvents plus independent dense P+Q diagonalization."""
    factor = np.sqrt(w.kmu/q["N"])
    V = U*factor[:,None]*factor
    assert np.max(abs(V-V.T))<1.e-9
    B = V+np.array([np.diag(row) for row in q["Q"]])
    eig,M = np.linalg.eigh(B)
    v = np.einsum("bik,bi->bk",M,q["V"])
    def secular(E):
        return E-q["core"]+fsum((v*v/(eig-E)).ravel())
    lower = min(eig.min(),q["core"])
    E = brentq(secular,lower-np.linalg.norm(v)-1,lower-1.e-9,xtol=1.e-11)
    amplitudes = -v/(eig-E)
    Z = 1/(1+fsum((amplitudes**2).ravel()))
    psi = sqrt(Z)*np.einsum("bik,bk->bi",M,amplitudes)
    F = psi/np.sqrt(q["N"]*w.kmu)
    n = len(w.k)
    H = np.zeros((1+2*n,1+2*n))
    H[0,0] = q["core"]
    H[0,1:] = H[1:,0] = q["V"].ravel()
    H[1:n+1,1:n+1],H[n+1:,n+1:] = B
    e,u = eigh(H)
    assert abs(e[0]-E)<1.e-8 and abs(u[0,0]**2-Z)<1.e-10
    residual = np.max(abs(H@np.r_[sqrt(Z),psi.ravel()]-E*np.r_[sqrt(Z),psi.ravel()]))
    assert residual<1.e-8
    return dict(q,E=E,F=F,psi=psi,Z=Z),dict(
        E=E,Z=Z,residual=residual,sector_probability=(psi**2).sum(axis=1).tolist(),
        QQ_min=eig[:,0].tolist(),next_discrete=e[1],
        scattering_MeV=np.sum((psi@V)*psi),offdiag_norm=np.linalg.norm(V-np.diag(V.diagonal())))


def moment(q,w,dk):
    """Use derivative of the integral equation, with a sample-only check."""
    L = q["L"]
    norm = sqrt(2*MPI*L**3)
    A0 = sqrt(q["Z"]/q["N0"])
    wt = w.dmu*q["W"]*q["O"]**2*q["f"]
    vertex = A0*sqrt(SP['vertex2'][0])*w.gap/FP*q["t"]*fsum(wt)/norm
    interaction = fsum(w.kmu*q["F"][0]*dk)
    gap = q["core"]+MPI-q["E"]
    slope = -(vertex+interaction)/(q["N0"]*gap)
    k = w.k[:5]
    fit = np.polynomial.polynomial.polyfit(k*k,q["F"][0,:5]/k,len(k)-1)[0]
    factor = -4*FP*MPI**2*A0*q["N0"]*L**4*3*SP["offdiag"][0]/norm
    aq,mq = ward.quark(q,w)
    am = ward.meson(q,w)
    current = sources.axial(w,q)
    assert abs(current["quark"]-aq)+abs(current["PQ"]-am)<1.e-10
    pion = slope*factor
    return dict(gA=current["total"],quark=aq,meson=am,explicit_quark=mq,
                denominator=gap,vertex_slope=vertex,rescatter_slope=interaction,
                pion_amplitude_slope=slope,extrapolated_slope=fit,
                explicit_pion=pion,pcac=mq+pion,defect=aq+am-mq-pion,
                patched_denominator_only=mq+pion*gap/MPI)



def multipole(q,w):
    """Angular integral by an independent addition theorem on both translates."""
    from scipy.special import spherical_in
    s,cross,c1,c2 = profile(q,w)
    k,N,E = q["k"],q["N"],q["omega"]
    A = (N[:,None]+N)/2
    x = s*s*np.outer(k,k)
    y = .25*s*s*np.add.outer(k*k,k*k)
    j = .5*np.outer(k,w.D)
    one = A*np.exp(-2*y)*spherical_in(1,x)
    two = A*spherical_in(1,x/2)
    for l in range(32):
        jl = spherical_jn(l,j)
        both = (jl*cross)@jl.T
        two += (-1)**l*(2*l+1)*both*spherical_in(l,x/2,derivative=True)
    return w.gap**2*s**3*(c1*one+c2*np.exp(-y)*two)/np.sqrt(E[:,None]*E)


def bound(q,w):
    """Threshold l=1 Birman-Schwinger test on the diagonal fixed Gaussian."""
    assert q["a"]==1
    mult = (w.gap*q["R"])**4
    def hs(n):
        # u=r²/(2R²), u'=u*x² on the lower triangle.
        u,wu = wall.grid(n,48.)
        x,wx = wall.grid(n,1.)
        def f(u):
            return 2*np.exp(-u)-np.exp(-2*u)
        exact = 16/9*mult*fsum(wu*u*f(u)*(f(u[:,None]*x*x)@(wx*x**4)))
        young = 16/27*mult*fsum(wu*u*f(u)**2)
        return sqrt(exact),sqrt(young)
    coarse = hs(48)
    fine = hs(80)
    upper = sqrt((16/27)*(1-4/9+1/16)*mult)
    assert abs(coarse[0]-fine[0])<1.e-8 and abs(fine[1]-upper)<1.e-12
    assert fine[0] < upper < 1
    return dict(local_min_MeV2=MPI**2-2*w.gap**2,GR=w.gap*q["R"],HS=fine[0],
                HS_coarse=coarse[0],upper_integrated=fine[1],upper_analytic=upper)



def threshold(w,q,U):
    # Inertia test for the two projected finite matrices at their own
    # zero-momentum bare thresholds. The metric has already been removed.
    floors = q["core"]+MPI+np.array([0.,q["direct_gap"]])
    values = []
    for row,edge in zip(q["Q"],floors,strict=True):
        assert min(row)>edge
        v = np.sqrt(w.kmu/q["N"]/(row-edge))
        values.append(np.linalg.eigvalsh(-U*v[:,None]*v)[-1])
    assert max(values)<1
    return dict(bare_thresholds=floors.tolist(),projected_BS=values)


def resolved(w,q,U):
    qp,result = pole(q,w,U)
    test = moment(qp,w,soft_row(q,w))
    assert abs(test["pion_amplitude_slope"]-test["extrapolated_slope"])<1.e-6
    assert abs(qp["Z"]+sum(result["sector_probability"])-1)<1.e-11
    return dict(result,**test,**threshold(w,q,U),nk=len(w.k),nd=len(w.D))


def controls(w,q,name):
    base = moment(q,w,0.)
    ref = BRANCHES[name]
    _,zero = pole(q,w,np.zeros((len(w.k),len(w.k))))
    assert abs(zero["E"]-ref["M_N"])<1.e-7
    assert abs(base["defect"]-ref["ward"]["pcac_defect"])<1.e-8
    patched = base["patched_denominator_only"]
    assert abs(patched-(.649420 if name=="tension_vector" else .93144))<1.e-5
    assert base["gA"]>patched+.7
    return dict(base,core=q["core"],E=zero["E"],Z=zero["Z"],
                patched_defect=base["gA"]-patched)


def evaluate():
    name = "tension_vector"
    w,q = fixed(name)
    U = kernel(q,w,56)
    factor = np.sqrt(w.kmu/q["N"])
    alt = multipole(q,w)
    error = np.max(abs((alt-U)*factor[:,None]*factor))
    assert error<1.e-7
    benchmark = controls(w,q,name)
    centroid = controls(*fixed("centroid_vector"),"centroid_vector")
    local = bound(q,w)
    fine = resolved(w,q,U)
    wc,qc = fixed(name,48,6.5,72,80)
    coarse = resolved(wc,qc,kernel(qc,wc,40))
    wh,qh = fixed(name,88,9.,112,128)
    high = resolved(wh,qh,kernel(qh,wh,64))
    for row in (coarse,high):
        assert abs(fine["E"]-row["E"])<.001
        assert abs(fine["gA"]-row["gA"])<1.e-6
        assert abs(fine["defect"]-row["defect"])<1.e-6
        assert max(abs(np.subtract(fine["projected_BS"],row["projected_BS"])))<1.e-4
    _,diagonal = pole(q,w,np.diag(U.diagonal()))
    _,wrong = pole(q,w,kernel(q,w,56,reverse=True))
    assert diagonal["E"]>fine["E"]+40 and wrong["E"]>fine["E"]+10
    assert fine["offdiag_norm"]>200 and fine["rescatter_slope"]>0
    assert abs(fine["defect"])>1.
    # Evaluate the full change in the projected pole, allowing both signs
    # of depth perturbation about the old a=1 constraint.
    def depth(a):
        qa = w.state([q["L"]*wall.HC,q["t"],q["R"]*wall.HC,a])
        return pole(qa,w,multipole(qa,w))[1]["E"]
    def slope(h):
        return (depth(1+h)-depth(1-h))/(2*h)
    d1,d2 = slope(.0002),slope(.0001)
    assert abs(d2-d1)<.001
    return dict(old_fixed=benchmark,centroid_control=centroid,diagonal_wall=local,
                state=fine,coarse=coarse,extended=high,multipole_max_error_MeV=error,
                diagonal_only_E=diagonal["E"],reversed_phase_E=wrong["E"],
                depth_slope_MeV=d2,depth_slope_coarse_MeV=d1)
