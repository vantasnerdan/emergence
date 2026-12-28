"""Finite-angle two-flavor interface with one collective SU(2) coordinate."""
import os
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
from math import pi, sqrt, sin, cos, fsum
from functools import lru_cache
import sys
from pathlib import Path
import numpy as np
from scipy.integrate import simpson, cumulative_simpson, solve_bvp
from scipy.optimize import brentq, minimize, minimize_scalar
from scipy.special import hyp0f1

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT/"scripts"))
from frontier_inputs import baseline, HADRONS
sys.path.insert(0,str(next(ROOT.glob("proposals/P289-*/attempts/0001"))))
from verify_p289 import solve_meson_matching, ALPHA_EM as EM, FP, HBAR
from frontier_inputs import MESON_INPUT
from sea import energy as energy_sea

mu, md = baseline("P305")["transfer"]["ud_MSbar_2GeV_MeV"]
MQ = .5*(mu+md)
VORTEX = baseline("P286","0001")["ano_dual_superconductor"]["p282_physical_match"]
AS = VORTEX["alpha_s_dirac_dual"]
SIGMA = 1e6*VORTEX["sigma_GeV2"]
BAG = SIGMA**2/(8*pi*(4/3)*AS)
K4, GW = HADRONS["P298"]
MV = 1000*VORTEX["m_V_anchor_GeV"]/FP
MP = solve_meson_matching(MESON_INPUT["r_ud"], MESON_INPUT["dK2_strong_MeV2"])
EA, A, BA = MP["ell"]*MP["a"], MP["a"]/FP**2, MP["beta"]*MP["a"]**2/FP**2
CC = GW/(2*pi*pi)


def integ(a,r):
    return float(simpson(a,x=r))


def primitive(a,r):
    return cumulative_simpson(a,x=r,initial=0.)


def solutions(e,m,x):
    """Regular j=1/2,3/2 free Dirac solutions. Entire through |e|=m."""
    z = -(e*e-m*m)*x*x/4
    j = hyp0f1(2.5,z)*x/3
    return np.array([hyp0f1(1.5,z), (e-m)*j,
                     (e+m)*hyp0f1(3.5,z)*x*x/15, -j])


def eigen(m,t):
    def bc(e):
        g,f = solutions(e,m,1.)[:2]
        return f*cos(t/2-pi/4)-g*sin(pi/4-t/2)
    return brentq(bc,-2.5,2.5,xtol=5.e-15)


def crank(e,m,t,x,norm):
    # K=1, positive parity. Solve (H-e) chi = sigma_z |K=0> in the ball.
    # D=sigma.r tau.r in the normalized l=0,2 pair.
    D = np.array([[1,-sqrt(8)],[-sqrt(8),-1]])/3
    G,F,H,K = solutions(e,m,x)
    dx = 1.e-5
    dg,df = (solutions(e+dx,m,x)[:2]-solutions(e-dx,m,x)[:2])/(2*dx)
    plus = (np.eye(2)+D)/2
    minus = np.eye(2)-plus
    s,c = sin(pi/4-t/2),cos(pi/4-t/2)
    # Stable even when t=pi/2
    def boundary(g,f):
        return (s*plus+c*minus)@f-(c*plus+s*minus)@g
    b = boundary(np.diag([G[-1],H[-1]]),np.diag([F[-1],K[-1]]))
    rhs = -boundary(np.array([dg[-1],0]),np.array([df[-1],0]))
    a,d = np.linalg.solve(b,rhs)
    return [(G*(dg+a*G)+sign*F*(df+a*F))*x*x/norm for sign in (1,-1)]


def inside(R,t,n=384):
    unit = HBAR/R
    m = MQ/unit
    e = eigen(m,t)
    x = np.linspace(0,1,n+1)
    g,f = solutions(e,m,x)[:2]
    norm = integ(x*x*(g*g+f*f),x)
    rho = x*x*(g*g+f*f)/norm
    j = 2*x*x*g*f/norm
    r = np.where(x==0,1.,x)
    J = 2*integ(rho/r*primitive(rho,x),x)
    K = 4/9*integ(j/r**2*primitive(x*j,x),x)
    polar, mixed = crank(e,m,t,x,norm)
    lam = 1.5*integ(polar,x)/unit
    Jmix = 1.5*integ((rho*primitive(polar,x)+polar*primitive(rho,x))/r,x)/unit
    scalar = 1.5*integ(mixed,x)/unit
    axial = integ(x*x*(g*g-f*f/3),x)/norm
    return dict(e=e*unit, oge=-2*AS*unit*(J+K), magnetic=-2*AS*unit*K,
                I=lam, mixed=scalar, axial=axial, J=J, K=K, Jmix=Jmix,
                r2=integ(x*x*rho,x),moment=integ(x*j,x), dtheta=-.5*unit*(g[-1]**2+f[-1]**2)/norm)


def fraction(t):
    return (t-sin(t)*cos(t))/pi


def exterior(R,t,n=640,L=10.,tol=2.e-6):
    a = R*FP/HBAR
    m = sqrt(A+BA)
    # No normal vector field strength on the pion side of a reflecting interface.
    def ode(r,y):
        F,p,u,v,h,w = y
        s,c = np.sin(F),np.cos(F)
        Z = 1+EA*(c-1)
        Zp = -EA*s
        wp = (v-u/r)/r
        dp = (-2*r*Z*p-.5*r*r*Zp*p*p-2*K4*s*c*p*p+Zp*s*s
              +2*s*c*(Z+K4*s*s/r**2)+r*r*s*(A+BA*c)
              +CC*wp*s*s)/(r*r*Z+2*K4*s*s)
        return np.vstack((p,dp,v,MV**2*u+CC*p*s*s/r,w,(2/r**2+MV**2)*h+CC*p*s*s))

    def bc(l,r):
        return [l[0]-t, l[3]-l[2]/a, l[5],
                r[1]+(m+1/L+1/(L*(1+m*L)))*r[0],
                r[3]+MV*r[2], r[5]+(MV+1/(L*(1+MV*L)))*r[4]]
    x = np.geomspace(a,L,150)
    z = t*(a/x)**1.25*np.exp(-m*(x-a)*.5)
    init = np.vstack([z,np.gradient(z,x),np.zeros((4,len(x)))])
    sol = solve_bvp(ode,bc,x,init,tol=tol,max_nodes=14000)
    if not sol.success:
        raise ValueError((sol.message,R,t))
    r = np.geomspace(a,L,n+1)
    F,p,u,v,h,w = sol.sol(r)
    s,c = np.sin(F),np.cos(F)
    Z = 1+EA*(c-1)
    grad = p*p+2*(s/r)**2
    V = A*(1-c)+.5*BA*s*s
    B = -p*s*s/(2*pi*pi*r*r)
    integB = 4*pi*r*r*B
    q = u/r
    wp = (v-q)/r
    def I(f):
        return integ(f,r)
    assert abs(I(integB)-fraction(t)) < 2e-6, (I(integB),fraction(t))
    Es = 4*pi*FP*I(r*r*(.5*Z*grad+K4*(s/r)**2*(p*p+.5*(s/r)**2)+V+.5*GW*B*q))
    pion = 8*pi/3/FP*r*r*s*s*(Z+K4*(p*p+(s/r)**2))
    tor = -4*GW/(3*pi*FP)*h*p*s*s
    inertia = pion+tor
    mag = (s*s/r)*(Z+K4*(p*p+(s/r)**2))+GW*r*B*q
    current = r*B
    P = (a*a*Z[0]+2*K4*s[0]**2)*p[0]
    dtheta = -4*pi*FP*(P-CC*q[0]*s[0]**2)
    ga = -8*pi/9*I(Z*(r*r*p+2*r*s*c)+K4*(2*s*s*p+2*r*s*c*(p*p+(s/r)**2))+CC*r*wp*s*s)
    tail = F[-1]*L**2/(1+m*L)*(3+3*m*L+(m*L)**2)
    ga += 8*pi/9*((L**2*Z[-1]+2*K4*s[-1]**2)*p[-1]*L+tail)
    pcac = 8*pi/9*(I(r**3*s*(A+BA*c-.5*EA*grad))+tail)
    assert abs(ga-pcac-8*pi/9*a*P) < 2e-4, (ga,pcac,8*pi/9*a*P)
    return dict(energy=Es, I=I(inertia), ga=ga, pcac=pcac, flux=dtheta,
                e_ext=I((integB*primitive(inertia,r)+inertia*primitive(integB,r))/r),
                q0=I(integB/r), q1=I(inertia/r),
                m_ext=I(mag*primitive(r**3*current,r)+current*primitive(r**3*mag,r)),
                m0=I(current),m1=I(mag),B=I(integB),r2=I(r*r*integB))


@lru_cache(maxsize=2000)
def profile(R,t,fine=False):
    if fine:
        return inside(R,t,n=768),exterior(R,t,n=1280,L=12.,tol=5e-8)
    return inside(R,t),exterior(R,t)


def terms(R,t,matched=False,pressure=1.,bare=False,fine=False):
    q,w = profile(R,t,fine)
    b = 1-fraction(t)
    lam = b*q['I']+w['I']
    assert lam > 0
    oge = q['oge']*(1 if bare else b*b)
    parts = dict(occupied=3*max(q['e'],0.),sea=energy_sea(R,t,matched),
                 bag=pressure*BAG*4*pi/3*(R/HBAR)**3, oge=oge,
                 mesons=w['energy'],rotor=.375/lam)
    return parts,lam


def mass(R,t,matched=False,pressure=1.,bare=False,fine=False):
    return fsum(terms(R,t,matched,pressure,bare,fine)[0].values())


def optimize_t(R,matched=False,pressure=1.,bare=False):
    opt = minimize_scalar(lambda t: mass(R,t,matched,pressure,bare),
                          bounds=(.01,pi-.01),method="bounded",options={"xatol":2e-6})
    assert opt.success
    return float(opt.x),float(opt.fun)


def electromagnetic(q,w,R,b,lam):
    """Isoscalar × isovector terms of the same two-flavor state. n minus p."""
    u = HBAR/R
    a = FP/u
    t3 = b*q["I"]/lam
    p = (b+w["B"]+t3+w["I"]/lam)*.5
    n = (b+w["B"]-t3-w["I"]/lam)*.5
    assert abs(p-1)+abs(n)<2.e-6
    # Normal-ordered core, exterior shell and both cross orderings.
    em = dict(E_in=-EM*u*b*b*q["Jmix"]/(3*lam),
              E_out=-.5*EM*FP*w["e_ext"]/lam,
              E_cross=-.5*EM*FP*(b*w["q1"]/lam+t3*w["q0"]))
    pref = 16*pi*pi*EM*FP/9
    em.update(M_in=EM*u*b*t3*q["K"]/3,
              M_out=pref*w["m_ext"]/(FP*lam),
              M_cross=12*pref*a*q["moment"]/(4*pi)*
              (b*w["m1"]/18+t3*w["m0"]/(8*FP*lam)))
    return em,[p,n]


def state(R,t,matched=False,pressure=1.,bare=False,fine=False):
    q,w = profile(R,t,fine)
    m,lam = terms(R,t,matched,pressure,bare,fine)
    b = 1-fraction(t)
    # Generalized cranking at first order in the isovector mass spurion.
    gS = b*q["mixed"]/lam
    mN = fsum(m.values())
    def sourced(T3,d):
        return mN+((T3-d*b*q["mixed"])**2-T3**2)/(2*lam)
    fh = (sourced(-.5,.1)-sourced(.5,.1))/.1
    assert abs(fh-gS)<1.e-10
    em,charge = electromagnetic(q,w,R,b,lam)
    # Total torque and boundary variation, including regulated occupation.
    h = 1.e-4
    def pieces(tau):
        return terms(R,tau,matched,pressure,bare,fine)[0]
    hi,lo = pieces(t+h),pieces(t-h)
    slope = {k:(hi[k]-lo[k])/(2*h) for k in hi}
    assert abs(slope["mesons"]-w["flux"]) < 2.e-4
    fac = 2*R/(9*HBAR)
    flux = fsum(slope.values())-slope['mesons']+w['flux']
    # Explicit interior breaking survives the surface Ward identity. For
    # an off-shell profile give the uncompensated torque separately.
    explicit = b*(q['axial']+fac*3*q['dtheta'])
    ga_out = w['pcac']-fac*w['flux']
    ga_in = explicit+fac*w['flux']
    ga = ga_in+ga_out
    dem = fsum(em.values())
    return dict(R_fm=R,theta=t,matched=matched,pressure_ratio=pressure,
                bare_color=bare,M_N=mN,energy=m,delta_N=1.5/lam-2*q['magnetic']*(1 if bare else b*b),
                B_in=b,B_out=w["B"],valence=q['e'],I=lam,I_in=b*q['I'],I_out=w['I'],
                flux=flux,slopes=slope,vector_charge_pn=charge,
                gA=ga,gA_in=ga_in,gA_out=ga_out,external_pcac=w['pcac'],
                gA_unbalanced=ga-fac*flux,gA_bare=b*q['axial']+w['ga'],
                A_beta=2*ga*(1-ga)/(1+3*ga*ga),
                gS=gS,EM=dem,em_terms=em,delta_np=(md-mu)*gS+dem)


def evaluate():
    cuts = [.3,.4,.5,.6,.7,.8,1.]
    result = dict(alpha_s=AS,bag_root_MeV=BAG**.25,quarks_MeV=[mu,md],scan={})
    for name,sch in [('raw',False),('matched',True)]:
        rows = []
        for R in cuts:
            t,y = optimize_t(R,sch)
            row = state(R,t,sch)
            assert abs(row["flux"]) < .02
            rows.append([R,t,y,row["gA"],row["gS"],row["EM"],row["delta_np"]])
        result["scan"][name] = rows
        assert all(j[2]>i[2] for i,j in zip(rows,rows[1:]))
        t = rows[0][1]
        opt = state(.3,t,sch)
        joint = minimize(lambda a: mass(*a,matched=sch), [.45,1.5],
                         bounds=[(.3,1.),(.01,pi-.01)], method='L-BFGS-B',
                         options=dict(eps=1e-6,ftol=1e-12))
        assert joint.success and abs(joint.fun-opt["M_N"]) < .001, joint
        radial = (mass(.3001,t,sch)-opt["M_N"])/.0001
        assert radial > 0
        opt['constrained_minimum'] = dict(joint_point=joint.x.tolist(),
            radial_slope_MeV_per_fm=radial,angular_residual_MeV=opt['flux'],
            omit_sea_residual_MeV=opt['flux']-opt['slopes']['sea'])
        assert abs(opt['constrained_minimum']['omit_sea_residual_MeV']) > 100
        opt['CM'] = translation(.3,t,opt["M_N"])
        reg = spectral_crank(.3,t)
        fine_reg = spectral_crank(.3,t,40,.05)
        assert max(abs(reg[k]-fine_reg[k]) for k in ('I','mixed')) < 1.e-10
        reg['gS'] = reg['mixed']/(reg['I']+opt['I_out'])
        reg['refined_completeness'] = fine_reg['completeness']
        opt['regulated_crank_control'] = reg
        fine = state(.3,t,sch,fine=True)
        check = {k:abs(fine[k]-opt[k]) for k in ("M_N","gA","gS","EM","I")}
        assert max(check.values()) < 1.e-4,check
        result[name] = opt
        result[name+"_refinement"] = check
    result["scan_columns"] = ["R_fm","theta","M_N","gA","gS","EM","delta_np"]
    result["half_pressure"] = [y-.5*BAG*4*pi/3*(r/HBAR)**3 for r,t,y,*_ in result["scan"]["raw"]]
    t,_ = optimize_t(.3,bare=True)
    result["bare_color_control"] = state(.3,t,bare=True)
    result["half_charge_error_if_added_to_full_core"] = fraction(pi/2)
    return result


def spectral_crank(R,t,cut=28,step=.12):
    """K0→K1 line, with exact PT occupation weights for both endpoints."""
    from scipy.special import erfc, erf
    from sea import roots, brackets
    unit = HBAR/R
    e = eigen(MQ/unit,t)
    m = MQ/unit
    a = pi/4-t/2
    d = np.array([[1,-sqrt(8)],[-sqrt(8),-1]])/3
    bp = ((sin(a)+cos(a))*np.eye(2)+(sin(a)-cos(a))*d)/2
    bg = ((sin(a)+cos(a))*np.eye(2)-(sin(a)-cos(a))*d)/2
    def mat(z):
        g,f,h,k = solutions(z,m,1.)
        return bp*np.stack([f,k],axis=-1)[...,None,:]-bg*np.stack([g,h],axis=-1)[...,None,:]
    def det(z):
        return np.linalg.det(mat(z))
    u = np.arange(-cut,cut,step)
    z = roots(det,*brackets(u,det(u)),())
    columns = np.linalg.svd(mat(z))[2][:,-1,:]
    x = np.linspace(0,1,385)
    g,f = solutions(e,m,x)[:2]
    G,F,H,K = solutions(z[:,None],m,x)
    def integrate(w):
        return simpson(w*x*x,x=x)
    norms = integrate(g*g+f*f)*(columns[:,0]**2*integrate(G*G+F*F)+
                                columns[:,1]**2*integrate(H*H+K*K))
    v = np.array([integrate(g*G+sign*f*F) for sign in (1,-1)])*columns[:,0]/np.sqrt(norms)
    assert np.sum(v[0]**2)<1+1.e-8
    i = np.array([inside(R,t)[k] for k in ('I','mixed')])
    scale = 775/unit
    weight = .5*(1+erf(e/scale))
    # The unweighted tail is exact by the inhomogeneous resolvent. The
    # remaining tail is exponentially small due to erfc(k/scale).
    k_weight = -.5*np.sign(z)*erfc(abs(z)/scale)
    correction = 1.5/unit*np.sum(v*v[0]*k_weight/(z-e),axis=1)
    out = weight*i-correction
    return dict(I=out[0],mixed=out[1],connected_weight=weight,
                finite_modes=len(z),completeness=np.sum(v[0]**2))


def translation(R,t,M):
    # Use the normalized B density to set the size of an illustrative
    # localized packet. Its momentum spread is *not* present in the rest state.
    from scipy.integrate import quad
    q,w = profile(R,t)
    r2 = (1-fraction(t))*R*R*q['r2']+(HBAR/FP)**2*w['r2']
    sd = HBAR*sqrt(3/r2)/2
    def packet(x):
        return sqrt(2/pi)*x*x*np.exp(-x*x/2)*(sqrt(M*M+(sd*x)**2)-M)
    recoil = quad(packet,0,14,epsabs=1.e-10)[0]
    assert 0 < recoil < 1.5*sd*sd/M
    return dict(baryon_rms_fm=sqrt(r2),localized_Gaussian_recoil_MeV=recoil,
                nonrelativistic_upper_MeV=1.5*sd*sd/M,
                projected_rest_recoil_MeV=0.)
