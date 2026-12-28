"""P308 warm exit in q=m1*t. Call prepare once per process family."""
import os
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
import sys
from math import hypot, pi, log, sqrt, exp, fsum
from pathlib import Path
from functools import lru_cache

import numpy as np
from scipy.integrate import solve_ivp, simpson, quad
from scipy.interpolate import CubicSpline
from numpy.polynomial import Chebyshev
from scipy.optimize import minimize_scalar

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(next(ROOT.glob("proposals/P306-*/attempts/0002"))))
import verify_p306_v2 as p

DENSITY = 2.742e8  # Omega h^2 per GeV of rho/s
BBN = .001
LIMIT = 162.


def hadrons(T, bath):
    # Conditional low-temperature gas in equilibrium through 1 MeV.
    masses = np.r_[0., .13957, 0., bath.masses[11:14,0]]
    g = np.array([2,3,6,4,4,4])
    e = np.hypot(masses[:,None]/T, bath.u)
    a = np.exp(-e)
    f = a/(1-np.where(np.arange(len(g))[:,None]<2,1.,-1.)*a)
    rho = fsum(g*((e*f)@bath.measure))*T**4/(2*pi*pi)
    P = fsum(g*((bath.u**2/e*f)@bath.measure))*T**4/(6*pi*pi)
    return P, (P+rho)/T


def thermal(T, bath, crossover):
    P, S, *_ = bath.state(T, T>=bath.tc)
    if T >= 2.:
        return P, S
    # A smooth pressure interpolation with exact P306 above 2 GeV.
    r = sqrt(T/2)
    r0 = sqrt(crossover/2)
    if r > .99:
        return P, S
    u = (T/crossover)**4*exp(2*(r/(1-r)-r0/(1-r0)))
    w = 1/(1+u)
    dw = -w*(1-w)*(4+r/(1-r)**2)
    ph, sh = hadrons(T,bath)
    return P+(ph-P)*w, S+(sh-S)*w+dw*(ph-P)/T


def kernel(T, bath, h, cut):
    _, s, _, _, shift, frac = bath.state(T,T>=bath.tc)
    poles = np.sqrt(bath.scalars**2+shift)
    ratios = poles/T
    decay = fsum(m**3*m*T/pi**2*p.bose_decay(m/T)
                 *p.width(m, sqrt(bath.v2*frac)*h*r)
                 for m,r in zip(poles[:4],bath.proj,strict=True))
    _, pairs = cut(ratios,bath.proj,frac*bath.radial2/T**2,(2*p.MX/T)**2,T>=bath.tc)
    scatter = 3*h*h*T**6/(64*pi)*pairs
    return p.EXPANSION*(decay+scatter)/(2*p.MX**2*s)


class Model:
    def __init__(self, level=1, crossover=.16):
        g = p.load("P303")
        self.D = g["transfer"]["D_GeV2"]
        self.modes = np.asarray(g["endpoints"]["masses_GeV"])
        self.mass = self.modes[0]
        self.beta = np.asarray(g["exchange"]["mode_charges"]["chi"])
        self.transfer = g["transfer"]
        self.hb = g["partners"]["h_b"]
        higgs = p.load("P305")
        h = higgs["transfer"] | {"charged_u_d_GeV":higgs["flavor"]["charged_u_d_GeV"]}
        tower, _, _ = p.first.strip(h["v_GeV"],max(h["charged_u_d_GeV"][0]))
        self.bath = b = p.Plasma(h,tower,1.)
        self.unit = b.state(200.,True)[2]
        self.r = sqrt(self.unit/(3*self.D))/self.mass
        self.crossover = crossover
        self.level = level
        u = np.linspace(log(BBN),log(LIMIT),1401*level)
        P,S = np.asarray([thermal(exp(t),b,crossover) for t in u]).T
        rho = S*np.exp(u)-P
        assert min(P)>0 and np.min(np.diff(rho))>0
        self.eos = CubicSpline(np.log(rho/self.unit),np.array([u,P/rho]).T,extrapolate=False)
        self.sbbn = S[0]
        E = self.eos.x
        self.press = Chebyshev.interpolate(lambda u:self.eos(u)[:,1],240+60*level,domain=[min(E),max(E)])
        self.fit_error = float(max(abs(self.press(E)-self.eos(E)[:,1])))
        assert self.fit_error < 1e-8
        self.fixed = {str(T): dict(grho=30*e/(pi*pi*T**4), gs=45*s/(2*pi*pi*T**3))
                      for T in (BBN,.05,.16,.5,2.) for ph,s in [thermal(T,b,crossover)]
                      for e in [s*T-ph]}
        cut = p.PairCut(24*level)
        self.adiabatic = 0.
        for lo, hi, hot in ((2., b.tc,False), (b.tc,200.,True)):
            u = np.linspace(log(lo), log(hi), (160 if not hot else 48)*level+1)
            # One-sided values across the P306 thermal transition.
            ts = np.exp(u)
            ts[-1 if not hot else 0] = b.tc+(1e-10 if hot else -1e-10)
            tab = [kernel(T,b,self.hb,cut) for T in ts]
            rho,jac = np.array([b.state(t,hot)[2:4] for t in ts]).T
            self.adiabatic += simpson(np.array(tab)*jac*np.sqrt(3*self.D/rho),x=u)
            if not hot:
                self.rate = CubicSpline(u,np.log(np.maximum(tab,1e-100))-log(self.mass))

    def background(self, energy_ratio, k, initial=1., lead=32., end=72.):
        I = energy_ratio
        r = self.r
        z0 = min(.01,r*sqrt(I)/(k*lead))
        x0 = log(z0/(1-z0))
        rho0 = initial*k*sqrt(I)*z0*z0/(2*r)
        def rhs(x,y):
            z = 1/(1+exp(-x))
            dz = 1/(1+exp(x))
            rho = exp(y[0])
            u,_ = self.eos(y[0])
            w = self.press(y[0])
            assert u<log(LIMIT)
            h = r*sqrt(I*dz*dz+rho)
            Q = 2*k*I*z*z*dz*dz
            rate = exp(self.rate(u)) if u>log(2.) else 0.
            return np.array([Q/rho-3*h*(1+w),h,rate-y[2]*Q/(rho*(1+w))])/(k*z)
        sol = solve_ivp(rhs,(x0,end),[log(rho0),0.,0.],method="DOP853",
                        rtol=1.e-9/self.level**3,atol=1.e-11/self.level**3,
                        dense_output=True,max_step=.30/self.level)
        assert sol.success
        peak = minimize_scalar(lambda x:-sol.sol(x)[0],bounds=(x0,12),method="bounded")
        self.max_T = exp(self.eos(-peak.fun)[0])
        y, N, prod = sol.y[:,-1]
        u0 = self.eos(y)[0]
        def remaining(u):
            _,_,rho,jac,*_ = self.bath.state(exp(u), False)
            return exp(self.rate(u))*jac/(r*sqrt(rho/self.unit))
        self.rem = quad(remaining,log(2),u0,epsabs=2.e-8,epsrel=2.e-8,limit=120)[0]
        self.C1 = self.rem+prod
        self.sol = sol
        self.u0 = u0
        self.N = N
        self.I, self.k = I,k
        return self.max_T, self.C1, N


    def orbit(self, n=120, low=BBN):
        # Gauss-Lobatto endpoints are unnecessary. On each phase use uniform
        # samples in logit(z), then uniform samples in log(rho) on the cooling tail.
        sol, I, k = self.sol, self.I, self.k
        x = np.linspace(sol.t[0],sol.t[-1],n+1)
        z = 1/(1+np.exp(-x))
        b = 1/(1+np.exp(x))
        y,N,_ = sol.sol(x)
        rho=np.exp(y)
        e = np.linspace(y[-1], float(self.eos.x[0]) if low==BBN else
                        log(self.bath.state(low,False)[2]/self.unit), n+1)
        t,_ = self.eos(e).T
        w = self.press(e)
        s = np.exp(e)*(1+w)*self.unit/np.exp(t)
        h = self.r*np.exp(e/2)
        # Pack integration factors dq/dindex separately. The shared endpoint
        # contributes two one-sided Simpson weights.
        a = np.exp(N-N[-1])
        u = np.r_[y,e]
        z = np.r_[z,np.ones(len(e))]
        b = np.r_[b,np.zeros(len(e))]
        a = np.r_[a,(s[0]/s)**(1/3)]
        parts=np.r_[(x[1]-x[0])/(k*z[:len(x)]),
                    (e[0]-e[1])/(3*h*(1+w))]
        coeff=np.ones(n+1)
        coeff[1:-1:2]=4.
        coeff[2:-1:2]=2.
        return u,z,b,a,parts*np.tile(coeff,2)/3,s[0]

    def jets(self, u, z, b, n):
        # Taylor coefficients in q. w_j represents d^j(p/rho)/du^j,
        # u=ln(rho/rho_200). D w_j = w_(j+1) D u.
        d = len(u)
        Z,R,H,V,F,U = np.zeros((6,n+1,d))
        W = np.zeros((n+1,n+1,d))
        Z[0]=z
        R[0]=np.exp(u)
        H[0]=self.r*np.sqrt(R[0]+self.I*b*b)
        t = self.press
        for j in range(n+1):
            W[j,0] = t(u)
            t = t.deriv()
        ZB = np.zeros_like(Z)
        for i in range(n+1):
            def prod(A,B):
                return np.einsum("ij,ij->j",A[i::-1],B[:i+1])
            # Compute V and rho-3p directly.
            V[i] = self.I*(b*b if not i else
                (-2*b*Z[i] + np.einsum("ij,ij->j",Z[i-1:0:-1],Z[1:i])))
            F[i] = 4*V[i]+R[i]-3*prod(R,W[0])
            if i==n:
                break
            ZB[i] = Z[i]*b - np.einsum("ij,ij->j",Z[i-1::-1][:i],Z[1:i+1])
            Z[i+1] = self.k*prod(Z,ZB)/(i+1)
            H[i+1] = -1.5*self.r**2*(R[i]+prod(R,W[0]))/(i+1)
            V[i+1] = self.I*(-2*b*Z[i+1] + np.einsum("ij,ij->j",Z[i:0:-1],Z[1:i+1]))
            R[i+1] = np.einsum("ij,ij->j",H[i+1::-1],H[:i+2])/self.r**2-V[i+1]
            U[i] = ((i+1)*R[i+1]-np.einsum("ij,ij->j",U[:i],R[i:0:-1]))/R[0]
            W[:n-i,i+1] = np.einsum("kij,ij->kj",W[1:n-i+1,i::-1],U[:i+1])/(i+1)
        return H,F

    def packet(self, n=160, order=8, low=BBN, resolved=False, detune=1.):
        u,z,b,a,dq,s0 = self.orbit(n,low)
        h, F = self.jets(u,z,b,2*order+2)
        def deriv(A):
            return np.arange(1,len(A))[:,None]*A[1:]
        def L(A):
            d = deriv(A)
            out=deriv(d)
            for j in range(len(out)):
                out[j] += 3*np.einsum("ik,ik->k",d[j::-1],h[:j+1])
            return out
        rho = np.exp(u)
        potential = 2.25*self.r**2*(self.I*b*b-rho*self.press(u))
        up = 4.5*h[0]*h[1]+3*h[2]
        upp = 4.5*(h[1]**2+2*h[0]*h[2])+9*h[3]
        # The unweighted norm of the time derivative of the equilibrium
        # is compensated by the proper phase-space radius.
        scale = DENSITY*self.unit**2/(2*self.D*(detune*self.modes)**2*s0)
        scale *= self.beta**2
        powers = [F]
        for _ in range(order+1):
            powers.append(-L(powers[-1]))
        outputs = []
        for r, norm in zip(detune*self.modes/self.mass, scale, strict=True):
            w = np.sqrt(r*r-potential)
            shift = fsum(-potential/(w+r)*dq)
            initial = -fsum(term[0,0]*r**(-2*i) for i,term in enumerate(powers[:-1]))
            speed = -fsum(term[1,0]*r**(-2*i) for i,term in enumerate(powers[:-1]))
            momentum = speed+1.5*h[0,0]*initial
            amplitude = a[0]**1.5*hypot(sqrt(w[0])*initial,momentum/sqrt(w[0]))/sqrt(r)
            phase = np.arctan2(-momentum/w[0],initial)+shift
            residual = fsum(abs(powers[-1][0])*a**1.5*dq/(np.sqrt(w*r)*r**(2*order)))
            variation = fsum(abs(np.diff(np.log(w))))/2
            error = amplitude*np.expm1(variation)+residual*exp(variation)
            if resolved:
                # Include the exponentially small jump as z is set to one.
                # Evaluate the endpoint difference analytically at leading
                # order and allow a factor four for momentum and higher jets.
                residual += 16*self.I*b[n]**2
                # First Picard iterate in the rotating frame. Integrate
                # by parts once and charge the tail to the error radius.
                mod = -up/(4*w*w)
                variation = fsum(abs(mod)*dq)
                tail = abs(mod[-1])/(2*w[-1]) + fsum(
                    (abs(upp)/(8*w**3)+3*up**2/(16*w**5))*dq)
                error = amplitude*(np.expm1(variation)-variation+tail)+residual*exp(variation)
                seed = amplitude*np.exp(1j*(phase-shift))
                transported = seed + seed.conjugate()*mod[0]/(2j*w[0])
                phase = np.angle(transported)+shift
                amplitude = abs(transported)
            outputs.append(dict(omega=norm*amplitude**2, phase_offset=phase,
                                carrier_per_q=r, q_end_estimate=fsum(dq),
                                tracking_start_upper=norm*(residual*exp(variation))**2,
                                variation=variation, residual_over_amplitude=residual/amplitude,
                                error_radius=error, amplitude=amplitude,
                                upper=norm*(amplitude+error)**2,
                                lower=norm*max(0.,amplitude-error)**2))
        return outputs


    def run(self, energy_ratio,k):
        peak, C, _ = self.background(energy_ratio,k)
        info = self.packet()
        assert max(z["residual_over_amplitude"] for z in info)<1e-3
        return dict(T_peak=peak, C1=C, Omega_osc=fsum(z["omega"] for z in info))


@lru_cache(None)
def prepare():
    return Model()


def envelope(model, k, initial=1., lead=32., n=8192):
    peak, C1, N = model.background(1.,k,initial,lead,end=30.)
    u,z,b,a,_,s = model.orbit(n,2.)
    H, F = model.jets(u,z,b,1)
    h0 = H[0,0]
    amp = model.unit*fsum(abs(np.diff(a**3*F[1]))/(a[1:]*a[:-1])**.75)
    factor = exp(2.25*h0*log(a[-1]/a[0]))
    init = sqrt(2*model.D*model.mass**2*model.unit)/abs(model.beta[0])*a[0]**1.5*(1+2*h0)
    om = DENSITY*model.beta[0]**2*((amp+init)*factor)**2/(2*model.D*model.mass**2*s)
    return dict(k=k,initial=initial,lead=lead,T_peak=peak,C1=C1,N_exit=N,T_exit=exp(model.u0),
                variation=amp,init=init,Omega_envelope=om,
                c_interval=[sqrt(max(0.,.12-om)/C1),sqrt(.12/C1)])


def check_transient(model):
    # Independent direct DOP853 check spanning 12 cycles near maximal forcing.
    # Unit local scale factor at q=0. Restart the fields at zero.
    x0 = -.5
    z0 = 1/(1+exp(-x0))
    u0 = model.sol.sol(x0)[0]
    checks = []
    for r in model.modes/model.mass:
        def rhs(q,Y):
            z,u,N,X,v,angle = Y
            R = exp(u)
            P = R*model.press(u)
            V = model.I*(1-z)**2
            h = model.r*sqrt(R+V)
            zd = model.k*z*z*(1-z)
            freq = sqrt(r*r-2.25*model.r**2*(V-P))
            F = 4*V+R-3*P
            return [zd,(2*model.I*(1-z)*zd-3*h*(R+P))/R,h,v,
                    r*r*(F-X)-3*h*v,freq]
        sol = solve_ivp(rhs,(0.,24.35*pi/r),[z0,u0,0.,0.,0.,0.],method='DOP853',
                        rtol=2e-12,atol=1e-13)
        assert sol.success
        z,u,N,X,v,angle = sol.y[:,[0,-1]]
        h,F = model.jets(u,z,1-z,4)
        w = np.sqrt(r*r-2.25*model.r**2*(model.I*(1-z)**2-np.exp(u)*model.press(u)))
        A = F[0]-(2*F[2]+3*h[0]*F[1])/r**2
        Ap = F[1]-(6*F[3]+3*h[1]*F[1]+6*h[0]*F[2])/r**2
        y = np.exp(1.5*N)*(X-A)
        yp = np.exp(1.5*N)*(v-Ap)+1.5*h[0]*y
        C = (np.sqrt(w)*y-1j*yp/np.sqrt(w))*np.exp(-1j*angle)
        checks.append(dict(rotation_error=abs(C[1]/C[0]-1),
                           wrong_rotation=abs(C[1]/C[0]*np.exp(2j*angle[1])-1)))
    return checks




def carrier(model, panels):
    # Phase modulo 2*pi at q ~ 1e14 requires more than binary64, even
    # with the background treated as exact. Keep inputs as binary64.
    import mpmath as mp
    with mp.workdps(36):
        x0, x1 = map(mp.mpf,model.sol.t[[0,-1]])
        t0 = (x1-x0+mp.exp(-x0)-mp.exp(-x1))/float(model.k)
        left, right = map(mp.mpf,model.press.domain)
        top = mp.mpf(model.sol.y[0,-1])
        span = (top-left)/2
        step = mp.pi/(2*panels)
        c = list(map(mp.mpf,model.press.coef[::-1]))
        nodes, weights = mp.gauss_quadrature(20,'legendre')
        def integrand(u):
            x2 = 4*(u-left)/(right-left)-2
            a=b=0
            for coeff in c[:-1]:
                a,b=coeff+x2*a-b,a
            return mp.exp(-u/2)/(1+c[-1]+a*x2/2-b)
        tail = mp.fsum(w*mp.sin(t)*integrand(left+span*(1-mp.cos(t)))
                       for i in range(panels) for w,x in zip(weights,nodes)
                       for t in [step*(2*i+1+x)])
        q = t0 + span*step*tail/(3*mp.mpf(model.r))
        return mp.nstr(q,29), [float(mp.fmod(q*mp.mpf(v),2*mp.pi))
                               for v in model.modes/model.mass]
def evaluate():
    model = prepare()
    params = [(.002,1.,32.),(.001,1.,32.),(.004,1.,32.),(.002,.1,60.),(.002,10.,45.)]
    cases = [envelope(model,*args) for args in params]
    peak, C1, _ = model.background(1.,.002)
    modes = model.packet(1280,resolved=True)
    om = fsum(row['omega'] for row in modes)
    c = sqrt((.12-om)/C1)
    direct = check_transient(model)
    scales = ((model.beta/model.beta[0])*(model.mass/model.modes)**2)**2
    assert np.allclose(scales,[1.,2.33e-98,4.80e-11,3.98e-99],atol=0,rtol=.005)
    assert max(q['rotation_error'] for q in direct)<1e-8
    assert min(q['wrong_rotation'] for q in direct)>1.
    assert max(q['error_radius']/q['amplitude'] for q in modes)<1e-8
    assert abs(model.adiabatic-35.13949)<.0001
    assert abs(peak-133.756)<.001 and abs(C1-34.7521)<.0001
    assert .014<cases[0]['Omega_envelope']<.0141
    assert cases[1]['T_peak']<peak<cases[2]['T_peak']
    assert max(abs(row['C1']/C1-1) for row in cases[3:])<1e-7
    assert np.allclose([row['N_exit'] for row in cases[3:]],[61.,46.],atol=.2)
    assert 0.<om<1e-34 and abs(c*c*C1+om-.12)<1e-15

    def summary(m, **kwargs):
        pack = m.packet(resolved=True, **kwargs)
        return dict(C1=m.C1,T_peak=m.max_T,Omega_osc=fsum(q['omega'] for q in pack),
                    phase_offset=pack[0]['phase_offset'], q=pack[0]['q_end_estimate'],
                    relative_radius=pack[0]['error_radius']/pack[0]['amplitude'])
    _, rough = carrier(model,30)
    q, fine = carrier(model,40)
    carrier_error = max(abs(np.exp(1j*(np.array(fine)-rough))-1))
    assert carrier_error < 1e-6
    absolute = dict(q_BBN=q, quadrature_chord_error=carrier_error,
                    radians=[(v+row['phase_offset'])%(2*pi) for v,row in zip(fine,modes)])
    comparisons = dict(coarse=summary(model,n=640),low_order=summary(model,n=640,order=5),
                       before_QCD=summary(model,n=640,low=2.),
                       detune=summary(model,n=640,detune=.9))
    assert abs(comparisons['detune']['Omega_osc']/om*.9**2-1)<1e-6
    assert comparisons['low_order']['relative_radius']>comparisons['coarse']['relative_radius']
    for name,level,cross in [('refined',2,.16),('shifted_QCD',1,.18)]:
        other = Model(level,cross)
        other.background(1.,.002)
        comparisons[name] = summary(other,n=1280)
        q, phase = carrier(other,50)
        absolute[name] = dict(q_BBN=q,light_radians=(phase[0]+comparisons[name]['phase_offset'])%(2*pi))
        comparisons[name]['g_rho_160MeV'] = other.fixed['0.16']['grho']
        assert abs(other.C1/C1-1)<1e-7
    for key,row in comparisons.items():
        if key != 'detune':
            assert abs(row['Omega_osc']/om-1)<1e-7
            assert abs(row['phase_offset']-modes[0]['phase_offset'])<1e-6
    # At and below 2 GeV no P306 parents survive the dimensionless Bose cutoff.
    assert kernel(2.,model.bath,model.hb,p.PairCut(24))==0.
    return dict(T_peak=peak,C1=C1,Omega_osc=om,c=c,adiabatic=model.adiabatic,
                initial='phi_j = dphi_j/dq = Y = 0',rho200_GeV4=model.unit,
                beta=model.beta.tolist(),masses_GeV=model.modes.tolist(),
                suppression=scales.tolist(),envelope=cases,modes=modes,direct=direct,
                fixed_interpolant_phase=absolute,convergence=comparisons,eos=model.fixed,
                EOS_max_abs_error=model.fit_error)


if __name__ == '__main__':
    import json
    print(json.dumps(evaluate(),indent=2,allow_nan=False))
