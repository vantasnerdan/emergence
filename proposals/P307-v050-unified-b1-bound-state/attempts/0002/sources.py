"""Operator insertions in the common nonorthogonal P and Q basis."""
import os
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
from math import pi, sqrt
import numpy as np
from scipy.special import spherical_jn
from scipy.optimize import brentq

import flavor
from wall import SP, FP, ALPHA, MQ, DM, pair, wave, overlap, vector_pair, MV, OMEGA, grid


def reduce(w,q,C,U,B,name,static,mag):
    # Integrate scalar, spin dot and (spin.Dhat)^2. j2 is the moving tensor.
    wt = w.dmu*q["W"]
    zero = wt@(static*C+mag*(U+B/3))
    c = w.j[1:]@(wt*C)
    u = w.j[1:]@(wt*(U+B/3))+w.j2[1:]@(wt*B/3)
    l = -w.j2[1:]@(wt*B)
    charge = SP["em_pair"] if name == "em_spin" else np.diag(SP["tau3"])*static
    block = (charge[None]*c[:,None,None]+SP[name][None]*u[:,None,None]
             +SP["longitudinal_"+name][None]*l[:,None,None])
    return zero,block


def contract(w,q,P,Q):
    return P*q['Z']/q['N0']+np.einsum('ik,kij,jk,k->',q['F'],Q,q['F'],w.kmu)


def electric(w,q):
    c,u,l = pair(q["t"],q["D"])
    a = ALPHA*q["O"]/q["L"]
    p,b = reduce(w,q,a*c,a*u,a*l,"em_spin",-1/3,-1/3)
    return dict(core=p/q["N0"],P=q["Z"]*p/q["N0"],full=contract(w,q,p,b))


def axial(w,q):
    D,t,L,R,k = (q[x] for x in ('D','t','L','R','k'))
    wt = w.dmu*q["W"]*q["O"]**2*q["f"]
    x = 1+t*t*(-.5+D**2/4)
    y = -.5*t*t*D**2
    p = 5/3*(wt@(x+y/3))
    a = w.j[1:]@(wt*(x+y/3))+w.j2[1:]@(wt*y/3)
    b = -w.j2[1:]@(wt*y)
    Q = a[:,None,None]*SP["axial"]+b[:,None,None]*SP["longitudinal"]
    diag = contract(w,q,p,Q)
    interference = contract(w,q,0,Q*np.array([[0,1],[1,0]]))
    # Noether spatial current -sigma grad pi + pi grad sigma. The
    # proton matrix element of component 3 is gA/2.
    chi = -(2*pi)**1.5*R**3*q["a"]*FP*np.exp(-.5*(k*R/L)**2)
    # Bra pion is tied to the bra cloud. One of the two translated
    # wall terms has cancelling phases, the other carries exp(-ik.d).
    h = (q["N0"]+q["N"])/2
    insertion = (4*k/L*chi*h/np.sqrt(2*q["omega"]*L**3))[None]*SP["offdiag"][:,None]
    transition = 2*sqrt(q["Z"]/q["N0"])*np.sum(w.kmu*insertion*q["F"])
    return dict(bare=p/q["N0"],quark=diag,ND=interference,PQ=transition,total=diag+transition)


def isospin(w,q,s,relax=True):
    # Odd part of each kernel under m -> m+s*tau3. Only the derivative
    # is used here. flavor.py builds the complete finite-source states.
    L,t,R,a,k,D = (q[x] for x in ('L','t','R','a','k','D'))
    o,h,f = q['O'],q['hq'],q['f']
    x = 1.5-D*D/4
    y = 1+.5*(L/R)**2
    xx = 1.5/y+(D*(L/R)**2/(4*y))**2-D**2/4
    profile = a*w.gap*np.exp(-(D*L/R)**2/(8*y))/y**1.5
    m = MQ+w.gap
    def shifted(z):
        # Gaussian rms momentum kinetic balance of the flavour doublet.
        ratio = lambda u: np.sqrt(u*u+1.5/L**2)+u
        v = t*ratio(m)/ratio(m+z) if relax else t+0*z
        b = wave(v,D)
        g = b*(2*v*x/L+(m+z)*(1-v*v*x)-profile*(1-v*v*xx))
        return v,b,overlap(v,D),g,np.array(pair(v,D))
    plus,minus = shifted(s),shifted(-s)
    dt,df,do,dh,dc = [(u-v)/2 for u,v in zip(plus,minus,strict=True)]
    wt = w.dmu*q["W"]
    dN = wt*(o**2*do)
    n0 = dN.sum()
    n = (w.j[1:]@dN)[:,None,None]*np.diag(SP["tau3"])
    # Each differentiated line occurs once in the one-body insertion
    # and twice in a spectator. Scalar field multiplies the norm.
    common = wt*(o**2*dh+2*h*o*do+q["wall"]*o**2*do)
    p = common.sum()
    Q = (w.j[1:]@common)[:,None,None]*np.diag(SP["tau3"])
    # A two-body struck derivative is half of the equal-mass derivative.
    color = -2*w.color/(3*L)
    p1,q1 = reduce(w,q,*(.5*color*o*dc),"oge_tau_spin",2.,2.)
    p2,q2 = reduce(w,q,*(color*do*np.array(pair(t,D))),"oge_spec_spin",1.,-5.)
    p_oge,b_oge = p1+p2,q1+q2
    pv,bv = 0.,np.zeros_like(b_oge)
    if w.vector:
        y,u = grid(96,11)
        weight = 2/pi*u*np.exp(-y*y/2)*y*y/(y*y+(L*MV)**2)
        moments = [weight@y**l for l in (0,2,4)]
        def kernel(z):
            return OMEGA/L*wave(z,D)**2*np.array(vector_pair(z,D,moments))
        p1,q1 = reduce(w,q,*(.25*o*(kernel(plus[0])-kernel(minus[0]))),"oge_tau_spin",2.,2.)
        p2,q2 = reduce(w,q,*(do*kernel(t)),"oge_spec_spin",1.,-5.)
        pv,bv = p1+p2,q1+q2
    # Finite source on the two sides of the off-diagonal PS vertex:
    # unequal lower slopes leave a displacement term in addition to k.
    vtx = SP["vertex_in"]+SP["vertex_out"]
    dif = SP["vertex_out"]-SP["vertex_in"]
    A = w.jh@(wt*.5*(f*dt+t*df)*o**2)
    B = w.jh@(wt*t*f*o*do)
    C = spherical_jn(1,np.outer(k,D)/2)@(wt*.5*f*dt*D*o**2)
    g = w.cloud*w.gap/FP*np.exp(-k*k/4)/np.sqrt(2*q["omega"]*L**3)
    dV = g*(k*(A*vtx[:,None]+B*SP["vertex_spec"][:,None])+C*dif[:,None])
    return p,Q,p_oge,b_oge,pv,bv,n0,n,dV


def derivative(w,q,relax=True):
    parts = [x.imag/1e-18 for x in isospin(w,q,1e-18j,relax)]
    p,Q,p1,q1,pv,bv,n0,n,dV = parts
    p0 = q['Z']/q['N0']
    b = q["F"]
    a = np.sum(n*b.T[:,:,None]*b.T[:,None,:],axis=(1,2))
    v = 2*sqrt(p0)*np.sum(dV*b*w.kmu)
    terms = dict(kinetic_scalar_wall=contract(w,q,p,Q),OGE=contract(w,q,p1,q1),
                 vector=contract(w,q,pv,bv),
                 vertex=v, pion_energy=w.kmu@(q["omega"]*a),
                 metric=-q["E"]*contract(w,q,n0,n))
    return terms,sum(terms.values())


def scalar(w,q):
    pieces,d = derivative(w,q)
    _,fixed = derivative(w,q,False)
    def diff(s):
        return (flavor.solve(w,q,s)-flavor.solve(w,q,-s))/(2*s)
    fd = diff(.025)
    assert abs(fd-d)<1.e-7 and abs(d-sum(pieces.values()))<1.e-12
    E,g0,h0,G,H,V = flavor.solve(w,q,0,True)
    assert abs(E-q["E"])<1.e-8 and abs(g0-q["N0"])<1.e-12 and abs(h0-q["H0"])<1.e-8
    assert np.max(abs(G-q["N"][:,None,None]*np.eye(2)))<1.e-12
    assert np.max(abs(V-q["Vraw"]))<1.e-8
    slope = -np.sum((q["V"]/(E-q["Q"]))**2)
    assert abs(q["Z"]*(1-slope)-1)<1.e-11
    bare = (w.dmu*q["W"]*q["O"]**2)@(2*q["f"]-q["O"])/q['N0']
    return dict(gS=d, impulse=bare, frozen_shape=fixed, contributions=pieces,
                FD=fd, finite_mixed_MeV=DM*diff(DM/2),pole_slope=slope,
                omit_residue=d/q["Z"],omit_norm=d-pieces["metric"])


def delta(w,q):
    # Same profiles; excited spin parent with its own virtual channels.
    spin = SP["delta_longitudinal_spin"]
    anis = q["anis"]
    Q = q["Q"]-(spin+1)[:,None]*anis/q['N']
    V = q["V"]*np.sqrt(SP["delta_vertex2"]/SP["vertex2"])[:,None]
    bare = q['core']+q['direct_gap']
    def secular(x):
        return x-bare+np.sum(V**2/(Q-x))
    threshold = Q.min()
    if not w.cloud:
        return dict(E=bare,gap=q['direct_gap'],threshold=threshold)
    E = brentq(secular,q['E']-500,threshold-1e-10)
    return dict(E=E,gap=E-q['E'],threshold=threshold,
                residue=1/(1+np.sum((V/(Q-E))**2)))
