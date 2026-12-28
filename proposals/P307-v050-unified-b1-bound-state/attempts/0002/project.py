"""Stationarity and observable gates on a common P=0 solution."""
import os
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
from pathlib import Path
import sys
from math import sqrt, pi, fsum
import numpy as np
from scipy.optimize import root
from scipy.linalg import eigh

from wall import Wall, SP, MQ, DM, HC, FP, AS, OMEGA, TUBE, CENTROID, baseline
import sources
import crossed
import ward

sys.path.append(str(Path(__file__).resolve().parent.parent/"0001"))
import beta

P290 = baseline("P290","0001")["pillar1_warped_dirac_electron"]["zero_fit_M_rho"]["m0_exact_MeV"]
GAP = 1000*sqrt(TUBE["sigma_GeV2"])
TESTS = {
    "centroid": (CENTROID-MQ,False,[.60,.37,.52]),
    "tension": (GAP,False,[.28,.47,.40]),
    "centroid_vector": (CENTROID-MQ,True,[.79,.29,.56]),
    "tension_vector": (GAP,True,[.43,.29,.50]),
    "unrestricted_tension_vector": (GAP,True,[.48,.54,.33,3.3]),
}


def station(w,start,s=0):
    def extend(x):
        return x if len(x)==4 else np.r_[x,1.]
    def grad(x,h=2.e-5):
        if not s:
            return w.gradient(extend(x),h)[:len(x)]
        diff = h*np.eye(len(x))
        rows = w.batch([extend(v) for v in np.vstack([x+diff,x-diff])])
        return -np.diff(np.array([sources.flavor.solve(w,q,s) for q in rows]).reshape(2,-1),axis=0)[0]/(2*h)
    z = root(grad,start,options=dict(eps=1.e-9,factor=.10,xtol=1e-8))
    x = z.x
    assert max(abs(grad(x))) < .0002 and min(x)>0
    return extend(x),grad


def optimum(w,start):
    x,grad = station(w,start)
    y = x[:len(start)]
    hess = np.array([(grad(y+d)-grad(y-d))/.0004 for d in .0002*np.eye(len(y))])
    hess = (hess+hess.T)/2
    # Eliminate the negative Dirac direction by the implicit function theorem.
    a = np.arange(len(y))!=1
    reduced = hess[a][:,a]-np.outer(hess[1,a],hess[1,a])/hess[1,1]
    bounds = np.linalg.eigvalsh(reduced)
    assert hess[1,1]<0<bounds[0]
    finer = grad(y,1.e-5)
    assert max(abs(finer))<.0005
    wall_slope = w.gradient(x)[3]
    if len(start)==3:
        assert wall_slope < 0  # KKT sign for a <= 1
    q = w.state(x)
    return x,q,dict(L_fm=x[0],t=x[1],R_fm=x[2],depth=x[3],
        max_gradient=float(max(abs(finer))),radius_derivative_MeV_per_fm=finer[2],
        depth_derivative=wall_slope,lower_curvature=hess[1,1],reduced_curvatures=bounds.tolist())


def normalize(w,q):
    # Convert unit projected vector back to unit localized vector.
    A = q["Z"]/q["N0"]
    B = q["F"]**2*w.kmu
    local = A+fsum(B.flat)
    Wpi = (A+np.sum(B,axis=0)@w.j[1:])/local
    weight = w.dmu*q["O"]**3*q["W"]
    norm = fsum(weight*Wpi)
    assert abs(norm*local-1)<1e-11
    ppart = q["H0"]*A
    qpart = fsum((B*(q["H"]+q["N"]*q["omega"])).flat)
    mix = 2*sqrt(A)*fsum((q["F"]*w.kmu*q["Vraw"]).flat)
    quotient = fsum([ppart,qpart,mix])/(local*norm)
    assert abs(quotient-q["E"])<2e-8
    dims = q["Q"].size
    # Independent dense diagonalization before removing the overlap.
    G = np.diag(np.r_[q["N0"],np.tile(q["N"],2)])
    H = np.diag(np.r_[q["H0"],(q["H"]+q["N"]*q["omega"]).ravel()])
    H[1:,0] = H[0,1:] = (q["Vraw"]*np.sqrt(w.kmu)).ravel()
    eig,u = eigh(H,G,subset_by_index=(0,0))
    assert dims+1==len(G) and abs(eig[0]-q["E"])<1.e-7
    assert abs(u[0,0]**2*q["N0"]-q["Z"])<1.e-9
    assert abs(q["Z"]+sum(q["Ppi"])-1)<1.e-13
    assert np.max(q["W"])<=1 and abs(Wpi[0]-1)<1.e-4
    core_T = q["Z"]+SP["tau3"]@q["Ppi"]
    pi_T = 2*SP["pi3"]@q["Ppi"]
    gv = core_T+pi_T
    assert abs(gv-1)<1e-13 and abs(core_T-1)>.005
    return dict(translation_norm=norm,P_local=A/local,Z=q["Z"],Fock_weights=q['Ppi'].tolist(),
        qqq_U1=1., proton=(1+gv)/2,neutron=(1-gv)/2,core_T=core_T,pion_T=pi_T,gV=gv,
        Wpi_sample=Wpi[::12].tolist(),Wwall_sample=q["W"][::12].tolist(),
        Wpi_origin=(A+fsum(B.flat))/local,wall_drop_norm_factor=fsum(w.dmu*q["O"]**3*Wpi)/norm,
        pion_drop_norm_factor=fsum(weight)/norm,lowest_norm=q["N"].min(),
        dense_energy=eig[0],PP=ppart,QQ=qpart,PQ=mix,quotient=quotient)


def response(w,x,q):
    def shifted(s):
        z,_ = station(w,x[:3],s)
        return sources.flavor.solve(w,w.state(z),s),z[:3]
    d = .05
    n,u = shifted(d)
    p,v = shifted(-d)
    neutron,_ = shifted(DM/2)
    proton,_ = shifted(-DM/2)
    value = (n-p)/(2*d)
    ref = sources.scalar(w,q)["gS"]
    assert abs(value-ref)<1e-6 and np.linalg.norm(u-v)>1.e-6
    return dict(step_MeV=d,neutron=n,proton=p,derivative=value,shifted_n=u.tolist(),
                finite_np_strong_MeV=neutron-proton,
                shifted_p=v.tolist(),abs_error=abs(value-ref))


def current(w,q):
    axial = sources.axial(w,q)
    scalar = sources.scalar(w,q)
    em = sources.electric(w,q)
    cross = crossed.evaluate(q,SP)
    delta_em = em["full"]+cross["delta_MeV"]
    splitting = DM*scalar["gS"]+delta_em
    weak = beta.decay(splitting,axial["total"])
    # W3 probability weights enter once. P290 is a different electron control.
    weak["above_P290"] = bool(splitting>P290)
    weak["above_W3"] = bool(splitting>beta.me)
    return dict(M_N=q["E"],delta=sources.delta(w,q),gA=axial["total"],gS=scalar["gS"],
                axial=axial,scalar=scalar,EM_core=em,cross=cross,
                EM_MeV=delta_em,delta_np=splitting,weak=weak)


def branch(name):
    gap,vec,start = TESTS[name]
    w = Wall(gap=gap,vector=vec,nk=72,stop=8.,nd=96,nw=112)
    x,q,stationary = optimum(w,start)
    res = current(w,q)
    res.update(gap_input=gap,vector=vec,stationary=stationary,normalization=normalize(w,q),
               core=q["core"],undressed_gap=q["direct_gap"],free_threshold=3*(MQ+gap),
               ward=ward.evaluate(w,q))
    assert q["E"] < res["free_threshold"]
    if name=="tension_vector":
        res["reoptimized_FH"] = response(w,x,q)
    # Each control keeps the same physical profile. Removing the vertex
    # exactly deletes the entire pion probability and all crossed insertions.
    off = Wall(gap=gap,vector=vec,cloud=0.,nk=72,stop=8.,nd=96,nw=112).state(x)
    assert off["Z"]==1 and not np.any(off["F"]) and abs(off["E"]-q["core"])<1e-9
    assert abs(sources.axial(w,off)["PQ"])<1.e-14
    no_dressing = Wall(gap=gap,vector=vec,local=True,nk=72,stop=8.,nd=96,nw=112).state(x)
    expected = np.exp(-.5*w.ms*(q["a"]*FP)**2*pi**1.5*q["R"]**3*
                      (1-np.exp(-.25*(no_dressing["D"]*q["L"]/q["R"])**2)))
    assert max(abs(no_dressing["W"]-expected))<1.e-13
    res["local_omega_energy"] = no_dressing["E"]
    # Independent CPU tensors at the same resolution and a fully re-solved
    # coarser quadrature with a shorter momentum cutoff.
    cpu = Wall(gap=gap,vector=vec,nk=72,stop=8.,nd=96,nw=112,xp=np).state(x)
    assert abs(cpu["E"]-q["E"])<1e-7
    coarse = Wall(gap=gap,vector=vec)
    z,b,_ = optimum(coarse,start)
    low = current(coarse,b)
    error = {key:abs(low[key]-res[key]) for key in ("M_N","gA","gS","delta_np","EM_MeV")}
    assert error["M_N"]<.01 and max(v for k,v in error.items() if k!="M_N")<1e-4, error
    res.update(coarse_difference=error,coarse_point=z.tolist())
    return res


def evaluate():
    rows = {k:branch(k) for k in TESTS}
    return dict(branches=rows,P290=P290,W3=beta.me,f_pi=FP,alpha_s=AS,
                alpha_omega=OMEGA,delta_m=DM,average_mass=MQ)
