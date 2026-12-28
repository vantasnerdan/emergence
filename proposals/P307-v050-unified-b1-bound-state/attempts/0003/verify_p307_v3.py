"""P307.3 projected O(4) stationary tests and soft Ward response."""
import os
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
import json
import sys
from pathlib import Path
import numpy as np
import cupy as cp
from coherent import Project, G, FP, MQ, MPI, DM, MS, LAM, AS, OMEGA
import wall
import axial
import dirac
import photon
import response
import scatter
from stationary import sector, stationary, curvature, flavor
sys.path.append(str(Path(__file__).resolve().parent.parent/"0001"))
import beta


def alternative(start):
    """Switch the vacuum gap and all its dependent couplings together."""
    x = start
    for g in np.linspace(G,wall.CENTROID-MQ,6)[1:]:
        p = Project(30,8,5,80,gap=g)
        x,_ = stationary(p,x)
    p = Project(42,10,7,96,gap=g)
    x,err = stationary(p,x)
    state = p.solve(x)
    probe = axial.evaluate(state)
    em = photon.evaluate(state)
    delta = DM*state["gS"]+em["delta_MeV"]
    return dict(gap=g,x=x,gradient_inf=err,curvature=curvature(p,x),M=state["E"],
                gS=state["gS"],axial=probe,EM=em,linear_weak=beta.decay(delta,probe["gA"]))


def ceiling(p,record):
    """An upper bound uniform in the entire lower-spinor coordinate."""
    from math import comb
    u = record["c"]
    # Outward round to an integer in MeV, independently of nucleon data.
    cap = np.ceil(record["energy_MeV"])
    def sample(t):
        X = np.tile(record['x'],(len(t),1))
        X[:,1] = t
        N,H = np.einsum('i,nbij,j->bn',u,p.kernels(X),u)*(1+1.5*t*t)**3
        return np.stack([N,cap*N-H],axis=1)
    t = np.cos(np.pi*(np.arange(7)+.5)/7)
    coefficients = np.linalg.solve(np.vander(t,7,increasing=True),sample(t))
    check = np.linspace(-2,2,19)
    residual = np.max(abs(sample(check)-np.vander(check,7,increasing=True)@coefficients))
    assert residual<1.e-7
    # On |t|>=1 reverse coefficients and use 1/t. Same signs since t^6>0.
    x = np.arange(7)/6
    bern = np.array([comb(6,i)*x**i*(1-x)**(6-i) for i in range(7)]).T
    def lower(c):
        cells = np.linspace(-1,1,129)[:-1,None]+x/64
        value = np.vander(cells.ravel(),7,increasing=True)@c
        coeff = np.linalg.solve(bern,value.reshape(-1,7,2).transpose(1,0,2).reshape(7,-1))
        return coeff.reshape(-1,2).min(axis=0)
    margins = np.stack([lower(coefficients),lower(coefficients[::-1])])
    assert np.min(margins)>1.e-4
    return dict(cap_MeV=cap,powers=coefficients,min_bernstein=margins,interpolation_error=residual)


def confinement(base,d,centroid):
    """Independent color-density extension, with the full P286 tension."""
    from coherent import HC
    out = {}
    for name,record in (("N",base),("Delta",d),("centroid",centroid)):
        g = record.get("gap",G)
        x = np.array(record["x"])
        p = Project(36,10,6,84,delta=name=="Delta",gap=g)
        before = p.solve(x)
        u = before["c"]
        p.string = 1.
        fixed = p.solve(x)
        cost = u@(fixed["H"]-before["H"])@u
        assert cost>0 and fixed["E"]<=before["E"]+cost+1.e-7
        frozen = ceiling(p,dict(x=x,c=u,energy_MeV=before["E"]+cost+500.))
        # Maximize the frozen trial exactly within the polynomial chart.
        from numpy.polynomial import Polynomial
        N,M = map(Polynomial,frozen['powers'].T)
        roots = (N*M.deriv()-M*N.deriv()).roots()
        slopes = roots.real[abs(roots.imag)<1.e-8]
        quotient = frozen['cap_MeV']-M(slopes)/N(slopes)
        max_energy = max(max(quotient),frozen['cap_MeV']-M.coef[-1]/N.coef[-1])
        assert max_energy>=before['E']+cost-1.e-6
        # Numerical starts from a continuation in the force. All entries
        # are released and the only tested physical strength is unity.
        x0 = dict(N=[.368,.80,.242,3.13,.337,-2.82,.472,2.33,.461,-2.45],
                  Delta=[.39,.79,.24,3.26,.355,-2.41,.47,2.31,.48,-2.23],
                  centroid=[.39,.77,.24,2.70,.34,-2.55,.49,2.,.49,-2.16])
        x,error = stationary(p,x0[name])
        state = p.solve(x)
        row = dict(pair_fm=2*HC*cost/(3*G**2),cost_MeV=cost,
                   trial=before["E"]+cost,trial_max_t=max_energy,x=x,
                   energy_MeV=state["E"],gradient_inf=error,curvature=curvature(p,x))
        if name!="Delta":
            a = axial.evaluate(state)
            em = photon.evaluate(state)
            delta = DM*state['gS']+em["delta_MeV"]
            row.update(gS=state["gS"],gA=a["gA"],bare_defect=a["defect"],
                       EM=em["delta_MeV"],weak_linear=beta.decay(delta,a["gA"]))
        out[name] = row
    return out


def evaluate():
    seed = dirac.evaluate()
    p,state,n = sector(seed["seed"])
    pd,_,d = sector(seed["seed"],True)
    n['uniform_bound'] = ceiling(p,n)
    d['uniform_bound'] = ceiling(pd,d)
    x = n['x']
    iso = flavor(p,x,state['gS'])
    current = axial.evaluate(state)
    soft = response.evaluate(state)
    em = photon.evaluate(state)
    assert abs(current["gA"]-soft["soft_tree_limit"]["direct"])<1.e-8
    delta = iso['full']['gap']+em['delta_MeV']
    weak = beta.decay(delta,current["gA"])
    # A third coherent generator measures basis sensitivity at fixed orbit.
    third = p.solve(np.r_[x,x[2],0.,x[4],0.])
    assert third['E']<state['E'] and abs(current['defect'])>1
    assert abs(sum(state['contributions'])-state['E'])<1.e-9
    assert state["gS"]>0 and delta<beta.me and weak["tau_s"] is None
    alt = alternative(x)
    return dict(pair=dict(device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(),
                          cupy=cp.__version__),
                inputs=dict(G=G,f=FP,MQ=MQ,dm=DM,h=FP*MPI**2,lam=LAM,v2=FP**2-MPI**2/LAM,
                            ms=MS,alpha_s=AS,omega=OMEGA),
                seed=seed,scattering=scatter.evaluate(),nucleon=n,Delta=d,
                hyperfine_MeV=d["energy_MeV"]-state['E'],add_vacuum_MeV=third['E'],
                flavor=iso,bare=current,gauged=soft,EM=em,weak=weak,
                centroid=alt,color_control=confinement(n,d,alt),weak_controls=beta.evaluate())


def convert(item):
    if isinstance(item,np.ndarray):
        return item.tolist()
    if isinstance(item,np.generic):
        return item.item()
    raise TypeError(type(item))


if __name__ == "__main__":
    Path(__file__).with_name("results.json").write_text(
        json.dumps(evaluate(),indent=2,allow_nan=False,default=convert)+"\n")
