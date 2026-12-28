"""P310 test 2. Do P305/0002's charged scalars pass loop and tree limits? Choices fixed in P310-PREREG-2.md."""
from charged import *           # first: pins BLAS to one thread before numpy loads
import argparse
from scipy.optimize import brentq
import verify_p310 as t1

NL = 3                          # light charged states
KEYS = ("bsgamma", "Bd", "Bs", "epsK", "dmK", "Rb", "Btaunu", "Dstaunu", "tau_gRR")

# ------------------------------------------------ observables against limits
def bsg_full(M, zeta_u, zeta_d, mtop=None):
    zu, zd = zeta_u**2, zeta_u*zeta_d            # the dipole functions take products
    lin, sq = bsg(M, zu, zd, mtop=mtop); lo = bsg(M, zu, zd, nlo=False, mtop=mtop); var = []
    for mu0 in (80., 320.):
        a, b = dC(M, zu, zd, mu0=mu0, mtop=mtop); e = als(mu0)/als(160.)
        a, b = e**(16/23)*a+8/3*(e**(14/23)-e**(16/23))*b, e**(14/23)*b
        x = -(8.25*a+2.10*b)/3.40; var.append((3.40*(1+x), 3.40*(1+x/2)**2))
    out = {}
    for i, name in enumerate(("linear", "square")):
        B = (lin, sq)[i]; th = .05*B+.5*abs(B-lo[i])+max(abs(v[i]-B) for v in var); tot = np.hypot(.19, th)
        lim = 3.49+1.645*tot
        out[name] = dict(BR=B, LO_matching=lo[i], theory=th, limit=lim, sigma=(B-3.49)/tot, ratio=(B-3.40)/(lim-3.40))
    return out
def observables2(M, zu, zd, zl, f, mtop=None):
    """zu, zd, zl: arrays (state, flavour)."""
    o = {}; t, b = zu[:, 2], zd[:, 2]
    g = bsg_full(M, t, b, mtop); o["bsgamma"] = g["linear"]; o["bsgamma_square"] = g["square"]
    B = bmix(M, t, b, mtop)
    for q, up in (("Bd", 1.10), ("Bs", 1.08)): o[q] = dict(B[q], limit=up, ratio=(B[q]["C"]-1)/(up-1))
    sm, np_ = kaon(M, t, f.ckm, mtop, bsm=False), kaon(M, t, f.ckm, mtop)
    e = lambda z: np.sin(PHIE)*z.imag/DMK*np.sign(sm.imag)
    o["epsK"] = dict(SM_boxes=e(sm), shift=e(np_), limit=.23*EPS_SM, ratio=e(np_)/(.23*EPS_SM))
    o["dmK"] = dict(value=2*abs(np_.real), limit=DMK, ratio=2*abs(np_.real)/DMK)
    R, dL, dR = rb(M, t, b, mtop=mtop); o["Rb"] = dict(value=R, dgL=dL, dgR=dR, limit=.21519, sigma=(.21629-R)/.00067, ratio=(.21587-R)/(.21587-.21519))
    def delta(mP, iu, idn, il): mu_, md_ = f.m[1][iu], f.m[2][idn]; return float(np.sum(mP**2/M**2*zl[:, il]*(zu[:, iu]*mu_+zd[:, idn]*md_))/(mu_+md_))
    d = delta(5.27934, 0, 2, 2); r = (1-d)**2
    o["Btaunu"] = dict(Delta=d, factor=r, ratio=(r-1)/.77 if r > 1 else (1-r)/.13)
    d = delta(1.96835, 1, 1, 2); o["Dstaunu"] = dict(Delta=d, ratio=abs(1-abs(1-d))/(.16 if d < 0 else .02))
    o["Kmunu"] = dict(Delta=delta(.493677, 0, 1, 1)); g = float(np.sum(1.77693*.1056584*zl[:, 2]*zl[:, 1]/M**2)); o["tau_gRR"] = dict(value=g, limit=.72, ratio=abs(g)/.72)
    return o
ratios = lambda o: {k: float(o[k]["ratio"]) for k in KEYS+("bsgamma_square",)}

def direct_search(c):
    """Even state at 200.8 GeV: gg -> H -> tau tau against ATLAS 2002.12223."""
    k = int(np.argmin(abs(c["Me"]-200.82))); kt, kc, kb, kl, km, kV = c["u_even"][k, 2], c["u_even"][k, 1], c["d_even"][k, 2], c["l_even"][k, 2], c["l_even"][k, 1], c["kV_even"][k]
    w = dict(bb=3.519*kb**2, tautau=.4144*kl**2, cc=.1723*kc**2, mumu=.001466*km**2, gg=1.325*kt**2, WW=1013*kV**2, ZZ=352.1*kV**2)
    G = sum(w.values()); s = 16.94*kt**2; x = s*w["tautau"]/G; err = np.hypot(.2, .1)*x
    return dict(mass=float(c["Me"][k]), kappa=dict(t=kt, c=kc, b=kb, tau=kl, V=kV), widths_MeV=w, sigma_gg_pb=s, BR=w["tautau"]/G, sigma_BR_pb=x, error=err, limit_pb=.228, ratio=x/.228, ratio_low=(x-1.645*err)/.228)

# ------------------------------------------------ controls and validation
def controls2(M, zu, zd, zl, f, main):
    out = {}; t, b = zu[:, 2], zd[:, 2]
    I = lambda fn: quad(fn, 0, 1)[0]; bad = []
    for y in (.2, .6, 3.):
        D = lambda x: y*x+1-x
        k = [I(lambda x: x*x*(1-x)/D(x)), I(lambda x: x*(1-x)**2/D(x)), I(lambda x: x*x/D(x)), I(lambda x: x*(1-x)/D(x))]
        bad += [F71(y)/3+.25*y*(2/3*k[0]+k[1]), F72(y)+.5*y*(2/3*k[2]+k[3]), F81(y)/3+.25*y*k[0], F82(y)+.5*y*k[2]]
    out["dipole_vs_integrals"] = float(np.max(np.abs(bad)))
    e41 = 0.
    for uu, ud in ((1., 0.), (0., 1.)):                     # mu_0 dependence fixed by the anomalous dimensions, eq. 41
        for y in (.3, .7, 2.5):
            h = 1e-5; d = [(H_lo(uu, ud, y*(1+h))[i]-H_lo(uu, ud, y*(1-h))[i])/(2*h) for i in (0, 1)]; c = H_lo(uu, ud, y); p = H_nlo_parts(uu, ud, y)
            e41 = max(e41, abs(p[1]-8*d[0]-16/3*c[0]+16/9*c[1]), abs(p[3]-8*d[1]-14/3*c[1]))
    out["nlo_scale_identity"] = float(e41)
    x = (MTMT/MW)**2; w = box_W(MTMT, MTMT)
    out["box_sum_vs_4S0"] = float(sum(w)/(4*S0(x))-1); out["box_without_goldstones"] = float(w[0]/(4*S0(x))-1)
    g = box_H(MTMT, MTMT, [MW], [1.]); out["goldstone_from_scalar_code"] = float(max(abs(g[0]/(w[1]+2*w[2])-1), abs(g[1]/w[2]-1)))
    out["GIM_equal_masses"] = float(abs(sum(box_W(1e-6, 1e-6))))
    U = f.ckm; q = np.array(f.m[1]); q[2] = MTMT
    F = lambda s: sum(U[i, 2].conj()*U[i, 1]*(H_lo(1., 0., (m/MW)**2)[0]+s) for i, m in enumerate(q))
    out["GIM_constant_drops"] = float(abs(F(1.)/F(0.)-1)); out["GIM_top_share"] = float(abs(U[2, 2].conj()*U[2, 1]*H_lo(1., 0., x)[0]/F(0.)))
    out["Rb_goldstone_limit"] = float(f1(1e10))
    z = np.zeros_like(zu); r0 = ratios(observables2(M, z, z, z, f)); out["zero_coupling"] = max(abs(v) for v in r0.values())
    rh = [ratios(observables2(k*M, zu, zd, zl, f)) for k in (30, 300)]; out["heavy_300x"] = max(abs(v) for v in rh[1].values())
    out["heavy_drop_30_to_300"] = max(abs(rh[1][k]/rh[0][k]) for k in rh[0])
    mk = lambda n, m: quad(lambda u: 2*np.exp(2*u*(2+n/2))/np.prod([np.exp(2*u)+x*x for x in m]), -5, 14, epsabs=0, epsrel=1e-11, limit=400)[0]
    sets = [(MTMT, MTMT, MW, M[0]), (MTMT, 1.273, MW, M[1]), (MTMT, MTMT, M[0], M[2]), (MTMT, MTMT, MW, MW)]
    out["box_functions_vs_integrals"] = float(max(abs(abs(Dn(n, *m)/mk(n, m))-1) for m in sets for n in (0, 2)))
    out["wrong_sign_bsgamma_BR"] = float(bsg_full(M, t, -b)["linear"]["BR"])
    out["wrong_sign_Bs_change"] = float(observables2(M, zu, -zd, zl, f)["Bs"]["C"]-main["Bs"]["C"])
    assert out["dipole_vs_integrals"] < 1e-10 and out["nlo_scale_identity"] < 1e-7 and abs(out["box_sum_vs_4S0"]) < 1e-8 and abs(out["box_without_goldstones"]) > .5
    assert out["goldstone_from_scalar_code"] < 1e-12 and out["GIM_equal_masses"] < 1e-9 and out["GIM_constant_drops"] < 1e-8 and abs(out["Rb_goldstone_limit"]-1) < 1e-8
    assert out["zero_coupling"] < 1e-12 and out["heavy_300x"] < .005 and out["heavy_drop_30_to_300"] < .03 and out["box_functions_vs_integrals"] < 1e-5 and out["wrong_sign_bsgamma_BR"] < 3.4 < main["bsgamma"]["BR"]
    return out
def validation():
    R = lambda M, uu, ud, sm: bsg(M, uu, ud, sm=sm, k7=8.08, k8=2.06); out = {}
    for nm, uu, ud, sm, th, sg, z, pub in (("II one-sided", 0, -1, 3.31, .22, 1, 1.645, 692), ("II two-sided", 0, -1, 3.31, .22, 1, 1.96, 583), ("II 2020 two-sided", 0, -1, 3.35, .16, 1, 1.96, 800),
                                       ("I one-sided", 1, 1, 3.31, .22, -1, 1.645, 504), ("I two-sided", 1, 1, 3.31, .22, -1, 1.96, 445)):
        out[nm] = dict(published=pub, mine=[brentq(lambda M: sg*(R(M, uu, ud, sm)[i]-3.22)-z*np.hypot(.15, th*R(M, uu, ud, sm)[i]/sm), 150, 3000) for i in (0, 1)])
        assert max(abs(m/pub-1) for m in out[nm]["mine"]) < (.1 if nm[1] == "I" else .2)
    t2 = lambda M: bsg_full(np.array([M]), np.array([1/50.]), np.array([-50.]))["linear"]["BR"]-bsg(M, 1/2500., -1., sm=3.40)[0]
    out["coupling_path_type_II"] = float(max(abs(t2(M)) for M in (200., 700.))); assert out["coupling_path_type_II"] < 1e-12
    for M, pub, src in ((100., .78, "1002.1071"), (400., 1.35, "1002.1071"), (80., .91, "1006.0470 (joint fit, not reproduced)"), (500., 1.91, "1006.0470 (joint fit, not reproduced)")):
        k = 2. if M in (100., 400.) else 1.96
        out[f"Rb {M:.0f}"] = dict(published=pub, source=src, mine=brentq(lambda z: .21629-k*.00066-rb([M], [z], [0.], rsm=.21580)[0], .05, 6))
    return out

def with_portal(p):
    """P305 re-matched with its soft inter-bundle coefficient p instead of 1/8."""
    old = v2.Coupled
    class C(old):
        def quadratic(self, z, couplings, portal=p): return super().quadratic(z, couplings, portal)
    v2.Coupled = C
    try: return t1.solve()
    finally: v2.Coupled = old

def light(f):
    c = charged_states(f); return c, (c["M"][:NL], c["u"][:NL], c["d"][:NL], c["l"][:NL])

def evaluate():
    f, sc = declared(); res = dict(gate=gate(f, sc)); c, L = light(f); M, zu, zd, zl = L; t, b = zu[:, 2], zd[:, 2]
    n = f.vevs; vf = [float(abs(n[f.model.lll[r]]).max()) for r in range(3)]
    res["couplings"] = dict(masses=M.tolist(), zeta_u=t.tolist(), zeta_d=b.tolist(), zeta_l=zl[:, 2].tolist(), zeta_c=zu[:, 1].tolist(), zeta_s=zd[:, 1].tolist(),
        sum_uu=float(t@t), predicted_uu=(V/vf[1])**2-1, sum_ud=float(t@b), sum_dd=float(b@b), sum_ul=float(t@zl[:, 2]), sum_dl=float(b@zl[:, 2]), vevs_e_u_d=vf,
        charged_current_error=c["charged_current_error"], light_offdiag=[c["off_u"][:NL].max(), c["off_d"][:NL].max()])
    h = slice(NL, None); mh = c["M"][h]
    res["heavy"] = dict(first_GeV=float(mh[0]), sum_abs_uu_over_M2=float(np.sum(c["u"][h, 2]**2/mh**2)), sum_abs_ud_over_M2=float(np.sum(abs(c["u"][h, 2]*c["d"][h, 2])/mh**2)),
        light_uu_over_M2=float(np.sum(t**2/M**2)), light_ud_over_M2=float(abs(np.sum(t*b/M**2))), offdiag_max=[float((c["off_"+k][h]/mh).max()) for k in "ud"])
    main = observables2(*L, f); res["main"] = main; res["ratios"] = ratios(main)
    res["bsgamma_LO_ratio"] = {str(mu): bsg_lo_ratio(M, t*t, t*b, mu)[0] for mu in (2.5, 4.8, 5.)}
    res["bsgamma_C7_SM_and_H_LO"] = [float(x) for x in bsg_lo_ratio(M, t*t, t*b, 4.8)[1:]]
    res["direct"] = direct_search(c); res["controls"] = controls2(*L, f, main); res["validation"] = validation()
    res["variants"] = {"top mass 173 at every scale": ratios(observables2(*L, f, mtop=173.)), "first state only": ratios(observables2(*[x[:1] for x in L], f)),
        "any VEVs: zeta_u^2 dropped, zeta_u zeta_d = -1 kept, one state at 218.4 GeV": dict(BR_linear=bsg_full(M[2:], np.array([1e-3]), np.array([-1e3]))["linear"])}
    eff = float(np.sqrt(np.sum(t**2*f1((mt(91.19)/M)**2))/f1((mt(91.19)/M[0])**2)))
    res["Rb_published_bounds"] = dict(zeta_eff=eff, at_198_1006_0470=float(.0024*M[0]+.72), at_198_1002_1071=float(.78+(1.35-.78)*(M[0]-100)/300))
    need = {}
    for k in ("bsgamma", "bsgamma_square", "Bd", "Bs", "epsK", "dmK", "Rb"):
        fn = lambda s: ratios(observables2(s*M, zu, zd, zl, f))[k]-1
        need[k] = dict(factor=1., lightest_GeV=float(M[0])) if fn(1.) < 0 else dict(factor=brentq(fn, 1., 60., xtol=1e-3), lightest_GeV=None)
        need[k]["lightest_GeV"] = float(M[0]*need[k]["factor"])
    res["needed_scale"] = need; scan = {}
    for p in (1/16, 1/8, 1/4, 1/2, 1., 2., 4., 8., 16., 32., 64.):
        try: q = with_portal(p)
        except Exception as e: scan[str(p)] = "no match: "+type(e).__name__; continue
        cq, Lq = light(q); r = ratios(observables2(*Lq, q)); vq = [float(abs(q.vevs[q.model.lll[s]]).max()) for s in range(3)]
        scan[str(p)] = dict(charged_GeV=Lq[0].tolist(), even_GeV=cq["Me"][:4].tolist(), vevs_e_u_d=vq, lam=float(q.lam), ratios=r)
    res["soft_mixing_scan"] = scan
    def cross(k):
        g = lambda x: ratios(observables2(*light(with_portal(np.exp(x)))[1], f))[k]-1
        p = float(np.exp(brentq(g, np.log(.125), np.log(100.), xtol=1e-3))); return dict(coefficient=p, times_declared=8*p, lightest_GeV=float(light(with_portal(p))[1][0][0]))
    res["soft_mixing_needed"] = {k: cross(k) for k in ("bsgamma", "Bs", "Bd", "epsK", "Rb")}
    best = lambda m: bsg_full(np.array([m]), np.array([1e-3]), np.array([-1e3]))["linear"]["ratio"]-1
    res["any_VEVs_lightest_mass_GeV"] = float(brentq(best, 200., 3000.))
    res["B_mixing_m_t_at_M_H"] = bmix(M, t, b, mt(M[0]))["Bs"]["C"]
    loose = lambda s: observables2(s*M, zu, zd, zl, f)["Bs"]["C"]-1.25
    res["B_mixing_at_25_percent"] = float(M[0]*brentq(loose, 1., 60.))
    res["C_at_published_1006_0470_bound"] = 1+sum(box_H(MTMT, MTMT, [M[0]], [1.41]))/sum(box_W(MTMT, MTMT))
    return res

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", type=Path, default=Path(__file__).with_name("results_2.json"))
    r = evaluate(); ap.parse_args().out.write_text(json.dumps(r, indent=1, allow_nan=False, default=float)+"\n")
    for k, v in r.items(): print(k, json.dumps(v, default=lambda x: float(x)) if k not in ("main", "soft_mixing_scan", "variants", "validation") else "\n  "+"\n  ".join(f"{a}: {json.dumps(b, default=float)}" for a, b in v.items()))
    broken = [k for k in KEYS if r["ratios"][k] > 1]
    print("[RESULT] P305 as declared, charged scalars:", "all within limits" if not broken else f"broken: {broken}")
