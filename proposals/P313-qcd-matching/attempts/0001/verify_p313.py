"""P313. Tree-level matching of the model's specified sectors onto QCD+QED at fixed alpha_s, alpha, G_F, M_Z and quark masses, on every wall kept by P312.
The size rule replaced the registered one, which fails. The earlier evaluations are kept: the color rows are recomputed, the other two as wall-only reconstructions beside the totals recorded when they were run."""
import argparse, json, os, sys, time
from pathlib import Path
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
HERE = Path(__file__).resolve().parent; PROPOSALS = HERE.parents[2]; P312 = PROPOSALS/"P312-dynamical-gravity-wall/attempts/0001"
sys.path[:0] = [str(HERE), str(P312), str(PROPOSALS/"P310-low-energy-limits/attempts/0001"), str(PROPOSALS/"P305-v040-higgs-axis-selection/attempts/0003")]
from multiprocessing import Pool
import numpy as np
import electroweak as E
import running as Q
import towers as T
import wall as W
KEV, MZ, AL = 1e6, E.MZ, E.ALPHA
DROPS = np.geomspace(1, 40, 24)                                          # control: factors by which all wall levels are lowered
RECORDED = dict(upper_estimate=dict(average_max=.930909, n_minus_p_max=1.430002, n_minus_p_passing=1157), before_the_review=dict(average_max=.382185, n_minus_p_max=.332554, n_minus_p_passing=1174))      # totals with all terms of that time
EARLY = dict(v=245.355, sw=.23122)                                       # inputs of the evaluations before the review; they belong to another G_mu
MPL = 2.435323e18                                                        # reduced Planck mass
ROOTB, SHAPE = 17e6, 1.292858                                            # P305/0003
CRUNDEC = dict(alpha4=.3014956707624394, alpha3=.2944800119292495, Lambda3_read_at_1e6_GeV=333.914)      # CRunDec, same orders, masses and scales; its Lambda formula is truncated and converges at high scale
spread = lambda z: dict(min=float(np.min(z)), median=float(np.median(z)), max=float(np.max(z)))


up = lambda v: f"{np.ceil(100*v)/100:.2f}"


def solve(D):
    S, x, R = W.profile(D); k, mu = W.scales(D, S, R); first = np.sqrt(T.shells(ROOTB**2, SHAPE)[1].min()); a = T.wall(D, S, x, R, first*DROPS, mu); face = a[5:]-(mu/(first*DROPS[:, None]))**2
    return np.r_[a[:3]/mu**2, a[3:4], [W.gluon(D, S, x, R)[0]*mu, k, mu, a[4]/mu**2], face/mu**2]


def running():
    m = Q.model(); out = dict(model=m, input_error={f"{a:.4f}": Q.model(a) for a in (.1171, .1189)}, loops={str(l): Q.model(loops=l) for l in (1, 2, 3)}, matching_scales={str(k): Q.model(kb=k[0], kc=k[1]) for k in ((.5, 1), (2, 1), (1, 1.5), (1, 2.5))})
    a3 = m["as3_2"]/np.pi; read = [1e3*Q.lam(Q.run(a3, 2., q, 3), q, 3) for q in (1.273, 100., 1e6)]; assert max(read)-min(read) < 1e-3
    assert abs(m["as4_2"]-CRUNDEC["alpha4"]) < 1e-5 and abs(m["as3_2"]-CRUNDEC["alpha3"]) < 1e-5 and abs(m["L3"]-CRUNDEC["Lambda3_read_at_1e6_GeV"]) < 1; return dict(**out, crundec=CRUNDEC)


def quarks():
    """P305/0003: signed determinants before the masses are made positive, torus overlaps, and scalar exchange between u, d, s."""
    import verify_p310 as P, gluon as G, loops as L, mixing as M5
    f = P.subject(); link = f.model.link; M = lambda v, r: np.einsum("k,kij->ij", v, f.Y[r]); det = lambda v: np.linalg.det(M(v, 1))*np.linalg.det(M(v, 2)); arg = lambda v: float(np.angle(det(v))); rng = np.random.default_rng(1); n = f.vevs
    real = max(np.abs(f.Y[1].imag).max(), np.abs(np.einsum("ij,kjl->kil", link.conj().T, f.Y[2]).imag).max()); ix = f.model.lll[1]; turned = n.astype(complex); turned[ix] *= np.exp(.1j); flip = n.copy(); flip[ix] *= -1
    draws = {str(a): [det(n*(1+a*rng.normal(size=len(n)))) for _ in range(400)] for a in (.1, .5, 2.)}; off = max(abs(np.sin(np.angle(z))) for v in draws.values() for z in v if abs(z) > 1e-12*abs(det(n)))
    cp = dict(det_link=float(np.linalg.det(link).real), largest_imaginary_part_after_removing_link=float(real), det_up_GeV3=float(np.linalg.det(M(n, 1)).real), det_down_GeV3=float(np.linalg.det(M(n, 2)).real), cos_arg_det=float(np.cos(arg(n))), cos_with_up_vevs_reversed=float(np.cos(arg(flip))),
        share_at_pi_for_random_real_vevs={k: float(np.mean([z.real < 0 for z in v])) for k, v in draws.items()}, distance_from_0_or_pi=float(max(off, abs(np.sin(arg(n))))), control_up_vevs_turned_by_0p1=float(abs(np.sin(arg(turned)))))
    assert real < 1e-15 and cp["distance_from_0_or_pi"] < 1e-8 and cp["cos_arg_det"] < -1+1e-12 and cp["cos_with_up_vevs_reversed"] > 1-1e-12 and abs(cp["control_up_vevs_turned_by_0p1"]-np.sin(.3)) < 1e-6
    z = G.SHAPE*6/np.pi; norm = max(float((np.linalg.norm(G.OVER[s], 2, axis=(1, 2))/(np.sqrt(2)*np.exp(-np.pi*z/24))).max()) for s in G.SPECIES); own = max(abs(float((np.linalg.norm(G.OVER[s], 2, axis=(1, 2))/(np.sqrt(2)*np.exp(-np.pi*z/2/G.SPECIES[s][0]))).max())-1) for s in G.SPECIES); assert norm < 1 and own < 1e-9
    me, We, mo, Wo, _ = M5.states(f); part = lambda W: [np.einsum("ki,kab->iab", W, f.N[r])[:, :k, :k] for r, k in ((1, 1), (2, 2))]; tot = lambda c: 2*sum(abs(q).sum(axis=(1, 2)) for q in c); e, o = part(We), part(Wo); J = lambda c, i: np.concatenate([q[i].ravel() for q in c]); sm = np.concatenate([(np.diag(f.m[r][:k])/E.V0).ravel() for r, k in ((1, 1), (2, 2))])
    h = J(e, 0); light = 4*float(abs(np.outer(h, h)-np.outer(sm, sm)).sum())/me[0]**2; c = L.charged_states(f); k = len(c["M"]); muon = float(np.sum(abs(c["l"][:, 0]*c["l"][:, 1])*c["ml"][0]*c["ml"][1]/c["M"]**2)/2)
    dR = np.einsum("ia,kij,jb->kab", f.L[1].conj(), f.Y[2], f.Rr[2]); uR = np.einsum("ja,kij,ib->kab", f.Rr[1].conj(), f.Y[1].conj(), f.L[2]); ud = sum(abs(np.einsum("ki,kab->iab", Wo, q))[:, 0, :2].sum(axis=1) for q in (dR, uR))      # P310: u to d and s, both chiralities, every charged state
    parts = dict(light_Higgs_minus_standard=light, neutral_even=float((tot(e)[1:]**2/me[1:]**2).sum()), neutral_odd=float((tot(o)**2/mo**2).sum()), charged=float(2*((np.sqrt(2)*ud)**2/mo**2).sum())); assert abs(me[0]-125.25) < 1e-6 and k == len(mo)
    return dict(cp=cp, largest_torus_overlap_over_bound=norm, scalar_coefficients_GeV_minus2=parts, relative_scalar_shift_of_muon_decay=muon)


def sizes(X, D, scalar, muon):
    """Shift in keV = 1/2 sum over ordered pairs |C| R B, R = 10. (average mass, n-p)."""
    aff, afh, ahh, K, m1, k, mu, spin2 = X[:8]; face = np.maximum(X[8:], 0); R = 10*KEV; lm = np.linspace(np.log(m1.min()/1e3), np.log(1e9), 90); at = Q.run(.118/np.pi, MZ, 173., 5); ga = np.array([4*np.pi**2*Q.run(at, 173., np.exp(q), 6) for q in lm]); g2s = lambda m: np.interp(np.log(m), lm, ga); gs2 = g2s(m1)
    r = json.loads((PROPOSALS/"P306-v040-weak-completion-dm-relic/attempts/0002/results.json").read_text())["W3"]["light_probabilities"][0]; eps = 1-r+muon; A = 4/E.V0**2
    chi = np.arange(6)//3; B = np.where(chi[:, None] == chi, .25, .5); both = lambda v: (v/2, v); same = lambda v: (np.full(len(D), v), np.full(len(D), v)) if np.isscalar(v) else (v, v)
    weak = lambda s, e, v=E.V0, g2=E.G2, gy=E.GY: both(np.array([np.sum(abs(E.residual(E.T, E.Y, g2, gy, v, *q, e))*B) for q in np.c_[aff*s, afh*s, ahh*s]])*R+A*e*.25*R); color = lambda s: g2s(m1/np.sqrt(s))*aff*s/2*R
    down = np.isin(np.arange(6), (1, 2, 4, 5)); extra = 1+(down[:, None] & down & (np.arange(6)[:, None] % 3 != np.arange(6) % 3))                      # flavor-returning pairs (dbar s)(sbar d)
    def outer(sff, sfh, shh): n, c = E.envelope(E.G2, E.GY, E.V0, sff, sfh, shh); return np.sum((n+gs2.max()*sff)*B*extra)*R+c*.25*R
    w, m2 = T.shells(ROOTB**2, SHAPE); tor = np.sum(w/m2); ff = K/m2.min(); P = {"color, wall": (color(1.)*5, color(1.)*.5), "electroweak, wall and strip": weak(1., eps), "all gauge fields, torus": both(np.full(len(D), outer(tor, tor, tor)))}
    mixed = lambda hh: np.array([outer(w.sum()*a, w.sum()*np.sqrt(a*b), w.sum()*b) for a, b in zip(ff, hh)]); P["levels excited on wall and torus"] = both(mixed(face[0]))
    g = json.loads((P312/"results.json").read_text())["gravity"]; P["Higgs and heavy scalars"] = same(sum(scalar.values())/2*100*R); P["radion"] = same(100/(g["radion_GeV"]["min"]*g["radion_norm_GeV"]["min"])**2/2*R); P["massive gravitons"] = same(spin2/MPL**2*4/3/2*100*R)
    add = lambda P: [sum(v[i] for v in P.values()) for i in (0, 1)]; tot = add(P); rest = [tot[i]-P["color, wall"][i]-P["electroweak, wall and strip"][i] for i in (0, 1)]; count = lambda v, lim: int((v < lim).sum()); loose = tot[1]+color(1.)*9.5
    lo, hi = np.zeros(len(D)), np.full(len(D), 6.)                                                           # control: every wall level divided by d = exp(l/2), those excited on the torus too: the face sum is then d^2 times itself at d times the momentum. Strip, torus and scalars fixed
    table = np.array([mixed(d*d*q) for d, q in zip(DROPS, face)]); fixed = rest[1]-P["levels excited on wall and torus"][1]; shift = lambda l: color(np.exp(l))*.5+weak(np.exp(l), eps)[1]+fixed+np.array([np.exp(np.interp(q/2, np.log(DROPS), np.log(t))) for q, t in zip(l, table.T)])
    for _ in range(40): mid = (lo+hi)/2; bad = shift(mid) > 1; hi = np.where(bad, mid, hi); lo = np.where(bad, lo, mid)
    assert hi.max() < 6; drop = np.exp(hi/2); assert (shift(hi+.02) > 1).all() and np.allclose(shift(np.zeros(len(D))), tot[1])
    enh = lambda m: float(np.prod([(lo_/hi_)**(8/(11-2*n/3)) for lo_, hi_, n in zip(*(lambda a: (a[:-1], a[1:], (4, 5, 6)))([np.pi*Q.model()["as4_2"]/np.pi, np.pi*Q.run(.118/np.pi, MZ, 4.18, 5), np.pi*at, float(g2s(m))/4/np.pi]))]))
    v0, sw = EARLY["v"], EARLY["sw"]; g2, gy = np.sqrt(4*np.pi*AL/sw), np.sqrt(4*np.pi*AL/(1-sw)); pair = np.sum(abs(np.outer(E.Y, E.Y))*B)*gy**2+np.sum(abs(np.outer(E.T, E.T))*B)*g2**2+g2**2/2; c0 = P["color, wall"]; cr = both((aff+2*abs(afh)+ahh)*pair*R); e0 = weak(1., 0., v0, g2, gy)
    row = lambda v: dict(average_max=float(v[0].max()), average_passing=count(v[0], 10), n_minus_p_max=float(v[1].max()), n_minus_p_passing=count(v[1], 1)); old = {a: 18*q*aff*100*KEV for a, q in (("alpha_s = 0.080", 4*np.pi*.08), ("running alpha_s", gs2))}
    early = {**{f"registered rule, color only, {a}": row((v, v)) for a, v in old.items()}, "replacement rule, upper estimate of the electroweak part, wall terms only": row([c0[i]+cr[i] for i in (0, 1)]), "replacement rule, before the review: no strip, other G_mu, wall terms only": row([c0[i]+e0[i] for i in (0, 1)])}
    i = int(tot[1].argmax()); C = E.residual(E.T, E.Y, E.G2, E.GY, E.V0, aff[i], afh[i], ahh[i], eps); names = ("uL", "dL", "sL", "uR", "dR", "sR"); lead = sorted(((float(C[a, b]), names[a]+" "+names[b]) for a in range(6) for b in range(a, 6)), key=lambda q: -abs(q[0]))[:4]
    out = dict(walls=len(D), inputs=dict(G_mu=E.GMU, v_GeV=E.V0, tree_s2=E.S2, r=r, charged_remainder_GeV_minus2=A*eps), alpha_s_at_first_level=spread(gs2/4/np.pi), coefficient_color_GeV_minus2=spread(gs2*aff), terms_keV={n: dict(average=spread(v[0]), n_minus_p=spread(v[1])) for n, v in P.items()}, total_keV=dict(average=spread(tot[0]), n_minus_p=spread(tot[1])),
        passing=dict(average_below_10_keV=count(tot[0], 10), n_minus_p_below_1_keV=count(tot[1], 1)), without_isospin_suppression_n_minus_p=dict(**spread(loose), passing=count(loose, 1)), common_factor_on_all_B_before_failure=dict(average=float((10/tot[0]).min()), n_minus_p=float((1/tot[1]).min())),
        break_even_B_universal_color_n_minus_p_GeV3=float(((1-tot[1]+c0[1])/color(1.)).min()), break_even_B_registered_rule_GeV3=float((1/(18*gs2*aff*KEV)).min()), control_first_level_where_n_minus_p_fails_GeV=spread(m1/drop), control_levels_divided_by=spread(drop), leading_order_enhancement={f"{m:.3g}": enh(m) for m in (m1.min(), m1.max(), m2.min()**.5, 1e8)}, largest_wall=dict(first_level_GeV=float(m1[i]), leading_electroweak_coefficients_GeV_minus2=lead), earlier_evaluations=early, earlier_totals_as_recorded=RECORDED)
    assert out["passing"] == dict(average_below_10_keV=len(D), n_minus_p_below_1_keV=len(D)) and max(v["n_minus_p_passing"] for q, v in early.items() if q.startswith("registered")) < len(D) and max(out["leading_order_enhancement"].values()) < 10; return out


def imported(L3, lo, hi):
    """Published lattice numbers at the model's inputs. Reported only: they do not test the model."""
    dm, sd, em = 2.572, .066, -1.; q = lambda *a: float(np.sqrt(np.sum(np.square(a)))); route = lambda g, e, d, s: dict(value=g*d+em, error=q(e*d, g*s, .07, .14)); n = dict(FLAG_2p1p1=route(1.085, .114, dm, sd), FLAG_2p1=route(1.083, .069, dm, sd), FLAG_2p1p1_at_its_own_masses=route(1.085, .114, 2.56, 0.), BMW_total=dict(value=1.51, error=q(.16, .23)))
    for v in n.values(): v["inside_1.0_to_1.6"] = bool(1 <= v["value"] <= 1.6)
    ratio = 936/338; dl = (hi-lo)/2                                       # BMW 0906.3599, scale from the Xi mass, over FLAG 2024
    return dict(n_minus_p_MeV=n, experiment=1.29333, nucleon_mass_MeV=dict(ratio_to_Lambda3=ratio, value=ratio*L3, error=ratio*L3*q(25/936, 22/936, 10/338, dl/L3), experiment=938.92), Lambda3_MeV=L3)


def call(t): return globals()[t[0]](*t[1:])


def evaluate(cores):
    D = np.loadtxt(P312/"walls.txt"); g = json.loads((P312/"results.json").read_text()); jobs = [D[i:i+50] for i in range(0, len(D), 50)]
    with Pool(cores) as pool:
        a = [pool.apply_async(T.ads, q) for q in ((1,), (2,), (4,), (2, True))]; cp = pool.apply_async(quarks); w = pool.map_async(solve, jobs, chunksize=1); ew = pool.apply_async(E.test); r = running(); a = [q.get() for q in a]; cp = cp.get(); X = np.concatenate(w.get(), axis=1); ew = ew.get()
    S, x, R = W.profile(D); c = W.curvature(D, S, x, R); ok = (c[0] <= 1) & (c[1] <= 1); ok[[q["row"] for q in g["left_out"]["bulk_mass_out_of_range"]]] = False; assert ok.sum() == g["walls"] and np.isfinite(X).all()
    return dict(benchmarks=dict(flat=T.symbolic(), ads_relative_error=dict(zip(("L1", "L2", "L4", "L2_opposite_faces"), a)), electroweak_against_full_mass_matrix=ew), torus_overlap_over_bound=cp["largest_torus_overlap_over_bound"], scalars={k: cp[k] for k in ("scalar_coefficients_GeV_minus2", "relative_scalar_shift_of_muon_decay")}, size=sizes(X[:, ok], D[ok], cp["scalar_coefficients_GeV_minus2"], cp["relative_scalar_shift_of_muon_decay"]), running=r, strong_cp_tree=cp["cp"], imported_lattice_numbers_not_a_test=imported(r["model"]["L3"], r["input_error"]["0.1171"]["L3"], r["input_error"]["0.1189"]["L3"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", type=Path, default=HERE/"results.json"); ap.add_argument("--cores", type=int, default=min(8, os.cpu_count() or 1)); args = ap.parse_args(); t0 = time.time()
    out = evaluate(args.cores); args.out.write_text(json.dumps(out, indent=1, allow_nan=False)+"\n"); s = out["size"]; print(json.dumps(s, indent=1)); print(json.dumps(out["benchmarks"]), json.dumps(out["strong_cp_tree"]), json.dumps(out["imported_lattice_numbers_not_a_test"]), sep="\n"); print(f"{time.time()-t0:.0f} s")
    print(f"[RESULT] tree-level remainder on {s['walls']} walls: average mass below {up(s['total_keV']['average']['max'])} keV, n-p below {up(s['total_keV']['n_minus_p']['max'])} keV under the stated allowances; alpha_s(2 GeV) = {out['running']['model']['as4_2']:.4f}")
