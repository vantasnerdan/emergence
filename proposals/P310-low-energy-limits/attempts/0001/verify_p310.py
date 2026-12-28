"""P310 test 1. Do P305/0002's neutral scalars pass meson-mixing limits at tree level? Limits fixed in P310-PREREG.md."""
from mixing import *            # first: pins BLAS to one thread before numpy loads
import argparse
from scipy.optimize import root, brentq

KEYS = ("dmK", "epsK", "Bd", "Bs", "D_size", "D_CP", "epsK_any_phase", "D_CP_any_phase")
short = lambda o: {k: float(o[k]["ratio"]) for k in KEYS}


def solve(transform=None, levels=2, conj=False, common=False):
    """P305's matching loop with the free choices exposed. transform(Y4set, u, w, z) gives the matched tensors of one sector."""
    C, R, tensors, z, link = base()
    if conj:
        z = v2.phasor(C, R.conj(), np.eye(3)); link = v2.axes(tensors[1][4])@v2.ckm(z)@v2.axes(tensors[2][4]).T
    d = v2.DELTA_M_MEV/(1-v2.MESON_INPUT["r_ud"]); u = d*v2.MESON_INPUT["r_ud"]
    light, mc, mt, mb = 1., v2.MC, 173., 4.18
    if common:
        light = mrun(6e6, 2.); mc = 1.273*mrun(6e6, 1.273); mb = 4.18*mrun(6e6, 4.18); mt = 163.*mrun(6e6, 163.)
    target = np.array([u*light, d*light, (u+d)*v2.MESON_INPUT["ms_over_mhat"]/2*light, 1e3*mc])
    pure = {r: np.linalg.svd(tensors[r][4]) for r in (1, 2)}
    def fitted(model):
        goal = np.array([a.p.PDG_M_E_MEV*1e-3, mt, mb, a.MD]); guess = np.array([.023, 1.4, .05, 1e-5])
        def dev(s):
            x = model.solve(model.quadratic(1, guess*s))[0]; vev = V*model.rot@x; vals = []
            for ix, Y in zip(model.lll, model.Y):
                m = np.linalg.svd(np.einsum("k,kij->ij", vev[ix], Y), compute_uv=False)
                vals.append(m.min() if not vals else m.mean() if len(vals) == 3 else m.max())
            return vals*(guess*s)/(goal*np.sqrt(2))-1
        sol = root(dev, np.array([1., mt/173, mb/4.18, 1.]), tol=1e-11); assert max(abs(sol.fun)) < 1e-9
        return guess*sol.x, model.solve(model.quadratic(1, guess*sol.x))
    fixed = transform == "none"
    s = np.ones(4) if fixed else np.r_[v2.PRIOR["right_normalizations_uds"], .1163]
    for _ in range(12):
        Y = list(tensors)
        for r, zz in ((1, [1., s[3], s[0]]), (2, [1., s[2], s[1]])):
            U, _, W = pure[r]
            if transform is None: Y[r] = Y[r]@(W.T@np.diag(zz)@W)
            elif transform == "left": Y[r] = np.einsum("ij,kjl->kil", U@np.diag(zz)@U.T, Y[r])
            elif transform == "selected":
                Y[r] = Y[r].copy(); Y[r][4] = Y[r][4]@(W.T@np.diag(zz)@W)
        model = v2.Coupled(levels, 36, Y, R, link)
        g, sol = fitted(model); vevs = V*model.rot@sol[0]
        up, dn = [np.linalg.svd(model.physical_mass(r, vevs, g), compute_uv=False)[::-1] for r in (1, 2)]
        m = 1e3*np.array([up[0], dn[0], dn[1], up[1]])
        if fixed or max(abs(m/target-1)) < 1e-9: return Flavor(model, g, sol)
        s = s*target/m
    raise AssertionError("no match")


class Scaled:
    """Same couplings with other mass matrices: used for decoupling, scale limits and selected-link tests."""
    def __init__(self, f, **kw): self.__dict__.update(f.__dict__); self.__dict__.update(kw)


def heavy_scale(f, t):
    """All heavy squared masses times t with the light 4x4 block held. Implemented on eigenstates."""
    me, We, mo, Wo, g = states(f)
    return me*np.where(me > 1e3, np.sqrt(t), 1.), We, mo*np.where(mo > 1e3, np.sqrt(t), 1.), Wo, g


def controls(f):
    out = {}; rng = np.random.default_rng(310)
    ref = observables(f)
    # two methods
    out["methods"] = max(float(np.max(abs(matching_states(f, s)[1].sum(axis=1)-matching_direct(f, s)[0])/matching_direct(f, s)[1])) for s in SYS)
    # rephasing
    h = Scaled(f); h.rotate = lambda *x: None
    q = Flavor.__new__(Flavor); q.__dict__.update(f.__dict__); q.rotate((np.exp(2j*np.pi*rng.random(3)), np.exp(2j*np.pi*rng.random(3))))
    assert np.max(abs(q.ckm-f.ckm)) > .1
    new = observables(q)
    out["rephasing_dmK_B"] = max(abs(new[k]["ratio"]/ref[k]["ratio"]-1) for k in ("dmK", "Bd", "Bs", "D_size"))
    out["noninvariant_phase_moves"] = float(abs(np.angle(m12(q, "K")[0]/m12(f, "K")[0])))
    # decoupling: every mass squared times 100
    big = Scaled(f, H=100*f.H, G=100*f.G)
    out["decoupling"] = max(float(abs(matching_direct(big, s)[0][2]/matching_direct(f, s)[0][2]*100-1)) for s in SYS)
    # VEV direction and Goldstone
    out["vev_direction"] = max(float(np.max(abs(np.einsum("k,kab->ab", f.n, f.N[r])-np.diag(f.m[r])/V))) for r in (1, 2))
    # must be zero: exact alignment
    al = Scaled(f, N={r: np.einsum("k,ab->kab", np.linalg.norm(f.Y[r], axis=(1, 2)), np.diag(f.m[r])/V) for r in (1, 2)})
    out["aligned_is_zero"] = max(float(np.max(abs(matching_direct(al, s)[0]))) for s in SYS)
    # must be zero: C2 for degenerate even and odd states
    eq = Scaled(f, G=f.H)
    I = np.linalg.inv(f.H); av, bv = couplings(f, "K")
    out["C2_equal_masses"] = float(abs(bv@(I-I)@bv))
    # must fail: wrong Goldstone direction, misaligned light tensor
    me, We, mo, Wo, gold = states(f); lo = mo < 1e3
    Wall = np.column_stack([gold, Wo[:, lo]]); mall = np.r_[1., mo[lo]]      # Goldstone kept with a 1 GeV regulator mass
    keep = np.arange(4) != np.argmax(abs(Wall[f.model.lll[2][4]])[1:])+1     # and a physical state dropped instead
    def light_c4(M, W, s="K"):
        av, bv = couplings(f, s); return abs(np.sum((av@W)*(bv@W)/M**2))
    right = light_c4(mo[lo], Wo[:, lo]); wrong = light_c4(mall[keep], Wall[:, keep]); kept = light_c4(mall, Wall)
    N2 = {1: f.N[1], 2: f.N[2].copy()}; k = f.model.lll[2][4]
    N2[2][k] = N2[2][k]+.1*np.linalg.norm(N2[2][k])*np.ones((3, 3))
    bad = observables(Scaled(f, N=N2))
    out["wrong_goldstone_change"] = float(abs(wrong/right-1))
    out["true_goldstone_kept_change"] = float(abs(kept/right-1))
    out["misaligned_light_dmK_ratio"] = float(bad["dmK"]["ratio"])
    assert out["methods"] < 1e-8 and out["rephasing_dmK_B"] < 1e-8 and out["decoupling"] < 1e-8 and out["vev_direction"] < 1e-14
    assert out["aligned_is_zero"] == 0 and out["C2_equal_masses"] == 0
    assert out["noninvariant_phase_moves"] > .1 and out["wrong_goldstone_change"] > .1 and out["misaligned_light_dmK_ratio"] > 1
    return out


def magic(f):
    """NLO magic numbers at eta = als(M)/als(mt): ratio of the C4 evolution to the leading-log one, taken to the same low scale."""
    out = {}
    for s, mu, A, b, c in (("K", 2., -1.1, 4.4, -.68), ("D", 2.8, -1.143, 3.63, -.56)):
        for M in (200., 561.56e3, 1.2e7):
            e = als(M)/als(163.); out[f"{s}_{M:.3g}"] = float(e**A*(b+e*c)/evolve(M, mu)[1][0, 0].real)
    return out


def error_factor(f):
    """Two-sigma hadronic shift of the dominant (scalar LR) part."""
    return {s: float(2*HAD[s]["rel"][2]) for s in SYS}


def evaluate():
    f, sc = declared(); g = gate(f, sc); st = states(f)
    me, We, mo, Wo, _ = st
    main = observables(f, st=st)
    res = dict(gate=g, main=main, main_ratios=short(main), controls=controls(f), nlo_over_ll_C4=magic(f), two_sigma_hadronic=error_factor(f))
    res["lowest_masses_GeV"] = dict(even=me[:8].tolist(), odd=mo[:7].tolist())
    res["light_couplings"] = [dict(state=l, mass=float(m[k]), sector="ud"[r-1], diag_over_m_v=np.real(np.diag(c)/(f.m[r]/V)).tolist(),
                              offdiag_abs=(abs(c)-np.diag(np.diag(abs(c)))).tolist())
                              for l, m, W, n in (("even", me, We, 4), ("odd", mo, Wo, 3)) for k in range(n) for r in (1, 2)
                              for c in [np.einsum("k,kab->ab", W[:, k], f.N[r])]]
    res["coefficients"] = {s: dict(C2_C2t_C4_re=matching_direct(f, s)[0].real.tolist(), im=matching_direct(f, s)[0].imag.tolist(),
                               heavy_share_of_C4=float(abs(matching_states(f, s, st)[1][2, matching_states(f, s, st)[0] > 1e3].sum()/matching_direct(f, s)[0][2]))) for s in SYS}
    res["amplitude_M12_GeV"] = {s: [complex(m12(f, s, st=st)[0]).real, complex(m12(f, s, st=st)[0]).imag] for s in SYS}
    var = {}
    var["light states only"] = short(observables(f, st=st, sel=lambda m: m < 1e3))
    var["heavy states only"] = short(observables(f, st=st, sel=lambda m: m > 1e3))
    var["levels n=0 (21 modes)"] = short(observables(solve(levels=0)))
    var["levels n=0..4 (102 modes)"] = short(observables(solve(levels=4)))
    var["common-scale Yukawas, 6 PeV"] = short(observables(solve(common=True)))
    var["right factors set to 1 (wrong masses)"] = short(observables(solve("none")))
    var["factors on the left instead"] = short(observables(solve("left")))
    var["factors on the selected mode only"] = short(observables(solve("selected")))
    var["conjugated phase branch"] = short(observables(solve(conj=True)))
    var["FLAG 2+1+1 kaon bag parameters"] = short(observables(f, st=st, had=hadronic("2+1+1")))
    def selected_link(f):                # vacuum held fixed
        Y2 = f.Y[2].copy(); k = f.model.lll[2]
        for j in k:
            if j != k[4]: Y2[j] = f.model.link.conj().T@Y2[j]
        q = Flavor.__new__(Flavor); q.__dict__.update(f.__dict__); q.Y = {1: f.Y[1], 2: Y2}; q.rotate()
        assert max(np.max(abs(q.m[r]/f.m[r]-1)) for r in (1, 2)) < 1e-5 and np.max(abs(abs(q.ckm)-abs(f.ckm))) < 1e-6
        return q
    q = selected_link(f)
    var["factors and link W on the selected mode only"] = short(observables(selected_link(solve("selected"))))
    o = observables(q, st=st); var["link W on the selected down mode only"] = short(o)
    for t in (.25, 4.):
        lt = (me*np.where(me < 1e3, np.sqrt(t), 1), We, mo*np.where(mo < 1e3, np.sqrt(t), 1), Wo, None)
        var[f"light squared masses x {t}"] = short(observables(f, st=lt))
    res["variants"] = var; res["variant_count"] = len(var)
    # smallest sqrt(B) with heavy masses proportional to sqrt(B)
    lim = {}
    for name, ff, keys in (("declared", f, ("dmK", "Bd", "Bs", "D_size", "epsK_any_phase", "D_CP_any_phase")), ("selected link", q, ("dmK", "epsK", "Bd", "Bs"))):
        for key in keys:
            fn = lambda l: np.log(observables(ff, st=heavy_scale(ff, np.exp(2*l)))[key]["ratio"])
            lim[f"{name}: {key}"] = float(6*np.exp(brentq(fn, np.log(2e-3), np.log(1e2), xtol=1e-4)))
    res["sqrtB_PeV_at_limit"] = lim
    lightr = var["light states only"]
    res["light_offdiagonal_growth_allowed"] = {k: float(lightr[k]**-.5) for k in ("dmK", "epsK_any_phase", "Bd", "Bs", "D_size", "D_CP_any_phase")}
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", type=Path, default=Path(__file__).with_name("results.json"))
    r = evaluate(); ap.parse_args().out.write_text(json.dumps(r, indent=1, allow_nan=False)+"\n")
    pr = lambda d: print("  "+"  ".join(f"{k} {v:.2e}" for k, v in d.items()))
    print("gate", r["gate"]); print("controls", r["controls"]); print("NLO/LL", r["nlo_over_ll_C4"], "\n2 sigma", r["two_sigma_hadronic"])
    print("main"); pr(r["main_ratios"])
    for k, v in r["variants"].items(): print(k); pr(v)
    print("sqrt(B) at limit, PeV", json.dumps(r["sqrtB_PeV_at_limit"], indent=1)); print("light growth", r["light_offdiagonal_growth_allowed"])
    broken = [k for k in KEYS[:6] if r["main_ratios"][k] > 1]
    print("[RESULT] P305 as declared, tree level:", "all six quantities within limits" if not broken else f"broken: {broken}")
