"""P310. Low-energy flavor limits on P305: neutral scalars and torus gluons at tree level, charged scalars in loops and at tree level.
Tested subject: P305/0003. Failing control: P305/0002, evaluated in full. Limits were fixed before the amplitudes. Parts run on up to 8 cores."""
import argparse, json, os, sys, time
from multiprocessing import Pool
from pathlib import Path
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
HERE = Path(__file__).resolve().parent; NEW = HERE.parents[2]/"P305-v040-higgs-axis-selection/attempts/0003"
sys.path[:0] = [str(HERE), str(NEW)]
import numpy as np
import gluon as gl
import loops as lp
import tree as tr
import verify_p305_v3 as new
a, V = tr.a, tr.V
OLD_B = 6e6
MAIN = json.loads((NEW/"results.json").read_text())["main"]
SOFT = (1/16, 1/8, 1/4, 1/2, 1., 2., 4., 8., 16., 32., 64.)
SOFT_KEYS = ("bsgamma", "Bs", "Bd", "epsK", "Rb")


def subject(rootB=new.SQRTB, **kw): return new.solve(MAIN["c"], lt=MAIN["stability"]["lambda_t"], rootB=rootB, **kw)


def repaired():
    f = subject(); c, L = lp.light(f); M, zu, zd, zl = L; mass = float(np.max(abs(c["M"][:4]/np.array(MAIN["charged_GeV"])-1))); assert mass < 1e-7
    out = dict(masses_against_P305=mass, charged_GeV=M.tolist(), zeta_u=zu[:, 2].tolist(), zeta_d=zd[:, 2].tolist(), zeta_l=zl[:, 2].tolist(), charged_current_error=c["charged_current_error"], light_offdiag=[float(c["off_"+k][:3].max()) for k in "ud"], sum_uu=float(zu[:, 2]@zu[:, 2]), sum_ud=float(zu[:, 2]@zd[:, 2]))
    out["tree"] = dict(gluons_and_scalars=gl.short(gl.test(f, new.SQRTB)), gluons=gl.short(gl.test(f, new.SQRTB, False)), gluon_epsK_shift=float(gl.test(f, new.SQRTB, False)["epsK"]["value"]), scalars=tr.short(tr.observables(f)), controls=tr.controls(f))
    main = lp.observables2(*L, f); out["loops"] = dict(values=main, ratios=lp.ratios(main), top_mass_173=lp.ratios(lp.observables2(*L, f, mtop=173.)), controls=lp.controls2(*L, f, main))
    w = new.scenario(f); out["with_uncertainties"] = w; out["largest_with_uncertainties"] = [max(w, key=w.get), max(w.values())]
    from scipy.optimize import brentq
    out["masses_may_fall_to"] = {k: float(brentq(lambda s: lp.ratios(lp.observables2(s*M, zu, zd, zl, f))[k]-1, .1, 1., xtol=1e-6)) for k in ("bsgamma", "Bd", "Bs", "epsK", "Rb")}
    return out


def choices():
    """P305's own free choices, on the repaired spectrum. Reported, not gates."""
    cases = {"conjugate phase": dict(conj=True), "right factors on the left": dict(transform="left"), "right factors on the selected mode": dict(transform="selected"), "Yukawas at one common scale": dict(common=True), "levels 0 to 4": dict(levels=4)}
    out = {}
    for k, x in cases.items(): f = subject(**x); out[k] = dict(tree=gl.short(gl.test(f, new.SQRTB)), loops=lp.ratios(lp.observables2(*lp.light(f)[1], f)))
    return out


def low_scale():
    """The repaired link with the old flux scale: the charged scalars pass and the gluon levels fail."""
    f = subject(rootB=OLD_B); r = gl.short(gl.test(f, OLD_B)); l = lp.ratios(lp.observables2(*lp.light(f)[1], f)); assert r["dmK"] > 1 and max(l.values()) < 1; return dict(tree=r, loops=l)


def old(part, *args):
    a.B = (OLD_B/V)**2
    if part == "tree": return tr.evaluate()
    if part == "loops": return lp.evaluate()
    if part == "gluons": f, _ = tr.declared(); return dict(gluons_and_scalars=gl.short(gl.test(f, OLD_B)), checks=gl.checks(f), smallest_sqrtB_GeV=dict(nominal=gl.smallest(f, 1.), with_uncertainties=gl.smallest(f)))
    return getattr(lp, part)(*args)


def call(t): return globals()[t[0]](*t[1:])


def evaluate(cores):
    with Pool(cores) as pool:
        go = lambda *t: pool.apply_async(call, (t,)); slow = {k: go("old", "soft_needed", k) for k in SOFT_KEYS}; parts = {k: go("old", k) for k in ("loops", "tree", "gluons")}
        top = {k: go(k) for k in ("repaired", "choices", "low_scale")}; scan = {str(p): go("old", "soft_scan", p) for p in SOFT}
        out = {k: x.get() for k, x in top.items()}; o = {k: x.get() for k, x in parts.items()}; o["soft_mixing_scan"] = {k: x.get() for k, x in scan.items()}; o["soft_mixing_needed"] = {k: x.get() for k, x in slow.items()}
    out["P305_0002"] = o; w = out["repaired"]["with_uncertainties"]; fails = [k for k in lp.KEYS if o["loops"]["ratios"][k] > 1]+["tree "+k for k, x in o["gluons"]["gluons_and_scalars"].items() if x > 1]
    assert set(SOFT_KEYS)|{"tree dmK", "tree D_size"} == set(fails), fails                             # the control must fail, for these reasons
    out["verdict"] = dict(P305_0003_within_limits=max(w.values()) < 1, P305_0002_breaks=fails); assert out["verdict"]["P305_0003_within_limits"], w
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", type=Path, default=HERE/"results.json"); ap.add_argument("--cores", type=int, default=min(8, os.cpu_count() or 1)); args = ap.parse_args(); t0 = time.time()
    r = evaluate(args.cores); args.out.write_text(json.dumps(r, indent=1, allow_nan=False, default=float)+"\n"); o = r["P305_0002"]
    for k in ("repaired", "choices", "low_scale", "verdict"): print(k, json.dumps(r[k], default=float))
    print("0002 loops", o["loops"]["ratios"], "\n0002 scalars", o["tree"]["main_ratios"], "\n0002 gluons", o["gluons"]); print(f"{time.time()-t0:.0f} s"); print("[RESULT] P305/0003 within all P310 limits. P305/0002 breaks", ", ".join(r["verdict"]["P305_0002_breaks"]))
