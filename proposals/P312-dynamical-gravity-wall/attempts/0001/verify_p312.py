"""P312. One 5D wall fixes its own length, carries gravity, the swap energy and the shadow fermion. Every stored wall is solved again here."""
import argparse, json, os, sys, time
from pathlib import Path
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
from multiprocessing import Pool
import numpy as np
from scipy.special import iv, ivp
import dark as K
import wall as W
HBARC, A_S = 1.97327e-16, 2.1e-9                                    # GeV m; scalar amplitude of the CMB
RATIOS, TRS = (.3, 1., 3.), (150., 200., 300.)
NAMES = "k mu mr norm H z zero low_ok edge_ok xg limit M slope tangential mixed".split()


def solve(D):
    S, x, R = W.profile(D); k, mu = W.scales(D, S, R); assert R.min() >= 1; p = W.slope(D); lam, one, norm, mode = W.lowest(D, p); mr = np.sqrt(lam)*mu; norm = norm*mu
    H, inside, z, h2 = W.hubble(D); top, two, _, _ = W.lowest(D, p*z, h2[:, None]); xg, low = W.gluon(D, S, x, R); M, slope = K.match(S, R, mu); a, b = W.curvature(D, S, x, R)
    out = [k, mu, mr, norm, H*mu, z, (top-4*h2)/lam, one & two, inside, xg*mu, low, M, slope, a, b]; yr = np.array([K.resonance(TRS[1], q) for q in mr]); args = mu, mr, norm, S, R, mode
    for r in RATIOS: out += K.relic(*args, r, yr=yr)
    for t in (TRS[0], TRS[2]): out.append(K.relic(*args, 1., t)[0])
    for f in (0., 3.): out.append(K.relic(*args, 1., yr=yr, broken=f)[0])
    return np.array(out, float)


def spread(z): return dict(zip(("min", "p2.5", "median", "p97.5", "max"), np.percentile(z, [0, 2.5, 50, 97.5, 100]).tolist()))


def refine(D):
    """Finer grids on a few walls, the switch to first-order flow moved outwards, and the sign of m^2 on both sides of the largest rate."""
    p = W.slope(D); S, x, R = W.profile(D); mu = W.scales(D, S, R)[1]; M = K.match(S, R, mu)[0]; lam, _, norm, mode = W.lowest(D, p); H, _, z, _ = W.hubble(D); S2, x2, R2 = W.profile(D, 1000, 6., 4400); mu2 = W.scales(D, S2, R2)[1]
    lam2, _, norm2, mode2 = W.lowest(D, p, n=900, top=14.); worst = lambda a, b: float(np.max(abs(a/b-1))); m = [K.relic(u, np.sqrt(l)*u, n*u, s, r, q, 1.)[0] for u, l, n, s, r, q in ((mu, lam, norm, S, R, mode), (mu2, lam2, norm2, S2, R2, mode2))]; side = []
    for f in (.98, 1.02): y = 1-(1-z)*f; h2 = D[:, 1]**2*p*p*(1-y*y)/12; side.append(W.lowest(D, p*y, h2[:, None])[0]-4*h2)
    assert (side[0] > 0).all() and (side[1] < 0).all()
    return dict(mu=worst(mu, mu2), swap_mass=worst(M, K.match(S2, R2, mu2)[0]), radion=worst(lam, lam2), radion_norm=worst(norm, norm2), hubble=worst(H, W.hubble(D, 1000, 10.)[0]), shadow_mass=worst(m[0], m[1]))


def closed_form(nu=2.3, L=9.):
    """On exact AdS the swap energy is C(nu) mu^4 (mu/k)^(2 nu)."""
    from math import gamma, log, pi
    q = np.linspace(1e-4, 40, 20001); C = np.trapezoid(q**(3+2*nu)/(iv(nu, q)*(2*iv(nu, q)+q*ivp(nu, q))), q)*4*2**(-2*nu)/((nu-2)*gamma(nu)**2)/(16*pi**2); S = np.linspace(0, L, 1201)[:, None]
    return float(K.swap(S, np.ones_like(S), np.array([[(nu*nu-4)**.5]]))[0, 0]-log(C)+2*nu*L)


def short(D):
    """Length in e-folds with the scalar scaled down by ten, up to the first point where the field reaches its outer value."""
    d = D*np.array([1, .1, 1, 1, 1, 1])
    with np.errstate(all="ignore"): X, _ = W.climb(d, W.slope(d)[:, None], 4000, 5., keep=True)
    hit = X[..., 0] <= d[:, 5]-1; assert hit.any(0).all(); return np.argmax(hit, 0)*5/4000


def evaluate(cores):
    D = np.loadtxt(HERE/"walls.txt"); assert ((D > .0999) & (D < 10.001)).all(); chunks = [D[i:i+36] for i in range(0, len(D), 36)]
    with Pool(cores) as pool: fine = pool.map_async(refine, [D[i::200] for i in (0, 67, 133)], chunksize=1); X = np.concatenate(pool.map(solve, chunks, chunksize=1), axis=1); fine = fine.get()
    assert np.isfinite(X).all(); v = dict(zip(NAMES, X)); assert v["low_ok"].all() and v["edge_ok"].all() and (v["xg"] >= v["limit"]).all() and (v["z"] > 0).all() and abs(v["zero"]).max() < 1e-3
    flat = (v["tangential"] <= 1) & (v["mixed"] <= 1); ok = flat & (v["M"] >= .1) & (v["M"] <= 10); out = np.where(flat & ~ok)[0]
    left_out = dict(curvature_above_M5=int((~flat).sum()), bulk_mass_out_of_range=[dict(row=int(i), bulk_mass_over_k=float(v["M"][i]), over_inner_curvature=float(v["M"][i]/D[i, 3])) for i in out])
    everything = float(v["H"].max()); D, X = D[ok], X[:, ok]; v = dict(zip(NAMES, X)); rel = X[15:27].reshape(3, 4, -1); early, late, none, triple = X[27:]; mu, mr, norm, H = (v[q] for q in ("mu", "mr", "norm", "H")); r = 2*H**2/(np.pi**2*A_S*W.MRED**2)
    fine = {key: max(f[key] for f in fine) for key in fine[0]}; ads = closed_form(); assert abs(ads) < 1e-5 and max(fine.values()) < 1e-2, (ads, fine); assert r.max() < 1e-19
    m1 = rel[1, 0]; change = lambda a: np.abs(a/m1-1); T, d, p = K.channels(200.); total = np.trapezoid(d+p, np.log(T)); pair = np.trapezoid(p, np.log(T))/total; low = np.trapezoid(np.where(T < 160, p, 0), np.log(T))/total; reach = 1e-15*mr/HBARC
    yeq = 1.5*1.2020569/np.pi**2/(2*np.pi**2/45*105.4); width = mr**3/(8*np.pi*norm**2)*200**2; hub = 1.66*np.sqrt(105.4)*200**2/K.MPL; kk = (1e3)**3*mu/(mu**2*D[:, 4]**-3/2)/(3.83*mu)**2/.3; need = np.sqrt(K.NEED/total/10.362744943844188**3)*mu**2
    return dict(walls_in=sum(map(len, chunks)), walls=len(D), left_out=left_out, largest_H_GeV_before_cuts=everything,
                gravity=dict(k_over_M5=spread(D[:, 4]), k_GeV=spread(v["k"]), warped_scale_GeV=spread(mu), radion_GeV=spread(mr), radion_norm_GeV=spread(norm), radion_range_m=spread(HBARC/mr), first_gluon_GeV=spread(v["xg"]), log10_extra_force_at_1fm=float(((np.log(2*(W.MRED/norm)**2*(1+reach))-reach)/np.log(10)).max())),
                swap=dict(target_GeV4=K.V_DE, bulk_mass_over_k=spread(v["M"]), dlnV_dlnM=spread(v["slope"]), closed_form_error=ads),
                shadow={str(q): dict(mass_MeV=spread(1e3*a[0]), bulk_mass_over_k=spread(a[2]), radion_slope=spread(a[3]), walls_with_resonance_above_5_percent=int((a[1] > .05).sum())) for q, a in zip(RATIOS, rel)},
                relic_checks=dict(yield_from_pairs=float(pair), pairs_below_160_GeV=float(low), mass_change_pairs_below_160_times_0_or_3=spread(np.maximum(change(none), change(triple))), mass_change_150_to_300_GeV=spread(np.maximum(change(early), change(late))), largest_yield_over_equilibrium=float((K.NEED/rel[:, 0]/yeq).max()), radion_width_over_hubble_at_200_GeV_min=float((width/200**2/hub).min()), graviton_benchmark_amplitude_over_direct_max=float(kk.max())),
                vacuum=dict(shift_of_ln_mu_from_face_energy_1p2e8_GeV4=spread(4*1.2e8/(mr*norm)**2)), inflation=dict(H_max_GeV=spread(H), H_max_over_radion=spread(H/mr), m2_at_H_max_over_flat=float(abs(v["zero"]).max()), tensor_ratio_ceiling=spread(r)),
                controls=dict(b_over_a_for_old_shadow_mass=spread(need), e_folds=spread(np.log(v["k"]/mu)), e_folds_with_scalar_scaled_by_0p1=spread(short(D)), inflation_at_1e13_GeV_over_ceiling=float((1e13/H).min())), refinement=fine)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", type=Path, default=HERE/"results.json"); ap.add_argument("--cores", type=int, default=min(8, os.cpu_count() or 1)); args = ap.parse_args(); t0 = time.time()
    out = evaluate(args.cores); args.out.write_text(json.dumps(out, indent=1, allow_nan=False)+"\n"); print(json.dumps(out, indent=1)); print(f"{time.time()-t0:.0f} s"); print(f"[RESULT] {out['walls']} of {out['walls_in']} walls kept: observed swap energy and relic density on all; tensor ratio ceiling {out['inflation']['tensor_ratio_ceiling']['max']:.1e}")
