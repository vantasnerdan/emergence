"""P312. One 5D wall fixes its own length, carries gravity, the swap energy and the shadow fermion. Every stored wall is solved again here."""
import argparse, json, os, time
from pathlib import Path
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
HERE = Path(__file__).resolve().parent
import sys; sys.path.insert(0, str(HERE))
from multiprocessing import Pool
import numpy as np
from scipy.special import iv, ivp
import dark as K
import wall as W
HBARC, A_S = 1.97327e-16, 2.1e-9                                    # GeV m; scalar amplitude of the CMB
RATIOS, TRS = (.3, 1., 3.), (150., 200., 300.)
R_REACH = 1e-3                                                       # smallest tensor ratio aimed at by LiteBIRD


def solve(D):
    S, x, R = W.profile(D); k, mu = W.scales(D, S, R); m2, stable = W.radion(D); mr = np.sqrt(m2)*mu; norm = W.radion_norm(D, m2)*mu; H, inside = W.hubble(D)
    xg, low = W.gluon(D, S, x, R); M, slope = K.match(S, R, mu); out = [k, mu, mr, norm, H*mu, xg*mu, low, M, slope, stable, inside]
    yr = np.array([K.resonance(TRS[1], q) for q in mr])
    for r in RATIOS: out += K.relic(mu, k, mr, norm, r, yr=yr)
    for t in (TRS[0], TRS[2]): out.append(K.relic(mu, k, mr, norm, 1., t)[0])
    return np.array(out, float)


def spread(z): return dict(zip(("min", "p2.5", "median", "p97.5", "max"), np.percentile(z, [0, 2.5, 50, 97.5, 100]).tolist()))


def refine(D):
    """Finer grids on a few walls, and the switch to first-order flow moved outwards."""
    S, x, R = W.profile(D); mu = W.scales(D, S, R)[1]; M = K.match(S, R, mu)[0]; m2 = W.radion(D)[0]; H = W.hubble(D)[0]; S2, x2, R2 = W.profile(D, 1000, 6., 4400); mu2 = W.scales(D, S2, R2)[1]
    worst = lambda a, b: float(np.max(abs(a/b-1))); return dict(mu=worst(mu, mu2), swap_mass=worst(M, K.match(S2, R2, mu2)[0]), radion=worst(m2, W.radion(D, 900, 11.)[0]), hubble=worst(H, W.hubble(D, 1000, 6.)[0]))


def closed_form(nu=2.3, L=9.):
    """On exact AdS the swap energy is C(nu) mu^4 (mu/k)^(2 nu)."""
    from math import gamma, log, pi
    q = np.linspace(1e-4, 40, 20001); C = np.trapezoid(q**(3+2*nu)/(iv(nu, q)*(2*iv(nu, q)+q*ivp(nu, q))), q)*4*2**(-2*nu)/((nu-2)*gamma(nu)**2)/(16*pi**2); S = np.linspace(0, L, 1201)[:, None]
    return float(K.swap(S, np.ones_like(S), np.array([[(nu*nu-4)**.5]]))[0, 0]-log(C)+2*nu*L)


def controls(D, X):
    """Each must fail."""
    some = D[::25]
    with np.errstate(all="ignore"): soft = {str(f): int(np.isfinite(W.height(z, W.slope(z)[:, None])[:, 0]).sum()) for f in (1, .1) for z in [some*np.array([1, f, 1, 1, 1, 1])]}
    assert soft["1"] == len(some) and soft["0.1"] < len(some)/4, soft
    i = int(np.argmin(X[2])); mu, k, mr, n = X[1], X[0], X[2], X[3]
    m, res = K.relic(mu, k, mr, n, 1.); old = .12*(10.362744943844188/m)**3
    return dict(old_shadow_mass_overcloses_by=spread(old/.12), lightest_radion=dict(mass_GeV=float(mr[i]), resonance_over_higgs={str(int(T)): float(K.relic(mu[[i]], k[[i]], mr[[i]], n[[i]], .3, T)[1][0]) for T in TRS}),
                static_walls_with_scalar_scaled_by=soft, inflation_at_1e13_GeV_over_ceiling=float((1e13/X[4]).min()))


def evaluate(cores):
    D = np.loadtxt(HERE/"walls.txt"); assert (D[:, 3]*D[:, 4] <= 1).all() and ((D > .0999) & (D < 10.001)).all()
    with Pool(cores) as pool: X = np.concatenate(pool.map(solve, [D[i:i+48] for i in range(0, len(D), 48)], chunksize=1), axis=1); fine = pool.map(refine, [D[i::200] for i in (0, 67, 133)])
    assert np.isfinite(X).all() and X[9].all() and X[10].all(); ok = (X[7] >= .1) & (X[7] <= 10);           # all order-one numbers stay in 0.1 to 10
    left_out = [dict(row=int(i), bulk_mass_over_k=float(X[7, i]), over_inner_curvature=float(X[7, i]/D[i, 3])) for i in np.where(~ok)[0]]; D, X = D[ok], X[:, ok]
    k, mu, mr, norm, H, mg, low, M, slope, stable, inside = X[:11]; m, res = X[11:17:2], X[12:18:2]; early, late = X[17:19]; r = 2*H**2/(np.pi**2*A_S*W.MRED**2)
    assert (mg >= low).all()
    fine = {key: max(f[key] for f in fine) for key in fine[0]}; ads = closed_form(); assert abs(ads) < 1e-5 and max(fine.values()) < 1e-2, (ads, fine)
    assert (r < R_REACH/1000).all()
    drift = np.maximum(abs(early/m[1]-1), abs(late/m[1]-1)); radion_eta = 2*(W.MRED/norm)**2; yh = K.higgs(200.); shift = (1.2e8/(mr*norm)**2)
    return dict(walls=len(D), left_out=left_out, gravity=dict(k_over_M5=spread(D[:, 4]), k_GeV=spread(k), warped_scale_GeV=spread(mu), radion_GeV=spread(mr), radion_norm_GeV=spread(norm), radion_range_m=spread(HBARC/mr), first_gluon_GeV=spread(mg), log10_extra_force_at_1fm=float(((np.log(radion_eta)-1e-15*mr/HBARC)/np.log(10)).max())),
                swap=dict(target_GeV4=K.V_DE, bulk_mass_over_k=spread(M), dlnV_dlnM=spread(slope), closed_form_error=ads), shadow={str(q): dict(mass_MeV=spread(1e3*a), walls_with_resonance_above_5_percent=int((b > .05).sum())) for q, a, b in zip(RATIOS, m, res)},
                reheating=dict(yield_from_pairs=float(yh[1]/yh[0]), mass_change_150_to_300_GeV=spread(drift)), vacuum=dict(electroweak_shift_of_ln_mu=spread(shift)), inflation=dict(H_max_GeV=spread(H), H_max_over_radion=spread(H/mr), tensor_ratio_ceiling=spread(r)), controls=controls(D, X), refinement=fine)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", type=Path, default=HERE/"results.json"); ap.add_argument("--cores", type=int, default=min(8, os.cpu_count() or 1)); args = ap.parse_args(); t0 = time.time()
    out = evaluate(args.cores); args.out.write_text(json.dumps(out, indent=1, allow_nan=False)+"\n"); print(json.dumps(out, indent=1)); print(f"{time.time()-t0:.0f} s"); print(f"[RESULT] {out['walls']} walls: observed swap energy and relic density on all, {len(out['left_out'])} left out for a bulk mass outside 0.1 to 10 k; tensor ratio ceiling {out['inflation']['tensor_ratio_ceiling']['max']:.1e}")
