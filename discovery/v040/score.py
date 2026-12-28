"""Final scoring only. The Robin identity first enters here."""
import os
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import mpmath as mp
from select_laws import design, eval_tree


@mp.workdps(60)
def robin(x, a):
    # Independent subgap root and analytic derivative of the boundary Green function.
    x,z = mp.mpf(x),mp.mpf(a)**2
    y = mp.findroot(lambda y: y*mp.coth(y)-x, x)
    m2 = (y/mp.sinh(y))**2
    residue = 2*y*y/(x-m2)
    q = mp.sqrt(x*x+z)
    denom = z/(q+x)+2*q/mp.expm1(2*q)
    norm = (mp.coth(q)-q/mp.sinh(q)**2)/(2*q*denom**2)
    loss = 1-residue/((m2+z)**2*norm)
    bound = 2*(m2+z)**2/(3*mp.pi**4*2047**3*residue)
    return float(loss),float(bound)


def predict(card, X):
    x = X/card["divisor"]
    center, spread = card["center"], card["spread"]
    linear = card["linear"]
    with np.errstate(all="ignore"):
        predictions = dict(constant=np.full(len(x),center),
            linear=center+spread*(design(x,np.asarray(linear["mask"]))@linear["coeff"]))
        for arm in ("real","shuffle"):
            for entry in [card[arm]["winner"], *card[arm]["seeds"]]:
                key = arm if entry is card[arm]["winner"] else f'{arm}_{entry["seed"]}'
                predictions[key] = center+spread*eval_tree(entry["expr"],x)
    return predictions


def metrics(card, y, pred):
    signed = card["kind"] == "signed"
    scale = card["signed_scale"] if signed else 1.
    good = np.isfinite(pred)
    e = np.abs(pred[good]-y[good])/scale
    # No replacement, clipping, or fallback for domain failures.
    stats = dict(invalid=int(sum(~good)), median=float(np.median(e)) if len(e) else None,
                 maximum=float(max(e)) if len(e) else None)
    if signed:
        stats.update(sign_correct=int(sum(good & (np.sign(y)==np.sign(pred)))))
    return stats


def decisions(name,truth,pred,X):
    valid = np.all(np.isfinite(pred),axis=1)
    out = {"invalid_rows":int(sum(~valid))}
    def binary(label, a, b):
        out[label] = dict(actual=int(sum(a)), TP=int(sum(a & b & valid)),
                          FP=int(sum(~a & b & valid)), FN=int(sum(a & ~b & valid)))
    if name == "p305":
        cut = np.log(3e-7)
        binary("rotation",truth[:,4]>cut,pred[:,4]>cut)
        out["argmax_correct"] = int(sum(valid & (truth[:,:4].argmax(1)==pred[:,:4].argmax(1))))
        binary("any_component",truth[:,:4].max(1)>cut,pred[:,:4].max(1)>cut)
    elif name == "p303_bulk":
        binary("supercritical",truth[:,3]>0,pred[:,3]>0)
        if np.any(valid):
            out["mass_range_max_log_defect"] = float(max(abs(pred[valid,1]+pred[valid,2])))
    elif name == "p303_pair":
        binary("force_larger",truth[:,1]>truth[:,0],pred[:,1]>pred[:,0])
    elif name == "p304_spectrum":
        binary("negative_truncation",truth[:,0]<0,pred[:,0]<0)
        binary("negative_restored_ray",truth[:,2]<0,pred[:,2]<0)
        binary("below_free_floor",truth[:,3]<np.exp(truth[:,4]),pred[:,3]<np.exp(pred[:,4]))
        binary("below_pion",truth[:,3]<X[:,2]**2,pred[:,3]<X[:,2]**2)
        out["invalid_overlap"] = int(sum(valid & (np.abs(pred[:,1])>1)))
        out["true_floor_offset_range"] = [float(f(truth[:,3]-np.exp(truth[:,4]))) for f in (min,max)]
    elif name == "p304_arms" and np.any(valid):
        out["axial_identity_max_defect"] = float(max(abs(np.exp(pred[valid,2])-
            (5/9)*(1+2*np.exp(pred[valid,1])))))
    elif name == "p306_strip":
        binary("within_leg_bound",truth[:,0]<np.log(7.2e-5),pred[:,0]<np.log(7.2e-5))
    return out


def evaluate(name, cards):
    with np.load(f"data/{name}.npz") as raw:
        mask = ~np.isin(raw["split"],["train","val"])
        split, X, Y, g = [raw[k][mask] for k in ("split","X","y","group")]
        sizes = {s:len(set(raw["group"][raw["split"]==s])) for s in sorted(set(raw["split"]))}
    result = dict(group_counts=sizes)
    if name == "p306_strip":
        exact,bound = np.array([robin(*row) for row in X]).T
        delta = exact - Y[:,0]
        assert np.all(delta >= -1e-14) and np.all(delta <= bound+1e-14)
        result["resolvent"] = dict(spectral_max_log=float(max(abs(np.log(exact/Y[:,0])))),
            max_tail=float(max(bound)), max_absolute=float(max(abs(delta))),
            asymptotic_ratio={str(x):robin(x,1.)[0]*16*x**4 for x in (12,24,48,96)})
        Y[:,0] = exact
    forecasts = {}
    assert len(cards) == Y.shape[1]
    for i, card in enumerate(cards):
        assert i == card["column"]
        if card["kind"] == "positive":
            Y[:,i] = np.log(Y[:,i])
        forecasts[card["target"]] = predict(card,X)
    for key in [*sorted(set(split)), "all"]:
        idx = np.ones(len(g),dtype=bool) if key=="all" else split==key
        row = dict(n=int(sum(idx)), decisions={}, errors={})
        for model in ("constant","linear","real","shuffle"):
            pred = np.column_stack([col[model][idx] for col in forecasts.values()])
            row["decisions"][model] = decisions(name,Y[idx],pred,X[idx])
        for i, (target, predictions) in enumerate(forecasts.items()):
            row["errors"][target] = {model:metrics(cards[i],Y[idx,i],p[idx])
                for model,p in predictions.items() if key=="all" or "_" not in model}
        result[key]=row
    return result


if __name__ == "__main__":
    path = Path(sys.argv[1])
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest == sys.argv[2], "selection changed"
    cards = json.loads(path.read_text())
    names = sorted({c["dataset"] for c in cards.values()})
    result = {"selection_sha256":digest}
    for name in names:
        result[name] = evaluate(name,[v for v in cards.values() if v["dataset"]==name])
    print(json.dumps(result,indent=1,allow_nan=False))
