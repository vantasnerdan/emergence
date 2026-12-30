"""Post-freeze split, normalization, domain and decision checks."""
import os
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
from pathlib import Path
import hashlib
import json
import numpy as np
from score import predict

root = Path(".")
cards = json.loads((root/"frozen.json").read_text())
scores = json.loads((root/"scores.json").read_text())
assert hashlib.sha256((root/"frozen.json").read_bytes()).hexdigest() == scores["selection_sha256"]
summary = {}
parents = {}
for name in sorted({c["dataset"] for c in cards.values()}):
    with np.load(root/"data"/(name+".npz")) as d:
        group, split, x, y = (d[k] for k in ("group","split","X","y"))
        names = d["features"].tolist()
    for g, s in zip(group,split,strict=True):
        assert parents.setdefault((name[:4],g),s) == s
    test = ~np.isin(split,["train","val"])
    train = split=="train"
    assert not set(map(tuple,x[test])) & set(map(tuple,x[~test]))
    batch = [(i,c) for i,c in cards.items() if c["dataset"]==name]
    pred = []
    for i, c in batch:
        assert c["features"] == names
        data = np.load(root/f"fit/{i}.npz")
        assert set(data.files)=={"X","y"}
        assert data["X"].shape==(sum(train),len(names))
        t = y[train,c["column"]]
        if c["kind"]=="positive":
            t = np.log(t)
        def sort(a):
            return a[np.lexsort(a.T)]
        expected = np.column_stack((x[train]/c["divisor"],(t-c["center"])/c["spread"]))
        assert np.array_equal(sort(expected),sort(np.column_stack((data["X"],data["y"]))))
        pred.append(predict(c,x[test])["real"])
    q = np.column_stack(pred)
    z, target = x[test],y[test]
    info = {"parents":len(set(group)), "columns":names}
    if name=="p303_bulk":
        assert np.array_equal((x[:,0]<.048)&(x[:,2]<2.04),split=="corner")
        info["supercritical_min_abs_log"] = float(min(abs(target[:,3])))
    if name=="p304_arms":
        assert np.all(z[:,1]/np.sqrt(z[:,0])>=.13-1e-13,where=z[:,2]<.35)
        offsets = [np.ptp(q[group[test]==g],axis=0) for g in np.unique(group[test])]
        info["worst_rescaling_spread_log_first_three_raw_em"] = np.max(offsets,axis=0).tolist()
    if name=="p304_spectrum":
        assert 7.5 not in x[~test,3]
        info["pion_margin_min"] = float(min(target[:,3]-z[:,2]**2))
        wrong = q[:,3]>=np.exp(q[:,4])
        info["true_floor_gap_at_misses"] = (target[wrong,3]-target[wrong,4]).tolist()
    if name=="p305":
        assert not set(x[test,4]) & set(x[~test,4])
        assert np.all((x[split=="soft",2:4]<.8).any(1)|(x[split=="soft",2:4]>1.2).any(1))
        assert np.array_equal(y[:,:4].max(1),y[:,4])
        miss = (q[:,4]>np.log(3e-7))!=(target[:,4]>3e-7)
        info["true_rotation_at_misses"] = target[miss,4].tolist()
        info["nearest_absolute_cut_margin"] = float(min(abs(target[:,4]-3e-7)))
    if name=="p306_strip":
        assert not set(z[:,0]) & set(x[~test,0])
        assert np.array_equal(x[:,0]>10,split=="large")
        assert not ((x[~test,1]>=3)&(x[~test,1]<=5)).any()
        info["nearest_absolute_cut_margin_spectral"] = float(min(abs(target[:,0]-7.2e-5)))
    summary[name]=info
print(json.dumps(summary,indent=2,allow_nan=False))
