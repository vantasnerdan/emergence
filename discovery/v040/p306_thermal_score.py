"""One sealed replay of all frozen candidates, including negative controls."""
import json
import sys
from math import fsum
from pathlib import Path

import p306_thermal as search
import numpy as np

SPLITS = {"unseen": 5, "challenge": 5, "shift": 6}


def pair(values):
    return [float(np.median(values)), float(np.max(values))] if len(values) else None


def physical_tests(records, expansion, mh):
    """Score cumulative production above 60 GeV and initial-state intervention."""
    metrics = []
    for split, data, meta, pred in records:
        true = data[:, :, -1]
        c, y0, _ = np.array(meta["labels"]).T
        active = c > 0
        hot = [np.interp(60., data[i, ::-1, 1]*mh, row[::-1])
               for i, row in enumerate(pred-true)]
        delta = []
        for ci in np.unique(c):
            lo, hi = (c == ci) & (y0 == 0.), (c == ci) & (y0 > 0.)
            delta.append(np.max(abs((pred-true)[hi]-(pred-true)[lo])))
        late = expansion*(pred[:, -1]-true[:, -1])
        metrics.append((max(delta), abs(late[~active]), abs(np.array(hot)[active])))
    return dict(initial_shift_defect_max_Y=max(row[0] for row in metrics),
                c0_abs_spurious_Omega=pair(np.concatenate([row[1] for row in metrics])),
                active_abs_error_Y_above_60GeV=pair(np.concatenate([row[2] for row in metrics])),
                by_block_abs_Omega={s: pair(np.concatenate([
                    expansion*abs(pred[:, -1]-data[:, -1, -1])
                    for group, data, _, pred in records if group == s])) for s in SPLITS})


def evaluate(records, expansion, mh):
    true = np.concatenate([data[:, -1, -1] for _, data, _, _ in records])
    pred = np.concatenate([p[:, -1] for _, _, _, p in records])
    differences = [p-data[:, :, -1] for _, data, _, p in records]
    maxima = np.concatenate([np.max(abs(d), axis=1) for d in differences])
    mse = [fsum((d/search.UNIT)**2)/len(d) for segment in differences for d in segment]
    both = (true > 0) & (pred > 0)
    omega = expansion*true
    omega_pred = expansion*pred
    return dict(path_rmse_Z=(fsum(mse)/len(mse))**.5,
                path_sup_abs_Y=pair(maxima), late_abs_Omega=pair(abs(omega_pred-omega)),
                late_abs_ln_ratio_both_positive=pair(abs(np.log(pred[both]/true[both]))),
                n_both_positive=int(both.sum()), n_nonpositive_when_positive=int(sum((pred <= 0) & (true > 0))),
                n_decreasing=sum(int(sum(np.min(np.diff(p, axis=1), axis=1) < -1e-20))
                                 for _, _, _, p in records),
                n_wrong_side_012=int(sum((omega_pred > .12) != (omega > .12))),
                **physical_tests(records, expansion, mh))


def benchmark(parents, expansion, mh):
    lower_bound, refinement, fractions, entropy, late, shifts = [], [], [], [], [], []
    entropy_omega = []
    for _, data, meta in parents:
        c, initial, no_jac = np.array(meta["labels"]).T
        assert np.all(data[:, :, :-1] == data[:1, :, :-1])
        assert np.all(data[:, 0, -1] == initial)
        increments = data[:, :, -1]-initial[:, None]
        assert np.max(abs(increments[c == 0])) == 0
        for ci in np.unique(c):
            a, b = increments[c == ci]
            shifts.append(max(abs(a-b)))
        # Identical initial conditions and bath, different hidden portals.
        lower_bound.append(np.ptp(increments[initial == 0, -1])/2)
        refinement.append(meta["refinement"])
        for i in np.flatnonzero((initial == 0) & (c > 0)):
            y = increments[i]
            above = np.interp(60., data[i, ::-1, 1]*mh, y[::-1])
            fractions.append(above/y[-1])
            entropy.append(1-no_jac[i]/y[-1])
            entropy_omega.append(expansion*(y[-1]-no_jac[i]))
        late.extend(data[:, -1, -1])
    omega = expansion*np.array(late)
    return dict(n_histories=len(late), n_zero=int(sum(omega == 0)), n_over_012=int(sum(omega > .12)),
                min_margin_012=min(abs(omega-.12)), max_Omega=max(omega),
                Tc_GeV=sorted({meta["Tc"] for _, _, meta in parents}),
                parents_below_Tc_at_reheat=sum(meta["TR"] < meta["Tc"] for _, _, meta in parents),
                worst_case_abs_Omega_lower_bound=expansion*max(lower_bound),
                refinement_path_sup_over_final_produced_Y=max(refinement),
                refinement_Omega_envelope=max(omega)*max(refinement)/(1-max(refinement)),
                initial_shift_defect_max_Y=max(shifts), fraction_produced_above_60GeV=pair(fractions),
                entropy_omission_fractional_loss=pair(entropy),
                entropy_omission_Omega_loss=pair(entropy_omega))


def score(root):
    path = root/"frozen.json"
    frozen = json.loads(path.read_text())
    assert frozen["search_sha256"] == search.digest(Path(search.__file__))
    assert frozen["generator_sha256"] == search.digest(Path(__file__).with_name("p306_thermal_generate.py"))
    scales = json.loads((root/"private/scales.json").read_text())
    seen = {p.stem for split in ("train", "validation") for p in (root/split).glob("*.npz")}
    assert len(seen) == 28
    parents = []
    for split, count in SPLITS.items():
        files = sorted((root/split).glob("*.npz"))
        assert len(files) == count
        for file in files:
            assert file.stem not in seen
            seen.add(file.stem)
            data = search.load(file)
            meta = json.loads((root/"private"/(file.stem+".json")).read_text())
            parents.append((split, data, meta))
    reference = benchmark(parents, scales["expansion"], scales["mh"])
    scores = {}
    for seed, models in frozen["models"].items():
        scores[seed] = {}
        for mode, model in models.items():
            records = []
            for split, data, meta in parents:
                pred = search.replay(data[:, :, :-1], data[:, 0, -1], model)
                assert np.all(np.isfinite(pred))
                records.append((split, data, meta, pred))
            scores[seed][mode] = evaluate(records, scales["expansion"], scales["mh"])
    result = dict(base="adcb19c", freeze_sha256=search.digest(path), **frozen,
                  held_out_parents=SPLITS, scales=scales, truth=reference,
                  pair_order=["median", "maximum"], scores=scores)
    with (root/"p306_thermal.json").open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    score(Path(sys.argv[1]))
