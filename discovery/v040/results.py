"""Reconstruct the locked validation choices and print the compact test table."""
import os
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from select_laws import SEEDS, BUDGETS, sparse, front, rmse, eval_tree


def report(root):
    frozen = (root/"frozen.json").read_bytes()
    cards = json.loads(frozen)
    scores = json.loads((root/"scores.json").read_bytes())
    assert scores["selection_sha256"] == hashlib.sha256(frozen).hexdigest()
    assert len(cards) == 23
    print("# Held-out scores for 23 independent PySR targets\n")
    print("All families pooled by row within a target. Column pairs give median / maximum absolute error. "
          "L is natural-log error and S divides the absolute error by the largest absolute training label. "
          "The sign column counts correct signs for S. The last column gives the range of maximum errors for "
          "three separately selected unshuffled seeds.\n")
    print("| ID | Target | N | Metric | PySR | Constant | Log-linear | Shuffled | Sign | Seed maxima |")
    print("|---|---|---:|:---:|---:|---:|---:|---:|---:|---:|")
    for code, info in cards.items():
        for arm in ("real","shuffle"):
            a = info[arm]
            assert a["pareto"] == front(a["pareto"])
            assert sparse(a["pareto"]) == a["winner"]
            assert [w["seed"] for w in a["seeds"]] == list(SEEDS)
            assert all(r["budget"] in BUDGETS for r in a["pareto"]+a["seeds"])
        if (root/"fit").is_dir():
            train = root / f"fit/{code}.npz"
            assert hashlib.sha256(train.read_bytes()).hexdigest() == info["train_sha256"]
            assert set(np.load(train).files)=={"X","y"}
            val = np.load(root / f"dev/{code}.npz")
            for arm in ("real","shuffle"):
                for item in info[arm]["pareto"]:
                    error = rmse(eval_tree(item["expr"], val["X"]), val["y"])
                    assert np.isclose(error,item["rmse"],rtol=1e-10,atol=1e-14)
        dataset = scores[info["dataset"]]["all"]
        target = info["target"]
        r = dataset["errors"][target]
        def stats(key):
            value = r[key]
            assert value["invalid"] == 0
            return f'{value["median"]:.3g} / {value["maximum"]:.3g}'
        maxima = [r[f"real_{s}"]["maximum"] for s in SEEDS]
        sign = r["real"].get("sign_correct","")
        metric = "S" if info["kind"] == "signed" else "L"
        print(f'| {code} | {target} | {dataset["n"]} | {metric} | {stats("real")} | '
              f'{stats("constant")} | {stats("linear")} | {stats("shuffle")} | {sign} | '
              f'{min(maxima):.3g}–{max(maxima):.3g} |')
    print("\nAll pooled winners and the four main comparison columns returned finite values throughout. "
          "The separate seed 113 translation-overlap fit failed on one row. Its statistics cover 48 valid rows. "
          "The two differential targets each include 256 tests of the withheld Ti–Pt pair. "
          "See [the per-family scores](scores.json) for individual split sizes, decision errors and invalid counts.\n")
    print("## Frozen expressions\n")
    print("For each target replace x0, x1 and so on by the named raw columns divided by the respective "
          "training RMS values. The prediction is center + spread × expression. L targets are on the natural-log "
          "scale. Constants below are the saved decimal values. The [selection record](frozen.json) includes "
          "the baseline coefficients, Pareto sets and per-seed choices.")
    dataset = None
    for code, card in cards.items():
        if dataset != card["dataset"]:
            dataset = card["dataset"]
            print(f"\n### {dataset}\n")
            print("Columns in order, with divisors\n")
            print(", ".join(f"`{n}` / {d}" for n,d in zip(card["features"],card["divisor"],strict=True)))
        choice = card["real"]["winner"]
        print(f'\n**{code} · {card["target"]}** ({choice["nodes"]} nodes, seed {choice["seed"]})\n')
        print(f'    {card["center"]} + {card["spread"]} * ({choice["expr"]})')


if __name__ == "__main__":
    report(Path(sys.argv[1]))
