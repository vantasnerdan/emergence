"""Validation phase. No generator, scorer or holdout reads."""
import os
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
import ast
import hashlib
import json
from pathlib import Path
import operator
import numpy as np

SEEDS = (113, 227, 349)
BUDGETS = (24, 168)


def eval_tree(equation, x):
    binary = {ast.Add: operator.add, ast.Sub: operator.sub,
              ast.Mult: operator.mul, ast.Div: operator.truediv}
    unary = {"sqrt": np.sqrt, "exp": np.exp, "log": np.log}

    def visit(t):
        if isinstance(t, ast.BinOp):
            return binary[type(t.op)](visit(t.left), visit(t.right))
        if isinstance(t, ast.UnaryOp) and isinstance(t.op, ast.USub):
            return -visit(t.operand)
        if isinstance(t, ast.Constant):
            return np.float64(t.value)
        if isinstance(t, ast.Name) and t.id.startswith("x"):
            return x[:,int(t.id[1:])]
        if isinstance(t, ast.Call) and len(t.args) == 1:
            return unary[t.func.id](visit(t.args[0]))
        raise ValueError(ast.dump(t))

    with np.errstate(all="ignore"):
        return np.broadcast_to(visit(ast.parse(equation, mode="eval").body), (len(x),))


def design(x, use_log):
    # Signed or zero columns stay linear. A zero in a new domain is a failure.
    z = x.copy()
    with np.errstate(all="ignore"):
        z[:,use_log] = np.log(z[:,use_log])
    return np.column_stack((np.ones(len(x)), z))


def rmse(a,b):
    with np.errstate(all="ignore"):
        return float(np.sqrt(np.mean((a-b)**2)))


def front(options):
    pareto = []
    for item in sorted(options, key=lambda d: (d["nodes"],d["rmse"],d["expr"])):
        if not pareto or item["rmse"] < pareto[-1]["rmse"]:
            pareto.append(item)
    return pareto


def sparse(pareto):
    return next(item for item in pareto if item["rmse"] <= 1.02*pareto[-1]["rmse"])


def choose(code):
    meta = json.loads(Path(f"dev/{code}.json").read_text())
    train = np.load(f"fit/{code}.npz")
    val = np.load(f"dev/{code}.npz")
    x, y = train["X"], train["y"]
    vx, vy = val["X"], val["y"]
    mask = np.all(x>0, axis=0)
    coeff = np.linalg.lstsq(design(x,mask), y, rcond=1e-10)[0]
    meta["linear"] = dict(mask=mask.tolist(), coeff=coeff.tolist())
    for arm in ("real","shuffle"):
        pool, winners = [], []
        for seed in SEEDS:
            candidates = []
            for budget in BUDGETS:
                batch = Path(f"fit/{code}-{budget}-{seed}.json")
                for size, expr in json.loads(batch.read_text())[arm]:
                    err = rmse(eval_tree(expr, vx), vy)
                    if np.isfinite(err):
                        candidates.append(dict(expr=expr, seed=seed, budget=budget, nodes=size, rmse=err))
            winners.append(sparse(front(candidates)))
            pool.extend(candidates)
        pareto = front(pool)
        meta[arm] = dict(winner=sparse(pareto), seeds=winners, pareto=pareto)
    return meta


def freeze():
    cards = {p.stem:choose(p.stem) for p in sorted(Path("dev").glob("*.json"))}
    assert {c["dataset"] for c in cards.values()} == {
        "p303_bulk","p303_pair","p303_difference","p304_arms","p304_spectrum","p305","p306_strip"}
    raw = (json.dumps(cards, allow_nan=False, indent=1)+"\n").encode()
    path = Path("frozen.json")
    with path.open("xb") as f:
        f.write(raw)
    print(len(cards), hashlib.sha256(raw).hexdigest())


if __name__ == "__main__":
    freeze()
