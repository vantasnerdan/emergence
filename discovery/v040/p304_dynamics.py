"""Blind integral PySINDy test on mixed, fixed kinetic coordinates."""
import os
os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from scipy.integrate import simpson, solve_ivp
import pysindy as ps

TIME = np.linspace(0.,40.,2001)
SEEDS = (113,227,349)


def generate(folder):
    A = np.load(folder/"dipole_operator.npy")
    assert np.max(abs(A-A.T)) < 1.e-10
    rng = np.random.default_rng(3042)
    # One background throughout. The independent sampling unit here is one
    # excitation. Neither the stiffness nor its eigenvalues go to fitting.
    def rhs(t,x):
        return np.r_[x[2:],-A@x[:2]]

    for key, starts in [("train",rng.normal(size=(16,4))),
                        ("val",rng.normal(size=(6,4))),
                        ("test",np.vstack([np.eye(4), rng.normal(size=(4,4))]))]:
        result = []
        for initial in starts:
            sol = solve_ivp(rhs,(0.,40.),initial,t_eval=TIME,method="DOP853",
                            atol=1.e-13, rtol=1.e-12)
            assert sol.success
            position, velocity = sol.y[:2], sol.y[2:]
            twice_E = np.sum(velocity**2+position*(A@position),axis=0)
            assert np.ptp(twice_E) < 1.e-9*twice_E[0]
            result.append(sol.y.T)
        np.save(folder/f"excitation_{key}.npy",result)


def windows(z):
    # Nonoverlapping integral equations on 0.2-wide windows. No RHS labels.
    intervals = np.arange(0,len(TIME)-1,10)[:,None]+np.arange(11)
    X = simpson(z[:,intervals,:],dx=TIME[1],axis=2)/.2
    y = np.diff(z[:,::10,:],axis=1)/.2
    return X,y


def fit(folder):
    train = windows(np.load(folder/"excitation_train.npy"))
    val = windows(np.load(folder/"excitation_val.npy"))
    u, du = (a.reshape(-1,4) for a in val)
    # Linear state dictionary in mixed coordinates. Fit four outputs separately.
    models = {}
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(train[0]))
        x = train[0][perm].reshape(-1,4)
        target = train[1][perm]
        for name, y in [("real",target),("shuffle",rng.permutation(target))]:
            flat = y.reshape(-1,4)
            candidates = []
            for t in (1.e-9,1.e-6,.001,.01,.05,.1,.5):
                A = np.stack([ps.STLSQ(threshold=t,alpha=1.e-9).fit(x,col).coef_[0]
                              for col in flat.T])
                nnz = int(np.count_nonzero(A))
                error = float(np.linalg.norm(u@A.T-du)/np.linalg.norm(du))
                candidates.append((nnz,error,t,A))
            # Sparsest within one part per million of best validation error.
            tol = min(r[1] for r in candidates)+1.e-6
            k,loss,threshold,A = min(c for c in candidates if c[1]<=tol)
            models[f"{name}{seed}"] = dict(A=A.tolist(),terms=k,threshold=threshold,
                                              validation_error=loss)
    # Signed-state analogues of a constant and log-linear comparison.
    X, y = [a.reshape(-1,4) for a in train]
    models["constant"] = dict(b=np.mean(y,axis=0).tolist())
    beta = np.linalg.lstsq(np.column_stack([np.ones(len(X)),np.arcsinh(X)]),y,rcond=None)[0]
    models["asinh_linear"] = dict(A=beta[1:].T.tolist(),b=beta[0].tolist())
    path = folder/"frozen_dipole.json"
    with path.open("x") as f:
        f.write(json.dumps(models, indent=2, allow_nan=False))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate(folder, digest):
    # Only the evaluator gets the reference pencil and held-out excitations.
    raw = (folder/"frozen_dipole.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == digest
    models = json.loads(raw)
    scale = np.max(abs(np.load(folder/"excitation_train.npy")), axis=(0,1))
    test = np.load(folder/"excitation_test.npy")
    truth, V = np.linalg.eigh(np.load(folder/"dipole_operator.npy"))
    freq = np.sqrt(truth)
    out = {}
    for name, model in models.items():
        A = np.array(model.get("A",np.zeros((4,4))))
        b = np.array(model.get("b",np.zeros(4)))
        def rhs(t,x):
            return A@(np.arcsinh(x) if name=="asinh_linear" else x)+b
        estimate = np.stack([solve_ivp(rhs,(0.,40.),row[0],t_eval=TIME,
                                      method="DOP853",rtol=1.e-10,atol=1.e-12).y.T
                             for row in test])
        error = np.linalg.norm(test-estimate,axis=(1,2))/np.linalg.norm(test,axis=(1,2))
        # Compare unwrapped phases and mean phase advance of both modes.
        def phases(z):
            w = (z[:,:,:2]@V)*freq-1j*z[:,:,2:]@V
            return np.unwrap(np.angle(w),axis=1)
        phase = phases(estimate)-phases(test)
        drift = phase[:,-1]-phase[:,0]
        out[name] = dict(model=model,median_relative_l2=float(np.median(error)),
                         worst_relative_l2=float(max(error)),
                         worst_absolute_scaled=float(np.max(abs(test-estimate)/scale)),
                         sign_mismatches=int(np.sum(np.sign(test)!=np.sign(estimate))),
                         max_phase_error_rad=float(np.max(abs(phase))),
                         max_relative_frequency_error=float(np.max(abs(drift/(40*freq)))))
    return dict(version=ps.__version__,seeds=SEEDS,n_train=16,n_val=6,n_test=len(test),
                frozen_sha256=digest,training_max=scale.tolist(),n_signs=int(test.size),
                reference_frequency=freq.tolist(),models=out)


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    assert not (folder/"frozen_dipole.json").exists(), "Use a fresh output directory"
    generate(folder)
    frozen = fit(folder)
    print(json.dumps(evaluate(folder,frozen),indent=2,allow_nan=False))
