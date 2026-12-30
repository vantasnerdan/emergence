# Historical Archive (`v0.6.0-archive`)

All 60 proposals (`P254`–`P315`), 48 Lean 4.37.1 modules (`1,496` checked theorem declarations), 47 memory/synthesis documents, 41 SHA-256-locked v0.3.0 receipts, `discovery/`, and `paper/` from the full v0.1–v0.6 research campaign are preserved immutably at git tag **`v0.6.0-archive`** (commit `2e8ea4c`).

## How to Inspect or Replay Archived Work

```bash
git checkout v0.6.0-archive
.venv/bin/python scripts/verify_all.py --jobs 4
```

To inspect a single archived file without leaving `main`:

```bash
git show v0.6.0-archive:proposals/P305-v040-higgs-axis-selection/attempts/0003/derivation.md
```

## What Was Archived (and Why)

| Archived Scope | Proposals / Directories | Reason Archived from Active `main` |
|---|---|---|
| Early Stage 0–2 toy demos | `P254–P261` | Independent mechanism demos (Jackiw–Rebbi kink, supplied bulk speed, Callan–Harvey inflow); not imported by the active core. |
| Quarkless hadron, nuclear, atomic, and superseded gravity/cosmo layers | `P262–P285`, `P287–P304` | Superseded after `P309` declared $SU(3)_c$ color and quarks openly, and after `P312` replaced `P303`'s hand-made locks. |
| Retired magnetized-torus flavor/Higgs/strip stack | `P305`, `P306`, `P310` | `P305/0003` matches quark masses/CKM via normalizations and fitted angles rather than reducing SM inputs; ten UV completions failed on forbidden doublet links (`L8`), uncompleted $g=2$ vectors, 1-loop Higgs axis instability, and 6D torus anomalies. `P310` tests `P305` specifically. |
| Parked nucleon bound-state & superseded vacuum protection | `P307`, `P308` | `P307` direct nucleon closure parked in favor of clean handoff to standard QCD (`P286/0003`, `P309`). `P308` superseded by `P312`. |
| Full `P313` torus+strip matching script | `P313` (`verify_p313.py`) | Coupled at runtime to retired `P305`/`P306`/`P310`. Its self-contained QCD running and electroweak matching helpers live unchanged in `scripts/matching/` (`electroweak.py`, `running.py`), and its formal proofs remain active in `formal/Emergence/QcdMatching.lean`. |
| Legacy harnesses, drafts, and synthesis docs | `discovery/`, `memory/`, `paper/`, `scripts/frontier_*.py`, `scripts/v030_evidence.sha256`, `scripts/verify_marvin_sympy.py`, 43 Lean modules | Bound to archived v0.1–v0.5 proposals; fully preserved at `v0.6.0-archive`. |

## Active Core Retained on `main`

- **`P309`** (`DeclaredColorInput.lean`): declared $SU(3)_c$ color & quarks boundary marker.
- **`P286` (`attempts/0003`)** (`PureGaugeConfinement.lean`): pure-$SU(3)_c$ Wilson lattice confinement + 2-loop $\overline{\text{MS}}$/V-scheme charmonium splitting, retiring $g_{\mathrm{dual}} = 2.25$.
- **`P312`** (`DynamicalGravityWall.lean`): stabilized 5D dynamical gravity wall catalog (`1,174` walls) and $r > 4.7\times 10^{-20}$ inflation ceiling.
- **`P315`** (`UnifiedWallSphere.lean`): single 7D Dirac operator on warped 7D wall $\times S^2$, exact 6D/4D local + global anomaly factorization with zero photon–Green–Schwarz mixing, constrained 2-scalar stability, and unified 7D tree-level QCD+QED+weak matching.
- **`formal/Emergence/QcdMatching.lean` + `scripts/matching/{electroweak,running}.py`**: formal and numerical low-energy QCD/electroweak handoff layer.
