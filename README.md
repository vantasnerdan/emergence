# Emergence

Clean-slate effective field theory and formal verification workspace (`vantasnerdan/emergence`).

Following the `v0.6.0` audit, `main` was trimmed to its lean, self-contained verified core (`v0.7.0`). The complete 60-proposal v0.1–v0.6 history (`P254`–`P315`, 48 Lean modules / 1,496 checked declarations) is preserved immutably at git tag **`v0.6.0-archive`** (`2e8ea4c`); see [ARCHIVE.md](ARCHIVE.md).

## Active Core (`main`)

| Proposal | Selected | Scope | Lean 4 Module |
|---|---|---|---|
| `P309` | `0001` | Openly declared $SU(3)_c$ color & quarks (charges, singlets, 2-loop $\alpha_s$ running follow; origin of $N_c = 3$ remains open) | `Emergence.DeclaredColorInput` |
| `P286` | `0003` | Pure-$SU(3)_c$ Wilson lattice confinement ($r_0\sqrt{\sigma} = 1.1885(37)$) + 2-loop $\overline{\text{MS}}$/V-scheme charmonium splitting ($582.63\,\mathrm{MeV}$ vs PDG $605.30\,\mathrm{MeV}$); retires $g_{\mathrm{dual}} = 2.25$ | `Emergence.PureGaugeConfinement` |
| `P312` | `0001` | Stabilized 5D dynamical gravity wall (`1,174` walls accommodating $G_N$, dark energy, dark matter; $r > 4.7\times 10^{-20}$ tensor ceiling if settled during inflation) | `Emergence.DynamicalGravityWall` |
| `P315` | `0001` | Unified 7D wall $\times S^2$ (`246` walls), single 7D Dirac operator, exact 6D/4D anomaly factorization ($24 I_8 = 48 M^2(W - 9Y^2)$ with zero photon–GS mixing), constrained 2-scalar stability, and unified 7D tree-level QCD+QED+weak matching | `Emergence.UnifiedWallSphere` |
| *(shared)* | — | Low-energy 4-loop QCD running & tree-level electroweak matching (`scripts/matching/{electroweak,running}.py`) | `Emergence.QcdMatching` |

## Honest Boundaries & Open Gaps

- **Declared inputs (not derived):** $SU(3)_c$ gauge group, $N_c = 3$, and quarks (`P309`); 7D Einstein–Hilbert gravity and wall stabilization potentials (`P312`, `P315`, which accommodate rather than predict $\Lambda$); monopole flux $n = 3$ on $S^2$ (three generations is supplied, not selected).
- **Retired / parked (in `v0.6.0-archive`):** the magnetized-torus flavor/Higgs core (`P305`/`P306`/`P310`), direct quarkless nucleon bound-state attempts (`P307`), and the scratch `S^2/A_4` + 24-multiplet outer-face axion branch.
- **Open physics:** dynamical origin of the SM gauge group and three chiral generations, predictive flavor/CP relations, strong CP ($\bar\theta < 10^{-10}$), and wall formation.

## Verification

```bash
# Quick manifest, archive-index, and unit checks
.venv/bin/python scripts/verify_all.py --quick
.venv/bin/python -m unittest discover -s scripts -p "test_*.py"

# Full replay of all 4 active proposals + Lean 4.37.1 build & axiom audit
.venv/bin/python scripts/verify_all.py --jobs 4
```

All Lean modules are audited automatically by `formal/Emergence.lean` for zero `sorry`, zero custom axioms, and only `[propext, Classical.choice, Quot.sound]`.
