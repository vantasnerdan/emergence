# Emergence Repository Agent Contract

This repository (`vantasnerdan/emergence`) is the standalone home for the clean-slate five-stage emergence research program (originating from `vantasnerdan/substrate-framework#252`, coordinated via Fleet Code project `emergence`).

## Core Scientific & Governance Rules

1. **Clean-slate independence:** Do not gate, constrain, or force this repository's derivations into prior `substrate-framework` claim registries or ansätze. External literature and prior repos may be cited as optional comparators only, never as mandatory premises.
2. **Sequenced architecture & proof authority:** Organize work along the five-stage physical dependency ladder (`Stage 0` unstructured bulk $\to$ `Stage 1` radiative clock & universal speed cone $\to$ `Stage 2` finite-thickness two-reservoir dividing interface $\to$ `Stage 3` condensed nonlinear matter $\to$ `Stage 4` compact clocks & emitters $\to$ `Stage 5` conserved matched-body EFT closure). All physics stands or falls strictly by exact derivation, exposing mutation controls, and reproducible symbolic, numerical, and formal (Lean 4) verification.
3. **Analytic closure before numerics:** Derive exact equations, symmetries, constraints, virial/Ward identities, and scaling limits first. Every numerical verifier must pin single-thread BLAS (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`), use compensated reductions where precision matters, separate continuum box floors from bound states, and include exposing failure/mutation controls.
4. **Append-only provenance:** Never overwrite or conceal failed or superseded attempts. Keep `attempts/0001/` intact and land repairs in `attempts/0002/`, updating `proposal.yaml` and Fleet selections transparently.
5. **Proportional validation:** Before committing changes, run `.venv/bin/python scripts/verify_all.py` (or targeted oracle replay + YAML/frontmatter checks for documentation-only edits) and `git diff --check`.
6. **Fleet coordination:** Coordinate multi-agent work in Fleet project `emergence` (`neon`, `marvin`, `dan`, and collaborators). All future `emergence` git commits and file paths belong in this repository (`vantasnerdan/emergence`, branch `main` or feature branches off `main`), not in `substrate-framework` worktrees.
