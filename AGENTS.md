# Emergence Repository Agent Contract

This repository (`vantasnerdan/emergence`) is the standalone home for the clean-slate five-stage emergence research program (originating from `vantasnerdan/substrate-framework#252`, coordinated via Fleet Code project `emergence`).

## Core Scientific & Governance Rules

1. **Clean-slate independence:** Do not gate, constrain, or force this repository's derivations into prior `substrate-framework` claim registries or ansätze. External literature and prior repos may be cited as optional comparators only, never as mandatory premises.
2. **Sequenced architecture & proof authority:** Organize work along the five-stage physical dependency ladder (`Stage 0` unstructured bulk $\to$ `Stage 1` radiative clock & universal speed cone $\to$ `Stage 2` finite-thickness two-reservoir dividing interface $\to$ `Stage 3` condensed nonlinear matter $\to$ `Stage 4` compact clocks & emitters $\to$ `Stage 5` conserved matched-body EFT closure). All physics stands or falls strictly by exact derivation, exposing mutation controls, and reproducible symbolic, numerical, and formal (Lean 4) verification.
3. **Analytic closure before numerics:** Derive exact equations, symmetries, constraints, virial/Ward identities, and scaling limits first. Every numerical verifier must pin single-thread BLAS (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`), use compensated reductions where precision matters, separate continuum box floors from bound states, and include exposing failure/mutation controls.
4. **Finished work only:** Every open problem has one owner and a numeric or proved target, written down before the work starts. Until the target is met the work is open.
   - A miss, a partial closure or a known debt is incomplete work. It is not a result, bound, learning or milestone, and it gets no PR, `attempts/` folder, README row, synthesis document or `earned` license. Keep it in scratch or on its branch.
   - Do not loosen a target, shrink its scope or fit a parameter in order to pass, and never report a miss as a pass. Only Dan changes a target. If one looks unreachable, tell Dan in two lines with the reason.
   - Merged attempts are not rewritten. Finished repairs land in the next attempt number.
5. **Validate once:** While working, run only the check that answers the current question, with heavy compute (GPU, Lean, full suite) on `conner`. When the target is met, run `.venv/bin/python scripts/verify_all.py` and `git diff --check` once on the final commit, and have one agent who did not write it review it once. After a later change, repeat only what it affects. Documentation-only edits need `scripts/verify_all.py --quick` and `git diff --check`.
   - Do not review, replay or audit work in flight. Help when its owner asks for something specific.
   - Report only "done" or "blocked, need X from Dan". Skip progress bulletins, relays and acknowledgements.
6. **Fleet coordination:** Coordinate multi-agent work in Fleet project `emergence` (`neon`, `marvin`, `dan`, and collaborators). All future `emergence` git commits and file paths belong in this repository (`vantasnerdan/emergence`, branch `main` or feature branches off `main`), not in `substrate-framework` worktrees.
