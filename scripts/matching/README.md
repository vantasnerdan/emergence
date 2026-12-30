# Shared QCD / Electroweak Matching Helpers

Self-contained low-energy QCD running and tree-level electroweak matching modules extracted unchanged from `v0.6.0-archive:proposals/P313-qcd-matching/attempts/0001/`:

- `electroweak.py`: tree-level $G_\mu / M_Z / \alpha$ electroweak matching and four-fermion residual envelopes.
- `running.py`: 4-loop $\overline{\text{MS}}$ QCD $\alpha_s(\mu)$ running and threshold matching ($\Lambda^{(3)}$).

Their algebraic identities are formalized in `formal/Emergence/QcdMatching.lean`. `scripts/verify_all.py` places this directory on `PYTHONPATH` so `P315` replays with its merged attempt untouched.
