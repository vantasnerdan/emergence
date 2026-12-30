# Shared QCD & Electroweak Matching Helpers

Self-contained low-energy QCD running and tree-level electroweak matching modules used by the active verification suite:

- `electroweak.py`: first-order tree-level $G_\mu / M_Z / \alpha$ electroweak matching and four-fermion residual envelopes.
- `running.py`: 4-loop $\overline{\text{MS}}$ QCD $\alpha_s(\mu)$ running and 3-loop threshold matching ($\Lambda^{(3)}$).

Their algebraic identities are formalized in `formal/Emergence/QcdMatching.lean`. `scripts/verify_all.py` places this directory on `PYTHONPATH` during isolated oracle replay.
