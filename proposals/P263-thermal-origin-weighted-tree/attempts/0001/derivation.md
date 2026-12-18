# P263 Attempt 0001 — Clean-Slate `[R3-P3]` Dynamical/Thermal Origin of `P260`'s Weighted Tree Complex

- **Issue:** `vantasnerdan/substrate-framework#252` (Round-3 `[R3-P3] thermal-origin-weighted-tree`)
- **Scope:** Clean-slate exploratory discovery (ungated by prior repo claims per Fleet `entry_93`; disclosed discovery seeds: Marvin's `entry_197` and `entry_229`; `claims_proposed: []`, no registry/release changes).
- **Verification script & receipts:**
  - Script: `proposals/P263-thermal-origin-weighted-tree/attempts/0001/verify_p263.py`
  - Command: `PYTHONPATH=src /home/dan/substrate-framework/.venv/bin/python proposals/P263-thermal-origin-weighted-tree/attempts/0001/verify_p263.py`
  - Exit status: `0`, elapsed `0.2512 s`, output in `verify_p263_stdout.txt` and `results.json`.

---

## 1. Route A — Reversible Word-Tree Markov Process (`ESTABLISHED_DYNAMIC_REVERSIBLE_MARKOV_ORIGIN_OF_P260_WEIGHTS_CLASSICAL_DISSIPATIVE_ONLY`)

On the rooted $p$-ary tree of words $T_p^+$, assign downward erasure ($w \cdot a \to w$) rate $\gamma$ and each of the $p$ upward append moves ($w \to w \cdot a$, energy cost $\log p$) rate $\gamma p^{-\beta}$:
- **Exact detailed balance (`residual = 0`):** $\mu(\mathrm{child})/\mu(\mathrm{parent}) = p^{-\beta} \implies \mu_v = p^{-\beta n(v)}$.
- **Exact Dirichlet form (`markov_vs_p260_err <= 4.4e-16` on full 31-vertex / 30-edge depth-4 binary tree):** Every edge contributes $\frac{1}{2}[\mu(\mathrm{parent})\gamma p^{-\beta} + \mu(\mathrm{child})\gamma]|df(e)|^2 = \gamma \mu_{\mathrm{child}} |df(e)|^2$, dynamically deriving **both** `P260`'s edge conductance $c_e = \mu_{\mathrm{child}}$ and its exact conjugated incidence Laplacian $-D_\mu^{1/2} Q D_\mu^{-1/2} = \gamma B^\dagger B$!
- **Exact reflected birth–death trichotomy (drift ratio $p^{1-\beta}$):**
  - $\beta > 1$ (cold / positive recurrent): Unique normalizable Gibbs equilibrium $\pi(v) = (1 - p^{1-\beta}) p^{-\beta n}$ with root mass $1 - p^{1-\beta}$ (= `P260`'s root zero-mode residue!) and positive spectral gap $\gamma(1 - p^{(1-\beta)/2})^2$.
  - $\beta = 1$ (critical / null recurrent): Infinite invariant measure, spectral gap closes (`0`).
  - $\beta < 1$ (hot / transient drifting): No normalizable stationary state, while the positive spectral lower edge reopens as $\gamma(p^{(1-\beta)/2} - 1)^2$ (`entry_197`).
- **Mutation A-mut:** Breaking detailed balance with depth-asymmetric erasure immediately destroys symmetry of $\operatorname{diag}(\mu) Q$ (`asym = 0.25`).
- **Honest scope:** $Q = -\gamma d^\dagger d$ is a classical real **dissipative** Markov generator, not unitary 4D Lorentzian wave propagation or an Einstein spin-2 action.

---

## 2. Route B — Quantum Toeplitz–Cuntz Algebra $\mathcal{T}_p \to \mathcal{O}_p$ KMS Transition (`ESTABLISHED_TOEPLITZ_CUNTZ_KMS_ORIGIN_OF_WEIGHTS_AND_BETA1_TRANSITION_INTERNAL_ONLY`)

On the quantum word Fock space $\mathcal{F}_p = \bigoplus_{n\ge 0}(\mathbb{C}^p)^{\otimes n}$ with $H_{\mathrm{word}}|w\rangle = (|w|\log p)|w\rangle$, creation isometries $S_a$ ($S_a^* S_b = \delta_{ab} I$, $\sum_a S_a S_a^* = I - P_0$, verified explicitly on the 31-state truncated Fock basis), and canonical gauge time flow $\sigma_t(S_a) = p^{it} S_a$:
- **Exact partition function vs local Bost–Connes (`entry_197`):** $Z_{\mathrm{word}}(\beta) = \sum_{n\ge 0} p^n p^{-\beta n} = (1 - p^{1-\beta})^{-1} = \zeta_p(\beta - 1)$, **explicitly distinct** from commutative single-prime Bost–Connes $\zeta_p(\beta) = (1 - p^{-\beta})^{-1}$ (Mutation B-mut: commutative single-prime Fock has $Z(1) = 2 < \infty$, no transition at $\beta=1$; the non-commutative $p^n$ word degeneracy is what places $\beta_c = 1$!).
- **Exact KMS vacuum-projection transition:** `kms_residual = 0`, `cuntz_resolution_residual = 0`, $\omega_\beta(S_a S_a^*) = p^{-\beta}$, and $\omega_\beta(P_0) = 1 - p^{1-\beta}$ for $\beta > 1$ (Type I Fock Gibbs state, exact match to `P260`'s root residue). As $\beta \to 1^+$, $\omega_\beta(P_0) \to 0$ and $\sum_a \omega_\beta(S_a S_a^*) \to 1$, so the $\mathrm{KMS}_1$ state factors uniquely through the simple Cuntz algebra $\mathcal{O}_p = \mathcal{T}_p / \langle P_0 \rangle$!
- **Exact non-transferring 4D boundary:** Neither Route A nor Route B supplies (1) a 4D Minkowski metric or light cone, (2) 4D Weyl spinor representations or the vertex/edge chirality assignment, or (3) 4D diffeomorphism-invariant Einstein kinetic terms / $X - Y/2$ spin-2 numerators. Those remain externally supplied inputs.
