# P258 Attempt 0001 — Clean-Slate `[P2]` Boson–Fermion Common Cone Derivation

- **Issue:** `vantasnerdan/substrate-framework#252` (Round-2 `[P2] boson-fermion-common-cone`)
- **Scope:** Clean-slate exploratory discovery (ungated by prior repository claims per Dan's steering `entry_93`; `claims_proposed: []`, no registry/release changes).
- **Verification script & receipts:**
  - Script: `proposals/P258-boson-fermion-common-cone/attempts/0001/verify_p258.py`
  - Command: `PYTHONPATH=src /home/dan/substrate-framework/.venv/bin/python proposals/P258-boson-fermion-common-cone/attempts/0001/verify_p258.py`
  - Exit status: `0`, elapsed `26.2923 s`, output in `verify_p258_stdout.txt` and `results.json`.

---

## 1. Route A — Uncoupled Pre-Lorentzian Baseline (`REFUTED_GENERIC_SPEED_MISMATCH`)

- Coupling a non-relativistic fermion ($\omega_F = k^2/(2m_f)$) to a linear acoustic boson ($\omega_B = c_s k$) gives $v_{g,B}/v_{g,F} = c_s m_f / k \to \infty$ as $k \to 0$ — no common cone at any IR scale.
- Even when both sectors have linear dispersion independently ($v_F$ and $c_s$), $c_s - v_F \neq 0$ generically (example split `-3/5`) unless fine-tuned or linked dynamically.

---

## 2. Route B — Single `(4+1)`D Band-Inversion Fermionic Substrate + Composite Wall-Bending Goldstone Boson (`ESTABLISHED_IR_COMMON_CONE_CONDITIONAL_ON_COMPOSITENESS_AND_UV_IR_SEPARATION`)

Starting from Euclidean $\mathbb{R}^4 = \mathbb{R}^3_{\mathbf{x}} \times \mathbb{R}_y$ and Newtonian time $t$ (no supplied Minkowski metric), consider a single `(4+1)`D fermionic band-inversion substrate with emergent isotropic Fermi speed $v_F$, UV Wilson curvature $b$, and a Hubbard–Stratonovich kink condensate $M(y) = m_0 \tanh(y/w)$ having **zero bare independent boson kinetic term**:
$$\mathcal{L} = \bar\Psi\big(i\partial_t - H_5[M]\big)\Psi - \frac{1}{2g}M^2, \qquad H_5[M] = v_F\big(\mathbf{k}\cdot\boldsymbol{\alpha} - i\partial_y \alpha_5\big) + \big(M(y) + b(\mathbf{k}^2 - \partial_y^2)\big)\beta.$$

1. **Trapped `(3+1)`D Chiral Weyl Zero Mode ($c_F = v_F$):**
   - At $b=0$, $(v_F\partial_y + M)f_+ = 0$ yields normalizable $f_+(y) = \operatorname{sech}^\alpha(y/w) \in L^2(\mathbb{R}_y)$ ($\alpha = m_0 w / v_F > 0$, exact residual `0`), while mirror $f_-(y) = \cosh^\alpha(y/w) \to \infty$ is non-normalizable.
   - Crossed $3\times 3$ FD ladder ($N \in \{200,400,800\}$, $L \in \{10,15,20\}$ at $v_F=1.7, w=1.0, m_0=3.4 \implies \alpha=2$) verifies exact $O(h^2)$ convergence (`1.95 < p < 2.05`) of the chiral zero mode toward `0`, mirror ground state and chiral first excited state toward the exact SUSY gap $\frac{3}{4}m_0^2 = 8.67$, and SUSY isospectrality `diff = 1.34e-3` at $L=15, N=800$.
   - The trapped `(3+1)`D Weyl fermion propagates at exact speed $c_F = v_F$.
2. **Composite Wall-Bending Goldstone Boson ($c_B = v_F$ at $b = 0$):**
   - Fluctuations $\delta M(t,\mathbf{x},y) = -M_0'(y)\,\varphi(t,\mathbf{x})$ have finite positive wall tension $\int (M_0')^2 dy = \frac{4 m_0^2}{3 w}$.
   - Direct SymPy differentiation of the 5D Euclidean one-loop fermion polarization bubble $\Pi_E(p_0, p_x)$ proves `o5_swap_residual = 0` and exact ratio $c_B^2 / v_F^2 = Z_x / (v_F^2 Z_t) = 1$ at $b = 0$ with zero fine-tuning!
3. **Exposing Mutations (Exact Breakdown Mechanisms):**
   - **B-mut1 (Bare independent boson kinetic speed $c_0 = 1.1 \neq v_F = 1.7$ at $Z_M = 0.5$):** Immediately splits boson and fermion speeds by `c_B - v_F = -0.2682`. **Compositeness (no independent bare boson kinetic term) is load-bearing.**
   - **B-mut2 (UV Wilson band curvature $b > 0$ in 2D numerical quadrature of the exact SymPy bubble at $\Lambda=5, m=1, v_F=1.7$):**
     - $b = 0.00$: $c_B = 1.700000000000$ (`rel_split = 0.0`)
     - $b = 0.05$: $c_B = 1.74144$ (`+2.44%`)
     - $b = 0.10$: $c_B = 1.79646$ (`+5.67%`)
     - $b = 0.20$: $c_B = 1.93736$ (`+13.96%`)
     - **Key physical lesson:** UV-sensitive loop integrals re-inject $O(b\,\Lambda / v_F)$ speed splitting into composite bosons unless the UV band curvature is tiny at the cutoff scale ($b \Lambda \ll v_F$) or an IR RG fixed point drives $c_B / c_F \to 1$.

---

## 3. Route C — One-Loop Yukawa RG Velocity-Ratio Attractor (`ESTABLISHED_PERTURBATIVE_ATTRACTOR_LOG_SLOW_IN_4D_POWER_LAW_AT_INTERACTING_FP`)

For unequal UV speeds $r_0 = c_B(\Lambda)/c_F(\Lambda) = 1.5$ coupled via Yukawa $\alpha = g^2/(16\pi^2)$:
- Exact linearized 1-loop flow $dr/dl = -\kappa_r \alpha(l)(r-1)$ ($\kappa_r = 4/3$, $b_0 = 5$, $\alpha_0 = 0.05$) verified symbolically (`residuals = [0, 0]`) and by RK45 (`err = 2.37e-13`).
- Over $l = 40$ RG e-folds ($\sim \ln(M_{\mathrm{Pl}}/\mathrm{TeV})$):
  - **Marginally irrelevant `(3+1)`D Yukawa ($\alpha(l) = \alpha_0/(1 + b_0\alpha_0 l)$):** Power-of-log slowdown leaves residual mismatch `r(40) - 1 = +0.2638` (too slow by itself to explain $< 10^{-15}$ Lorentz bounds from $O(1)$ UV mismatch!).
  - **Interacting IR fixed point ($\alpha_* = 0.05$):** Exponential-in-$l$ (power-law in $\mu/\Lambda$) convergence shrinks the mismatch to `+0.0347`.
  - **Mutation C-mut ($g = 0$ decoupled):** Mismatch stays frozen at `+0.5000` forever.

---

## 4. Clean-Slate Synthesis for `#252`
A single `(4+1)`D fermionic substrate with a composite dividing wall **does** derive a shared `(3+1)`D IR Lorentzian cone ($c_B = c_F = v_F$) for both a trapped chiral Weyl fermion and a wall-bending boson without supplying a Minkowski metric — **provided** (i) the boson is genuinely composite (no independent bare speed) and (ii) UV band curvature satisfies $b\Lambda \ll v_F$ (or an interacting fixed point drives $c_B/c_F \to 1$, since marginal 4D Yukawa running alone is only logarithmically slow).
