# P274 Attempt 0001: Fermion-to-Tetrad Hubbard–Stratonovich Measure & Induced Bimetric Kinetics

## 1. Objective & Closure of `P270` Open Frontier 3

`P270` constructed the reference-free polynomial 4-form bimetric interaction $V(\beta; E_+, E_-) = \sum_{n=0}^4 \beta_n W_n(E_+, E_-)$ while supplying the two Einstein–Hilbert kinetic terms $S_{\mathrm{EH}}[E_+] + S_{\mathrm{EH}}[E_-]$ externally, flagging three open questions: (i) inducing $S_{\mathrm{EH}}[E_\pm]$ from a microscopic fermion-to-tetrad measure $D\chi_\pm \to DE_\pm$ with a widened positive Sakharov weight $C_R \gg 1$, (ii) resolving `P270`'s signed 12D local-Lorentz Hessian (`-2.496 / 0 / +2.496`) onto the symmetric-tetrad branch without ghosts, and (iii) radiative stability of $\beta_n$.

---

## 2. Hubbard–Stratonovich Cofactor Measure & Induced $S_{\mathrm{EH}}[E_\pm]$

On the Stage-2 two-reservoir stereoma, reservoir $+$ carries $N_D^{(+)}$ Dirac species $\chi_+$ and reservoir $-$ carries decoupled mirror Dirac species $\chi_-$, with metric-free diffeomorphism-covariant bilinears $\hat E_{s,\mu}^a[\chi_s] = \frac{i}{2}(\bar\chi_s \gamma^a \overleftrightarrow{D}_\mu \chi_s)$. Introducing auxiliary tetrads $E_{s,\mu}^a$ and conjugate cofactors $T_s^\mu{}_a = \partial\det(E_s)/\partial E_{s,\mu}^a = \det(E_s)(E_s^{-1})_a^\mu$ (verified symbolically in 4D) converts $T_s^\mu{}_a \hat E_{s,\mu}^a[\chi_s]$ identically into the exact curved-spacetime Dirac kinetic action on $E_{s,\mu}^a$.

Integrating out the decoupled reservoir fermions in the Seeley–DeWitt heat-kernel expansion at UV cutoff $\Lambda_\pm$ induces BOTH Einstein–Hilbert kinetic terms with strictly positive Planck masses:
$$M_{s,\mathrm{ind}}^2 = \frac{\Lambda_s^2}{96\pi^2}\, C_R^{(s)}, \qquad C_R^{(s)} = N_0^{(s)}(1 - 6\xi) + 2 N_D^{(s)} - 4 N_1^{(s)} > 0.$$
- **Visible face $+$ (`P272` spectrum: $N_D^{(+)} = 9$, $N_0^{(+)} = 4$, $N_1^{(+)} = 2$):** $C_R^{(+)} = +10$ (conformal $\xi=1/6$) and $+14$ (minimal $\xi=0$), widening `P267`'s thin $C_R = +1$ margin by $10\times\text{--}14\times$.
- **Mirror face $-$ ($N_D^{(-)} = 6$, $N_0^{(-)} = N_1^{(-)} = 0$):** $C_R^{(-)} = +12 > 0$.
- **Cassini-safe mixing window (Lean 4 `two_reservoir_cassini_window`):** For $\Lambda_- / \Lambda_+ = 350$, $\chi = M_g^2 / M_f^2 = \frac{10}{12\cdot 350^2} = 6.80\times 10^{-6} < 8.625\times 10^{-6}$ (clearing `P266`'s rigorous analytic Cassini bound).

---

## 3. Algebraic Symmetric-Tetrad Selection (Resolving `P270`'s Signed Lorentz Hessian)

For any infinitesimal Lorentz generator $L \in \mathfrak{so}(1,3)$ parameterized by boosts $(b_1, b_2, b_3)$ and rotations $(r_1, r_2, r_3)$, exact first- and second-order invariance $L^T\eta + \eta L = 0$ and $(L^T)^2\eta + 2 L^T\eta L + \eta L^2 = 0$ (proved in Lean 4 `so13_first_order_invariance`, `so13_second_order_invariance`) proves that $g = E^T\eta E$ is strictly independent of all 6 antisymmetric relative Lorentz angles. Hence $S_{\mathrm{EH}}[E_+] + S_{\mathrm{EH}}[E_-]$ supplies **identically zero kinetic matrix** for those 6 modes — they are strictly non-dynamical auxiliary fields.

Expanding $V(\beta; I, c\,e^{\epsilon L})$ on the proportional background $E_- = c E_+$ yields $V_{\mathrm{lin}} = 0$ and exact quadratic form:
$$V_{\mathrm{quad}} = c\, c_1\, (b_1^2 + b_2^2 + b_3^2 - r_1^2 - r_2^2 - r_3^2), \qquad c_1 \equiv \beta_1 + 2 c \beta_2 + c^2 \beta_3,$$
with 6×6 Hessian $H_6 = 2 c c_1\,\mathrm{diag}(1,1,1,-1,-1,-1)$ and determinant $\det H_6 = -64 c^6 c_1^6 \neq 0$ whenever $c \neq 0, c_1 \neq 0$ (Lean 4 `symmetric_tetrad_saddle_nondegenerate`). Because these 6 variables carry zero kinetic term, the indefinite sign signature is purely algebraic (reflecting non-compact $\mathfrak{so}(1,3)$ boosts vs compact rotations) and selects a unique isolated symmetric-tetrad algebraic saddle $L = 0 \iff E_+^T\eta E_- = E_-^T\eta E_+$ without introducing any propagating ghost or tachyon.

---

## 4. Radiative Stability of $\beta_{1,2,3}$ & Exposing Double-Coupling BD-Ghost Control

- **Decoupled two-reservoir matter:** Loops of $\chi_+$ renormalize only $W_0 = \det(E_+)$ ($\delta\beta_0$) and loops of $\chi_-$ renormalize only $W_4 = \det(E_-)$ ($\delta\beta_4$), leaving **$\delta\beta_1 = \delta\beta_2 = \delta\beta_3 \equiv 0$ identically** to all matter-loop orders and preserving exact ADM lapse linearity ($\partial^2 \sqrt{-\det g}/\partial N^2 \equiv 0$).
- **Exposing double-metric mutation:** Coupling a single species to $g_{\mathrm{eff}} = a^2 g + b^2 f$ yields $-\det(g_{\mathrm{eff}}) = (a^2+b^2)(a^2 N^2 + b^2 M^2) - a^2 b^2 n_1^2$ (Lean 4 `double_coupled_adm_det`, `double_coupled_breaks_lapse_linearity`), breaking ADM lapse linearity ($\partial^2\sqrt{-\det g_{\mathrm{eff}}}/\partial N^2 = 0.4941 \neq 0$ at $a=b=N=M=1, n_1=0.3$) and reintroducing the Boulware–Deser ghost.

---

## 5. Scope & Verification

- **Scope:** Exact one-loop Seeley–DeWitt / Hubbard–Stratonovich saddle derivation; non-perturbative path-integral measure convergence and graviton-loop UV completion above $\Lambda_3$ remain open.
- **Oracles & Lean 4:** `proposals/P274-induced-tetrad-gravity/attempts/0001/verify_p274.py` and `formal/Emergence/InducedTetradGravity.lean` (strictly standard axioms `[propext, Classical.choice, Quot.sound]`).
