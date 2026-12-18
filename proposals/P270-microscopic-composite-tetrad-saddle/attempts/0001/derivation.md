# P270 Attempt 0001: Reference-Free Composite Tetrad Saddle, Torsion Decoupling, and Non-Perturbative Remainder

**Frontier Addressed:** Open Microscopic UV Frontier 1 (`microscopic-origin`, `P262`/`P265`) in `emergence/README.md` (perturbative reference-free saddle closed; non-perturbative measure Jacobian and above-$\Lambda_3$ UV completion isolated honestly).
**Verification Oracle:** `proposals/P270-microscopic-composite-tetrad-saddle/attempts/0001/verify_p270.py` (exact results in `results.json`).

## 1. Reference-Free Polynomial 4-Form Composite Tetrad Construction

In metric variables $(g, f)$, Hassan-Rosen bimetric theory (`P265`) requires a matrix square root $\sqrt{g^{-1}f}$, raising the question of how such a structure could emerge from a reference-free microscopic fermion substrate $\chi_\pm$ without importing a fixed background metric $\eta_{\mu\nu}$.

In Akama-Diakonov-Wetterich composite tetrad variables $E_\pm{}^a_\mu = \frac{i}{2}(\bar\chi_\pm \gamma^a \overleftrightarrow{\partial}_\mu \chi_\pm)$ associated with the two reservoirs of `P262`'s finite-thickness `stereoma` wall, the metric square root disappears completely: the unique diffeomorphism-invariant and local-Lorentz-covariant potential coupling $E_+$ and $E_-$ with zero background metric $\eta_{\mu\nu}$ is the degree-4 polynomial 4-form (Hinterbichler-Rosen):

$$S_{\mathrm{int}}[E_+, E_-] = -\int \sum_{n=0}^{4} \beta_n \, W_n(E_+, E_-), \qquad W_n(E_+, E_-) \equiv \frac{1}{n!(4-n)!} \epsilon_{abcd}\epsilon^{\mu\nu\rho\sigma} E_+^a{}_\mu \cdots E_-^d{}_\sigma.$$

Direct Levi-Civita contraction on generic random $4 \times 4$ tetrads certifies the exact algebraic identity $W_n(E_+, E_-) \equiv \det(E_+) e_n(E_+^{-1} E_-)$ to `1.42e-14`. Combining this polynomial 4-form with 1-loop Sakharov induction from each anomaly-free 5-Weyl reservoir (`P261` $C_R = +3 > 0$, `P267` pre-IR $C_R = +1 > 0$) yields strictly positive induced kinetic weights $M_+^2, M_-^2 > 0$.

## 2. Exact 20D Symmetric and 12D Antisymmetric Perturbative Saddle Audit

Expanding $E_\pm = c_\pm (I + \frac{1}{2}\eta h_\pm + \eta a_\pm)$ around a proportional flat saddle ($c_+ = 1.0, c_- = 1.2$, tadpole-solved $\beta_0, \beta_4$) over the full 20D symmetric space $(h_+, h_-)$ and 12D antisymmetric local-Lorentz space $(a_+, a_-)$ verifies:

* **Flat-Saddle Stationarity and Decoupling:** Maximum linear tadpole `1.388e-11`, maximum symmetric-antisymmetric cross-Hessian `8.882e-10`, and exact match of the 20D mass block to Fierz-Pauli (`m^2_eff = 0.312000`, `max err = 3.553e-9`).
* **Exact 4-Fold Diagonal Diffeomorphism Quotient (`P262` Target):** With Sakharov kinetic weights $a = 1.0, b = 1.5$, the $20 \times 20$ kinetic-plus-mass operator has exact null kernel dimension `4`, with all four diagonal diffeomorphism vectors $(k_\mu \xi_\nu + k_\nu \xi_\mu)$ annihilated to `5.118e-9`.
* **Exact Exchange Ratios:** Quotienting the 4 null modes yields diagonal massless Einstein exchange `r_u = -0.50000000` (exact `-1/2`, reproducing `1.0000` GR light deflection) and relative massive Fierz-Pauli exchange `r_u = -0.33333334` (exact `-1/3`, zero Boulware-Deser ghost).
* **Deser-van Nieuwenhuizen 12D Local-Lorentz / Torsion Audit:** The $12 \times 12$ antisymmetric Hessian splits cleanly into `6` exact diagonal local-Lorentz zero modes (`|eval| < 1e-8`) plus `6` purely algebraic massive relative torsion modes (`min |eval| = 2.4960`). Because the antisymmetric modes carry no kinetic terms in $S_{\mathrm{EH}}[E_+] + S_{\mathrm{EH}}[E_-]$ and have strictly non-degenerate algebraic masses, they integrate out cleanly with zero propagating torsion ghost and enforce the symmetric-tetrad condition $E_+^{-1} E_- = (E_+^{-1} E_-)^T$ dynamically.

## 3. Exposing Mutation Controls

* **Mutation M1 (Weinberg-Witten Fixed-Reference Failure):** Adding a tiny fixed-$\eta_{\mu\nu}$ mass term ($\epsilon = 10^{-3}$) lifts all 4 diagonal diffeomorphism null modes (`n_null = 0`, `min |eval| = 1.22e-6`, with the longitudinal $h_{33}$ mode lifted at $O(\epsilon^2/k^2)$ by FP tuning) and snaps the IR exchange ratio discontinuously from `-1/2` to `-0.333334` (vDVZ collapse back into `P262`'s positive-matrix obstruction).
* **Mutation M2 (Boulware-Deser Detuning):** Symbolic $4 \times 4$ diagonal-block inversion certifies the exact Boulware-Deser scalar pole mass $m_{\mathrm{BD}}^2(c_t = 1 - \delta c) = m_{\mathrm{FP}}^2 \frac{3 - 4\delta c}{2\delta c}$ (while $c_t > 1$ produces a tachyonic pole $m_{\mathrm{BD}}^2 < 0$). At $c_t = 0.75$ ($\delta c = 0.25$), the spin-2 pole at $m_{\mathrm{rel}}^2$ has healthy positive residue `R_2 = +2.2222`, while the activated scalar pole at $m_{\mathrm{BD}}^2 = 2.0800$ has negative ghost residue `R_BD = -0.5556 < 0`.
* **Mutation M3 (Curved-Saddle Detuning):** Perturbing $\beta_0 \to \beta_0 + 0.1$ creates a nonzero linear tadpole (`0.05000`), forcing a curved (AdS/dS) background saddle.

## 4. Exact Non-Perturbative Remainder (Honest Scope Boundary)

While this construction removes the metric square root, closes the exact 20D+12D reference-free perturbative saddle, and certifies torsion decoupling, it does **not** constitute a completed non-perturbative proof of `microscopic-origin`. Two sharp non-perturbative obligations remain open:

1. **Composite Path-Integral Measure Jacobian ($D\chi_\pm \to DE_\pm$):** Treating the fermion bilinear $E_\pm{}^a_\mu$ as an elementary collective tetrad requires saddle-point dominance in the Hubbard-Stratonovich / Wetterich change of variables, where Jacobian fluctuations scale as $O(1/N_W)$ (requiring large-$N_W$ flavor control rather than $N_W = 5$, or a non-perturbative lattice demonstration).
2. **Radiative Protection Above $\Lambda_3$:** Using the exact BD pole formula at `P267`'s matched-IR scale ratio $m_{\mathrm{FP}} / \Lambda_{\mathrm{IR}} = 3.0$, keeping $m_{\mathrm{BD}} \ge 10\,\Lambda_{\mathrm{IR}}$ requires loop detuning $|\delta c_{\mathrm{loop}}| \le 0.1144$. Single-metric matter loops preserve the HR determinant at 1 loop, and graviton-loop detuning $\delta c \sim (m_{\mathrm{FP}}/M_{\mathrm{Pl}})^2 \approx 2.25 \times 10^{-12}$ leaves $m_{\mathrm{BD}}/\Lambda_{\mathrm{IR}} \approx 2.45 \times 10^6 \gg 1$ safely inside the EFT; however, non-perturbative UV protection of the $\beta_n$ polynomial structure above $\Lambda_3$ remains genuinely open.
