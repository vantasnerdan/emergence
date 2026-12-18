# P259 Attempt 0001 — Clean-Slate `[P3]` Dynamical Smooth Wall: Chiral Fermion + 4D Gauge + Callan–Harvey Anomaly Inflow

- **Issue:** `vantasnerdan/substrate-framework#252` (Round-2 `[P3] smooth-wall-gauge-inflow`)
- **Scope:** Clean-slate exploratory discovery (ungated by prior repository claims per Dan's steering `entry_93`; `claims_proposed: []`, no registry/release changes).
- **Verification script & receipts:**
  - Script: `proposals/P259-smooth-wall-gauge-inflow/attempts/0001/verify_p259.py`
  - Command: `PYTHONPATH=src /home/dan/substrate-framework/.venv/bin/python proposals/P259-smooth-wall-gauge-inflow/attempts/0001/verify_p259.py`
  - Exit status: `0`, elapsed `1.4565 s`, output in `verify_p259_stdout.txt` and `results.json`.

---

## 1. Route A — Dynamical Smooth $\phi^4$ Kink & Flat-Bulk Gauge Delocalization (`REFUTED_FLAT_GAUGE_DELOCALIZATION`)

1. **Exact dynamical smooth wall:** $\phi_0(y) = v\tanh(y/w)$ with $w = \sqrt{2/(\lambda v^2)}$ solves $-\phi_0'' + \lambda\phi_0(\phi_0^2 - v^2) = 0$ (`residual = 0`), saturates the Bogomolny bound (`residual = 0`) with tension $\sigma_{\mathrm{kink}} = \frac{4 v^2}{3 w}$, and has tachyon-free stability operator $-\partial_y^2 + (4 - 6\operatorname{sech}^2(y/w))/w^2$ (exact translational zero mode $\eta_0 = \operatorname{sech}^2(y/w)$ at $0$, shape mode $\eta_1 = \operatorname{sech}(y/w)\tanh(y/w)$ at $3/w^2$).
2. **Chiral Weyl zero mode:** Yukawa coupling $g_Y \phi_0 \bar\Psi\Psi$ traps normalizable $f_+(y) = \operatorname{sech}^{g_Y v w}(y/w) \in L^2(\mathbb{R}_y)$ while mirror $f_-(y) = \cosh^{g_Y v w}(y/w)$ diverges.
3. **Flat-bulk ($Z=1$) gauge no-go:** With constant 5D gauge kinetic term $-\frac{1}{4 e_5^2} F_{MN} F^{MN}$, the constant massless zero mode has $1/e_4^2 = \int_{-L}^L e_5^{-2}\,dy \to \infty$ as $L \to \infty$, forcing $e_4 \to 0$ (delocalized).

---

## 2. Routes B & C — Dielectric Kink Gauge Localization + Callan–Harvey Inflow + Dvali–Shifman Dual (`ESTABLISHED_SMOOTH_WALL_CHIRAL_GAPPED_GAUGE_AND_CALLAN_HARVEY_INFLOW`)

1. **Exact localized massless 4D $U(1)$ gauge boson with KK mass gap:**
   - Coupling the 5D Maxwell term via gauge-invariant positive kinetic profile $Z(\phi) = (1 - \phi^2/v^2)^\gamma$ gives $Z(\phi_0(y)) = \operatorname{sech}^{2\gamma}(y/w)$ on the dynamical kink.
   - For $\gamma = 2$: the constant profile $\chi_0(y) = 1$ solves $-(1/Z)\partial_y(Z\partial_y \chi) = m_4^2 \chi$ with exact $m_0^2 = 0$ (preserving exact 4D $U(1)$ gauge invariance!) and finite coupling $\frac{1}{e_4^2} = \frac{4 w}{3 e_5^2}$.
   - The Liouville transform $\psi = \sqrt{Z}\,\chi$ gives the exact $\lambda=2$ Pöschl–Teller potential $W_A(y) = (4 - 6\operatorname{sech}^2(y/w))/w^2$: the massless 4D photon is **strictly gapped** from the first massive excited mode at $m_1^2 = 3/w^2$ and the bulk continuum at $4/w^2$.
   - Crossed $3\times 3$ FD ladder ($N \in \{200,400,800\}$, $L \in \{10,15,20\}$ at $w=1$) verifies exact $O(h^2)$ convergence (`1.95 < p < 2.05`), `m_0^2 = -2.67e-4 -> 0`, `m_1^2 = 2.99948 -> 3.0`, continuum edge `4.0135 >= 4.0`, and orthogonality `1.36e-14`.
2. **Exact Callan–Harvey 5D Chern–Simons Anomaly Inflow:**
   - Integrating the smooth bulk Hall current $J^y_{\mathrm{bulk}}(y) = \frac{q^3}{32\pi^2}\tanh(y/w)\,\epsilon^{\mu\nu\rho\sigma}F_{\mu\nu}F_{\rho\sigma}$ across the wall yields net inflow $\Delta J^y = +\frac{q^3}{16\pi^2}F\wedge F$, cancelling the 4D covariant chiral Weyl gauge anomaly $\partial_\mu J^\mu_{\mathrm{4D,cov}} = -\frac{q^3}{16\pi^2}F\wedge F$ identically (`residual = 0`).
   - **Autonomous 4D EFT boundary:** A single $q=1$ charged Weyl mode requires ongoing 5D bulk Hall inflow ($\sum q^3 = 1 \neq 0$); an autonomous 4D chiral gauge theory without bulk inflow requires $\sum_i q_i^3 = 0$ (verified on the purely chiral SM 1-generation hypercharge set $6Y$).
3. **Route C — Dvali–Shifman Bulk-Confinement Dual:**
   - Because $e_{5,\mathrm{eff}}(y) = e_5/\sqrt{Z(y)} \to \infty$ as $|y| \to \infty$, Route B's dielectric decay $Z(\phi)\to 0$ in the bulk is the classical effective-action dual of **Dvali–Shifman bulk non-Abelian confinement** (strong coupling outside the wall core, unbroken $U(1)$ inside the wall).
4. **Exposing Mutations:**
   - **B-mut1 ($\gamma \to 0^+$):** $1/e_4^2 = \frac{w\sqrt{\pi}\Gamma(\gamma)}{e_5^2\Gamma(\gamma+1/2)} \to \infty$ (4D gauge mode delocalizes).
   - **B-mut2 (Dropped bulk CS inflow):** Leaves uncanceled 4D anomaly `-1/(16*pi^2)` at $q=1, F\wedge F=1$.
   - **B-mut3 (Periodic $S^1$ with kink + antikink):** Net profile jump is `0`, forcing an opposite-handed mirror zero mode on the antikink.
