# P272 Attempt 0001: Stage-2 Finite-Thickness Dual-Stereoma Unification

## 1. Physical Motivation (Stage 2 $\to$ Stage 3 Re-Grounding)

In `v0.1.0` (`P254`–`P270`), three structural gaps separated the Stage-2 wall sector from the Stage-3 condensed-matter sector and observed particle physics:
1. The four Adkins–Nappi soliton parameters $(f_\pi, m_\pi, m_V, g_\omega)$ were supplied externally rather than derived from the `(4+1)`D wall.
2. Putting chiral fermions on a single-face kink (`P259`, `P261`) left all five Weyl modes massless with no vectorlike $U(1)_{\mathrm{EM}}$, no electron candidate, and a razor-thin Sakharov induced-gravity margin ($C_R = +1$ in `P267`).
3. Coupling the `P267` neutral soliton to the wall's $U(1)$ for `P268`'s radiative clock transition remained an open tension.

Re-grounding directly in **Stage 2's finite-thickness two-reservoir *stereoma* slab** $y \in [-d/2, +d/2]$ (`P262`, LXX Gen 1–2 ordering heuristic `entry_206`) resolves all three simultaneously via one exact 5D electromagnetic dual geometry.

---

## 2. Exact Dual-Stereoma 5D $\to$ 4D Reduction

Consider a bulk $U(2) = SU(2) \times U(1)_B$ gauge field $\mathcal{A}_M = A_M^a T^a + \hat A_M T^0$ ($T^a = \tau^a/2$, $T^0 = \mathbf{1}/2$, $\mathrm{Tr}(T^A T^B) = \frac{1}{2}\delta^{AB}$) inside a finite-thickness stereoma slab $y \in [-d/2, +d/2]$ ($b \equiv d/(2w)$) separating two dense bulk reservoirs:

$$S_5 = -\frac{1}{2 g_5^2}\int d^4x \int_{-d/2}^{+d/2} dy\, Z(y)\,\mathrm{Tr}(\mathcal{F}_{MN}\mathcal{F}^{MN}) + \frac{N_c}{24\pi^2}\int_{\mathrm{slab}} \omega_5(\mathcal{A}), \qquad Z(y) = \cosh^4(y/w).$$

Here $Z(y) = \cosh^4(y/w)$ is the exact 5D electromagnetic/strong-weak dual ($Z \leftrightarrow Z^{-1}$) of `P259`'s $Z_{\mathrm{P259}}(y) = \mathrm{sech}^4(y/w)$: the two bulk reservoirs at $y = \pm d/2$ are high-dielectric ($Z \gg 1$), sandwiching a low-dielectric core cavity ($Z(0) = 1$, $Z^{-1} = \mathrm{sech}^4$).

### 2.1 Zero Kinetic Mixing & Exact Closed-Form Norms

Separating the two orthogonal Cartan generators resolves finite-$d$ self-adjoint orthogonality identically ($\mathrm{Tr}(T^3 T^0) \equiv 0$, proved in Lean 4 `Emergence.StereomaUnification.u2_cartan_traces`):

1. **Axial $SU(2)_A$ Wilson-line pion $U(x) = \mathcal{P}\exp\!\left(i\int_{-d/2}^{d/2} A_5^a T^a\, dy\right)$:**
   $\partial_y(Z\partial_y \psi_\pi) = 0$ with $\psi_\pi(\pm d/2) = \pm 1/2$ gives $\partial_y \psi_\pi = (I_0 Z)^{-1}$ and exact closed-form pion decay constant (Lean 4 `pion_slab_antiderivative`):
   $$I_0(b) = \int_{-bw}^{+bw} \mathrm{sech}^4(y/w)\, dy = 2w\!\left(\tanh b - \frac{1}{3}\tanh^3 b\right) \xrightarrow{b\to\infty} \frac{4}{3}w, \qquad f_\pi^2 = \frac{1}{g_5^2\, I_0(b)}.$$
2. **Dirichlet $T^0 = \mathbf{1}/2$ massive baryon vector $\omega_\mu$:**
   With reservoir-enforced Dirichlet BCs $\psi_n^{\mathrm{D}}(\pm bw) = 0$, transforming $f = \sqrt{Z}\psi = \cosh^2(y/w)\psi$ yields the exact dual Pöschl–Teller operator (Lean 4 `dual_poschl_teller_potential`, `dual_ground_eigenmode`):
   $$-f'' + \frac{1}{w^2}\!\left(4 - 2\,\mathrm{sech}^2(y/w)\right) f = m^2 f,$$
   whose exact bulk ground state $f_1(y) = \mathrm{sech}(y/w) \iff \psi_1(y) = \mathrm{sech}^3(y/w)$ has **exact mass $m_1 = \sqrt{3}/w$** (identical to `P259`'s mass gap by Darboux/SUSY duality). Finite-$d$ Sturm–Liouville meshes ($N = 400, 800, 1600$) converge at exact $O(h^2)$ ($p = 2.00$) to $m_1^{\mathrm{D}}(b)$ with $m_1^{\mathrm{D}}(6)w = 1.73207 \approx \sqrt{3}$.
3. **Neumann $T^3 = \tau^3/2$ unbroken massless photon $A_\mu^{\mathrm{EM}}$:**
   Neumann BCs $\partial_y \psi_n^{\mathrm{N}}(\pm bw) = 0$ yield an exact massless constant mode $\psi_0^{\mathrm{N}} = 1$ ($m_0^{\mathrm{N}} = 0$) with exact closed-form finite norm (Lean 4 `em_slab_antiderivative`):
   $$I_{\mathrm{EM}}(b) = \int_{-bw}^{+bw} \cosh^4(y/w)\, dy = w\!\left(\frac{3}{4}b + \frac{1}{2}\sinh(2b) + \frac{1}{16}\sinh(4b)\right), \qquad e_4 = \frac{g_5}{\sqrt{I_{\mathrm{EM}}(b)}}.$$
   The first **even** excited Neumann mode sits at $m_2^{\mathrm{N}} > \sqrt{3}/w$ ($1.839/w$ at $b = 2.144$, converging to $\sqrt{3}/w$ as $b \to \infty$), while the odd mode $m_1^{\mathrm{N}} \approx 2/\sqrt{I_0 I_{\mathrm{EM}}} = 2 e_4 f_\pi$ is the exact inter-reservoir tunneling splitting (either projected out by $Z_2$ reflection parity $A_\mu(-y) = +A_\mu(y)$, $A_5(-y) = -A_5(y)$, or retained as a light axial/dark-photon mode).
4. **Exposing single-generator mutation control:** Placing $\omega_\mu$ and $A_\mu^{\mathrm{EM}}$ in the same generator breaks orthogonality with overlap `0.3121` at $b = 2.144$.

### 2.2 Single-Coupling Unification of Strong Core & Weak EM

Fixing $m_V / f_\pi = 8.41$ fixes $g_5/\sqrt{w} \approx 4.13$. Then ONE geometric thickness $b = d/(2w)$ exponentially dilutes $e_4 = g_5/\sqrt{I_{\mathrm{EM}}(b)}$ while keeping $f_\pi, m_V, g_\omega$ locked to the core scale $w$:
- **Physical $\alpha_{\mathrm{EM}}$ benchmark ($d/w = 4.2885$, $b = 2.1442$):** $g_5/\sqrt{w} = 4.126$, $m_1^{\mathrm{D}} w = 1.766$, $m_{a_1}/m_V = 1.302$, $e_4 = 0.3028$ ($\alpha_{\mathrm{EM}}^{-1} = 137.036$), $g_\omega(N_c=3) = 3.438$, $\eta_{\mathrm{dimless}} = 0.02637$.
- **`P267` benchmark match ($e_4 = 0.1$, $d/w = 5.4484$, $b = 2.7242$):** $g_5/\sqrt{w} = 4.181$, $m_1^{\mathrm{D}} w = 1.742$, $e_4 = 0.10000$, $g_\omega(N_c=3) = 3.359$, $\eta_{\mathrm{dimless}} = 0.00851$.

---

## 3. 5D Chern–Simons Derivation of $g_\omega$ and Neutral WZW Transition Portal

Because Dirichlet $\psi_1^{\mathrm{D}}(\pm d/2) = 0$ vanishes identically on both reservoir faces, integration by parts of the 5D Chern–Simons term leaves zero boundary anomaly in the $\omega_\mu$ sector and yields both:
- The Adkins–Nappi baryon coupling $-g_\omega \omega_\mu B^\mu$ with $g_\omega = \frac{N_c}{2} g_5 \int_{-bw}^{bw} \psi_1^{\mathrm{D}}(y)\partial_y\psi_\pi(y)\,dy$ (asymptotic exact overlap $\int_{-\infty}^\infty \mathrm{sech}^7(u)\,du = \frac{5\pi}{16} \implies R_{\mathrm{geo}}(\infty) = \frac{15\pi}{128\sqrt{2}} \approx 0.26033$).
- The neutral anomalous transition vertex $\frac{\eta_{\mathrm{dimless}}}{2} \pi^3 F_{\mu\nu}^{\mathrm{EM}}\tilde W^{\mu\nu}$ (arising from $\mathrm{Tr}(T^3 T^0 T^3) = 1/4$) with exact profile-independent ratio (Lean 4 `universal_wzw_portal_ratio`):
  $$\eta_{\mathrm{dimless}} = \frac{e_4\, g_\omega}{4\pi^2}$$
  whose Maxwell current $J^\nu = \partial_\mu(\eta_{\mathrm{dimless}} \pi^3 \tilde W^{\mu\nu})$ is conserved identically by the Bianchi identity $\partial_\mu \tilde W^{\mu\nu} = 0$.

**Exact gauging & selection-rule distinction (per Marvin `entry_617`):**
- Under $T^3 \subset SU(2)_V$, the static $B=1$ hedgehog has zero net electric charge ($\mathrm{Tr}(T^3) = 0$), while charged pions $\pi^\pm$ carry minimal covariant derivatives $D_\mu\pi^\pm = (\partial_\mu \pm i e_4 A_\mu)\pi^\pm$. For a rotor spinning about the 3-axis ($\pi^3$ static), the $\pi^3 F\tilde W$ channel is silent while the minimal isovector current radiates; rotating about a transverse axis ($\hat{\mathbf{n}}_\perp \perp \hat{\mathbf{e}}_3$) makes $\pi^3(t)$ oscillate at $\Omega$ and lights the anomalous WZW channel.
- If a strictly neutral pion triplet (`P267`/`P271` neutral-portal limit) is desired with zero minimal $\pi^\pm$ gauging, the identical operator $\eta (n\cdot\boldsymbol{\pi}) F\tilde W/2$ is induced by coupling the same $U(1)_{\mathrm{EM}}$ to a separate bulk Dirac doublet with $\pm$ mass-phase and $\pm$ vector charge (`P271` `entry_611`).

---

## 4. Two-Face Kaplan Dirac Fermions, Widened Sakharov Gravity & ATG Height Bridge

1. **Vectorlike anomaly-free massive Dirac fermions:** On the finite-thickness two-face stereoma $y \in [-d/2, +d/2]$ (kink at $-d/2$, anti-kink at $+d/2$), each bulk Dirac species $\Psi_i$ of bulk mass $M_i$ ($M_i d > 1$) binds a left-handed Weyl mode on face $-d/2$ and a right-handed Weyl mode on face $+d/2$ of identical $U(1)_{\mathrm{EM}}$ charge $q_i$, cancelling $\sum q$ and $\sum q^3$ identically (Lean 4 `vectorlike_anomaly_free`) and yielding the exact compensated eigenvalue equation:
   $$m_i = \sqrt{\frac{2 M_i(M_i + \kappa_i)}{1 + e^{-2\kappa_i d}}}\, e^{-\kappa_i d}, \qquad \kappa_i = \sqrt{M_i^2 - m_i^2}, \qquad m_i \approx 2 M_i e^{-M_i d}.$$
   Matching physical $m_e : m_\mu : m_\tau = 1 : 206.768 : 3477.228$ requires only $O(1)$ bulk mass ratios $M_\tau d = 3.000$, $M_\mu d = 6.598$, $M_e d = 12.574$ (`1 : 2.20 : 4.19`), while the same inter-face overlap $m_q = 2 M_q e^{-M_q d}$ for a light quark doublet naturally explains $m_\pi \ll m_V$ via GMOR.
2. **Widened Sakharov induced-gravity weight:** Replacing `P267`'s 5 single-face Weyls ($C_R = +1$) with $N_D$ two-face Dirac fermions ($N_W = 2 N_D$) plus $N_0 = 4$ pions and $N_1 = 2$ vectors gives $C_R = 2 N_D - 4 > 0$ for all $N_D \ge 5$ (Lean 4 `sakharov_weight_positive_conformal`): 3 charged leptons + 1 $N_c = 3$ quark doublet ($N_D = 9$) yields **$C_R = +10$ (conformal $\xi=1/6$) and $C_R = +14$ (minimal $\xi=0$)**.
3. **ATG geometric-height correspondence:** Across all hierarchical modes ($M_i d \gg 1$), $-\log(m_i / (2 M_i)) = M_i d + O(e^{-2 M_i d})$ (matching to `2.89e-10` for the electron benchmark), identifying logarithmic mass hierarchy directly with Euclidean interval length along the Stage-2 stereoma.

---

## 5. Verification Summary

- **Python/SymPy/SciPy oracle:** `proposals/P272-wall-soliton-unification/attempts/0001/verify_p272.py` (single-thread BLAS, compensated Kaplan solver, 3-mesh $O(h^2)$ SL convergence, exposing single-generator mixing control).
- **Lean 4.37.1 proofs:** `formal/Emergence/StereomaUnification.lean` (**14 checked theorem declarations**, zero `sorry`, strictly standard axioms `[propext, Classical.choice, Quot.sound]`).
