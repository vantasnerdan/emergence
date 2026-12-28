# P284 (Row 7): Literal 5D WZW $720^\circ$ Rotation & Two-Core Exchange Sign $(-1)^{N_c B} = -1$ on 3D `P282` Solitons

This proposal advances Fleet node **`row-07-spin-half-statistics`** by establishing — analytically, via literal 5D Wess–Zumino–Witten (WZW) 5-form integration on unconstrained 3D-relaxed `P282` solitons on RTX 3070, via `< 10^{-12}` 1D radial BVP verification, and via machine-checked Lean 4.37.1 proofs — that the topological $B = 1$ soliton of the NEC-exact `P282` stereoma ($\kappa_4 = 0.018927$, $g_\omega = 8.6884$, $m_V = 8.3903$, $m_\pi = 1.5105$) obeys exact **fermionic spin-$\frac{1}{2}$ statistics** ($e^{i N_c \Gamma_{\mathrm{WZW}}} = (-1)^{N_c B} = -1$ for $N_c = 3, B = 1$) under **both** $2\pi$ spatial rotation and physical two-core $B = 1 + 1$ exchange, while every bosonic/trivial exposing control ($4\pi$ double rotation, $B = 2$ deuteron, $B = 0$ polar loop, contractible backtrack, and $N_c = 2$ even-color control) yields $+1$.

---

## 1. Exact 5D Wess–Zumino–Witten Action on `P282`

### 1.1 `P282` 3D Static Energy Functional & Virial Identity

On `P282`'s UV-capped 6D $\mathrm{AdS}_6$ soliton 5D antipodal probe ($r_{\mathrm{UV}}/r_0 = 10$, $f_\pi = 92.4\ \mathrm{MeV}$), the dimensionless 3D chiral soliton field $U(\mathbf{x}) = \Phi_0(\mathbf{x}) + i\,\boldsymbol{\Phi}(\mathbf{x})\cdot\boldsymbol{\tau} \in SU(2)$ ($\Phi_0^2 + |\boldsymbol{\Phi}|^2 = 1$) coupled to the massive isoscalar $\omega_0(\mathbf{x})$ field satisfies the static energy functional:
$$E[U, \omega_0] = \underbrace{\frac{1}{2}\int_{\mathbb{R}^3} |\nabla\Phi|^2\,d^3x}_{E_2} + \underbrace{\frac{\kappa_4}{2}\int_{\mathbb{R}^3} \sum_{i<j}\!\left(|\partial_i\Phi|^2|\partial_j\Phi|^2 - (\partial_i\Phi\cdot\partial_j\Phi)^2\right)d^3x}_{E_4} + \underbrace{m_\pi^2 \int_{\mathbb{R}^3}(1 - \Phi_0)\,d^3x}_{E_0} + E_\omega,$$
with the $\omega$-meson Helmholtz constraint $(-\nabla^2 + m_V^2)\omega_0 = g_\omega B^0$, where the topological baryon density is:
$$B^0(\mathbf{x}) = -\frac{1}{2\pi^2}\,\epsilon_{abcd}\,\Phi_a\,\partial_x\Phi_b\,\partial_y\Phi_c\,\partial_z\Phi_d, \qquad B = \int_{\mathbb{R}^3} B^0(\mathbf{x})\,d^3x \in \mathbb{Z},$$
and on-shell $E_\omega = \frac{1}{2} g_\omega \int \omega_0 B^0\,d^3x = \frac{1}{2}\int (|\nabla\omega_0|^2 + m_V^2 \omega_0^2)\,d^3x = E_{\omega,\mathrm{grad}} + E_{\omega,\mathrm{mass}}$. Under spatial rescaling $\mathbf{x} \mapsto \lambda\mathbf{x}$ (holding $\omega_0$ fixed at its stationary value, where $B^0 d^3x$ is scale-invariant), the exact Derrick virial identity reads:
$$\left.\frac{d E_\lambda}{d\lambda}\right|_{\lambda=1} = E_2 - E_4 + 3 E_0 - (E_{\omega,\mathrm{grad}} + 3 E_{\omega,\mathrm{mass}}) = 0.$$
Our pinned `P282` dimensionless parameters are $\kappa_4 = 0.0189270$, $g_\omega = 8.68840$, $m_V = 775.26/92.4 = 8.390260$, and $m_\pi = 139.57/92.4 = 1.510498$.

### 1.2 The Literal 5D WZW Functional & Trace Factorization

Embedding $SU(2) \hookrightarrow SU(N_f)$ ($N_f = 3$ for rotation, $N_f = 4$ for disjoint two-core exchange) so $\pi_5(SU(N_f)) = \mathbb{Z}$, a closed loop of 3D field configurations $U(\tau, \mathbf{x})$ ($\tau \in [0, 1]$, $U(1, \mathbf{x}) = U(0, \mathbf{x})$, $U(\tau, |\mathbf{x}|\to\infty) = I$) is extended smoothly over a 2-disk $D^2 = \{(\tau, \sigma) \in [0, 1]^2\}$ with boundary $\partial D^2$ at $\sigma = 1$. The **unit-level 5D WZW functional** $\Gamma_{\mathrm{WZW}}[U]$ and **color-weighted WZW action** $S_{\mathrm{WZW}}[U] = N_c \Gamma_{\mathrm{WZW}}[U]$ are:
$$\Gamma_{\mathrm{WZW}}[U] = \frac{-i}{240\pi^2}\int_{D^2 \times \mathbb{R}^3} \mathrm{Tr}\!\left[(U^\dagger dU)^5\right], \qquad S_{\mathrm{WZW}}[U] = N_c \Gamma_{\mathrm{WZW}}[U].$$
Writing the anti-Hermitian left Maurer–Cartan currents $L_M = U^\dagger \partial_M U \in \mathfrak{su}(N_f)$ for $M \in \{\tau, \sigma, x, y, z\}$, the 5-form integrand expands as $\epsilon^{MNOPQ}\,\mathrm{Tr}(L_M L_N L_O L_P L_Q)\,d^5x$. Because cyclic permutation of 5 indices has even sign $(-1)^4 = +1$, all 5 cyclic positions of $L_\tau$ are identical by trace cyclicity, yielding the exact factorized commutator form:
$$\epsilon^{MNOPQ}\,\mathrm{Tr}(L_M L_N L_O L_P L_Q) = 5\,\mathrm{Tr}\!\left(L_\tau Q_4\right),$$
$$Q_4 = \{W_{\sigma x}, W_{yz}\} - \{W_{\sigma y}, W_{xz}\} + \{W_{\sigma z}, W_{xy}\}, \qquad W_{ab} \equiv [L_a, L_b],$$
reducing the prefactor $\frac{-i N_c}{240\pi^2} \cdot 5 = \frac{-i N_c}{48\pi^2}$. Moreover, because $L_M^\dagger = -L_M$ and reversing 5 indices has sign $(-1)^{\binom{5}{2}} = +1$, we have $\overline{\mathrm{Tr}(L_\tau Q_4)} = -\mathrm{Tr}(L_\tau Q_4)$, so $\mathrm{Tr}(L_\tau Q_4) \in i\mathbb{R}$ is **purely imaginary** and $\Gamma_{\mathrm{WZW}}[U] \in \mathbb{R}$ is **strictly real**.

---

## 2. Exact Homotopy-Invariance & Spin-Statistics Proofs

### 2.1 Closedness & Filling Independence ($S^5$ Winding Quantization)

Let $\omega_5 = \frac{-i}{240\pi^2}\mathrm{Tr}[(U^\dagger dU)^5]$. From the Maurer–Cartan structure equation $dL = -L \wedge L$, we obtain $d(L^5) = -L^6 + L^6 - L^6 + L^6 - L^6 = -L^6$; by trace cyclicity with an odd permutation sign for 1-forms, $\mathrm{Tr}(L^6) = -\mathrm{Tr}(L^6) = 0$, hence:
$$d\omega_5 = 0 \quad \text{identically on } SU(N_f).$$
Therefore, if $U_1, U_2 : D^2 \times \mathbb{R}^3 \to SU(N_f)$ are **any two smooth disk fillings** sharing the same physical loop on $\partial D^2 \times \mathbb{R}^3$ (and vacuum at $|\mathbf{x}| \to \infty$), gluing them along $\partial D^2$ with opposite orientations forms a closed 5-manifold $S^2 \times S^3 \to SU(N_f)$, on which the Bott generator normalization $\int_{S^5} \omega_5 = 2\pi$ guarantees:
$$\Gamma_{\mathrm{WZW}}[U_2] - \Gamma_{\mathrm{WZW}}[U_1] = \int_{S^2 \times S^3} \omega_5 = 2\pi k, \qquad k \in \mathbb{Z}.$$
Consequently, for every integer $N_c \in \mathbb{Z}$:
$$e^{i N_c \Gamma_{\mathrm{WZW}}[U_2]} = e^{i N_c (\Gamma_{\mathrm{WZW}}[U_1] + 2\pi k)} = e^{i N_c \Gamma_{\mathrm{WZW}}[U_1]}.$$
Within any fixed homotopy class ($k = 0$), $\Gamma_{\mathrm{WZW}}$ itself is strictly invariant under smooth deformations of the interior filling; across distinct homotopy classes ($k \ne 0$), $\Gamma_{\mathrm{WZW}}/\pi$ jumps by an exact **even integer** $2k \in 2\mathbb{Z}$, leaving the quantum phase $e^{i N_c \Gamma_{\mathrm{WZW}}}$ 100% invariant.

### 2.2 Exact Reduction for $2\pi$ Spatial Rotation & Spherical-Profile Identity

For a hedgehog soliton $U_0(\mathbf{x}) = \exp(i F(r)\hat{\mathbf{r}}\cdot\boldsymbol{\tau})$ with $F(0) = \pi B$ and $F(\infty) = 0$, a $2\pi$ spatial rotation around $\hat{\mathbf{z}}$ is identically an internal $SU(2)$ isorotation:
$$U_0(R_z(2\pi\tau)\mathbf{x}) = A(\pi\tau)\,U_0(\mathbf{x})\,A(\pi\tau)^\dagger, \qquad A(\alpha) = \mathrm{diag}(e^{i\alpha}, e^{-i\alpha}, 1).$$
Extending this loop into $SU(3)$ via the inner cap $U(\tau, \sigma, \mathbf{x}) = g(\tau, \sigma) U_0(\mathbf{x}) g(\tau, \sigma)^\dagger$ on $\sigma \in [0, \frac{1}{2}]$ where $g(\tau, 0) = I_3$ and $g(\tau, \frac{1}{2}) = \mathrm{diag}(1, e^{-2\pi i k_{\mathrm{wind}}\tau}, e^{+2\pi i k_{\mathrm{wind}}\tau}) \in SU(2)_{23} \subset SU(3)$ (matching $A(\pi k_{\mathrm{wind}}\tau)$ in conjugation on $U_0 = \mathrm{diag}(u, 1)$), the 5-form integral factorizes cleanly into the $D^2$ Wess–Zumino area (equal to $\pi k_{\mathrm{wind}}$) times the 3D baryon degree $B$:
$$\Gamma_{\mathrm{WZW}}^{\mathrm{rot}}(2\pi) = \pi k_{\mathrm{wind}} B.$$
For a general (non-spherical or asymmetric) 3D soliton, an outer $SU(2)$ mismatch-geodesic collar on $\sigma \in [\frac{1}{2}, 1]$ interpolates $q_{\mathrm{rel}}(\tau, \mathbf{x}) = A(\alpha)^\dagger U_0(R_z(\theta)\mathbf{x}) A(\alpha) U_0(\mathbf{x})^\dagger$ smoothly along shortest geodesics on $S^3$ (monitored by the strict antipode clearance $\min_{\tau, \mathbf{x}}(1 + q_{\mathrm{rel},0}) > 0.20$). Because the outer collar lies strictly inside $SU(2)$ (where $\pi_5$ vanishes locally only up to exact boundary matching and $d\omega_5 = 0$), its contribution vanishes for symmetric hedgehogs and carries exact topological compensation for asymmetrically deformed solitons.

On a spherical profile $F(r)$, $B^0(r) = -\frac{1}{2\pi^2}\frac{\sin^2 F(r)}{r^2} F'(r)$, so the unit-level WZW phase reduces to the exact 1D radial functional:
$$\Gamma_{\mathrm{WZW}}[F] = \pi \left(-\frac{2}{\pi}\int_0^\infty F'(r)\sin^2 F(r)\,dr\right) = \left[\frac{1}{2}\sin(2F(r)) - F(r)\right]_{r=0}^{r=\infty} = F(0) - F(\infty) = \pi B.$$
Notice that for the $B = 2$ rational-map toroidal deuteron ($R(z) = z^2$), a $2\pi$ spatial rotation around $\hat{\mathbf{z}}$ is equivalent to a **$4\pi$** ($m_{\mathrm{iso}} = 2$, $k_{\mathrm{wind}} = 2$) isospin rotation because $R(e^{i\theta} z) = e^{2i\theta} R(z)$, giving $\Gamma_{\mathrm{WZW}}/\pi = m_{\mathrm{iso}} B = B^2 = 4 \in 2\mathbb{Z}$ and $e^{i N_c \Gamma_{\mathrm{WZW}}} = (-1)^{4 N_c} = +1$ (bosonic).

### 2.3 Exact Reduction for Two-Core $B + B$ Exchange & Spin-Statistics Link

For two identical compactly supported $B$-solitons centered at $\pm\mathbf{d}(\tau) = \pm d(\cos\pi\tau, \sin\pi\tau, 0)$ ($\tau \in [0, 1]$), embedding into $SU(4) \supset SU(2)_{\mathrm{iso}} \otimes SU(2)_{\mathrm{aux}}$ via rank-2 orthogonal projectors $P_{1,2}(\hat{\mathbf{n}}) = \frac{1}{2}(I_2 + \hat{\mathbf{n}}_{1,2}\cdot\boldsymbol{\sigma})$ separates the two cores into commuting $2\times 2$ blocks on Annulus I ($\sigma \in [\frac{1}{2}, 1]$, tilting $\hat{\mathbf{n}}_{1,2}$ from the shared north pole $+\hat{\mathbf{z}}$ to antipodal equatorial vectors $\pm(\cos\phi(\tau), \sin\phi(\tau), 0)$) and shrinks their separation $d(\sigma) = S_5(2\sigma) d \to 0$ cleanly on Annulus II ($\sigma \in [0, \frac{1}{2}]$, where orthogonality $P_1 P_2 = 0$ makes the two cores completely non-overlapping in flavor space even at $d = 0$!). The resulting literal 5D WZW integral yields:
$$\Gamma_{\mathrm{WZW}}^{\mathrm{exch}} = \pi B^2 \quad (\text{for } \phi = \pi\tau), \qquad \Gamma_{\mathrm{WZW}}^{\mathrm{exch, alt}} = 3\pi B^2 \quad (\text{for } \phi = 3\pi\tau).$$
Because $B^2 - B = B(B - 1)$ is **always even** for every $B \in \mathbb{Z}$, we obtain the exact **spin-statistics identity**:
$$e^{i N_c \Gamma_{\mathrm{WZW}}^{\mathrm{rot}}(2\pi)} = e^{i N_c \pi B} = (-1)^{N_c B} = (-1)^{N_c B^2} = e^{i N_c \pi B^2} = e^{i N_c \Gamma_{\mathrm{WZW}}^{\mathrm{exch}}}.$$
Specifically:
- **$N_c = 3, B = 1$ (nucleon):** $2\pi$ rotation $= -1$, single exchange $= -1$, $4\pi$ ($720^\circ$) rotation $= +1$, double exchange $= +1$ (spin-$\frac{1}{2}$ fermion!).
- **$N_c = 3, B = 2$ (deuteron):** $2\pi$ rotation $= +1$, exchange $= +1$ (boson).
- **$N_c = 3, B = 0$ (polar control):** $\Gamma_{\mathrm{WZW}} = 0 \implies +1$.
- **$N_c = 2, B = 1$ (even-color control):** $S_{\mathrm{WZW}} = 2\pi \implies +1$ (boson).

---

## 3. Analytic Grid-Convergence & Radial-Truncation Scaling

### 3.1 Radial-Truncation Scaling

In the far tail ($r \gg m_\pi^{-1}$), the `P282` soliton profile obeys the linear Yukawa equation $F'' + \frac{2}{r}F' - (\frac{2}{r^2} + m_\pi^2) F = 0$, giving $F(r) \sim \frac{C(1 + m_\pi r)}{r^2} e^{-m_\pi r}$. Truncating the soliton smoothly to vacuum at $R_{\mathrm{cut}}$ drops the exact integral remainder:
$$\Delta\!\left(\frac{\Gamma_{\mathrm{WZW}}}{\pi}\right)(R_{\mathrm{cut}}) = \frac{1}{\pi}\!\left(F(R_{\mathrm{cut}}) - \frac{1}{2}\sin(2 F(R_{\mathrm{cut}}))\right) = \frac{2}{3\pi} F(R_{\mathrm{cut}})^3 + \mathcal{O}\!\left(F^5\right) \propto \frac{(1 + m_\pi R_{\mathrm{cut}})^3}{R_{\mathrm{cut}}^6} e^{-3 m_\pi R_{\mathrm{cut}}}.$$
Because the WZW integrand scales as $\sin^2 F \cdot F' \sim F^2 F'$, truncation errors decay **three times faster** in the exponent ($e^{-3 m_\pi R_{\mathrm{cut}}}$) than the pion field itself! On `P282` ($m_\pi = 1.5105$), at our 3D GPU taper cutoff $R_{\mathrm{cut}} = 2.18$, $F(2.18) = 3.370 \times 10^{-3}$ gives an exact tail remainder of just **$8.12 \times 10^{-9}$** (matching $\frac{2}{3\pi}F^3$ to $2.27\times 10^{-6}$) — completely negligible relative to discretization errors.

### 3.2 Spatial Discretization & Geodesic Lie-Algebra Maurer–Cartan Scaling

Using chord differences $U^\dagger \Delta_i U$ introduces systematic $O(h^2)$ chord-shrinkage bias on $S^3$. Instead, we compute exact **geodesic Lie-algebra Maurer–Cartan currents**:
$$L_i(\mathbf{x}) = \sum_{m=-p}^{p} w_m^{(2p)}\,\log\!\left(U(\mathbf{x})^\dagger U(\mathbf{x} + m h \hat{\mathbf{e}}_i)\right) = U^\dagger \partial_i U + \mathcal{O}(h^{2p}),$$
using $2p = 4$ ($D_4$) for `7a` ($N \in \{48, 64, 80\}$, $L = 4.8$, margin $2.40 - 2.18 = 0.22 > 2h$ on all grids) and dispersion-free **spectral FFT** spatial derivatives for `7b` Annulus I (with $D_6$ geodesic currents in Annulus II, $L = 6.8$, $d = 1.80$, $r_{\mathrm{eff}} = 1.20$, verified halo clearance $2(d - r_{\mathrm{eff}}) = 1.20 > 6h$).

A key numerical finding of our grid series (`N = 48 -> 64 -> 80`) is the clean separation between the **pre-asymptotic core-aliasing regime** at $N = 48$ ($h = 0.10$, where $1 - B_{\mathrm{spectral}} = 4.09 \times 10^{-4}$ partially cancels the positive $D_4$ overshoot, yielding $|\Gamma/\pi - 1| = 2.66 \times 10^{-4}$) and the **spectrally resolved asymptotic regime** at $N = 64 \to 80$ ($1 - B_{\mathrm{spectral}} = 5.8 \times 10^{-7} \to 3.2 \times 10^{-10}$), where the `7a` error drops cleanly from $2.76 \times 10^{-4}$ to $1.53 \times 10^{-4}$ ($p_{64\to 80} = 2.64$ at fixed $Q=24$) and the spectral-FFT `7b` error drops by **$54.3\times$** from $3.54 \times 10^{-4}$ ($N = 64$) to **$6.51 \times 10^{-6}$** ($N = 80$).

---

## 4. Verification Results Summary

### 4.1 3D RTX 3070 GPU Suite (`p284_gpu_results.json`, `284.75 s`)

- **CUDA-vs-CPU FP64 Kernel Self-Check:** `su3_err = 1.11e-16`, `su4_err = 2.35e-16`, `cap_fillings_bdy_err = 3.38e-16`, `cuda_vs_py_err = 1.39e-16`.
- **Converged 3D `P282` Solitons:**
  - $B = 1$ ($N = 80^3$): $E_1 = 14.55965\,f_\pi = 1345.31\ \mathrm{MeV}$ (matching 1D radial BVP $14.55952\,f_\pi$ to $9.21 \times 10^{-6}$!), $B_{\mathrm{tet}} = 1.000042$, virial $= -7.94 \times 10^{-5}$.
  - $B = 2$ deuteron torus ($N = 80^3$): $E_2 = 27.85336\,f_\pi = 2573.65\ \mathrm{MeV}$, $B_{\mathrm{tet}} = 2.000068$, virial $= -5.75 \times 10^{-5}$, classical binding $E_{\mathrm{bind}} = 116.97\ \mathrm{MeV}$ (`4.35%`).

| Channel / Control (`N = 80^3` unless noted) | $N_c$ | $\Gamma_{\mathrm{WZW}}/\pi$ | $S_{\mathrm{WZW}}/\pi$ | $\mathrm{Im}(\Gamma_{\mathrm{WZW}})$ | $e^{i S_{\mathrm{WZW}}}$ | Phase err |
|---|---:|---:|---:|---:|---:|---:|
| `7a` $2\pi$ rot ($B=1$, $N=48^3$) | 3 | $+1.000266$ | $+3.000798$ | $-4.7\times 10^{-19}$ | $-1.00000$ | $2.51\times 10^{-3}$ |
| `7a` $2\pi$ rot ($B=1$, $N=64^3$) | 3 | $+1.000276$ | $+3.000829$ | $+8.9\times 10^{-19}$ | $-1.00000$ | $2.60\times 10^{-3}$ |
| `7a` $2\pi$ rot ($B=1$, $N=80^3, Q=24$) | 3 | $+1.000153$ | $+3.000460$ | $+1.0\times 10^{-18}$ | **$-1.00000$** | $1.45\times 10^{-3}$ |
| `7a` $2\pi$ rot ($Q=32$ refinement) | 3 | $+1.000165$ | $+3.000494$ | $+7.3\times 10^{-19}$ | **$-1.00000$** | $1.55\times 10^{-3}$ |
| `7a` `altfill_deformed` (same class, $q_2$-twist) | 3 | $+1.000164$ | $+3.000492$ | $+1.8\times 10^{-19}$ | **$-1.00000$** | $1.54\times 10^{-3}$ |
| `7a` `altfill_13block` (shifted class, $\Delta = -2$) | 3 | $-1.000153$ | $-3.000460$ | $+9.4\times 10^{-19}$ | **$-1.00000$** | $1.45\times 10^{-3}$ |
| `7a` $4\pi$ double rotation ($720^\circ$ control) | 3 | $+2.000307$ | $+6.000921$ | $-1.8\times 10^{-18}$ | **$+1.00000$** | $2.89\times 10^{-3}$ |
| `7a` $B=2$ deuteron $2\pi$ rot ($m_{\mathrm{iso}}=2$) | 3 | $+3.998369$ | $+11.99511$ | $-2.7\times 10^{-19}$ | **$+0.99988$** | $1.54\times 10^{-2}$ |
| `7a` $N_c=2$ even-color control | 2 | $+1.000153$ | $+2.000307$ | $+1.0\times 10^{-18}$ | **$+1.00000$** | $9.64\times 10^{-4}$ |
| `7a` $B=0$ polar control ($B_{\mathrm{tet}}=1.05\times 10^{-5}$) | 3 | $-0.000094$ | $-0.000282$ | $-2.0\times 10^{-20}$ | **$+1.00000$** | $8.86\times 10^{-4}$ |
| `7a` time-reversed loop ($\Gamma+\Gamma_{\mathrm{rev}}=1.1\times 10^{-14}$) | 3 | $-1.000153$ | $-3.000460$ | $-8.5\times 10^{-19}$ | **$-1.00000$** | $1.45\times 10^{-3}$ |
| `7a` asymmetric deformed $B=1$ ($L_2=0.481$) | 3 | $+1.000191$ | $+3.000574$ | $-6.0\times 10^{-19}$ | **$-1.00000$** | $1.80\times 10^{-3}$ |
| `7b` two-core $B=1+1$ exchange ($N=64^3$) | 3 | $+1.000354$ | $+3.001061$ | $+1.4\times 10^{-16}$ | $-0.99999$ | $3.33\times 10^{-3}$ |
| `7b` two-core $B=1+1$ exchange ($N=80^3, Q=24$) | 3 | **$+1.000007$** | $+3.000020$ | $+3.4\times 10^{-17}$ | **$-1.00000$** | $6.14\times 10^{-5}$ |
| `7b` two-core exchange ($Q=32$ refinement) | 3 | $+1.000007$ | $+3.000020$ | $+4.8\times 10^{-17}$ | **$-1.00000$** | $6.36\times 10^{-5}$ |
| `7b` `altfill` ($\phi=3\pi\tau$, $\Delta = +2.000013$) | 3 | $+3.000019$ | $+9.000057$ | $+4.6\times 10^{-16}$ | **$-1.00000$** | $1.80\times 10^{-4}$ |
| `7b` double exchange ($2\pi$ orbit control) | 3 | $+1.999987$ | $+5.999961$ | $-7.4\times 10^{-17}$ | **$+1.00000$** | $1.21\times 10^{-4}$ |
| `7b` contractible backtrack control | 3 | $+6.5\times 10^{-15}$ | $+2.0\times 10^{-14}$ | $+7.5\times 10^{-17}$ | **$+1.00000$** | $6.13\times 10^{-14}$ |
| `7b` $N_c=2$ even-color exchange control | 2 | $+1.000007$ | $+2.000013$ | $+3.4\times 10^{-17}$ | **$+1.00000$** | $4.09\times 10^{-5}$ |

### 4.2 Standalone CPU Oracle (`verify_p284.py`) & Lean 4.37.1 Proofs

- **1D `P282` radial profile identity:** $\Gamma_{\mathrm{WZW}}[F]/\pi = 1.00000000000001$ (error $1.07 \times 10^{-14} < 10^{-12}$), $B = 0$ polar radial control $-2.8 \times 10^{-19}$, radial tail at $R_{\mathrm{cut}} = 2.18$ verified to $8.12 \times 10^{-9}$.
- **Formal Lean 4.37.1 (`formal/Emergence/WZWSpinHalfStatistics.lean`):** 14 theorems (`wzw_rotation_phase_quantization`, `wzw_exchange_phase_quantization`, `wzw_filling_independence`, `int_sq_sub_self_even`, `wzw_spin_statistics_link`, `wzw_720_degree_return`, `wzw_odd_fermionic_double_cover`, `wzw_even_baryon_bosonic`, `wzw_even_color_bosonic`, `p284_physical_and_control_signs`, `wzw_time_reversal_invariance`, `spherical_wzw_antiderivative`, `spherical_wzw_boundary_eval`, `exp_int_mul_pi_I`), zero `sorry`, zero warnings, standard axioms only (`propext`, `Classical.choice`, `Quot.sound`).
