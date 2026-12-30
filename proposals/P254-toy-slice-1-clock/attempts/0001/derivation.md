# P254 Attempt 0001 — Toy Slice 1 (Stage 1 → Stage 2 Kinematics) Derivation & Slice-2 Contract

- **Issue:** `vantasnerdan/substrate-framework#252` (Toy Slice 1 & Honest Obstruction #1)
- **Pinned baseline:** `substrate-framework@14e0b08f6099698b6d117840e65f86cbe70d4efb` (`v0.183.0`)
- **Scope:** Exploratory architectural discovery only (no registry claim promotion).
- **Verification script & receipts:**
  - Script: `proposals/P254-toy-slice-1-clock/attempts/0001/verify_slice1.py`
  - Command: `PYTHONPATH=src /home/dan/substrate-framework/.venv/bin/python proposals/P254-toy-slice-1-clock/attempts/0001/verify_slice1.py`
  - Exit status: `0`, elapsed `1.231 s`, output captured in `verify_slice1_stdout.txt` and `results.json`.

---

## 1. Route A — Pre-Spatial Bost–Connes Thermal Clock & Analytic Continuation (`BLOCKED_WITH_MISSING_BRIDGE`)

1. **What pre-spatial spectral/KMS structure genuinely supplies:**
   - Prime-indexed Fock Hamiltonian $H_{\mathrm{BC}}|n\rangle = (\log n)|n\rangle$ defines a canonical partition function $Z(\beta) = \sum_{n\ge 1} n^{-\beta} = \zeta(\beta)$ with exact integral-sandwich simple pole at $\beta_c = 1$, residue $1$ (`1.0000000000005773` at $\beta = 1 + 10^{-12}$ in 50-digit arithmetic), and exact KMS thermal periodicity $G_>(t - i\beta) = G_<(t)$ (`residual = 0`).
   - This establishes a **pre-spatial clock** (modular flow $\sigma_t$) and a **sharp symmetry-breaking transition** at $\beta_c = 1$.
2. **Exact obstructions to a hyperbolic light cone:**
   - **No spatial metric in pure modular flow:** Without a spatial translation generator / distance operator, $v = dx/dt$ is undefined.
   - **Wick continuation dichotomy:** Continuing a **first-order** Euclidean heat-kernel / diffusion generator $(\partial_\tau - D \partial_x^2)\psi = 0$ via $\tau = i t$ yields parabolic Schrödinger flow ($\omega(k) = D k^2$, $v_g(k) = 2Dk \to \infty$, **no finite causal cone** — verified by Mutation A-mut). A finite causal cone requires a **second-order reflection-positive Osterwalder–Schrader Euclidean operator** $(-\partial_\tau^2 - c_0^2 \partial_x^2 + m^2)\phi = 0$, which continues to hyperbolic Klein–Gordon with $|v_g(k)|^2 - c_0^2 = -c_0^2 m^2/(c_0^2 k^2 + m^2) < 0$ and $\lim_{k\to\infty} v_g(k) = c_0$.
   - **Non-archimedean $p$-adic Vladimirov obstruction:** The $p$-adic symbol $|k|_p^\alpha$ ($\alpha > 0$) takes discrete ultrametric values in $\{0\} \cup p^{\alpha \mathbb{Z}}$ (shell jump ratios $p^2 \in \{4, 9, 25\}$ for $\alpha = 2$) and cannot supply a continuous archimedean quadratic principal symbol $c_0^2 k_\infty^2$.
3. **Verdict:** `BLOCKED_WITH_MISSING_BRIDGE` — pure Bost–Connes / heat-kernel / $p$-adic Vladimirov structure supplies a pre-spatial clock, not a hyperbolic light cone; the missing bridge is an Osterwalder–Schrader 2nd-order archimedean spatial principal symbol shared across modes.

---

## 2. Route B — Single-Cone Radiative Bulk → Trapped Two-Mode Interface (`ESTABLISHED_FOR_MULTI_MODE_UNIVERSALITY_FROM_SUPPLIED_BULK_CONE`)

1. **Defining PDE:** $(2+1)$D scalar wave equation with a single bulk speed $c_0 > 0$ and confining $\lambda = 2$ Pöschl–Teller wall:
   $$\left(\frac{1}{c_0^2}\partial_t^2 - \partial_x^2 - \partial_y^2 + \frac{4}{w^2} + \delta^2 - \frac{6}{w^2}\operatorname{sech}^2\!\left(\frac{y}{w}\right)\right)\Phi(t,x,y) = 0.$$
2. **Exact two-mode localization & common cone:**
   - Exactly two normalizable $L^2(\mathbb{R}_y)$ discrete bound states exist below threshold $4/w^2 + \delta^2$:
     - Even ground mode $\psi_0(y) = \operatorname{sech}^2(y/w)$, $\mu_0^2 = \delta^2$, $\|\psi_0\|_2^2 = \frac{4w}{3}$.
     - Odd first excited mode $\psi_1(y) = \operatorname{sech}(y/w)\tanh(y/w)$, $\mu_1^2 = \delta^2 + \frac{3}{w^2}$, $\|\psi_1\|_2^2 = \frac{2w}{3}$, $\langle\psi_0,\psi_1\rangle = 0$.
   - Both distinct modes obey exact relativistic dispersions $\omega_n(k_x)^2 = c_0^2(k_x^2 + \mu_n^2)$ with distinct rest masses ($\Delta(m^2 c_0^4) = 3 c_0^2/w^2$) and **identical asymptotic causal cone speed** $\lim_{k_x\to\infty} v_{g,0} = \lim_{k_x\to\infty} v_{g,1} = c_0$ with zero fine-tuning.
3. **Independent numerical cross-check & mutation:**
   - Crossed $3\times 3$ mesh-by-domain FD Sturm–Liouville ladder ($N \in \{200,400,800\}$, $L \in \{10,15,20\}$; $w=1, \delta=0.5, c_0=1.7$) confirms exact $O(h^2)$ convergence ($1.95 < p < 2.05$ at every $L$), discrete orthogonality $\le 1.00\times 10^{-14}$, continuum gap above $4.25$, and $|v_{g,1} - v_{g,0}| = 2.55\times 10^{-8}$ at $k_x = 10^4$.
   - **Mutation B-mut (two-speed bulk $c_A=1.7, c_B=1.3$):** Immediately exposes cone splitting $|v_{g,A} - v_{g,B}| = 0.4000$.
4. **Honest scope boundary:** Multi-mode universality is **derived**, while the ambient bulk cone $c_0$ is **supplied**.

---

## 3. Route C — Pre-Lorentzian Barotropic Euler Channel → Derived Acoustic/Gordon Cone (`ESTABLISHED_DERIVED_IR_LORENTZIAN_CONE_SINGLE_SECTOR_ONLY`)

1. **Zero supplied Minkowski metric:** Starting strictly from non-relativistic $(2+1)$D continuity + irrotational barotropic Euler equations, exact linearization around $(\rho_0, \mathbf{v}_0)$ matches the covariant curved-spacetime scalar d'Alembertian $\partial_\mu(f^{\mu\nu}\partial_\nu \phi_1) = 0$ identically (`residual = 0`) with $\det(f^{\mu\nu}) = -\rho_0^3/c_s^2 < 0$ (strict Lorentzian signature $(-,+,+)$) and exact rest-frame agreement with accepted canonical `substrate_framework.gordon_metric.gordon_metric_mostly_plus` (`C-GOR-001`, residual `0`).
2. **Exact two-mode trapped acoustic channel:** For an isothermal EOS $h(\rho) = c_s^2 \ln(\rho/\rho_*)$ in smooth channel $V_{\mathrm{ext}}(y) = 4 c_s^2 \ln\cosh(y/w)$, hydrostatic equilibrium gives $\rho_0(y) = \rho_* \operatorname{sech}^4(y/w)$ (`residual = 0`). The Liouville map $\psi = \sqrt{\rho_0}\,\phi_1$ produces **identically** the $\lambda=2, \delta=0$ Pöschl–Teller potential $W_{\mathrm{eff}}(y) = \frac{4}{w^2} - \frac{6}{w^2}\operatorname{sech}^2(y/w)$, yielding:
   - **Mode 0 (even massless acoustic zero mode):** $\phi_{1,0}(y) = 1$, $\mu_0^2 = 0$, acoustic norm $\frac{4\rho_* w}{3}$, $\omega_0^2 = c_s^2 k_x^2$.
   - **Mode 1 (odd massive trapped acoustic mode):** $\phi_{1,1}(y) = \sinh(y/w)$, $\mu_1^2 = 3/w^2$, acoustic norm $\frac{2\rho_* w}{3}$, orthogonal to Mode 0, $\omega_1^2 = c_s^2(k_x^2 + 3/w^2)$.
   - Both distinct localized acoustic modes share the **exact same derived Lorentzian cone speed $c_s$** without supplying any Minkowski metric!
3. **Exposing mutations (exact breakdown boundaries):**
   - **C-mut1 (UV Bogoliubov/GP healing dispersion $\kappa > 0$, $\xi = \sqrt{\kappa}/(2c_s)$):** Dispersion becomes $\omega^2 = c_s^2 k_x^2(1 + \xi^2 k_x^2)$, giving $v_g/c_s = 1 + \frac{3}{2}\xi^2 k_x^2 + O(\xi^4 k_x^4)$ in the IR ($+1.50\times 10^{-4}$ at $k_x\xi = 0.01$) and $v_g \to \infty$ in the UV ($4.025\,c_s$ at $k_x\xi = 2$). The derived Lorentzian cone is therefore **strictly IR-emergent** ($k_x \xi \ll 1$).
   - **C-mut2 (independent second sector $c_2 \neq c_s$):** Adding an independent mechanical/shear speed $c_2 = 1.1 \neq c_s = 1.7$ produces immediate bi-metric cone splitting $-3/5$.

---

## 4. Derived-vs-Supplied Causal Cone Contract for Toy Slice 2 (`P255`)

| Upstream Mechanism | Lorentzian Cone Status | Validity Window | Shared by Two Distinct Modes? | What Slice 2 (`P255`) May Assume |
| --- | --- | --- | --- | --- |
| **Route A (Bost–Connes / heat-kernel / $p$-adic)** | **Not derived** (clock only; missing OS 2nd-order archimedean bridge) | N/A | No | Cannot supply a hyperbolic cone without an explicit OS 2nd-order archimedean operator |
| **Route B (Single-cone radiative bulk)** | **Supplied** at bulk level; **derived** universality across wall modes | Exact IR + UV | Yes (exact $c_0$, distinct $m_0 \neq m_1$) | Conditional on a single supplied bulk Lorentzian cone $c_0$ |
| **Route C (Barotropic Euler acoustic channel)** | **Derived** from pre-Lorentzian continuum (zero supplied metric) | **IR only** ($k \xi \ll 1$), single-sector only | Yes (massless even + massive odd share $c_s$) | Derived IR Lorentzian cone $c_s$, conditional on single-sector dominance and $k \xi \ll 1$ |
