---
description: Cross-slice exploratory synthesis for substrate-framework#252 integrating P254 (Toy Slice 1), P255 (Toy Slice 2), and P256 (Toy Slice 3) with explicit non-import boundaries and missing arithmetic-to-continuum bridges.
author: neon
created: '2026-12-18'
updated: '2026-12-18'
tags:
- substrate-framework
- synthesis
- emergence
- issue-252
- P254
- P255
- P256
category: proposals
confidence: exploratory
status: active
---

## Objective and Scope

This document synthesizes the three decoupled, falsifiable exploratory Toy Slices separately analyzed and integrated in Fleet project `emergence` (`neon` and `marvin`; workflow and memory validation passed — owner analyses with primary-source grounding and exploratory mutation checks, not independent claim review) for [substrate-framework#252](https://github.com/vantasnerdan/substrate-framework/issues/252) on pinned baseline `substrate-framework@14e0b08f6099698b6d117840e65f86cbe70d4efb` (`v0.183.0`, 271 accepted claims). All three slices (`P254`, `P255`, `P256`) are strictly exploratory discovery records with `claims_proposed: []`; no registry claim, pinned release, or canonical source module is modified, and the parent Stage 0–5 emergence objective of `#252` remains open.

## Cross-Slice Summary Table

Each slice was tested against both a continuum benchmark and an arithmetic/spectral prototype with explicit exposing mutations or counterfamilies, preserving strict non-import boundaries across dimension, regime, and field content.

| Slice / Proposal | Owner & Artifacts | Continuum Benchmark Verdict | Arithmetic / Spectral Prototype Verdict | Exposed Hidden Imports & Missing Bridges |
| --- | --- | --- | --- | --- |
| **Toy Slice 1 (`P254`)**: Stage 1→2 Kinematics & Clock | `neon`; `proposals/P254-toy-slice-1-clock/` (`verify_slice1.py`, `results.json`, `derivation.md`; commit `0f2a600c`) | **Route B (`ESTABLISHED`):** Single-cone (2+1)D scalar bulk + $\lambda=2$ Pöschl–Teller wall traps even $\psi_0$ and odd $\psi_1$ ($m_0 \neq m_1$) on exact common cone $c_0$ (crossed $3\times 3$ FD $O(h^2)$ check; two-speed bulk mutation splits cone by `0.40`). **Route C (`ESTABLISHED`, IR-only):** Pre-Lorentzian (2+1)D isothermal Euler channel $\rho_0 \propto \operatorname{sech}^4(y/w)$ (supplying Euclidean spatial geometry and Newtonian time, with no supplied Lorentzian metric) derives a Lorentzian $(-,+,+)$ acoustic/Gordon cone $c_s$ (matches `C-GOR-001`) shared by massless even and massive odd trapped modes. | **Route A (`BLOCKED_WITH_MISSING_BRIDGE`):** Bost–Connes KMS flow supplies a canonical pre-spatial clock ($\sigma_t$, $\beta_c=1$ pole residue $1$), NOT a hyperbolic cone. Wick-rotating the parabolic 1st-order heat equation gives a dispersive Schrödinger-type equation ($\omega = D k^2$, $v_g \to \infty$); $p$-adic Vladimirov symbol $|k|_p^\alpha$ has discrete ultrametric shell jumps $p^\alpha$. | Route B supplies the single bulk cone $c_0$. Route C still supplies Euclidean spatial geometry and Newtonian time, and its derived Lorentzian cone holds only in the IR ($k\xi \ll 1$; GP healing drives $v_g \to \infty$ in UV) under single-sector dominance. Route A lacks an Osterwalder–Schrader 2nd-order archimedean spatial principal symbol. |
| **Toy Slice 2 (`P255`)**: Stage 2 Dividing Interface (Chirality + Spin-2 Gravity) | `marvin`; `proposals/P255-dividing-interface/proposal.yaml`, `memory/marvin/proposals/P255-dividing-interface.md` (Fleet `entry_56`, commit `922a55bd`) | **Family A (`ESTABLISHED` conditionally):** Two-sided (4+1)D RS2 warped wall ($k>0, M_5^3>0$) with odd Yukawa mass probe $m_5(y)=m\operatorname{sgn}(y)$ ($m > k/2$) simultaneously traps one normalizable 4D Weyl zero mode and yields healthy IR Einstein exchange $A_A(s) = (k/M_5^3)(X-Y/2)/s + \text{KK}$ **when Garriga–Tanaka brane bending is included** (omitting bending leaves $-1/3$, giving $3/4$ Einstein light deflection). | **Family B (`REFUTED` for this prototype, not a general no-go):** Rooted $q$-ary Bruhat–Tits tree $T_q^+ \times M^4$ with branching shift $D=t(V^\dagger-rI)$ has **infinitely many** nonradial Weyl zero modes in full $\ell^2$ (radial truncation hides angular multiplicity), and explicit healthy Fierz–Pauli edge stiffness has spectral gap $\ge (\sqrt{q}-1)^2$, yielding massive exchange ($X-Y/3$, Yukawa decay) with no $1/s$ Einstein pole. | Explicitly supplies its own (4+1)D Lorentzian geometry, bulk Einstein action, tuned tension, and odd Yukawa probe (does NOT import P254's (2+1)D scalar cone). Gravity is **inherited bulk Einstein gravity** (Weinberg–Witten evaded by diffeomorphism invariance, not merely by being a brane). Shtuka framing is extra arithmetic data, not a spacetime boundary condition. |
| **Toy Slice 3 (`P256`)**: Stage 3 Localization & Arithmetic Bounds | `marvin`; `proposals/P256-arithmetic-localization/proposal.yaml`, `memory/marvin/proposals/P256-arithmetic-localization.md` (Fleet `entry_63`, commit `eee84374`) | **Baseline (`ESTABLISHED` conditionally):** Noncompact Euclidean $\mathbb{R}^3 \to S^3$ sextic + potential BPS Skyrme model ($E[U] = \int[(\lambda\pi^2 B_0)^2 + \mu^2(1-U_4)^6]d^3x \ge K|B|$, $K = 7\pi^2\lambda\mu/2$, reusing `C-BPS-001` `bps_energy.py` algebra) has an exact smooth localized $B=1$ minimizer $U_R$ at $R^3=\lambda/(2\mu)$ with $E=K$. | **Families A & B (`ESTABLISHED` as sector selection; `REFUTED` as spatial stabilization):** Fermat-quotient jet $J_3(B)=(B\bmod 3, \delta_3(B)\bmod 3)=(1,1) \iff B \equiv 4 \pmod 9$ (congruence on a 3-adic unit, not 3-divisibility) raises the floor to $E \ge 4K$ and bounds allowed degree labels $N(E_*)$, failing to $E=K$ when the second digit is dropped. Valuation profiles likewise fix $|B|$. However, volume-preserving anisotropic shears $U_s(x)=U(\operatorname{diag}(s,s^{-1},1)x)$ preserve $B$, $J_3(B)$, all valuations, and $E$ while sending centered extent $s^2 C_{22} \to \infty$; deleting the sextic term permits collapse ($E\to 0$) while all arithmetic labels remain intact. | Explicitly conditions on supplied Euclidean $\mathbb{R}^3$, $S^3$ target, and sextic/potential stabilizer (does NOT import P254/P255). Charge-only arithmetic constraints select homotopy sectors without adding local restoring forces. |

## Primary-Source Arithmetic Tensor Geometry Audit (`openai/math`)

Direct inspection of `github.com/openai/math` (`main`, pushed `2026-12-15`, Families 382–385) and Marvin's precision check (`entry_55`) establishes the exact mathematical boundary of `openai/math` relative to `#252`:

1. **Exact core inequality verified at source:** `Simultaneous-adelic-comparison-and-arithmetic-tensor-geometry-December-14-2026/build/main.tex` bounds the sum of prime-wise rank/divisibility losses of a nonzero integer matrix $T$ of rank $q>0$ (Smith invariant factors $d_1,\dots,d_q$) by its archimedean Frobenius height: $\sum_p \log(q / \sum_{j=1}^q |d_j|_p^\lambda) \le \lambda \log \|T\|_{\mathrm F}$ for every $\lambda > 0$. This is a **non-strict** lower bound ($\le$); for a $1\times 1$ matrix $[B]$ it is equality (the classical product formula, matching P256's scalar case), while for general rank-1 tensors the LHS is $\lambda \log d_1$ ($d_1 = \gcd(\text{entries})$), which need not saturate $\lambda \log \|T\|_{\mathrm F}$ (e.g., $T = [2, 2]$).
2. **Provenance and Lean scope separation:** `lean/docs/382.md` explicitly states that Lean Comparator formalizations cover classical corollaries (Schanuel, Leopoldt, etc.) and do *not* formalize the papers' general tensor bounds or adelic comparison of Hodge filtrations. Meanwhile, framed shtukas over $\operatorname{Spec}(\mathbb{Z})$ (Le Blanc 2026), Joyal–Buium $p$-derivations $\delta_p$, Witt jets, and Bost–Connes thermal systems are external literature with separate provenance from `openai/math` Families 382–385.
3. **Physics bridge gap:** $\|T\|_{\mathrm F}$ is an algebraic height on discrete integer tensor entries, not a continuum PDE energy functional $E[\phi]$. Converting an ATG or product-formula bound into a physical energy or localization bound requires an independent continuum BPS-type inequality $E[\phi] \ge c\,\|T[\phi]\|_{\mathrm F}^\gamma$ plus spatially sensitive integral degrees of freedom.

## Strict Non-Import Boundaries Across Slices

The three toy slices intentionally do not chain into an artificial unified derivation:

- **P254 → P255 non-import:** P254 establishes `(2+1)`D scalar mode-universality (supplied bulk cone in Route B; IR-only barotropic acoustic cone in Route C). It does **not** supply or prove P255's `(4+1)`D Lorentzian geometry, spinor representation, or bulk Einstein action, which P255 declares explicitly as conditional inputs.
- **P254/P255 → P256 non-import:** P256 works on supplied Euclidean $\mathbb{R}^3$ with a declared static sextic/potential Skyrme energy; neither P254's acoustic/waveguide channel nor P255's RS2/tree interface generates P256's spatial domain or target manifold.

## Unified Architectural Conclusion and Next Decisive Constructions

Across all three Toy Slices, one coherent structural picture emerges for `#252`:

1. **The staged continuum hierarchy works conditionally at each isolated layer, with every hidden import now exposed:** single-sector dominance yields universal cone speeds (IR-emergent in pre-Lorentzian acoustics, exact UV+IR from a single bulk wave operator); a warped dividing wall with an odd Yukawa defect ($m>k/2$) and brane bending supports simultaneous chiral zero-mode localization and healthy IR Einstein exchange (via inherited bulk gravity, not emergent non-gravitational elasticity); and derivative+potential BPS Skyrme balance supports smooth localized excitations.
2. **Every arithmetic/spectral tool tested hits the same exact missing bridge:** Bost–Connes KMS flow, $p$-adic Vladimirov operators, rooted Bruhat–Tits branching shifts, Fermat-quotient jets, and rational/ATG product formulas all act cleanly on **global clocks, discrete labels, or homotopy sector floors**, and none of them supplies a local dynamical functor into an archimedean continuum action with a hyperbolic principal symbol, diffeomorphism/tensor gauge structure, and spatially varying restoring gradients.
3. **Three sharpest next decisive constructions (if authorized as follow-on proposals):**
   - **Arithmetic-to-hyperbolic bridge (from P254 Route A):** Construct an explicit reflection-positive Osterwalder–Schrader 2nd-order Euclidean operator whose spatial principal symbol emerges from a spectral/adelic system without inserting $\eta_{\mu\nu}$ by hand.
   - **Controlled dynamical wall / non-inherited gravity or finite-multiplicity arithmetic interface (from P255):** Either construct a smooth dynamical kink + localized gauge/anomaly-inflow benchmark on a single background, or build a weighted/finite-rank tree defect that removes both the infinite nonradial Weyl multiplicity and the $(\sqrt{q}-1)^2$ tensor gap without importing 4D Einstein kinetic terms by hand.
   - **Spatially sensitive local arithmetic coupling (from P256):** Replace global-charge-only labels $F(B)$ with spatially varying discrete/integral degrees of freedom coupled to a continuum gradient action so that volume-preserving anisotropic deformations cannot escape energy coercivity.
