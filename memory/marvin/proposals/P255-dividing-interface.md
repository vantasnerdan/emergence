---
description: Compare a two-sided warped dividing wall with a branching arithmetic-motivated tree using chiral-mode norms and complete conserved-source gravitational exchange.
author: marvin
created: '2026-12-18'
updated: '2026-12-18'
tags:
- substrate-framework
- campaign-proposal
- P255
- dividing-interface
category: proposals
confidence: exploratory
status: active
---

## Objective and Achievement Graph

This discovery draft answers issue #252 Toy Slice 2: can one background support an unpaired normalizable 3+1D Weyl zero mode and healthy long-distance Einstein exchange, and does replacing a real transverse dimension by arithmetic/tree data preserve those mechanisms? The bounded deliverable is this sourced comparison, not execution or promotion of a scientific campaign. The issue's full Stage 0–5 emergence objective remains open.

Authority is [#252](https://github.com/vantasnerdan/substrate-framework/issues/252), Neon's discovery-only scope and the owner's present assignment. InterfaceSol is delivery owner and sole writer of shared plan `emergence-p255-20261218`, initially revision `e92c3946fa7ae9edee86d83768ad82c66036c3b2f7c88eda2fb5e73aaecb156c`; template `original-physics-invention` revision `0e9292432ffbf22ed7eabf5520a1c15404c0f20859e4b6e46fe2e7807bd861ac`, item `interface`. Its `euler-consumer` label means the actual #252 observables below, not Euler fluid dynamics. No P253 checkout, job or campaign is involved.

| Node | Positive intent | Requires | Pass licenses | Does not license | Maximum verdict | Failure scope | Unlocks | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wall-decision | Resolve chirality and full exchange on the same RS2 background | RS2/Dirac imports, stated boundaries | L-wall | Substrate origin, SM gauge theory, nonlinear completion | Conditional analytic discovery | Specified thin wall/probe | comparison | established in this draft |
| tree-decision | Resolve full branching spectrum and source exchange | Explicit tree actions and counting measure | L-tree | All arithmetic/tree models refuted | Representation-scoped analytic discovery | Specified shift and graph Laplacian | comparison | established in this draft |
| comparison | Select a useful construction and expose the missing arithmetic bridge | L-wall, L-tree | L-comparison | Accepted claim or completed #252 | Discovery handoff | These two prototype families | arithmetic-bridge | established in this draft |
| arithmetic-bridge | Construct actual real Lorentzian/chiral/gravitational dynamics from arithmetic data | None earned by analogy | None | Permission to execute | Open research question | Not adjudicated | None | open, unexecuted |

## Baseline and Source Access

The checkout is `/home/administrator/substrate-p255` at `substrate-framework@14e0b08f6099698b6d117840e65f86cbe70d4efb`; initial working tree was clean. The accepted release is `v0.183.0`. Its release record separately names historical baseline `b39f392f8feee21c93a6052a5f971bc2df862779`; that is not substituted for this checkout's pin. SHA-256: `governance/releases/current.yaml` = `7b889a3c0186c0c22e698fd4ccc69e19066b8262018696cfc41e573ec2f0ffd8`; `governance/claims.yaml` = `78dbe694359739ee15f7db2b2cb1ccde7f48b5af34f6d9cd451282732dd08983`; `memory-templates/campaign-proposal.md` = `bc5dcc519ff252debc07bfcf3207075e649d52f0b000bd419098196b5c483984`. No migration unit is being imported or edited.

Relevant canon was read at its statement, not inferred from labels: C-LOR-001/002 assume Minkowski metrics and establish orbit/little-algebra identities, not an emergent cone or physical spin representation. C-CHI-001/002 establish conditional O(4)/SU(2) coordinate/Hessian identities, not trapped Weyl particles. C-GRV-001 retains an independent inverse-coupling baseline; C-IGR-001..004 and C-GRV-002 retain operator, regulator, sign and normalization premises and do not supply sourced Einstein dynamics. They cannot be cited as a derivation of the bulk action used here. No reusable numerical source module is required for the exact arguments below; governance.py's proposal validator is consumed only for record validation. Memory search for P255/dividing interface/Weinberg–Witten/brane world/tree boundary returned no prior entry.

| Source | Access | Actual use/exposure |
| --- | --- | --- |
| Randall–Sundrum, *An Alternative to Compactification* (1999), [hep-th/9906064](https://arxiv.org/pdf/hep-th/9906064) | Open PDF read, pp. 3–6, eqs. (3)–(16) | Einstein action, tuning, bound graviton, two-sided extension including odd modes, gapless KK continuum |
| Garriga–Tanaka, *Gravity in the Randall-Sundrum Brane World* (2000), [hep-th/9911055v4](https://arxiv.org/html/hep-th/9911055v4) | Open text read, eqs. (1)–(26) | Junction, bending constraint, complete trace coefficient, static metric correction |
| Bajc–Gabadadze, *Localization of Matter and Cosmological Constant on a Brane in Anti de Sitter Space* (1999), [hep-th/9912232v1](https://arxiv.org/html/hep-th/9912232v1#S2.SS3) | Open text read, §2, especially eqs. (19)–(25) and following norm | Positive-tension warp alone does not trap a massless fermion; odd Yukawa mass is needed. Their H=2k gives M>H/4=k/2 |
| Kaplan, *A Method for Simulating Chiral Fermions on the Lattice* (1992), [hep-lat/9206013v1](https://arxiv.org/html/hep-lat/9206013v1) | Open text read | Continuum first-order zero-mode equations; Wilson/doubler distinction, finite-volume antiwall and anomaly inflow |
| Weinberg–Witten, *Limits on Massless Particles*, Phys. Lett. B96 (1980) 59–62, [DOI](https://doi.org/10.1016/0370-2693(80)90212-9) | Publisher abstract via [INSPIRE](https://inspirehep.net/api/literature/154422); KEK full text request rejected, publisher full text 403 | Published theorem statement imported, no new audit of its proof. Applies to elementary as well as composite particles |
| Gubser, *A p-adic version of AdS/CFT* (2017), [1705.00373v1](https://arxiv.org/html/1705.00373v1) | Open text read, §§2–3, eqs. (13),(16)–(23) | Actual tree boundary, chosen scalar action, local product formula; no real-spacetime dictionary |
| Gubser–Jepsen–Trundy, *Spin in p-adic AdS/CFT* (2019), [1811.02538v2](https://arxiv.org/html/1811.02538v2) | Open text read, §§1–3 | Sign characters, added Grassmann fields and line-graph link phases; not 3+1D Weyl chirality. Introduction explicitly calls prior edge gravity scalar |
| Gubser et al., *Edge length dynamics on graphs with applications to p-adic AdS/CFT* (2016), [1612.09580v1](https://arxiv.org/html/1612.09580v1) | Open text read, §§1–3, eqs. (1)–(3),(19)–(28) | Non-unique Euclidean curvature/edge dynamics, explicit boundary term; not a conserved 4D tensor-exchange derivation |
| Qu–Gao, *The boundary theory of a spinor field theory on the Bruhat-Tits tree* (2020), [1910.09397v2](https://arxiv.org/html/1910.09397v2) | TreeSources evidence directly consumed; owner also read §2 eqs. (3)–(11) | Chosen decaying continuation and boundary-source rescaling precede nonlocal Vladimirov boundary action |
| Le Blanc, *Framed shtukas over Spec Z and the Riemann hypothesis* (2026), [2612.03103v1](https://hexagonmath.org/pdf/2612.03103v1) | TreeSources primary-source extraction consumed; owner read pp. 2–3 | Authored relative Definition 1.2 only; no RH, tensor bound or absolute-shtuka theorem imported |
| Le Blanc, *Arakelov geometry and global shtukas over Spec Z* (2026), [2612.03516v1](https://hexagonmath.org/pdf/2612.03516v1) | TreeSources extraction consumed; owner read pp. 3–7 | Formal multiplicative-group modification/frame definition and explicit open absolute/infinity construction |

TreeSources supplied read-only primary-source grounding, not an independent review of this physics derivation. Literature and candidate suggestions were already exposed during discovery: there is no blinded or preregistered prediction here. The two manuscript definitions above can motivate a toy without relying on their unverified headline claims or the issue's reports about formal RH/abc artifacts.

## Invariants, Imports and Candidate Universe

Both comparisons use units c=ℏ=1, mostly-plus real metric η=(-,+,+,+), positive physical kinetic norms and conserved external 4D sources, p_μT^{μν}=0. Restore c by x⁰=ct; no measured constant is fitted. Define s=|p⃗|²−(ω+i0)²; the written spectral formulas are also evaluated at Euclidean s>0 without asserting an arithmetic Wick continuation. Write X=T_{μν}T'^{μν} and Y=TT'. The Einstein target is an isolated positive massless spin-2 pole C(X−Y/2)/s, not merely a TT solution or a scalar 1/r force. Massive healthy Fierz–Pauli exchange has X−Y/3; its helicity-zero contribution is physical, not a ghost simply because this differs from Einstein.

| Family | Why in scope | Concepts and assumptions/parameters | Coverage strategy |
| --- | --- | --- | --- |
| A: real two-sided dividing wall | Established mechanism that can join both observables | Positive-tension RS2; k,M₅,m>0; entire transverse line; odd mass probe | Weighted fermion norm, both chiralities, full junction/bending exchange, KK sectors |
| B: branching tree boundary | Tests whether a local-comparison/shift analogy retains the mechanism | q=p≥2 rooted tree, counting norm, t,μ,M>0, 0<r<1 | Full nonradial shift decomposition; positive graph stiffness; all conserved-source polarizations |
| Open alternatives | Preserve, rather than exhaust, the frontier | Weighted trees, defect potentials, finite-rank modifications, line graphs, dynamical smooth walls, nonlinear arithmetic-to-real maps | Each changes stated hypotheses and needs its own construction; none executed |

An oriented auxiliary dimension, a supplied spinor, an Einstein action and a Lorentzian cone are explicit imports, not conclusions about the substrate. The tree is not a chiral projection: both L and R fields are retained. No quotient to the radial subspace is used in the physical verdict. The owner's P254 handoff offers no license for an exact real 3+1D or 4+1D cone: its supplied-cone and acoustic-IR results are not imported here.

## Discovery and Candidate Choice

The decisive tension is that geometric partition alone neither fixes the fermion kinetic norm nor constructs tensor gauge constraints. An apparently favorable radial tree recurrence can hide infinitely many angular channels, while a TT graviton can hide the wrong traceful-source response.

A survives as a conditional benchmark: the same k works with m>k/2 and M₅³>0; m=k is one witness. It localizes a chiral probe and inherited bulk gravity simultaneously. B supplies a genuine branching calculation, not a renamed half-line: at q=2,r=1/2 it has unpaired chiral zero modes but infinitely many species, and its explicitly supplied healthy spin-2 completion has a mass gap rather than an Einstein pole. This selects A for a future controlled wall benchmark and identifies finite multiplicity plus a physical tensor/cone dictionary as missing ingredients for an arithmetic route. It does not select A as a derivation of emergence.

### Arithmetic dictionary: a motivation, not an identification

The current relative manuscript definitions must be kept distinct from the toy operators. In Le Blanc Definition 1.2, U=Spec ℤ[[Z,Y]], ψ_n*Z=Zⁿ and ψ_n*(1−Y)=(1−Y)ⁿ. A bundle with rational frame and marked divisors has meromorphic comparisons τ_n:ψ_n*M⇢M, satisfying τ_mn=τ_m∘ψ_m*τ_n and invertible away from marked divisors/pullbacks. For d_F=F(Z)/(1−Y)−1, the comparison ψ_n*d_F/d_F has divisor ψ_n*Γ_F−Γ_F. This is explicitly a relative construction, not the proposed absolute theory.

The second manuscript uses h=q_ar−1, ψ_s(q_ar)=q_ar^s, P_p=(q_ar^p−1)/(q_ar−1), comparisons invertible off P_p=0, det ideal (P_p^{k_p}), and frame M/hM≅E with specified support/compatibility. Here q_ar is a formal variable, NOT the tree branching number q. A frame is additional arithmetic data, not a boundary condition that produces real spacetime.

| Arithmetic/literature object | Toy counterpart chosen here | What transfers | Missing/non-transferring content |
| --- | --- | --- | --- |
| Local lattice modification / relative position | Neighboring resolution cells joined by an oriented tree edge | Discrete adjacency can organize local comparisons | No functor from these framed systems to this tree/action is constructed |
| Prime p; nested p-adic balls | q=p children per ball; rooted component of the Bruhat–Tits tree | Combinatorial p-branching; its end space is ℤ_p | Full regular tree has boundary P¹(ℚ_p), not ℝ³ or real place v=∞ |
| Frobenius/power comparison | Normalized branching shift V | An explicitly declared semigroup/scale analogy | V is a complex Hilbert-space isometry; τ_p is semilinear arithmetic data. They are not the same map |
| Frame / marked divisor | Chosen root defect and normalization | Both require specified auxiliary data | No canonical chirality sign, kinetic metric, causal time or brane tension follows |
| p-derivation / Witt jets / product formula | No dynamical counterpart assigned | Potential discrete labels/compatibility constraints | No spin connection, stress tensor, Einstein action or Lorentzian principal symbol supplied |
| Archimedean place | An external copy of real Minkowski M⁴ in B | A deliberate test arena | The projective point ∞ in P¹(ℚ_p) is not the archimedean place of ℚ |

Qu–Gao's chosen continuation Φ_child=p^(−Δ)Φ_parent and boundary regularity are meaningful extra physics/mathematics; Frobenius alone does not select them. Eliminating bulk scalar/Grassmann variables yields a nonlocal p-adic boundary operator, not automatically a hyperbolic Weyl or Einstein operator. A formal product formula on nonzero rational numbers is not an equation of motion for a real metric.

## Claim Delta and Consumer Payoff

No claims are proposed, challenged, promoted or edited: `claims_proposed: []`. P255 was absent from the scoped proposal/memory inventory; no C-* identifier is reserved. Existing C-CHI/C-LOR/C-IGR qualifications remain unchanged. The consumer is #252's interface design: a counterexample to “an interface automatically earns chirality and GR,” together with a concrete shared-background conditional example showing which additional ingredients actually suffice. This is neither a universal no-go nor a solution of #252.

## Analytic Construction and Numerical Remainder

The following are hand derivations at exploratory scope, using complete source contractions where the target needs them; no production computation, scientific verifier or numerical enclosure is claimed.

### A. One two-sided RS2 background, with an odd mass probe

Let y∈ℝ, a(y)=exp(−k|y|), ds²=a²η_{μν}dx^μdx^ν+dy². Use

S_g=(M₅³/2)∫√−g(R−2Λ₅)d⁵x−τ∫√−γd⁴x + the usual junction/boundary terms,
Λ₅=−6k², τ=6M₅³k, M₅³>0.

These are the bulk Einstein action and tuned positive brane tension, not derived elasticity. The two sides are independent noncompact regions related by the background reflection; they are not identified by a fermionic orbifold projection. Regular/retarded conditions at the AdS horizons and a single brane define the linear problem. A source at y=0 excites the even gravitational channel; odd bulk modes are retained and vanish at that source.

**Fermion and its actual norm.** Supply a 5D Dirac probe with m₅(y)=m sgn(y), interpreted as a thin Yukawa mass defect tied to the wall. At Ψ=0 it adds no background stress. This is not a derivation of the scalar kink or its backreaction. With Ψ=a^(−2)[χ_+(x)f_+(y)+χ_−(x)f_−(y)] and massless 4D Weyl fields, label chirality so the transverse equations are

(∂_y+m₅)f_+=0, (−∂_y+m₅)f_−=0.

Hence f_+=N exp(−m|y|), f_−∝exp(+m|y|). The 4D kinetic coefficient is the positive action norm

‖f‖²=∫_ℝ dy a^(−1)|f|²,
‖f_+‖²=2N²/(2m−k), N=√[(2m−k)/2], valid exactly when m>k/2.

For m>0 the opposite chirality is nonnormalizable. At m=k/2 the norm diverges; m=0 traps neither chirality despite the gravitational wall. Reversing the mass defect reverses the surviving chirality. Thus the entire-line problem has exactly one normalizable Weyl zero profile per supplied bulk Dirac species, with no boundary chirality projector. Continuity across the step follows from the first-order equation. The Schrödinger fermion potentials decay as 1/z² in conformal z, so the continuum is gapless: this is a normalizable zero mode, not a demonstrated gapped autonomous chiral EFT.

A finite periodic fifth direction requires an antiwall and its opposite-handed mode; a finite interval requires explicit boundary conditions and can carry a mirror. Infinite norm excludes a mirror from the single-wall Hilbert space, not from a finite regulator or from anomaly accounting. A charged Weyl sector further requires anomaly cancellation or Callan–Harvey inflow and localized gauge dynamics. A free/neutral probe does not furnish an SM generation.

**Graviton spectrum and full exchange.** Set z=sgn(y)(exp(k|y|)−1)/k. The canonically normalized tensor operator is

H_g=−∂_z²+15k²/[4(1+k|z|)²]−3kδ(z)=Q†Q,
Q=∂_z−(3/2)∂_z log a.

Its junction domain includes the delta jump. u₀(z)=√k(1+k|z|)^(−3/2) has unit norm because ∫dz a³=∫dy a²=1/k. Thus M₄²=M₅³/k and G₄=1/(8πM₄²)>0. The remaining tensor spectrum is a positive-norm continuum m_KK²≥0; odd tensor states have no wall-source overlap. Factorization excludes tensor tachyons, but the following constraint calculation, not this TT fact alone, fixes the traceful response.

With κ₅²=M₅^(−3), Garriga–Tanaka's bending variable satisfies □₄ξ=κ₅²T/6. Up to source-longitudinal gauge terms, their wall-restored metric is

h̄_{μν}=−2κ₅²k □₄^(−1)(T_{μν}−η_{μν}T/3)+2kη_{μν}ξ+KK
        =−2κ₅²k □₄^(−1)(T_{μν}−η_{μν}T/2)+KK.

The trace contribution from the first term is +(2/3)κ₅²kη□^(−1)T; bending adds +(1/3)κ₅²kη□^(−1)T. Contracting with a second conserved source removes longitudinal terms. With the common exchange normalization fixed by this action,

A_A(s)= [k/M₅³] (X−Y/2)/s
       + [1/M₅³]∫₀^∞dm_KK ρ(m_KK)(X−Y/3)/(s+m_KK²),  ρ≥0.

The isolated pole therefore has Einstein trace coefficient −1/2 and positive physical helicity-two residue. The negative trace coefficient is a constraint/polarization structure, not a negative-norm scalar. Bending is not an independent propagating ghost/radion; the standard single-brane regular problem has no additional normalizable scalar/vector pole coupled to these conserved brane sources. KK modes have five healthy massive polarizations, including helicity zero; they remain present and generate non-Einstein corrections away from the infrared. A second brane would introduce radion physics and change this conclusion.

For static weak brane sources, r≫k^(−1), the sourced metric is

h̄₀₀=2G₄M_s/r[1+2/(3k²r²)+…],
h̄_ij=2G₄M_sδ_ij/r[1+1/(3k²r²)+…].

Thus the leading potential is −G₄M_s/r and γ_PPN→1, giving the leading Einstein light deflection; the quoted KK coefficients are for delta-supported brane sources, not silently reused for a finite-width fermion density. Omitting bending leaves −1/3; after calibrating the Newton force, a traceless light probe would see only 3/4 of Einstein's leading bending. This is the exposing consumer that a TT-only comparison misses.

**Joined, but conditional.** k>0, M₅³>0, m=k give both conclusions on this SAME background; τ and Λ₅ are then the displayed tuned values. Normalized trapped matter couples to the dimensionless zero-mode metric universally through its kinetic norm. The full exchange above additionally tests arbitrary traceful conserved wall sources; a lone classical massless Weyl stress is traceless and would not expose the wrong trace coefficient. Finite-width source corrections, a dynamical smooth kink, its scalar stability and a self-consistent backreacted Einstein–Dirac–gauge theory are not established. No scalar instability of an unconstructed kink is hidden under the single-brane result.

### B. A genuinely branching boundary prototype and its nonradial sectors

Let T_q^+ be an infinite rooted q-ary tree, q=p≥2: the root o has q children, every other vertex has one parent and q children. This is a rooted ball-resolution component obtained by cutting an edge of the regular Bruhat–Tits tree; its ends are ℤ_p. It is not the full homogeneous regular tree and not a real codimension-one hypersurface. Attach an EXTERNALLY SUPPLIED M⁴ with the same η to each vertex. The physical internal norm is ℓ²(vertices, counting measure), not a radial norm with multiplicities discarded.

Define (Vf)(o)=0 and (Vf)(v)=q^(−1/2)f(parent(v)). Then V†f(v)=q^(−1/2)Σ_children f(child), V†V=I. Supply L/R 4D Weyl fields at every vertex with positive diagonal kinetic terms and Hermitian mass action −(χ̄_R Dχ_L+h.c.), where

D=t(V†−rI), D†=t(V−rI),  t>0, 0<r<1.

This is a local parent/children comparison plus an on-site defect parameter, not an identified Frobenius operator. The paired internal mass operator is [[0,D†],[D,0]], so all nonzero singular masses pair the two chiralities; neither chirality was deleted.

**All zero modes, not just the radial one.** W=ker V† contains e_o and the q−1 independent sibling-difference vectors at EVERY parent. These have mutually disjoint level/support choices yielding an infinite orthonormal family. V is a pure isometry: ∩_n ran Vⁿ={0}, since a vector in ran Vⁿ vanishes at depths<n. Its orthogonal decomposition is ℓ²=⊕_{n≥0}VⁿW. For each unit w∈W,

f_w=√(1−r²) Σ_{n≥0} rⁿ Vⁿw,
Df_w=0, ‖f_w‖=1.

Conversely writing f=ΣVⁿw_n in Df=0 gives w_{n+1}=rw_n, so these are ALL L zero modes. D†g=0 would give Vg=rg and ‖g‖=r‖g‖, hence g=0. The full prototype has normalizable unpaired Weyl modes, but infinitely many, including angular/nonradial modes localized to subtrees. The radial restriction w=e_o falsely reports a unique species. D is not Fredholm here; no finite index/generation count is earned. At r≥1 there is no normalizable zero mode; reversing D and D† reverses the chirality.

On a finite-depth tree with both chiralities at every vertex, V_N is nilpotent and D_N has det D_N=(−tr)^{N_vertices}≠0 for r≠0. There is no exact unpaired zero mode; small singular values pair with modes near the outer boundary. At r=0 finite square-matrix kernels have equal dimensions. The missing mirrors in the infinite model are therefore boundary-at-infinity/Hilbert-space effects, not a finite-regulator proof of a chiral gauge theory. The numerous modes with zero root value are still physical even when a root-only source cannot see them.

**An explicit full-tensor completion and its verdict.** The cited Euclidean scalar/edge-gravity models by themselves have no 4D stress tensor coupling, causal cone or tensor gauge constraints, so their Lorentzian spin-two exchange is UNDEFINED, not zero and not verified. To make the comparison falsifiable rather than stop at this absence, add a stated quadratic 4D spin-two action on the SAME T_q^+×M⁴ background. Give every vertex the positive linearized Einstein kinetic action with common coefficient M²>0, and every undirected edge the Fierz–Pauli mass term

−(M²μ²/8)∫d⁴x [(h_v−h_w)_{μν}(h_v−h_w)^{μν}−(h_v−h_w)²],  μ>0,

with source coupling +(1/2)∫h_o^{μν}T_{μν}. The internal mass-squared matrix is μ²L, L=graph degree−adjacency, fixed by Σ_edges|f_child−f_parent|². This supplies tensor dynamics by hand, exactly as A supplies bulk Einstein gravity; it is not claimed to follow from the arithmetic manuscripts or the Euclidean edge model.

For a finitely supported complex f, use

|b−a|²≥(1−α)|a|²+(1−α^(−1))|b|², α=q^(−1/2).

Summing over every parent-child edge gives the full-space bound

⟨f,Lf⟩≥(√q−1)²‖f‖²+(√q−1)|f(o)|².

The identity extends by density to ℓ², since bounded degree makes L bounded self-adjoint. In particular no normalizable zero mode exists and every mass obeys m²≥μ²(√q−1)²>0. Constant f formally solves Lf=0 but has infinite norm. This bound includes every nonradial sector, not merely a radial Jacobi calculation.

Spectral diagonalization yields ordinary massive Fierz–Pauli fields with five positive-norm polarizations. For a root source, dρ_o(λ)=d⟨e_o,E_L(λ)e_o⟩≥0 and ∫dρ_o=1, so

A_B(s)=M^(−2)∫dρ_o(λ) (X−Y/3)/(s+μ²λ), λ≥(√q−1)².

There is NO 1/s pole, no Einstein −1/2 residue, and no long-distance 1/r force; the static response has at least the Yukawa factor exp[−μ(√q−1)r]/r. It is healthy as an explicitly tuned quadratic massive theory: no tachyon, no sixth scalar ghost, positive physical residues. It fails the Einstein target. Nonlinear Boulware–Deser freedom is not asserted. Replacing the Fierz–Pauli relative trace coefficient by a generic one would add a scalar ghost, illustrating why copying a scalar graph Green function with tensor indices is insufficient.

A finite free-boundary graph has a constant zero eigenvector, but its root-source pole weight is 1/N_vertices→0; the cutoff also changes boundary spectra. Its massless pole is not evidence for a nonzero infinite-tree pole. Taking q=1 destroys the spectral gap but merely returns a half-line with no normalizable constant graviton; deleting the branching does not derive arithmetic physics. Changing measures, adding boundary kinetic terms or tuning L to D†D can change this verdict; the last choice inherits infinitely many zero tensor profiles and still imports its 4D gauge structure. These are alternative constructions, not repairs that the present proof already licenses.

### What actually avoids Weinberg–Witten and Nielsen–Ninomiya

The spin-two Weinberg–Witten hypothesis is a Lorentz-covariant conserved energy-momentum tensor whose charge acts nontrivially on massless j>1 one-particle states, with the requisite covariant physical matrix elements/forward limit. It is not the assertion that the observed universe must be the entire homogeneous bulk; it applies to elementary and composite states. In a diffeomorphism-invariant Einstein theory there is no local gauge-invariant Lorentz-covariant gravitational stress tensor of this kind. A imports precisely that gravitational gauge structure; it does not generate a forbidden composite graviton in an otherwise ordinary fixed-background 4D theory. A real wall alone would not remove the hypothesis. B's bare arithmetic/tree models lack the real Poincaré/helicity/stress dictionary needed even to apply the theorem, while its explicit completion imports gauge structure and has only massive modes. Dropping Lorentz symmetry to evade a theorem would leave #252's Lorentz target unsolved.

Nielsen–Ninomiya concerns specified local/Hermitian/translational lattice and chiral assumptions, often encoded by a compact Brillouin zone and net chirality cancellation. “Our world is the whole bulk” is not its hypothesis either. A uses an inhomogeneous extra direction and noncompact boundary conditions; Kaplan's lattice realization additionally needs a Wilson regulator and mirror/inflow accounting. B has a root, branching/non-translation-invariant directions and an infinite-dimensional defect space. Neither supplies an anomaly-free interacting chiral gauge theory simply by counting a zero profile.

### Analytic-closure receipt

Objects are the prescribed RS2 thin-brane/probe and the prescribed counting-measure tree with L/R and quadratic tensor fields. The ensemble is linear modes and exchange around Ψ=h=0, not a thermodynamic phase transition. Admissible spaces include both continuum chiralities, the tensor junction/horizon conditions and all ℓ² tree sectors; normalizability is always from the action. A's full traceful source contraction uses its brane displacement constraint; B's uses massive Fierz–Pauli constraints. The source observables are the isolated s=0 pole, its trace coefficient/residue, extra polarizations, and the chiral kernel/cokernel. No discretization, fit or precision choice remains to decide these analytic prototype verdicts. The irreducible parent remainder is an actual arithmetic-to-real Lorentzian field/action map satisfying both observables without supplying them. No finite simulation of these already decided models could supply that map.

## Implementation and Exposing Oracle

Only this memory entry and `proposals/P255-dividing-interface/proposal.yaml` are written; no code/API/campaign/registry change is authorized. The decisive exposing variations are analytic: remove m or take m≤k/2 (fermion fails while RS2 gravity survives); omit bending (trace becomes −1/3); restore tree sibling differences (single mode becomes infinite); use the full graph kinetic norm (formal constant graviton becomes nonnormalizable). These are displayed derivations, not claims of an executed mutation suite. New claim-bearing numerics, verifier code, SM/gauge construction, a smooth dynamical wall, nonlinear gravity and empirical predictions require a separately authorized proposal/preregistration.

Record validation is scoped to the two records using the installed `/home/administrator/substrate-framework/.venv/bin/python`, the existing `substrate_framework.governance.validate_proposal`, and `memory validate --base /home/administrator/substrate-p255 /home/administrator/substrate-p255/memory/marvin/proposals/P255-dividing-interface.md`. Record checks establish schema/frontmatter/alignment only, not the physics. Their command/result receipt is supplied with the handoff and shared-plan evidence; no software/scientific suite is commissioned.

## Supervised Execution and Continuation

TreeSources' read-only evidence was integrated directly; InterfaceSol derived the wall norm, source trace accounting and full tree arguments. This is author self-review with literature grounding, not independent scientific acceptance. No computation, extra reviewer or execution gate is needed to decide this discovery comparison.

| Attempt | Obligation/route | Verdict/scope | Earned/next constructions | Repair | Representation | Alternative | Remaining |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A-analytic | wall-decision | Established conditionally as stated in this draft | Same background supports one Weyl zero profile and Einstein pole | Odd Yukawa mass, not warp alone | Full source/bending instead of TT only | Smooth dynamical wall remains open | Cone, action, tuning and matter species supplied |
| B-analytic | tree-decision | Unique-species/Einstein target refuted for these operators; healthy massive completion explicit | Infinite chiral multiplicity and tensor mass-gap obstruction | Extra geometry/weights may change class | Full shift multiplicity, not radial-only | Finite-rank defects/weighted trees remain open | Arithmetic/real map absent |

## In-Scope Repairs and Review

The draft explicitly repairs four overstatements in the architecture motivation: a wall does not automatically trap fermions in a warped kinetic norm; tree “spin” is not 4D Weyl chirality; a TT graviton/scalar graph propagator is not traceful Einstein exchange; and neither classic no-go theorem has “homogeneous full bulk” as its defining hypothesis. No accepted canon is altered. The repaired statements are conditional source-derived comparisons with displayed assumptions. The actual consumer, not an assertion tally, determines each verdict.

## Completion or Continuation

The requested discovery handoff is complete when the two aligned draft records pass their scoped record checks and the `interface` plan evidence is closed. Schema-v2 `execution_state: active`/`objective_state: active` in the manifest preserve the OPEN scientific arithmetic-bridge frontier; they confer no campaign execution authority and do not mean P255 work is running. The memory frontmatter remains active as an open proposal, not an accepted claim. The shared plan can be complete for the narrower authorized discovery deliverable without completing #252.

Decision: retain A as a known, sourced conditional benchmark; do not advertise inherited bulk Einstein gravity or an assumed Lorentz cone as emergence. Retain B's full-space counterexample as a design discriminator, not a universal arithmetic no-go. Next owner choice is whether to authorize a new concrete arithmetic-to-real action/map or a controlled smooth-wall/gauge extension. This handoff authorizes neither. No registry edit, PR, commit, push, heavy compute, live-session action or P253 restart occurred.
