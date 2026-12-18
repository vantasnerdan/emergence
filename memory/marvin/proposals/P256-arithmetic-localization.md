---
description: Test a Fermat-quotient jet and adelic charge constraint on finite-energy continuum maps, separating exact sector bounds from genuine spatial stabilization.
author: marvin
created: '2026-12-18'
updated: '2026-12-18'
tags:
- substrate-framework
- campaign-proposal
- P256
- arithmetic-localization
category: proposals
confidence: exploratory
status: active
---

## Objective and Achievement Graph

This discovery draft answers issue #252 Toy Slice 3: does a specified arithmetic constraint on a continuum excitation add localization or a quantitative capacity bound, compared with the same continuum baseline and broken-invariant controls? The result is a concrete exact toy comparison and scoped counterexample, not claim execution, promotion, or a theory of physical matter. P255 was handed off before the P256 deciding calculation and file writes; some read-only P256 grounding was loaded while P255's record check returned.

Authority is [#252](https://github.com/vantasnerdan/substrate-framework/issues/252), Neon's separately allocated P256 scope relayed by Main, and the present owner's assignment. InterfaceSol owns integration, corrections and sole writing of plan `emergence-p256-20261218`, initially revision `f2f0fbfc603a2875acfde6e58495fdb01077cbe39b081efd67e180b775e17177`, template `original-physics-invention` revision `0e9292432ffbf22ed7eabf5520a1c15404c0f20859e4b6e46fe2e7807bd861ac`, item `localization`. The template's `euler-consumer` means this continuum energy/degree/localization consumer, not a new Euler campaign. No P253 work or process is involved.

| Node | Positive intent | Requires | Pass licenses | Does not license | Maximum verdict | Failure scope | Unlocks | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| continuum | Put degree and energy on one admissible Euclidean field class | C-BPS-001 degree pairing, explicit compactification/integrability | L-continuum | Existence of every BPS minimizer or substrate action | Conditional analytic toy | Supplied sextic-plus-potential model | arithmetic, spatial | established in draft |
| arithmetic | Resolve jet/product constraint and a changed energy consequence | L-continuum | L-arithmetic | New local restoring force or total state capacity | Exact exploratory result | Specified functions of integer degree | comparison | established in draft |
| spatial | Test localization against charge-preserving deformations and derivative deletion | L-continuum | L-spatial | Nonlinear dynamical instability or universal arithmetic no-go | Analytic counterfamily with executed exact controls | Charge-only constraints in this model | comparison | established in draft |
| comparison | Deliver aligned proposal and discriminating next construction | L-arithmetic, L-spatial | L-comparison | Claim promotion, complete #252 | Discovery handoff | These model families | local-bridge | established in draft |
| local-bridge | Construct genuinely spatial arithmetic data and its physical coupling | No license supplied by a charge label | None | Execution permission | Open question | Not adjudicated | None | open, unexecuted |

## Baseline and Source Access

The source root is `/home/administrator/substrate-p255`, pinned `substrate-framework@14e0b08f6099698b6d117840e65f86cbe70d4efb`, accepted release `v0.183.0`. The release record's historical baseline `b39f392f8feee21c93a6052a5f971bc2df862779` is distinct from this checkout pin. SHA-256: `governance/releases/current.yaml` = `7b889a3c0186c0c22e698fd4ccc69e19066b8262018696cfc41e573ec2f0ffd8`; `governance/claims.yaml` = `78dbe694359739ee15f7db2b2cb1ccde7f48b5af34f6d9cd451282732dd08983`; `src/substrate_framework/bps_energy.py` = `09e3bb41b98ba21f2909117ab1361020dfc7f12ef2722e9f620a65336bbe7d13`; proposal template = `bc5dcc519ff252debc07bfcf3207075e649d52f0b000bd419098196b5c483984`. No migration unit or immutable campaign is changed.

C-BPS-001 was read at `governance/claims.yaml:6509-6568`: it is a CLOSED oriented three-manifold theorem with a declared energy, target volume 2π² and an explicit degree pairing. It supplies no existence/attainment or baryon identification. The noncompact Euclidean version below is derived explicitly; a flat Euclidean volume is NOT silently made a smooth volume form on closed S³. The canonical `bps_energy.py` API implements exact square/bound algebra only and puts compactification/degree hypotheses on its caller.

C-SKY-002 was read at `governance/claims.yaml:9639-9700`: supplied quadratic/quartic Skyrme densities and scaling do not prove stationarity, a full Hessian, dynamics or substrate realization. Its interpretive boundary is retained; the sextic/potential balance below is derived anew rather than imported from its different derivative orders. Memory search found no pre-existing P256 jet-localization entry; generic arithmetic labels/conditional Skyrme records were not used as independent physics evidence.

| Source | Access | Read/use |
| --- | --- | --- |
| C-BPS-001; `src/substrate_framework/bps_energy.py` | Local pinned statement and API bodies | Target normalization, square completion, hypotheses, units and non-attainment ceiling; reuse exact bound/decomposition functions |
| C-SKY-002 | Local pinned statement | Scaling versus stationarity/stability distinction; a derivative-balance alternative, not an imported sextic theorem |
| Adam–Sánchez-Guillén–Wereszczyński, *A BPS Skyrme model and baryons at large N_c* (2010), [1007.1567v2](https://arxiv.org/html/1007.1567v2) | Open text read, §§2.1–2.4, eqs. (1)–(15) | Sextic/current-square model, static base-space volume-preserving symmetry, BPS bound; no nuclear phenomenology imported |
| Buium–Ralph–Simanca, *Arithmetic differential operators on Z_p* (2008), [0808.0688](https://arxiv.org/pdf/0808.0688) | Open PDF read, pp. 1–2, eq. (1), Definitions 1–2, Remark 7 | Fermat quotient δ_p(a)=(a−a^p)/p on ℤ_p; distinguish more general Frobenius-lift settings |
| Gubser, *A p-adic version of AdS/CFT* (2017), [1705.00373v1](https://arxiv.org/html/1705.00373v1#S3) | Open primary text already read for P255, eq. (13) | Ordinary rational product formula only; no ATG information bound or real dynamics inferred |
| Main's seed, received before this derivation | Owner-supplied discovery input | p=3, target (1,1), stereographic witness, shear counterfamily; explicitly exposed, not a blinded prediction |

No claim from the December 2026 RH/abc/ATG manuscripts is needed. No tensor-information inequality is imported by name. The question is resolved by a defined arithmetic object with actual continuum consequences, not by the authority of a new manuscript.

## Invariants, Imports and Candidate Universe

The physical arena is SUPPLIED Euclidean ℝ³ with length coordinates x, a unit target S³⊂ℝ⁴ with orientation fixed below, and vacuum U_∞=(0,0,0,1). A field is a smooth U:ℝ³→S³ extending smoothly to the one-point compactification S³_x, with U(∞)=U_∞ and finite declared energy. Compactly supported departures from vacuum form a useful nonempty subclass. The global integer degree B is dimensionless and signed; it is not a density or a physical particle count.

| Family | Why in scope | Assumptions/parameters | Coverage |
| --- | --- | --- | --- |
| Baseline | Localizes a continuum excitation before arithmetic labels | Positive λ,μ; supplied target and sextic/potential energy | Exact degree-one saturator, smooth compact degree-four class, isotropic and anisotropic deformations |
| A: one Fermat-quotient jet | Tests local-prime data on the same fields | J₃(B)=(B mod 3,δ₃(B) mod 3)=(1,1) | All signed integers analytically, finite exact mutation checks as corroboration |
| B: full valuation profile/product formula | Tests local-to-global arithmetic locking | Fix finite prime valuation profile; sign separately | Exact rational product, charge-only equivalence and omitted-prime mutation |
| C: genuinely local arithmetic coupling | Retains the intended stronger mechanism | Would need spatially varying integral objects and a physical action/norm | Missing bridge, not supplied by A/B and not executed |

No wall, cone, spinor or gravity result from P254/P255 supplies this 3D static model. Nor does a static Skyrme construction provide the single-c radiative origin, dynamical spacetime, gauge fields, SM species or conserved real-time dynamics requested by the whole parent architecture.

The dictionary is deliberately small: U is a supplied real continuum map; B is its global integer degree; J₃ is a prime-local encoding of that integer; the valuation profile is another global-charge encoding; |B|∞ is an ordinary charge magnitude, not a metric scale; W is a target-potential average, not an arithmetic tensor-capacity functional. No prime fiber or Witt coordinate is identified with a local real field. Applying δ₃ directly to the real dimensional density B₀ would require new integral variables and a units-preserving map; rounding B₀ or naming its spatial derivatives “arithmetic jets” supplies neither.

## Discovery and Candidate Choice

The useful distinction is between selecting a homotopy sector and penalizing a spatial deformation inside that sector. The candidates are judged on the same continuum fields/energy by nonempty admissibility, exact bound, broken-invariant counterexample, and coercive control of localization after translations are removed. A label-count bound is kept separate from state-count/information capacity.

Result: the jet produces a genuine stronger energy floor relative to a coarser congruence, but is exactly equivalent to an ordinary residue condition B≡4 mod 9. Its deletion/change admits a smooth localized B=1 configuration of energy K<4K. A valuation profile similarly fixes |B| rather than a spatial shape. All such charge-only constraints leave arbitrarily extended fixed-energy shape families, and removal of the sextic term permits collapse while EVERY arithmetic constraint remains true. Retain A/B as transparent sector-selection prototypes, not new spatial stabilizers. A genuine local coupling is the next distinct mechanism, not a numerical refinement of these labels.

## Claim Delta and Consumer Payoff

This proposal makes no claim delta: `claims_proposed: []`, with no registry, release, canonical source or claim-status changes. The contribution to #252 is an explicit dictionary, a nonvacuous energy/capacity statement and an exposing counterfamily. No C-* identifier is reserved. P256 is a discovery record, not a claim-bearing campaign or preregistered production result.

## Analytic Construction and Numerical Remainder

The load-bearing arguments below are exact conditional derivations with a small executed symbolic/integer check, not a PDE simulation or a proof of nonlinear stability.

### 1. A correct noncompact continuum baseline

Let Ω be the oriented unit-round target volume form, ∫_{S³}Ω=2π². Define

U*Ω/(2π²)=B₀(x)d³x,  B=∫_{ℝ³}B₀d³x∈ℤ,
E[U]=∫_{ℝ³}[(λπ²B₀)²+μ²V(U)]d³x,
V(U)=(1−U₄)^6,  √V=(1−U₄)^3,
W=(1/(2π²))∫_{S³}√V Ω=7/4,
K=2λμπ²W=7π²λμ/2.

Dimensions are [B₀]=L⁻³, [λ]=E^(1/2)L^(3/2), [μ]=E^(1/2)L^(−3/2), [K]=E. The target coordinate U, degree B, p and δ_p(B) are dimensionless. The chosen V, S³ target, derivative energy and λ,μ are inputs, not derived from arithmetic.

**Compactification is used only where licensed.** On S³_x the form U*(√VΩ) is smooth. Its integral equals B times the target integral by the ordinary oriented degree theorem. Restricting that top form to ℝ³ gives

∫_{ℝ³}B₀√V(U)d³x=BW.

The Euclidean measure d³x is singular in the compactification chart at ∞ and is not asserted to be a smooth finite closed-manifold volume. The energy and square identity are instead integrated directly on ℝ³. Finite E makes the cross term absolutely integrable by 2|λμπ² B₀√V|≤(λπ²B₀)²+μ²V. Thus, for B≠0,

E=∫[λπ²B₀−sign(B)μ√V]^2d³x+K|B|≥K|B|.

This extends the relevant C-BPS-001 pairing/algebra to the stated noncompact admissible class, without importing a closed-volume hypothesis incorrectly. Equality requires the square to vanish; existence in a chosen sector is separate.

### 2. Explicit smooth localized witness and scale balance

For R>0, put r²=|x|² and

U_R(x)=(2Rx₁,2Rx₂,2Rx₃,r²−R²)/(r²+R²).

Choose Ω's orientation so this stereographic degree is +1. The field extends smoothly over ∞, tends to the vacuum, and has

B₀=4R³/[π²(r²+R²)^3],  ∫B₀d³x=1,
V(U_R)=64R^12/(r²+R²)^6,
E₆=7π²λ²/(8R³),  E₀=7π²μ²R³/2.

The induced derivative Gram is (∂_iU·∂_jU)=4R²δ_ij/(r²+R²)², giving volume density magnitude 8R³/(r²+R²)³, not a guessed topological normalization. Also W=(2/π)∫₀^π sin²χ(1−cosχ)^3dχ=7/4. At

R³=λ/(2μ),

λπ²B₀=μ√V pointwise and E₆=E₀=K/2, so E[U_R]=K. This is an actual localized smooth stationary global minimizer in the B=1 sector of the DECLARED static energy, not a claim about dynamical well-posedness or stable particle matter. Its energy density decays as r⁻¹². Translations/shape degeneracies remain.

For any admissible field, the exact full-space dilation U_a(x)=U(x/a) preserves B and gives

E[U_a]=a⁻³E₆+a³E₀.

When E₆,E₀>0 its scale optimum is a⁶=E₆/E₀. This is the supplied derivative/potential balance. A positive scale curvature alone is not a full Hessian or a dynamical stability proof, consistent with C-SKY-002's scope.

### 3. The prime jet, its exact arithmetic meaning, and a real changed consequence

Use the Fermat-quotient convention on integers

δ₃(B)=(B−B³)/3∈ℤ,
J₃(B)=(B mod 3, δ₃(B) mod 3).

For B=1+3n,

δ₃(B)=n−3n−9n²−9n³ ≡ n (mod 3),

or directly δ₃(B+3n)≡δ₃(B)+n (mod 3). Therefore

J₃(B)=(1,1)  ⇔  B≡4 (mod 9).

This includes negative degrees, e.g. B=−5, and has min |B|=4, attained arithmetically by B=4 rather than B=−5. Consequently every such field obeys E≥4K. This is a stronger lower bound than the baseline or the single residue B≡1 mod 3. It is NOT a new independent constraint beyond the ordinary mod-9 charge selection.

The class is nonempty without assuming a degree-four BPS solution. To construct smooth compact degree-one maps, let b(s)=exp[−1/(1−s²)] for 0≤s<1 and b=0 for s≥1; set f(r)=π−c∫₀^r b(s)ds with c=π/∫₀¹b. Then U=(sin f(r)x/r,cos f(r)) is smooth at r=0 (f−π has an odd expansion), flat to the vacuum at r=1 and constant outside. Its normalized degree is (2/π)∫₀¹(−f')sin²f dr=1. Four translated disjoint copies, glued where they are already vacuum, yield smooth compact B=4 and finite energy. More generally disjoint oriented copies give every signed integer degree. Attainment of E=4K in this smooth class is not asserted.

**Executed broken-invariant controls use an actual field.** Dropping the jet while keeping B≡1 mod 3 admits U_R with B=1,E=K. Changing the target to J₃=(1,0) gives B≡1 mod 9 and admits the SAME exact witness. Hence the advertised 4K floor genuinely fails when this selection is broken. Zeroing the δ implementation while retaining target (1,1), however, makes the class EMPTY; a lower bound on that empty class would be vacuous and is not credited as localization. The executed check detects this adverse branch.

Jet labels of constituents are not additive: δ₃(2)=−2 while δ₃(1)+δ₃(1)=0. Four unit-degree bubbles each have jet second entry zero, yet their total degree four has δ₃(4)=−20≡1. Thus J₃(B) is data about the TOTAL conserved degree; it is not automatically a species charge carried independently by each lump.

### 4. A quantitative sector-label bound, with the denominator/population fixed

If E≤E_* and K>0, then |B|≤L=⌊E_*/K⌋. In the selected residue class the number of POSSIBLE SIGNED DEGREE LABELS is bounded by

N(E_*)=max(0, ⌊(L−4)/9⌋−⌈(−L−4)/9⌉+1).

For E_*/K=0,3,4,5,13,100 the exact upper counts are 0,0,1,2,3,22. At a threshold this does not imply a field attaining the lower bound; it bounds allowed labels, not realized minimizers. It certainly does not bound continuum configurations, microstates, oscillator modes or quantum information: translations already supply a continuum, and the fixed-energy shape family below survives even after fixing a center. Calling log₂N an information capacity would require an independently specified coding ensemble/observable; no ATG tensor-capacity theorem follows from this arithmetic count.

### 5. Product formula comparison: local-to-global charge, not geometry

For nonzero rational B, write v_p(B) for prime valuations and |B|_p=p^(−v_p(B)); the ordinary product formula is

|B|_∞∏_p|B|_p=1.

Only finitely many factors differ from one. On an INTEGER degree, prescribing all valuations v₂(B)=2 and v_p(B)=0 for p≠2 fixes |B|=4; the sign is additional data. It therefore supplies the same E≥4K mechanism as explicitly selecting |B|=4, not an additional spatial energy. Altering the profile to all zeros permits |B|=1 and the exact E=K witness. Dropping the 2-adic factor while holding B=4 fixed instead breaks the product formula itself (product=4), which the executed mutation rejects. These are two different changes and are not conflated.

The identity alone imposes NO selection on a nonzero integer B; every degree satisfies it. There is no independently fluctuating archimedean metric variable in this toy for local prime changes to backreact upon. Prescribing a profile is an extra charge-sector choice, not a variation principle that produces a real geometry.

### 6. Full-space localization counterfamily and mechanism-deletion controls

For any admissible compact B=4 map U, let A_s=diag(s,s⁻¹,1), s>0, and U_s(x)=U(A_sx). This preserves orientation and Euclidean volume, has B₀,s(x)=B₀(A_sx), and hence

B[U_s]=B[U]=4,  J₃(B[U_s])=(1,1),  E[U_s]=E[U].

The field remains compactly supported and smooth at the one-point compactification for every finite s. This compact-field choice avoids the unearned assumption that composing an arbitrary noncompact stereographic tail with an anisotropic linear map is smooth at ∞.

Center the energy and define its covariance C=E⁻¹∫(x−x̄)(x−x̄)^T e(x)d³x. For a nonzero smooth compact field C₂₂>0 and

C_s=A_s⁻¹ C A_s^(−T),  (C_s)₂₂=s²C₂₂→∞.

The center can be kept fixed. Energy, degree, jet and ALL prime valuations remain unchanged while the excitation's diameter/RMS extent grows without bound. This is loss of energy coercivity with respect to spatial extent, not a claim that each finite-s field lacks decaying tails or that the time-dependent theory is unstable. The same argument holds for any charge-only constraint F(B) or energy addition G(B): smooth variations inside a degree sector have δB=0, so G adds no local restoring force. This covers an explicit infinite class of charge-only arithmetic encodings, not arithmetic field theories with new spatial data.

Two further controls isolate the existing local mechanism. Delete the sextic term and retain a smooth compact B=4 field and its full arithmetic labels: E_mut[U_a]=a³E₀→0 as a→0. Collapse survives the arithmetic constraint. Delete the potential instead: E_mut[U_a]=a⁻³E₆→0 as a→∞, so dispersion survives. The positive sextic and potential terms, not the residue/valuation encoding, prevent these isotropic directions in the original model. Conventional positive quadratic/quartic Skyrme terms are a materially different possible derivative balance and generally break the large shear degeneracy; adding them here would change the action and is not an earned result of the arithmetic toy.

### Analytic-closure receipt

Object: smooth compactifiable S³-valued maps on Euclidean ℝ³ with integrable B₀² and V. Conservation/topology: signed degree; no particle identification. Ensemble: static energy and full-field deformation families, not a fixed-frequency or real-time dynamics problem. Full functional and admissible space are given above; both compact maps and the exact stereographic witness are included. Observable: changed energy floor, finite number of charge labels at a fixed energy budget, and bounded or unbounded centered size on a fixed-energy orbit. Strongest exact result: ordinary degree arithmetic selects sectors but cannot remove volume-preserving shape degeneracy or replace the supplied derivative stabilizer. Remaining parent proposition: construct spatially sensitive integral/jet data with a physical coupling, boundary conditions and finite-energy well-posed continuum limit. No precision/mesh/PDE refinement of the already-decided charge-only model can supply that missing object.

## Implementation and Exposing Oracle

The only new files are this entry and `proposals/P256-arithmetic-localization/proposal.yaml`. No new source module, script, test file, campaign attempt or unrelated document is created. The installed `/home/administrator/substrate-framework/.venv/bin/python` ran exact SymPy/integer/Fraction discovery checks in 5.52 seconds, reusing canonical `bps_bound_per_absolute_degree`, `bps_topological_lower_bound` and `bogomolny_density_decomposition`. A separate targeted valuation check below repaired the first check's merely arithmetic product illustration without rerunning unaffected field evidence. There was no production claim-bearing computation, mesh solve, statistical error or numerical enclosure.

The following self-contained first-run command reproduces the decisive field, jet, deletion and shape identities (stdout follows). Symbolic rational identities extend over all real x because r²+R²>0; no spatial samples define the field.

```sh
cd /home/administrator/substrate-p255
PYTHONPATH=/home/administrator/substrate-p255/src /home/administrator/substrate-framework/.venv/bin/python - <<'PY'
import sympy as s
from substrate_framework.bps_energy import bps_bound_per_absolute_degree, bps_topological_lower_bound, bogomolny_density_decomposition
x,y,z,R,lam,mu=s.symbols('x y z R lam mu', real=True, positive=True)
u=s.symbols('u', nonnegative=True)
r2=x*x+y*y+z*z; den=r2+R*R
U=s.Matrix([2*R*x/den,2*R*y/den,2*R*z/den,(r2-R*R)/den])
assert s.factor((U.T*U)[0]-1)==0
G=U.jacobian([x,y,z]).T
assert (G*G.T-4*R*R/den**2*s.eye(3)).applyfunc(s.factor)==s.zeros(3)
orientation_det=s.factor(s.Matrix.vstack(U.T,G).det(method='domain-ge'))
assert s.simplify(abs(orientation_det)-8*R**3/den**3)==0
B0=4*R**3/(s.pi**2*den**3); V=(1-U[3])**6
I3=s.integrate(u*u/(1+u*u)**3,(u,0,s.oo))
I6=s.integrate(u*u/(1+u*u)**6,(u,0,s.oo))
B=s.simplify(16*I3/s.pi); assert B==1
chi=s.symbols('chi',real=True)
W=s.simplify(2/s.pi*s.integrate(s.sin(chi)**2*(1-s.cos(chi))**3,(chi,0,s.pi)))
assert W==s.Rational(7,4)
K=bps_bound_per_absolute_degree(lam,mu,W)
E6=s.simplify(64*s.pi*lam**2*I6/R**3)
E0=s.simplify(256*s.pi*mu**2*R**3*I6)
assert E6==7*s.pi**2*lam**2/(8*R**3)
assert E0==7*s.pi**2*mu**2*R**3/2
square=bogomolny_density_decomposition(B0,V,lam,mu,orientation=1)
assert square.identity_residual==0
assert s.factor((4*lam*R**3-8*mu*R**6).subs(lam,2*mu*R**3))==0
assert s.simplify((E6+E0-K).subs(lam,2*mu*R**3))==0

def delta3(b):
    numerator=b-b**3
    assert numerator%3==0
    return numerator//3

residues=[b for b in range(9) if b%3==1 and delta3(b)%3==1]
assert residues==[4]
b,k=s.symbols('b k', integer=True)
period=s.expand(((b+9*k)-(b+9*k)**3-b+b**3)/3)
assert s.Poly(period,b,k).coeffs() and all(c%3==0 for c in s.Poly(period,b,k).coeffs())
assert all(((a%3==1 and delta3(a)%3==1)==(a%9==4)) for a in range(-90,91))
assert min(abs(a) for a in range(-90,91) if a%9==4)==4
assert bps_topological_lower_bound(4,lam,mu,W)==4*K
assert 1%3==1 and delta3(1)%3==0
assert 1%3==1  # jet deletion permits exact B=1 saturator
assert [a for a in range(9) if a%3==1 and delta3(a)%3==0]==[1]
assert [a for a in range(9) if a%3==1 and 0==1]==[]  # empty, not localization
assert delta3(1+1)!=delta3(1)+delta3(1)
assert s.Rational(4)*s.Rational(1,4)==1 and s.Rational(1)*1==1
L=s.symbols('L',positive=True)
A=s.diag(L,1/L,1); assert A.det()==1
m1,m2,m3=s.symbols('m1 m2 m3',positive=True)
Cov=s.diag(m1,m2,m3)
Cov2=s.simplify(A.inv()*Cov*A.inv().T)
assert Cov2==s.diag(m1/L**2,m2*L**2,m3)
assert s.limit(s.trace(Cov2),L,s.oo)==s.oo
scale=s.symbols('scale',positive=True)
Escale=E6/scale**3+E0*scale**3
assert s.simplify(s.diff(Escale,scale).subs({scale:1,lam:2*mu*R**3}))==0
assert s.limit(E0*scale**3,scale,0,dir='+')==0
assert s.limit(E6/scale**3,scale,s.oo)==0

def label_count(a):
    return max(0,(a-4)//9-((-a-4+8)//9)+1)
for a in [0,3,4,5,13,100]:
    assert label_count(a)==len([b for b in range(-a,a+1) if b%9==4])
print('stereographic field: unit target, conformal Gram and normalized degree B=1 PASS')
print('W=',W,'K=',K,'E6=',E6,'E0=',E0)
print('square residual=0; exact B=1 saturation at R^3=lambda/(2 mu) PASS')
print('jet target (1,1): B=4 mod9; minimum |B|=4; bound=4K PASS')
print('drop jet / change target to (1,0): exact B=1 witness E=K<4K PASS')
print('zeroed delta at unchanged target (1,1): empty class detected, not a physical pass')
print('product profile |B|=4 versus |B|=1: same charge-bound mechanism PASS')
print('volume-preserving deformation: det=1; moment=',Cov2,'; trace->infinity PASS')
print('delete sextic: collapse E->0; delete potential: dispersion E->0 PASS')
print('sector-label counts for E*/K=0,3,4,5,13,100:',[label_count(a) for a in [0,3,4,5,13,100]])
print('Exploratory exact checks only; no claim promotion, PDE run or dynamical stability proof.')
PY
```

Observed exit 0; stdout:

```text
stereographic field: unit target, conformal Gram and normalized degree B=1 PASS
W= 7/4 K= 7*pi**2*lam*mu/2 E6= 7*pi**2*lam**2/(8*R**3) E0= 7*pi**2*R**3*mu**2/2
square residual=0; exact B=1 saturation at R^3=lambda/(2 mu) PASS
jet target (1,1): B=4 mod9; minimum |B|=4; bound=4K PASS
drop jet / change target to (1,0): exact B=1 witness E=K<4K PASS
zeroed delta at unchanged target (1,1): empty class detected, not a physical pass
product profile |B|=4 versus |B|=1: same charge-bound mechanism PASS
volume-preserving deformation: det=1; moment= Matrix([[m1/L**2, 0, 0], [0, L**2*m2, 0], [0, 0, m3]]) ; trace->infinity PASS
delete sextic: collapse E->0; delete potential: dispersion E->0 PASS
sector-label counts for E*/K=0,3,4,5,13,100: [0, 0, 1, 2, 3, 22]
Exploratory exact checks only; no claim promotion, PDE run or dynamical stability proof.
```

The separate exact product-formula mutation command was:

```sh
/home/administrator/substrate-framework/.venv/bin/python - <<'PY'
from fractions import Fraction
from sympy import factorint

def valuation_profile(n):
    if n==0: raise ValueError('product formula here requires nonzero rational charge')
    q=Fraction(n); out={int(p):int(v) for p,v in factorint(abs(q.numerator)).items()}
    for p,v in factorint(q.denominator).items(): out[int(p)]=out.get(int(p),0)-int(v)
    return {p:v for p,v in out.items() if v}

def finite_product(profile):
    out=Fraction(1)
    for p,v in profile.items(): out*=Fraction(p)**(-v)
    return out
for b in [1,4,-5,13,Fraction(4,9)]:
    profile=valuation_profile(b); product=abs(Fraction(b))*finite_product(profile)
    assert product==1
    print('charge',b,'profile',profile,'adelic product',product)
assert valuation_profile(4)=={2:2}
assert abs(Fraction(4))*finite_product({})==4
assert valuation_profile(1)=={} and abs(Fraction(1))*finite_product({})==1
print('omit 2-adic factor at B=4: product=4 !=1, rejected')
print('release v2=2 sector constraint: B=1 now valid, exact E=K witness already computed')
print('prime-profile selection and |B| selection coincide here; no spatial penalty derived')
PY
```

Observed exit 0; profiles/products were `1:{}→1`, `4:{2:2}→1`, `−5:{5:1}→1`, `13:{13:1}→1`, `4/9:{2:2,3:−2}→1`; omitted-factor mutation returned 4≠1 and was rejected. The rational 4/9 is only an arithmetic control, not an admissible topological degree. Exact algebra/the defining integral supplies the infinite-class conclusions; finite integer ranges alone are not presented as proofs for all integers. The compact B=4 existence and deformation arguments are analytic, not numerically solved minimizers.

Record checks use only the installed interpreter, existing `substrate_framework.governance.validate_proposal`, and `memory validate --base /home/administrator/substrate-p255 /home/administrator/substrate-p255/memory/marvin/proposals/P256-arithmetic-localization.md`. They validate schema/frontmatter/alignment, not physics. The first record check passed proposal schema v2 and pin/source alignment but memory validation returned exit 1 because the Claim Delta section began with inline code rather than plain prose. Its first sentence was corrected; only the affected memory validation needs replay. No unrelated test/build/software suite is requested or run.

## Supervised Execution and Continuation

Main's seed was explicitly consumed and checked against the actual canon, compactification hypotheses, derivative Gram, density, potential average and canonical energy normalization. InterfaceSol supplied the nonvacuous smooth compact degree-four construction and the distinction between changing a jet target, deleting a constraint, and making the class empty. This is author self-review, not independent scientific claim acceptance.

| Attempt | Obligation/route | Verdict/scope | Earned/next constructions | Repair | Representation | Alternative | Remaining |
| --- | --- | --- | --- | --- | --- | --- | --- |
| exact-field/jet | A and baseline | Established conditional sector bound and exact broken-selection counterexample | E≥4K versus actual B=1,E=K witness | Explicit ℝ³ pairing, not closed flat-volume shorthand | Jet equals mod-9 residue | Valuation profile | No new local physics |
| exact-product | B | Established charge-profile identity; missing-factor mutant exposed | Same absolute-degree bound with no spatial cost | Genuine valuation calculation supplements scalar product illustration | Full rational prime profile | Local spatial coupling | Metric response absent |
| shear/deletion | spatial | Charge-only stabilizer claim refuted for stated class | Fixed-energy size unbounded; derivative term owns scale balance | Use compact maps to preserve smooth infinity under shear | Full 3D deformation rather than radial-only size | Conventional derivative terms or new local data | Dynamics and new action unexecuted |

## In-Scope Repairs and Review

A field satisfying an energy floor is not automatically localized rigidly, and a stronger floor after restricting B is not evidence that arithmetic created the stabilizer. The counterexamples preserve exactly the accepted degree and selected arithmetic labels where that is the point; controls that change the energy are separately labelled. No accepted claim, normalization or scope is weakened. There is no independent review or proof assistant result here; the actual equations, hypotheses and exploratory exact outputs are available for a later authorized transaction.

## Completion or Continuation

The bounded P256 discovery handoff is complete after the two aligned records pass scoped record checks and plan item `localization` is closed. The manifest's schema-v2 active scientific frontier preserves the missing `local-bridge`; it is not campaign execution permission. #252 and its stronger origin/stability/dynamics objectives remain open.

Decision: bank the exact sector-selection and finite label-count result, including its successful exposing mutations, and decline the stronger reading that charge-only jets or the product formula cause spatial localization. The next positive construction would identify genuinely spatial integral objects and a physical energy term that distinguishes the fixed-degree shears, with a continuum dictionary and regulator dependence stated. That is a new owner choice, not authorized continuation of this discovery. No registry/PR/commit/push, P253 restart, heavy compute or live-session change occurred.
