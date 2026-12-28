---
description: "P307 coherent chiral test on 7a0f8d6 and the P308 vacuum and warm-exit calculation on 800ea15."
author: codex
created: '2026-12-28'
updated: '2026-12-28'
category: proposals
confidence: high
status: active
tags: [emergence, v0.5.0, P307, P308]
---

# Two tests of the dividing interface

**The warm history works under explicit matching assumptions. The single-baryon target remains open.** Both calculations use the selected v0.4.0 inputs. The U(2) connection and the quantum flux sector are additional physical hypotheses. Neither changes an earlier receipt.

## P307 · Which state carries the weak current?

### Selected attempt 0003

The [O(4) calculation](../../../proposals/P307-v050-unified-b1-bound-state/attempts/0003/derivation.md) restores the mixed interactions, removes the depth constraint and varies two coherent generators after translation and spin–isospin projection. On the historical profile, pion rescattering lowers the pole from 941.997 to 895.821 MeV. The depth derivative remains −328.93 MeV.

The new tension-scale state has positive reduced curvature. The nucleon and Δ masses are 361.455 and 528.719 MeV, giving a 167.264 MeV gap. A trial mixture bounds the minimized nucleon energy below 362 MeV for all lower-spinor slopes in the specified reduction. This rules out fixing the mass by a finer search over these shapes. It does not exclude other orbital or sea dynamics.

The same state gives an axial charge of 1.951519, a scalar charge of 0.379163, a strong splitting of +0.975206 MeV and a photon correction of −0.712712 MeV. The resulting 0.262494 MeV permits hydrogen capture and closes free neutron decay. Switching to the independent meson centroid gives 657.869 MeV and a 1379.184 s lifetime using the linearized splitting. Neither branch meets all five targets.

The bare explicit moment misses the current by 1.705359. A reduced tree-level axial response cancels that difference to roundoff in the Breit limit. This cancellation follows from the source construction. It leaves the interacting charge-direction residuals unverified.

An independent color-density control assigns half the P286 string tension to each distinct quark pair. The old projected state has mean pair distance 0.9410 fm. Full reoptimization on the continued branch gives 1507.532 MeV and a linearized splitting of −0.727 MeV. This additional interaction overshoots and reverses the weak ordering.

### Historical attempt 0002

The [translated-state calculation](../../../proposals/P307-v050-unified-b1-bound-state/attempts/0002/derivation.md) projects the currents and energy at zero total momentum. At 0.9 fm the MIT scalar impulse rises from 0.481920 to 0.685222 and the axial impulse from 1.091022 to 1.316913. Two lens quadratures agree within 3 × 10⁻¹⁵. The RTX 3070 pair calculation gives C₀ = 1.7434221 and Cσ = −0.1626047. The electromagnetic term is −0.843082 MeV. This leaves an impulse splitting of 0.919308 MeV before the color derivative. The sharp wall alone leaves the off-diagonal energy unspecified.

The [smooth scalar wall](../../../proposals/P307-v050-unified-b1-bound-state/attempts/0002/wall.md) carries a canonical coherent overlap. The projected Feshbach pole determines the Nπ and Δπ probabilities. All sectors carry the same three quarks. The comparison uses two independent vacuum gap prescriptions with and without static P298 vector exchange. No nucleon datum determines a coupling.

| Stationary state | Mass (MeV) | Axial | Scalar | n−p (MeV) | Static lifetime |
|---|---:|---:|---:|---:|---:|
| Meson centroid | 790.958 | 1.5197 | .55501 | .78046 | 38,017 s |
| String scale | 687.605 | 1.2865 | .30604 | −.57404 | Closed |
| Centroid plus vector | 845.023 | 1.6441 | .71290 | 1.34196 | 457 s |
| String scale plus vector | 941.997 | 1.5866 | .61214 | .65784 | 317,684 s |
| String scale plus vector, signed scalar | 641.253 | 1.4755 | .31193 | .03986 | Closed |

The near-942 MeV solution is stationary in both radii and the lower spinor component. It lies on the nonnegative scalar constraint. Allowing a sign change produces a much lighter solution. The near-mass branch has a 132.223 MeV spin gap compared with the independent equal-spectator hyperon estimate of 307.662 MeV.

On that branch [reoptimizing with the mass source](../../../proposals/P307-v050-unified-b1-bound-state/attempts/0002/sources.md) gives 0.612143066, within 3.1 × 10⁻⁹ of the projected derivative. The splitting exceeds the W3 electron mass and falls below the P290 control. The integrated axial current agrees with its independent divergence moment. The [explicit symmetry-breaking moment](../../../proposals/P307-v050-unified-b1-bound-state/attempts/0002/ward.md) is only 0.172428, leaving a 1.414195 discrepancy. The dynamical axial identity and joint weak prediction remain open.

### Historical attempt 0001

The [finite wall](../../../proposals/P307-v050-unified-b1-bound-state/attempts/0001/derivation.md) replaces the soliton interior. The signed quark level crosses at 1.577719 radians for 0.6 fm with the transferred current masses. Its occupation changes by one as the regulated sea gains that charge. The crossing cancels a cusp in the energy. It supplies no free binding term. The angular stationary point lies on a radius constraint with a positive one-sided derivative. On the connected-line scan, changing the radius from 0.4 to 0.8 fm changes the mass by 552 MeV.

| Same-state calculation | Mass (MeV) | Axial | Scalar | n−p (MeV) | Free decay |
|---|---:|---:|---:|---:|---|
| Wall with sea cranking at 0.3 fm | 1389.01 | .6889 | −.0160 | −1.109 | Closed |
| Alternate defect subtraction | 1332.77 | .6792 | −.0156 | −1.116 | Closed |
| Shifted bulk winding | 1461.91 | .7220 | −.4500 | −1.916 | Closed |
| Independent hyperon transfer | 937.36 | 1.247 | — | 1.229 | 1307.52 s |

The [bulk relaxation](../../../proposals/P307-v050-unified-b1-bound-state/attempts/0001/bulk.md) on an RTX 3070 used 491 coefficients, with integrated charge 0.9999999999984. It gives 1354.675 MeV before cranking. The classical CS response changes inertia. Under symmetric ordering the spatial axial response has no linear lift. The splitting uses elastic electromagnetism and depends on singlet dynamics. A wall with unscreened color exchange reaches 950.17 MeV but still reverses the splitting. These tests isolate why matching the mass alone is insufficient.

The new unit-vector consumer gives **899.662 s** at the supplied physical endpoint and axial ratio. The independent on-shell reference gives **878.809 s**. Neither is a decay prediction of the two trial states. The sea projection, color exchange, wall currents and bulk singlet assumptions bound the scope of this failure.

## P308 · What survives the subtraction?

The [relative disk mode](../../../proposals/P308-v050-dynamical-vacuum-protection/attempts/0001/derivation.md) reduces the five-form potential to a four-dimensional three-form. Equal face data still leave cap flux. A detuning δ adds δ/4 in matched units. The swap is even under face exchange. Its protected placement requires the calibrated geometric reference sector.

The scale and four mean constraints remove affine matter and endpoint terms. They admit local reheating while fixing the settled mean. Injecting the P306 Higgs band and a 10⁻³² GeV⁴ endpoint loop together preserves the matched expansion rate 1.191812 × 10⁻⁴² GeV. The largest fractional squared-mass shift under the separate curvature test is 1.24 × 10⁻⁴⁴. Putting that endpoint loop in the reference instead overwhelms the swap by a factor of 3.96 × 10¹⁴.

The [warm solution](../../../proposals/P308-v050-dynamical-vacuum-protection/attempts/0001/warm.md) peaks at **133.756112 GeV** and gives C₁ = **34.752083**. For the fixed smooth interpolant and cold-rest initial data, the free action of the four modes gives an estimate of Ωosc h² ≈ **1.55223 × 10⁻³⁷** through 1 MeV. The matched coefficient is **0.05876249**. The estimate depends on the initial state and modeled QCD crossover. It supplies neither an exact final phase nor a bound on model error. Refinement changes the absolute phase while preserving the oscillation energy. The [blind search](../../../discovery/v050/README.md) improves on the log-linear baseline for temperature and C₁. Its worst oscillator error is a factor of 37.

The flux ensemble, mean, regulator, warm plateau and thermalization are inputs. Graviton loops are outside this calculation. No new microscopic prediction of the vacuum scale, portal strength or baryon spectrum is licensed.
