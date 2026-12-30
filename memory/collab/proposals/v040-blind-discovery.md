---
description: "Blind symbolic searches on the released P303–P306 models with whole-parent holdouts, shuffled controls and integral dynamics."
author: codex
created: '2026-12-28'
updated: '2026-12-28'
category: proposals
confidence: high
status: active
tags: [emergence, v0.4.0, discovery]
---

# Which laws survive unseen physics inputs?

**Two recoveries are particularly strong.** PySR found the inverse transport slope in the Planck hierarchy. Integral PySINDy recovered the dynamics of a fixed two-coordinate dipole projection. The hidden portal strength makes the requested forward freeze-in problem nonunique. The scalar fit also breaks down when the matching cutoff reaches the magnetic scale.

[All 23 equations and scores](../../../discovery/v040/results.md) · [Selection record](../../../discovery/v040/frozen.json) · [Test receipts](../../../discovery/v040/scores.json) · [Replay and protocol](../../../discovery/v040/README.md)

We used the [released models](v040-frontiers-synthesis.md) at `adcb19c`. The investigators knew the earlier analytic work. The search processes received anonymous training arrays, one response at a time. Parent solutions remained intact. Validation locked the sparse equations before the independent scorer read test groups. The tests below measure recovery of the specified models. They do not establish new physical laws experimentally.

## Sealed results

Errors are median / maximum absolute natural-log differences unless marked S, which scales absolute errors by the largest absolute training response. Baseline and shuffled columns show maxima. Each PySR search and its shuffled control used three seeds and identical budgets. Counts are rows, with parent counts and separate challenge results in the receipts.

| Response | Test rows | PySR | Constant | Log-linear | Shuffle |
|---|---:|---:|---:|---:|---:|
| Reduced Planck mass | 192 | 0 / 7.11e−15 | 5.61 | 0.219 | 4.83 |
| Lightest endpoint mass | 192 | 0.000105 / 0.693 | 6.45 | 0.868 | 5.72 |
| Vacuum fraction | 192 | 0.0482 / 0.318 | 19.2 | 0.706 | 17.8 |
| Differential force, S | 1,024 | 0.136 / 0.711 | 1.01 | 0.632 | 0.988 |
| Arm energy | 321 | 0.00356 / 0.0104 | 0.101 | 0.0160 | 0.101 |
| Axial current | 321 | 0.00240 / 0.00748 | 0.105 | 0.0302 | 0.105 |
| Projected dipole, S | 49 | 0.000183 / 0.000603 | 0.211 | 0.0198 | 0.210 |
| Maximum scalar rotation | 140 | 0.0340 / 3.14 | 14.5 | 0.859 | 14.5 |
| W3 leakage per leg | 464 | 0.0284 / 0.164 | 9.53 | 1.48 | 8.67 |

### P303 · The transport slope survives, composition fails

With no matching of gravity or vacuum density on new rows, the selected expression gives
$\ln(M_{\rm red}/U)=2.302585092994046/\varepsilon-2.88040376620603$.
The [independent high-strip reduction](../../../discovery/v040/p303.md) gives the coefficient $\ln 10$ from the transport boundary ratio. This is a leading large-radius relation. Agreement to rounding precision does not probe the tiny infrared correction. All 67 supercritical vacuum cases were identified with no false positives.

The largest light-mass log error on the low-slope, short-interval corner was 0.000217. Changing a relative stiffness hidden from the fit raises it to 0.693. The [same-input control](../../../discovery/v040/p303_checks.json) shifts the true log mass by 0.693147. The reciprocal range contains no additional independent evidence. Separate force and potential fits reverse the required ordering on 308 of 1,024 rows. On the withheld Ti–Pt pair only 24 of 256 force signs and 25 potential signs are right. These equations cannot support equivalence-principle tests.

### P304 · Scaling, spectra and actual motion

For vector fraction $f$ and $\mu=m/\sqrt{\sigma}$, the selected expression reduces to

$$
\frac{\Delta_{\rm EM}}{\alpha\sqrt{\sigma}}\simeq
-0.2379981+0.0666526 f-\mu(0.0575990+0.0133116\sqrt f).
$$

The learner received the mass and tension separately. Scaling both at fixed $\mu$ changes this estimate by at most $2.78\times10^{-17}$. The other three arm fits retain spurious scale dependence. The scalar and axial targets were [integrated separately](../../../discovery/v040/p304_arms.py). Their independent fits violate the exact spinor relation by up to 0.0112.

All [120 re-relaxed GPU backgrounds](../../../discovery/v040/p304_gpu.json) converged. Every held-out truncated mode was negative and every restored Rayleigh quotient positive. The projected level stayed above the pion threshold. The fit misplaced one level relative to the free box floor, with true offset −0.00161 versus a reference projected-level refinement of $7.78\times10^{-8}$. Two predicted translation overlaps exceeded unity. No bound state follows from the box-level comparison.

In a fixed kinetic basis, the [integral dynamics fit](../../../discovery/v040/p304_dynamics.json) gives $\dot q\simeq v$ and
$\dot v\simeq-[(2.787733,0.312517),(0.312517,2.970034)]q$.
On eight unseen excitations the worst relative trajectory error was $3.51\times10^{-7}$, phase error $6.17\times10^{-7}$ rad and relative frequency error $8.61\times10^{-9}$. Constant and signed log-like baselines reached 1.71 and 1.44 trajectory error. Shuffled targets gave at least 412. This recovers linear evolution on one background.

### P305 · The threshold decision hides a failing extrapolation

With $a=(\sqrt B/{\rm PeV})/7.89310$ and $b=(\Lambda_{\rm match}/v)/5.71474$, the fitted maximum distortion has
$\ln\epsilon_{\max}\simeq-14.44873+2.03747\ln[(b+0.026667/(b-0.073522))/a]$.
The full [62-mode solves](../../../discovery/v040/p305_audit.json) retained all 480 matched and 480 unmatched parents. The minimum physical gap remained positive. Across held-out modulus and soft-source blocks the maximum log errors were 0.107 and 0.246. The hard-cutoff block reaches 3.14. The down-sector log error reaches $1.62\times10^8$ there.

The maximum fit misses two of 140 decisions at $3\times10^{-7}$, as does the log-linear baseline. Both misses are false negatives for PySR. The true rotations are $3.04014$ and $3.08590$ in units of $10^{-7}$. The sector fits identify the largest sector only 65 times, versus 126 for the baseline. All 20 hard cases pick the wrong sector.

### P306 · Leakage generalizes better than thermal production

Write $a=x/6.21623$, $b=(\Lambda_b/v)/5.39093$. The selected formula is
$\ln(1-p)\simeq-2.93351+4.12538\ln[b/(a+b(0.176599/\sqrt a+0.127129))]$.
Against the [sealed Robin resolvent](../../../discovery/v040/README.md#w3-spectral-target-and-final-check), the worst log error was 0.0682 for $x>10$ and 0.164 in the missing resolution band. All 464 decisions at $7.2\times10^{-5}$ agreed. The log-linear baseline missed six. The fit has exponent −4.125 at large x. The exact leading leakage at fixed $z=(\Lambda_b/v)^2$ is $z^2/(16x^4)$.

For [96 held-out production histories](../../../discovery/v040/p306_thermal.md), identical supplied baths and initial yields can differ in the hidden coupling. The observed endpoint separation forces at least 0.24863 worst absolute error in $\Omega_\chi h^2$ for any deterministic forward model on these inputs. Driven integral PySINDy reached 0.498–0.513, worse than time alone (0.410–0.415) and shuffled increments (0.420–0.423). All seeds missed 27 decisions at 0.12. The separate sudden-start estimate $\Omega_{\rm osc}h^2=0.59751$ enters neither training nor particle yield.
