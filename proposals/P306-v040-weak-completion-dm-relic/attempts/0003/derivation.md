# P306 · The relic abundance with heavy Higgs partners

[Verifier](verify_p306_v3.py) · [Results](results.json) · [Preceding attempt](../0002/derivation.md) · [Spectrum](../../../P305-v040-higgs-axis-selection/attempts/0003/derivation.md)

**Why a new attempt.** Attempt 0002 used the three extra Higgs doublets of P305/0002, near 200 GeV. Experiment excludes them ([P310](../../../P310-low-energy-limits/attempts/0001/derivation.md)). In P305/0003 they lie at 1.5 to 2.3 TeV.

**Result.** The matched coupling moves by 0.2 percent. This is a near cancellation: the decays rise by 2.5 percent and the scattering falls by 77 percent. The weak currents do not change.

| | 0002 | 0003 |
|---|---:|---:|
| $\Omega h^2/c^2$, paired portal, reheating at 200 GeV | 35.1395 | 35.0003 |
| of which decays of scalars | 33.859 | 34.706 |
| of which pairs of scalars | 1.281 | 0.295 |
| $c$ for $\Omega h^2=0.12$ | 0.058438 | 0.058554 |
| Transition temperature of the thermal model (GeV) | 167.98 | 179.67 |
| $\lvert V_{ud}\rvert$ | 0.974350 | 0.974350 |
| Tree $G_\mu$ over the reference value | 1.00703 | 1.00703 |

Every condition of 0002 still applies: an empty initial shadow sector, reheating at 200 GeV and a matched coupling $c$. The weak strip still cannot meet the tree normalization and the small rate loss together. The number of inputs is the same.

## What changes in the calculation

The light Higgs carries nearly all of the VEV, with projection 0.999996. Its decays give 99.2 percent of the abundance. In 0002 the three light partners were abundant in the bath. They added scattering and lowered the transition temperature. Now their population is suppressed by $e^{-m/T}$ with $m/T\ge7.5$ at 200 GeV, so the scattering drops and the broken phase, where the decay is open, starts earlier.

0002's code assumes that every extra scalar lies below twice the light Higgs mass, so that no scalar exchanged in a pair reaction can be on its mass shell. That is false here, and the old code stops with an error on this spectrum. Four places change:

1. The spectrum is read from P305/0003.
2. The mass check now asks for partners between 1 and 10 TeV.
3. Pairs of the light Higgs are computed with light exchange. Pairs of each heavy state are computed with the contact term and light exchange. A heavy state on its mass shell is counted once, as a decay.
4. The tests of unitarity and of the static limit use the same split.

The numerical resolution is doubled, because the small heavy-decay term did not meet the old convergence test. The tolerance is the same.

**Dropped terms.**

| Term | Size relative to what is kept |
|---|---:|
| Heavy exchange between light pairs | $1.1\times10^{-7}$ |
| Pairs of one light and one heavy state | below $1.7\times10^{-5}$ |

All pairs of heavy states together give $2.7\times10^{-7}$ of the abundance.

**Thermal model.** Halving or doubling the thermal response gives $\Omega h^2/c^2$ of 35.85 or 33.63. In 0002 this range was 36.05 to 33.66.

P305/0003 also raises the flux scale to 17 PeV. This calculation does not use that scale.

## Not covered

Reheating above 300 GeV, where the heavy doublets would be populated. The gaps of 0002: thermal mixing, loop matching, the origin of the weak scale and the initial populations. The Lean module covers algebra that does not involve the scalar masses.
