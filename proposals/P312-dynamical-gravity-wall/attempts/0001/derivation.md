# P312 · One wall that fixes its own length and carries gravity and the dark sector

[Verifier](verify_p312.py) · [Results](results.json) · Code: [wall](wall.py), [dark sector](dark.py) · [Wall set](walls.txt) · [Lean](../../../../formal/Emergence/DynamicalGravityWall.lean)

**Result.** One five-dimensional action with gravity and one scalar gives a stable wall of fixed length. None of [P303](../../../P303-v040-planck-scale-separation/attempts/0001/derivation.md)'s four hand-made locks is needed. The massless graviton of the wall carries Newton's constant. On all 1,412 walls of the set below, a neutral bulk field can supply the observed dark energy density and a neutral bulk fermion the observed dark matter density, with order-one numbers.

Both densities and Newton's constant are matched, not predicted. The prediction is in section 5: vacuum tensor modes with $r>6.1\times10^{-20}$ would exclude every one of these walls that was present when the CMB scales left the horizon during inflation.

## 1. The wall

The action is five-dimensional Einstein gravity plus a scalar with potential $V=W'^2/8-W^2/6M_5^3$ and $W=6kM_5^3+ukv^2(x-x^3/3+2/3)$, $x=\phi/v$. Its first-order solution is the [P259](../../../P259-smooth-wall-gauge-inflow/proposal.yaml) kink. The metric is $e^{2A(y)}\eta_{\mu\nu}dx^\mu dx^\nu+dy^2$. Two faces hold the field at $x_0=-1+d_0$ and $x_L=1-d_L$, and the inner face has tension $-3tkM_5^3$. The outer tension is tuned to make the 4D world flat. That is the one tuning of the wall, the usual one for the cosmological constant. This is the stabilization of [Goldberger and Wise](https://arxiv.org/abs/hep-ph/9907447) with the backreaction of [DeWolfe, Freedman, Gubser and Karch](https://arxiv.org/abs/hep-th/9909134).

The junction condition $|A'|=tk$ fixes the slope of the field at the inner face. The field then reaches $x_0$ after a definite distance, so the length is an output.

**Wall set.** The six numbers $k/M_5$, $v/M_5^{3/2}$, $u$, $d_0$, $d_L$, $t$ were drawn log-uniformly between 0.1 and 10. $d_0$ was then solved to put the first gluon level between 1 and 10 times its lower limit, taken from $W$ and $Y$ at the LHC and from $S$ and $T$. Kept are walls with $tk\le M_5$ and $W(x_L)/6M_5^3\le M_5$, so that the curvature at the inner face stays below the 5D scale. The [file](walls.txt) lists the 1,413 survivors. The verifier solves each one again. It confirms the limits and finds the lowest scalar level positive and no level below zero.

**One wall is left out.** Its bulk mass in section 3 would have to be $10.49\,k$, outside the range 0.1 to 10. This rule was applied to that mass after the value was known. In units of the local curvature at the inner face the mass is 1.17.

## 2. Gravity

The massless graviton has a constant profile, so $M_{\rm red}^2=M_5^3\int e^{2(A-A_0)}dy$. Setting $M_{\rm red}=2.435\times10^{18}$ GeV fixes $k$. Nothing here comes from P303's induced integral, 98.6 percent of which arises above $M_{\rm red}$. The scale at the inner face is $\mu=ke^{A_L-A_0}$, 5 to 218 TeV. The ratio $\mu/M_{\rm red}$ follows from numbers of order one, but its value is chosen through $d_0$.

Matter sits on the inner face and couples to one metric. Two things could change gravity there. The radion has a mass of at least 1.65 TeV, a range below $1.2\times10^{-19}$ m. The massive gravitons start near $3.8\mu$, higher still. At 1 fm the radion's extra force is below $10^{-3600}$ of gravity, so light bending, the equivalence principle and short-range tests are those of general relativity. P303's micron-range force is gone.

## 3. Dark energy

[P293](../../../P293-two-face-cosmology/attempts/0001/derivation.md) obtains a positive energy by exchanging the boundary projectors of one pair of real scalars at one face of a neutral package that otherwise cancels. The same exchange is made here on the dynamical wall. For a bulk mass $M$ the pair $(f,a^4f')$ obeys
$$(a^4f')'=(a^4M^2+a^2p^2)f,\qquad AD-BC=1,\qquad V_{\rm swap}=\frac1{16\pi^2}\int_0^\infty p^3\ln\Big(1+\frac1{BC}\Big)dp .$$
$B$ and $C$ grow monotonically from positive data, so $V_{\rm swap}>0$. On exact AdS with $\nu^2=4+M^2/k^2$ it tends to
$$V_{\rm swap}=C(\nu)\,\mu^4\Big(\frac\mu k\Big)^{2\nu},\qquad C(\nu)=\frac{2^{-2\nu}}{4\pi^2(\nu-2)\Gamma(\nu)^2}\int_0^\infty\frac{x^{3+2\nu}\,dx}{I_\nu(2I_\nu+xI_\nu')} .$$
The code reproduces this to $2\times10^{-7}$. The large ratio $k/\mu$ makes the energy tiny without a second length. The observed value, $2.53\times10^{-47}$ GeV⁴, needs $M/k$ between 1.07 and 7.70, with median 1.90. This one number replaces P303's shadow length and its lock.

The energy depends steeply on the mass, $d\ln V/d\ln M$ between $-33$ and $-81$. At the median, a shift of $M$ by 1 percent changes it by a factor 1.8. As in P292, the fields of the package are assumed to have equal spectra across spins. The exchange is a discrete choice of boundary rule. P293 shows that a continuous version would be unstable.

## 4. Dark matter

A bulk Dirac fermion, odd under the shadow parity, has one chiral zero mode with overlap $\epsilon$ at the inner face. Fermion number is broken only there:
$$-\tfrac12\epsilon^2\Big(a\mu+\frac{b|H|^2}\mu\Big)\chi\chi+{\rm h.c.}\quad\Rightarrow\quad m=\epsilon^2a\mu,\qquad\kappa=\frac ba\frac m{\mu^2} .$$
One overlap sets the mass and the Higgs coupling $\kappa$, so $\Omega\propto m^3/\mu^4$ and the abundance fixes the mass. For $b/a$ between 0.3 and 3 it lies between 0.07 and 51 MeV. This replaces the 10.36 GeV of [P294](../../../P294-shadow-dark-matter/attempts/0002/derivation.md) and the fitted coupling of [P306](../../../P306-v040-weak-completion-dm-relic/attempts/0002/derivation.md). With the linked coupling, 10.36 GeV would give at least $9\times10^7$ times too much dark matter.

* **Production.** Higgs decay gives 95 percent, pairs of Higgs states 5 percent. Radions in the hot bath also decay to $\chi$. Their coupling follows from the wall's own kinetic term. They add more than 5 percent on two walls. Exchange of massive gravitons is negligible, and interference of radion and direct exchange in the pair channel is not included. It would move the mass by an estimated 2 percent at most.
* **Reheating.** Changing the 200 GeV of P306 to 150 or 300 GeV moves the mass by 0.7 percent on at least 97.5 percent of the walls, and by up to 47 percent for the lightest radion ($b/a=1$). An earlier, hotter period is assumed not to have occurred.
* **Loops.** Closing the Higgs pair shifts $a$ by an amount of order $b/16\pi^2$ times the square of the local cutoff over $\mu$. It renormalizes an input. The parity makes $\chi$ stable.

## 5. A test

Give the 4D sections a Hubble rate, with the same bulk action, field values and inner tension:
$$6A'^2=\frac{\phi'^2/2-V}{M_5^3}+6h^2e^{-2A},\qquad h^2\le t^2k^2+\frac{U(x_L)}6k^2 .$$
Follow the solutions as the slope at the inner face changes. The Hubble rate seen at the outer face rises, reaches a maximum $H_{\max}$ and falls. No stationary wall exists above it. At the maximum two neighbouring solutions share all boundary data, up to corrections of relative order $(\mu/k)^2$. Their difference is a fluctuation of zero mass, where stability ends.

$H_{\max}$ is 0.19 to 0.32 of the radion mass, 0.5 to 61 TeV. For the standard vacuum amplitude, $r=2H^2/(\pi^2A_sM_{\rm red}^2)$ stays below $6.1\times10^{-20}$. Planned experiments reach about $10^{-3}$. A detection of vacuum tensor modes would therefore exclude every wall in the set that was present at horizon exit. No choice of the six numbers avoids this.

**Assumption.** The wall is present when the CMB scales leave the horizon. A wall that is lost earlier and forms again later is not excluded here. Tensor modes from other sources are outside the test.

## 6. Vacuum energy

[P308](../../../P308-v050-dynamical-vacuum-protection/attempts/0001/derivation.md) uses four light endpoints with one mean condition each. Here the only modulus is the heavy radion, which sits at its own minimum. The four-form conditions reduce to $4(W+\Lambda)=\delta$, and the settled energy is $V_{\rm swap}+\delta/4$ for any constant added to $W$. A term that depends on the radion moves the wall. A change as large as the electroweak vacuum energy moves $\ln\mu$ by at most $2\times10^{-8}$. P308's split between the reference energy and the rest, and its flux data, are still assumed.

## 7. Inputs and open points

Matched: $M_5$ (Newton's constant), $M/k$ (dark energy), the fermion's bulk mass (dark matter). Chosen: six wall numbers and $b/a$. This is ten, as many as in P303, P306 and P308 together. What is gained is the removal of the four locks, their free stiffness and the uncontrolled gravity integral.

Not solved here: the Higgs mass is a second tuning. The chirality of the visible fermions needs a rule at the faces. P282's hadron slab is not part of this wall. How the wall formed and what drives inflation are unknown. All results are at leading order in the 5D couplings.

**Controls.** With the scalar scaled down by ten, none of 57 sample walls has a static solution. Inflation at $10^{13}$ GeV exceeds every ceiling by at least $10^8$. Finer grids change the listed quantities by less than $2\times10^{-5}$. Lean proves the swap ratio, its sign and bound, the uniqueness of the dark matter mass, the absorption of constants and the bound on $h$. It does not certify the numerics.
