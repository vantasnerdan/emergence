# P312 · One wall that fixes its own length and carries gravity and the dark sector

[Verifier](verify_p312.py) · [Results](results.json) · Code: [wall](wall.py), [dark sector](dark.py) · [Wall set](walls.txt) · [Lean](../../../../formal/Emergence/DynamicalGravityWall.lean)

**Result.** One five-dimensional action with gravity and one scalar gives a stable wall of fixed length. None of [P303](../../../P303-v040-planck-scale-separation/attempts/0001/derivation.md)'s four hand-made locks is needed. The massless graviton of the wall carries Newton's constant. On all 1,174 walls of the set below, a neutral bulk field can supply the observed dark energy density and a neutral bulk fermion the observed dark matter density, with order-one numbers.

Both densities and Newton's constant are matched, not predicted. The prediction is in section 5: standard vacuum tensor modes with $r>4.7\times10^{-20}$ would exclude every one of these walls that was present and settled when the CMB scales left the horizon during inflation.

## 1. The wall

The action is five-dimensional Einstein gravity plus a scalar with potential $V=W'^2/8-W^2/6M_5^3$ and $W=6kM_5^3+ukv^2(x-x^3/3+2/3)$, $x=\phi/v$. Its first-order solution is the [P259](../../../P259-smooth-wall-gauge-inflow/proposal.yaml) kink. The metric is $e^{2A(y)}\eta_{\mu\nu}dx^\mu dx^\nu+dy^2$. Two faces hold the field at $x_0=-1+d_0$ and $x_L=1-d_L$, and the inner face has tension $-3tkM_5^3$. The outer tension is tuned to make the 4D world flat. That is the one tuning of the wall, the usual one for the cosmological constant. This is the stabilization of [Goldberger and Wise](https://arxiv.org/abs/hep-ph/9907447) with the backreaction of [DeWolfe, Freedman, Gubser and Karch](https://arxiv.org/abs/hep-th/9909134).

The junction condition $|A'|=tk$ fixes the slope of the field at the inner face. The field then reaches $x_0$ after a definite distance, so the length is an output.

**Visible matter.** The Higgs sits on the inner face. The visible fermions are bulk zero modes with the P258 mass $M_\psi=uk\,x$, the same for every species, so their density $e^{-A-2\int M_\psi dy}$ peaks near the inner face and gauge exchange stays universal. The gauge fields are bulk fields with the P259 kinetic factor $(1-x^2)^2$. All three are choices. Color and the electroweak fields share them, so one level sequence describes both.

**Wall set.** The six numbers $k/M_5$, $v/M_5^{3/2}$, $u$, $d_0$, $d_L$, $t$ were drawn log-uniformly between 0.1 and 10. $d_0$ was then solved to put the first gauge level between 1 and 10 times its lower limit. The limit comes from exchange of the electroweak levels with the profiles above, compared with $W<7.8\times10^{-5}$ and $Y<7.6\times10^{-4}$ ([CMS](https://arxiv.org/abs/2610.04782)) and with $S=0.05\pm0.08$, $T=0.09\pm0.07$ (correlation 0.92) at 95 percent. Matter strictly on the inner face would couple more strongly and lose nearly half of these walls. The [file](walls.txt) lists 1,413 walls with $tk\le M_5$. The verifier solves each one again, confirms the limits and applies two more cuts:

* **Curvature.** Both sectional curvatures, $A'^2$ and $|A''+A'^2|$, stay below $M_5^2$ everywhere. The second one removes 238 walls.
* **One bulk mass.** One further wall needs $M=10.49\,k$ in section 3, outside the range 0.1 to 10. This rule was applied after the value was known. In units of the local curvature the mass is 1.17.

**Stability.** With stiff faces and $a=e^A$ (1 at the inner face), the scalar levels obey the equation of [Frolov and Kofman](https://arxiv.org/abs/hep-th/0309002),
$$-(PY')'+\tfrac23a^{-2}Y=(m^2+4h^2)\,P\,a^{-2}Y,\qquad P=\frac{M_5^3}{a^2\phi'^2},\qquad Y'=0\ \text{at both faces}.$$
The field moves in one direction on every wall, so $P$ is finite and positive. For $h=0$ all terms are then positive and there is no level at or below zero.

## 2. Gravity

The massless graviton has a constant profile, so $M_{\rm red}^2=M_5^3\int e^{2(A-A_0)}dy$. Setting $M_{\rm red}=2.435\times10^{18}$ GeV fixes $k$. Nothing here comes from P303's induced integral, 98.6 percent of which arises above $M_{\rm red}$. The scale at the inner face is $\mu=ke^{A_L-A_0}$, 5 to 218 TeV. The ratio $\mu/M_{\rm red}$ follows from numbers of order one, but its value is chosen through $d_0$.

The massless graviton does not depend on $y$, so it couples equally to all energy, wherever it sits in the wall. Two things could change gravity. The radion has a mass of at least 1.65 TeV, a range below $1.2\times10^{-19}$ m. The massive gravitons start at $3.83\mu$ or above, because $|A'|\ge k$ on every wall. At 1 fm the radion's extra force, for matter at the inner face, is below $10^{-3600}$ of gravity, so light bending, the equivalence principle and short-range tests are those of general relativity at tree level. P303's micron-range force is gone.

## 3. Dark energy

[P293](../../../P293-two-face-cosmology/attempts/0001/derivation.md) obtains a positive energy by exchanging the boundary projectors of one pair of real scalars at one face of a neutral package that otherwise cancels. The same exchange is made here on the dynamical wall. For a bulk mass $M$ the pair $(f,a^4f')$ obeys
$$(a^4f')'=(a^4M^2+a^2p^2)f,\qquad AD-BC=1,\qquad V_{\rm swap}=\frac1{16\pi^2}\int_0^\infty p^3\ln\Big(1+\frac1{BC}\Big)dp .$$
$B$ and $C$ grow monotonically from positive data, so $V_{\rm swap}>0$. On exact AdS with $\nu^2=4+M^2/k^2$ it tends to
$$V_{\rm swap}=C(\nu)\,\mu^4\Big(\frac\mu k\Big)^{2\nu},\qquad C(\nu)=\frac{2^{-2\nu}}{4\pi^2(\nu-2)\Gamma(\nu)^2}\int_0^\infty\frac{x^{3+2\nu}\,dx}{I_\nu(2I_\nu+xI_\nu')} .$$
The code reproduces this to $2\times10^{-7}$. The large ratio $k/\mu$ makes the energy tiny without a second length. The observed value, $2.53\times10^{-47}$ GeV⁴, needs $M/k$ between 1.07 and 7.70, with median 1.90. This one number replaces P303's shadow length and its lock.

The energy depends steeply on the mass, $d\ln V/d\ln M$ between $-33$ and $-81$. At the median, a shift of $M$ by 1 percent changes it by a factor 1.8. As in P292, the fields of the package are assumed to have equal spectra across spins. The exchange is a discrete choice of boundary rule. P293 shows that a continuous version would be unstable.

## 4. Dark matter

The shadow fermion is a bulk Dirac field with constant mass $ck$, odd under the shadow parity. One chirality has a zero mode. Fermion number is broken only at the inner face:
$$-\tfrac12\epsilon^2\Big(a_\chi\mu+\frac{b|H|^2}\mu\Big)\chi\chi+{\rm h.c.},\qquad \epsilon^{-2}=k\int\frac{e^{2cky}}{a}\,dy ,$$
with $y$ the distance from the inner face. Hence $m=\epsilon^2a_\chi\mu$ and $\kappa=(b/a_\chi)\,m/\mu^2$. One overlap sets the mass and the Higgs coupling, so the abundance fixes the mass. For $b/a_\chi$ between 0.3 and 3 it lies between 0.07 and 51 MeV, with $c$ between 0.74 and 3.9 for $a_\chi=1$. The mass shift from the Higgs value is of order $v^2/\mu^2$ and is left out.

This replaces the 10.36 GeV of [P294](../../../P294-shadow-dark-matter/attempts/0002/derivation.md) and the fitted coupling of [P306](../../../P306-v040-weak-completion-dm-relic/attempts/0002/derivation.md). To keep 10.36 GeV, $b/a_\chi$ would have to be about $10^{-4}$ or less, counting the portal alone.

* **Production.** Decays of Higgs bosons give 95 percent, pairs of Higgs states 5 percent. The pairs are treated as four massless states at all temperatures. Below 160 GeV that is only a stand-in. Scaling it there by 0 or 3 moves the mass by up to 2.6 percent.
* **Radion.** Its field is normalized with the mode above, $\Lambda^2=M_5^3\int(6Y^2/a^2+9P Y'^2)dy$. A radion changes $a\to a(1-F)$ and $dy\to(1+2F)dy$ with $F=Y/a^2$. This changes $\ln m$ by $-\langle3F+4ck\int F\rangle$, averaged over the zero mode. That is the vertex, 0.78 to 1.59 in units of $m/\Lambda$. Its visible width exceeds the Hubble rate by $10^{10}$ at 200 GeV, so radions are in equilibrium while they decay to $\chi$. They add more than 5 percent on two walls. Radion exchange in the pair channel interferes destructively below the pole for $b/a_\chi>0$. It is included at one representative energy, $s=12T^2$.
* **Neglected.** The yield is below 0.2 percent of the equilibrium one, so inverse processes do not matter. As a benchmark, a massive graviton at the lowest allowed mass, $3.83\mu$, with coupling $1/\Lambda_G^2=2k^3/(M_5^3\mu^2)$ would change the pair amplitude by about $5\times10^{-5}$ at 1 TeV.
* **Reheating.** Changing the 200 GeV of P306 to 150 or 300 GeV moves the mass by 0.7 percent on at least 97.5 percent of the walls, and by up to 47 percent for the lightest radion ($b/a_\chi=1$). An earlier, hotter period is assumed not to have occurred.
* **Loops.** Closing the Higgs pair shifts $a_\chi$ by an amount of order $b/16\pi^2$ times the square of the local cutoff over $\mu$. It renormalizes an input. The parity makes $\chi$ stable.

## 5. A test

Give the 4D sections a Hubble rate, with the same bulk action, field values and inner tension:
$$6A'^2=\frac{\phi'^2/2-V}{M_5^3}+\frac{6h^2}{a^2},\qquad h^2\le t^2k^2+\frac{V(x_L)}{6M_5^3}.$$
Inflation is driven at the outer face, whose energy density is free. Follow the solutions as the slope at the inner face changes, with both signs. The Hubble rate seen at the outer face rises, reaches a maximum $H_{\max}$ and falls. The search found no stationary wall above it. The verifier brackets each maximum and solves the wall there. The scalar equation of section 1 gives the lowest level on the same background. At the maximum it is zero to $1.3\times10^{-5}$ of its flat value on every wall. Along the scanned branch it is positive just before the maximum and negative just after, checked on a sample of walls.

$H_{\max}$ is 0.22 to 0.30 of the radion mass, 0.5 to 54 TeV. For the standard 4D vacuum amplitude, $r=2H^2/(\pi^2A_sM_{\rm red}^2)$ stays below $4.7\times10^{-20}$. Planned experiments reach about $10^{-3}$. A detection of vacuum tensor modes would therefore exclude every wall in the set that was present and settled at horizon exit. No wall in the stored set avoids this.

**Assumptions.** The wall is present when the CMB scales leave the horizon, and the Hubble rate changes slowly enough for it to be nearly stationary. The graviton zero mode has its usual 4D normalization. A wall that is lost earlier and forms again later is not excluded here. Tensor modes from other sources are outside the test.

## 6. Vacuum energy

[P308](../../../P308-v050-dynamical-vacuum-protection/attempts/0001/derivation.md) uses four light endpoints with one mean condition each. Here the only modulus is the heavy radion, which sits at its own minimum. The four-form conditions reduce to $4(W+\Lambda)=\delta$, and the settled energy is $V_{\rm swap}+\delta/4$ for any constant added to $W$. A term that depends on the radion moves the wall. For example, an energy at the inner face that scales as $\mu^4$ and equals $1.2\times10^8$ GeV⁴, the size of the electroweak vacuum energy, moves $\ln\mu$ by about $8\times10^{-8}$ or less, counting the lightest radion mode. P308's split between the reference energy and the rest, and its flux data, are still assumed.

## 7. Inputs and open points

Matched: $M_5$ (Newton's constant), $M/k$ (dark energy), the fermion's bulk mass (dark matter). Chosen: six wall numbers and $b/a_\chi$. The visible profiles are chosen too. The dark and gravity sector has ten numbers, as many as in P303, P306 and P308 together. What is gained is the removal of the four locks, their free stiffness and the uncontrolled gravity integral.

Not solved here: the Higgs mass is a second tuning. The chirality of the visible fermions needs a rule at the faces. P282's hadron slab is not part of this wall. How the wall formed and what drives inflation are unknown. All results are at leading order in the 5D couplings.

**Controls.** With the scalar scaled down by ten, every wall is less than 0.4 e-folds long instead of 27 to 33, and the hierarchy is lost. Inflation at $10^{13}$ GeV exceeds every ceiling by at least $10^8$. On a sample of walls, finer grids change the listed quantities by less than $10^{-4}$. Lean proves the swap ratio, its sign and bound, the uniqueness of the dark matter mass for a fixed yield (without the radion), the absorption of constants and the bound on $h$. It does not certify the numerics.
