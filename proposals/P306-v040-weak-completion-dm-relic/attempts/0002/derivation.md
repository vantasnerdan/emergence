# P306 · What a degenerate portal produces

[Verifier](verify_p306_v2.py) · [Receipt](results.json) · [Global response](global_response.md) · [Lean](../../../../formal/Emergence/WeakCompletionDMRelic.lean) · [First attempt](../0001/derivation.md)

**The static cancellation in P303 changes the relic calculation.** The
two scalar triplets and one Majorana triplet have a combined production
rate $s/(2m_\chi^2)$ times the single scalar rate at pair invariant $s$.
The sign of a closed fermion loop never enters that factor. At reheating
temperature $200$ GeV the paired calculation gives
$\Omega h^2=35.13948\,c^2$. Its fit to 0.12 is $c=0.05843768$.
The revised single-triplet fit on the earlier thermal history would give
**10.38244** in the paired theory.

This is a dilute, initially empty, adiabatic example. It treats scalar
decays and scalar pairs at leading order in a specified portal, with a
projected thermal free energy. Its residual dependence on the timelike
spectrum, additional interactions, reheating and the vacuum prescription
is physical. Separately, the weak strip still fails a simultaneous
tree normalization and small rate-loss test.

## 1. Which inputs change

The verifier reads attempt 0002 of [P303](../../../P303-v040-planck-scale-separation/attempts/0002/results.json),
[P304](../../../P304-v040-baryon-gs-ga-closure/attempts/0002/results.json)
and [P305](../../../P305-v040-higgs-axis-selection/attempts/0002/results.json).
It retains the [shared baseline](../../../../scripts/frontier_inputs.py).
All energies below are in GeV unless specified.

* `upstream.P303` supplies $D=5.929225\times10^{36}$ GeV$^2$,
  $L_\chi=2.081580354$ and $V_{\rm swap}=2.52659\times10^{-47}$ GeV$^4$.
  The independent odd-winding sum and static transmission equation in
  [0001 §3](../0001/derivation.md#3-the-triplet-and-the-common-length)
  check $h_b=e^{-bL_\chi/2}=4.6262641\times10^{-12}$ and the transferred
  energy. `P303_partners` fixes the multiplicities, $m=m_\chi=bU=10.36274494$,
  the mediator scale $M_s=20000$ and mixing parameter $r=1$.
* `upstream.P304` records both rotor branches and the chiral core.
  `P304_finite` replaces the latter with the two-mass result. Its
  `gA` is $g_A/g_V$. The finite vector matrix element enters separately.
* `upstream.P305` records the Higgs and fermion data, including
  $m_c=1.273$, $|V_{ud}|=0.97434967$ and $J_{\rm CKM}=3.05441\times10^{-5}$.
  The code checks the complex CKM matrix, including $VV^\dagger=I$, the
  invariant, the moduli and their squared row and column sums. Rates here are insensitive to complex conjugation.
  The light-quark difference and both meson ratios must still agree.
  For $v=(\sum v_i^2)^{1/2}=245.3548973$ and the even mass eigenvectors
  $R_j$ it computes $r_j=|\sum_i R_{ij} v_i|/v$.
  The four light projections are $0.99954059,0.02732353,0.01006008,0.00841582$.

### Weak-current normalization

The [isometries, gauge algebra and spectral equation of 0001](../0001/derivation.md)
are unchanged. The code replays the endpoint sum, the 36 longitudinal
identities with swapped-chirality controls, the nonisometric embeddings
and all open fermion channels. The old charged tower alone has 80 open
excited poles and a diagonal width floor of 1.66651 even with arbitrary
left mixing. Replacing that interval by the W3 strip gives $x=7.655444$,
first partner $2073.421$, orientation area $1.62453570$ and
$M_W=79.95338$. With the new quark data the free W and Z widths are
2.02645 and 2.43574. This test omits QCD and electroweak loop matching.

Let $p=|h_0|^2$ on each charged and neutral leg. Below the strip gap the
charged matrix is $pU_{\rm PMNS}$, the neutral projector restricted to
the light subspace is $pI$, and
$$
 H_{ee}=H_{\mu\mu}=p^2,\qquad
 \frac{G_\mu}{G_{\max}}=\sqrt{H_{ee}H_{\mu\mu}}=p^2
 =\frac{\Gamma_{Z,\rm inv}}{\Gamma_{Z,\rm inv}^{(p=1)}} .
$$
Here $G_{\max}=1/(\sqrt2 v^2)$. This neglects the sterile projection
bounded by $1.50\times10^{-14}$ in [the seesaw check](../0001/feedback.md).
At $\Lambda_b=v$ the tree result $1.1745730\times10^{-5}$ GeV$^{-2}$
is 1.0070254 times the P299 reference. Fitting that reference at fixed
$v$ forces a muon rate loss $1-(G_{\rm ref}/G_{\max})^2=0.01397465$,
incompatible with the small $7.1511\times10^{-5}$ loss of W3.
Each relative weight
$(B_n/B_0)[(m_0^2+\Lambda_b^2)/(m_n^2+\Lambda_b^2)]^2$ for $n>0$
increases with resolution, so the inverse fit is unique where it exists.
At 512 levels the fit requires $\Lambda_b/v=3.96257$ and lowers the
invisible width from 0.501144 to 0.497648. The receipt uses the original
W3 resolution for predictions. Neither the weak scale nor the strip
position is derived from the GeV interval.

### Finite weak rates

For hydrogen use $q=m_e-\alpha^2\mu_{ep}/2-\Delta_{np}$ and compare
$q,-q,\Delta_{np}-m_e,-\Delta_{np}-m_e$ separately with each neutrino
mass as in [P299](../../../P299-running-coupling-weak-decays/attempts/0002/derivation.md).
All three weights $w_i=|pU_{ei}|^2$ are positive. The control threshold
between the first two masses opens exactly one free channel. With
$m_e=0.51099895$ MeV the rotor capture rates and the core ordering are

| Input | $q$ in MeV | $A_\beta$ | Singlet capture in s$^{-1}$ |
| --- | ---: | ---: | ---: |
| P282 | 0.443709 | +0.098836 | $1.22578\times10^{-9}$ |
| P298 | 0.423268 | +0.025710 | $1.38485\times10^{-9}$ |
| Chiral core | −0.618454 | −0.152183 | 0 |
| Finite core | −0.620619 | −0.152575 | 0 |

For the finite core $\Delta=1.13160477$ MeV, $g_V=0.9999987863$,
$g_A/g_V=1.36904695$. In the allowed static approximation the
spin sum gives $g_V^2+3g_A^2$. Integrating over the two directions
removes the electron–neutrino angular correlation. With electron energy
$E$, momentum $p_e$, $\nu=\Delta-E$, and $a=2\pi\alpha E/p_e$,
$$
 \Gamma_{\beta^-}=\frac{G_{\max}^2|V_{ud}|^2(g_V^2+3g_A^2)}
 {2\pi^3\hbar}\sum_{i\ {\rm open}}w_i
 \int_{m_e}^{\Delta-m_i}p_e E\,\nu\sqrt{\nu^2-m_i^2}\,
 \frac{a}{1-e^{-a}}\,dE .
$$
Use MeV throughout this integral. Taking $E-m_e=(\Delta-m_i-m_e)\sin^2\theta$
regularizes both endpoints. Orders 48 and 96 agree within $10^{-8}$
relative. The point-proton factor raises the plane-wave result
$4.88899\times10^{-4}$ to $5.06948\times10^{-4}$ s$^{-1}$, giving a
lifetime of 1972.59 s. Keeping the old $0.7118044$ MeV electron instead
gives 5747.96 s. Recoil, radiative terms and a precision nuclear model
are outside this calculation. The mass exclusion in P304 still applies
to these core diagnostics.

## 2. Why the partners enhance production

Write $Q=\sum H_a^\dagger H_a$ and $\lambda=c h_b$ with
$c=c_0 r^2/(1+r^2)$. Uniform linear overlap selects the NN ground
mode. In P303 the light eigenvalue of the mediator matrix is
$m^2+\lambda Q+O((\lambda Q)^2/M_s^2)$. Both real triplets have this
squared mass. The positive Majorana mass is its square root, so at
leading order
$$
 \partial_Q m_F=\lambda/(2m),\qquad
 y_j=\lambda v(T)r_j/(2m),\qquad g_{ij}=\lambda\delta_{ij}/(2m).
$$
The two identical Majorana fields cancel the $1/2$ in the interaction
when taking the vertex. The same identical-pair phase-space divisor
remains as for real scalar daughters. The scalar bilinear spin sum is
$\operatorname{tr}[(\not p+m)(\not q-m)]=4(p\cdot q-m^2)=2(s-4m^2)$.
For one triplet with scalar amplitude $A$, summing distinct final states
therefore gives
$$
 2|A|^2+2(s-4m^2)|A/(2m)|^2=\frac{s}{2m^2}|A|^2 .
$$
This holds for the full contact plus scalar-exchange amplitude through
order $\lambda^2$ in the rate. The Majorana term is suppressed as
$\beta^3$ at threshold, with $\beta=(1-4m^2/s)^{1/2}$.
All species are assumed stable and degenerate. The unpopulated P303
spectators have no portal. A frozen fermion vertex, a negative production
weight, or multiplication by a constant count would each change the cut.

For an even mode of timelike mass $M_j$, the single real triplet width
is $3\lambda^2 v(T)^2r_j^2\beta/(32\pi M_j)$ above threshold.
Multiply by $M_j^2/(2m^2)$ and by
$M_j^2T\sum_{n\ge1}K_1(nM_j/T)/(n\pi^2)$ for the paired number
source including two daughters. Under the constant-bath assumptions of
0001 the Maxwell–Boltzmann Bessel moment $3\pi/2$ gives the independent
paired check $0.39791907(125.25)^2/(2m^2)=29.06502$ at $c=1$.

## 3. A radial thermal free energy and its limits

Use the P305 vacuum direction $n_i=v_i/v$ and the squared field $y$
on that ray. For a quadratic plus quartic potential, stationarity at $v$
and the even Hessian $\mathcal H$ fix the whole restriction up to a
constant,
$$
 V(y)=\frac{\lambda_H}{4}(y-v^2)^2,\qquad
 2\lambda_H v^2=n^T\mathcal H n=\sum_j r_j^2m_j^2
 =15711.4332\ {\rm GeV}^2.
$$
The sum includes all 62 modes. The result $\lambda_H=0.130495744$
agrees independently with minus four times the dimensionless depth
in P305. It differs from the coefficient of the isotropic term alone.

Let $p_0(T)$ be the vacuum-mass ideal-gas pressure of [0001 §4](../0001/derivation.md#4-thermal-evolution),
using the new masses. The photon and gluons give 18 polarizations, W and
Z give 9, the four even and three odd/charged multiplets give 13, and
neutrinos give six helicities. Charged leptons and quarks have 4 and
12 states per flavor respectively. Include 24 fermionic states per
excited strip level through 10 TeV. Take the other heavy species,
including the alignment sector and vectorlike flavor completion, to be
thermally negligible. At the highest tested temperature 300 GeV a
14.689 TeV species has $M/T>48$. No initial heavy population is assumed.

At the vacuum the free-energy derivative for one degree of freedom
with respect to its squared mass is $\int d^3p\, f/(2E(2\pi)^3)$.
Linearize the thermal free energy in $y-v^2$ there and retain the
exact vacuum quartic on the ray,
$$
 \mathcal F(y,T)=-p_0(T)+V(y)+\tfrac12 t(T)(y-v^2),\qquad
 t(T)=\sum_i d_i a_i\int \frac{d^3p}{(2\pi)^3 E_i} f_i,
 \qquad f_i=(e^{E_i/T}-\epsilon_i)^{-1}.
$$
Use $\epsilon_i=1$ for bosons and $-1$ for fermions. The slopes
$a_i=\partial_y m_i^2$ are $m_i^2/v^2$ for the massive gauge and
ordinary charged fermion poles, zero for the fixed strip masses and
massless species. For scalars use the radial interaction
$\lambda_H(\sum_i\Phi_i^2)^2/4$. Its Hessian along the ray has derivative
$\lambda_H(I+2nn^T)$, giving $\lambda_H(1+2r_i^2)$ for even modes
and $\lambda_H$ on physical odd and charged directions.
The isotropic interaction is an approximation for vertices away from
the ray. The vacuum eigenvalues and projections remain those of P305.

Completing the square on $y\ge0$ gives $v(T)^2=v^2-d$ with
$d=\min(t/\lambda_H,v^2)$. The monotone shift reaches
$\lambda_H v^2$ at $T_c=167.98239$. With $D_T=T\partial_T$, the same
free energy fixes all thermodynamic corrections,
$$
\begin{aligned}
 p &=p_0+dt/2-\lambda_H d^2/4,&
 s_{\rm bath}&=s_0+d D_Tt/(2T),\\
 \rho &=T s_{\rm bath}-p,&
 D_T s_{\rm bath}&=D_Ts_0+
 \frac{d(D_T^2t-D_Tt)+(D_Td)D_Tt}{2T}.
\end{aligned}
$$
At fixed momentum $D_T f=e f(1+\epsilon f)$ and
$D_T^2 f=D_T f[e(1+2\epsilon f)-1]$ for $e=E/T$.
The calculation uses 96 Gauss nodes in $p/T\in[0,50]$.
Log-step differences of pressure and energy check $p'=s_{\rm bath}$
and $\rho'=T s_{\rm bath}'$ within $10^{-8}$ relative. Pressure,
entropy and energy agree on the two sides of the transition. The
heat capacity jumps because $D_Td$ changes from $D_Tt/\lambda_H$ to zero.

Two obstructions delimit this approximation.

1. **The vacuum direction does not stay stationary in general.**
   At field $a v n$ the transverse vacuum gradient is
   $v(a^3-a)(I-nn^T)\mathcal H n/2$ by homogeneity and stationarity.
   An isotropic thermal mass contributes zero to this projection.
   At $a=1/\sqrt2$ the first four terms of
   $\sum_j r_j^2(m_j^2-n^T\mathcal H n)^2$ alone imply a transverse
   force of at least $34343$ GeV$^3$. A full thermal solution must
   allow rotations or supply an additional transverse force.
2. **The static curvature need not be the timelike pole.** The broken
   radial curvature $2\lambda_H v(T)^2$ tends to zero. Substituting it
   for the lightest pole squared while keeping the next pole at
   $m_2^2+t$ opens a real intermediate state at $112.35833$. There
   $4(2\lambda_H v(T)^2)=m_2^2+t$ and the exchange residue divided by
   the portal coupling is $7.99428$ GeV$^2$. Simply adding the zero-width
   scattering integral to the decay rate then fails. This case would
   require spectral widths and removal of the real intermediate state.

For collisions take hard timelike poles $M_i^2=m_i^2+\eta t$ with
$\eta=1$ and frozen directions. This explicit spectral assumption leaves
every retained pole below the lightest pair cut because
$4m_1^2>m_4^2$ and $\eta\ge0$. Test $\eta=0,2$ separately. Above
$T_c$ the three longitudinal directions enter the collision sum as
three extra scalar partners with the lightest mass. They are already
counted in the vacuum tangent pressure. The linearized free energy
is a defined mean-field model. Near restoration its truncation error
has no small-parameter bound.

## 4. Bose collision integral and high-energy behavior

The single-triplet amplitude divided by $\lambda$ is
$$
 A_{ij}(s)=\delta_{ij}+2\lambda_H v(T)^2
 \sum_{k=1}^4\frac{\delta_{ij}r_k^2+
 (\delta_{ik}r_j+\delta_{jk}r_i)r_k}{s-M_k^2}.
$$
The second term is the third derivative of the radial quartic times
the propagator and portal vertex. On odd and charged modes $r_i=0$.
After the incident flux cancels, the number source from scalar pairs is
$$
 \gamma_{\rm sc}=\frac{3\lambda^2}{64\pi}
 \sum_{ij}\int\frac{d^3p_i\,d^3p_j}{(2\pi)^6 E_i E_j}
 f_i f_j\,\beta\,|A_{ij}(s)|^2\,\frac{s}{2m^2}.
$$
The sum counts ordered incoming pairs. The factor of two daughters
cancels the incoming divisor, leaving the identical outgoing divisor.
All retained channels are above the daughter threshold. Other bath cuts,
including fermion and vector annihilation, would need their own
resonance treatment. The present truncation does not bound their rates.

To evaluate both the unit and $s$ moments, expand the two Bose factors
in positive harmonics $l,n$. For $a=M_i/T$, $b'=M_j/T$, let
$B=la+nb'$, $u\ge0$, $w=u(2B+u)/(l\,n)$. The rescaled total invariant is
$(lp_i+np_j)^2/T^2=(B+u)^2$. Thus
$s/T^2=(a+b')^2+w$. The [invariant integral of 0001](../0001/derivation.md#scalar-pairs-with-bose-statistics)
for a kernel $K(s)$ becomes
$$
 \frac{T^4}{8\pi^4}\sum_{l,n\ge1}\int_0^\infty
 \frac{\sqrt{w(w+4ab')}}{l\,n}\,K_1(B+u)\,K(s)\,du .
$$
Use generalized Laguerre weights $u^{1/2}e^{-u}$, truncate the pair
sum at $B=42$ and the decay harmonics at $nM_j/T=46$.
At unit kernel with zero daughter mass the first $s$ moment factorizes
as $(M_i^2+M_j^2)I_{-1,i}I_{-1,j}+2I_{0,i}I_{0,j}$, where
$I_k=\int d^3p\,E^kf/(2\pi)^3$. An independent momentum and angle
quadrature at unequal incoming masses and nonzero threshold checks the
exchange amplitude and both moments to $10^{-7}$ relative.

For fixed relativistic mass ratios and a contact interaction, the
single scalar reaction density scales as $T^4$. The extra $s$ weight
makes the paired density scale as $T^6/m^2$. During radiation domination
with constant degrees of freedom this produces a term linear in $T_R$.
The verifier tests the finite-temperature version by changing $T_R$
from 200 to 300 while holding the potential fixed.

**EFT checks.** At the fit $\lambda v^2/(2m^2)=7.58\times10^{-11}$,
$y_{\rm radial}=3.20047\times10^{-12}$ and the contact coefficient
is $1.30442\times10^{-14}$ GeV$^{-1}$. Set the test cutoff $E_*=10^4$,
below the heavy sterile floor 10091, the alignment threshold and the
28284 mediator. For at most 16 diagonal and 12 ordered off-diagonal
initial states, $|A_{ij}|\le A_* = 1+3(2\lambda_H v^2)/(4m_1^2-m_4^2)$.
Consequently the Frobenius bound on the retained transition partial
wave is $\lambda A_*\sqrt{28\cdot3/2}\sqrt{s}/(16\pi m)$, at most
$1.42\times10^{-10}$ below the cutoff. This uses the spin sum and
overcounts identical channels for a conservative bound. It only tests
the portal block of the coupled-channel matrix.

To bound the contribution of the extrapolated kernel above $E_*$, use
$T'=E_*/6>T$ and
$f(E,T)\le e^{-E(1/T-1/T')}f(E,T')$ for incoming bosons of fixed
mass. Since $E_i+E_j\ge\sqrt s$, the integral before the rate
prefactor is bounded in this region by
$$
 e^{-E_*(1/T-1/T')}\frac{28A_*^2}{2m^2}
 \left(2I_1 I_{-1}+2I_0^2\right).
$$
The moments on the right use massless bosons at $T'$ since each
$E^k f(E,T')$ decreases for $k=-1,0,1$. Their values are
$T'^2/12,\ \zeta(3)T'^3/\pi^2,\ \pi^2T'^4/30$ in that order.
The integrated envelopes at $c=1$ are $2.68\times10^{-13}$ and
$9.43\times10^{-7}$ in abundance units at the two reheating temperatures.
This bounds the high-energy tail of the adopted kernel. New production
couplings, initial heavy relics and additional light states would
require a new calculation.

## 5. Evolution and calibration

Use the total number yield $Y=n/s_{\rm bath}$ with no initial population.
Entropy conservation and $\dot n+3Hn=\gamma$ give
$$
 H^2=\frac{\rho+V_{\rm swap}}{3D},\qquad
 \frac{dY}{d\log(T_R/T)}=
 \frac{\gamma}{s_{\rm bath} H}
 \frac{D_Ts_{\rm bath}}{3s_{\rm bath}},\qquad
 \Omega h^2=2.742\times10^8(m/{\rm GeV})Y .
$$
The integration stops at 2 GeV, well below the lowest scalar pole.
The source is independent of $Y$ at this order. For one degree of
freedom $f\ge e^{-E/T}/2$ gives the conservative equilibrium floor
$m^2T K_2(m/T)/(4\pi^2s_{\rm bath})$. At the match the final yield
is $5.18\times10^{-7}$ of the smallest sampled floor and the peak
source divided by the local floor is $2.62\times10^{-8}$.
These are checks of chemical dilution. They do not constrain pointwise
occupation numbers for an arbitrary nonthermal momentum distribution.

The replay doubles the 32 and 112 log-temperature intervals above and
below $T_c$, and the Laguerre order from 24 to 48. Independent DOP853
evolution of the piecewise cubic source and direct Simpson integration
give 35.13948391 and 35.13948388. The coarse result is 35.13948405.
These differences measure numerical stability of the selected model.

| Source | $\Omega h^2/c^2$ at $T_R=200$ | At $T_R=300$ |
| --- | ---: | ---: |
| Two real triplets from decays | 0.913141 | 0.913141 |
| Majorana triplet from decays | 32.945578 | 32.945578 |
| Two real triplets from scattering | 0.001367 | 0.002185 |
| Majorana triplet from scattering | 1.279398 | 2.978782 |
| **Total** | **35.139484** | **36.839686** |

At $T_R=200$ the abundance match is $\lambda=2.7034812\times10^{-13}$
or $c_0=0.11687535$ for $r=1$. Taking $c_0=r=1$ gives 8.78487.
Only scattering changes above $T_c$ because $v(T)=0$ there. With
reheating at 20, 60 and 120 the total coefficients become 3.11670,
27.32516 and 33.75091. Dropping the entropy derivative gives 33.69035.

| Thermal variation at $T_R=200$ | $T_c$ | $\Omega h^2/c^2$ |
| --- | ---: | ---: |
| Halve the thermal response $t$ | 219.97 | 36.04568 |
| Double $t$ | 130.80 | 33.66316 |
| Keep vacuum timelike poles | 167.98 | 35.07897 |
| Double the hard squared-mass shift | 167.98 | 35.18983 |

The table samples model changes. Its spread is not a confidence interval.
The old single-triplet calculation with updated quark data, stored under
`relic`, gives 0.40614144 at $c=1$, using the prescribed $T_c=160$
in `inputs`. With the new pressure and poles, **one** scalar triplet
gives 0.45725382. The separate `paired` block contains the new match.
The original local coupling control still opens 100 NN levels and the
residual mediator alone gives 0.144. Any initial yield adds directly to
the dilute solution in the absence of entropy release.

Finally, `feedback` replays the [unpaired loop and body charges](../0001/feedback.md)
with the new inputs. Its light loop gives $-7.721\times10^{-8}$ GeV$^4$.
Static pairing removes that particular sensitivity. At the **paired**
fit the fluctuating-Higgs band still gives $7.505\times10^{-26}$ GeV$^4$,
or $2.9703\times10^{21}$ swap units. The [global constraint calculation](global_response.md)
tests an additional way to remove homogeneous terms and shows why history
and local force contrasts remain relevant. The radiation solution above
assumes a matched background.

The [Lean module](../../../../formal/Emergence/WeakCompletionDMRelic.lean)
adds the mass derivative, spin reduction, paired cut, shifted threshold,
radial minimization, common-filter identity and global pressure lemmas.
The numerical spectra, collision integrals, thermal assumptions and
radiative completion remain outside those formal statements.
