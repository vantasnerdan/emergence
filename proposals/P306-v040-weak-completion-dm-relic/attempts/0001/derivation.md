# P306 · Weak boundary currents and production of the shadow triplet

[Proposal](../../proposal.yaml) · [Verifier](verify_p306.py) · [Receipt](results.json) · [Vacuum and body charges](feedback.md) · [Lean](../../../../formal/Emergence/WeakCompletionDMRelic.lean)

**Scope.** This is a four-dimensional gauge representation and a dilute
production calculation on the matched P303 background. The old charged
tower fails a width test even with arbitrary left mixing. A separate
electroweak interval removes that obstruction at the cost of new length
and mass inputs. A radial portal can populate the triplet, but its finite
vacuum correction already exceeds the free swap energy by 39 orders of
magnitude in the specified scheme. Using the matched background requires
extra vacuum matching.

The calculation implements the W1–W3 and D1–D2 hypotheses of Fleet
entries 1778–1782, with the shared inputs of 1805. The [common input
module](../../../../scripts/frontier_inputs.py) reads the a737c4e receipts.
P303 supplies $D,L_\chi,V_{\rm swap}$, P304 supplies the mass splittings
and axial ratios, and P305 supplies the scalar mass eigenvectors,
VEVs, fermion masses, PMNS and CKM data. The receipt keeps the scalar
projections used below. Its upstream mixing matrix is in P305.
All masses below are in GeV unless indicated.

## 1. A gauge representation with finite resolution

Work in a canonical KK basis. For a parent squared-mass operator $A$,
minimize $\langle h,(A+\Lambda_b^2)h\rangle/2-\Lambda_b^2
\operatorname{Re}\langle\delta_L,h\rangle$, then normalize the solution.
Choosing each real eigenfunction's phase at the left end yields
$b_n=\langle n|\delta_L\rangle\ge0$ and
$$
 h_n=\mathcal N b_n\frac{\Lambda_b^2}{m_n^2+\Lambda_b^2},
 \qquad \sum_n|h_n|^2=1 .
$$
This is a hypothesis about the transverse interaction. For bounded $b_n$
and $m_n\sim n$, both the norm and $\sum_n m_n^2|h_n|^2$ converge.
The raw endpoint sequence on the strip has $b_n^2\to2$ and no finite
norm. On the P290 interval the five P299 modes already give the upper
bound $|h_0|^2\le0.999903503$ at $\Lambda_b=U$.

Use three columns each of $E,N$ to embed the weak directions into charged
and neutral left spaces, respectively. With separate orthogonal supports
and $E^\dagger E=N^\dagger N=I$, let
$$
 T^+=NE^\dagger,\quad T^-=EN^\dagger,\quad
 2T^3=P_N-P_E,\quad P_A=AA^\dagger,\quad Y=Q-T^3.
$$
Here $Q$ is zero on neutrals and $-1$ on charged leptons. Multiplication
gives $T^+T^-=P_N$, $T^-T^+=P_E$, $[2T^3,T^\pm]=\pm2T^\pm$
and $[Y,T^\pm]=0$. Each right-handed tower consists of singlets.
With $n$ levels per family the $n-1$ extra left singlets and their
right partners are vectorlike. The one doublet and remaining right
singlets use the usual quark and lepton hypercharges with three quark
colors, so the chiral anomaly content is unchanged and there are four
doublets per family. No second electromagnetic generator is introduced.

For a Dirac mass matrix $\mathcal M$ on either space,
$$
 \mathcal M=(1-P_A)\mathcal M+A\,vY_A/\sqrt2,\qquad
 Y_A=\sqrt2 A^\dagger\mathcal M/v .
$$
The first term is orthogonal to the gauged row. The second is a Yukawa
along the VEV or its conjugate. A neutral singlet Majorana matrix can
be added before integrating out the sterile sector. The finite Dirac
split in the verifier is a reconstruction test, including a neutral
Dirac comparator. The light neutrino data used in rates are the P305
post-seesaw masses and rotations at leading order in the heavy-singlet
expansion. No second Dirac fit or microscopic derivation of the Yukawa
rows is used.

For $k=p_{\rm in}-p_{\rm out}$, anticommuting the incoming slash through
$P_L$ and applying both on-shell equations gives
$$
 k\cdot J^+=\frac{g_2}{\sqrt2}\bar u_o T^+
 (m_i P_R-m_o P_L)u_i
 = M_W\bar u_o\frac{\sqrt2}{v}T^+(m_i P_R-m_o P_L)u_i .
$$
This is the Goldstone vertex of the same Yukawa projection. The replay
checks the spin-summed external projectors as matrices on 36 light
and first-excited transitions, with relative residual below $2\,10^{-13}$.
Swapping chiralities produces at least 0.69 relative error. At 24 levels
the matrix products agree within $10^{-12}$. Rescaling the charged
embedding by 1.05 or the neutral embedding by 0.90 gives errors above
0.09. The former changes the inclusive squared current norm from
$\operatorname{Tr}P_E=3$ to 3.3075. Bare masses for the full tower also
fail the projection test.

## 2. The charged tower and electroweak calibration

Set $e^2=4\pi/127.95$, $s_W^2=0.23122$, $g_2=e/s_W$,
$g_Y=e/\sqrt{1-s_W^2}$ and $g_Z^2=g_2^2+g_Y^2$. With
$M_Z=91.1876$ the independent tree input is
$v=2M_Z/g_Z=245.354897$. P305 satisfies $\sum_i v_i^2=v^2$.
Then
$$
 M_W=g_2v/2=79.953379,\qquad
 G_{\max}=g_2^2/(4\sqrt2 M_W^2)=1.174615\,10^{-5}\ {\rm GeV}^{-2}.
$$
The overall scale comes from $M_Z$. Precision matching would require a
common renormalization scheme and loop corrections.

For a charged Dirac pole let $r=m^2/s$ and
$F(r)=\sqrt{1-4r}(1+2r)$ below threshold in $r$, zero for $r\ge1/4$.
A pure vectorlike singlet adds $F(r)$ to the photon-only point-muon
normalized cross section. Its Z width is
$g_Z^2 M_Z s_W^4 F(m^2/M_Z^2)/(12\pi)$, or 71.449 MeV in the massless
limit. More generally the diagonal width is
$$
 \frac{g_Z^2 M_Z}{24\pi}\sqrt{1-4r}
 [(1-r)(g_L^2+g_R^2)+6r g_Lg_R] .
$$
The bracket is at least $(1-4r)g_R^2$ by $2|g_Lg_R|\le g_L^2+g_R^2$.
The right-handed coupling remains $g_R=s_W^2$ for every charged
excitation. Replaying the P299 Prüfer problem through 96 modes gives
80 excited poles open at the Z for one P290 tower, starting at 1.077661.
They add $\Delta R_\gamma=2.5474$ at 5 GeV and 6.5466 at 10 GeV.
At the Z their pure-singlet sum is 5.0421 GeV. Even the diagonal
lower bound with arbitrary left mixing is **1.6665 GeV** before any
additional off-diagonal channels. This is incompatible with adding
these states to the usual visible channels, given the
[PDG Z width of 2.4952 ± 0.0023 GeV](https://pdg.lbl.gov/2021/tables/rpp2021-sum-gauge-higgs-bosons.pdf#page=2).

### Replacing the charged interval

Keep the neutral package on the P303 matter slab. Place the charged
strip on the continued cigar with conformal length $\ell_W=U/v$ and
outer-to-inner warp ratio ten. Solving both conditions gives
$s_{\rm in}=6.55831$, $s_{\rm out}=8.86090$ and
$a_{\rm in}=534.352$. In unit conformal coordinate $y$, take
$Q_y=\partial_y+x$, $R(0)=L(1)=0$. Then
$(-\partial_y^2+x^2)L=\lambda^2 L$ with $L'(0)=-xL(0)$.
For $x>1$ there is a single subgap pole. The function
$\kappa\coth\kappa$ increases from one since
$\sinh(2\kappa)>2\kappa$. The higher poles are discrete interval
levels above the gap. The solutions and unit-norm left weights are
$$
\begin{aligned}
 x&=\kappa\coth\kappa,& \lambda_0&=\kappa/\sinh\kappa,&
 B_0&=2\kappa^2/(x-\lambda_0^2),\\
 x&=k_n\cot k_n,& \lambda_n^2&=x^2+k_n^2,&
 B_n&=2k_n^2/(\lambda_n^2-x).
\end{aligned}
$$
Here $n\pi<k_n<(n+1/2)\pi$, $n\ge1$. Integrating the squares of
$\sinh[\kappa(1-y)]$ or $\sin[k_n(1-y)]$ gives $B_n$ after dividing
the squared left value by the norm. Reflection gives the right profile.
This changes the electron profile in P295. Its old proton contact integral
would require a new photon Green function spanning the two intervals.

Calibrate the single parent mass $v\lambda_0$ to the largest P305
charged-lepton singular value 1.77860444. This gives $x=7.655444$,
$m_1=2073.421$ and no excited Z or W channels. The flavor prescription
splits only the light subspace. Apply the filter **before** flavor
projection, with $\Lambda_b=v$ and the common parent spectrum for
both lepton sectors. In the charged basis use $E=I_3\otimes h$,
$N=(I_3\otimes h)U_{\rm PMNS}^\dagger$ on its own space. Thus the
accessible charged current is $|h_0|^2 U_{\rm PMNS}$. The neutrino
masses enter the final kinematics. They do not set the filter scale.

From $B_n<2$, bounding the decreasing heavy summand by its integral
over $n>0$ gives
$$
 1-|h_0|^2
 \le\frac{(1+\lambda_0^2)^2}{2B_0(1+x^2)^{3/2}}
 =7.0971\,10^{-5}.
$$
At 512 levels the weight lost per leg is $1.78782\,10^{-5}$, with
omitted weight below $3.36\,10^{-12}$ using $\sum_{n\ge N}n^{-4}
\le1/[3(N-1)^3]$. Increasing the resolution scale to $10v$ loses
5.95% per leg. For $H_{jj}=\sum_{i\ {\rm open}}|C_{ji}|^2$ the
tree muon rate loses $1-H_{ee}H_{\mu\mu}=7.15110\,10^{-5}$.
$G_\mu^{\rm tree}=G_{\max}\sqrt{H_{ee}H_{\mu\mu}}=
1.174573\,10^{-5}\ {\rm GeV}^{-2}$. P299's tree phase space then
gives $2.1724\,\mu{\rm s}$ with the P305 masses. This still differs
from the benchmark normalization.

For the parent determinant at Euclidean momentum $t$, the left transfer
entry is $\cosh w-(x/w)\sinh w$, $w=\sqrt{x^2+t^2}$. Reversing $x$
gives ratio $e^{-2x}$ at zero and unity at large $t$. P299's subtracted
orientation area is $2x/(3\pi)=1.62453570$ per parent tower. The
independent sum of $\ln(m_n^-/m_n^+)$ uses
$k_n^\pm=(n+1/2)\pi\mp\arctan(x/k_n^\pm)$, giving tail
$2x/(\pi^2N)+O(N^{-3})$ and area 1.624535705 at $N=512$.
This comparison precedes the flavor splitting.

For each open W channel multiply $g_2^2M_W|C_{ij}|^2/(48\pi)$ by
$\sqrt{(1-r-t)^2-4rt}[1-(r+t)/2-(r-t)^2/2]$ with $r,t$ the two
mass ratios squared. Use the diagonal Z formula above and the neutral
projector $P_N/2$ neglecting sub-eV kinematics at the Z. The open
quarks use P305's masses and CKM matrix with three colors. Free fermion
widths total 2.00765 for W and 2.41465 for Z, including 0.50114 invisible.
These diagnostics omit QCD and electroweak corrections. The full
branch-dependent channels are recorded in `W3.pole_widths`.

### Weak thresholds

Use P299's $q=m_e-\alpha^2\mu_{ep}/2-\Delta_{np}$ for capture.
For each nonzero weight $|C_{ei}|^2$ compare $q,-q,\Delta_{np}-m_e$
and $-\Delta_{np}-m_e$ separately with $m_i$ for capture, bound
neutron decay, free neutron decay and free proton decay. The replay
keeps the old electron mass as a kinematic control. Rates use one
lepton vertex, $G_{\max}^2 |C_{ei}|^2|V_{ud}^{305}|^2$, and P299's
static spin factors. The P304 input splittings are held fixed.

| P304 branch | $q$ at old $m_e$ (MeV) | $q$ at strip $m_e$ (MeV) | Strip singlet capture (s⁻¹) |
|---|---:|---:|---:|
| P282 | 0.644509 | 0.443709 | $1.2871\,10^{-9}$ |
| P298 | 0.624068 | 0.423268 | $1.4541\,10^{-9}$ |
| Core | −0.417654 | −0.618454 | 0 |

All three neutrinos contribute on either open branch. Only the core
opens bound and free neutron decay. A threshold between the two lowest
neutrino masses opens just the first free channel. This is conditional
on the P305 aligned seesaw. Its rank-one control cannot supply the
three masses used here.

## 3. The triplet and the common length

Use $X=L_\chi^{-1/2}\int dz\,\vec\chi(z)$ for the surviving P294 NN
triplet. A uniform linear coupling integrates every higher cosine mode
to zero. A heavy triplet $Z_s$ realizes this selection with
$$
 V=\tfrac12 M_s^2|Z_s-rX|^2
 +\tfrac12 m_\chi^2(|Z_s|^2+|X|^2)
 +\tfrac12 c_0 h_b\sum_a H_a^\dagger H_a |Z_s|^2 .
$$
The light eigenvector in $(X,Z_s)$ is $(1,r)/\sqrt{1+r^2}$. Hence
$\lambda=c h_b$ with $c=c_0 r^2/(1+r^2)$ for the light radial portal.
This preserves $O(3)$ and its central parity. We take $r=1$ and
$M_s=20$ TeV as illustrative inputs. The heavy eigenmass 28.28 TeV
gives $\exp(-M_{\rm heavy}/T_R)=3.8\,10^{-62}$ for $T_R=200$.
Assume no primordial heavy population and no other production coupling.
The dimensionless background minimizes $\int_0^{L_\chi/2}|h'+bh|^2dz$
with $h(0)=1$ and a free far endpoint. The zero-energy solution is
$h_b=e^{-b L_\chi/2}=4.6262641\,10^{-12}$. It represents a static
profile, with any propagating fluctuations assumed above reheating.

The independent odd-winding check uses $u_k=(2kL_\chi)^{-1}$ and
$$
 V_{\rm swap}=\frac{U^4}{4\pi^2}\sum_{k=1,3,\ldots}
 \frac{h_b^{4k}}{k}(2b^2u_k^2+6bu_k^3+6u_k^4).
$$
Using P303's $L_\chi=2.081580354$ gives $2.52659\,10^{-47}$
GeV$^4$ with relative error below $10^{-10}$. Terms beyond $k=11$
are negligible at this gap. Thus varying the same length changes
production as $h_b^2$ and the leading free vacuum as $h_b^4$ times
a known polynomial. The [feedback calculation](feedback.md) gives
$\Delta V/V_{\rm swap}=-3.05\,10^{39}$ for the light-triplet loop
at the matched coupling and subtraction scale $m_\chi$. It also treats
the pressure derivative and recomputes composite charges with the new
electron. The following history assumes renormalization conditions
retaining the P303 solution.

## 4. Thermal evolution

Take an adiabatic bath and an initially empty, dilute shadow. For
$Y=n_\chi/s$, summed over all three components, define
$u=\ln(T_R/T)$. The number equation
$\dot n_\chi+3Hn_\chi=\gamma$ and entropy conservation give
$$
 s=\frac{2\pi^2}{45}g_sT^3,\quad
 H^2=\frac{\pi^2g_\rho T^4/30+V_{\rm swap}}{3D},\qquad
 \frac{dY}{du}=\frac{\gamma}{sH}
 \left(1+\frac13\frac{d\ln g_s}{d\ln T}\right).
$$
Here $D=5.929225\,10^{36}$ GeV$^2$ comes from P303. The source
includes two daughters per event. It is independent of $Y$ at leading
order in the tiny portal, so $Y=Y_{\rm initial}+c^2Y_1$. Inverse
reactions and final-state occupation factors are neglected. At the
match the peak $dY/du$ is below $4\,10^{-11}$, far below a relativistic
equilibrium yield during production.

### Thermal inputs and scope

The verifier specifies an ideal-gas equation of state with fixed
vacuum masses. For each species write $p/T=w$, $z=m/T$,
$e=\sqrt{w^2+z^2}$, $f=(\exp(e)-\epsilon)^{-1}$ with $\epsilon=+1$
for bosons and $-1$ for fermions. With multiplicities $d_i$,
$$
 g_\rho=\frac{15}{\pi^4}\sum_i d_i\int w^2 e f\,dw,\qquad
 g_s=\frac{45}{4\pi^4}\sum_i d_i\int w^2(e+w^2/(3e))f\,dw .
$$
Differentiating the occupation entropy at fixed $w$ replaces the
last integrand by $w^2z^2f(1+\epsilon f)$ for $d g_s/d\ln T$.
A 96-point rule on $[0,50]$ and five log-step derivative checks give
the Jacobian within $10^{-8}$. For example $(g_s,g_\rho)$ changes
from $(87.86,88.27)$ at 20 to $(115.89,116.53)$ at 200.

The bath counts photons, gluons, W and Z, six light neutrino helicities,
P305 charged leptons and quarks, four even scalar modes, three sets
of odd and charged modes with multiplicity three each, and the
Boltzmann-suppressed charged and neutral strip partners (24 states per
level through $m=50T_R$). The boson count already includes the three
longitudinal vector degrees of freedom. P305's remaining doublet
levels and singlet alignment scale exceed $50T_R$. Other hidden sectors
are assumed unpopulated.

For collision kinematics choose $m_j^2(T)=m_j^2+0.4T^2$ and
$v(T)=v\sqrt{[1-(T/T_c)^2]_+}$ with $T_c=160$. The VEV direction
and real scalar mixing are frozen. Above $T_c$ the three longitudinal
directions enter scalar scattering as three additional real partners
of the lightest scalar. This is a prescribed quasiparticle interpolation.
The EOS uses the separate fixed-mass approximation to avoid differentiating
a temperature-dependent Hamiltonian without its background free energy.
No interacting QCD EOS, finite-temperature minimum of P305, thermal
self-energy calculation or first-principles reheating model is supplied.
For a comparison of statistical and thermal effects see
[Lebedev and Toma, *Relativistic Freeze-in*](https://arxiv.org/abs/1908.05491).

### Decays and the constant-bath check

For even mode $j$, $r_j=\sum_i v_i R_{ij}/v$ with mass eigenvectors
in the columns of $R$. Orthogonality gives $\sum_j r_j^2=1$.
The four light absolute projections are 0.99954345, 0.02730144,
0.00989700 and 0.00834147. In the following rates $m_j$ denotes
the thermal mass. The trilinear is $\lambda v(T)r_j$. Two-body phase
space with identical daughters gives
$$
 \Gamma_j=\frac{3\lambda^2 v(T)^2r_j^2}{32\pi m_j}
 \sqrt{1-4m_\chi^2/m_j^2}\,\Theta(m_j-2m_\chi),\qquad
 \gamma_j=\frac{m_j^2 T\Gamma_j}{\pi^2}
 \sum_{n\ge1}\frac{K_1(nm_j/T)}{n}.
$$
The sum follows by expanding the Bose function in the time-dilated
decay integral $2\Gamma_j\int d^3p\, f\,m_j/[(2\pi)^3 E]$.

For one aligned scalar at 125.25 with vacuum inputs, constant
$g_s=g_\rho=106.75$, pure radiation and Maxwell–Boltzmann statistics,
put $x=m_h/T$. The source becomes
$45\Gamma x^3 K_1(x)/(2\pi^4 g_s H(m_h))$ per unit $x$.
The Bessel moment $4\Gamma(5/2)\Gamma(3/2)=3\pi/2$ gives
$Y_\infty=135\Gamma/(4\pi^3g_s H(m_h))$, checked by direct quadrature.
Using $\Omega_\chi h^2=2.742\,10^8(m_\chi/{\rm GeV})Y_\infty$ gives
$0.39791907\,c^2$, agreeing with
$0.40073\,c^2(245.354897/246.22)^2$. The coefficient at the original
shadow length is 0.001380. The old 246.22 reference enters only the
comparison. The constant-bath match on this branch is $c=0.549153$.

### Scalar pairs with Bose statistics

Use the radial contact plus off-shell exchange from an approximate
$O(N)$ quartic $\lambda_H(\sum_i\Phi_i^2)^2/4$ for active real fields,
with $2\lambda_H v^2=m_{h,0}^2$. This is a separate approximation
to the cubic interactions. We retain the P305 two-point data.
Differentiating the quartic three times along the background gives
$2\lambda_H v(T)(\delta_{ij}r_k+\delta_{ik}r_j+\delta_{jk}r_i)$.
Writing $r=0$ on the odd and charged directions, the amplitude divided
by the portal coupling is
$$
 A_{ij}(s)=\delta_{ij}
 +2\lambda_H v(T)^2\sum_{k=1}^4
 \frac{\delta_{ij}r_k^2+(\delta_{ik}r_j+\delta_{jk}r_i)r_k}{s-m_k^2(T)} .
$$
Only absolute projections enter the squared amplitudes. Every retained
exchange pole lies below the lowest pair energy, since at zero
temperature $219.34<2(125.25)$ and the common positive thermal
mass squared increases the separation in $s$. No real intermediate
scalar is counted twice. PeV poles are integrated out. Higher powers
of the portal and other bath reactions are outside this truncation.

Write $\mathcal F=\sqrt{1-4m_\chi^2/s}|A_{ij}|^2$ with the final
threshold imposed. The source for ordered pairs is
$$
 \gamma_{\rm sc}=\frac{3\lambda^2}{64\pi}\sum_{ij}I_{ij},\qquad
 I_{ij}=\int\frac{d^3p_i\,d^3p_j}{(2\pi)^6 E_i E_j}
 f_i f_j\,\mathcal F((p_i+p_j)^2).
$$
The invariant flux cancels the incident momentum in the cross section.
The identical final pair supplies $1/2$. Summing ordered incoming
pairs supplies another $1/2$ canceled by two daughters. Distinct even
channels are therefore counted twice. In the Bose expansions rescale
$p_i\to n p_i$, $p_j\to m p_j$ in each exponential. The pair invariant
becomes $S=(nm_i+mm_j)^2+nm[s-(m_i+m_j)^2]$. Integrating over total
momentum produces $K_1(\sqrt S/T)$. Put $a=m_i/T$, $b'=m_j/T$,
$B=na+mb'$, $t=\sqrt S/T-B$, $d=t(2B+t)/(nm)$. The two-body
phase space and Jacobian give
$$
 \frac{I_{ij}}{T^4}=\frac1{8\pi^4}\sum_{n,m\ge1}\int_0^\infty
 \frac{\sqrt{d(d+4ab')}}{nm}K_1(B+t)
 \mathcal F\!\left(T^2[(a+b')^2+d]\right)dt .
$$
The verifier factors out $\sqrt t e^{-t}$ for generalized Laguerre
quadrature. It truncates at $B=42$ and $nz=46$ for decays. In the
unit-kernel limit this integral factorizes into two one-body moments.
Direct momentum quadrature at three mass ratios checks that limit
and the decay expansion.

### Results and exposing controls

The DOP853 evolution runs from 200 to 2 GeV with separate cubic
interpolants above and below 160. It doubles the log-temperature
interval counts from 16 and 112 to 32 and 224 and the Laguerre order
from 24 to 48. For $c=1$ the integrated coefficient changes by less
than $2\,10^{-9}$. Independent Simpson integration of the fine samples
agrees within $4\,10^{-10}$. These tests measure integration error
under the stated thermal assumptions.

| Source or change | $\Omega_\chi h^2$ at $c=1$ |
|---|---:|
| Lightest scalar decays | 0.40682562 |
| Other even scalar decays | 0.00006640 |
| Scalar pairs | 0.00062240 |
| **Combined** | **0.40751442** |
| Dropping the entropy derivative | 0.39065149 |
| Starting at 60 GeV | 0.34159140 |
| Starting at 20 GeV | 0.04163826 |

Thus $c_0=r=1$ gives 0.101879. Matching 0.12 requires
**$c=0.542649$** or $\lambda=2.51044\,10^{-12}$. The coefficient
depends on the thermal ansatz and the initial conditions.

* Replacing $X^2$ by $\int dz\,\vec\chi^2$ opens at least 100 diagonal
  NN pairs under the lightest scalar, since
  $m_n^2=m_\chi^2+(n\pi U/L_\chi)^2$. Even counting only those
  decays, the produced number weighted by $m_\chi$ gives 32.52
  at $c=1$ under the same dilute assumptions. A late mass density
  would require following the excited-state decays and entropy release.
* An initial triplet yield of one quarter of the target lowers the
  required $c$ to 0.469948. A residual cold mediator population of
  1.2 times the target yield, with one stable daughter per decay,
  already supplies 0.144. The verifier evolves
  $dY_Z/d\tau=-Y_Z=-dY_X/d\tau$ in integrated decay time with no
  entropy release. The sum is conserved. The residual population is
  a deliberate initial-condition mutation.

The twelve Lean theorems cover the finite-channel products,
commutators, on-shell slash identity, weak matching algebra,
same-species pole exclusion, entropy Jacobian and dilute calibration
identities. The spectral roots, mixing data, many-species thresholds,
kinetic integrals and feedback are numerical or analytic checks outside
those formal statements.
