# Derivatives and insertions on the projected pole

## Isospin source

The proton calculation uses $m_u=\bar m+s,\ m_d=\bar m-s$.
Reflection $s\to-s$ exchanges up and down and gives its neutron
mirror with electromagnetism off. Thus $M_p'(0)$ is the coefficient
of $m_d-m_u$ in $M_n-M_p$. The pion masses have no linear strong
shift in this convention. The scalar condensate and its vacuum gap
are flavor singlets. Both P and Q sectors see the same sources.

An additional physical choice is needed for the orbitals away from
the symmetric point. Keep their upper width common, and impose kinetic
balance on the flavor-dependent lower slope at the Gaussian rms
momentum. With $m=\bar m+G$ and $P^2=3/(2L^2)$,

$$
t_i=t\,\frac{\sqrt{P^2+m^2}+m}{\sqrt{P^2+m_i^2}+m_i},
\qquad m_i=m\pm s .
$$

The shared $t$ is varied. This is a particular family of projected
spinors. Replacing both slopes by the common $t$ even at nonzero
source is an independent model control. The two choices agree at the
symmetric point but differ in the derivative. A stationary point
against the three common parameters cannot fix the response to an
additional flavor-dependent shape variation.

Let $u_i,O_i,h_i$ be the Gaussian kernels of [wall.md](wall.md)
evaluated with the corresponding $t_i,m_i$. The norm integrand is
$W O_u^n O_d^{3-n}$ for an intermediate core with $n$ up quarks.
The one-body kernel replaces each overlap in turn by $h_i$. For each
pair, replace $u^2,t^2,t^4$ in the spin terms by
$u_i u_j,t_i t_j,t_i^2t_j^2$. In the density product use
$(p_i-q^2t_i^2/4)(p_j-q^2t_j^2/4)$ with $p_i=1+t_i^2x$ and multiply
by the remaining spectator overlap. In the velocity product use
$t_i t_j$. This includes both the P286 color and optional vector response.
The coherent energy multiplies the varied norm even though the scalar
field itself is an isosinglet.

For a pion emitted on $j\to i$, the vertex factor $u t k j_0(kD/2)$
becomes

$$
\frac{\sqrt{u_i u_j}}{2}
\left[(t_i+t_j)k j_0(kD/2)+(t_i-t_j)D j_1(kD/2)\right].
$$

The second term comes from the first moment of the displacement
phase and survives differentiation. The two spectator overlaps are
also varied. The [spin calculation](spin.md) includes all allowed
incoming and outgoing flavors and the off-diagonal recoil tensors.

## Two solves

With the projected vector $c=(A,F)$ normalized by $c^\dagger N c=1$,
differentiate $Hc=ENc$. Hermiticity cancels the two eigenvector
derivatives, giving $dE=c^\dagger(dH-E\,dN)c$. At the stationary
common widths and lower slope their first-order variations also vanish.
Equivalently, eliminating Q gives $d_s E=(\partial_s H_{\rm eff})/
(1-\partial_E H_{\rm eff})$. Differentiating the resolvent contributes
the variation of the intermediate energy, both vertex factors and
the energy-dependent residue. The overlap of the recoiling core
also multiplies the pion energy.

* **Differential check.** The complex-step evaluation in
  [sources.py](sources.py) works at the level of individual kernels
  with separate active and spectator spin operators. Each struck
  derivative in an equal-orbit pair is half the common derivative.
  The pion vertex derivatives act independently on the incoming
  line, outgoing line and spectators. Omitting the metric or the
  residue produces distinct answers recorded in the receipt.
* **Finite source.** [flavor.py](flavor.py) instead reconstructs the
  complete two-flavor matrices from the charge sectors. It solves
  $H_{PP}-E N_{PP}-V^\dagger(H_{QQ}-E N_{QQ})^{-1}V=0$ with the
  full two-by-two recoil blocks at every momentum. The central
  difference uses $s=\pm0.025$ MeV. On the tension plus vector branch,
  the common parameters are also reoptimized at $\pm0.05$ MeV and
  at the two physical source values. The reoptimized derivative
  0.612143066 agrees with the kernel derivative 0.612143069. The
  finite strong difference is 1.574428 MeV.

## Charge, axial and electromagnetic operators

The isospin generator acts on both core and pion. For the tension
plus vector solution the projected probabilities are 0.777145 for
the core, 0.096932 for $N\pi$ and 0.125923 for $\Delta\pi$. The
isovector core weights are $1,-1/3,5/3$. Adding the pion generator
restores $g_V=1$, unit proton charge and zero neutron charge.
The bare, unweighted core charge cannot be substituted for this
normalized insertion in the pion sectors.

The axial calculation includes the quark spin tensor, transitions
between the two recoiling baryons, and the scalar–pion transition
between zero and one pion. The latter carries
$4(k/L)\tilde\chi(k/L)(N_0+N_k)/(2\sqrt{2\omega_k L^3})$ times the
spin coefficient for twice the proton current. The two phases arise
from the two translated wall components. Instantaneous vector exchange
preserves local axial rotations of the color and singlet vector
bilinears. It changes the state and its current but does not supply an
independently adjustable axial contact. See [the Ward test](ward.md)
for the unresolved discrepancy with the explicitly broken axial
equation. In particular the near-942 MeV branch has integrated current
1.586623 and explicit source moment 0.172428.

The EM splitting is first order in the electromagnetic coupling.
The pair insertion is evaluated in PP and QQ, including recoil
tensors. The [crossed current](crossed.md) adds −0.064785 MeV to
−0.851807 MeV in the tension plus vector case. One-body electromagnetic
self terms are assigned to the matched masses. A charged-pion mass
term or two-photon seagull is mirror even here. The scalar field
is neutral. Mixed terms of order $\alpha\delta m$, higher Fock sectors
and radiative matching are outside this truncation. Use
$\Delta_{np}=g_S\delta m+\Delta_{\rm EM}$ for the tabulated weak
rates. Replacing $g_S$ by the impulse or shifting the pole by a
second recoil subtraction changes the observable being tested.
