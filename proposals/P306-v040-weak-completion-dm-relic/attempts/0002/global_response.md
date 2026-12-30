# Vacuum energy and pressure with global constraints

The static cancellation in [P303](../../../P303-v040-planck-scale-separation/attempts/0002/derivation.md)
leaves a dynamical contribution. At the paired abundance match its finite
momentum band gives $7.50472\times10^{-26}$ GeV$^4$ with the selected P305
projection. This is $2.97030\times10^{21}$ times the swap energy. A band of
a Wilsonian integral diagnoses sensitivity to the cutoff. Its value cannot
be identified with the full renormalized energy.

## A conditional extension at Stage 5

Consider a fixed finite spacetime region with covariant volume
$V_4=\int\sqrt{-g}\,d^4x>0$. Vary the metric with fixed boundary conditions.
We extend the global scale and trace construction of
[Kaloper and Padilla](https://arxiv.org/abs/1309.6562)
by also varying a global translation and its conjugate pressure for each
endpoint. Write $\xi=(S,Y,d,L_\chi)$, $q=\xi-\theta+\xi_0$, with
$\xi_0$ the calibrated P303 equilibrium including the small swap force.
For constant $t>0$, vacuum multiplier $\Lambda$, pressure vector $P$,
translation $\theta$ and a fixed positive four-volume $C$, take

$$
I=I_g[g,\xi]-\int d^4x\sqrt{-g}\,[\Lambda+P\cdot(\xi-\theta)]
  +\Gamma_m[t^2g,q]+C\Lambda/t^4.
$$

Here $P$ and $\Lambda$ have energy dimension four. $I_g$ retains the
baseline induced coefficient, kinetic terms, locks and free-package swap.
$\Gamma_m$ contains visible matter and the **change** in the shadow functional
on turning on the portal, with the free contribution subtracted once.
The split, the translation coupling to matter, global variations, and a
regulator scaling with the matter metric are extra assumptions. We take
$t=1$ at calibration. The split needs independent physical justification
in a microscopic theory. Assigning the swap itself to the scaled matter
sector would remove its homogeneous vacuum contribution too.

One implementation leaves the RR spectators, unused towers, induced
coefficient, swap and locks in the geometric sector. The projected active
multiplets, mediator, Higgs and bath see the scaled metric. In units of
the geometric metric the active mass is then $t b U$ and the spectator
mass is $b U$ at the reference point. Their equality holds at $t=1$.
Rescaling the common microscopic $U$ everywhere would also vary the
induced coefficient and invalidate this split. The oracle checks both
assignments of the swap density under the trace constraint.

With $T_{\mu\nu}=-2\delta\Gamma_m/(\sqrt{-g}\,\delta g^{\mu\nu})$,
$J_i=\delta\Gamma_m/(\sqrt{-g}\,\delta q_i)$ and four-volume averages
denoted by brackets, the $\Lambda,P,\ln t,\theta$ variations give

$$
V_4=C/t^4,\qquad \theta=\langle\xi\rangle,\qquad
\Lambda=\langle T^\mu{}_\mu\rangle/4,\qquad P=\langle J\rangle.
$$

Thus the Einstein source is $T_{\mu\nu}-g_{\mu\nu}[\Lambda+P\cdot(\xi-\theta)]$
and the endpoint source is $J-P$. The matter Ward identity
$\nabla^\mu T_{\mu\nu}=J\cdot\partial_\nu\xi$ gives the same exchange
after subtraction. For homogeneous pure vacuum
$\Gamma_m=-\int\sqrt{-g}\,t^4W(q)\,d^4x$, both sources vanish for any
renormalized potential $W$ respecting the assumed scaling, including its
fluctuating-Higgs diagrams. This statement excludes internal gravitational
and endpoint loops and leaves curvature and derivative terms unconstrained.

The symmetry is stronger for affine changes of the potential. For any
geometry and endpoint profile, take
$W\mapsto W+a+b\cdot(q-\xi_0)$,
$\Lambda\mapsto\Lambda-t^4a$, $P\mapsto P-t^4b$.
The action changes by the field-independent constant $-Ca$.
[SymPy](global_response.py) checks the transformation and stationary equations.
[Lean](../../../../formal/Emergence/WeakCompletionDMRelic.lean)
proves the affine identity and residual pressure relations.

## Exposing tests

* Dropping the pressure variation leaves a slope of
  $-1.88191\times10^{-24}$ GeV$^4$ in the tested band along $L_\chi$.
  A contribution $t^4a\log t$ changes the transformed action by
  $-Ca\log t$, spoiling scale stationarity.
* Two equal-volume cells displaced by $\pm10^{-4}$ in $L_\chi$ retain
  their pressure difference. For $W\propto e^{-bL_\chi}$ the central
  difference gives $b^2W$ to relative error below $2\times10^{-6}$.
  The ratio to the corresponding lock curvature is $1.30\times10^{-44}$
  for this band alone. Other contributions to the local Hessian survive.
* Non-vacuum matter also enters the trace average. To isolate the effect,
  take flat dust histories on $0<a\le A$ with fixed endpoints, zero spatial
  curvature and $H^2/H_{\rm ref}^2=m a^{-3}+k$, $m=1-\Omega$, $\Omega=0.685$.
  Here $H_{\rm ref}$ fixes units and can differ from the resulting $H(1)$.
  As $T=-\rho_m$, the effective constant satisfies
  $k=\Omega-m I_0/(4I_3)$ with
  $I_n=\int_0^A a^{n+1/2}da/\sqrt{m+k a^3}$.
  The subtraction equals
  $k\operatorname{asinh}X/[2(X\sqrt{1+X^2}-\operatorname{asinh}X)]$,
  $X=\sqrt{k/m}A^{3/2}$. Direct quadrature checks this expression.
  Choosing $A=1,10,100$ gives $k=0.418486,0.684284,0.684999$.
  These cases compare different $C$ at fixed calibration. The model needs
  global boundary data. Infinite volume at fixed $C$ is incompatible with
  finite nonzero $t$.

This extension shows how to remove the homogeneous radiative source while
exposing the residual dependence on history. The dust histories illustrate
that dependence. They omit radiation, endpoint evolution and the response
of the metric during production. The P306 freeze-in calculation uses the
radiation-dominated approximation and the P303 induced coefficient.
