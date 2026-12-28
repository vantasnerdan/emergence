# P308 · Quantum endpoints on the dividing interface

**Conditional result.** A four-form construction absorbs the interacting
vacuum value and all four tadpoles at a prescribed late mean.
[Warm evolution](warm.md) gives a matched portal coefficient 0.05876249.
The result needs flux data, a regulator convention and the calibrated P303
geometric constant.

## Split and variational equations

Use the Stage 2 disk and the P303 Einstein fields. Stage 3 includes the
dynamical Higgs. The four endpoint modes are the Stage 4 clocks. Stage 5
matching fixes $D_*,V_*$, including the static determinant convention.
Following Fleet 1867 and 1876, extend
[local vacuum sequestering](https://arxiv.org/abs/1505.01492)
by four mean constraints. Set $x=q-\xi_*$ and $\hat g=e^{2\lambda}g$.
The semiclassical action is

$$
\int {\rm vol}_g (D_* R/2-V_*)+\Gamma[\hat g,q]
-\int {\rm vol}_{\hat g}(\Lambda+P\cdot x)
+\int(\Lambda F+P\cdot G+\lambda H).
$$

Include in $\Gamma$ the **entire** dynamical Einstein-frame endpoint
action, field metric, locks, $V_E(q)-V_*$ and interacting fields, including
mixed endpoint loops. Regulate in $\hat g$ and include anomalies in the
functional trace. We assume no further explicit $\lambda$ dependence,
internal graviton loops or unmatched boundary terms. Match $\lambda=0$
after variation.

Varying the independent three-form potentials gives
$d\Lambda=dP=d\lambda=0$. With $T=(\delta_\lambda\Gamma)/{\rm vol}_{\hat g}$
and $J=(\delta_q\Gamma)/{\rm vol}_{\hat g}$ the remaining equations are

$$
F={\rm vol}_{\hat g},\quad G=xF,\quad
H=[4(\Lambda+P\cdot x)-T]F,\qquad J=P .
$$

A linear source translates the generating functional's source argument.
The Legendre transform shifts by the corresponding linear functional,
so there are no internal $P$ vertices. This uses the quantum mean $q$.
With $\int G/\int F\to0$ and a settling solution the late mean is $\xi_*$.
In a de Sitter tail the finite earlier history has vanishing volume weight.
A vacuum potential $W$ there gives $T=-4W$, $P=-\nabla W$ and
$\Lambda=\delta/4-W$ for $\int H/\int F\to\delta$. The settled energy
is $V_*+\delta/4$ in matched units. Transients retain local trace and
pressure. The Ward identity reads
$\hat\nabla^\mu T^{\rm eff}_{\mu\nu}=(J-P)\cdot\partial_\nu q$.

For **any** profile adding $a+b\cdot x$ to $W$ is absorbed by
$\Lambda\mapsto\Lambda-a$, $P\mapsto P-b$. Both field and metric equations
are unchanged even at fixed nonzero detuning. Curvature survives. Large
non-affine shifts require testing stability again.

## Cigar reduction

The probe ends lie on **one** cigar. Orient the diameter product by
$\mathrm{vol}_4\wedge ds$. For $C_4=C_{4\parallel}+C_3\wedge ds$,

$$
\int_I dC_4=C_{4\parallel}(+S)-C_{4\parallel}(-S)+d_4\int_I C_3\,ds .
$$

Equal pullbacks cancel the first two terms. On the disk take oriented
Cartesian coordinates in a radius-$R$ chart and
$\omega_2=dx\wedge dy/(\pi R^2)$. This closed relative form is regular
at the tip, pulls back to zero on the rim and integrates to one.
$C_5=A_3\wedge\omega_2$ yields $\int_{\rm disk}dC_5=d_4A_3=H$ and
$\int\lambda\,dC_5=\int\lambda\,dA_3$ for the zero mode. Choose relative
flux sectors since a reflection-even projection of all forms would
discard the oriented mode. Use independent sectors for $F,G_i$, retaining
physical volume in $F$.

On an FRW cell $H=d(A(t)d^3x)$. Vanishing $A/a^3$ suffices when
$\int^t a^3dt'/a^3(t)$ tends to a positive constant. In de Sitter time
units $A=t+\delta(e^{3t}-1)/3$ gives local density $e^{-3t}+\delta$ and
average $3t/(e^{3t}-1)+\delta$. Equal faces alone leave cap data.
Setting $H=0$ pointwise would incorrectly constrain reheating.
Fleet 1902–1903 also correct the parity argument. Exchanging the faces
swaps RD with DR and fixes RR and DD. Their determinant ratio is even.
Odd winding does not protect $V_*$ from subtraction inside $\Gamma$.

## Numerical stress and controls

The P306 band at its **original** paired coupling supplies a stress of
$2.97030\,10^{21}V_*$. The P303 masses give
$\sum m_j^4/(32\pi^2)=1.03313\,10^{-32}$ GeV⁴. Inject the band $A$
and loop $L=10^{-32}$ GeV⁴ together with $b=-b_\chi A e_L+Ld$,
$d=(1,-2,3,-4)$, where $e_L$ selects the shadow length. The loop
direction is a stress choice. Reconstruct the physical Hessian from
force differences along the P303 $Z$-orthonormal columns and divide
by $D_*$. Use 120 decimal digits to resolve subtractions below binary64
precision. Relative defects stay below $10^{-13}$ for value, pressure
and Hessian. The unchanged equations propagate the same history.
The readout checks the four mode energies and recomputes $c$.

* The curvature $Q=b_\chi^2 A e_L e_L^T+Ldd^T$ adds $v^T Qv/D_*$
  in the canonical basis. The largest fractional eigenvalue shift is
  $1.2422\,10^{-44}$. The settled change in $H^2$ vanishes.
  At $x=10^{-34}e_L$ it is $x^TQx/(6D_*)=1.32653\,10^{-128}$ GeV².
* Detuning by $2V_*$ gives $1.5V_*$ and $H/H_0=\sqrt{1.5}$.
  Putting the loop in the reference gives $3.958\,10^{14}V_*$.
  Counting the lock gradient twice at the displaced P303 reference
  leaves a force norm of $51.2854V_*$.
* Lean checks the algebra, cap limit and conditional driven scaling.
  The disk construction and phase integration have separate checks.

The adjacent [receipt](results.json) includes grid and initial data
controls, the curvature matrix and individual phase estimates.
[Blind history tests](../../../../discovery/v050/README.md) run separately.
