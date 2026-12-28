# The finite-radius dividing interface

## What is being varied

The interface replaces the central ball of a P298 hedgehog. There is one
angle, one center, one spin-isospin orientation and one conserved baryon
number. The calculation is a two-flavor collective EFT truncation. It
transfers P305 current quark sources at their quoted scale, P286's dual
coupling and tension, the P298 relaxed pair and P289's meson action.
There is no parameter chosen from nucleon or hyperon observables.

Use natural units in the equations below. The code takes radii in fm,
energies in MeV and inertias in inverse MeV. With positive exterior angle
decreasing outward the interior spatial gamma convention is
\(\gamma^i n_i\psi=i\exp(-i\theta\gamma_5\tau\cdot n)\psi\).
The choice of spatial normal and pion orientation matters. Reversing just
the pion factor in this convention reverses the desired spectral flow.

In the spin-isospin singlet \(\chi\), write
\(\psi=(g\chi,i\sigma\cdot n f\chi)\).
For \(x=r/R, e=ER, \mu=mR, p^2=e^2-\mu^2\), the regular functions are

\[
g=j_0(px),\qquad f=(e-\mu)j_1(px)/p,\qquad
 f(1)\cos u=g(1)\sin u,\quad u=\pi/4-\theta/2.
\]

The entire continuation through imaginary momentum uses hypergeometric
functions. For \(N=\int_0^1 x^2(g^2+f^2)dx\), the radial Green identity gives
\(E_\theta=-(g(1)^2+f(1)^2)/(2RN)\).
The positive level crosses zero exactly at the magic angle only in
the chiral limit. The sea calculation in `sea.py` follows both signs.
The interior charge used to match the exterior is
\(b=1-(\theta-\sin\theta\cos\theta)/\pi\). Independent spectral asymmetry
and numerical integration of the exterior winding check this prescription.

### Exterior

Set \(y=f_\pi r\), \(a=f_\pi R\), \(s=\sin F,c=\cos F\),
\(Z=1+\ell a_m(c-1)\), \(V=A(1-c)+B s^2/2\), where \(a_m\) and
the dimensionless \(A,B\) follow the P289 meson match. With
\(D_B=-F's^2/(2\pi^2 y^2)\) the on-shell energy in units of \(4\pi f_\pi\) is

\[
\int_a^\infty y^2\left[\tfrac12 Z(F'^2+2s^2/y^2)
 +\kappa_4(s/y)^2(F'^2+s^2/(2y^2))+V+
 \tfrac12 g_\omega D_B w_0\right]dy .
\]

The static vector solves
\((-\nabla^2+M_V^2)w_0=g_\omega D_B\) with mass in pion units.
The toroidal response solves
\((-\partial_y^2+2/y^2+M_V^2)h=g_\omega y^2 D_B\).
The BVP imposes \(F(a)=\theta\), decaying massive Robin data at the outer
cut and reflecting \(w_0'(a)=h'(a)=0\). These last conditions define
a specific wall without an independent vector surface source.
Quadrature and collocation are repeated at higher resolution and with
the outer radius increased from 10 to 12. The pion tail is included to
linear order in the axial integral.

### Cranking and scalar source

The common inertia is \(I=bI_q+I_o\). The exterior density per unit \(y\)
is
\[
 i_o=\frac{8\pi y^2 s^2}{3 f_\pi}
 [Z+\kappa_4(F'^2+s^2/y^2)]-
 \frac{4g_\omega}{3\pi f_\pi}h F's^2 .
\]
For one angular axis the core polarizability uses the inhomogeneous
Dirac resolvent. The source \(\tau_i\chi=-\sigma_i\chi\) lies in the
\(K=1^+\) sector. Its upper basis is
\(\sigma_i\chi,(3 n_i\sigma\cdot n-\sigma_i)\chi/\sqrt2\), with
the same lower spinor factor as above. In this basis
\(D=\sigma\cdot n\,\tau\cdot n =
\left(\begin{smallmatrix}1&-\sqrt8\\-\sqrt8&-1\end{smallmatrix}\right)/3\).
The boundary condition on the \(D=-1\) space uses \(u\) above and on
\(D=1\) exchanges sine and cosine. Differentiate the first regular solution
with respect to \(e\) at fixed mass to get a particular solution of
\((RH-e)\psi_e=\psi\). Add both regular columns, the second with
\(((e+\mu)j_2(px)/p^2,-j_1(px)/p)\), to satisfy the boundary condition.
Writing the first component of this solution as \((G,F_1)\) gives

\[
 (I_q,C_q)=\frac{3R}{2N}\int x^2
 (gG+fF_1,gG-fF_1)\,dx .
\]

The signs distinguish the rotating and scalar vertices. The three colors
and two factors of half isospin give the prefactor. For a fixed average
mass and \(d=m_d-m_u\), the collective Hamiltonian changes by
\([(T_3-dbC_q)^2-T_3^2]/(2I)\) to linear order. Thus
\(g_S=b C_q/I\) for neutron minus proton. A finite source variation
checks its implementation. The two-flavor exterior trace with
\(\tau_3(U+U^\dagger)\) vanishes. We do not transfer the additional
SU(3) rotor of P289 or its fitted charge. Higher-loop source
renormalization and isovector changes of the OGE kernel are omitted.

The connected-line approximation replaces the flowing line occupation
in current kernels by the total interior baryon fraction \(b\).
It continues through the crossing without inserting a second valence
particle. It is an extra matching assumption. A negative connected
susceptibility can occur on the filled branch. Only the summed inertia
is used as a kinetic coefficient. The `regulated_crank_control` also
computes the proper-time response of the flowing line with *all* its
\(K=1^+\) intermediate states. For unit-normalized eigenstates one
replaces each resolvent coefficient by
\[
 \frac{w_e-w_j}{e-e_j}(-1),\qquad
 w_e=(1+\operatorname{erf}(E/775))/2,\qquad
 w_j=-\operatorname{sgn}(E_j)\operatorname{erfc}(|E_j|/775)/2 .
\]
The first term is the full inhomogeneous resolvent times \(w_e\).
Only the exponentially suppressed second term uses a finite root sum,
checked at cuts 28 and 40. The reported finite-sum norm tests the
unweighted overlap. The [full trace](full_crank.md) also includes the other sea-to-sea
cranking transitions.

### Total energy and translational mode

For \(\rho=x^2(g^2+f^2)/N\), \(j=2x^2 gf/N\), use the P304
distinct-pair Coulomb and dipole kernels
\[
 J=\iint\rho\rho'/x_> ,\qquad
 K=\tfrac29\iint jj' x_</x_>^2
\]
over \(dx\,dx'\), with primes here labeling the second point.
Matching a uniform tube of area \(A_t\) with tension
\(\mathcal B A_t+C_F g_s^2/(2A_t)\) at its area minimum gives
\(\mathcal B=\sigma^2/(8\pi C_F\alpha_s)\), \(C_F=4/3\).
The tube ansatz supplies information beyond the measured tension.
Half pressure checks sensitivity. At each radius and angle we use

\[
 M_N=3\max(E,0)+E_{\rm sea}+4\pi R^3\mathcal B/3
 -2\alpha_s b^2(J+K)/R + E_{\rm out}+3/(8I).
\]

The color-singlet pair factor is \(-2/3\) and the spin sums for the
nucleon and Delta are \(-3,+3\). The spin-dependent OGE matching term is
additional to the collective kinetic action, giving
\(M_\Delta-M_N=3/(2I)+4\alpha_s b^2 K/R\) on the same profile.
Both color vertices use the connected fraction. Keeping them at unit
strength on the flowed branch gives the `bare_color_control`.
The finite-angle Casimir matching variant changes only the subtraction
in `sea.py`. We vary the leading-profile energy including the rotor
over \((R,\theta)\), without recomputing higher-order rotational
deformation of the radial field.

The collective center has Hamiltonian \(\sqrt{M_N^2+P^2}\), assuming
a Lorentz-completed moving interface. Projection onto total \(P=0\)
leaves no packet recoil. For comparison a Gaussian packet with RMS
radius equal to the calculated winding-plus-core baryon radius has
component momentum variance \(3/(4r_{\rm rms}^2)\). We integrate
its positive recoil and check the nonrelativistic upper bound.
Subtracting an independent three-free-quark variance from the common
rest energy would treat the exterior and wall as fixed spectators.
A microscopic projection with overlapping translated sea determinants
is outside this collective approximation.

### Axial and electromagnetic matching

Variation at the fixed wall gives the canonical outward torque
\[
 T_o=-4\pi f_\pi [(a^2 Z+2\kappa_4 s^2)F'
            -g_\omega w_0s^2/(2\pi^2)]_a .
\]
The vector term comes from varying the derivative in the winding
density before eliminating the vector. We compare this expression to
an independent difference of on-shell exterior energies. The residual
`flux` is \(T_o+\partial_\theta(M_N-E_{\rm out})\). Dropping the
regulated sea derivative at the selected point gives a large mismatch.

For \(c_R=2R/9\), the exterior axial integral including the canonical
surface improvement is
\[
 g_A^o=P_o-c_R T_o,\qquad
 P_o=\tfrac{8\pi}{9}\int_a^\infty y^3 s
 [A+B c-\ell a_m(F'^2+2s^2/y^2)/2]dy .
\]
This follows by radial integration of the field equation. A direct
Noether integral checks the identity before the surface improvement.
For the interior we retain the explicit breaking of the connected
Dirac line,
\[
 P_i=b[\int_0^1 x^2(g^2-f^2/3)dx/N+3c_R E_\theta].
\]
The bracket vanishes for zero current mass. We assume the remaining
surface terms carry the corresponding torque with no extra independent
explicit axial source. With flux continuity
\(g_A^i=P_i+c_R T_o\), hence \(g_A=P_i+P_o\).
The unconstrained torque result and the bare current sum are also
reported. This Ward completion specifies the wall current model.
It does not derive an independent axial vertex for every regulated
quark loop. Off a stationary point the completed value is conditional
on compensating the reported torque.

Write \(b_o=4\pi y^2 D_B\), \(t_i=bI_q/I\).
The proton and neutron electric densities in either region are half
the sum and difference of baryon and normalized inertia densities,
respectively. For the interior the latter uses the full radial
polarizability, so the interior Coulomb kernel replaces one \(\rho\)
by the corresponding density. For neutron minus proton the exterior
term is
\(-\alpha f_\pi\iint b_o i_o'/y_> /(2I)\).
The crossed term is
\(-\alpha f_\pi\int (b i_o/I+t_i b_o)dy/(2y)\).
Distinct-pair subtraction changes the interior coefficient from
\(-1/2\) to \(-1/3\).

For magnetic dipoles the P289 kernel is
\((16\pi^2\alpha f_\pi/9)\iint s_i s_j' y_<^3\,dy\,dy'\).
Take the exterior isoscalar and isovector radial currents to be
\(y D_B/(4f_\pi I)\) and
\([s^2(Z+\kappa_4(F'^2+s^2/y^2))/y + g_\omega y D_B w_0]/3\).
The matched interior dipoles have coefficients \(b/6,t_i/2\)
multiplying \(j/(4\pi a^3 x^2)\). These choices impose the
two-flavor hedgehog spin projection and the same charge partition
as in the electric sector. They are a dipole closure for the interface,
without independent strange transitions. The exterior and crossed
terms follow by multiplying the mixed isoscalar-isovector integral
by 12, from the proton-neutron difference and three spin components.
The interior distinct-pair term uses \(\alpha b t_i K/(3R)\).
All six pieces are retained separately. The weak consumer uses
\(\Delta_{np}=(m_d-m_u)g_S+\Delta_{\rm EM}\) and unit vector charge.

### Interpretation

The joint bounded minimum is on the lower radius wall of the sea
interpolation domain. The independently optimized profiles at
0.4 through 0.8 fm also show large mass variation. This is evidence
against radius insensitivity in this truncation. The positive
one-sided derivative precludes interpreting the endpoint as an
isolated stationary baryon. Neither the alternate sea subtraction
nor retaining unsuppressed color vertices supplies a simultaneous
mass, axial, and weak closure. In particular the latter gives a
mass near 950 MeV with a negative neutron-proton splitting.
The small grid errors in the receipt apply only to the specified
truncation and boundary conditions.
