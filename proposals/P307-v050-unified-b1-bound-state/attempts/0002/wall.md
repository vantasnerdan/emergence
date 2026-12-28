# Translating field and collective energy

## Inputs, approximations and state space

Use MeV with $\hbar c=197.3269804$ MeV fm. The reference vacuum and
couplings are fixed for every translate, flavor variation and trial radius.
The isoscalar and isovector current masses are read from P305. The average
mass is 3.415151526 MeV and $m_d-m_u=2.572$ MeV. P298 supplies
$f=92.4$ MeV and P286 supplies $\alpha_s=0.310280756$ and
$\sigma_{\rm string}=0.186487443$ GeV². The pion mass is 138 MeV.
We test two choices of vacuum scalar gap $G$.

* The independent meson centroid gives $G=(3m_\rho+m_\pi)/8-\bar m$
  using the same charge averages as the earlier SU(6) comparator.
* Taking the string scale gives $G=\sqrt{\sigma_{\rm string}}$.

These are alternative matching assumptions. Neither the tension nor the
centroid uniquely determines the Yukawa coupling. Set $g=G/f$ and
$m_s^2=4G^2+m_\pi^2$ as a scalar-partner ansatz. Cross both inputs
with absence or presence of static vector exchange. That extra hypothesis
uses P298's $g_\omega=8.688334832$ times the conserved baryon current,
a quark vertex $g_\omega/3$, and P286's vector mass anchor 775.26 MeV.
No fit to a nucleon observable enters these alternatives. The tension
plus vector branch and a depth relaxation were explored after seeing
the initial results. The table is an exploratory comparison.

In a translated color singlet let $X$ denote position in units of the
quark width $L$ relative to its center. Choose the normalized spinor

$$
\psi(X)=\frac{\exp(-X^2/2)}{\pi^{3/4} L^{3/2}\sqrt{1+3t^2/2}}
\binom{1}{it\,\boldsymbol{\sigma}\cdot X}.
$$

The wall at physical radius $r$ is
$\sigma=f+\chi$, $\chi=-af\exp(-r^2/2R^2)$.
The scalar enters as **mass**, $\bar m+g\sigma$. This gives a
smooth finite mass barrier. The Gaussian subspace does not prove
confinement of separated color sources. Its free three-quark threshold
is $3(\bar m+G)$. The scalar modulus sector uses $0\le a\le1$.
The derivative at $a=1$ is negative, so the constrained stationary
point has a restored center. Letting the scalar reverse sign lowers
the energy. This is a substantive restriction on the near-942 MeV branch.

## Canonical coherent overlap

Use the free oscillator of frequency $\omega_p=\sqrt{p^2+m_s^2}$
with displacement $\alpha_Y(p)=\sqrt{\omega_p/2}\,\tilde\chi(p)e^{-ipY}$.
For separation $d$, $\bar\chi=(\chi_++\chi_-)/2$ and measure
$[dp]=d^3p/(2\pi)^3$, coherent overlaps and normal ordering give

$$
W=\exp[-\tfrac12\int[dp]\,\omega_p |\tilde\chi|^2(1-\cos p\cdot d)],
\qquad
\frac{H_\sigma}{W}=\tfrac12\int[dp]\,
\omega_p^2 |\tilde\chi|^2\cos p\cdot d
+\lambda\int d^3r (f\bar\chi^3+\bar\chi^4/4).
$$

Here $\lambda=(m_s^2-m_\pi^2)/(2f^2)$. The displayed local terms are
the remainder of the scalar potential after the vacuum and free
quadratic terms have been removed. There is no extra bag pressure.
The free term is
$(af)^2\pi^{3/2}R^3 e^{-d^2/4R^2}
[m_s^2+(3/2-d^2/4R^2)/R^2]/2$.
A product of $i$ shifted Gaussians and $n-i$ opposite Gaussians
integrates to $(2\pi/n)^{3/2}R^3\exp[-i(n-i)d^2/(2nR^2)]$.
The overlap uses the full dispersion. Replacing it by $m_s$ in
the overlap gives the local control of entry 1931.

## Translation kernels

Take $D=d/L$, $x=3/2-D^2/4$, $b=1+L^2/(2R^2)$,
$y=3/(2b)+D^2 L^4/(16R^4 b^2)-D^2/4$ and
$u=e^{-D^2/4}/(1+3t^2/2)$. The one-quark overlap is
$O=u(1+t^2x)$. Integrating the transition density against the
average field gives

$$
h=u[2tx/L+(\bar m+G)(1-t^2x)
       -aG b^{-3/2}e^{-d^2/(8bR^2)}(1-t^2y)] .
$$

The common energy integrand before pair terms and the factor $W$
is $3hO^2+(H_\sigma/W)O^3$. For the pair use the Fourier currents
in [crossed.md](crossed.md). For an exchanged dimensionless momentum
$q$ put $p=1+t^2 x$, $I_n=(2/\pi)\int_0^\infty dq\,q^n
 e^{-q^2/2}K(q)$. The coefficients of $1$, $\sigma_i\cdot\sigma_j$,
and $(\sigma_i\cdot\hat D)(\sigma_j\cdot\hat D)$ in units of $u^2/L$ are

$$
C=I_0(p^2+\eta t^2D^2)-I_2pt^2/2+I_4t^4/16,\quad
B=I_2t^4D^2/12,\quad U=-2I_2t^2/3-B .
$$

For transverse massless exchange, $K=1$, $\eta=2/3$,
$(I_0,I_2,I_4)=\sqrt{2/\pi}(1,1,3)$.
The color factor is $-2\alpha_s/3$ per pair.
For the static vector approximation take
$K=q^2/(q^2+m_V^2 L^2)$, $\eta=1$ with the metric contraction
and strength $g_\omega^2/(36\pi)$. This instantaneous approximation
omits retardation and independent longitudinal dynamics.
Multiply each distinct pair by its spectator $O$.
For moving cores the angular average of $\hat D_i\hat D_j$ with phase
$e^{-ik\cdot D}$ is $(j_0+j_2)\delta_{ij}/3-j_2\hat k_i\hat k_j$.
The [spin matrices](spin.md) retain the second term at nonzero recoil.

## Projected Feshbach solution

In a momentum-zero superposition of all centers $Y$ use a bare core
and the two orthogonal one-pion sectors with phases $e^{-ik\cdot Y/L}$.
All three baryons share the same intrinsic profiles. Pion momenta $k$
are dimensionless with measure $d\mu=k^2dk/(2\pi^2)$.
Remove a common angular volume from the translation integral. Write
$N_k=\int D^2dD\,WO^3 j_0(kD)$ and use $H_B(k)$ for the corresponding
recoiling core energy kernel above. With $E_0=H_N(0)/N_0$,

$$
E_B(k)=H_B(k)/N_k+\omega_k,\quad \omega_k=\sqrt{m_\pi^2+k^2/L^2}.
$$

The pseudoscalar vertex $ig\beta\gamma_5\tau^a\pi^a$ creates a
pion with a common phase $i$. Its real coefficient after stripping
that phase is

$$
V_B(k)=\frac{\sqrt{v_B}g t k e^{-k^2/4}}{\sqrt{2\omega_k L^3}}\,
\int D^2dD\,W O^2 u j_0(kD/2).
$$

The half phase follows from the midpoint of the two centers. The
squared spin strengths are $25/3,32/3$ for a nucleon parent. The
pole and projected residue follow by eliminating both one-pion sectors,

$$
E=E_0+\sum_B\int d\mu\frac{V_B^2}{N_0N_k(E-E_B)},\qquad
Z^{-1}=1+\sum_B\int d\mu\frac{V_B^2}{N_0 N_k(E-E_B)^2}.
$$

The amplitudes in the original basis are $A=\sqrt{Z/N_0}$,
$F_B=A V_B/[N_k(E-E_B)]$. For a unit localized state the pion overlap
is $W_\pi=(A^2+\sum\int d\mu F_B^2 j_0(kD))/(A^2+\sum\int d\mu F_B^2)$.
The denominator converts projected normalization to local normalization.
Thus $W_\pi(0)=1$. The quark number is three in every sector.
The projected quotient independently includes PP, QQ and **both**
off-diagonal PQ terms. There is no separate classical pion field or
additional center-of-mass subtraction. A dense generalized eigensolve
checks the pole and residue. The excited spin parent uses the same
orbitals and its own pion couplings and spin moments. Its gap is
a one-pion basis result, without a physical resonance width.

## Variational checks

The GPU batches perturbations in $L,t,R,a$ and integrates the
translation and wall kernels. The small pole solves and stationary
root updates run on the host. The lower Dirac component is a maximizing
direction of the positive-energy branch. The curvature after eliminating
it by a Schur complement is positive in the remaining free coordinates.
The reported state is locally stationary within this trial family.
The momentum cutoff changes from $6.5/L$ to $8/L$, with pion, center
and coherent quadratures refined from 48/72/80 to 72/96/112 nodes.
The verifier solves again at the coarser resolution. A separate CPU
evaluation tests the GPU kernels. These tests do not estimate errors
from the Gaussian subspace, sea subtraction, omitted higher pion states,
pion rescattering or the effective Hamiltonian itself.
