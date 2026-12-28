# Bound orbitals in the prescribed scalar profile

Use the P305 mean current mass $m$, the square root $G$ of the P286
string tension and P298's $f_\pi$ to set $g=G/f_\pi$. Prescribe
$\sigma(r)=f_\pi[1-a\exp(-r^2/2R^2)]$.
Take $a=1$ for the 0002 reference radius and $R=\hbar c/m_\pi$.
No nucleon measurement enters the orbital or overlap optimization.

## Binding before projection

In $x=r/R$ and energy units $\hbar c/R$, let $M=(m+g\sigma)R/(\hbar c)$,
$\mu=M(\infty)$ and $e=ER/(\hbar c)$. The upper and lower amplitudes
in $(u,i\sigma\cdot\hat r\,v)$ satisfy

$$
u'=-(e+M)v,\qquad v'+2v/x=(e-M)u.
$$

Use $(u,v)=e^b(\cos\theta,\sin\theta)$ to integrate the unwrapped angle
and log amplitude separately,

$$
\theta'=e-M\cos(2\theta)-\sin(2\theta)/x,\qquad
b'=-M\sin(2\theta)-(1-\cos(2\theta))/x .
$$

The regular solution starts as $\theta=(e-M(0))x/3+O(x^3)$.
For $0<e<\mu$, $\kappa=\sqrt{\mu^2-e^2}$, the decaying tail
$u\propto e^{-\kappa x}/x$ fixes $\tan\theta=(\kappa+1/x)/(e+\mu)$.
Integrate inward from $x=10$ and outward from $10^{-6}$, matching at
$x=1.25$. The zero of the angle difference gives the nodeless branch.
The energy derivative of the angle solves a first-order linear equation
with forcing $+1$. It is positive from the origin and negative when
integrating backward from the decreasing tail angle. Hence the mismatch
is increasing. A negative mismatch at threshold rules out this branch,
as occurs with the scalar depression removed and with its radius halved.

Match log amplitudes and normalize with $x^2dx$ including 32 decay lengths.
Increasing the outer radius to 12, tightening tolerances and using
96 instead of 64 nodes per panel changes the energy below $10^{-9}$ MeV.
The fixed-profile mass derivative checks $\langle\beta\rangle$.
Varying the state scale gives $e=\langle\beta(M+x M')\rangle$.

## Initial Gaussian and axial control

Write $y=xR/L$ and choose $p\propto\exp(-y^2/2)$ normalized in $x^2dx$.
The trial orbital is $(p,t y p)/\sqrt{1+3t^2/2}$ in the radial basis.
At each width set $A=\langle p,u\rangle$, $B=\langle y p,v\rangle$.
The optimal lower slope is $2B/(3A)$ with squared overlap
$A^2+2B^2/3$. Solve for stationarity in $\log L$ and check the maximum
against a logarithmic width scan.

Integrating the derivative of $x^3(u^2+v^2)$ gives the one-quark axial test

$$
\int x^2(u^2-v^2/3)\,dx=\frac43\int x^3M u v\,dx.
$$

At $R=0.496733$ fm the bound orbital has energy 415.2695 MeV and the
Gaussian retains 92.73% of its norm squared. The moment residual grows
from $-5.3\times10^{-13}$ to $-0.02589$ after Gaussian projection.
At the pion radius the overlap squared is 99.59% and the Gaussian still
misses the identity by $-0.01748$. This isolates an orbital error.
The projected calculation must vary these parameters again and check
the interacting Ward identity independently.
