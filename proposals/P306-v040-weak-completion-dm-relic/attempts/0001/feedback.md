# Feeding the portal and charged strip back into P303

[Calculator](feedback.py) · [Full replay](verify_p306.py) · [Receipt](results.json)

## The vacuum budget

The P303 free-package swap energy is the reference vacuum. A portal that
couples only to the three RR ground modes breaks the cancellation between
packages. For the radial coupling $\lambda=c\exp(-b L_\chi/2)$, the shift in
each light real scalar mass squared is $\delta=\lambda v^2/2$. The finite
one-loop effect at zero temperature already diagnoses the problem.

In dimensional regularization differentiate the Euclidean trace of
$\tfrac12\ln(p^2+t)$ once in $t$. The momentum integral is
$\mu^{4-d}\Gamma(1-d/2)t^{d/2-1}/[2(4\pi)^{d/2}]$ per real field.
After modified minimal subtraction its finite derivative is
$t[\ln(t/\mu^2)-1]/(32\pi^2)$. Set $a=m_\chi^2$ and $\mu^2=a$.
Integration from $a$ to $a+\delta$ and summation over the triplet give

$$
\Delta V=\frac{3}{64\pi^2}
\left[(a+\delta)^2\ln(1+\delta/a)-\frac32\delta(2a+\delta)\right],
\qquad
\partial_{L_\chi}\Delta V=
-\frac{3b\delta}{64\pi^2}(a+\delta)[\ln(1+\delta/a)-1].
$$

The verifier uses the P306 thermal match for $c$ and the actual P305 VEV.
It checks the slope by centered differences and compares the finite shift
with $-3a\delta/(32\pi^2)$. The shift is tiny relative to the particle
scale and exceeds the matched vacuum density by over thirty orders of
magnitude. This is a **scheme-dependent sensitivity** at fixed renormalized
parameters. It is neither a lower bound on the full theory's vacuum nor
an observed negative cosmological constant.

At P303's expansion point the extra Einstein-frame gradient is
$g-2\Delta V\nabla\ln D$, where $g=e_{L_\chi}\partial_{L_\chi}\Delta V$.
A constant counterterm $-\Delta V$ cancels the value there while leaving
$g$ intact. Minimizing the stiff quadratic form gives the additional
movement $-C^{-1}g$ and energy $-g^T C^{-1}g/2$. Even that relaxation
energy exceeds the swap term. The displacement stays far inside the local
lock regime. The comparison retains the leading terms in this small
displacement and drops products with the original swap pressure.

To use the P303 background as the renormalized cosmology one can impose
matching conditions on the value and first derivative, for example by
subtracting the constant and linear Taylor terms at the reference length.
Those conditions, or an explicit dynamical cancellation, are additional
input. This light-triplet check omits the remaining electroweak, mediator,
lock and gravitational vacuum terms. The thermal calculation assumes the
matched background and makes no claim to solve the cosmological constant
problem.

## Charged strip replacement

For the W3 electron at fixed $v,x$ and fixed flavor ratios, the old
visible half-length $S$ does not vary its mass. For a nucleus with $Z$
electrons the W3 rest energy is P303's reference value plus
$Z(m_e^{W3}-m_e^{P290})$. Its derivative in $S$ is the nucleon derivative
minus the binding derivative. The code projects this new slope minus
$\nabla\ln D/2$ onto **each** column of P303's generalized eigenbasis.
This cross-check holds the P303 nuclear response model fixed and treats
the EW strip endpoints as fixed matching data. Movable additional weak
moduli would require new kinetic terms and another force calculation.

## Flavor inputs and the seesaw projection

The joined rate calculation uses the light masses of P305. The verifier
requires the same isovector difference as P299 and both P289 quark-mass
ratios before evaluating the response. Those three light-flavor matches
are extra inputs. The unmatched right-handed overlaps fail this test.

The neutral weak matrix uses P305's light Majorana eigenspace. The
independent Dirac mass-splitting exercise checks the gauge projection for
an arbitrary mass matrix. To bound the sterile weight omitted in the
light-current approximation, work in GeV with the P305 Dirac matrix $D_f$
and its invertible heavy block $R_f$. The largest singular value $m$ of
$-D_fR_f^{-1}D_f^T$ gives
$$
\sigma_{\min}(R_f)\ge B=\sigma_{\min}(D_f)^2/m .
$$
This follows by solving for $R_f^{-1}$ and applying the operator norm.
Adding the off-diagonal Dirac blocks to the decoupled six-state problem
changes singular values by at most $d=\|D_f\|_2$. Hence the heavy states
lie above $B-d$. For a unit light Takagi vector $(u,w)$ of singular value
$\sigma\le d$, the heavy equation $R_fw+D_f^Tu=\sigma\bar w$ gives
$\|w\|\le d/(B-d)$. Summing the three squared bounds limits the missing
active probability to $3[d/(B-d)]^2$. This controls the additional
sterile projection in the assumed six-state model. The separate W3
boundary filter already limits the overlap with the light tower.
