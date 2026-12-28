# Warm exit and endpoint propagation

The calculation uses P303's four positive normal masses, its induced $D$
and the common conformal charge vector (the fixed-Jordan channel stored as
`chi`). A bath with explicit endpoint-dependent masses would require extra
thermal slopes. The P305 mixing data and W3 tower enter the P306 paired
scalar and Majorana production kernel. The starting bath is in equilibrium,
the dark population vanishes, and each endpoint starts at rest at its
zero-temperature minimum. These are initial conditions. The origin of the
overdamped plateau and rapid thermalization are assumptions.

## Energy and entropy

Measure density in units of P306's `rho200_GeV4` and use
$q=m_1t$, $r^2=\rho_{200}/(3Dm_1^2)$, $I=V_{\rm plateau}/\rho_{200}$.
With $z=\exp(\phi/f)$, $k=2 I\rho_{200}/(m_1\Upsilon f^2)$, set
$V=I(1-z)^2$. The overdamped field equation gives
$z'=kz^2(1-z)$ and $Q=-V'=2kIz^2(1-z)^2$. Then

$$
h^2=r^2(\rho+V),\quad \rho'=Q-3h(\rho+p),\quad
h'=-3r^2(\rho+p)/2,\quad
Y'=\gamma_\chi/(m_1 s)-Y Q/(\rho+p).
$$

The last term follows from entropy production. The numerical state stores
$Y$ multiplied by the present P306 conversion to $\Omega h^2$ for $c=1$.
The clock $x=\log(z/(1-z))$ obeys $x'=kz$. Initial conditions use
$z_i=\min(0.01,r\sqrt I/(k\,\mathrm{lead}))$,
$\rho_i=\mathrm{seed}\, k\sqrt I z_i^2/(2r)$.
All warm peaks lie below the electroweak transition. The adiabatic control
integrates the two thermal branches separately. The heating calculation
ends at $x=72$ and continues adiabatically to 1 MeV. At 2 GeV the
dimensionless P306 Bose truncation already gives zero production.

Below 2 GeV interpolate the pressure from P306 to a free photon, pion,
charged-lepton and three-neutrino gas. The low-temperature weight is
$[1+(T/T_0)^4\exp(2[d(T)-d(T_0)])]^{-1}$ with
$d(T)=\sqrt{T/2}/(1-\sqrt{T/2})$ in GeV. Differentiate the weight in
$s=dp/dT$ and reconstruct $\rho=Ts-p$. This models a smooth QCD crossover
at $T_0=0.16$ GeV. Moving it to 0.18 GeV changes $g_\rho(160\,\mathrm{MeV})$
from 56.08 to 49.03. The continuation assumes equilibrium through 1 MeV,
without a lattice equation of state or neutrino decoupling calculation.
Use a smooth Chebyshev interpolant of $p/\rho$ against $\log\rho$ to avoid
spurious derivative jumps in the oscillator source.

## Separating free oscillations from the forced displacement

Define $F=4V+\rho-3p$, $L=\partial_q^2+3h\partial_q$,
$\nu=m_j/m_1$ and $X=-\phi_j\sqrt D m_j^2/(\beta_j\rho_{200})$.
The four linear equations $(L+\nu^2)X=\nu^2 F$ couple to the same bath.
We neglect their effect on the Friedmann background. A slowly varying
particular solution and comoving displacement are

$$
A=\sum_{n=0}^{p_*}(-L)^n F/\nu^{2n},\qquad
y=a^{3/2}(X-A),\qquad
y''+w^2 y=a^{3/2}(-L)^{p_*+1}F/\nu^{2p_*}=J,
$$

where $a=1$ at the end of heating,
$w^2=\nu^2-U$, $U=9h^2/4+3h'/2$. Taylor coefficients along the
background flow give the derivatives through order 18 for $p_*=8$.
With $\theta'=w$, the complex oscillator quadrature
$C=(\sqrt w y-i y'/\sqrt w)e^{-i\theta}/\sqrt\nu$ satisfies

$$
C'=\frac{w'}{2w}e^{-2i\theta}\bar C-
\frac{iJ e^{-i\theta}}{\sqrt{w\nu}}.
$$

Keep the initial endpoint of the first Picard correction after integrating
the mixing term by parts. For $d=w'/(2w)$ and $v=\int |d|dq$,
the estimated omitted radius is bounded in the continuous equations by

$$
|C_i|\left[e^v-1-v+\left|\frac d{2w}\right|_f+
\int\left(\frac{|U''|}{8w^3}+\frac{3U'^2}{16w^5}\right)dq\right]
+e^v\int\frac{|J|}{\sqrt{w\nu}}dq .
$$

The code also budgets $16I(1-z_{\rm end})^2$ for dropping the
exponentially small plateau. These are quadrature estimates, without
interval arithmetic or a bound on EOS model error. Direct DOP853
integration of freshly released fields near the exit over 12 cycles
checks both quadratures for every mass. Reversing the phase produces
order-one errors. The blind sweep uses zeroth Picard order and the full
$e^v-1$ mixing allowance.

The stored offset is $\arg C_f+\int(w-\nu)dq$. Add $\nu q$ for the
actual phase. The fixed-interpolant diagnostic evaluates the warm clock
analytically and integrates $-d\log\rho/[3h(1+p/\rho)]$ on the cooling
tail at 36 decimal digits. A cosine substitution resolves both endpoints.
The 30 and 40 panel Gauss quadratures use 20 nodes per panel. At
$q\sim1.56\times10^{14}$ even tiny EOS or mass changes can scramble the
absolute phase. Only the offset and action are robust. The Simpson
`q_end_estimate` serves as a scale check only.

## Relic accounting

Once $h\ll\nu$, the free action gives
$\Omega_j h_0^2=2.742\times10^8\beta_j^2\rho_{200}^2|C|^2/
(2D m_j^2 s_{\rm end})$. A cold start excites a transient scaling as
$\beta_j^2/m_j^2$ diluted by expansion. Starting instead on the tracking
solution removes that seed. The separate absolute-force control takes
$A=F$ and bounds the drive with the total variation of $a^3 F'$
weighted by $a^{-3/2}$. Its extra inverse frequency gives the requested
$\beta_j^2/m_j^4$ scaling of the driven abundance bound. This control uses
$x=30$ and stops at 2 GeV for comparison with Fleet 1868 and 1872.

At $I=1$, $k=0.002$, this conservative light-mode estimate is 0.014041.
The four-mode cold-rest calculation through 1 MeV gives
$\Omega_{\rm osc} h_0^2\simeq1.55\times10^{-37}$. This small residual
depends strongly on the start of the plateau. Matching the total to
0.12 via $C_1 c^2+\sum_j\Omega_j h_0^2$ gives $c=0.05876249$ for these
initial data. The contact coefficient is calibrated.
