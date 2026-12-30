# P291 — Transition energy of the trapped pair

[Verifier](verify_p291.py) · [Results](results.json) · [Proposal](../../proposal.yaml) · [Original attempt](../0001/)

This revision retains the continuum kink and the pumped, many-emitter
Lindblad model in 0001. The clock is specific to an apparatus with a
same-charge reference and neutral relaxation channel. Its spectrum cannot
simultaneously be the asymptotic lightest-charge spectrum used by P302.
A mechanism confining the reference to the apparatus remains open.

On the infinite line the normalizable upper zero modes give $E_g=0$.
For the square finite-box operator, set $s^2=\sum_i\sigma_{\min}(Q_i)^2$.
The graded square applies to **both** flavors. On the positive branch
$$ E_e=\sqrt{m_0^2+s^2},\quad E_g=s,\quad
\Delta E-m_0=\frac{s^2}{E_e+m_0}-s. $$
The 0001 figure $7.82\times10^{-13}$ MeV measures the carrier term alone
using clipped normal-equation eigenvalues. It is withdrawn as a transition
accuracy. The new check uses a direct SVD, repeats the four geometries and
increases the wide asymmetric box at fixed spacing. At half-widths
10.5, 14 and 17.5 MeV$^{-1}$ the absolute transition errors are
$6.691\times10^{-5}$, $1.001\times10^{-6}$ and $1.497\times10^{-8}$ MeV.
A pinned reference
mutation suppresses the leading error. Very small singular values are
subject to floating-point resolution.

Real rotating envelopes imply symmetry about the Hamiltonian gap.
A decaying cosine also has that symmetry and can produce two maxima.
The finite-time phase and correlation checks support locking in the tested
regime. C3 supplies the lifted gap to the evolution and checks its readout.
It does not derive that lift microscopically. The finite-size coherence
table alone does not establish an asymptotic scaling exponent.
