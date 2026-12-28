# Triality and the reduced kinetic metric

[Verifier](verify_p301_v2.py) · [Results](results.json) · [Proposal](../../proposal.yaml) · [Original attempt](../0001/)

A quotient representation satisfies t+k=0 mod 3 for k=3Q.
A singlet also needs t=0. The ud pair obeys the quotient rule
but has t=2 and k=1. The control now changes k at fixed t to
break the quotient. A surface cutting an open string can measure
fractional Q. Integer Q follows for zero triality as in P290.

For w=(u⊥ sin θ,u₃ cos θ), W=|w|, the embedding (cos W,sinc W w)
has line element dW² + sin²W |d(w/W)|². Thus even at κ₄=0
the pointwise kinetic metric is P∥ + sinc²W (I−P∥), pulled back
by diag(sin θ,cos θ). The angular integral retains a nonzero
cross term for generic profiles. A radial perturbation cannot expose
this error. The verifier tests independent transverse perturbations.

The fixed-charge static energy, constrained minimum and rank-one
Hessian update are unaffected. The frozen diagonal mass used in
0001 defines a surrogate Verlet system. Its frequencies and shell
energy changes are diagnostics of that system. The fixed-Ω arm
exchanges charge with a reservoir. Its Routhian gain is not
fixed-charge radiated energy. No physical emission fraction or full
time-dependent stability is inferred from it.
