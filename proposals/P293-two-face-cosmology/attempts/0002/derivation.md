# Local radion stationarity at the input separation

[Verifier](verify_p293_v2.py) · [Results](results.json) · [Proposal](../../proposal.yaml) · [Original attempt](../0001/)

At fixed S*, solve ∂S log(V/D²) = 0 **for the conformal gap b**.
A sign-changing bracket establishes a root. A Brent solve alone does
not prove uniqueness on [5,60]. Retain only the local minimum on this
branch and hold b fixed while checking its curvature. The finite
difference uses the potential itself, independently of the slope
formula used by the solver. A detuned gap must spoil stationarity.

The physical sign check is Z = K/D + 3(D′/D)²/2 > 0. At K=0 the
canonical mass ratio is 3 times the log curvature divided by Z.
This describes the discrete swap. A continuous twist is unstable.
No Hubble datum enters the solve and the numerical Hubble scale is
incompatible with the empirical one.
