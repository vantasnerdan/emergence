# P287 — Held-out wall dispersion

[Verifier](verify_p287.py) · [Results](results.json) · [Proposal](../../proposal.yaml) · [Original attempt](../0001/)

Retain 0001's wall projection and nonlinear sign-even discriminator.
For the shape and translation modes the linearized transverse eigenvalues
are $3/w^2$ and zero, so the common wall momentum cancels on subtraction.
The continuum starts at $4/w^2$. Lean checks the local mode derivatives
and the second-harmonic ODE. Its leakage theorem bounds the evaluated
constant. The projection integrals and completeness argument are separate
analytic steps. The numerical holdout tests extrapolation in width and
direction using the measured Goldstone frequency as a feature.

Require both archived artifacts. Check the historical control assertions
and recompute each 2D holdout prediction from the recorded fitted coefficient
and wall frequencies. This is a replay of the reductions. No symbolic search
or 4+1D evolution runs in this step.
