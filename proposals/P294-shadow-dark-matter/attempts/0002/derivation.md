# Radion charge with varying Jordan masses

[Verifier](verify_p294_v2.py) · [Results](results.json) · [Proposal](../../proposal.yaml) · [Original attempt](../0001/)

For d = D′/D, x = K/D and Z = x + 3d²/2 the Einstein-frame canonical field
satisfies d(φ/M*)/dS = √Z. Differentiating mᴱᵢ = M* mᴶᵢ / √D gives

    αᵢ = (∂S log mᴶᵢ − d/2)/√Z
    Gᵢⱼ/G_tensor = 1 + 2αᵢαⱼ

in the massless-range, unscreened limit. The previous 4/3 ceiling and
γ = (1−η)/(1+η) assume constant Jordan masses for source and tracer
and x ≥ 0. The shadow NN ground state satisfies this at fixed b,U.
For x = −d²/2, Z stays positive and η = 1/2. This is a healthy
counterexample outside the x ≥ 0 domain. Z = 0 is singular and Z < 0
has the wrong kinetic sign.

Vary the half-length at fixed proper M and U for P290. For normalized
left endpoint initial conditions L=1, R=0, let A = L(S) and C = R(S).
At a simple root A = 0, reflection and unit transfer determinant give
C² = 1. Differentiating both endpoints gives ∂S A = 2λ C/a(S).
The integrated Wronskian gives C ∂λ A = ∫(L²+R²)/a ds. Thus

    ∂S log λ = −2 / (a(S) ∫(L²+R²)/a ds).

The verifier compares that identity to centered differences of the
Prüfer root. P299's endpoint weight is the negative of this slope.
Even at K=0, χ–e scalar exchange is repulsive relative to the tensor
piece while χ–χ is attractive. These mass contributions illustrate
species dependence. Composite bodies require their own S-dependent
binding and couplings. No universal tracer ratio or galaxy prediction
follows. P293's horizon and strong-gravity exclusions remain in force.
