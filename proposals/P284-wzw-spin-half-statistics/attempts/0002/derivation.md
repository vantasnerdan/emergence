# The phase and its real representative

[Verifier](verify_p284_v2.py) · [Results](results.json) · [Proposal](../../proposal.yaml) · [Original attempt](../0001/)

A five-form pulls back to zero on the three-dimensional SU(2)
collar, including for asymmetric profiles. The collar matches the
boundary where a smooth interpolation exists. It contributes no
compensating integral.

For the prescribed annulus I, the two cores have disjoint support.
Each local trace reduces to a single core and a rank-one auxiliary
projector. Three spatial differentials saturate the SU(2) volume
form. A derivative of the translation adds no independent SU(2)
direction. Integrating the remaining projector area therefore
multiplies the unit-degree answer by B. Equivalently one can take B
disjoint degree-one subcores. In annulus II the auxiliary projectors
are orthogonal and only τ differentiates them. A single off-diagonal
block has zero trace, while the diagonal blocks take values in SU(2).
The alternating five-form vanishes there. For these fillings the
standard and alternate lifts in units of π are B and 3B. Other lifts
may differ by even integers. The old B² expression has the correct
phase since B²−B is even. Lean proves precisely this parity relation
and the invariance under an integer period shift.

The original exch_2 arm repeats a B=1 exchange. The new pair_B2 arms
instead exchange two B=2 toroidal profiles once, with the same grids
and kernels. The B=2 rotation still winds twice in isospace. Its
lift is distinct. The RTX 3070 replay gives Γ/π = 1.999930 at 64³ and 1.999976 at 80³,
with 5.999927 in the alternate filling at 80³. The verifier checks
degree, refinement, alternate filling and backtrack. The phase agreement
is numerical at finite resolution.

On a CUDA host with CuPy and NVRTC, set PYTHON to the absolute venv
interpreter and run ./run_exchange.sh from this folder. The default
output exchange_replay.json keeps the checked exchange_gpu.json intact.
Use the replay file as an optional argument to the verifier to compare
independent runs.
