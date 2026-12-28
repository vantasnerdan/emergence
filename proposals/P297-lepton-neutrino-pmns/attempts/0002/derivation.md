# P297 · Rows 09–11 · Flavor rank and conditional fits

[Verifier](verify_p297_v2.py) · [Results](results.json) · [Proposal](../../proposal.yaml) · [Original attempt](../0001/)

This attempt uses the release matrix numbering. In attempt 0001 the same subjects were labeled 10, 11 and 09 respectively. We withdraw the geometric derivation of a full-rank neutrino spectrum and a unique CP sign.

## 09 · The missing sterile index

Assume a flat, untwisted gauge singlet. Electric neutrality alone does not fix unrelated background fluxes. For the chosen left and Higgs bundles the overlap with this singlet is $O_{ik}=\int \psi_{L,i}\psi^*_{H,k}=\delta_{ik}$. The index $k$ labels a Higgs mode. A single singlet gives a column upon contraction with its VEV. With sterile copies $j$, the Dirac matrix takes the form

$$
D_{ij}=m_{D0}\sum_k O_{ik}v_k C_{kj}.
$$

For identical flat copies with copy couplings $C_{kj}=y_j$, this yields $D=m_{D0}(Ov)y^T$. Thus $-D R^{-1}D^T=-m_{D0}^2(y^T R^{-1}y)(Ov)(Ov)^T$ has rank at most one for every nonsingular heavy matrix. Two splittings are impossible. The Lean lemma flat_copy_seesaw_minor checks the vanishing minors. Independent torus quadrature and a three-copy common-coupling mutation give two singular values below $10^{-30}$ in units of the seesaw scale.

To reconstruct the historical benchmark we **assume** three sterile copies, a selection rule allowing only $k=j$ with a common coupling, and equal VEVs with their common scale absorbed in $m_{D0}$. This gives $C=I$, $v=(1,1,1)$ and $D=m_{D0}I$. These are additional flavor hypotheses. Their dynamical origin is open.

## 10 · Mixing and conjugation

We reuse the reflection texture of 0001 §3.2, including its four fitted shape parameters. The atmospheric splitting calibrates the overall scale through $s=\sqrt{\Delta m_{31}^2/(\lambda_3^2-\lambda_1^2)}$ for the dimensionless singular values $\lambda_i$. The quoted $14.69$ TeV equals $m_{D0}^2/s$ with the original warped benchmark. Likewise the separate pure Dirac route solved for $M_N$ at a target mass. These calibrations do not predict the atmospheric scale.

At imaginary torus modulus the charged rotation can be taken real. Conjugating the heavy matrix preserves masses and mixing moduli and reverses the CP invariant. Both fits give $(2.418,8.947,50.208)$ meV and the same three angles. The two branches yield $(J,\delta)=(-0.033072,263.11^\circ)$ and $(+0.033072,96.89^\circ)$. The zero-phase control gives $|J|<10^{-12}$.

To disentangle changes made together in 0001, the verifier crosses the aligned-flat and flux-7 Dirac matrices with the fitted and diagonal $(3,2,1)$ heavy textures. Both weak and sterile axes follow the same reversed mode ordering for the fluxed texture. Distinct diagonal entries avoid a degenerate flat spectrum. At fixed aligned-flat $D$, changing the heavy matrix alone moves $|U_{e3}|$ from 0.1483 to 0.0171. The flux-7 mutation with the fitted heavy matrix has $|U_{\mu3}|=0.653$. Flux alone does not enforce small mixing.

## 11 · Charged texture

The discrete texture and $\operatorname{Im}\tau=1.292858$ were selected using the charged ratios. The oracle verifies this specific choice against torus quadrature. The resulting ratios 206.481 and 3480.65 determine $Q=0.666886$ algebraically. Exact Koide equality and independent validation on these targets are withdrawn. Multiplying by $m_e^{\rm P290}/s_{\min}$ normalizes the smallest singular value $s_{\min}=0.000360314$ to the chosen electron scale. This prescription leaves the absolute Yukawa normalization and the Higgs axis open.

The old flat-flux control assigned $Q=1/3$. Three identical flat copies with a common coupling instead give an all-ones overlap, rank one and $Q=1$. A degenerate three-mass spectrum would require an additional coupling rule. The symbolic regression in 0001 describes the charged and pure Dirac curves only. It supplies no sterile-index or vacuum selection rule.
