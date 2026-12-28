# P289 · Row 14 · Prescription dependence of the neutron–proton splitting

[Verifier](verify_p289_v2.py) · [Results](results.json) · [Proposal](../../proposal.yaml) · [Original attempt](../0001/)

Attempt 0002 supersedes the full electromagnetic self-energy claim of 0001. The inertia normalization, tree meson matching and numerical radial equations in 0001 remain inputs. The strange inertia has **prefactor** $2\pi/f_\pi$ multiplying the profile integral. The physical ordering remains open.

## Electric fluctuations

For species $a=p,n$, let $Q_a(r)$ be the enclosed electric charge operator. With $r$ in inverse pion-decay-constant units, the static monopole approximation gives

$$
E_{E,a}=\frac{\alpha f_\pi}{2}\int_0^\infty
\frac{\langle Q_a(r)\rangle^2+\operatorname{Var}Q_a(r)}{r^2}\,dr.
$$

Attempt 0001 kept only the first term even when using the magnetic operator correlator. To isolate the omitted contribution, use its Hermitian shell matrices $M_{aj}$, radial shell functions $w_j$, Gram matrix $G$ and generalized eigenvectors $v_b$ with $v_b^\dagger G v_c=\delta_{bc}$. Inserting the finite resolution of identity between the two charges gives the projected variance

$$
V_a^{(L)}(r)=\sum_{b>0}
\left|\sum_j v_b^\dagger M_{aj}v_0\int_0^r w_j(t)\,dt\right|^2 .
$$

The sum over shells precedes squaring to retain cross terms. We integrate $V_a^{(L)}/r^2$ through the box and add the frozen exterior contribution $V_a^{(L)}(R)/R$. Charge conservation requires the off-diagonal total charge to vanish. The verifier checks $V_a^{(L)}(R)<10^{-8}$ and positive integrated variance. It compares the original mean results with the 0001 function and tests $R=7,9$ and $(L,N_t,N_y)=(4,14,3),(5,22,4)$ for both orderings.

Projection retains only the chosen Yabu–Ando intermediate states. For a fixed state, omitted orthogonal transitions add a nonnegative norm to each species separately. Their **difference** has neither a fixed sign nor an upper bound from this calculation. The magnetic operator uses the original local correlator, whose intermediate states need not coincide with this finite projection. A full current correlator with common intermediate sectors and additional multipoles is still required. The Lean lemma in BaryonIsospinOrdering gives a sufficient sign condition if bounds on omitted variance energies become available.

## Results at $R=9,L=4$

The mixed column uses squared mean electric charge and the magnetic operator. The projected column adds the electric variance correction to the mixed column. Values in MeV use $m_n-m_p$.

| Inputs | Ordering | Both means | Mixed | Projected |
|---|---|---:|---:|---:|
| P282 | Laplace–Beltrami | −0.067498 | +0.063628 | +0.067276 |
| P282 | Haar | −0.148291 | −0.015558 | −0.011746 |
| P298 coupling sensitivity | Laplace–Beltrami | −0.053243 | +0.075112 | +0.078214 |
| P298 coupling sensitivity | Haar | −0.081360 | +0.048699 | +0.051928 |

For example, the P282 Laplace–Beltrami correction is $0.006428-0.002779=0.003649$ MeV. The P282 sign still changes with the ordering. The checks constrain numerical changes of the mixed and projected columns to $10^{-4}$ MeV over these box and basis choices.

The two $(\kappa_4,g_\omega)$ pairs are $(0.0189270,8.68840)$ and $(0.028995256547870378,8.688334832198107)$, as used in P299. Each uses a newly relaxed profile at the original meson matching point. P298 also changes the external source term through $\Delta L_9$ and the pion charge radius (P298 attempt 0001, sections on the shifted vertex and source). Substituting the pair in the minimally gauged rotor leaves that source change unevaluated. The second pair therefore measures sensitivity only. P299 carries both pairs forward separately.
