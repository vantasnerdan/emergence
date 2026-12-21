# LdGS v2.2: what the ADM comparison does—and does not—show

$$
S_M=\int d^4x\sqrt{-g}\left[\frac{R[g]}{2\kappa}-\frac12G_{AB}(q)g^{\mu\nu}\partial_\mu q^A\partial_\nu q^B-V(q)\right],\qquad q^A=M_{ab},\quad M=Eg^{-1}E^{\mathsf T}.
$$

$$
g_{00}=-N^2+\gamma_{ij}\beta^i\beta^j,\qquad Q=E_0-E_i\beta^i,\qquad M=E_i\gamma^{ij}E_j^{\mathsf T}-\frac{QQ^{\mathsf T}}{N^2}.
$$

$$
\mathcal K(dM)=\frac{f_\pi^2}{4}\mathrm{tr}(dP_u dP_u)+\kappa_\theta\mathrm{tr}(P_m dM P_m dM)+\sum_a\frac{\kappa_a}{2}(d\lambda_a)^2.
$$

These are the **M-only two-derivative sector** and the actual quadratic kinetic metric in the source, not a replacement for its completed action. The comparator has **two supplied Lorentzian Einstein–Hilbert terms** and interaction $-\sum_{n=0}^4\beta_nW_n$, where

$$
W_n=[t^n]\det(E_++tE_-)=\det(E_+)e_n(E_+^{-1}E_-).
$$

There is no lattice, evolution, minimization, boundary-value problem or fitted coefficient here. All fields are local. $N,L,a_i,b_i\gt0$, the signature is $(-+++)$, and $r_i=b_i/a_i$. The test observables are exact second derivatives of potential densities at fixed coframes, their relative lapse/shift Hessian determinants, and kinetic/Jacobian ranks. Overall coupling and spatial-volume factors are suppressed when nonzero; quantities are dimensionless algebraic diagnostics, **not measured masses**. $V_6$ in the source is not assigned coefficients: the polynomial test below is the explicitly specified family $V=\sum_{n=0}^4c_ne_n(M)$, not a claim to have evaluated its unspecified $V_6$.

**Scope**: exact local algebra, smooth-branch point transformations and small finite ADM witnesses for unconstrained invertible coframes; this does not count all modes of LdGS, prove its physical stability, or derive a nonlinear BD theorem from minisuperspace.

## Equation-to-code map

Only two inspection artifacts: [the standalone physics/check script](https://github.com/vantasnerdan/emergence/blob/91856d517f598ad94bbf3ac27890fb5c965c2e5a/openwave-m5/ldgs_adm.py), then this note. Every code link is pinned to script commit `91856d517f598ad94bbf3ac27890fb5c965c2e5a`; the note does not claim its own content is in that script-only commit.

| Equation or diagnostic | Implementing function and source |
| --- | --- |
| $e_n$, signed $W_n$, polynomial obstruction; example checking the analytically derived temporal family | [`elementary`, `diagonal`, ldgs_adm.py:27–79](https://github.com/vantasnerdan/emergence/blob/91856d517f598ad94bbf3ac27890fb5c965c2e5a/openwave-m5/ldgs_adm.py#L27-L79) |
| Coframe tadpoles at fixed $g$, quadratic cross terms, tuned nonlinear curvature | [`quadratic`, ldgs_adm.py:82–115](https://github.com/vantasnerdan/emergence/blob/91856d517f598ad94bbf3ac27890fb5c965c2e5a/openwave-m5/ldgs_adm.py#L82-L115) |
| Shifted ADM identity, singular pullback, canonical primary, congruence rank | [`canonical`, ldgs_adm.py:118–153](https://github.com/vantasnerdan/emergence/blob/91856d517f598ad94bbf3ac27890fb5c965c2e5a/openwave-m5/ldgs_adm.py#L118-L153) |
| Actual $\mathcal K$, invariant minor split, determinant tangent, four compensated ADM velocities | [`target_metric`, ldgs_adm.py:156–218](https://github.com/vantasnerdan/emergence/blob/91856d517f598ad94bbf3ac27890fb5c965c2e5a/openwave-m5/ldgs_adm.py#L156-L218) |
| Anisotropic vacuum, constrained lapse path, fixed-det gap counterexample | [`determinant`, ldgs_adm.py:221–241](https://github.com/vantasnerdan/emergence/blob/91856d517f598ad94bbf3ac27890fb5c965c2e5a/openwave-m5/ldgs_adm.py#L221-L241) |
| Compact/eta shifted roots, eigenvalue perturbation and rational identity for $C$; analytic full-Hessian leading product; engineered $f_{\star}$ | [`shift_and_engineered_metric`, ldgs_adm.py:244–306](https://github.com/vantasnerdan/emergence/blob/91856d517f598ad94bbf3ac27890fb5c965c2e5a/openwave-m5/ldgs_adm.py#L244-L306) |
| Generic shifted $e_n(M)$: direct principal minors, rank-one lemma, full Hessian, shift elimination | [`polynomial_shift`, ldgs_adm.py:320–369](https://github.com/vantasnerdan/emergence/blob/91856d517f598ad94bbf3ac27890fb5c965c2e5a/openwave-m5/ldgs_adm.py#L320-L369) |
| Exact gates, rejected controls and exposed mutation inputs | [`equal`, `reject`, ldgs_adm.py:31–44](https://github.com/vantasnerdan/emergence/blob/91856d517f598ad94bbf3ac27890fb5c965c2e5a/openwave-m5/ldgs_adm.py#L31-L44), [`main`, ldgs_adm.py:309–317](https://github.com/vantasnerdan/emergence/blob/91856d517f598ad94bbf3ac27890fb5c965c2e5a/openwave-m5/ldgs_adm.py#L309-L317) |

## 1. The lapse kinetic allegation is refuted—not repaired by choosing a preferred variable

At invertible $E$, $D_EM$ maps onto all symmetric matrices: for any symmetric $dM$, take $dE=\tfrac12dM E^{-\mathsf T}g$. Its kernel has dimension six. Locally one may therefore complete $(M,g)$ with six fibre coordinates $\Lambda$ into an invertible **point** chart $(E,g)\leftrightarrow(M,g,\Lambda)$. This is not a claim of a global eigenvector chart. The fibre obeys $\Lambda g^{-1}\Lambda^{\mathsf T}=g^{-1}$ on the right of $E$.

$$
\Theta=p_E:dE+p_g:dg=\pi_A dq^A+P_g:dg+P_\Lambda d\Lambda,\qquad \widehat H^{(M)}_{\rm velocities}=J^{\mathsf T}GJ,\qquad P_\Lambda=0.
$$

The displayed Hessian is the **normalized matter velocity bilinear**, with the nonzero factor $\sqrt{\gamma}/N$ omitted; it is not the total GR kinetic Hessian. In the M-only chart the fibre has no velocities, so the six fibre momenta vanish as primary constraints. The cotangent lift preserves the symplectic form and constraint structure. It does **not** require $G$ to be invertible. Apparent $\dot N^2$ and $\dot\beta^2$ terms are correlated with coframe velocities, not additional independent kinetic terms. For example, $q=-L^2/N^2$ gives the primary $P_N=p_N+(L/N)p_L=0$. With nonzero shift, compensating $\delta E_0=Q\delta N/N$ or $\delta E_0=E_i\delta\beta^i$ leaves $M$ unchanged at fixed spatial metric. The script tests all four null velocities in the actual rank-eight $\mathcal K$ at a nonzero three-component shift. An added independent lapse kinetic term fails that same null-vector gate.

For the scalar-type sector let $w^A=\dot q^A-\beta^i\partial_iq^A$. On a constant-rank stratum, $p=\sqrt\gamma Gw/N$ lies in $\mathrm{im}(G)$ and

$$
\mathcal H_M=N\left[\frac{p^{\mathsf T}G^-p}{2\sqrt\gamma}+\sqrt\gamma\left(V+\frac12G_{AB}\gamma^{ij}\partial_iq^A\partial_jq^B\right)\right]+\beta^ip_A\partial_iq^A+\mu^a v_a^Ap_A.
$$

Here $G^-$ is an inverse **only on the image**, $GG^-G=G$, and $v_a$ span its kernel. No full inverse or regulator is introduced. Primary and subsequent target-space constraints still require consistency analysis; this formula is not a propagating-mode count. Extra M-only first-derivative terms do not invalidate the point-map argument, but are not included in this displayed Hamiltonian.

At $M=\mathrm{diag}(-G,1,\varepsilon,\varepsilon)$, positive coefficients with equal minor amplitude weights give rank **8**, not 10: the two charge-to-minor tilts $dM_{12},dM_{13}$ are null. The Cartesian minor split remains stiff when its polar angle degenerates: equal unit eigenvalue-amplitude weights contribute $\mathrm{tr}(h_m^2)/2$, including $h_{23}^2$, not just the diagonal squares. Fixed determinant removes one amplitude tangent: dimension 9, kinetic rank **7**. Vanishing coefficients or other backgrounds can lower ranks; spatial gradients and extra sectors can change the velocity Hessian. These are neither eight nor seven proven propagating modes.

**Verdict on the initial lapse-kinetic claim: REFUTED for the alleged new lapse ghost; QUALIFIED for “ten matter fields.”** There are ten M coordinates, a possibly singular matter kinetic metric and no second EH term in printed LF/final. Six fibre directions are gauge only if **every retained term** sees $E$ through $M$. Optional lock, torsion/light, connections or spin-lift dynamics must not be silently dropped. If $E$ is instead constrained to derivatives of other fields, this unconstrained point-transformation argument does not apply.

## 2. What the diagonal potential test establishes

For zero shift, $E_+=\mathrm{diag}(N,a_i)$ and $E_-=\mathrm{diag}(L,b_i)$,

$$
\sqrt{-g}\,e_n(S)=a_1a_2a_3\left[N e_n(r)+L e_{n-1}(r)\right],\qquad S=\mathrm{diag}(L/N,r_i).
$$

Both lapse second derivatives vanish, including $n=0,4$. By contrast, compact $M$ has spectrum $(-L^2/N^2,r_i^2)$ and

$$
\frac{\partial^2}{\partial N^2}\left[N\sum_{n=0}^4c_ne_n(M)\right]=-\frac{2L^2}{N^3}\sum_{n=1}^4c_ne_{n-1}(r_1^2,r_2^2,r_3^2).
$$

The polynomial vanishes identically over independent spatial ratios only for $c_1=\cdots=c_4=0$. Nonzero individual $e_n(M)$ also have nonzero $L$ curvature. This confirms the initial polynomial obstruction **as a fixed-coframe algebraic test**, not a ghost diagnosis for the M-only action.

For a general smooth spectral function, hold the three positive eigenvalues fixed and set $y=\lambda_-\lt0$. Lapse affinity instead requires

$$
2yV_{yy}+V_y=0,\qquad V=A(\lambda_1,\lambda_2,\lambda_3)+\sqrt{-\lambda_-}\,B(\lambda_1,\lambda_2,\lambda_3).
$$

Arbitrary smooth symmetric $A,B$ pass this diagonal test. For example $A=\sum_i\lambda_i^4$, $B=\exp(\sum_i\lambda_i)$ is not HR's spatially multiaffine family. Thus **diagonal uniqueness of $e_n(\sqrt{\lvert M\rvert})$ is REFUTED**. The unique negative eigenvalue supplies a well-defined distinguished argument; symmetry among all eigenvalue labels does not remove this freedom on the one-negative branch.

Signed tetrad roots also matter: replacing $L$ by $-L$ preserves affinity but changes $W_n$. Principal absolute roots erase that sign. A real square-root branch, orientation and relative-frame equations are additional assumptions; a diagonal check does not select them.

## 3. Quadratic tuning, actual vacuum and determinant restriction

The following exactly reproduces the specified **fixed $g=\eta$, diagonal $E_{aa}=1+z_a$ coframe perturbation**, not a complete metric FP analysis. Write $H_{ab}=\partial_{z_a}\partial_{z_b}V$ at zero.

| Internal contraction/comparator | Tadpole and diagonal-square tuning | Remaining cross terms of $V$ |
| --- | --- | --- |
| Lorentzian comparator, positive spectrum of $\eta M$ | $c_1=-3c_2-3c_3-c_4$ | $H_{01}=H_{12}=4(c_2+2c_3+c_4)$ |
| Actual compact $M$ with spectrum $(-1,1,1,1)$ | $c_1=3c_3+2c_4$, $c_2=-2c_3-c_4$ | $H_{01}=0$, $H_{12}=-8(c_3+c_4)$ |

The action contains $-V$, hence its mass-term signs reverse. The compact pattern is not a nonzero Lorentz-invariant FP mass. The trivial zero-mass case is an exception. The initial coefficients are **CONFIRMED in this stated convention**, not as an anisotropic-background mass spectrum.

At $L=1$ and equal spatial ratio $r$, the tuned $N$ curvatures are

$$
D_\eta=\frac{2(r^2-1)}{N^3}\left[3c_2+3(r^2+1)c_3+(r^4+r^2+1)c_4\right],\qquad D_\delta=-\frac{2(r^2-1)^2}{N^3}\left[3c_3+(r^2+2)c_4\right].
$$

They fail to vanish **identically**, not at every $r\ne1$ for every tuning. Counterexample: $r=2$, $(c_1,c_2,c_3,c_4)=(-20,7,0,-1)$ gives $D_\eta=0$ despite nonzero quadratic cross coefficient 24. This corrects the proposed literal “any $r\ne1$” wording.

Use the actual vacuum family, not the isotropic surrogate: at $(-G,1,\varepsilon,\varepsilon)=(-9,1,1/4,1/4)$ the fixed-coframe $\partial_N^2[Ne_n(M)]$ values for $n=1,2,3,4$ are **$(-18,-27,-81/8,-9/8)$**. The Minkowski-tuned $e_2-3e_1$ gives **27**, whereas the isotropic substitution gives zero.

On $\det M=-D\lt0$ the diagonal constraint is $L=N\sqrt{D/(r_1^2r_2^2r_3^2)}$. Substitution makes every $NV(M)$ affine along that constrained path, since all eigenvalues are then independent of $N$. It changes the variation: one cannot use the Hessian at fixed $E$ as a constrained Dirac test. In M variables a multiplier $-N\sqrt\gamma\rho(\det M+D)$ remains lapse-linear; the target constraint and its consistency must be retained. Fixed determinant does **not** uniformly protect a gap: $M(t)=\mathrm{diag}(-t,t,1,t^{-2})$ has determinant $-1$ and sign gap $2t\to0$. At each finite invertible point the negative projector is nevertheless isolated and smooth.

## 4. Nonzero shift: a necessary obstruction, not a minisuperspace proof

For the **polynomial family itself**, take diagonal $E$, spatial metric $I$, $x_i=r_i^2$ and $Q=(L,-r_iv_i)$. The rank-one determinant lemma gives the full three-shift result without diagonalizing $M$:

$$
M=\mathrm{diag}(0,x_1,x_2,x_3)-QQ^{\mathsf T}/N^2.
$$

$$
\det(I+tM)=\prod_i(1+tx_i)-\frac{t}{N^2}\left[L^2\prod_i(1+tx_i)+\sum_i x_iv_i^2\prod_{j\ne i}(1+tx_j)\right].
$$

$$
NV=NA-\frac{L^2B+\sum_i d_iv_i^2}{N}.
$$

$$
A=\sum_{n=0}^3c_ne_n(x),\quad B=\sum_{n=1}^4c_ne_{n-1}(x),\quad d_i=x_i\sum_{n=1}^3c_ne_{n-1}(x_{\ne i}).
$$

$$
\det\partial^2_{(N,v_1,v_2,v_3)}(NV)=\frac{16L^2B\,d_1d_2d_3}{N^6}.
$$

The script independently sums the direct principal minors of the generic shifted matrix, compares every generating-polynomial coefficient, forms the full four-variable Hessian, and rejects a reversed shift sign. If any of $c_1,c_2,c_3$ is nonzero, rank is generically four over independent positive $x_i$; accidental zeros are possible. A $c_4$-only term instead has $d_i=0$ and rank one: its singular branch is not an HR result.

For a stipulated canonical two-EH auxiliary Hamiltonian with additional affine terms $NR+\sum_iP_iv_i$, regular shifts solve $v_i=NP_i/(2d_i)$. The reduced expression is $N(A+R+\sum_iP_i^2/(4d_i))-L^2B/N$, with relative lapse curvature $-2L^2B/N^3$. Thus the standard relative-lapse multiplier is lost on this regular generic branch. An invertible auxiliary redefinition preserves Hessian rank **at stationary auxiliary equations of the full Hamiltonian**, not for an arbitrary nonstationary potential in isolation. This conditional two-EH diagnostic is not a constraint count or ghost diagnosis for the actual M-only LdGS kinetic theory.

For $E=I$, spatial metric $I$ and one shift $v$, the compact root sum and the Lorentzian HR comparator densities are

$$
F_\delta=N\sum_a\sqrt{\lvert\lambda_a(M)\rvert}=\sqrt{\sqrt{(N^2-1-v^2)^2+4N^2}+2N}+2N,\qquad F_\eta=\sqrt{(N+1)^2-v^2}+2N.
$$

At $N=v=1$, $\det\partial^2_{(N,v)}F_\delta=-2\sqrt5/25$, whereas $\det\partial^2_{(N,v)}F_\eta=0$. The eta redefinition $v=(N+1)n$ gives an affine density. Even HR can have nonzero **raw** $\partial_N^2F$ before that redefinition: raw lapse curvature alone is not the criterion at nonzero shift.
This is a reduced two-auxiliary witness; the full four-auxiliary statement below uses its stated small-shift expansion, not an inference from a nonzero minor alone.

For the broader class of smooth compact potentials affine at zero shift, write $V=A(r)+(L/N)B(r)$ on the diagonal. Here $A_i,B_i$ are derivatives with respect to $r_i$, and primes denote derivatives with respect to $N$. The orthonormal shift is $v_i=a_i\beta^i$ (no sum); differentiating twice with respect to raw $\beta^i$ adds a factor $a_i^2$. With shift along axis $i$,

$$
C_i=\left.\partial_{v_i}^2(NV)\right|_0=\frac{r_i^2\left[L(B-r_iB_i)-Nr_iA_i\right]}{L^2+r_i^2N^2}=\frac{aN+b}{L^2+r_i^2N^2}.
$$

$$
\frac12C_iC_i''-(C_i')^2=-\frac{a^2L^2+b^2r_i^2}{(L^2+r_i^2N^2)^3}.
$$

On a branch with all three shift Hessians invertible, this is the leading relative-lapse Schur obstruction. It is strictly negative for nonzero $C_i$. For the root sum at $N=2,L=r_i=1$, the reduced determinant starts at $-2v_i^2/125$, and the full four-auxiliary determinant at $-2v_i^2/3125$. Thus the compact absolute-root family cannot simply inherit the regular eta HR construction **with its original independent coframe/kinetic split held fixed**. Singular shift branches are not excluded by this argument. If all $C_i$ vanish identically, the equations give only constant $A$ and $B$ proportional to $r_1r_2r_3$: cosmological/determinant-root endpoints. No general nonlinear constraint theorem is claimed here.

There is also a genuine **different-theory loophole**, so “compact implies no possible HR completion” would be false. Define the spectral sign and a new Lorentzian metric

$$
J(M)=I-2P_-(M),\qquad C=E^{\mathsf T}E,\qquad f_{\star}=E^{\mathsf T}J(M)E,\qquad E(g^{-1}f_{\star})E^{-1}=MJ(M)=\lvert M\rvert.
$$

Hence $e_n(\sqrt{\lvert\lambda(M)\rvert})$ really is an HR spectral potential **if the independent second metric and its kinetic term are $f_{\star}$ and $\mathrm{EH}[f_{\star}]$**. This is not $\mathrm{EH}[C]$ (which is Euclidean), nor the printed M-only action. On a simultaneous real diagonalizable branch, write $X=g^{-1}C$, $Y=g^{-1}f_{\star}$. Then $X^2=Y^2$; the differential has factors $(x_i+x_j)/(\lvert x_i\rvert+\lvert x_j\rvert)$ and is locally invertible when the timelike absolute eigenvalue does not collide with a spatial one. The actual $G\gt1$, $0\lt\varepsilon\lt1$ vacuum meets that local separation. At collision, $E=I$ and a nontrivial Lorentz boost give the same $g=f_{\star}=\eta$ but different $C$: the inverse fails. The script tests both the signature-sensitive similarity and this collision. A pure two-metric completion also makes internal orientation a spectator; it does not preserve the original pion dynamics by assertion. Retaining extra $\mathcal K(M)$, lock or shared matter requires a new constraint analysis.
This does not require changing the compact internal group to SO(1,3); it changes the kinetic theory.

**Two-EH verdict:** the Lorentzian square-root/wedge interaction has the established HR constraint theorem under its kinetic, real-branch, relative-frame and matter-coupling hypotheses. P270's finite saddle check is not that theorem. Compact polynomial $e_n(M)$ fails the elementary comparison; diagonal-affine nonpolynomials have much greater freedom, but do not acquire HR ghost freedom from that fact. LdGS as printed supplies neither this second EH term nor a specified HR interaction.

## Independent adversarial audit and corrections

The producing assistant's exact script is not labelled independent. A separate AI refuter started from the actual TeX, constructed its own diagonal-coframe and shifted $2\times2$ calculations, and used a non-diagonal rational coframe for the congruence Jacobian. A third AI-assisted derivation checked the regular-shift obstruction, full actual-K compensated ADM velocities and the engineered-metric branch. These are independent algebraic implementations, **not human endorsement or a full physical audit**.

Recorded refutation evidence supplied by the independent refuter:

* **REFUTED and repaired in this artifact:** the first script omitted the off-diagonal minor contribution of the equal-weight eigenvalue-amplitude term at degeneracy. Rotating $h_m=\mathrm{diag}(1,-1)$ to $h_{23}=1$ wrongly changed $\mathcal K$ from 3 to 2. The corrected invariant expression gives **3 to 3**; the old omission is now explicitly rejected by the same equality consumer. Rank conclusions survive the repair; the final receipt is for corrected bytes.

* **REFUTED:** $\dot N^2$ implies a ghost. Its independently derived scalar Hessian has determinant zero and kernel $(N,L)$. The non-diagonal four-dimensional $D_EM$ has rank 10; zeroing one coframe row changes it to 9 (invertibility mutation).
* **CONFIRMED/QUALIFIED:** FP coefficients in the table and anisotropic curvatures above; fixed-det substitutions are not Dirac proofs. Its own actual-K Hessian has rank 8, determinant tangent rank 7; adding the missing charge-minor stiffness breaks the null test.
* **REFUTED:** uniqueness from diagonal affinity. Its independent counterexample uses arbitrary spatial functions. **QUALIFIED:** importing the eta shift redefinition fails: at $N=1,L=2,b=3,n=1/5$, compact redefined curvature is $0.042017994330741$, eta zero. This number is a diagnostic cross-check, not a tolerance gate.
* **CONFIRMED/QUALIFIED:** the $f_{\star}$ spectral identity; its rational-boost collision gives $C_{00}=C_{11}=17/8$, $C_{01}=15/8$ while $f_{\star}=\eta$. The wrong choice $J=I$ can satisfy the squared identity yet fails Lorentzian signature. Its noncommuting P270 determinant coefficients were $(3,10,20,30,17)$; transposing the second frame produced residual $(0,6,21,14,0)$.
* **CONFIRMED/QUALIFIED, polynomial nonzero shift:** an independent characteristic-polynomial construction gave zero residual for the rank-one formula and full Hessian determinant. At $x=(4,9,25)$, $(c_0,\ldots,c_4)=(2,-1,2,1,3)$, $N=3$, $L=2$, $v=(1,2,3)$, it found $A=1586$, $B=3136$, $d=(1168,1413,1525)$, rank 4 and determinant $56126552473600/81$. The $c_4$-only rank is 1; a $c_2$-only case has rank 4. Deleting the matrix's off-diagonal terms produced density residual $170464/27$, rejecting that broken input. These remain conditional auxiliary/potential tests, not the full constrained LdGS Hamiltonian.
* Source-scope corrections incorporated: equal minor weights at degeneracy; no assumed full-rank $\mathcal K$; light/lock/fibre caveats; no uniform determinant gap; no claim to audit the product-invariant completion described at TeX line 1828.

The independent refuter also re-walked the equation-to-code map: the temporal family is an analytical ODE solution with an example check, not a general-function solver; the absolute-root small-shift coefficient is an analytical product, not a direct full-Hessian computation in this script (the separate polynomial case now does form that Hessian). Its own **direct four-variable Hessian** independently gave $-2/3125$, agreeing with that product. These distinctions and the spatial-frame shift convention are incorporated above.

**Final targeted independent verdict: PASS**, scoped to final script SHA-256 `de94957864c6f5b9402cd289f0307e53f7ee7eacee2726a7d131779b7c1e4d25` and the scientific sections/map reviewed. The refuter re-walked the unchanged core boundaries and new `polynomial_shift` lines **320–369**, checking direct minors, the full Hessian, regular shift elimination, singular endpoint and stated scope against its independent characteristic-polynomial construction. Its final-byte run used Python **3.12.3**, SymPy **1.14.0**, one thread: ordinary exit **0**, internal wall **3.780 s**; the new polynomial-shift mutation exited **1** at the intended density assertion. Its six earlier, unchanged block mutations retain their prior exit-1 evidence; the producing assistant separately reran **all seven** mutations on final bytes as recorded below. The map now includes the appended function and every code link uses final script commit `91856d517f598ad94bbf3ac27890fb5c965c2e5a`. Rendered-page inspection remains the delivery owner's check; this verdict is not a stability theorem, full-constraint audit or human endorsement.

## Reproduction receipt and exact gates

Run from the checkout root with Python and SymPy installed:

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B openwave-m5/ldgs_adm.py
python -B openwave-m5/ldgs_adm.py --mutate canonical
```

The ordinary run must exit **0**, all exact assertions passing. Each exposed mutation (`wedge`, `fp`, `canonical`, `kinetic`, `det`, `shift`, `polynomial-shift`) must instead reach its named scientific assertion and exit **1**. No tolerance, random seed or convergence extrapolation is used. The mutation command is deliberately a failing example, not an alternate successful run.

**Final corrected-script receipt:** task `openwave-m5-ldgs-v22-bd`, written **2026-12-21 07:51 UTC**; base **e627fb68cca78b54fb0bf9f22cd6f3396c600804**; source package Zenodo **25458900**; machine class **workstation**; Python **3.12.3**, SymPy **1.14.0**, one thread. Script SHA-256: `de94957864c6f5b9402cd289f0307e53f7ee7eacee2726a7d131779b7c1e4d25`.

The ordinary command exited **0**, wall **4.859 s** including interpreter startup (**4.020 s** inside the script). Seven `--mutate` commands, in the order above, each exited **1** at its intended assertion; wall times **0.941, 1.577, 1.832, 2.313, 2.163, 3.049, 3.604 s**. Residuals included $2L^2/N^3$, $8(c_3+c_4)$, rank error 2, gap error $-1$, $-2\sqrt5/25$ and, for the new polynomial sign mutation, $-2d_1v_1^2/N$. The repaired minor-amplitude rotation gate gives **3=3**, while its omitted-cross-term control is rejected. Comparators are exact symbolic zero/rank assertions, with no regenerated data files, stored run log or floating tolerance. These outputs and exits are transcribed here to keep the requested two-file delivery; a receipt records execution, not correctness.

## Sources, assumptions and not computed

Source inspected: Zenodo **record 25458900**, DOI [10.5281/zenodo.25458900](https://doi.org/10.5281/zenodo.25458900), extracted `LdGS_chain.tex` v2.2: lines **224**, **248–254**, **274–300**, **520–526**, **774–785**, and **1828**.  P270: baseline **e627fb68cca78b54fb0bf9f22cd6f3396c600804**, `proposals/P270-microscopic-composite-tetrad-saddle/attempts/0001/derivation.md`. OpenWave [AI hygiene](https://github.com/openwave-labs/openwave/blob/944d755a9b2a38468f153804d21141eee404ecfe/AI_HYGIENE.md) and [method standard](https://github.com/openwave-labs/openwave/blob/944d755a9b2a38468f153804d21141eee404ecfe/dev_docs/METHOD_NOTE.md) were read at **944d755**. Constraint/theory references: [HR secondary constraint](https://arxiv.org/abs/1111.2070), [Hinterbichler–Rosen interacting spin-2 fields](https://arxiv.org/abs/1203.5783), [square-root branch conditions](https://arxiv.org/abs/1305.0236).

**Not computed:** a complete Dirac algorithm for LF/final or any singular shift branch; nonlinear stability, hyperbolicity, masses or physical ghost residues of LdGS; the actual unspecified $V_6$ coefficients, its stationary vacuum or anisotropic mass spectrum; the full Skyrme/sextic/Higgs/gauge/current/spin-lift/light/lock/torsion theory or its Haar-averaged product-invariant completion; quantum measure/anomalies, loop corrections, topology of global fibre charts, a UV completion, microscopic generation of either EH term, or phenomenology. No manuscript endorsement or external posting is authorized by this note.

**Decision:** distinguish the kinetic theory before comparing potentials. The M-only formulation defeats the alleged lapse-kinetic ghost, but is not P270 bimetric gravity. A proposed two-EH completion must specify its independent Lorentzian second metric, branch, interactions and matter couplings before the HR theorem can be applied. This internal draft supports that precise technical question—not an endorsement or rejection of the complete LdGS program.
