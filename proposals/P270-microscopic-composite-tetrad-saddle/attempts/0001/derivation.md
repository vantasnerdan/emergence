# P270 Attempt 0001: A conditional flat saddle for two composite tetrads

**Frontier 1 (`microscopic-origin`, P262/P265).** Given a two-tetrad EFT with positive second-order Einstein–Hilbert (EH) kinetic terms, the tuned flat branch realizes the Einstein and Fierz–Pauli (FP) exchange channels and constrains the relative Lorentz variables. The calculation does **not** derive this EFT from the reservoirs. [`verify_p270.py`](verify_p270.py) records its symbolic identities and numerical checks in [`results.json`](results.json).

## 1. Reference-Free Polynomial 4-Form Composite Tetrad Construction

In metric variables $(g, f)$, Hassan-Rosen bimetric theory (`P265`) requires a matrix square root $\sqrt{g^{-1}f}$, raising the question of how such a structure could emerge from a reference-free microscopic fermion substrate $\chi_\pm$ without importing a fixed background metric $\eta_{\mu\nu}$.

An Akama–Diakonov–Wetterich type ansatz for the two reservoirs of P262's finite-thickness wall is $E_\pm{}^a_\mu = \frac{i}{2}\bar\chi_\pm \gamma^a \overleftrightarrow{\partial}_\mu \chi_\pm$. This motivates the variables; the ordinary derivative does not by itself establish local Lorentz covariance under position-dependent spin rotations. We treat $E_\pm$ as independent effective coframes, with $g_\pm=E_\pm^T\eta E_\pm$ and internal $\eta=\mathrm{diag}(-1,1,1,1)$. We supply $S_{\mathrm{EH}}[E_+]+S_{\mathrm{EH}}[E_-]$ with positive weights, not a result of integrating out $\chi_\pm$. The free minimal heat-kernel count $C_R=N_0+N_W-4N_1$ is $+3$ for P261's $(2,5,1)$ and $+1$ for P267's pre-IR $(4,5,2)$; these signs do not fix either renormalized kinetic term.

Choose the [Hinterbichler–Rosen](https://arxiv.org/abs/1203.5783) wedge interaction. It needs no fixed spacetime metric and preserves simultaneous local Lorentz transformations:

$$S_{\mathrm{int}}[E_+, E_-] = -\int \sum_{n=0}^{4} \beta_n \, W_n(E_+, E_-), \qquad W_n(E_+, E_-) \equiv \frac{1}{n!(4-n)!} \epsilon_{abcd}\epsilon^{\mu\nu\rho\sigma} E_+^a{}_\mu \cdots E_-^d{}_\sigma.$$

Multilinearity gives $W_n=[t^n]\det(E_++tE_-)$. Factoring out invertible $E_+$ gives $\det(E_+)e_n(E_+^{-1}E_-)$. The wedge polynomial itself requires neither an inverse nor a square root. A seeded pair of generic tetrads checks all five coefficients by direct Levi-Civita contraction (maximum error below $10^{-12}$).

## 2. Quadratic saddle and signed Lorentz block

Write $V=\sum_n\beta_n W_n$, $E_\pm=c_\pm(I+Y_\pm)$, $Y_\pm=\eta(h_\pm/2+a_\pm)$, with $h_\pm^T=h_\pm$ and $a_\pm^T=-a_\pm$. Use $c_+=1$, $c_-=1.2$, $(\beta_1,\beta_2,\beta_3)=(1,-0.2,0)$ and $r=c_-/c_+$. Vanishing coefficients of $\mathrm{tr}\,Y_\pm$ fix

$$\beta_0=-3r\beta_1-3r^2\beta_2-r^3\beta_3,\qquad
\beta_4=-r^{-3}\beta_1-3r^{-2}\beta_2-3r^{-1}\beta_3.$$

In $\det(E_++tE_-)$, set $Z=c_+Y_++tc_-Y_-$. The quadratic coefficient in the fluctuations is $(c_++tc_-)^2[(\mathrm{tr}\,Z)^2-\mathrm{tr}(Z^2)]/2$. Combining its $t$ coefficients with the tuned $\beta_n$ gives, for $D=Y_+-Y_-$,

$$V^{(2)}=\frac{B}{2}\left[\mathrm{tr}(D^2)-(\mathrm{tr}\,D)^2\right],\qquad
B=c_+c_-(c_+^2\beta_1+2c_+c_-\beta_2+c_-^2\beta_3)=0.624.$$

Symmetric–antisymmetric cross traces vanish. Central differences of the potential give maximum symmetric tadpole $1.39\times10^{-11}$ and mixed Hessian entry $8.88\times10^{-10}$.

**Symmetric sector (20D).** For $h_r=h_+-h_-$ the potential is $B[h_r^{\mu\nu}h_{r\mu\nu}-(\mathrm{tr}\,\eta h_r)^2]/8$. Its Hessian matches the verifier's relative FP block with coefficient $B/2=0.312$ to $3.34\times10^{-9}$. For supplied weights $a=1,b=1.5$, the variables $h_c=(ah_++bh_-)/(a+b)$ and $h_r$ diagonalize the kinetic term with weights $a+b$ and $w_r=ab/(a+b)$. Thus $m_{\rm rel}^2=B/(2w_r)=0.52$ in this example's units. At $k=(0,0,0,0.7)$ the four diagonal gauge variations $k_\mu\xi_\nu+k_\nu\xi_\mu$ span the numerical kernel (maximum residual $5.12\times10^{-9}$; other absolute eigenvalues above $0.1$).

On the 16D quotient, source weights $(a,b)$ and $(1,-1)$ isolate $h_c$ and $h_r$ respectively. For conserved dust and transverse pressure probes, the coefficient of $TT'$ relative to $T_{\mu\nu}T'^{\mu\nu}$ is $r_u=-A_{12}/(A_{11}+A_{12})$. The projected results $-0.50000000$ and $-0.33333334$ match the Einstein and FP values $-1/2$ and $-1/3$. These are separate exchange channels, not a calculation of total light deflection.

**Local Lorentz sector (12D).** With $A=a_+-a_-$, the remaining potential is

$$\frac{B}{2}\mathrm{tr}[(\eta A)^2]
=B\left(\sum_i A_{0i}^2-\sum_{i<j}A_{ij}^2\right),\qquad i,j=1,2,3.$$

The verifier tests **both** the signed eigenvalues and the full matrix in the labelled antisymmetric basis. For the Hessian of $V$ (the action contains $-V$), normalized relative directions $(v,-v)/\sqrt{2}$ have eigenvalues $-4B=-2.496$ for three rotations and $+4B=+2.496$ for three boosts. Six common directions $(v,v)/\sqrt{2}$ are Lorentz gauge zeros. The block error is below $4\times10^{-9}$. The signs describe an indefinite algebraic form, not propagating masses or kinetic ghosts. The metric EH terms contain no quadratic kinetic operator for these directions. There is **no** independent Palatini connection or torsion $T^a=dE^a+\omega^a{}_b\wedge E^b$ under test.

The relative equation sets $A=0$, the linearization of the Deser–van Nieuwenhuizen condition $E_+^T\eta E_-=E_-^T\eta E_+$. For $X=E_+^{-1}E_-$ this condition means $g_+X=X^Tg_+$, not ordinary matrix symmetry, and then $X^2=g_+^{-1}g_-$. Beyond the flat neighborhood, equivalence to the metric interaction requires invertible frames, a compatible real square-root branch and satisfaction of the nonlinear relative equations. A local nonsingular relative Hessian does not select a global branch or exclude degeneracies. See Hinterbichler–Rosen above and [Deffayet–Mourad–Zahariade on symmetric vielbeins](https://arxiv.org/abs/1208.4493).

## 3. Exposing mutation controls

* **M1 — fixed reference.** Adding $\epsilon_{\rm ref}=10^{-3}$ times the FP matrix to both diagonal blocks lifts all four gauge zeros at the probe momentum (minimum absolute eigenvalue $1.22\times10^{-6}$). At $k_3=10^{-4}$ the formerly diagonal source gives $r_u=-0.333334$, consistent with massive linear exchange. This tests explicit symmetry breaking, not the hypotheses of the Weinberg–Witten theorem.
* **M2 — trace detuning.** Set $c_{\rm trace}=1-\delta c$. With $s=-k^2$, the symbolic diagonal four-component determinant contains $(m_{\rm rel}^2-s)^2$ and a scalar factor proportional to $(3-4\delta c)m_{\rm rel}^2-2\delta c\,s$. At FP tuning the extra pole disappears; otherwise $m_{\rm BD}^2=m_{\rm rel}^2(3-4\delta c)/(2\delta c)$. The pole is timelike for $0<\delta c<3/4$ and tachyonic for $c_{\rm trace}>1$. At $c_{\rm trace}=0.75$ its squared mass is $2.08$ and its residue in the $R/(m^2-s)$ convention is $-0.5556$, versus $+2.2222$ for spin two. The label BD denotes this linear scalar diagnostic, not a proof of a nonlinear constraint.
* **M3 — flat stationarity.** Shifting $\beta_0$ by $+0.1$ adds $0.05c_+^4\,\mathrm{tr}(\eta h_+)$ at first order. The maximum tadpole becomes $0.05$. This rules out that flat point without constructing a curved solution.

## 4. P267 scale comparison and open inputs

The [P267 matched example](../../../../memory/marvin/proposals/P267-conserved-eft.md) is a **separate** normalization, not the numerical Hessian above. For $\epsilon=10^{-3}$, $M_{\rm rel}=\epsilon^{-3}f$, reduced $M_{\rm Pl}=2M_{\rm rel}=2\times10^9 f$, $m_{\rm FP}=1.5f$ and $\Lambda_{\rm IR}=0.5f$, the ratios are $m_{\rm FP}/M_{\rm Pl}=7.5\times10^{-10}$ and $m_{\rm FP}/\Lambda_{\rm IR}=3$. For positive detuning, $m_{\rm BD}\ge10\Lambda_{\rm IR}$ requires $0<\delta c\le27/236\simeq0.114407$; this is not a bound on the absolute value for either sign.

Assuming $\delta c=(m_{\rm FP}/M_{\rm Pl})^2=5.625\times10^{-19}$ gives a **formal** $m_{\rm BD}/\Lambda_{\rm IR}\simeq4.899\times10^9$, far beyond $\Lambda_3/\Lambda_{\rm IR}=(m_{\rm FP}^2 M_{\rm rel})^{1/3}/\Lambda_{\rm IR}\simeq2621$. The verifier carries $\delta c$ directly because subtracting it from unity loses it in binary64. The estimate is neither a loop computation nor a prediction of a pole within the EFT.

The induced measure for $D\chi_\pm\to DE_\pm$, saddle dominance at finite flavor number, emergence of local Lorentz symmetry and EH kinetics, radiative matching, nonlinear branch control and UV completion above $\Lambda_3$ remain open.
