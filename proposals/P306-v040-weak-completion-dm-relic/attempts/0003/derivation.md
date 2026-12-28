# P306 · One-loop comparator and custodial sums

[Verifier](verify_p306_v3.py) · [Receipt](results.json) · [Loop formulas](loops.py) · [Custodial sums](custodial.py) · [Lean](../../../../formal/Emergence/WeakCompletionDMRelic.lean) · [Previous attempt](../0002/derivation.md)

**The 0.70% tree offset in the muon coupling has the size and sign of the
omitted standard model loops.** At strict one loop it becomes −0.149%.
This is a comparator. The loops contain standard model fields only and
multiply the W3 tree amplitude, so it is no matching calculation for the
strip. Two exact cancellations bound the custodial breaking added by the
P305 doublets and the lepton towers. One consequence of the shared lepton
vertex makes the quark mixing residuals slightly worse.

The currents, Born widths, relic density and global response of
[0002](../0002/derivation.md) are unchanged. P307 and P308 continue to
read that attempt. No parameter is fitted here.

| Quantity | Tree | One loop | Comparison |
|---|---:|---:|---:|
| $G_\mu/G_{\rm ref}-1$ | +0.70254% | −0.14906% | 0 |
| $M_W$ in GeV | 79.95338 | 80.42995 | 80.3625 ± 0.0077 |
| $\Gamma_W$ in GeV, QCD factor only | 2.02645 | 2.07803 | 2.14 ± 0.05 |
| $\Gamma_Z$ in GeV, QCD factor only | 2.43574 | 2.49879 | 2.4955 ± 0.0023 |
| $\Delta\rho$ of the 62 doublets |  | $-3.013\times10^{-7}$ |  |
| $\Delta\rho$ of the heavy lepton levels |  | $-1.194\times10^{-11}$ |  |

The experimental values are from the
[PDG 2026 electroweak review](https://pdg.lbl.gov/2026/reviews/rpp2026-rev-standard-model.pdf),
Eqs. 10.30 and 10.33 and Sec. 10.5. The one-loop $M_W$ misses by 67 MeV,
far outside the experimental error. The size of the neglected higher
orders is given below.

## 1. Electroweak matching

Write $S=\sin^2\hat\theta=0.23122$, $C=1-S$, $\hat\alpha^{-1}=127.95$ and
$G_{\max}=1/(\sqrt2v^2)=\pi\hat\alpha/(\sqrt2SCM_Z^2)$. In the $\overline{\rm MS}$ scheme
at $\mu=M_Z$, [Degrassi, Gambino and Giardino](https://arxiv.org/abs/1411.7040) define

$$
\frac{G_\mu}{\sqrt2}=\frac{\pi\hat\alpha}{2M_W^2\hat s^2}(1+r),\qquad
M_W^2=\frac{\hat c^2M_Z^2}{1-Y}.
$$

Use their one-loop $r$ and $Y$ with $c^2=\hat c^2$ inside the loops and the
P305 masses $m_t=173$, $m_b=4.18$, $m_h=125.25$ GeV. These give
$r=0.005761201$ and $Y=0.012185982$.

Their couplings retain the top quark. The PDG inputs above have the
$\ln(m_t/M_Z)$ terms removed. With $L=\ln(m_t^2/M_Z^2)$ define

$$
a=\frac{4\hat\alpha L}{9\pi},\quad
d=\frac{\hat\alpha}{6\pi}\Big(\frac1S-\frac83\Big)L,\qquad
\hat\alpha_{\rm ND}=\hat\alpha(1-a),\quad S_{\rm ND}=S(1+d).
$$

The second relation is PDG Eq. 10.46 without its QCD term. Expanding to
first order gives $r_{\rm dec}=r-a-d=0.003464545$,
$Y_{\rm dec}=Y-Sd/C=0.011921140$ and

$$
G_\mu=p^2G_{\max}(1+r_{\rm dec}-Y_{\rm dec})=1.1646401\times10^{-5}\ {\rm GeV}^{-2},
\qquad M_W=M_Z\sqrt C\,(1+Y_{\rm dec}/2).
$$

Here $p=0.999982121756$ is the light probability of one strip leg from the
infinite-tower Green function in the
[independent checks](../../../../memory/collab/proposals/v040-independent-checks.md#w3-without-truncating-the-tower).
The verifier calls that function.

Three tests address the transcription and the convention.

* The derivatives with respect to $\ln\mu^2$, in units of
  $\hat\alpha/(4\pi S)$, equal $19/6$ for $r$ and
  $S(19/6+41S/6C)$ for $Y$, as the one-doublet running requires.
* With the published inputs and higher-order fits, the code gives
  $M_W=80.35715$ GeV, $\hat s^2=0.2314482$ and $\hat\alpha^{-1}=128.13386$.
  The paper quotes 80.35712, 0.2314483 and 128.13385.
* Skipping the decoupling conversion changes −0.149% to +0.056%. The
  residual at one loop is therefore smaller than the convention effect.

Adding the published higher-order fits to $r$ and $Y$ gives +0.008%,
$M_W=80.35616$ GeV and $\hat\rho=1.01018$, against 1.01016 ± 0.00009 in
the PDG. This confirms the bookkeeping only. **It is not an independent
test of the muon coupling.** The value 0.23122 is itself derived from a
standard model calculation with measured inputs. The values 173 and 4.18
GeV are P305 matching inputs. Changing $m_t$ to 172.7 gives −0.146%.
The PDG quantity $\Delta\hat r_W=0.06937$ multiplies $\alpha(0)$. Applying
it to $\hat\alpha(M_Z)$ would count the running twice.

A matching calculation for W3 still needs the strip levels in the gauge
self-energies, vertices, boxes and external legs, with a common set of
inputs. The scalar partners of P305 are missing from $r$ and $Y$ as well.

## 2. Widths

For massless quarks the inclusive QCD factor is $1+\alpha_s(M_V)/\pi$.
Apply it to the existing quark channels of 0002, 1.35100 GeV for W and
1.68281 GeV for Z. Use $\alpha_s(M_Z)=0.1177$ and five-flavor one-loop
running to the tree W mass, $\alpha_s=0.119965$. The results are in the
table. They keep tree boson masses, pole-type quark masses and Born
vertices. Hadronic running masses, higher QCD orders and electroweak
vertices including $Zb\bar b$ are absent, so these are not precision widths.
The agreement of $\Gamma_Z$ to 0.13% cannot be interpreted at the level of
the experimental error.

## 3. Which way the leakage moves the W mass

The muon amplitude is multiplied by $p^2$, a relative change of
$-3.5756\times10^{-5}$. Its meaning depends on the inputs.

* With fixed gauge couplings the invisible Z width falls by 0.01794 MeV
  from 501.605 MeV. The measurement is 500.5 ± 1.5 MeV. The tree W mass
  does not change.
* With $\alpha$, $M_Z$ and the **measured** $G_\mu$ fixed,
  $SC=\pi\alpha p^2/(\sqrt2G_\mu M_Z^2)$. Since $p<1$ and $S<1/2$, the
  angle $S$ decreases and the W mass increases,

$$
\delta M_W=+\frac{M_WS(1-p^2)}{2(C-S)}=+0.618\ {\rm MeV}.
$$

An earlier working note recorded this shift with a negative sign. The
direction is now proved in Lean as `leakage_raises_mw`. The magnitude is
below the 7.7 MeV experimental error in both cases. These are two
descriptions of one effect and must not be added. In the second scheme
the factor $p^2$ in the invisible width cancels at leading order.

## 4. The 62 doublets

The P305 potential contains only $x^TDx\to2\sum D_{ij}H_i^\dagger H_j/v^2$
with real symmetric $D$. At the neutral real vacuum the odd component and
both charged components therefore have the same Hessian $G$, including its
eigenvectors. The verifier solves P305 again and extracts the charged and
odd curvatures from the complete potential along four directions. They
agree with $G$ to $10^{-9}$, while the even curvature differs.

For squared masses let
$F(x,y)=(x+y)/2-xy\ln(x/y)/(x-y)$. In the multi-doublet formula of
[Grimus et al.](https://arxiv.org/abs/0711.4022), Eq. 25, each charged–even
pair cancels the odd–even pair with the same overlap. Charged–odd pairs
have orthogonal vectors or equal masses. With light projections $r_i$
satisfying $\sum r_i^2=1$, there remains

$$
\Delta\rho=\frac{3G_{\max}}{8\sqrt2\pi^2}\sum_ir_i^2[D(m_i^2)-D(m_h^2)],\qquad
D(y)=F(M_Z^2,y)-F(M_W^2,y).
$$

The code evaluates every term from the $62\times124$ complex mixing matrix
without assuming the cancellation. The charged and neutral sums are
$\pm1.358\times10^{-6}$ and cancel to $10^{-9}$. The remainder is
$-3.013\times10^{-7}$. Raising the three light charged masses by 1% adds
$+5.29\times10^{-7}$, which exceeds it. A term such as
$(H_i^\dagger H_j)(H_j^\dagger H_i)$ would do this. It is absent from the
P305 potential by assumption, and gauge loops generate it.

Two evaluations need care. The common $y/2$ in $D$ is removed before
subtraction. Writing $u=\tfrac12\ln(x/y)$, the code uses
$F=\sqrt{xy}(\cosh u-u/\sinh u)$, since the usual form loses all digits
between nearly degenerate PeV scalars. Both branches are checked against
60-digit arithmetic.

## 5. The lepton towers

Take Dirac neutrinos and only left-handed doublet mixing. At a finite
level cut, let $H=\sum_{n>0}|h_n|^2\delta_{M_n^2}$ be the heavy measure and
$E_a=p\,\delta_{m_a^2}+H$, $N_b=p\,\delta_{m_{\nu b}^2}+H$. With $\theta=2F$, the
charged current minus the off-diagonal neutral currents gives

$$
\sum_{ab}|U_{ab}|^2\Big[\theta[E_a,N_b]-\tfrac12\theta[E_a,E_a]-\tfrac12\theta[N_b,N_b]\Big]
=-\tfrac12\sum_{ab}|U_{ab}|^2\,\theta[E_a-N_b,E_a-N_b].
$$

The common $H$ drops out before the sum over levels. What remains is
$p^2\sum|U_{ab}|^2\theta(m_a^2,m_{\nu b}^2)$. After subtracting the same
expression at $p=1$, the shift is $-1.194\times10^{-11}$ in $\Delta\rho$.
Direct double sums at 8, 64 and 512 levels reproduce the identity to
$10^{-10}$ with the probability $p$ of each cut.

Dropping the neutral currents gives $1.53\times10^{-4}$. Raising the first
heavy neutral mass by 10% changes the result by $-1.8\times10^{-13}$. The
cancellation requires identical charged and neutral heavy masses and
weights. A shared filter alone is insufficient, and arbitrary Majorana
masses are not covered. This is a zero-momentum quantity. It is neither
$\hat\rho$ at the poles nor all of $\Delta\hat r_W$.

## 6. Quark mixing inferred with the measured muon coupling

A semileptonic amplitude contains one lepton vertex $p$ and the muon
amplitude contains two. Hence $|V_{ui}|_{\rm inferred}=|V_{ui}|/p$ and

$$
\sum_i|V_{ui}|^2_{\rm inferred}=\frac1{p^2}=1.00003576.
$$

The shifts are $+1.74\times10^{-5}$ in $|V_{ud}|$ and $+4.0\times10^{-6}$ in
$|V_{us}|$. Both direct residuals **grow**, from 2.124 to 2.178 and from
3.417 to 3.425 quoted errors. The ratio of leptonic kaon and pion decays
is unaffected. The observed first-row deficit cannot come from this filter.

## 7. Inputs that remain open

| Input | What would be needed |
|---|---|
| Weak scale and strip matching | Loops with strip levels, neutral mixing, vertices, boxes and one input scheme |
| Charged lepton residuals | A common renormalization scale and thresholds. Universal one-loop QED from the electron would shift the muon and tau by −1.86% and −2.84%. The residuals are +0.139% and −0.094% |
| P303 probe charge and tension equality | A microscopic origin for the matched values |
| P304 local coefficient | Independent short-distance matching |
| P305 flavor operators | A radiatively protected origin for the textures |
| P308 initial data and endpoint terms | A thermal history and boundary conditions |

Repeating the relic integral for a chosen reheating temperature, or
rematching its coupling, does not determine any of these.

## Formal results

The Lean module proves the scalar pair cancellation for any splitting
function that vanishes on the diagonal, its detuned form, the finite
measure cancellation, the flavor sum with unit rows and columns, the
$1/p^2$ row sum and the direction of the W mass shift. The loop integrals,
the PDG inputs and the equality of the Hessians are outside these proofs.
