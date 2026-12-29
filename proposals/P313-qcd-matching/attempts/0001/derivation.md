# P313 · Below its heavy levels, is the model's strong and electromagnetic sector QCD and QED?

[Verifier](verify_p313.py) · [Results](results.json) · Code: [gauge levels](towers.py), [electroweak matching](electroweak.py), [running](running.py) · [Lean](../../../../formal/Emergence/QcdMatching.lean)

**Result.** At tree level, yes, for the sectors listed below. At fixed $\alpha_s$, $\alpha$, $G_\mu$, $M_Z$ and quark masses, what is left over beyond QCD, QED and the standard weak interaction would move the average nucleon mass by less than 0.64 keV and the neutron–proton difference by less than 0.84 keV, on all 1,174 walls of [P312](../../../P312-dynamical-gravity-wall/attempts/0001/derivation.md). These figures use assumed ceilings for the nucleon matrix elements. They are a stress test, not a strict bound.

So published lattice QCD+QED results can be used at the model's own inputs. This derives neither color nor its coupling, and it does not close the nucleon targets of [P307](../../../P307-v050-unified-b1-bound-state/proposal.yaml).

## 1. What is assumed

- One massless gluon and one massless photon, and one set of quarks: [P309](../../../P309-declared-color-input/attempts/0001/derivation.md)'s color, [P305/0003](../../../P305-v040-higgs-axis-selection/attempts/0003/derivation.md)'s masses and torus, P312's wall.
- Quarks and leptons share one profile on the wall, as in P312.
- No independent gauge kinetic terms or contact terms at the faces. Unknown operators from the cutoff are not bounded.
- No proposal joins P305's torus to P312's wall. Both sets of levels are added, and levels excited in both spaces are included as a test.

**Imported numbers.** $\alpha_s(M_Z)=0.1180\pm0.0009$ and the angle $\bar\theta$ (P309). $m_d-m_u=2.572$ MeV is a lattice value, taken from [1806.09006](https://arxiv.org/abs/1806.09006) through P299. The other light mass ratios are P289's. No parameter is added.

## 2. Exchange of the heavy levels

The gauge action is $-\frac1{4g_5^2}\int Z\,[F_{\mu\nu}^2+2a^2F_{\mu5}^2]$ with metric $a^2\eta+dy^2$. A massless mode without flux through the faces is constant, so $g_4^{-2}=g_5^{-2}N$ with $N=\int Z\,dy$. Take currents with densities $\rho_i$ and $\int\rho_i=1$. With the massless mode removed, the static field obeys $-(Za^2\varphi_i')'=g_5^2(\rho_i-Z/N)$, and
$$C_{ij}=\sum_n\frac{g_{ni}g_{nj}}{m_n^2}=g_4^2N\int\frac{(G_i-G_Z)(G_j-G_Z)}{Za^2}\,dy,\qquad G_i'=\rho_i,\quad G_Z'=\frac ZN,\qquad \mathcal L=-\tfrac12\sum_{ij}C_{ij}J_i\!\cdot\!J_j .$$

**Benchmarks.** On a flat interval the integral equals the level sum exactly, $L^2/3$ for currents on one face and $-L^2/6$ on opposite faces. On pure AdS it agrees with the sum over Bessel levels to $6\times10^{-9}$ or better.

**Weak fields on the wall.** $W^3$ and $B$ are matched together, before symmetry breaking. Let $F=G_Z-G_\rho$ for matter and $F_h=G_Z$ for a Higgs on the inner face, and write $\langle XY\rangle$ for $N\int XY/(Za^2)$. With $t=T_3-s^2Q$, flux conservation gives
$$C^{0}_{ij}=\frac{4tt'}{v^2}+g_2^2\big[T_3T_3'\langle FF\rangle-(T_3t'+tT_3')\langle FF_h\rangle+tt'\langle F_hF_h\rangle\big]+g_Y^2\big[YY'\langle FF\rangle+(Yt'+tY')\langle FF_h\rangle+tt'\langle F_hF_h\rangle\big]$$
once the photon pole is removed. Charged exchange between quarks is $4/v^2+g_2^2X$ with $X=\langle FF\rangle-2\langle FF_h\rangle+\langle F_hF_h\rangle$.

**The strip of P306** weakens both lepton vertices of muon decay and no quark vertex. Muon decay therefore measures $A=4\sqrt2\,G_\mu=r\,(4/v^2+g_2^2X)$ with $r=0.99996424$. At fixed $A$ the quark coefficient exceeds the standard one by $A\epsilon=2.36\times10^{-9}$ GeV$^{-2}$, $\epsilon=1-r$. The weak angle moves by
$$\delta s^2=\frac{s^2c^2}{c^2-s^2}\big(M_W^2X-M_Z^2\langle F_hF_h\rangle-\epsilon\big).$$
Only the difference from the standard theory at the same $\alpha$, $G_\mu$ and $M_Z$ counts. These inputs give $v=246.22$ GeV and a tree value $s^2=0.23357$. P305 keeps its own vacuum of 245.36 GeV. Inverting the full mass matrix of the light fields with five random levels and $r\ne1$ confirms both remainders: the difference falls 100-fold for each 100-fold rise of $m^2$, to $2\times10^{-8}$ of the largest coefficient at $m^2/v^2\sim10^8$.

**The torus.** Here quarks, leptons and Higgs do not share a profile, so nothing cancels. Between lowest modes of flux $M$ a gauge level is a magnetic translation times $e^{-\pi z/2M}$, $z=Tk^2+l^2/T$. Its norm as a matrix in flavor is therefore at most $\sqrt2\,e^{-\pi z/2M}$ for an even level. This also covers flavor rotations, the conjugated right-handed profiles and products such as $(\bar d\,\Gamma s)(\bar s\,\Gamma d)$. P310's overlaps obey the bound and reach it. The largest flux in the model is 12. We put this bound in place of every overlap, for quarks, leptons and Higgs, and add all terms of the formula above without signs, the shifts of $G_\mu$ and $M_Z$ included.

**Scalars.** The product of two lowest modes is a lowest mode of the summed flux, so excited doublet levels do not couple to two zero modes. For the lowest ones all neutral and charged states of P305/0003 are summed over $u,d,s$, the charged ones with P310's vertices. The standard Higgs exchange is subtracted from the light state. Charged scalars change muon decay by a relative $3\times10^{-10}$, which is added to $\epsilon$.

**Gravity.** A massive level couples as $T_{\mu\nu}T^{\mu\nu}-T^2/3$. The sum over all levels follows from the same integral with weights $a^2$ and $a^4$, with the massless graviton removed. The radion couples to $T=\frac{\beta_s}{2g_s}G^2+\sum(1+\gamma_m)m_q\bar qq$ plus the QED term. Higher scalar levels of the wall are heavier and are not summed. They would need $10^6$ times the radion's effect to matter.

## 3. Size

The shift of a nucleon is $\frac12\sum|C_{ij}|\,R\,B_{ij}$ over ordered pairs, for $\langle N|O|N\rangle/2M_N$ in GeV³ at 2 GeV.

| Quantity | Value | Origin |
|---|---:|---|
| Running to 2 GeV, $R$ | 10 | above the leading-order factor 4.4 to 5.7 for the strongest color structure ([hep-ph/0005183](https://arxiv.org/abs/hep-ph/0005183)) |
| Universal color operator, average mass | 5 | above 10 times a factorized estimate of 0.38 ([1411.7863](https://arxiv.org/abs/1411.7863)) |
| Universal color operator, $n-p$ | 0.5 | isospin allows only terms in $m_d-m_u$ or $\alpha$; 10 percent of the line above |
| Other pairs, equal / opposite chirality | 0.25 / 0.5 | at least 5 times published estimates; doubled for $n-p$ |
| Scalars; gravity | 100 | GeV³ per unit coefficient; GeV⁵ for $T_{\mu\nu}T^{\mu\nu}$ or $T^2$ |

At leading order $R$ is 5.0 to 6.5 for the first wall levels, 7.6 at the first torus level and 8.6 at $10^8$ GeV.

| Source, largest over 1,174 walls | Average mass (keV) | $n-p$ (keV) |
|---|---:|---:|
| Color levels on the wall, first at 32 to 872 TeV | 0.244 | 0.024 |
| Electroweak levels on the wall, and the strip | 0.167 | 0.333 |
| Levels excited on wall and torus, bound without cancellation | 0.237 | 0.474 |
| Light Higgs beyond the standard one, and heavy scalars | $4.2\times10^{-4}$ | $4.2\times10^{-4}$ |
| All gauge levels on the torus, first at 10.8 PeV | $3.7\times10^{-6}$ | $7.3\times10^{-6}$ |
| Radion | $1.1\times10^{-7}$ | $1.1\times10^{-7}$ |
| Massive gravitons | below $10^{-10}$ | below $10^{-10}$ |
| **Total, largest wall** | **0.63** | **0.83** |
| Limit fixed beforehand | 10 | 1 |

For doubly excited levels, matter sums use completeness on the wall. Higgs sums use the exchange from face to face at momentum equal to the first torus mass, from a Riccati equation. This line is a sensitivity, since no proposal joins the two spaces.

**Margins and controls.**
- All ceilings together could rise by a factor 1.20 before the first wall fails on $n-p$, and by 15.8 on the average.
- The universal color ceiling for $n-p$ could rise from 0.5 to 4.2 GeV³. Under the registered rule the limit was 5.7 GeV³ for each pair.
- **Without the isospin suppression of the color operator, 5 of the 1,174 walls fail** (largest 1.26 keV).
- Lowering all wall levels together, those excited on the torus included, makes $n-p$ fail once the first level reaches 12 to 60 TeV, depending on the wall. **The closest wall is only a factor 1.14 away.**
- The largest electroweak coefficients are 7 to $9\times10^{-9}$ GeV$^{-2}$, for left-handed pairs.

**This is the fifth evaluation. The first three failed.**

| Evaluation, 2026-12-29 | Average below 10 keV | $n-p$ below 1 keV | Largest $n-p$ (keV) |
|---|---:|---:|---:|
| 1. Registered rule, color alone: 100 GeV³ for each of 36 pairs, no running factor, $\alpha_s=0.080$ | **1,029** | **463** | 21.8 |
| 2. The same with the running $\alpha_s$ | **1,079** | **546** | 17.6 |
| 3. Rule above, electroweak part from an upper estimate | 1,174 | **1,157** | 1.43 |
| 4. Rule above, electroweak coefficients computed; strip missing | 1,174 | 1,174 | 0.33 |
| 5. All terms of section 2 | 1,174 | 1,174 | 0.83 |

**The size rule was changed after the first miss.** The registered 100 GeV³ was a placeholder. It counted one color operator 36 times on purpose, to allow for no cancellation, ignored isospin and left out the running. The replacement combines the 36 allowances into one, which is a weaker stress test. It was set by a reviewer who had not seen how far the first evaluation missed, and accepted by the campaign's lead before use. It was clear by then that the color part would pass. The limits of 10 and 1 keV never changed.
After 17 walls failed in line 3, the electroweak coefficients were computed at fixed inputs in place of the estimate. Line 4 is what the final review saw. It lacked the strip, used inputs that belong to another $G_\mu$, and understated the torus and mixed levels. $R$ and the ceilings are the same in lines 3 to 5. The verifier recomputes lines 1, 2 and 5. For lines 3 and 4 it recomputes the wall terms and lists the totals recorded at the time.

**Not bounded: loops and the cutoff.** They are listed with naive sizes only.
- Heavy levels shift $\alpha_s$, $\alpha$ and the quark masses, which are fixed inputs here.
- Quark dipoles are of order $g^3m_q/16\pi^2m_1^2$, the three-gluon operator $g_s^3/16\pi^2m_1^2$.
- Finite matching at the levels and at heavy quark thresholds changes section 2 by a relative $g^2/16\pi^2$, about half a percent for color. Mixing adds a logarithm, covered only through $R$.
- Unknown cutoff operators: gauge kinetic and four-quark terms at the faces, and the cutoff of P305's charged vectors.

## 4. The coupling at low energy

Four-loop running with three-loop matching at $m_b=4.18$ and $m_c=1.273$ GeV gives

| | Value | Input error | Three to four loops | Matching scales |
|---|---:|---:|---:|---:|
| $\alpha_s(2\ {\rm GeV})$, four flavors | 0.3015 | +0.0066 −0.0064 | +0.0014 | 0.0001 |
| $\alpha_s(2\ {\rm GeV})$, three flavors | 0.2945 | +0.0062 −0.0060 | +0.0011 | 0.0001 |
| $\Lambda^{(3)}_{\overline{\rm MS}}$ (MeV) | 333.9 | +13.5 −13.2 | −2.8 | 0.3 |

CRunDec at the same orders, masses and scales gives the same couplings to $10^{-5}$ and $\Lambda^{(3)}=333.914$ MeV read at $10^6$ GeV. Its formula for $\Lambda$ is truncated. Read at 1.27 GeV it gives 325 to 331 MeV.

## 5. The strong CP angle at tree level

P309 left $\arg\det(M_uM_d)$ open. In P305/0003 the only quark phase sits in one matrix $W$ that multiplies every down tensor on the left. Up tensors, down tensors without $W$, and vacuum values are real, and $\det W=1$. The product of determinants is therefore real for every real vacuum, and the angle is 0 or $\pi$.

**In P305/0003's vacuum it is $\pi$:** $\det M_u=+0.469$ and $\det M_d=-0.00180$ GeV³. The value belongs to that vacuum. It stays $\pi$ in all of 400 random real distortions of 10 percent, in 96.5 percent at 50 percent, and turns into 0 when the up vacuum values are reversed. Turning them by a phase of 0.1 moves the angle by 0.3, as it should.

P309 imports the measured limit on the physical angle $\bar\theta=\theta_{\rm QCD}+\arg\det(M_uM_d)$. In this basis that limit requires $\theta_{\rm QCD}$ close to $\pi$. This is inferred, not derived. Exact CP allows the value but does not select it. Loops are not computed, and $W$ sits in dimension-four couplings, so nothing here protects the angle. **This does not explain why the angle is small.**

## 6. Published lattice numbers at the model's inputs

These are reported and do not count as a test. The mass difference, the scalar charge and the electromagnetic part are all imported.

| Neutron minus proton (MeV) | Value | Inside P307's 1.0 to 1.6 |
|---|---:|---|
| Scalar charge 1.085(114), [FLAG 2024](https://arxiv.org/abs/2411.04268), 2+1+1 flavors | 1.79 ± 0.34 | **no** |
| Scalar charge 1.083(69), 2+1 flavors | 1.79 ± 0.25 | **no** |
| The first at FLAG's own quark masses, their error left out | 1.78 ± 0.33 | **no** |
| [BMW 2014](https://arxiv.org/abs/1406.4088), total | 1.51 ± 0.28 | yes |
| Experiment | 1.293 | |

The first three add BMW's electromagnetic part, $-1.00\pm0.16$ MeV. The conversion between the two separations of strong and electromagnetic parts is not done. FLAG's own masses give the same excess, so it is not caused by the difference between the two sets of masses.

**Average nucleon mass.** [BMW 2008](https://arxiv.org/abs/0906.3599) finds 936(25)(22) MeV with the scale from the $\Xi$ mass. Divided by FLAG's $\Lambda^{(3)}=338(10)$ MeV this is 2.77. At section 4's $\Lambda^{(3)}$ it gives 925 ± 57 MeV, against 938.9 measured. The ratio is taken at physical quark masses and was not moved to the model's.

## 7. Older strong couplings

| Proposal | Quantity | Status |
|---|---|---|
| P279 | dual coupling 2.25, and $\alpha_s=0.36$ in its charmonium potential | Not used. Chosen for a string tension and a potential, not matched to section 4 |
| P286 | dual coupling 2.25 and $\alpha_s=0.36$ in attempt 0002 | Replaced in attempt 0003, which uses P309's running and a pure-gauge lattice calculation |
| P307 | $\alpha_s=0.3103$, taken from P286's dual coupling | Not used, not matched |
| P282 | hadron slab with a 413 MeV scale | Not part of this theory. Adding it to QCD would count hadrons twice |

## 8. Open

Loop matching. Independent values for the leading matrix elements. A space that joins the torus and the wall. The electroweak partners on the torus. The nucleon targets of P307. The strong CP angle beyond tree level. Why three colors, and the value of $\alpha_s$.
