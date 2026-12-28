# P305 · One link at four fixed points, one light Higgs

[Verifier](verify_p305_v3.py) · [Running](running.py) · [Results](results.json) · [Preceding attempt](../0002/derivation.md) · [Limits](../../../P310-low-energy-limits/attempts/0001/derivation.md)

**What was wrong.** Attempt 0002 has three extra Higgs doublets near 200 GeV. Experiment excludes them: $B$ mixing is 29 to 36 times over its allowed shift, and $\epsilon_K$, $R_b$ and $B\to X_s\gamma$ fail too. Its flux scale, $\sqrt B=6$ PeV, also puts the first heavy gluon at 3.8 PeV, and that breaks $\epsilon_K$ by a factor 5.8.

**What fixes it.**
- One link between the four doublets, the same at every fixed point of the orbifold, with strength $c=4.6$ (units $v^2$). The extra doublets move to 1.51, 2.18 and 2.34 TeV.
- A higher flux scale, $\sqrt B=23$ PeV.
- One quartic coupling for the top doublet, $\lambda_t=0.599$, which keeps the potential stable.

Every limit in P310 then holds. The light Higgs couples as in the Standard Model within 0.7 percent. Masses and mixings are those of 0002.

**Inputs compared with 0002: one more continuous number**, $\lambda_t$. The link strength replaces the 1/8 of 0002, and $\sqrt B$ was already chosen by hand. Both now follow from a margin rule. Two assumptions are new: the four points carry equal weight, and the link acts on the clock ground states only.

**Costs.** The link has no origin in the model (section 2). The light Higgs mass is tuned to 1 part in 730 at tree level (section 6). The stability window is 13 percent wide.

The rules and pass conditions were fixed before the deciding runs. Results for this link at 6 PeV and a first estimate of the gluon effect had been seen by then.

## 1. Structure

A section with flux $M$, Wilson lines $(\alpha,\beta)$ and parity $\eta$ obeys, at the fixed point $p=(p_1,p_2)/2$,
$$\psi(p)=\eta\,(-1)^{2\alpha p_1+2\beta p_2+Mp_1p_2}\,\psi(p),$$
so it vanishes there when the sign is $-1$. The selected modes take these values:

| Point | $e$ | $u$ | $d$ | $\nu$ |
|---|---:|---:|---:|---:|
| $(0,0)$ | 2.379 | 0 | 0 | 1.745 |
| $(\tfrac12,0)$ | −2.379 | 0 | 0 | 0 |
| $(0,\tfrac12)$ | 0.0007 | −2.978 | −2.379 | 1.745 |
| $(\tfrac12,\tfrac12)$ | 0.0007 | 0 | −2.379 | 0 |

Let $b_p$ be the row of absolute values at $p$. One sign change of the $u$ and $d$ doublets makes all products positive. The charged and odd masses follow from
$$M^2/v^2=D-cL,\qquad L=\sum_p b_pb_p^T .$$
$D$ holds every other term and is diagonal with spread 0.11. $L$ has eigenvalues 20.66, 12.47, 3.52 and 0.95.

**One light doublet.** Every off-diagonal entry of $M^2$ is negative after the sign change. The Perron–Frobenius theorem then gives a unique lowest state in which all four doublets have a VEV. This needs positive weights only, not equal ones. P305's common shift puts this state at zero. The others lie at
$$m_i=\sqrt{c(\Lambda-\lambda_i)}\;v,$$
up to the spread of $D$, where $\Lambda=20.66$ is the largest eigenvalue.

**Vacuum sharing.** The light state is the top eigenvector of $L$. Its $u$ and $d$ rows give
$$\frac{v_u}{v_d}=\frac{\psi_u}{\psi_d}\left(1-\frac{\psi_d^2}{\Lambda}\right)=0.909,$$
with $\psi_u=2.978$ and $\psi_d=2.379$. The down doublet gains because it is present at two points.

| | $m_1,m_2,m_3$ (GeV) | $v_e,v_u,v_d,v_\nu$ (GeV) |
|---|---|---|
| Link alone | 1506, 2178, 2336 | 49.2, 143.6, 158.1, 110.3 |
| All 62 modes | 1506, 2178, 2336 | 49.2, 143.5, 158.1, 110.4 |

The top coupling is $y_t^{\rm SM}v/v_u=1.43$ at 1.51 TeV.

## 2. What is assumed about the link

**Equal weights are a choice.** Half-period shifts do map the four fixed points into each other, and they are symmetries of the empty orbifold. They are not symmetries of the model.

| Shift by half a period | Bundles left unchanged |
|---|---|
| along $x$ | $e$, $d$ |
| along $y$ | $e$, $\nu$ |
| along both | $e$ |

The up bundle has odd flux and changes under all three. It is the only bundle with flux 11 and is non-zero at one point only, so no other symmetry can move that point either. Loops will in general make the weights unequal.

How much this matters, with $c$ and $\lambda_t$ from the same rules:

| Changed weight | Stability window, one loop | Result |
|---|---:|---|
| none | 13.2% | passes |
| $(\tfrac12,0)$ halved | 11.2% | passes |
| $(\tfrac12,\tfrac12)$ halved | 15.2% | passes |
| $(0,0)$ halved | 5.8% | window below 10% |
| $(\tfrac12,0)$ doubled | 7.1% | window below 10% |
| $(\tfrac12,\tfrac12)$ doubled | 6.9% | window below 10%, and couplings strong below $\sqrt B$ |
| $(0,0)$ doubled | none | no stable window |

All seven meet the flavor limits at their own strength.

**The projection.** A strictly local term would act on all modes. It bends the selected axes by $1.2\times10^{-6}$, above the target of $3\times10^{-7}$, and moves the muon ratio to $-1.43\times10^{-3}$ against $1.4\times10^{-3}$. The link used here acts on the ground states of each sector's clock.

**No origin.** The four Yukawa terms and the Majorana mass leave five phase symmetries. Three of them act on the relative phases of the doublets. The quartics and clocks respect them too. So no order of perturbation theory generates $H_r^\dagger H_s$, and neither does a VEV of the neutral sterile field. The color anomaly breaks one of the three by about $10^{-14}$ of what is needed.
The link needs $\sqrt c\,v=526$ GeV. The sterile scale squared would give $c=3585$, or 23 with a loop factor. $B$ would give $9\times10^9$. A new field or a new breaking term is needed.

**Flux charges need extra heavy fields.** This attempt keeps the quark fluxes of P283: $Q$ (5), $u^c$ (6), $d^c$ (7). As they stand they are anomalous in six dimensions.
- The cubic color anomaly times flux is $2\cdot5-6-7=-3$, and times hypercharge it is $2/3$. A two-form field cannot cancel either one.
- Three heavy mirror quarks can. They have the opposite six-dimensional chirality, the same color and weak charges, and no zero modes. An example is $Q'$ (0, twisted), $u'^c$ (1), $d'^c$ (2): the sum becomes $2(5-0)-(6-1)-(7-2)=0$, and the hypercharge term cancels field by field.
- The mixed anomaly of two gluons with the flux field is $2\cdot5+6+7=23$ per generation. It needs a Green–Schwarz field.

None of these fields is in the model yet. The lepton, weak and gravitational anomalies of the full set have not been worked out. P305/0001 and 0002 have the same gap.

## 3. The two scales

**Flux scale.** Quarks live on the torus, so color does too. The gluon levels have $m^2=(\pi/6)B(Tk^2+l^2/T)$, and the three generations have different profiles. P310 computes the resulting meson mixing. At its worst case $\epsilon_K$ needs $\sqrt B\ge18.3$ PeV. The rule takes 1.25 times this, rounded up: **23 PeV**. The first gluon level is then at 14.6 PeV.

$\sqrt B$ enters P305 through the clocks, the hop and the doublet levels, which all scale with it. Neutrino masses, the sterile scale and the light spectrum do not depend on it. P306 does not use it. Raising it has four effects, and none breaks a condition:
- The first excited doublets move from 0.56 to 2.15 PeV, so the potential must be stable over a longer range. The window shrinks from 24 to 13 percent.
- The selected axes are straighter: the largest distortion is $3\times10^{-9}$, against $1.4\times10^{-7}$ in 0002.
- The mass detuning that spoiled the threshold example of 0002 now moves the axes by $3.8\times10^{-8}$, below the target. That warning applies at 6 PeV only.
- The hierarchy problem of the excited doublets grows with $B$ (section 6).

**Link strength.** The rule is $c=1.25\max(c_a,c_b)$, rounded up to two digits. $c_a=3.63$ meets every P310 limit at its worst case, with $B_s$ mixing deciding. $c_b$ is the smallest strength with a stable window. The window is open at $c_a$, so $c=4.6$.

| Worst case over limit | 0002 at 6 PeV | 0003 |
|---|---:|---:|
| $B_s$ mixing | 43 | 0.83 |
| $B_d$ mixing | 34 | 0.66 |
| $\epsilon_K$, gluons and neutral scalars | 9.3 | 0.64 |
| $\epsilon_K$, charged scalars | 13.8 | 0.26 |
| $R_b$ | 5.6 | 0.19 |
| $B\to X_s\gamma$ | 2.7 | 0.14 |

The two $\epsilon_K$ shifts have the same sign. Added at their worst cases they reach 0.90 of the limit.

## 4. Stability

The declared quartics turn negative at 3.7 TeV. The repair is $\lambda_t(H_u^\dagger H_u)^2$, given at 1.51 TeV.

**Equations.** The one-loop set has all one-loop terms and two-loop gauge and top terms. The two-loop set adds every two-loop quartic term with quartics, $y_t$ and $g_s$.
- For two doublets they reproduce [published equations](https://arxiv.org/abs/1503.08216) to $3\times10^{-15}$.
- A separate code for the same general formula agrees to $3\times10^{-13}$.
- An adaptive integrator with separately written equations gives the same four window edges within the tested $\pm0.002$.

| Range | One loop | Two loops |
|---|---|---|
| To the first excited doublet, 2.15 PeV | 0.560 – 0.639 (13%) | 0.529 – 0.639 (19%) |
| To $\sqrt B$, 23 PeV | 0.623 – 0.639 (2.6%) | 0.597 – 0.639 (6.8%) |

The value used is the middle of the overlap to 2.15 PeV, **0.599**. The largest quartic is 1.3. The top coupling stays below 1.75 up to 23 PeV, against a bound of $4\pi/3$.

- **Beyond 2.15 PeV** the potential loses stability at 7.7 PeV with one-loop equations. With two-loop equations it stays stable to 23 PeV. The excited doublets and gluon levels that enter there are not in the equations.
- **Input errors.** 0.599 stays inside both windows for $m_t\pm1.2$ GeV and $\alpha_s\pm0.0018$, and with an estimate of the omitted electroweak terms.
- **Matching scale.** If the three heavy doublets are matched at the heaviest mass instead of the lightest, the window ends at 0.590 and 0.599 lies just outside. A proper threshold calculation is needed to fix $\lambda_t$ to better than about 10 percent.

The potential is a sum of squares with positive coefficients, so the argument of 0001 gives a global minimum.

## 5. The light Higgs and direct searches

| | 0003 | [ATLAS](https://arxiv.org/abs/2608.07332) | [CMS](https://arxiv.org/abs/2207.00043) |
|---|---:|---:|---:|
| $\kappa_W$ | 1.0000 | 1.00 ± 0.04 | 1.00 ± 0.06 |
| $\kappa_t$ | 0.996 | 0.93 +0.06 −0.05 | 1.01 ± 0.10 |
| $\kappa_b$ | 1.001 | 0.91 +0.10 −0.09 | 0.90 +0.10 −0.12 |
| $\kappa_\tau$ | 1.007 | 0.94 ± 0.06 | 0.91 ± 0.07 |

All lie inside both 95 percent ranges. The largest deviation is 1.4 standard deviations. No other state lies below 1.5 TeV.

At 1.51 TeV the predicted rates are 0.013 of the limit for [$tbH^+$](https://arxiv.org/abs/2102.10076), 0.007 for [$H^+\to\tau\nu$](https://arxiv.org/abs/2412.17584) and 0.022 for [$H/A\to\tau\tau$](https://arxiv.org/abs/2002.12223). The heavier two are below $10^{-4}$ where a search exists. The [$t\bar t$ search](https://arxiv.org/abs/2404.18986) ends at 1.4 TeV and does not reach these states. Limits and cross sections were read from figures, not from tables.

## 6. Tuning

| Source, relative to $m_h^2/2$ | Ratio |
|---|---:|
| Link against common shift, tree level | 729 |
| Heavy doublets in the loop, at 1.51 TeV | 7.7 |
| The same, run up to 2.15 PeV | 57 |
| The 58 excited doublets | $1.4\times10^{10}$ |

The last row is P305's own hierarchy problem. It was $10^9$ in 0002 and grows with $B$. The link neither causes nor solves it.

## 7. Comparison with other links

All at 23 PeV with the same rules.

| Link | Inputs beyond 0002 | $m_1$ (TeV) | Tightest item | Result |
|---|---|---:|---|---|
| Four points, equal (used) | $\lambda_t$ | 1.51 | window 13% | passes |
| Two points, $(0,0)$ and $(0,\tfrac12)$, ratio 1 | $\lambda_t$, ratio | 1.32 | $t\bar t$ search at 0.71, window 14% | passes |
| One common source | $\lambda_t$ | above 4.4 | $y_t=1.9$ at the heavy mass | no stable window |

The opposite sign of the four-point link also leaves one light doublet, but at the same strength it breaks a flavor limit by a factor 2.

## 8. Unchanged results and gaps

Quark masses agree with 0002 to $10^{-12}$, the CKM moduli to $7\times10^{-7}$, the lepton masses to $2\times10^{-6}$ and the neutrino masses to $5\times10^{-9}$. The lepton ratios are off the pole values by $-1.39\times10^{-3}$ and $+0.94\times10^{-3}$, as in 0002.

**Not covered.** Two-loop quartic terms with electroweak, bottom or tau couplings. Threshold corrections at the heavy masses. Common-scale running of the quark masses, inherited from 0002. Kinetic terms for the gluon at the fixed points. Heavy partners of the weak bosons and photon on the torus. Limits absent from P310. Lean covers none of this attempt.
