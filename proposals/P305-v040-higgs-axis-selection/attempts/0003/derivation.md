# P305 · One link at four fixed points, one light Higgs

[Verifier](verify_p305_v3.py) · [Running](running.py) · [Vector doublets](vector.py) · [Results](results.json) · [Preceding attempt](../0002/derivation.md) · [Limits](../../../P310-low-energy-limits/attempts/0001/derivation.md)

**What was wrong.** Attempt 0002 has three extra Higgs doublets near 200 GeV. Experiment excludes them: $B$ mixing is 29 to 36 times over its allowed shift, and $\epsilon_K$, $R_b$ and $B\to X_s\gamma$ fail too. Its flux scale, $\sqrt B=6$ PeV, also puts the first heavy gluon at 3.8 PeV. That adds three times the measured kaon mass difference and puts $D$ mixing at 1.1 times its limit.

**What fixes it.**
- One link between the four doublets, the same at every fixed point of the orbifold, with strength $c=4.6$ (units $v^2$). The extra doublets move to 1.51, 2.18 and 2.34 TeV.
- A higher flux scale, $\sqrt B=17$ PeV.
- One quartic coupling for the top doublet, $\lambda_t=0.593$, which keeps the potential stable. This value holds for matching at the lightest heavy doublet (section 4).

- Higgs doublets that are components of charged six-dimensional vectors. The scalar doublets of every earlier attempt could not have the Yukawa couplings they were given. The next section explains this.

Every limit in P310 then holds. The light Higgs couples as in the Standard Model within 0.7 percent. Masses and mixings are those of 0002.

**Inputs compared with 0002: one more continuous number**, $\lambda_t$. The link strength replaces the 1/8 of 0002, and $\sqrt B$ was already chosen by hand. Both now follow from a margin rule. Two assumptions about the link are new: the four points carry equal weight, and it acts on the clock ground states only. The vector doublets add assumptions but no continuous number.

**Costs.** The link has no origin in the model (section 2). Neither do the charged vectors, and with them the model holds only below a cutoff. The light Higgs mass is tuned to 1 part in 730 at tree level (section 6). The stability window is 15 percent wide.

The rules and pass conditions were fixed before the deciding runs. Results for this link at 6 PeV and a first estimate of the gluon effect had been seen by then. A first version used the wrong overlap for the right-handed quarks and gave 23 PeV. The corrected overlap gives 17 PeV with the same rule, and everything below was recomputed.

## The doublets are vector components

**The defect.** P283, P297, P305/0001 and P305/0002 use the bulk coupling $\int\psi_Q\psi_{u^c}\psi_H^*$ with a six-dimensional scalar $H$. $Q,u^c,d^c,L,e^c$ have left-handed zero modes at positive flux only if all share one six-dimensional chirality. Two spinors of equal chirality have no Lorentz-invariant scalar bilinear. So that coupling is forbidden.

**The repair.** Each doublet is an internal component of a charged vector $W_M$ with the same flux. The coupling
$$\psi_Q^TC\,\Gamma^M\psi_{u^c}W_M^*$$
is invariant. Between two left-handed zero modes it keeps one component only, the one whose internal spin is aligned with the flux. The overlap integral is the old one, so every Yukawa tensor stays.

| Coupling of two zero modes | Allowed by 6D Lorentz symmetry | Size |
|---|---|---:|
| scalar $H$ (failing control) | no | 0 |
| aligned component | yes | 1 |
| anti-aligned component | yes | 0 |
| four-vector components $W_\mu$ | yes | 0 |

**Spectrum.** Take a bulk mass $m_W$ and magnetic moment 2, with $b=BM/12$ for flux $M$. For constant flux the field equation gives $m_W^2\,D^MW_M=0$. The levels are

| Component | $m^2$ | Lowest, with $m_W^2=b$ |
|---|---|---:|
| aligned | $m_W^2+(2n-1)b$ | 0, the light doublets |
| four-vector | $m_W^2+(2n+1)b$ | $2b$: 17.0, 23.0 and 24.0 PeV for flux 6, 11 and 12 |
| anti-aligned | $m_W^2+(2n+3)b$ | $4b$ |

These are P305's old levels and gaps, plus heavy partners. A lattice version of the raw action, with $W_0$ eliminated numerically and no use of the constraint, gives the same levels within $10^{-4}b$ for all four doublets. Every kinetic eigenvalue is positive, so there is no ghost, and no level is tachyonic. One sign convention, fixed by the field, serves both the coupling and the lattice: on the coarsest lattice the light level is at least 99.95 percent the component that couples, and the share grows as the spacing shrinks. With the sign of the moment reversed the other component is lowest and no level is massless. The partners lie far above the heavy doublets of this attempt.

**Orbifold parity.** Under the half turn an internal component changes sign relative to $W_\mu$. The fermion bundles fix which one has P305's parity: it is the internal one. $W_\mu$ has the opposite parity. The lattice gives 7, 5, 6 and 3 light modes for $e,u,d,\nu$, and the same densities at the four fixed points as before to $3\times10^{-7}$. The other choice of sign gives 5, 6, 6 and 3. The clocks and hops are built from magnetic translations, which commute with $D_M$, so they keep $D^MW_M=0$.

**The sterile field.** $N$ has flux 0, the same chirality as $L$ and even parity. It keeps one flat left-handed mode per copy, and $LN$ couples to $W_\nu$ in the same way. Its Majorana mass is again a bilinear of equal chirality, so it cannot be a bulk term. It must sit at fixed points. There it carries internal spin 1, so it needs the same breaking of internal rotations as the spin-2 links in section 2. The mode is flat, so the fitted matrix does not change.

**Low energy.**
- At tree level the partners do nothing between zero modes: the table above gives 0. They do not mix with the $W$ and $Z$ either, because the light level satisfies $D^MW_M=0$ and the gauge bosons are flat.
- One zero mode couples to $W_\mu$ together with an excited fermion, so loops exist. An estimate $y^4/(16\pi^2m^2)$ with the largest top coupling, 1.72, and no flavor suppression gives at most 0.81 of a P310 limit (CP violation in $D$ mixing) with P310's uncertainties, and 0.16 for $\epsilon_K$. With the overlap of the four quark profiles these become 0.41 and 0.07. This is an estimate of size. The full loop sum depends on the cutoff.

**What is assumed.**
- Four massive charged vectors, in place of four scalars. Such a theory is valid only up to a cutoff, which must lie above the levels used here. We have not computed it.
- Fixed points that break internal rotations, for the spin-2 links and the Majorana mass.
- Magnetic moment 2. With moment 1 a light doublet needs $m_W=0$, and at $m_W^2=b$ the level gaps come out wrong. A gauge theory would give moment 2 and the masses together. Its origin is open. An attempt with one $U(8)$ gauge field missed the fermion masses.
- The mass condition $m_W^2=b$ for each doublet. It replaces the condition $m^2=-b$ of the scalars, so the number of inputs is the same, and so is the tuning.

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
| none | 15.3% | passes |
| $(\tfrac12,0)$ halved | 13.4% | passes |
| $(\tfrac12,\tfrac12)$ halved | 17.5% | passes |
| $(0,0)$ halved | 8.3% | window below 10% |
| $(\tfrac12,0)$ doubled | 9.2% | window below 10% |
| $(\tfrac12,\tfrac12)$ doubled | 9.1% | window below 10% |
| $(0,0)$ doubled | none | no stable window |

| pairs joining $e,d$ to $u,\nu$: a quarter | 15.1% | direct search limit exceeded, 1.04 |
| the same: halved | 14.7% | passes |
| the same: doubled | 15.7% | passes |

All ten meet the flavor limits at their own strength.

**Two kinds of pairs.** $H_u$ and $H_\nu$ enter as conjugates, so their internal spin is opposite to that of $H_e$ and $H_d$. The products $H_e^\dagger H_u$, $H_e^\dagger H_\nu$, $H_d^\dagger H_u$ and $H_d^\dagger H_\nu$ carry internal spin 2. No such mass term is allowed in the bulk. At a fixed point the half turn allows them, because a rotation by $\pi$ acts trivially on spin 2. But continuous rotations of the tangent plane still commute with the half turn and [forbid them on a rotationally symmetric fixed point](https://arxiv.org/abs/hep-ph/0407348). So the fixed points must also break this rotation symmetry, for example through a tensor that picks a direction. That is an additional assumption, with no origin in the model. A link that joins all four doublets then has to sit at the fixed points, as assumed here. Its strength for these four pairs need not equal that of $e$–$d$ and $u$–$\nu$. Equal strength is a further assumption, tested in the last rows of the table. Without these four pairs the light doublet has no $e$ or $d$ part, and the charged leptons and down quarks stay massless.

**The projection.** A strictly local term would act on all modes. It bends the selected axes by $2.2\times10^{-6}$, above the target of $3\times10^{-7}$, and moves the muon ratio to $-1.46\times10^{-3}$ against $1.4\times10^{-3}$. The link used here acts on the ground states of each sector's clock.

**No origin.** The four Yukawa terms and the Majorana mass leave five phase symmetries. Three of them act on the relative phases of the doublets. The quartics and clocks respect them too. So no order of perturbation theory generates $H_r^\dagger H_s$, and neither does a VEV of the neutral sterile field. The color anomaly breaks one of the three by about $10^{-14}$ of what is needed.
The link needs $\sqrt c\,v=526$ GeV. The sterile scale squared would give $c=3585$, or 23 with a loop factor. $B$ would give $5\times10^9$. A new field or a new breaking term is needed.

**The link also breaks the flux symmetry.** The Yukawa term $Qu^c$ needs a doublet of flux charge $-(5+6)=-11$ and hypercharge $+\tfrac12$. The term $Qd^c$ needs flux charge $-12$ and hypercharge $-\tfrac12$. Written with equal hypercharge, as the link requires, the doublets $e,u,d,\nu$ have bundle fluxes 12, 11, 12, 6 but flux charges $+12,-11,+12,-6$. The sterile field is taken neutral. So $H_r^\dagger H_s$ carries

| Pair | $e$–$d$ | $u$–$\nu$ | $e$–$\nu$, $d$–$\nu$ | $u$–$e$, $u$–$d$ |
|---|---:|---:|---:|---:|
| Flux charge | 0 | 5 | 18 | 23 |

Five of the six pairs need a charged field to be allowed. A Green–Schwarz axion could supply the phase. That is not worked out. The pair $e$–$d$ is allowed by flux but still forbidden by the phase symmetries above.

**What keeps $H_e^\dagger H_d$ small is an assumption.** This product is neutral under every gauge symmetry and has internal spin 0. In the bulk it is excluded, because the two bundles differ by a sign around the $y$ cycle. At the points $(0,\tfrac12)$ and $(\tfrac12,\tfrac12)$ it is allowed, with a natural size of order $B$. Only the approximate phase symmetries keep it at the size of the link. We assume them. Nothing in the model derives them.

**Proton decay.** The couplings and the link conserve baryon number. New physics at $\sqrt B$ need not. The exact flux symmetry forbids all 38 operators of dimension 6 and 7 with three quarks and one lepton, $N$ included. The link breaks that symmetry in steps of 5, 18 and 23.

| Operators | Flux charge | Link insertions needed |
|---|---|---:|
| $QQ(u^ce^c)^\dagger$, $QL(u^cd^c)^\dagger$ | 2 | 5 |
| $QQQL$, $u^cu^cd^ce^c$ | 21, 25 | 5 |
| dimension 6 with $N$ | 3, 20 | 4 |
| dimension 7 | | 3 to 5 |

Each insertion costs at most $20.7\,c\,v^2/B=2\times10^{-8}$. With order-one coefficients at $\sqrt B$ the shortest lifetime is about $10^{53}$ years, against a [limit](https://arxiv.org/abs/2010.16098) of $2.4\times10^{34}$ for $p\to e^+\pi^0$. This is conditional on three assumptions. The link is the only source of flux breaking. It is linear in fields of charge 5, 18 and 23. And each baryon-violating coefficient carries the same small factor per insertion as the link itself. The last one does not follow from the size of the link: a small coupling could hide a much larger VEV, and the lifetime would then be shorter. A field of charge 1 or 2 with a VEV near $\sqrt B$ would spoil it, and so could an axion coupling. The bound is therefore open until the link has an origin.

**Flux charges need extra heavy fields.** This attempt keeps the quark fluxes of P283: $Q$ (5), $u^c$ (6), $d^c$ (7). As they stand they are anomalous in six dimensions.
- The cubic color anomaly times flux is $2\cdot5-6-7=-3$, and times hypercharge it is $2/3$. A two-form field cannot cancel either one.
- Three heavy mirror quarks can. They have the opposite six-dimensional chirality, the same color and weak charges, and no zero modes. An example is $Q'$ (0, twisted), $u'^c$ (1), $d'^c$ (2): the sum becomes $2(5-0)-(6-1)-(7-2)=0$, and the hypercharge term cancels field by field.
- Two gluons with the flux field are also anomalous. In four dimensions the coefficient of color$^2$ times flux is $2\cdot5+6+7=23$ per generation. In six dimensions the coefficient of $F_X^2\,{\rm tr}F_c^2$ is the sum of squared charges, $2\cdot25+36+49=135$, or 130 with the example mirrors. Both need a Green–Schwarz field.

None of these fields is in the model yet. The lepton, weak and gravitational anomalies of the full set have not been worked out. P305/0001 and 0002 have the same gap.

## 3. The two scales

**Flux scale.** Quarks live on the torus, so color does too. The gluon levels have $m^2=(\pi/6)B(Tk^2+l^2/T)$, and the three generations have different profiles. P310 computes the resulting meson mixing. With its prescribed uncertainties $\Delta m_K$ needs $\sqrt B\ge13.2$ PeV. $D$ mixing needs 8.1 PeV and $\epsilon_K$ needs 5.7 PeV. The rule takes 1.25 times the largest, rounded up: **17 PeV**. The first gluon level is then at 10.8 PeV.

$\sqrt B$ enters P305 through the clocks, the hop and the doublet levels, which all scale with it. Neutrino masses, the sterile scale and the light spectrum do not depend on it. P306 does not use it. Raising it has four effects, and none breaks a condition:
- The first excited doublets move from 0.56 to 1.59 PeV, so the potential must be stable over a longer range. The window shrinks from 24 to 15 percent.
- The selected axes are straighter: the largest distortion is $6\times10^{-9}$, against $1.4\times10^{-7}$ in 0002.
- The mass detuning that spoiled the threshold example of 0002 now moves the axes by $6.6\times10^{-8}$, below the target. That warning applies at 6 PeV only.
- The hierarchy problem of the excited doublets grows with $B$ (section 6).

**Link strength.** The rule is $c=1.25\max(c_a,c_b)$, rounded up to two digits. $c_a=3.63$ meets every P310 limit with its prescribed uncertainties, and $B_s$ mixing decides. $c_b$ is the smallest strength with a stable window. The window is open at $c_a$, so $c=4.6$.

| Shift over limit, with prescribed uncertainties | 0002 at 6 PeV | 0003 |
|---|---:|---:|
| $B_s$ mixing | 43 | 0.83 |
| $B_d$ mixing | 34 | 0.66 |
| $\Delta m_K$, gluons and neutral scalars | 4.9 | 0.61 |
| $D$ mixing, gluons and neutral scalars | 1.8 | 0.23 |
| $\epsilon_K$, gluons and neutral scalars | 0.90 | 0.11 |
| $\epsilon_K$, charged scalars | 13.8 | 0.26 |
| $R_b$ | 5.6 | 0.19 |
| $B\to X_s\gamma$ | 2.7 | 0.14 |

For $B\to X_s\gamma$ the theory error is part of the allowed range, so it widens acceptance. Without it the ratios at central values are 5.8 and 0.17.

The two $\epsilon_K$ shifts have the same sign. Added with their uncertainties they reach 0.38 of the limit.

## 4. Stability

The declared quartics turn negative at 3.7 TeV. The repair is $\lambda_t(H_u^\dagger H_u)^2$, given at 1.51 TeV.

**Equations.** The one-loop set has one-loop terms only. The two-loop set adds the two-loop gauge and top-coupling terms and every two-loop quartic term with quartics, $y_t$ and $g_s$.
- For two doublets they reproduce [published equations](https://arxiv.org/abs/1503.08216) to $3\times10^{-15}$.
- A separate code for the same general formula agrees to $3\times10^{-13}$.
- An adaptive integrator with separately written equations gives the same four window edges within the tested $\pm0.002$.

| Range | One loop | Two loops |
|---|---|---|
| To the first excited doublet, 1.59 PeV | 0.548 – 0.639 (15%) | 0.518 – 0.639 (21%) |
| To $\sqrt B$, 17 PeV | 0.617 – 0.639 (3.5%) | 0.590 – 0.639 (7.8%) |

The value used is the middle of the overlap to 1.59 PeV, **0.593**. The largest quartic is 1.3. The top coupling stays below 1.72 up to 17 PeV, against a bound of $4\pi/3$.

- **Beyond 1.59 PeV** the potential loses stability at 6.3 PeV with one-loop equations. With two-loop equations it stays stable to 17 PeV. The excited doublets and gluon levels that enter there are not in the equations.
- **Input errors.** 0.593 stays inside both windows for $m_t\pm1.2$ GeV and $\alpha_s\pm0.0018$, and with an estimate of the omitted electroweak terms.
- **Matching scale.** $\lambda_t=0.593$ is conditional on one prescription: all three heavy doublets enter at the lightest of their masses, 1.51 TeV. Entering them at the heaviest, 2.34 TeV, is a different boundary condition. Its windows are 0.499 – 0.591 and 0.471 – 0.590, just below 0.593. A threshold calculation with three separate masses is needed to fix $\lambda_t$ to better than about 10 percent.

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
| The same, run up to 1.59 PeV | 54 |
| The 58 excited doublets | $7.8\times10^9$ |

The last row is P305's own hierarchy problem. It was $10^9$ in 0002 and grows with $B$. The link neither causes nor solves it.

## 7. Comparison with other links

All at 17 PeV with the same rules.

| Link | Inputs beyond 0002 | $m_1$ (TeV) | Tightest item | Result |
|---|---|---:|---|---|
| Four points, equal (used) | $\lambda_t$ | 1.51 | window 15% | passes |
| Two points, $(0,0)$ and $(0,\tfrac12)$, ratio 1 | $\lambda_t$, ratio | 1.32 | $t\bar t$ search at 0.71, window 17% | passes |
| One common source | $\lambda_t$ | above 4.4 | $y_t=1.9$ at the heavy mass | no stable window |

The opposite sign of the four-point link also leaves one light doublet, but at the same strength it breaks a flavor limit by a factor 2.

## 8. Unchanged results and gaps

Quark masses agree with 0002 to $10^{-12}$, the CKM moduli to $7\times10^{-7}$, the lepton masses to $2\times10^{-6}$ and the neutrino masses to $9\times10^{-9}$. The lepton ratios are off the pole values by $-1.39\times10^{-3}$ and $+0.94\times10^{-3}$, as in 0002.

**Not covered.** The cutoff of the charged vectors and their loops beyond the estimate above. Two-loop quartic terms with electroweak, bottom or tau couplings. Threshold corrections at the heavy masses. Common-scale running of the quark masses, inherited from 0002. Kinetic terms for the gluon at the fixed points. Heavy partners of the weak bosons and photon on the torus. Limits absent from P310. Lean covers none of this attempt.
