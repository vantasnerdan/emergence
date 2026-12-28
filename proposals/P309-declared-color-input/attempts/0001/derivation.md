# Color as a declared input

[Verifier](verify_p309.py) · [Results](results.json) · [Proposal](../../proposal.yaml) · [Lean](../../../../formal/Emergence/DeclaredColorInput.lean)

**Color is assumed here, not derived.** Earlier proposals type in $N_c=3$ separately. This one states the
assumption once, lists every input it brings, and derives what follows.
Why there are three colors is unsolved.

## What is assumed

Below a scale $\Lambda_c$, taken to lie above $M_Z$, the dividing wall carries a four-dimensional local $SU(3)$ gauge field and quarks in its triplet:

$$\mathcal L_c=-\frac1{4}G^a_{\mu\nu}G^{a\mu\nu}
+\sum_f\bar q_f\,(i\gamma^\mu D_\mu-m_f)\,q_f+\frac{\bar\theta g_s^2}{32\pi^2}G^a_{\mu\nu}\tilde G^{a\mu\nu},
\qquad D_\mu=\partial_\mu-ig_sG^a_\mu T^a .$$

| Input | Value | Source |
|---|---|---|
| Gauge group | $SU(3)$, local | assumed |
| Matter | color triplets, left and right handed | assumed |
| Coupling | $\alpha_s(M_Z)=0.1180\pm0.0009$ | measured, [PDG 2025, eq. 9.25](https://pdg.lbl.gov/2025/reviews/rpp2025-rev-qcd.pdf) |
| Angle | $\lvert\bar\theta\rvert\lesssim10^{-10}$ | measured bound, [PDG axion review](https://pdg.lbl.gov/2024/reviews/rpp2024-rev-axions.pdf) |
| Flavors and masses | six, with the masses of P305 | P283 and P305, where fluxes are chosen and masses matched |
| Light cone | the common Stage 1 cone | P254, P258 |
| Scale | $\Lambda_c>M_Z$, no other colored states below it | assumed |
| Weak and lepton content | doublets, $Y_L=-\tfrac12$, $Y_{e^c}=1$, neutral $\nu^c$, $Q=T_3+Y$ | P306 |
| Generations | three | P283, from a chosen flux |
| Masses in the running | $M_Z=91.1876$, $m_b=4.18$, $m_c=1.273$, $m_\tau=1.77693$ GeV | measured, $m_c$ as in P305 |

No earlier proposal mentions $\bar\theta$. The quark phases of P305 also enter it, through $\arg\det(M_uM_d)$.
That sum has not been evaluated, and nothing here explains why it is small.

In the build order color comes after the wall and before any baryon, meson or quark charge.
Color alone treats left and right handed quarks alike, so its cubic anomaly cancels without other fields.
The weak force acts only on the left-handed ones and belongs with or after the quarks.

## What follows

**Charges.** Add the weak doublets and leptons of P306, with $Y_L=-\tfrac12$ and a neutral $\nu^c$. Require cancellation
within each generation. For $N$ colors the anomaly conditions then have exactly two solutions, related by exchanging $u^c$ and $d^c$:

$$Y_Q=\frac1{2N},\qquad Y_{u^c}=-\frac{N+1}{2N},\qquad Y_{d^c}=\frac{N-1}{2N}.$$

At $N=3$ the quark charges are $\tfrac23$ and $-\tfrac13$. The conditions hold for every $N$.
**They do not select three.** The $SU(2)$ global anomaly needs $n_g(N+1)$ even. Three generations allow every odd $N$, and an even number of generations allows every $N$.
Using the three-color charges with two colors, or removing the leptons, breaks the cancellation.

**Whole charges.** A state built from quarks and antiquarks with triality $t$ has $Q\equiv-t/3$ modulo one.
Color singlets have $t=0$ and integer charge.

**What can bind.** Neither one quark nor a pair contains a singlet. A quark with an antiquark contains one, and so do
three quarks. For two colors a pair of quarks contains a singlet instead. This counts allowed states. It does not prove confinement.

**Running.** At one loop $b_0=11-\tfrac23n_f$, which is 7 for six flavors and positive up to 16.
Assume ordinary four-dimensional running with no other colored states between $m_\tau$ and $M_Z$. Two-loop running in the
$\overline{\rm MS}$ scheme then gives $\alpha_s^{(4)}(m_\tau)=0.313\pm0.007$ with four flavors, and 0.308 with three, the convention used for tau decays.
The range carries only the input error. It omits higher loops, finite matching, and the choice of threshold scales and quark masses.

## The scale condition

Suppose the first excited color field has mass $m_1$ and couples to quarks with $r=(g_1/g_0)^2$ relative to the gluon.
At momentum $q$ its exchange adds a fraction $r\,q^2/(q^2+m_1^2)$ to one-gluon exchange. Keeping this below 1% at 1 GeV with **equal coupling**
needs $m_1\ge9.95$ GeV. Both the 1% and the single exchange are choices, and a smaller $r$ weakens the bound.

The bound depends on where the quarks sit. On the wall of P259 the gluon profile is constant and the excited profiles are orthogonal to it
with weight $Z(y)=\operatorname{sech}^4(y/w)$. Quarks with density proportional to $Z$ therefore have $r=0$ for every excited level. A narrower density does not.
**This condition alone does not exclude any wall, including the one in P272.** That needs a color localization model with its boundary conditions and quark profiles.

The running above is separate. It assumes no further colored states up to $M_Z$. A wall with colored levels below that would break this assumption
even if they decouple from single exchange. No mechanism for $\Lambda_c$ is given.

## Rules for later work

1. Three colors, quarks and the strong coupling enter through this proposal only.
2. The effective couplings in P279, P286 and P307 ($g_{\rm dual}=2.25$, $\alpha_s=0.3103$, $\alpha_s=0.36$) have not been matched to this one. Later work must match them or label them as separate inputs.
3. A calculation that uses quarks and hadron fields together must state the matching, subtraction or projection that avoids counting the same physics twice.
4. Any hadronic sector of P282 that is said to describe this force must show a consistent low-energy matching. That has not been shown.
5. A nucleon mass obtained from this Lagrangian is a result of standard QCD with measured inputs. It is not a prediction of the stereoma.

## Unsolved

Why three, why a strong force exists, the value of $\alpha_s$, the smallness of $\bar\theta$, the origin of $\Lambda_c$, and the relation to P282.
