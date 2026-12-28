# P310 test 1 · Tree-level flavor change from P305's neutral scalars (draft)

[Verifier](verify_p310.py) · [Amplitudes](mixing.py) · [Rebuild](rebuild.py) · [Results](results.json)

**Result.** P305/0002 as declared stays inside all six meson-mixing limits at tree level. The largest is the kaon mass difference, at 0.0053 of its limit (0.0079 with the largest running correction).
Two parts of this rest on choices P305 made and did not derive. $\epsilon_K$ passes only because all its Yukawa tensors are real apart from one common left link.
$D$ mixing passes only because its right factors act on every mode.
Loop diagrams are not tested here.

## Setup

With $M_r=\sum_k v_kY_{rk}$ and $N_k=U_L^\dagger Y_kU_R$ in the quark mass basis, $\mathcal L=-\bar q_LN_kq_R(h_k\pm ia_k)+$ h.c. Put $a_k=(N_k)_{sd}$ and $b_k=(N_k)^*_{ds}$. Exchange at zero momentum gives

$$
\begin{aligned}
C_2&=-\tfrac12\,b^T(H^{-1}-G^{+})b,\qquad \tilde C_2=-\tfrac12\,a^T(H^{-1}-G^{+})a,\\
C_4&=-a^T(H^{-1}+G^{+})b .
\end{aligned}
$$

$H$ and $G$ are P305's even and odd Hessians. $G^+$ is the inverse of $G$ on the complement of the VEV. The Goldstone couples as $\operatorname{diag}(m)/v$, so it drops out of every off-diagonal entry.
Limits, matrix elements and running were fixed before any amplitude was computed.

## Why the light states are harmless

Only one up-type and one down-type doublet are light. The mass matrix of each quark sector is then the tensor of its light doublet up to the vacuum distortion of about $10^{-7}$.
Every light state therefore couples as a common multiple of $m_i/v$. The largest off-diagonal coupling is $3.9\times10^{-9}$ (up) and $7\times10^{-10}$ (down). All light states together give $1.8\times10^{-11}$ of the $\Delta m_K$ limit.
Scaling their squared masses by 1/4 or 4 changes nothing visible.

The amplitude comes from the misaligned heavy modes, at 0.56 to 12 PeV for kaons. Each heavy doublet has nearly equal even and odd masses, so $C_2$ cancels and $C_4$ remains.

## Numbers

| Quantity | $\lvert C_4\rvert$ in GeV$^{-2}$ | Ratio to limit | $\sqrt B$ at the limit (declared 6 PeV) |
|---|---:|---:|---:|
| $\Delta m_K$ | $1.75\times10^{-17}$ | 0.0053 | 0.40 PeV |
| $\epsilon_K$ | same | $2\times10^{-9}$ | set by the phase, see below |
| $B_d$ | $3.64\times10^{-17}$ | 0.0009 | 0.16 PeV |
| $B_s$ | $2.12\times10^{-16}$ | 0.0003 | 0.09 PeV |
| $D$, size | $2.14\times10^{-17}$ | 0.0026 | 0.27 PeV |
| $D$, CP | same | $6\times10^{-6}$ (rephasing invariant) | set by the phase |

Two-sigma hadronic errors are 6 to 13 percent. Next-to-leading running raises $C_4$ by up to 42 percent for $K$ and 39 percent for $D$. For $B$ no next-to-leading check was made.

## What the pass depends on

- **Phase.** The down tensors are real apart from $W$, which multiplies all of them and cancels in $U_L^\dagger W$. With a free phase the same kaon amplitude would be 6.6 times the $\epsilon_K$ limit (4.0 on the looser side).
  It would then need $\sqrt B\ge16$ PeV at leading log. With $W$ on the selected mode only, $\epsilon_K$ is at 0.045 of its limit.
- **Right factors.** If they act only on the selected mode, $D$ mixing rises to 0.85 of its limit. With errors the range is 0.73 to 1.3, so that case is not decided.
- **Mass scale of the Yukawas.** Running all quark masses to 6 PeV lowers every ratio by a factor 8 to 9. The declared face values are the conservative case.
- **Mode number.** 21, 62 and 102 modes agree to the digits shown, because higher levels do not couple to the lowest-level quarks in P305.

## Not covered

One-loop boxes with charged scalars, loop corrections to the Yukawa tensors, heavy fermions and Kaluza–Klein gauge bosons are undetermined.
The first matters: the light up-type doublet has a top coupling $\sqrt2\,m_t/v_u=2.03$ and charged partners start at 198 GeV.
