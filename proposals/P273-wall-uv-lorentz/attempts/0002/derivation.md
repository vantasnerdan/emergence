# P273 Attempt 0002 — 4D $\mathcal{N}=1$ Wall Superspace Realization, Compatible Adjoint Finite-Box Domains & Derived Yukawa Overlaps

*(Append-only repair of Attempt `0001`, preserving `attempts/0001/` intact; adopts Marvin's constructive fixes in Fleet entries `690` and `691`.)*

## 1. Why 4D $\mathcal{N}=1$ Superspace (Not Opposite-Chirality Intertwining) Enforces Equal Couplings

As Marvin showed (`entry_691`), for $\alpha = 7/2$ the $H_-$ and $H_+$ first excited modes $u_1 \propto \operatorname{sech}^{\alpha-1}(u)\tanh(u)$ and $v_1 \propto \operatorname{sech}^{\alpha-1}(u)$ have **unequal** localized overlaps $\langle u_1 | \operatorname{sech}^2 | u_1 \rangle = 5/8 \ne 5/6 = \langle v_1 | \operatorname{sech}^2 | v_1 \rangle$: they are opposite chiralities, not the scalar and fermion inside one multiplet.

The constructive resolution embeds the wall matter in 4D $\mathcal{N}=1$ chiral superfield pairs $(H, H_c)$ with canonical Kähler $D$-terms and superpotential:

$$\mathcal{L}_{5\to 4} = \int d^4\theta\,(H^\dagger H + H_c^\dagger H_c) + \left[\int d^2\theta\,\Big(H_c(\partial_y + M(y))H + \tfrac{1}{2} y_5 \Phi H^2\Big) + \mathrm{h.c.}\right].$$

Expanding $H(x, y, \theta) = \sum_n H_n(x, \theta)\,u_n(y)$ in eigenfunctions of $H_- = A^\dagger A$ (where $A = \partial_y + M(y)$):
1. Within each 4D $\mathcal{N}=1$ chiral multiplet $H_n = (\phi_n, \psi_n)$, the complex scalar $\phi_n$ and Weyl fermion $\psi_n$ carry the **exact same $y$-profile $u_n(y)$**.
2. Consequently, every 4D Yukawa coupling $y_{0nn} = y_5 \int u_0(y) u_n(y)^2\,dy$ is **identically equal** for scalars and fermions within $H_n$, independent of $H_+ / H_-$ opposite-chirality overlaps.

## 2. Compatible Adjoint Domains on a Finite Interval $y \in [-L, L]$

Discretizing $A$ as a staggered primal-to-dual matrix $D : \mathbb{R}^{N+1} \to \mathbb{R}^N$ with Dirichlet boundary conditions $H_c(\pm L) = 0$ on the dual grid automatically imposes the exact adjoint Robin boundary condition $(\partial_y + M)H|_{\pm L} = 0$ on $H_- = D^T D$, guaranteeing:
- An exact chiral zero mode $\lambda_0 = 0$ to machine precision ($< 10^{-13}$),
- Exact $H_- / H_+$ nonzero eigenvalue pairing ($< 10^{-12}$ splitting on the finite box),
- Non-vanishing derived overlaps $y_{0nn} / y_{000}$ directly from the computed eigenvectors (`verify_p273_v2.py`).

## 3. Sequestering on the Physical `P272` Hadronic Slab ($d/w = 5.0209$)

Using the actual derived couplings $y_{0nn}$ on the `P272` physical slab separation $d/w = 5.0209$ with a heavy bulk SUSY-breaking mediator $M_{\mathrm{mess}} = 2.8/w$ gives $M_{\mathrm{mess}} d = 14.0585$ and $m_{\mathrm{soft}}/\Lambda = e^{-M_{\mathrm{mess}} d} = 7.84\times 10^{-7}$, suppressing the 4-level KK Collins speed shift to $|\Delta c| \ll 10^{-15}$ for both Gaussian and rational cutoffs (while the exposing opposite-chirality $5/8$ vs $5/6$ mismatch mutation restores $|\Delta c| \gg 10^{-15}$). Note: bulk continuum states above $\alpha/w = 0.35\Lambda$ remain outside the regulated 4-bound-mode sum and require a full 5D bulk-continuum UV completion.
