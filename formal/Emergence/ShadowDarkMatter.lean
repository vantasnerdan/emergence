module

public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

@[expose] public section

/-!
# P294 (`row-19-dark-matter`): Neutral O(3)/Z2-Protected Shadow Conformal-Scalar Dark Matter

Machine-checked analytic theorems for `P294` (incorporating Marvin handoff `entry_1625`--`1627`):
1. Exact Rayleigh-quotient lower bound `b^2 <= (I_kin + b^2 * I_norm) / I_norm` for `I_kin >= 0, I_norm > 0`,
   saturated iff `I_kin = 0` (constant zero mode `f_0 = 1/sqrt(L)`).
2. Exact Neumann-Neumann (`NN`) KK eigenvalue lower bound `b^2 <= b^2 + (n * pi / L)^2`,
   saturated iff `n = 0`.
3. Strict KK mass ordering: `NN` ground mode `m_chi^2 = U^2 b^2` lies strictly below the lowest
   mixed `RD/DR` mode (`k = pi / (2 L)`), which lies strictly below the lowest `DD` / first excited
   `NN` mode (`k = pi / L`).
4. Exact `Z_2` parity selection rule: any odd-degree monomial `c * chi^(2k+1)` changes sign under
   `chi -> -chi`, while any even-degree monomial `c * chi^(2k)` is invariant; therefore any amplitude
   that is simultaneously `Z_2`-invariant and `Z_2`-odd vanishes identically.
5. For constant Jordan masses, `0 < eta = y / (2x + 3y) <= 1/3` for `x = K/D >= 0, y = (D'/D)^2 > 0`,
   with equality `eta = 1/3` iff `x = 0`.
6. In this same limit, dynamical-to-lensing mass ratio `1 < 1 + eta <= 4/3`, exact null-ray lensing scalar
   cancellation `(1 + eta) Phi_N + (1 - eta) Phi_N = 2 Phi_N`, and exact PPN `gamma = (1 - eta)/(1 + eta) >= 1/2`.
7. Exact subhorizon circular-velocity inequality and super-velocity / horizon exclusion bound, plus
   exact identical-package Hubble invariance `(N * V) / (3 * (N * D)) = V / (3 * D)`.
-/

namespace Emergence.ShadowDarkMatter

/-- For fixed Jordan masses, positivity of the canonical kinetic coefficient
is weaker than the condition for the one-third bound. -/
theorem canonical_kinetic_and_bound {x y : ℝ} (hz : 0 < x + 3*y/2) :
    y / (2*x + 3*y) ≤ 1/3 ↔ 0 ≤ x := by
  rw [div_le_iff₀ (by linarith : 0 < 2*x + 3*y)]
  constructor <;> intro h <;> linarith

/-- A constant Jordan mass and a species with a sufficiently steep mass
slope have opposite scalar charges, even with a healthy kinetic term. -/
theorem mixed_force_below_tensor {z d slope : ℝ} (hz : 0 < z)
    (hd : d < 0) (hs : slope < d/2) :
    1 + 2 * (0 - d/2) * (slope - d/2) / z < 1 := by
  have h := mul_neg_of_pos_of_neg (show 0 < 2 * (0 - d/2) by linarith)
    (sub_neg.mpr hs)
  linarith [div_neg_of_neg_of_pos h hz]

/-- Exact Rayleigh-quotient lower bound for the spin-0 `NN` eigenproblem `(-d_z^2 + b^2) f = lam f`:
for `I_kin = int |f'|^2 >= 0` and `I_norm = int |f|^2 > 0`, `b^2 <= (I_kin + b^2 * I_norm) / I_norm`,
with equality if and only if `I_kin = 0` (constant zero mode `f_0 = 1/sqrt(L)`). -/
theorem nn_rayleigh_quotient_lower_bound {b I_kin I_norm : ℝ}
    (hkin : 0 ≤ I_kin) (hnorm : 0 < I_norm) :
    b ^ 2 ≤ (I_kin + b ^ 2 * I_norm) / I_norm ∧
    ((I_kin + b ^ 2 * I_norm) / I_norm = b ^ 2 ↔ I_kin = 0) := by
  have hne : I_norm ≠ 0 := ne_of_gt hnorm
  have hsplit : (I_kin + b ^ 2 * I_norm) / I_norm = I_kin / I_norm + b ^ 2 := by
    field_simp [hne]
  rw [hsplit]
  constructor
  · have hnn : 0 ≤ I_kin / I_norm := div_nonneg hkin (le_of_lt hnorm)
    linarith
  · constructor
    · intro heq
      have hdiv : I_kin / I_norm = 0 := by linarith
      exact (div_eq_zero_iff.mp hdiv).resolve_right hne
    · intro h0
      rw [h0, zero_div, zero_add]

/-- Exact discrete `NN` KK eigenvalue lower bound `b^2 <= b^2 + (n * pi / L)^2` for `L > 0`,
saturated if and only if `n = 0`. -/
theorem nn_kk_lower_bound {b L : ℝ} (hL : 0 < L) (n : ℕ) :
    b ^ 2 ≤ b ^ 2 + ((n : ℝ) * Real.pi / L) ^ 2 ∧
    (b ^ 2 + ((n : ℝ) * Real.pi / L) ^ 2 = b ^ 2 ↔ n = 0) := by
  have hpi : 0 < Real.pi := Real.pi_pos
  have hLne : L ≠ 0 := ne_of_gt hL
  constructor
  · have hsq : 0 ≤ ((n : ℝ) * Real.pi / L) ^ 2 := sq_nonneg _
    linarith
  · constructor
    · intro heq
      have hsq0 : ((n : ℝ) * Real.pi / L) ^ 2 = 0 := by linarith
      have hval0 : (n : ℝ) * Real.pi / L = 0 := sq_eq_zero_iff.mp hsq0
      have hmul0 : (n : ℝ) * Real.pi = 0 := (div_eq_zero_iff.mp hval0).resolve_right hLne
      have hn0 : (n : ℝ) = 0 := (mul_eq_zero.mp hmul0).resolve_right (ne_of_gt hpi)
      exact Nat.cast_eq_zero.mp hn0
    · intro hn
      subst hn
      simp

/-- Strict KK mass hierarchy across the four boundary sectors (`NN`, `RD/DR`, `DD`):
`m_{NN,0}^2 < m_{RD,0}^2 < m_{DD,1}^2 = m_{NN,1}^2` for any `U > 0`, `L > 0`. -/
theorem nn_ground_strictly_below_mixed_and_dd {U b L : ℝ} (hU : 0 < U) (hL : 0 < L) :
    U ^ 2 * b ^ 2 < U ^ 2 * (b ^ 2 + (Real.pi / (2 * L)) ^ 2) ∧
    U ^ 2 * (b ^ 2 + (Real.pi / (2 * L)) ^ 2) < U ^ 2 * (b ^ 2 + (Real.pi / L) ^ 2) := by
  have hU2 : 0 < U ^ 2 := sq_pos_of_pos hU
  have hpi : 0 < Real.pi := Real.pi_pos
  have hhalf : 0 < Real.pi / (2 * L) := by positivity
  have hfull : Real.pi / (2 * L) < Real.pi / L := by
    have h1 : Real.pi / (2 * L) = (1 / 2 : ℝ) * (Real.pi / L) := by ring
    have hpos : 0 < Real.pi / L := div_pos hpi hL
    linarith
  constructor
  · apply mul_lt_mul_of_pos_left _ hU2
    have hsq : 0 < (Real.pi / (2 * L)) ^ 2 := sq_pos_of_pos hhalf
    linarith
  · apply mul_lt_mul_of_pos_left _ hU2
    have hsq_lt : (Real.pi / (2 * L)) ^ 2 < (Real.pi / L) ^ 2 := by nlinarith
    linarith

/-- Exact `Z_2` reflection (`chi -> -chi`) action on odd and even monomials:
every odd-degree monomial flips sign while every even-degree monomial is strictly invariant. -/
theorem z2_monomial_parity (c chi : ℝ) (k : ℕ) :
    c * (-chi) ^ (2 * k + 1) = -(c * chi ^ (2 * k + 1)) ∧
    c * (-chi) ^ (2 * k) = c * chi ^ (2 * k) := by
  constructor
  · rw [Odd.neg_pow ⟨k, rfl⟩]
    ring
  · rw [Even.neg_pow ⟨k, by ring⟩]

/-- Exact `Z_2` parity selection rule: any amplitude/coupling `A(chi)` that is both `Z_2`-invariant
(`A(-chi) = A(chi)`) and `Z_2`-odd (`A(-chi) = -A(chi)`) vanishes identically. -/
theorem z2_parity_selection_vanishes {A : ℝ → ℝ}
    (hinv : ∀ chi, A (-chi) = A chi) (hodd : ∀ chi, A (-chi) = -A chi) (chi : ℝ) :
    A chi = 0 := by
  have h1 := hinv chi
  have h2 := hodd chi
  linarith

/-- Constant-Jordan-mass scalar fifth-force bound (`entry_1627`):
for `x = K / D >= 0` and `y = (D' / D)^2 > 0`, `eta = y / (2x + 3y)` satisfies
`0 < eta <= 1/3`, with `eta = 1/3` if and only if `x = 0`. -/
theorem fifth_force_eta_bounds {x y : ℝ} (hx : 0 ≤ x) (hy : 0 < y) :
    0 < y / (2 * x + 3 * y) ∧
    y / (2 * x + 3 * y) ≤ (1 / 3 : ℝ) ∧
    (y / (2 * x + 3 * y) = (1 / 3 : ℝ) ↔ x = 0) := by
  have hden : 0 < 2 * x + 3 * y := by linarith
  have hden_ne : 2 * x + 3 * y ≠ 0 := ne_of_gt hden
  refine ⟨div_pos hy hden, ?_, ?_⟩
  · rw [div_le_div_iff₀ hden (by norm_num : (0 : ℝ) < 3)]
    linarith
  · constructor
    · intro heq
      have hcross : y * 3 = 1 * (2 * x + 3 * y) := by
        have := (div_eq_div_iff hden_ne (by norm_num : (3 : ℝ) ≠ 0)).mp heq
        linarith
      linarith
    · intro hx0
      subst hx0
      have hy_ne : y ≠ 0 := ne_of_gt hy
      field_simp [hy_ne]
      ring

/-- For constant Jordan masses, dynamical-to-lensing mass ratio `1 < 1 + eta <= 4/3`, exact null-ray
lensing scalar cancellation `(1 + eta) Phi_N + (1 - eta) Phi_N = 2 Phi_N`, and exact
PPN `gamma = (1 - eta) / (1 + eta) in [1/2, 1)` for `K/D = x >= 0` and `(D'/D)^2 = y > 0`. -/
theorem dynamical_to_lensing_ratio_and_ppn {x y Phi_N : ℝ} (hx : 0 ≤ x) (hy : 0 < y) :
    let eta := y / (2 * x + 3 * y)
    (1 : ℝ) < 1 + eta ∧
    1 + eta ≤ (4 / 3 : ℝ) ∧
    (1 + eta) * Phi_N + (1 - eta) * Phi_N = 2 * Phi_N ∧
    (1 / 2 : ℝ) ≤ (1 - eta) / (1 + eta) ∧
    (1 - eta) / (1 + eta) < 1 := by
  dsimp only
  obtain ⟨hpos, hle, _⟩ := fifth_force_eta_bounds hx hy
  have h1p : 0 < 1 + y / (2 * x + 3 * y) := by linarith
  refine ⟨by linarith, by linarith, by ring, ?_, ?_⟩
  · rw [div_le_div_iff₀ (by norm_num : (0 : ℝ) < 2) h1p]
    linarith
  · rw [div_lt_one h1p]
    linarith

/-- Exact subhorizon circular-velocity inequality (`entry_1626`, `1627`):
(1) A bound circular orbit (`v_c^2 = gM_r - H^2 r^2 > 0`) requires `H^2 r^2 < gM_r` and satisfies
    `v_c^2 < gM_r`;
(2) Conversely, if `H * r >= v_0 > 0` and `gM_r <= v_0^2`, then `gM_r - H^2 r^2 <= 0` (no bound
    circular orbit exists outside the velocity-match / de Sitter horizon scale). -/
theorem subhorizon_circular_velocity_inequality {gM_r H r v0 : ℝ}
    (hH : 0 < H) (hr : 0 < r) :
    (0 < gM_r - H ^ 2 * r ^ 2 → H ^ 2 * r ^ 2 < gM_r ∧ gM_r - H ^ 2 * r ^ 2 < gM_r) ∧
    (0 < v0 → v0 ≤ H * r → gM_r ≤ v0 ^ 2 → gM_r - H ^ 2 * r ^ 2 ≤ 0) := by
  have hHr_pos : 0 < H ^ 2 * r ^ 2 := by positivity
  constructor
  · intro hbound
    exact ⟨by linarith, by linarith⟩
  · intro hv0 hge hcap
    have hsq : v0 ^ 2 ≤ (H * r) ^ 2 := by nlinarith
    have hHr_sq : (H * r) ^ 2 = H ^ 2 * r ^ 2 := by ring
    linarith

/-- Exact identical-package Hubble invariance (`entry_1627`):
multiplying `D` and `V` by `N > 0` identical complete packages leaves `H^2 = V / (3 D)` unchanged. -/
theorem identical_packages_leave_hubble_invariant {N V D : ℝ} (hN : 0 < N) (hD : 0 < D) :
    (N * V) / (3 * (N * D)) = V / (3 * D) := by
  have hNne : N ≠ 0 := ne_of_gt hN
  have hDne : D ≠ 0 := ne_of_gt hD
  field_simp [hNne, hDne]

end Emergence.ShadowDarkMatter
