module

public import Mathlib.LinearAlgebra.Matrix.ConjTranspose
public import Mathlib.Analysis.Calculus.Deriv.Mul
public import Mathlib.Analysis.Calculus.Deriv.Pow
public import Mathlib.Analysis.SpecialFunctions.Sqrt
public import Mathlib.Algebra.BigOperators.Field
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

@[expose] public section

/-!
# P306. Finite isometries, chiral currents and the dilute source

The operator results hold before choosing mass eigenvalues. The thermal results
assume adiabatic expansion and a source independent of the produced density.
The spectrum, collision integrals and expansion history are separate inputs.
-/

namespace Emergence.WeakCompletionDMRelic

open Matrix

section Channel

variable {ι α K : Type*} [Fintype ι] [Fintype α] [DecidableEq α]
  [CommRing K] [StarRing K]

/-- Composition through a common isometric family index. -/
theorem through_isometry (A B C : Matrix ι α K) (hB : Bᴴ * B = 1) :
    A * Bᴴ * (B * Cᴴ) = A * Cᴴ := by
  rw [Matrix.mul_assoc, ← Matrix.mul_assoc Bᴴ, hB, Matrix.one_mul]

omit [DecidableEq α] in
/-- The neutral and charged embeddings have orthogonal support. -/
theorem disjoint_channels (A B C D : Matrix ι α K) (h : Bᴴ * C = 0) :
    A * Bᴴ * (C * Dᴴ) = 0 := by
  rw [Matrix.mul_assoc, ← Matrix.mul_assoc Bᴴ, h, Matrix.zero_mul, Matrix.mul_zero]

/-- The charged ladder operators generate twice the third component. -/
theorem ladder_commutator (N E : Matrix ι α K) (hn : Nᴴ * N = 1) (he : Eᴴ * E = 1) :
    N * Eᴴ * (E * Nᴴ) - E * Nᴴ * (N * Eᴴ) = N * Nᴴ - E * Eᴴ := by
  rw [through_isometry N E N he, through_isometry E N E hn]

/-- The doubled Cartan action has eigenvalue two on the raising operator.
Swapping N and E gives the lowering relation. -/
theorem cartan_commutator (N E : Matrix ι α K) (hn : Nᴴ * N = 1)
    (he : Eᴴ * E = 1) (hen : Eᴴ * N = 0) :
    (N * Nᴴ - E * Eᴴ) * (N * Eᴴ) - N * Eᴴ * (N * Nᴴ - E * Eᴴ) =
      N * Eᴴ + N * Eᴴ := by
  rw [sub_mul, mul_sub, through_isometry N N E hn, through_isometry N E E he,
    disjoint_channels E E N E hen, disjoint_channels N E N N hen, sub_zero,
    zero_sub, sub_neg_eq_add]

omit [StarRing K] in
/-- Doubled hypercharge commutes with the ladder whenever its electric charge is one. -/
theorem hypercharge_commutator (Q H T : Matrix ι ι K)
    (hq : Q * T - T * Q = T) (hh : H * T - T * H = T + T) :
    (Q + Q - H) * T - T * (Q + Q - H) = 0 := by
  rw [sub_mul, mul_sub, add_mul, mul_add, sub_sub_sub_comm, add_sub_add_comm, hq, hh, sub_self]

end Channel

/-- Matrix Ward identity between on-shell spinors. The two slashed momenta
act on different sides and P_L interchanges with P_R across a slash. -/
theorem longitudinal_current {K : Type*} [Ring K]
    (p q L R u v mi mo : K) (hL : p * L = R * p)
    (hi : p * u = mi * u) (ho : v * q = v * mo) (hc : R * mi = mi * R) :
    v * (p - q) * L * u = v * (mi * R - mo * L) * u := by
  rw [mul_sub, sub_mul, sub_mul, ho, mul_assoc v p, hL, mul_assoc v (R * p),
    mul_assoc R, hi, ← mul_assoc R, hc]
  simp only [mul_sub, sub_mul, mul_assoc]

theorem weak_exchange (g v : ℝ) (hg : 0 < g) (hv : 0 < v) :
    g ^ 2 / (8 * (g * v / 2) ^ 2) = 1 / (2 * v ^ 2) := by
  field_simp
  ring

/-- A positive timelike mass for the incoming Higgs pair excludes the pole
of the same field throughout the two-particle cut. -/
theorem no_resonance {s m : ℝ} (hm : 0 < m) (h : 4 * m ^ 2 ≤ s) :
    0 < s - m ^ 2 := by
  nlinarith [sq_pos_of_pos hm]

/-- Logarithmic slope of the entropy density divided by three. -/
theorem entropy_jacobian {g : ℝ → ℝ} {T d : ℝ} (hg : HasDerivAt g d T)
    (ht : 0 < T) (hp : 0 < g T) :
    T * deriv (fun u => g u * u ^ 3) T / (3 * (g T * T ^ 3)) =
      1 + T * d / (3 * g T) := by
  erw [(hg.mul ((hasDerivAt_id T).pow 3)).deriv]
  simp only [Pi.pow_apply, id_eq, Nat.cast_ofNat]
  field_simp
  ring

/-- A common portal coefficient factors out of the dilute Boltzmann evolution.
The integration constant retains an independently prepared initial yield. -/
theorem dilute_yield_derivative {F : ℝ → ℝ} {x rate : ℝ}
    (h : HasDerivAt F rate x) (c Y₀ : ℝ) :
    HasDerivAt (fun t => Y₀ + c ^ 2 * F t) (c ^ 2 * rate) x :=
  (h.const_mul (c ^ 2)).const_add Y₀

theorem excess_initial_abundance {a initial target c : ℝ}
    (ha : 0 ≤ a) (hi : target < initial) :
    target < initial + a * c ^ 2 :=
  lt_of_lt_of_le hi (le_add_of_nonneg_right (mul_nonneg ha (sq_nonneg c)))

theorem calibrated_portal {a initial target : ℝ}
    (ha : 0 < a) (hi : initial ≤ target) :
    initial + a * Real.sqrt ((target - initial) / a) ^ 2 = target := by
  rw [Real.sq_sqrt (div_nonneg (sub_nonneg.mpr hi) ha.le)]
  field_simp
  ring

/-! Degenerate partners. The trace weights count zero-point modes. A cut
instead sums positive probabilities into distinct final states. -/

/-- Spin trace for a scalar Majorana bilinear reduced using the mass shell. -/
theorem scalar_spin_trace {s m dot : ℝ} (hs : s = 2 * m ^ 2 + 2 * dot) :
    4 * (dot - m ^ 2) = 2 * (s - 4 * m ^ 2) := by
  rw [hs]
  ring

/-- The mass derivative is fixed by the squared-mass portal. -/
theorem mass_vertex {M : ℝ → ℝ} {x y c : ℝ}
    (hd : HasDerivAt M y x) (hp : 0 < M x)
    (hs : HasDerivAt (fun u => M u * M u) c x) :
    y = c / (2 * M x) := by
  have h : y * M x + M x * y = c := (hd.mul hd).unique hs
  rw [eq_div_iff (by positivity)]
  linarith

/-- Two real triplets and one Majorana triplet. Both cuts include the
same identical-pair divisor. The common amplitude may depend on s. -/
theorem paired_cut {m : ℝ} (hm : 0 < m) (s A : ℝ) :
    2 * A ^ 2 + 2 * (s - 4 * m ^ 2) * (A / (2 * m)) ^ 2 =
      s / (2 * m ^ 2) * A ^ 2 := by
  field_simp
  ring

/-- A common nonnegative shift preserves the two-body gap for unequal
incoming masses when a single vacuum floor controls all incoming states. -/
theorem shifted_cut {s a b pole floor t : ℝ}
    (ha : floor + t ≤ a ^ 2) (hb : floor + t ≤ b ^ 2)
    (hab : floor + t ≤ a * b) (ht : 0 ≤ t)
    (hp : pole < 4 * floor) (hs : (a + b) ^ 2 ≤ s) :
    0 < s - (pole + t) := by
  nlinarith

/-- The linearized thermal free energy on the broken branch is globally
minimized by the stated radial solution in the squared field coordinate. -/
theorem thermal_broken {lam v t : ℝ} (hl : 0 < lam) (y : ℝ) :
    lam / 4 * (y - v) ^ 2 + t / 2 * (y - v) =
      lam / 4 * (y - (v - t / lam)) ^ 2 - t ^ 2 / (4 * lam) := by
  field_simp
  ring

/-- Above the transition every positive squared field has higher energy. -/
theorem thermal_restored {lam v t y : ℝ} (hl : 0 < lam)
    (ht : lam * v ≤ t) (hy : 0 < y) :
    lam / 4 * v ^ 2 - t / 2 * v < lam / 4 * (y - v) ^ 2 + t / 2 * (y - v) := by
  nlinarith [mul_le_mul_of_nonneg_right ht hy.le, mul_pos hl (sq_pos_of_pos hy)]

/-- With common filter probability p the invisible Z fraction and
muon amplitude fraction coincide, independent of light flavor rotations. -/
theorem common_projection {p : ℝ} :
    Real.sqrt (p ^ 2 * p ^ 2) = 3 * p ^ 2 / 3 := by
  rw [← sq, Real.sqrt_sq (sq_nonneg p)]
  ring

end Emergence.WeakCompletionDMRelic

namespace Emergence.WeakCompletionDMRelic

/-- A finite-volume constraint absorbs an arbitrary constant and slope of the
matter potential via translations of its two global multipliers. The change
of the full action is independent of volume, local displacement and scale. -/
theorem affine_vacuum_shift (vol u L P W q a b C : ℝ) (hu : 0 < u) :
    -vol * ((L-u*a) + (P-u*b)*q + u*(W+a+b*q)) + C*(L-u*a)/u =
    (-vol*(L+P*q+u*W) + C*L/u) - C*a := by
  field_simp
  ring

/-- One global multiplier cannot cancel a nonzero slope while the
gravitating value obeys the homogeneous trace constraint. -/
theorem trace_only_pressure (u slope : ℝ) (hu : 0 < u) (hs : slope ≠ 0) :
    u * slope ≠ 0 := mul_ne_zero hu.ne' hs

/-- For two regions, a global pressure multiplier removes the weighted mean
and retains the local force contrast. -/
theorem pressure_contrast (u p q a b P : ℝ) (ha : 0 < a) (hb : 0 < b)
    (hp : (a+b)*P = -u*(a*p+b*q)) :
    P + u*p = u*b*(p-q)/(a+b) ∧ P + u*q = u*a*(q-p)/(a+b) := by
  have hn : a+b ≠ 0 := (add_pos ha hb).ne'
  constructor <;> rw [eq_div_iff hn] <;> linarith

end Emergence.WeakCompletionDMRelic

/-! Attempt 0003. Finite custodial sums and the shared W3 normalization. -/

namespace Emergence.WeakCompletionDMRelic

open Finset

section Custodial

variable {ι κ : Type*} [Fintype ι] [Fintype κ] [DecidableEq ι]

/-- Equal charged and odd eigenvectors and squared masses cancel every
scalar pair for an arbitrary splitting function that vanishes on the
diagonal. `c` holds squared charged-even overlaps. The charged-odd overlap
is the identity. No relation between the even masses is needed. -/
theorem scalar_pairs_cancel (F : ℝ → ℝ → ℝ) (diag : ∀ x, F x x = 0)
    (c : ι → κ → ℝ) (charged odd : ι → ℝ) (even : κ → ℝ) (h : charged = odd) :
    (∑ a, ∑ b, c a b * F (charged a) (even b)) +
      (∑ a, ∑ a', (if a = a' then 1 else 0) * F (charged a) (odd a')) -
      ∑ a, ∑ b, c a b * F (odd a) (even b) = 0 := by
  subst h
  simp [diag]

/-- With shifted charged masses the same identity leaves the direct
charged-odd splitting and the change of each charged-even pair. -/
theorem scalar_pairs_detuned (F : ℝ → ℝ → ℝ)
    (c : ι → κ → ℝ) (charged odd : ι → ℝ) (even : κ → ℝ) :
    (∑ a, ∑ b, c a b * F (charged a) (even b)) +
      (∑ a, ∑ a', (if a = a' then 1 else 0) * F (charged a) (odd a')) -
      ∑ a, ∑ b, c a b * F (odd a) (even b) =
    (∑ a, F (charged a) (odd a)) +
      ∑ a, ∑ b, c a b * (F (charged a) (even b) - F (odd a) (even b)) := by
  simp only [ite_mul, one_mul, zero_mul, sum_ite_eq, mem_univ, ite_true, mul_sub,
    sum_sub_distrib]
  ring

/-- Bilinear splitting of two towers. Each has a light level of weight p
at its own squared mass and the same heavy weights and squared masses. -/
def towerPair (θ : ℝ → ℝ → ℝ) (p : ℝ) (H M : κ → ℝ) (x y : ℝ) : ℝ :=
  p * p * θ x y + p * ∑ n, H n * θ x (M n) + p * ∑ n, H n * θ (M n) y +
    ∑ n, ∑ k, H n * H k * θ (M n) (M k)

/-- The common heavy measure cancels at every finite cut, before any
limit of the level sum. Neither positivity nor convergence is used. -/
theorem heavy_measure_cancels (θ : ℝ → ℝ → ℝ) (sym : ∀ x y, θ x y = θ y x)
    (diag : ∀ x, θ x x = 0) (p : ℝ) (H M : κ → ℝ) (x y : ℝ) :
    towerPair θ p H M x y - towerPair θ p H M x x / 2 - towerPair θ p H M y y / 2 =
      p ^ 2 * θ x y := by
  have s (z : ℝ) : ∑ n, H n * θ (M n) z = ∑ n, H n * θ z (M n) :=
    sum_congr rfl fun n _ => by rw [sym]
  simp only [towerPair, s, diag]
  ring

omit [DecidableEq ι] in
/-- Unit row and column sums distribute the neutral terms over flavors. -/
theorem flavored_towers (P : ι → ι → ℝ) (row : ∀ a, ∑ b, P a b = 1)
    (col : ∀ b, ∑ a, P a b = 1) (cc light : ι → ι → ℝ) (ee nn : ι → ℝ)
    (h : ∀ a b, cc a b - ee a / 2 - nn b / 2 = light a b) :
    (∑ a, ∑ b, P a b * cc a b) - (∑ a, ee a) / 2 - (∑ b, nn b) / 2 =
      ∑ a, ∑ b, P a b * light a b := by
  have e : ∑ a, ∑ b, P a b * ee a = ∑ a, ee a := by
    simp only [← sum_mul, row, one_mul]
  have n : ∑ a, ∑ b, P a b * nn b = ∑ b, nn b := by
    rw [sum_comm]
    simp only [← sum_mul, col, one_mul]
  simp only [← h, mul_sub, sum_sub_distrib, mul_div_assoc', ← sum_div, e, n]

end Custodial

/-- One semileptonic lepton vertex divided by two muon vertices rescales a
unitary quark row to 1/p². -/
theorem inferred_row {ι : Type*} [Fintype ι] (V : ι → ℝ) (p : ℝ)
    (unit : ∑ i, V i ^ 2 = 1) :
    ∑ i, (V i / p) ^ 2 = 1 / p ^ 2 := by
  simp only [div_pow, ← sum_div, unit]

theorem inferred_row_excess {p : ℝ} (hp : 0 < p) (h : p < 1) : 1 < 1 / p ^ 2 := by
  rw [lt_div_iff₀ (by positivity)]
  nlinarith

/-- At fixed α, M_Z and measured G, s²c² is proportional to p². On the
physical branch s² < 1/2, leakage lowers s² and raises M_W² = c² M_Z². -/
theorem leakage_raises_mw {s s₀ k p mz : ℝ} (hk : 0 < k) (hp : 0 < p) (hp1 : p < 1)
    (hmz : 0 < mz) (hs : s < 1/2) (hs₀ : s₀ < 1/2)
    (full : s₀ * (1 - s₀) = k) (leak : s * (1 - s) = k * p ^ 2) :
    s < s₀ ∧ (1 - s₀) * mz ^ 2 < (1 - s) * mz ^ 2 := by
  have q : p ^ 2 < 1 := by nlinarith
  have d : (s₀ - s) * (1 - s - s₀) > 0 := by nlinarith [mul_lt_mul_of_pos_left q hk]
  have lt : s < s₀ := by
    by_contra c
    nlinarith [mul_nonneg (sub_nonneg.mpr (not_lt.mp c)) (by linarith : 0 ≤ 1 - s - s₀)]
  exact ⟨lt, mul_lt_mul_of_pos_right (by linarith) (by positivity)⟩

end Emergence.WeakCompletionDMRelic
