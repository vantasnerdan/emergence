module

public import Mathlib.Analysis.SpecialFunctions.Pow.Real
public import Mathlib.Analysis.SpecificLimits.Basic
public import Mathlib.Data.Fintype.Vector
public import Mathlib.Topology.Algebra.InfiniteSum.Real
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

@[expose] public section

/-!
P260/P263. Real functions on the infinite rooted tree, not a radial projection.
Words store the newest letter first, so appending is `cons` and erasing is `tail`.
The generator is classical; the vacuum probability below is for the diagonal
word Gibbs ensemble, not a construction of a KMS state on an operator algebra.
-/

noncomputable section
namespace Emergence.WeightedTreeThermal

abbrev Word (p : ℕ) := List (Fin p)
abbrev Edge (p : ℕ) := Word p × Fin p

variable {p : ℕ} {β γ : ℝ} {μ f g : Word p → ℝ}

def child (e : Edge p) : Word p := e.2 :: e.1

def d (f : Word p → ℝ) (e : Edge p) : ℝ := f (child e) - f e.1

def conductance (μ : Word p → ℝ) (e : Edge p) : ℝ := μ (child e)

def weight (p : ℕ) (β : ℝ) (w : Word p) : ℝ := ((p : ℝ) ^ (-β)) ^ w.length

theorem weight_eq_rpow (w : Word p) :
    weight p β w = (p : ℝ) ^ (-β * w.length) :=
  (Real.rpow_mul_natCast (Nat.cast_nonneg p) (-β) w.length).symm

/-- At the root the erasure term vanishes, since `[].tail = []`. -/
def generator (β γ : ℝ) (f : Word p → ℝ) (w : Word p) : ℝ :=
  γ * (f w.tail - f w + (p : ℝ) ^ (-β) * ∑ a : Fin p, d f (w, a))

theorem generator_const (k : ℝ) (w : Word p) :
    generator β γ (fun _ => k) w = 0 := by simp [generator, d]

def DetailedBalance (β γ : ℝ) (μ : Word p → ℝ) : Prop :=
  ∀ (w : Word p) (a : Fin p), μ w * (γ * (p : ℝ) ^ (-β)) = μ (a :: w) * γ

theorem DetailedBalance.append (h : DetailedBalance β γ μ) (hγ : 0 < γ)
    (w : Word p) (a : Fin p) : μ (a :: w) = μ w * (p : ℝ) ^ (-β) := by
  apply mul_right_cancel₀ hγ.ne'
  rw [← h w a, mul_assoc, mul_comm γ]

/-- The rates determine the full measure up to the choice of root mass. -/
theorem detailedBalance_iff_weight (hγ : 0 < γ) :
    DetailedBalance β γ μ ↔ ∀ w, μ w = μ [] * weight p β w := by
  constructor
  · intro h w
    induction w with
    | nil => simp [weight]
    | cons a w ih => rw [h.append hγ, ih]; simp [weight, pow_succ, mul_assoc]
  · intro h w a
    rw [h w, h (a :: w)]
    simp only [weight, List.length_cons, pow_succ]
    ring

theorem weight_balanced (p : ℕ) (β γ : ℝ) : DetailedBalance β γ (weight p β) := by
  intro w a
  simp only [weight, List.length_cons, pow_succ]
  ring

/-- Combining the two directed jumps counts each unoriented edge once. -/
theorem DetailedBalance.edge_energy (h : DetailedBalance β γ μ) (e : Edge p) :
    (μ e.1 * (γ * (p : ℝ) ^ (-β)) + μ (child e) * γ) / 2 * d f e ^ 2 =
      γ * conductance μ e * d f e ^ 2 := by
  rw [h e.1 e.2]
  unfold conductance child
  ring

/-- The actual weighted ℓ² domain, on vertices or edges. -/
def InL2 {ι : Type} (m u : ι → ℝ) : Prop := Summable fun i => m i * u i ^ 2

private theorem child_injective : Function.Injective (child (p := p)) := by
  rintro ⟨w, a⟩ ⟨v, b⟩ h
  simpa [child, and_comm] using h

private theorem InL2.at_child (hf : InL2 μ f) : InL2 (conductance μ) (f ∘ child) := by
  unfold InL2 at hf
  exact hf.comp_injective child_injective

private theorem InL2.parent (hf : InL2 μ f) (hm : ∀ w, 0 ≤ μ w)
    (h : DetailedBalance β γ μ) (hγ : 0 < γ) :
    InL2 (conductance μ) (fun e => f e.1) := by
  unfold InL2
  refine (summable_prod_of_nonneg (fun e => mul_nonneg (hm (child e)) (sq_nonneg _))).2
    ⟨fun _ => (hasSum_fintype _).summable, ?_⟩
  unfold InL2 at hf
  refine (hf.mul_left ((p : ℝ) * (p : ℝ) ^ (-β))).congr fun w => ?_
  simp [tsum_fintype, child, h.append hγ]
  ring

private theorem InL2.cross {ι : Type} {m u v : ι → ℝ} (hu : InL2 m u) (hv : InL2 m v)
    (hm : ∀ i, 0 ≤ m i) : Summable fun i => m i * u i * v i := by
  unfold InL2 at hu hv
  refine (hu.add hv).of_norm_bounded fun i => ?_
  rw [Real.norm_eq_abs, mul_assoc, abs_mul, abs_of_nonneg (hm i), ← mul_add, abs_mul]
  apply mul_le_mul_of_nonneg_left _ (hm i)
  nlinarith [sq_nonneg (|u i| - |v i|), sq_abs (u i), sq_abs (v i)]

private theorem InL2.against_d {u : Edge p → ℝ} (hu : InL2 (conductance μ) u)
    (hg : InL2 μ g) (hm : ∀ w, 0 ≤ μ w) (h : DetailedBalance β γ μ) (hγ : 0 < γ) :
    Summable fun e => conductance μ e * u e * d g e := by
  have he : ∀ e, 0 ≤ conductance μ e := fun e => hm (child e)
  exact ((hu.cross hg.at_child he).sub (hu.cross (hg.parent hm h hγ) he)).congr fun e =>
    (mul_sub _ _ _).symm

/-- Integration by parts on the entire tree. Both series converge: split into
child and parent endpoint terms *before* regrouping by the vertex they hit. -/
theorem DetailedBalance.pairing (h : DetailedBalance β γ μ) (hγ : 0 < γ)
    (hm : ∀ w, 0 ≤ μ w) (hf : InL2 μ f) (hg : InL2 μ g) :
    Summable (fun e => conductance μ e * d f e * d g e) ∧
    HasSum (fun w => μ w * f w * (-generator β γ g w))
      (γ * ∑' e, conductance μ e * d f e * d g e) := by
  let C := fun e => conductance μ e * f (child e) * d g e
  let P := fun e => conductance μ e * f e.1 * d g e
  have hc : Summable C := hf.at_child.against_d hg hm h hγ
  have hp : Summable P := (hf.parent hm h hγ).against_d hg hm h hγ
  have split : (fun e => conductance μ e * d f e * d g e) = fun e => C e - P e := by
    funext e
    change conductance μ e * (f (child e) - f e.1) * d g e = C e - P e
    rw [mul_sub, sub_mul]
  rw [split, hc.tsum_sub hp]
  refine ⟨hc.sub hp, ?_⟩
  have incoming : HasSum (fun w => μ w * f w * (g w - g w.tail)) (∑' e, C e) := by
    apply (child_injective.hasSum_iff (f := fun w => μ w * f w * (g w - g w.tail)) ?_).mp
    · exact hc.hasSum
    · rintro (_ | ⟨a, w⟩) hw
      · simp
      · exact (hw ⟨(w, a), rfl⟩).elim
  have outgoing : HasSum (fun w => ∑ a : Fin p, P (w, a)) (∑' e, P e) :=
    hp.hasSum.prod_fiberwise fun _ => hasSum_fintype _
  convert ((incoming.sub outgoing).mul_left γ) using 1
  funext w
  simp only [P, conductance, child, h.append hγ, generator, ← Finset.mul_sum]
  ring

private def point (v w : Word p) : ℝ := if w = v then 1 else 0

private theorem point_inL2 (μ : Word p → ℝ) (v : Word p) : InL2 μ (point v) := by
  apply summable_of_ne_finset_zero (s := {v})
  intro w hw
  simp only [Finset.mem_singleton] at hw
  simp [point, hw]

private theorem point_pairing (w v : Word p) :
    (∑' u, μ u * point w u * (-generator β γ (point v) u)) =
      μ w * (-generator β γ (point v) w) := by
  rw [tsum_eq_single w]
  · simp [point]
  · intro u hu; simp [point, hu]

/-- Conversely, symmetry on adjacent point tests recovers each individual
balance equation. In particular sibling labels cannot be averaged away. -/
theorem detailedBalance_iff_pairing (hγ : 0 < γ) (hm : ∀ w, 0 ≤ μ w) :
    DetailedBalance β γ μ ↔ ∀ f g, InL2 μ f → InL2 μ g →
      Summable (fun e => conductance μ e * d f e * d g e) ∧
      HasSum (fun w => μ w * f w * (-generator β γ g w))
        (γ * ∑' e, conductance μ e * d f e * d g e) := by
  refine ⟨fun h _ _ => h.pairing hγ hm, ?_⟩
  intro pair w a
  have symm := (pair _ _ (point_inL2 μ w) (point_inL2 μ (a :: w))).2.tsum_eq.trans
    (Eq.trans (congrArg (γ * ·) (tsum_congr fun e => mul_right_comm _ _ _))
      (pair _ _ (point_inL2 μ (a :: w)) (point_inL2 μ w)).2.tsum_eq.symm)
  have htail : w.tail ≠ a :: w := by
    intro he
    have := congrArg List.length he
    simp only [List.length_tail, List.length_cons] at this
    omega
  have htwo : ∀ b : Fin p, b :: a :: w ≠ w := by
    intro b he
    have := congrArg List.length he
    simp only [List.length_cons] at this
    omega
  rw [point_pairing, point_pairing] at symm
  simp [generator, d, child, point, htail, htwo, List.cons_ne_self,
    (List.cons_ne_self a w).symm] at symm
  exact symm

/-- P263's negative generator form equals γ times P260's squared edge norm. -/
theorem dirichlet (hp : 1 < p) (hγ : 0 < γ) (hf : InL2 (weight p β) f) :
    InL2 (conductance (weight p β)) (d f) ∧
    HasSum (fun w => weight p β w * f w * (-generator β γ f w))
      (γ * ∑' e, conductance (weight p β) e * d f e ^ 2) := by
  have hm (w : Word p) : 0 ≤ weight p β w := by
    have hp' : (0 : ℝ) < p := by exact_mod_cast (Nat.zero_lt_of_lt hp)
    exact (pow_pos (Real.rpow_pos_of_pos hp' _) _).le
  simpa only [InL2, sq, mul_assoc] using (weight_balanced p β γ).pairing hγ hm hf hf

/-! Word counting, normalization and the constant zero mode. -/

theorem level_count (p n : ℕ) : Fintype.card (List.Vector (Fin p) n) = p ^ n := by
  rw [Fintype.card_congr (Equiv.vectorEquivFin _ _), Fintype.card_fun]
  simp

theorem level_weight (hp : 1 < p) (β : ℝ) (n : ℕ) :
    (∑' v : List.Vector (Fin p) n, weight p β v.val) = ((p : ℝ) ^ (1 - β)) ^ n := by
  have hp' : (0 : ℝ) < p := by exact_mod_cast (Nat.zero_lt_of_lt hp)
  rw [tsum_fintype, sub_eq_add_neg, Real.rpow_add hp', Real.rpow_one, mul_pow]
  have hw (v : List.Vector (Fin p) n) : weight p β v.val = ((p : ℝ) ^ (-β)) ^ n := by
    rw [weight, v.property]
  simp only [hw, Finset.sum_const, Finset.card_univ, level_count, nsmul_eq_mul, Nat.cast_pow]

/-- The decomposition is a bijection with the *same* list vertices used by Q. -/
private def byLevel (p : ℕ) : (Σ n, List.Vector (Fin p) n) ≃ Word p :=
  Equiv.sigmaFiberEquiv List.length

theorem summable_weight_iff (hp : 1 < p) : Summable (weight p β) ↔ 1 < β := by
  have hp' : (1 : ℝ) < p := by exact_mod_cast hp
  have hpos := lt_trans zero_lt_one hp'
  rw [← (byLevel p).summable_iff, summable_sigma_of_nonneg]
  · change (∀ n, Summable (fun v : List.Vector (Fin p) n => weight p β v.val)) ∧
      Summable (fun n => ∑' v : List.Vector (Fin p) n, weight p β v.val) ↔ _
    simp only [level_weight hp, summable_geometric_iff_norm_lt_one, Real.norm_eq_abs,
      abs_of_pos (Real.rpow_pos_of_pos hpos _)]
    rw [and_iff_right (fun _ => (hasSum_fintype _).summable)]
    have hlt := Real.rpow_lt_rpow_left_iff (y := 1 - β) (z := 0) hp'
    rw [Real.rpow_zero] at hlt
    rw [hlt, sub_neg]
  · intro v; exact (pow_pos (Real.rpow_pos_of_pos hpos _) _).le

def wordZ (p : ℕ) (β : ℝ) : ℝ := ∑' w, weight p β w

def localZeta (p : ℕ) (s : ℝ) : ℝ := (1 - (p : ℝ) ^ (-s))⁻¹

theorem weight_hasSum (hp : 1 < p) (hβ : 1 < β) :
    HasSum (weight p β) (1 - (p : ℝ) ^ (1 - β))⁻¹ := by
  have hp' : (1 : ℝ) < p := by exact_mod_cast hp
  have hgeom := hasSum_geometric_of_lt_one
    (Real.rpow_pos_of_pos (lt_trans zero_lt_one hp') _).le
    (Real.rpow_lt_one_of_one_lt_of_neg hp' (sub_neg.mpr hβ))
  apply (byLevel p).hasSum_iff.mp
  refine hgeom.sigma_of_hasSum (fun n => ?_) ((byLevel p).summable_iff.mpr
    ((summable_weight_iff hp).mpr hβ))
  rw [← level_weight hp β n]
  exact (hasSum_fintype (fun v : List.Vector (Fin p) n => weight p β v.val)).summable.hasSum

theorem wordZ_shift (hp : 1 < p) (hβ : 1 < β) :
    wordZ p β = localZeta p (β - 1) ∧ wordZ p β ≠ localZeta p β := by
  have hp' : (1 : ℝ) < p := by exact_mod_cast hp
  rw [wordZ, (weight_hasSum hp hβ).tsum_eq]
  unfold localZeta
  rw [neg_sub]
  refine ⟨rfl, ?_⟩
  exact ne_of_apply_ne Inv.inv (by
    rw [inv_inv, inv_inv]
    exact (sub_lt_sub_left (Real.rpow_lt_rpow_of_exponent_lt hp' (by linarith : -β < 1 - β)) 1).ne)

def gibbs (p : ℕ) (β : ℝ) (w : Word p) : ℝ := weight p β w / wordZ p β

/-- The diagonal Gibbs ensemble is normalized on all words, with vacuum `[]`. -/
theorem root_vacuum (hp : 1 < p) (hβ : 1 < β) :
    HasSum (gibbs p β) 1 ∧ gibbs p β [] = 1 - (p : ℝ) ^ (1 - β) := by
  have hp' : (1 : ℝ) < p := by exact_mod_cast hp
  have hpos := sub_pos.mpr (Real.rpow_lt_one_of_one_lt_of_neg hp' (sub_neg.mpr hβ))
  have hs := weight_hasSum hp hβ
  unfold gibbs wordZ
  rw [hs.tsum_eq]
  constructor
  · simpa only [div_inv_eq_mul, inv_mul_cancel₀ hpos.ne'] using hs.mul_right (1 - (p : ℝ) ^ (1 - β))
  · simp [weight]

theorem gibbs_balanced (p : ℕ) (β γ : ℝ) : DetailedBalance β γ (gibbs p β) := by
  intro w a
  simp only [gibbs, weight, List.length_cons, pow_succ, div_eq_mul_inv]
  ring

theorem kernel_iff_constant : (∀ e, d f e = 0) ↔ ∀ w, f w = f [] := by
  constructor
  · intro h w
    induction w with
    | nil => rfl
    | cons a w ih => exact (sub_eq_zero.mp (h (w, a))).trans ih
  · intro h e; exact sub_eq_zero.mpr ((h (child e)).trans (h e.1).symm)

/-- P260's normalized zero mode has exactly the Gibbs vacuum residue at the root. -/
theorem normalized_zero_mode (hp : 1 < p) (hβ : 1 < β) :
    let f₀ : Word p → ℝ := fun _ => Real.sqrt (1 - (p : ℝ) ^ (1 - β))
    (∀ e, d f₀ e = 0) ∧ HasSum (fun w => weight p β w * f₀ w ^ 2) 1 ∧
      f₀ [] ^ 2 = gibbs p β [] := by
  have hp' : (1 : ℝ) < p := by exact_mod_cast hp
  have hpos := sub_pos.mpr (Real.rpow_lt_one_of_one_lt_of_neg hp' (sub_neg.mpr hβ))
  have hs := weight_hasSum hp hβ
  refine ⟨fun _ => sub_self _, ?_, (Real.sq_sqrt hpos.le).trans (root_vacuum hp hβ).2.symm⟩
  simp only [Real.sq_sqrt hpos.le]
  simpa only [inv_mul_cancel₀ hpos.ne'] using hs.mul_right (1 - (p : ℝ) ^ (1 - β))

end Emergence.WeightedTreeThermal
